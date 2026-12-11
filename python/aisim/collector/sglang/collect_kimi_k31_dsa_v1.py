# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Copyright 2023-2024 SGLang Team
# SPDX-License-Identifier: Apache-2.0
"""Native K3.1 Gated DSA, using the pinned serving model and batch builders.

Serving reference: SGLang's Apache-2.0 ``benchmark/one_batch.py`` and
``srt/models/kimi_k3.py`` in the official day-zero image, source commit
afcd7d6b487a9cbe73e25941971b4cc107e6f9ae. Both files and configs/kimi_linear.py
are byte-identical to the public source at
https://github.com/sgl-project/sglang/blob/e086da8aa1b675a61e08cc09c9aa940a7f66f490/python/sglang/srt/models/kimi_k3.py
Modified lifecycle: one native sparse layer, timed module hooks, physical-key
logging, immutable runtime/config checks, and a clean subprocess per case.

Boundary: native self_attn (Q/K/V and indexer projections, sparse attention,
g_proj, sigmoid gate and o_proj). The decoder's attention normalization and
TP reduction live outside this boundary. No DeepSeek attention is substituted.

Prefill is explicitly eager. Decode times the module inside native full CUDA
graph replay, with a fresh pair of timestamps for each retained repetition.
Decode requires observed graph replay on every rank. The registry admits
SM90 (H100/H200), SM100 (B200/GB200), and SM103 (B300/GB300) after
native TP1/2/4/8 collection. See docs/perf-model/models/kimi-k31.md
for the campaign receipts and platform runtimes. Grace TP8 uses
two four-GPU hosts within one NVLink fabric. Other topologies need their own smoke.
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import logging
import math
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path

from collector.framework_manifest import platform_runtime_version
from collector.helper import collector_retained_path, get_sm_version, log_perf, native_publication_lock
from collector.op_plans import ModuleCase, plan_cases

MODEL = "moonshotai/Kimi-K3.1-Pro"
MODEL_REVISION = "d9e99b0792a5e93b78ea9bea62a68167e36ddd9e"
TOKENIZER_FILES = ("tokenizer_config.json", "tokenization_kimi.py", "encoding_k3.py", "tiktoken.model")
ARCHITECTURE = "KimiK31ForConditionalGeneration"
# Exact package builds of the same audited official source/image index. Keep
# this startup guard independent of externally supplied runtime manifests.
RUNTIME_VERSIONS = {
    "x86_64": "0.0.0.dev1+g41208373c.d20261104",
    "aarch64": "0.0.0.dev1+ge79de62d2.d20261104",
}
RUNTIME_VERSION = platform_runtime_version({"platform_versions": RUNTIME_VERSIONS})
__compat__ = f"sglang=={RUNTIME_VERSION}"
SOURCE_COMMIT = "afcd7d6b487a9cbe73e25941971b4cc107e6f9ae"
NATIVE_HEADS = 96
HISTORY_CHUNK_TOKENS = 8192
# One point includes cold native initialization and up to 1M tokens of history
# preparation. Allow an hour for that setup, but never wait forever on a TP rank.
NATIVE_CASE_TIMEOUT_S = 3600
NATIVE_CLEANUP_TIMEOUT_S = 10


class NativeAllocationFailure(SystemExit):
    """A force-killed group still owns native resources; stop using this allocation."""


# afcd srt/environ.py::Envs.SGLANG_DSA_FUSE_TOPK defaults to True;
# srt/layers/attention/dsa/utils.py::should_use_dsa_fused_topk selects the fused
# index transformation for this eager, non-disaggregated native plan.
# Envs.SGLANG_OPT_USE_TOPK_V2 defaults to True; dsa/dsa_topk_backend.py::
# DSATopKBackend.should_use_topk_v2 selects the v2 fused decode top-k path.
# Keep the pinned serving default independent of the invoking shell.
# The same revision's Envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD
# defaults to 2048; DeepseekSparseAttnBackend uses it for dense short-prefill
# attention. Preserve that serving dispatch as well as the fused top-k path.
# Envs.SGLANG_MAX_KV_CHUNK_CAPACITY defaults to 128 * 1024; the backend
# also requires total KV tokens to fit ForwardBatch.get_max_chunk_capacity().
# Envs.SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN defaults to False;
# srt/models/deepseek_v2.py::DeepseekV2AttentionMLA._get_q_b_proj_quant_config
# otherwise overrides KimiK3MLAAttention's BF16 q_b_proj with block-FP8.
SKIP_SOFTMAX_ENV = "SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR"
NATIVE_ENV = {
    "SGLANG_DSA_FUSE_TOPK": "1",
    "SGLANG_OPT_USE_TOPK_V2": "1",
    "SGLANG_FP8_PAGED_MQA_LOGITS_TORCH": "0",
    "SGLANG_DSA_TOPK_BROADCAST": "0",
    "SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD": "2048",
    "SGLANG_MAX_KV_CHUNK_CAPACITY": "131072",
    "SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN": "0",
}


def get_kimi_k31_dsa_context_test_cases():
    return plan_cases("kimi_k31_dsa_context_module", "sglang", get_sm_version())


def get_kimi_k31_dsa_generation_test_cases():
    return plan_cases("kimi_k31_dsa_generation_module", "sglang", get_sm_version())


def validate_case(case: ModuleCase, phase: str | None = None) -> int:
    if case.model_path != MODEL or case.num_heads not in (96, 48, 24, 12):
        raise ValueError(f"unsupported native Kimi K3.1 case: {case}")
    if case.compute_dtype != "bfloat16" or case.gemm_type != "bfloat16":
        raise ValueError("Kimi K3.1's released attention projections are BF16")
    # afcd arg_groups/overrides.py::_kimi_k31_kv_cache_dtype rejects BF16.
    if case.kv_cache_dtype != "fp8":
        raise ValueError(f"native Kimi K3.1 requires FP8 KV; got {case.kv_cache_dtype}")
    if min(case.seq_len, case.batch_size) <= 0 or case.prefix_len < 0:
        raise ValueError(f"invalid workload: {case}")
    if phase == "generation" and (case.seq_len <= 1 or case.prefix_len != 0):
        raise ValueError("native Kimi K3.1 generation requires seq_len > 1 and prefix_len = 0")
    if case.seq_len + case.prefix_len > 1048576:
        raise ValueError("Kimi K3.1 workload exceeds the native context limit")
    return NATIVE_HEADS // case.num_heads


def single_layer_config(config: dict) -> dict:
    """Keep native attention geometry while omitting untimed model layers.

    KimiLinearConfig._init_dsa and KimiK3DecoderLayer select each attention
    from the matching one-based dsa/full/KDA lists. Global heads stay 96;
    SGLang's real TP group shards projections, caches and dispatch metadata.
    """
    result = copy.deepcopy(config)
    text = result.get("text_config", {})
    expected = {
        "hidden_size": 7168,
        "num_attention_heads": 96,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "mla_use_output_gate": True,
    }
    if result.get("architectures") != [ARCHITECTURE]:
        raise ValueError("upstream Kimi K3.1 architecture differs from the collector contract")
    for name, value in expected.items():
        if text.get(name) != value:
            raise ValueError(f"upstream Kimi K3.1 {name}={text.get(name)!r}, expected {value!r}")
    dsa = text.get("dsa_config", {})
    for name, value in {
        "index_topk": 2048,
        "index_head_dim": 128,
        "index_num_heads": 32,
        "index_rope_dim": 0,
        "index_k_norm_type": "layernorm",
        "index_topk_freq": 1,
        "index_skip_topk_offset": 1,
    }.items():
        if dsa.get(name) != value:
            raise ValueError(f"upstream Kimi K3.1 DSA {name} differs from the collector contract")
    text["num_hidden_layers"] = 1
    text["num_nextn_predict_layers"] = 0
    text["linear_attn_config"]["full_attn_layers"] = [1]
    text["linear_attn_config"]["kda_layers"] = []
    dsa["dsa_layers"] = [1]
    # Native framework config classes resolve this architecture. The collector
    # does not execute checkpoint-supplied model configuration Python or
    # redistribute its config. The native tokenizer is loaded separately.
    result.pop("auto_map", None)
    return result


def perf_item(case: ModuleCase, phase: str, latency: float) -> dict:
    """Existing DSA consumer key: generation uses isl + step as total KV length."""
    return {
        "model": case.model_path,
        "architecture": ARCHITECTURE,
        "mla_dtype": case.compute_dtype,
        "kv_cache_dtype": case.kv_cache_dtype,
        "gemm_type": case.gemm_type,
        "num_heads": case.num_heads,
        "batch_size": case.batch_size,
        "isl": case.seq_len if phase == "context" else 1,
        "tp_size": validate_case(case, phase),
        "step": case.prefix_len if phase == "context" else case.seq_len - 1,
        "latency": f"{latency:.4f}",
    }


def executed_kernel_source(backend, pool, phase: str, *, cuda_graph: bool = False) -> str:
    # HybridLinearAttnBackend delegates full attention to this native member.
    backend = getattr(backend, "full_attn_backend", backend)
    pool = getattr(pool, "full_kv_pool", pool)
    packed = pool.dsa_kv_cache_store_fp8
    cast_on_write = pool.fp8_cast_on_write
    if packed and pool.kv_cache_dim == 656 and not cast_on_write:
        layout = "kv_flashmla_packed"
    elif not packed and pool.kv_cache_dim == 576 and cast_on_write:
        raise RuntimeError("FIXME(kernel-limit): native K31 raw FP8 KV pool has no qualified kernel-source mapping")
    else:
        raise RuntimeError("native K31 KV pool does not match a supported physical layout")
    # Dense-prefill kernel choice does not identify the KV write format. Keep
    # the actual pool identity even when short prefill bypasses sparse reads.
    if cuda_graph != (phase == "generation"):
        raise ValueError("Kimi K3.1 requires eager prefill and observed CUDA graph replay for decode")
    if phase == "context" and backend.use_mha:
        leaf = "trtllm_ragged" if backend.device_sm_major >= 10 else "fa3"
        return f"sglang_dsa_dense_mha_{leaf}_{layout}_eager"
    leaf = backend.dsa_prefill_impl if phase == "context" else backend.dsa_decode_impl
    if not isinstance(leaf, str) or not leaf:
        raise RuntimeError("native DSA backend did not report its executed implementation")
    mode = "cuda_graph" if cuda_graph else "eager"
    return f"sglang_dsa_indexer_{leaf}_{layout}_{mode}"


def run_kimi_k31_dsa_worker(*args, device="cuda:0", perf_filename=None):
    case = ModuleCase(*args)
    if validate_case(case) != 1:
        raise RuntimeError(
            "native K31 TP>1 needs exclusive ownership of its GPU group; "
            "use the standalone module on a dedicated allocation, not the per-GPU collector worker"
        )
    _run_native_case(case, device, perf_filename)


def run_kimi_k31_dsa_fullnode(*, perf_filename, limit=None, cases=None, expected_sm=None, phase=None):
    """Own the visible TP group and report every selected case to fullnode.py.

    Cases execute sequentially in fresh subprocesses. The common full-node
    orchestrator owns case selection, checkpoint identity and finalization;
    this adapter neither drops cases nor alters native timing boundaries.
    """
    if cases is None:
        getter = (
            get_kimi_k31_dsa_context_test_cases
            if "context" in Path(perf_filename).name
            else get_kimi_k31_dsa_generation_test_cases
        )
        cases = getter()
    selected = list(cases)[:limit] if limit is not None else list(cases)
    failed = []
    failure_details = {}
    for case in selected:
        try:
            _run_native_case(case, "cuda:0", perf_filename, expected_sm=expected_sm, phase=phase)
        except Exception as error:
            failure_details[str(case)] = {"error_type": type(error).__name__, "error_message": str(error)}
            logging.getLogger(__name__).exception("Native Kimi K3.1 full-node case failed: %s", case)
            failed.append(case)
    return {"succeeded": len(selected) - len(failed), "failed": failed, "failure_details": failure_details}


@contextmanager
def _native_termination_handler():
    process = None
    cancelled = False
    allocation_failed = False

    def kill_group():
        if process is not None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def terminate(_signum, _frame):
        nonlocal cancelled
        cancelled = True
        kill_group()

    def own(child):
        nonlocal process
        process = child
        # A signal delivered inside Popen has no PID available yet.
        if cancelled:
            kill_group()

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield own
    except NativeAllocationFailure:
        # Cleanup could not reap the allocation. Preserve this exception so
        # the caller leaves the stage and writer lock with the live group.
        allocation_failed = True
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)
        if cancelled and not allocation_failed:
            raise SystemExit(128 + signal.SIGTERM)


def _run_native_case(case, device, perf_filename, *, expected_sm=None, phase=None, topology=None):
    if os.environ.get("COLLECTOR_MEASURE_POWER", "false").lower() in ("1", "true", "yes", "on"):
        raise ValueError("native Kimi K3.1 does not support --measure_power; use latency-only collection")
    if perf_filename is None:
        raise ValueError("native Kimi K3.1 collection requires an output filename")
    requested = Path(perf_filename)
    if phase is None:
        phase = "context" if "context" in requested.name else "generation"
    output = requested.resolve()
    with native_publication_lock(output) as lock_fd:
        if output.with_name(f".{output.name}.pending").exists():
            raise RuntimeError(
                f"Pending native publication for {output}. Resume the full-node job or use a separate output."
            )
        _run_owned_native_case(case, device, output, lock_fd, expected_sm, phase, topology)


def _run_owned_native_case(case, device, output, lock_fd, expected_sm, phase, topology=None):
    launch_args = []
    if topology is not None:
        nnodes, node_rank, address = topology
        launch_args = ["--nnodes", str(nnodes), "--node-rank", str(node_rank)]
        if address:
            launch_args.extend(["--dist-init-addr", address])
    writer_lock = Path(str(output) + ".lock")
    if writer_lock.exists():
        raise RuntimeError(f"native Kimi K3.1 output already has a writer lock: {writer_lock}")
    existed = output.exists()
    previous_size = output.stat().st_size if existed else 0
    validate_case(case, phase)
    # The generic executor's worker must not create children using fork after
    # CUDA initialization. A clean subprocess owns SGLang's spawned TP ranks.
    try:
        with _native_termination_handler() as own:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "collector.sglang.collect_kimi_k31_dsa_v1",
                    "--case",
                    json.dumps(list(case)),
                    "--phase",
                    phase,
                    "--output",
                    str(output),
                    "--device",
                    str(device),
                    *launch_args,
                    "--publication-lock-fd",
                    str(lock_fd),
                    *(["--sm", str(expected_sm)] if expected_sm is not None else []),
                ],
                pass_fds=(lock_fd,),
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
                env={
                    **{k: v for k, v in os.environ.items() if k != SKIP_SOFTMAX_ENV},
                    **NATIVE_ENV,
                    "PYTHONPATH": os.pathsep.join(
                        [str(Path(__file__).resolve().parents[2]), *filter(None, [os.environ.get("PYTHONPATH")])]
                    ),
                },
            )
            own(process)
            stderr = ""
            try:
                _, stderr = process.communicate(timeout=NATIVE_CASE_TIMEOUT_S)
            except BaseException as error:
                # Kill the spawned TP ranks too: they can retain the stderr pipe
                # and GPU allocation after the launcher dies.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    _, stderr = process.communicate(timeout=NATIVE_CLEANUP_TIMEOUT_S)
                except subprocess.TimeoutExpired as cleanup_error:
                    raise NativeAllocationFailure(
                        f"Native process group {process.pid} did not exit after SIGKILL; stop this allocation"
                    ) from cleanup_error
                if isinstance(error, subprocess.TimeoutExpired):
                    error.stderr = stderr
                raise
            finally:
                if process.stderr is not None:
                    process.stderr.close()
                if stderr:
                    sys.stderr.write(stderr)
            if process.returncode:
                # A failed launcher can leave a native rank in its session.
                # Reap the whole attempt before releasing its writer lock.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                for line in reversed(stderr.splitlines()):
                    reason = line.strip().removeprefix("RuntimeError: ")
                    if reason.startswith("FIXME(kernel-limit):"):
                        raise RuntimeError(reason)
                raise RuntimeError(f"native K31 worker exited {process.returncode}: {stderr[-2000:]}")
        # The full-node route owns this output exclusively. A successful process
        # must have appended its row before the orchestrator checkpoints success.
        writes_output = topology is None or topology[1] == 0
        if writes_output and (not output.is_file() or output.stat().st_size <= previous_size):
            raise RuntimeError("native K31 worker exited successfully without writing its result row")
    except NativeAllocationFailure:
        raise
    except BaseException:
        # Every process in the attempt has been killed and the launcher reaped.
        # log_perf uses an exclusive-create lock; only this attempt could have
        # created it under the full-node output ownership contract.
        writer_lock.unlink(missing_ok=True)
        # This route exclusively owns its staged output. Failed attempts must
        # contribute no rows, even if the child appended before it failed.
        if output.exists():
            if existed:
                with output.open("r+b") as stream:
                    stream.truncate(previous_size)
            else:
                output.unlink()
        raise


def _assert_runtime() -> None:
    if platform.system() != "Linux":
        raise RuntimeError("native Kimi K3.1 collection requires Linux; CPU-only planning remains available")
    version = importlib.metadata.version("sglang")
    if version != RUNTIME_VERSION:
        raise RuntimeError(f"native Kimi K3.1 requires exactly {RUNTIME_VERSION}; found {version}")
    import sglang

    source_root = Path(sglang.__file__).resolve().parents[2]
    marker = source_root / ".k31-source-commit"
    if not marker.is_file() or marker.read_text().strip() != SOURCE_COMMIT:
        raise RuntimeError("native Kimi K3.1 source identity differs from the pinned official image")


def _extend_history(bench, reqs, history_length: int, chunk_tokens: int = HISTORY_CHUNK_TOKENS):
    """Build complete KV history through native request continuation.

    afcd one_batch.prepare_extend_inputs_for_correctness_test and
    mem_cache/common.py::checkpoint_kv_cache advance Req.prefix_len to the
    previous extend_end. ScheduleBatch.prepare_for_extend and
    allocation.py::_prefix_kv_indices reuse its existing cache row. Each
    chunk executes the native model, including latent KV and index-K writes.
    This untimed setup avoids one_batch's monolithic-prefill scratch limits;
    it never replaces history with top-k tokens or changes timed decode.
    """
    if not reqs or history_length <= 0 or chunk_tokens < len(reqs):
        raise ValueError("native history requires positive length and a chunk budget covering every request")
    per_request = chunk_tokens // len(reqs)
    prefix = 0
    slots = None
    chunks = 0
    while prefix < history_length:
        end = min(history_length, prefix + per_request)
        for req in reqs:
            req.prefix_len = prefix
            req.extend_end = end
        tokens, _, batch = bench.extend(reqs)
        if (
            batch.seq_lens_cpu.tolist() != [end] * len(reqs)
            or batch.prefix_lens != [prefix] * len(reqs)
            or batch.extend_lens != [end - prefix] * len(reqs)
        ):
            raise RuntimeError("native history chunk differs from the requested continuation")
        current_slots = tuple(req.kv.req_pool_idx for req in reqs)
        if None in current_slots or len(set(current_slots)) != len(reqs):
            raise RuntimeError("native history requests lack distinct allocated cache rows")
        if slots is not None and current_slots != slots:
            raise RuntimeError("native history continuation changed request cache ownership")
        slots = current_slots
        prefix = end
        chunks += 1
    return (
        tokens,
        batch,
        {
            "protocol": "native-req-continuation-v1",
            "chunk_tokens": chunk_tokens,
            "chunks": chunks,
            "history_per_request": history_length,
            "request_slots_preserved": True,
        },
    )


def _prepare_forward(bench, case: ModuleCase, phase: str):
    """Let native one_batch build every tensor, KV slot and attention metadata.

    Prefix ownership follows one_batch's correctness-test Req protocol; a real
    native prefix forward creates both latent and index-K history. Decode
    begins at total length minus one, then native prepare_for_decode adds one.
    """
    import numpy as np
    from sglang.benchmark.one_batch import prepare_synthetic_inputs_for_latency_test

    runner = bench.torch_runner
    captured = []
    original = runner.forward

    def capture(batch, *args, **kwargs):
        captured[:] = [batch]
        return original(batch, *args, **kwargs)

    runner.forward = capture
    history = None
    try:
        bench.clear()
        # one_batch's helper draws from NumPy's global RNG. Model loading may
        # consume different rank-local draws; reseed immediately before inputs.
        np.random.seed(0)
        length = case.seq_len - 1 if phase == "generation" else case.prefix_len + case.seq_len
        reqs = prepare_synthetic_inputs_for_latency_test(case.batch_size, length)
        _validate_tp_inputs(reqs, runner.device)
        if phase == "generation":
            tokens, batch, history = _extend_history(
                bench, reqs, case.seq_len - 1, max(HISTORY_CHUNK_TOKENS, case.batch_size)
            )
            bench.decode(tokens, batch)
        else:
            if case.prefix_len:
                _, _, history = _extend_history(
                    bench, reqs, case.prefix_len, max(HISTORY_CHUNK_TOKENS, case.batch_size)
                )
                for req in reqs:
                    req.prefix_len = case.prefix_len
                    req.extend_end = case.prefix_len + case.seq_len
            bench.extend(reqs)
    finally:
        runner.forward = original
    if len(captured) != 1:
        raise RuntimeError("native batch builder did not produce one forward")
    return captured[0], history


def _validate_tp_inputs(reqs, device):
    """Check native one_batch Req.origin_input_ids before any TP forward or timing."""
    import torch

    # A bounded prefix from every request catches rank-local RNG drift without
    # copying million-token histories between devices. The deterministic draw
    # above establishes the rest of the sequence too.
    tokens = torch.tensor([list(req.origin_input_ids[:16]) for req in reqs], dtype=torch.int64, device=device)
    copies = [torch.empty_like(tokens) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(copies, tokens)
    if any(not torch.equal(tokens, other) for other in copies):
        raise RuntimeError("FIXME(kernel-limit): native K31 token IDs differ across TP ranks")


def validate_forward_batch(batch, case: ModuleCase, phase: str) -> dict:
    """Verify native scheduler history against the persisted DSA coordinates."""
    expected_tokens = case.batch_size * (case.seq_len if phase == "context" else 1)
    if batch.input_ids.numel() != expected_tokens:
        raise RuntimeError("native forward token count differs from the persisted case")
    seq_lens = batch.seq_lens.tolist()
    expected_length = case.seq_len + case.prefix_len
    if seq_lens != [expected_length] * case.batch_size:
        raise RuntimeError(f"native KV history {seq_lens} differs from persisted length {expected_length}")
    receipt = {"seq_lens": seq_lens}
    if phase == "context":
        prefixes = batch.extend_prefix_lens_cpu
        lengths = batch.extend_seq_lens_cpu
        if prefixes != [case.prefix_len] * case.batch_size or lengths != [case.seq_len] * case.batch_size:
            raise RuntimeError("native cached-prefix/extension lengths differ from the persisted case")
        receipt.update(extend_prefix_lens=prefixes, extend_seq_lens=lengths)
    return receipt


def local_tp_size(tp: int, nnodes: int, node_rank: int) -> int:
    """Match native one_batch.main's contiguous, equal per-node TP groups."""
    if nnodes < 1 or tp % nnodes or not 0 <= node_rank < nnodes:
        raise ValueError("native TP must divide evenly across valid node ranks")
    return tp // nnodes


def _native_attention(model, case):
    modules = [module for name, module in model.named_modules() if name.endswith("layers.0.self_attn")]
    if len(modules) != 1:
        raise RuntimeError("native Kimi K3.1 model did not build one attention observation boundary")
    attention = modules[0]
    if type(attention).__name__ != "KimiK3MLAAttention" or attention.indexer is None:
        raise RuntimeError("native model builder did not select Kimi Gated DSA")
    if not attention.use_output_gate or attention.num_local_heads != case.num_heads:
        raise RuntimeError("native gate or local TP head geometry differs from the case")
    return attention


@contextmanager
def _capture_decode_attention(case):
    import torch
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend

    # afcd DecodeCudaGraphRunner.capture_one_shape supplies the complete ShapeKey.
    # Its FullCudaGraphBackend.capture_one runs eager warmups before capture and
    # stores the resulting native CUDAGraph in _graphs[shape_key].
    captures = {}
    original = FullCudaGraphBackend.capture_one

    def capture(backend, shape_key, *args, **kwargs):
        if shape_key.size != case.batch_size:
            return original(backend, shape_key, *args, **kwargs)
        attention = _native_attention(backend._cuda_graph_runner.model_runner.model, case)
        starts, ends, sources = [], [], []

        def before(_module, _args):
            if torch.cuda.is_current_stream_capturing():
                native_backend = get_attn_backend()
                sources.append(
                    executed_kernel_source(
                        native_backend, native_backend.token_to_kv_pool, "generation", cuda_graph=True
                    )
                )
                event = torch.cuda.Event(enable_timing=True, external=True)
                event.record()
                starts.append(event)

        def after(_module, _args, _output):
            if torch.cuda.is_current_stream_capturing():
                event = torch.cuda.Event(enable_timing=True, external=True)
                event.record()
                ends.append(event)

        with attention.register_forward_pre_hook(before), attention.register_forward_hook(after):
            result = original(backend, shape_key, *args, **kwargs)
        if len(starts) != 1 or len(ends) != 1:
            raise RuntimeError("native decode graph did not capture the Kimi attention boundary exactly once")
        captures[backend._graphs[shape_key]] = (starts[0], ends[0], sources[0])
        return result

    FullCudaGraphBackend.capture_one = capture
    try:
        yield captures
    finally:
        FullCudaGraphBackend.capture_one = original


def _measure_decode_graph(cuda, runner, batch, captures):
    # afcd ModelRunner._forward_raw returns can_run_graph only after
    # DecodeCudaGraphRunner.execute dispatched backend.replay(_replay_graph_key).
    # Index by the captured graph itself so a different bucket, variant or
    # re-capture cannot inherit an earlier graph's timestamps.
    graph_runner = runner.decode_cuda_graph_runner
    if graph_runner is None or not captures:
        raise RuntimeError("native decode CUDA graph did not capture the requested Kimi attention bucket")
    outer_start = cuda.Event(enable_timing=True)
    outer_end = cuda.Event(enable_timing=True)
    samples = []
    timed_graph = None
    for iteration in range(13):
        outer_start.record()
        result = runner.forward(batch)
        outer_end.record()
        # Each replay overwrites the same external event nodes. Read them
        # before the next replay and reject stale timestamps outside this call.
        outer_end.synchronize()
        if not result.can_run_graph:
            raise RuntimeError("native Kimi decode did not replay a CUDA graph")
        key = graph_runner._replay_graph_key
        graph = graph_runner.backend._graphs[key]
        if key.size != batch.batch_size or graph not in captures:
            raise RuntimeError("native Kimi decode replay selected a different attention capture or padded bucket")
        if timed_graph is not None and timed_graph is not graph:
            raise RuntimeError("native Kimi decode selected different CUDA graphs across observations")
        timed_graph = graph
        start, end, source = captures[graph]
        lead = outer_start.elapsed_time(start)
        elapsed = start.elapsed_time(end)
        tail = end.elapsed_time(outer_end)
        span = outer_start.elapsed_time(outer_end)
        if not math.isfinite(span) or not all(0 <= value <= span for value in (lead, elapsed, tail)) or elapsed <= 0:
            raise RuntimeError("native Kimi attention timestamps are invalid or outside this graph replay")
        if iteration >= 3:
            samples.append(elapsed)
    return (
        samples,
        source,
        {
            "backend": type(graph_runner.backend).__name__,
            "capture_batch_size": key.size,
            "native_replays": 13,
            "warmups": 3,
            "timing": "native_cuda_graph_external_events_around_self_attn",
        },
    )


def _measure_eager(torch, attention, runner, batch):
    # KimiK3DecoderLayer._run_self_attn calls the Module normally. Events
    # observe that boundary without replacing its implementation or inputs.
    starts, ends = [], []

    def before(_module, _args):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        starts.append(event)

    def after(_module, _args, _output):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        ends.append(event)

    handles = [attention.register_forward_pre_hook(before), attention.register_forward_hook(after)]
    try:
        for _ in range(3):
            runner.forward(batch)
        torch.cuda.synchronize()
        starts.clear()
        ends.clear()
        for _ in range(10):
            runner.forward(batch)
        torch.cuda.synchronize()
        if len(starts) != 10 or len(ends) != 10:
            raise RuntimeError("native serving bypassed the declared attention measurement boundary")
        return [start.elapsed_time(end) for start, end in zip(starts, ends, strict=True)]
    finally:
        for handle in handles:
            handle.remove()


def _rank_main(local_rank, server_args, port_args, case_values, phase, output, first_gpu):
    import torch
    from sglang.benchmark.one_batch import _init_process_global_configs, load_model
    from sglang.srt.runtime_context import SpawnRanks, publish, spawn_world_rank

    case = ModuleCase(*case_values)
    # Pinned one_batch.main maps each node's local GPU ordinal separately from
    # its global TP rank. NVL systems expose four GPUs per physical host.
    local_size = local_tp_size(validate_case(case), server_args.nnodes, server_args.node_rank)
    rank = server_args.node_rank * local_size + local_rank
    gpu = first_gpu + local_rank
    torch.cuda.set_device(gpu)
    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(
            world_rank=spawn_world_rank(server_args, tp_rank=rank, pp_rank=0),
            gpu_id=gpu,
        ),
    )
    _init_process_global_configs()
    with _capture_decode_attention(case) if phase == "generation" else nullcontext() as captures:
        bench, _tokenizer = load_model(server_args, port_args, gpu, rank)
    runner = bench.torch_runner
    try:
        attention = _native_attention(runner.model, case)
        batch, history = _prepare_forward(bench, case, phase)
        batch_receipt = validate_forward_batch(batch, case, phase)
        with torch.inference_mode():
            if phase == "generation":
                samples, source, graph_receipt = _measure_decode_graph(torch.cuda, runner, batch, captures)
                batch_receipt["decode_cuda_graph"] = graph_receipt
            else:
                samples = _measure_eager(torch, attention, runner, batch)
                source = executed_kernel_source(runner.attn_backend, runner.token_to_kv_pool, phase)
        # Every rank executes, while the physical key is one local shard. Use
        # the slowest rank's local module duration; TP reduction stays outside.
        rank_observations = [None] * server_args.tp_size
        torch.distributed.all_gather_object(rank_observations, (source, samples))
        if any(rank_source != source for rank_source, _ in rank_observations):
            raise RuntimeError("native Kimi attention kernel sources differ across TP ranks")
        if rank == 0:
            rank_samples = [values for _, values in rank_observations]
            latency = max(statistics.median(values) for values in rank_samples)
            print(
                json.dumps(
                    {
                        "native_module": type(attention).__name__,
                        "native_indexer": type(attention.indexer).__name__,
                        "local_heads": attention.num_local_heads,
                        "output_gate": attention.use_output_gate,
                        "case": list(case),
                        "phase": phase,
                        "forward_batch": batch_receipt,
                        "history_preparation": history,
                        "kernel_source": source,
                        "observations": len(samples),
                        "per_rank_observations_ms": rank_samples,
                        "latency_ms": latency,
                    }
                ),
                flush=True,
            )
            log_perf(
                [perf_item(case, phase, latency)],
                "SGLang",
                RUNTIME_VERSION,
                torch.cuda.get_device_name(gpu),
                f"dsa_{phase}_module",
                source,
                output,
            )
    finally:
        torch.distributed.destroy_process_group()


def _check_capacity(case: ModuleCase, phase: str, cuda, first_gpu: int, local_size: int | None = None) -> None:
    """Refuse a proven non-fit before native model/pool allocation.

    MLAKVPool's packed latent (656 B) and DSA index-K (128 B + FP32
    scale) are replicated across TP. KimiK3MLAAttention also consumes a
    BF16 hidden-state tensor. These unavoidable buffers form a lower bound;
    weights/workspaces add memory and may still cause an observed OOM.
    Context prefixes and decode history use bounded native continuations, not a monolithic
    full-history activation (see _prepare_forward/_extend_history).
    """
    history = case.seq_len + case.prefix_len
    cache_bytes = case.batch_size * (history + 64) * (656 + 128 + 4)
    history_tokens = case.batch_size * (case.prefix_len if phase == "context" else case.seq_len - 1)
    history_forward_tokens = min(history_tokens, max(HISTORY_CHUNK_TOKENS, case.batch_size))
    forward_tokens = max(case.batch_size * (case.seq_len if phase == "context" else 1), history_forward_tokens)
    required = cache_bytes + forward_tokens * 7168 * 2
    for gpu in range(first_gpu, first_gpu + (validate_case(case) if local_size is None else local_size)):
        free, _total = cuda.mem_get_info(gpu)
        if required > free:
            raise RuntimeError(
                f"FIXME(kernel-limit): does not fit: native KV and hidden-state buffers require at least "
                f"{required} bytes on cuda:{gpu}, only {free} bytes free"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--phase", choices=("context", "generation"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument("--dist-init-addr")
    parser.add_argument("--sm", type=int, choices=(90, 100, 103), help="expected physical CUDA compute capability")
    parser.add_argument("--publication-lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    case = ModuleCase(*json.loads(args.case))
    tp = validate_case(case, args.phase)
    local_size = local_tp_size(tp, args.nnodes, args.node_rank)
    if args.nnodes > 1 and not args.dist_init_addr:
        raise ValueError("multi-node collection requires the same --dist-init-addr on every node")
    topology = (args.nnodes, args.node_rank, args.dist_init_addr)
    if args.node_rank != 0 and args.publication_lock_fd is None:
        with tempfile.TemporaryDirectory(prefix="kimi-k31-follower-") as directory:
            stage = Path(directory, Path(args.output).name)
            _run_native_case(case, args.device, stage, expected_sm=args.sm, phase=args.phase, topology=topology)
        return
    output = Path(args.output).resolve()
    with native_publication_lock(output, args.publication_lock_fd):
        if args.publication_lock_fd is not None:
            _collect_native(args, case, tp, local_size)
            return
        if output.with_name(f".{output.name}.pending").exists():
            raise RuntimeError(
                f"Pending native publication for {output}. Resume the full-node job or use a separate output."
            )
        if Path(f"{output}.lock").exists():
            raise RuntimeError(f"Native output already has a writer lock: {output}")
        with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}.stage-") as directory:
            stage = Path(directory, output.name)
            if output.exists():
                shutil.copyfile(output, stage)
            # Supervise the private stage too: a stalled TP join must release
            # the public output lock without publishing any of the attempt.
            _run_native_case(case, args.device, stage, expected_sm=args.sm, phase=args.phase, topology=topology)
            if collector_retained_path(output).exists():
                from collector.collect import _atomic_write_bytes

                _atomic_write_bytes(output, stage.read_bytes())
            else:
                os.replace(stage, output)


def _check_device_sm(cuda, first_gpu, count, expected_sm):
    for gpu in range(first_gpu, first_gpu + count):
        major, minor = cuda.get_device_capability(gpu)
        actual = major * 10 + minor
        if actual != expected_sm:
            raise RuntimeError(f"cuda:{gpu} has SM{actual}, expected SM{expected_sm}")


def _collect_native(args, case, tp, local_size):
    os.environ.pop(SKIP_SOFTMAX_ENV, None)
    os.environ.update(NATIVE_ENV)
    _assert_runtime()
    import torch
    from huggingface_hub import hf_hub_download
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.server_args import PortArgs, ServerArgs

    first_gpu = int(args.device.rsplit(":", 1)[-1])
    if first_gpu < 0 or first_gpu + local_size > torch.cuda.device_count():
        raise RuntimeError(
            f"FIXME(kernel-limit): does not fit: native TP{tp} across {args.nnodes} nodes "
            f"requires {local_size} available GPUs per node"
        )
    major, minor = torch.cuda.get_device_capability(first_gpu)
    expected_sm = args.sm if args.sm is not None else major * 10 + minor
    if expected_sm not in (90, 100, 103):
        raise ValueError(f"native K3.1 collection requires a qualified GPU, got SM{expected_sm}")
    _check_device_sm(torch.cuda, first_gpu, local_size, expected_sm)
    _check_capacity(case, args.phase, torch.cuda, first_gpu, local_size)
    config_path = hf_hub_download(MODEL, "config.json", revision=MODEL_REVISION)
    config = single_layer_config(json.loads(Path(config_path).read_text()))
    # Fetch each dependency by immutable revision. Enumerating a snapshot
    # can require Hub access even when every required file is cached.
    for filename in TOKENIZER_FILES:
        hf_hub_download(MODEL, filename, revision=MODEL_REVISION)
    tokenizer_path = str(Path(config_path).parent)
    with tempfile.TemporaryDirectory(prefix="kimi-k31-native-") as directory:
        Path(directory, "config.json").write_text(json.dumps(config))
        full_length = case.seq_len + case.prefix_len
        # Native allocation includes the complete history, never top-k alone.
        total_tokens = case.batch_size * (full_length + 64)
        server_args = ServerArgs(
            model_path=directory,
            tokenizer_path=tokenizer_path,
            load_format="dummy",
            dtype="bfloat16",
            tp_size=tp,
            nnodes=args.nnodes,
            node_rank=args.node_rank,
            dist_init_addr=args.dist_init_addr,
            trust_remote_code=True,
            disable_radix_cache=True,
            disable_cuda_graph=args.phase == "context",
            disable_prefill_cuda_graph=True,
            disable_overlap_schedule=True,
            max_running_requests=max(2 * case.batch_size, 8),
            max_total_tokens=total_tokens,
            chunked_prefill_size=max(16384, case.batch_size * full_length),
            context_length=max(full_length, 4096),
            mem_fraction_static=0.8,
            kv_cache_dtype="fp8_e4m3",
        )
        server_args.resolve_once()
        _set_envs_and_config(server_args)
        # Allocate the rendezvous port once before spawning, as one_batch.main
        # does. Workers never recheck an already-started shared port.
        ports = PortArgs.init_new(server_args)
        torch.multiprocessing.spawn(
            _rank_main,
            args=(server_args, ports, list(case), args.phase, args.output, first_gpu),
            nprocs=local_size,
            join=True,
        )


if __name__ == "__main__":
    main()
