# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay inputs and silicon rows for InferenceX AgentX points kept as raw evidence in the private cache.

``ai-dynamo/aisim-infx-cache`` holds, per point, the REST request timeline and a ``workload-manifest.json``
(schema ``aisim.inferencex-agentx-workload/v1``) next to a ``manifest.json`` that lists and pins every file. This
module reads them at one immutable HF revision, verifies every byte it uses, and derives:

* the replay configuration (aggregated SGLang, seeded lane snapshots, live warmup, continuous profile), from the
  settings the worker resolved at startup rather than from the requested recipe;
* the silicon per-request rows, keyed like the replay's request IDs, so the existing scorer matches them.

Nothing here contacts InferenceX or GitHub. A point with a recorded setting that has a replay meaning the replay cannot
represent fails with an explicit error; every other recorded setting that no mapping consumes is listed under
``not_modeled`` in the result, never dropped silently.
"""

import argparse
import gzip
import hashlib
import json
import math
import random
import re
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.e2e_accuracy.agentx_contract import canonical, native_completion_qualified, score
from scripts.e2e_accuracy.agentx_inputs import checked
from scripts.e2e_accuracy.agentx_metrics import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    REQUEST_METRICS,
    request_metrics,
    scored_pairs,
    warmup_metrics,
    warmup_requests,
)
from scripts.e2e_accuracy.agentx_predict import probe_path

CACHE_REPO = "ai-dynamo/aisim-infx-cache"
BASE = "data/e2e/inferencex-agentic"
MODEL_DIR = "qwen3.8next"
RAW_SCHEMA = "aisim.inferencex-agentic-raw/v1"
WORKLOAD_SCHEMA = "aisim.inferencex-agentx-workload/v1"
RESULT_SCHEMA = "aisim.inferencex-agentx-point-result/draft"
CORPUS_FILE = "corpus/traces.jsonl"  # the replay derives play namespaces from this file name and each play's line index
WEKA_BLOCK_SIZE = 64
LOGGED_ACCEPTANCE_TOLERANCE = 0.05  # accept length; the 26 recorded points agree within 0.003
CANCEL_DRAIN_SECONDS = 10
HARDWARE = {"h200": "h200_sxm", "b200": "b200_sxm", "b300": "b300_sxm", "gb300": "gb300"}
# Resolved server settings the configuration builder reads or validates. Every other resolved setting is reported as
# not modeled.
CONSUMED_ARGS = frozenset(
    {
        "tp_size",
        "ep_size",
        "dp_size",
        "pp_size",
        "page_size",
        "chunked_prefill_size",
        "max_running_requests",
        "context_length",
        "model_path",
        "disable_radix_cache",
        "enable_hierarchical_cache",
        "kv_cache_dtype",
        "hicache_size",
        "hicache_ratio",
        "hicache_write_policy",
        "hicache_storage_backend",
        "enable_dp_attention",
        "speculative_algorithm",
        "speculative_num_steps",
        "speculative_eagle_topk",
        "speculative_num_draft_tokens",
    }
)
# The dtype the worker allocated its KV pools with (torch name) -> the engine's KV precision. Only these are mapped.
KV_DTYPE_MODES = {"bfloat16": "bfloat16", "float8_e4m3fn": "fp8"}
KV_ARG_DTYPES = {"bfloat16": "bfloat16", "fp8_e4m3": "float8_e4m3fn"}
HICACHE_WRITE_POLICIES = frozenset({"write_through", "write_through_selective", "write_back"})
# The worker's host pools (KV, Mamba state, indexer) must add up to the configured host size within this fraction.
HICACHE_SIZE_TOLERANCE = 0.02
HICACHE_POOL_FIELDS = ("host_kv_pool_tokens", "host_mamba_state_slots", "host_indexer_pages")
HICACHE_POOL_GB_FIELDS = ("host_kv_pool_gb", "host_mamba_gb", "host_indexer_gb")
FETCH_RECORD = "fetch-record.json"
FETCH_SCHEMA = "aisim.inferencex-agentic-fetch/v1"
SHA40 = re.compile(r"[0-9a-f]{40}")
SHA64 = re.compile(r"[0-9a-f]{64}")
NAMESPACE = re.compile(r"weka:[0-9a-f]{16}")
POINT_ID = re.compile(r"[0-9]{1,12}")
STARTUP_FIELDS = (
    "max_total_num_tokens_per_rank",
    "chunked_prefill_size",
    "max_prefill_tokens",
    "max_running_requests",
    "context_len",
)
REQUIRED_ARGS = (
    "tp_size",
    "ep_size",
    "dp_size",
    "pp_size",
    "page_size",
    "chunked_prefill_size",
    "max_running_requests",
    "disable_radix_cache",
    "enable_hierarchical_cache",
    "kv_cache_dtype",
    "enable_dp_attention",
    "speculative_algorithm",
)


def read(path):
    return json.loads(Path(path).read_bytes())


def positive_int(value):
    return type(value) is int and value > 0


def positive_number(value):
    return type(value) in {int, float} and math.isfinite(value) and value > 0


def relative(name):
    parts = name.split("/") if isinstance(name, str) else [""]
    if not name or name.startswith("/") or "\\" in name or any(part in {"", ".", ".."} for part in parts):
        raise ValueError("Unsafe cache path")
    return name


def validate_manifest(document):
    """The path-to-entry map of a cache manifest; every consumed file is checked against it before use."""
    if document.get("schema") != RAW_SCHEMA:
        raise ValueError("Unsupported cache manifest schema")
    corpus = document.get("pins", {}).get("corpus")
    if (
        not isinstance(corpus, dict)
        or not all(isinstance(corpus.get(k), str) and corpus[k] for k in ("repository", "filename"))
        or not SHA40.fullmatch(str(corpus.get("revision")))
        or not SHA64.fullmatch(str(corpus.get("sha256")))
    ):
        raise ValueError("Unpinned replay corpus")
    entries = {}
    for entry in document.get("files", []):
        name = relative(entry.get("path"))
        if name in entries or not SHA64.fullmatch(str(entry.get("sha256"))) or type(entry.get("bytes")) is not int:
            raise ValueError("Invalid or duplicate cache manifest entry")
        entries[name] = entry
    if not entries:
        raise ValueError("Empty cache manifest")
    return entries


def point_files(point_id):
    if not POINT_ID.fullmatch(str(point_id)):
        raise ValueError("Invalid benchmark ID")
    return f"points/{point_id}/workload-manifest.json", f"points/{point_id}/request-timeline.json"


def local(root, model_dir, name):
    return Path(root) / BASE / model_dir / relative(name)


def verified(root, entries, model_dir, name):
    """The local file for a manifest entry, after its size and sha256 match the pinned values."""
    if name not in entries:
        raise ValueError(f"Not listed in the cache manifest: {name}")
    entry = entries[name]
    return checked(
        Path(root), {"path": f"{BASE}/{model_dir}/{name}", "sha256": entry["sha256"], "bytes": entry["bytes"]}
    )


def verify_corpus(root, pins):
    """The pinned corpus at ``root/corpus/traces.jsonl``: its sha256 and the reviewed block size."""
    target = Path(root) / CORPUS_FILE
    if not target.is_file():
        raise ValueError("The replay corpus is missing; fetch it before building or running a point")
    with target.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != pins["corpus"]["sha256"]:
            raise ValueError("Replay corpus checksum differs from the pin")
    with target.open("rb") as stream:
        if json.loads(stream.readline()).get("block_size") != WEKA_BLOCK_SIZE:
            raise ValueError("Replay corpus block size differs from the reviewed policy")


def fetch(revision, output, points, *, model_dir=MODEL_DIR, download=None, corpus=True):
    """Download the manifest, the named points and the pinned corpus at one immutable HF revision."""
    if not SHA40.fullmatch(str(revision)):
        raise ValueError("Cache points require an immutable HF commit")
    if download is None:
        from huggingface_hub import hf_hub_download

        def download(repo, name, rev):
            return Path(hf_hub_download(repo, name, repo_type="dataset", revision=rev))

    output = Path(output)

    def place(repo, name, rev, target):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(download(repo, name, rev), target)
        return target

    manifest_path = place(
        CACHE_REPO, f"{BASE}/{model_dir}/manifest.json", revision, local(output, model_dir, "manifest.json")
    )
    document = read(manifest_path)
    entries = validate_manifest(document)
    for point_id in points:
        for name in point_files(point_id):
            if name not in entries:
                raise ValueError(f"Not listed in the cache manifest: {name}")
            place(CACHE_REPO, f"{BASE}/{model_dir}/{name}", revision, local(output, model_dir, name))
            verified(output, entries, model_dir, name)
    if corpus:
        pinned = document["pins"]["corpus"]
        target = place(pinned["repository"], pinned["filename"], pinned["revision"], output / CORPUS_FILE)
        try:
            verify_corpus(output, document["pins"])
        except ValueError:
            target.unlink()
            raise
    manifest_bytes = manifest_path.read_bytes()
    local(output, model_dir, FETCH_RECORD).write_bytes(
        canonical(
            {
                "schema": FETCH_SCHEMA,
                "repository": CACHE_REPO,
                "revision": revision,
                "model_dir": model_dir,
                "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                "points": [str(point_id) for point_id in points],
            }
        )
    )
    return document


def validate_workload(workload, document, point_id):
    if workload.get("schema") != WORKLOAD_SCHEMA:
        raise ValueError("Unsupported workload manifest schema")
    point = workload["point"]
    if (
        str(point.get("id")) != str(point_id)
        or point.get("framework") != "sglang"
        or point.get("hardware") not in HARDWARE
    ):
        raise ValueError("Workload manifest identity differs from the requested point")
    pinned = document["pins"]["corpus"]
    corpus = workload["corpus"]
    if any(corpus.get(k) != pinned[k] for k in ("repository", "revision", "filename", "sha256")):
        raise ValueError("Workload corpus differs from the cache pin")
    profile, lanes, plays = workload["profile"], workload["lanes"], workload["plays"]
    if (
        not all(positive_number(profile.get(k)) for k in ("duration_seconds", "grace_period_seconds"))
        or not all(
            type(profile.get(k)) in {int, float} and profile[k] >= 0
            for k in ("system_idle_gap_cap_seconds", "trace_idle_gap_cap_seconds")
        )
        or type(profile.get("random_seed")) is not int
        or workload["harness"].get("random_seed") != profile["random_seed"]
    ):
        raise ValueError("Invalid profile phase settings")
    if (
        not isinstance(lanes, list)
        or len(lanes) != profile.get("concurrency")
        or len(lanes) != point.get("conc")
        or [lane.get("lane") for lane in lanes] != list(range(len(lanes)))
        or workload.get("lanes_in_corpus_order") is not True
    ):
        raise ValueError("Lane selections differ from the measured concurrency or are not in corpus order")
    for lane in lanes:
        play = plays.get(lane["trace_id"])
        if (
            play is None
            or play["namespace"] != lane["namespace"]
            or play["corpus_index"] != lane["corpus_index"]
            or not NAMESPACE.fullmatch(lane["namespace"])
            or type(lane["corpus_index"]) is not int
            or not positive_number(lane["t_star_ms"])
        ):
            raise ValueError("Invalid lane selection")
    if workload.get("corpus_cursor") != max(lane["corpus_index"] for lane in lanes) + 1:
        raise ValueError("Corpus cursor differs from the lane selections")
    if len({lane["corpus_index"] for lane in lanes}) != len(lanes):
        raise ValueError("Duplicate lane selections")
    if any(not NAMESPACE.fullmatch(play["namespace"]) for play in plays.values()) or len(
        {play["namespace"] for play in plays.values()}
    ) != len(plays):
        raise ValueError("Invalid play namespaces")
    kv = workload["kv"]
    if not positive_int(kv.get("pool_tokens_per_rank")) or kv.get("rest_equals_per_rank_times_tp") is not True:
        raise ValueError("KV pool size is not consistent between the worker log and the server metrics")
    effective = workload["server"]["effective"]
    args = effective["server_args"]
    startup = effective.get("startup")
    if (
        any(name not in args for name in REQUIRED_ARGS)
        or not isinstance(startup, dict)
        or any(not positive_int(startup.get(name)) for name in STARTUP_FIELDS)
    ):
        raise ValueError("Resolved server settings are incomplete")
    if (
        startup["chunked_prefill_size"] != args["chunked_prefill_size"]
        or startup["max_running_requests"] != args["max_running_requests"]
        or startup["max_total_num_tokens_per_rank"] != kv["pool_tokens_per_rank"]
        or (args.get("context_length") is not None and args["context_length"] != startup["context_len"])
    ):
        raise ValueError("Resolved server settings disagree with the worker startup record")
    if type(args["disable_radix_cache"]) is not bool:
        raise ValueError("Resolved disable_radix_cache must be a Boolean")
    validate_kv_dtype(args, effective.get("kv_cache"))
    validate_hicache(args, effective.get("hicache"))
    validate_provenance(workload)


def validate_kv_dtype(args, kv_cache):
    """The KV pool dtype the worker allocated (``auto`` is resolved by the engine), which must be mapped and agree."""
    dtype = kv_cache.get("allocated_dtype") if isinstance(kv_cache, dict) else None
    if dtype not in KV_DTYPE_MODES:
        raise ValueError("The KV pool dtype the worker allocated is missing or not mapped")
    requested = args.get("kv_cache_dtype")
    if requested != "auto" and KV_ARG_DTYPES.get(requested) != dtype:
        raise ValueError("The resolved kv_cache_dtype disagrees with the KV pool dtype the worker allocated")


def validate_hicache(args, pools):
    """The worker's HiCache host pools, which must be recorded exactly when HiCache is on and add up to its size."""
    if not args["enable_hierarchical_cache"]:
        if pools is not None:
            raise ValueError("HiCache host pools are recorded for a point without HiCache")
        return
    if (
        not isinstance(pools, dict)
        or any(not positive_int(pools.get(name)) for name in HICACHE_POOL_FIELDS)
        or any(not positive_number(pools.get(name)) for name in HICACHE_POOL_GB_FIELDS)
    ):
        raise ValueError("HiCache host pools are not recorded")
    size = args.get("hicache_size")
    total = sum(pools[name] for name in HICACHE_POOL_GB_FIELDS)
    if not positive_number(size) or abs(total - size) > size * HICACHE_SIZE_TOLERANCE:
        # The worker splits the configured host size across the pools; a gap means a host size set by ratio or a
        # log from another run.
        raise ValueError("HiCache host pools disagree with the configured host size")


def validate_provenance(workload):
    """Optional report blocks: a runtime caveat, and the acceptance provenance, which must agree with the server."""
    caveat = workload.get("runtime_caveat")
    if caveat is not None and (
        not isinstance(caveat, dict)
        or not all(
            isinstance(caveat.get(k), str) and caveat[k] for k in ("reference_runtime", "measured_runtime", "source")
        )
        or not isinstance(caveat.get("reasons"), list)
        or not caveat["reasons"]
        or not all(isinstance(reason, str) and reason for reason in caveat["reasons"])
    ):
        raise ValueError("Invalid runtime caveat")
    acceptance = workload.get("acceptance")
    server = workload["server"]
    if acceptance is not None and (
        not isinstance(acceptance, dict)
        or not positive_number(acceptance.get("pinned_length"))
        or acceptance["pinned_length"] != server.get("simulated_acceptance_length")
        or acceptance.get("method") != (server.get("env_sglang") or {}).get("SGLANG_SIMULATE_ACC_METHOD")
    ):
        raise ValueError("Acceptance provenance disagrees with the pinned server settings")
    logged = (acceptance or {}).get("logged")
    if logged is not None and (
        not isinstance(logged, dict)
        or not positive_number(logged.get("mean_accept_len"))
        or abs(logged["mean_accept_len"] - acceptance["pinned_length"]) > LOGGED_ACCEPTANCE_TOLERANCE
    ):
        # The worker's log must agree with the pinned length; a gap means a stale pin or no simulation.
        raise ValueError("Acceptance provenance disagrees with the accept length the worker logged")


def load_point(root, point_id, *, model_dir=MODEL_DIR):
    """Verified workload manifest and request timeline of one point."""
    manifest_path = local(root, model_dir, "manifest.json")
    document = read(manifest_path)
    entries = validate_manifest(document)
    record_path = local(root, model_dir, FETCH_RECORD)
    if not record_path.is_file():
        raise ValueError("No fetch record; load only a root written by fetch")
    record = read(record_path)
    manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if (
        record.get("schema") != FETCH_SCHEMA
        or record.get("repository") != CACHE_REPO
        or not SHA40.fullmatch(str(record.get("revision")))
        or record.get("manifest_sha256") != manifest_sha256
    ):
        raise ValueError("The cache manifest differs from the fetch record")
    workload_name, timeline_name = point_files(point_id)
    workload = read(verified(root, entries, model_dir, workload_name))
    validate_workload(workload, document, point_id)
    raw = verified(root, entries, model_dir, timeline_name).read_bytes()
    timeline = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    if not isinstance(timeline.get("requests"), list):
        raise ValueError("Invalid request timeline")
    pins = {
        **document["pins"],
        "cache": {"repository": CACHE_REPO, "revision": record["revision"], "manifest_sha256": manifest_sha256},
    }
    return {"workload": workload, "timeline": timeline["requests"], "pins": pins}


def silicon_observations(point):
    """Per-request silicon rows in the shape the scorer reads, keyed like the replay's request IDs."""
    plays = point["workload"]["plays"]
    rows = []
    for request in point["timeline"]:
        play = plays.get(request.get("srcTrace"))
        phase = {"profiling": "profile", "warmup": "preparation"}.get(request.get("phase"))
        if play is None or phase is None or type(request.get("srcOuter")) is not int:
            raise ValueError("Timeline request outside the manifest's plays or phases")
        key = f"{play['namespace']}:request:outer:{request['srcOuter']}"
        if request.get("srcInner") is not None:
            key += f":inner:{request['srcInner']}"
        ttft = request.get("ttftMs")
        status, failure = "completed", None
        if request.get("cancelled"):
            status, failure = "cancelled", "measurement_cancelled"
        elif type(ttft) not in {int, float} or not math.isfinite(ttft):
            status, failure = "failed", "measurement_metrics_unavailable"
        rows.append(
            {
                "key": key,
                "phase": phase,
                "status": status,
                "failure_reason": failure,
                "input_length": request.get("isl"),
                "output_length": request.get("osl"),
                "ttft_ms": ttft if status == "completed" else None,
                "tpot_ms": request.get("tpotMs") if status == "completed" else None,
                "start_ms": request["start"] / 1e6 if type(request.get("start")) in {int, float} else None,
                "end_ms": request["end"] / 1e6 if type(request.get("end")) in {int, float} else None,
                "cached_tokens": None,
            }
        )
    return rows


def not_modeled(workload):
    """Resolved server settings no mapping consumes, with their values, for the report."""
    effective = workload["server"]["effective"]
    result = {name: value for name, value in sorted(effective["server_args"].items()) if name not in CONSUMED_ARGS}
    pools = effective.get("hicache")
    if pools is not None:
        # The replay models the host KV pool only; the other pools and the transfer path use replay defaults.
        # A host prefix is restorable only up to a node that still has a Mamba state, so the slots can cap host reuse
        # below the KV pool's capacity.
        result["hicache_host_mamba_state_slots"] = {
            "slots": pools["host_mamba_state_slots"],
            "host_kv_tokens_per_slot": round(pools["host_kv_pool_tokens"] / pools["host_mamba_state_slots"]),
            "note": "not modeled; may cap host prefix reuse below the host KV pool",
        }
        result["hicache_host_indexer_pages"] = pools["host_indexer_pages"]
        result["hicache_transfer"] = (
            "replay default bandwidth and latency (page bytes = measured host KV and indexer bytes per token, "
            "without the Mamba-state bytes the benchmark also moved); the benchmark's io backend is not modeled"
        )
    return result


def same_number(recorded, expected):
    """Whether an environment value written as text or a number equals a pinned number."""
    try:
        return float(recorded) == float(expected)
    except (TypeError, ValueError):
        return False


def hicache_config(args, pools, block):
    """``(kv_cache.hicache, kv_cache.bytes_per_token)`` from the host pools the worker allocated.

    The capacity is the KV pool's token count, not a recomputed size; the page byte size estimates bytes per token
    from the logged sizes of the KV and indexer pools that move with a page.
    """
    policy = args.get("hicache_write_policy")
    if (
        args["tp_size"] != 1
        or args.get("hicache_storage_backend") is not None
        or args["disable_radix_cache"]
        or policy not in HICACHE_WRITE_POLICIES
    ):
        # Several ranks' host pool sizing, external storage and a missing radix cache are not mapped.
        raise ValueError(
            "Unsupported HiCache: only one rank without external storage, with the radix cache and a known write "
            "policy is mapped"
        )
    tokens = pools["host_kv_pool_tokens"]
    if tokens % block:
        raise ValueError("The HiCache host KV pool is not a whole number of pages")
    if pools["host_indexer_pages"] * block != tokens:
        # The bytes per token below divide the indexer pool by the KV pool's tokens, which holds only when both pools
        # cover the same pages (they do on every recorded point: the worker pages the indexer one to one with the KV).
        raise ValueError("The HiCache indexer pool does not cover the same pages as the host KV pool")
    # The worker's host pool holds the packed target and draft layers; its bytes per token estimates transferred page
    # geometry (the model-derived value would count other layers and a precision the worker did not use).
    # A page moves the KV and the QSA indexer key pools together (the Mamba-state pool is separate). The sizes are
    # logged in GB to two decimals; smaller pools therefore have greater bytes-per-token uncertainty.
    bytes_per_token = round((pools["host_kv_pool_gb"] + pools["host_indexer_gb"]) * 1e9 / tokens)
    if bytes_per_token < 1:
        raise ValueError("The HiCache host KV pool holds less than one byte per token")
    return {"num_host_blocks": tokens // block, "write_policy": policy}, bytes_per_token


def replay_config(
    point,
    *,
    corpus_path,
    database_version,
    model=None,
    op_data_probe=None,
    engine_overrides=None,
    serving_host_cpu=None,
):
    """Replay configuration from the point's resolved settings; raises for what the replay cannot represent.

    ``engine_overrides`` adds engine fields the manifests do not carry (kernel lanes, host CPU costs); it may not
    replace a field this mapping sets. ``serving_host_cpu`` is the CPU model of the serving host as the host-cost
    entries name it: the prediction process then looks the queued tokenizer and unqueued request-path costs up in the
    pinned host-cost dataset instead of taking explicit ``engine.tokenization`` values.
    """
    if serving_host_cpu is not None and (not isinstance(serving_host_cpu, str) or not serving_host_cpu.strip()):
        raise ValueError("serving_host_cpu must be a non-empty CPU model string")
    serving_host_cpu = None if serving_host_cpu is None else serving_host_cpu.strip()
    workload = point["workload"]
    identity, server = workload["point"], workload["server"]
    args = server["effective"]["server_args"]
    tensor, expert = args["tp_size"], args["ep_size"]
    if (
        any(type(args[k]) is not int for k in ("tp_size", "ep_size", "dp_size", "pp_size"))
        or args["dp_size"] != 1
        or args["pp_size"] != 1
        or args["enable_dp_attention"]
        or tensor < 1
        or expert < 1
        or tensor % expert
    ):
        raise ValueError("Unsupported parallelism: only tensor and expert parallelism are mapped")
    block = args["page_size"]
    if not positive_int(block):
        raise ValueError("Invalid KV page size")
    model = model or args.get("model_path") or server.get("model_repo") or server["args"].get("served-model-name")
    if not model:
        raise ValueError("The served model identity is not recorded; pass it explicitly")
    hicache = bytes_per_token = None
    if args["enable_hierarchical_cache"]:
        hicache, bytes_per_token = hicache_config(args, server["effective"].get("hicache"), block)
    context_length = server["effective"]["startup"]["context_len"]
    if args.get("context_length") is not None and args["context_length"] != context_length:
        raise ValueError("Resolved context_length disagrees with the worker startup record")
    algorithm = args["speculative_algorithm"]
    engine = {
        "mode": "aggregated",
        "backend": "sglang",
        "backend_version": database_version,
        "model": model,
        "hardware": HARDWARE[identity["hardware"]],
        "systems_paths": ["default"],
        "database_mode": "SILICON",
        "estimation_mode": "op_level",
        "fallback_policy": "deny",
        "estimator_config": {"correction": {"enabled": False}},
        "context_length": context_length,
        # The silicon's KV precision is explicit: AISim would otherwise infer FP8 for every quantized checkpoint.
        "kvcache_quant_mode": KV_DTYPE_MODES[server["effective"]["kv_cache"]["allocated_dtype"]],
        "nextn": 0,
    }
    if algorithm is not None:
        depth = args["speculative_num_steps"]
        length = server.get("simulated_acceptance_length")
        if (
            algorithm != "EAGLE"
            or args["speculative_eagle_topk"] != 1
            or type(depth) is not int
            or depth < 1
            or args["speculative_num_draft_tokens"] != depth + 1
        ):
            raise ValueError("Unsupported speculative decoding: only a top-1 chain of NEXTN/EAGLE drafts is mapped")
        # The benchmark pins the accepted length (accepted drafts plus the bonus token) with simulated acceptance.
        if type(length) not in {int, float} or not math.isfinite(length) or not 1 <= length <= depth + 1:
            raise ValueError("Missing or invalid pinned speculative acceptance length")
        env = server.get("env_sglang") or {}
        if env.get("SGLANG_SIMULATE_ACC_METHOD") != "match-expected" or not same_number(
            env.get("SGLANG_SIMULATE_ACC_LEN"), length
        ):
            # Only the match-expected simulation makes the pinned length the mean accepted length.
            raise ValueError("Speculative acceptance is not a match-expected simulation of the pinned length")
        engine.update(nextn=depth, nextn_accepted=round(length - 1, 9))
    parallel = {
        "tensor": tensor,
        "moe_tensor": tensor // expert,
        "moe_expert": expert,
        "attention_data": 1,
        "replicas": 1,
    }
    kv_cache = {
        "block_size": block,
        "prefix_caching": not args["disable_radix_cache"],
        "capacity": {"type": "fixed", "blocks": workload["kv"]["pool_tokens_per_rank"] // block},
    }
    if hicache is not None:
        kv_cache.update(hicache=hicache, bytes_per_token=bytes_per_token)
    engine["workers"] = {
        "aggregated": {
            "parallelism": parallel,
            "timing": {"type": "default"},
            "kv_cache": kv_cache,
            "scheduler": {
                "max_batched_tokens": args["chunked_prefill_size"],
                "max_sequences": args["max_running_requests"],
            },
        }
    }
    profile = workload["profile"]
    selections = [
        {"source_play_id": f"{lane['namespace']}:play:{lane['trace_id']}", "t_star_ms": lane["t_star_ms"]}
        for lane in workload["lanes"]
    ]
    for name, value in (engine_overrides or {}).items():
        if name in engine:
            raise ValueError(f"The engine override {name!r} would replace a setting the point's manifest sets")
        engine[name] = value
    if op_data_probe is not None:
        probe_path(op_data_probe, database_version, engine["hardware"])
    host = {} if serving_host_cpu is None else {"serving_host_cpu": serving_host_cpu}
    return {
        **host,
        "engine": engine,
        "traffic": {
            "source": {
                "type": "trace",
                "paths": [str(Path(corpus_path).resolve())],
                "format": "weka",
                "client": "agentx",
                "block_size": WEKA_BLOCK_SIZE,
                "nested_timestamp_basis": "absolute",
            },
            "load": {
                "type": "trace_timestamps",
                "agentic_lanes": len(selections),
                "agentic_warmup": True,
                "agentic_warmup_policy": "live_trajectory_v1",
                "agentic_snapshot": {
                    "seed": profile["random_seed"],
                    "corpus_cursor": workload["corpus_cursor"],
                    "initial_selections": selections,
                },
                "agentic_profile": {
                    "duration_seconds": profile["duration_seconds"],
                    "global_idle_cap_seconds": profile["system_idle_gap_cap_seconds"],
                    "tree_idle_cap_seconds": profile["trace_idle_gap_cap_seconds"],
                    "response_grace_seconds": profile["grace_period_seconds"],
                    "cancel_drain_seconds": CANCEL_DRAIN_SECONDS,
                },
            },
        },
        "prediction_database_version": database_version,
        "op_data_probe": op_data_probe,
    }


def observed_output_changes(point):
    """Substitution rows giving each request the silicon completed its observed output length.

    The replay then generates what the silicon generated, so whole agent sessions (main chain, subagents and tool
    calls) are compared, as the AgentX accuracy pipeline does with its observed-output overrides. Cancelled and failed
    requests, and a request observed twice with different lengths, keep the recorded length. A play's opening request
    is split into its own preamble session by the replay when its output length exceeds 64 tokens, so an observed
    length on the other side of that threshold also changes the session structure, as in the AgentX pipeline.
    """
    changes, conflicts = {}, set()
    for request, observation in zip(point["timeline"], silicon_observations(point), strict=True):
        output = request.get("osl")
        if observation["status"] != "completed" or type(output) is not int or output < 1:
            continue
        key = (request["srcTrace"], request["srcOuter"], request.get("srcInner"))
        if changes.setdefault(key, output) != output:
            conflicts.add(key)
    # A request observed twice with different lengths is ambiguous (the scorer leaves it unmatched too): it keeps the
    # recorded length.
    return [
        {"play": play, "outer": outer, "inner": inner, "output": output}
        for (play, outer, inner), output in sorted(
            changes.items(), key=lambda item: (item[0][0], item[0][1], -1 if item[0][2] is None else item[0][2])
        )
        if (play, outer, inner) not in conflicts
    ]


def per_request_errors(pairs):
    """Unsigned per-request error (APE, percent) with its standard error, per metric over the matched requests.

    Silicon TPOT under 1 ms is burst delivery and is excluded and counted, as in ``request_metrics``. The standard
    error is the sample standard deviation over sqrt(n). The bootstrap standard error is the spread of the mean over
    resampled errors (the seed and resample count of ``request_metrics``, deterministic). Both are None below two
    requests.
    """
    generator = random.Random(BOOTSTRAP_SEED)
    result = {}
    for metric in REQUEST_METRICS:
        rows, excluded = scored_pairs(pairs, metric)
        errors = sorted(abs(predicted / silicon - 1) * 100 for silicon, predicted in rows)
        mean = sum(errors) / len(errors) if errors else None
        spread = (
            math.sqrt(sum((error - mean) ** 2 for error in errors) / (len(errors) - 1)) if len(errors) > 1 else None
        )
        middle = len(errors) // 2
        median = (
            None if not errors else (errors[middle] if len(errors) % 2 else (errors[middle - 1] + errors[middle]) / 2)
        )
        bootstrap = (
            None
            if len(errors) < 2
            else statistics.stdev(
                math.fsum(generator.choices(errors, k=len(errors))) / len(errors) for _ in range(BOOTSTRAP_RESAMPLES)
            )
        )
        result[metric] = {
            "n": len(errors),
            "excluded": excluded,
            "mean_ape": mean,
            "se": None if spread is None else spread / math.sqrt(len(errors)),
            "bootstrap_se": bootstrap,
            "median_ape": median,
        }
    return result


def run_point(
    root,
    point_id,
    directory,
    *,
    database_version,
    timeout,
    model=None,
    model_dir=MODEL_DIR,
    op_data_probe=None,
    engine_overrides=None,
    observed_outputs=True,
    keep_corpus=False,
    serving_host_cpu=None,
):
    """Replay one point in an isolated process and score it against the silicon requests.

    By default each request is replayed with the output length the silicon observed (``overrides.json`` beside the
    config), so the scored population is the whole agent session; ``observed_outputs=False`` replays the recorded
    trace lengths. The substituted corpus copy is removed after the run unless ``keep_corpus``.
    """
    from scripts.e2e_accuracy.run_agentx_accuracy import apply_output_overrides, normalize_native

    point = load_point(root, point_id, model_dir=model_dir)
    verify_corpus(root, point["pins"])
    directory = Path(directory)
    # The copy keeps the file name ``traces.jsonl``: the replay derives each play's namespace from that name and the
    # play's line number, and the copy writes every line in order.
    substituted = directory / "traces.jsonl" if observed_outputs else None
    changes = observed_output_changes(point) if observed_outputs else None
    # The configuration is built before anything is created, so a point the replay cannot represent leaves no files.
    config = replay_config(
        point,
        corpus_path=substituted or Path(root) / CORPUS_FILE,
        database_version=database_version,
        model=model,
        op_data_probe=op_data_probe,
        engine_overrides=engine_overrides,
        serving_host_cpu=serving_host_cpu,
    )
    directory.mkdir(parents=True, exist_ok=False)
    replay_corpus = {"observed_outputs": False, "corpus_sha256": point["pins"]["corpus"]["sha256"]}
    if substituted is not None:
        try:
            overrides = canonical(changes)
            (directory / "overrides.json").write_bytes(overrides)
            apply_output_overrides(Path(root) / CORPUS_FILE, substituted, changes)
            with substituted.open("rb") as stream:
                replay_corpus = {
                    "observed_outputs": True,
                    "overrides": len(changes),
                    "overrides_sha256": hashlib.sha256(overrides).hexdigest(),
                    "corpus_sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                    "recorded_corpus_sha256": point["pins"]["corpus"]["sha256"],
                }
        except BaseException:
            # This call created the directory (``exist_ok=False``), so nothing else lives in it.
            shutil.rmtree(directory, ignore_errors=True)
            raise
    try:
        config_path = directory / "input-config.json"
        config_path.write_bytes(canonical(config))
        with (directory / "replay.log").open("w") as log:
            try:
                process = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).with_name("agentx_predict.py")),
                        str(config_path),
                        str(directory),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    check=False,
                )
                outcome = (
                    read(directory / "outcome.json")
                    if (directory / "outcome.json").exists()
                    else {"outcome": "failed", "reason": "replay_process_failed"}
                )
                if process.returncode:
                    outcome = {"outcome": "failed", "reason": "replay_process_failed"}
            except subprocess.TimeoutExpired:
                outcome = {"outcome": "failed", "reason": "replay_timeout"}
    finally:
        if substituted is not None and not keep_corpus:
            substituted.unlink(missing_ok=True)
    observations = silicon_observations(point)
    boundary = "successful_profile_span"
    normalized = []
    if outcome["outcome"] == "completed":
        native = read(directory / "native.json")
        normalized = normalize_native(native, observations, "official", boundary)
        if not native_completion_qualified(native, boundary):
            outcome = {**outcome, "outcome": "failed", "reason": "replay_incomplete"}
    scores = score(observations, normalized if outcome["outcome"] == "completed" else [], boundary)
    result = {
        "schema": RESULT_SCHEMA,
        "benchmark_id": str(point_id),
        "pins": point["pins"],
        "measured_runtime": point["workload"]["server"].get("sglang_runtime_version"),
        "prediction_database_version": database_version,
        "replay_corpus": replay_corpus,
        "engine_overrides": engine_overrides or {},
        "serving_host_cpu": config.get("serving_host_cpu"),
        # What the prediction process used: the config's or the lookup's tokenization and extra CPU overhead.
        "host_cost": outcome.get("host_cost"),
        **{key: outcome.get(key) for key in ("outcome", "reason", "prediction_backend_version")},
        "not_modeled": not_modeled(point["workload"]),
        "runtime_caveat": point["workload"].get("runtime_caveat"),
        "acceptance": point["workload"].get("acceptance"),
        **scores,
        "request_metrics": request_metrics(scores["pairs"]) if outcome["outcome"] == "completed" else None,
        # Rule W1 beside the official metrics, which never apply it; None when the silicon rows cannot support it.
        "warmup_metrics": (
            warmup_metrics(
                scores["pairs"],
                warmup_requests(
                    [row for row in observations if row["phase"] == "profile"],
                    scores["pairs"],
                    point["workload"]["point"]["conc"],
                ),
            )
            if outcome["outcome"] == "completed"
            else None
        ),
        "per_request_errors": per_request_errors(scores["pairs"]) if outcome["outcome"] == "completed" else None,
    }
    (directory / "result.json").write_bytes(canonical(result))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetching = commands.add_parser("fetch", help="download and verify the manifest, points and corpus at one revision")
    fetching.add_argument("--revision", required=True)
    fetching.add_argument("--output", type=Path, required=True)
    fetching.add_argument("--point", action="append", required=True)
    fetching.add_argument("--model-dir", default=MODEL_DIR)
    fetching.add_argument("--no-corpus", action="store_true")
    for name in ("config", "run"):
        command = commands.add_parser(name)
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--point", required=True)
        command.add_argument("--database-version", required=True)
        command.add_argument("--model")
        command.add_argument("--model-dir", default=MODEL_DIR)
        command.add_argument(
            "--op-data-probe",
            help="operation table the replay process must find first, with {version} and {hardware}; default none",
        )
        command.add_argument(
            "--engine-set",
            action="append",
            default=[],
            metavar="NAME=JSON",
            help="add an engine field the manifest does not carry; repeatable",
        )
        command.add_argument(
            "--serving-host-cpu",
            help="CPU model of the serving host as the host-cost entries name it; the host-cost lookup then applies",
        )
        command.add_argument("--output", type=Path, required=True)
        if name == "run":
            command.add_argument("--timeout", type=int, default=7200)
            command.add_argument(
                "--keep-corpus",
                action="store_true",
                help="keep the substituted corpus copy (about 570 MB) in the output directory",
            )
            command.add_argument(
                "--trace-outputs",
                action="store_true",
                help="replay the recorded trace output lengths instead of the silicon's observed ones",
            )
    args = parser.parse_args(argv)
    if args.command != "fetch":
        overrides = {}
        for item in args.engine_set:
            name, separator, text = item.partition("=")
            if not separator or not name:
                parser.error("--engine-set expects NAME=JSON")
            try:
                overrides[name] = json.loads(text)
            except ValueError:
                parser.error(f"--engine-set {name}: the value is not JSON")
    if args.command == "fetch":
        fetch(args.revision, args.output, args.point, model_dir=args.model_dir, corpus=not args.no_corpus)
    elif args.command == "config":
        point = load_point(args.root, args.point, model_dir=args.model_dir)
        verify_corpus(args.root, point["pins"])
        config = replay_config(
            point,
            corpus_path=args.root / CORPUS_FILE,
            database_version=args.database_version,
            model=args.model,
            op_data_probe=args.op_data_probe,
            engine_overrides=overrides,
            serving_host_cpu=args.serving_host_cpu,
        )
        args.output.write_bytes(canonical(config))
    else:
        run_point(
            args.root,
            args.point,
            args.output,
            database_version=args.database_version,
            timeout=args.timeout,
            model=args.model,
            model_dir=args.model_dir,
            op_data_probe=args.op_data_probe,
            engine_overrides=overrides,
            observed_outputs=not args.trace_outputs,
            keep_corpus=args.keep_corpus,
            serving_host_cpu=args.serving_host_cpu,
        )


if __name__ == "__main__":
    main()
