# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate K3.1 native observations, never infer missing runtime evidence.

Source contract: runtime/instrumentation/vllm-kimi-k31.md.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

VERSION = "0.1.dev24216+g266e88c05"
# This exact map predates cache-builder and stride-alignment observations.
LEGACY_SOURCE_REVISION = "91e50e3616312519f8957fcb78c2feb5516ec67cf8a4889deea7207a2b71c531"
LAYOUT = "kimi-k31-block-outer/v1"
SPEC = "vllm.v1.kv_cache_interface."
KDA = "vllm.models.kimi_k3.nvidia.kda.KimiK3DeltaAttention"
ATTENTION_CLASSES = {
    "vllm.model_executor.layers.attention.mla_attention.MLAAttention",
    "vllm.models.kimi_k3.common.dsa_cache.KimiK3IndexerCache",
}
_NATIVE_SPEC_FIELDS = {
    "block_stride_alignment_bytes",
    "spec_type",
    "block_size_tokens",
    "spec_page_size_bytes",
    "unpadded_page_size_bytes",
    "sliding_window",
    "attention_chunk_size",
    "extra_retained_tokens",
    "state_shapes",
    "state_dtypes",
    "state_content_size_bytes",
    "page_size_padded",
    "mamba_cache_mode",
    "num_speculative_blocks",
    "num_prefill_checkpoint_blocks",
    "prefill_checkpoint_alignment",
    "max_model_len",
    "blocks_per_request",
    "dtype",
    "cache_dtype_str",
}


def is_audited_runtime(runtime):
    """Exact inspected version and source map, shared by planning and import."""
    if not isinstance(runtime, dict) or runtime.get("version") != VERSION:
        return False
    if runtime.get("source_revision") == LEGACY_SOURCE_REVISION:
        files = runtime.get("source_files")
        if runtime.get("framework") != "vllm" or not isinstance(files, dict):
            return False
        digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        return digest == LEGACY_SOURCE_REVISION
    pinned = json.loads((Path(__file__).parent / "runtime/vllm-kimi-k31.example.json").read_text())["runtime"]
    return {key: runtime.get(key) for key in pinned} == pinned


def _positive(value, label):
    if type(value) is not int or not 0 < value <= 2**53:
        raise ValueError(f"K3.1 {label} must be a positive integer")
    return value


def _nonnegative(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f"K3.1 {label} must be a nonnegative integer")
    return value


def moe_precision(evidence, *, model_config=None):
    if not isinstance(evidence, dict) or evidence.get("enumeration") != "model.named_modules:RoutedExperts":
        raise ValueError("Kimi K3.1 runtime weight precision requires initialized MoE backend and activation evidence")
    layers = evidence.get("layers")
    expected = evidence.get("expected_layer_names")
    if not isinstance(layers, list) or not layers or not isinstance(expected, list) or not expected:
        raise ValueError("K3.1 initialized MoE layer coverage is incomplete")
    names = [layer.get("name") if isinstance(layer, dict) else None for layer in layers]
    if any(not isinstance(name, str) or not name.strip() for name in [*names, *expected]):
        raise ValueError("K3.1 initialized MoE layer names must be nonempty strings")
    if len(set(names)) != len(names) or set(names) != set(expected) or len(expected) != len(set(expected)):
        raise ValueError("K3.1 initialized MoE layer coverage is inconsistent")
    if model_config is not None:
        # Pinned models/kimi_k3/nvidia/model.py::KimiDecoderLayer selects
        # expert layers by decoder index, dense prefix and MoE frequency.
        # kimi_linear.py::KimiLinearConfig defaults the latter two to 0/1.
        # Import currently supports PP1, so each worker owns this inventory;
        # module-name equality across workers is neither needed nor sufficient.
        config = model_config.get("text_config", model_config)
        if not isinstance(config, dict):
            raise ValueError("K3.1 decoder configuration must be an object")
        count = _positive(config.get("num_hidden_layers"), "decoder layer count")
        _positive(config.get("num_experts"), "configured expert count")
        first = _nonnegative(config.get("first_k_dense_replace", 0), "dense layer prefix")
        frequency = _positive(config.get("moe_layer_freq", 1), "MoE layer frequency")
        # Count multiples in [first, count) without enumerating an untrusted
        # decoder size. Work and retained memory scale with observed layers.
        eligible = max(0, (count - 1) // frequency - (first + frequency - 1) // frequency + 1)
        if len(names) != eligible:
            raise ValueError("K3.1 initialized MoE layer coverage differs from the model configuration inventory")
        matches = [re.search(r"(?:^|\.)layers\.(\d+)\.", name) for name in names]
        indices = [int(match[1]) for match in matches if match is not None]
        if (
            len(indices) != len(names)
            or len(set(indices)) != len(names)
            or any(not first <= index < count or index % frequency for index in indices)
        ):
            raise ValueError("K3.1 initialized MoE layer coverage differs from the model configuration inventory")
    modes = set()
    for layer in layers:
        if (
            layer.get("method_type") != "vllm.model_executor.layers.quantization.mxfp4.Mxfp4MoEMethod"
            or layer.get("layer_type") != "vllm.model_executor.layers.fused_moe.routed_experts.RoutedExperts"
            or layer.get("kernel_type") != "vllm.model_executor.layers.fused_moe.modular_kernel.FusedMoEKernel"
        ):
            raise ValueError("K3.1 initialized MoE method/kernel has no audited precision mapping")
        descriptors = layer.get("descriptors", {})
        if descriptors != {
            key: {"dtype": dtype}
            for key, dtype in (("_a1", "mxfp8"), ("_a2", "mxfp8"), ("_w1", "mxfp4"), ("_w2", "mxfp4"))
        }:
            raise ValueError("K3.1 initialized MoE activation/weight descriptors are unsupported")
        backend = layer.get("backend")
        if backend != "FLASHINFER_TRTLLM_MXFP4_MXFP8":
            raise ValueError("K3.1 initialized MoE backend has no audited precision mapping")
        modes.add("w4a8_mxfp4_mxfp8_trtllm")
        shapes = layer.get("weight_shapes", {})
        if not isinstance(shapes, dict) or set(shapes) != {"w13_weight", "w2_weight"}:
            raise ValueError("K3.1 initialized expert weights are incomplete")
        for shape in shapes.values():
            if not isinstance(shape, list) or not shape:
                raise ValueError("K3.1 initialized expert weight shape is missing")
            for size in shape:
                _positive(size, "expert weight dimension")
    if len(modes) != 1:
        raise ValueError("K3.1 initialized expert precision differs across layers")
    return modes.pop()


def normalize_groups(cache, scheduled, page_bytes, *, context):
    context = _positive(context, "reviewed maximum context")
    if cache.get("allocation_layout") != LAYOUT or scheduled.get("allocation_layout") != LAYOUT:
        raise ValueError("K3.1 worker/scheduler allocation mapping disagrees")
    raw, other = cache.get("groups"), scheduled.get("groups")
    if not isinstance(raw, list) or not raw or not isinstance(other, list) or len(raw) != len(other):
        raise ValueError("K3.1 cache group coverage is incomplete")
    names, result = set(), []
    for index, (group, scheduler) in enumerate(zip(raw, other, strict=True)):
        if not isinstance(group, dict) or not isinstance(scheduler, dict):
            raise ValueError("K3.1 cache group must be an object")
        if "layer_specs" in group and group.get("spec_type") != SPEC + "UniformTypeKVCacheSpecs":
            raise ValueError("K3.1 per-layer specs require a native uniform group")
        if group.get("spec_type") == SPEC + "UniformTypeKVCacheSpecs":
            children = group.get("layer_specs")
            if (
                not isinstance(children, dict)
                or not children
                or any(not isinstance(child, dict) for child in children.values())
            ):
                raise ValueError("K3.1 uniform group requires every native per-layer spec")
            for child in children.values():
                if child.get("spec_type") == SPEC + "UniformTypeKVCacheSpecs":
                    raise ValueError("nested K3.1 uniform specs are unsupported")
                if set(child) - _NATIVE_SPEC_FIELDS:
                    raise ValueError("K3.1 child spec contains non-native spec fields or group metadata")
        expected = {key: value for key, value in group.items() if key not in {"kind", "layer_classes"}}
        if group.get("spec_type") == SPEC + "UniformTypeKVCacheSpecs":
            # Pinned kv_cache_utils.generate_scheduler_kv_cache_config selects
            # the first native child; JSON serialization may reorder its keys.
            children = expected.pop("layer_specs", None)
            representative = expected.pop("representative_layer", None)
            if not isinstance(children, dict) or not isinstance(representative, str) or representative not in children:
                raise ValueError("K3.1 scheduler projection requires the observed representative layer")
            expected.update(children[representative])
        if expected != scheduler:
            raise ValueError("K3.1 worker and scheduler cache group geometry disagrees")
        layers = group.get("layer_names")
        if (
            not isinstance(layers, list)
            or not layers
            or any(not isinstance(x, str) or not x for x in layers)
            or len(set(layers)) != len(layers)
            or names.intersection(layers)
        ):
            raise ValueError("K3.1 cache layer names must be nonempty and unique")
        names.update(layers)
        classes = group.get("layer_classes", {})
        if (
            not isinstance(classes, dict)
            or set(classes) != set(layers)
            or any(not isinstance(x, str) or not x for x in classes.values())
        ):
            raise ValueError("K3.1 cache layer class coverage is incomplete")
        block = _positive(group.get("block_size_tokens"), "block size")
        _positive(group.get("spec_page_size_bytes"), "spec page size")
        kind = group.get("kind")
        item = {
            "name": f"runtime_group_{index}",
            "kind": kind,
            "num_layers": len(layers),
            "block_size_tokens": block,
            "page_size_bytes": page_bytes,
            "sliding_window": None,
        }
        if (
            group.get("sliding_window") is not None
            or group.get("attention_chunk_size") is not None
            or group.get("extra_retained_tokens") != 0
            or type(group.get("extra_retained_tokens")) is not int
        ):
            raise ValueError("K3.1 alternate cache retention is unsupported")
        if group.get("spec_type") == SPEC + "UniformTypeKVCacheSpecs":
            children = group.get("layer_specs")
            if not isinstance(children, dict) or set(children) != set(layers):
                raise ValueError("K3.1 uniform group requires every native per-layer spec")
            if (
                sum(_positive(child.get("spec_page_size_bytes"), "layer page bytes") for child in children.values())
                != group["spec_page_size_bytes"]
            ):
                raise ValueError("K3.1 uniform group page sum contradicts native per-layer specs")
            child_groups = [
                {**child, "layer_names": [name], "kind": kind, "layer_classes": {name: classes[name]}}
                for name, child in children.items()
            ]
            child_scheduled = [
                {key: value for key, value in child.items() if key not in {"kind", "layer_classes"}}
                for child in child_groups
            ]
            normalized = normalize_groups(
                {"allocation_layout": LAYOUT, "groups": child_groups},
                {"allocation_layout": LAYOUT, "groups": child_scheduled},
                page_bytes,
                context=context,
            )
            if any(child["block_size_tokens"] != block or child["kind"] != kind for child in normalized):
                raise ValueError("K3.1 uniform group has incompatible per-layer retention")
            if kind == "state":
                item["blocks_per_request"] = 1
            result.append(item)
            continue
        if group.get("spec_type") == SPEC + "MambaSpec" and kind == "state":
            if (
                set(classes.values()) != {KDA}
                or group.get("mamba_cache_mode") != "none"
                or group.get("num_speculative_blocks") != 0
                or type(group.get("num_speculative_blocks")) is not int
                or group.get("blocks_per_request") != 1
                or type(group.get("blocks_per_request")) is not int
                or _positive(group.get("max_model_len"), "maximum context") != context
                or block < context
            ):
                raise ValueError("K3.1 state requires native KDA, mamba none and one non-speculative state page")
            shapes, dtypes = group.get("state_shapes"), group.get("state_dtypes")
            if not isinstance(shapes, list) or len(shapes) != 2 or not isinstance(dtypes, list) or len(dtypes) != 2:
                raise ValueError("K3.1 KDA requires both convolution and recurrence components")
            content = 0
            for shape, dtype in zip(shapes, dtypes, strict=True):
                if not isinstance(shape, list) or not shape or dtype not in {"torch.bfloat16", "torch.float32"}:
                    raise ValueError("K3.1 state shape/dtype is unsupported")
                content += math.prod(_positive(x, "state dimension") for x in shape) * (
                    2 if dtype == "torch.bfloat16" else 4
                )
            if content != group.get("state_content_size_bytes") or content > group["spec_page_size_bytes"]:
                raise ValueError("K3.1 state payload differs from native page geometry")
            padded = group.get("page_size_padded")
            if (padded is None and content != group["spec_page_size_bytes"]) or (
                padded is not None and padded != group["spec_page_size_bytes"]
            ):
                raise ValueError("K3.1 state padding differs from native page geometry")
            item["blocks_per_request"] = 1
        elif (
            group.get("spec_type") != SPEC + "MLAAttentionSpec"
            or kind != "attention"
            or set(classes.values()) - ATTENTION_CLASSES
        ):
            raise ValueError("K3.1 cache spec/kind has no audited mapping")
        elif any(
            group.get("cache_dtype_str")
            not in ({None, "fp8"} if cls.endswith("KimiK3IndexerCache") else {"fp8", "fp8_e4m3", "fp8_ds_mla"})
            for cls in classes.values()
        ):
            raise ValueError("K3.1 attention cache dtype has no audited FP8 mapping")
        if kind == "attention":
            payload = _positive(group.get("unpadded_page_size_bytes"), "attention unpadded payload bytes")
            if payload > group["spec_page_size_bytes"] or payload % block:
                raise ValueError("K3.1 attention payload differs from native page geometry")
        result.append(item)
    return result


def _validate_state_dtypes(spec, config):
    # Pinned KimiK3DeltaAttention.get_state_dtype delegates to
    # mamba_utils.MambaStateDtypeCalculator.kda_state_dtype: convolution uses
    # mamba_cache_dtype (auto follows model dtype), auto recurrence is FP32.
    cache = config["cache_config"]
    conv = cache.get("mamba_cache_dtype")
    if conv == "auto":
        conv = config["model_config"]["dtype"].removeprefix("torch.")
    recurrent = cache.get("mamba_ssm_cache_dtype")
    if recurrent == "auto":
        recurrent = "float32"
    if conv not in {"bfloat16", "float32"} or recurrent not in {"bfloat16", "float32"}:
        raise ValueError("K3.1 resolved KDA cache dtypes are missing or unsupported")
    if spec.get("state_dtypes") != [f"torch.{conv}", f"torch.{recurrent}"]:
        raise ValueError("K3.1 native state dtypes differ from the resolved cache configuration")


def _validate_cache_inventory(cache, model_config):
    """Check PP1 cache ownership against the independently hash-bound decoder."""
    config = model_config.get("text_config", model_config)
    if not isinstance(config, dict):
        raise ValueError("K3.1 decoder configuration must be an object")
    count = _positive(config.get("num_hidden_layers"), "decoder layer count")

    def layer_indices(section, field):
        if section is None:
            return set()
        if not isinstance(section, dict) or not isinstance(section.get(field), list):
            raise ValueError("K3.1 checkpoint cache layer inventory is malformed")
        values = section[field]
        if any(type(value) is not int or not 1 <= value <= count for value in values):
            raise ValueError("K3.1 checkpoint cache layer indices must be one-based decoder indices")
        return {value - 1 for value in values}

    # Pinned KimiLinearConfig.is_kda_layer/is_dsa_layer use one-based lists;
    # KimiDecoderLayer selects KDA first, then MLA with an optional DSA indexer.
    kda = layer_indices(config.get("linear_attn_config"), "kda_layers")
    if kda and config["linear_attn_config"].get("use_full_rank_gate") is not True:
        raise ValueError("K3.1 native KDA requires checkpoint use_full_rank_gate=true")
    if kda:
        bound = config["linear_attn_config"].get("gate_lower_bound")
        if bound is not None and (type(bound) not in (int, float) or not -5 <= bound < 0):
            raise ValueError("K3.1 native KDA requires checkpoint gate_lower_bound in [-5, 0)")
    dsa_config = config.get("dsa_config")
    # vLLM 266e88c05 models/kimi_k3/nvidia/dsa.py::KimiK3DSAAttention
    # rejects index sharing; each initialized DSA layer owns its indexer.
    if isinstance(dsa_config, dict) and dsa_config.get("index_topk_freq", 1) != 1:
        raise ValueError("K3.1 native DSA requires index_topk_freq=1 (no index sharing)")
    dsa_field = "layers" if isinstance(dsa_config, dict) and "dsa_layers" not in dsa_config else "dsa_layers"
    indexer = layer_indices(dsa_config, dsa_field) - kda
    mla_class = "vllm.model_executor.layers.attention.mla_attention.MLAAttention"
    indexer_class = "vllm.models.kimi_k3.common.dsa_cache.KimiK3IndexerCache"
    observed = {cls: set() for cls in (KDA, mla_class, indexer_class)}
    for group in cache["groups"]:
        for name in group["layer_names"]:
            cls = group["layer_classes"].get(name)
            match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
            if cls not in observed or match is None:
                raise ValueError("K3.1 cache layers differ from the checkpoint decoder inventory")
            index = int(match[1])
            if index in observed[cls] or not 0 <= index < count:
                raise ValueError("K3.1 cache layers differ from the checkpoint decoder inventory")
            observed[cls].add(index)
    if (
        observed[KDA] != kda
        or observed[indexer_class] != indexer
        or observed[mla_class] != indexer
        # The pinned decoder uses dense MultiHeadLatentAttention outside
        # KDA/DSA; the sparse adapter cannot attest those layers.
        or len(kda) + len(indexer) != count
    ):
        raise ValueError("K3.1 cache layers differ from the checkpoint decoder inventory")


def _validate_packed_state_partition(groups, *, verify_attention_bucket=False):
    """Check how the pinned block-outer planner packs KDA state alongside native attention buckets."""
    attention_pages = Counter()
    state_pages = set()
    state_counts = []
    attention_buckets = {}
    for group in groups:
        layers = group["layer_names"]
        pages = [group.get("layer_specs", {}).get(name, group)["spec_page_size_bytes"] for name in layers]
        if group["kind"] == "state":
            state_counts.append(len(layers))
            state_pages.update(pages)
        else:
            attention_buckets.setdefault(group["block_size_tokens"], Counter()).update(pages)
            attention_pages.update(pages)
    if len(state_pages) != 1:
        return
    page = _positive(state_pages.pop(), "state page bytes")
    states = sum(state_counts)
    if len(attention_buckets) == 1 and len(attention_pages) >= 2:
        # The pinned mixed-page planner keeps an unbalanced bucket whole. For a balanced
        # one its repeat count sets the minimum group size, so it also stays together.
        if verify_attention_bucket and sum(group["kind"] == "attention" for group in groups) != 1:
            raise ValueError("K3.1 compatible mixed-page attention layers must share one native cache group")
        repetitions = set(attention_pages.values())
        if len(repetitions) != 1:
            return
        attention_count = repetitions.pop()
        chunk = min(
            range(attention_count, max(states, attention_count) + 1),
            key=lambda size: ((-attention_count) % size + (-states) % size, -size),
        )
        available_bytes = sum(size * count for size, count in attention_pages.items())
    elif (
        verify_attention_bucket
        and len(set(attention_pages) | {page}) > 1
        and all(len(pages) == 1 for pages in attention_buckets.values())
    ):
        # Distinct manager block sizes cannot share a native attention bucket.
        # With one page size per bucket the planner has no repeat-pattern split:
        # it packs homogeneous KDA states into the widest whole attention bucket.
        chunk = states
        available_bytes = max(
            sum(size * count for size, count in pages.items()) for pages in attention_buckets.values()
        )
    else:
        return
    capacity = min(chunk, max(1, available_bytes // page))
    groups_needed = (states + capacity - 1) // capacity
    small, remainder = divmod(states, groups_needed)
    if sorted(state_counts) != [small] * (groups_needed - remainder) + [small + 1] * remainder:
        raise ValueError("K3.1 state group partition differs from native packed page geometry")


def _validate_state_shapes(spec, config, model_config, conv_state_layout):
    # vLLM 266e88c05 KimiK3DeltaAttention.get_state_shape delegates to
    # MambaStateShapeCalculator.kda_state_shape. No speculation is admitted.
    decoder = model_config.get("text_config", model_config)
    kda = decoder.get("linear_attn_config")
    if not isinstance(kda, dict):
        raise ValueError("K3.1 checkpoint KDA state configuration is missing")
    heads = _positive(kda.get("num_heads"), "KDA heads")
    dim = _positive(kda.get("head_dim"), "KDA head dimension")
    conv = _positive(kda.get("short_conv_kernel_size"), "KDA convolution size")
    tp = _positive(config["parallel_config"].get("tensor_parallel_size"), "KDA TP size")
    if heads % tp or conv < 2 or conv_state_layout not in {"SD", "DS"}:
        raise ValueError("K3.1 checkpoint KDA state geometry is unsupported")
    local_heads = heads // tp
    convolution = [conv - 1, 3 * local_heads * dim]
    if conv_state_layout == "DS":
        convolution.reverse()
    if spec.get("state_shapes") != [convolution, [local_heads, dim, dim]]:
        raise ValueError("K3.1 native state shapes differ from the checkpoint and TP size")


def metadata_builder_count(config):
    # Pinned gpu/attn_utils.py::init_attn_backend calls
    # ubatch_utils.get_num_ubatches: one plane when use_ubatching is false.
    parallel = config["parallel_config"]
    enabled = parallel.get("use_ubatching")
    if type(enabled) is not bool:
        raise ValueError("K3.1 kernel-block table requires the resolved microbatching configuration")
    return _positive(parallel.get("num_ubatches"), "metadata builder count") if enabled else 1


def _validate_mla_payload(spec, config, model_config):
    # vLLM 266e88c051ca46607fd9de20216bd58426f80052:
    # models/kimi_k3/nvidia/mla.py::MultiHeadLatentAttention sets head_size to
    # kv_lora_rank + qk_rope_head_dim. MLAAttention.get_kv_cache_spec and
    # v1/kv_cache_interface.py::MLAAttentionSpec use that FP8 latent width
    # for FLASHINFER_MLA_SPARSE. flashmla_sparse.py documents the separate
    # 656-byte fp8_ds_mla row: 512 FP8 NoPE + 16 scale + 128 BF16 RoPE bytes.
    decoder = model_config.get("text_config", model_config)
    latent = _positive(decoder.get("kv_lora_rank"), "MLA latent dimension")
    rope = _nonnegative(decoder.get("qk_rope_head_dim"), "MLA RoPE dimension")
    backend = config["attention_config"]["backend"]
    if backend == "FLASHINFER_MLA_SPARSE":
        # Pinned FlashInferMLASparseBackend.get_supported_head_sizes. Matching
        # tensor bytes cannot qualify geometry the serving backend rejects.
        if latent + rope not in (512, 576):
            raise ValueError("K3.1 FlashInfer MLA head size must be 512 or 576")
        if rope and (latent, rope) != (512, 64):
            raise ValueError("K3.1 FlashInfer MLA with RoPE requires latent/RoPE dimensions 512/64")
        # Pinned FlashInferMLASparseBackend.supports_combination with RoPE enabled.
        if rope and decoder.get("qk_nope_head_dim") not in (128, 192):
            raise ValueError("K3.1 FlashInfer MLA with RoPE requires qk_nope_head_dim 128 or 192")
        if not rope and (latent, decoder.get("qk_nope_head_dim")) != (512, 256):
            raise ValueError("K3.1 FlashInfer MLA without RoPE requires latent/nope dimensions 512/256")
        token_bytes = latent + rope
        block_multiple = 32
    elif backend == "FLASHMLA_SPARSE" and (latent, rope) == (512, 64):
        token_bytes = 656
        block_multiple = 64
    else:
        raise ValueError("K3.1 checkpoint MLA geometry has no audited backend payload mapping")
    # The pinned sparse MLA backends' get_supported_kernel_block_sizes
    # constrain MLA independently of the indexer's 64-token kernel blocks.
    if _positive(spec.get("block_size_tokens"), "MLA block size") % block_multiple:
        raise ValueError(f"K3.1 {backend} MLA block size must be a multiple of {block_multiple} tokens")
    # Check logical payload independently of native page padding and allocation.
    if spec.get("unpadded_page_size_bytes") != token_bytes * spec["block_size_tokens"]:
        raise ValueError("K3.1 MLA payload differs from the checkpoint and backend geometry")


def validate_attention_assignments(worker, *, model_config=None, conv_state_layout="SD"):
    """Reconcile initialized layer backends and dtypes with resolved policy."""
    cache = worker["cache"]
    config = worker["resolved_config"]
    selected = config["attention_config"]["backend"]
    classes = {
        "vllm.model_executor.layers.attention.mla_attention.MLAAttention": selected,
        "vllm.models.kimi_k3.common.dsa_cache.KimiK3IndexerCache": "DEEPSEEK_V32_INDEXER",
        KDA: "KIMI_K3_KDA",
    }
    expected = {}
    for gid, group in enumerate(cache["groups"]):
        if not isinstance(group, dict):
            raise ValueError("K3.1 cache group must be an object")
        if not isinstance(group.get("layer_classes"), dict):
            raise ValueError("K3.1 cache layer class coverage is incomplete")
        for name in group["layer_names"]:
            cls = group["layer_classes"][name]
            if cls not in classes:
                raise ValueError("K3.1 attention layer class has no audited backend mapping")
            expected[(gid, name)] = classes[cls]
            spec = group["layer_specs"][name] if "layer_specs" in group else group
            if not isinstance(spec, dict):
                raise ValueError("K3.1 native cache spec must be an object")
            if cls == KDA:
                _validate_state_dtypes(spec, config)
                if model_config is not None:
                    _validate_state_shapes(spec, config, model_config, conv_state_layout)
            if cls in ATTENTION_CLASSES:
                dtype = "fp8" if cls.endswith("KimiK3IndexerCache") else config["cache_config"]["cache_dtype"]
                observed = spec.get("cache_dtype_str")
                if cls.endswith("KimiK3IndexerCache"):
                    # Pinned DeepseekV32IndexerCache.get_kv_cache_spec leaves
                    # MLAAttentionSpec.cache_dtype_str at None. The resolved
                    # attention configuration, not that optional marker, owns
                    # the indexer's format.
                    if config["attention_config"].get("indexer_kv_dtype") != "fp8":
                        raise ValueError("K3.1 indexer requires resolved FP8 cache configuration")
                    if observed is None:
                        observed = dtype
                    if model_config is not None:
                        decoder = model_config.get("text_config", model_config)
                        dsa = decoder.get("dsa_config")
                        if not isinstance(dsa, dict):
                            raise ValueError("K3.1 checkpoint indexer configuration is missing")
                        if decoder.get("mla_use_nope") is True and dsa.get("index_rope_dim", 0) != 0:
                            raise ValueError("K3.1 no-RoPE MLA requires index_rope_dim=0")
                        # Pinned kimi_k3/common/dsa_cache.py::indexer_cache_entry_bytes:
                        # each FP8 key carries one FP32 scale. Bind the logical
                        # payload only; native padded pages still own placement.
                        # Pinned KimiLinearDSAConfig defaults an absent dimension
                        # to 64; explicit null is not a default declaration.
                        head_dim = _positive(dsa.get("index_head_dim", 64), "indexer head dimension")
                        mla_rope = _nonnegative(decoder.get("qk_rope_head_dim"), "MLA RoPE dimension")
                        index_rope = _nonnegative(dsa.get("index_rope_dim", mla_rope), "indexer RoPE dimension")
                        if index_rope > min(head_dim, mla_rope):
                            raise ValueError("K3.1 indexer RoPE exceeds the MLA or indexer head dimension")
                        token_bytes = head_dim + 4
                        if spec.get("unpadded_page_size_bytes") != token_bytes * spec["block_size_tokens"]:
                            raise ValueError("K3.1 indexer payload differs from the checkpoint FP8 geometry")
                if observed != dtype:
                    raise ValueError("K3.1 native cache spec dtype differs from the resolved cache layout")
                if not cls.endswith("KimiK3IndexerCache") and model_config is not None:
                    _validate_mla_payload(spec, config, model_config)
    assignments = worker.get("attention_groups")
    if not isinstance(assignments, list) or not assignments:
        raise ValueError("K3.1 native attention group assignments are missing")
    observed = {}
    for group in assignments:
        if not isinstance(group, dict) or type(group.get("group_id")) is not int:
            raise ValueError("K3.1 native attention group assignment is malformed")
        names = group.get("layer_names")
        if not isinstance(names, list) or not names or any(not isinstance(name, str) for name in names):
            raise ValueError("K3.1 native attention group assignment is malformed")
        # The existing trtllm_mla timing key denotes the TRT-LLM launcher,
        # not every implementation reporting FLASHINFER_MLA_SPARSE.
        if group.get("backend") == "FLASHINFER_MLA_SPARSE" and group.get("launcher") != "trtllm":
            raise ValueError("K3.1 trtllm_mla publication requires the initialized trtllm launcher")
        for name in names:
            key = (group["group_id"], name)
            if key in observed or key not in expected or group.get("backend") != expected[key]:
                raise ValueError("K3.1 native attention layer backend differs from the selected policy")
            observed[key] = group["backend"]
    if observed != expected:
        raise ValueError("K3.1 native attention assignments omit initialized layers")
    if not {selected, "DEEPSEEK_V32_INDEXER"}.issubset(observed.values()):
        raise ValueError("K3.1 native attention requires initialized MLA and DSA indexer layers")
    if model_config is not None:
        _validate_cache_inventory(cache, model_config)
        source_revision = worker.get("runtime", {}).get("source_revision")
        _validate_packed_state_partition(
            cache["groups"],
            verify_attention_bucket=source_revision is not None and source_revision != LEGACY_SOURCE_REVISION,
        )
    return observed


def _kernel_view_geometry(
    mapping, group, view, count, page, width, *, context=None, sequences=None, metadata_builders=1
):
    """Check the observed AttentionGroup's manager-to-kernel address mapping."""
    if (
        not isinstance(mapping, dict)
        or mapping.get("attention_group_class") != "vllm.v1.worker.utils.AttentionGroup"
        or mapping.get("backend_class") != "vllm.models.kimi_k3.common.dsa_cache.KimiK3IndexerBackend"
        or mapping.get("maps_slot_mapping") is not False
        or mapping.get("writes_kv_cache_from_block_table") is not True
    ):
        raise ValueError("K3.1 kernel-block view has no audited native address mapping")
    kernel = _positive(mapping.get("kernel_block_size"), "kernel block size")
    stride = _positive(mapping.get("kernel_block_stride"), "kernel block stride")
    block = group["block_size_tokens"]
    if kernel >= block or block % kernel:
        raise ValueError("K3.1 kernel-block subdivision contradicts the native manager block")
    # KimiK3IndexerBackend delegates FP8 to DeepseekV32IndexerBackend;
    # its pinned get_supported_kernel_block_sizes supports only 64 on CUDA.
    if kernel != 64:
        raise ValueError("K3.1 CUDA indexer requires 64-token kernel blocks")
    subdivisions = block // kernel
    offsets = mapping.get("kernel_block_offsets")
    if (
        not isinstance(offsets, list)
        or len(offsets) != subdivisions
        or any(type(value) is not int or value != index for index, value in enumerate(offsets))
    ):
        raise ValueError("K3.1 native kernel-block offsets do not cover the manager block")
    table = mapping.get("kernel_block_table_shape")
    # CP1, full-history AttentionSpec.max_num_blocks_per_req and
    # worker/block_table.py::get_block_table_width at vLLM 266e88c05:
    # align manager capacity to 128 tokens before kernel subdivision.
    manager_entries = (_positive(context, "reviewed maximum context") + block - 1) // block
    alignment = 128 // math.gcd(128, block)
    expected_width = ((manager_entries + alignment - 1) // alignment) * alignment * subdivisions
    if (
        mapping.get("kernel_block_table_dtype") != "torch.int32"
        or not isinstance(table, list)
        or len(table) != 3
        or any(type(value) is not int or value < 1 for value in table)
        or table[0] != metadata_builders
        or table[1] != _positive(sequences, "reviewed maximum sequences")
        or table[-1] != expected_width
    ):
        raise ValueError("K3.1 native kernel-block table shape/dtype is inconsistent")
    shape, strides = view["shape"], view["stride_bytes"]
    if len(shape) != 3 or shape[1] != kernel or strides[1:] != [shape[2], 1]:
        raise ValueError("K3.1 kernel-block component has no native contiguous token layout")
    kernel_bytes = kernel * shape[2]
    # AttentionGroup.map_kv_cache_to_kernel_blocks and map_to_kernel_block_table:
    # kernel page j of manager block b is b * stride + j. The strided tensor
    # spans other layers' gaps; only these addressed pages belong to this layer.
    if (
        strides[0] != kernel_bytes
        or stride * kernel_bytes != page
        or subdivisions * kernel_bytes != group["unpadded_page_size_bytes"]
        or shape[0] != (count - 1) * stride + subdivisions
    ):
        raise ValueError("K3.1 kernel-block view contradicts native pool stride or layer page coverage")
    return kernel


def _validate_planner_alignment(spec, name):
    """Check the initialized alignment against the pinned CUDA backend and cache spec."""
    alignment = _positive(spec.get("block_stride_alignment_bytes"), "block stride alignment")
    if spec["kind"] == "state":
        allowed = {1}
    else:
        block = spec["block_size_tokens"]
        payload = spec["unpadded_page_size_bytes"]
        page = spec["spec_page_size_bytes"]
        row = payload // block
        indexer = spec["layer_classes"][name].endswith("KimiK3IndexerCache")
        # AttentionSpec.page_size_bytes uses explicit padding verbatim, including
        # when copy_with_new_block_size builds a smaller kernel page.
        padding = spec.get("page_size_padded")
        if "page_size_padded" in spec and (
            (padding is None and page != payload)
            or (padding is not None and (type(padding) is not int or padding != page))
        ):
            raise ValueError("K3.1 native attention page padding contradicts its physical page")
        if not indexer and spec["cache_dtype_str"] != "fp8_ds_mla":
            # flashinfer_mla_sparse.customize_spec -> align_blocks_to_rows(spec, 32).
            allowed = {32 * row}
        else:
            # FP8 FlashMLA selects MultipleOf(64); the CUDA indexer advertises
            # fixed size 64, which worker.utils.customize_attention_spec wraps identically.
            kernel = math.gcd(64, block)
            if kernel == block:
                allowed = {1}
            elif page > payload or padding is not None:
                allowed = {page}
            else:
                allowed = {kernel * row}
                if "page_size_padded" not in spec:
                    # Before raw padding was observed, an explicit pad equal to
                    # the manager payload is indistinguishable from no padding.
                    allowed.add(page)
    if alignment not in allowed:
        raise ValueError("K3.1 native block stride alignment differs from the initialized backend geometry")
    return alignment


def validate_views(
    cache, precision, count, page, *, context=None, sequences=None, metadata_builders=1, verify_planner_slot=False
):
    """Verify block-outer native placements, including safe cross-group overlays.

    A block ID belongs to exactly one cache group. Different groups may overlap
    within that block's byte slot; layers in the same group may never overlap.
    """
    if precision != "fp8":
        raise ValueError("K3.1 native adapter requires FP8 attention/indexer cache")
    if {group["kind"] for group in cache["groups"]} != {"state", "attention"}:
        raise ValueError("K3.1 complete native layout requires KDA state and attention groups")
    storages = cache.get("storages")
    if not isinstance(storages, list) or len(storages) != 1 or storages[0].get("size_bytes") != count * page:
        raise ValueError("K3.1 native allocator requires one exact shared storage")
    storage = storages[0].get("storage_id")
    if not isinstance(storage, str) or not storage:
        raise ValueError("K3.1 backing storage identity is missing")
    by_name = {}
    for index, group in enumerate(cache["groups"]):
        uniform = group.get("spec_type") == SPEC + "UniformTypeKVCacheSpecs"
        if "layer_specs" in group and not uniform:
            raise ValueError("K3.1 per-layer specs require a native uniform group")
        for name in group["layer_names"]:
            spec = {**group, **group["layer_specs"][name], "kind": group["kind"]} if uniform else group
            by_name[name] = (index, spec)
            if (
                group["layer_classes"].get(name) == "vllm.models.kimi_k3.common.dsa_cache.KimiK3IndexerCache"
                and spec.get("dtype") != "torch.uint8"
            ):
                raise ValueError("K3.1 native FP8 indexer requires torch.uint8 storage")
            if spec["kind"] == "attention" and spec.get("dtype") not in {"torch.uint8", "torch.float8_e4m3fn"}:
                raise ValueError("K3.1 attention storage contradicts FP8 precision")
    views = cache.get("layer_components")
    if not isinstance(views, dict) or set(views) != set(by_name):
        raise ValueError("K3.1 bound component coverage is incomplete")
    kernel_views = cache.get("kernel_block_views", {})
    if not isinstance(kernel_views, dict) or set(kernel_views) - set(by_name):
        raise ValueError("K3.1 kernel-block view layer coverage is inconsistent")
    allocations = cache.get("tensor_allocations")
    if not isinstance(allocations, list) or not allocations:
        raise ValueError("K3.1 native placements are missing")
    covered, intervals = set(), {}
    next_group_offset = Counter()
    for allocation in allocations:
        if (
            not isinstance(allocation, dict)
            or allocation.get("storage_id") != storage
            or allocation.get("size") != count * page
            or allocation.get("block_stride") != page
            or allocation.get("host_resident") is not False
        ):
            raise ValueError("K3.1 native placement is not an exact device block-outer allocation")
        layers = allocation.get("layers")
        if (
            not isinstance(layers, list)
            or not layers
            or any(name not in by_name for name in layers)
            or len(set(layers)) != len(layers)
            or covered.intersection(layers)
        ):
            raise ValueError("K3.1 native placement layer coverage is inconsistent")
        step = _positive(allocation.get("layer_stride"), "layer stride")
        start = _nonnegative(allocation.get("offset"), "placement offset")
        if verify_planner_slot:
            # DefaultKVCacheConfigBuilder packs each group's allocation lists in
            # emitted order, starting at zero, with one physical page per layer.
            group_id = by_name[layers[0]][0]
            group_order = cache["groups"][group_id]["layer_names"]
            first_unplaced = next(name for name in group_order if name not in covered)
            members = set(layers)
            if (
                start != next_group_offset[group_id]
                or layers[0] != first_unplaced
                or [name for name in group_order if name in members] != layers
                or any(by_name[name][1]["spec_page_size_bytes"] != step for name in layers)
            ):
                raise ValueError("K3.1 native allocation differs from default builder placement")
            next_group_offset[group_id] += step * len(layers)
        for index, name in enumerate(layers):
            gid, group = by_name[name]
            offset, width = start + index * step, group["spec_page_size_bytes"]
            if offset + width > page:
                raise ValueError("K3.1 placement exceeds its pool block slot")
            for lo, hi in intervals.setdefault(gid, []):
                if offset < hi and lo < offset + width:
                    raise ValueError("K3.1 layers within one group overlap")
            intervals[gid].append((offset, offset + width))
            components = views[name]
            state = group["kind"] == "state"
            mapping = kernel_views.get(name)
            if name in kernel_views and (
                state or group["layer_classes"].get(name) != "vllm.models.kimi_k3.common.dsa_cache.KimiK3IndexerCache"
            ):
                raise ValueError("K3.1 kernel-block mapping is not an observed native indexer cache")
            if (
                group["layer_classes"].get(name) == "vllm.models.kimi_k3.common.dsa_cache.KimiK3IndexerCache"
                and group["block_size_tokens"] != 64
                and name not in kernel_views
            ):
                raise ValueError("K3.1 CUDA indexer requires 64-token blocks or native kernel-block mapping coverage")
            if not isinstance(components, list) or len(components) != (2 if state else 1):
                raise ValueError("K3.1 layer component count contradicts native spec")
            component_offset = offset
            for component_index, view in enumerate(components):
                if not isinstance(view, dict):
                    raise ValueError("K3.1 layer component must be an object")
                size = _positive(view.get("element_size_bytes"), "component element bytes")
                shape, strides = view.get("shape"), view.get("stride_bytes")
                if (
                    not isinstance(shape, list)
                    or not shape
                    or not isinstance(strides, list)
                    or len(shape) != len(strides)
                    or view.get("storage_id") != storage
                    or view.get("storage_offset_bytes") != component_offset
                    or component_offset % size
                ):
                    raise ValueError("K3.1 component block coverage, offsets or storage disagrees")
                for value in shape:
                    _positive(value, "component dimension")
                for value in strides:
                    if _nonnegative(value, "component stride") % size:
                        raise ValueError("K3.1 component stride is not element aligned")
                component_block = group["block_size_tokens"]
                if name in kernel_views:
                    component_block = _kernel_view_geometry(
                        mapping,
                        group,
                        view,
                        count,
                        page,
                        width,
                        context=context,
                        sequences=sequences,
                        metadata_builders=metadata_builders,
                    )
                elif shape[0] != count or strides[0] != page:
                    raise ValueError("K3.1 component block coverage, offsets or storage disagrees")
                if state:
                    dtype = group["state_dtypes"][component_index]
                    if (
                        shape[1:] != group["state_shapes"][component_index]
                        or view.get("dtype") != dtype
                        or size != (2 if dtype == "torch.bfloat16" else 4)
                    ):
                        raise ValueError("K3.1 component shape/dtype differs from native state spec")
                elif size != 1 or view.get("dtype") != group["dtype"] or len(shape) != 3 or shape[1] != component_block:
                    raise ValueError("K3.1 attention component shape/dtype differs from native cache spec")
                if (
                    not state
                    and group["layer_classes"].get(name)
                    == "vllm.model_executor.layers.attention.mla_attention.MLAAttention"
                    and (
                        group.get("cache_dtype_str") in {"fp8", "fp8_e4m3"}
                        or (group.get("cache_dtype_str") == "fp8_ds_mla" and component_block > 64)
                    )
                    and strides[0] % (shape[2] * (64 if group.get("cache_dtype_str") == "fp8_ds_mla" else 32))
                ):
                    # Pinned sparse_utils.flat_kv_row_view addresses complete
                    # latent/RoPE rows, including gaps between native blocks.
                    # flashmla_sparse._fp8_kv_pages reshapes the
                    # subdivided path into 64-row pages; gaps must align too.
                    raise ValueError(
                        "K3.1 sparse MLA block stride must contain whole cache rows "
                        "(32-row pages for FlashInfer, 64-row pages for subdivided FlashMLA)"
                    )
                span = size
                for stride, dimension in sorted(zip(strides[1:], shape[1:], strict=True)):
                    if dimension > 1:
                        if stride < span:
                            raise ValueError("K3.1 component dimensions overlap")
                        span += (dimension - 1) * stride
                if component_offset + span > offset + width:
                    raise ValueError("K3.1 component exceeds its native page interval")
                logical = math.prod(shape[1:]) * size
                if state:
                    expected_stride = size
                    for dimension, stride in reversed(list(zip(shape[1:], strides[1:], strict=True))):
                        if dimension > 1 and stride != expected_stride:
                            raise ValueError("K3.1 state components must retain native axis-order contiguous payloads")
                        expected_stride *= dimension
                    if span != logical:
                        raise ValueError("K3.1 state components must retain native contiguous payloads")
                if (
                    not state
                    and name not in kernel_views
                    and group["layer_classes"].get(name) == "vllm.models.kimi_k3.common.dsa_cache.KimiK3IndexerCache"
                    and strides[1:] != [shape[2], 1]
                ):
                    raise ValueError("K3.1 direct indexer requires native BLHNC token-byte strides")
                if (
                    not state
                    and name not in kernel_views
                    and group["layer_classes"].get(name)
                    == "vllm.model_executor.layers.attention.mla_attention.MLAAttention"
                    and group.get("cache_dtype_str") in {"fp8", "fp8_e4m3", "fp8_ds_mla"}
                    and strides[1:] != [shape[2], 1]
                ):
                    # flashinfer_mla_sparse.py -> sparse_utils.flat_kv_row_view
                    # and flashmla_sparse.py::_fp8_kv_pages address contiguous
                    # token rows, retaining supported inter-block padding.
                    raise ValueError("K3.1 direct sparse MLA requires native token-byte strides")
                if (
                    not state
                    and name not in kernel_views
                    and (logical != group["unpadded_page_size_bytes"] or span != logical)
                ):
                    raise ValueError("K3.1 attention components must retain complete native contiguous payloads")
                component_offset += logical
        covered.update(layers)
    if covered != set(by_name):
        raise ValueError("K3.1 native placements omit initialized layers")
    if verify_planner_slot:
        builder = cache.get("cache_builder")
        if (
            not isinstance(builder, dict)
            or builder.get("platform")
            not in {"vllm.platforms.cuda.NvmlCudaPlatform", "vllm.platforms.cuda.NonNvmlCudaPlatform"}
            or builder.get("builder") != "vllm.v1.core.kv_cache_planning.DefaultKVCacheConfigBuilder"
        ):
            raise ValueError("K3.1 native pool requires the observed CUDA default cache builder")
        group_bytes = Counter()
        alignment = 1
        for name, (group_id, spec) in by_name.items():
            group_bytes[group_id] += _positive(spec["spec_page_size_bytes"], "layer page size")
            alignment = math.lcm(alignment, _validate_planner_alignment(spec, name))
        widest = max(group_bytes.values())
        if page != (widest + alignment - 1) // alignment * alignment:
            raise ValueError("K3.1 shared block slot differs from the aligned native planner footprint")
