# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic native-interface fixtures, not GPU or performance qualification."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from collector.fpm_forward import runtime_k31, runtime_memory
from collector.fpm_forward.runtime import fpm_memory_observer as legacy
from collector.fpm_forward.runtime_instrumentation import load_instrumentation
from collector.fpm_forward.runtime_observations import _SEMANTICS, _physical_views, validate_observations

from .test_fpm_runner import _cell
from .test_fpm_runtime_memory import _Storage, _typed
from .test_runtime_observations import _mutate, _replace_launch, observation_fixture

pytestmark = pytest.mark.unit

_BLOCKS = 258


@pytest.mark.parametrize("runtime", [None, [], {}, {"version": "0.28.0"}])
def test_unaudited_runtime_does_not_read_k31_manifest(monkeypatch, runtime):
    def unexpected_read(*args, **kwargs):
        raise AssertionError("unrelated runtime read the K3.1 manifest")

    monkeypatch.setattr(Path, "read_text", unexpected_read)
    assert runtime_k31.is_audited_runtime(runtime) is False


@pytest.mark.parametrize(
    "source,digest",
    [
        (
            "vllm/v1/attention/backends/mla/indexer.py",
            "b43f5404f67b02c7e5e205320f44ec3680e0a55541ae7718297944036b20dd60",
        ),
        ("vllm/v1/worker/ubatch_utils.py", "8aef5a51c45d603ac1408d1224301f0cd536d59698975d704f53af84410453dd"),
        (
            "vllm/v1/attention/backends/mla/sparse_utils.py",
            "00085f41c69ade02afc08e1321d9bad764df16dec99412ab9ad096d2f6bb1a08",
        ),
    ],
)
def test_audited_runtime_still_requires_complete_source_map(source, digest):
    manifest = Path(runtime_k31.__file__).parent / "runtime/vllm-kimi-k31.example.json"
    runtime = json.loads(manifest.read_text())["runtime"]
    assert runtime_k31.is_audited_runtime(runtime)
    assert runtime["source_files"].pop(source) == digest
    runtime["source_revision"] = hashlib.sha256(
        json.dumps(runtime["source_files"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert not runtime_k31.is_audited_runtime(runtime)


def _adapter(monkeypatch):
    monkeypatch.setitem(sys.modules, "fpm_memory_observer", legacy)
    adapter = importlib.import_module("collector.fpm_forward.runtime.instrumentation.kimi_k31")
    platform = _typed("vllm.platforms.cuda", "NvmlCudaPlatform")
    platform.get_kv_cache_config_builder_cls = lambda _: "vllm.v1.core.kv_cache_planning.DefaultKVCacheConfigBuilder"
    monkeypatch.setitem(sys.modules, "vllm.platforms", SimpleNamespace(current_platform=platform))
    return adapter


class _Tensor:
    def __init__(self, storage, offset, shape, dtype, element_size, block_stride=512):
        self.storage, self.offset, self.shape = storage, offset, shape
        self.dtype, self.size = dtype, element_size
        self.block_stride = block_stride

    def untyped_storage(self):
        return self.storage

    def element_size(self):
        return self.size

    def storage_offset(self):
        return self.offset // self.size

    def stride(self):
        result, step = [], 1
        for dim in reversed(self.shape[1:]):
            result.append(step)
            step *= dim
        return (self.block_stride // self.size, *reversed(result))


def _native_fixture(
    monkeypatch,
    *,
    uniform=False,
    num_blocks=_BLOCKS,
    scheduler_projection=True,
    attention_block=64,
    payload_scale=1,
    mla_width=None,
    mla_page_rows=1,
    historical_planner=False,
):
    adapter = _adapter(monkeypatch)
    scale = attention_block // 64 * payload_scale
    mla_page = max(128 * scale, attention_block * 656) if mla_width is not None else 128 * scale
    pool_page = max(512 * scale, 2 * mla_page + 128 * scale)
    indexer_alignment = 1 if attention_block == 64 else 64 * payload_scale
    quantum = 64 * payload_scale if historical_planner else indexer_alignment
    if mla_width is not None:
        # Native sparse kernels flatten complete token rows across block
        # gaps; packed fixtures must satisfy both MLA and indexer alignment.
        quantum = math.lcm(quantum, mla_width * max(32, mla_page_rows))
        widest = 2 * mla_page + (128 * scale if uniform else 0)
        pool_page = max(widest, 128)
    pool_page = (pool_page + quantum - 1) // quantum * quantum
    storage = _Storage(1234, num_blocks * pool_page)
    layers, groups, placements = {}, [], []
    for stem, page, width in (
        ("mla", mla_page, mla_width if mla_width is not None else 2 * payload_scale),
        ("indexer", 64 * scale, payload_scale),
        ("kda", 64, None),
    ):
        spec = _typed("vllm.v1.kv_cache_interface", "MambaSpec" if stem == "kda" else "MLAAttentionSpec")
        alignment = 1
        if stem == "mla":
            alignment = mla_width * max(32, mla_page_rows) if mla_width is not None else pool_page
        elif stem == "indexer":
            alignment = indexer_alignment
        spec.get_block_stride_alignment = lambda alignment=alignment: alignment
        spec.block_size, spec.page_size_bytes = (4096 if stem == "kda" else attention_block), page
        if stem == "kda":
            spec.shapes, spec.dtypes = ((1, 6), (1, 2, 2)), ("torch.bfloat16", "torch.float32")
            spec.state_content_size_bytes, spec.page_size_padded = 28, 64
            spec.mamba_cache_mode, spec.num_speculative_blocks = "none", 0
            spec.num_prefill_checkpoint_blocks, spec.prefill_checkpoint_alignment = 1, 64
            spec.max_num_blocks_per_req = lambda *_: 1
        else:
            spec.dtype, spec.cache_dtype_str = "torch.uint8", None if stem == "indexer" else "fp8"
            spec.unpadded_page_size_bytes = attention_block * width
            spec.page_size_padded = page if page > spec.unpadded_page_size_bytes else None
        names = [f"{stem}.{i}" for i in range(2)]
        groups.append(SimpleNamespace(layer_names=names, kv_cache_spec=spec, host_resident=False, is_eagle_group=False))
        placements.append(
            SimpleNamespace(
                size=num_blocks * pool_page,
                layers=names,
                layer_stride=page,
                block_stride=pool_page,
                offset=0,
                host_resident=False,
            )
        )
        for i, name in enumerate(names):
            module, class_name = {
                "kda": ("vllm.models.kimi_k3.nvidia.kda", "KimiK3DeltaAttention"),
                "mla": ("vllm.model_executor.layers.attention.mla_attention", "MLAAttention"),
                "indexer": ("vllm.models.kimi_k3.common.dsa_cache", "KimiK3IndexerCache"),
            }[stem]
            layer = _typed(module, class_name)
            layer.kv_cache = (
                (
                    _Tensor(storage, i * page, (num_blocks, 1, 6), "torch.bfloat16", 2, pool_page),
                    _Tensor(storage, i * page + 12, (num_blocks, 1, 2, 2), "torch.float32", 4, pool_page),
                )
                if stem == "kda"
                else _Tensor(storage, i * page, (num_blocks, attention_block, width), "torch.uint8", 1, pool_page)
            )
            layers[name] = layer
    if uniform:
        # Native packed grouping places MLA and indexer in the SAME token
        # block table while retaining their different per-layer page sizes.
        placements[1].offset = 2 * mla_page
        for name in groups[1].layer_names:
            layers[name].kv_cache.offset += 2 * mla_page
        wrapped = []
        for entries in (groups[:2], groups[2:]):
            spec = _typed("vllm.v1.kv_cache_interface", "UniformTypeKVCacheSpecs")
            spec.kv_cache_specs = {name: entry.kv_cache_spec for entry in entries for name in entry.layer_names}
            spec.block_size = entries[0].kv_cache_spec.block_size
            spec.page_size_bytes = sum(child.page_size_bytes for child in spec.kv_cache_specs.values())
            wrapped.append(
                SimpleNamespace(
                    layer_names=list(spec.kv_cache_specs), kv_cache_spec=spec, host_resident=False, is_eagle_group=False
                )
            )
        groups = wrapped
    config = SimpleNamespace(num_blocks=num_blocks, kv_cache_groups=groups, kv_cache_tensors=placements)
    vllm = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=4096, hf_config=SimpleNamespace(architectures=["KimiK31ForConditionalGeneration"])
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=False, mamba_cache_mode="none"),
        speculative_config=None,
        compilation_config=SimpleNamespace(static_forward_context=layers),
    )
    worker = SimpleNamespace(
        vllm_config=vllm,
        _fpm_cache_initialized=True,
        _fpm_available_cache_bytes=num_blocks * pool_page + 80,
        model_runner=SimpleNamespace(kv_cache_config=config, kv_caches=[x.kv_cache for x in layers.values()]),
    )
    pool = SimpleNamespace(
        num_gpu_blocks=num_blocks,
        get_num_free_blocks=lambda: (num_blocks - 1),
        null_block=SimpleNamespace(is_null=True, block_id=0),
    )
    scheduler = SimpleNamespace(
        vllm_config=vllm,
        kv_cache_manager=SimpleNamespace(
            block_pool=pool,
            watermark_blocks=0,
            coordinator=SimpleNamespace(single_type_managers=[SimpleNamespace(block_pool=pool) for _ in groups]),
        ),
    )
    scheduler_config = copy.deepcopy(config)
    if uniform and scheduler_projection:
        for group in scheduler_config.kv_cache_groups:
            group.kv_cache_spec = next(iter(group.kv_cache_spec.kv_cache_specs.values()))
    cache, scheduled = adapter.worker_memory(worker), adapter.scheduler_memory(scheduler, scheduler_config)
    for record in (cache, scheduled):
        record["pool_id"] = "pool"
        for group in record["groups"]:
            group.update(pool_id="pool", extra_retained_tokens=0, attention_chunk_size=None)
    cache["semantics"] = {**_SEMANTICS, "retention": "full_or_state"}
    scheduled.update(group_pool_ids=["pool"] * len(groups), permanent_reserved_block_ids=[0])
    return cache, scheduled, worker


def test_native_mixed_state_and_overlaid_groups_charge_actual_padded_pool(monkeypatch):
    cache, scheduled, _ = _native_fixture(monkeypatch)
    groups, accounting = _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)
    assert accounting["page_size_bytes"] == 512
    assert [group["kind"] for group in groups] == ["attention", "attention", "state"]
    assert groups[-1]["blocks_per_request"] == 1
    assert groups[-1]["page_size_bytes"] == 512
    assert [v["dtype"] for v in cache["layer_components"]["kda.0"]] == ["torch.bfloat16", "torch.float32"]
    assert cache["allocated_cache_bytes"] == _BLOCKS * 512
    assert cache["groups"][-1]["state_content_size_bytes"] == 28
    assert cache["groups"][-1]["spec_page_size_bytes"] == 64


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("truncated", [False, True])
def test_direct_attention_views_cover_native_payload_with_optional_page_padding(monkeypatch, padded, truncated):
    cache, scheduled, worker = _native_fixture(monkeypatch)
    spec = worker.model_runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec
    spec.unpadded_page_size_bytes = 64 if padded else 128
    for name in ("mla.0", "mla.1"):
        tensor = worker.vllm_config.compilation_config.static_forward_context[name].kv_cache
        tensor.shape = (_BLOCKS, 64, (2 if padded else 1) if truncated else spec.unpadded_page_size_bytes // 64)
    cache = _adapter(monkeypatch).worker_memory(worker)
    cache["pool_id"] = "pool"
    cache["semantics"] = {**_SEMANTICS, "retention": "full_or_state"}
    for group in cache["groups"]:
        group.update(pool_id="pool", extra_retained_tokens=0, attention_chunk_size=None)
    scheduled["groups"][0].update(unpadded_page_size_bytes=spec.unpadded_page_size_bytes)
    if truncated:
        with pytest.raises(ValueError, match="attention.*payload"):
            _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)
    else:
        _, accounting = _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)
        assert cache["groups"][0]["unpadded_page_size_bytes"] == spec.unpadded_page_size_bytes
        assert cache["groups"][0]["spec_page_size_bytes"] == 128
        assert accounting["page_size_bytes"] == 512
        assert cache["allocated_cache_bytes"] == _BLOCKS * 512


@pytest.mark.parametrize("elements", [3, 4])
def test_mixed_state_component_offsets_must_be_element_aligned(monkeypatch, elements):
    cache, scheduled, _ = _native_fixture(monkeypatch)
    for record in (cache, scheduled):
        state = record["groups"][-1]
        state["state_shapes"][0] = [elements]
        state["state_content_size_bytes"] = elements * 2 + 16
    for name in cache["groups"][-1]["layer_names"]:
        convolution, recurrence = cache["layer_components"][name]
        convolution.update(shape=[_BLOCKS, elements], stride_bytes=[512, 2])
        recurrence["storage_offset_bytes"] = convolution["storage_offset_bytes"] + elements * 2
    if elements == 3:
        with pytest.raises(ValueError, match="offsets"):
            _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)
    else:
        assert (
            _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)[0][-1]["blocks_per_request"]
            == 1
        )


@pytest.mark.parametrize("omit", ["state", "attention"])
def test_complete_native_layout_requires_both_attention_and_kda_state(monkeypatch, omit):
    cache, scheduled, _ = _native_fixture(monkeypatch)
    omitted = {name for group in cache["groups"] if group["kind"] == omit for name in group["layer_names"]}
    for record in (cache, scheduled):
        record["groups"] = [group for group in record["groups"] if not omitted.intersection(group["layer_names"])]
    scheduled["group_pool_ids"] = ["pool"] * len(scheduled["groups"])
    cache["tensor_allocations"] = [a for a in cache["tensor_allocations"] if not omitted.intersection(a["layers"])]
    for name in omitted:
        del cache["layer_components"][name]
    with pytest.raises(ValueError, match="requires KDA state and attention"):
        _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)


def test_native_uniform_wrapper_preserves_one_attention_block_table(monkeypatch):
    cache, scheduled, _ = _native_fixture(monkeypatch, uniform=True)
    groups, accounting = _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)
    assert len(groups) == 2
    assert groups[0]["kind"] == "attention" and groups[0]["num_layers"] == 4
    assert groups[1]["kind"] == "state" and groups[1]["blocks_per_request"] == 1
    assert accounting["page_size_bytes"] == 512
    assert cache["groups"][0]["spec_page_size_bytes"] == 384
    assert cache["groups"][0]["layer_specs"]["indexer.0"]["spec_page_size_bytes"] == 64
    cache["tensor_allocations"][1]["offset"] = 128
    for name in ("indexer.0", "indexer.1"):
        cache["layer_components"][name][0]["storage_offset_bytes"] -= 128
    with pytest.raises(ValueError, match="within one group overlap"):
        _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)


def test_raw_uniform_wrapper_reads_children_without_abstract_scalar_property(monkeypatch):
    _, _, worker = _native_fixture(monkeypatch, uniform=True)
    observer = importlib.import_module("collector.fpm_forward.runtime.instrumentation.observer")
    config = worker.model_runner.kv_cache_config

    def abstract_state_content(_):
        raise NotImplementedError

    for group in config.kv_cache_groups:
        monkeypatch.setattr(
            type(group.kv_cache_spec), "state_content_size_bytes", property(abstract_state_content), raising=False
        )
    assert "kv_cache_specs" not in observer._raw_cache(config)["groups"][0]
    raw = observer._raw_cache(config, kimi_k31=True)
    assert raw["num_blocks"] == _BLOCKS
    assert raw["groups"][0]["page_size_bytes"] == 384
    children = raw["groups"][0]["kv_cache_specs"]
    assert set(children) == set(raw["groups"][0]["layer_names"])
    assert children["mla.0"]["page_size_bytes"] == 128
    assert children["indexer.0"]["page_size_bytes"] == 64
    state = raw["groups"][1]["kv_cache_specs"]["kda.0"]
    assert state["state_content_size_bytes"] == 28
    assert state["dtypes"] == ["torch.bfloat16", "torch.float32"]
    assert raw["tensor_allocations"][1]["offset"] == 256
    child = config.kv_cache_groups[1].kv_cache_spec.kv_cache_specs["kda.0"]
    del child.state_content_size_bytes
    monkeypatch.setattr(type(child), "state_content_size_bytes", property(abstract_state_content), raising=False)
    with pytest.raises(NotImplementedError):
        observer._raw_cache(config, kimi_k31=True)


def test_scheduler_projection_uses_observed_representative_not_serialized_key_order(monkeypatch):
    cache, scheduled, _ = _native_fixture(monkeypatch, uniform=True, scheduler_projection=True)
    cache = json.loads(json.dumps(cache, sort_keys=True))
    assert next(iter(cache["groups"][0]["layer_specs"])) == "indexer.0"
    assert cache["groups"][0]["representative_layer"] == "mla.0"
    groups, accounting = _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)
    assert len(groups) == 2 and groups[0]["num_layers"] == 4
    assert accounting["page_size_bytes"] == 512


@pytest.mark.parametrize("field", ["layer_names", "pool_id", "kind", "layer_classes"])
def test_scheduler_projection_rejects_child_group_metadata(monkeypatch, field):
    cache, scheduled, _ = _native_fixture(monkeypatch, uniform=True, scheduler_projection=True)
    group = cache["groups"][0]
    value = ["mla.0"] if field == "layer_names" else group[field]
    group["layer_specs"][group["representative_layer"]][field] = value
    if field == "layer_names":
        scheduled["groups"][0][field] = value
    with pytest.raises(ValueError, match="group metadata"):
        _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)


@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("block,declared", [(32, 32), (32, 4096), (4096, 32)])
def test_state_page_must_cover_reviewed_context(monkeypatch, uniform, block, declared):
    cache, scheduled, _ = _native_fixture(monkeypatch, uniform=uniform)
    for record in (cache, scheduled):
        state = record["groups"][-1]
        state["block_size_tokens"] = block
        for spec in state.get("layer_specs", {"state": state}).values():
            spec.update(block_size_tokens=block, max_model_len=declared)
    with pytest.raises(ValueError, match="one non-speculative state page"):
        _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda c, s: c["groups"][0].pop("representative_layer"), "observed representative"),
        (lambda c, s: c["groups"][0].update(representative_layer="indexer.0"), "geometry disagrees"),
        (lambda c, s: s["groups"][0].update(spec_page_size_bytes=129), "geometry disagrees"),
        (lambda c, s: s["groups"][0]["layer_names"].pop(), "geometry disagrees"),
        (lambda c, s: c["groups"][0]["layer_specs"]["indexer.0"].update(block_size_tokens=8), "incompatible per-layer"),
    ],
)
def test_scheduler_projection_retains_exact_native_geometry_checks(monkeypatch, mutation, match):
    cache, scheduled, _ = _native_fixture(monkeypatch, uniform=True, scheduler_projection=True)
    mutation(cache, scheduled)
    with pytest.raises(ValueError, match=match):
        _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)


def _kernel_view_fixture(
    monkeypatch, *, indexer_width=16, mla_width=None, mla_page_rows=1, attention_block=128, num_blocks=_BLOCKS
):
    cache, scheduled, _ = _native_fixture(
        monkeypatch,
        uniform=True,
        scheduler_projection=True,
        attention_block=attention_block,
        num_blocks=num_blocks,
        payload_scale=indexer_width,
        mla_width=mla_width,
        mla_page_rows=mla_page_rows,
    )
    cache["kernel_block_views"] = {}
    stride = cache["tensor_allocations"][0]["block_stride"] // (64 * indexer_width)
    for name in ("indexer.0", "indexer.1"):
        cache["layer_components"][name][0].update(
            shape=[(num_blocks - 1) * stride + attention_block // 64, 64, indexer_width],
            stride_bytes=[64 * indexer_width, indexer_width, 1],
        )
        cache["kernel_block_views"][name] = {
            "attention_group_class": "vllm.v1.worker.utils.AttentionGroup",
            "backend_class": "vllm.models.kimi_k3.common.dsa_cache.KimiK3IndexerBackend",
            "kernel_block_size": 64,
            "kernel_block_stride": stride,
            "kernel_block_offsets": list(range(attention_block // 64)),
            # CP1: ceil(4096 / 128) manager entries, aligned to 128
            # tokens, then two kernel entries per manager block.
            "kernel_block_table_shape": [1, 8, 64],
            "kernel_block_table_dtype": "torch.int32",
            "maps_slot_mapping": False,
            "writes_kv_cache_from_block_table": True,
        }
    return cache, scheduled


def test_native_indexer_kernel_view_charges_only_actual_shared_allocation(monkeypatch):
    cache, scheduled = _kernel_view_fixture(monkeypatch)
    groups, accounting = _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096, sequences=8)
    assert len(groups) == 2
    assert accounting["num_blocks"] == _BLOCKS and accounting["page_size_bytes"] == 16384
    assert cache["allocated_cache_bytes"] == _BLOCKS * 16384
    assert cache["layer_components"]["indexer.0"][0]["shape"][0] == (_BLOCKS - 1) * 16 + 2


@pytest.mark.parametrize("payload,padded", [(1920, 2048), (2048, 4096)])
def test_strided_indexer_views_cover_unpadded_payload_and_keep_pool_padding(monkeypatch, payload, padded):
    cache, scheduled = _kernel_view_fixture(monkeypatch)
    # Each indexer addresses 128 * 16 = 2048 bytes. Its padded footprint
    # may include padding before the next layer in this pool.
    group = cache["groups"][0]
    for name in ("indexer.0", "indexer.1"):
        group["layer_specs"][name].update(spec_page_size_bytes=padded, unpadded_page_size_bytes=payload)
    group["spec_page_size_bytes"] = sum(child["spec_page_size_bytes"] for child in group["layer_specs"].values())
    cache["tensor_allocations"][1]["layer_stride"] = padded
    cache["layer_components"]["indexer.1"][0]["storage_offset_bytes"] = 8192 + padded
    if payload == 2048:
        _, accounting = _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096, sequences=8)
        assert accounting["page_size_bytes"] == 16384
        assert cache["allocated_cache_bytes"] == _BLOCKS * 16384
    else:
        with pytest.raises(ValueError, match="layer page coverage"):
            _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096, sequences=8)


def test_native_kernel_table_width_includes_context_alignment(monkeypatch):
    cache, scheduled = _kernel_view_fixture(monkeypatch, attention_block=192)
    for record in (cache, scheduled):
        state = record["groups"][-1]
        for spec in state.get("layer_specs", dict.fromkeys(state["layer_names"], state)).values():
            spec.update(block_size_tokens=4225, max_model_len=4225)
        state["block_size_tokens"] = 4225
    # ceil(4225 / 192) = 23 manager blocks; 128-token alignment grows
    # the width to 24, with three 64-token kernel entries per block.
    for mapping in cache["kernel_block_views"].values():
        mapping["kernel_block_table_shape"][-1] = 72
    assert (
        _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4225, sequences=8)[1]["num_blocks"]
        == _BLOCKS
    )
    cache["kernel_block_views"]["indexer.0"]["kernel_block_table_shape"][-1] = 69
    with pytest.raises(ValueError, match="kernel-block table"):
        _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4225, sequences=8)


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda c: c["kernel_block_views"].pop("indexer.0"), "coverage"),
        (lambda c: c["kernel_block_views"]["indexer.0"].update(kernel_block_stride=15), "stride"),
        (lambda c: c["kernel_block_views"]["indexer.0"].update(kernel_block_size=3), "subdivision"),
        (lambda c: c["kernel_block_views"]["indexer.0"].update(kernel_block_offsets=[0, 2]), "offsets"),
        (lambda c: c["kernel_block_views"]["indexer.0"].update(kernel_block_table_dtype="torch.int64"), "table"),
        (lambda c: c["kernel_block_views"]["indexer.0"].update(kernel_block_table_shape=[1, 8, 31]), "table"),
        (lambda c: c["kernel_block_views"]["indexer.0"].update(backend_class="other.Backend"), "address mapping"),
        (
            lambda c: c["kernel_block_views"]["indexer.0"].update(writes_kv_cache_from_block_table=False),
            "address mapping",
        ),
        (lambda c: c["kernel_block_views"].update({"unknown.layer": {}}), "layer coverage"),
        (lambda c: c["layer_components"]["indexer.0"][0].update(shape=[(_BLOCKS - 1) * 16 + 1, 64, 16]), "coverage"),
        (lambda c: c["layer_components"]["indexer.0"][0].update(stride_bytes=[31, 16, 1]), "stride"),
        (lambda c: c["layer_components"]["indexer.0"][0].update(storage_offset_bytes=8193), "offsets"),
        (lambda c: c["tensor_allocations"][1].update(layer_stride=32), "overlap"),
    ],
)
def test_kernel_view_mapping_cannot_hide_pool_or_layer_corruption(monkeypatch, mutation, match):
    cache, scheduled = _kernel_view_fixture(monkeypatch)
    mutation(cache)
    with pytest.raises(ValueError, match=match):
        _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096, sequences=8)


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda g: g["layer_specs"].pop("indexer.0"), "every native per-layer"),
        (lambda g: g.update(spec_page_size_bytes=385), "page sum"),
        (lambda g: g["layer_specs"]["indexer.0"].update(block_size_tokens=8), "incompatible per-layer"),
    ],
)
def test_native_uniform_wrapper_requires_exact_child_geometry(monkeypatch, mutation, match):
    cache, scheduled, _ = _native_fixture(monkeypatch, uniform=True)
    mutation(cache["groups"][0])
    with pytest.raises(ValueError, match=match):
        _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda c, s: c["layer_components"]["kda.0"].pop(), "component count"),
        (lambda c, s: c["layer_components"]["kda.0"][1].update(dtype="torch.uint8"), "shape/dtype"),
        (lambda c, s: c["layer_components"]["kda.0"][1].update(storage_offset_bytes=0), "offsets"),
        (lambda c, s: c["layer_components"]["kda.0"][0]["stride_bytes"].__setitem__(0, 256), "coverage"),
        (lambda c, s: c["tensor_allocations"][-1].update(layer_stride=32), "overlap"),
        (lambda c, s: c["tensor_allocations"][-1].update(block_stride=64), "block-outer"),
        (lambda c, s: c["tensor_allocations"][-1].update(host_resident=True), "device"),
        (lambda c, s: c["tensor_allocations"].pop(), "omit"),
        (lambda c, s: c["layer_components"]["mla.0"][0]["shape"].__setitem__(0, _BLOCKS * 2), "coverage"),
        (lambda c, s: s["groups"][-1].update(mamba_cache_mode="align"), "geometry"),
    ],
)
def test_native_component_or_allocation_corruption_is_rejected(monkeypatch, mutation, match):
    cache, scheduled, _ = _native_fixture(monkeypatch)
    mutation(cache, scheduled)
    with pytest.raises(ValueError, match=match):
        _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)


def test_uniform_attention_child_cannot_override_parent_kind_with_state_components(monkeypatch):
    cache, scheduled, _ = _native_fixture(monkeypatch, uniform=True)
    child = cache["groups"][0]["layer_specs"]["mla.0"]
    child.update(kind="state", state_shapes=[[4, 8], [4, 4]], state_dtypes=["torch.bfloat16", "torch.float32"])
    component = cache["layer_components"]["mla.0"][0]
    convolution = {
        **component,
        "shape": [_BLOCKS, 4, 8],
        "stride_bytes": [512, 16, 2],
        "dtype": "torch.bfloat16",
        "element_size_bytes": 2,
    }
    recurrence = {
        **component,
        "shape": [_BLOCKS, 4, 4],
        "stride_bytes": [512, 16, 4],
        "dtype": "torch.float32",
        "element_size_bytes": 4,
        "storage_offset_bytes": 64,
    }
    cache["layer_components"]["mla.0"] = [convolution, recurrence]
    with pytest.raises(ValueError, match="group metadata"):
        _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)


def test_nonuniform_group_cannot_override_its_geometry_with_child_specs(monkeypatch):
    cache, scheduled, _ = _native_fixture(monkeypatch)
    for record in (cache, scheduled):
        record["groups"][0]["layer_specs"] = {"mla.0": {"block_size_tokens": 1}}
    cache["layer_components"]["mla.0"][0]["shape"][1] = 1
    with pytest.raises(ValueError, match="per-layer specs require a native uniform group"):
        _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)
    with pytest.raises(ValueError, match="per-layer specs require a native uniform group"):
        runtime_k31.validate_views(cache, "fp8", _BLOCKS, 512)


def test_kernel_offsets_reject_huge_geometry_without_allocating_from_it(monkeypatch):
    cache, _ = _kernel_view_fixture(monkeypatch)
    mapping = cache["kernel_block_views"]["indexer.0"]
    # Prevent a regression from attempting a multi-petabyte list in the test.
    monkeypatch.setattr(
        runtime_k31, "range", lambda *_: pytest.fail("range allocation from untrusted geometry"), raising=False
    )
    with pytest.raises(ValueError, match="kernel-block offsets"):
        runtime_k31._kernel_view_geometry(mapping, {"block_size_tokens": 2**53}, {}, _BLOCKS, 512, 64)


@pytest.mark.parametrize("mutation", ["none", "out_of_bounds", "overlap"])
def test_legacy_resource_resolver_cannot_accept_native_k31_layouts(tmp_path, monkeypatch, mutation):
    from .test_fpm_runtime_memory import _edit_memory, _evidence, _resolve

    monkeypatch.setattr(legacy, "_offloader_type", lambda: "vllm.model_executor.offloader.base.NoopOffloader")
    cell = replace(_evidence(tmp_path, monkeypatch), kv_cache_dtype="fp8")
    cache, scheduled, _ = _native_fixture(monkeypatch)
    if mutation == "out_of_bounds":
        cache["tensor_allocations"][0]["offset"] = 512
    elif mutation == "overlap":
        cache["tensor_allocations"][0]["layer_stride"] = 64

    def edit(record):
        record["cache"] = copy.deepcopy(cache if record["kind"] == "worker" else scheduled)
        record["resolved_config"]["cache_config"]["cache_dtype"] = "fp8"

    _edit_memory(tmp_path, edit)
    if mutation != "none":
        match = "exceeds its pool block slot" if mutation == "out_of_bounds" else "within one group overlap"
        with pytest.raises(ValueError, match=match):
            _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)
    with pytest.raises(ValueError, match="require the source-bound runtime observation importer"):
        _resolve(cell, tmp_path)


@pytest.mark.parametrize(
    "key,value",
    [
        ("mamba_cache_mode", "align"),
        ("num_speculative_blocks", 1),
        ("blocks_per_request", 2),
        ("block_size_tokens", 128),
    ],
)
def test_native_state_mode_cannot_be_relabelled_fixed_one_page(monkeypatch, key, value):
    cache, scheduled, _ = _native_fixture(monkeypatch)
    for record in (cache, scheduled):
        record["groups"][-1][key] = value
    with pytest.raises(ValueError, match="one non-speculative state page"):
        _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096)


def _moe(*, indices=(1,)):
    evidence = {
        "enumeration": "model.named_modules:RoutedExperts",
        "expected_layer_names": ["model.layers.1.experts"],
        "layers": [
            {
                "name": "model.layers.1.experts",
                "layer_type": "vllm.model_executor.layers.fused_moe.routed_experts.RoutedExperts",
                "method_type": "vllm.model_executor.layers.quantization.mxfp4.Mxfp4MoEMethod",
                "kernel_type": "vllm.model_executor.layers.fused_moe.modular_kernel.FusedMoEKernel",
                "backend": "FLASHINFER_TRTLLM_MXFP4_MXFP8",
                "descriptors": {
                    x: {"dtype": d} for x, d in (("_a1", "mxfp8"), ("_a2", "mxfp8"), ("_w1", "mxfp4"), ("_w2", "mxfp4"))
                },
                "weight_shapes": {"w13_weight": [8, 64, 32], "w2_weight": [8, 32, 64]},
            }
        ],
    }
    layer = evidence["layers"][0]
    evidence["layers"] = [{**copy.deepcopy(layer), "name": f"model.layers.{index}.experts"} for index in indices]
    evidence["expected_layer_names"] = [item["name"] for item in evidence["layers"]]
    return evidence


def _decoder_cache_names(value):
    """Give synthetic native views the decoder ownership in our four-layer config."""
    names = {
        **{f"kda.{i}": f"model.layers.{i}.self_attn" for i in range(2)},
        **{f"mla.{i}": f"model.layers.{i + 2}.self_attn.attn" for i in range(2)},
        **{f"indexer.{i}": f"model.layers.{i + 2}.self_attn.indexer.k_cache" for i in range(2)},
    }
    if isinstance(value, str):
        return names.get(value, value)
    if isinstance(value, list):
        return [_decoder_cache_names(item) for item in value]
    if isinstance(value, dict):
        return {_decoder_cache_names(key): _decoder_cache_names(item) for key, item in value.items()}
    return value


@pytest.mark.parametrize("wrapped", [False, True])
def test_initialized_moe_coverage_matches_independent_config_inventory(wrapped):
    config = {"num_hidden_layers": 7, "num_experts": 8, "first_k_dense_replace": 2, "moe_layer_freq": 2}
    if wrapped:
        config = {"text_config": config}
    complete = _moe(indices=(2, 4, 6))
    assert runtime_k31.moe_precision(complete, model_config=config) == "w4a8_mxfp4_mxfp8_trtllm"
    # Dropping the layer from both worker-generated lists used to pass.
    for indices in ((2, 6), (0, 2, 4, 6), (2, 4, 5), (1, 3, 5)):
        with pytest.raises(ValueError, match="model configuration inventory"):
            runtime_k31.moe_precision(_moe(indices=indices), model_config=config)


def test_initialized_moe_inventory_uses_native_config_defaults():
    config = {"num_hidden_layers": 3, "num_experts": 8}
    assert runtime_k31.moe_precision(_moe(indices=(0, 1, 2)), model_config=config) == "w4a8_mxfp4_mxfp8_trtllm"
    with pytest.raises(ValueError, match="model configuration inventory"):
        runtime_k31.moe_precision(_moe(indices=(1, 2)), model_config=config)


@pytest.mark.parametrize("first,frequency,indices", [(0, 3, (0, 3, 6)), (2, 3, (3, 6)), (6, 3, (6,))])
def test_moe_inventory_count_includes_only_eligible_decoder_indices(first, frequency, indices):
    config = {"num_hidden_layers": 7, "num_experts": 8, "first_k_dense_replace": first, "moe_layer_freq": frequency}
    assert runtime_k31.moe_precision(_moe(indices=indices), model_config=config) == "w4a8_mxfp4_mxfp8_trtllm"


def test_moe_inventory_rejects_huge_declared_layer_count_without_enumeration(monkeypatch):
    def forbidden_range(*args):
        raise AssertionError("inventory validation enumerated the declared decoder range")

    monkeypatch.setattr(runtime_k31, "range", forbidden_range, raising=False)
    config = {"num_hidden_layers": 2**53, "num_experts": 8}
    with pytest.raises(ValueError, match="model configuration inventory"):
        runtime_k31.moe_precision(_moe(), model_config=config)


def test_initialized_expert_arithmetic_selects_exact_mode_and_rejects_metadata_guess():
    evidence = _moe()
    assert runtime_k31.moe_precision(evidence) == "w4a8_mxfp4_mxfp8_trtllm"
    config = {
        "model_config": {
            "dtype": "bfloat16",
            "quantization": "mxfp4",
            "architectures": ["KimiK31ForConditionalGeneration"],
        },
        "quantization_config": {"type": "vllm.model_executor.layers.quantization.mxfp4.Mxfp4Config"},
    }
    cell = replace(_cell(), gemm_quant_mode="bfloat16", moe_quant_mode="w4a8_mxfp4_mxfp8_trtllm")
    runtime_memory._validate_precision(config, cell, evidence=evidence)
    with pytest.raises(ValueError, match="initialized MoE backend"):
        runtime_memory._validate_precision(config, cell)
    for mode in ("w4a16_mxfp4", "w4a8_mxfp4_mxfp8", "bfloat16"):
        with pytest.raises(ValueError, match="planned GEMM/MoE"):
            runtime_memory._validate_precision(config, replace(cell, moe_quant_mode=mode), evidence=evidence)


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda e: e["layers"][0]["descriptors"]["_a2"].update(dtype="None"), "activation/weight"),
        (lambda e: e["layers"][0]["descriptors"]["_w2"].update(dtype="nvfp4"), "activation/weight"),
        (lambda e: e["layers"][0].update(backend="FLASHINFER_TRTLLM_MXFP4_BF16"), "backend"),
        (lambda e: e["layers"][0].update(kernel_type="NoneType"), "method/kernel"),
        (lambda e: e["expected_layer_names"].append("unobserved.experts"), "coverage"),
        (lambda e: e["layers"].append(copy.deepcopy(e["layers"][0])), "coverage"),
    ],
)
def test_initialized_precision_is_not_inferred_from_model_dtype(mutation, match):
    evidence = _moe()
    mutation(evidence)
    with pytest.raises(ValueError, match=match):
        runtime_k31.moe_precision(evidence)


@pytest.mark.parametrize("name", [None, "", " ", 42, [], {}])
@pytest.mark.parametrize("target", ["both", "expected", "observed"])
def test_initialized_moe_requires_actual_layer_names(name, target):
    evidence = _moe()
    if target in {"both", "expected"}:
        evidence["expected_layer_names"] = [name]
    if target in {"both", "observed"}:
        evidence["layers"][0]["name"] = name
    with pytest.raises(ValueError, match="layer names must be nonempty strings"):
        runtime_k31.moe_precision(evidence)


@pytest.mark.parametrize(
    "source",
    [
        "vllm/v1/kv_cache_interface.py",
        "vllm/v1/worker/block_table.py",
        "vllm/model_executor/layers/attention/sparse_mla_attention.py",
        "vllm/v1/core/kv_cache_config_builder.py",
        "vllm/platforms/__init__.py",
        "vllm/platforms/interface.py",
        "vllm/platforms/cuda.py",
    ],
)
def test_preview_bundle_uses_exact_source_map_not_invented_git_commit(source):
    path = Path(runtime_k31.__file__).parent / "runtime/vllm-kimi-k31.example.json"
    bundle = load_instrumentation(path)
    assert runtime_k31.is_audited_runtime(bundle.manifest["runtime"])
    altered = copy.deepcopy(bundle.manifest["runtime"])
    assert source in altered["source_files"]
    assert (
        altered["source_revision"]
        == hashlib.sha256(
            json.dumps(altered["source_files"], sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    )
    altered["source_files"][source] = "0" * 64
    assert not runtime_k31.is_audited_runtime(altered)
    altered["source_files"].pop(source)
    assert not runtime_k31.is_audited_runtime(altered)
    assert "instrumentation/kimi_k31.py" in bundle.files
    assert json.loads(path.read_text())["runtime"]["version"] == runtime_k31.VERSION


def test_native_expert_enumeration_requires_every_initialized_kimi_moe(monkeypatch):
    adapter = _adapter(monkeypatch)
    routed = _typed("vllm.model_executor.layers.fused_moe.routed_experts", "RoutedExperts")
    kimi = _typed("vllm.models.kimi_k3.nvidia.model", "KimiMoE")
    method = _typed("vllm.model_executor.layers.quantization.mxfp4", "Mxfp4MoEMethod")
    method.moe_kernel = _typed("vllm.model_executor.layers.fused_moe.modular_kernel", "FusedMoEKernel")
    method.mxfp4_backend = SimpleNamespace(name="FLASHINFER_TRTLLM_MXFP4_MXFP8")
    method.moe_quant_config = SimpleNamespace(
        **{
            key: SimpleNamespace(dtype=dtype)
            for key, dtype in (("_a1", "mxfp8"), ("_a2", "mxfp8"), ("_w1", "mxfp4"), ("_w2", "mxfp4"))
        }
    )
    routed.quant_method = method
    routed.w13_weight, routed.w2_weight = SimpleNamespace(shape=(8, 64, 32)), SimpleNamespace(shape=(8, 32, 64))
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.layers.fused_moe.routed_experts", SimpleNamespace(RoutedExperts=type(routed))
    )
    monkeypatch.setitem(sys.modules, "vllm.models.kimi_k3.nvidia.model", SimpleNamespace(KimiMoE=type(kimi)))
    modules = {"layer.1.moe": kimi, "layer.1.moe.experts": routed}
    owner = SimpleNamespace(model_runner=SimpleNamespace(model=SimpleNamespace(named_modules=lambda: modules.items())))
    evidence = adapter.initialized_moe(owner)
    assert evidence["expected_layer_names"] == ["layer.1.moe.experts"]
    assert runtime_k31.moe_precision(evidence) == "w4a8_mxfp4_mxfp8_trtllm"
    method.moe_quant_config._a2.dtype = None
    with pytest.raises(ValueError, match="activation/weight"):
        runtime_k31.moe_precision(adapter.initialized_moe(owner))
    modules["layer.2.moe"] = type(kimi)()
    with pytest.raises(ValueError, match="exactly one audited RoutedExperts"):
        adapter.initialized_moe(owner)


@pytest.mark.parametrize("setting,value", [("enable_prefix_caching", True), ("mamba_cache_mode", "align")])
def test_observer_preserves_unsupported_runtime_mode_as_failure(monkeypatch, setting, value):
    adapter = _adapter(monkeypatch)
    _, _, worker = _native_fixture(monkeypatch)
    setattr(worker.vllm_config.cache_config, setting, value)
    with pytest.raises(ValueError, match="prefix caching off"):
        adapter.worker_memory(worker)


@pytest.mark.parametrize(
    "changed_source",
    ["vllm/v1/worker/block_table.py", "vllm/v1/attention/backends/mla/indexer.py", "vllm/v1/worker/ubatch_utils.py"],
)
def test_preview_source_digest_checks_actual_files_and_wheel_commit(monkeypatch, tmp_path, changed_source):
    _adapter(monkeypatch)
    observer = importlib.import_module("collector.fpm_forward.runtime.instrumentation.observer")
    caller = tmp_path / "utils.py"
    caller.write_text("# synthetic caller source identity fixture\n")
    path = tmp_path / "block_table.py"
    path.write_text("# synthetic block-table helper source identity fixture\n")
    installed_files = {"vllm/v1/worker/utils.py": caller, "vllm/v1/worker/block_table.py": path}
    indexer = tmp_path / "indexer.py"
    indexer.write_text("# synthetic inherited indexer source identity fixture\n")
    installed_files["vllm/v1/attention/backends/mla/indexer.py"] = indexer
    helper = tmp_path / "ubatch_utils.py"
    helper.write_text("# synthetic microbatch helper source identity fixture\n")
    installed_files["vllm/v1/worker/ubatch_utils.py"] = helper
    source_map = {name: hashlib.sha256(source.read_bytes()).hexdigest() for name, source in installed_files.items()}
    source_revision = hashlib.sha256(json.dumps(source_map, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = {
        "runtime": {"version": runtime_k31.VERSION, "source_revision": source_revision, "source_files": source_map}
    }
    monkeypatch.setattr(legacy.importlib.metadata, "version", lambda _: runtime_k31.VERSION)
    monkeypatch.setattr(legacy, "_installed_file", installed_files.__getitem__)
    real_import = legacy.importlib.import_module
    build = SimpleNamespace(__commit_id__="g266e88c05")
    monkeypatch.setattr(
        legacy.importlib, "import_module", lambda name: build if name == "vllm._version" else real_import(name)
    )
    payload = {"launch": {"deployment": {"image": "fixture@sha256:" + "a" * 64}}}
    observer._runtime(payload, manifest, runtime_k31.VERSION)
    assert payload["source_identity"]["vllm_commit_id"] == "g266e88c05"
    assert payload["runtime"]["source_files"] == source_map
    installed_files[changed_source].write_text("# changed after source audit\n")
    with pytest.raises(ValueError, match="source hash differs: " + changed_source):
        observer._runtime(payload, manifest, runtime_k31.VERSION)
    assert hashlib.sha256(caller.read_bytes()).hexdigest() == source_map["vllm/v1/worker/utils.py"]
    build.__commit_id__ = "g99999999"
    with pytest.raises(ValueError, match="VCS identifier contradicts"):
        observer._runtime(payload, manifest, runtime_k31.VERSION)


def _complete_fixture(
    tmp_path,
    monkeypatch,
    *,
    workload_kind="decode",
    packed_indexer=False,
    separate_attention=False,
    mla_latent=512,
    mla_rope=64,
    indexer_dim=128,
    num_blocks=_BLOCKS,
    historical_planner=False,
):
    path, launches = observation_fixture(tmp_path, version=runtime_k31.VERSION)
    launch = launches["tp2"]
    model_path = Path(launch["model_config"]["path"])
    model_path.write_text(
        json.dumps(
            {
                "architectures": ["KimiK31ForConditionalGeneration"],
                "text_config": {
                    "num_hidden_layers": 4,
                    "kv_lora_rank": mla_latent,
                    "qk_rope_head_dim": mla_rope,
                    "qk_nope_head_dim": 256 if mla_rope == 0 else 128,
                    "num_experts": 8,
                    "first_k_dense_replace": 1,
                    "linear_attn_config": {
                        "kda_layers": [1, 2],
                        "full_attn_layers": [3, 4],
                        "use_full_rank_gate": True,
                        "num_heads": 2,
                        "head_dim": 2,
                        "short_conv_kernel_size": 2,
                    },
                    "dsa_config": {
                        "dsa_layers": [3, 4],
                        "index_rope_dim": 0 if mla_rope == 0 else 64,
                        **({} if indexer_dim == "absent" else {"index_head_dim": indexer_dim}),
                    },
                },
            }
        )
    )
    launch["model_config"]["sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    launch["worker_type"] = workload_kind
    launch["precision"].update(
        gemm_quant_mode="bfloat16",
        moe_quant_mode="w4a8_mxfp4_mxfp8_trtllm",
        kvcache_quant_mode="fp8",
        attention_backend="trtllm_mla",
    )
    _replace_launch(path, launches)
    manifest_path = tmp_path / "manifest.yaml"
    manifest = json.loads(manifest_path.read_text())
    pinned = json.loads((Path(runtime_k31.__file__).parent / "runtime/vllm-kimi-k31.example.json").read_text())[
        "runtime"
    ]
    if historical_planner:
        for name in ("v1/core/kv_cache_config_builder", "platforms/__init__", "platforms/interface", "platforms/cuda"):
            del pinned["source_files"][f"vllm/{name}.py"]
        pinned["source_revision"] = runtime_k31.LEGACY_SOURCE_REVISION
        assert runtime_k31.is_audited_runtime(pinned)
    manifest["runtime"] = pinned
    manifest_path.write_text(json.dumps(manifest))
    bundle = load_instrumentation(manifest_path)
    indexer_width = (64 if indexer_dim == "absent" else indexer_dim or 128) + 4
    if packed_indexer:
        cache, scheduled = _kernel_view_fixture(
            monkeypatch, indexer_width=indexer_width, mla_width=mla_latent + mla_rope, num_blocks=num_blocks
        )
        for mapping in cache["kernel_block_views"].values():
            mapping["kernel_block_table_shape"][1] = launch["collection"]["max_num_seqs"]
    else:
        cache, scheduled, _ = _native_fixture(
            monkeypatch,
            uniform=not separate_attention,
            payload_scale=indexer_width,
            mla_width=mla_latent + mla_rope,
            num_blocks=num_blocks,
            historical_planner=historical_planner,
        )
    if historical_planner:
        del cache["cache_builder"]
        for record in (cache, scheduled):
            for group in record["groups"]:
                group.pop("block_stride_alignment_bytes", None)
                for spec in [group, *group.get("layer_specs", {}).values()]:
                    spec.pop("block_stride_alignment_bytes", None)
                    if spec["spec_type"].endswith("MLAAttentionSpec"):
                        spec.pop("page_size_padded", None)
    index = json.loads(path.read_text())
    attempt = index["configurations"]["tp2"]["attempts"][0]
    attempt["bundle"]["sha256"] = bundle.sha256
    attempt["phases"] = {workload_kind: attempt["phases"][workload_kind]}
    phase = attempt["phases"][workload_kind]
    context_path = tmp_path / phase["launch_manifest"]["path"]
    context = json.loads(context_path.read_text())
    context["bundle_sha256"] = bundle.sha256
    context_path.write_text(json.dumps(context))
    phase["launch_manifest"]["sha256"] = hashlib.sha256(context_path.read_bytes()).hexdigest()
    for ref in phase["artifacts"]:
        record_path = tmp_path / ref["path"]
        record = json.loads(record_path.read_text())
        record["bundle_sha256"] = bundle.sha256
        record["model_config_sha256"] = launch["model_config"]["sha256"]
        record["runtime"] = {**pinned, "image": launch["deployment"]["image"]}
        config = record["resolved_config"]
        config["parallel_config"].update(
            data_parallel_size_local=launch["topology"]["dp"],
            data_parallel_external_lb=False,
            enable_eplb=False,
            use_ubatching=False,
            num_ubatches=2,
        )
        config["model_config"].update(
            dtype="bfloat16", quantization="mxfp4", architectures=["KimiK31ForConditionalGeneration"]
        )
        config["quantization_config"] = {"type": "vllm.model_executor.layers.quantization.mxfp4.Mxfp4Config"}
        config["cache_config"].update(
            cache_dtype="fp8",
            mamba_cache_mode="none",
            enable_prefix_caching=False,
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="auto",
        )
        config["attention_config"] = {"backend": "FLASHINFER_MLA_SPARSE", "indexer_kv_dtype": "fp8"}
        record["cache"] = copy.deepcopy(cache if record["kind"] == "worker" else scheduled)
        if record["kind"] == "scheduler":
            record.pop("hardware", None)
        if record["kind"] == "worker":
            record["initialized_moe"] = _moe(indices=(1, 2, 3))
            record["attention_backend"] = ["FLASHINFER_MLA_SPARSE", "KIMI_K3_KDA", "DEEPSEEK_V32_INDEXER"]
            record["attention_groups"] = [
                {
                    "group_id": 0,
                    "backend": "FLASHINFER_MLA_SPARSE",
                    "launcher": "trtllm",
                    "layer_names": ["mla.0", "mla.1"],
                },
                {
                    "group_id": 1 if separate_attention else 0,
                    "backend": "DEEPSEEK_V32_INDEXER",
                    "layer_names": ["indexer.0", "indexer.1"],
                },
                {
                    "group_id": 2 if separate_attention else 1,
                    "backend": "KIMI_K3_KDA",
                    "layer_names": ["kda.0", "kda.1"],
                },
            ]
        record = _decoder_cache_names(record)
        record_path.write_text(json.dumps(record))
        ref["sha256"] = hashlib.sha256(record_path.read_bytes()).hexdigest()
    path.write_text(json.dumps(index))
    return path, launches


@pytest.mark.parametrize("overrides", [{}, {"num_hidden_layers": 2}])
def test_native_import_rejects_matching_unreviewed_hf_overrides(tmp_path, monkeypatch, overrides):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    _mutate(path, lambda record: record["resolved_config"]["model_config"].update(hf_overrides=overrides))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if not overrides else "incomplete")
    if overrides:
        assert "hf_overrides" in str(result["diagnostics"])


def test_import_rejects_worker_with_self_consistent_but_missing_configured_moe_layer(tmp_path, monkeypatch):
    from collector.fpm_forward.runtime_observations import validate_observation_phase

    path, launches = _complete_fixture(tmp_path, monkeypatch)
    launch = launches["tp2"]
    assert validate_observations(path, launches)["tp2"]["status"] == "complete"

    def omit_layer(record):
        if record["kind"] == "worker" and record["dp_rank"] == 0 and record["tp_rank"] == 1:
            evidence = record["initialized_moe"]
            evidence["layers"].pop()
            evidence["expected_layer_names"].pop()

    _mutate(path, omit_layer)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete" and result["resources"] is None
    assert any("model configuration inventory" in message for message in result["diagnostics"])
    with pytest.raises(ValueError, match="model configuration inventory"):
        validate_observation_phase(path, "tp2", launch, phase="decode", attempt_id="attempt-001")


def test_fmha_and_geometry_use_the_same_verified_checkpoint(tmp_path, monkeypatch):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    phase = json.loads(path.read_text())["configurations"]["tp2"]["attempts"][0]["phases"]["decode"]
    source = path.parent / Path(phase["launch_manifest"]["path"]).parent / "model-config.json"
    original_read = Path.read_bytes
    reads = 0

    def replace_after_read(item):
        nonlocal reads
        data = original_read(item)
        if item == source:
            reads += 1
            item.write_text("{}")
        return data

    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert reads == 1
    assert validate_observations(path, launches)["tp2"]["status"] == "incomplete"


def test_phase_local_checkpoint_is_in_import_provenance(tmp_path, monkeypatch):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    index = json.loads(path.read_text())
    phase = index["configurations"]["tp2"]["attempts"][0]["phases"]["decode"]
    phase["artifacts"] = [ref for ref in phase["artifacts"] if Path(ref["path"]).name != "model-config.json"]
    path.write_text(json.dumps(index))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    name = str(Path(phase["launch_manifest"]["path"]).parent / "model-config.json")
    artifacts = result["provenance"]["runtime_artifacts"]
    assert [ref["sha256"] for ref in artifacts if ref["path"] == name] == [launches["tp2"]["model_config"]["sha256"]]
    (path.parent / name).write_text("{}")
    assert validate_observations(path, launches)["tp2"]["status"] == "incomplete"


@pytest.mark.parametrize(("page", "sizes", "valid"), [(64, [2], True), (64, [1, 1], False), (256, [1, 1], True)])
def test_state_partition_uses_attention_capacity(page, sizes, valid):
    attention = {
        "kind": "attention",
        "layer_names": ["a", "b", "c", "d"],
        "layer_specs": {
            key: {"spec_page_size_bytes": width} for key, width in zip("abcd", [128, 64, 128, 64], strict=True)
        },
        "block_size_tokens": 64,
    }
    states = [{"kind": "state", "layer_names": list(range(size)), "spec_page_size_bytes": page} for size in sizes]
    if valid:
        runtime_k31._validate_packed_state_partition([attention, *states])
    else:
        with pytest.raises(ValueError, match="state group partition"):
            runtime_k31._validate_packed_state_partition([attention, *states])


def _split_state_groups(record):
    cache = record["cache"]
    state = cache["groups"].pop()
    first_group = len(cache["groups"])
    for name in state["layer_names"]:
        group = copy.deepcopy(state)
        group["layer_names"] = [name]
        if record["kind"] == "worker":
            group["layer_classes"] = {name: state["layer_classes"][name]}
            if "layer_specs" in state:
                group.update(
                    representative_layer=name,
                    layer_specs={name: state["layer_specs"][name]},
                    spec_page_size_bytes=state["layer_specs"][name]["spec_page_size_bytes"],
                )
        cache["groups"].append(group)
    if record["kind"] == "worker":
        original = record["attention_groups"].pop()
        allocation = cache["tensor_allocations"].pop()
        assert allocation["layers"] == state["layer_names"]
        for gid, group in enumerate(cache["groups"][first_group:], first_group):
            name = group["layer_names"][0]
            record["attention_groups"].append({**original, "group_id": gid, "layer_names": [name]})
            cache["tensor_allocations"].append({**allocation, "layers": [name], "offset": 0})
            views = cache["layer_components"][name]
            start = views[0]["storage_offset_bytes"]
            for view in views:
                view["storage_offset_bytes"] -= start
    else:
        cache["group_pool_ids"] = [cache["pool_id"]] * len(cache["groups"])


def test_import_rejects_matching_worker_scheduler_omission_of_one_kda_group(tmp_path, monkeypatch):
    path, launches = _complete_fixture(tmp_path, monkeypatch)

    assert validate_observations(path, launches)["tp2"]["status"] == "complete"
    _mutate(path, _split_state_groups)
    rejected = validate_observations(path, launches)["tp2"]
    assert rejected["status"] == "incomplete"
    assert "state group partition" in str(rejected["diagnostics"])

    def omit_group(record):
        cache = record["cache"]
        omitted = set(cache["groups"].pop()["layer_names"])
        assert len(cache["groups"]) == 2  # Another KDA group remains.
        if record["kind"] == "worker":
            record["attention_groups"].pop()
            for name in omitted:
                cache["layer_components"].pop(name)
            for allocation in cache["tensor_allocations"]:
                allocation["layers"] = [name for name in allocation["layers"] if name not in omitted]
        else:
            cache["group_pool_ids"].pop()

    _mutate(path, omit_group)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete" and result["resources"] is None
    assert "cache layers differ from the checkpoint decoder inventory" in str(result["diagnostics"])


@pytest.mark.parametrize("rows", [1, 63, 64, 65])
def test_import_checks_kernel_table_sequence_capacity(tmp_path, monkeypatch, rows):
    path, launches = _complete_fixture(tmp_path, monkeypatch, packed_indexer=True)
    cache, _ = [
        _decoder_cache_names(value) for value in _kernel_view_fixture(monkeypatch, indexer_width=132, mla_width=576)
    ]
    for mapping in cache["kernel_block_views"].values():
        mapping["kernel_block_table_shape"][1] = rows

    def set_kernel_views(record):
        if record["kind"] == "worker":
            record["cache"]["kernel_block_views"] = copy.deepcopy(cache["kernel_block_views"])
            for name in cache["kernel_block_views"]:
                record["cache"]["layer_components"][name] = copy.deepcopy(cache["layer_components"][name])

    _mutate(path, set_kernel_views)
    assert launches["tp2"]["collection"]["max_num_seqs"] == 64
    result = validate_observations(path, launches)["tp2"]
    if rows == 64:
        assert result["status"] == "complete", result["diagnostics"]
    else:
        assert result["status"] == "incomplete", result
        assert any("kernel-block table" in message for message in result["diagnostics"])


@pytest.mark.parametrize("width", [32, 62, 64, 66])
def test_import_checks_kernel_table_width_against_reviewed_context(tmp_path, monkeypatch, width):
    path, launches = _complete_fixture(tmp_path, monkeypatch, packed_indexer=True)
    cache, _ = [
        _decoder_cache_names(value) for value in _kernel_view_fixture(monkeypatch, indexer_width=132, mla_width=576)
    ]
    for mapping in cache["kernel_block_views"].values():
        mapping["kernel_block_table_shape"] = [1, 64, width]

    def set_kernel_views(record):
        if record["kind"] == "worker":
            record["cache"]["kernel_block_views"] = copy.deepcopy(cache["kernel_block_views"])
            for name in cache["kernel_block_views"]:
                record["cache"]["layer_components"][name] = copy.deepcopy(cache["layer_components"][name])

    _mutate(path, set_kernel_views)
    assert launches["tp2"]["collection"]["max_model_len"] == 4096
    result = validate_observations(path, launches)["tp2"]
    if width == 64:
        assert result["status"] == "complete", result["diagnostics"]
    else:
        assert result["status"] == "incomplete" and result["resources"] is None
        assert any("kernel-block table" in message for message in result["diagnostics"])


@pytest.mark.parametrize("kernel", [2, 16, 32, 64])
def test_import_rejects_self_consistent_unsupported_cuda_kernel_blocks(tmp_path, monkeypatch, kernel):
    path, launches = _complete_fixture(tmp_path, monkeypatch, packed_indexer=True)

    def change_kernel(record):
        if record["kind"] != "worker":
            return
        cache = record["cache"]
        for name, mapping in cache["kernel_block_views"].items():
            view = cache["layer_components"][name][0]
            width = view["shape"][2]
            slot = cache["tensor_allocations"][0]["block_stride"]
            manager_block = cache["groups"][0]["block_size_tokens"]
            subdivisions, stride = manager_block // kernel, slot // (kernel * width)
            mapping.update(
                kernel_block_size=kernel,
                kernel_block_stride=stride,
                kernel_block_offsets=list(range(subdivisions)),
                kernel_block_table_shape=[1, 64, 4096 // kernel],
            )
            cache["layer_components"][name][0].update(
                shape=[(_BLOCKS - 1) * stride + subdivisions, kernel, width], stride_bytes=[kernel * width, width, 1]
            )

    _mutate(path, change_kernel)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if kernel == 64 else "incomplete"), result["diagnostics"]
    if kernel != 64:
        assert result["resources"] is None
        assert any("CUDA indexer requires 64-token" in message for message in result["diagnostics"])


def _set_state_dtypes(record, convolution, recurrence, observed, observed_convolution):
    record["resolved_config"]["cache_config"].update(mamba_cache_dtype=convolution, mamba_ssm_cache_dtype=recurrence)
    state = record["cache"]["groups"][-1]
    sizes = [2 if dtype == "bfloat16" else 4 for dtype in (observed_convolution, observed)]
    for spec in state.get("layer_specs", {"representative": state}).values():
        spec.update(
            state_dtypes=[f"torch.{observed_convolution}", f"torch.{observed}"],
            state_content_size_bytes=sum(
                math.prod(shape) * size for shape, size in zip(spec["state_shapes"], sizes, strict=True)
            ),
        )
    if record["kind"] == "worker":
        for name in state["layer_names"]:
            components = record["cache"]["layer_components"][name]
            offset = components[0]["storage_offset_bytes"]
            for component, dtype, size in zip(components, (observed_convolution, observed), sizes, strict=True):
                component.update(
                    dtype=f"torch.{dtype}",
                    element_size_bytes=size,
                    stride_bytes=[
                        component["stride_bytes"][0],
                        *[math.prod(component["shape"][i + 1 :]) * size for i in range(1, len(component["shape"]))],
                    ],
                    storage_offset_bytes=offset,
                )
                offset += math.prod(component["shape"][1:]) * size


@pytest.mark.parametrize("convolution", ["auto", "bfloat16", "float32"])
@pytest.mark.parametrize("recurrence", ["auto", "bfloat16", "float32"])
@pytest.mark.parametrize("observed", ["bfloat16", "float32"])
@pytest.mark.parametrize("observed_convolution", ["bfloat16", "float32"])
def test_import_binds_native_state_dtypes_to_resolved_cache_settings(
    tmp_path, monkeypatch, convolution, recurrence, observed, observed_convolution
):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    conv = "bfloat16" if convolution == "auto" else convolution
    expected = "float32" if recurrence == "auto" else recurrence

    def change_state(record):
        _set_state_dtypes(record, convolution, recurrence, observed, observed_convolution)

    _mutate(path, change_state)
    result = validate_observations(path, launches)["tp2"]
    if observed == expected and observed_convolution == conv:
        assert result["status"] == "complete", result["diagnostics"]
    else:
        assert result["status"] == "incomplete" and result["resources"] is None
        assert any("state dtypes differ from the resolved" in message for message in result["diagnostics"])


@pytest.mark.parametrize("workload_kind", ["prefill", "decode"])
@pytest.mark.parametrize("cache_dtype", ["fp8", "fp8_e4m3"])
@pytest.mark.parametrize("indexer_spec", [None, "fp8"])
def test_complete_rank_import_preserves_native_grouping_state_and_precision(
    tmp_path, monkeypatch, workload_kind, cache_dtype, indexer_spec
):
    path, launches = _complete_fixture(tmp_path, monkeypatch, workload_kind=workload_kind)

    def resolve_dtype(record):
        record["resolved_config"]["cache_config"]["cache_dtype"] = cache_dtype
        group = record["cache"]["groups"][0]
        if "layer_specs" in group:
            for name, spec in group["layer_specs"].items():
                if name.endswith(".self_attn.attn"):
                    spec["cache_dtype_str"] = cache_dtype
                elif name.endswith(".self_attn.indexer.k_cache"):
                    spec["cache_dtype_str"] = indexer_spec
        else:
            group["cache_dtype_str"] = cache_dtype

    _mutate(path, resolve_dtype)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert len(result["resources"]["cache_groups"]) == 2
    assert result["resources"]["cache_groups"][-1]["blocks_per_request"] == 1
    # At 64 manager tokens the indexer uses one native kernel block, so
    # the 100,864-byte combined group rounds to six 18,432-byte MLA pages.
    assert result["resources"]["runtime_memory"]["kv_cache_bytes"] == (_BLOCKS - 1) * 6 * 32 * 576
    assert len(result["provenance"]["rank_capacities"]) == 4
    assert {capacity["phase"] for capacity in result["provenance"]["rank_capacities"]} == {workload_kind}
    for artifact in result["provenance"]["artifacts"]:
        evidence = artifact["evidence"]
        if evidence["kind"] == "worker":
            assert runtime_k31.moe_precision(evidence["initialized_moe"]) == "w4a8_mxfp4_mxfp8_trtllm"


def test_import_rejects_e4m3_spelling_for_indexer_even_with_matching_scheduler(tmp_path, monkeypatch):
    path, launches = _complete_fixture(tmp_path, monkeypatch)

    def corrupt(record):
        group = record["cache"]["groups"][0]
        if "layer_specs" in group:
            for name, spec in group["layer_specs"].items():
                if name.endswith(".self_attn.indexer.k_cache"):
                    spec["cache_dtype_str"] = "fp8_e4m3"

    _mutate(path, corrupt)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete" and result["resources"] is None, result
    assert "cache spec dtype differs" in str(result["diagnostics"])


@pytest.mark.parametrize("resolved", [None, "auto", "mxfp4", "fp8_e4m3"])
def test_default_indexer_spec_requires_resolved_fp8_configuration(tmp_path, monkeypatch, resolved):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    _mutate(path, lambda record: record["resolved_config"]["attention_config"].update(indexer_kv_dtype=resolved))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete" and result["resources"] is None
    assert "runtime precision requires the selected native attention backend and FP8 indexer" in str(
        result["diagnostics"]
    )


@pytest.mark.parametrize("packed", [False, True], ids=["direct", "mapped"])
def test_import_rejects_self_consistent_indexer_payload_not_matching_checkpoint(tmp_path, monkeypatch, packed):
    path, launches = _complete_fixture(tmp_path, monkeypatch, packed_indexer=packed)

    def corrupt(record):
        group = record["cache"]["groups"][0]
        for name, spec in group.get("layer_specs", {}).items():
            if not name.endswith(".self_attn.indexer.k_cache"):
                continue
            # Keep padded allocation and placement unchanged while inventing
            # a smaller, internally consistent logical payload (16 vs 132 B).
            spec["unpadded_page_size_bytes"] = group["block_size_tokens"] * 16
            if record["kind"] == "worker":
                view = record["cache"]["layer_components"][name][0]
                view["shape"][2] = 16
                view["stride_bytes"][1] = 16
                if packed:
                    mapping = record["cache"]["kernel_block_views"][name]
                    stride = record["cache"]["tensor_allocations"][0]["block_stride"] // (64 * 16)
                    mapping["kernel_block_stride"] = stride
                    view["shape"][0] = (_BLOCKS - 1) * stride + 2
                    view["stride_bytes"][0] = 64 * 16

    _mutate(path, corrupt)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete" and result["resources"] is None
    assert "indexer payload differs from the checkpoint" in str(result["diagnostics"])


@pytest.mark.parametrize("packed", [False, True], ids=["direct-indexer", "mapped-indexer"])
def test_import_rejects_self_consistent_undersized_mla_payload(tmp_path, monkeypatch, packed):
    path, launches = _complete_fixture(tmp_path, monkeypatch, packed_indexer=packed)
    assert validate_observations(path, launches)["tp2"]["status"] == "complete"

    def corrupt(record):
        cache = record["cache"]
        group = cache["groups"][0]
        for name, spec in group.get("layer_specs", dict.fromkeys(group["layer_names"], group)).items():
            if name.endswith(".self_attn.attn"):
                spec["unpadded_page_size_bytes"] = 288 * spec["block_size_tokens"]
                if record["kind"] == "worker":
                    view = cache["layer_components"][name][0]
                    view["shape"][2] = 288
                    view["stride_bytes"][1] = 288

    # Matching views and scheduler data still do not prove the checkpoint's
    # 512 latent + 64 RoPE FP8 payload; leave all padding/allocation unchanged.
    _mutate(path, corrupt)
    index = json.loads(path.read_text())
    references = index["configurations"]["tp2"]["attempts"][0]["phases"]["decode"]["artifacts"]
    records = [json.loads((path.parent / ref["path"]).read_text()) for ref in references]
    worker = next(record for record in records if record["kind"] == "worker")
    scheduler = next(record for record in records if record["kind"] == "scheduler")
    _physical_views(
        worker["cache"],
        scheduler["cache"],
        "fp8",
        runtime_k31.VERSION,
        context=4096,
        sequences=launches["tp2"]["collection"]["max_num_seqs"],
    )
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete" and result["resources"] is None
    assert "MLA payload differs from the checkpoint and backend geometry" in str(result["diagnostics"])


def _resize_pool_slot(cache, delta):
    count = cache["num_blocks"]
    cache["allocated_cache_bytes"] += count * delta
    cache["available_cache_bytes"] += count * delta
    for storage in cache["storages"]:
        storage["size_bytes"] += count * delta
    for allocation in cache["tensor_allocations"]:
        allocation["size"] += count * delta
        allocation["block_stride"] += delta
    for components in cache["layer_components"].values():
        for view in components:
            view["stride_bytes"][0] += delta


def _mla_group_specs(cache):
    """Locate MLA leaves in a native worker group or its projected scheduler record."""
    group = cache["groups"][0]
    names = [name for name in group["layer_names"] if name.endswith(".self_attn.attn")]
    assert names
    specs = [group["layer_specs"][name] for name in names] if "layer_specs" in group else [group]
    return names, specs


@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.parametrize("split", [False, True])
def test_import_checks_balanced_native_attention_bucket(tmp_path, monkeypatch, historical, split):
    path, launches = _complete_fixture(
        tmp_path, monkeypatch, separate_attention=split, historical_planner=historical, mla_rope=0, indexer_dim=64
    )
    result = validate_observations(path, launches)["tp2"]
    if split and not historical:
        assert result["status"] == "incomplete" and result["resources"] is None
        assert "must share one native cache group" in str(result["diagnostics"])
    else:
        assert result["status"] == "complete", result["diagnostics"]
        groups = result["resources"]["cache_groups"]
        if not historical:
            # Both groupings in this fixture round to the same six 16,384-byte
            # FlashInfer pages. Pool stride alone cannot establish membership.
            assert {rank["page_size_bytes"] for rank in result["provenance"]["rank_capacities"]} == {98_304}
        # One block table per attention group plus one native state page.
        assert sum(4096 // g["block_size_tokens"] if g["kind"] == "attention" else 1 for g in groups) == (
            129 if split else 65
        )


@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.parametrize("extra_blocks", [(0, 0), (258, 0), (0, 258), (258, 258)])
def test_import_checks_block_count_against_limiting_tp_budget(tmp_path, monkeypatch, historical, extra_blocks):
    path, launches = _complete_fixture(tmp_path, monkeypatch, historical_planner=historical)

    def budget(record):
        if record["kind"] == "worker":
            cache = record["cache"]
            slot = cache["allocated_cache_bytes"] // cache["num_blocks"]
            cache["available_cache_bytes"] += extra_blocks[record["tp_rank"]] * slot

    _mutate(path, budget)
    result = validate_observations(path, launches)["tp2"]
    if min(extra_blocks) and not historical:
        assert result["status"] == "incomplete" and result["resources"] is None
        assert "258 blocks recorded, 516 fit" in str(result["diagnostics"])
    else:
        assert result["status"] == "complete", result["diagnostics"]
        for rank in result["provenance"]["rank_capacities"]:
            assert rank["initial_free_blocks"] == 257


@pytest.mark.parametrize(
    "backend,block,valid",
    [
        ("trtllm_mla", 16, False),
        ("trtllm_mla", 32, True),
        ("trtllm_mla", 64, True),
        ("flashmla", 32, False),
        ("flashmla", 64, True),
    ],
)
def test_import_checks_mla_block_size_independently_of_indexer(tmp_path, monkeypatch, backend, block, valid):
    path, launches = _complete_fixture(tmp_path, monkeypatch, separate_attention=block != 64)
    launches["tp2"]["precision"]["attention_backend"] = backend
    _replace_launch(path, launches)
    native = "FLASHINFER_MLA_SPARSE" if backend == "trtllm_mla" else "FLASHMLA_SPARSE"
    row_bytes = 576 if backend == "trtllm_mla" else 656

    def change_mla(record):
        config = record["resolved_config"]
        config["attention_config"]["backend"] = native
        config["cache_config"]["cache_dtype"] = "fp8" if backend == "trtllm_mla" else "fp8_ds_mla"
        cache = record["cache"]
        names, specs = _mla_group_specs(cache)
        for mla in specs:
            mla.update(
                block_size_tokens=block,
                unpadded_page_size_bytes=block * row_bytes,
                page_size_padded=mla["spec_page_size_bytes"]
                if mla["spec_page_size_bytes"] > block * row_bytes
                else None,
                block_stride_alignment_bytes=1 if backend == "flashmla" else 32 * row_bytes,
                cache_dtype_str=config["cache_config"]["cache_dtype"],
            )
        if record["kind"] == "worker":
            record["attention_backend"][0] = native
            record["attention_groups"][0]["backend"] = native
            if backend == "flashmla" and block == 64:
                group_page = cache["groups"][0]["spec_page_size_bytes"]
                _resize_pool_slot(cache, group_page - cache["tensor_allocations"][0]["block_stride"])
            for name in names:
                view = cache["layer_components"][name][0]
                view["shape"][1:] = [block, row_bytes]
                view["stride_bytes"][1:] = [row_bytes, 1]

    _mutate(path, change_mla)
    result = validate_observations(path, launches)["tp2"]
    if valid:
        assert result["status"] == "complete", result["diagnostics"]
        assert result["resources"]["runtime_memory"] is not None
        if block == 32:  # MLA and indexer require distinct 32/64-token groups.
            _mutate(path, _split_state_groups)
            split = validate_observations(path, launches)["tp2"]
            assert split["status"] == "incomplete" and split["resources"] is None
            assert "state group partition" in str(split["diagnostics"])
    else:
        assert result["status"] == "incomplete" and result["resources"] is None
        assert "MLA block size must be a multiple of" in str(result["diagnostics"])


@pytest.mark.parametrize("historical", [False, True])
@pytest.mark.parametrize("mutation", ["shift_state", "reorder_attention"])
def test_import_checks_attested_allocation_placement(tmp_path, monkeypatch, historical, mutation):
    path, launches = _complete_fixture(tmp_path, monkeypatch, historical_planner=historical)

    def shift(record):
        if record["kind"] == "worker":
            cache = record["cache"]
            allocations = cache["tensor_allocations"]
            if mutation == "shift_state":
                shifts = [(allocations[-1], 4)]
            else:
                # Swap both allocations and their offsets so coverage remains dense.
                mla, indexer = allocations[:2]
                allocations[:2] = [indexer, mla]
                shifts = [(indexer, 0), (mla, len(indexer["layers"]) * indexer["layer_stride"])]
            for allocation, start in shifts:
                delta = start - allocation["offset"]
                allocation["offset"] = start
                for name in allocation["layers"]:
                    for view in cache["layer_components"][name]:
                        view["storage_offset_bytes"] += delta

    _mutate(path, shift)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if historical else "incomplete"), result["diagnostics"]
    if not historical:
        assert "default builder placement" in str(result["diagnostics"])


@pytest.mark.parametrize("padding", [0, 4, 576, 1152, -32 * 576, 32 * 576, 202752])
@pytest.mark.parametrize("cache_dtype", ["fp8", "fp8_e4m3"])
@pytest.mark.parametrize("historical", [False, True])
def test_import_checks_pool_slot_against_attested_planner(tmp_path, monkeypatch, padding, cache_dtype, historical):
    path, launches = _complete_fixture(tmp_path, monkeypatch, historical_planner=historical)

    def pad_slots(record):
        record["resolved_config"]["cache_config"]["cache_dtype"] = cache_dtype
        group = record["cache"]["groups"][0]
        for name, spec in group.get("layer_specs", dict.fromkeys(group["layer_names"], group)).items():
            if name.endswith(".self_attn.attn"):
                spec["cache_dtype_str"] = cache_dtype
        if record["kind"] != "worker":
            return
        cache = record["cache"]
        _resize_pool_slot(cache, padding)

    _mutate(path, pad_slots)
    result = validate_observations(path, launches)["tp2"]
    if padding == 0 or (historical and padding % (32 * 576) == 0):
        assert result["status"] == "complete", result["diagnostics"]
        assert result["resources"]["runtime_memory"] is not None
    else:
        assert result["status"] == "incomplete" and result["resources"] is None
        expected = "aligned native planner footprint" if padding % (32 * 576) == 0 else "must contain whole cache rows"
        if not historical and padding < 0:
            expected = "placement exceeds its pool block slot"
        assert expected in str(result["diagnostics"])


@pytest.mark.parametrize("role", ["mla", "indexer", "state"])
def test_import_rejects_coherently_enlarged_planner_alignment_and_slot(tmp_path, monkeypatch, role):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    slot = 6 * 32 * 576

    # Twice the native stride still fits every view and every original backend
    # alignment. One invented layer alignment would make the planner round to it.
    def enlarge(record):
        cache = record["cache"]
        group = cache["groups"][1 if role == "state" else 0]
        if record["kind"] == "worker":
            for name, spec in group["layer_specs"].items():
                if role == "state" or name.endswith(".self_attn.attn") == (role == "mla"):
                    spec["block_stride_alignment_bytes"] = 2 * slot
            assert cache["tensor_allocations"][0]["block_stride"] == slot
            _resize_pool_slot(cache, slot)
        elif role != "indexer":  # the scheduler has projected the first MLA or KDA layer
            group["block_stride_alignment_bytes"] = 2 * slot

    _mutate(path, enlarge)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete" and result["resources"] is None
    assert "alignment differs from the initialized backend geometry" in str(result["diagnostics"])


@pytest.mark.parametrize("missing", ["builder", "alignment"])
def test_new_source_map_requires_cache_builder_and_alignment(tmp_path, monkeypatch, missing):
    path, launches = _complete_fixture(tmp_path, monkeypatch)

    def remove(record):
        cache = record["cache"]
        if missing == "builder":
            cache.pop("cache_builder", None)
        else:
            for group in cache["groups"]:
                group.pop("block_stride_alignment_bytes", None)
                for spec in group.get("layer_specs", {}).values():
                    spec.pop("block_stride_alignment_bytes", None)

    _mutate(path, remove)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete" and result["resources"] is None
    assert ("observed CUDA default cache builder" if missing == "builder" else "block stride alignment") in str(
        result["diagnostics"]
    )


@pytest.mark.parametrize("block", [4, 32])
def test_unmapped_indexer_requires_exactly_64_token_blocks(monkeypatch, block):
    cache, _, _ = _native_fixture(monkeypatch)
    group = cache["groups"][1]
    group["block_size_tokens"] = block
    # Preserve both the page and the logical payload, so the old shape and
    # byte-count checks alone would accept this unsupported kernel geometry.
    for name in group["layer_names"]:
        cache["layer_components"][name][0].update(
            shape=[_BLOCKS, block, 64 // block], stride_bytes=[512, 64 // block, 1]
        )
    with pytest.raises(ValueError, match="CUDA indexer requires 64-token"):
        runtime_k31.validate_views(cache, "fp8", _BLOCKS, 512, context=4096)


@pytest.mark.parametrize("quantization", ["absent", "wrong_method", "wrong_class"])
def test_k31_import_requires_audited_quantization_even_for_reviewed_bf16_launch(tmp_path, monkeypatch, quantization):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    launches["tp2"]["precision"]["moe_quant_mode"] = "bfloat16"
    _replace_launch(path, launches)

    def corrupt(record):
        config = record["resolved_config"]
        if quantization == "absent":
            config["model_config"]["quantization"] = None
            config["quantization_config"] = None
        elif quantization == "wrong_method":
            config["model_config"]["quantization"] = "fp8"
        else:
            config["quantization_config"]["type"] = "vllm.model_executor.layers.quantization.fp8.Fp8Config"
        record.pop("initialized_moe", None)

    _mutate(path, corrupt)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete" and result["resources"] is None, result
    assert "K3.1 runtime weight precision requires audited MXFP4" in str(result["diagnostics"])


@pytest.mark.parametrize("omit", ["indexer", "mla"])
def test_import_requires_initialized_indexed_mla_despite_consistent_cache_maps(tmp_path, monkeypatch, omit):
    path, launches = _complete_fixture(tmp_path, monkeypatch)

    def remove_layers(record):
        cache = record["cache"]
        group = cache["groups"][0]
        omitted = {name for name in group["layer_names"] if name in _decoder_cache_names([f"{omit}.0", f"{omit}.1"])}
        group["layer_names"] = [name for name in group["layer_names"] if name not in omitted]
        for field in ("layer_specs", "layer_classes"):
            if field in group:
                group[field] = {name: value for name, value in group[field].items() if name not in omitted}
        if record["kind"] == "worker":
            group["representative_layer"] = group["layer_names"][0]
            group["spec_page_size_bytes"] = sum(spec["spec_page_size_bytes"] for spec in group["layer_specs"].values())
            cache["layer_components"] = {
                name: value for name, value in cache["layer_components"].items() if name not in omitted
            }
            cache["tensor_allocations"] = [
                a for a in cache["tensor_allocations"] if not omitted.intersection(a["layers"])
            ]
            record["attention_groups"] = [
                a for a in record["attention_groups"] if not omitted.intersection(a["layer_names"])
            ]
            # Keep the summary unchanged: only per-layer evidence establishes
            # that the indexed MLA path was actually initialized.
        elif omit == "mla":
            # The indexer is now the scheduler's first-child projection.
            group.update(
                spec_page_size_bytes=64 * 132,
                unpadded_page_size_bytes=64 * 132,
                block_stride_alignment_bytes=1,
                page_size_padded=None,
                cache_dtype_str=None,
            )

    _mutate(path, remove_layers)
    index = json.loads(path.read_text())
    references = index["configurations"]["tp2"]["attempts"][0]["phases"]["decode"]["artifacts"]
    records = [json.loads((path.parent / ref["path"]).read_text()) for ref in references]
    worker = next(record for record in records if record["kind"] == "worker")
    scheduler = next(record for record in records if record["kind"] == "scheduler")
    # Physical accounting alone still accepts the mutually consistent maps.
    _physical_views(worker["cache"], scheduler["cache"], "fp8", runtime_k31.VERSION, context=4096)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete" and result["resources"] is None, result
    assert "requires initialized MLA and DSA indexer layers" in str(result["diagnostics"])


@pytest.mark.parametrize("layer,dtype", [("mla.0", "nvfp4"), ("mla.0", "fp8_ds_mla"), ("indexer.0", "fp8_ds_mla")])
def test_native_spec_dtype_must_match_each_resolved_cache_layout(tmp_path, monkeypatch, layer, dtype):
    layer = _decoder_cache_names(layer)
    path, launches = _complete_fixture(tmp_path, monkeypatch)

    def corrupt(record):
        cache = record["cache"]
        group = cache["groups"][0]
        # Update the scheduler projection too: equality alone is insufficient.
        if "layer_specs" in group:
            group["layer_specs"][layer]["cache_dtype_str"] = dtype
        elif layer.endswith(".self_attn.attn"):
            group["cache_dtype_str"] = dtype

    _mutate(path, corrupt)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete", result
    assert any("cache spec dtype differs" in reason for reason in result["diagnostics"])


def test_import_verifies_the_observation_bytes_it_parses(tmp_path, monkeypatch):
    from collector.fpm_forward import runtime_observations

    path, launches = _complete_fixture(tmp_path, monkeypatch)
    read = runtime_observations.read_json
    replaced = []

    def replace_before_read(artifact, **kwargs):
        record = json.loads(artifact.read_text())
        if record.get("kind") == "worker" and not replaced:
            record["hardware"]["total_memory_bytes"] += 1
            artifact.write_text(json.dumps(record))
            replaced.append(True)
        return read(artifact, **kwargs)

    monkeypatch.setattr(runtime_observations, "read_json", replace_before_read)
    result = validate_observations(path, launches)["tp2"]
    assert replaced == [True]
    assert result["status"] == "incomplete", result
    assert any("runtime artifact hash mismatch" in reason for reason in result["diagnostics"])


@pytest.mark.parametrize("role", ["worker", "scheduler"])
@pytest.mark.parametrize("architectures", [None, [], ["OtherModel"], ["KimiK31ForConditionalGeneration", "OtherModel"]])
def test_native_layout_requires_exact_k31_architecture_on_each_role(tmp_path, monkeypatch, role, architectures):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    index = json.loads(path.read_text())
    phase = index["configurations"]["tp2"]["attempts"][0]["phases"]["decode"]
    for ref in phase["artifacts"]:
        record_path = path.parent / ref["path"]
        record = json.loads(record_path.read_text())
        if record["kind"] != role:
            continue
        model = record["resolved_config"]["model_config"]
        if architectures is None:
            model.pop("architectures", None)
        else:
            model["architectures"] = architectures
        # BF16 is valid generically and must not bypass the K3.1 baseline.
        record["resolved_config"]["cache_config"]["enable_prefix_caching"] = True
        ref["sha256"] = hashlib.sha256(json.dumps(record).encode()).hexdigest()
        record_path.write_text(json.dumps(record))
    path.write_text(json.dumps(index))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert any(
        "requires the observed KimiK31ForConditionalGeneration architecture" in reason
        for reason in result["diagnostics"]
    )


def test_one_rank_missing_initialized_precision_keeps_import_incomplete(tmp_path, monkeypatch):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    index = json.loads(path.read_text())
    refs = index["configurations"]["tp2"]["attempts"][0]["phases"]["decode"]["artifacts"]
    target = tmp_path / refs[0]["path"]
    record = json.loads(target.read_text())
    record.pop("initialized_moe")
    target.write_text(json.dumps(record))
    refs[0]["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    path.write_text(json.dumps(index))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete" and result["resources"] is None
    assert "initialized MoE backend" in str(result["diagnostics"])


def test_import_rejects_state_context_shorter_than_reviewed_launch(tmp_path, monkeypatch):
    from .test_runtime_observations import _mutate

    path, launches = _complete_fixture(tmp_path, monkeypatch)
    assert launches["tp2"]["collection"]["max_model_len"] == 4096

    def shorter_context(record):
        state = record["cache"]["groups"][-1]
        state["block_size_tokens"] = 32
        for child in state.get("layer_specs", {"representative": state}).values():
            child.update(block_size_tokens=32, max_model_len=32)

    _mutate(path, shorter_context)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete" and result["resources"] is None
    assert "one non-speculative state page" in str(result["diagnostics"])


@pytest.mark.parametrize("retain_wrapper", [False, True])
def test_import_requires_projected_scheduler_specs(tmp_path, monkeypatch, retain_wrapper):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    if retain_wrapper:
        cache, _, _ = _native_fixture(
            monkeypatch, uniform=True, scheduler_projection=False, payload_scale=132, mla_width=576
        )
        wrapped = [{k: v for k, v in group.items() if k not in {"kind", "layer_classes"}} for group in cache["groups"]]
        wrapped = _decoder_cache_names({"groups": wrapped})["groups"]
        _mutate(path, lambda r: r["cache"].update(groups=copy.deepcopy(wrapped)) if r["kind"] == "scheduler" else None)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("incomplete" if retain_wrapper else "complete"), result["diagnostics"]
    if retain_wrapper:
        assert "scheduler cache group geometry disagrees" in str(result["diagnostics"])


@pytest.mark.parametrize("reserved,free", [([0], 9), ([0], 64), ([0], 65), ([0, 1], 65)])
def test_import_native_reservations_are_only_the_null_block(tmp_path, monkeypatch, reserved, free):
    blocks = free + len(reserved)
    path, launches = _complete_fixture(tmp_path, monkeypatch, num_blocks=blocks)

    def reserve(record):
        if record["kind"] == "scheduler":
            record["cache"].update(
                permanent_reserved_block_ids=reserved,
                reserved_blocks=len(reserved),
                initial_free_blocks=free,
            )

    _mutate(path, reserve)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if reserved == [0] and free >= 65 else "incomplete"), result["diagnostics"]
    if len(reserved) > 1:
        assert "singleton null-block reservation" in str(result["diagnostics"])
    elif free < 65:
        assert "cannot hold one request" in str(result["diagnostics"])


@pytest.mark.parametrize("enabled,planes", [(False, 1), (False, 2), (True, 2), (True, 1)])
def test_import_kernel_table_planes_follow_effective_microbatching(tmp_path, monkeypatch, enabled, planes):
    path, launches = _complete_fixture(tmp_path, monkeypatch, packed_indexer=True)

    def set_planes(record):
        record["resolved_config"]["parallel_config"].update(use_ubatching=enabled, num_ubatches=2)
        for mapping in record["cache"].get("kernel_block_views", {}).values():
            mapping["kernel_block_table_shape"][0] = planes

    _mutate(path, set_planes)
    result = validate_observations(path, launches)["tp2"]
    valid = planes == (2 if enabled else 1)
    assert result["status"] == ("complete" if valid else "incomplete"), result["diagnostics"]
    if not valid:
        assert "kernel-block table shape" in str(result["diagnostics"])


@pytest.mark.parametrize("valid", [True, False])
def test_import_state_shapes_are_bound_to_checkpoint_not_just_matching_views(tmp_path, monkeypatch, valid):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    if not valid:

        def shrink(record):
            state = record["cache"]["groups"][-1]
            specs = list(state.get("layer_specs", {}).values()) if record["kind"] == "worker" else [state]
            for spec in specs:
                spec.update(state_shapes=[[2], [1]], state_content_size_bytes=8)
            if record["kind"] == "worker":
                for name in state["layer_names"]:
                    conv, recurrent = record["cache"]["layer_components"][name]
                    conv.update(shape=[_BLOCKS, 2], stride_bytes=[conv["stride_bytes"][0], 2])
                    recurrent.update(
                        shape=[_BLOCKS, 1],
                        stride_bytes=[recurrent["stride_bytes"][0], 4],
                        storage_offset_bytes=conv["storage_offset_bytes"] + 4,
                    )

        _mutate(path, shrink)
        index = json.loads(path.read_text())
        refs = index["configurations"]["tp2"]["attempts"][0]["phases"]["decode"]["artifacts"]
        records = [json.loads((path.parent / ref["path"]).read_text()) for ref in refs]
        worker = next(record for record in records if record["kind"] == "worker")
        scheduler = next(record for record in records if record["kind"] == "scheduler")
        _physical_views(worker["cache"], scheduler["cache"], "fp8", runtime_k31.VERSION, context=4096)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if valid else "incomplete"), result["diagnostics"]
    if not valid:
        assert "state shapes differ from the checkpoint and TP size" in str(result["diagnostics"])


@pytest.mark.parametrize("block,mapped", [(64, False), (128, True), (128, False)])
def test_import_indexer_subdivision_requires_observed_mapping(tmp_path, monkeypatch, block, mapped):
    path, launches = _complete_fixture(tmp_path, monkeypatch, packed_indexer=block == 128)

    def direct_view(record):
        cache = record["cache"]
        group = cache["groups"][0]
        if block == 64:
            group["block_size_tokens"] = block
            specs = list(group.get("layer_specs", {}).values()) if record["kind"] == "worker" else [group]
            for spec in specs:
                spec["block_size_tokens"] = block
            if record["kind"] == "worker":
                for name in group["layer_names"]:
                    view = cache["layer_components"][name][0]
                    width = view["shape"][1] * view["shape"][2] // block
                    view.update(shape=[_BLOCKS, block, width], stride_bytes=[view["stride_bytes"][0], width, 1])
        elif not mapped and record["kind"] == "worker":
            for name in cache.pop("kernel_block_views"):
                cache["layer_components"][name][0].update(
                    shape=[_BLOCKS, 128, 132],
                    stride_bytes=[cache["tensor_allocations"][0]["block_stride"], 132, 1],
                )

    _mutate(path, direct_view)
    result = validate_observations(path, launches)["tp2"]
    valid = block == 64 or mapped
    assert result["status"] == ("complete" if valid else "incomplete"), result["diagnostics"]
    if not valid:
        assert "64-token blocks or native kernel-block mapping coverage" in str(result["diagnostics"])


def test_configuration_reads_hash_bound_checkpoint_once_for_all_native_ranks(tmp_path, monkeypatch):
    from collector.fpm_forward import runtime_observations

    path, launches = _complete_fixture(tmp_path, monkeypatch)
    original, reads = runtime_observations.read_json, []

    def read(source, **kwargs):
        if source.name == "model-config.json":
            reads.append(source)
        return original(source, **kwargs)

    monkeypatch.setattr(runtime_observations, "read_json", read)
    Path(launches["tp2"]["model_config"]["path"]).unlink()
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    assert len(result["provenance"]["rank_capacities"]) == 4
    assert len(reads) == 1


def test_generic_import_does_not_load_k31_checkpoint_snapshot(tmp_path, monkeypatch):
    from collector.fpm_forward import runtime_observations

    path, launches = observation_fixture(tmp_path)
    monkeypatch.setattr(
        runtime_observations, "_checkpoint_config", lambda *_, **__: pytest.fail("generic import loaded K3.1 config")
    )
    assert validate_observations(path, launches)["tp2"]["status"] == "complete"


@pytest.mark.parametrize("observed_layout", ["SD", "DS"])
def test_import_kda_convolution_shape_follows_reviewed_layout(tmp_path, monkeypatch, observed_layout):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    launches["tp2"]["deployment"]["extra_env"] = [{"name": "VLLM_SSM_CONV_STATE_LAYOUT", "value": "DS"}]
    _replace_launch(path, launches)

    def orient(record):
        if observed_layout == "SD":
            return
        state = record["cache"]["groups"][-1]
        for spec in state.get("layer_specs", {"representative": state}).values():
            spec["state_shapes"][0] = [6, 1]
        if record["kind"] == "worker":
            for name in state["layer_names"]:
                view = record["cache"]["layer_components"][name][0]
                view.update(shape=[_BLOCKS, 6, 1], stride_bytes=[view["stride_bytes"][0], 2, 2])

    _mutate(path, orient)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if observed_layout == "DS" else "incomplete"), result["diagnostics"]
    if observed_layout == "SD":
        assert "state shapes differ from the checkpoint and TP size" in str(result["diagnostics"])


@pytest.mark.parametrize(
    "bound,valid", [(None, True), (-5, True), (-0.5, True), (0, False), (-5.01, False), ("-2", False)]
)
def test_import_requires_initializable_checkpoint_kda_gate_bound(tmp_path, monkeypatch, bound, valid):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    launch = launches["tp2"]
    model = Path(launch["model_config"]["path"])
    config = json.loads(model.read_bytes())
    config["text_config"]["linear_attn_config"]["gate_lower_bound"] = bound
    model.write_text(json.dumps(config))
    launch["model_config"]["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
    _replace_launch(path, launches)
    _mutate(path, lambda record: record.update(model_config_sha256=launch["model_config"]["sha256"]))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if valid else "incomplete"), result["diagnostics"]
    if not valid:
        assert "gate_lower_bound" in str(result["diagnostics"])


@pytest.mark.parametrize("gate", [True, False, None])
def test_import_kda_requires_checkpoint_full_rank_gate(tmp_path, monkeypatch, gate):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    model = Path(launches["tp2"]["model_config"]["path"])
    config = json.loads(model.read_text())
    linear = config["text_config"]["linear_attn_config"]
    if gate is None:
        linear.pop("use_full_rank_gate")
    else:
        linear["use_full_rank_gate"] = gate
    model.write_text(json.dumps(config))
    launches["tp2"]["model_config"]["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
    _replace_launch(path, launches)
    _mutate(path, lambda r: r.update(model_config_sha256=launches["tp2"]["model_config"]["sha256"]))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if gate is True else "incomplete"), result["diagnostics"]
    if gate is not True:
        assert "use_full_rank_gate=true" in str(result["diagnostics"])


@pytest.mark.parametrize("dtype", ["torch.uint8", "torch.float8_e4m3fn"])
def test_import_native_indexer_storage_dtype(tmp_path, monkeypatch, dtype):
    path, launches = _complete_fixture(tmp_path, monkeypatch)

    def change(record):
        cache = record["cache"]
        for group in cache["groups"]:
            for name, spec in group.get("layer_specs", {}).items():
                if name.endswith(".indexer.k_cache"):
                    spec["dtype"] = dtype
                    if record["kind"] == "worker":
                        cache["layer_components"][name][0]["dtype"] = dtype

    _mutate(path, change)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if dtype == "torch.uint8" else "incomplete"), result["diagnostics"]
    if dtype != "torch.uint8":
        assert "indexer requires torch.uint8" in str(result["diagnostics"])


@pytest.mark.parametrize("component", ["state", "indexer", "mla"])
def test_import_rejects_transposed_native_axis_strides(tmp_path, monkeypatch, component):
    path, launches = _complete_fixture(tmp_path, monkeypatch)

    def transpose(record):
        if record["kind"] != "worker":
            return
        for name, views in record["cache"]["layer_components"].items():
            if component == "state" and len(views) == 2:
                views[1]["stride_bytes"][-2:] = reversed(views[1]["stride_bytes"][-2:])
            elif (component == "indexer" and ".indexer." in name) or (
                component == "mla" and len(views) == 1 and ".indexer." not in name
            ):
                view = views[0]
                view["stride_bytes"][1:] = [1, view["shape"][1]]

    _mutate(path, transpose)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete", result
    assert {"state": "axis-order", "indexer": "BLHNC", "mla": "sparse MLA"}[component] in str(result["diagnostics"])


@pytest.mark.parametrize("damage", ["missing", "changed", "sidecar_missing", "sidecar_changed", None])
def test_import_uses_only_hash_bound_frozen_phase_config(tmp_path, monkeypatch, damage):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    model = Path(launches["tp2"]["model_config"]["path"])
    sidecar = model.parent / "hf_quant_config.json"
    sidecar.write_text('{"quant_method":"mxfp4"}')
    digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
    launches["tp2"]["model_config"]["source_files"] = {sidecar.name: digest}
    _replace_launch(path, launches)
    _mutate(path, lambda r: r.update(model_config_source_files={sidecar.name: digest}))
    index = json.loads(path.read_text())
    phase = index["configurations"]["tp2"]["attempts"][0]["phases"]["decode"]
    directory = (path.parent / phase["launch_manifest"]["path"]).parent
    # Reproduce the probe's indexed snapshot inputs, independent of the source host.
    for name in ("model-config.json", sidecar.name):
        source = directory / name
        phase["artifacts"].append(
            {
                "path": str(source.relative_to(path.parent)),
                "kind": "runtime-artifact",
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
        )
    path.write_text(json.dumps(index))
    model.unlink()
    sidecar.unlink()
    if damage:
        source = directory / (sidecar.name if damage.startswith("sidecar") else "model-config.json")
        if damage.endswith("missing"):
            source.unlink()
        else:
            source.write_text("{}")
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if damage is None else "incomplete"), result["diagnostics"]


@pytest.mark.parametrize("padding", [0, 4, 656, 64 * 656])
@pytest.mark.parametrize("block", [64, 128])
@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("compute", ["half", "bfloat16"])
def test_flashmla_direct_pages_require_page_aligned_pool_stride(
    tmp_path, monkeypatch, padding, block, transposed, compute
):
    path, launches = _complete_fixture(tmp_path, monkeypatch, separate_attention=block != 64)
    launches["tp2"]["precision"].update(attention_backend="flashmla", gemm_quant_mode=compute, fmha_quant_mode=compute)
    _replace_launch(path, launches)

    def flashmla(record):
        record["resolved_config"]["attention_config"]["backend"] = "FLASHMLA_SPARSE"
        record["resolved_config"]["model_config"]["dtype"] = "torch.float16" if compute == "half" else "torch.bfloat16"
        record["resolved_config"]["cache_config"]["mamba_cache_dtype"] = "bfloat16"
        record["resolved_config"]["cache_config"]["cache_dtype"] = "fp8_ds_mla"
        cache = record["cache"]
        names, specs = _mla_group_specs(cache)
        for mla in specs:
            mla.update(
                block_size_tokens=block,
                block_stride_alignment_bytes=1 if block == 64 else 64 * 656,
                unpadded_page_size_bytes=block * 656,
                cache_dtype_str="fp8_ds_mla",
                spec_page_size_bytes=max(mla["spec_page_size_bytes"], block * 656),
                page_size_padded=mla["spec_page_size_bytes"] if mla["spec_page_size_bytes"] > block * 656 else None,
            )
        if record["kind"] != "worker":
            return
        record["attention_backend"][0] = "FLASHMLA_SPARSE"
        record["attention_groups"][0]["backend"] = "FLASHMLA_SPARSE"
        # FlashMLA's MultipleOf(64) spec adds a page-alignment requirement only
        # when a manager block subdivides; the indexer's alignment still applies.
        old = cache["tensor_allocations"][0]["block_stride"]
        mla = specs[0]
        alignment = mla["block_stride_alignment_bytes"]
        widest = 2 * mla["spec_page_size_bytes"] + (2 * 64 * 132 if block == 64 else 0)
        new = (widest + alignment - 1) // alignment * alignment + padding
        _resize_pool_slot(cache, new - old)
        count = cache["num_blocks"]
        allocation = cache["tensor_allocations"][0]
        allocation["layer_stride"] = mla["spec_page_size_bytes"]
        for index, name in enumerate(names):
            cache["layer_components"][name][0].update(
                shape=[count, block, 656],
                stride_bytes=[new, 1, block] if transposed else [new, 656, 1],
                storage_offset_bytes=allocation["offset"] + index * allocation["layer_stride"],
            )

    _mutate(path, flashmla)
    result = validate_observations(path, launches)["tp2"]
    valid = compute == "bfloat16" and not transposed and padding == 0
    assert result["status"] == ("complete" if valid else "incomplete"), result["diagnostics"]
    if not valid:
        if compute == "half":
            assert "FlashMLA requires BF16 compute" in str(result["diagnostics"])
            return
        if block != 64 and padding % (64 * 656):
            message = "sparse MLA block stride must contain whole cache rows"
        elif transposed:
            message = "token-byte strides"
        else:
            message = "aligned native planner footprint"
        assert message in str(result["diagnostics"])


@pytest.mark.parametrize("nope", [128, 256])
def test_import_accepts_pinned_flashinfer_without_rope(tmp_path, monkeypatch, nope):
    path, launches = _complete_fixture(tmp_path, monkeypatch, mla_rope=0)
    launch = launches["tp2"]
    config_path = Path(launch["model_config"]["path"])
    config = json.loads(config_path.read_text())
    config["text_config"]["qk_nope_head_dim"] = nope
    config_path.write_text(json.dumps(config))
    launch["model_config"]["sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    _replace_launch(path, launches)
    _mutate(path, lambda record: record.update(model_config_sha256=launch["model_config"]["sha256"]))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if nope == 256 else "incomplete"), result["diagnostics"]
    if nope != 256:
        assert "without RoPE requires latent/nope dimensions 512/256" in str(result["diagnostics"])


@pytest.mark.parametrize("dimension", ["absent", None, 128])
@pytest.mark.parametrize("packed", [False, True])
def test_import_uses_pinned_indexer_default_only_for_absent_dimension(tmp_path, monkeypatch, dimension, packed):
    path, launches = _complete_fixture(tmp_path, monkeypatch, indexer_dim=dimension, packed_indexer=packed)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("incomplete" if dimension is None else "complete"), result["diagnostics"]
    if dimension is None:
        assert "indexer head dimension must be a positive integer" in str(result["diagnostics"])


@pytest.mark.parametrize(
    "kda,dsa,mla,indexer,valid",
    [
        ([1, 2], [3, 4], [3, 4], [3, 4], True),
        ([], [1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4], True),
        ([1, 2], [3], [3, 4], [3], False),
        ([1, 2], [3], [3], [3], False),
        ([1, 2], [3, 4], [2, 3], [3, 4], False),
    ],
)
def test_cache_inventory_attests_only_checkpoint_sparse_mla_layers(kda, dsa, mla, indexer, valid):
    config = {
        "num_hidden_layers": 4,
        "linear_attn_config": {"kda_layers": kda, "use_full_rank_gate": True},
        "dsa_config": {"dsa_layers": dsa},
    }
    classes = {
        "kda": (runtime_k31.KDA, kda),
        "mla": ("vllm.model_executor.layers.attention.mla_attention.MLAAttention", mla),
        "indexer": ("vllm.models.kimi_k3.common.dsa_cache.KimiK3IndexerCache", indexer),
    }
    layer_classes = {
        f"model.layers.{index - 1}.{stem}": cls for stem, (cls, indices) in classes.items() for index in indices
    }
    cache = {"groups": [{"layer_names": list(layer_classes), "layer_classes": layer_classes}]}
    if valid:
        runtime_k31._validate_cache_inventory(cache, config)
    else:
        with pytest.raises(ValueError, match="cache layers differ from the checkpoint decoder inventory"):
            runtime_k31._validate_cache_inventory(cache, config)


@pytest.mark.parametrize("frequency", ["omitted", None, 1, 2])
def test_import_binds_dsa_index_sharing_to_checkpoint(tmp_path, monkeypatch, frequency):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    model = Path(launches["tp2"]["model_config"]["path"])
    config = json.loads(model.read_text())
    if frequency != "omitted":
        config["text_config"]["dsa_config"]["index_topk_freq"] = frequency
    model.write_text(json.dumps(config))
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    launches["tp2"]["model_config"]["sha256"] = digest
    _replace_launch(path, launches)
    _mutate(path, lambda record: record.update(model_config_sha256=digest))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if frequency in ("omitted", 1) else "incomplete"), result["diagnostics"]
    if frequency not in ("omitted", 1):
        assert "index_topk_freq=1 (no index sharing)" in str(result["diagnostics"])


def test_import_rejects_dense_mla_mislabeled_as_sparse(tmp_path, monkeypatch):
    path, launches = _complete_fixture(tmp_path, monkeypatch, separate_attention=True)
    model = Path(launches["tp2"]["model_config"]["path"])
    config = json.loads(model.read_text())
    config["text_config"]["dsa_config"]["dsa_layers"] = [3]
    model.write_text(json.dumps(config))
    launches["tp2"]["model_config"]["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
    _replace_launch(path, launches)

    def remove_dense_layer_indexer(record):
        record["model_config_sha256"] = launches["tp2"]["model_config"]["sha256"]
        cache = record["cache"]
        indexer = cache["groups"][1]
        removed = indexer["layer_names"].pop()
        for field in ("layer_classes", "layer_specs"):
            indexer.get(field, {}).pop(removed, None)
        if record["kind"] == "worker":
            cache["layer_components"].pop(removed)
            cache["tensor_allocations"][1]["layers"].remove(removed)
            record["attention_groups"][1]["layer_names"].remove(removed)

    _mutate(path, remove_dense_layer_indexer)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete" and result["resources"] is None
    assert "cache layers differ from the checkpoint decoder inventory" in str(result["diagnostics"])


@pytest.mark.parametrize("sm,gpu", [(90, "h100_sxm"), (100, "b200_sxm"), (103, "gb300")])
def test_k31_sparse_attention_requires_compatible_observed_gpu(tmp_path, monkeypatch, sm, gpu):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    launches["tp2"]["identity"].update(gpu=gpu, sm=sm)
    _replace_launch(path, launches)

    def hardware(record):
        if record["kind"] == "worker":
            record["hardware"].update(gpu=gpu, sm=sm, device_name="Synthetic " + gpu.split("_", 1)[0])

    _mutate(path, hardware)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("incomplete" if sm == 90 else "complete"), result["diagnostics"]
    if sm == 90:
        assert "does not support the observed GPU SM" in str(result["diagnostics"])


@pytest.mark.parametrize("latent", [384, 448, 512])
def test_import_checks_backend_head_size_even_when_payload_and_views_match(tmp_path, monkeypatch, latent):
    path, launches = _complete_fixture(tmp_path, monkeypatch, mla_latent=latent)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if latent == 512 else "incomplete"), result["diagnostics"]
    if latent == 384:
        assert "FlashInfer MLA head size must be 512 or 576" in str(result["diagnostics"])
    elif latent == 448:
        assert "with RoPE requires latent/RoPE dimensions 512/64" in str(result["diagnostics"])


@pytest.mark.parametrize("nope", [64, 128, 192])
def test_import_binds_flashinfer_nope_dimension_to_checkpoint(tmp_path, monkeypatch, nope):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    launch = launches["tp2"]
    config_path = Path(launch["model_config"]["path"])
    config = json.loads(config_path.read_text())
    config["text_config"]["qk_nope_head_dim"] = nope
    config_path.write_text(json.dumps(config))
    launch["model_config"]["sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    _replace_launch(path, launches)
    _mutate(path, lambda record: record.update(model_config_sha256=launch["model_config"]["sha256"]))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("incomplete" if nope == 64 else "complete"), result["diagnostics"]
    if nope == 64:
        assert "requires qk_nope_head_dim 128 or 192" in str(result["diagnostics"])


@pytest.mark.parametrize("cache_dtype", ["fp8", "fp8_e4m3"])
@pytest.mark.parametrize("stride", [576 * 96, 576 * 97, 576 * 96 + 4])
def test_flashinfer_pool_stride_uses_32_row_pages(monkeypatch, cache_dtype, stride):
    cache, _, _ = _native_fixture(monkeypatch, mla_width=576)
    # One MLA layer fits in 96 rows; retain native group overlay and all
    # component/placement checks while changing only the pool slot padding.
    group = cache["groups"][0]
    group["layer_names"].remove("mla.1")
    del group["layer_classes"]["mla.1"]
    del cache["layer_components"]["mla.1"]
    cache["tensor_allocations"][0]["layers"].remove("mla.1")
    group["cache_dtype_str"] = cache_dtype
    cache["storages"][0]["size_bytes"] = _BLOCKS * stride
    for allocation in cache["tensor_allocations"]:
        allocation.update(size=_BLOCKS * stride, block_stride=stride)
    for components in cache["layer_components"].values():
        for component in components:
            component["stride_bytes"][0] = stride
    if stride == 576 * 96:
        runtime_k31.validate_views(cache, "fp8", _BLOCKS, stride, context=4096)
    else:
        with pytest.raises(ValueError, match="32-row pages for FlashInfer"):
            runtime_k31.validate_views(cache, "fp8", _BLOCKS, stride, context=4096)


@pytest.mark.parametrize("launcher", [None, "prims_ts", "trtllm"])
def test_import_binds_trtllm_timing_identity_to_initialized_launcher(tmp_path, monkeypatch, launcher):
    path, launches = _complete_fixture(tmp_path, monkeypatch)

    def change(record):
        if record["kind"] == "worker":
            record["attention_groups"][0]["launcher"] = launcher

    _mutate(path, change)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if launcher == "trtllm" else "incomplete"), result["diagnostics"]
    if launcher != "trtllm":
        assert "publication requires the initialized trtllm launcher" in str(result["diagnostics"])


def test_archived_launch_environment_keeps_credentials_out_of_resource_provenance(tmp_path, monkeypatch):
    from collector.fpm_forward.runtime_probe import normalize_probe_launch

    path, launches = _complete_fixture(tmp_path, monkeypatch)
    token = 'synthetic-"private"-$746'
    launches["tp2"]["deployment"]["extra_env"] = [
        {"name": "HF_TOKEN", "value": token},
        {"name": "VLLM_SSM_CONV_STATE_LAYOUT", "value": "SD"},
    ]
    launches["tp2"] = normalize_probe_launch(launches["tp2"])
    _replace_launch(path, launches)
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "complete", result["diagnostics"]
    archived = result["provenance"]["launch"]["deployment"]["extra_env"]
    assert archived == [
        {"name": "HF_TOKEN", "value_from_env": "HF_TOKEN", "value_sha256": hashlib.sha256(token.encode()).hexdigest()},
        {"name": "VLLM_SSM_CONV_STATE_LAYOUT", "value": "SD"},
    ]
    assert json.loads(result["resources"]["runtime_memory"]["provenance"])["launch"] == result["provenance"]["launch"]
    for artifact in result["provenance"]["artifacts"]:
        assert artifact["evidence"]["launch"] == launches["tp2"]
    for source in path.parent.rglob("*.json"):
        _assert_no_credential(source.read_text(), token)


def _assert_no_credential(text, token):
    assert token not in text
    assert json.dumps(token)[1:-1] not in text


@pytest.mark.parametrize("token", ['synthetic-"private"-$746', "synthetic-private"])
def test_archived_credential_check_detects_unrelated_nested_field(token):
    with pytest.raises(AssertionError):
        _assert_no_credential(json.dumps({"unrelated": {"nested": token}}), token)


@pytest.mark.parametrize("rope", ["omitted", 0, 32])
def test_no_rope_checkpoint_rejects_indexer_rope(tmp_path, monkeypatch, rope):
    path, launches = _complete_fixture(tmp_path, monkeypatch, mla_rope=0)
    launch = launches["tp2"]
    model = Path(launch["model_config"]["path"])
    config = json.loads(model.read_text())
    config["text_config"]["mla_use_nope"] = True
    if rope == "omitted":
        config["text_config"]["dsa_config"].pop("index_rope_dim", None)
    else:
        config["text_config"]["dsa_config"]["index_rope_dim"] = rope
    model.write_text(json.dumps(config))
    launch["model_config"]["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
    _replace_launch(path, launches)
    _mutate(path, lambda record: record.update(model_config_sha256=launch["model_config"]["sha256"]))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("complete" if rope in ("omitted", 0) else "incomplete"), result["diagnostics"]
    if rope == 32:
        assert "index_rope_dim=0" in str(result["diagnostics"])


def test_non_speculative_indexer_rejects_slot_mapping_flag(monkeypatch):
    cache, scheduled = _kernel_view_fixture(monkeypatch)
    _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096, sequences=8)
    cache["kernel_block_views"]["indexer.0"]["maps_slot_mapping"] = True
    with pytest.raises(ValueError, match="native address mapping"):
        _physical_views(cache, scheduled, "fp8", runtime_k31.VERSION, context=4096, sequences=8)


@pytest.mark.parametrize("rope", ["omitted", 64, 66])
def test_indexer_rope_fits_mla_dimension(tmp_path, monkeypatch, rope):
    path, launches = _complete_fixture(tmp_path, monkeypatch, mla_rope=64)
    launch = launches["tp2"]
    model = Path(launch["model_config"]["path"])
    config = json.loads(model.read_text())
    dsa = config["text_config"]["dsa_config"]
    if rope == "omitted":
        dsa.pop("index_rope_dim")
    else:
        dsa["index_rope_dim"] = rope
    model.write_text(json.dumps(config))
    launch["model_config"]["sha256"] = hashlib.sha256(model.read_bytes()).hexdigest()
    _replace_launch(path, launches)
    _mutate(path, lambda record: record.update(model_config_sha256=launch["model_config"]["sha256"]))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == ("incomplete" if rope == 66 else "complete"), result["diagnostics"]
    if rope == 66:
        assert "indexer RoPE exceeds" in str(result["diagnostics"])


@pytest.mark.parametrize("field", ["cell_id", "collector_attempt_id"])
def test_partial_collector_phase_binding_is_rejected(tmp_path, monkeypatch, field):
    path, launches = _complete_fixture(tmp_path, monkeypatch)
    index = json.loads(path.read_text())
    attempt = index["configurations"]["tp2"]["attempts"][0]
    attempt["phases"]["decode"][field] = "partial"
    path.write_text(json.dumps(index))
    result = validate_observations(path, launches)["tp2"]
    assert result["status"] == "incomplete"
    assert "both cell_id and collector_attempt_id" in str(result["diagnostics"])
