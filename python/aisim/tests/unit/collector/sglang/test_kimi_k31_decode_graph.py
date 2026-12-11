# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A graph label requires current device timestamps from the selected native Kimi attention graph."""

import sys
from collections import namedtuple
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from collector.sglang import collect_kimi_k31_dsa_v1 as native

pytestmark = pytest.mark.unit
SOURCE = "sglang_dsa_indexer_flashmla_kv_kv_flashmla_packed_cuda_graph"
ShapeKey = namedtuple("ShapeKey", ["size", "variant"])


class Event:
    def __init__(self, cuda, external):
        self.cuda = cuda
        self.external = external
        self.time = None

    def record(self):
        if self.cuda.capturing:
            assert self.external
            self.cuda.nodes.append(self)
        else:
            self.time = self.cuda.clock

    def elapsed_time(self, end):
        assert self.cuda.synced
        return end.time - self.time

    def synchronize(self):
        self.cuda.synced = True


class FakeCuda:
    def __init__(self):
        self.clock = 0
        self.capturing = False
        self.nodes = []
        self.synced = False

    def Event(self, *, enable_timing, external=False):  # noqa: N802 - mirrors torch.cuda.Event
        assert enable_timing
        return Event(self, external)

    def is_current_stream_capturing(self):
        return self.capturing


@pytest.fixture
def capture(monkeypatch):
    cuda = FakeCuda()
    hooks = {}

    @contextmanager
    def install(name, hook):
        hooks[name] = hook
        try:
            yield
        finally:
            del hooks[name]

    attention = type("KimiK3MLAAttention", (), {})()
    attention.indexer = object()
    attention.num_local_heads = 12
    attention.use_output_gate = True
    attention.register_forward_pre_hook = lambda hook: install("before", hook)
    attention.register_forward_hook = lambda hook: install("after", hook)
    model = SimpleNamespace(named_modules=lambda: [("model.layers.0.self_attn", attention)])
    native_backend = SimpleNamespace(
        token_to_kv_pool=SimpleNamespace(dsa_kv_cache_store_fp8=True, fp8_cast_on_write=False, kv_cache_dim=656),
        dsa_decode_impl="flashmla_kv",
    )

    class FullCudaGraphBackend:
        def __init__(self):
            self._cuda_graph_runner = SimpleNamespace(model_runner=SimpleNamespace(model=model))
            self._graphs = {}

        def capture_one(self, key, *, module_calls=1):
            for capture_active in (False, False, True):  # 2 unmeasured native warmups before actual capture
                cuda.capturing = capture_active
                for _ in range(module_calls):
                    if hooks:
                        hooks["before"](attention, ())
                        hooks["after"](attention, (), None)
            cuda.capturing = False
            self._graphs[key] = object()

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_executor.forward_context",
        SimpleNamespace(get_attn_backend=lambda: native_backend),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend",
        SimpleNamespace(FullCudaGraphBackend=FullCudaGraphBackend),
    )
    return cuda, FullCudaGraphBackend(), SimpleNamespace(batch_size=4, num_heads=12)


@pytest.mark.parametrize(
    ("defect", "error"),
    [
        (None, None),
        ("eager", "did not replay"),
        ("padding", "padded bucket"),
        ("recaptured", "different attention capture"),
        ("stale", "outside this graph replay"),
        ("zero", "timestamps are invalid"),
        ("nan", "timestamps are invalid"),
    ],
)
def test_timing_uses_the_target_graph_and_each_fresh_module_event_pair(capture, defect, error):
    cuda, backend, case = capture
    key = ShapeKey(case.batch_size, "decode")
    other = ShapeKey(case.batch_size * 2, "decode")
    with native._capture_decode_attention(case) as captures:
        backend.capture_one(other)
        backend.capture_one(key)
    graph = backend._graphs[key]
    assert set(captures) == {graph} and tuple(cuda.nodes) == captures[graph][:2]
    decode = SimpleNamespace(backend=backend)
    invocations = 0

    def forward(batch):
        nonlocal invocations
        invocations += 1
        cuda.synced = False
        decode._replay_graph_key = other if defect == "padding" else key
        if defect == "recaptured":
            backend._graphs[key] = object()
        if defect != "stale" or invocations == 1:
            # Both markers are within this 100 ms forward, bracketing just the target module.
            start, end = cuda.nodes
            start.time = cuda.clock + 10
            end.time = start.time + invocations
            if defect == "zero":
                end.time = start.time
            elif defect == "nan":
                end.time = float("nan")
        cuda.clock += 100
        return SimpleNamespace(can_run_graph=defect != "eager")

    runner = SimpleNamespace(forward=forward, decode_cuda_graph_runner=decode)
    if error:
        with pytest.raises(RuntimeError, match=error):
            native._measure_decode_graph(cuda, runner, case, captures)
    else:
        samples, source, receipt = native._measure_decode_graph(cuda, runner, case, captures)
        assert invocations == 13
        assert samples == list(range(4, 14)) and source == SOURCE
        assert receipt["capture_batch_size"] == case.batch_size and receipt["native_replays"] == 13
        mappings = yaml.safe_load((Path(native.__file__).parents[1] / "kernel_source_backends.yaml").read_text())
        assert [row["backend"] for row in mappings["mappings"] if row["kernel_source"] == source] == ["flashmla"]


@pytest.mark.parametrize("count", [0, 2])
def test_capture_requires_exactly_one_attention_boundary_and_restores_backend(capture, count):
    _cuda, backend, case = capture
    original = type(backend).capture_one
    with pytest.raises(RuntimeError, match="exactly once"), native._capture_decode_attention(case) as captures:
        backend.capture_one(ShapeKey(case.batch_size, "decode"), module_calls=count)
    assert not captures and type(backend).capture_one is original
