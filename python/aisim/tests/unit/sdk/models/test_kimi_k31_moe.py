# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from importlib.resources import files

import pytest

from aisim_core.sdk.errors import InvalidEngineConfigurationError
from aisim_core.sdk.models import kimi_k31_allreduce as ar
from aisim_core.sdk.models import kimi_k31_moe as moe

pytestmark = pytest.mark.unit


def test_packaged_moe_scope_uses_the_native_lane_and_requires_its_fused_finalize(tmp_path, caplog):
    root = files("aisim_core").joinpath("systems/profiles/kimi_k31/gb300/sglang/0.5.21")
    ar_path = root.joinpath(ar._PROFILE_NAME)
    ar_bytes = ar_path.read_bytes()
    deployment = json.loads(ar_bytes)
    digest = hashlib.sha256(ar_bytes).hexdigest()
    ops = [{kind: {"name": name, "scale_factor": 92}} for name, kind in moe.SCOPE.items()]
    tail = {"Gemm": {"name": "generation_latent_up_gemm", "scale_factor": 92}}
    rest, priced = moe.apply_kimi_fused_moe([*ops, tail], ar_path, digest, deployment)
    assert rest == tail
    assert priced["Fallback"]["fallback"] == ops
    primary = priced["Fallback"]["primary"]["KimiK31FusedMoe"]
    assert primary["expert"]["moe_kernel_source"] == moe.KERNEL
    assert primary["expert"]["quant_mode"] == "w4a8_mxfp4_mxfp8_trtllm"
    assert {(row["batch"], row["past"]) for row in primary["cells"]} == {
        (row["batch"], row["past"]) for row in deployment["rows"]
    }
    assert moe.apply_kimi_fused_moe(ops, tmp_path / ar._PROFILE_NAME, digest, deployment) is ops
    assert str(tmp_path / moe.PROFILE_NAME) in caplog.text
    with pytest.raises(InvalidEngineConfigurationError, match="incompatible native"):
        moe.apply_kimi_fused_moe(ops, ar_path, "different all-reduce boundary", deployment)
    for invalid_scope in (ops[1:], [*ops, ops[0]]):
        with pytest.raises(InvalidEngineConfigurationError, match="missing or duplicated"):
            moe.apply_kimi_fused_moe(invalid_scope, ar_path, digest, deployment)
    card = json.loads(root.joinpath(moe.PROFILE_NAME).read_bytes())
    ambiguous = json.dumps(card).replace('"routed_scale":', '"routed_scale": 7, "routed_scale":', 1)
    (tmp_path / moe.PROFILE_NAME).write_text(ambiguous)
    with pytest.raises(InvalidEngineConfigurationError, match=rf"{moe.PROFILE_NAME}.*duplicate JSON key.*routed_scale"):
        moe.apply_kimi_fused_moe(ops, tmp_path / ar._PROFILE_NAME, digest, deployment)
    assert [c["reference"] for c in primary["cells"]] == [
        {"StandaloneLaneMs": row["standalone_lane_ms"]} for row in card["rows"]
    ]
    for change in (
        {"schema_version": 0},
        {"kind": "other"},
        {"moe_layers": 91},
        {"rows": []},
        {"moe_perf_parquet_sha256": "invalid"},
        {"rows": [{**card["rows"][0], "standalone_lane_ms": 1.0}]},
    ):
        (tmp_path / moe.PROFILE_NAME).write_text(json.dumps({**card, **change}))
        with pytest.raises(InvalidEngineConfigurationError, match="incompatible native"):
            moe.apply_kimi_fused_moe(ops, tmp_path / ar._PROFILE_NAME, digest, deployment)
