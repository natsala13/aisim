# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional MXFP4/fused-front decode path for the qualified Kimi graph deployment."""

from __future__ import annotations

import logging
import math
import re
import sys
from pathlib import Path

from aisim_core.data.hygiene import json_sidecar_value
from aisim_core.sdk.errors import InvalidEngineConfigurationError

logger = logging.getLogger(__name__)

PROFILE_NAME = "kimi_k31_fused_moe_graph.json"
KERNEL = "sglang_mxfp4_flashinfer_trtllm_moe_kimi_k31_situ_cuda_graph"
OP_NAME = "generation_kimi_fused_moe"
SCOPE = {
    "generation_router_gemm": "Gemm",
    "generation_latent_down_gemm": "Gemm",
    "generation_shared_gate_up_gemm": "Gemm",
    "generation_moe": "Moe",
    "generation_shared_act_gate": "Elementwise",
    "generation_shared_down_gemm": "Gemm",
}


def _curve_cell(row: dict, invalid_card: str) -> dict:
    if not isinstance(row, dict) or not all(
        type(row.get(key)) is int and 0 < row[key] < 2**32 for key in ("batch", "past")
    ):
        raise InvalidEngineConfigurationError(invalid_card)
    for key in ("exposed_front_ms", "shared_exposed_ms", "routed_scale", "standalone_lane_ms", "routed_active_ms"):
        value = row.get(key)
        if type(value) not in (float, int) or not 0 <= value <= sys.float_info.max:
            raise InvalidEngineConfigurationError(f"{invalid_card}: invalid {key}")
    reference, scale = row["standalone_lane_ms"], row["routed_scale"]
    if (
        reference <= 0
        or scale <= 0
        or not math.isclose(scale, float(row["routed_active_ms"]) / float(reference), rel_tol=1e-12)
    ):
        raise InvalidEngineConfigurationError(f"{invalid_card}: routed_scale disagrees with the fitted reference")
    cell = {key: row[key] for key in ("batch", "past", "exposed_front_ms", "shared_exposed_ms", "routed_scale")}
    cell["reference"] = {"StandaloneLaneMs": reference}
    return cell


def apply_kimi_fused_moe(ops: list, allreduce_profile: Path, allreduce_digest: str, deployment: dict) -> list:
    """Compile only alongside the matching all-reduce profile which owns finalize and RMSNorm."""
    path = allreduce_profile.with_name(PROFILE_NAME)
    invalid_card = f"incompatible native Kimi MoE calibration in {path}"
    try:
        card = json_sidecar_value(path.read_bytes())
    except FileNotFoundError:
        logger.warning("Using component MoE estimates for Kimi because the native calibration is missing at %s", path)
        return ops
    except (OSError, ValueError) as exc:
        raise InvalidEngineConfigurationError(f"{invalid_card}: {exc}") from exc
    if (
        not isinstance(card, dict)
        or card.get("schema_version") != 1
        or card.get("kind") != "kimi_k31_moe_fused_compute"
        or card.get("allreduce_profile_sha256") != allreduce_digest
        or card.get("moe_table_version") != deployment["native_version"]
        or card.get("moe_kernel_source") != KERNEL
        or any(
            card.get(key) != deployment[key]
            for key in ("sglang_commit", "checkpoint", "hardware", "native_version", "native_image_digest")
        )
        or card.get("model_config_sha256") != deployment["config_sha256"]
        or card.get("moe_layers") != 92
        or not isinstance(card.get("moe_perf_parquet_sha256"), str)
        or not re.fullmatch(r"[0-9a-fA-F]{64}", card["moe_perf_parquet_sha256"])
        or not isinstance(card.get("rows"), list)
        or not card["rows"]
    ):
        raise InvalidEngineConfigurationError(invalid_card)
    scope = []
    others = []
    expert = None
    for op in ops:
        kind, payload = next(iter(op.items()))
        expected = SCOPE.get(payload.get("name"))
        if expected is None:
            others.append(op)
            continue
        if expected != kind or payload["scale_factor"] != 92:
            raise InvalidEngineConfigurationError(f"unexpected Kimi MoE graph operator {op!r}")
        scope.append(op)
        if kind == "Moe":
            # The calibrated lookup is a single decode token per sequence.
            expert = {
                **payload,
                "quant_mode": "w4a8_mxfp4_mxfp8_trtllm",
                "moe_kernel_source": KERNEL,
                "is_context": False,
            }
    if expert is None or {next(iter(op.values()))["name"] for op in scope} != SCOPE.keys() or len(scope) != len(SCOPE):
        raise InvalidEngineConfigurationError("missing or duplicated Kimi MoE graph components")
    cells = [_curve_cell(row, invalid_card) for row in card["rows"]]
    cells.sort(key=lambda row: (row["batch"], row["past"]))
    primary = {"KimiK31FusedMoe": {"name": OP_NAME, "scale_factor": 1.0, "expert": expert, "cells": cells}}
    return [*others, {"Fallback": {"name": OP_NAME, "primary": primary, "fallback": scope}}]
