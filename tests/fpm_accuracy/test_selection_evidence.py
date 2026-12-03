# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import runpy
from pathlib import Path

import pytest


def test_selection_evidence_requires_the_measured_sdk_on_each_side():
    directory = Path(__file__).resolve().parents[2] / "benchmarks/evidence/kimi-k31-20261201/fpm-selection"
    pair = runpy.run_path(str(directory / "pair.py"))["pair"]
    receipt = json.loads((directory / "results.json").read_text())
    inputs = {
        side: {
            "sdk_commit": receipt[f"{side}_commit"],
            "query_batch_total_kv": receipt["query_batch_total_kv"],
            "decode_anchors_batch_kv_ms": receipt["decode_anchors_batch_kv_ms"],
            "cases": {
                model: {scope: values[side] for scope, values in scopes.items()}
                for model, scopes in receipt["cases"].items()
            },
        }
        for side in ("base", "candidate")
    }
    base, candidate = inputs["base"], inputs["candidate"]
    assert pair(base, candidate) == receipt
    with pytest.raises(ValueError, match="base SDK commit"):
        pair(candidate, candidate)
    with pytest.raises(ValueError, match="candidate SDK commit"):
        pair(base, base)
