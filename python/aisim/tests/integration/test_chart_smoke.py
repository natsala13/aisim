# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the chart smoke search through the real recommendation command."""

import hashlib
import importlib.util
import json
import shutil
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import pytest
import yaml

from aisim.config.cli import CorePredictionConfig
from aisim.sweeper import SweepResult

pytestmark = pytest.mark.integration


@pytest.fixture
def charts(monkeypatch):
    # Notebook visualization is covered separately by test_sanity_check.py. Only
    # isolate that import; the smoke config, subprocess and search all run as shipped.
    monkeypatch.setitem(sys.modules, "import_ipynb", types.ModuleType("import_ipynb"))
    monkeypatch.setitem(sys.modules, "validate_database", types.ModuleType("validate_database"))
    tool = Path(__file__).resolve().parents[2] / "tools/sanity_check/create_charts.py"
    spec = importlib.util.spec_from_file_location("chart_smoke_integration", tool)
    charts = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, charts)
    spec.loader.exec_module(charts)
    return charts


@pytest.fixture
def smoke_artifacts(charts, monkeypatch):
    # CI prefetches the pinned operation data. Resolve it before making the
    # command offline: no model metadata, weights or additional tables are needed.
    charts._systems_data_root()
    monkeypatch.setenv("AISIM_DATA_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    artifacts = {}
    temporary_directory = charts.tempfile.TemporaryDirectory

    @contextmanager
    def capture_smoke_artifacts():
        # Inspect real output before the smoke helper removes its work directory.
        with temporary_directory() as workdir:
            yield workdir
            output = Path(workdir) / "out"
            ledger = output / "recommendation.json"
            if ledger.is_file():
                artifacts["ledger"] = ledger.read_text()
            artifacts["configs"] = [
                yaml.safe_load(path.read_text()) for path in sorted((output / "recommendations").glob("*.yaml"))
            ]

    monkeypatch.setattr(charts.tempfile, "TemporaryDirectory", capture_smoke_artifacts)
    return artifacts


def test_chart_smoke_search_selects_and_writes_a_recommendation(charts, smoke_artifacts):
    from aisim_core.sdk.perf_database import resolve_query_version

    systems_root = str(Path(charts._systems_data_root()).parent)
    version = resolve_query_version("h200_sxm", "sglang", "current", systems_paths=[systems_root])
    run_smoke, reason = charts.should_run_cli_smoke_test("h200_sxm", "sglang", version)
    assert run_smoke, reason
    cmd, success, stdout, stderr = charts.run_cli_smoke_test("h200_sxm", "sglang", version, systems_root=systems_root)

    assert success, f"{cmd}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    result = SweepResult.from_json(smoke_artifacts["ledger"])
    selected = result.selected_candidates
    assert selected, "the real search must evaluate and select a feasible candidate"
    assert len(smoke_artifacts["configs"]) == len(selected)
    for candidate, raw in zip(selected, smoke_artifacts["configs"], strict=True):
        assert raw == candidate.prediction_config
        config = CorePredictionConfig.model_validate(raw)
        assert config.engine.estimation_mode == "op_level"
        assert (config.engine.model, config.engine.hardware, config.engine.backend, config.engine.backend_version) == (
            "Qwen/Qwen3-32B",
            "h200_sxm",
            "sglang",
            version,
        )


def test_chart_smoke_rejects_missing_operations_even_with_fpm_data(charts, smoke_artifacts, monkeypatch, tmp_path):
    """A synthetic whole-model table must not conceal an empty operation table."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    from aisim_core.data.systems import PACKAGED_SYSTEMS_DIR
    from aisim_core.sdk import models
    from aisim_core.sdk.config import ModelConfig
    from aisim_core.sdk.operations.fpm_forward import _CELL_MATCH_COLUMNS

    system, backend, version = "h200_sxm", "vllm", "0.32.0"
    source = charts._perf_file_paths(charts._systems_data_root(), system, backend, version)
    root = tmp_path / "systems"
    data = root / "data" / system / backend / version
    data.mkdir(parents=True)
    shutil.copyfile(PACKAGED_SYSTEMS_DIR / f"{system}.yaml", root / f"{system}.yaml")
    for name in charts.CLI_SMOKE_REQUIRED_PERF_FILES:
        if name == "gemm_perf.parquet":
            pq.write_table(pq.read_table(source[name]).slice(0, 0), data / name)
        else:
            shutil.copyfile(source[name], data / name)
    (data / "collection_meta.yaml").write_text(yaml.safe_dump({"tables": {"gemm_perf": {"status": "partial"}}}))

    # Synthetic constant timings are a fallback-selection fixture, not measured
    # performance evidence. Cover each TP the smoke search can choose.
    rows = []
    for tp in (1, 2, 4, 8):
        model = models.get_model("Qwen/Qwen3-32B", ModelConfig(tp_size=tp, forward_model="fpm"), backend)
        identity = dict(zip(_CELL_MATCH_COLUMNS, model.context_ops[0]._match_identity, strict=True))
        for name in ("tp", "pp", "dp", "moe_tp", "moe_ep", "cp"):
            identity[name] = int(identity[name])
        for name in ("enable_wideep", "enable_eplb"):
            identity[name] = identity[name] == "True"
        for phase, tokens, kv in (("prefill", 1024, 0), ("decode", 0, 0), ("decode", 0, 1024)):
            rows.append(
                identity
                | {
                    "cell_id": f"synthetic-{phase}-tp{tp}",
                    "model_path": model.model_path,
                    "system": system,
                    "backend": backend,
                    "backend_version": version,
                    "weight_quantization": identity["gemm_quant_mode"],
                    "workload_kind": phase,
                    "batch_size": 1,
                    "total_prefill_tokens": tokens,
                    "total_kv_read_tokens": kv,
                    "partition_policy": "balanced_v1",
                    "latency_ms": 1.0,
                }
            )
    parquet = data / "fpm_forward_perf.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    parquet.with_suffix(".metadata.json").write_text(
        json.dumps(
            {
                "schema_name": "aic_fpm_forward_perf",
                "schema_version": 6,
                "coordinate_system": "iteration_totals_balanced_v1",
                "measurement_policy": "dynamo_native_single_sample_v1",
                "row_count": len(rows),
                "parquet_sha256": hashlib.sha256(parquet.read_bytes()).hexdigest(),
                "system": system,
                "backend": backend,
                "backend_version": version,
            }
        )
    )
    monkeypatch.setattr(charts, "_systems_data_root", lambda: str(root / "data"))
    assert charts.should_run_cli_smoke_test(system, backend, version)[0]

    original_config = charts.cli_smoke_config

    def auto_config(*args, **kwargs):
        config = original_config(*args, **kwargs)
        config["engine"]["ais_perf_model"]["estimation_mode"] = "auto"
        return config

    with monkeypatch.context() as patch:
        patch.setattr(charts, "cli_smoke_config", auto_config)
        cmd, success, stdout, stderr = charts.run_cli_smoke_test(system, backend, version)
    assert success, f"FPM control must select a recommendation: {cmd}\n{stdout}\n{stderr}"
    assert SweepResult.from_json(smoke_artifacts["ledger"]).selected_candidates

    _cmd, success, stdout, stderr = charts.run_cli_smoke_test(system, backend, version)
    assert not success, f"operation-only smoke must refuse missing GEMM data:\n{stdout}\n{stderr}"
    assert not SweepResult.from_json(smoke_artifacts["ledger"]).selected_candidates
