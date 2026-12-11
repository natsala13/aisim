# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import csv

import pandas as pd
import pytest
from tools.support_matrix import support_matrix as support_matrix_module
from tools.support_matrix.support_matrix import (
    STATUS_FAIL,
    STATUS_FRAMEWORK_INCOMPATIBLE,
    STATUS_PASS,
    SUPPORT_MATRIX_HEADER,
    SUPPORT_MATRIX_IMAGE_WORKLOAD,
    SupportMatrix,
    TestConstraints,
    _encoder_perf_data_available,
    _get_encoder_coverage,
    _image_workload_csv_values,
)

from aisim_core.sdk import common

pytestmark = pytest.mark.unit

QWEN3_VL_MODELS = (
    "Qwen/Qwen3-VL-2B-Instruct",
    "Qwen/Qwen3-VL-4B-Instruct",
    "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen/Qwen3-VL-30B-A3B-Instruct",
    "Qwen/Qwen3-VL-32B-Instruct",
    "Qwen/Qwen3-VL-32B-Thinking",
    "Qwen/Qwen3-VL-235B-A22B-Instruct",
)


def test_qwen3_vl_acceptance_list_covers_the_default_roster():
    roster_variants = {model for model in common.SupportMatrixHFModels if model.startswith("Qwen/Qwen3-VL-")}

    assert roster_variants == set(QWEN3_VL_MODELS)


def _b200_system_spec() -> dict:
    return {"gpu": {"sm_version": 100, "fp8_tc_flops": 1, "fp4_tc_flops": 1}}


def _patch_constraints(monkeypatch) -> None:
    monkeypatch.setattr(
        support_matrix_module,
        "_get_test_constraints",
        lambda _model: TestConstraints(total_gpus=4, isl=256, osl=256, prefix=128, ttft=1500.0, tpot=50.0),
    )


def _encoder_df(mode: str, *, latency: float = 1.25, memory: float = 0.5) -> pd.DataFrame:
    memory_column = "encoder_memory" if mode == "agg" else "(e)memory"
    return pd.DataFrame({"encoder_latency": [latency, latency], memory_column: [memory, memory]})


@pytest.mark.usefixtures("raw_data_coordinates")
@pytest.mark.parametrize("model", QWEN3_VL_MODELS)
def test_all_default_qwen3_vl_variants_have_encoder_implementations_and_image_commands(monkeypatch, model):
    calls = []

    def fake_run_mode(**kwargs):
        calls.append(kwargs)
        return _encoder_df(kwargs["mode"])

    monkeypatch.setattr(SupportMatrix, "_run_mode", staticmethod(fake_run_mode))
    _patch_constraints(monkeypatch)

    statuses, errors, commands, sources = SupportMatrix.run_single_test(
        model=model,
        system="b200_sxm",
        backend="vllm",
        version="0.24.0",
        system_spec=_b200_system_spec(),
        modes_to_test=("agg",),
        include_commands=True,
    )

    coverage = _get_encoder_coverage(model)
    assert coverage.checkpoint_declares_encoder
    assert coverage.aic_encoder_implemented
    assert statuses == {"agg": STATUS_PASS}
    assert errors == {"agg": None}
    assert sources == {"agg": "silicon"}
    assert len(calls) == 1
    assert calls[0]["image_workload"] == SUPPORT_MATRIX_IMAGE_WORKLOAD
    assert "--image-height 1024" in commands["agg"]
    assert "--image-width 1024" in commands["agg"]
    assert "--num-images 1" in commands["agg"]


@pytest.mark.usefixtures("raw_data_coordinates")
@pytest.mark.parametrize(
    "model",
    [
        "Qwen/Qwen3-VL-8B-Instruct",
        "Qwen/Qwen3-VL-30B-A3B-Instruct",
    ],
)
def test_dense_and_moe_qwen3_vl_cover_agg_and_disagg_without_text_only_duplicate(monkeypatch, model):
    calls = []

    def fake_run_mode(**kwargs):
        calls.append(kwargs)
        return _encoder_df(kwargs["mode"])

    monkeypatch.setattr(SupportMatrix, "_run_mode", staticmethod(fake_run_mode))
    _patch_constraints(monkeypatch)

    statuses, errors = SupportMatrix.run_single_test(
        model=model,
        system="b200_sxm",
        backend="vllm",
        version="0.24.0",
        system_spec=_b200_system_spec(),
    )

    assert statuses == {"agg": STATUS_PASS, "disagg": STATUS_PASS}
    assert errors == {"agg": None, "disagg": None}
    assert [call["mode"] for call in calls] == ["agg", "disagg"]
    assert all(call["image_workload"] == SUPPORT_MATRIX_IMAGE_WORKLOAD for call in calls)


@pytest.mark.usefixtures("raw_data_coordinates")
@pytest.mark.parametrize(
    ("mode", "latency", "memory", "expected_field"),
    [
        ("agg", 0.0, 0.5, "encoder_latency"),
        ("disagg", 1.25, 0.0, "(e)memory"),
    ],
)
def test_encoder_model_cannot_pass_with_zero_encoder_evidence(monkeypatch, mode, latency, memory, expected_field):
    calls = []

    def fake_run_mode(**kwargs):
        calls.append(kwargs)
        return _encoder_df(kwargs["mode"], latency=latency, memory=memory)

    monkeypatch.setattr(SupportMatrix, "_run_mode", staticmethod(fake_run_mode))
    _patch_constraints(monkeypatch)

    statuses, errors = SupportMatrix.run_single_test(
        model="Qwen/Qwen3-VL-8B-Instruct",
        system="b200_sxm",
        backend="vllm",
        version="0.24.0",
        system_spec=_b200_system_spec(),
        modes_to_test=(mode,),
    )

    assert statuses == {mode: STATUS_FAIL}
    assert "ENCODER_NOT_EXERCISED" in errors[mode]
    assert expected_field in errors[mode]
    assert len(calls) == 1


@pytest.mark.parametrize(
    "model",
    [
        "stepfun-ai/Step-3.7-Flash",
    ],
)
def test_declared_but_unimplemented_encoder_is_explicit_failure(monkeypatch, model):
    def fail_if_run(**_kwargs):
        pytest.fail("an unsupported encoder must fail before running the text backbone")

    monkeypatch.setattr(SupportMatrix, "_run_mode", staticmethod(fail_if_run))
    _patch_constraints(monkeypatch)

    statuses, errors, commands, _sources = SupportMatrix.run_single_test(
        model=model,
        system="b200_sxm",
        backend="vllm",
        version="0.24.0",
        system_spec=_b200_system_spec(),
        include_commands=True,
    )

    coverage = _get_encoder_coverage(model)
    assert coverage.checkpoint_declares_encoder
    assert not coverage.aic_encoder_implemented
    assert statuses == {"agg": STATUS_FAIL, "disagg": STATUS_FAIL}
    assert all(error.startswith("ENCODER_UNSUPPORTED:") for error in errors.values())
    for mode, command in commands.items():
        assert "tools/support_matrix/generate_support_matrix.py" in command
        assert f"--mode {mode}" in command
        assert "--no-save" in command
        assert "--expect-status FAIL" in command
        assert "--expect-error-prefix ENCODER_UNSUPPORTED:" in command
        assert "aiconfigurator cli default" not in command


def test_text_only_model_keeps_existing_workload_and_command(monkeypatch):
    calls = []

    def fake_run_mode(**kwargs):
        calls.append(kwargs)
        return pd.DataFrame({"request_rate": [1.0]})

    monkeypatch.setattr(SupportMatrix, "_run_mode", staticmethod(fake_run_mode))
    _patch_constraints(monkeypatch)

    statuses, _errors, commands, _sources = SupportMatrix.run_single_test(
        model="Qwen/Qwen3-8B",
        system="b200_sxm",
        backend="vllm",
        version="0.24.0",
        system_spec=_b200_system_spec(),
        modes_to_test=("agg",),
        include_commands=True,
    )

    assert statuses == {"agg": STATUS_PASS}
    assert calls[0]["image_workload"] is None
    assert "--image-height" not in commands["agg"]
    assert "--image-width" not in commands["agg"]
    assert "--num-images" not in commands["agg"]
    assert _image_workload_csv_values("Qwen/Qwen3-8B") == ("", "", "")


def test_image_workload_metadata_is_persisted_and_matches_command(tmp_path):
    image_values = _image_workload_csv_values("Qwen/Qwen3-VL-8B-Instruct")
    command = (
        "uv run aiconfigurator cli default --model-path Qwen/Qwen3-VL-8B-Instruct "
        "--database-mode SILICON --image-height 1024 --image-width 1024 --num-images 1"
    )
    row = (
        "Qwen/Qwen3-VL-8B-Instruct",
        "Qwen3VLForConditionalGeneration",
        "b200_sxm",
        "vllm",
        "0.24.0",
        "agg",
        STATUS_PASS,
        None,
        command,
        "silicon",
        *image_values,
    )
    output_file = tmp_path / "support.csv"

    SupportMatrix.__new__(SupportMatrix).save_results_to_csv([row], str(output_file))
    with output_file.open(newline="") as handle:
        header, *rows = csv.reader(handle)

    assert header == SUPPORT_MATRIX_HEADER
    assert rows[0][10:13] == ["1024", "1024", "1"]


@pytest.mark.parametrize("status", [STATUS_PASS, STATUS_FAIL])
def test_legacy_encoder_row_cannot_be_upgraded_without_image_evidence(tmp_path, status):
    row = (
        "Qwen/Qwen3-VL-8B-Instruct",
        "Qwen3VLForConditionalGeneration",
        "b200_sxm",
        "vllm",
        "0.24.0",
        "agg",
        status,
        None if status == STATUS_PASS else "encoder execution failed",
        "uv run aiconfigurator cli default --database-mode SILICON",
        "silicon" if status == STATUS_PASS else "",
    )

    with pytest.raises(ValueError, match="Legacy multimodal rows cannot be upgraded"):
        SupportMatrix.__new__(SupportMatrix).save_results_to_csv([row], str(tmp_path / "support.csv"))


@pytest.mark.usefixtures("raw_data_coordinates")
@pytest.mark.parametrize(
    ("system", "backend", "version", "expected"),
    [
        ("a100_sxm", "trtllm", "1.0.0", False),
        ("b60", "vllm", "0.26.0", False),
        ("b200_sxm", "vllm", "0.24.0", True),
    ],
)
def test_encoder_perf_data_availability_matches_bundled_databases(system, backend, version, expected):
    assert _encoder_perf_data_available(system, backend, version) is expected


def _run_without_encoder_perf_data(monkeypatch):
    monkeypatch.setattr(
        SupportMatrix,
        "_run_mode",
        staticmethod(lambda **_kwargs: pytest.fail("the image workload must not run without encoder perf data")),
    )
    monkeypatch.setattr(support_matrix_module, "_encoder_perf_data_available", lambda *_args: False)
    _patch_constraints(monkeypatch)
    return SupportMatrix.run_single_test(
        model="Qwen/Qwen3-VL-8B-Instruct",
        system="a100_sxm",
        backend="trtllm",
        version="1.0.0",
        system_spec=_b200_system_spec(),
        include_commands=True,
    )


def test_implemented_encoder_without_perf_data_is_a_framework_incompatible_preflight(monkeypatch):
    statuses, errors, commands, sources = _run_without_encoder_perf_data(monkeypatch)

    assert statuses == {"agg": STATUS_FRAMEWORK_INCOMPATIBLE, "disagg": STATUS_FRAMEWORK_INCOMPATIBLE}
    assert all(error.startswith("ENCODER_DATA_UNAVAILABLE:") for error in errors.values())
    assert "a100_sxm/trtllm v1.0.0" in errors["agg"]
    assert "1x1024x1024" in errors["agg"]
    assert sources == {"agg": "", "disagg": ""}
    for mode, command in commands.items():
        assert "tools/support_matrix/generate_support_matrix.py" in command
        assert f"--mode {mode}" in command
        assert "--no-save" in command
        assert "--expect-status FRAMEWORK_INCOMPATIBLE" in command
        assert "--expect-error-prefix ENCODER_DATA_UNAVAILABLE:" in command
        assert "--image-height" not in command


def test_hardware_incompatibility_takes_precedence_over_missing_encoder_perf_data(monkeypatch):
    monkeypatch.setattr(
        SupportMatrix,
        "_run_mode",
        staticmethod(lambda **_kwargs: pytest.fail("neither preflight may fall through to the sweep")),
    )
    monkeypatch.setattr(support_matrix_module, "_encoder_perf_data_available", lambda *_args: False)
    monkeypatch.setattr(
        support_matrix_module,
        "get_hardware_incompatibility",
        lambda **_kwargs: support_matrix_module.HardwareIncompatibility(("fp8",), "no FP8 on this GPU"),
    )
    _patch_constraints(monkeypatch)

    statuses, errors = SupportMatrix.run_single_test(
        model="Qwen/Qwen3-VL-8B-Instruct",
        system="a100_sxm",
        backend="trtllm",
        version="1.0.0",
        system_spec=_b200_system_spec(),
        modes_to_test=("agg",),
    )

    assert statuses == {"agg": "HW_INCOMPATIBLE"}
    assert "no FP8 on this GPU" in errors["agg"]


@pytest.mark.usefixtures("raw_data_coordinates")
@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-27B", "nvidia/Qwen3.6-35B-A3B-NVFP4"])
def test_qwen35_encoder_is_implemented_through_the_nested_vision_config(monkeypatch, model):
    calls = []

    def fake_run_mode(**kwargs):
        calls.append(kwargs)
        return _encoder_df(kwargs["mode"])

    monkeypatch.setattr(SupportMatrix, "_run_mode", staticmethod(fake_run_mode))
    _patch_constraints(monkeypatch)

    statuses, errors, commands, _sources = SupportMatrix.run_single_test(
        model=model,
        system="b200_sxm",
        backend="vllm",
        version="0.24.0",
        system_spec=_b200_system_spec(),
        modes_to_test=("agg",),
        include_commands=True,
    )

    coverage = _get_encoder_coverage(model)
    assert coverage.checkpoint_declares_encoder
    assert coverage.aic_encoder_implemented
    assert statuses == {"agg": STATUS_PASS}
    assert errors == {"agg": None}
    assert calls[0]["image_workload"] == SUPPORT_MATRIX_IMAGE_WORKLOAD
    assert "--image-height 1024 --image-width 1024 --num-images 1" in commands["agg"]
