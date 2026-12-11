#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Support matrix generation and validation utilities.

This module provides the SupportMatrix class for generating and validating
the model/system/backend/version support matrix for AIConfigurator.
"""

import csv
import json
import logging
import multiprocessing
import os
import shlex
import traceback
from concurrent.futures import BrokenExecutor, ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import pandas as pd
from packaging.version import Version
from tqdm import tqdm

from aisim.generator.naive import _estimate_model_weight_bytes

# The MoE communication resolver has no home outside the legacy AIC SDK yet.
from aisim.sdk.moe_comm_resolver import (
    a2a_covers_parallel,
    moe_compute_coverage,
    resolve_model_config_moe_comm,
    select_moe_comm_backend,
)
from aisim_core.sdk import common, perf_database
from aisim_core.sdk import config as sdk_config
from aisim_core.sdk.models import (
    _get_model_info,
    _infer_quant_modes_from_raw_config,
    attention_op_keys,
    check_is_moe,
    get_model_family,
    resolve_dsv4_moe_arch_mode,
    resolve_kimi_k3_moe_arch_mode,
    resolve_sglang_mla_compute,
    resolve_vllm_moe_execution_mode,
)
from aisim_core.sdk.models.base import _MODEL_REGISTRY
from aisim_core.sdk.models.blocks.moe import LARGE_EP_READY_FAMILIES, MoEBlockShape
from aisim_core.sdk.models.helpers import (
    _apply_model_quant_defaults,
    attention_projection_exclusions,
    trtllm_mla_runs_fp8,
)
from aisim_core.sdk.operations.attention import EncoderAttention
from aisim_core.sdk.operations.moe_comm import MOE_A2A_BACKENDS, nodes_for
from aisim_core.sdk.operations.util_empirical import PROVENANCE_ORDER, capture_provenance, worst_provenance
from aisim_core.sdk.parallel_lists import build_disagg_parallel_lists
from aisim_core.sdk.utils import enumerate_parallel_config, get_model_config_from_model_path

logger = logging.getLogger(__name__)

STATUS_PASS = "PASS"
STATUS_HYBRID_PASS = "HYBRID_PASS"
STATUS_FAIL = "FAIL"
STATUS_HW_INCOMPATIBLE = "HW_INCOMPATIBLE"
STATUS_FRAMEWORK_INCOMPATIBLE = "FRAMEWORK_INCOMPATIBLE"
# ErrMsg prefixes of the deterministic encoder preflights in run_single_test.
ENCODER_UNSUPPORTED_PREFIX = "ENCODER_UNSUPPORTED:"
ENCODER_DATA_UNAVAILABLE_PREFIX = "ENCODER_DATA_UNAVAILABLE:"
VALID_STATUSES = frozenset(
    {STATUS_PASS, STATUS_HYBRID_PASS, STATUS_FAIL, STATUS_HW_INCOMPATIBLE, STATUS_FRAMEWORK_INCOMPATIBLE}
)
VALID_PROVENANCE_SOURCES = frozenset(PROVENANCE_ORDER)
SUPPORT_MATRIX_BASE_HEADER = [
    "HuggingFaceID",
    "Architecture",
    "System",
    "Backend",
    "Version",
    "Mode",
    "Status",
    "ErrMsg",
]
# "Source" = data provenance of PASS/HYBRID_PASS (silicon, or the worst empirical
# transfer tier that fired: empirical/xshape/xquant/xprofile/xop). Empty otherwise.
# The image fields persist the exact multimodal workload exercised by the row.
# They stay empty for text-only checkpoints.
SUPPORT_MATRIX_HEADER_WITH_SOURCE = SUPPORT_MATRIX_BASE_HEADER + ["Command", "Source"]
SUPPORT_MATRIX_HEADER = SUPPORT_MATRIX_HEADER_WITH_SOURCE + ["ImageHeight", "ImageWidth", "NumImages"]
_BYTES_PER_PARAM = 2
_FP8_QUANT_MODE_NAMES = frozenset({"fp8", "fp8_static", "fp8_block", "w4afp8"})
_NATIVE_FP4_QUANT_MODE_NAMES = frozenset({"nvfp4"})
_FP8_SOFTWARE_FALLBACK_SYSTEMS = frozenset({"b60"})
_DSV4_VLLM_NATIVE_W4A8_MIN_VERSION = Version("0.24.0")


class ModelMetadataError(RuntimeError):
    """Fatal failure while loading metadata needed to generate trustworthy rows."""


def _combination_sort_key(combo: tuple[str, str, str, str]) -> tuple[tuple[int, str], str, str, str]:
    model, system, backend, version = combo
    return common.get_support_matrix_system_sort_key(system), backend, version, model


def _combination_group_key(combo: tuple[str, str, str, str]) -> tuple[str, str, str]:
    _model, system, backend, version = combo
    return system, backend, version


@dataclass(frozen=True)
class TestConstraints:
    total_gpus: int
    isl: int
    osl: int
    prefix: int
    ttft: float
    tpot: float


@dataclass(frozen=True)
class ImageWorkload:
    image_height: int
    image_width: int
    num_images: int

    def command_args(self) -> list[str]:
        return [
            "--image-height",
            str(self.image_height),
            "--image-width",
            str(self.image_width),
            "--num-images",
            str(self.num_images),
        ]

    def csv_values(self) -> tuple[str, str, str]:
        return str(self.image_height), str(self.image_width), str(self.num_images)


@dataclass(frozen=True)
class EncoderCoverage:
    checkpoint_declares_encoder: bool
    aic_encoder_implemented: bool
    architecture: str

    @property
    def workload(self) -> ImageWorkload | None:
        return SUPPORT_MATRIX_IMAGE_WORKLOAD if self.aic_encoder_implemented else None


@dataclass(frozen=True)
class HardwareIncompatibility:
    missing_datatypes: tuple[str, ...]
    reason: str


# One deterministic image is enough to force encoder execution while keeping the
# daily matrix bounded. This matches the existing tier-2 multimodal regression case.
SUPPORT_MATRIX_IMAGE_WORKLOAD = ImageWorkload(image_height=1024, image_width=1024, num_images=1)


def _get_encoder_coverage(model: str) -> EncoderCoverage:
    """Return checkpoint declaration and AIC implementation state separately."""
    try:
        model_info = _get_model_info(model)
    except Exception as exc:
        raise ModelMetadataError(f"Failed to load model metadata for {model!r}: {exc}") from exc
    raw_config = model_info.get("raw_config") or {}
    vision_config = raw_config.get("vision_config")
    architecture = model_info["architecture"]
    # Some bundled configs intentionally retain only the normalized text fields
    # needed by AIC.  The architecture registry is the durable declaration for
    # those trimmed multimodal checkpoints (for example Llama 4 and Step-3.7).
    checkpoint_declares_encoder = (isinstance(vision_config, dict) and bool(vision_config)) or (
        architecture in common.MULTIMODAL_TEXT_CONFIG_KEY
    )

    # ``VisionEncoderConfig`` is emitted only when the config parser knows how to
    # normalize this architecture's encoder: either as the model's extra_params
    # (Qwen3-VL) or nested under a hybrid model config's ``vision_config``
    # (Qwen3.5). The subsequent nonzero evidence gate catches a model
    # implementation that fails to turn it into executable ops.
    extra_params = model_info.get("extra_params")
    aic_encoder_implemented = checkpoint_declares_encoder and (
        isinstance(extra_params, common.VisionEncoderConfig)
        or isinstance(getattr(extra_params, "vision_config", None), common.VisionEncoderConfig)
    )
    return EncoderCoverage(
        checkpoint_declares_encoder=checkpoint_declares_encoder,
        aic_encoder_implemented=aic_encoder_implemented,
        architecture=architecture,
    )


def _encoder_unsupported_error(model: str, coverage: EncoderCoverage) -> str:
    return (
        f"{ENCODER_UNSUPPORTED_PREFIX} checkpoint "
        f"{model!r} declares a vision encoder, but AIC has no encoder implementation "
        f"for architecture {coverage.architecture!r}."
    )


def _encoder_perf_data_available(system: str, backend: str, version: str) -> bool | None:
    """Return whether the encoder-attention perf table exists for this database.

    ``None`` means no database exists for the combination at all; the regular
    sweep path owns that failure. ``False`` means the ``encoder_attention``
    table is absent, so the canonical image workload can never be answered on
    this system/backend/version.
    """
    database = perf_database.get_database(system, backend, version)
    if database is None:
        return None
    EncoderAttention.load_data(database)
    data = getattr(database, "_encoder_attention_data", None)
    return bool(data is not None and data.loaded)


def _encoder_data_unavailable_error(
    model: str, system: str, backend: str, version: str, workload: ImageWorkload
) -> str:
    return (
        f"{ENCODER_DATA_UNAVAILABLE_PREFIX} "
        f"{system}/{backend} v{version} has no encoder_attention perf data, so the canonical "
        f"{workload.num_images}x{workload.image_height}x{workload.image_width} image workload "
        f"for {model!r} cannot be exercised."
    )


def _image_workload_csv_values(model: str) -> tuple[str, str, str]:
    workload = _get_encoder_coverage(model).workload
    return workload.csv_values() if workload is not None else ("", "", "")


def _support_matrix_row_command(
    *,
    model: str,
    system: str,
    backend: str,
    version: str,
    database_mode: str = "SILICON",
    transfer_policy: str | None = None,
    constraints: TestConstraints | None = None,
    image_workload: ImageWorkload | None = None,
) -> str:
    """Return the repo-local CLI command that checks this model/system/backend path."""
    if constraints is None:
        constraints = _get_test_constraints(model)
    parts = [
        "uv",
        "run",
        "aiconfigurator",
        "cli",
        "default",
        "--model-path",
        model,
        "--total-gpus",
        str(constraints.total_gpus),
        "--system",
        system,
        "--backend",
        backend,
        "--backend-version",
        version,
        "--database-mode",
        database_mode,
        "--isl",
        str(constraints.isl),
        "--osl",
        str(constraints.osl),
        "--prefix",
        str(constraints.prefix),
        "--ttft",
        str(constraints.ttft),
        "--tpot",
        str(constraints.tpot),
        "--top-n",
        "1",
        "--no-color",
        # Mirror the executed path: the matrix pins the compiled engine, so
        # the replay command must too.
        "--engine-step-backend",
        "rust",
    ]
    if image_workload is not None:
        parts.extend(image_workload.command_args())
    if transfer_policy:
        parts.extend(["--transfer-policy", transfer_policy])
    return " ".join(shlex.quote(str(part)) for part in parts)


def _encoder_preflight_row_command(
    *,
    model: str,
    system: str,
    backend: str,
    version: str,
    mode: str,
    expect_status: str,
    expect_error_prefix: str,
) -> str:
    """Return a replay command for a deterministic support-matrix encoder preflight."""
    parts = [
        "uv",
        "run",
        "python",
        "tools/support_matrix/generate_support_matrix.py",
        "--model",
        model,
        "--system",
        system,
        "--backend",
        backend,
        "--backend-version",
        version,
        "--mode",
        mode,
        "--max-workers",
        "1",
        "--no-save",
        "--expect-status",
        expect_status,
        "--expect-error-prefix",
        expect_error_prefix,
    ]
    return " ".join(shlex.quote(str(part)) for part in parts)


def _assert_encoder_evidence(
    pareto_df: pd.DataFrame,
    *,
    mode: str,
    workload: ImageWorkload,
    engine_step_backend: str,
) -> None:
    """Reject a nominally successful run that silently skipped its encoder."""
    memory_column = "encoder_memory" if mode == "agg" else "(e)memory"
    required_columns = ("encoder_latency", memory_column)
    missing_columns = [column for column in required_columns if column not in pareto_df.columns]
    if missing_columns:
        raise RuntimeError(
            "ENCODER_NOT_EXERCISED: "
            f"{mode} {engine_step_backend} results for the canonical "
            f"{workload.num_images}x{workload.image_height}x{workload.image_width} image workload "
            f"are missing encoder evidence column(s): {', '.join(missing_columns)}."
        )

    invalid_columns = []
    for column in required_columns:
        values = pd.to_numeric(pareto_df[column], errors="coerce")
        if values.isna().any() or (values <= 0).any():
            invalid_columns.append(column)
    if invalid_columns:
        raise RuntimeError(
            "ENCODER_NOT_EXERCISED: "
            f"{mode} {engine_step_backend} results for the canonical "
            f"{workload.num_images}x{workload.image_height}x{workload.image_width} image workload "
            f"contain non-positive encoder evidence in: {', '.join(invalid_columns)}."
        )


# Tiered constraints by model size (parameter count)
_SMALL = TestConstraints(total_gpus=4, isl=256, osl=256, prefix=128, ttft=1500.0, tpot=50.0)
_MEDIUM = TestConstraints(total_gpus=32, isl=256, osl=256, prefix=128, ttft=2000.0, tpot=50.0)
_LARGE = TestConstraints(total_gpus=128, isl=256, osl=256, prefix=128, ttft=2000000.0, tpot=50000.0)

_SIZE_TIERS: list[tuple[float, TestConstraints]] = [
    (10e9, _SMALL),  # < 10B params
    (100e9, _MEDIUM),  # 10B - 100B params
]
_DEFAULT_TIER = _LARGE  # > 100B params


def _get_test_constraints(model_path: str) -> TestConstraints:
    """Return the appropriate test constraints based on estimated model size."""
    weight_bytes = _estimate_model_weight_bytes(model_path)
    num_params = weight_bytes / _BYTES_PER_PARAM
    for threshold, constraints in _SIZE_TIERS:
        if num_params < threshold:
            logger.info(
                "Model %s: ~%.1fB params → %s",
                model_path,
                num_params / 1e9,
                constraints,
            )
            return constraints
    logger.info(
        "Model %s: ~%.1fB params → %s",
        model_path,
        num_params / 1e9,
        _DEFAULT_TIER,
    )
    return _DEFAULT_TIER


def _is_known_framework_incompatible_gap(
    *,
    model: str,
    system: str,
    system_spec: dict,
    backend: str,
    version: str,
    error_message: str | None,
) -> bool:
    """Return True for deterministic framework/data gaps that should not stay plain FAIL."""
    if not error_message:
        return False

    normalized = error_message.lower()

    # MiMo-V2-Flash uses head_dim=192 attention, which the TRT-LLM kernel cannot run
    # on Hopper/Blackwell (SM90/SM100): illegal-memory-access / cublas / OOM, so the
    # attention data can't be collected on those GPUs. It collects fine on Ada (l40s,
    # SM89) and on sglang/vllm. Treat MiMo+trtllm failures on the SM90+ datacenter GPUs
    # as a framework gap; leave l40s (works) and a100 (Ampere, hardware-limited) alone.
    if (
        model == "XiaomiMiMo/MiMo-V2-Flash"
        and backend == common.BackendName.trtllm.value
        and system not in {"l40s", "a100_sxm"}
        and (
            "failed to query context attention data" in normalized
            or "illegal memory access" in normalized
            or "illegal-memory-access" in normalized
            or "cublas" in normalized
            or "out of memory" in normalized
            or "cuda oom" in normalized
        )
    ):
        return True

    # vLLM has no consumable path for the native DeepSeek-V4
    # w4a8_mxfp4_mxfp8 MoE label before 0.24.0 or outside the SM100
    # capability family. On supported combinations, either error is a
    # data-path regression and must remain FAIL rather than being rescued by
    # HYBRID. Keep this expectation capability- and minimum-version-based so
    # future database versions fail closed if their native data regresses.
    parsed_version = common.parse_support_matrix_version(version)
    sm_version = (system_spec.get("gpu") or {}).get("sm_version")
    native_dsv4_w4a8_expected = (
        parsed_version is not None
        and parsed_version >= _DSV4_VLLM_NATIVE_W4A8_MIN_VERSION
        and sm_version is not None
        and 100 <= sm_version < 110
    )
    if (
        backend == common.BackendName.vllm.value
        and "DeepSeek-V4" in model
        and not native_dsv4_w4a8_expected
        and (
            "unsupported moe quant mode 'w4a8_mxfp4_mxfp8'" in normalized
            or "deepseek-v4 mhc module data not loaded" in normalized
            or "no mhc module rows loaded" in normalized
        )
    ):
        return True

    if "unsupported gemm quant mode 'fp8_static'" in normalized:
        return True

    # W4A16 NVFP4 MoE is intentionally data-less: its scale-aware profile is
    # estimated through XPROFILE from a collected sibling. A SILICON run must
    # therefore fail admission, while the standard HYBRID retry is the
    # supported execution path.
    if "unsupported moe quant mode 'w4a16_nvfp4'" in normalized:
        return True

    if system == "rtx_pro_6000_server":
        if (
            "rtx_pro_6000_server/nccl/" in normalized
            or "failed to query context attention data" in normalized
            or "failed to query moe data" in normalized
        ):
            return True
        if backend == common.BackendName.sglang.value and version == "0.5.10":
            return (
                "unsupported gemm quant mode 'fp8_block'" in normalized
                or "unsupported moe quant mode 'nvfp4'" in normalized
                or (
                    model in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}
                    and "unsupported moe quant mode 'w4a16_mxfp4'" in normalized
                )
                or "dsa_context_module_perf.txt" in normalized
            )
        if backend == common.BackendName.trtllm.value and version == "1.3.0rc10":
            return (
                "unsupported moe quant mode 'fp8_block'" in normalized
                or ("DeepSeek-V4" in model and "unsupported moe quant mode 'w4a8_mxfp4_mxfp8'" in normalized)
                or (
                    model in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}
                    and "unsupported moe quant mode 'w4a16_mxfp4'" in normalized
                )
                or (model == "moonshotai/Kimi-K2.5" and "unsupported moe quant mode 'int4_wo'" in normalized)
                or "dsa_context_module_perf.txt" in normalized
            )
        if backend == common.BackendName.vllm.value and version == "0.19.0":
            return "unsupported moe quant mode 'nvfp4'" in normalized or "dsa_context_module_perf.txt" in normalized

    return (
        model == "moonshotai/Kimi-K2.5"
        and system == "b200_sxm"
        and backend == common.BackendName.trtllm.value
        and version == "1.3.0rc10"
        and "unsupported moe quant mode 'int4_wo'" in normalized
    )


def _is_known_hw_incompatible_gap(
    *,
    system: str,
    error_message: str | None,
) -> bool:
    """Return True for deterministic runtime errors caused by GPU capability gaps."""
    if not error_message:
        return False

    normalized = error_message.lower()
    return system == "l40s" and (
        "unsupported gemm quant mode 'fp8_block'" in normalized
        or "unsupported moe quant mode 'fp8_block'" in normalized
        or "unsupported moe quant mode 'w4a16_mxfp4'" in normalized
        or "unsupported moe quant mode 'w4a8_mxfp4_mxfp8'" in normalized
        or "unsupported context_attention quant mode 'fp8'" in normalized
        or "unsupported generation_attention quant mode 'fp8'" in normalized
        or "ampere/ada cards only supports fp16 and bf16 data type" in normalized
        or "dsa_context_module_perf.parquet" in normalized
        or "dsa_generation_module_perf.parquet" in normalized
        or "quant_mode=<gemmquantmode.fp8_block" in normalized
        or "quant_mode=<moequantmode.fp8_block" in normalized
        or "quant_mode=<moequantmode.w4a16_mxfp4" in normalized
        or "quant_mode=<moequantmode.w4a8_mxfp4_mxfp8" in normalized
    )


def _enum_name(value: object | None) -> str | None:
    if value is None:
        return None
    return value.name if hasattr(value, "name") else str(value)


def _format_datatype_list(datatypes: tuple[str, ...]) -> str:
    if len(datatypes) == 1:
        return datatypes[0]
    return ", ".join(datatypes[:-1]) + f" or {datatypes[-1]}"


def _gpu_label(system: str, system_spec: dict) -> str:
    sm_version = (system_spec.get("gpu") or {}).get("sm_version")
    if sm_version is None:
        return system
    return f"{system} (SM{sm_version})"


def _gpu_supports_datatype(system: str, system_spec: dict, datatype: str) -> bool:
    gpu_spec = system_spec.get("gpu") or {}
    sm_version = gpu_spec.get("sm_version")
    if datatype == "FP8":
        # Intel Arc Pro B60 can run FP8 PyTorch/vLLM model paths by converting
        # FP8 to BF16. Do not model it as native FP8 throughput in b60.yaml.
        if system.lower() in _FP8_SOFTWARE_FALLBACK_SYSTEMS:
            return True
        return "fp8_tc_flops" in gpu_spec or (sm_version is not None and sm_version >= 89)
    if datatype == "FP4":
        return "fp4_tc_flops" in gpu_spec or (sm_version is not None and sm_version >= 100)
    return True


def _required_datatypes_for_model(model: str, backend: str) -> tuple[str, ...]:
    """Infer hardware datatypes required by a model's quantization metadata."""
    model_info = dict(_get_model_info(model))
    raw_config = model_info.get("raw_config", {}) or {}
    architecture = model_info["architecture"]
    model_config = sdk_config.ModelConfig(tp_size=1, moe_tp_size=1, moe_ep_size=1)
    _apply_model_quant_defaults(model_config, raw_config, architecture, backend)

    quant_mode_names = {
        _enum_name(model_config.gemm_quant_mode),
        _enum_name(model_config.moe_quant_mode),
        _enum_name(model_config.kvcache_quant_mode),
        _enum_name(model_config.fmha_quant_mode),
    }
    quant_mode_names.discard(None)

    raw_quant_algo = str(raw_config.get("quant_algo") or "").lower()
    raw_kv_cache_algo = str(raw_config.get("kv_cache_quant_algo") or "").lower()
    expert_dtype = str(raw_config.get("expert_dtype") or "").lower()

    required: set[str] = set()
    if quant_mode_names & _NATIVE_FP4_QUANT_MODE_NAMES or raw_quant_algo == "nvfp4" or expert_dtype == "fp4":
        required.add("FP4")
    if quant_mode_names & _FP8_QUANT_MODE_NAMES or raw_quant_algo in {"fp8", "fp8_block"}:
        required.add("FP8")
    if raw_kv_cache_algo == "fp8":
        required.add("FP8")

    # Keep FP4 first so FP4 model failures on older GPUs read as FP4 incompatibility
    # even when the model also uses FP8 scales or KV cache.
    return tuple(datatype for datatype in ("FP4", "FP8") if datatype in required)


def get_hardware_incompatibility(
    *,
    model: str,
    system: str,
    backend: str,
    system_spec: dict,
) -> HardwareIncompatibility | None:
    """Return a deterministic hardware/model datatype incompatibility, if any."""
    model_info = dict(_get_model_info(model))
    gpu_spec = system_spec.get("gpu") or {}
    sm_version = gpu_spec.get("sm_version")
    if (
        backend == common.BackendName.sglang.value
        and model_info["architecture"] in {"DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM"}
        and sm_version is not None
        and sm_version < 90
    ):
        return HardwareIncompatibility(
            missing_datatypes=(),
            reason=(
                f"{_gpu_label(system, system_spec)} does not support SGLang DSA/NSA module collectors "
                f"required by {model}; SGLang DSA/NSA module collectors require SM90+."
            ),
        )

    required_datatypes = _required_datatypes_for_model(model, backend)
    missing = tuple(dt for dt in required_datatypes if not _gpu_supports_datatype(system, system_spec, dt))
    if not missing:
        return None

    datatype_text = _format_datatype_list(missing)
    return HardwareIncompatibility(
        missing_datatypes=missing,
        reason=f"{_gpu_label(system, system_spec)} does not support {datatype_text} required by {model}",
    )


def _format_exception_for_csv(error_message: str | None) -> str | None:
    if not error_message:
        return None
    cwd = os.getcwd() + os.sep
    return error_message.replace(cwd, "").replace("\n", "\\n")


# Per-process SupportMatrix instance for ProcessPoolExecutor workers.
# Set in the parent before forking; children inherit via copy-on-write.
# We explicitly use a "fork" mp context (see _run_parallel_combinations) so
# this works on macOS too, where the default start method is "spawn".
_worker_matrix: "SupportMatrix | None" = None
_worker_modes_to_test: tuple[str, ...] | None = None

_fork_ctx = multiprocessing.get_context("fork")


def _process_combination_worker(
    combo: tuple[str, str, str, str],
) -> list[tuple[str, ...]]:
    """
    Run a single combination in a worker process. Uses the process-local SupportMatrix.
    Must be a module-level function for pickling by ProcessPoolExecutor.
    """
    assert _worker_matrix is not None
    model, system, backend, version = combo
    status_dict, error_dict, command_dict, provenance_dict = _worker_matrix.run_single_test(
        model=model,
        system=system,
        backend=backend,
        version=version,
        modes_to_test=_worker_modes_to_test,
        include_commands=True,
    )
    architecture = _worker_matrix.get_architecture(model)
    image_values = _image_workload_csv_values(model)
    return [
        (
            model,
            architecture,
            system,
            backend,
            version,
            mode,
            status_dict[mode],
            error_dict[mode],
            command_dict[mode],
            provenance_dict.get(mode, ""),
            *image_values,
        )
        for mode in status_dict
    ]


def _terminate_process_pool(executor: ProcessPoolExecutor) -> None:
    """Stop active workers before shutting down a pool after a fatal error.

    Python 3.10-3.13 do not expose ``terminate_workers()``, so use the
    executor-owned process table rather than terminating unrelated active
    children. The normal completion path continues to use graceful shutdown.
    """
    processes = list((getattr(executor, "_processes", None) or {}).values())
    for process in processes:
        try:
            if process.is_alive():
                process.terminate()
        except Exception:
            logger.exception("Failed to terminate support-matrix worker process %s", process.pid)
    executor.shutdown(wait=True, cancel_futures=True)


# Models whose experts TRT-LLM runs as MXFP4 weights with MXFP8 activations on Blackwell.
_GPTOSS_BLACKWELL_MODELS = frozenset({"openai/gpt-oss-120b", "openai/gpt-oss-20b"})
# Native FP4 routed-expert DeepSeek-V4 checkpoints, unsupported on Hopper, and their FP8 builds.
_DSV4_NATIVE_FP4_TO_FP8_MODEL = {
    "deepseek-ai/DeepSeek-V4-Flash": "sgl-project/DeepSeek-V4-Flash-FP8",
    "deepseek-ai/DeepSeek-V4-Pro": "sgl-project/DeepSeek-V4-Pro-FP8",
    "nvidia/DeepSeek-V4-Flash-NVFP4": "sgl-project/DeepSeek-V4-Flash-FP8",
    "nvidia/DeepSeek-V4-Pro-NVFP4": "sgl-project/DeepSeek-V4-Pro-FP8",
}
# MoE families that also get PP=2 / TP=8 / 16-GPU workers on Blackwell.
_LARGE_PIPELINE_PARALLEL_MODEL_FAMILIES = frozenset({"DEEPSEEKV32", "DEEPSEEKV4"})
_LARGE_PIPELINE_PARALLEL_LISTS = {
    "num_gpu_list": [16],
    "tp_list": [8],
    "pp_list": [2],
    "dp_list": [1],
    "moe_tp_list": [1, 2, 4, 8],
    "moe_ep_list": [1, 2, 4, 8],
}
# Multi-node EP ladder of an aggregated MoE worker: the GPU, attention-DP and EP sizes it also
# explores when the perf data covers large EP. vLLM has none: its ladder is the covered EP sizes.
_AGG_LARGE_EP_SIZES = {"trtllm": [2, 4, 8, 16, 32, 64], "sglang": [8, 16, 32, 64]}
# Phases whose large-EP data a role needs: the ones it runs, plus context, because a worker's
# weights are sized from its context ops.
_LARGE_EP_PHASES = {
    "agg": ("context", "generation"),
    "prefill": ("context",),
    "decode": ("generation", "context"),
}


class MatrixTask:
    """One (mode, model, system, backend, version) matrix cell, resolved for the FPE planner.

    The flat task fields stay readable as attributes: the role identity (``model_path`` for
    aggregated serving, ``prefill_*`` / ``decode_*`` for disaggregated serving, which share one
    model, system, backend and version) and the workload. Construction resolves the quant modes
    of the checkpoint and the parallel search lists of each role; ``iter_parallel`` and
    ``build_model_config`` then give the planner each worker topology and its model configuration.
    """

    def __init__(self, **fields: object) -> None:
        vars(self).update(fields)
        self.forward_model = "op_level"
        self._roles = ("agg",) if self.serving_mode == "agg" else ("prefill", "decode")
        prefix = "" if self.serving_mode == "agg" else "prefill_"
        self._model = fields[f"{prefix}model_path"]
        self._system = fields[f"{prefix}system_name"]
        self._backend = fields[f"{prefix}backend_name"]
        self._version = fields[f"{prefix}backend_version"]

        replacement = _DSV4_NATIVE_FP4_TO_FP8_MODEL.get(self._model)
        if replacement and perf_database.is_hopper_system(self._system):
            raise ValueError(
                f"{self._model} uses native FP4 routed-expert weights and is not supported on "
                f"Hopper systems. Use {replacement} instead."
            )
        info = get_model_config_from_model_path(self._model)
        self._raw_config = info.get("raw_config", {})
        self._architecture = info["architecture"]
        self._family = get_model_family(self._model)
        self._is_moe = check_is_moe(self._model)

        modes = self._checkpoint_quant_modes()
        self._quant = {role: dict(modes) for role in self._roles}
        # Large-EP coverage is keyed on the checkpoint MoE mode, before any hardware remap.
        self._coverage = self._large_ep_coverage(modes["moe_quant_mode"])
        self._lists = self._agg_lists() if self.serving_mode == "agg" else self._disagg_lists()
        large_pp = (
            self._is_moe
            and self._family in _LARGE_PIPELINE_PARALLEL_MODEL_FAMILIES
            and self.total_gpus >= 16
            and perf_database.is_blackwell_system(self._system)
        )
        cp_list = [1, 2, 4, 8] if self._supports_cp() else [1]
        # Disaggregated serving needs a GPU for each of its two workers.
        if self.serving_mode == "agg":
            if self.total_gpus < 0:
                raise ValueError(f"total_gpus of agg must be no smaller than 0, got {self.total_gpus}")
        elif self.total_gpus < 2:
            raise ValueError(f"total_gpus must be greater than 2 for disagg, got {self.total_gpus}")
        for role, lists in self._lists.items():
            if large_pp:
                for dim, extra in _LARGE_PIPELINE_PARALLEL_LISTS.items():
                    lists[dim] = sorted(set(lists[dim]) | set(extra))
            lists["num_gpu_list"] = [n for n in lists["num_gpu_list"] if n <= self.total_gpus]
            # Prefill CP never runs on a decode worker.
            lists["cp_list"] = [1] if role == "decode" else cp_list
        self._fmha_from_data: set[str] = set()
        for role in self._roles:
            self._resolve_runtime_quant_modes(role)

    def _checkpoint_quant_modes(self) -> dict[str, object]:
        """Quant modes of the checkpoint, with the MoE mode mapped to the lane the backend runs."""
        inferred = _infer_quant_modes_from_raw_config(self._raw_config)
        moe = resolve_dsv4_moe_arch_mode(self._model, self._system, self._backend, None)
        if moe is None:
            moe = resolve_kimi_k3_moe_arch_mode(self._model, self._system, self._backend)
        if moe is None:
            moe = inferred.get("moe_quant_mode")
        architectures = self._raw_config.get("architectures")
        moe = resolve_vllm_moe_execution_mode(
            moe,
            self._backend,
            architectures[0] if isinstance(architectures, list) else self._raw_config.get("architecture"),
        )
        if (
            self._backend == "trtllm"
            and self._model in _GPTOSS_BLACKWELL_MODELS
            and perf_database.is_blackwell_system(self._system)
        ):
            moe = common.MoEQuantMode.w4a8_mxfp4_mxfp8
        fallbacks = {
            "gemm_quant_mode": common.GEMMQuantMode.bfloat16,
            "moe_quant_mode": common.MoEQuantMode.bfloat16,
            "kvcache_quant_mode": common.KVCacheQuantMode.bfloat16,
            "fmha_quant_mode": common.FMHAQuantMode.bfloat16,
            "comm_quant_mode": common.CommQuantMode.half,
        }
        resolved = dict(inferred, moe_quant_mode=moe)
        return {key: fallback if resolved.get(key) is None else resolved[key] for key, fallback in fallbacks.items()}

    def _resolve_runtime_quant_modes(self, role: str) -> None:
        """Map the role's checkpoint quant modes to what the system, backend and perf data serve."""
        modes = self._quant[role]
        if not perf_database.is_blackwell_system(self._system):
            # No native FP4 tensor cores: the runtimes dequantize FP4 weights to BF16.
            if modes["gemm_quant_mode"] == common.GEMMQuantMode.nvfp4:
                modes["gemm_quant_mode"] = common.GEMMQuantMode.nvfp4_wo
            if modes["moe_quant_mode"] == common.MoEQuantMode.nvfp4:
                modes["moe_quant_mode"] = common.MoEQuantMode.nvfp4_wo
        if role == "decode":
            return  # No generation table is keyed on the FMHA mode.
        fp8, bf16 = common.FMHAQuantMode.fp8, common.FMHAQuantMode.bfloat16
        if modes["fmha_quant_mode"] == bf16:
            sm_version = perf_database.load_system_spec(self._system).get("gpu", {}).get("sm_version")
            if trtllm_mla_runs_fp8(self._backend, sm_version, self._model, modes["kvcache_quant_mode"]):
                modes["fmha_quant_mode"] = fp8  # TRT-LLM runs MLA attention in FP8 on an FP8 KV cache.
        if modes["fmha_quant_mode"] != fp8:
            return

        # An inferred fp8 falls back to bfloat16 when bfloat16 has data in more of the context
        # attention tables the role's topologies reach (fused and large-EP) than fp8 has.
        regimes = {self._is_large_ep(role, topology) for topology in self.iter_parallel(role)} or {False}
        ctx_ops = [
            attention_op_keys(self._family, self._backend, large_ep, architecture=self._architecture)[0]
            for large_ep in sorted(regimes)
        ]
        database = self._database()
        if database is None:
            return
        gemm = modes["gemm_quant_mode"]
        supported: dict[str, list[str]] = {}
        for ctx_op in ctx_ops:
            table = ctx_op
            if ctx_op == "context_mla" and gemm != common.GEMMQuantMode.bfloat16:
                # Mixed-precision attention projections bypass the profiled MLA module row.
                excluded = attention_projection_exclusions(self._raw_config) & {"q", "kv", "o"}
                if excluded and excluded != {"q", "kv", "o"}:
                    table = "context_mla_granular"
            supported[ctx_op] = perf_database.context_fmha_supported_modes(
                database, table, modes["kvcache_quant_mode"], architecture=self._architecture, gemm_quant_mode=gemm
            )
        informative = [names for names in supported.values() if names]
        if sum(bf16.name in names for names in informative) > sum(fp8.name in names for names in informative):
            modes["fmha_quant_mode"] = bf16
            self._fmha_from_data.add(role)

    def _database(self):
        """The cell's perf database view, or None when its data is not packaged."""
        try:
            return perf_database.get_database_view(
                self._system,
                self._backend,
                self._version,
                allow_missing_data=self.database_mode != common.DatabaseMode.SILICON.name,
                database_mode=self.database_mode,
                transfer_policy=self.transfer_policy,
            )
        except Exception as exc:
            if isinstance(exc, FileNotFoundError) or perf_database.has_perf_data_not_available_cause(exc):
                return None
            raise

    def _gpus_per_node(self) -> int:
        spec = perf_database.load_system_spec(self._system)
        return int(spec.get("node", {}).get("num_gpus_per_node", 0) or 0)

    def _supports_cp(self) -> bool:
        model_class = _MODEL_REGISTRY.get(self._family)
        return model_class is not None and model_class.supports_cp(self._backend)

    def _large_ep_coverage(self, moe_quant_mode: common.MoEQuantMode) -> dict[str, dict[str, set[int]]]:
        """``{phase: {comm_backend: {moe_ep, ...}}}`` the perf data can price as large EP.

        An EP size counts for a phase when a communication backend of this framework has
        all-to-all data for the model shape at that EP and node span, admits the configuration,
        and the expert-compute table covers the shape. Missing data gives ``{}``.
        """
        if not self._is_moe or self._family not in LARGE_EP_READY_FAMILIES:
            return {}
        try:
            shape = MoEBlockShape.from_model_info(_get_model_info(self._model))
        except Exception:  # not a MoE checkpoint, or an unparsable config
            return {}
        gpus_per_node = self._gpus_per_node()
        sm_version = perf_database.load_system_spec(self._system).get("gpu", {}).get("sm_version")
        sm_version = int(sm_version) if sm_version is not None else None
        database = self._database()
        a2a_probe = getattr(database, "moe_a2a_coverage", None)
        coverage: dict[str, dict[str, set[int]]] = {}
        if not gpus_per_node or a2a_probe is None:
            return coverage
        for phase in ("context", "generation"):
            a2a = a2a_probe(shape.hidden_size, shape.topk, shape.num_experts, moe_quant_mode, phase)
            compute = moe_compute_coverage(
                database,
                backend_name=self._backend,
                hidden_size=shape.hidden_size,
                inter_size=shape.moe_inter_size,
                topk=shape.topk,
                num_experts=shape.num_experts,
                quant_mode=moe_quant_mode,
                phase=phase,
            )
            per_backend: dict[str, set[int]] = {}
            for name, comm_backend in MOE_A2A_BACKENDS.items():
                if self._backend not in comm_backend.frameworks or phase not in comm_backend.inference_phases:
                    continue
                eps = {
                    ep
                    for ep in compute
                    if a2a_covers_parallel(
                        a2a.get(name, set()),
                        framework=self._backend,
                        comm_backend=name,
                        moe_ep_size=ep,
                        expected_nodes=nodes_for(ep, gpus_per_node),
                        gpus_per_node=gpus_per_node,
                    )
                    and comm_backend.feasible(
                        topk=shape.topk,
                        num_experts=shape.num_experts,
                        moe_tp_size=1,
                        moe_ep_size=ep,
                        sm_version=sm_version,
                    )
                }
                if eps:
                    per_backend[name] = eps
            if per_backend:
                coverage[phase] = per_backend
        return coverage

    def _large_ep_eps(self, role: str) -> set[int]:
        """Covered EP sizes, in every phase the role needs, that span more than one node."""
        gpus_per_node = self._gpus_per_node()
        per_phase = [set().union(*self._coverage.get(phase, {}).values()) for phase in _LARGE_EP_PHASES[role]]
        return {ep for ep in set.intersection(*per_phase) if ep > gpus_per_node}

    def _is_large_ep(self, role: str, topology) -> bool:
        """Whether the perf data prices this topology with a MoE communication backend."""
        _tp, _pp, dp, moe_tp, moe_ep, _cp = topology
        if moe_tp != 1 or moe_ep <= 1:
            return False
        resolved = select_moe_comm_backend(
            self._coverage, backend_name=self._backend, attention_dp_size=dp, moe_ep_size=moe_ep
        )
        return set(_LARGE_EP_PHASES[role]) <= set(resolved)

    def _agg_lists(self) -> dict[str, dict[str, list[int]]]:
        sizes = [1, 2, 4, 8, 16] if self._is_moe or self._system in ("gb200", "gb300") else [1, 2, 4, 8]
        moe_sizes = sizes if self._is_moe else [1]
        lists = {"num_gpu_list": sizes, "tp_list": sizes, "pp_list": [1], "dp_list": moe_sizes}
        lists.update(moe_tp_list=moe_sizes, moe_ep_list=moe_sizes)
        eps = sorted(self._large_ep_eps("agg"))
        if eps:
            # The worker explores both regimes: the fused defaults and the multi-node EP ladder.
            ladder = _AGG_LARGE_EP_SIZES.get(self._backend, eps)
            for dim in ("num_gpu_list", "dp_list", "moe_ep_list"):
                lists[dim] = sorted(set(lists[dim]) | set(ladder))
        return {"agg": lists}

    def _disagg_lists(self) -> dict[str, dict[str, list[int]]]:
        def defaults(large_ep: bool) -> dict[str, dict[str, list[int]]]:
            pair = build_disagg_parallel_lists(
                backend_name=self._backend,
                is_moe=self._is_moe,
                prefill_system=self._system,
                decode_system=self._system,
                prefill_enable_wideep=large_ep,
                decode_enable_wideep=large_ep,
                moe_backend=None,
            )
            return dict(zip(self._roles, pair, strict=True))

        fused, wide = defaults(False), defaults(True)
        resolved = {}
        for role in self._roles:
            lists = fused[role]
            eps = sorted(self._large_ep_eps(role))
            if eps:
                # A covered role explores both regimes; vLLM's ladder is the covered EP sizes.
                lists = {dim: sorted(set(values) | set(wide[role][dim])) for dim, values in lists.items()}
                if self._backend == "vllm":
                    for dim in ("num_gpu_per_worker", "dp_list", "moe_ep_list"):
                        lists[dim] = sorted(set(lists[dim]) | set(eps))
            lists = dict(lists)
            lists["num_gpu_list"] = lists.pop("num_gpu_per_worker")
            resolved[role] = lists
        return resolved

    def iter_parallel(self, role: str):
        """Yield the role's ``[tp, pp, dp, moe_tp, moe_ep, cp]`` worker topologies."""
        backend = common.BackendName[self._backend]
        parallel = enumerate_parallel_config(**self._lists[role], is_moe=self._is_moe, backend=backend)
        if self._family == "MUSEGLIMMER" and backend == common.BackendName.sglang:
            # SGLang rejects a mixed attention TP/CP topology for Muse.
            parallel = [cfg for cfg in parallel if cfg[5] == 1 or (cfg[0] == 1 and cfg[2] == 1)]
        return iter(parallel)

    def build_model_config(self, *, role: str, parallel) -> sdk_config.ModelConfig:
        """Model configuration of one worker topology of the role."""
        tp, pp, dp, moe_tp, moe_ep, cp = parallel
        model_config = sdk_config.ModelConfig(
            tp_size=tp,
            pp_size=pp,
            attention_dp_size=dp,
            moe_tp_size=moe_tp,
            moe_ep_size=moe_ep,
            cp_size=cp,
            **self._quant[role],
            forward_model=self.forward_model or "op_level",
            num_gpus_per_node=self._gpus_per_node() or None,
            system=self._system,
            _gemm_quant_mode_is_explicit=False,
            _fmha_quant_mode_from_data=role in self._fmha_from_data,
        )
        # Large EP is a property of the topology: the data decides its communication backend.
        resolve_model_config_moe_comm(
            model_config,
            model_path=self._model,
            backend_name=self._backend,
            database=self._database(),
            required_phases=_LARGE_EP_PHASES[role],
            coverage_snapshot=self._coverage,
        )
        if role != "decode":
            resolve_sglang_mla_compute(
                model_config,
                self._model,
                self._backend,
                self._version,
                perf_database.load_system_spec(self._system),
                fmha_quant_mode_explicit=False,
            )
        return model_config


class SupportMatrix:
    """
    Helper to generate and validate the model/system/backend/version support matrix.
    """

    def __init__(self):
        logger.info("Loading models...")
        self.models: set[str] = self.get_models()
        logger.info("Found %d models", len(self.models))
        # database structure: {system: {backend: [version]}}
        logger.info("Discovering perf databases...")
        self.databases: dict[str, dict[str, list[str]]] = self.load_databases()
        logger.info("Discovered perf databases for %d systems", len(self.databases))

    def get_models(self):
        """Get the curated model roster used by default matrix generation."""
        return set[str](common.SupportMatrixHFModels)

    def get_architecture(self, huggingface_id: str) -> str:
        """Get the HuggingFace architecture for a model."""
        try:
            return _get_model_info(huggingface_id)["architecture"]
        except Exception as exc:
            raise ModelMetadataError(f"Failed to load model metadata for {huggingface_id!r}: {exc}") from exc

    def get_systems(self):
        return set(common.SupportedSystems)

    def get_backends(self):
        return set(x.value for x in common.BackendName)

    def load_databases(self):
        return perf_database.get_supported_databases()

    def __get_hardware_and_backend_combinations(self) -> list[tuple[str, str, str]]:
        """
        Iterate over all combinations of hardware, and inference backend, version.
        """
        for hardware in common.sort_support_matrix_systems(self.get_systems()):
            hardware_databases = self.databases.get(hardware, {})
            for backend in sorted(self.get_backends()):
                for version in sorted(hardware_databases.get(backend, [])):
                    yield hardware, backend, version

    def __get_model_and_hardware_and_backend_combinations(self) -> list[tuple[str, str, str, str]]:
        """
        Iterate over all combinations of models, hardware, and inference backend, version.
        """
        for hardware, backend, version in self.__get_hardware_and_backend_combinations():
            for model in self.models:
                yield model, hardware, backend, version

    def generate_combinations(self):
        """
        Generate all combinations of models, hardware, and inference backend, version.
        """
        combinations = sorted(self.__get_model_and_hardware_and_backend_combinations(), key=_combination_sort_key)
        return combinations

    @staticmethod
    def _create_task(
        *,
        mode: str,
        model: str,
        system: str,
        backend: str,
        version: str,
        constraints: TestConstraints,
        image_workload: ImageWorkload | None = None,
        database_mode: str | None = None,
        task_type: type | None = None,
    ) -> MatrixTask:
        # ``task_type`` is the legacy AIC Task for _run_mode; the FPE planner takes the default.
        task_type = task_type or MatrixTask
        # ``database_mode`` is supplied per-pass by run_single_test's silicon-first /
        # hybrid-rescue two-pass ("SILICON" then "HYBRID"); the env is only a fallback
        # default for any direct caller.
        resolved_mode = database_mode or os.environ.get("AIC_SM_DATABASE_MODE", "SILICON")
        common_kwargs = {
            "total_gpus": constraints.total_gpus,
            "isl": constraints.isl,
            "osl": constraints.osl,
            "prefix": constraints.prefix,
            "ttft": constraints.ttft,
            "tpot": constraints.tpot,
            # Hardcoded (not a parameter): the config value outranks the ambient
            # AICONFIGURATOR_ENGINE_STEP_BACKEND env var, so PASS/FAIL cannot
            # become host-dependent (an unknown ambient value would raise in
            # should_use_rust_engine_step).
            "engine_step_backend": "rust",
            "database_mode": resolved_mode,
            # Optional fine-grained HYBRID transfer policy for coverage experiments
            # (e.g. AIC_SM_TRANSFERS="off" or "xshape,xquant"). None -> all kinds on.
            "transfer_policy": os.environ.get("AIC_SM_TRANSFERS") or None,
        }
        if image_workload is not None:
            common_kwargs.update(
                image_height=image_workload.image_height,
                image_width=image_workload.image_width,
                num_images_per_request=image_workload.num_images,
            )
        if mode == "disagg":
            # v2 disagg forbids shared top-level worker fields; fan out to both roles.
            return task_type(
                serving_mode="disagg",
                prefill_model_path=model,
                decode_model_path=model,
                prefill_system_name=system,
                decode_system_name=system,
                prefill_backend_name=backend,
                decode_backend_name=backend,
                prefill_backend_version=version,
                decode_backend_version=version,
                **common_kwargs,
            )
        return task_type(
            serving_mode="agg",
            model_path=model,
            system_name=system,
            backend_name=backend,
            backend_version=version,
            **common_kwargs,
        )

    @staticmethod
    def _run_mode(
        *,
        mode: str,
        model: str,
        system: str,
        backend: str,
        version: str,
        constraints: TestConstraints,
        image_workload: ImageWorkload | None = None,
        database_mode: str | None = None,
    ) -> pd.DataFrame | None:
        # The legacy AIC sweep: this runner and its Task go away together with that sweep.
        from aisim.sdk.task_v2 import Task

        task = SupportMatrix._create_task(
            mode=mode,
            model=model,
            system=system,
            backend=backend,
            version=version,
            constraints=constraints,
            image_workload=image_workload,
            database_mode=database_mode,
            task_type=Task,
        )
        pareto_df = task.run()
        if pareto_df is None:
            raise RuntimeError("Task returned no result")
        return pareto_df

    @staticmethod
    def run_single_test(
        model: str,
        system: str,
        backend: str,
        version: str,
        *,
        system_spec: dict | None = None,
        modes_to_test: tuple[str, ...] | list[str] | None = None,
        include_commands: bool = False,
    ) -> tuple[dict[str, str], dict[str, str | None]] | tuple[dict[str, str], dict[str, str | None], dict[str, str]]:
        """
        Run a single configuration test for both agg and disagg modes.

        Args:
            model: Model name
            system: System/hardware name
            backend: Backend name
            version: Backend version
            system_spec: Optional system spec to avoid reloading the database for hardware preflight.

        Returns:
            Tuple of (dict with statuses, dict with error messages).
            Status values are PASS, HYBRID_PASS, FAIL, HW_INCOMPATIBLE, or
            FRAMEWORK_INCOMPATIBLE. PASS is reserved for a SILICON success;
            HYBRID_PASS means SILICON failed but the HYBRID retry succeeded.
            Both dicts have keys "agg" and "disagg".
        """
        if modes_to_test is None:
            modes_to_test = ("agg", "disagg")
        else:
            modes_to_test = tuple(modes_to_test)
            unsupported_modes = set(modes_to_test) - {"agg", "disagg"}
            if unsupported_modes:
                raise ValueError(f"Unsupported support-matrix mode(s): {sorted(unsupported_modes)}")
        try:
            constraints = _get_test_constraints(model)
        except Exception as exc:
            raise ModelMetadataError(f"Failed to load model sizing metadata for {model!r}: {exc}") from exc
        encoder_coverage = _get_encoder_coverage(model)
        image_workload = encoder_coverage.workload
        statuses: dict[str, str] = {}
        error_messages = {}
        provenance: dict[str, str] = dict.fromkeys(modes_to_test, "")
        transfer_policy = os.environ.get("AIC_SM_TRANSFERS") or None
        commands = {
            mode: _support_matrix_row_command(
                model=model,
                system=system,
                backend=backend,
                version=version,
                database_mode="SILICON",
                transfer_policy=transfer_policy,
                constraints=constraints,
                image_workload=image_workload,
            )
            for mode in modes_to_test
        }

        if encoder_coverage.checkpoint_declares_encoder and not encoder_coverage.aic_encoder_implemented:
            reason = _encoder_unsupported_error(model, encoder_coverage)
            statuses = dict.fromkeys(modes_to_test, STATUS_FAIL)
            error_messages = dict.fromkeys(modes_to_test, reason)
            commands = {
                mode: _encoder_preflight_row_command(
                    model=model,
                    system=system,
                    backend=backend,
                    version=version,
                    mode=mode,
                    expect_status=STATUS_FAIL,
                    expect_error_prefix=ENCODER_UNSUPPORTED_PREFIX,
                )
                for mode in modes_to_test
            }
            if include_commands:
                return statuses, error_messages, commands, provenance
            return statuses, error_messages

        if system_spec is None:
            database = perf_database.get_database(system, backend, version)
            system_spec = database.system_spec if database is not None else None

        if system_spec is not None:
            try:
                incompatibility = get_hardware_incompatibility(
                    model=model,
                    system=system,
                    backend=backend,
                    system_spec=system_spec,
                )
            except Exception:
                logger.exception("Hardware compatibility preflight failed for %s on %s/%s", model, system, backend)
                raise
            if incompatibility is not None:
                reason = _format_exception_for_csv(incompatibility.reason)
                statuses = dict.fromkeys(modes_to_test, STATUS_HW_INCOMPATIBLE)
                error_messages = dict.fromkeys(modes_to_test, reason)
                if include_commands:
                    return statuses, error_messages, commands, provenance
                return statuses, error_messages

        if image_workload is not None and _encoder_perf_data_available(system, backend, version) is False:
            # The encoder is implemented, but this database has no encoder_attention
            # table, so the image-bearing run can never be answered here. Classify
            # deterministically instead of letting the sweep fail with a raw traceback,
            # which the compare gate would treat as a PASS -> FAIL regression and
            # Phase 2 would retry as if it were transient.
            reason = _encoder_data_unavailable_error(model, system, backend, version, image_workload)
            statuses = dict.fromkeys(modes_to_test, STATUS_FRAMEWORK_INCOMPATIBLE)
            error_messages = dict.fromkeys(modes_to_test, reason)
            commands = {
                mode: _encoder_preflight_row_command(
                    model=model,
                    system=system,
                    backend=backend,
                    version=version,
                    mode=mode,
                    expect_status=STATUS_FRAMEWORK_INCOMPATIBLE,
                    expect_error_prefix=ENCODER_DATA_UNAVAILABLE_PREFIX,
                )
                for mode in modes_to_test
            }
            if include_commands:
                return statuses, error_messages, commands, provenance
            return statuses, error_messages

        # By default the matrix runs SILICON first (including declared shared-layer
        # collected rows) and re-runs only structured data gaps (plus explicitly known
        # framework/data gaps) in HYBRID. A successful rescue is recorded as
        # HYBRID_PASS, never PASS, so SDK consumers cannot mistake estimability for
        # measured-silicon support.
        # Set AIC_SM_ALLOW_HYBRID to a falsey value (0/false/no/off) for a pure-silicon matrix.
        allow_hybrid = os.environ.get("AIC_SM_ALLOW_HYBRID", "1").strip().lower() not in ("0", "false", "no", "off")

        def _attempt(mode: str, db_mode: str | None) -> tuple[str, str | None, str, bool]:
            """Return status, error, source tier, and whether HYBRID may rescue it."""
            try:
                # capture_provenance spans task.run() (the contextvar propagates down the
                # call stack), so we learn the worst empirical transfer tier that fired.
                with capture_provenance() as prov_tags:
                    pareto_df = SupportMatrix._run_mode(
                        mode=mode,
                        model=model,
                        system=system,
                        backend=backend,
                        version=version,
                        constraints=constraints,
                        image_workload=image_workload,
                        database_mode=db_mode,
                    )
                # pareto_frontier_df is non-empty iff pareto_df is, so we only check pareto_df.
                if pareto_df is None or pareto_df.empty:
                    raise RuntimeError("Configuration returned no results, failed to catch traceback")
                if image_workload is not None:
                    _assert_encoder_evidence(
                        pareto_df,
                        mode=mode,
                        workload=image_workload,
                        engine_step_backend="rust",
                    )
                tier = worst_provenance(prov_tags)
                if db_mode == "SILICON" and tier != "silicon":
                    raise RuntimeError(
                        "SILICON support run emitted empirical provenance "
                        f"{tier!r}; PASS is reserved for collected silicon data."
                    )
                return STATUS_PASS, None, tier, False
            except Exception as e:
                raw_error = traceback.format_exc()
                logger.warning(
                    "Configuration failed: %s, %s, %s, %s, mode=%s - Error: %s",
                    model,
                    system,
                    backend,
                    version,
                    mode,
                    str(e),
                )
                if _is_known_hw_incompatible_gap(system=system, error_message=raw_error):
                    return STATUS_HW_INCOMPATIBLE, raw_error, "", False
                framework_gap = _is_known_framework_incompatible_gap(
                    model=model,
                    system=system,
                    system_spec=system_spec,
                    backend=backend,
                    version=version,
                    error_message=raw_error,
                )
                if framework_gap:
                    # Some known framework gaps (for example Kimi INT4_WO on TRT-LLM)
                    # are not SILICON-capable but are still estimable in HYBRID.
                    return STATUS_FRAMEWORK_INCOMPATIBLE, raw_error, "", True
                return STATUS_FAIL, raw_error, "", perf_database.has_perf_data_not_available_cause(e)
            finally:
                perf_database.clear_database_runtime_caches(system, backend, version)

        for mode in modes_to_test:
            status, raw_error, tier, rescuable = _attempt(mode, "SILICON")
            # Programming errors and hardware incompatibilities must fail loudly instead
            # of being hidden by a successful second implementation path.
            if allow_hybrid and rescuable:
                h_status, _h_error, h_tier, _ = _attempt(mode, "HYBRID")
                if h_status == STATUS_PASS:
                    status, raw_error = STATUS_HYBRID_PASS, None
                    tier = h_tier if h_tier and h_tier != "silicon" else "empirical"
                    commands[mode] = _support_matrix_row_command(
                        model=model,
                        system=system,
                        backend=backend,
                        version=version,
                        database_mode="HYBRID",
                        transfer_policy=transfer_policy,
                        constraints=constraints,
                        image_workload=image_workload,
                    )

            statuses[mode] = status
            error_messages[mode] = _format_exception_for_csv(raw_error)
            provenance[mode] = tier if status in {STATUS_PASS, STATUS_HYBRID_PASS} else ""

        if include_commands:
            return statuses, error_messages, commands, provenance
        return statuses, error_messages

    def _run_parallel_combinations(
        self,
        combinations: list[tuple[str, str, str, str]],
        *,
        max_workers: int,
        pbar: tqdm,
    ) -> tuple[list[tuple[str, ...]], set[tuple[str, str, str, str]]]:
        group_results: list[tuple[str, ...]] = []
        retry_combos: set[tuple[str, str, str, str]] = set()
        processed_futures = set()

        executor = ProcessPoolExecutor(
            max_workers=min(max_workers, len(combinations)),
            mp_context=_fork_ctx,
        )
        pool_terminated = False
        try:
            futures = {executor.submit(_process_combination_worker, combo): combo for combo in combinations}
            for future in as_completed(futures):
                combo = futures[future]
                model, system, backend, version = combo
                try:
                    group_results.extend(future.result())
                    processed_futures.add(future)
                    pbar.update(1)
                except ModelMetadataError:
                    for remaining in futures:
                        if remaining is not future:
                            remaining.cancel()
                    logger.exception(
                        "Fatal model metadata failure for %s/%s/%s/%s; aborting matrix generation",
                        model,
                        system,
                        backend,
                        version,
                    )
                    pool_terminated = True
                    try:
                        _terminate_process_pool(executor)
                    except Exception:
                        logger.exception("Failed to cleanly terminate the support-matrix process pool")
                    raise
                except BrokenExecutor:
                    logger.warning(
                        "Process pool broken while running %s/%s/%s/%s. "
                        "A worker was likely killed (OOM). "
                        "Queuing this and remaining group combos for sequential retry.",
                        model,
                        system,
                        backend,
                        version,
                    )
                    unprocessed_futures = [remaining for remaining in futures if remaining not in processed_futures]
                    for remaining in unprocessed_futures:
                        remaining.cancel()
                        retry_combos.add(futures[remaining])
                    pbar.update(len(unprocessed_futures))
                    break
                except Exception:
                    logger.exception(
                        "Unexpected error retrieving result for %s/%s/%s/%s",
                        model,
                        system,
                        backend,
                        version,
                    )
                    retry_combos.add(combo)
                    processed_futures.add(future)
                    pbar.update(1)
        finally:
            if not pool_terminated:
                executor.shutdown(wait=True)

        return group_results, retry_combos

    def test_support_matrix(
        self,
        max_workers: int | None = None,
        *,
        combinations: list[tuple[str, str, str, str]] | None = None,
        modes_to_test: tuple[str, ...] | list[str] | None = None,
    ) -> list[tuple[str, ...]]:
        """
        Test whether each combination is supported by AIC.
        Tests both agg and disagg modes for each combination and captures error messages.

        Runs in two phases:
        1. Parallel execution with one ProcessPoolExecutor per (system, backend, version).
        2. Sequential single-process retry of every combination that failed in phase 1
           (including combos that never ran due to a broken process pool).

        Args:
            max_workers: Maximum number of worker processes for parallel execution.
                         Defaults to None, which uses os.cpu_count() or 1.

        Returns:
            List of tuples (huggingface_id, architecture, system, backend, version, mode, status, err_msg, command).
            Returns separate entries for each requested mode.
        """
        # Print configuration
        print("\n" + "=" * 80)
        print("AIConfigurator Support Matrix Test")
        print("=" * 80)
        print("Testing requested support-matrix modes for selected combinations")
        print("Tiered constraints by model size:")
        print(
            f"  <10B:      GPUs={_SMALL.total_gpus}, ISL={_SMALL.isl}, OSL={_SMALL.osl}, "
            f"PREFIX={_SMALL.prefix}, TTFT={_SMALL.ttft}ms, TPOT={_SMALL.tpot}ms"
        )
        print(
            f"  10B-100B:  GPUs={_MEDIUM.total_gpus}, ISL={_MEDIUM.isl}, OSL={_MEDIUM.osl}, "
            f"PREFIX={_MEDIUM.prefix}, TTFT={_MEDIUM.ttft}ms, TPOT={_MEDIUM.tpot}ms"
        )
        print(
            f"  >100B:     GPUs={_LARGE.total_gpus}, ISL={_LARGE.isl}, OSL={_LARGE.osl}, "
            f"PREFIX={_LARGE.prefix}, TTFT={_LARGE.ttft}ms, TPOT={_LARGE.tpot}ms"
        )
        if max_workers is None:
            max_workers = os.cpu_count() or 1
        print(f"Max workers: {max_workers}")
        print("=" * 80 + "\n")

        if modes_to_test is None:
            modes_to_test = ("agg", "disagg")
        else:
            modes_to_test = tuple(modes_to_test)
        combinations = (
            self.generate_combinations() if combinations is None else sorted(combinations, key=_combination_sort_key)
        )
        # Validate deterministic model metadata in the parent before workers
        # start. A missing/malformed checkpoint config invalidates every row for
        # that model and must abort generation instead of becoming a retryable
        # per-row failure.
        for model in sorted({combo[0] for combo in combinations}):
            self.get_architecture(model)
            try:
                _get_test_constraints(model)
            except Exception as exc:
                raise ModelMetadataError(f"Failed to load model sizing metadata for {model!r}: {exc}") from exc
            _get_encoder_coverage(model)
        print(f"Total combinations to test: {len(combinations)}")
        print(f"Modes: {', '.join(modes_to_test)}")
        results: list[tuple[str, ...]] = []
        retry_combos: set[tuple[str, str, str, str]] = set()

        global _worker_matrix, _worker_modes_to_test
        _worker_matrix = self
        _worker_modes_to_test = tuple(modes_to_test)

        # -- Phase 1: parallel execution, one short-lived pool per database group --
        with tqdm(total=len(combinations), desc="Phase 1: parallel testing", unit="config") as pbar:
            for (system, backend, version), group_iter in groupby(combinations, key=_combination_group_key):
                group_combinations = list(group_iter)
                tqdm.write(
                    f"Phase 1 group: {system}/{backend}/{version} ({len(group_combinations)} model combination(s))"
                )
                try:
                    group_results, group_retry_combos = self._run_parallel_combinations(
                        group_combinations,
                        max_workers=max_workers,
                        pbar=pbar,
                    )
                    results.extend(group_results)
                    retry_combos.update(group_retry_combos)
                finally:
                    perf_database.unload_database(system, backend, version)

        # Also collect combos whose Phase 1 results had any failure
        for model, _arch, system, backend, version, _mode, status, err, _command, _source, *_image in results:
            # Encoder-unsupported is a deterministic checkpoint/AIC contract,
            # not a transient worker failure, so a sequential retry cannot help.
            if status == STATUS_FAIL and not str(err or "").startswith(ENCODER_UNSUPPORTED_PREFIX):
                retry_combos.add((model, system, backend, version))

        # -- Phase 2: sequential single-process retry of all failures --
        if retry_combos:
            results = [r for r in results if (r[0], r[2], r[3], r[4]) not in retry_combos]

            print(f"\n{'=' * 80}")
            print(f"Phase 2: retrying {len(retry_combos)} failed combination(s) sequentially")
            print(f"{'=' * 80}\n")

            sorted_retry_combos = sorted(retry_combos, key=_combination_sort_key)
            with tqdm(total=len(sorted_retry_combos), desc="Phase 2: sequential retry", unit="config") as pbar:
                for (system, backend, version), group_iter in groupby(sorted_retry_combos, key=_combination_group_key):
                    try:
                        for combo in group_iter:
                            model, system, backend, version = combo
                            try:
                                status_dict, error_dict, command_dict, provenance_dict = self.run_single_test(
                                    model=model,
                                    system=system,
                                    backend=backend,
                                    version=version,
                                    modes_to_test=modes_to_test,
                                    include_commands=True,
                                )
                                architecture = self.get_architecture(model)
                                image_values = _image_workload_csv_values(model)
                                for mode in status_dict:
                                    results.append(
                                        (
                                            model,
                                            architecture,
                                            system,
                                            backend,
                                            version,
                                            mode,
                                            status_dict[mode],
                                            error_dict[mode],
                                            command_dict[mode],
                                            provenance_dict.get(mode, ""),
                                            *image_values,
                                        )
                                    )
                            except ModelMetadataError:
                                raise
                            except Exception:
                                logger.exception(
                                    "Sequential retry also failed for %s/%s/%s/%s",
                                    model,
                                    system,
                                    backend,
                                    version,
                                )
                                architecture = self.get_architecture(model)
                                image_workload = _get_encoder_coverage(model).workload
                                image_values = _image_workload_csv_values(model)
                                for mode in modes_to_test:
                                    command = _support_matrix_row_command(
                                        model=model,
                                        system=system,
                                        backend=backend,
                                        version=version,
                                        image_workload=image_workload,
                                    )
                                    results.append(
                                        (
                                            model,
                                            architecture,
                                            system,
                                            backend,
                                            version,
                                            mode,
                                            STATUS_FAIL,
                                            traceback.format_exc().replace("\n", "\\n"),
                                            command,
                                            "",
                                            *image_values,
                                        )
                                    )
                            finally:
                                pbar.update(1)
                    finally:
                        perf_database.unload_database(system, backend, version)

        # Sort results by (huggingface_id, architecture, system, backend, version, mode)
        results.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4], x[5]))

        # Print results summary
        self._print_results_summary(results)

        return results

    def _print_results_summary(self, results: list[tuple[str, ...]]) -> None:
        """Print summary of test results."""
        total_tests = len(results)
        silicon_passed = sum(1 for r in results if r[6] == STATUS_PASS)
        hybrid_passed = sum(1 for r in results if r[6] == STATUS_HYBRID_PASS)
        failed = sum(1 for r in results if r[6] == STATUS_FAIL)
        hw_incompatible = sum(1 for r in results if r[6] == STATUS_HW_INCOMPATIBLE)
        framework_incompatible = sum(1 for r in results if r[6] == STATUS_FRAMEWORK_INCOMPATIBLE)

        print("\n" + "=" * 80)
        print("Test Results Summary")
        print("=" * 80)
        print(f"Total configurations tested: {total_tests}")
        print(f"✓ Silicon supported: {silicon_passed} ({100 * silicon_passed / total_tests:.1f}%)")
        print(f"≈ Hybrid estimable: {hybrid_passed} ({100 * hybrid_passed / total_tests:.1f}%)")
        print(f"✗ Failed: {failed} ({100 * failed / total_tests:.1f}%)")
        print(f"⚪ Hardware incompatible: {hw_incompatible} ({100 * hw_incompatible / total_tests:.1f}%)")
        print(
            f"⚪ Framework incompatible: {framework_incompatible} ({100 * framework_incompatible / total_tests:.1f}%)"
        )
        print("=" * 80)

        # Group results by status
        silicon_passed_configs = []
        hybrid_passed_configs = []
        failed_configs = []
        hw_incompatible_configs = []
        framework_incompatible_configs = []

        source_by_config: dict[tuple, str] = {}
        for (
            huggingface_id,
            architecture,
            system,
            backend,
            version,
            mode,
            status,
            _err,
            _command,
            source,
            *_image,
        ) in results:
            config = (huggingface_id, architecture, system, backend, version, mode)
            if status == STATUS_PASS:
                silicon_passed_configs.append(config)
                source_by_config[config] = source or "silicon"
            elif status == STATUS_HYBRID_PASS:
                hybrid_passed_configs.append(config)
                source_by_config[config] = source or "empirical"
            elif status == STATUS_FAIL:
                failed_configs.append(config)
            elif status == STATUS_HW_INCOMPATIBLE:
                hw_incompatible_configs.append(config)
            elif status == STATUS_FRAMEWORK_INCOMPATIBLE:
                framework_incompatible_configs.append(config)

        if silicon_passed_configs:
            print(f"\n✓ Silicon-Supported Configurations ({len(silicon_passed_configs)}):")
            for huggingface_id, architecture, system, backend, version, mode in sorted(silicon_passed_configs):
                print(f"  • {huggingface_id} ({architecture}) on {system} with {backend} v{version} ({mode})")

        if hybrid_passed_configs:
            print(f"\n≈ Hybrid-Estimable Configurations ({len(hybrid_passed_configs)}):")
            for huggingface_id, architecture, system, backend, version, mode in sorted(hybrid_passed_configs):
                src = source_by_config.get((huggingface_id, architecture, system, backend, version, mode), "empirical")
                print(
                    f"  • {huggingface_id} ({architecture}) on {system} with {backend} "
                    f"v{version} ({mode}) [hybrid:{src}]"
                )

        # Print failed configurations
        if failed_configs:
            print(f"\n✗ Failed Configurations ({len(failed_configs)}):")
            for huggingface_id, architecture, system, backend, version, mode in sorted(failed_configs):
                print(f"  • {huggingface_id} ({architecture}) on {system} with {backend} v{version} ({mode})")

        if hw_incompatible_configs:
            print(f"\n⚪ Hardware-Incompatible Configurations ({len(hw_incompatible_configs)}):")
            for huggingface_id, architecture, system, backend, version, mode in sorted(hw_incompatible_configs):
                print(f"  • {huggingface_id} ({architecture}) on {system} with {backend} v{version} ({mode})")

        if framework_incompatible_configs:
            print(f"\n⚪ Framework-Incompatible Configurations ({len(framework_incompatible_configs)}):")
            for huggingface_id, architecture, system, backend, version, mode in sorted(framework_incompatible_configs):
                print(f"  • {huggingface_id} ({architecture}) on {system} with {backend} v{version} ({mode})")

    def save_results_to_csv(self, results: list[tuple[str, ...]], output_file: str) -> None:
        """
        Save test results to split CSV files, one per system.

        Passing a path ending in ``.csv`` preserves the legacy single-file output
        for ad hoc comparisons.

        Args:
            results: List of tuples
                (huggingface_id, architecture, system, backend, version, mode,
                status, err_msg, command, source, image_height, image_width, num_images)
            output_file: Path to the output directory, or a legacy output CSV file
        """
        output_path = Path(output_file)

        def _row_values(row: tuple[str, ...]) -> tuple[str, ...]:
            source = ""
            image_height = image_width = num_images = ""
            legacy_source_row = len(row) in {8, 9}
            if len(row) == 13:
                (
                    huggingface_id,
                    architecture,
                    system,
                    backend,
                    version,
                    mode,
                    status,
                    err_msg,
                    command,
                    source,
                    image_height,
                    image_width,
                    num_images,
                ) = row
            elif len(row) == 10:
                huggingface_id, architecture, system, backend, version, mode, status, err_msg, command, source = row
            elif len(row) == 9:
                huggingface_id, architecture, system, backend, version, mode, status, err_msg, command = row
            elif len(row) == 8:
                huggingface_id, architecture, system, backend, version, mode, status, err_msg = row
                command = _support_matrix_row_command(
                    model=huggingface_id,
                    system=system,
                    backend=backend,
                    version=version,
                    constraints=_DEFAULT_TIER,
                    image_workload=None,
                )
            else:
                raise ValueError(f"Invalid support-matrix result row length: {len(row)}")

            if len(row) != 13:
                try:
                    encoder_coverage = _get_encoder_coverage(huggingface_id)
                except Exception:
                    # Preserve generic legacy-row upgrades whose model config is
                    # not locally available. Known multimodal roster entries are
                    # resolvable and must never be upgraded without evidence.
                    encoder_coverage = None
                if encoder_coverage is not None and encoder_coverage.checkpoint_declares_encoder:
                    raise ValueError(
                        "Legacy multimodal rows cannot be upgraded without explicit "
                        "ImageHeight, ImageWidth, and NumImages evidence; provide a 13-column row."
                    )

            if legacy_source_row:
                if status == STATUS_PASS:
                    # Legacy 8/9-column matrices predate Source. PASS meant a
                    # successful SILICON run, so preserve that meaning when
                    # upgrading the row to the current 10-column schema.
                    source = "silicon"
                elif status == STATUS_HYBRID_PASS:
                    raise ValueError(
                        "Legacy HYBRID_PASS rows cannot be upgraded without an explicit empirical Source; "
                        "provide a 10- or 13-column row."
                    )
                else:
                    source = ""
            elif status == STATUS_PASS and source != "silicon":
                raise ValueError("PASS support-matrix rows must use Source='silicon'")
            elif status == STATUS_HYBRID_PASS and source not in VALID_PROVENANCE_SOURCES - {"silicon"}:
                raise ValueError("HYBRID_PASS support-matrix rows require an empirical transfer Source")
            elif status not in {STATUS_PASS, STATUS_HYBRID_PASS} and source:
                raise ValueError(f"Non-pass support-matrix status {status} must not include Source={source!r}")

            return (
                huggingface_id,
                architecture,
                system,
                backend,
                version,
                mode,
                status,
                err_msg or "",
                command,
                source or "",
                image_height,
                image_width,
                num_images,
            )

        if output_path.suffix == ".csv":
            with open(output_path, "w", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(SUPPORT_MATRIX_HEADER)
                for row in results:
                    values = _row_values(row)
                    status = values[6]
                    if status not in VALID_STATUSES:
                        raise ValueError(f"Invalid support-matrix status: {status}")
                    writer.writerow(values)
            print(f"\nResults saved to: {output_file}")
            return

        output_path.mkdir(parents=True, exist_ok=True)
        for stale_csv in output_path.glob("*.csv"):
            stale_csv.unlink()

        sorted_results = sorted(
            (_row_values(row) for row in results),
            key=lambda x: (common.get_support_matrix_system_sort_key(x[2]), x[0], x[1], x[3], x[4], x[5]),
        )
        # _row_values rows are now 13-wide (… command, source, image workload).
        grouped_results = {
            system: list(system_results) for system, system_results in groupby(sorted_results, key=lambda x: x[2])
        }

        manifest = {"files": []}
        for system, system_results in grouped_results.items():
            csv_path = output_path / f"{system}.csv"
            manifest["files"].append(csv_path.name)
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(SUPPORT_MATRIX_HEADER)
                for (
                    huggingface_id,
                    architecture,
                    system,
                    backend,
                    version,
                    mode,
                    status,
                    err_msg,
                    command,
                    source,
                    image_height,
                    image_width,
                    num_images,
                ) in system_results:
                    if status not in VALID_STATUSES:
                        raise ValueError(f"Invalid support-matrix status: {status}")
                    writer.writerow(
                        [
                            huggingface_id,
                            architecture,
                            system,
                            backend,
                            version,
                            mode,
                            status,
                            err_msg,
                            command,
                            source,
                            image_height,
                            image_width,
                            num_images,
                        ]
                    )

        with open(output_path / "index.json", "w") as f:
            json.dump(manifest, f, indent=2)
            f.write("\n")

        print(f"\nResults saved to: {output_file}")
        print(f"Split support matrix files: {len(manifest['files'])}")
