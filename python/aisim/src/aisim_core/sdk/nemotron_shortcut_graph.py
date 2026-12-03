# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
"""Nemotron shortcut source-order composition, with no timing inference or table lookup.

Source: the pinned vLLM model source (MODEL_SHA below). This module describes
its call boundaries rather than copying GPU implementation code. The sampling
tail follows the v1 GPU model runner at the same revision: normalize all
executed rows before selecting sampling rows for projection; prompt logprobs
require additional work. Placement follows the pinned linear, MoE config and
parallel-state sources only; no acquired runtime layout is claimed. Resident
weights are owned by the model entry, not by this graph.
"""

import hashlib
import json
from pathlib import Path

from aisim_core import _native

CONFIG_SHA = "255806b0a99b3fe94fb6e94bcad52ca0dc449c8303c777003752ae2b7ffb44a9"
MODEL_SHA = "7970d5d688547e7e6b0a89a387551b4835563e48067075866c23221c2652a170"
RUNTIME = "vllm-a482f449-flashinfer-ea806ba2"
SOURCE_GEOMETRY_PINS = {
    "linear": "7a9b90937865fa35d955ffc2017f23d3997bc4fba954e2667870b1b4854a38e0",
    "moe_config": "4e901bb6fed69f95804e27fcdb16afa8f931646f12866991bc37fd75bc07b2b9",
    "parallel_state": "2bcd7ed5a26d94da57f8c9a0ed5c08818a0bc6515ba4be9e8c596b1c84baedd5",
}
POLICY_KEYS = {"config_sha256", "model_source_path", "model_source_sha256", "runtime_id", "dp_rank", "source_geometry"}


def occurrence_specs(model, phase, policy):
    """Ordinary get_model construction; Rust revalidates the complete wire graph."""
    if set(policy) != POLICY_KEYS:
        raise ValueError("Nemotron shortcut graph requires the complete typed source policy")
    config_bytes = (Path(model.model_path) / "config.json").read_bytes()
    if (
        hashlib.sha256(config_bytes).hexdigest() != CONFIG_SHA
        or policy["config_sha256"] != CONFIG_SHA
        or policy["model_source_sha256"] != MODEL_SHA
        or hashlib.sha256(Path(policy["model_source_path"]).read_bytes()).hexdigest() != MODEL_SHA
        or policy["runtime_id"] != RUNTIME
        or type(policy["dp_rank"]) is not int
        or phase not in ("prefill", "decode")
    ):
        raise ValueError("Unsupported Nemotron shortcut graph source/runtime/config/phase identity")
    source_geometry = policy["source_geometry"]
    keys = {f"{name}_{suffix}" for name in SOURCE_GEOMETRY_PINS for suffix in ("path", "sha256")}
    if not isinstance(source_geometry, dict) or set(source_geometry) != keys:
        raise ValueError("Exact source geometry inventory required")
    for name, pin in SOURCE_GEOMETRY_PINS.items():
        path = Path(source_geometry[f"{name}_path"])
        if (
            not path.is_absolute()
            or source_geometry[f"{name}_sha256"] != pin
            or hashlib.sha256(path.read_bytes()).hexdigest() != pin
        ):
            raise ValueError("Changed source geometry evidence")
    cfg = model.config
    tp, dp = cfg.tp_size, cfg.attention_dp_size
    if tp not in (1, 2, 4, 8, 16) or dp != 16 // tp or (cfg.moe_ep_size, cfg.moe_tp_size, cfg.pp_size) != (16, 1, 1):
        raise ValueError("Nemotron shortcut graph requires fixed16 TPxDP/EP16/expert-TP1/PP1")
    if policy["dp_rank"] not in range(dp):
        raise ValueError("DP rank is outside the configured fixed layout")
    if cfg.nextn or (cfg.cp_size or 1) != 1 or (cfg.dcp_size or 1) != 1:
        raise ValueError("Nemotron shortcut graph does not support MTP or context parallelism")
    raw = json.loads(config_bytes)["text_config"]
    kinds = raw["layer_types"]
    if raw.get("moe_shortcut_post_norm") is not False:
        raise ValueError("Pinned Nemotron shortcut graph excludes optional shortcut post norm")
    rows = []
    d = policy["dp_rank"]

    def add(layer, suffix, family, after, dimensions, owns=None, asynchronous=False):
        name = f"layer{layer}.{suffix}" if layer is not None else suffix
        precision = {
            "gated_delta_product": "runtime_cache_precision_unresolved",
            "one_kv_head_sparse_attention": "runtime_cache_precision_unresolved",
            "shortcut_staged_dispatch": "fp32_router_bf16_latent",
        }.get(family, "bf16")
        if family == "shortcut_staged_experts" and layer not in (5, 6, 87, 88, 90, 91):
            precision = "mxfp8_expert"
        if family in (
            "gdp_projection_epilogue",
            "attention_projection_epilogue",
            "clamped_relu2_mlp",
            "shortcut_staged_shared_combine",
        ):
            dimensions.update(tp_group_size=tp, tp_collective_nontrivial=int(tp > 1))
        rows.append(
            dict(
                name=name,
                layer=layer,
                phase=phase,
                family=family,
                after_submission=list(after),
                owned_atoms=owns or [name],
                dimensions=dimensions,
                precision=precision,
                returns_deferred_staged_handle=asynchronous,
                config_sha256=CONFIG_SHA,
                model_source_sha256=MODEL_SHA,
                runtime_id=RUNTIME,
                attention_tp=tp,
                attention_dp=dp,
                expert_ep=16,
                expert_tp=1,
                dp_rank=d,
                tp_ranks=list(range(tp * d, tp * d + tp)),
                unresolved=[
                    "source_boundary_has_no_serving_qualified_binding",
                    "source_only_geometry_no_runtime_layout_or_physical_placement",
                    "allocator_and_workspace_unknown",
                    "collective_atoms_are_conditional_not_executed_counts",
                    "runtime_cache_and_indexer_policy_unresolved",
                    "physical_lm_head_padding_unresolved",
                ],
            )
        )
        return name

    last = add(
        None, "embedding_and_stream_expand", "embedding_residual", [], dict(hidden=10240, vocab=262272, streams=3)
    )
    for layer, kind in enumerate(kinds):
        dispatch = None
        if kind.startswith("shortcut_moe_"):
            shortcut = add(
                layer, "shortcut_input_read_norm", "shortcut_read_norm", [last], dict(hidden=10240, streams=3)
            )
            dispatch = add(
                layer,
                "moe_begin_staged",
                "shortcut_staged_dispatch",
                [shortcut],
                dict(hidden=10240, latent=3072, experts=512, topk=10),
                asynchronous=True,
            )
        previous = add(
            layer, "input_read_norm", "wide_residual_read_norm", [dispatch or last], dict(hidden=10240, streams=3)
        )
        if kind in ("linear_attention", "shortcut_moe_gdp"):
            previous = add(layer, "gdp_in_proj", "gdp_input_projection", [previous], dict(n=61760 // tp, k=10240))
            previous = add(
                layer,
                "gdp_projection_glue",
                "gdp_projection_glue",
                [previous],
                dict(heads=80 // tp, value_dim=64, projected_width=61760 // tp),
                owns=[f"layer{layer}.{x}" for x in ("split_views", "output_zero", "beta_clone", "decay_clone")],
            )
            previous = add(
                layer,
                "gdp_core",
                "gated_delta_product",
                [previous],
                dict(
                    heads=80 // tp,
                    key_dim=128,
                    value_dim=64,
                    householder_steps=3,
                    conv_channels=56320 // tp,
                    conv_kernel=4,
                ),
                owns=[
                    f"layer{layer}.{x}"
                    for x in ("convolution", "gate_preparation", "recurrence", "state_selection_writeback")
                ],
            )
            previous = add(
                layer,
                "gdp_norm_out_proj_reduce",
                "gdp_projection_epilogue",
                [previous],
                dict(n=10240, k=5120 // tp),
                owns=[f"layer{layer}.{x}" for x in ("gated_norm", "gdp_out_proj", "gdp_tp_reduce")],
            )
        elif kind in ("attn", "shortcut_moe_attn"):
            previous = add(
                layer, "qkv_proj", "attention_qkv_projection", [previous], dict(n=24576 // tp + 512, k=10240)
            )
            previous = add(layer, "indexer_qk_proj", "indexer_projection_pair", [previous], dict(n_each=128, k=10240))
            previous = add(
                layer,
                "nvsa",
                "one_kv_head_sparse_attention",
                [previous],
                dict(query_heads=96 // tp, kv_heads=1, head_dim=256, index_dim=128),
                owns=[f"layer{layer}.{x}" for x in ("kv_write", "indexer_score", "topk", "sparse_attention")],
            )
            previous = add(
                layer,
                "attention_out_proj_reduce",
                "attention_projection_epilogue",
                [previous],
                dict(n=10240, k=24576 // tp),
                owns=[f"layer{layer}.{x}" for x in ("attention_out_proj", "attention_tp_reduce")],
            )
        elif kind == "mlp":
            previous = add(
                layer, "dense_mlp", "clamped_relu2_mlp", [previous], dict(hidden=10240, intermediate_per_tp=40960 // tp)
            )
        else:
            raise ValueError("Unknown Nemotron shortcut layer kind")
        previous = add(layer, "mixer_residual_write", "wide_residual_write", [previous], dict(hidden=10240, streams=3))
        if dispatch:
            shared = add(
                layer, "shared_input_read_norm", "wide_residual_read_norm", [previous], dict(hidden=10240, streams=3)
            )
            previous = add(
                layer,
                "moe_run_staged_experts",
                "shortcut_staged_experts",
                [shared, dispatch],
                dict(latent=3072, intermediate=10240, local_experts=32, topk=10),
                owns=[f"layer{layer}.{x}" for x in ("dispatch_complete", "local_expert_apply", "combine_launch")],
                asynchronous=True,
            )
            previous = add(
                layer,
                "moe_finish_staged",
                "shortcut_staged_shared_combine",
                [previous],
                dict(hidden=10240, latent=3072, shared_intermediate_per_tp=10240 // tp),
                owns=[
                    f"layer{layer}.{x}"
                    for x in (
                        "shared_expert",
                        "combine_complete",
                        "routed_latent_reduce",
                        "latent_norm_projection",
                        "shared_output_reduce",
                        "branch_sum",
                        "moe_residual_write",
                    )
                ],
            )
        last = previous
    last = add(None, "final_read_norm", "wide_residual_read_norm", [last], dict(hidden=10240, streams=3))
    rows[-1]["unresolved"].append("execution_row_padding_unresolved")
    last = add(None, "logits_row_selection", "logits_row_selection", [last], dict(hidden=10240))
    rows[-1]["unresolved"].append("sampling_rows_only_prompt_logprob_work_unmodeled")
    add(
        None,
        "lm_head",
        "final_head",
        [last],
        dict(hidden=10240, vocab=262272, logical_vocab_rows_per_tp=262272 // tp),
    )
    rows[-1]["unresolved"].append("logits_processing_and_collectives_unresolved")
    return rows


def build_occurrences(model, phase, policy):
    return [
        _native.op_from_spec_json(json.dumps({"NemotronShortcutOccurrence": row}, sort_keys=True))
        for row in occurrence_specs(model, phase, policy)
    ]
