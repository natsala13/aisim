// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0
//! Source-bound Nemotron shortcut occurrence graph. A submission edge is not a
//! CUDA completion edge. No missing occurrence is priced, and no runtime
//! overlap is inferred.
use crate::operators::{
    Op,
    phase_scoped::{PhaseRole, PhaseWorkload},
};
use crate::{AicError, ForwardPassPerfModelConfig};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

pub const CONFIG_SHA: &str = "255806b0a99b3fe94fb6e94bcad52ca0dc449c8303c777003752ae2b7ffb44a9";
pub const MODEL_SHA: &str = "7970d5d688547e7e6b0a89a387551b4835563e48067075866c23221c2652a170";
pub const RUNTIME: &str = "vllm-a482f449-flashinfer-ea806ba2";
pub const SCHEMA: &str = "nemotron-shortcut-ordered-graph/v1";
fn invalid(s: impl std::fmt::Display) -> AicError {
    AicError::InvalidEngineConfig(format!("Nemotron shortcut graph: {s}"))
}
pub fn unsupported(s: impl std::fmt::Display) -> AicError {
    AicError::UnsupportedModel(format!("Nemotron shortcut graph: {s}"))
}
fn digest(b: &[u8]) -> String {
    format!("{:x}", Sha256::digest(b))
}
fn check_file(path: &Path, sha: &str) -> Result<(), AicError> {
    if !path.is_absolute() || digest(&std::fs::read(path).map_err(invalid)?) != sha {
        return Err(invalid("source path or byte identity differs"));
    }
    Ok(())
}

/// Explicit source-only geometry; no acquired runtime layout or physical placement.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NemotronShortcutSourceGeometry {
    pub linear_path: PathBuf,
    pub linear_sha256: String,
    pub moe_config_path: PathBuf,
    pub moe_config_sha256: String,
    pub parallel_state_path: PathBuf,
    pub parallel_state_sha256: String,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NemotronShortcutGraphPolicy {
    pub source_geometry: NemotronShortcutSourceGeometry,
    pub config_sha256: String,
    pub model_source_path: PathBuf,
    pub model_source_sha256: String,
    pub runtime_id: String,
    pub dp_rank: u32,
}
fn validate_policy(p: &NemotronShortcutGraphPolicy, tp: u32, dp: u32) -> Result<(), AicError> {
    if p.config_sha256 != CONFIG_SHA
        || p.model_source_sha256 != MODEL_SHA
        || p.runtime_id != RUNTIME
        || p.dp_rank >= dp
    {
        return Err(invalid(
            "unsupported source/config/runtime/placement policy",
        ));
    }
    if !matches!(tp, 1 | 2 | 4 | 8 | 16) || dp != 16 / tp {
        return Err(invalid("source geometry requires fixed16 TPxDP"));
    }
    let g = &p.source_geometry;
    for (path, actual, pin) in [
        (
            &g.linear_path,
            &g.linear_sha256,
            "7a9b90937865fa35d955ffc2017f23d3997bc4fba954e2667870b1b4854a38e0",
        ),
        (
            &g.moe_config_path,
            &g.moe_config_sha256,
            "4e901bb6fed69f95804e27fcdb16afa8f931646f12866991bc37fd75bc07b2b9",
        ),
        (
            &g.parallel_state_path,
            &g.parallel_state_sha256,
            "2bcd7ed5a26d94da57f8c9a0ed5c08818a0bc6515ba4be9e8c596b1c84baedd5",
        ),
    ] {
        if actual != pin {
            return Err(invalid("source geometry pin differs"));
        }
        check_file(path, pin)?;
    }
    Ok(())
}
/// Canonical source-order inventory per TP, normalized to prefill / DP0.
/// Updating these requires source/ownership review; they are not measured data.
fn plan_sha(tp: u32) -> Result<&'static str, AicError> {
    match tp {
        1 => Ok("10d0f7e80e7346a0046c17a4caca7ff9b22520b4ddfa727e4e1dd15749157719"),
        2 => Ok("7a5d75a6826b20b5affa804d0fa31484388f04e8992fa65e2c69b6cba09380ab"),
        4 => Ok("df62e1bbcff4d215d8fdd76f490e155a5c611ec2a049697f352e30a4bc1d53e4"),
        8 => Ok("9c392b0f7367034788173dada7e8e19de0f412a3d2e27fe6f8135f4d33e35f5d"),
        16 => Ok("002246806b10266a8690aec47dccea7207545c8f1a6759718cf4112632cfecc9"),
        _ => Err(invalid("TP must divide fixed16")),
    }
}
pub(crate) fn validate_config(c: &ForwardPassPerfModelConfig) -> Result<(), AicError> {
    let Some(p) = &c.estimator_config.op_level.nemotron_shortcut_graph else {
        return Ok(());
    };
    validate_policy(p, c.tp, c.attention_dp)?;
    check_file(&PathBuf::from(&c.model).join("config.json"), CONFIG_SHA)?;
    check_file(&p.model_source_path, MODEL_SHA)?;
    if c.estimation_mode != crate::EstimationMode::OpLevel
        || c.fallback_policy != crate::ForwardPassFallbackPolicy::Deny
        || c.database_mode != crate::DatabaseMode::Silicon
        || c.enable_shared_layer != Some(false)
        || c.estimator_config.correction.enabled
        || c.estimator_config.state_snapshot.is_some()
        || c.estimator_config.op_level.execution_profile.is_some()
        || c.estimator_config.temporary_mixed_composition.is_some()
        || c.nextn != 0
        || c.speculation.is_some()
        || c.fpm_profile.is_some()
        || c.encoder_parallel.is_some()
        || c.decoder_replay
        || c.pp != 1
        || c.cp_size.unwrap_or(1) != 1
        || c.dcp.unwrap_or(1) != 1
        || (c.moe_ep_size, c.moe_tp_size) != (Some(16), Some(1))
        || c.system != "gb300"
        || c.backend != crate::BackendKind::Vllm
        || c.systems_paths.len() != 1
        || !c.systems_paths[0].is_absolute()
        || c.backend_version
            .as_deref()
            .is_none_or(|s| s.is_empty() || s == "latest" || s == "next")
        || c.transfer_policy.as_ref().is_none_or(|v| !v.is_empty())
        || c.enable_eplb
        || c.wideep_num_slots.is_some()
        || c.gemm_quant_mode.is_some()
        || c.moe_quant_mode.is_some()
        || c.fmha_quant_mode.is_some()
        || c.fpm_fmha_quant_mode.is_some()
        || c.kvcache_quant_mode.is_some()
        || c.comm_quant_mode.is_some()
        || c.kv_block_size.is_some()
        || c.attention_backend.is_some()
        || c.moe_kernel_source.is_some()
        || c.moe_backend.is_some()
        || c.strict_provenance
        || c.worker_type != crate::ForwardPassWorkerType::Aggregated
    {
        return Err(invalid(
            "requires reviewed fixed16 TPxDP/EP16 op_level SILICON, explicit runtime/data root, disabled fallback/correction/transfer/speculation and no precision/backend overrides",
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NemotronShortcutOccurrence {
    pub name: String,
    pub layer: Option<u32>,
    pub phase: PhaseRole,
    pub family: String,
    pub after_submission: Vec<String>,
    pub owned_atoms: Vec<String>,
    pub dimensions: BTreeMap<String, u64>,
    pub precision: String,
    pub returns_deferred_staged_handle: bool,
    pub config_sha256: String,
    pub model_source_sha256: String,
    pub runtime_id: String,
    pub attention_tp: u32,
    pub attention_dp: u32,
    pub expert_ep: u32,
    pub expert_tp: u32,
    pub dp_rank: u32,
    pub tp_ranks: Vec<u32>,
    pub unresolved: Vec<String>,
}
impl NemotronShortcutOccurrence {
    pub fn refusal(&self) -> AicError {
        unsupported(format!(
            "{}: missing serving-qualified binding; child scopes must not be summed",
            self.name
        ))
    }
}
pub fn has_graph(context: &[Op], generation: &[Op]) -> bool {
    fn contains(o: &Op) -> bool {
        match o {
            Op::NemotronShortcutOccurrence(_) => true,
            Op::TokenScale(o) => contains(&o.op),
            Op::Overlap(o) => o.group_a.iter().chain(&o.group_b).any(contains),
            Op::Fallback(o) => contains(&o.primary) || o.fallback.iter().any(contains),
            Op::FpmForward(o) => o.sol_ops.iter().any(contains),
            Op::Dsv41Stage(o) => o.children.iter().any(contains),
            Op::Glm53Attention(o) => o.measured.iter().any(contains),
            Op::Glm53Ffn(o) => o.children.iter().chain(&o.measured).any(contains),
            Op::Glm53Primitive(o) => o.children.iter().chain(&o.measured).any(contains),
            _ => false,
        }
    }
    context.iter().chain(generation).any(contains)
}
pub(crate) fn validate_graph(
    context: &[Op],
    generation: &[Op],
    nextn: u32,
) -> Result<(), AicError> {
    if !has_graph(context, generation) {
        return Ok(());
    }
    if nextn != 0 {
        return Err(invalid("MTP unsupported"));
    }
    let mut graph_dp = None;
    let mut graph_tp = None;
    for (ops, phase) in [
        (context, PhaseRole::Prefill),
        (generation, PhaseRole::Decode),
    ] {
        let mut names = BTreeSet::new();
        let mut atoms = BTreeSet::new();
        let mut normalized = vec![];
        for op in ops {
            let Op::NemotronShortcutOccurrence(o) = op else {
                return Err(invalid(
                    "graph requires complete top-level occurrence lists",
                ));
            };
            let tp = o.attention_tp;
            plan_sha(tp)?;
            let dp = 16 / tp;
            if o.phase != phase
                || o.dp_rank >= dp
                || o.attention_dp != dp
                || graph_tp.is_some_and(|g| g != tp)
                || o.tp_ranks != (tp * o.dp_rank..tp * o.dp_rank + tp).collect::<Vec<_>>()
                || graph_dp.is_some_and(|d| d != o.dp_rank)
                || o.after_submission.iter().any(|n| !names.contains(n))
                || !names.insert(o.name.clone())
                || o.owned_atoms.is_empty()
                || o.owned_atoms.iter().any(|a| !atoms.insert(a.clone()))
            {
                return Err(invalid(
                    "phase, placement, dependency order or unique atom ownership differs",
                ));
            }
            graph_dp = Some(o.dp_rank);
            graph_tp = Some(tp);
            let mut o = o.clone();
            o.phase = PhaseRole::Prefill;
            o.dp_rank = 0;
            o.tp_ranks = (0..tp).collect();
            normalized.push(o);
        }
        // Value's ordered object map makes the wire fingerprint independent of
        // Rust field declaration order, matching Python's sorted JSON contract.
        let value = serde_json::to_value(normalized).map_err(invalid)?;
        let tp = graph_tp.ok_or_else(|| invalid("empty phase inventory"))?;
        if digest(&serde_json::to_vec(&value).map_err(invalid)?) != plan_sha(tp)? {
            return Err(invalid("source-order occurrence inventory differs"));
        }
    }
    Ok(())
}
/// Raw EngineSpec entry points retain the same identity gates as best_available.
pub(crate) fn validate_wire(
    spec: &crate::perfmodel::engine::spec::EngineSpec,
) -> Result<(), AicError> {
    let e = &spec.engine;
    let graph = has_graph(&spec.context_ops, &spec.generation_ops);
    let policy = e.extra.get("nemotron_shortcut_graph");
    if !graph && policy.is_none() {
        return Ok(());
    }
    if !graph {
        return Err(invalid("policy has no occurrence graph"));
    }
    let p: NemotronShortcutGraphPolicy =
        serde_json::from_str(policy.ok_or_else(|| invalid("missing source policy in raw engine"))?)
            .map_err(invalid)?;
    let x = &e.parallel;
    validate_policy(&p, x.tp_size, x.attention_dp_size.unwrap_or(1))?;
    check_file(
        &PathBuf::from(&e.model_name).join("config.json"),
        CONFIG_SHA,
    )?;
    check_file(&p.model_source_path, MODEL_SHA)?;
    if (x.pp_size, x.moe_ep_size, x.moe_tp_size) != (1, Some(16), Some(1))
        || x.cp_size.unwrap_or(1) != 1
        || x.dcp_size.unwrap_or(1) != 1
        || e.system_name != "gb300"
        || e.backend != crate::BackendKind::Vllm
        || e.forward_model.as_deref() != Some("op_level")
        || e.database_mode != crate::DatabaseMode::Silicon
        || e.enable_shared_layer != Some(false)
        || e.transfer_policy.as_ref().is_none_or(|t| !t.is_empty())
        || e.decoder_replay
        || e.fpm_parquet_path.is_some()
        || e.quantization.moe_dtype.is_some()
        || e.quantization.activation_dtype.is_some()
        || e.quantization.fpm_fmha_dtype.is_some()
        || e.quantization.weight_dtype != Some(crate::DataType::Bfloat16)
        || e.quantization.kv_cache_dtype != Some(crate::DataType::Fp8)
        || e.moe_kernel_source.is_some()
        || e.kv_block_size.is_some()
        || spec.vision.is_some()
        || spec
            .context_ops
            .iter()
            .chain(&spec.generation_ops)
            .any(|o| {
                matches!(o, Op::NemotronShortcutOccurrence(n) if n.dp_rank != p.dp_rank
                || n.attention_tp != x.tp_size
                || n.attention_dp != x.attention_dp_size.unwrap_or(1))
            })
    {
        return Err(invalid(
            "raw engine model/layout/runtime or override differs",
        ));
    }
    Ok(())
}
#[derive(Clone, Debug, Serialize)]
pub struct NemotronShortcutGraphReport {
    pub schema: &'static str,
    pub full_prediction_supported: bool,
    pub serving_qualified_occurrences: u32,
    pub overlap_qualified: bool,
    pub native_weight_inventory_qualified: bool,
    pub source_order_sha256: &'static str,
    pub context: Vec<NemotronShortcutOccurrence>,
    pub generation: Vec<NemotronShortcutOccurrence>,
}
pub fn report(context: &[Op], generation: &[Op]) -> Result<NemotronShortcutGraphReport, AicError> {
    if !has_graph(context, generation) {
        return Err(unsupported("no graph configured"));
    }
    validate_graph(context, generation, 0)?;
    let rows = |ops: &[Op]| {
        ops.iter()
            .map(|o| match o {
                Op::NemotronShortcutOccurrence(n) => n.clone(),
                _ => unreachable!(),
            })
            .collect()
    };
    let Op::NemotronShortcutOccurrence(first) = &context[0] else {
        unreachable!()
    };
    Ok(NemotronShortcutGraphReport {
        schema: SCHEMA,
        full_prediction_supported: false,
        serving_qualified_occurrences: 0,
        overlap_qualified: false,
        native_weight_inventory_qualified: false,
        source_order_sha256: plan_sha(first.attention_tp)?,
        context: rows(context),
        generation: rows(generation),
    })
}
pub fn workload_report(
    context: &[Op],
    generation: &[Op],
    shape: &PhaseWorkload,
) -> Result<serde_json::Value, AicError> {
    shape.validate()?;
    let r = report(context, generation)?;
    Ok(
        serde_json::json!({"schema":"nemotron-shortcut-workload-gaps/v1", "workload":shape,
        "new_tokens":shape.new_tokens()?, "sampling_tail":sampling_tail(shape)?,
        "full_prediction_supported":false,"latency_ms":null,
        "active_context":if shape.prefill_batch>0 {r.context}else{vec![]},
        "active_generation":if shape.decode_batch>0 {r.generation}else{vec![]},
        "mixed_composition_qualified":false,"overlap_qualified":false,
        "state_scope":if shape.prefill_batch>0 && shape.prefill_prefix>0 {"resumed_prefill"}else if shape.prefill_batch>0 {"cold_prefill"}else{"decode"},
        "reason":"No serving-qualified bindings; external atom fixtures are not occurrence timings"}),
    )
}

// The pinned vLLM model source normalizes the forward rows before the v1 GPU
// model runner selects one row per request for sampling logits. This is an
// unpadded, no-draft sampling contract, not executed GEMM geometry.
fn sampling_tail(shape: &PhaseWorkload) -> Result<serde_json::Value, AicError> {
    shape.validate()?;
    let forward_rows = shape.new_tokens()?;
    let logits_rows = shape.prefill_batch + shape.decode_batch; // <= validated forward_rows
    Ok(serde_json::json!({
        "scope":"no_draft_sampling_only",
        "final_read_norm":{"logical_rows":forward_rows,"executed_rows":null},
        "logits_row_selection":{"input_logical_rows":forward_rows,"output_rows":logits_rows},
        "lm_head":{"input_rows":logits_rows,"physical_vocab_rows_per_tp":null},
        "execution_padding_qualified":false,
        "prompt_logprob_work_qualified":false,
        "logits_processing_and_collectives_qualified":false
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sampling_tail_counts_forward_and_request_rows_separately() {
        // Independently enumerate scheduled query rows and their last-row indices.
        for (prefill_batch, prefill_query, decode_batch, lengths) in [
            (1, 4096, 0, vec![4096]),
            (2, 192, 2, vec![192, 192, 1, 1]),
            (0, 0, 4, vec![1, 1, 1, 1]),
            (0, 0, 0, vec![]),
        ] {
            let shape = PhaseWorkload {
                prefill_batch,
                prefill_query,
                prefill_prefix: if prefill_batch > 0 { 1024 } else { 0 },
                decode_batch,
                decode_context: if decode_batch > 0 { 2048 } else { 0 },
            };
            let mut offset = 0u32;
            let selected: Vec<_> = lengths
                .iter()
                .map(|length| {
                    offset += length;
                    offset - 1
                })
                .collect();
            let tail = sampling_tail(&shape).unwrap();
            assert_eq!(tail["final_read_norm"]["logical_rows"], offset);
            assert_eq!(tail["logits_row_selection"]["output_rows"], selected.len());
            assert_eq!(tail["lm_head"]["input_rows"], selected.len());
            assert!(tail["final_read_norm"]["executed_rows"].is_null());
        }
        assert!(
            sampling_tail(&PhaseWorkload {
                prefill_batch: u32::MAX,
                prefill_query: 1,
                prefill_prefix: 0,
                decode_batch: 1,
                decode_context: 1
            })
            .is_err()
        );
    }
}
