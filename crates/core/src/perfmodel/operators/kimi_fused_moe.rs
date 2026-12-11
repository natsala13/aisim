// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kimi's fused MoE front, routed experts and concurrent shared branch. The
//! standalone expert reference includes its own finalize. The calibrated scale
//! transfers that reference to native routing and the two deferred-finalize GEMMs.

use crate::AicError;
use crate::common::enums::MoeQuantMode;
use crate::operators::kimi_fused_allreduce::{bracket, graph_decode, validate_graph_database};
use crate::operators::moe::MoeOp;
use crate::operators::{PerformanceResult, RuntimeContext, Source};
use crate::perf_database::PerfDatabase;
use serde::{Deserialize, Serialize};

pub(crate) const KERNEL: &str = "sglang_mxfp4_flashinfer_trtllm_moe_kimi_k31_situ_cuda_graph";
const VERSION: &str = "0.0.0.dev1+ge79de62d2.d20261104";
const MOE_LAYERS: u32 = 92;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum MoeReference {
    /// Standalone expert latency summed over the calibrated MoE layers.
    StandaloneLaneMs(f64),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MoeCell {
    // The reference tag (0) precedes the positive batch from pre-release cells.
    pub reference: MoeReference,
    pub batch: u32,
    pub past: u32,
    pub exposed_front_ms: f64,
    pub routed_scale: f64,
    pub shared_exposed_ms: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct KimiK31FusedMoeOp {
    pub name: String,
    pub scale_factor: f64,
    pub expert: MoeOp,
    #[serde(deserialize_with = "cells")]
    pub cells: Vec<MoeCell>,
}

fn cells<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Vec<MoeCell>, D::Error> {
    let rows = Vec::<MoeCell>::deserialize(d)?;
    validate_cells(&rows).map_err(serde::de::Error::custom)?;
    Ok(rows)
}

fn validate_cells(rows: &[MoeCell]) -> Result<(), AicError> {
    if rows.is_empty()
        || rows.iter().any(|c| {
            let MoeReference::StandaloneLaneMs(ms) = c.reference;
            !ms.is_finite()
                || ms <= 0.0
                || c.batch == 0
                || c.past == 0
                || !c.exposed_front_ms.is_finite()
                || c.exposed_front_ms < 0.0
                || !c.routed_scale.is_finite()
                || c.routed_scale <= 0.0
                || !c.shared_exposed_ms.is_finite()
                || c.shared_exposed_ms < 0.0
        })
        || rows.windows(2).any(|v| {
            (v[0].batch, v[0].past) >= (v[1].batch, v[1].past)
                || (v[0].batch == v[1].batch && v[0].reference != v[1].reference)
        })
    {
        return Err(AicError::InvalidPerfData(
            "invalid or unordered Kimi MoE graph cells or inconsistent batch references".into(),
        ));
    }
    Ok(())
}

impl KimiK31FusedMoeOp {
    pub(crate) fn validate_database(&self, db: &PerfDatabase) -> Result<(), AicError> {
        validate_graph_database(self.scale_factor, db)?;
        let e = &self.expert;
        if e.quant_mode != MoeQuantMode::W4a8Mxfp4Mxfp8Trtllm
            || e.moe_kernel_source.as_deref() != Some(KERNEL)
            || e.workload_distribution != "power_law_1.01"
            || (
                e.hidden_size,
                e.inter_size,
                e.topk,
                e.num_experts,
                e.moe_tp_size,
                e.moe_ep_size,
            ) != (3584, 3072, 16, 896, 8, 1)
            || e.scale_factor != f64::from(MOE_LAYERS)
            || e.attention_dp_size.max(1) != 1
            || e.is_context
            || !e.is_gated
        {
            return Err(AicError::InvalidEngineConfig(
                "Kimi MoE calibration requires its 92-layer native SiTU CUDA Graph expert reference".into(),
            ));
        }
        validate_cells(&self.cells)
    }

    fn reference_latency(&self, db: &PerfDatabase, cell: &MoeCell) -> Result<f64, AicError> {
        let e = &self.expert;
        let batch = cell.batch;
        let per_layer = db.moe.exact_versioned_latency(
            VERSION,
            KERNEL,
            e.quant_mode.name(),
            &e.workload_distribution,
            e.topk,
            e.num_experts,
            e.hidden_size,
            e.inter_size,
            e.moe_tp_size,
            e.moe_ep_size,
            batch,
        )?;
        let observed = per_layer * e.scale_factor;
        let MoeReference::StandaloneLaneMs(expected) = cell.reference;
        if !observed.is_finite() || (observed - expected).abs() > 8.0 * f64::EPSILON * expected {
            return Err(AicError::InvalidPerfData(format!(
                "Kimi MoE batch {batch} standalone reference expected {expected} ms, loaded {observed} ms over {} layers",
                e.scale_factor
            )));
        }
        Ok(observed)
    }

    pub(crate) fn validate_readiness(&self, db: &PerfDatabase) -> Result<(), AicError> {
        self.validate_database(db)?;
        // The card pins one native expert reference per batch, shared by all its histories.
        for rows in self.cells.chunk_by(|a, b| a.batch == b.batch) {
            self.reference_latency(db, &rows[0])?;
        }
        Ok(())
    }

    pub fn query(
        &self,
        db: &PerfDatabase,
        ctx: &RuntimeContext,
    ) -> Result<PerformanceResult, AicError> {
        self.validate_database(db)?;
        let (lo, hi, w) = graph_decode(ctx)
            .then(|| bracket(&self.cells, |c| (c.batch, c.past), ctx.batch_size, ctx.s))
            .flatten()
            .ok_or_else(|| {
                AicError::InterpolationCoverage(format!(
                    "{} has no calibrated batch {} at length {}",
                    self.name, ctx.batch_size, ctx.s
                ))
            })?;
        let reference = self.reference_latency(db, lo)?;
        let price =
            |c: &MoeCell| c.exposed_front_ms + c.routed_scale * reference + c.shared_exposed_ms;
        let ms = self.scale_factor * ((1.0 - w) * price(lo) + w * price(hi));
        if !ms.is_finite() {
            return Err(AicError::InvalidPerfData(
                "nonfinite Kimi fused MoE estimate".into(),
            ));
        }
        Ok(PerformanceResult::new(ms, Source::Estimated))
    }
}

#[test]
fn packaged_moe_card_matches_the_native_reference() {
    let path = crate::test_systems::path(
        "profiles/kimi_k31/gb300/sglang/0.5.21/kimi_k31_fused_moe_graph.json",
    );
    let card: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(card["moe_kernel_source"], KERNEL);
    assert_eq!(card["moe_table_version"], VERSION);
    assert_eq!(card["moe_layers"], MOE_LAYERS);
}
