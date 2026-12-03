// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit phase ownership and homogeneous phase shapes. This is a
//! composition contract, not a new timing estimator. It never infers staging
//! or overlap.
use crate::AicError;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseRole {
    SharedTokens,
    Prefill,
    Decode,
}

fn invalid(message: &str) -> AicError {
    AicError::InvalidEngineConfig(format!("explicit phase scope: {message}"))
}

/// Exact homogeneous local shapes. Decode is one new token per request;
/// cached prefill tokens never enter shared compute. Ragged inputs need a
/// separate future shape contract rather than integer-mean approximation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhaseWorkload {
    pub prefill_batch: u32,
    pub prefill_query: u32,
    pub prefill_prefix: u32,
    pub decode_batch: u32,
    pub decode_context: u32,
}
impl PhaseWorkload {
    pub(crate) fn validate(&self) -> Result<(), AicError> {
        if (self.prefill_batch == 0 && (self.prefill_query != 0 || self.prefill_prefix != 0))
            || (self.prefill_batch != 0 && self.prefill_query == 0)
            || ((self.decode_batch == 0) != (self.decode_context == 0))
        {
            return Err(invalid(
                "inactive phase must have zero shape; active query/context must be positive",
            ));
        }
        self.new_tokens()?;
        Ok(())
    }
    pub(crate) fn new_tokens(&self) -> Result<u32, AicError> {
        self.prefill_batch
            .checked_mul(self.prefill_query)
            .and_then(|n| n.checked_add(self.decode_batch))
            .ok_or_else(|| invalid("new token count overflows u32"))
    }
}
