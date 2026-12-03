// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-License-Identifier: Apache-2.0

//! Recover only the transfer sizes proved by the indexed vLLM 0.33.0 DS worker records.
//! Modified from the vLLM NIXL worker at
//! <https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py>.
//! See `_transfer_outcome` and `_nixl_region_table` in the Python runtime-observations importer.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

const MAMBA: &str = "vllm.v1.kv_cache_interface.MambaSpec";
const RING: &str = "vllm.v1.kv_cache_interface.CircularBufferSpec";
const MLA: &str = "vllm.v1.kv_cache_interface.MLAAttentionSpec";
// SHA-256 of the collector's NIXL_TRANSFER_SOURCE_HASHES, as sorted compact JSON.
const SOURCE_DIGEST: &str = "163b1582ab2e20200794774cd48560982952a9768fdd05119150117cfc252281";

/// A missing observation leaves a declaration open. An audited split can disprove every declaration.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Evidence {
    Measured(Vec<u64>),
    Contradictory,
}

impl Evidence {
    pub(super) fn matches(&self, groups: &[Value]) -> bool {
        matches!(self, Self::Measured(widths) if groups.len() == widths.len()
            && groups.iter().zip(widths).all(|(group, &width)| group["transfer_bytes_per_block"].as_u64() == Some(width)))
    }
}

pub(super) fn observed(rank: &Value) -> Option<Evidence> {
    let cache = &rank["cache"];
    let groups = cache["groups"].as_array()?;
    if rank["kind"] != "worker"
        || rank["runtime"]["version"] != "0.33.0"
        || !groups.iter().any(|g| g.get("layer_specs").is_some())
        || cache["prefix_caching"]["enable_prefix_caching"].as_bool() != Some(true)
    {
        return None;
    }
    worker(cache, groups)
}

fn state_size(shape: &Value, dtype: &Value) -> Option<u64> {
    let item = super::mamba_element_bytes(dtype)?;
    shape
        .as_array()?
        .iter()
        .try_fold(item, |n, dim| n.checked_mul(dim.as_u64()?))
}

#[derive(Default)]
struct Region {
    bytes: u64,
    mamba: bool,
    ring: bool,
}

fn worker(cache: &Value, groups: &[Value]) -> Option<Evidence> {
    let split = &cache["nixl_transfer"];
    if split["conv_state_layout"] != "DS" {
        return None;
    }
    let mut sources = split.get("source_files")?.clone();
    sources.sort_all_objects();
    if format!("{:x}", Sha256::digest(sources.to_string())) != SOURCE_DIGEST {
        return None;
    }
    let [storage] = cache["storages"].as_array()?.as_slice() else {
        return None;
    };
    let allocations = cache["tensor_allocations"].as_array()?;
    let stride = allocations.first()?["block_stride"].as_u64()?;
    if cache["num_blocks"].as_u64()?.checked_mul(stride)? != storage["size_bytes"].as_u64()? {
        return None;
    }
    let mut classes = Vec::with_capacity(groups.len());
    let mut layers = BTreeMap::new();
    let mut state = None;
    for group in groups {
        let names = group["layer_names"].as_array()?;
        let specs = &group["layer_specs"];
        let class = specs[names.first()?.as_str()?]["spec_type"].as_str()?;
        if !matches!(class, MAMBA | RING | MLA) || !group["sliding_window"].is_null() {
            return None;
        }
        classes.push(class);
        if class == MAMBA {
            let tensors = (&group["state"]["shapes"], &group["state"]["dtypes"]);
            if names.len() < 2 || state.replace(tensors).is_some_and(|old| old != tensors) {
                return None;
            }
        }
        for name in names {
            let name = name.as_str()?;
            let spec = &specs[name];
            if spec["spec_type"] != class
                || layers
                    .insert(name, (class, spec["page_size_bytes"].as_u64()?))
                    .is_some()
            {
                return None;
            }
        }
    }
    if !classes.contains(&MLA) || !classes.contains(&RING) {
        return None;
    }
    let (shapes, dtypes) = state?;
    let [conv, ssm] = shapes.as_array()?.as_slice() else {
        return None;
    };
    let [conv_dtype, ssm_dtype] = dtypes.as_array()?.as_slice() else {
        return None;
    };
    let sizes = [state_size(conv, conv_dtype)?, state_size(ssm, ssm_dtype)?];
    let conv_shape = split.get("conv_shape");
    let state_bytes = split.get("state_bytes");
    if split.get("error").is_some()
        || conv_shape.is_some_and(|v| v != conv)
        || state_bytes.is_some_and(|v| v != &serde_json::json!(sizes))
    {
        return Some(Evidence::Contradictory);
    }
    if conv_shape.is_none() || state_bytes.is_none() {
        return None;
    }
    let mut regions = BTreeMap::new();
    for allocation in allocations {
        if allocation["block_stride"].as_u64()? != stride {
            return None;
        }
        let start = allocation["offset"].as_u64()?;
        let step = allocation["layer_stride"].as_u64()?;
        for (position, layer) in allocation["layers"].as_array()?.iter().enumerate() {
            let Some(&(class, page)) = layers.get(layer.as_str()?) else {
                continue;
            };
            let address = start.checked_add(step.checked_mul(position as u64)?)?;
            // vLLM deduplicates addresses; an MLA alias supplies the final region length.
            let region = regions.entry(address).or_insert(Region {
                bytes: page,
                ..Region::default()
            });
            if class == MLA {
                region.bytes = page;
            }
            region.mamba |= class == MAMBA;
            region.ring |= class == RING;
        }
    }
    let mamba = (regions.values().filter(|r| r.mamba).count() as u64)
        .checked_mul(sizes[0].checked_add(sizes[1])?)?;
    let ring = regions
        .values()
        .filter(|r| r.ring)
        .try_fold(0u64, |s, r| s.checked_add(r.bytes))?;
    let mla = regions
        .values()
        .try_fold(0u64, |s, r| s.checked_add(r.bytes))?;
    Some(Evidence::Measured(
        classes
            .into_iter()
            .map(|class| match class {
                MAMBA => mamba,
                RING => ring,
                _ => mla,
            })
            .collect(),
    ))
}
