<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Reuse audit before spending GPU time

Reference of [`aisim-onboard-op-data-collect`](../SKILL.md). Decide, per needed table and case
scope, whether existing measurements can serve the target `(system, framework, version)` or must
be measured. Verify every statement below at the checkout under test; the paths are anchors, not
guarantees.

## Donor channels: how AISim resolves a table today

`crates/core/src/perfmodel/perf_database/source_resolution.rs` resolves each table through these
channels, in priority order:

1. **Primary**: the requested backend and version directory.
2. **Declared donors** from the requested version directory's `reuse.yaml`, in file order. The
   only channel that may borrow a newer version.
3. **Earlier same-backend versions**, strictly older than requested, nearest first.
4. **Cross-backend fill**, gated by kernel identity in
   `python/aisim/src/aisim_core/systems/perf_data_reuse_manifest.yaml`, newest first per framework.

Channels 1 to 3 apply no `kernel_source` filter: a query that an earlier version answers is not
proof that the kernel matches. Communication is the conservative exception: framework-versioned
communication tables use channels 1 and 3 only, and NCCL, oneCCL and unknown communication
backends use the primary channel only. Match provider, collective, dtype, byte count, world size,
transport, topology, algorithm and timing harness; torch-distributed all-reduce rows do not
qualify nccl-tests rows.

The shared layer (channels 2 to 4) is on in the default `SILICON` and `HYBRID` database modes;
`get_database(..., shared_layer=False)` shows the primary channel alone. Switching modes is not
needed to admit reuse. Check which reuse-manifest fields the resolver actually reads: annotations
it ignores, such as a list of systems, record inventory and restrict nothing.

## Declared reuse

- A declaration is a `reuse.yaml` sidecar in the requested version directory of the staged
  op-latency tree, with `table`, `from_version`, `reason` and `approved_by` per entry
  ([data format](../../../../docs/perf-model/collector/data-format.md#reuse-and-source-priority)).
  The publish build resolves it into `catalog/op-latency-reuse.parquet`
  (`aisim-op-declared-reuse/v1`).
- A declaration grants a **whole table**; there is no per-shape filter. A spot-check that
  qualifies only some strata cannot grant whole-table reuse: collect the primary coverage those
  strata need, or withhold the declaration. Do not claim row-level enforcement.
- Reuse never relabels the donor's runtime as a new measurement. Keep the donor's provenance
  and the proof of qualification with the candidate.
- Some tables or labels are deliberately absent because their absence changes which backend
  path a query routes to. A declaration, merge or new table must not add them back without
  checking that routing.

## Decide per row

Compare each donor directly with the target, following dispatch through native kernels and
dependencies. Matching wrappers, labels, manifest tiers or nominal versions do not prove matching
builds, timing boundaries or coverage; an adjacent-release diff cannot qualify an older donor.
Keep correlated geometry, quantization and scales, phase, strides, padding, layout, state dtype,
graph mode, fusion and topology together.

A row measured for another model at the same system, framework, version and persisted key is
measured data for every model that queries that key; only rows served from another version,
another backend or a declared donor count as reuse. A donor qualifies only for the keys and the
interpolation range it covers. An `extrapolated` query (below) needs collection or an accepted
gap, whether the target's own table or a donor prices it.

| Evidence | Decision |
| --- | --- |
| Same selected implementation, build and timing contract; same-system key coverage proven | Reuse without new measurement; keep the proof and the original provenance |
| Stable work, changed or unresolved build or runtime | Bounded spot-checks against exact donor keys; qualify only the represented strata |
| Changed work or layout, missing keys, or unsuitable donor measurements | Fresh collection of the affected cases after the numerical check and the smoke |
| Proven native limitation | Evidenced unsupported gap with its exact scope |
| Missing artifact, access or contract | Pending; name what is missing and the next check |

Record each decision in one coverage table: hardware, framework and version, op family and table,
op key, phase, dtype and state dtype, source, donor, action, status (`planned`, `done`,
`unsupported`, `deferred`), and the job and evidence links.

- **Op key:** the dimensions the query looks up, such as a GEMM's n and k, or head count and head
  size; empty for a row that covers a whole table. Keys of one table that differ in source or
  action get separate rows.
- **Source:** the class of the rows that price the query, from the table below.
- **Donor:** the channel and the version or backend that serve the row, when it is not the
  target's own table.
- **Action:** `none`, `collect`, `declare reuse` or `accept gap`. Only `measured` and `missing`
  rows may have `none`; every other source needs one of the other three. Reuse through an earlier
  version or a cross-backend fill, and pricing between measured keys or beyond the measured
  range, never pass unrecorded. A `missing` row stays uncovered until it is collected or accepted
  as a gap.

| Source | When |
| --- | --- |
| `measured` | The target's own table holds the query's exact key. Interpolation along the table's batch, token or context axis inside its measured range keeps this class |
| `declared donor`, `earlier version`, `cross-backend` | As `measured`, but the table comes from that [donor channel](#donor-channels-how-aisim-resolves-a-table-today) |
| `interpolated` | The serving table does not hold the query's key; AISim prices it between neighbouring keys |
| `extrapolated` | The query lies outside the measured range of the rows that price it, in the target's own table or a donor |
| `missing` | No table serves the query |
| `unclassified` | The source is not known yet |

No tool in this checkout reports this class per query: op source tags and `db.data_provenance`
do not ([step 4](../SKILL.md#4-audit-reuse-then-plan) says what each shows). Classify each key
from the two table views of step 4. A view key also holds the batch, token or context axis (a
GEMM's m, an attention table's batch and `isl`); the rest is the op key and its dtypes:

- The target's own view holds the op key, and the query's axis value lies inside the range of
  those rows: `measured`.
- Only the default view holds the op key: a donor class, by the same range rule.
  `db.data_provenance` lists the admitted channels in priority order; the first whose table
  holds the op key serves it.
- The query's axis value lies beyond the range of the rows that price it, such as a prompt
  longer than their largest `isl`: `extrapolated`, in either view.
- Neither view holds the op key: `interpolated` when it lies between the serving table's op
  keys, `extrapolated` when it lies beyond them.
- A key you did not check: `unclassified`.

The context and generation attention views fold the rows of every `kernel_source` lane into one
table, and the first row wins: they show that some lane holds a key, not that the lane the query
selects does.

Decide per GPU; one GPU never qualifies another. Expand failing or inconclusive regions first. A
broader recollection than requested is a cost and scope choice that needs authorization.

## Bounded spot-checks

- Pick exact donor-backed keys around dispatch and tile boundaries, small and large token or batch
  sizes, layouts and the selected backend branches. Freeze donor hashes, cases, repeat count,
  tolerances and escalation criteria before running.
- Tolerances are chosen per run and recorded before the probe, with absolute units and a noise
  allowance; the campaign or user sets them. There is no default tolerance in this skill.
- Repeat timing batches after warmup on idle matching hardware. Record clocks, power, driver,
  loaded kernels, graph or eager mode, units and the timed work; use the collector's required graph
  behavior and do not accept a silent eager fallback.
- Compare per-case medians with the donor timings; keep signed and absolute deltas, tail, spread
  and outliers. A noisy probe cannot approve reuse; an isolated failure cannot reject a whole dtype.
  Reject reuse for a changed contract or a repeatable systematic difference even when aggregates
  pass. A fresh run of an unverified old image is diagnostic, not the original donor runtime.
- A timing difference between target and donor does not by itself show a framework-code change:
  image, driver, clocks and noise can cause it. Attribute a cause only from a source or build
  diff.

## Numerical checks

Numerical correctness, collector readiness and donor timing equivalence answer different
questions. For new or changed arithmetic or contracts, check against an independent reference
before accepting timings: quantization, cache and state updates, repeated graph replay, and any
layout or permutation claim against saved evidence. Save failing inputs and outputs before
asserting. Never relax a check to get timings; repair a broken oracle with its own regression
evidence.

## Smoke versus spot-check

The smoke runs a small selected production plan through the same collector, image and output
path as the sweep, to prove the collector is ready: it covers each selected op, dtype, backend,
phase and boundary shape, and its kernels, row expansion, schema, metadata, errors and checkpoint
are reviewed. A spot-check compares timings with a donor. Passing one does not imply the other.
Every intended smoke case succeeds or has a reviewed unsupported scope before the sweep expands.

## Account for the result

Report planned cases, attempted, passed, failed, unsupported and unattempted cases, emitted rows
and unique keys separately, with denominators: one case can emit many rows. Keep reused counts out
of fresh totals; keep smoke-only results and successful rows from partial runs distinct. A full
attempt with known gaps is not full successful coverage. Report donor subsets that were not
probed as unqualified, not as proven non-reusable.
