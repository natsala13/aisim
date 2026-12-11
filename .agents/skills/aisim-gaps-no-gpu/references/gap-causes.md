<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISim gap cause catalog

Reference of [`aisim-gaps-no-gpu`](../SKILL.md). An open-ended list of mechanisms that have caused
AISim-versus-silicon gaps. IDs are stable references, not ranks or frequencies. Several causes can
contribute to one gap, so their effects are never summed as independent. Each entry gives the
mechanism, the layer it lives in, and the signal with the smallest check that tells it apart from
the alternatives. Some checks need a GPU; those run in
[`aisim-gaps-with-gpu`](../../aisim-gaps-with-gpu/SKILL.md).

## How to read an entry

- An entry says that a mechanism has caused a gap before. It does not say that the mechanism is
  present in your gap, or whether AISim at your build already handles it: read the code at your
  build before you link a cause.
- An entry is a claim reported elsewhere until you reproduce it at your pins (see
  [claims](../SKILL.md#claims)).
- Unlisted possibilities are unknowns to investigate, not absent causes. Do not force a new
  finding into an existing entry.

## Status words

Two separate scales describe one cause in one investigation (a case). Keep them apart.

| Scale | Word | Meaning |
|---|---|---|
| Confidence (attribution) | `suspected` | The signal matches; no discriminating check has run. |
| | `supported` | A discriminating check agrees at your pins, but alternatives remain open. |
| | `confirmed` | A discriminating check isolates the mechanism at your pins and excludes the alternatives. |
| Outcome (the case) | `open` | The mechanism is plausible and not fixed. |
| | `mitigated` | A fix was adopted and the mechanism explains the change. |
| | `verified` | The user who owns the thresholds accepted the fixed result on held-out evidence. |
| | `disproven` | A discriminating check came out against the cause, or a review refuted its premise. |
| | `superseded` | Another cause explains the same gap better. |

## Presenting causes

When asked for the top causes, state the ranking basis: measured impact on the requested cells, or
diagnostic priority when the impact is unknown. Link the full list; a short presentation never
truncates the catalog.

## Changing the catalog

- Extend an existing entry when its mechanism matches. Give a distinct mechanism the next free
  `GAP-NNN`. Keep IDs when the wording changes.
- Keep each entry generic: mechanism, layer, signal and discriminating check. Case evidence
  (paths, job IDs, tracker IDs, private repositories, one case's measured values) stays with the
  investigation's own records.
- Record a disproof or a narrowed scope against the existing ID, limited to what was remeasured:
  a new measurement on the current runtime settles the cause for that runtime only. A disproven or
  superseded cause stays here with its disposition.
- Outside a campaign, propose new or narrowed entries in the [gap report](gap-report.md) as one
  catalog change: mechanism, layer, signal and discriminating check only. Open it as a draft AISim
  PR only after the user authorizes it
  ([PR rules](../../aisim-onboard-model-code/SKILL.md#pr-rules-for-aisim-code-changes)). A campaign
  keeps its own cause list while it runs. At close it adds its supported and confirmed causes here
  through one draft AISim PR that only the owner merges
  ([S8](../../aisim-agentic-campaign-onboard/references/stage-8-close.md#steps), step 9).
- Until its PR merges, a proposed entry is a pending proposal: call it that, and never cite it as
  a catalog entry.

## Causes

| ID | Mechanism | Layer | Signal and discriminating check |
|---|---|---|---|
| GAP-001 | Checkpoint or component precision mismatch | replay inputs | Architecture proxy, weights, or KV dtype differs. Compare exact model/quantization artifacts and effective runtime dtype, per op (compute precision, not only the checkpoint dtype). A table value flat across token counts while serving grows with them suggests a precision or kernel-class mismatch. |
| GAP-002 | Wrong effective defaults or serving limits | configuration | False latency elbow or batching regime. Resolve token budget, max sequences, block size, and hardware-dependent values at the original runtime/workflow revision. |
| GAP-003 | Incorrect rank/topology identity | mapping | GPU count or execution profile differs. Reconstruct actual attention and expert rank groups; do not multiply parallelism dimensions that share ranks. |
| GAP-004 | Missing graph memory reservation | memory model | Estimated KV capacity includes graph-reserved bytes. Check runtime graph allocation and backend-specific accounting. |
| GAP-005 | Lost or misinterpreted effective KV capacity | replay/FPM inputs | Replay admission differs despite a usable runtime capacity log. Trace rank-local capacity, units, and provenance through import and runtime consumption. |
| GAP-006 | Missing prefill scheduling cadence | scheduler | High-concurrency TPOT diverges with similar forward timing. Compare wave-local prefill admission and effective interval against the runtime. |
| GAP-007 | CUDA Graph mode or op timing boundary mismatch | collector/perf data | Eager and graph paths include different host launch gaps. Compare actual phase, capture coverage, timing boundaries and all-rank collective waiting at matched kernels/shapes. |
| GAP-008 | Wrong workspace dimensions | memory model | Workspace is inflated and exhausts KV budget. Trace architecture dimensions into allocation formulas, especially residual versus attention width. |
| GAP-009 | Inexact FPM query inputs or synthetic baselines | FPM | Valid steps miss despite nearby measurements. Compare exact scheduler token/KV totals and baseline composition with the lookup query. |
| GAP-010 | FPM collection/domain boundary mismatch | FPM lookup | Steps at the edges of the collected domain miss, mixed steps included. Inspect library identity, collected support, and justified floor/endpoint behavior; preserve strict ordinary-decode boundaries. |
| GAP-011 | Recompute misclassified as generation | trace/replay | Logged decode steps contain recompute work. Reconstruct phase composition and retain exact versus inferred evidence before comparing timing. |
| GAP-012 | Anomalous performance-table measurements | data quality | Isolated prediction spike absent from serving logs. Inspect selected rows, neighboring shapes, repetitions, and collection conditions; remeasure exact shape. |
| GAP-013 | Kernel identity mismatch between table and serving | data selection | Shape/dtype match but implementations differ. Compare selected runtime kernel with collector/table identity before accepting reuse. |
| GAP-014 | Client timing includes serving latency absent from replay | metric boundary | Stable median with long TTFT tails. Separate HTTP/tokenization, admission, forward, and first response using per-request timestamps; verify warmup coverage. |
| GAP-015 | Recorded workflow head differs from executed checkout | recipe provenance | PR jobs run a synthetic merge ref or reused artifacts. Compare job checkout, rendered launch, head SHA, attempt and artifact identity before claiming exact replay. |
| GAP-016 | Shape-dependent JIT work leaks into measurement | warmup contract | Long TTFT requests overlap generated kernel source/cubin timestamps; repeating the first prompt misses workload shapes. Correlate per-request stages and cache writes, then repeat the full workload with persistent caches. |
| GAP-017 | Static memory-pool contract differs from the backend | memory estimator | A peak activation/workspace allowance is subtracted again inside a runtime static pool. Reconcile pre/post-load free memory, static fraction, resident allocations and logged KV capacity before changing coefficients. |
| GAP-018 | Resident weights inherited from an approximate timing graph | memory estimator | Dense layers counted as MoE or embeddings left unsharded inflate weight bytes and reduce KV. Reconcile an independent tensor-shape ledger with actual layer counts and rank-local sharding; keep latency approximations separate. |
| GAP-019 | Untuned operator benchmarks | collector timing | A stable graph-captured cost drops after native autotuning at identical inputs. Compare a fresh process before/after tuning; earlier shapes may prime shared tactic caches. |
| GAP-020 | Analytic extrapolation charges work absent from the executed variant | op timing | Reuse/skip measurements are flat, but predictions grow beyond that variant's collected domain. Check the exact variant's work ledger, selected batch/context coverage, and extrapolation; isolate full/skip variants with unchanged data. |
| GAP-021 | Client completion confused with server cleanup | E2E qualification | A duration-limited replay cancels at the grace boundary with zero client requests outstanding, but retains committed server work. Reconcile deadlines, terminal/lifecycle counts and cancellation timeout before treating `server_unsettled` as failure. |
| GAP-022 | Acceptance correlation differs despite a matching mean | speculative replay semantics | Measured requests share a batch-level forced acceptance draw, while prediction draws independently per request. Inspect actual benchmark overrides, sampling scope, integer increments and tail truncation; compare joint counters before changing rates. |
| GAP-023 | Unigram versus EAGLE bigram cache identity | native reuse contract | A warm prefix at an exact page boundary reuses one extra page. Verify adjacent-token key identity, materialized lookahead, partial pages, rollback, and ordinary-mode controls rather than subtracting a fixed page. |
| GAP-024 | Shared API CPU work buffers ready GPU outputs | serving/client boundary | Client TPOT becomes tiny while TTFT increases. Trigger CPU-only work after scheduler submission; pair same-process CPU stages with server-ready and client-receipt clocks, independent client readers, negative timing controls and conserved output counts. |
| GAP-025 | Scenario validation mutates request and cache identity | replay input | Direct configuration loading omits worker-applied cache markers. Inspect scenario validators and runtime receipts, reconstruct original trajectory markers, and reconcile actual input counts before claiming equivalence. |
| GAP-026 | Client submission confused with server admission order | replay boundary | Request rank changes while batch means remain close. Capture API submission after prepared-body transport, preserve request IDs and client TTFT, and compare both arrival clocks with explicit origins. |
| GAP-027 | KV reset also clears device allocator state | collection boundary | A supposedly KV-cold control incurs large memory creation/mapping stalls. Check the exact reset API and allocator warmup; compare KV-cold/allocator-warm against KV-cold/allocator-cold with unchanged kernels and native cache receipts. |
| GAP-028 | Enabling MTP changes the physical target layer mix | model composition | Dense target FFNs disappear when speculative depth becomes positive. Inspect loaded component classes and native op counts, separating real target layers from the draft approximation. |
| GAP-029 | Verification query width collapses into independent-request batch | op shape identity | Speculative DSA uses grouped queries over shared KV while the price queries one-token requests. Compare native width, physical KV layout and real module data; do not simply divide the whole operation by width. |
| GAP-030 | Framework kernels inside a serving CUDA graph that no module table covers | step composition | A graph-replayed phase is low by a near-constant per step. Count the graph's kernels outside every collected module (metadata/index capture, logits gathers and softcap, copies) in nsys; compare their time plus node gaps with the step residual at batch 1. |
| GAP-031 | Measured batch grid straddles a kernel-regime switch | data selection | Error jumps between two adjacent batches with no workload change. Read the serving kernel's launch rule (e.g. CTAs per row from the SM count) and check whether interpolation bridges two regimes; add grid points on both sides. |
| GAP-032 | Draft decode reuses the target's selection, priced with target rows | MTP composition | Draft-phase attention grows with context in the prediction but is flat in serving. Check whether the draft runs the indexer or reads a captured selection; price at a context where the target row skips scoring. |
| GAP-033 | Model shape outside the collected grid, extrapolated by utilization hold | data coverage | A large single GEMM (LM head) is consistently over-priced. Check whether the exact (n, k) is in the table; utilization held from a smaller shape under-uses bandwidth. Collect the model shape. |
| GAP-034 | Verification tokens route to correlated experts | MoE workload identity | MoE at verify/draft-extend token counts is over-priced against iid synthetic routing. Measure distinct active experts per forward and the maximum load per expert or rank in serving (expert distribution recorder) against the table's distribution; matching the distinct count does not validate load. |
| GAP-035 | Reference attribution incomplete or misassigned | evidence | A per-family or per-op "truth" disagrees on one SKU only, or a serving reference is lower than the collector's whole-call timing. Dump one pass's kernels in order with their assigned family and check block boundaries per SKU; rebuild serving references as the full span of the block, not a hand-picked kernel sum. |
| GAP-036 | Framework fuses GEMMs that the op model prices as separate ops | step composition | A phase is over-priced by a constant per-layer amount that looks TP-dependent because it is a larger share of the sharded GEMM family; nsys shows fewer GEMM launches per layer than the op list has GEMM ops. Count GEMM launches per layer in one pass against the predicted GEMM ops, then read the framework's projection path for weight concatenation and its token threshold. Compiler passes can likewise fuse a collective with its neighboring norm: no standalone norm kernel between a collective and the next GEMM means the norm runs inside the collective's kernel. |

## Causes by component

Where the discriminating check usually starts. A cause can touch several components; the
component files hold the checks.

| Component | Causes |
|---|---|
| [Evidence](components/evidence.md) | GAP-002, GAP-003, GAP-015, GAP-016, GAP-021, GAP-025, GAP-027, GAP-035 |
| [Op timing](components/op.md) | GAP-001, GAP-012, GAP-013, GAP-019, GAP-020, GAP-029, GAP-031, GAP-033, GAP-034 |
| [Step composition](components/step.md) | GAP-007, GAP-011, GAP-028, GAP-029, GAP-030, GAP-032, GAP-036 |
| [Host CPU overhead](components/host.md) | GAP-007, GAP-014, GAP-024 |
| [Serving replay](components/serving.md) | GAP-002, GAP-005, GAP-006, GAP-014, GAP-016, GAP-021, GAP-022, GAP-023, GAP-025, GAP-026 |
| [Memory](components/memory.md) | GAP-004, GAP-005, GAP-008, GAP-017, GAP-018 |
| [FPM prediction](components/fpm.md) | GAP-009, GAP-010, GAP-011 |
