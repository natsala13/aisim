<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Step composition

Reference of [`aisim-gaps-no-gpu`](../../SKILL.md). What AISim predicts here: one forward step
from its operations, per phase: prefill, decode, mixed, and the speculative phases a framework
records (verify, draft, draft extend). Prefill steps feed TTFT; decode and speculative steps feed
TPOT; mixed steps feed both: their prefill chunks TTFT and their decode requests TPOT. When a
framework's speculative mode has no plain decode step, verify is the decode-side step.
[Rung 1](../ladder.md#rung-1-step-on-its-own-batches) runs here; the kernel term (rung 2) needs a
trace.

## Patterns

Read the [residual fit](../triage-statistics.md#per-phase-residual-fit) per phase first.

| What you see | Likely cause | Next check |
|---|---|---|
| One phase misses and the offset `a` dominates | per-step overhead: framework kernels inside a serving graph that no module prices (GAP-030), or host launch gaps and eager against graph timing (GAP-007) | [graph alignment](#graph-alignment) and what the rows already time |
| One phase misses and the proportional term `b` dominates | a missing or mispriced op, dtype or layer mix (GAP-001, GAP-013, GAP-028) | the predicted op list against the loaded model; the selected rows ([op](op.md)) |
| Over-priced by a constant per-layer amount that looks TP-dependent | the framework fuses GEMMs that AISim prices separately (GAP-036) | [fusion](#fusion) |
| Plain decode passes and only the speculative phases miss | draft and verify composition (GAP-028, GAP-029, GAP-032, GAP-034) | [speculative composition](#speculative-composition) |
| Only mixed steps miss | chunked-prefill composition, or recompute logged as generation (GAP-011) | the phase composition of the logged steps; exact against inferred steps |
| The error jumps between adjacent batch sizes | graph padding, or a kernel-regime switch (GAP-031) | the captured graph sizes and the padded batch; the selected rows on both sides ([op](op.md)) |
| `other` or `host_gap` owns the step difference (per-family records) | composition, or host gaps between kernels | [critical path](#critical-path), [graph alignment](#graph-alignment); [host](host.md) |
| Per-op times match serving at the real shapes, but the whole step is slower | overlap, synchronization or launch overhead between ops | [critical path](#critical-path) |
| The records carry no phases | phases were not recorded | ask the producer for per-step phases; no phase triage without them |

## Analysis checks

### Graph alignment

- From the server's arguments and log, record per phase: graph on or off, full or piecewise, the
  captured sizes and any eager fallback. Compare them with the timing mode of the collector behind
  each selected row, separately for decode and prefill. An enabled flag alone does not prove that
  the measured path used graphs (GAP-007).
- From each step's live batch (speculative tokens included) and the captured sizes, find the
  padded batch it ran at. Graph-replayed ops are priced at the padded batch, as the
  [capture hazards](../../../aisim-onboard-validate/references/step-capture.md#capture-hazards) of
  `aisim-onboard-validate` say.
- Before proposing any per-step, per-graph or host term, read what each row already times: eagerly
  timed rows include host launch time, graph-replayed rows include the idle time inside their
  block, and composite rows can include sub-ops priced elsewhere. A new term can count them twice.
- A step's device-timer elapsed time includes host gaps inside the step; it is not the sum of its
  kernels.

### Fusion

- Read the framework's model and projection code at the pinned release: weight concatenation and
  its token threshold, and compiler passes that fuse a collective with its neighboring
  normalization. Whether a pass fires depends on compile mode, parallel layout, GPU generation and
  optional libraries: read its enabling conditions for the deployed configuration.
- Count the predicted GEMM operations per layer against what the framework launches at the real
  token counts (GAP-036).
- When serving fuses ops that AISim prices separately, compare the fused kernel with the sum of the
  predicted ops it absorbs. Per-op gaps inside a fused group are not independent: never read or fix
  them one by one.

### Speculative composition

- Which target layers load with speculation on: the component classes and op counts (GAP-028).
- How verification queries attention and MoE: grouped queries over shared KV, or many one-token
  requests (GAP-029); replay's packing is in
  [engine replay timing](../../../../../docs/perf-model/configuration.md#engine-replay-timing).
- Whether the draft runs its own selection or reads the target's (GAP-032).
- Which routing distribution the MoE rows assume at verify and draft-extend token counts (GAP-034).

### Ranks

- Read every attention-DP rank, never one in isolation; which rank is the measured step follows
  the rank rules of [step MAPE](../../../aisim-onboard-validate/references/scoring.md#step-mape).
- In an existing trace, a straggler's wait shows up in the other ranks' collective kernels. Count
  it on the [critical path](#critical-path), never as a sum of overlapping waits. Apply the
  measurement parity checklist of aisim-gaps-with-gpu before trusting any trace.
- Take the expert layout from the server's arguments; a trace confirms it.

### Critical path

- When each op's time matches serving but the whole step is slower, the miss is in how the ops
  compose: overlap, synchronization or launch overhead.
- Compare the measured critical path of the slow steps with the schedule AISim models for them:
  the operations and rank composition that `estimate_forward_pass_detailed(metrics_by_rank)`
  returns, and the repetition, communication and overlap of the model graph
  ([operation composition](../../../../../docs/perf-model/methods/op-level.md#operation-composition)).
  Include host gaps and rank waiting. Never sum overlapping op durations.
- The measured critical path needs a trace. Read an existing one here; taking one is rung 2 of
  aisim-gaps-with-gpu.

## Clears when

The failing point's own steps, priced on CPU, match the measured steps by phase and regime: the
miss is then not in the step model (rung 3).

## Settling measurements (aisim-gaps-with-gpu)

- A step capture at the failing point, when no step records exist.
- One trace of a few of the worst steps, with per-family records: the kernel term (rung 2), kernel
  counts per layer, framework kernels inside graphs, host gaps, the expert layout and the critical
  path of the slow steps.
