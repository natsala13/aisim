<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Memory

Reference of [`aisim-gaps-no-gpu`](../../SKILL.md). What AISim predicts here: whether a
configuration fits, and its KV capacity. A memory error usually shows up as an admission or
queueing gap in E2E, not as a step error.

## Patterns

| What you see | Likely cause | Next check |
|---|---|---|
| AISim says the configuration fits, but silicon runs out of memory or admits fewer requests | KV cache, temporary workspace, fragmentation or graph reservation | the [memory ledger](#memory-ledger); for an out-of-memory run, its allocation failures first |
| Replay admission differs although the runtime logged a usable KV capacity | the effective capacity was lost or misread (GAP-005) | replay with the logged capacity |
| The measured concurrency (request throughput × mean request latency) is lower than configured | admission or memory, not kernel speed | the consistency arithmetic below |
| Predicted KV capacity includes bytes the runtime holds for graphs | graph memory reservation (GAP-004) | the runtime's graph allocation |
| KV capacity too low with a large workspace | workspace dimensions (GAP-008) | the dimensions in the allocation formula |
| Capacity off on a backend with a static memory pool | the static-pool contract (GAP-017) | pre- and post-load free memory against the static fraction |
| Weight bytes too high | resident weights from an approximate timing graph (GAP-018) | an independent ledger of tensor shapes and rank-local sharding |

## Memory ledger

1. **Reproduce the prediction** on CPU with the same configuration and AISim version, with
   `aisim predict ... --detail memory --format json`
   ([prediction details](../../../../../docs/reference/cli.md#prediction-details)). If it does not
   reproduce, the gap is a configuration difference, not fidelity.
2. **Consistency arithmetic.** By Little's law, the effective concurrency is the completed-request
   throughput times the mean request latency (arrival to last token), both over one steady-state
   window without warm-up or drain. A concurrency below the configured one points at admission or
   memory. A per-user decode speed does not stand in for the latency: it leaves out the time in
   prefill, queues and the frontend, so a fully admitted workload would look limited.
3. **Engine memory lines.** Read the truth run's server log: weight memory, KV tokens or blocks,
   maximum concurrency, graph memory. Compare them with AISim's `memory_breakdown` per rank and
   component by component, in the same units (bytes, or tokens or blocks at the runtime's block
   size), never in totals only: errors cancel
   ([memory accounting](../../../../../docs/perf-model/memory.md#kv-cache-capacity-reservation)).
   Keep allocated, reserved and usable bytes apart for both symptoms (out of memory, fewer
   requests admitted): admission depends on the usable KV capacity, not on the bytes allocated or
   reserved for it. Compare the KV dtype too (`kv_cache_precision`).
4. **Allocation failures.** For an out-of-memory run, read the failing allocation from the server
   log (rank, requested bytes, free and reserved bytes) and reconcile that rank's peak memory with
   AISim's modelled capacity. A large reserved but unallocated amount points at fragmentation, not
   at KV capacity.
5. **Keep a ledger row per check:** prediction, measurement, difference and attribution. Record a
   retracted claim with its reason.

## Analysis checks

- Keep graph timing apart from graph memory reservation (GAP-004). `cuda_graph_reserved_bytes`
  comes from a source you trust; AISim does not estimate it.
- **Capacity against scheduler.** Replay once with the runtime's logged KV capacity, set as
  [rung 3](../ladder.md#rung-3-serving-breakdown) step 7 says. Agreement clears the scheduler but
  does not validate the estimator: the fix belongs in the estimator, never in a logged override.
- Static memory pools, workspace dimensions and resident weights each have their own cause
  (GAP-017, GAP-008, GAP-018). Coupled accounting items are fixed together, in one
  [experiment](../../../aisim-gaps-with-gpu/references/experiments.md). When only one of them can
  be fixed, check before keeping it that the partial fix flips no configuration's feasibility while
  the other components still over-count: list each configuration's predicted fit before and after
  the fix, next to what the runtime did where it ran (served, or ran out of memory).

## Clears when

AISim's memory breakdown matches the engine's own memory lines component by component, and replay
with the estimated capacity admits like replay with the logged capacity.

## Settling measurements (aisim-gaps-with-gpu)

- A serving run that logs the engine's memory lines (dummy weights are allowed under the
  measurement parity checklist), when the truth run's log lacks them.
