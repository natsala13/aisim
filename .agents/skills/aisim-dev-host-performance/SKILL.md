---
name: aisim-dev-host-performance
description: Designs, implements and reviews efficient AISim host execution, meaning the simulator's own execution speed - numerical prediction and data lookup in the forward-pass engine (FPE), and engine-only replay simulation (scheduling, state transitions, event processing). A contributor skill for changing AISim itself. Use when a feature, correctness fix or refactor affects prediction algorithms, preparation, data representation, caches, caller cost, or costs that scale with requests, tokens, workers or resident state; resolve substantial avoidable overhead before completion, even when performance is not the stated task. Not the serving host's CPU overhead that replay prices (aisim-onboard-cpu-overhead-collect); replay semantic parity is aisim-dev-replay-parity. Excludes Dynamo Router, Planner, KVBM and live event-plane behavior.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [aisim, performance, fpe, replay, simulator-speed]
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISim dev: host performance

This skill is about how fast the simulator itself runs, for contributors changing AISim. The
host-CPU time a serving deployment spends per request, which replay prices as CPU overhead, is a
different quantity: collect it with
[`aisim-onboard-cpu-overhead-collect`](../aisim-onboard-cpu-overhead-collect/SKILL.md).

Design new and changed code for efficient execution. Functional correctness and
efficient execution are both completion requirements. Resolve substantial, avoidable
overhead in the same PR before marking the implementation ready for merge.
Assess simulator host cost separately from predicted or simulated serving latency.

Two areas share these rules; apply the specific bullets for the area the change touches:

- **FPE**: numerical prediction and data lookup (perf-model queries, preparation, data
  representation, caches, caller cost).
- **Replay**: AISim-owned engine-only replay (scheduling, state transitions, event
  processing, resident state). Route Dynamo-owned runtime work to its own workflow.

## Design

- Identify the expected workload, operation or query frequency, input sizes, and data or
  state lifetime. Include affected callers, models, database modes and backend
  configurations, bursts and long runs. State how work scales: small costs multiply across
  operations, layers, phases, requests, tokens, events, workers and resident state.
- Choose algorithms, data structures, and ownership for those conditions. Compare total
  cost: preparation, first use, repeated use, retained memory, synchronization and cleanup.
  An index or precomputation must earn its setup and storage cost through expected use;
  a simple scan can be appropriate for small inputs.
- Examine data representation and movement as well as arithmetic. Identify allocations,
  copied state, conversions, memory access patterns, and repeated discovery of information
  the caller already has. Check whether optional functionality adds cost to configurations
  that do not use it.
- Prefer existing prepared data, incremental state, and borrowed immutable data where their
  lifetime fits. Justify added caching, concurrency, or ownership complexity with a concrete
  need and expected benefit. For a cache, account for reuse, hit and miss costs, key
  completeness, invalidation, contention, and retained memory; a high hit count alone is
  not a benefit, and a lower local cost is insufficient if setup or maintenance consumes it.
- FPE: an operation with a small local cost can multiply across layers and phases of every query.
- Replay: distinguish the state an operation needs from all stored state. An event with a
  small local cost can be expensive at simulation frequency.

## Implement

- Keep work proportional to the requested prediction, lookup, transition or event. Avoid
  redundant computation or scans, repeated preparation of stable inputs, unnecessary data
  movement, and bookkeeping without a required consumer. Inspect helpers, callers and
  downstream report processing for costs hidden behind convenient APIs. Moving work to
  setup, another language, or cleanup does not remove it from the total cost.
- Use the simplest design that meets the workload and correctness needs. Do not add
  elaborate machinery to avoid a small bounded operation. Reuse validated internal state
  only when its immutability and layout invariants are established; keep checks at public
  boundaries and on untrusted input paths. Preserve diagnostics and error behavior.
- FPE: preserve numerical results and floating-point operation order, deterministic ties,
  equality handling, and fallback selection. Preserve provenance, coverage, misses and
  atomic failure. Check affected prediction modes and compare optimized paths with an
  independent checked reference where applicable.
- Replay: preserve request and token totals, completed lifecycles, required report behavior,
  deterministic same-timestamp order, and stable ties. Preserve ownership, capacity,
  eviction, preemption, and handoff semantics. Do not drop, duplicate, or leave work
  incomplete to improve a timing result.
- Replay: keep engine commands atomic. A command error is a recoverable rejection, so
  establish atomicity before the first mutation, including mutations in lookups or matching
  helpers; a failed command must leave no state change or visible event and permit a correct
  retry. Passes, pass completion and internal work are fail-stop: `GeneralizedMockerEngine`
  poisons itself on any such error, even at DP=1, so do not add rollback for them without
  a demonstrated semantic need. Publish events in commit order. Define mutation isolation
  when sharing state.

When output or lifecycle behavior can change, read the
[replay-parity skill](../aisim-dev-replay-parity/SKILL.md). Semantic qualification and performance
measurement are separate checks; passing behavior checks does not establish efficient execution.

## Timing scopes

Name the scope of every timing and choose one that covers the changed work. None of them is
simulated serving latency.

| Scope | Boundary | Use for |
| --- | --- | --- |
| Native replay `wall_time_ms` (`summary.wall_time_ms`) | Timer start at `Replayer::run_inner` entry through collector finalization: engine-config parsing, request lowering, runtime setup and replay execution. Excludes timing-model construction in `resolve_role_timing` before replay; telemetry, timing-evidence and power aggregation after replay; Python startup, trace loading and output serialization. | Replay changes inside that interval; the metric of the [simulation performance gate](../../../python/aisim/tools/simulation_perf_gate/README.md) |
| Complete native call or CLI command | Process or call start to exit (the simulation gate's `worker_elapsed_ms`, or a timer around the whole `aisim predict` command) | Changed work outside `wall_time_ms`, such as model construction, trace loading or serialization |
| Forward prediction | Preparation, first use and warm query, as the [forward-prediction gate](../../../python/aisim/tools/forward_perf_gate/README.md) separates them | FPE query and lookup paths |
| Replay loop only (`replay_execution_ms`) | The prepared runtime loop alone | Not available on main |

- An unchanged `wall_time_ms` does not establish unchanged cost for excluded phases.
- Neither `wall_time_ms` nor an outer timer is loop-only time. Never report either as
  replay-loop execution time; a loop-only claim needs the `replay_execution_ms` boundary first
  (the [replay-parity skill](../aisim-dev-replay-parity/SKILL.md) holds that future gate's design).

## Validate and review

- Trace the changed execution paths and confirm that the evidence exercises them under
  realistic sizes, state sizes, and reuse patterns, including caller overhead and affected
  configurations. A short run with little resident state cannot establish the cost of work
  that grows with accumulated state, and an unchanged kernel benchmark cannot qualify a
  change outside that kernel.
- Choose proportionate evidence. For a cold or small path, a supported bound on frequency,
  input size, total work, and retained memory can suffice. For likely added hot-path work
  or material cost changes, require repeated matched before/after measurements in the scope
  above, and inspect scaling at relevant sizes; a tiny input alone does not establish
  large-input behavior.
- FPE: use the forward-prediction tools for affected prediction paths. Require native
  `aisim predict --stack engine` comparisons when evidence processing, scheduling, ownership,
  or other integrated costs can change; forward-only timings cannot clear those paths.
- Replay: require native `aisim predict --stack engine` comparisons (the simulation gate or an
  equivalent paired run); forward-only measurements cannot clear scheduling, state management,
  evidence processing, or other integrated costs.
- Record exact baseline and candidate revisions. Match release builds, dependencies,
  data, workload, and host settings, and verify the loaded native binaries. Use repeated
  paired timings on a representative workload and a small control. Report variation;
  keep profiles separate from timing samples. Measure memory when retention can change.
- Check equivalent work, complete execution, and required behavior before interpreting
  speed differences. Missing data, skipped coverage, and incomplete execution are
  missing evidence. Explain intended changes in work separately from implementation overhead.
- Investigate material costs and correct avoidable overhead before completion. Passing
  tests or documenting a slowdown is not sufficient. Distinguish necessary feature
  cost from implementation waste; explain material necessary costs, measured impact,
  and considered alternatives. There is no universal slowdown limit; a gate applies only the
  limit it predeclares. Accept an efficient implementation with sufficient evidence without
  demanding further optimization.

Report the cost assessment, evidence and timing scope, behavior checks, and remaining
uncertainty. Distinguish source-level risks, measured regressions, and inconclusive
results. Missing required measurements leave an evidence gap, not performance approval.
In a source-only review, identify the concern and needed comparison without starting
builds, profiles, or benchmarks outside the task's permissions.

## Examples

- [#239](https://github.com/ai-dynamo/aisim/pull/239): repeated searches over prepared
  data made query cost grow with the full dataset and increased replay CPU time.
- [#295](https://github.com/ai-dynamo/aisim/pull/295): auxiliary result processing around
  predictions added copying, validation, and conversion costs that a numerical-kernel
  benchmark would not cover.
- [#321](https://github.com/ai-dynamo/aisim/pull/321): a correctness change copied
  broad resident state during frequent transitions, increasing CPU cost as state grew.

These illustrate failure patterns and consequences; their solutions are not requirements.
