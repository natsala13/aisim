<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# The ladder: GPU rungs

The ladder orders the checks for one failing point from cheap to costly. Its order and climbing
rules, and the rungs that run on CPU, are in the
[ladder on CPU](../../aisim-gaps-no-gpu/references/ladder.md) of `aisim-gaps-no-gpu`. This file
holds the rungs that spend GPU time and the
[measurement parity checklist](#measurement-parity-checklist) that every capture and trace must
pass.

| Rung | Where | GPU cost |
| --- | --- | --- |
| 0 Truth audit | [CPU ladder](../../aisim-gaps-no-gpu/references/ladder.md#rung-0-truth-audit); re-collecting a flagged point runs [here](../SKILL.md#re-collect-data-through-the-step-skills) | a re-collection |
| 1 Step on its own batches | the capture: [rung 1](#rung-1-step-capture-at-the-failing-point); the analysis: [CPU ladder](../../aisim-gaps-no-gpu/references/ladder.md#rung-1-step-on-its-own-batches) | one step capture, none when the step records the analysis needs exist |
| 2 Kernel term | [rung 2](#rung-2-one-kernel-term-by-trace) | one trace per term |
| 3 Serving breakdown | the analysis: [CPU ladder](../../aisim-gaps-no-gpu/references/ladder.md#rung-3-serving-breakdown); stages or cache records the truth lacks: [rung 3](#rung-3-serving-measurements) | none, or one instrumented re-run |
| 4 Controlled experiment | [rung 4](#rung-4-controlled-experiment) | capped by its rule |
| 5 Score a fix | [experiments](experiments.md#5-score-every-cell-on-held-out-data) | none, unless new truth is needed |

A trace or a re-run is a check or diagnostic [experiment](experiments.md), and so is a capture of
calibration records only. A step capture that takes held-out records is a collection experiment.
Each has its rule written first. Outside the ladder, the
[engine memory lines](#engine-memory-lines) settle a memory question.

## Rung 1: step capture at the failing point

The CPU ladder's rung 1 prices measured steps. When no step records of the failing point exist,
or they lack what the analysis needs, this rung takes them.

1. Capture at the failing point's own load: the same cell, workload and concurrency or arrival
   policy, on the runtime the truth used. Records of the same cell at another load hold other
   batches.
2. Follow the [step-capture rules](../../aisim-onboard-validate/references/step-capture.md) of
   `aisim-onboard-validate`: hazards, provenance, pinned scorer, timing configuration. When the
   cell has no held-out step records yet, capture the held-out set in the same job, as a
   collection, so that a later fix can be scored without another capture. Only the calibration
   set is diagnostic (in-sample), as
   [plan the capture](../../aisim-onboard-validate/references/step-capture.md#plan-the-capture)
   labels them.
3. When the gap report names an association of FPM records with requests that stays ambiguous,
   the step records need native request and iteration IDs. AISim's FPM hooks add neither
   ([FPM records without request IDs](../../aisim-gaps-no-gpu/references/agentic-replay.md#fpm-records-without-request-ids)):
   without a producer that records them, the association stays inferred.
4. Run rung 1 of the CPU ladder on the new records. It names the next rung
   ([CPU rung 1](../../aisim-gaps-no-gpu/references/ladder.md#rung-1-step-on-its-own-batches)).

## Rung 2: one kernel term by trace

Which op term owns the step error? One trace answers one term.

1. **Trace a few of the worst steps** of the failing phase at the failing point. A light timer
   replaces the full trace only after the calibration the
   [capture hazards](../../aisim-onboard-validate/references/step-capture.md#capture-hazards)
   require. Run the [parity checklist](#measurement-parity-checklist) first: graphs traced per
   node, steps bounded by their GPU execution span.
2. **Assign kernels to steps** by launch correlation or GPU annotations, never by CPU time windows.
   CPU launch windows, GPU wall spans and summed kernel busy time are different quantities.
3. **Map kernels to op families** with an existing vocabulary: the collector's
   [kernel taxonomy](../../../../python/aisim/collector/opharness/components/kernel_taxonomy.yaml)
   (kernel name to backend label and role) or the framework's profiler patterns, never ad hoc
   patterns. The taxonomy labels single-GPU kernels only; it has no collective role. Label
   all-reduce, all-gather, reduce-scatter and all-to-all kernels from the framework's profiler
   patterns as their own family, never as `other`. One kernel name can serve several op sites in a
   layer, such as the same collective around attention and around MoE: assign it by its position
   between anchor kernels in launch order.
4. **Count launches per layer** for each family against the predicted op list. A count that does
   not match is an attribution or fusion question, not a timing one.
5. **Write per-family records** of the captured steps, with exclusive time, `other` and
   `host_gap`, as the per-family
   [attribution](../../aisim-gaps-no-gpu/references/triage-statistics.md#per-family-attribution)
   of `aisim-gaps-no-gpu` defines them. They are in-sample diagnostics, never a score.
6. **Attribute and compare per op.** Run that attribution. Within the family it points at, compare
   each predicted operation with the serving exclusive time of its kernels;
   `estimate_forward_pass_detailed(metrics_by_rank)` lists the `operations` of each rank for
   operation-level models. Then run the trace check for that family below.

### Trace checks

`GAP-NNN` ids refer to the [cause catalog](../../aisim-gaps-no-gpu/references/gap-causes.md).

| The attribution points at | Trace check |
| --- | --- |
| One op family | rows against serving; expert layout for MoE |
| A fused group, or fewer launches than predicted ops | fusion |
| `other` | graph replay |
| `host_gap` | host gaps |
| Per-op times match, but the step is slower | the [critical path](../../aisim-gaps-no-gpu/references/components/step.md#critical-path) |

- **Rows against serving.** Before a row is pinned or reused, compare it with the serving
  exclusive time of its kernels at the real shapes. A row that disagrees is a data or
  kernel-identity problem (GAP-012, GAP-013): re-collect it or fix the selection, and never tune
  around it. The opharness path gate compares a collector case's kernels with a serving record
  through the same taxonomy ([opharness](../../../../python/aisim/collector/opharness/README.md)).
- **Expert layout.** All-to-all dispatch and combine kernels mean expert parallelism; only
  all-reduce around the MoE block means tensor-parallel experts. Price with the layout the trace
  shows.
- **Fusion.** Look for a standalone norm kernel between a collective and the next GEMM: none means
  that the norm runs inside the collective's kernel. Time each fused kernel against the sum of the
  predicted ops it absorbs (GAP-036). What to read in the framework source, and how to compare a
  fused group, are the
  [fusion checks](../../aisim-gaps-no-gpu/references/components/step.md#fusion).
- **Graph replay.** Read the batch size each graph replays at, speculative tokens included, for the
  padded-batch rule of
  [graph alignment](../../aisim-gaps-no-gpu/references/components/step.md#graph-alignment). Count
  the kernels inside a serving graph that no module table covers (metadata and index capture,
  logits gathers, copies), and compare their time plus node gaps with the per-step residual at
  batch 1 (GAP-030).
- **Host gaps.** Measure the per-launch host cost on host-bound shapes that match the serving
  population, for example single-request steps when serving mostly runs those; a value pooled
  over mixed shapes under-prices. Record CPU samples and context switches of the serving threads
  during the failing steps: the
  [host component](../../aisim-gaps-no-gpu/references/components/host.md) needs them to
  attribute a gap.

Write what each processed trace showed as a finding (source, cells, numbers), and keep raw traces
in a run-specific output directory, never in `docs/`. Data the term needs goes back through the
[step skills](../SKILL.md#re-collect-data-through-the-step-skills).

## Rung 3: serving measurements

The CPU ladder's rung 3 compares replay with the truth's per-request rows. When the truth lacks a
stage or a cache record that a hypothesis needs, re-run the failing point with it.

1. Record per request the server-side stage timestamps (receive, admit, first token). For a
   question about the client boundary, also record the server-ready and client-receipt clocks of
   the same requests. Record each clock's origin.
2. When rendering and eviction cannot be told apart, also record each request's wire-token prefix
   hashes and the runtime's KV cache events, the blocks it stored and removed
   ([prefix cache](../../aisim-gaps-no-gpu/references/agentic-replay.md#multi-turn-prefix-cache)).
3. Keep the truth run's point, workload, runtime, flags and client. Collect it by the end-to-end
   route of `aisim-onboard-validate`
   ([a few points](../../aisim-onboard-validate/references/scoring.md#collect-a-few-points)). An
   AgentX re-run also follows [a new AgentX measurement](../SKILL.md#run-a-new-agentx-measurement).
4. Instrumentation can change what it measures: compare the re-run's TTFT and TPOT with the truth
   before reading its stages or cache events.
5. The re-run is a check experiment with its rule written first. Its rows explain the truth; the
   truth's own records still score.
6. Return to rung 3 of the
   [CPU ladder](../../aisim-gaps-no-gpu/references/ladder.md#rung-3-serving-breakdown) with the new
   rows.

## Rung 4: controlled experiment

Rungs 1 to 3 name a hypothesis but cannot settle it, because the workload cannot vary the knob.

- Vary one knob per experiment: cache tier, KV dtype, prefix-hit rate, sampling or one scheduler
  setting.
- Changing CUDA graph capture sizes can change more than step time: the graph memory the runtime
  reserves, and with it the usable KV and the batches the workload forms (GAP-004). Vary them in
  their own experiment, and compare each arm's KV capacity, from its
  [engine memory lines](#engine-memory-lines), and its batch composition beside step time.
- Write the readout first. The rule states the reference, the measurement, the expected number and
  the if-pass and if-fail actions before any job
  ([rule](experiments.md#2-write-the-rule-before-any-job)).
- Stay within the GPU-hour cap the user set for the experiment. A bigger plan is a new decision for
  the user.
- Build a synthetic workload only from the target workload's own corpus: its text, lengths and
  turn structure. Unrelated text has a different number of bytes per token, which changes both
  host and step cost.
- Run the arms as a controlled comparison, and measure the baseline's own variance first
  ([parity checklist](#measurement-parity-checklist)).
- Never sweep shapes to look for a gap. A sweep is not a hypothesis.

## Engine memory lines

The [memory ledger](../../aisim-gaps-no-gpu/references/components/memory.md#memory-ledger) of
`aisim-gaps-no-gpu` compares AISim's memory breakdown with the engine's own memory lines. When the
truth run's log lacks them, serve the configuration once and read them.

1. Use the truth run's image, flags and parallelism. Dummy weights are fine only when the loader
   keeps the checkpoint's dtypes, scales and kernels
   ([parity checklist](#measurement-parity-checklist)).
2. Read the engine's own log lines: weight memory, KV tokens or blocks, maximum concurrency and
   graph memory.
3. The run is a check experiment with its rule written first. Return the lines to the memory
   ledger.

## Measurement parity checklist

Check every item before trusting a capture or a trace. Each one has flipped a conclusion before.

- CUDA graph capture sizes match the deployment. An eager fallback is not a graph measurement.
- Trace CUDA graphs per node (Nsight Systems: `--cuda-graph-trace=node`), so a graph replay shows
  each kernel. A graph traced as one launch hides every op inside it.
- Bound each step by its GPU execution span (the profiler's GPU-projected range, for example the
  `nvtx_gpu_proj_trace` report of `nsys stats`), never by its CPU-side range. The host launches
  steps ahead of the GPU, so CPU windows overlap and inflate per-step time.
- Two arms that differ in node, run order, warm caches or wall-clock time are not a controlled
  comparison. Run them on one node, interleaved or in rotated order, with fresh processes.
- Repeat the baseline once to measure run-to-run or replay variance before reading a small change
  as signal, within the experiment's GPU cap.
- An isolated benchmark runs with warm, uncontended caches and memory bandwidth; in serving the
  same kernel shares them. When kernel identity, shape and dtype match and serving is still
  consistently slower, measure in a serving context before changing data, and record a contention
  cause instead of tuning the row.
- Standalone decode timing is polluted by chunked-prefill mixing when the token budget is small. A
  disaggregated decode worker never prefills.
- Profilers distort wall time and large-kernel durations; a stream that is more than fully busy is
  the tell. Anchor on unprofiled step time, and trust only small-kernel durations from traces.
- Ranks run in lockstep: a straggler's wait shows up in the other ranks' collective kernels.
  Account for each step across all ranks, never one rank in isolation.
- In a microbenchmark or a trace you take yourself, discard the first run: JIT and autotuning
  warm-up skew percentiles. This never applies to the requests of a scored workload, whose counts
  stay official.
- Ops modelled as compute plus communication together are compared with the same joint quantity in
  serving.
- Dummy weights keep memory and data-independent kernel time only if the loader keeps the
  checkpoint's dtypes, scales and kernels. They do not keep data-routed behavior: MoE expert
  distributions collapse.
- Quantization exclusions are per checkpoint, not per family: read them from the checkpoint.

## Lessons behind the ladder

<!-- example -->
From the third gap-closure run on one earlier model:

- No sweeps: static-shape and synthetic levels used 19.7 GPU-hours for no kept fix; 22 of the
  static level's 35 jobs failed or were cancelled.
- Synthetic text at 7.0 bytes per token, against the real corpus's 3.4, made two false findings.
- One GPU's sparse-attention indexer rows were -25.7 % at batch 10 against serving; they were named
  a limit, not tuned.
<!-- /example -->
