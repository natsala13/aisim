---
name: aisim-gaps-with-gpu
description: Explains and closes an AISim-versus-silicon prediction gap (step MAPE, TTFT, TPOT) on static workloads (for example InferenceX) or agentic ones (for example AgentX) - runs the aisim-gaps-no-gpu analysis first, then the settling measurements it names (a step capture at the failing point's own load, one kernel term by trace, a controlled experiment with one knob, a new AgentX run), re-collects data through the onboarding step skills, and lands measured fixes as pre-registered experiments that are scored on held-out data, reviewed by another agent, then kept or reverted. Use when analysis alone cannot settle a gap, or to make and verify a fix, CPU-only fixes included; GPU jobs need the user's authorization. Analysis without GPU time, agentic replay included, is aisim-gaps-no-gpu; a multi-session campaign with budgets and owner approvals is aisim-agentic-campaign-gaps.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [aisim, accuracy, gaps, profiling, experiments]
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISim gaps with GPU

This skill is the superset of [`aisim-gaps-no-gpu`](../aisim-gaps-no-gpu/SKILL.md). It starts from
that skill's gap report and spends GPU time only on the measurements that the analysis names but
cannot run: a step capture, a kernel trace, a serving re-run, a controlled experiment or a data
re-collection. Every change that could move a prediction, CPU-only fixes included, is one
pre-registered experiment, scored on held-out data, reviewed by another agent, then kept or
reverted.

Loading this skill does not authorize GPU jobs, uploads or pull requests: each needs the user's
go-ahead, and maintainers merge
([PR rules](../aisim-onboard-model-code/SKILL.md#pr-rules-for-aisim-code-changes)). A diagnosis
alone authorizes no fix: make a change only when the user asks for a fix or approves one.

| What | Where |
| --- | --- |
| The ladder's CPU rungs, triage, cause catalog, analysis checks per component, claims rules, gap report | [`aisim-gaps-no-gpu`](../aisim-gaps-no-gpu/SKILL.md) |
| GPU rungs: a step capture at the failing point's own load, one kernel term by trace, serving stages or cache events the truth lacks, a controlled experiment | [ladder](references/ladder.md) |
| Measurement parity checklist, run before trusting any capture or trace | [ladder](references/ladder.md#measurement-parity-checklist) |
| Experiments: hypothesis, rule written before any job, one change, measured constants, the clocks and equal-time order of a replay change, scoring, review, keep or revert, stop rules | [experiments](references/experiments.md) |
| Data re-collection | [below](#re-collect-data-through-the-step-skills) |
| A new AgentX measurement | [below](#run-a-new-agentx-measurement) |

## Before the first GPU job

1. **Analyze first.** Run [`aisim-gaps-no-gpu`](../aisim-gaps-no-gpu/SKILL.md) on the gap. Its
   gap report is the input here: the likely causes, each with its evidence, its confidence and the
   one measurement that would settle it. Fix unusable evidence before anything else.
2. **Get the go-ahead.** The user authorizes GPU use and sets a GPU-hour cap per experiment. Run
   every job as [GPU jobs](../aisim-onboard/references/gpu-jobs.md) of `aisim-onboard` describes.
3. **Get the values.** Pass lines, the noise band around them, the non-regression tolerance and
   the cells that matter come from the user. Without them, report "measured, no threshold" and
   leave keep or revert to the user.
4. **Write the rule.** Write each experiment's rule, and record its digest, before its first job
   ([experiments](references/experiments.md#2-write-the-rule-before-any-job)).

## Rules

- **Cheap rungs first.** Climb the ladder by the rules of the
  [ladder on CPU](../aisim-gaps-no-gpu/references/ladder.md). A [GPU rung](references/ladder.md)
  runs only after the analysis-only rungs for the same point are answered and name a hypothesis.
  Without one, name the missing observation instead of spending GPU time.
- **One hypothesis, one experiment.** One discriminating change per experiment, with its rule
  written before any job ([experiments](references/experiments.md)).
- **Measured, not fitted.** A constant comes from its own measurement, never from step or
  end-to-end error ([rules](references/experiments.md#measured-not-fitted)).
- **Every cell, held-out data.** Score every cell and phase, not only the targets, on records that
  were not used for calibration or development
  ([scoring](references/experiments.md#5-score-every-cell-on-held-out-data)).
- **Review, then decide.** Another agent reviews the premise, the mechanism and the code before the
  experiment is kept or reverted ([review](references/experiments.md#6-review-by-another-agent)).
- **Keep each event on its clock.** A replay fix that adds time on the way to the client delays
  client events, never GPU passes or KV release
  ([clocks](references/experiments.md#keep-each-event-on-its-clock)).
- **Trust a capture only after the
  [parity checklist](references/ladder.md#measurement-parity-checklist).**
- **Label claims** by the [claims rules](../aisim-gaps-no-gpu/SKILL.md#claims) of
  `aisim-gaps-no-gpu`, and [bound](references/experiments.md#bound-the-claim) what a result claims.

## Flow

For each cause the gap report leaves open:

1. **Settle it.** Run the measurement the report names
   ([where each runs](#run-the-settling-measurements)). Skip this step when the analysis already
   settled the cause. When the measurement disproves the cause or shows a non-model cause, stop
   here and update the gap report.
2. **State the fix's hypothesis and write its rule** before any job
   ([hypothesis](references/experiments.md#1-state-the-hypothesis),
   [rule](references/experiments.md#2-write-the-rule-before-any-job)).
3. **Make one change**, with measured constants
   ([measure](references/experiments.md#3-measure-what-the-change-needs),
   [change](references/experiments.md#4-make-one-change)).
4. **Check the mechanism, then score every cell** on held-out data and every declared truth basis
   ([score](references/experiments.md#5-score-every-cell-on-held-out-data)).
5. **Have another agent review it** ([review](references/experiments.md#6-review-by-another-agent)).
6. **Keep or revert**, then update the cause and the gap report
   ([decide](references/experiments.md#7-keep-or-revert)).

Repeat for the next cause until the gap is within the user's pass line or a
[stop rule](references/experiments.md#stop-rules) applies.

## Run the settling measurements

Each measurement is a check, diagnostic or collection experiment with its rule written first.

| Settling measurement in the gap report | Where it runs |
| --- | --- |
| A step capture at the failing point | [rung 1](references/ladder.md#rung-1-step-capture-at-the-failing-point) |
| Native request and iteration IDs in the step records, when an FPM-to-request association stays ambiguous | [rung 1](references/ladder.md#rung-1-step-capture-at-the-failing-point) |
| One trace of a few of the worst steps: rows against serving, launches per layer, kernels inside graphs, host gaps, expert layout | [rung 2](references/ladder.md#rung-2-one-kernel-term-by-trace) |
| Per-request server stages, or server-ready and client-receipt clocks | [rung 3](references/ladder.md#rung-3-serving-measurements) |
| Wire-token prefix hashes and the runtime's cache events, when rendering and eviction cannot be told apart | [rung 3](references/ladder.md#rung-3-serving-measurements) |
| A controlled experiment on the one knob a hypothesis names | [rung 4](references/ladder.md#rung-4-controlled-experiment) |
| The engine's memory lines from a serving run | [memory lines](references/ladder.md#engine-memory-lines) |
| A re-collection of truth, op rows, host costs or FPM coordinates | [below](#re-collect-data-through-the-step-skills) |
| A new AgentX run, of the failing point or of a candidate configuration | [below](#run-a-new-agentx-measurement) |

## Re-collect data through the step skills

A measurement that shows wrong or missing data sends it back to the onboarding step that owns it,
limited to the affected cells and cases.

| A measurement shows | Re-collect with |
| --- | --- |
| An op row that disagrees with serving at the real shapes, a kernel identity that differs, or queries outside a table's grid | [`aisim-onboard-op-data-collect`](../aisim-onboard-op-data-collect/SKILL.md), only the affected ops and cases; a new op first needs [`aisim-onboard-op-collector-code`](../aisim-onboard-op-collector-code/SKILL.md) |
| Host CPU overhead that replay does not price, or that was measured on another CPU | [`aisim-onboard-cpu-overhead-collect`](../aisim-onboard-cpu-overhead-collect/SKILL.md) |
| An FPM profile with no measurement near the failing coordinates | the FPM route of [`aisim-onboard`](../aisim-onboard/SKILL.md) (`aisim onboard`) |
| End-to-end truth taken on another runtime, recipe or workload than the one it claims | [`aisim-onboard-validate`](../aisim-onboard-validate/SKILL.md) |

Score with the re-collected data before it is published, read locally rather than from the
published default:

| Data | Read locally with |
| --- | --- |
| Op tables | `AISIM_OP_LATENCY_LOCAL=<dir>` on a complete dataset-layout tree (the pinned tables plus the re-collected ones; it replaces the pinned dataset), or a composed systems root in `systems_paths` or `AICONFIGURATOR_SYSTEMS_PATH`, built the way the [consumer check](../aisim-onboard-op-data-collect/SKILL.md#8-verify-that-aisim-consumes-the-data) of `aisim-onboard-op-data-collect` builds it |
| Host CPU overhead | set `engine.tokenization` and `engine.extra_cpu_overhead` in the config from the new measurement; or, through the Python API, `AISIM_HOST_COST_LOCAL=<dir>` plus `prediction_to_replay_spec(config, cpu_overhead_endpoint=..., cpu_overhead_host_cpu=...)` (the AgentX accuracy harness: `--serving-host-cpu`). `aisim predict` alone reads no host-cost data ([measured CPU overhead](../../../docs/replay/engine/README.md#measured-cpu-overhead)) |
| FPM profile | `AISIM_DATA_LOCAL=<dir>` with `AISIM_DATA_CATEGORIES=fpm`, or its systems root in `systems_paths` |

Before scoring, check that the replay states what host cost it priced: the compiled spec's
`backend_deployment.tokenization` and `backend_deployment.extra_cpu_overhead`, or the `host_cost`
in the AgentX harness result. Through the Python API, a lookup that finds no measurement adds
nothing and raises no error.

Record the SHA-256 of every data file the scoring reads. Publishing is
[`aisim-dev-publish-aisim-data`](../aisim-dev-publish-aisim-data/SKILL.md), and only with the
user's authorization.

## Run a new AgentX measurement

A new AgentX run on GPUs settles a cause or scores a fix on fresh truth, as a check or collection
[experiment](references/experiments.md).

1. **Pin the prediction it tests.** Before launch, record the AISim config with its estimator
   settings (`estimation_mode`, `fallback_policy`, `estimator_config`), the AISim commit and native
   build, the SHA-256 of every input (trace, corpus, data files) and the commit of the scorer. Save
   the prediction in the experiment's
   [rule](references/experiments.md#2-write-the-rule-before-any-job) before the run has a result.
2. **Run the full workload.** Keep the chosen corpus, lanes and duration, the warmup, and the grace
   and drain at the end of the profile. A shorter run, a skipped warmup or a cut drain is another
   experiment, not a cheaper copy of this one.
3. **Collect** by the rules of
   [AgentX truth](../aisim-onboard-validate/references/agentx-collect.md) in
   `aisim-onboard-validate`.
4. **Keep the estimator.** Report every query outside measured coverage. Changing the estimator
   settings or adding coverage after the result is a new experiment, never a fix of this one.
5. **After a replay change,** check parity with
   [`aisim-dev-replay-parity`](../aisim-dev-replay-parity/SKILL.md) before scoring.
6. **Analyze** the result as [agentic replay](../aisim-gaps-no-gpu/references/agentic-replay.md)
   in `aisim-gaps-no-gpu` describes.

## Report

Update the [gap report](../aisim-gaps-no-gpu/references/gap-report.md) of `aisim-gaps-no-gpu`
with each settling measurement's result, and add every experiment, kept or not, as
[experiments](references/experiments.md#report-each-experiment) describes. When a stop rule ended
the work, add the stop report.

## Related skills

| Situation | Skill |
| --- | --- |
| Explain a gap from existing records, without GPU time | [`aisim-gaps-no-gpu`](../aisim-gaps-no-gpu/SKILL.md) |
| Agentic replay gaps, such as AgentX: workload, frontend, scheduler, cache, FPM queries | [agentic replay](../aisim-gaps-no-gpu/references/agentic-replay.md) in `aisim-gaps-no-gpu` |
| A multi-session campaign with budgets per target, owner approvals and campaign records | [`aisim-agentic-campaign-gaps`](../aisim-agentic-campaign-gaps/SKILL.md) |
| Onboard a model or collect data with no gap to explain | [`aisim-onboard`](../aisim-onboard/SKILL.md) |
| The simulator's own execution speed, not serving-host CPU overhead | [`aisim-dev-host-performance`](../aisim-dev-host-performance/SKILL.md) |
