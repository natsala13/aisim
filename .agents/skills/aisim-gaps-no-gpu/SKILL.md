---
name: aisim-gaps-no-gpu
description: Explains an AISim-versus-silicon prediction gap (step error, TTFT or TPOT) by analysis only, with no GPU time - audits the truth run's provenance and effective settings, reproduces the prediction on CPU, reads the selected data rows, interpolation and code paths, computes triage statistics from existing records, checks the gap cause catalog (GAP-001 onward), and reports the likely causes, each with its confidence and the one measurement that would settle it. Covers static workloads (fixed request sets, e.g. InferenceX) and agentic ones (closed-loop sessions, e.g. AgentX). Use when a prediction misses silicon and the cause is needed before spending GPUs, including a false latency cliff or batching elbow, a lookup that misses or falls back, and suspicious performance data, or to triage existing records or look up known gap causes. Captures, traces, controlled experiments, re-collection and fixes belong to aisim-gaps-with-gpu; a campaign with owner checkpoints uses aisim-agentic-campaign-gaps.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [aisim, accuracy, gap-analysis, triage, cause-catalog]
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISim gaps without GPU

Explain why an AISim prediction misses silicon from what already exists: the truth run's records
and logs, the prediction's inputs and outputs, AISim's code and data, and replays on CPU. The
result is a [gap report](references/gap-report.md): the likely causes, each with its evidence, its
confidence and the one measurement that would settle it.

This skill spends no GPU time and changes no AISim code, data or defaults.
[`aisim-gaps-with-gpu`](../aisim-gaps-with-gpu/SKILL.md) is its superset: it runs the settling
measurements and the fixes. Loading this skill does not authorize GPU jobs, uploads or PRs.

Commands run from the repository root, with this checkout's `aisim` CLI and Python environment.

## Inputs

Derive what the records and logs state; ask the user only for the rest.

| Input | Where it comes from |
|---|---|
| The miss: metric (a step phase, TTFT or TPOT), cells and points, statistic, sign and size | the user, or the eval records |
| The thresholds the error is judged against | the user or the approved plan; without them, report "measured, no threshold" |
| The prediction: configuration, AISim commit, data revisions (op latency, FPM profile, host cost) and output (`prediction.json`, `requests.jsonl`) | the user, or the eval record's prediction identity |
| The truth: per-step or per-request rows, server and client logs, launch command, image | existing records; [`aisim-onboard`](../aisim-onboard/SKILL.md) finds what exists |
| Step records of the failing cell, per-family records, traces | the same; their absence only limits the analysis |

With summaries only (no per-step or per-request rows), compute nothing that needs those rows, and
report which records are missing. Published point statistics of a static workload still support the
per-point checks of [static workloads](references/static-workloads.md). A prediction that cannot be
rebuilt stops the analysis at the truth audit.

## Rules

- **No GPU.** A check that needs a GPU (a step capture, a trace, a microbenchmark, a controlled
  experiment, a re-collection) goes into the report as the settling measurement, for
  aisim-gaps-with-gpu. Never run it here.
- **Never tune.** Change no constant, coefficient, table row or default to move the error, and
  never fit a constant on step or E2E error. Setting the prediction's inputs to the values the
  truth run's own provenance shows is not tuning: report the prediction before and after.
- **No conclusion without evidence.** A statistic or a pattern points at a component; it does not
  establish a cause. Every cause in the report carries its evidence, claim type and confidence
  ([claims](#claims)).
- **Values come from the user.** Thresholds, tolerances and acceptance rules come from the user or
  the approved plan, never from this skill or from memory.
- **Order.** Evidence first, then step, then E2E: E2E inherits step error. Within a layer, start
  with the largest miss relative to its threshold. Climb the [ladder](references/ladder.md) one rung
  at a time and stop at the first rung that explains the miss.
- **Nothing dropped silently.** Every request and step counts unless a stated rule excludes it and
  the exclusion is counted. Never re-pair, trim or filter rows to make them agree.
- **Engine replay only** for E2E predictions, never `cli_estimate`
  ([the predictor](../aisim-onboard-validate/references/scoring.md#the-predictor)), configured from
  the truth run's resolved settings
  ([configure replay](../aisim-onboard-validate/references/scoring.md#configure-replay-from-the-servers-resolved-settings)).

## Procedure

1. **Read the [cause catalog](references/gap-causes.md).** Summarize the causes that fit the
   failing metric: ID, mechanism, why it fits and its claim type. Check at your AISim build whether
   the code already handles each mechanism; the catalog does not say.
2. **Audit the truth** ([rung 0](references/ladder.md#rung-0-truth-audit)): the truth run's own
   provenance and effective settings against the prediction's inputs, with the facts that
   [static](references/static-workloads.md#audit-the-static-run) or
   [agentic workloads](references/agentic-replay.md#audit-the-agentic-run) add.
3. **Reproduce the prediction on CPU** at the build, data revisions and configuration it names
   ([evidence](references/components/evidence.md#analysis-checks)). A prediction that does not
   reproduce is a build, data or configuration difference, not a fidelity gap: report it and stop.
4. **Read what served the prediction**
   ([evidence](references/components/evidence.md#what-served-the-prediction)): the estimator and
   data revision per role, the source of each operation or lookup, donors and fallbacks.
5. **Compute the [triage statistics](references/triage-statistics.md)** and pick the component
   with the table below. For a static workload, also
   [read its curve](references/static-workloads.md#read-the-curve).
6. **Run the CPU rungs:** [rung 1](references/ladder.md#rung-1-step-on-its-own-batches) when step
   records of the failing point exist (otherwise name a step capture there), then
   [rung 3](references/ladder.md#rung-3-serving-breakdown) for an E2E miss, under its entry rule.
7. **Run the component's analysis checks:** selected rows, interpolation, code paths, and the
   framework's source at the pinned version.
8. **Match the findings to the catalog.** Link a finding to a `GAP-NNN` when its mechanism
   matches; describe a new mechanism without an ID.
9. **Write the [gap report](references/gap-report.md)** and hand it off.

## Which component first

| What you see | Component |
|---|---|
| A record is flagged or excluded, the prediction does not reproduce, or provenance disagrees | [Evidence](references/components/evidence.md) |
| A step phase misses | [Step composition](references/components/step.md) |
| One op family owns a step miss, or the selected rows look off | [Op timing](references/components/op.md) |
| TTFT misses by a cost that grows with input tokens, or by a constant | [Host CPU overhead](references/components/host.md) |
| TTFT or TPOT misses while the steps pass, or step evidence is missing (then under the [rung 3 entry rule](references/ladder.md#rung-3-serving-breakdown)) | [Serving replay](references/components/serving.md), with [static](references/static-workloads.md) or [agentic workloads](references/agentic-replay.md) |
| AISim says the configuration fits, but silicon runs out of memory or admits fewer requests | [Memory](references/components/memory.md) |
| A whole-forward (FPM) profile prices the steps | [FPM prediction](references/components/fpm.md) |

When a step metric and an E2E metric both miss, do the step first. The failing metric does not name
the owner: a scheduler or prefill error can move TPOT, and a kernel error can move TTFT. Serving
checks branch on the workload kind: [static workloads](references/static-workloads.md) are fixed
request sets at fixed concurrency points, such as InferenceX;
[agentic workloads](references/agentic-replay.md) are closed-loop multi-turn sessions, such as
AgentX.

## Claims

Keep three kinds of claim apart, in the report and in conversation.

| Claim | Meaning | State |
|---|---|---|
| Reported elsewhere | another source states it: a catalog entry, an earlier investigation, a paper, a dashboard | the source and its revision, and what you did not rerun |
| Reproduced at your pins | you reran it at the AISim build, data revisions, configuration and truth you name | the commands, revisions and record IDs |
| Hypothesis | a mechanism fits the pattern; no discriminating check has run | the check that would settle it |

- **Joint effects.** A result from several changes together, or from comparing two whole revisions
  of code and data, is a joint effect: say that no single cause's share is isolated. Never sum the
  effects of several causes, and never split a joint effect by guess.
- **Agreement** must cover the shapes, phases, ranks and timing boundaries in question. Matching
  totals prove nothing: a double count and a missing term can cancel. Two close numbers with
  different boundaries do not agree.
- **Transfer.** A magnitude measured on one model, runtime, CPU, workload or topology does not carry
  over to another without its own measurement.
- **Coincidence.** A timestamp or a shape that coincides with the error is a lead, not a cause.
- **Records are claims.** A value read from a manifest, a catalog entry or other metadata is
  reported elsewhere until the run's own output (server log, image) agrees with it. A record that
  passes its integrity check was not edited after it was written; its labels are still claims.
  Such a value never makes a cause `confirmed` by itself. A point whose label differs from its
  neighbors' while its numbers sit on their trend fits both "the difference does not matter" and
  "the label is wrong": settle which one before using the point.
- The confidence words (`suspected`, `supported`, `confirmed`) and the outcome words are defined in
  the [catalog](references/gap-causes.md#status-words).

## The cause catalog

[gap-causes.md](references/gap-causes.md) is AISim's catalog of gap mechanisms, `GAP-001` onward,
with the status words and the
[rules for changing it](references/gap-causes.md#changing-the-catalog). Propose a new or narrowed
entry in the gap report: mechanism, layer, signal and discriminating check, without case evidence.
Open it as a draft AISim PR only when the user authorizes one, following the
[PR rules](../aisim-onboard-model-code/SKILL.md#pr-rules-for-aisim-code-changes) of
`aisim-onboard-model-code`. Until the PR merges, the entry is a pending proposal: never cite it as
a catalog entry. A campaign adds its causes at close through one draft AISim PR that only the owner
merges ([S8](../aisim-agentic-campaign-onboard/references/stage-8-close.md#steps), step 9).

## Hand off

| Finding | Goes to |
|---|---|
| A settling measurement, or any fix (a CPU-only fix included) | [`aisim-gaps-with-gpu`](../aisim-gaps-with-gpu/SKILL.md), with the gap report |
| Missing model support (`prediction_unsupported` exclusions) | [`aisim-onboard-model-code`](../aisim-onboard-model-code/SKILL.md) |
| Missing op rows or FPM coverage | GPU collection: [`aisim-onboard-op-data-collect`](../aisim-onboard-op-data-collect/SKILL.md), or the FPM route of [`aisim-onboard`](../aisim-onboard/SKILL.md) |
| Host CPU overhead never measured for this deployment | [`aisim-onboard-cpu-overhead-collect`](../aisim-onboard-cpu-overhead-collect/SKILL.md) |
| A campaign with owner checkpoints and budgets | [`aisim-agentic-campaign-gaps`](../aisim-agentic-campaign-gaps/SKILL.md) |
