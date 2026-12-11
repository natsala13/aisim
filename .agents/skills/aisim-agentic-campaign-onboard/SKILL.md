---
name: aisim-agentic-campaign-onboard
description: Runs an AISim onboarding campaign for a model on chosen GPUs and frameworks as stages S0-S8 and S3f - an owner-approved plan, runtime pin, model support, op or FPM data, step and end-to-end baselines, reports and close - with owner approvals, typed append-only campaign records, sessions and briefs. It is the superset of aisim-onboard for many sessions and abundant GPU, where the campaign also improves AISim itself (features, data, fixes). Use when an owner sponsors a multi-session campaign with GPU budgets and checkpoints, or to resume or audit one. For one model on little compute use aisim-onboard; gap closure (S6) is aisim-agentic-campaign-gaps.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [aisim, campaign, onboarding, approvals, records]
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISim agentic campaign: onboarding

Takes one model, or a model set, on chosen frameworks and GPUs through stages S0 to S8, from an
owner-approved plan to accuracy results published at pinned revisions. It is the campaign form of
[`aisim-onboard`](../aisim-onboard/SKILL.md): many sessions, GPU budgets the owner approves, owner
checkpoints, and a typed record of every step. A campaign also improves AISim itself: the model
support, collectors, data and fixes it needs land in AISim and its dataset.

This skill runs S0-S5, S7, S8 and every owner approval. Stage S6 (gap closure) belongs to
[`aisim-agentic-campaign-gaps`](../aisim-agentic-campaign-gaps/SKILL.md); this skill dispatches
it and reads its result. The how-to of each step lives in the step skills of `aisim-onboard`. The
stage cards add only what a campaign needs on top: order, records, approvals and exit criteria.

Every model, framework, GPU and route goes through the same stages. In this skill, detail that
belongs to one model, framework version, GPU or cluster appears only inside example blocks,
marked as the existing ones are. Text a campaign adds to an AISim skill, such as the lesson rows
and cause-catalog entries of S8, follows the same rule.

Reading this skill does not authorize GPU jobs, publishing data, or opening or merging pull
requests. GPU work and publication need the approval their stage names. The owner's `plan`
approval covers opening, as drafts, the AISim PRs the plan names. A PR leaves draft only with
`pr_ready`, and only the owner merges.

## What you need

| Need | Where it comes from |
|---|---|
| The `aisim` package and an AISim source checkout at the same release | [installation](../../../docs/getting-started/installation.md). Ask the user once for the checkout path and use it for every AISim path |
| The target | a Hugging Face model ID (or a local config), target GPUs, framework and version. Derive the rest from source metadata before asking ([`aisim-onboard`](../aisim-onboard/SKILL.md)) |
| An owner | the person who approves the plan, GPU spend, reports, PR readiness and publication. Agents never answer an approval, except a `gpu_spend` grant by the delegate that an owner delegation decision names ([owner approvals](#owner-approvals)) |
| Campaign records | one append-only log that every session can read and the owner can review, kept with the plan, rule files, reports and briefs in a private location the owner names at S0: never in the public AISim repository, a public dataset or `docs/` ([records](references/records.md#where-records-live)) |
| Campaign storage | one dedicated directory for bulk files (raw files, benchmark outputs, records, data candidates), named once at S0 |
| A way to run GPU jobs | the user's own collection skill or written instructions ([collection route](../aisim-onboard/references/gpu-jobs.md#collection-route)), checked against the [job contract](../aisim-onboard/references/gpu-jobs.md#job-contract); asked at S0 |

Optional inputs: the route per cell, existing truth (end-to-end measurements), a GPU-hour plan and
the workload kinds.

## Start here

1. Read [records](references/records.md) first: record types, derived status, digests and the
   raw-file rule. Read [lessons](references/lessons.md) before S1.
2. **New campaign:** run [S0](references/stage-0-plan.md). **Resuming:** derive the stage grid
   from the records, with pending approvals first, then the open gaps and the next stages. On the
   FPM route, also run `aisim onboard resume --checkpoint <path>`; the path is in a Finding on the
   S3f run. A resumed session reuses the session name in its brief.
3. **One loop for every stage** ([the stage loop](#the-stage-loop)): take one of the next stages,
   follow its card and meet its exit criteria.
4. **Report** each stage as: stage run, derived status, result or blocker, GPU-hours summed from
   the job records, next action.
5. **Stop at every approval** and wait for the answer. Do not start work that depends on it.

## Routes

The plan records one route per cell; the
[route table](../aisim-onboard/SKILL.md#choose-the-route) of `aisim-onboard` says how to choose
it. The route decides the data stage.

| Route | Data stage | How-to |
|---|---|---|
| `fpm` | [S3f](references/stage-3f-fpm.md): a whole-forward FPM profile collected with `aisim onboard` | the [FPM self-service guide](../../../docs/perf-model/fpm-self-service/implementation.md) |
| `op` | [S3](references/stage-3-op-data.md): op tables from the AISim collectors | [`aisim-onboard-op-data-collect`](../aisim-onboard-op-data-collect/SKILL.md) |

## Stage pipeline

| Stage | Name | Depends on | Applies when | Card | How-to |
|---|---|---|---|---|---|
| S0 | Plan | none | always | [stage-0-plan.md](references/stage-0-plan.md) | [`aisim-onboard`](../aisim-onboard/SKILL.md) |
| S1 | Runtime pin | S0 | always | [stage-1-runtime.md](references/stage-1-runtime.md) | [GPU jobs](../aisim-onboard/references/gpu-jobs.md) |
| S2 | Model and collectors | S1 | always | [stage-2-model.md](references/stage-2-model.md) | [`aisim-onboard-model-code`](../aisim-onboard-model-code/SKILL.md), [`aisim-onboard-op-collector-code`](../aisim-onboard-op-collector-code/SKILL.md) |
| S3 | Op data | S1, S2 | a cell uses route `op` | [stage-3-op-data.md](references/stage-3-op-data.md) | [`aisim-onboard-op-data-collect`](../aisim-onboard-op-data-collect/SKILL.md) |
| S3f | FPM profile | S1 | a cell uses route `fpm` | [stage-3f-fpm.md](references/stage-3f-fpm.md) | `aisim onboard`, the [FPM guide](../../../docs/perf-model/fpm-self-service/implementation.md) |
| S4 | Step baseline | S2, S3, S3f | a cell expects step results | [stage-4-step.md](references/stage-4-step.md) | [`aisim-onboard-validate`](../aisim-onboard-validate/SKILL.md) |
| S5 | E2E baseline | S4 | a cell expects E2E results | [stage-5-e2e.md](references/stage-5-e2e.md) | [`aisim-onboard-cpu-overhead-collect`](../aisim-onboard-cpu-overhead-collect/SKILL.md), [`aisim-onboard-validate`](../aisim-onboard-validate/SKILL.md) |
| S6 | Gap closure (M1-M8) | S4; S5 for E2E gaps | always | [`aisim-agentic-campaign-gaps`](../aisim-agentic-campaign-gaps/SKILL.md) | [`aisim-gaps-with-gpu`](../aisim-gaps-with-gpu/SKILL.md) |
| S7 | Reports and records | S4, S5, S6 | always | [stage-7-reports.md](references/stage-7-reports.md) | [`aisim-onboard-validate`](../aisim-onboard-validate/SKILL.md) |
| S8 | Close and promote | S7 | always | [stage-8-close.md](references/stage-8-close.md) | [`aisim-dev-publish-aisim-data`](../aisim-dev-publish-aisim-data/SKILL.md), [`aisim-gaps-no-gpu`](../aisim-gaps-no-gpu/SKILL.md) |

A dependency is met when its stage is `done`, `skipped` or `n/a`; a stage that does not apply is
`n/a`. A gap-only campaign (records exist, nothing to onboard) skips S1-S5 against the records it
reuses and enters S6; its S4 and S5 skips open kept baselines that list those records
([experiments](references/records.md#experiments)).

**Order.**

- Enter a stage only when every dependency is met; stages whose dependencies are met can run at
  the same time ([parallel work](references/sessions.md#parallel-work)). A stage's GPU jobs belong
  to its entered run. Work a later stage could start early (silicon capture, truth ingest, replay
  setup) waits until that stage is entered; nothing done before entry counts for it.
- Step gaps enter S6 once S4 is done. End-to-end gaps enter S6 only when S5 is done (its report
  approved), the step report is approved, and every step gate passes, because end-to-end results
  inherit step error. A step gate that is accepted or stopped needs an owner `decision` before E2E
  triage ([S6 inputs](../aisim-agentic-campaign-gaps/references/stage-6-gap-closure.md#inputs)).
- S6 may reopen S3 or S3f for more data. A reopen starts a new run of that stage; the earlier run
  stays `done`.

## The stage loop

Every card has five parts: **Inputs** (dependencies, what to read first, when to skip),
**Steps** (numbered, in this order: the entry approval if any and the enter record, the stage's
own work, the exit record, then the exit approvals and any step that waits on them), **Exit
criteria** (each with a stable id such as `S3-1`), **Approvals** (the kinds at entry or exit, and
what waits while each is pending) and **Outputs** (the records, files and Findings the stage
leaves, and what it deletes). Each card names only its own work; this loop wraps it.

1. Derive the stage grid from the records. Enter only a stage whose dependencies are met.
2. **Skip check.** When the stage's outputs already exist at the campaign's current pins,
   evaluate every exit criterion against them. Only when all pass, write a skip record with the
   reused ids and the result of each criterion.
3. **Entry approval**, if the card names one (S3 and S3f: `gpu_spend`). Request it and wait.
4. Write the enter record: stage, run number, session and inputs (S2: the code version).
5. Do the stage's own work. While working:
   - record every GPU job with its GPU-hours and their authority
     ([jobs](references/records.md#jobs));
   - record every file written to campaign storage ([files](references/records.md#files));
   - process raw files as soon as they are read
     ([raw-file rule](references/records.md#raw-files-and-findings));
   - record on the stage run the Findings that
     [GPU jobs](../aisim-onboard/references/gpu-jobs.md#monitor-to-completion) asks for: server
     errors, warnings and failed jobs.
6. Evaluate each exit criterion; fix and evaluate again until each passes. A criterion you cannot
   evaluate (a missing tool, an unreachable source) is not a pass: write a block record that
   names it, and stop.
7. Write the exit record with each criterion's result and the run's exit digest
   ([digests](references/records.md#digests)).
8. **Exit approvals**, if the card names any, are requested after the exit, on the exit digest.
   A stage is `done` only when every exit approval is granted on that digest; start nothing that
   depends on it before then. A run whose inputs change after its exit turns `stale`: exit it
   again and ask again on the new digest.

## Rules for every stage

The [rules for every step](../aisim-onboard/SKILL.md#rules-for-every-step) of `aisim-onboard`
hold in a campaign; where they say "the user" for an approval, read "the owner". A campaign adds
these:

- **Values come from the owner-approved plan.** Gates, pass lines, check values and budgets are
  the plan's values as the owner approved them, changed only by later owner decisions
  ([effective values](references/records.md#derived-views)). Never write a number from memory or
  from a skill.
- **Nobody writes a status, a budget or a verdict.** Derive each from the records when you need
  it. A prose verdict is not evidence.
- **Reuse is recorded.** A stage whose outputs already exist is skipped only through a skip record
  with the reused ids, never silently.
- **Held-out records decide gates.** Calibration and diagnostic records never decide a gate, even
  when they pass.
- **Evidence goes into records.** Raw files follow the campaign's
  [raw-file rule](references/records.md#raw-files-and-findings). Findings about server errors,
  warnings and failed jobs go on the stage run or experiment, unasked, and the next status line
  names them.
- **Verdicts stay provisional** until their records pass the record check of S7-2 and every
  experiment the reports include has finished its review
  ([derived views](references/records.md#derived-views)). Never relay an interim number as final.
- **A missing piece stops the plan.** If an AISim command, script or skill a stage needs is
  missing at the pinned release, say so and stop at the plan. Do not improvise cluster access or
  data publication.

## Owner approvals

This skill asks for every approval; S6 sessions hand their questions back here. Only the owner
answers. The one exception is `gpu_spend`: a delegate named in an owner delegation decision may
grant it within the delegation's GPU-hour cap and end date. No stage session grants anything.
Never read, print or pass on the owner's credentials.

| Kind | When | Subject |
|---|---|---|
| `plan` | S0 exit | the plan: cells, gates, budgets, check values, sources, storage, collection route, scope |
| `gpu_spend` | S3 and S3f entry; each S6 experiment that uses GPU; any GPU work beyond its stage's share of the plan | the stage, or the experiment, with its GPU-hours |
| `report` | S4, S5 and S6 exit; each S7 report | the stage run |
| `pr_ready` | after S7, for the main AISim PR | the S7 run |
| `accept_cause` | S6: a gap the owner accepts as a non-model cause | the gap |
| `promotion` | S8: the promotion plan's digest, then the S8 exit digest | the campaign, then the S8 run |
| `decision` | any value change after S0 (gates, budgets, check values, runtime rows, sources, scope); an override; a delegation; a collector contract change, a new capture method, or dropping or deferring a family of rows; an FPM profile acceptance (each exact draft and each resolved profile, S3f); closing the campaign | the campaign |

- A granted `gpu_spend` carries through its stage: do not ask again for work inside it.
- Ask once, with the question, the options, your recommendation and the digest it approves. End
  the turn and wait ([pending rulings](references/conventions.md#pending-rulings)).
- A `decision` request that changes a value after S0 names the change, the current
  [effective value](references/records.md#derived-views) and the source of the new value (the
  user's request, a Finding, a measurement or an earlier campaign's approved value), as each plan
  value cites its source at S0.
- The session running this skill may record a ruling that changes no value (declared data reuse, a
  scope note), citing its Findings. The owner ratifies or voids it on return.

## Sessions

One session per deliverable the owner reviews (runtime, main PR, op data per GPU generation, step,
E2E, gap closure); subagents for well-defined work. Roles, briefs and model choice:
[sessions](references/sessions.md). Names, pull requests and pending rulings:
[conventions](references/conventions.md).

## Without a campaign

A request with no owner-sponsored campaign (one model on little compute, an ad hoc accuracy check,
a one-off collection) uses [`aisim-onboard`](../aisim-onboard/SKILL.md) and its step skills
directly, with no stage records or budgets. If it grows into multi-session work with an owner and
a GPU budget, start a campaign at S0.

## Read next

- [records](references/records.md): record types, derived views, digests and the raw-file rule.
- [lessons](references/lessons.md): what went wrong in earlier campaigns and the rule that now
  prevents it. Read it before S1.
- [conventions](references/conventions.md): names, pull requests, one writer per PR, pending
  rulings, talking to the owner.
- [sessions](references/sessions.md): roles, subagents, parallel work and the brief template.
