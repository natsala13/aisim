<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# S6 Gap closure

Closes every accuracy gate that still fails after the baselines, or stops it with a report. The
work is the [M1-M8 loop](loop.md), one pass per experiment. Card shape and the loop around it:
[the stage loop](../../aisim-agentic-campaign-onboard/SKILL.md#the-stage-loop).

## Inputs

- Step gaps: S4 `done`, with a kept baseline.
- E2E gaps: S5 `done`, the owner's `report` approval on the step baseline, and every step gate
  `pass`. A step gate that is `accepted` or `stopped` blocks E2E triage until an owner `decision`
  lets it proceed: E2E inherits step error, and an accepted step gap still carries it.
- A campaign that only closes gaps enters here with S1-S5 skipped against the records it reuses.
- Read first: the open gaps and their states, each target's budget, each gate's kept build and
  verdict, the decisions the brief names, and the S1 runtime rows, flag table and caveat Findings
  ([S1](../../aisim-agentic-campaign-onboard/references/stage-1-runtime.md)).
- Skip when every accuracy verdict at the kept build is `pass` or `accepted`.

## Steps

1. **Enter S6** once: the orchestrator writes the enter record through
   [the stage loop](../../aisim-agentic-campaign-onboard/SKILL.md#the-stage-loop), then briefs
   the gap session with the gaps, their budgets and the blocking decisions
   ([sessions](../../aisim-agentic-campaign-onboard/references/sessions.md)).
2. **Step gaps first.** Run M1-M8 per experiment until each step target is within its pass line,
   accepted or stopped.
3. **Re-evaluate the E2E baseline on the step-fixed build** (the build of the last kept step
   change) when a step change was kept after the build the current E2E records were scored at.
   Otherwise those records (of the S5 baseline, a kept `reeval` or a kept E2E change) already are
   at the step-fixed build: E2E triage reads them, and no `reeval` is opened. The re-evaluation
   is a `reeval` experiment and uses no budget:
   1. `exp.open` with every E2E gate as a target;
   2. `exp.rule`: `reported` rules only, `gpu_cap_h` `0`;
   3. `exp.change`: the code version of the step-fixed build, and every data pin E2E scoring reads:
      op or FPM data, and host cost. S5 opens no baseline without a host-cost pin
      ([S5](../../aisim-agentic-campaign-onboard/references/stage-5-e2e.md#steps) step 2). An E2E
      baseline written before that rule may have none: its records are then flagged on the
      [scorecard](../SKILL.md#scorecard-which-gap-next) `evidence` row. Get a host-cost pin first,
      from a `collection` experiment or published data, and score this `reeval` with it;
   4. re-score every point through engine replay, then `exp.records`;
   5. a review from another session, then the orchestrator decides it `kept`.

   E2E triage reads its records, never older ones. A step change kept later makes them stale:
   re-evaluate again before the next E2E triage.
4. **E2E gaps**, once the [inputs](#inputs) allow E2E triage. Run M1-M8 per experiment.
5. As targets reach their caps or a non-model cause turns up:
   [stop the target](../SKILL.md#stop-a-target) or
   [ask the owner to accept the cause](../SKILL.md#accept-a-non-model-cause). An evidence gap that
   cannot close goes to the owner as [gaps](../SKILL.md#gaps) says.
6. The orchestrator evaluates S6-1 to S6-7 from the records, then writes the exit record. The gap
   session writes neither the enter nor the exit record: it tells the orchestrator when no gap is
   left to work.
7. **The orchestrator requests `report`** on the exit digest: "S6 closed: gates passing <list>;
   stopped gaps <stop reports with SHA-256>; held experiments <questions>?" Wait.

## Exit criteria

- **S6-1** Every accuracy verdict at the kept build is `pass` or `accepted`, or, for each target
  still failing, its budget is used (extensions included) and its gap is `stopped` with a stop
  report. No verdict is `insufficient` unless an owner `accept_cause` or scope `decision` covers
  it.
- **S6-2** Every experiment opened in S6 is decided, after a review written under a session name
  other than its author's. Each `held` experiment carries the owner's ruling, or the S6 report
  lists it with its question.
- **S6-3** Every `kept` decision has all `must_hold` rules passing and the cells that must not
  move reproduced, or an owner override, and no `refuted` review. Every `no_count` or `withdrawn`
  attempt has an owner override.
- **S6-4** Every cause linked to an S6 experiment has a confidence and an outcome, backed by
  linked Findings. None is `verified`.
- **S6-5** When E2E gaps were worked, E2E triage read E2E records at the step-fixed build: those
  of the S5 baseline when no step change was kept after it, otherwise of a kept `reeval` or E2E
  change made after the last kept step change.
- **S6-6** Every kept change is with the main PR writer by full SHA, without a pending-ruling
  marker.
- **S6-7** Every GPU job of an S6 experiment has a `job` record with its GPU-hours and their
  authority, as
  [GPU jobs](../../aisim-onboard/references/gpu-jobs.md#record-gpu-time-automatic-from-the-job-record)
  records them (`measured` from the scheduler's record, otherwise `declared` or `unknown` with the
  reason), and every raw trace and log is processed into Findings or records and deleted.

## Approvals

| Kind | When | Subject |
| --- | --- | --- |
| `gpu_spend` | each experiment with `gpu_cap_h` above 0 (M4), and each data run an experiment needs | the experiment |
| `decision` | an extension, a separate budget, an override, the ruling on a held experiment, a collector contract change, a new capture method, dropping or deferring a family of rows, or any other value or scope change | the campaign |
| `accept_cause` | each gap the owner accepts as a non-model cause | the gap |
| `report` | at exit | the S6 run, on its exit digest |

The gap session never asks the owner and never grants anything: it hands the question to the
orchestrator, ends its turn and waits.

## Outputs

- Experiment records: `exp.open`, `exp.rule`, `exp.change`, `job`, `exp.records`, `exp.review` and
  `exp.decide`.
- `gap.triage` and `gap.state` records with their triage cards and stop reports; `cause` records
  and their Findings.
- Kept commits handed to the main PR writer.
- Raw traces and logs deleted after processing; records and Findings stay.
