<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# S5 E2E baseline

End-to-end records for every expected point, scored with the plan's end-to-end gates on the S4
kept build, with host CPU overhead priced and stated on every record. How to get truth, replay,
score and write records is in [`aisim-onboard-validate`](../../aisim-onboard-validate/SKILL.md);
host CPU overhead is
[`aisim-onboard-cpu-overhead-collect`](../../aisim-onboard-cpu-overhead-collect/SKILL.md).
This card adds the campaign bookkeeping. Card shape and the loop around it:
[the stage loop](../SKILL.md#the-stage-loop).

## Inputs

- S4 `done` with a kept baseline.
- The plan: the cells that expect end-to-end results, their points and workload kinds.
- Skip when: end-to-end records exist for every point at the kept build and data pins, and S5-1
  to S5-3 pass for them. The skip opens a `baseline` experiment that lists the reused records, and
  the orchestrator decides it `kept` (S5-4), as [experiments](records.md#experiments) says. Then
  skip with the record ids.

## Steps

1. Write the S5 enter record.
2. **Host CPU overhead first.** Measure it on the serving host's CPU, as
   [`aisim-onboard-cpu-overhead-collect`](../../aisim-onboard-cpu-overhead-collect/SKILL.md)
   says, inside a `collection` experiment with its own rule, change and jobs. The coefficients
   are data candidates: put them in a local data root and record its digest as the host-cost data
   pin. Reused published host-cost data for the same
   [deployment key](../../aisim-onboard-cpu-overhead-collect/SKILL.md#rules-for-every-part) is
   pinned by its source revision ([pins](records.md#pins)). The end-to-end baseline opens only
   when a host-cost pin exists, measured in this stage or published. If neither can be had, block
   S5 on it. Never open the baseline without host cost.
3. **Open the end-to-end baseline experiment** as S4 step 2 does: kind `baseline`, targets: each
   end-to-end gate; only reported rules, the plan's GPU-hour cap and the stop rule; a change record
   with the kept build's code version, its op or fpm data pins and the host-cost pin. Record every
   job against it.
4. **Truth**, reused first and collected only for the points nothing covers, through the
   collection route, as
   [end-to-end truth](../../aisim-onboard-validate/references/scoring.md#end-to-end-ttft-and-tpot)
   says. A campaign adds:
   - Self-collected agentic truth on the pinned runtime is an escalation for gates that still fail
     after gap closure, not a default.
   - Truth rows are benchmark outputs: keep them until close and never delete them.
   - A fix to a truth importer is a separate PR under the [main PR rules](conventions.md#main-pr).
5. **Replay** every point on the kept build, configured from the server's resolved settings, as
   [`aisim-onboard-validate`](../../aisim-onboard-validate/SKILL.md) says. On route `fpm`, the
   guide's matched serving validation (`aisim onboard validate-serving`) can prepare and assess
   matched serving evidence; its results become records only through step 7.
6. **Score** each point with its gate's metrics as
   [scoring](../../aisim-onboard-validate/references/scoring.md#score) says, for both replays
   that [host CPU overhead](../../aisim-onboard-validate/references/scoring.md#host-cpu-overhead)
   asks for. Keep the scores without host cost as a Finding on the baseline experiment, for the
   E2E report.
7. **Write records** from the replay with host cost, as
   [evaluate](../../aisim-onboard-validate/references/evaluate.md) says, check them as S4 step 7
   does, and record them against the baseline experiment.
8. **Process raw files** (replay logs, server logs, scratch) into records and Findings, then
   delete them. Client results and truth rows stay in campaign storage until S8.
9. **Decide the baseline** (orchestrator): `kept`.
10. Evaluate S5-1 to S5-4, then write the exit record.
11. **E2E baseline report**: the [S7 E2E table](stage-7-reports.md#e2e-report) at the baseline,
    with the verdicts and record ids, labelled provisional. Store it, take its SHA-256, and request
    `report` on the exit digest. Wait.

Failing end-to-end gates go to S6 when the
[S6 inputs](../../aisim-agentic-campaign-gaps/references/stage-6-gap-closure.md#inputs) allow E2E
triage.

## Exit criteria

- **S5-1** Every expected point has a record per gated metric. A point below the plan's minimum
  usable fraction is `insufficient` with an evidence gap, never `fail`.
- **S5-2** Every record prices host CPU overhead and states it as
  [host CPU overhead](../../aisim-onboard-validate/references/scoring.md#host-cpu-overhead) says:
  the values, their source and the serving CPU, labelled estimated where that page says so. A
  record that prices no host overhead, or does not say what it priced, fails S5-2.
- **S5-3** Every record loads, names its code version, data pins and cell, and is listed in the
  end-to-end baseline's `exp.records`; that experiment's `exp.change` carries the same op or fpm
  data pins as the `exp.change` of the S4 experiments that list records at that code version.
- **S5-4** The end-to-end baseline experiment is decided `kept`.

## Approvals

Owner `report` at exit, on the exit digest. Truth collection beyond S5's GPU share needs
`gpu_spend`.

## Outputs

End-to-end records, host-cost data candidates and their pin, the baseline experiment, the E2E
baseline report, and Findings (runtime caveats per point, host-cost provenance, the scores without
host cost). Truth rows and client results kept until S8; raw replay and server logs deleted.
