<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# S7 Reports and records

The owner reads one short report per layer the cells expect: step and end-to-end. Every number
traces to verdicts at the kept build and to records checked at that build. Card shape and the
loop around it: [the stage loop](../SKILL.md#the-stage-loop).

## Inputs

- S4, S5 and S6 `done` (or S6 stopped with its reports) at the kept build.
- The verdicts derived at the kept build ([derived views](records.md#derived-views)) and every
  experiment a report includes.
- Skip when: the owner approved the reports for the current kept build, and no included
  experiment or record changed since.

## Steps

1. Write the S7 enter record.
2. **Check every cited record at the kept build**, as
   [evaluate](../../aisim-onboard-validate/references/evaluate.md) says, with the predictor built
   at the kept code version. Where a record has a per-case predictor, recompute and verify it, and
   record the verified copy as a record file; the reports cite the verified record ids. A record
   without one (step records from the writer, records from a whole replay) gets the load and
   content-hash check, and the report says it was not recomputed. Verdicts become `final` only
   after this check and the review check of step 3 ([derived views](records.md#derived-views)).
3. **Confirm review status.** Every experiment a report includes has finished its review. No
   report goes out while an included experiment is unreviewed.
4. **Write each report** for a three-minute read, tables first and caveats first. Numbers come
   from the verdicts derived after step 2, never from a file copied by hand.
5. Store each report next to the campaign records and take its SHA-256.
6. Evaluate S7-1 to S7-4, then write the exit record.
7. After the exit, request `report` for each report that exists and `pr_ready` for the main PR
   ("Take the main PR out of draft?"), all on the exit digest. Wait.

### Step report

| Field | Content |
|---|---|
| Table | per cell and phase: the value of each gate metric with its standard error, the pass line, the verdict, and the attempt budget used |
| Labels | statistic (mean or worst step), held-out set, kept build, data pins, record ids, `provisional` or `final` |
| Closest calls | results within the plan's close-call margin of their pass line |
| Review status | per experiment: reviewer, outcome, claims withdrawn |
| Caveats | S1 runtime caveats, unmeasured values, known limits |
| Not verified | what was not run |

### E2E report

| Field | Content |
|---|---|
| Table | per point: each gate metric for TTFT and TPOT with its bootstrap standard error, the pass line and the verdict |
| Counts | points within the pass line out of the total, per gate and metric; the worst points named |
| Host cost | results with and without host cost; which points were in-sample for a host-cost coefficient |
| Labels | kept build, data pins, truth revision, replay configuration hash, timing boundary |
| Review status and caveats | as in the step report |

## Report rules

- Use only the verdict words of [derived views](records.md#derived-views), or "measured, no
  threshold" for a scope the plan gives no gate. Never invent a pass. A `stale` result is scored
  again, never reported as `pass` or `fail`.
- Check that the experiments listing the S4 and S5 records at one code version carry the same op
  or fpm data pins on `exp.change` (S5 adds the host-cost pin): two pin sets for one build mean
  one layer was scored on other data. Records join experiments through `exp.records`, never by
  their own pins ([pins](records.md#pins)).
- Keep apart the separate claims that [`aisim-onboard`](../../aisim-onboard/SKILL.md) names: a
  number for one claim is not evidence for another.
- Never edit a record to change a report. A record that fails its checks is written again, as
  [`aisim-onboard-validate`](../../aisim-onboard-validate/SKILL.md) says.

## Exit criteria

- **S7-1** The step report (when a cell expects step results) and the end-to-end report (when a
  cell expects end-to-end results) exist, and every gate scope in them cites verdicts and record
  ids that resolve in the campaign records.
- **S7-2** Every record a report cites passes the record check at the kept build: where a per-case
  predictor exists, recomputing with the predictor built at the kept code version agrees with the
  record; otherwise the record loads under its content hash and the report says it was not
  recomputed.
- **S7-3** Every cited record carries the GPU time of its jobs with its authority, as
  [GPU time](../../aisim-onboard/references/gpu-jobs.md#record-gpu-time-automatic-from-the-job-record)
  gives it, or says that the time is unknown and why; the record check reports no GPU-time error.
- **S7-4** Every experiment a report includes has a finished review.

## Approvals

Owner `report` for each report and `pr_ready` for the main PR, on the S7 exit digest. If a review
changes a number or a claim after an approval, tell the owner at once and run S7 again.

## Outputs

The step and end-to-end reports, the checked records (verified copies where a per-case predictor
exists) and `final` verdicts.
