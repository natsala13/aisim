<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# S4 Step baseline

Held-out step records for every cell that expects step results, per listed phase, at the
campaign's code version, plus the baseline experiment that holds them. How to capture, score and
write records is in [`aisim-onboard-validate`](../../aisim-onboard-validate/SKILL.md); this card
adds the campaign bookkeeping. Card shape and the loop around it:
[the stage loop](../SKILL.md#the-stage-loop).

## Inputs

- S2 `done`, and S3 or S3f `done` for the cells captured.
- The plan: each cell's phases; the S1 runtime rows and flag table.
- The data pins of S3 or S3f, and the local data roots they name.
- Skip when: held-out records exist for every (cell, listed phase) at the current code version
  and data pins, and S4-1 to S4-3 pass for them. The skip opens a `baseline` experiment that lists
  the reused records, and the orchestrator decides it `kept` (S4-4), as
  [experiments](records.md#experiments) says. Then skip with the record ids.

## Steps

1. Write the S4 enter record.
2. **Open the baseline experiment before the first capture job.** Kind `baseline`, targets: each
   step gate. Its rule file holds only reported rules, the capture plan's GPU-hour cap and the
   stop rule per cell that
   [step capture](../../aisim-onboard-validate/references/step-capture.md#plan-the-capture) asks
   for. Its change record holds the S2 code version, the S3 or S3f data pins and the source
   revisions. Neither can change once the experiment has a job or a record. A baseline uses no
   attempt budget.
3. **Capture serving steps** on the pinned runtime for each cell, through the collection route, as
   [step capture](../../aisim-onboard-validate/references/step-capture.md) says: its plan,
   windows and hazards. Record every job against the baseline experiment. On route `fpm`, also
   run the guide's query-coverage check (`aisim onboard validate-fpm`) where it applies, and
   record its result as a Finding: it checks coverage, not accuracy.
4. **Provenance.** Check each capture as
   [check provenance](../../aisim-onboard-validate/references/step-capture.md#check-provenance-before-scoring)
   says, with the S1 runtime row of its (hardware, framework) as the target runtime and the S1
   flag table as the flags that exist. Record the comparison as a Finding. A mismatched capture is
   taken again, or labelled by an owner `decision`.
5. **Score** the held-out steps per (cell, phase) as step capture and
   [scoring](../../aisim-onboard-validate/references/scoring.md#step-mape) say, and record the
   scorer build on the baseline experiment.
6. **Write records** as [evaluate](../../aisim-onboard-validate/references/evaluate.md) says.
   The step writer takes only a published capture (its `aisim-manifest.json` and the aisim-data
   commit that holds it) and only `op_level` results, and nothing reaches a dataset repository
   before S8. So either write step records with the library route of evaluate: a truth table from
   the scorer's pairs file, truth artifacts in campaign storage, and the campaign's data pins
   ([pins](records.md#pins)). Or have the owner approve an early `promotion` of the capture
   configurations (the exception in the [S8 card](stage-8-close.md)) before you use the writer.
   Never pass the writer a dataset revision that does not hold the capture.
7. **Check the records.** Each one loads and names its code version, data pins and cell. List
   them on the baseline experiment (`exp.records`): that list, not pin equality, ties a record to
   its build ([pins](records.md#pins)). The experiments that list records at one code version
   carry one set of op or fpm data pins on `exp.change`.
8. **Process raw files.** Shards and score output become records; capture logs and traces become
   Findings. Then delete them.
9. A (cell, phase) outside its pass line is S6 work, not S4 work.
10. **Decide the baseline** (orchestrator): `kept`. Only a kept experiment defines the kept build.
11. Evaluate S4-1 to S4-4, then write the exit record.
12. **Step baseline report**: the [S7 step table](stage-7-reports.md#step-report) at the
    baseline, with the verdicts and record ids, labelled provisional. Store it, take its SHA-256,
    and request `report` on the exit digest. Wait.

## Exit criteria

- **S4-1** Every cell that expects step results has usable held-out records at the code version
  for every listed phase, with the scored fraction and case count at or above the plan's
  minimums.
- **S4-2** Every record loads, names its code version, data pins and cell, and is listed in the
  baseline experiment's `exp.records`; the experiments that list records at one code version
  carry one set of op or fpm data pins on `exp.change`.
- **S4-3** Every capture's image digest, framework SHA and environment flags match the S1 runtime
  row of its (hardware, framework), or an owner decision labels the mismatch; a Finding compares
  its effective settings with the S1 flag table.
- **S4-4** The baseline experiment is decided `kept`.

## Approvals

Owner `report` at exit, on the exit digest. End-to-end work waits for it.

## Outputs

Step records in campaign storage, the baseline experiment (`kept`), the step baseline report, and
Findings from the capture logs and the provenance comparison. Raw captures deleted.
