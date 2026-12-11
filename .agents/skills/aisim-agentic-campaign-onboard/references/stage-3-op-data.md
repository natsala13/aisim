<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# S3 Op data

Applies when a cell uses route `op`. Every op key the cells need reads measured data, declared
reuse or an accepted gap, on every GPU, at the pinned runtime. Data stays in campaign storage
until S8: nothing reaches a dataset repository during the campaign. The collection method is
[`aisim-onboard-op-data-collect`](../../aisim-onboard-op-data-collect/SKILL.md); this card adds
the campaign bookkeeping. Card shape and the loop around it:
[the stage loop](../SKILL.md#the-stage-loop).

## Inputs

- S1 and S2 `done`. Ops that need a new collector wait for S2.
- Coverage rows: the S0 catalog rows and the S2 coverage plan.
- The S1 runtime rows and flag table: image digest, framework SHA, flags.
- Skip when: the latest coverage snapshot at the current pins meets S3-1, and S3-2 to S3-4 pass
  for the data its rows name. Skip with the snapshot's record id.

## Steps

1. **Entry approval.** Request `gpu_spend` for the stage with the GPU-hour plan per GPU generation
   and op family, a per-job cap and a stop rule. Wait for the answer.
2. Write the S3 enter record.
3. **Freeze the scope:** runtime, image digest per platform, op plan, phases, dtypes, graph or
   eager timing, and fused work. The collector takes its image from
   `python/aisim/collector/framework_manifest.yaml` (per framework, op family or model), not from
   S1. Confirm that the manifest resolves every planned op family to the image digest of the S1
   runtime row. Where it does not, have the main PR's writer add a model-scoped pin there (S2
   work), or ask the owner for a `decision`, before the first job.
4. **Snapshot coverage by real queries.** Run the model's queries through AISim at the current
   pins and record a coverage snapshot ([coverage rows](records.md#coverage-rows)). A source file
   that exists is not query coverage.
5. **Reuse audit**, as
   [`aisim-onboard-op-data-collect`](../../aisim-onboard-op-data-collect/SKILL.md) and its
   [reuse audit](../../aisim-onboard-op-data-collect/references/reuse-audit.md) say. A campaign
   adds:
   - A donor qualifies through a bounded spot-check: a `check` experiment whose rule file states,
     before the probe, the statistic, the limits (the plan's spot-check values; ask the owner to
     set them if the plan has none), the noise allowance, the donor hashes and the cases.
   - Each `declare reuse` row cites an orchestrator ruling (donor, scope, proof).
   - Each `accept gap` row, which drops or defers rows, cites an owner `decision`. Its question
     names the rows, the reason and the effect on the cells: which queries then fail, fall back
     or extrapolate.
6. **Numerical checks, plan and smoke**, as the collection skill says. Record a Finding with the
   done and failed case counts and the kept count against the plan, and review it before the
   sweep.
7. **Collect** inside a `collection` experiment: its rule (GPU-hour cap and stop rule) and its
   change (the AISim code version that runs the collector) are recorded before the first job. Run
   one session per GPU generation and record every job against the experiment.
8. **Stage candidates in campaign storage.** Write the finalized tables into a copy of the
   published base at the pinned source, and after each write batch run the gates, as
   [`aisim-dev-publish-aisim-data`](../../aisim-dev-publish-aisim-data/SKILL.md) says for writing
   a candidate and running its gates. Stop there: nothing is uploaded before S8. Record each file
   as a data candidate.
9. **Consume.** Point AISim at the candidate tree, as the consumer checks of the collection skill
   and of the publication gates say, and re-run the originally missing queries. Record the tree's
   digest as the op data pin ([pins](records.md#pins)), and record a new coverage snapshot.
10. **Process raw files** (collector logs, error files, probe output) into Findings or coverage
    rows, then delete them. Each Finding states failures with counts, unsupported scopes with their
    exact range, and the proof behind each declared donor. Data candidates are not raw files: they
    stay until S8.
11. **Decide the collection experiment** (orchestrator): `kept` when its candidates are recorded
    and S3-2 to S3-4 pass; `not_kept` when nothing usable was collected.
12. Evaluate S3-1 to S3-4, then write the exit record.

## Exit criteria

- **S3-1** The latest coverage snapshot at the current pins has no `missing` row, and every row
  that is not measured names an action and the ruling or decision behind it.
- **S3-2** Every data candidate sits in a copy of the published base, and the candidate tree passes
  the validators of `aisim-dev-publish-aisim-data` without adding a finding to the base.
- **S3-3** The catalog was regenerated from the candidate tree by the same AISim checkout, and its
  size check reports no error.
- **S3-4** AISim reads the candidate tree; every originally missing query resolves from it or
  belongs to an accepted-gap row; and the tree's digest is recorded as the op data pin.

## Approvals

Owner `gpu_spend` at entry, or a delegate within its cap. No approval at exit.

## Outputs

Coverage snapshots, the candidate tree in campaign storage and its digest (the op data pin), the
collection experiment, job records and Findings. Raw logs deleted. Publication is S8.

## Data runs for S6

When an S6 experiment needs data (more GEMM widths, batch sizes, phase-specific rows, routing
distributions), [`aisim-agentic-campaign-gaps`](../../aisim-agentic-campaign-gaps/SKILL.md)
asks for a reopened run limited to the op keys it names.

1. Write a `stage.reopen` record for S3: it starts run `S3#<k+1>`; the earlier run stays `done`.
2. The `gpu_spend` for the reopened run has the requesting experiment as its subject.
3. Run this card limited to those keys, with a smoke on one GPU before the sweep.
4. Return the new op data pin for that experiment's change record.
