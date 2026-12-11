<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# S3f FPM profile

Applies when a cell uses route `fpm`. Whole-forward FPM measurements for every such cell,
collected with `aisim onboard`. This card runs stages 1 to 5 of the
[FPM self-service guide](../../../../docs/perf-model/fpm-self-service/implementation.md#onboard-with-an-agent)
inside the campaign; S4 and S5 run its stage 6. Where this card and the guide differ on an
`aisim onboard` step, the guide wins: this card adds only the campaign bookkeeping. Card shape and
the loop around it: [the stage loop](../SKILL.md#the-stage-loop).

## Inputs

- S1 `done`: the runtime rows per (hardware, framework).
- The guide at the pinned release: read its "Onboard with an agent",
  [checkpoint](../../../../docs/perf-model/fpm-self-service/implementation.md#checkpoint-and-resume-an-onboarding-session)
  and collection sections first.
- `aisim onboard --help` and the help of each subcommand at the pinned release.
- Skip when: S3f-1 to S3f-3 already pass at the current pins for every cell on route `fpm`.

## Steps

1. **Entry approval.** Request `gpu_spend` for the stage, with the GPU-hours per GPU and a per-job
   cap from the plan. Wait for the answer, then write the S3f enter record.
2. **Checkpoint first.** Create one onboarding checkpoint with `aisim onboard checkpoint`, outside
   every `init --output-dir` root, and save the inputs you already have. Record its path as a
   Finding on the S3f run, so a resumed session finds it. Update it after each meaningful
   finding, decision, accepted profile and command result, using the returned revision.
3. **Init and accept the profile** for each configuration: `aisim onboard init` with the model,
   revision, framework version, GPU and worker role from the plan and the S1 runtime rows. Review
   each configuration's draft exactly as the guide's
   [stage 3](../../../../docs/perf-model/fpm-self-service/implementation.md#3-derive-review-and-save-the-profile)
   says; keep the user's choices. In a campaign the owner accepts profiles. Show each
   configuration's draft with its sources and request a `decision` on the draft's SHA-256. Only
   after the grant, record the acceptance with the configuration's id:
   `aisim onboard checkpoint --file <checkpoint> --expect-revision <rev> --accept-profile <id>`.
   Never infer acceptance from a saved file or a stage label.
4. **Plan the collection** with `aisim onboard plan`, and record the planned brackets as coverage
   rows ([coverage rows](records.md#coverage-rows)).
5. **Collect** inside a `collection` experiment whose rule (GPU-hour cap and stop rule) and change
   (the AISim code version that runs `aisim onboard`) are recorded before the first job. Run
   `aisim onboard collect-fpm` in the guide's order (preview, readiness check, bounded smoke, then
   full execution) with the `--executor` that matches the collection route. Record every job
   against the experiment. A runtime probe
   (`aisim onboard probe-runtime`, `aisim onboard import-observations`) follows the guide's
   [writer coordination rule](../../../../docs/perf-model/fpm-self-service/implementation.md#orchestrate-independent-collection-campaigns)
   for the checkpoint.
6. **Validate and finalize** with `aisim onboard validate-collection`, then
   `aisim onboard finalize` with that report as `--collection-report`. Record each
   configuration's collection-quality status from the finalized profile as a Finding: it is a
   claim of its own, not accuracy. Check each finalized profile as the guide's
   [validate and install](../../../../docs/perf-model/fpm-self-service/implementation.md#validate-and-install-the-fpm-profile)
   section says, and keep it, with the files the guide keeps beside it, in campaign storage as a
   data candidate. Its dataset entry is built at S8
   ([`aisim-dev-publish-aisim-data`](../../aisim-dev-publish-aisim-data/SKILL.md)). The owner
   accepts each resolved profile as in step 3, with a `decision` on the resolved request's
   SHA-256, before step 7 uses it
   ([finalize runtime memory](../../../../docs/perf-model/fpm-self-service/implementation.md#finalize-runtime-memory)).
7. **Check that AISim reads the profile**, as the guide's
   [construct and check](../../../../docs/perf-model/fpm-self-service/implementation.md#construct-and-check-the-performance-model)
   section says, from a local data root that holds the finalized profiles. Record the root's
   digest as the `fpm` data pin ([pins](records.md#pins)).
8. **Decide the collection experiment** (orchestrator): `kept` when its candidates are recorded
   and S3f-1 to S3f-3 pass; `not_kept` when nothing usable was collected.
9. **Process raw files** into Findings, then delete them. Update the onboarding checkpoint with
   each configuration's stage and result.
10. Evaluate S3f-1 to S3f-4, then write the exit record.

## Exit criteria

- **S3f-1** For every cell on route `fpm`, AISim builds a ready performance model from the
  finalized profile with measured FPM data selected explicitly, and a query at a measured prefill
  point and a measured decode point reproduces the stored latency.
- **S3f-2** Every finalized configuration is a data candidate in campaign storage, and its profile
  passes every check of the guide's validate-and-install section: file hashes, schema, row count,
  phase coverage, identity fields, units and measurement policy. A Finding records each
  configuration's collection-quality status as `aisim onboard finalize` recorded it from the
  `aisim onboard validate-collection` report passed with `--collection-report` (`passed`,
  `failed` or `incomplete`; `not_assessed`, with the reason, when no report exists).
- **S3f-3** Every job of the stage has a job record against the collection experiment. Its
  GPU-hours and their authority are as
  [GPU time](../../aisim-onboard/references/gpu-jobs.md#record-gpu-time-automatic-from-the-job-record)
  gives them: `measured` from the scheduler's record or, for executor workloads the helper cannot
  read, `declared` or unknown with the reason.
- **S3f-4** The onboarding checkpoint records each configuration's stage and result, and a
  Finding on the S3f run holds its path.

## Approvals

Owner `gpu_spend` at entry, or a delegate within its cap. No approval at exit.

## Outputs

FPM data candidates in campaign storage, the `fpm` data pin, the onboarding checkpoint path (a
Finding), the collection experiment, job records, coverage rows for the brackets, and Findings.
Raw logs deleted.

## Data runs for S6

When an S6 experiment needs more FPM data (another bracket, configuration or phase), reopen S3f
the way the [S3 card](stage-3-op-data.md#data-runs-for-s6) reopens S3: a new run limited to what
the experiment names, its `gpu_spend` with the experiment as the subject, a smoke before the full
execution, and the new `fpm` data pin returned for the experiment's change record. Resume from the
same onboarding checkpoint.

## Limits to state, not work around

- `aisim onboard` supports only the frameworks, worker roles and executors its help lists.
  Anything else takes route `op` or is scoped out at S0.
- Self-benchmarking runs through the executors `aisim onboard collect-fpm --help` lists; there is
  no local executor. Collection runs on a cluster the collection route can reach.
- `aisim onboard` results are not eval records. S4 and S5 write the records.
