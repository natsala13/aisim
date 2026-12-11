<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# S2 Model and collectors

AISim builds and prices the model for every cell of the campaign, every new op has a collector
(route `op`), and each required feature has a declared status. The code lands in the campaign's
one main AISim PR. How to write the code is in the step skills; this card adds the campaign
bookkeeping. Card shape and the loop around it: [the stage loop](../SKILL.md#the-stage-loop).

## Inputs

- S1 `done`: the runtime rows per (hardware, framework).
- The plan: models and revisions, cells (precision, parallelism, deployment, speculation), the
  required features per cell, and the routes.
- The coverage rows from S0 for the ops that already have data.
- Skip when: the architecture already parses and prices every cell at an existing AISim commit,
  its ops all have collectors or reusable data, and S2-1 to S2-4 pass there. Skip with that
  40-hex code version. A campaign whose cells all use route `fpm` and whose architecture already
  parses usually skips here.

## Read first

- [`aisim-onboard-model-code`](../../aisim-onboard-model-code/SKILL.md): model support, its
  order of work, tests, documentation and PR rules.
- [`aisim-onboard-op-collector-code`](../../aisim-onboard-op-collector-code/SKILL.md), for a new
  collector op or new collector cases.
- The repository rules they point to ([AGENTS.md](../../../../AGENTS.md),
  [REVIEW.md](../../../../REVIEW.md)).

## Steps

1. **Open the main PR as a draft**, only because the approved plan names it, and write the S2
   enter record with its head as the code version: the full 40-hex SHA read from the API.
2. **Model support**, as [`aisim-onboard-model-code`](../../aisim-onboard-model-code/SKILL.md)
   says: what already works, the nearest family, the smallest complete change, memory fit,
   speculative decoding wiring, tests and documentation. A separate PR for a general bug found on
   the way follows the [main PR rules](conventions.md#main-pr).
3. **Collectors** (route `op` only), as
   [`aisim-onboard-op-collector-code`](../../aisim-onboard-op-collector-code/SKILL.md) says for a
   new op or new collector cases. Plan without GPUs first, then a targeted smoke on one system per
   GPU generation through the collection route, within S2's GPU share. A plain collector run can
   succeed while cases fail
   ([`aisim-onboard-op-data-collect`](../../aisim-onboard-op-data-collect/SKILL.md)), so the
   smoke that S2-3 records is one command over the collector plan for the model's cells: it runs
   the smoke of every op family those cells need and exits non-zero on any failed case or when the
   kept case count differs from the plan.
4. **Coverage plan** (route `op` only). Record coverage rows for every op the model needs
   ([coverage rows](records.md#coverage-rows)), with source `missing` for ops that have no data,
   so S3 starts from rows rather than prose. A snapshot replaces the previous one for its key:
   start from the latest snapshot and carry every row to keep.
5. **Feature entries.** For each cell and each required feature, record its status, mode and
   evidence ([feature entries](records.md#feature-entries)).
6. **Tests.** Run the test groups the change needs
   ([`aisim-onboard-model-code`](../../aisim-onboard-model-code/SKILL.md),
   [DEVELOPMENT.md](../../../../DEVELOPMENT.md)) and record the commands and results.
7. **Main PR.** Push under the
   [PR rules](../../aisim-onboard-model-code/SKILL.md#pr-rules-for-aisim-code-changes) of
   `aisim-onboard-model-code` and the campaign's [main PR rules](conventions.md#main-pr): one
   writer, a review before each push, known limits in the PR body.
8. **Process raw files.** Smoke output and test logs become Findings with done and failed case
   counts; then delete them.
9. Evaluate S2-1 to S2-4, then write the exit record with the final head (full SHA from the
   API) and the test and smoke commands.

## Exit criteria

- **S2-1** The code version is a full 40-hex SHA copied from command output: the main PR's pushed
  head, read from the API, or, on a skip, the existing AISim commit at which the architecture
  already parses and prices every cell.
- **S2-2** The test groups the change needs pass at that code version (on a skip, the tests that
  cover this architecture and its cells); the commands and results are recorded.
- **S2-3** When a cell uses route `op` (`n/a` when every cell uses route `fpm`): one smoke command
  over the collector plan for the model's cells passes on one system per GPU generation. It
  covers every op family those cells need, including new families and new or changed cases, and
  it fails on any failed case or on a kept case count that differs from the plan.
- **S2-4** Every required feature of every cell has a feature entry with status, mode and
  evidence.

## Approvals

None at exit. The main PR leaves draft only with an owner `pr_ready` after S7. A GPU smoke beyond
S2's GPU share needs `gpu_spend`.

## Outputs

The code version (the draft main PR's head, or the reused commit on a skip), feature entries, a
coverage plan for S3, Findings for smoke results and known limits, and job records. Raw smoke
output and test logs deleted.
