<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# S1 Runtime pin

One pinned runtime per (hardware, framework), shared by the performance data, the step captures,
the truth runs and replay, so the data stays versioned and reusable. Card shape and the loop
around it: [the stage loop](../SKILL.md#the-stage-loop).

## Inputs

- S0 `done`. The GPUs, serving recipes and frameworks in the plan.
- Skip when: the effective values already hold a runtime row per (hardware, framework) that meets
  S1-1, and the existing data for that framework records the same image digest. Skip with the
  reused revision.

## Steps

1. Write the S1 enter record.
2. **Choose the runtime.** A framework release, not a nightly: the release closest to every image
   the end-to-end truth ran on.
3. **Pin table**, one row per (hardware, framework): every field that the **Runtime** item of
   [resolve the target](../../aisim-onboard/references/plan.md#resolve-the-target) reads, plus the
   recipe source at its full commit, and each checkpoint, draft checkpoint and tokenizer at its
   full revision.
4. **Diff against each other build the truth used.** When existing end-to-end truth ran on a
   nightly or another release, measure the commit distance from the pinned release and diff the
   kernels and modules the model uses, as item 8 (version distance) of
   [rung 0](../../aisim-gaps-no-gpu/references/ladder.md#rung-0-truth-audit) says. Each difference
   is a caveat on that GPU's end-to-end points
   ([reused truth](../../aisim-onboard-validate/references/scoring.md#reuse-existing-end-to-end-measurements)),
   never a reason to collect performance data on the nightly. Record the caveat list as a Finding
   ([raw-file rule](records.md#raw-files-and-findings), step 5). S6 reads these caveats first.
5. **Flag table.** Mark every environment variable and CLI flag in each recipe as `exists and
   active`, `exists and inert` or `does not exist` in the pinned release. After S1, jobs set only
   flags that exist in the pinned release
   ([GPU jobs](../../aisim-onboard/references/gpu-jobs.md#run-each-job)) and that the cell lists:
   the non-default flags of its runtime row (step 7), and the flags its own precision, parallelism
   and deployment set. Every other recipe flag stays unset. This table says which flags exist,
   and S4 compares each capture against it. Use a cheap subagent for the source reading.
6. **Smoke serve** each GPU and variant that a GPU stage uses, with speculation on and the
   recipe's flags that exist in the pinned release (step 5), through the collection route, within
   S1's GPU share: a chat request, a long prefill and a small concurrent decode. Record every job,
   and one Finding per result (works, or fails and why); then delete the raw output.
7. **Ask the owner to set the runtime rows.** Record the pin and flag tables as a Finding, then
   request a `decision` with the rows, citing that Finding. A row holds: hardware, framework,
   version, framework SHA (40-hex), image index digest (`sha256:` and 64 hex digits), and the
   flags that differ from the release defaults (the `exists and active` rows of step 5). When the
   recipe sets no non-default flag, the row says "none" and cites the flag table. Never add a flag
   only to fill the row. Wait for the answer.
8. Evaluate S1-1 to S1-4, then write the exit record.

<!-- example -->
A runtime row as the owner's decision sets it:

```yaml
hardware: h100_sxm
framework: vllm
version: "<release>"
framework_sha: "<40-hex from git rev-parse in the image>"
image_digest: "sha256:<64-hex index digest>"
flags: {enable_chunked_prefill: true, max_num_batched_tokens: 8192}
```
<!-- /example -->

## Exit criteria

- **S1-1** For each (hardware, framework) the cells use, an owner decision sets a runtime row with
  the framework version, its full 40-hex SHA, the image index digest, and the non-default flags
  or an explicit "none" backed by the flag table.
- **S1-2** A Finding holds the pin table and the flag table behind every runtime row.
- **S1-3** Every GPU and variant that a GPU stage uses has a smoke-serve Finding: it works, or it
  fails and why. A plan with no GPU stages serves nothing.
- **S1-4** Every nightly or other release that existing truth ran on has a caveat Finding, or the
  plan reuses no such truth.

## Approvals

The owner's `decision` that sets the runtime rows (step 7). No approval at exit. A release change
later is another `decision`.

## Outputs

Runtime rows (as decision records), Findings for the pin table, flag table, nightly caveats and
smoke results, and job records. Raw smoke output deleted.

## Hazards

- The smoke serve is the first load of each checkpoint on each GPU. Prewarm slow checkpoints and
  allow a long health timeout on the slowest GPU, as the
  [capture windows](../../aisim-onboard-validate/references/step-capture.md#run-windows) do: a
  cancelled first load costs a queue wait.
- Import images on a CPU node where the route allows it, then check the digest
  ([GPU jobs](../../aisim-onboard/references/gpu-jobs.md#run-each-job)).
