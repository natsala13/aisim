<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Lessons from earlier campaigns

Read before S1. Each row says what went wrong, what it cost, and the rule or exit criterion that
now prevents it. The "what happened" column is an example from one campaign; the "now" column is
generic. S8 adds rows from each new campaign's Findings.

<!-- example -->
| # | What happened | Cost | Now |
|---|---|---|---|
| 1 | Recipe environment flags leaked into step captures: two flags existed in the pinned release and were active on three cells. A metadata field was read as the image, so a "nightly image" premise went to the owner | Two experiments scored on the wrong cells; a large recapture approved on a wrong premise, later narrowed | The S1 flag table; S4-3 (capture provenance); read provenance, not metadata, before asking for `gpu_spend` |
| 2 | Interim worst-step numbers were relayed as if they were means | The owner saw the wrong size of gap | Label every number as [`aisim-onboard`](../../aisim-onboard/SKILL.md#rules-for-every-step) says; reports quote derived verdicts |
| 3 | A fitted overlap term was folded into the main PR before the owner's "measure it" ruling arrived | Rework; a fitted constant briefly in the PR | [Pending-ruling markers](conventions.md#pending-rulings); one Finding per constant, checked by the reviewer |
| 4 | A step table went to the owner while the last review was still running; the review then refuted one premise | An approved report had to be corrected | Review before the decision; S7-4: no report while an included experiment is unreviewed |
| 5 | A wrong full SHA was reported with a correct short prefix | A silent pin error, caught by chance | Copy full SHAs from command output; S2-1 reads the head from the API |
| 6 | A full-trace capture hung the serving scheduler in half the tries; reruns changed the workload shape | GPU-hours and comparability | The [capture hazards](../../aisim-onboard-validate/references/step-capture.md#capture-hazards): quiesced-start windows, a light timer calibrated against a full trace, a stop rule per cell |
| 7 | A first check used a reference with a different KV path and wider bins | A failed check and a re-run | A [rule written before any job](../../aisim-gaps-with-gpu/references/experiments.md#2-write-the-rule-before-any-job), with a like-for-like reference |
| 8 | A catalog edit changed the SHA-256 but not the byte size; validating one category directory does not check the catalog | A failed load after a publish | Dataset validation and catalog build after each write batch (S3-3) |
| 9 | The collector exited 0 with failed cases; the scheduler showed the job as completed | Failed runs looked successful | S2-3: one smoke command that fails on any failed case or on a kept count that differs from the plan |
| 10 | The main PR pinned a data revision that never reached the dataset's main branch | The PR could not merge | No dataset commits during the campaign; the pins change only after publishing and the download check (S8-3, S8-4) |
| 11 | An unredacted fixture reached commit history before a squash | Internal strings in a public repository's history | Scrub before the first commit to a public repository (S8) |
| 12 | The framework fused two input projections below a token threshold; AISim priced them separately | An over-price at TP above 1 | Check framework fusion at the real token counts before pricing ops |
| 13 | Two open PRs added the same model identity | A decision for the owner | Agree who owns the identity; land the first PR first |
| 14 | Server errors and warnings were not recorded until the owner asked | Lost feedback on cluster problems | Record each as a Finding when seen; record every job |
| 15 | A GPU system held four GPUs for a one-GPU server | Idle looked like waste | Budget the GPUs the scheduler bills |
| 16 | The workload client rejected a window under its minimum; a model load was lost | Minutes and a queue wait | Respect the client's minimum window per tier |
| 17 | Experiment status, budgets and extensions lived in prose; many experiments resolved to no status | Owner questions at every status read | Typed experiment records; budgets derived from records; extensions are owner decisions |
| 18 | Raw evidence piled up locally with no manifest | Nothing reusable without reading it all again | The [raw-file rule](records.md#raw-files-and-findings); S8 settles every file entry |
<!-- /example -->

## How to use this list

- When a stage starts, scan the rows for that stage and apply the rule before the first GPU job.
- When something new goes wrong, record it as a Finding on the stage run. At S8 it becomes a row
  here, through the close-out knowledge PR: the "what happened" column stays inside the example
  block, the "now" column is generic, and both are scrubbed like any public text.
