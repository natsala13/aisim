<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# S0 Plan

Turns a request ("onboard model X on GPUs Y with framework Z", or "close the gaps of these
records") into a plan the owner ratifies with one `plan` approval. Card shape and the loop around
it: [the stage loop](../SKILL.md#the-stage-loop).

## Inputs

- Required: a Hugging Face model ID (or a local config), target GPUs, framework and version.
- Optional: the route per cell, existing truth (end-to-end measurements), a GPU-hour plan,
  workload kinds.
- The published AISim data at the sources the plan will pin, and any earlier campaign on the same
  or a sibling model: their data, records and causes are reuse candidates.
- Skip when: the plan exists, meets S0-1 to S0-3, and its `plan` approval is granted on the
  current digest.

## Steps

1. **Start the campaign.** Choose its id ([names](conventions.md#names)), set up the records in
   the private location the owner names ([records](records.md#where-records-live)) and write the
   S0 enter record.
2. **Resolve the target from source metadata before asking**: the model, the serving recipe per
   GPU and the cells, as
   [resolve the target](../../aisim-onboard/references/plan.md#resolve-the-target) says. The
   runtime itself is pinned in S1.
3. **Ask the collection-route questions** of
   [GPU jobs](../../aisim-onboard/references/gpu-jobs.md#collection-route) once, in one message.
   A campaign adds:
   - Results stay in campaign storage until S8. Ask which dataset repositories the owner will
     publish to at S8, and whether benchmark outputs may leave the machine.
   - Steps the user writes down because no collection skill exists become a Finding on the S0
     run.
   - With no route, the plan has no GPU stages: it reuses published data and truth only, says so,
     and the owner decides at the `plan` approval. S1 then sets the runtime rows from the reused
     data's provenance and serves nothing ([S1-3](stage-1-runtime.md#exit-criteria)).
4. **Choose the route per cell** (`op` or `fpm`) with the
   [route table](../../aisim-onboard/SKILL.md#choose-the-route), and record why.
5. **Find what already exists** and decide reuse, as
   [find what exists](../../aisim-onboard/references/plan.md#find-what-exists) and
   [decide reuse](../../aisim-onboard/references/plan.md#decide-reuse) say, at the sources the plan
   proposes. Record the catalog rows as coverage rows ([records](records.md#coverage-rows)) and
   list each reused source with its full revision. Earlier campaigns' records and causes are reuse
   candidates too. Downloading the catalog needs network access; if the download fails, say so in
   the plan. The catalog query of S0-3 and each source's full revision must still resolve, offline
   if need be, for example from a catalog already on disk at the proposed revision. If either
   cannot, S0-2 or S0-3 cannot pass: block S0, say what is unreachable and tell the user. Never
   fabricate a revision or a query result. A cell with no catalog rows starts its coverage plan
   from scratch at S2 (route `op`) or S3f (route `fpm`).
6. **Draft the plan** ([plan contents](#plan-contents)). Mark every value `proposed` and cite its
   source: the user's request, or an earlier campaign's approved value. When nobody gave a value,
   ask the owner for it; never invent a pass line, a budget or a check value.
7. **List each cell's phases** as
   [step capture](../../aisim-onboard-validate/references/step-capture.md#plan-the-capture) says:
   only the phases the deployment schedules. A listed phase with no records reads `missing`; an
   unlisted phase is not missing data. If you cannot establish which phases a framework and
   speculative mode schedule, ask, or scope those cells out. Never guess phases.
8. **Estimate GPU-hours** per stage and GPU, with a per-job cap, as
   [estimate GPU-hours](../../aisim-onboard/references/plan.md#estimate-gpu-hours) says. The split
   covers every stage that uses GPUs: S1 smoke serve, S2 collector smoke, S3 or S3f collection, S4
   capture, S5 truth and host cost, and a reserve for S6. Its sum is the plan's total GPU-hour
   budget. GPU work within a stage's share needs no further approval; anything beyond it asks for
   `gpu_spend`.
9. **Scope out** what the campaign does not cover (frameworks, GPUs, modalities, routes, worker
   roles) and say why. A scope reduction after S0 is an owner `decision`.
10. **Sessions.** Split the stages into sessions and write each brief ([sessions](sessions.md)).
11. **Write the plan file** and take its SHA-256.
12. Evaluate S0-1 to S0-3, then write the exit record. Its digest covers the plan's SHA-256.
13. **Request `plan`** on the exit digest: "Approve the plan (file and SHA-256): cells, gates,
    budgets, check values, sources, storage, collection route, scope?" Wait. The grant ratifies
    every `proposed` value at once. No later stage enters while a value is still `proposed`.

## Plan contents

| Field | Holds |
|---|---|
| Campaign | id and one-line goal |
| Models | Hugging Face ID and full revision per precision; draft or speculative checkpoint; tokenizer revision |
| Cells | one per (hardware, framework, version, precision, parallelism, deployment): a stable id, the route, what it expects (step results, end-to-end results or both), the phases it serves, its end-to-end points (workload kind, benchmark, concurrency, label), its required features, and for an end-to-end-only cell the cell it borrows step results from |
| Code paths | per route, the AISim prediction paths whose records the campaign writes and scores, by the name each record carries in `prediction.code_path` ([evaluate](../../aisim-onboard-validate/references/evaluate.md#steps)); where a record writer sets that name, use its value |
| Gates | id, metric (step MAPE per phase, or an end-to-end statistic of TTFT or TPOT), the phases or truth metric it scores, its pass line, and the margin within which a result counts as a close call |
| Check values | minimum usable fraction of truth requests per point; minimum scored fraction of steps and minimum case count per (cell, phase); the limits of a reuse spot-check; the non-regression tolerance S6 experiments use |
| Budgets | attempts per target for S6, and the free reworks per attempt; GPU-hours in total and per job |
| GPU split | GPU-hours per stage and GPU |
| Sources | each dataset repository at a full 40-hex revision |
| Storage | the dedicated directory for bulk files; it exists when the plan is written; set once |
| Records location | the private repository or directory the owner names for the records, plan, rule files, reports and briefs; never the public AISim repository, a public dataset or `docs/` ([records](records.md#where-records-live)) |
| Collection route | the skill or instructions that run GPU jobs, how GPU time is read, where results may go, and the limits |
| Reused sources | each published dataset, earlier campaign or truth source the plan reuses, with its revision |
| Scope out | what is not covered, and why |
| Pull requests | the AISim PRs the campaign will open as drafts: the main PR, any separate tooling PR, and the close-out knowledge PR of S8 |
| Sessions | name, role and stages of each session |

Every value cites its source. A value that differs from an earlier campaign's approved value says
why.

The example below shows the shape only. Take every value from the resolved target, the user or the
owner; never copy a number, name or path from it.

<!-- example -->
One cell and one gate, with placeholders where the owner supplies values:

```yaml
cells:
  - id: h100-bf16-vllm-tp2
    hardware: h100_sxm
    framework: {name: vllm, version: "<release>"}
    precision: {weights: bfloat16}
    parallelism: {tp: 2}
    deployment: aggregated
    route: fpm
    expects: [step, e2e]
    phases: [prefill, decode, mixed]
    features: [chunked_prefill, cuda_graph]
    points:
      - {label: c8, workload_kind: single_turn, benchmark: "<id>", concurrency: 8}
gates:
  - id: step_decode
    metric: step_mape
    phases: [decode]
    pass_line: "<from the owner>"
    status: proposed
    source: "<the user's request, or an earlier campaign's approved value>"
```
<!-- /example -->

## Exit criteria

- **S0-1** The plan names at least one cell, and every cell has an id, a route, what it expects,
  the phases it serves when it expects step results, its end-to-end points when it expects
  end-to-end results, and its required features.
- **S0-2** Every plan field above is present; every value is marked `proposed` with its source;
  every source and reused dataset is pinned at a full 40-hex revision; the storage directory
  exists.
- **S0-3** The coverage catalog was queried for every model at the proposed sources, and its rows
  are recorded as coverage rows.

## Approvals

Owner `plan` at exit, on the exit digest. Gates are agreed before anyone sees a score: no scoring
and no GPU job before the grant.

## Outputs

The plan file and its `plan` approval, coverage rows from the catalog, the session briefs, and the
S0 stage records. The status shown to the owner is derived from the records
([talking to the owner](conventions.md#talking-to-the-owner)); do not keep a second status by
hand.
