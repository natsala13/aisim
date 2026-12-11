<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Sessions and briefs

Use one session per deliverable the owner will review, and subagents for well-defined work inside
a session. The session that runs this skill, the orchestrator, talks to the owner, decides,
dispatches and verifies. It does not write the code.

## Sessions

| Session | Deliverable | Stages | Model | Starts when |
|---|---|---|---|---|
| Orchestrator (`aisim-agentic-campaign-onboard`) | plan, approvals, decisions, reports, close | S0, S7, S8, every approval, the S6 decisions | strongest | at the start |
| Runtime | runtime pin | S1 | mid-tier | after S0 |
| Model and collectors | the main AISim PR (its only writer through S8) | S2 | strongest | after S0; enters S2 when it is next |
| Data, one per GPU generation | data candidates, coverage | S3 or S3f, and the data runs S6 asks for | mid-tier | when S3 or S3f is next |
| Step | step records, baseline | S4 | mid-tier | when S4 is next |
| E2E | host cost, end-to-end records, baseline | S5 | mid-tier | when S5 is next |
| Gap closure | experiments; fixes handed to the main PR writer | S6 ([`aisim-agentic-campaign-gaps`](../../aisim-agentic-campaign-gaps/SKILL.md)) | strongest | after the S4 baseline |

Skip the sessions whose stage is `n/a` or `skipped`.

## Subagents

| Work | Model |
|---|---|
| Read framework source and recipe configs; coverage lookups | cheapest |
| Job monitoring, log triage | mid-tier |
| Collector code | strongest |
| Code review before each push to a PR; review before each owner report; S6 experiment reviews, recorded from the reviewer's own session | strongest, following [REVIEW.md](../../../../REVIEW.md) |

Choose the cheapest model that does the job. Keep the strongest for design, hard debugging and
reviews of risky changes.

## Parallel work

- Stages whose dependencies are met can run at the same time on different clusters. Split each by
  GPU and cluster, then by op family.
- Two writers never touch the same files. Data sessions write data candidates; the model session
  writes the main PR. Records never conflict when each record is its own entry in the log.
- One git worktree per session that writes code. Sessions that share one folder share its working
  tree: commit only your own files, never switch branches and never stash.

## Brief template

```markdown
Goal: <one line>
Campaign: <id>; records at <location> (save each record as you write it, as [where records live](records.md#where-records-live) says). Derive the stage grid first. Decisions to read first: <record ids>
Stage: <S id>, card <file>   Do: <steps>
Done when: exit criteria <ids> pass and the exit record is written; approvals at exit: <kinds>
Blocking decisions (do not act before the answer): <list, or none>
Approvals you will need (request them, then stop and wait): <kinds and subjects>
Session name: <name> (on every record you write; reviews come from another session)
GPU: <this stage's share of the plan>, <gpu_spend approval id>, <per-job cap>; collection route: <skill or instructions from S0>
AISim checkout: <path> at <40-hex>
Report: first line = what you did (stage run, experiment ids, PR link, commit SHA, record ids from command output); then the derived status, blockers, GPU-hours from job records, review status
Before ending: raw files processed into Findings or records and deleted; records saved where every session reads them
```

## Message discipline

- Report first what you did, with full SHAs from command output.
- A session blocked on a decision sends one short question and ends its turn.
- The orchestrator checks a report against the diff, the test output or the evidence before
  relaying it. A subagent's report is a claim, not proof. Before relaying a capture result, it
  reads that capture's provenance against the S1 runtime rows and flag table; before an accuracy
  table goes to the owner, it confirms the review status.
- While sessions run, the orchestrator derives the stage grid and checks each session on a
  schedule, so the campaign keeps moving when reports stop arriving.
- While the owner is away, the orchestrator records rulings that change no value, and grants
  `gpu_spend` only when an owner delegation names it, within its cap and end date. Everything
  owner-only waits. Each ruling cites its Findings and says whether it can be undone; on return
  the owner ratifies or voids it, and work that depended on a voided ruling is done again.
