---
name: aisim-onboard-validate
description: Validates how well AISim predicts one model on chosen GPUs and frameworks with a few runs - reuses public end-to-end results (InferenceX, AgentX) and existing step captures first, otherwise collects a few points, replays them with the AISim engine configured from the server's resolved settings, scores TTFT, TPOT and step MAPE, and writes and checks aisim-eval/v1 records. Use when a supported model with performance data needs an accuracy check (step 5 of aisim-onboard), or to re-check accuracy after a runtime, data or code change. Validation only - a miss goes to aisim-gaps-no-gpu, host CPU overhead is measured by aisim-onboard-cpu-overhead-collect, FPM-route runs follow stage 6 of the FPM guide and are scored and recorded here, and publishing records is aisim-dev-publish-aisim-data.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [aisim, validation, accuracy, replay, eval-record]
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Validate AISim predictions

Step 5 of [`aisim-onboard`](../aisim-onboard/SKILL.md), optional. It checks how well AISim
predicts a model on a GPU and framework with a few runs: it scores the predictions against
measured truth and writes records that others can check. It changes nothing in AISim. A miss
goes to [`aisim-gaps-no-gpu`](../aisim-gaps-no-gpu/SKILL.md); nothing is tuned here.

**If you skip this step**, AISim still predicts with the data it has, but the prediction is
unvalidated for this model, GPU and framework. Say so next to every number you report. A
supported cell runs; that does not make it accurate
([support and accuracy](../../../README.md#support-and-accuracy)).

The rules for every step of [`aisim-onboard`](../aisim-onboard/SKILL.md) apply here. Reading this
skill does not authorize GPU jobs, uploads, pull requests or promotion.

## What you need

| Input | Where it comes from |
| --- | --- |
| Model support | Step 1, [`aisim-onboard-model-code`](../aisim-onboard-model-code/SKILL.md), or a model AISim already supports |
| Performance data | Published op data or FPM profiles, or data collected in step 3 ([`aisim-onboard-op-data-collect`](../aisim-onboard-op-data-collect/SKILL.md)) or on the FPM route. Read unpublished step-3 tables from a locally composed root, as [op data step 8](../aisim-onboard-op-data-collect/SKILL.md#8-verify-that-aisim-consumes-the-data) describes |
| Host CPU overhead (optional) | Step 4, [`aisim-onboard-cpu-overhead-collect`](../aisim-onboard-cpu-overhead-collect/SKILL.md), or published host-cost data that matches the deployment. No default yet: without either, replay prices no host overhead. Read unpublished step-4 host cost through `AISIM_HOST_COST_LOCAL`, or set the replay blocks ([measured CPU overhead](../../../docs/replay/engine/README.md#measured-cpu-overhead)) |
| The plan | What already exists and the chosen route, from [`aisim-onboard`](../aisim-onboard/SKILL.md) |
| Thresholds | The user or an approved plan. Without one, report "measured, no threshold" |
| A launcher, only for new runs | The user's collection skill or instructions, under the [job contract](../aisim-onboard/references/gpu-jobs.md#job-contract) |

Pin every input the replay reads in the record's `data_pins`: published data read at its pinned
revision by the SHA-256 of its pin file, any other file by its own SHA-256
([eval records](references/evaluate.md#steps), step 2).

## Choose the evidence

Take the cheapest option that answers the question. Collect only what no reuse covers.

| Option | GPU | Gives | How |
| --- | --- | --- | --- |
| A current eval record for the exact identity and predictor | No | A reused score | The reuse rules of the [plan](../aisim-onboard/references/plan.md) |
| Public end-to-end results (InferenceX, AgentX points) | No | TTFT and TPOT truth | [Reuse rules](references/scoring.md#reuse-existing-end-to-end-measurements) |
| Existing step captures (published, or earlier held-out ones) | No | Step truth | [Check each capture's provenance](references/step-capture.md#check-provenance-before-scoring) against the target runtime, then score [step MAPE](references/scoring.md#step-mape) |
| A few new end-to-end points | Yes | TTFT and TPOT truth | [Collect a few points](references/scoring.md#collect-a-few-points); AgentX: [AgentX truth](references/agentx-collect.md) |
| New step captures | Yes | Step truth | [Step capture](references/step-capture.md) |
| FPM route | Yes, for the guide's runs | Collection quality and matched serving | Run [stage 6](../../../docs/perf-model/fpm-self-service/implementation.md#6-validate-and-use-the-model) with the validation policy that the [FPM route](../aisim-onboard/SKILL.md#choose-the-route) of `aisim-onboard` describes. Then score and record its serving results here ([scoring](references/scoring.md), [eval records](references/evaluate.md)). The no-GPU rows above apply to the FPM route too |

## Procedure

1. **Freeze the comparison** before you see any score: cells, identities, matched settings and
   thresholds ([scoring](references/scoring.md#freeze-the-comparison)).
2. **Get truth**, cheapest option first. New runs need the user's GPU authorization. Record the
   GPU time of every job from its scheduler record
   ([GPU jobs](../aisim-onboard/references/gpu-jobs.md)).
3. **Configure replay** from the settings the server resolved, not from the requested recipe
   ([replay configuration](references/scoring.md#configure-replay-from-the-servers-resolved-settings)).
4. **Replay** every point with the AISim engine, never `cli_estimate`
   ([the predictor](references/scoring.md#the-predictor)). When host-cost data exists, replay
   without and with it ([host CPU overhead](references/scoring.md#host-cpu-overhead)).
5. **Score** TTFT and TPOT at each point, and step MAPE per phase when step truth exists
   ([scoring](references/scoring.md)).
6. **Write records** (`aisim-eval/v1`) and check each one with `scripts/check_eval_record.py`
   ([eval records](references/evaluate.md)).
7. **Report** each cell (below). Hand a miss to
   [`aisim-gaps-no-gpu`](../aisim-gaps-no-gpu/SKILL.md); for AgentX workloads also read its
   [agentic replay](../aisim-gaps-no-gpu/references/agentic-replay.md) page. Data and records
   leave the machine only through
   [`aisim-dev-publish-aisim-data`](../aisim-dev-publish-aisim-data/SKILL.md), with the user's
   authorization.

## Rules

- **Validation only.** Do not change a constant, a data row, a setting or the workload because of
  a score. A fix is gap work; after it, run this skill again on the same frozen comparison.
- **Held-out truth only.** Data used to calibrate or fit a model is never scored as its accuracy.
  Label such a record diagnostic ([eval records](references/evaluate.md)).
- **Engine replay only** for end-to-end predictions. When replay fails or does not support a
  point, report that outcome; never fall back to an analytical estimate
  ([the predictor](references/scoring.md#the-predictor)).
- **Count everything.** Unavailable predictions, invalid measurements and exclusions stay next to
  each score. They are never zero and never dropped.

## References

| File | Holds |
| --- | --- |
| [scoring.md](references/scoring.md) | What to compare, replay configuration, host cost, step MAPE, TTFT and TPOT |
| [step-capture.md](references/step-capture.md) | Capturing serving steps: windows, hazards, provenance, pinned scorer |
| [agentx-collect.md](references/agentx-collect.md) | Self-collected AgentX truth with serving-feature evidence |
| [evaluate.md](references/evaluate.md) | Writing, storing and checking `aisim-eval/v1` records |
| [record-fields.md](references/record-fields.md) | Where each answer to the [benchmark guidelines](../../../docs/perf-model/collector/README.md#benchmark-guidelines) is stored |
| `scripts/check_eval_record.py` | Checks one stored record; can recompute, verify and attest it |

Run scripts from the repository root with an interpreter that imports this checkout's
`aisim_core`, for example `python/aisim/.venv/bin/python`.

## Report

Per cell:

- the truth: reused (source, identity and hashes) or collected (job IDs, GPU time and its
  authority);
- where the replay configuration came from, and each setting replay does not model;
- whether host cost was priced, and its source;
- each score with its statistic, held-out set, `n_scored / n_total`, coverage, exclusions, code
  version and data pins;
- the threshold, or "measured, no threshold";
- record IDs and tier;
- each unscored layer as an evidence gap, and the next action.
