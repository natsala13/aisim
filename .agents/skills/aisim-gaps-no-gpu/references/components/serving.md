<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Serving replay

Reference of [`aisim-gaps-no-gpu`](../../SKILL.md). What AISim predicts here: TTFT and TPOT from
the steps, through scheduling, queueing, the prefix cache, speculative acceptance and the timing
boundary. The checks run as [rung 3](../ladder.md#rung-3-serving-breakdown), under its entry
rule.

## Workload kind

Branch on the workload first, and read its reference alongside this file.

| Workload | What it is | Reference |
|---|---|---|
| Static | a fixed request set at fixed concurrency points, such as InferenceX | [static workloads](../static-workloads.md) |
| Agentic | closed-loop multi-turn sessions, such as AgentX: each request waits on earlier ones of its session | [agentic workloads](../agentic-replay.md) |

## Patterns: which metric and point

| What you see | Likely owner | Next check |
|---|---|---|
| TTFT misses | host cost, then prefix, queue and the prefill step | rung 0 for the point, then the [host fit](../triage-statistics.md#host-fit) and the [prefix and queue deltas](../triage-statistics.md#prefix-and-queue-deltas) |
| TPOT misses | the decode step, then speculative acceptance | rung 0, then [rung 1](../ladder.md#rung-1-step-on-its-own-batches) on the decode steps, then [acceptance](../triage-statistics.md#acceptance) |
| The error rises with concurrency | queueing, admission and capacity | queue deltas by concurrency; replay with the logged KV capacity ([memory](memory.md)) |
| The mean's error is small but the percentiles' error is large | the spread across requests is wrong | split by turn and by prefix hit |
| The percentiles' error is small but the mean's error is large | a few requests dominate the mean | the worst requests, each audited as in rung 0 |
| Replay completed few of the measured requests | coverage | [evidence](evidence.md); for an agentic workload, its [cohorts](../agentic-replay.md#cohorts-and-denominators) |
| Only summary statistics, no per-request rows | nothing can be attributed | ask for per-request rows |

## Patterns: attribution

TTFT and TPOT are attributed separately.

| What you see | Likely cause | Next check |
|---|---|---|
| Missing TTFT grows with input tokens at a host-like cost | tokenization and prefix hashing | [host](host.md) |
| A constant part of TTFT is missing | the request path (GAP-014) | [host](host.md) |
| Replay's reused prefix differs from the measured cached tokens | prefix and KV reuse (GAP-005, GAP-023, GAP-025) | the cache settings, block size and markers below |
| Replay's queue time differs from the measured one | admission and cadence (GAP-006, GAP-026) | the admission checks below |
| Replay's running or waiting requests, or its tokens per interval, differ from the server's while arrivals and settings match | batching and admission (GAP-006) | the batch-composition check below |
| A step error of the same side and sign explains most of the E2E error | the step model owns it | [step](step.md), rung 1 ([side error](../triage-statistics.md#side-error-and-propagation)) |
| Missing TTFT grows with uncached tokens beyond a host-like cost | prefill is under-priced | rung 1 on the prefill steps |
| Nothing above explains it and the step error is unknown | step evidence is missing | name a step capture at the failing point (aisim-gaps-with-gpu): prefill first for TTFT, decode first for TPOT |
| The measured against the predicted accepted length explains most of the TPOT error | speculative acceptance (GAP-022) | the acceptance checks below |
| An input is missing (cached tokens, queue times, accepted lengths) | the attribution is incomplete | name the inputs before attributing |
| Every check ran and none explains it | a recipe or workload mismatch | rung 0 again; then name a controlled experiment with its hypothesis (aisim-gaps-with-gpu) |

## Analysis checks

- **TTFT.** Prefill and the scheduler first: chunking, token and sequence budgets, admission,
  prefill cadence. If the forward timing agrees, inspect queueing and the client and first-response
  boundaries (GAP-014). Compare means with means and tails with tails.
- **Forward agrees but E2E diverges.** Check admission, queueing, prefill cadence, KV and workspace
  capacity, graph memory reservation and recompute.
- **Batch composition.** When the forward timing agrees but serving latency differs, compare how
  replay batched the work with how the server did. Rerun replay with `--capture-telemetry` (offline
  vLLM and SGLang engine replay) and read `telemetry-samples.jsonl`
  ([replay telemetry](../../../../../docs/getting-started/understand-results.md#replay-telemetry)):
  the running and waiting requests per worker and rank (`running_requests` and `waiting_requests`
  in `prefill_scheduler_metrics` and `decode_scheduler_metrics`; an aggregated worker reports in
  the decode fields), and the prefill and output tokens per interval
  (`traffic.committed_prefill_tokens`, `traffic.delivered_output_tokens`). Compare them with the
  truth's step records summed over the same intervals, or with the running and waiting counts in
  the server log, on clocks with a stated origin. Where the step records name each step's
  requests, also compare when each request first ran and when its first token came with
  `first_admit_ms` and `first_token_ms` in `telemetry-requests.jsonl`, on the samples' clock. A
  difference with matching arrivals and settings points at admission, chunking or the token and
  sequence budgets.
- **Settings honored.** Check that replay models every setting the runtime used (batching waits,
  balancing, capacity policy), not only that the configuration parsed: the settings listed as not
  modeled when replay was configured
  ([configure replay](../../../aisim-onboard-validate/references/scoring.md#configure-replay-from-the-servers-resolved-settings))
  are candidates. Never stand in another framework's policy for a missing one.
- **Arrivals.** Beyond [rung 3](../ladder.md#rung-3-serving-breakdown) step 4, compare client
  submission with server admission order on explicit clock origins (GAP-026). An agentic client is
  closed loop: compare its arrivals as
  [visible-response clocks](../agentic-replay.md#visible-response-clocks) says. A static point
  under a concurrency cap is closed loop too: score the closed-loop replay that
  [static workloads](../static-workloads.md#replay-the-same-requests) describes, and read an
  open-loop replay at its measured send times as a diagnostic only.
- **Prefix and cache identity.** The block size and prefix-caching setting of the run; whether the
  workload's cache markers survived configuration loading (GAP-025); speculative cache keys at page
  boundaries (GAP-023); the KV capacity the runtime logged (GAP-005). Agentic turns add the
  [multi-turn prefix cache](../agentic-replay.md#multi-turn-prefix-cache) checks.
- **Speculative acceptance.** Check how the benchmark set acceptance: natural, pinned or forced,
  per request or per batch. A matching mean does not mean matching correlation (GAP-022). Compare
  joint counters before questioning a rate
  ([speculation](../../../../../docs/replay/engine/speculation.md)).
- **Executed work.** Reconcile executed work (for example, verify passes in a trace) with the rounds
  the runtime reports, and keep both populations. Never select a subset of executions to make them
  agree. Distinguish client completion from server cleanup at a duration limit (GAP-021).

## Clears when

Replay with the run's own settings, arrivals and host cost matches the measured per-request stages
(queue, cached tokens, TTFT and TPOT) within their noise, on the means and the percentiles.

## Settling measurements (aisim-gaps-with-gpu)

- A step capture at the failing point, when step evidence is missing.
- Server-side stage timestamps per request (receive, admit, first token), when the truth lacks them.
- A controlled experiment on the one knob a hypothesis names, when the workload cannot vary it.
