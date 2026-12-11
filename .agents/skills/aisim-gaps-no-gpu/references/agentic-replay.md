<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Agentic workloads

Reference of [`aisim-gaps-no-gpu`](../SKILL.md). An agentic workload is a set of closed-loop,
multi-turn agent sessions, such as AgentX. Each request waits on earlier requests of its session,
so the timing of each run decides which requests it issues and which finish. Read this file with
the [serving component](components/serving.md); a fixed request set follows
[static workloads](static-workloads.md) instead.

The general method applies unchanged: the [ladder](ladder.md), the
[triage statistics](triage-statistics.md), the [claims rules](../SKILL.md#claims) and the
[scoring rules](../../aisim-onboard-validate/references/scoring.md) of `aisim-onboard-validate`.
This file adds only what differs for agentic runs. Its checks are investigation branches, not
claims that every backend has the same bottleneck. No latency coefficient, matching window,
capture cap or threshold from an earlier investigation is a default: check the behavior at your
pins.

## Entrypoints

| Entrypoint | What it gives the analysis |
|---|---|
| `aisim predict --stack engine -c <config> --capture-per-request --format json --output-dir <dir>` | `requests.jsonl`, one record per request: `agentic` identity (`request_id`, `play_id`, `conversation_id`, `lane_id`), `agentic_phase` in a warmed run, `terminal_status`, `routing_history`, reuse fields and timestamps. With warmup it holds profile requests only, timed from the barrier ([agentic results](../../../../docs/replay/workloads.md#agentic-results)). Check `aisim predict --help` at your checkout |
| `--capture-telemetry` on the same command | every phase (`primer`, `warmup`, `profile`) on one absolute clock, with scheduler and cache samples and lifecycle events ([replay telemetry](../../../../docs/getting-started/understand-results.md#replay-telemetry)) |
| [Continuous profiles](../../../../docs/replay/agentic/continuous-profiles.md) | lane recycling, idle caps, the admission deadline, response grace, cancellation drain, and the observed request interval that throughput uses |
| [Warmup](../../../../docs/replay/agentic/warmup.md) | primer and warmup requests, the barrier, the profile clock and the warmup policies |
| [`qualify_agentx_replay.py`](../../../../scripts/prediction_regression/qualify_agentx_replay.py) | replays one published Weka play (or `--trace <file>`) on one lane, aggregated, from turn zero, with fixed 1 ms steps on vLLM and SGLang, and checks completion, repeatability, CLI parity and Weka against Agentic Mooncake v2. Its result is `functional_only`: it checks execution semantics, not GPU accuracy. It builds a native helper with `cargo` |

`wall_time_ms` in a report is the simulator's host time for the whole run, not simulated latency.

## Where to look first

| What you see | Question | Section |
|---|---|---|
| A step regime misses at the shapes the run actually had | Is the step estimator wrong there? | [steps](#steps-of-an-agentic-run) |
| The gap sits between dispatch, admission, GPU passes and the visible response | Is frontend, queueing or output work missing, rather than GPU time? | [visible-response clocks](#visible-response-clocks) |
| A few short-output or tail requests carry the mean difference | Does a small population dominate the mean? | [cohorts](#cohorts-and-denominators) |
| A coverage error, or requests admitted at the same instant | Did artificial batching create a query outside the measured domain? | [equal-time ties](#equal-time-arrival-ties) |
| Cached tokens, recomputed work or cache events disagree | Is work reused or recomputed differently, and what stays unidentified? | [prefix cache](#multi-turn-prefix-cache), [FPM records](#fpm-records-without-request-ids) |

## Audit the agentic run

The [truth audit](ladder.md#rung-0-truth-audit) needs these facts too. The same seed or model name
alone does not make two runs the same experiment.

- **Client.** The load generator, its version and its source commit or build, and replay's
  `traffic.source.client`: `agentx` follows the AgentX client
  ([Weka client](../../../../docs/replay/workloads.md#weka-client)). A fork can report another
  version than its upstream, so a version string alone does not identify the executor. Compare
  with a live run only when the executors match
  ([behavioral reference](../../../../docs/replay/agentic/continuous-profiles.md#behavioral-reference)).
- **Starting state.** The lane count, the seed, the initial cuts and the corpus cursor. AISim's
  snapshot sampler differs from the reference's: replay must import the reference's cuts and
  cursor, and a re-sampled seed is another workload
  ([snapshot](../../../../docs/replay/workloads.md#agentic-snapshot)).
- **Timing.** The warmup policy, profile duration, idle caps, response grace and cancellation
  drain, on both sides
  ([agentic load controls](../../../../docs/replay/workloads.md#agentic-load-controls)), and the
  nested timestamp basis replay chose (`weka_nested_timestamp_basis`;
  [trace formats](../../../../docs/replay/workloads.md#trace-format-compatibility)).
- **Prompt rendering.** The chat-template token counts and the frontend version
  ([chat template](../../../../docs/replay/workloads.md#weka-chat-template)). Measure the counts
  with the chat template and tokenizer of the model revision the server loaded. AISim's Python
  environment has `jinja2` but not `tokenizers` or `transformers`: install them in a separate
  environment, never in the checkout's, which must keep reproducing the prediction. Template-only
  counts can still differ from the client's own rendering: after setting them, compare replay's
  `input_length` in `requests.jsonl` with the truth's input tokens per request, and report what
  remains.

How replay takes these settings is in
[configure replay](../../aisim-onboard-validate/references/scoring.md#configure-replay-from-the-servers-resolved-settings).
Then qualify both runs before reading a number:

- Preparation and profile completed on both sides. A failed replay preparation stops `predict`
  ([the barrier](../../../../docs/replay/agentic/warmup.md#the-barrier)).
- Every expected rank appears in the step records, and every gap or counter reset in the FPM
  stream is explained.
- Every request the client issued has a terminal record or a counted reason.
- `server_unsettled` alone is not a replay failure: read it with the client terminals, the
  lifecycle cleanup and the profile deadlines (GAP-021;
  [lanes and virtual time](../../../../docs/replay/agentic/continuous-profiles.md#lanes-and-virtual-time)).

## Cohorts and denominators

In a closed loop the two cohorts differ: a faster or slower response changes which turns are
issued and which finish before the deadline. Keep each side's complete cohort.

- The acceptance statistic, its population and its truth basis are fixed before any score
  ([freeze the comparison](../../aisim-onboard-validate/references/scoring.md#freeze-the-comparison)).
  The AgentX metrics use uniquely matched requests
  ([accuracy and accounting](../../../../pages/e2e-accuracy/README.md#accuracy-and-accounting)).
  Read both complete cohorts beside the matched pairs: the pairs leave out every request that
  only one side issued or finished, so they never replace either cohort in the analysis.
- State the matching criteria. Count every status the scorer assigns (matched, failed, cancelled,
  missing, ambiguous, output length mismatched) and every prediction that no measured request
  matches. Pair by identity ([paired rows](triage-statistics.md#inputs-paired-rows)), and never
  merge a source request key that occurs twice on one side.
- For a group's share of the mean gap, divide its latency sum by the **original** sample count of
  each side:

  `gap = sum(GPU latencies) / N_GPU - sum(replay latencies) / N_replay`

  Split both sums into matched groups and into GPU-only and replay-only groups, so that the parts
  add up to the whole gap. A mean over the easy-to-match requests can hide the slowest ones.
- TTFT and TPOT have their own populations and denominators. A one-token request has a TTFT and no
  TPOT; a success without output counts, with no latency invented for it.
- In request TPOT, a long prefill delay divided by a small `output tokens - 1` can dominate the
  mean error. Group by output length, input length, phase and source turn. Look for an exact event
  witness: another request's first token at the target's last token, mixed-prefill work,
  readmissions (`readmission_count`) or output batching.
- Recompute the statistics from the exported per-request rows, unrounded, and check them and
  their counts against the report. Keep official exports unchanged; compute any extra quantile in a
  separate file, with the same estimator
  ([reconcile metrics](../../aisim-onboard-validate/references/scoring.md#reconcile-metrics-before-computing-errors)).
- Throughput over the observed span of successful requests differs from throughput over a fixed
  admission or grace window. Replay reports the observed span
  ([results and limits](../../../../docs/replay/agentic/continuous-profiles.md#results-and-limits)):
  state which one each side reports.

## Phase populations

- Delimit the primer, warmup, profile and grace populations on both sides, and name the
  population of every number. A step capture that spans the whole run mixes them: its averages
  are not comparable with profile-only request metrics. The SGLang shard builder splits a capture
  into warm-up and profiling shards
  ([step capture tools](../../aisim-onboard-validate/references/step-capture.md#tools-in-this-checkout)).
- Phase membership comes from each side's own records: the truth's phase per request, and
  replay's `agentic_phase` and preparation ledger. Never move a request between phases after
  seeing its latency.
- `requests.jsonl` of a warmed run starts at the barrier; telemetry uses the absolute clock.
  Align them with the recorded `profile_start_ms`.
- Responses received during the response grace belong to the measured cohort. Requests cancelled
  at its end are counted, not scored
  ([continuous profiles](../../../../docs/replay/agentic/continuous-profiles.md)).

## Visible-response clocks

Use this order as a map, then find each event in the backend's own records:

```text
client dispatch -> input processing -> engine admission -> GPU passes -> output processing -> visible response
```

- TTFT runs from the request's dispatch to the reference client's first **visible** response
  event, and TPOT between its first and last visible response events, as its pinned source
  defines them
  ([behavioral reference](../../../../docs/replay/agentic/continuous-profiles.md#behavioral-reference)).
  The TPOT definition and the percentiles follow
  [reconcile metrics](../../aisim-onboard-validate/references/scoring.md#reconcile-metrics-before-computing-errors).
- Transport reads, SSE messages, visible content responses and generated tokens are different
  counts. A short visible span alone does not show that a reasoning parser suppressed output.
- HTTP headers can reach the client before the engine has the request. An FPM listener's receipt
  time follows publication: it is not a GPU completion time. Cross-process clock alignment and
  publication delay stay uncertainties.
- In replay, a token's time is when the engine returns the outputs of the pass that produced it:
  at the pass end, or later with vLLM `scheduler.launch` (once the next pass is launched;
  [vLLM pass launch](../../../../docs/replay/engine/workers.md#vllm-pass-launch)) or SGLang
  `host_loop` (when the next loop iteration observes them;
  [SGLang host loop](../../../../docs/replay/engine/workers.md#sglang-host-loop-frontend-and-vision)).
  With `engine.detokenization` it is the client's receipt
  ([response detokenization](../../../../docs/replay/engine/README.md#detokenization)). A
  continuous profile rejects `engine.detokenization`
  ([deployment fields](../../../../docs/replay/engine/README.md#deployment-fields)), so its replay
  prices nothing between the engine and the visible response. Telemetry samples count a
  completion when the engine finishes, before the client receives it.
- A request that depends on others in its play starts when they are dispatched or complete, plus
  the recorded delay. Some configurations also hold it to its authored offset, and a continuous
  profile's idle caps shorten long waits
  ([lanes](../../../../docs/replay/workloads.md#agentic-lanes)). A different arrival can come from
  an earlier response's latency: compare each turn's delay after its predecessor before comparing
  absolute arrival times.
- GPU decode can continue while the frontend processes a request's first output, so a late first
  visible token can shrink client TPOT (GAP-024). Read it from the order of events; never subtract
  a constant from TPOT.
- An additive split of TTFT into stages is arithmetic, not proof that a residual is one CPU
  operation.
- A TTFT residual that grows with prompt length can sit after the engine: a tokenizer's streaming
  decoder can decode the whole prompt at the first generated token, even when its constructor is
  cheap. Check the loaded tokenizer binary, its backend and its special-token policy. A reasoning
  parser and the detokenizer are different paths: find the one the measured request used. The
  input-token slope of the [host fit](triage-statistics.md#host-fit) alone does not place the cost
  before the engine.
- A CPU-only probe of that tokenizer can separate construction, the first step and later steps.
  Its slope is not the serving CPU's slope ([transfer](../SKILL.md#claims)).

## Multi-turn prefix cache

Agentic turns resend their history, so most of each prompt can be cached. Start from the
[prefix delta](triage-statistics.md#prefix-and-queue-deltas) and the cache identity checks of the
[serving component](components/serving.md#analysis-checks). Before calling a difference a cache
implementation bug, compare:

- the requests that came before, primer and warmup history included;
- play, conversation and lane identity, and the idle gaps between turns;
- how a fork, spawn or reset starts a stream, and any cache-bust namespace or marker (GAP-025).
  Replay gives every new play a fresh cache identity, even when a source play repeats
  ([snapshot](../../../../docs/replay/workloads.md#agentic-snapshot));
- placement: replay places requests round-robin across workers and attention-DP ranks by
  default, so one conversation's turns can reach different prefix caches;
  `scheduler.session_affinity` keeps a session on one rank
  ([session affinity](../../../../docs/replay/engine/workers.md#session-affinity)). Compare
  `routing_history` per request with the runtime's routing.

Then read the evidence:

- Equal source hashes or a shared marker do not prove identical rendered prompts. Replay builds a
  prompt from the trace's hash blocks, the client's message cuts and the chat-template token
  counts ([chat template](../../../../docs/replay/workloads.md#weka-chat-template)). Keep trace
  blocks, runtime KV blocks and rendered token IDs apart, template and control tokens and rounding
  to whole blocks included.
- An FPM record's past KV (`past_kv_lengths`) holds the request's cache hit **and** its earlier
  prefill chunks
  ([per-request fields](../../../../docs/perf-model/fpm_ml/learned-forward-pass-model.md#per-request-fields)):
  it is not a cache-hit measurement. Compare replay's `first_admission_reused_input_tokens` with
  the runtime's own cached-token count where the truth recorded it; otherwise keep the hit
  unknown.
- An enabled prefix cache does not prove reuse
  ([observed use](../../aisim-onboard-validate/references/agentx-collect.md#keep-configured-state-and-observed-use-separate)).
  Zero preemptions and low active KV use do not rule out eviction of inactive cached blocks.
- When rendering differences and eviction still cannot be told apart, the settling evidence is
  wire-token prefix hashes and cache events from the serving run.

## FPM records without request IDs

Stock FPM records carry a counter per rank (`counter_id`), batch aggregates and, with the hooks,
per-request length lists, but no request IDs
([FPM records](../../../../docs/perf-model/fpm_ml/design.md#2-data-what-a-training-record-is)).
Joining them to requests is inference. Whether step identity can be rebuilt at all follows the
reconstruction rule of [step MAPE](../../aisim-onboard-validate/references/scoring.md#step-mape).

- Prefer real request IDs and native iteration IDs. Without them, keep every inferred association
  apart from measurement, and label it inferred.
- A unique final-length match inside the request's eligibility window is stronger than the
  nearest timestamp, but can still be a coincidental intermediate chunk. List the competing
  requests, and allow for clock and publication uncertainty.
- With attention DP, find out whether an iteration counter is global or per rank. Dynamo assigns
  `counter_id` per rank and advances it on idle heartbeats, so it cannot join ranks
  ([train](../../../../docs/perf-model/fpm_ml/learned-forward-pass-model.md#2-train)). Keep known
  idle or dummy paths apart from missing records.
- Listener receipt times alone do not prove that records of several ranks belong to one
  iteration. Never invent a universal matching window in milliseconds.
- A batch with several prefills can have a unique eligible sum of request lengths: keep every
  candidate combination.
- A continuous chain of single prefills, where the next past KV equals the past KV plus the chunk
  `P`, followed by a constrained joint endpoint, can bound recomputed work. It never licenses
  splitting the GPU time or the final batch's `P` equally across requests. State the assumptions
  that conservation needs, and keep counter continuity and request lifetimes as evidence.

## Equal-time arrival ties

- Replay admits requests that become ready at the same virtual time in a stable order
  ([same-timestamp admission](../../../../docs/replay/workloads.md#same-timestamp-admission)).
  Without `engine.tokenization`, they reach the engine together and can share one prefill batch,
  even when the server's input processing separates them
  ([request tokenization](../../../../docs/replay/engine/README.md#tokenization)).
- Check the deterministic source and dispatch order, and how each queue treats an exact tie. A
  term that excludes every equal-time peer but counts the same peer at `t + epsilon` has a
  discontinuity. A stable enqueue order does not prove that the runtime completes requests in
  order.
- Before reading an FPM coverage error as missing data, examine the batch that triggered it
  ([coverage](components/fpm.md#analysis-checks)). An artificial equal-time batch can query
  outside the measured domain, and correct batching removes that query. Read which extrapolation,
  if any, the selected estimator allows at that coordinate: explaining one kind of out-of-domain
  query does not cover another, such as upper KV or decode.

## Steps of an agentic run

[Rung 1](ladder.md#rung-1-step-on-its-own-batches) prices each measured step at the shapes it
ran. Agentic steps add these points:

- Keep request-end latency apart from step latency.
- Agentic prefill runs chunks on long cached history. Batch sums hide ragged per-request shapes
  or a different graph regime: price with the per-request lists where the capture has them, and
  state the limit where it does not.
- Decode steps far outnumber prefill and mixed steps. When you sample decode steps, keep the
  stratum weights for any overall bias, and keep every rare prefill and mixed step where
  practical. Keep the mean of relative errors, the relative error of means and absolute errors
  apart.
- The nominal work `P + (draft_count + 1) * decode_requests` can point at a graph-size cliff, but
  padding, mode and the actual per-request schedule decide which graph ran
  ([graph alignment](components/step.md#graph-alignment)).
- For a speculative step, find out whether its acceptance length includes the bonus token
  ([acceptance](triage-statistics.md#acceptance)), and whether its lengths describe inputs,
  committed outputs or a later asynchronous step. A check of one speculative method does not
  cover another.
- Count measured, interpolated, extrapolated and unsupported lookups apart
  ([coverage](components/fpm.md#analysis-checks)). An unsupported lookup is not a fast step:
  never give it zero time
  ([step MAPE](../../aisim-onboard-validate/references/scoring.md#step-mape)).
- When comparing two estimators, such as interpolation and regression, keep the data and the
  coverage policy fixed, and read local residuals before aggregate accuracy: systematic
  overprediction of prefill or mixed steps can hide other missing work.

## Report

Add to the [gap report](gap-report.md):

- the mean, p50, p90 and the tails that matter, throughput, both complete cohorts, the matched
  subset, coverage and cleanup (cancelled requests and unsettled server work; for a GPU run, its
  terminal state and process cleanup, read apart), even when acceptance uses means only;
- support excursions, overlap between the workload a model was fitted on and the one scored, and
  every unresolved association;
- separately: contract acceptance, local FPM fit, tail agreement, workload and cache fidelity,
  and whether the validation is independent.

A pass on the requested means is not a claim of tail, per-request or cache parity. When the means
pass but the tails or a cache-work witness disagree, report the pass narrowly and keep the
contradicting evidence. Errors can compensate: an overestimated GPU time can hide excess cache
reuse or missing CPU work ([agreement](../SKILL.md#claims)). The best aggregate estimator is not
proof of the mechanism. Keep each replay in its own output directory: `--overwrite` replaces an
earlier run's outputs.

## Settling measurements (aisim-gaps-with-gpu)

- Wire-token prefix hashes and cache events, when rendering and eviction cannot be told apart.
- Native request and iteration IDs in the step records, when an association stays ambiguous.
- Server-side stage times and client receipt times per request, when the truth lacks a
  visible-response boundary.
- Host costs measured on the serving CPU, when only a local probe's slope exists.
