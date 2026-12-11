<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Static workloads

Reference of [`aisim-gaps-no-gpu`](../SKILL.md). A static workload is a fixed request set run at
fixed concurrency points, such as InferenceX's single-turn benchmarks: random prompts with a
nominal input and output length, and one latency curve per deployment. Read this file with the
[serving component](components/serving.md); closed-loop agent sessions follow
[agentic workloads](agentic-replay.md) instead.

The general method applies unchanged: the [ladder](ladder.md), the
[triage statistics](triage-statistics.md), the [cause catalog](gap-causes.md), the
[gap report](gap-report.md) and the
[scoring rules](../../aisim-onboard-validate/references/scoring.md) of `aisim-onboard-validate`.
This file adds only what differs for static benchmarks. Like the skill, it spends no GPU time.

## What the truth holds

| Truth | Holds | Lets you compute |
|---|---|---|
| Published point statistics, such as InferenceX results imported by `python/aisim/src/aisim_core/data/infx_ingest.py` and read through `aisim_core.data.e2e.load_e2e` | per concurrency point: the mean, median, p90 and other reported statistics of TTFT, TPOT, ITL and E2E latency; throughput per GPU; the nominal input and output lengths; the image | per-point errors, the latency-versus-load curve, and the mean against the percentiles ([E2E shape](triage-statistics.md#e2e-shape)); no per-request statistic |
| Runs with per-request rows, such as your own AIPerf runs ([requests table](../../../../docs/reference/e2e-schema.md#requests-aisim-e2e-requestsv1)) | per request: status, input, output and cached tokens, TTFT, TPOT and queue time, where recorded | the E2E [triage statistics](triage-statistics.md#inputs-paired-rows) from the fields recorded: the host fit, the prefix and queue deltas and the E2E shape. Step statistics need step records, and acceptance needs accepted lengths from them or the server log |

- The importer stores latencies in milliseconds; InferenceX reports seconds. A snapshot read
  through `load_e2e` needs no second conversion.
- An InferenceX snapshot keeps the image, but not the framework version, the model revision or the
  attention-DP degree; it lists them as evidence gaps. Read them from the server log at
  [rung 0](ladder.md#rung-0-truth-audit).
- With point statistics only, name the client output or the server log that would hold
  per-request rows as an evidence gap.

## Audit the static run

The [truth audit](ladder.md#rung-0-truth-audit) needs these facts too, for every concurrency
point. The
[benchmark guidelines](../../../../docs/perf-model/collector/README.md#benchmark-guidelines) ask
every run for its warmup and cache policy.

- **Recipe.** The recipe at the revision that produced the result, not today's: the benchmark
  workflow's head commit, and the launch command the job rendered and ran. A recorded workflow
  head can differ from the checkout that ran (GAP-015).
- **Effective settings.** The recipe's values are requests. Configure replay from what the server
  resolved for each point, as
  [configure replay](../../aisim-onboard-validate/references/scoring.md#configure-replay-from-the-servers-resolved-settings)
  says. A default can depend on the GPU (GAP-002), and the compute precision can differ from the
  checkpoint's (GAP-001).
- **One run per curve.** Compare the points of a curve only when one run and one image produced
  them. The accuracy campaign's `select_points` (`scripts/e2e_accuracy/run_e2e_accuracy.py`)
  never splices a curve across runs or images.
- **Published accuracy points.** A point labelled `configuration_quality: estimated` was replayed
  with assumed values for settings its evidence lacked
  ([measurement and prediction policy](../../../../pages/e2e-accuracy/README.md#measurement-and-prediction-policy)).
  Resolve them from the run's own logs before you analyze its error. The page's AIC (legacy CLI)
  series is the analytical `cli_estimate`, never an AISim prediction
  ([the predictor](../../aisim-onboard-validate/references/scoring.md#the-predictor)).
- **Client.** The client and its revision, the endpoint it called (chat or completions), and the
  flags that shape the load. For a `benchmark_serving.py` client these include
  `--max-concurrency`, `--request-rate`, `--num-prompts`, `--random-input-len`,
  `--random-output-len`, `--random-range-ratio`, `--ignore-eos` and `--use-chat-template`, plus
  its seed and whether it reuses HTTP connections.
- **Arrival policy.** An unlimited request rate under a concurrency cap makes each point a closed
  loop at that concurrency. A finite rate spaces the sends by the client's own rule and seed.
- **End of sequence.** Ignored or honored, and the output cap. When it is honored, requests end
  early and unevenly, and the nominal output length overstates the decode work.
- **Prefix cache.** The server's setting, the cached tokens per request where recorded, and the
  cache state at each point's start: a fresh server, or prompts of the warmup or of an earlier
  point still cached. A client that draws its prompts from the same seed at every point can resend
  prompts the cache already holds.
- **Warmup.** How many warmup requests ran, with which prompts and lengths, and which batch sizes
  they reached. A warmup that repeats one prompt leaves shape-dependent JIT work in the measured
  window (GAP-016): a fault of the measurement, not of the model. The server log and any step
  records also hold the warmup requests, and the requests of earlier points when points share a
  server. Delimit the measured requests in them by server arrival order or timestamps, and check
  their count against the client's before you compare a server-side number with the client's
  statistics. Replay does not rebuild the warmup's cache state: `num_warmup_mult` is listed as an
  unmodeled control in `scripts/e2e_accuracy/source/defaults/workload_defaults.py`.
- **Speculative acceptance.** Where the acceptance came from: observed counters, logged interval
  means, or a synthetic acceptance the benchmark set (`mtp_acceptance_source` on the accuracy
  page's points; [MTP decoding](../../../../pages/e2e-accuracy/README.md#mtp-decoding)).

## Replay the same requests

[Use the same serving experiment](../../aisim-onboard-validate/references/scoring.md#use-the-same-serving-experiment)
holds the rule: replay the run's own lengths, arrivals and request count. Rerun replay with
`--capture-per-request` to read `requests.jsonl`. For a static run:

- Replay generates each request's given output length; it has no end-of-sequence stop. A context
  or KV limit can still end a request early: compare `output_length` with
  `requested_output_length` in `requests.jsonl`
  ([context limits](../../../../docs/replay/engine/workers.md#context-limits)).
- **With per-request rows,** write one `mooncake` row per request in the client's send order, with
  its `input_length`, `output_length` and enough `hash_ids` of its own to cover the input
  ([Mooncake JSONL](../../../../docs/replay/workloads.md#mooncake-and-mooncake-delta-jsonl)).
  Prompts that share no prefix share no `hash_ids`. Replay a closed-loop point with
  `traffic.load.type: concurrency` at its concurrency, and a rate-limited point with the measured
  send times and `trace_timestamps`
  ([trace source](../../../../docs/replay/workloads.md#trace-source)).
- **Without them,** the output lengths are known only when the run ignored end of sequence and no
  limit cut a request short: they are then the requested lengths. Draw those with the benchmark's
  own sampler, seed, range ratio and request count; the same seed under another sampler gives
  other lengths. AISim's Python runner follows InferenceX's draw order with
  `length_sampler: numpy_random_state` in a synthetic `ReplaySpec.workload` without
  `source_type`. Otherwise the lengths are unknown: say so.
- A rate-limited point without recorded send times has estimated arrivals: replay's own random
  arrivals do not redraw the client's.
- Compare the input tokens the server counted with the requested input lengths. A client-side chat
  template adds tokens that a length-only replay does not: `use_chat_template` is listed as an
  unmodeled control in `scripts/e2e_accuracy/source/defaults/workload_defaults.py`.
- Replay the run's request count at each point. A closed loop starts with a burst of prefills and
  ends with a drain at a lower concurrency; with few requests per lane, both edges weigh more.

## Score per concurrency point

Each concurrency point is one operating point: score it as
[score](../../aisim-onboard-validate/references/scoring.md#score) says, after you
[reconcile the metrics](../../aisim-onboard-validate/references/scoring.md#reconcile-metrics-before-computing-errors).
In this checkout, the code computes these fields:

| Field | Meaning | Produced by |
|---|---|---|
| `ttft_error_pct`, `tpot_error_pct` | per point: the unsigned error of the mean, in percent | `scripts/e2e_accuracy/build_e2e_accuracy_overview.py` |
| `ttft_relative`, `tpot_relative` | per point: the latency over the measured latency at the curve's lowest concurrency | the same |
| `ttft_mape_pct`, `tpot_mape_pct` | per curve: the mean of its points' errors | the same |
| `ttft_shape_error_pct`, `tpot_shape_error_pct` | per curve: measured and predicted curves compared after each is divided by its own value at the lowest concurrency | the same |
| `e2e`, `quantile`, with bootstrap `e2e_se` and `quantile_se` | per run of per-request rows: `abs(mean AISim / mean silicon - 1)`, and the mean of `abs(AISim pN / silicon pN - 1)` over p5 to p95, in percent | `point_metrics` and `request_metrics` in `scripts/e2e_accuracy/agentx_metrics.py` |
| `mean_ape`, `median_ape`, with `se` and `bootstrap_se` | per run of per-request rows: the unsigned per-request error, in percent | `per_request_errors` in `scripts/e2e_accuracy/agentx_cache_points.py` |

- The per-request functions were written for AgentX runs. On a static run, apply the same
  definitions to the requests of one concurrency point. `e2e` is the same error of the mean as
  `ttft_error_pct` and `tpot_error_pct`, but over the matched requests the metric scores.
- Every field above is unsigned. Give the signed error of each point beside it
  ([paired rows](triage-statistics.md#inputs-paired-rows)).
- A low-concurrency point holds few requests, so its statistics are noisy: read them with their
  standard errors ([paired rows](triage-statistics.md#inputs-paired-rows)). Point statistics carry
  none. When the truth reports a standard deviation, that deviation over the square root of the
  point's request count is a rough standard error of the mean, too small when requests share
  batches. Otherwise, say that the noise is unknown.
- The accuracy page's optional exclusions (multi-node, silicon anomalies, errors above 100 %) are
  view filters ([views and filters](../../../../pages/e2e-accuracy/README.md#views-and-filters)).
  Keep every point. A silicon-anomaly flag is a lead for [rung 0](ladder.md#rung-0-truth-audit).
- Never rebuild throughput or E2E latency from the nominal lengths and the mean TTFT and TPOT
  ([serving metrics](../../../../pages/e2e-accuracy/README.md#serving-metric-artifact-contract)).

## Read the curve

| What you see | Likely owner | Next check |
|---|---|---|
| A similar signed error at every concurrency, and a small shape error | an error proportional to latency, such as a mispriced step | [which component first](../SKILL.md#which-component-first) |
| A TTFT miss that is largest at the lowest concurrency and shrinks with load | a constant cost per request: host cost and the request path (GAP-014), or eager prefill timing (GAP-007) | the [host fit](triage-statistics.md#host-fit), then the prefill side of [rung 1](ladder.md#rung-1-step-on-its-own-batches) |
| An error that grows with concurrency | queueing | [the queueing checks](#when-the-error-grows-with-concurrency) |
| An elbow in replay that silicon lacks, or the reverse | the two sides admit differently: limits or KV capacity (GAP-002, GAP-005) | the queueing checks, then [saturated points](#saturated-points) |
| TPOT diverges at high concurrency | prefill cadence (GAP-006), or the decode step at large batches | the decode side of rung 1, then the prefill interval in the queueing checks |
| Silicon latency falls as concurrency rises | warmup, JIT work or mixed runs | [rung 0](ladder.md#rung-0-truth-audit) |

## When the error grows with concurrency

Queueing compounds with load, while the step model prices each batch by itself. The checks below
replay on CPU as [rung 3](ladder.md#rung-3-serving-breakdown) does, under its entry rule: when
step records of the failing point exist, [rung 1](ladder.md#rung-1-step-on-its-own-batches) prices
them first; without them, the step capture at the point's own load stays the first settling
measurement. When the error grows with concurrency, check queueing in this order:

1. **Batch and token limits.** The sequence, batched-token and prefill-chunk limits the server
   resolved at that point, against replay's, in the units of
   [batch limits](../../../../docs/replay/engine/workers.md#batch-limits). A lower limit in replay
   makes a false elbow (GAP-002). A limit that replay does not model is a candidate
   ([settings honored](components/serving.md#analysis-checks)).
2. **KV capacity.** The server's logged capacity against replay's. Replay once with the logged
   capacity ([rung 3](ladder.md#rung-3-serving-breakdown), step 7). If the miss closes, capacity
   estimation owns it ([memory](components/memory.md); GAP-005, GAP-017).
3. **Admission.** Per point, replay's queue time (`first_admit_ms` minus `tokenized_ms`, or minus
   `arrival_time_ms`) and its `waiting_requests` with `--capture-telemetry`
   ([replay telemetry](../../../../docs/getting-started/understand-results.md#replay-telemetry)),
   against the server's queue times or the waiting counts in its log
   ([prefix and queue deltas](triage-statistics.md#prefix-and-queue-deltas)). With point
   statistics only, derive the effective concurrency from the request throughput and the mean
   request latency ([memory ledger](components/memory.md#memory-ledger)).
4. **Tokenizer queue.** The server's tokenizer workers against `engine.tokenization.workers`. With
   one worker, a closed loop's first burst is tokenized one prompt at a time; with the block
   unset, replay has no tokenizer queue
   ([request tokenization](../../../../docs/replay/engine/README.md#tokenization)).
5. **Prefill cadence.** The runtime's prefill interval against replay's (GAP-006;
   [vLLM](../../../../docs/replay/engine/workers.md#vllm-prefill-schedule-interval),
   [SGLang](../../../../docs/replay/engine/workers.md#sglang-prefilldecode-interval)).

Checks 1 and 2 start from effective settings that the truth audit reads. The running batch at a
point is not its concurrency: read `running_requests` in replay's telemetry.

## Saturated points

A point is saturated when the deployment cannot run all its lanes at once, so requests wait for
admission through the run. Read the signs on each side:

- **Silicon:** throughput per GPU stops rising with concurrency while TTFT keeps rising; the server
  log shows waiting requests in every interval, preemptions, or failed or timed-out requests.
- **Replay:** `waiting_requests` above zero through the run, queue time that grows wave after
  wave, readmissions after preemption (`readmission_count` in `requests.jsonl`), and incomplete
  requests (`terminal_status`).

Label each point saturated on silicon, on replay, on both or on neither, with the sign you read.
Score a saturated point like any other, and keep it in every MAPE and plot: the rule against
trimming the high-concurrency tail is in
[score](../../aisim-onboard-validate/references/scoring.md#score). Saturation on one side only
means that the two sides admit differently: run the limit and capacity checks above first. Compare
request counts before latency
([reconcile metrics](../../aisim-onboard-validate/references/scoring.md#reconcile-metrics-before-computing-errors)).

## Tokenization and host CPU time

Find which process turns each prompt into tokens, and whether that time is inside the measured
TTFT:

- **Client.** Whether it renders a chat template or tokenizes, before or after its TTFT clock
  starts, and whether it sends text or token IDs. Work done before the clock starts is not in the
  measured TTFT.
- **Server.** Before the scheduler sees a text request, a server process tokenizes it: the
  engine's own server process, or a frontend in front of it. Record which one, its version and its
  tokenizer workers; the engine options are in
  [request tokenization](../../../../docs/replay/engine/README.md#tokenization). This time is
  inside client TTFT.

State what replay priced, as
[host CPU overhead](../../aisim-onboard-validate/references/scoring.md#host-cpu-overhead) requires,
and run the checks of the [host component](components/host.md#analysis-checks).

- Host CPU overhead has no default yet. Without collected data, replay prices no host CPU time
  before the engine, and predicted TTFT reads low, more so on long prompts.
- The host-cost lookup matches the endpoint exactly
  ([measured CPU overhead](../../../../docs/replay/engine/README.md#measured-cpu-overhead)): use the
  endpoint the client called.
- The tokenizer cost is measured on a real chat payload set
  ([queued tokenizer cost](../../aisim-onboard-cpu-overhead-collect/references/tokenizer.md#what-is-measured-and-what-is-not)).
  A random dataset's prompts are other text, and text with another number of bytes per token has
  another host cost
  ([GPU rung 4](../../aisim-gaps-with-gpu/references/ladder.md#rung-4-controlled-experiment)):
  label a cost transferred from that measurement estimated.

## Steps inferred without request IDs

A static run may keep only aggregate server logs. When step identity is inferred from them, the
reconstruction rule of [step MAPE](../../aisim-onboard-validate/references/scoring.md#step-mape)
names the preconditions. State each one per point as met, not met or unknown:

| Precondition | Read it from |
|---|---|
| Fixed input and output lengths | the client's range ratio (below one, lengths vary) and the input tokens the server counted |
| End of sequence ignored | the client's flags |
| Prefix caching off | the server's resolved setting |
| A stable scheduler order | the server's resolved scheduling policy, such as SGLang's `schedule_policy` |
| Speculation off | the server's resolved speculative settings |

With a precondition not met or unknown, the inferred steps are unavailable evidence. Report the
steps as [step MAPE](../../aisim-onboard-validate/references/scoring.md#step-mape) says, and name a
step capture at the point's own load.

## Report

Add to the [gap report](gap-report.md):

- per point: the concurrency, the statistic, the measured and predicted values, the signed error,
  the request count and the saturation label;
- the recipe revision and the executed launch command, the client and its arrival policy, and the
  end-of-sequence, prefix-cache and warmup policy;
- where replay's lengths came from: observed, the requested lengths drawn again, or unknown;
- the host cost replay priced, and its source;
- for inferred steps, each reconstruction precondition and its state.

Match each finding to the [cause catalog](gap-causes.md#causes), as the skill's
[procedure](../SKILL.md#procedure) says.

## Settling measurements (aisim-gaps-with-gpu)

- A step capture at the failing point's own concurrency
  ([GPU rung 1](../../aisim-gaps-with-gpu/references/ladder.md#rung-1-step-capture-at-the-failing-point)).
- A re-run of the failing point with the truth's client, flags and runtime that keeps per-request
  rows and server-side stage times
  ([GPU rung 3](../../aisim-gaps-with-gpu/references/ladder.md#rung-3-serving-measurements)).
- A re-run with a warmup that covers the measured lengths and batch sizes, when JIT work is
  suspected (GAP-016;
  [GPU rung 4](../../aisim-gaps-with-gpu/references/ladder.md#rung-4-controlled-experiment)).
