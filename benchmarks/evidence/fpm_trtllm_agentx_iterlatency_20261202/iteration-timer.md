<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# What the TRT-LLM iteration timer measures

Dynamo 1.7.0 publishes TRT-LLM's iteration timer as the label of a forward
pass: `wall_time = iterLatencyMS / 1000`. The
[self-service guide](../../../docs/perf-model/fpm-self-service/e2e-gbdt.md#what-the-model-predicts)
trains a model on these labels. The model predicts the time of one forward
pass from five counters of the work scheduled in it: the prefill requests,
the decode requests, the new prefill tokens, and the KV context of the
prefill and of the decode requests. This report says what the timer covers in
TRT-LLM 1.4.0rc2, how much of it is not the pass's own work, and what that
does to the model. The guide
[states the limit](../../../docs/perf-model/fpm-self-service/e2e-gbdt.md#trt-llm-iteration-timing)
in a few lines and links here for the rest.

The figures come from the pilot and the captures of this folder, on one
deployment and one workload. The [README](README.md) describes the
deployment, the captures and how they were scored. "25 November" means the
[earlier captures](../fpm_trtllm_agentx_bc_20261126/README.md) of the same
deployment and workload, which published the forward-only GPU time,
`gpuForwardTimeMS / 1000`.

- **The timer covers one turn of the worker's loop.** Every label is longer
  than the GPU forward by the host time of the loop.
- **It also holds the wait for a request.** On an aggregated or prefill
  worker the first pass after an idle period carries the wait in its label.
  This report counts the passes that follow an idle record in the worker's
  trace: 50 of 251,982 aggregated passes and 193 of 52,867 prefill passes.
  They hold 11.9% and 30.9% of all label time. The decode worker of a P/D
  pair holds no wait.
- **A model trained on these labels** cannot predict the passes after a wait,
  and predicts far too long for some ordinary prefill passes. On the P/D
  prefill worker about 200 of the 26,433 test passes then carry 58% of the
  summed error: the 92 after a wait and 114 others predicted at more than
  twice their label. So read the median beside the mean.
- **The passes after a wait are kept.** The guide keeps them as Dynamo 1.7.0
  publishes them, and no filter was tried on these captures.
- **The field name may outlast the behavior.** A later release may change
  what the timer measures without renaming it.
  [If a later release changes the timer](#if-a-later-release-changes-the-timer)
  says how to tell.

## What the timer covers

With serial scheduling, `iterLatencyMS` is the wall-clock time of one turn of
the worker's main loop: fetching and scheduling requests, the forward pass,
sampling and response handling. It is longer than the GPU forward alone. With
the overlap scheduler on it spans about two loops, so the guide keeps
`disable_overlap_scheduler: true`.
[TRT-LLM timer](https://github.com/NVIDIA/TensorRT-LLM/blob/b96ba434e8a05e2ab52d2082bd8d70b1d844739b/tensorrt_llm/_torch/pyexecutor/py_executor.py#L2960-L2974)

## Where the wait for a request enters

The timer has a known limit in TRT-LLM 1.4.0rc2. Its clock starts before the
worker fetches requests, and a worker with no active request waits inside
that fetch. The first pass after an idle period therefore carries the wait in
its label.
[Idle fetch](https://github.com/NVIDIA/TensorRT-LLM/blob/b96ba434e8a05e2ab52d2082bd8d70b1d844739b/tensorrt_llm/_torch/pyexecutor/py_executor.py#L6569-L6591)

- **Which workers.** Aggregated and prefill workers. The decode worker of a
  P/D pair is not affected. The loop that ends its wait only starts the KV
  receive: it runs no forward, so no pass is reported for it, and the first
  decode pass is timed by a later loop.
- **How large.** As long as the worker was idle. With an MPI launch, as on
  the [setup page](../../../docs/perf-model/fpm-self-service/native-trtllm-setup.md),
  the fetch has no timeout. With `TLLM_DISABLE_MPI=1` (the Ray launch) it
  returns after 1,200 s, so one label carries at most that much.
  [Where the waits are](#where-the-waits-are) shows how much label time such
  passes held in one capture, by load.
- **What it does to a model.** The label is longer than the work of the pass.
  A model trained on such passes can predict too long a time for other
  passes with the same counters, most visibly the first chunk of a new
  prompt. A few such passes can dominate a mean error, so report the median
  beside the mean. [What it does to the scores](#what-it-does-to-the-scores)
  has the measured cases.
- **What the guide does.** It keeps these passes, as Dynamo 1.7.0 does when it
  publishes them. No step filters them.

## How it shows in the pilot

The guide's pilot records both timers on the same passes. Its report
`timing-check.json` compares each label with the forward-only GPU time of
the same pass, under `label_vs_gpu_forward`: both totals in seconds, the
number of passes whose label is more than twice the forward time, and the
largest difference. On an aggregated or prefill worker, expect the largest
differences on the first pass after start-up, whose label includes the wait
for the first request, and on the request after the idle pause, whose label
includes the pause.
[capture-checks.md](capture-checks.md#what-the-label-holds-beyond-the-forward)
shows both passes for this deployment. In a measured run, the first pass
after an idle period carries the wait in the same way.

## Passes that follow an idle period

In a full capture the first pass after each idle period is labelled with the
wait plus its own time. This section counts those passes in the captures of
this folder, beside the 25 November captures with the same client seed.

An example from the aggregated capture. The four smoke requests end, and about
280 s go by before the AgentX client sends its first request. The first
workload pass is then published with a label of 278.3 s. In the 25 November
capture, with the forward-only label, the first workload pass had a label of
0.18 s.

A pass is counted here when the record directly before it in the worker's
trace is an idle record. The worker publishes one after a second without a
pass, so the count needs no label. A pass that itself runs for over a second
is counted too, because the idle record is published while it runs. That is
two of the 50 aggregated passes here (mixed passes of 1.07 s that hold no
wait) and the two forward-only labels of a second or more in the 25 November
capture. `after_idle.py` in the rerun package wrote
`receipts/JOB/ROLE.after-idle.json`. The forward-only rows come from the same
report on the 25 November captures, which is not published here.

| Role | Label | Selected passes | After an idle period | Label of 1 s or more | Longest label | Share of all label time | Median label: after idle / other |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregated | Forward-only GPU | 249,137 | 52 | 2 | 1.11 s | 0.28% | 134.6 ms / 8.89 ms |
| Aggregated | Iteration timer | 251,982 | 50 | 48 | 278.34 s | 11.93% | 1,851.1 ms / 9.53 ms |
| P/D prefill | Forward-only GPU | 53,346 | 199 | 0 | 0.32 s | 0.48% | 74.3 ms / 69.87 ms |
| P/D prefill | Iteration timer | 52,867 | 193 | 188 | 286.42 s | 30.89% | 3,294.7 ms / 73.97 ms |
| P/D decode | Forward-only GPU | 392,925 | 242 | 0 | 0.01 s | 0.06% | 11.2 ms / 11.22 ms |
| P/D decode | Iteration timer | 390,362 | 244 | 0 | 0.03 s | 0.09% | 16.1 ms / 12.22 ms |

- Both captures hold about the same number of such passes. Only the label
  differs: with the iteration timer nearly all of them are a second or longer
  on the aggregated and prefill workers.
- The decode worker's labels hold no wait: none of these passes is over
  0.03 s. Its loop that ends the wait starts the KV receive and runs no
  forward, so no pass is reported for it. Its first pass after an idle period
  is a few milliseconds longer than its other passes (median 16.1 ms against
  12.2 ms).

### Where the waits are

The lower the load, the longer a worker idles. For the P/D prefill worker
(`receipts/6762900/prefill.after-idle-by-tier.json`):

| Part of the capture | Passes | After an idle period | Label time | Share held by passes after idle | Longest label |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before the first tier | 447 | 1 | 323.3 s | 88.6% | 286.4 s |
| 16 lanes, sending | 1,957 | 93 | 1,197.3 s | 87.3% | 226.8 s |
| After 16 lanes | 936 | 1 | 134.8 s | 47.2% | 63.6 s |
| 32 lanes, sending | 11,398 | 96 | 1,188.2 s | 24.6% | 18.0 s |
| After 32 lanes | 1,900 | 1 | 237.9 s | 39.1% | 93.1 s |
| 64 lanes, sending | 15,180 | 0 | 1,184.1 s | 0.0% | none |
| After 64 lanes | 4,206 | 1 | 386.7 s | 16.4% | 63.3 s |
| 128 lanes, sending | 15,148 | 0 | 1,184.2 s | 0.0% | none |
| After 128 lanes | 1,695 | 0 | 133.8 s | 0.0% | none |

- At 16 lanes the labels of a 1,200 s tier add up to 1,197 s. The worker's
  idle time has moved into the labels.
- At 64 and 128 lanes the prefill worker never idles while the client sends.
- "Before the first tier" runs from the end of the smoke to the start of the
  first tier.
- "After N lanes" runs from the end of sending to the start of the next tier
  (the receipt calls this part `drain`). It holds the client's drain, the
  pause between two client runs and the next tier's warmup. After 16 and 32
  lanes every prefill pass in the row is a warmup pass of the next tier. In
  all three rows the one pass after an idle period is the first warmup pass.

On the aggregated worker, one such pass comes before the tier. Its label of
278.3 s is 7.5% of all label time in the capture. The other 49 come while the
client sends, the longest 10.2 s. They hold 4.9% of the label time of that
part (`receipts/6762899/aggregated.after-idle-by-tier.json`). The client caps
a session's idle gap at 10 s.

### What it does to the scores

Mean / median / 95th-percentile error of the frozen B-only model on the test
half, with the number of passes in brackets. The [README](README.md#how-it-was-scored)
describes B only and the B+C replay.

| Role | Label | Passes after an idle period | All other passes |
| --- | --- | ---: | ---: |
| Aggregated | Forward-only GPU | 10.69% / 4.76% / 28.31% (22) | 5.17% / 3.47% / 16.37% (124,546) |
| Aggregated | Iteration timer | 64.27% / 77.64% / 95.11% (21) | 6.00% / 4.29% / 16.62% (125,969) |
| P/D prefill | Forward-only GPU | 4.92% / 2.87% / 14.24% (99) | 2.05% / 1.51% / 4.70% (26,574) |
| P/D prefill | Iteration timer | 70.48% / 70.31% / 98.35% (92) | 6.04% / 1.87% / 6.74% (26,341) |
| P/D decode | Forward-only GPU | 21.09% / 21.96% / 33.46% (120) | 4.75% / 3.64% / 15.94% (196,342) |
| P/D decode | Iteration timer | 36.64% / 38.99% / 53.41% (115) | 6.17% / 4.87% / 17.10% (195,066) |

Two effects show on the aggregated and prefill workers.

- **The pass after the wait cannot be predicted.** Its counters describe the
  work, not the wait. The model predicts it too short: 15 of the 21 aggregated
  passes and 70 of the 92 prefill passes are predicted at under half their
  label.
- **The model learns the wait and applies it elsewhere.** The training half
  holds such passes too (29 aggregated, 101 prefill). The model then predicts
  far too long for some passes that had no wait:
  - **P/D prefill.** 114 of the 26,341 other passes are predicted at more
    than twice their label. They carry 56% of that group's summed error. The
    passes predicted within a factor of two average 2.59%. With the 92
    passes after an idle period, that is 206 of the 26,433 test passes, and
    they carry 58% of the summed error.
  - **Aggregated, prefill-only passes.** 29 of the 271 other passes are
    predicted at more than twice their label and carry 96% of the summed
    error. The passes predicted within a factor of two average 4.03%.
  - **With the forward-only label.** No pass in either group was predicted at
    more than twice its label.

Two passes of the aggregated replay, as the frozen seed predicted them, show
both effects. A prefill-only pass with a label of 127 ms was predicted at
18.2 s. A pass with a label of 10.1 s, published 10.2 s after the previous
pass, was predicted at 0.1 s. The per-pass prediction file is not published;
`receipts/6762899/aggregated.selfservice.json` has its hash.

The first chunk of a new prompt on the P/D prefill worker shows how the wait
is learned (`receipts/6762900/prefill.first-chunk-example.json`). Such a pass
has one request, 4,096 new tokens and no existing context, so the model gives
every one of them the same prediction.

- **Training half.** It holds 120 first chunks. 56 follow an idle period, with
  a median label of 3.4 s. The other 64 have a median label of 130 ms.
- **Prediction.** The model predicts 787 ms for every first chunk. With the
  forward-only label it predicted 72.5 ms.
- **Test half.** 75 first chunks follow no idle period, with a median label
  of 83 ms. 57 of them are predicted at more than twice their label. With the
  forward-only label none was.

Waits under a second leave no idle record. They are in the labels too and
cannot be told apart from the pass's own time. One prefill-only pass of the
aggregated capture has a label of 665 ms and was published 720 ms after the
previous record.

## Every label is longer than the forward

The iteration timer also covers the host part of a loop: fetching and
scheduling requests, sampling and response handling. The pilot measured both
timers on the same passes
([capture-checks.md](capture-checks.md#what-the-label-holds-beyond-the-forward)):
the label was longer than the forward by a median 0.82 ms (aggregated),
2.52 ms (prefill) and 0.85 ms (decode).

Across the two sets of captures, the median label of the passes that do not
follow an idle period rose from 8.89 to 9.53 ms (aggregated, 7%), from 69.87
to 73.97 ms (P/D prefill, 6%) and from 11.22 to 12.22 ms (P/D decode, 9%).
About 2 points of that may be the node; the
[node check](README.md#what-differs-from-the-25-november-runs) covers
decode-only passes only.

The decode worker has no wait in its labels, so this is the only change it
sees. Its error rises on all passes, not on a few: 6.17% against 4.75% on the
passes that do not follow an idle period, with no pass predicted at more than
twice its label. The host time of a pass is not described by the five
counters the model reads, which is a likely reason. It was not tested
separately.

## If a later release changes the timer

A later TRT-LLM or Dynamo release may change what this timer measures, for
example to remove the wait, without renaming the field: `iterLatencyMS`, and
with it `wall_time`, would keep its name and measure something else. Record
the TRT-LLM and Dynamo versions with every capture and repeat the pilot after
an upgrade. Compare `label_vs_gpu_forward` in `timing-check.json` with the
earlier run. If the largest difference or the count of passes over twice the
forward drops, find the request after the idle pause in `engine-pilot.jsonl`:
if its label no longer carries the pause on an aggregated or prefill worker,
the label has changed. Train and update one model only with captures from one
version pair.

## Limits

The [limits of the scores](README.md#limits) apply to this report too: one
deployment and one workload, one capture per role, another node than on
25 November, no filter tried, and waits under a second not counted.
