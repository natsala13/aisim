<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DeepSeek-V4.1-Flash on TRT-LLM: B only and B+C with the AgentX workload

TRT-LLM is scored here the way SGLang is scored: one capture per role, the same
split, the same tools. One thing differs. In B+C the online model is given the
labels a Dynamo planner would read, not the first pass after each tick. The
score is forward-pass time only (`gpuForwardTimeMS / 1000`), not TTFT, TPOT or
Replay.

These runs published that forward-only label through an unpublished Dynamo
change. The setup page uses the label that released Dynamo 1.7.0 publishes,
`iterLatencyMS / 1000`, which also holds host work and, on an aggregated or
prefill worker after an idle period, the wait for a request. No score and no
capture check in this folder used that label. The seed-42 captures were
repeated with it on 2 December 2026; those results and capture checks are in
[the folder for the released label](../fpm_trtllm_agentx_iterlatency_20261202/README.md).

- **B only.** The frozen model predicts the held-out half of a capture within
  5.0 to 5.2% (aggregated), 2.0 to 2.2% (P/D prefill) and 4.7 to 5.0% (P/D
  decode) mean error. Three captures per role agree.
- **B+C.** With the planner's rule the online model is less accurate than the
  frozen seed in all nine replays: 6.0 to 7.4% against 4.9 to 6.2%
  (aggregated), 2.2 to 2.3% against 2.1 to 2.2% (P/D prefill) and 5.9 to 6.6%
  against 4.7 to 4.8% (P/D decode).
- **Where the ticks fall matters for the aggregated worker.** It ranges from
  5.4 to 9.7% over three captures and four tick phases, and beats its frozen
  seed in one of twelve replays, by 0.1 points. The one P/D decode capture
  tried is 6.6% at all four phases. P/D prefill was not tried.
- **The planner's rule did better than the FPM Gym's rule on the aggregated
  worker** in all three captures (6.0 to 7.4% against 6.8 to 8.5%), at the one
  tick phase where both were run. For P/D the two rules are within 0.3 points
  of each other.
- **Why updating does not help here.** On TRT-LLM the planner reads biased
  labels for decode passes: on P/D decode they are 3 to 4% slower than a fair
  sample, against 0% on SGLang. Decode records are published in bursts, and
  the last record before a gap in publication is read far too often. On P/D
  the frozen seed is also already centred, so there is little to correct. And
  updating on a few hundred labels adds scatter even when the labels are fair.

## Deployment

| | |
| --- | --- |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash` at `fb2764a5cf321eaa5070ca8f9e892818f477c16d`, original checkpoint |
| Serving | Dynamo 1.7.0 with four `dynamo.trtllm` files from an unpublished Dynamo change that publishes the forward-only GPU time (commit `a00ba2c9b06ad7fd16028665da8f3edcdd19218d`), TRT-LLM 1.4.0rc2 PyTorch backend |
| Image | `nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime@sha256:f49b925f4b87dddc8e4ce22bfdfa263720608fcad57126b56fa240032b380157` |
| Hardware | B200. Aggregated: one worker on four GPUs. P/D: one prefill and one decode worker on four GPUs each, NIXL transfer |
| Parallelism | TP4, EP4, PP1, no attention DP, serial scheduling, no speculation |
| Limits | 262,144-token context, 256 running requests, prefix reuse on. Engine files are in `engine/` |
| Workload | AgentX, streaming chat, replayed from the 393 recorded sessions of `semianalysisai/cc-traces-weka-062126-256k` at `8fecd2fc56694469f758f0afbbb6335ad3043740`, with the client `SemiAnalysisAI/agentx-harness` at `754356e9a39acc6cc6afb242d123bb57c3fb6f75` plus its pull request 50 and a session-lifecycle patch that is not published (see the [run record](provenance.md#workload-and-provenance)) |
| Collected | 25 November 2026 (UTC) |

The [TRT-LLM setup page](../../../docs/perf-model/fpm-self-service/native-trtllm-setup.md)
has the launch commands and the capture checks. These runs differ from it in
one way: each job replaced four `dynamo.trtllm` files of the release with
those of the unpublished Dynamo change and set
`DYN_TRTLLM_FPM_TIMING_SOURCE=gpuForwardTimeMS` on every worker, so the label
is the forward-only GPU time, not the iteration timer. Two pages here complete
the record:

- [Capture checks](capture-checks.md): the pilot checks as they passed on this
  deployment. The label check compared the label with the GPU time. The setup
  page's label check, against the iteration timer, was run later and is in
  [the folder for the released label](../fpm_trtllm_agentx_iterlatency_20261202/capture-checks.md).
- [Run record](provenance.md): workload, observed settings, GPU time, run
  completion and the tools behind each receipt.

## How it was scored

| Step | SGLang procedure | Here |
| --- | --- | --- |
| Capture | One per role. Aggregated: 15 concurrent for 3,600 s. P/D: 16, 32, 64 and 128 concurrent for 1,200 s each. | The same load, collected three times per role (client seeds 42, 7 and 11). Seed 42 is the SGLang recipe's. |
| B only | Guide steps 2 and 3. The passes of each work kind alternate into a training and a test half. The model trains on one half and is scored, frozen, on the other. | Same tools and flags. |
| B+C | The first half of the passes, in time order, trains the seed. The rest are replayed: each pass is predicted, then one label is admitted every 5 s. The label is the first pass at or after each tick. | Same split and interval. The label is the worker's latest published pass at each tick, and nothing when that record is 1 s old or more. |

An example of the rule. Records are published at 4.97 s and 5.10 s, and a tick
falls at 5.00 s. The planner reads the pass from 4.97 s. The old rule takes the
pass from 5.10 s, the first record published after the tick.

The model is trained with the guide's command, so its tree settings are the
trainer's defaults (600 trees, 31 leaves, learning rate 0.05). The FPM Gym
trains a smaller model (150 trees, 15 leaves, learning rate 0.2); its online
settings are the same. Compare these numbers with the SGLang numbers below,
which use the same tools, not with numbers the Gym publishes.

B only uses the guide's commands unchanged
([steps 2 and 3](../../../docs/perf-model/fpm-self-service/e2e-gbdt.md#2-check-and-prepare-the-data)).
For B+C the selected passes of a capture are put back in the order the worker
produced them, the first `N * 50 // 100` train the seed with the same `train`
command, and the rest are replayed with
`adapt_gbdt.py --admission planner-tick --tick-seconds 5 --record-predictions`.
Every pass is predicted by the frozen seed and by the online model before its
label can be admitted. All replays passed the restore check of
[guide step 5](../../../docs/perf-model/fpm-self-service/e2e-gbdt.md#5-optional-adapt-and-save).

## Captures

| Role | Client seed | Job | Selected passes | B only: train / test | B+C: seed / replay |
| --- | ---: | --- | ---: | ---: | ---: |
| Aggregated | 42 | 6418388 | 249,137 | 124,569 / 124,568 | 124,568 / 124,569 |
| Aggregated | 7 | 6418389 | 249,857 | 124,929 / 124,928 | 124,928 / 124,929 |
| Aggregated | 11 | 6418390 | 272,957 | 136,479 / 136,478 | 136,478 / 136,479 |
| P/D prefill | 42 | 6418391 | 53,346 | 26,673 / 26,673 | 26,673 / 26,673 |
| P/D prefill | 7 | 6418392 | 52,913 | 26,457 / 26,456 | 26,456 / 26,457 |
| P/D prefill | 11 | 6418394 | 54,704 | 27,352 / 27,352 | 27,352 / 27,352 |
| P/D decode | 42 | 6418391 | 392,925 | 196,463 / 196,462 | 196,462 / 196,463 |
| P/D decode | 7 | 6418392 | 429,204 | 214,602 / 214,602 | 214,602 / 214,602 |
| P/D decode | 11 | 6418394 | 406,535 | 203,268 / 203,267 | 203,267 / 203,268 |

These are the busy passes after the four smoke requests. They include the
passes of the AgentX client's own warmup requests before each tier and of the
drain after it. Warmup passes are under 0.1% of the aggregated and P/D decode
passes and 13.0 to 13.7% of the P/D prefill passes; the
[run record](provenance.md#smoke-warmup-and-drain-passes-per-capture) counts
them per capture and says under
[Workload and provenance](provenance.md#workload-and-provenance) why they are
kept.

All six jobs ended in the scheduler state COMPLETED with exit code 0:0, and
every supervised process (smoke client, AgentX client, workers, frontend)
exited 0. The AgentX client recorded no failed request in any tier. Each of
the nine role captures holds counters 1 to N with none missing, repeated or
out of order. The [run record](provenance.md#run-completion) has the figures
per job.

## B only

Mean / median / 95th-percentile error on the test half.

| Role | Pass type | Seed 42 | Seed 7 | Seed 11 | Test passes (seed 42) |
| --- | --- | ---: | ---: | ---: | ---: |
| Aggregated | All | 5.17% / 3.47% / 16.37% | 5.02% / 3.51% / 16.69% | 5.01% / 3.38% / 16.71% | 124,568 |
| Aggregated | Decode-only | 5.24% / 3.50% / 16.46% | 5.06% / 3.53% / 16.73% | 5.05% / 3.39% / 16.78% | 121,802 |
| Aggregated | Mixed | 2.27% / 1.01% / 6.65% | 2.33% / 1.07% / 7.82% | 1.75% / 1.04% / 4.64% | 2,462 |
| Aggregated | Prefill-only | 3.49% / 0.67% / 14.84% | 5.78% / 0.94% / 32.86% | 4.71% / 0.72% / 17.45% | 304 |
| P/D prefill | All | 2.06% / 1.51% / 4.72% | 1.98% / 1.48% / 4.62% | 2.22% / 1.71% / 5.17% | 26,673 |
| P/D decode | All | 4.76% / 3.64% / 16.01% | 5.00% / 3.88% / 16.39% | 4.73% / 3.54% / 15.43% | 196,462 |

The three captures differ by at most 0.3 points of mean error per role. The
aggregated worker's prefill-only passes are few (about 300 per test half), so
their 95th percentile moves a lot between captures.

## B+C with the planner's rule

Mean / median / 95th-percentile error on the replayed half. The frozen seed and
the online model predict the same passes.

| Role | Client seed | Replayed passes | Labels admitted | Frozen seed | Online, planner rule |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 124,569 | 406 | 5.17% / 3.34% / 17.61% | 6.03% / 3.01% / 20.50% |
| Aggregated | 7 | 124,929 | 387 | 6.22% / 3.39% / 18.99% | 6.38% / 2.93% / 22.56% |
| Aggregated | 11 | 136,479 | 342 | 4.86% / 3.13% / 17.42% | 7.44% / 3.44% / 26.51% |
| P/D prefill | 42 | 26,673 | 419 | 2.13% / 1.49% / 4.80% | 2.22% / 1.52% / 5.18% |
| P/D prefill | 7 | 26,457 | 417 | 2.06% / 1.52% / 4.73% | 2.19% / 1.56% / 5.00% |
| P/D prefill | 11 | 27,352 | 434 | 2.18% / 1.67% / 4.97% | 2.33% / 1.70% / 5.26% |
| P/D decode | 42 | 196,463 | 584 | 4.76% / 3.45% / 15.58% | 6.61% / 4.15% / 21.94% |
| P/D decode | 7 | 214,602 | 598 | 4.70% / 3.53% / 16.03% | 6.64% / 3.86% / 22.97% |
| P/D decode | 11 | 203,268 | 585 | 4.72% / 3.48% / 15.85% | 5.89% / 3.83% / 19.38% |

- Mean error is higher than the frozen seed's in all nine replays, and so is
  the 95th percentile.
- The median improves for the aggregated worker in two of three captures
  (3.34% to 3.01%, 3.39% to 2.93%) and gets worse for P/D decode.
- For P/D the first half of the passes ends 45 to 52 minutes into a capture of
  about 100 minutes (decode) and about an hour in (prefill). The seed therefore
  sees mostly the lower concurrency levels and the replay the higher ones, as
  in SGLang's split.

By pass type on the aggregated worker:

| Client seed | Pass type | Replayed passes | Labels admitted | Frozen seed | Online, planner rule |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | Decode-only | 120,712 | 302 | 5.22% / 3.37% / 17.67% | 6.15% / 3.13% / 20.64% |
| 42 | Mixed | 3,721 | 102 | 3.67% / 1.87% / 9.91% | 2.23% / 1.33% / 6.52% |
| 42 | Prefill-only | 136 | 2 | 6.71% / 0.56% / 15.21% | 6.75% / 0.57% / 15.21% |
| 7 | Decode-only | 122,267 | 328 | 6.26% / 3.41% / 19.02% | 6.44% / 2.99% / 22.66% |
| 7 | Mixed | 2,523 | 58 | 4.06% / 1.58% / 10.95% | 3.31% / 1.35% / 9.03% |
| 7 | Prefill-only | 139 | 1 | 10.06% / 1.10% / 52.90% | 10.06% / 1.09% / 52.90% |
| 11 | Decode-only | 134,723 | 300 | 4.87% / 3.15% / 17.47% | 7.48% / 3.48% / 26.58% |
| 11 | Mixed | 1,607 | 37 | 3.82% / 1.51% / 7.09% | 3.76% / 1.41% / 7.14% |
| 11 | Prefill-only | 149 | 5 | 7.89% / 0.76% / 13.38% | 8.08% / 0.78% / 13.96% |

Mixed passes improve in every capture. Decode-only passes, which are 97 to 99%
of the passes, get worse. Prefill-only passes receive one to five labels, too few
to conclude anything.

### Why the online model is worse here

Three things decide whether updating helps. The table gives them per replay.

- **Frozen signed error.** The mean of (prediction - measured) / measured for
  the frozen seed on the replayed passes. A seed that is off leaves something
  for updating to correct.
- **Label bias.** How much slower the admitted labels are than the frozen seed
  predicts for those passes, less the same figure for all passes. The frozen
  seed allows for each pass's workload, so this is the bias of the labels
  themselves. Zero means the planner read a fair sample.
- **Passes before a publication gap.** A record's time is when it was
  published, which is what a planner sees. A pass is "before a publication
  gap" when the next record arrived more than 50 ms later than the next pass's
  own time explains.

| Role | Client seed | Pass type | Mean of all passes | Mean of admitted | Label bias | Passes before a publication gap | Admitted labels before a publication gap | Frozen signed error | Online signed error |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | mixed | 135.82 ms | 134.77 ms | +0.4% | 6.56% | 11 of 102 | +1.01% | +0.33% |
| Aggregated | 42 | decode-only | 10.34 ms | 10.49 ms | +0.0% | 1.80% | 55 of 302 | -1.08% | +0.08% |
| Aggregated | 7 | mixed | 135.74 ms | 133.06 ms | +0.4% | 9.75% | 16 of 58 | +1.91% | +0.92% |
| Aggregated | 7 | decode-only | 9.55 ms | 9.64 ms | +0.3% | 2.47% | 71 of 328 | -1.81% | +0.67% |
| Aggregated | 11 | mixed | 133.36 ms | 130.51 ms | +1.6% | 4.85% | 3 of 37 | +2.44% | +2.08% |
| Aggregated | 11 | decode-only | 9.18 ms | 9.78 ms | +4.7% | 0.56% | 157 of 300 | -0.03% | +2.85% |
| P/D prefill | 42 | prefill-only | 73.67 ms | 75.47 ms | -0.6% | 0.30% | 2 of 419 | -0.16% | -0.19% |
| P/D prefill | 7 | prefill-only | 73.89 ms | 74.14 ms | -0.2% | 0.32% | 4 of 417 | -0.10% | -0.04% |
| P/D prefill | 11 | prefill-only | 74.40 ms | 75.50 ms | -0.4% | 0.33% | 3 of 434 | +0.22% | +0.20% |
| P/D decode | 42 | decode-only | 11.91 ms | 12.43 ms | +4.1% | 5.73% | 270 of 584 | +0.01% | +2.21% |
| P/D decode | 7 | decode-only | 11.18 ms | 11.76 ms | +3.4% | 4.04% | 184 of 598 | -0.03% | +1.76% |
| P/D decode | 11 | decode-only | 11.58 ms | 12.03 ms | +3.2% | 5.11% | 239 of 585 | +0.67% | +1.46% |

- **The labels run slow on P/D decode.** The label bias is +3.2 to +4.1% in
  all three captures. On the SGLang example it is 0.0%. The online model then
  predicts 1.5 to 2.2% high.
- **Publication gaps are a large part of that.** Passes before a publication
  gap are 4 to 6% of the P/D decode passes but 31 to 46% of the labels: the
  record before a gap stays the worker's latest record for the whole gap, so a
  tick is far more likely to read it. Those passes are slow (13.7 ms against
  11.9 ms for all passes in the seed-42 capture; why is not known). Leaving
  them out removes 60 to 99% of the P/D decode loss (see the diagnostic
  below).
- **Little to correct on P/D.** On P/D decode the frozen seed's signed error
  on the later half is +0.01%, -0.03% and +0.67%. It is already centred. On
  the SGLang example the frozen decode seed was 3.61% high on the later half,
  and online updates cut that to 2.14%. On the aggregated worker the frozen
  seed is 1.08% and 1.81% low on decode-only passes in two captures. Updating
  moves that to +0.08% and +0.67%, and the mean error still rises.
- **Updating adds scatter even with fair labels.** In the aggregated seed-42
  capture the decode-only label bias is 0.0% and the online model's signed
  error is +0.08%, yet its mean error on decode-only passes is 6.15% against
  5.22%. With the default settings a store's 64 most recent labels carry 90%
  of the fitting weight, and here that is about seven minutes of labels. This
  is the likely cause. It was not tested by changing the settings.
- **On the aggregated worker the label bias depends on where the ticks fall.**
  It is +4.7% in the seed-11 capture and 0.0 to +0.3% in the other two. The
  next section moves the ticks.

Most publication gaps are not pauses. In a gap of about 115 ms the worker
keeps running; its records are held back and then arrive together. A gap of a
second or more is a real idle period:

| Role | Client seed | Gaps under 1 s | Median gap | Records arriving together after one | Pass time of those records | Share of the replay's time | Idle periods of 1 s or more | Their share of the time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 2,405 | 115 ms | 6.2 | 91 ms | 16% | 11 | 3% |
| Aggregated | 7 | 3,230 | 115 ms | 5.0 | 66 ms | 22% | 39 | 5% |
| Aggregated | 11 | 811 | 115 ms | 6.9 | 100 ms | 7% | 24 | 6% |
| P/D prefill | 42 | 79 | 125 ms | 1.6 | 155 ms | 1% | 1 | 3% |
| P/D prefill | 7 | 83 | 240 ms | 1.8 | 188 ms | 1% | 1 | 3% |
| P/D prefill | 11 | 90 | 240 ms | 1.7 | 192 ms | 1% | 1 | 4% |
| P/D decode | 42 | 11,107 | 115 ms | 7.0 | 87 ms | 40% | 144 | 13% |
| P/D decode | 7 | 8,558 | 115 ms | 7.1 | 86 ms | 31% | 119 | 10% |
| P/D decode | 11 | 10,262 | 115 ms | 7.1 | 87 ms | 38% | 115 | 11% |

On P/D decode a short gap lasts about 115 ms and ends with about seven records
arriving in the same millisecond. Their pass times add up to about 87 ms, so
the worker was running the whole time. These gaps cover 31 to 40% of the P/D
decode replay. Idle periods of a second or more, 115 to 144 per replay, cover
another 10 to 13%. The aggregated worker shows the same 115 ms pattern less
often. P/D prefill has fewer than a hundred gaps per replay. The SGLang decode
replay has six gaps over 50 ms, four of them idle periods of a second or more,
and each is followed by a single record.

### Where the ticks fall

A planner's 5 s clock has no fixed phase against the worker. The replays above
start their ticks 5 s after the first replayed pass. These move the whole grid
later by 1.25, 2.5 and 3.75 s. The label bias and the gap count are for
decode-only passes.

| Role | Client seed | Tick grid moved by | Labels admitted | Decode-only labels before a publication gap | Decode-only label bias | Frozen seed | Online, planner rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 0 s | 406 | 55 of 302 | +0.0% | 5.17% / 3.34% / 17.61% | 6.03% / 3.01% / 20.50% |
| Aggregated | 42 | 1.25 s | 406 | 52 of 300 | +1.2% | 5.17% / 3.34% / 17.61% | 7.08% / 3.63% / 21.87% |
| Aggregated | 42 | 2.5 s | 404 | 44 of 306 | +1.4% | 5.17% / 3.34% / 17.61% | 6.33% / 3.44% / 20.54% |
| Aggregated | 42 | 3.75 s | 406 | 37 of 312 | +1.6% | 5.17% / 3.34% / 17.61% | 7.03% / 3.68% / 23.10% |
| Aggregated | 7 | 0 s | 387 | 71 of 328 | +0.3% | 6.22% / 3.39% / 18.99% | 6.38% / 2.93% / 22.56% |
| Aggregated | 7 | 1.25 s | 386 | 85 of 316 | +1.0% | 6.22% / 3.39% / 18.99% | 6.12% / 3.11% / 20.40% |
| Aggregated | 7 | 2.5 s | 385 | 88 of 309 | +1.3% | 6.22% / 3.39% / 18.99% | 6.33% / 3.33% / 21.31% |
| Aggregated | 7 | 3.75 s | 385 | 171 of 318 | +4.3% | 6.22% / 3.39% / 18.99% | 9.74% / 4.13% / 28.94% |
| Aggregated | 11 | 0 s | 342 | 157 of 300 | +4.7% | 4.86% / 3.13% / 17.42% | 7.44% / 3.44% / 26.51% |
| Aggregated | 11 | 1.25 s | 339 | 20 of 300 | +1.1% | 4.86% / 3.13% / 17.42% | 5.91% / 2.91% / 22.37% |
| Aggregated | 11 | 2.5 s | 341 | 22 of 300 | +0.2% | 4.86% / 3.13% / 17.42% | 5.43% / 2.84% / 20.56% |
| Aggregated | 11 | 3.75 s | 337 | 15 of 288 | +0.6% | 4.86% / 3.13% / 17.42% | 5.67% / 2.82% / 21.97% |
| P/D decode | 42 | 0 s | 584 | 270 of 584 | +4.1% | 4.76% / 3.45% / 15.58% | 6.61% / 4.15% / 21.94% |
| P/D decode | 42 | 1.25 s | 596 | 257 of 596 | +4.2% | 4.76% / 3.45% / 15.58% | 6.61% / 4.22% / 21.81% |
| P/D decode | 42 | 2.5 s | 586 | 553 of 586 | +4.7% | 4.76% / 3.45% / 15.58% | 6.59% / 4.11% / 21.81% |
| P/D decode | 42 | 3.75 s | 603 | 306 of 603 | +5.1% | 4.76% / 3.45% / 15.58% | 6.65% / 4.30% / 21.40% |

- **In the one P/D decode capture tried, the phase makes no difference.** Mean
  error is 6.59 to 6.65% and the label bias +4.1 to +5.1% at all four, although
  at 2.5 s nearly all the labels (553 of 586) are passes before a publication
  gap. The other two P/D decode captures and P/D prefill were not tried.
- **The aggregated worker does.** Mean error runs from 5.43% to 9.74%. It is
  above the frozen seed in 11 of the 12 replays; the exception is the seed-7
  capture at 1.25 s (6.12% against 6.22%).
- **The two worst replays are the two with a label bias over 4%** (9.74% and
  7.44%). In both, about half the decode-only labels are passes before a
  publication gap (171 of 318 and 157 of 300), against 15 to 88 at the other
  phases. The gaps on this worker cluster at one point of a 5 s cycle. A tick
  with the same period stays in step with it, so a deployment would sit at one
  phase for a long time. What recurs every 5 s is not traced.
- **On this worker the slow labels are not only the ones before a gap.** In
  the seed-7 replay with the grid moved by 3.75 s, the 171 decode-only labels
  before a gap have a label bias of +7.2% and the other 147 of +0.9%. In the
  seed-11 replay at 0 s, the 157 labels before a gap have +4.2% and the other
  143 have +5.2%. This split by publication gap was computed from the
  replays' per-pass predictions and is not published here.
  The diagnostic that leaves gap labels out was not run on an aggregated
  replay with biased labels.
- **With fair labels the aggregated online model is still behind.** At the
  phases where the label bias is under 0.7%, it is 0.6 to 0.8 points above the
  frozen seed in the seed-11 capture and 0.9 points above in the seed-42
  capture. In the seed-7 capture it is 0.2 points above; there the frozen
  seed was 1.8% low and updating corrected that.

### The planner's rule against the Gym's rule

Each replay was repeated with the FPM Gym's rule on the same passes, as a
control. A second repeat is a diagnostic: the planner's rule with every label
before a publication gap left out. A planner cannot know, when it reads a
record, that a gap will follow. Both use the tick grid of the main replays.

| Role | Client seed | Frozen seed | Planner rule | FPM Gym's rule (control) | Planner rule without labels before a publication gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 5.17% / 3.34% / 17.61% | 6.03% / 3.01% / 20.50% (406 labels) | 6.76% / 3.59% / 22.77% (411 labels) | 6.04% / 2.94% / 20.68% (340 labels) |
| Aggregated | 7 | 6.22% / 3.39% / 18.99% | 6.38% / 2.93% / 22.56% (387 labels) | 7.19% / 3.35% / 24.79% (394 labels) | not run |
| Aggregated | 11 | 4.86% / 3.13% / 17.42% | 7.44% / 3.44% / 26.51% (342 labels) | 8.53% / 4.07% / 29.71% (351 labels) | not run |
| P/D prefill | 42 | 2.13% / 1.49% / 4.80% | 2.22% / 1.52% / 5.18% (419 labels) | 2.23% / 1.54% / 5.00% (420 labels) | 2.22% / 1.53% / 5.22% (417 labels) |
| P/D prefill | 7 | 2.06% / 1.52% / 4.73% | 2.19% / 1.56% / 5.00% (417 labels) | 2.17% / 1.56% / 4.89% (418 labels) | not run |
| P/D prefill | 11 | 2.18% / 1.67% / 4.97% | 2.33% / 1.70% / 5.26% (434 labels) | 2.49% / 1.71% / 5.22% (435 labels) | not run |
| P/D decode | 42 | 4.76% / 3.45% / 15.58% | 6.61% / 4.15% / 21.94% (584 labels) | 6.83% / 4.21% / 22.06% (636 labels) | 5.25% / 3.53% / 17.73% (314 labels) |
| P/D decode | 7 | 4.70% / 3.53% / 16.03% | 6.64% / 3.86% / 22.97% (598 labels) | 6.48% / 3.82% / 22.49% (635 labels) | 5.47% / 3.21% / 20.46% (414 labels) |
| P/D decode | 11 | 4.72% / 3.48% / 15.85% | 5.89% / 3.83% / 19.38% (585 labels) | 6.00% / 3.81% / 20.24% (621 labels) | 4.73% / 3.28% / 16.54% (346 labels) |

- **Aggregated.** The planner's rule has the lower mean error in all three
  captures, by 0.7 to 1.1 points. The Gym's rule was not run at other tick
  phases, and the planner's own result moves by 1.0 to 3.6 points with the
  phase.
- **P/D decode.** The two rules are within 0.3 points. The planner's rule is
  lower in two captures and higher in one.
- **P/D prefill.** Within 0.2 points, with no consistent order.
- **Without the labels before a publication gap,** P/D decode recovers about
  three quarters, three fifths and all of its loss in the three captures
  (5.25%, 5.47% and 4.73% against a frozen 4.76%, 4.70% and 4.72%). Aggregated
  and P/D prefill, tried on the seed-42 capture, do not move.

The label bias of the two rules, on the same passes. It is given for the work
kind that makes up most of each worker's labels:

| Role | Labels | Client seed | Planner rule | FPM Gym's rule (control) |
| --- | --- | ---: | ---: | ---: |
| Aggregated | decode-only | 42 | +0.0% (302 labels) | +1.4% (287 labels) |
| Aggregated | decode-only | 7 | +0.3% (328 labels) | +2.0% (310 labels) |
| Aggregated | decode-only | 11 | +4.7% (300 labels) | +6.5% (292 labels) |
| P/D prefill | prefill-only | 42 | -0.6% (419 labels) | +0.4% (420 labels) |
| P/D prefill | prefill-only | 7 | -0.2% (417 labels) | +0.8% (418 labels) |
| P/D prefill | prefill-only | 11 | -0.4% (434 labels) | +1.3% (435 labels) |
| P/D decode | decode-only | 42 | +4.1% (584 labels) | +5.9% (636 labels) |
| P/D decode | decode-only | 7 | +3.4% (598 labels) | +4.4% (635 labels) |
| P/D decode | decode-only | 11 | +3.2% (585 labels) | +4.0% (621 labels) |

- **The Gym's rule admits slower labels.** Its label bias is above zero in
  all nine replays and 0.9 to 1.9 points above the planner rule's. This is the
  bias the planner's rule was chosen to avoid.
- **The planner's rule does not remove the bias here.** On P/D decode and in
  one aggregated capture its own labels still run 3.2 to 4.7% slow, because of
  the publication gaps described above.
- **The aggregated worker's other labels are too few to compare:** 37 to 114
  mixed and 1 to 21 prefill-only labels per replay, with the difference going
  both ways.

The control is the Gym's rule reimplemented for this replay and checked
against the Gym's own test case. It is not the Gym harness.

## Guide step 5 on a later job

The guide's online step starts from the B-only model and takes a strictly
later capture. Here the B-only model of the seed-42 capture is updated from
the seed-11 job, which ran later on the same node.

| Role | Later job's passes | Labels admitted | Frozen B-only model | Online, planner rule |
| --- | ---: | ---: | ---: | ---: |
| Aggregated | 272,957 | 697 | 5.02% / 3.31% / 17.43% | 5.57% / 2.77% / 21.27% |
| P/D prefill | 54,704 | 912 | 2.32% / 1.72% / 5.75% | 2.42% / 1.78% / 6.06% |
| P/D decode | 406,535 | 1,109 | 5.41% / 3.79% / 19.15% | 5.75% / 3.59% / 20.50% |

Mean error and 95th percentile are again higher than the frozen model's. The
median is lower for aggregated, as above, and here also for P/D decode (3.79%
to 3.59%), where it got worse in the B+C replays.

## The same procedure on SGLang

The SGLang P/D example (job 5520049, same model and GPUs) scored with the same
split, model settings and planner's rule. The
[run record](provenance.md#workload-and-provenance) says which deployment that
job is and where its capture is kept. Its B+C was replayed by the analysis
script the rule was ported from. No aggregated SGLang capture was scored here.

| Role | B only (test passes) | B+C frozen seed | B+C online, planner rule | Frozen / online signed error |
| --- | ---: | ---: | ---: | ---: |
| P/D prefill | 3.88% / 2.96% / 10.51% (10,127) | 3.31% / 2.83% / 6.85% | 3.32% / 2.74% / 7.05% | +1.42% / +1.14% |
| P/D decode | 3.13% / 2.58% / 7.58% (305,795) | 4.98% / 4.33% / 11.11% | 4.39% / 3.58% / 10.51% | +3.61% / +2.14% |

On SGLang the online decode model beats the frozen seed (4.39% against 4.98%).
Its frozen seed was 3.61% high on the later half, which updating cut to 2.14%,
and its labels are fair: the label bias is 0.0%, and one of 639 admitted
labels is a pass before a publication gap.

## What this means

- **B only is the TRT-LLM result to quote, and only for the forward-only GPU
  label.** It is stable across three captures and was produced the same way
  as the SGLang numbers beside it.
- **B+C should not be presented as an accuracy gain on TRT-LLM.** With this
  workload the frozen model has the lower mean error in all nine replays under
  the Gym's rule and in 23 of 24 under the planner's rule. The exception is
  the aggregated seed-7 capture with the tick grid moved by 1.25 s (6.12%
  against 6.22%).
- **Two problems remain.** The first is the label bias on decode passes. On
  P/D decode it comes from records being published in bursts and accounts for
  most of the loss. On the aggregated worker it appears at some tick phases
  and is only partly tied to the bursts. A fix belongs in the TRT-LLM
  publishing path or in how the planner samples. Which layer holds the records back is not traced; the gap
  is close to the Dynamo TRT-LLM publisher's longest poll back-off (100 ms),
  which is a lead, not a finding. The second is the scatter that updating
  adds, up to about a point on the aggregated worker with fair labels. Its likely cause is the default update settings, which were not
  varied.

## Limits

- One model and one GPU type. The three captures of a topology ran back to
  back on one node, so the spread between them is not a day-to-day or
  node-to-node spread.
- The replay works out from the record times when a heartbeat would be the
  worker's latest record; it does not read heartbeats. A direct read of the
  three raw seed-11 captures, heartbeats included and from the first pass on
  (smoke passes included), picks exactly the labels the replay rule picks
  there (1,123 decode, 910 prefill and 694 aggregated). These counts differ
  from the later-capture table above (1,109, 912 and 697) because that replay
  starts at the first selected pass, 262 to 277 s later, which puts its tick
  grid 1.8 to 2.1 s out of step. The script of the direct read was not kept;
  the counts were reproduced by reading every raw record in order, with a
  record published in the same millisecond as a tick counted as read. The
  planner also passes heartbeats to its model, which the replay does not.
- The planner's default model is the regression model, not the GBDT, so "the
  planner's rule" here means its choice of labels only.
- The online settings are the defaults (64 recent labels, 0.1 history weight,
  an update after every label). They were not tuned.
- The control, the diagnostic and the tick-phase replays ran in the analysis
  script the rule was ported from. It admits the same labels as
  `adapt_gbdt.py --admission planner-tick`, checked row for row on one replay.
  The control and the diagnostic were run at one tick phase. That script, the
  label reporter, the scoring runner and the table generator are not in the
  repository; the [run record](provenance.md#tools-and-receipts) lists which
  tool wrote which receipt.
- The scored passes include the client's warmup and drain passes, as counted
  under Captures. The
  [released-label folder](../fpm_trtllm_agentx_iterlatency_20261202/README.md#how-it-was-scored)
  leaves the warmup out and holds the three seed-42 captures of this folder
  scored the same way; their B-only means change by 0.02 points or less.
- Replay was not run with these models, and no TTFT or TPOT is scored. The
  client's own latency figures are in the run record for context only.
- The SGLang numbers come from one P/D capture.
- The figures cannot be regenerated from this repository alone. The TRT-LLM
  captures and the per-pass prediction files are not published, and four
  scripts are missing: the analysis script, the label reporter, the scoring
  runner and the table generator of the bullet on the control, above. The
  repository holds the tools that validate, split, train and replay a
  capture, the guide's commands for them, and the receipts listed under
  [Files](#files).

## Files

- `capture-checks.md` and `provenance.md`: the capture checks and the run
  record.
- `tables.md`: every result table above, from Captures on, generated from the
  scoring run's receipts.
- `engine/aggregated.yaml`, `engine/pd.yaml`: the engine files the workers
  loaded, kept byte for byte. The P/D workers also got the override shown on
  the setup page (NIXL transceiver, 1,800 s transfer wait, 2 GiB host KV cache
  per rank). The comments in these files mention `launch.py`, the launch
  script that added that override, and an earlier pilot of 24 November 2026.
  Neither is published here. The 37.4M KV tokens those comments quote is that
  earlier pilot's figure; the run record gives the capacity of these jobs. The
  26.8M SGLang figure in the same comment has no record in this folder. The
  settings in both files start from TensorRT-LLM's test settings for this
  model, with the limits raised and prefix reuse turned on:
  [`deepseek_v41_serving.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/b96ba434e8a05e2ab52d2082bd8d70b1d844739b/tests/integration/defs/deepseek_v41_serving.py#L42-L75)
  at v1.4.0rc2, Apache-2.0, copyright NVIDIA.
- `receipts/6418388/aggregated.selfservice.json`,
  `receipts/6418391/prefill.selfservice.json` and
  `receipts/6418391/decode.selfservice.json`: the score receipts of the three
  captures with client seed 42, which the
  [folder for the released label](../fpm_trtllm_agentx_iterlatency_20261202/README.md)
  is compared with. Each holds the counts, the split and the scores of B only,
  of B+C with the planner's rule and of the later capture.
- `receipts/rescore.json`: a second scoring of those three captures on
  3 December 2026 (UTC), with the tools as committed. It has the hashes of
  those tools and, for each score receipt, how many fields and written files
  were compared and what differs. The
  [run record](provenance.md#workload-and-provenance) says why it was done,
  in its AISim row.

Of the receipts, only these three score receipts and `receipts/rescore.json`
are kept in the repository.
The runs wrote more: the score receipts of the other six captures, the
receipts of every replay, the label reports, the selections, the SGLang runs
and the files of the capture checks. They are in the private working copy. A
figure on these pages that comes from one of them has no receipt here;
`tables.md` holds the result tables generated from them.

The captures, the per-pass predictions and the checkpoints are not stored here.
