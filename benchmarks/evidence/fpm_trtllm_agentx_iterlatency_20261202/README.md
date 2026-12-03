<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# DeepSeek-V4.1-Flash on TRT-LLM with the released label: B only and B+C

Dynamo 1.7.0 as released publishes TRT-LLM's iteration timer as the label:
`wall_time = iterLatencyMS / 1000`. This folder scores that label. It repeats
one capture per role of the
[25 November runs](../fpm_trtllm_agentx_bc_20261126/README.md), which published
the forward-only GPU time through an unpublished Dynamo change. The label is
the one intended change: the image, engine files, worker arguments, workload,
client, client seed and scoring are the same. The jobs ran on other nodes of
the same cluster. Every pass is kept; nothing is filtered. The score is the
time of one pass, not TTFT, TPOT or Replay. What the timer measures, and the
passes behind the figures on the wait below, are in the
[timer report](iteration-timer.md).

- **B only.** The frozen model predicts the held-out half of a capture with a
  mean error of 6.0% (aggregated), 6.3% (P/D prefill) and 6.2% (P/D decode).
  The medians are 4.3%, 1.9% and 4.9%. With the forward-only label the means
  were 5.2%, 2.1% and 4.8%.
- **The label holds the wait for a request.** On an aggregated or prefill
  worker the first pass after an idle period carries the wait in its label.
  That is 50 of 251,982 aggregated passes and 193 of 52,867 prefill passes.
  They hold 11.9% and 30.9% of all label time. On the aggregated worker one
  pass, the first after the smoke requests, holds 7.5 of the 11.9 points;
  while the client sends, the share is 4.9%. At the lowest P/D load, 16 lanes,
  such passes hold 87% of the prefill worker's label time.
- **What that does to the model.** The model cannot predict those passes (64%
  and 70% mean error on them). It also learns the wait and predicts far too
  long for some ordinary passes. Prefill-only passes on the aggregated worker
  score 105% mean error with a 0.9% median.
- **Every label is longer, and decode error rises too.** Every label is now
  longer than the forward by host time. The decode worker's labels hold no
  wait, yet its median label is 9% longer than on 25 November and its mean
  error goes from 4.8% to 6.2%. On the aggregated worker most of the rise is
  on decode-only passes (5.2% to 5.8%).
- **B+C.** With the planner's rule the online model is less accurate than the
  frozen seed on the aggregated worker (7.7% against 6.4%) and on P/D decode
  (7.5% against 6.2%). On P/D prefill its mean is 0.2 points lower (3.6%
  against 3.8%) and its median and 95th percentile are higher.
- **Not repeated here.** The captures with client seeds 7 and 11, the
  tick-phase replays, the control with the FPM Gym's rule and guide step 5 on a
  later job. They remain in the 25 November folder, for the forward-only label.

## Deployment

| | |
| --- | --- |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash` at `fb2764a5cf321eaa5070ca8f9e892818f477c16d`, original checkpoint |
| Serving | Dynamo 1.7.0 and the TRT-LLM 1.4.0rc2 PyTorch backend, both as released. Each job hashed the four `dynamo.trtllm` files it served with; they equal the release's and none was replaced (`receipts/JOB/dynamo-release.json`) |
| Image | `nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime@sha256:f49b925f4b87dddc8e4ce22bfdfa263720608fcad57126b56fa240032b380157` |
| Hardware | B200. Aggregated: one worker on four GPUs. P/D: one prefill and one decode worker on four GPUs each, NIXL transfer |
| Parallelism | TP4, EP4, PP1, no attention DP, serial scheduling, no speculation |
| Limits | 262,144-token context, 256 running requests, prefix reuse on. The engine files are those of the 25 November runs, in [`engine/`](../fpm_trtllm_agentx_bc_20261126/engine/) |
| Workload | AgentX, streaming chat, as on 25 November: the same trace revision, client, source bundle and client seed 42. The [run record](../fpm_trtllm_agentx_bc_20261126/provenance.md#workload-and-provenance) of that folder describes them |
| Collected | 2 December 2026 (UTC) |

The [TRT-LLM setup page](../../../docs/perf-model/fpm-self-service/native-trtllm-setup.md)
has the launch commands and the capture checks. These runs follow it. Its
checks, run on this deployment with the released label, are in
[capture-checks.md](capture-checks.md).

## What differs from the 25 November runs

| | 25 November | 2 December |
| --- | --- | --- |
| Label | `gpuForwardTimeMS / 1000`, the GPU forward of one pass | `iterLatencyMS / 1000`, one turn of the worker's main loop |
| `dynamo.trtllm` files | Four replaced with those of an unpublished change | As released, none replaced |
| Worker environment | `DYN_TRTLLM_FPM_TIMING_SOURCE=gpuForwardTimeMS` | The variable is not set; the release does not read it |
| Captures per role | Three (client seeds 42, 7 and 11) | One (client seed 42) |
| Nodes | One set of B200 nodes | Other B200 nodes of the same cluster, from another node group |

Everything else was compared file by file with the 25 November seed-42 jobs
(6418388 and 6418391):

- The engine files, the job arguments, the image and the installed package
  versions are identical.
- Each worker's launch record differs only by the removed timing variable, the
  process ID and the job's namespace.
- The client's command plan differs only by its creation time and a temporary
  folder name.

The node is not controlled. The only check is indirect. Each pilot job also
ran a 15-minute AgentX rehearsal, with another client seed, on another node
than the capture. Against the first 15 minutes of the capture, the rehearsal's
median decode-only pass at batch sizes 1 to 3 differed by up to 1.9% on
25 November, which has one label, and by up to 2.5% on 2 December. Prefill
passes were not compared. The comparison was made on the unpublished captures
and has no receipt here.

## How it was scored

The procedure is the one of the
[25 November folder](../fpm_trtllm_agentx_bc_20261126/README.md#how-it-was-scored),
with the same tools and flags:

| Result | What is done |
| --- | --- |
| B only | Guide steps 2 and 3. The passes of each work kind alternate into a training and a test half. The model trains on one half and is scored, frozen, on the other. |
| B+C | The first half of the passes, in the order the worker produced them, trains the seed. The rest are replayed: each pass is predicted by the frozen seed and by the online model, then the online model is given the worker's latest published pass at each 5 s tick, and nothing when that record is 1 s old or more. |

Each score receipt records the label and the hashes of three scripts and of
the compiled model runtime (`receipts/JOB/ROLE.selfservice.json`).
`receipts/scoring-tools.json` has the hashes of the trainer and of the other
scripts.

The trainer and the runtime that scored are those of main commit
`5e05bba23e2edb25a50e9a08652a2f40618d1a0e`, which this branch was based on.
Main changed both before the branch merged it, so the trainer now in the
repository (`python/aisim/src/aisim_core/sdk/fpm_learned.py`) has another
hash. The three captures were therefore scored again on 3 December 2026
(UTC), with the tools as committed and a runtime built from the branch's Rust
sources. Every field of the three score receipts except `tools_sha256`, the
hashes of the tools, came out the same, and so did every selected half and
every per-pass prediction, byte for byte. The trained models differ in one
metadata field that the newer trainer adds. The second scoring's receipts
also carry one field that `adapt_gbdt.py` has gained since, `heartbeat_replay`
(`receipts/rescore.json`).

## Captures

| Role | Client seed | Job | Selected passes | B only: train / test | B+C: seed / replay |
| --- | ---: | --- | ---: | ---: | ---: |
| Aggregated | 42 | 6762899 | 251,982 | 125,992 / 125,990 | 125,991 / 125,991 |
| P/D prefill | 42 | 6762900 | 52,867 | 26,434 / 26,433 | 26,433 / 26,434 |
| P/D decode | 42 | 6762900 | 390,362 | 195,181 / 195,181 | 195,181 / 195,181 |

These are the busy passes after the four smoke requests. The smoke passes are
dropped: 66 (aggregated), 6 (P/D prefill) and 60 (P/D decode). The passes of
the AgentX client's own warmup before each tier and of the drain after it are
kept, as on 25 November; that folder's
[run record](../fpm_trtllm_agentx_bc_20261126/provenance.md#workload-and-provenance)
says why (rows "Client warmup" and "Drain"). Of the selected passes, the
client's warmup accounts for 224 (0.09%) on the aggregated worker, 6,949
(13.14%) on P/D prefill and 235 (0.06%) on P/D decode. The drain accounts for
8,246 (3.3%), 2,235 (4.2%) and 32,505 (8.3%). They are counted as in that run
record, each pass by its publication time.

| Job | Deployment | Lanes | Sending | Warmup | Completed | Errors | Prompt tokens | Output tokens | In flight |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6762899 | Aggregated | 15 | 3,600 s | 16 | 536 | 0 | 361 / 103,054 / 254,196 | 1 / 406.5 / 32,370 | 2.75 / 8 |
| 6762900 | P/D | 16 | 1,200 s | 16 | 132 | 0 | 488 / 83,273.5 / 246,807 | 2 / 382 / 26,571 | 1.61 / 4 |
| 6762900 | P/D | 32 | 1,200 s | 31 | 657 | 0 | 297 / 62,841 / 246,806 | 2 / 207 / 26,571 | 7.05 / 15 |
| 6762900 | P/D | 64 | 1,200 s | 62 | 629 | 0 | 295 / 92,574 / 250,307 | 2 / 385 / 26,571 | 22.07 / 37 |
| 6762900 | P/D | 128 | 1,200 s | 126 | 790 | 0 | 296 / 79,693 / 254,183 | 3 / 393.5 / 59,903 | 69.06 / 121 |

One row per client run, read from the client's own records, which are not
published here. Lanes is the requested concurrency (session lanes). Warmup is
the client's own warmup requests before the tier, not counted in Completed.
Prompt and output tokens are min / median / max over the completed requests,
as counted by the server. In flight is the mean / max number of requests in
flight as the client reported it.

Both jobs ended in the scheduler state COMPLETED with exit code 0:0, and every
supervised process (smoke client, AgentX client, workers, frontend) exited 0.
The AgentX client recorded no failed request in any tier. The shared validator
reports each of the three captures valid with no issues. No worker or frontend
log holds a line about a dropped, lagged or failed trace record. The exit
records, the validator's reports and the logs are not published here.

One warning. In job 6762900 PyTorch logged one failed GPU allocation on the
prefill worker, in the drain after the 64-lane tier (2,034,237,440 bytes
asked, 2,000,945,152 free on device 3). The worker kept running: the pass
counter has no gap, the client recorded no error and the worker exited 0. The
25 November folder records the same kind of warning for one of its jobs.

## B only

Mean / median / 95th-percentile error on the test half, beside the 25 November
capture with the same client seed.

| Role | Pass type | Forward-only GPU label (25 November) | Iteration timer (2 December) | Test passes |
| --- | --- | ---: | ---: | ---: |
| Aggregated | All | 5.17% / 3.47% / 16.37% | 6.01% / 4.29% / 16.64% | 125,990 |
| Aggregated | Decode-only | 5.24% / 3.50% / 16.46% | 5.84% / 4.32% / 16.66% | 123,267 |
| Aggregated | Mixed | 2.27% / 1.01% / 6.65% | 2.68% / 1.10% / 7.76% | 2,431 |
| Aggregated | Prefill-only | 3.49% / 0.67% / 14.84% | 105.28% / 0.94% / 659.33% | 292 |
| P/D prefill | All | 2.06% / 1.51% / 4.72% | 6.27% / 1.88% / 6.97% | 26,433 |
| P/D decode | All | 4.76% / 3.64% / 16.01% | 6.19% / 4.87% / 17.16% | 195,181 |

The test-pass counts are those of 2 December; the 25 November counts are in
[label-comparison.md](label-comparison.md). Two things move the numbers: the
wait for a request, which the label holds on some passes, and the host time
that every label now holds. The timer report takes them in turn:
[passes that follow an idle period](iteration-timer.md#passes-that-follow-an-idle-period)
and
[every label is longer than the forward](iteration-timer.md#every-label-is-longer-than-the-forward).

## B+C with the planner's rule

Here the planner rule uses busy publication age to approximate heartbeat
expiry; it does not replay recorded idle heartbeats. A queued busy snapshot
can be published less than a second before a tick even though a heartbeat
has already replaced it. These figures therefore describe the busy-only
sampling approximation, not exact Dynamo heartbeat replay. See the
[admission limits](../../../docs/perf-model/fpm-self-service/e2e-gbdt.md#5-optional-adapt-and-save).

Mean / median / 95th-percentile error on the replayed half.

| Role | Model | Forward-only GPU label (25 November) | Iteration timer (2 December) |
| --- | --- | ---: | ---: |
| Aggregated | Frozen seed | 5.17% / 3.34% / 17.61% | 6.42% / 5.05% / 16.75% |
| Aggregated | Online, planner rule | 6.03% / 3.01% / 20.50% | 7.74% / 4.93% / 23.10% |
| Aggregated | Labels admitted / idle ticks | 406 / 10 | 391 / 12 |
| P/D prefill | Frozen seed | 2.13% / 1.49% / 4.80% | 3.78% / 1.74% / 7.30% |
| P/D prefill | Online, planner rule | 2.22% / 1.52% / 5.18% | 3.57% / 1.82% / 7.44% |
| P/D prefill | Labels admitted / idle ticks | 419 / 12 | 418 / 12 |
| P/D decode | Frozen seed | 4.76% / 3.45% / 15.58% | 6.22% / 4.84% / 16.61% |
| P/D decode | Online, planner rule | 6.61% / 4.15% / 21.94% | 7.49% / 5.19% / 22.67% |
| P/D decode | Labels admitted / idle ticks | 584 / 61 | 578 / 41 |

- **Aggregated and P/D decode.** The online model is less accurate than the
  frozen seed, by 1.3 points of mean error each. On 25 November it was less
  accurate too, by 0.9 and 1.9 points.
- **P/D prefill.** The online model's mean is 0.2 points lower than the frozen
  seed's, and its median and 95th percentile are higher. The frozen seed
  starts from a worse place here. Its training half is the low-load part of
  the capture and holds 192
  [passes after an idle period](iteration-timer.md#passes-that-follow-an-idle-period),
  which carry 46% of its label time. The replayed half holds one. The frozen seed predicts 35 of
  the replayed passes at more than twice their label; the online model 29.
- **No wait was admitted as a label on the aggregated and prefill workers.**
  The planner's rule takes the worker's latest published pass at a tick and
  nothing when that record is a second old. None of the 391 and 418 admitted
  labels follows an idle period, and none is a second long. That is chance,
  not a property of the rule: a tick admits the pass after an idle period
  whenever it falls between that pass and the next record. The replayed
  halves hold only 12 and 1 such passes, so this replay does not show what an
  online model does when it reads a wait. On the decode worker 24 of 578
  admitted labels follow an idle period, all under a second.
- **Decode labels are still read unevenly.** 282 of the 578 admitted decode
  labels are the last record before a gap in publication, and the admitted
  labels are 4.1% slower than a fair sample. These figures come from the
  replay's label report, which is not published here. The 25 November folder
  [explains this](../fpm_trtllm_agentx_bc_20261126/README.md#why-the-online-model-is-worse-here).

[tables.md](tables.md) has every table of this scoring, including B+C by pass
type on the aggregated worker and the passes after an idle period in each
replay. One figure there needs care: the label bias of the P/D prefill worker
(-5.4%) is set by two admitted labels of about 75 ms that the frozen seed
predicts at 831 ms. Without them it is -0.6%.

## What this means

- **The procedure works with the released label.** Capture, validation,
  training, frozen evaluation and the online replay ran unchanged on all three
  roles, and the capture checks passed.
- **Read the median beside the mean.** On the prefill worker about 200 of the
  26,433 test passes carry 58% of the summed error: the 92 that follow an idle
  period and 114 others predicted at more than twice their label. Without
  them the mean is 2.6%. On the aggregated worker the effect is almost all in
  prefill-only passes and adds about 0.2 points to the mean over all passes.
  The typical pass is predicted somewhat worse than with the forward-only
  label: medians of 4.3% against 3.5% (aggregated), 1.9% against 1.5%
  (prefill) and 4.9% against 3.6% (decode).
- **Low load is where the label is furthest from the work.** At 16 lanes most
  of the prefill worker's label time is waiting
  ([where the waits are](iteration-timer.md#where-the-waits-are)). A capture
  taken at high load holds little of it.
- **Do not quote a mean for prefill-only passes on an aggregated worker.** It
  is 105% with a 0.9% median. They are 585 of the 251,982 selected passes.
- **B only remains the result to quote.** Updating online did not help on the
  aggregated and decode workers, and helped the mean by 0.2 points on the
  prefill worker.

## Limits

- **One capture per role.** The 25 November runs had three per role. Their
  B-only means agreed within 0.3 points. Their B+C means did not: on the
  aggregated worker the frozen seed ranged from 4.9% to 6.2% and the online
  model from 6.0% to 7.4%. The aggregated B+C figures here (6.4% and 7.7%)
  are close to that range, so one capture does not show how much of their
  change is the label. Neither spread was measured for this label.
- **One deployment and one workload.** The same as on 25 November: one model,
  one set of limits, AgentX only.
- **The node differs** from the 25 November captures, and its effect is not
  separated from the label's.
- **No filter was tried on these captures.** The scores say what a model gets
  from the labels as published. How much an idle filter would recover was not
  measured on them.
- **Waits under a second are not counted.** The count of
  [passes after an idle period](iteration-timer.md#passes-that-follow-an-idle-period)
  uses the worker's idle record, which it publishes only after a second
  without a pass.
- **The SGLang comparison is not on the same footing.** SGLang's label is its
  forward time and holds no wait. [tables.md](tables.md) repeats the SGLang
  rows of the 25 November folder with that caveat.
- **Not rerun:** the tick-phase replays, the control with the FPM Gym's rule
  and guide step 5 on a later job.
- **Replay** with a TRT-LLM model has not been run.
- **The figures cannot be regenerated from this repository alone.** The
  captures and the per-pass prediction files are not published, and the
  scripts that ran the scoring tools in order are not in the repository.
  [Files](#files) says what is kept and which tools scored.

## Files

- [iteration-timer.md](iteration-timer.md): the timer report. What the
  iteration timer measures, the passes that follow an idle period and what
  they do to the scores.
- [capture-checks.md](capture-checks.md): the pilot checks with the released
  label (jobs 6751332 and 6751333).
- [tables.md](tables.md): every table of the scoring, written by
  `results_tables.py` of the rerun package from the scoring run's receipts.
- [label-comparison.md](label-comparison.md): the two labels side by side for
  client seed 42, written by `compare_labels.py` from the receipts of both
  scoring runs.
- `receipts/6762899/` (aggregated) and `receipts/6762900/` (P/D):
  - `ROLE.selfservice.json`: label, tool hashes, splits and every score.
  - `ROLE.after-idle.json`: the passes after an idle period, their label time
    and the error on them. `ROLE.after-idle-by-tier.json` (aggregated and
    prefill) counts them per part of the capture.
    `prefill.first-chunk-example.json` is the first-chunk example of the
    timer report, for both labels.
  - `dynamo-release.json`: the hashes of the four `dynamo.trtllm` files the
    job served with, beside the release's.
- `receipts/6751332/` and `receipts/6751333/`: the pilot's timing and reuse
  reports and its `dynamo-release.json`. [capture-checks.md](capture-checks.md)
  describes them.
- `receipts/MANIFEST.json`: each receipt above, `tables.md` and
  `label-comparison.md`, with its source in the private working copy and its
  hash. In the six files it marks as edited, the local path prefix was
  removed.
- `receipts/scoring-tools.json`: hashes of the trainer and of the rerun
  package's scoring scripts, taken when the receipts were copied.
- [receipts/trainer-source.json](receipts/trainer-source.json): the published
  trainer source matching that recorded hash, bound to each iteration-timer
  score receipt's B-only and B+C sections by SHA-256.
- [receipts/rescore.json](receipts/rescore.json): the second scoring, with
  the tools as committed. It has the hashes of those tools and, for each
  score receipt, how many fields and written files were compared and what
  differs.

Only these receipts, the trainer source binding and the record of the second
scoring are kept in the repository. The runs wrote more: the validator's
reports, the selections, the replay and label reports, the window
and exit records, the worker logs, the pilot's raw records and the after-idle
report on the 25 November captures. They are in the private working copy, with
the captures and the per-pass prediction files. A figure on these pages that
comes from one of them has no receipt here.
Paths that begin `evidence/` in the receipts (the `capture` fields) are
folders of the private working copy.

The scoring used this repository's `validate_native_capture.py`,
`prepare_native_training.py`, trainer and `adapt_gbdt.py`. Each
`ROLE.selfservice.json` holds the hashes of the three scripts and of the
compiled model runtime; the trainer's hash is in
`receipts/scoring-tools.json`. The scripts that ran them in order and wrote
the other reports (`score_selfservice.py`, `after_idle.py`,
`after_idle_by_tier.py`, `first_chunk_example.py`, `label_bias.py`,
`results_tables.py`, `compare_labels.py`) belong to the rerun package and are
not in this repository.

The trainer hash recorded in `scoring-tools.json` is
`653ea3b2f07385b0d576c75d53cf84787d75f6b209d54e9dd109ca4026b79e52`;
the committed trainer at `f4cd5d9cd374bc3dfcc3be0ab57f3b5a6be9ef66` hashes to
`db2038c96ae8e089376b13965f9d066007301a580e17fabbd80d85866fc52a84`.
The recorded trainer bytes match the published
[source snapshot at `f85518b36f5488a4c8f6c9553a85d523f173bbb6`](https://github.com/ai-dynamo/aisim/blob/f85518b36f5488a4c8f6c9553a85d523f173bbb6/python/aisim/src/aisim_core/sdk/fpm_learned.py).
That commit is an ancestor of the reviewed head. This identifies the trainer
snapshot by content, not the scoring working tree's revision. The hashes
recorded for the three scripts and for the trainer equal this branch's files
at commit `008e124668cc6b1147350c462030ee309758884b`, its last commit before
it merged main. The trainer and two of the scripts are also main's at
`5e05bba23e2edb25a50e9a08652a2f40618d1a0e`; `adapt_gbdt.py` was this
branch's.

The receipts describe that older trainer snapshot. The tool hashes alone
cannot establish equivalent training or predictions with the current trainer,
so the second scoring ran it: the committed tools, on the same captures, gave
the same scores and the same per-pass predictions
([receipts/rescore.json](receipts/rescore.json)). Scoring again still needs
the rerun package's scripts and the captures, which are not published
([Limits](#limits)).

Verify the trainer snapshot independently from the repository root:

```bash
git show f85518b36f5488a4c8f6c9553a85d523f173bbb6:python/aisim/src/aisim_core/sdk/fpm_learned.py | sha256sum
```
