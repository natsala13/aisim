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
the same cluster. The passes of the AgentX client's own warmup are left out
of the scores, as the repository's
[benchmark guidelines](../../../docs/perf-model/collector/README.md#benchmark-guidelines)
ask; nothing else is filtered. The score is the time of one pass, not TTFT,
TPOT or Replay. What the timer measures, and the
passes behind the figures on the wait below, are in the
[timer report](iteration-timer.md).

- **B only.** The frozen model predicts the held-out half of a capture with a
  mean error of 5.9% (aggregated), 4.8% (P/D prefill) and 6.2% (P/D decode).
  The medians are 4.3%, 1.8% and 4.9%. With the forward-only label the means
  were 5.2%, 2.0% and 4.7%.
- **The label holds the wait for a request.** On an aggregated or prefill
  worker the first pass after an idle period carries the wait in its label.
  That is 49 of 251,758 aggregated passes and 189 of 45,918 prefill passes.
  They hold 4.8% and 27.1% of all label time. At the lowest P/D load, 16
  lanes, such passes hold 87% of the prefill worker's label time.
- **What that does to the model.** The model cannot predict those passes (60%
  and 78% mean error on them). It also learns the wait and predicts far too
  long for some ordinary passes. Prefill-only passes on the aggregated worker
  score 100% mean error with a 2.5% median.
- **Every label is longer, and decode error rises too.** Every label is now
  longer than the forward by host time. The decode worker's labels hold no
  wait, yet its median label is 9% longer than on 25 November and its mean
  error goes from 4.7% to 6.2%. On the aggregated worker most of the rise is
  on decode-only passes (5.2% to 5.8%).
- **B+C.** With the planner's rule the online model is less accurate than the
  frozen seed on all three roles: 7.2% against 6.3% (aggregated), 3.9%
  against 3.8% (P/D prefill) and 7.7% against 6.2% (P/D decode).
- **Client warmup.** An earlier version of this folder kept the warmup
  passes. [Leaving out the client's warmup](#leaving-out-the-clients-warmup)
  shows both sets of scores.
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
with one change: the selection leaves out the client's warmup.

| Result | What is done |
| --- | --- |
| Selection | Every busy pass after the smoke requests, without the passes published during a client warmup. A warmup runs from the client's "warmup started" log line to its first measured request, once before each load tier. |
| B only | Guide steps 2 and 3. The selected passes of each work kind alternate into a training and a test half. The model trains on one half and is scored, frozen, on the other. |
| B+C | The first half of the selected passes, in the order the worker produced them, trains the seed. The rest are replayed: each pass is predicted by the frozen seed and by the online model, then the online model is given the worker's latest published pass at each 5 s tick, and nothing when that record is 1 s old or more. |

A P/D capture holds four tiers, so its selection has several line ranges per
trace file. `prepare_native_training.py` accepts them
([guide step 2](../../../docs/perf-model/fpm-self-service/e2e-gbdt.md#2-check-and-prepare-the-data)).

The captures were scored on 3 December 2026 (UTC) with this repository's
tools as they are at this change, and a model runtime built from the
repository's Rust sources. Each score receipt
(`receipts/JOB/ROLE.selfservice.json`) records the label, the warmup periods
left out with their pass counts, and the hashes of the validator,
`prepare_native_training.py`, `adapt_gbdt.py`, the trainer and the compiled
runtime.

**The 25 November columns.** For the comparison, the three 25 November
captures with client seed 42 were scored again the same way, without their
client warmup (`receipts/gpu-label-control/`). Their figures on these pages
therefore differ a little from that folder's own tables, which keep the
warmup.

### Leaving out the client's warmup

The first version of this folder kept the warmup passes, as the 25 November
folder does. Scored both ways with the same tools, mean / median error:

| Role | Warmup passes | B only, kept | B only, left out | B+C frozen / online, kept | B+C frozen / online, left out |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 224 of 251,982 | 6.01% / 4.29% | 5.91% / 4.29% | 6.42% / 7.74% | 6.26% / 7.17% |
| P/D prefill | 6,949 of 52,867 | 6.27% / 1.88% | 4.78% / 1.82% | 3.78% / 3.57% | 3.79% / 3.90% |
| P/D decode | 235 of 390,362 | 6.19% / 4.87% | 6.16% / 4.91% | 6.22% / 7.49% | 6.20% / 7.67% |

The B+C columns give mean error only. The "kept" figures are those of the
first version of this folder, whose receipts are in the repository's history;
a control run reproduced them exactly before the warmup passes were dropped.

- **Aggregated and decode.** Under 0.1% of the passes are warmup, and the
  B-only scores move by 0.1 points or less: the aggregated mean drops by 0.1
  points, and the aggregated median and both decode figures move by under
  0.05 points.
- **P/D prefill.** 13% of the passes are warmup. The mean drops by 1.5 points
  and the median hardly moves: the warmup held the first pass after each
  pause between tiers, whose labels carry waits of 63 to 286 s, and such
  passes weigh on a mean.
- **B+C on P/D prefill.** With the warmup kept, the online model's mean was
  0.2 points lower than the frozen seed's. Without it the online model is
  0.1 points higher, as on the other two roles.

## Captures

| Role | Client seed | Job | Selected passes | B only: train / test | B+C: seed / replay |
| --- | ---: | --- | ---: | ---: | ---: |
| Aggregated | 42 | 6762899 | 251,758 | 125,880 / 125,878 | 125,879 / 125,879 |
| P/D prefill | 42 | 6762900 | 45,918 | 22,959 / 22,959 | 22,959 / 22,959 |
| P/D decode | 42 | 6762900 | 390,127 | 195,064 / 195,063 | 195,063 / 195,064 |

These are the busy passes after the four smoke requests, without the client's
warmup.

- **Smoke passes, dropped:** 66 (aggregated), 6 (P/D prefill) and 60 (P/D
  decode).
- **Client warmup passes, dropped:** 224 (aggregated), 6,949 (P/D prefill)
  and 235 (P/D decode). Each score receipt lists them per tier under
  `client_warmups_excluded`. A pass is placed by its publication time.
- **Drain passes, kept:** 8,246 (3.3% of the selected passes), 2,235 (4.9%)
  and 32,505 (8.3%). The worker serves them like any other pass. They are
  counted as in the 25 November
  [run record](../fpm_trtllm_agentx_bc_20261126/provenance.md#workload-and-provenance).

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
capture with the same client seed, scored the same way.

| Role | Pass type | Forward-only GPU label (25 November) | Iteration timer (2 December) | Test passes |
| --- | --- | ---: | ---: | ---: |
| Aggregated | All | 5.17% / 3.47% / 16.37% | 5.91% / 4.29% / 16.63% | 125,878 |
| Aggregated | Decode-only | 5.24% / 3.50% / 16.46% | 5.84% / 4.32% / 16.66% | 123,267 |
| Aggregated | Mixed | 2.27% / 1.01% / 6.65% | 2.68% / 1.10% / 7.76% | 2,431 |
| Aggregated | Prefill-only | 3.21% / 0.56% / 9.91% | 99.84% / 2.51% / 447.32% | 180 |
| P/D prefill | All | 2.05% / 1.53% / 4.74% | 4.78% / 1.82% / 6.65% | 22,959 |
| P/D decode | All | 4.74% / 3.64% / 15.97% | 6.16% / 4.91% / 17.12% | 195,063 |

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
| Aggregated | Frozen seed | 5.32% / 3.50% / 17.43% | 6.26% / 4.95% / 16.87% |
| Aggregated | Online, planner rule | 6.67% / 4.05% / 20.93% | 7.17% / 4.69% / 21.27% |
| Aggregated | Labels admitted / idle ticks | 406 / 10 | 388 / 14 |
| P/D prefill | Frozen seed | 2.07% / 1.50% / 4.73% | 3.79% / 1.73% / 7.88% |
| P/D prefill | Online, planner rule | 2.14% / 1.54% / 5.12% | 3.90% / 1.79% / 7.67% |
| P/D prefill | Labels admitted / idle ticks | 365 / 68 | 364 / 69 |
| P/D decode | Frozen seed | 4.67% / 3.43% / 15.16% | 6.20% / 4.88% / 16.55% |
| P/D decode | Online, planner rule | 6.60% / 4.05% / 22.27% | 7.67% / 5.20% / 22.67% |
| P/D decode | Labels admitted / idle ticks | 558 / 104 | 552 / 67 |

- **Aggregated and P/D decode.** The online model is less accurate than the
  frozen seed, by 0.9 and 1.5 points of mean error. On 25 November it was
  less accurate too, by 1.3 and 1.9 points.
- **P/D prefill.** The online model's mean is 0.1 points higher than the
  frozen seed's and its median is higher too; its 95th percentile is lower.
  The seed's training half is the low-load part of the capture. It holds all
  189
  [passes after an idle period](iteration-timer.md#passes-that-follow-an-idle-period),
  which carry 43% of its label time; the replayed half holds none. The frozen
  seed and the online model each predict 31 of the replayed passes at more
  than twice their label.
- **No wait was admitted as a label.** The planner's rule takes the worker's
  latest published pass at a tick and nothing when that record is a second
  old. None of the 388, 364 and 552 admitted labels follows an idle period,
  and none is a second long. That is chance, not a property of the rule: a
  tick admits the pass after an idle period whenever it falls between that
  pass and the next record. The replayed halves hold only 12, 0 and 1 such
  passes, so this replay does not show what an online model does when it
  reads a wait.
- **Decode labels are still read unevenly.** 235 of the 552 admitted decode
  labels are the last record before a gap in publication, and the admitted
  labels are 2.4% slower than a fair sample ([tables.md](tables.md), "The
  labels the planner rule admitted"). The 25 November folder
  [explains this](../fpm_trtllm_agentx_bc_20261126/README.md#why-the-online-model-is-worse-here).

[tables.md](tables.md) has every table of this scoring, including B+C by pass
type on the aggregated worker and the passes after an idle period in each
replay.

## What this means

- **The procedure works with the released label.** Capture, validation,
  training, frozen evaluation and the online replay ran unchanged on all three
  roles, and the capture checks passed.
- **Read the median beside the mean.** On the prefill worker 171 of the
  22,959 test passes carry 47% of the summed error: the 97 that follow an
  idle period and 74 others predicted at more than twice their label. Without
  them the mean is 2.6%. On the aggregated worker the effect is almost all in
  prefill-only passes and adds about 0.1 points to the mean over all passes.
  The typical pass is predicted somewhat worse than with the forward-only
  label: medians of 4.3% against 3.5% (aggregated), 1.8% against 1.5%
  (prefill) and 4.9% against 3.6% (decode).
- **Low load is where the label is furthest from the work.** At 16 lanes most
  of the prefill worker's label time is waiting
  ([where the waits are](iteration-timer.md#where-the-waits-are)). A capture
  taken at high load holds little of it.
- **Do not quote a mean for prefill-only passes on an aggregated worker.** It
  is 100% with a 2.5% median. They are 361 of the 251,758 selected passes.
- **B only remains the result to quote.** Updating online did not help on any
  of the three roles.

## Limits

- **One capture per role.** The 25 November runs had three per role. With
  the warmup kept, their B-only means agreed within 0.3 points. Their B+C
  means did not: on the aggregated worker the frozen seed ranged from 4.9% to
  6.2% and the online model from 6.0% to 7.4%. The aggregated B+C figures
  here (6.3% and 7.2%) are close to that range, so one capture does not show
  how much of their change is the label. Neither spread was measured for this
  label.
- **One deployment and one workload.** The same as on 25 November: one model,
  one set of limits, AgentX only.
- **The node differs** from the 25 November captures, and its effect is not
  separated from the label's.
- **No idle filter was tried on these captures.** Apart from the client's
  warmup, the scores say what a model gets from the labels as published. How
  much an idle filter would recover was not measured on them.
- **Only the warmup is left out.** The drain passes and the first pass after
  an idle period while the client sends are kept.
- **Waits under a second are not counted.** The count of
  [passes after an idle period](iteration-timer.md#passes-that-follow-an-idle-period)
  uses the worker's idle record, which it publishes only after a second
  without a pass.
- **The SGLang comparison is not on the same footing.** SGLang's label is its
  forward time and holds no wait, and the SGLang rows keep the client's
  warmup. [tables.md](tables.md) repeats the SGLang rows of the 25 November
  folder with the first caveat.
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
  - `ROLE.selfservice.json`: label, the warmup periods left out, tool hashes,
    splits and every score.
  - `ROLE.after-idle.json`: the passes after an idle period, their label time
    and the error on them. `ROLE.after-idle-by-tier.json` (aggregated and
    prefill) counts them per part of the capture.
    `prefill.first-chunk-example.json` is the first-chunk example of the
    timer report, for both labels.
  - `dynamo-release.json`: the hashes of the four `dynamo.trtllm` files the
    job served with, beside the release's.
- `receipts/gpu-label-control/6418388/` and `6418391/`: the score receipts of
  the 25 November seed-42 captures, scored without their client warmup. They
  are the forward-only columns of these pages.
- `receipts/6751332/` and `receipts/6751333/`: the pilot's timing and reuse
  reports and its `dynamo-release.json`. [capture-checks.md](capture-checks.md)
  describes them.
- `receipts/MANIFEST.json`: each receipt above, `tables.md` and
  `label-comparison.md`, with its source in the private working copy and its
  hash. In the files it marks as edited, the local path prefix was removed.
- `receipts/scoring-tools.json`: hashes of the rerun package's report
  scripts, taken when the receipts were copied.

Only these receipts are kept in the repository. The runs wrote more: the
validator's reports, the selections, the replay and label reports, the window
and exit records, the worker logs, the pilot's raw records and the after-idle
reports on the 25 November captures. They are in the private working copy,
with the captures and the per-pass prediction files. A figure on these pages
that comes from one of them has no receipt here.
Paths that begin `evidence/` in the receipts (the `capture` fields) are
folders of the private working copy.

The scoring used this repository's `validate_native_capture.py`,
`prepare_native_training.py`, trainer and `adapt_gbdt.py`; each
`ROLE.selfservice.json` holds their hashes and the compiled runtime's. The
scripts that ran them in order and wrote the other reports
(`score_selfservice.py`, `stage_windows.py`, `select_after_smoke.py`,
`after_idle.py`, `after_idle_by_tier.py`, `first_chunk_example.py`,
`label_bias.py`, `results_tables.py`, `compare_labels.py`) belong to the rerun
package and are not in this repository. Scoring again needs them and the
captures, which are not published ([Limits](#limits)).
