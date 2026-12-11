<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Run record for the TRT-LLM AgentX captures

This page records what the
[benchmark guidelines](../../../docs/perf-model/collector/README.md#benchmark-guidelines)
ask to be kept with a measurement. The results are in the [README](README.md).

Each value is marked **measured** (read from a job or runtime record),
**declared** (a requested setting) or **derived** (computed from records; the
note says how). **null** means no record holds the value. The run records
these tables were read from are not published here, and node, user and path
names are left out.

## Workload and provenance

| Topic | Value | Kind |
| --- | --- | --- |
| Workload shape | Derived from traces. The AgentX client replays recorded agent sessions from the Hugging Face dataset `semianalysisai/cc-traces-weka-062126-256k` at revision `8fecd2fc56694469f758f0afbbb6335ad3043740`: 393 recorded sessions (roots), rebuilt into 9,602 conversations and 68,266 turns. | measured |
| Client | `SemiAnalysisAI/agentx-harness` at `754356e9a39acc6cc6afb242d123bb57c3fb6f75` with its pull request 50 (`fbcfc8923e46d489621d177c50fe05fe792213eb`); it reports itself as aiperf 0.12.0. The client prepared for the SGLang example was reused as it was. It includes a session-lifecycle patch to three client modules that is not in this repository and is identified here only by its hash (patch sha256 `a0131ff5ec13b4bf8af83b91ba14f4110b0e91befbfd68847c0861871d454323`). | measured; the reuse is declared |
| Requests | Scenario `inferencex-agentx-mvp`: streaming chat completions, token counts taken from the server, `ignore_eos:true`, cache-bust `first_turn_prefix`. | declared |
| Arrival | Closed loop, no request rate (the client logs `timing_mode=agentic_replay`). The client keeps N session lanes open. Each lane replays one session turn by turn with the recorded delays, idle gaps capped at 10 s, starting 25 to 75% of the way into the session. | measured; the settings are declared |
| Concurrency and duration | Aggregated: 15 lanes for 3,600 s of sending. P/D: 16, 32, 64 and 128 lanes for 1,200 s each, back to back on the same workers. A lane is a session, not a request in flight. The mean number of requests in flight was 1.9 to 2.8 (aggregated) and 1.5 to 1.6, 6.8 to 8.4, 21.8 to 28.5 and 61.9 to 77.5 (the four P/D tiers). | declared; requests in flight are measured |
| Seeds | Client seeds 42, 7 and 11: one per job, the same three for aggregated and P/D. | declared |
| Requests and errors | 456 to 537 completed requests per aggregated job, 2,241 to 2,550 per P/D job (table below). No client errors, cancelled requests or context-overflow skips in any of the 15 tier runs. | measured; the P/D per-job totals are derived (sums over the four tiers) |
| Token lengths | Prompt: 169 to 254,207 tokens; the tier medians run from about 60,800 to 103,200. Output: 1 to 59,903 tokens; tier medians from about 206 to 442. Counts are the server's. | measured |
| Capture checks | Run in two separate jobs before the measured ones (6406962 aggregated, 6406963 P/D): 41 requests each on workers with a raw-statistics tap, then a 15-minute AgentX rehearsal. No pass from those jobs is in a scored capture. | measured |
| Smoke | Four requests at the start of every measured job: prompts of 128, 46, 41 and 24,576 tokens (12,288 for the last on P/D), 16 output tokens each. Their passes are dropped: 66 busy passes (aggregated), 6 (P/D prefill) and 60 (P/D decode) per job. The cut is five seconds after the last smoke response, not at it: the last two or three smoke passes of each aggregated and decode worker were published 2 to 20 ms after that response, here and in the 2 December jobs. The setup page's `smoke_boundary.py` cuts at the first idle record that comes after the last smoke response and after the last smoke pass. It leaves out the same 66, 6 and 60 passes in each of the nine role captures here and the three of 2 December; the last pass it counts as smoke was published 57 to 62 ms before the response (prefill) or 11 to 20 ms after it (aggregated and decode), and the first pass after the boundary 259 to 287 s after it, far past the five-second wait the tool requires. | measured; the comparison with `smoke_boundary.py` was added on 3 December (UTC) |
| Client warmup | Kept on purpose. The only passes dropped as worker warm-up are the smoke passes of the row above, the first passes a new worker serves. The client's warmup is a phase of the client: before each tier it sends 14 to 140 requests that it does not count among its completed requests. The worker serves them after the smoke, like any other request, and the model is scored on passes, not on requests. [Step 2 of the guide](../../../docs/perf-model/fpm-self-service/e2e-gbdt.md#2-check-and-prepare-the-data) excludes smoke rows and asks to state whether warmup and drain are included; the SGLang comparison capture was scored the same way. The client's warmup passes are 0.07 to 0.09% of the selected aggregated passes, 0.06% of P/D decode and 13.0 to 13.7% of P/D prefill. In this folder the scores were not computed without these passes. The three seed-42 captures were later scored without them, for the comparison in the [released-label folder](../fpm_trtllm_agentx_iterlatency_20261202/README.md#how-it-was-scored): the B-only mean error is then 5.17% (aggregated), 2.05% (P/D prefill) and 4.74% (P/D decode), against 5.17%, 2.06% and 4.76% here. | derived; the request counts are measured; the choice is declared |
| Graph capture | Kept. The worker logs record the CUDA graph sizes that were asked for and no line about a graph being captured, so the passes that captured a graph cannot be told apart and none was dropped. Their number is null. | null |
| Drain | Kept, for the same reason as the client's warmup: the worker serves these passes like any other, and the model is scored on passes. Passes that finish after the client stops sending are 0.9 to 3.5% (aggregated), 4.1 to 4.4% (P/D prefill) and 8.8 to 16.4% (P/D decode) of the selected passes. | derived; the choice is declared |
| Cache at the start | Every job starts new worker processes with prefix reuse on (128-token blocks, no partial reuse). The worker is not restarted between the smoke and AgentX, and the run has no eviction step, so when AgentX starts the cache holds at most what the four smoke requests left. The four P/D tiers share one worker lifetime, so each later tier starts with what the earlier tiers left. Eviction inside the engine during a run was not recorded. | measured; the missing eviction step is declared; the cache content is derived |
| Reuse during the run | Share of prompt tokens the server reported as cached: 27.7 to 39.7% (aggregated); 35.6 to 46.4%, 5.2 to 8.0%, 0.8 to 1.3% and 2.3 to 2.7% (P/D tiers 16 to 128). After the smoke a P/D prefill worker computed 216 to 223 million prompt tokens, 5.0 to 5.2 times its KV capacity of 43.07 million tokens, so cache blocks were reused for new content during the run. An aggregated worker computed 29 to 43 million against a capacity of 42.2 to 42.4 million. | measured; the comparison with capacity is derived |
| Timed region | `gpuForwardTimeMS / 1000`: TRT-LLM's time for the GPU forward pass of one scheduled batch, one value per engine iteration. Each worker logged this timer at start. Where TRT-LLM starts and stops it is in its [executor source](https://github.com/NVIDIA/TensorRT-LLM/blob/b96ba434e8a05e2ab52d2082bd8d70b1d844739b/tensorrt_llm/_torch/pyexecutor/py_executor.py#L5060-L5065) and was not checked again for this folder. | measured |
| Not timed | Model load and startup, idle iterations and heartbeats, queue snapshots, the host part of an iteration, and everything outside the worker (frontend, tokenization, detokenization, network). In the capture checks the iteration timer was a median 0.8 ms (aggregated and decode) and 2.5 ms (prefill) longer than the label. | derived |
| Missing labels | None. Every worker reported 0 busy passes without a valid GPU time, and no capture has a gap in the pass counter. | measured |
| Ranks | A worker is one engine on four GPUs: four MPI ranks in one tensor-parallel group, no attention DP. It publishes one record per pass, tagged attention-DP rank 0, so nothing is combined over ranks (`--join-ranks none`). Prefill and decode workers are scored separately. Per-rank times were not recorded. | measured |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash` at `fb2764a5cf321eaa5070ca8f9e892818f477c16d`, weights and tokenizer. | declared |
| Image | `nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime@sha256:f49b925f4b87dddc8e4ce22bfdfa263720608fcad57126b56fa240032b380157`, the digest on the setup page. The jobs ran a squashfs import of it. Each job's record carries that file's hash (`35e27ecc876f459772b37826b2ca27ed10d24c703aa1d4b021199a35de1ff92d`), copied from the hash stored when the image was imported; the jobs did not hash the file again, and it is not the registry digest. Installed packages: ai-dynamo 1.7.0, tensorrt-llm 1.4.0rc2. | declared; the packages are measured; the file hash was measured at import |
| Dynamo | v1.7.0 (`1a96a04cc606e5f36c5a473f5127cf9b860679c2`) with the four `dynamo.trtllm` files of `a00ba2c9b06ad7fd16028665da8f3edcdd19218d`, a commit of an unpublished Dynamo change. Each job recorded the sha256 of the files it replaced and of the files it installed; they match those two commits. | measured; the match is derived |
| AISim | The score receipts record no AISim commit and no script hash. `adapt_gbdt.py` ran the planner-rule and later-capture replays before its `--admission planner-tick` option was committed. The rule as committed reproduces, row for row, the labels admitted in all 12 of those replays. The replays ran a release build of the Rust model (sha256 `2c793012ecdced0317ecbe805c59f07df4a6eec09951a8b7e1d5e7a9d86ad003`), built from the Rust sources of `5e05bba23e2edb25a50e9a08652a2f40618d1a0e` on main, which the branch was based on. The branch changed neither those sources nor the trainer until it merged main on 2 December; main had changed both by then. On 3 December (UTC) the three captures of client seed 42, whose score receipts are kept here, were scored again with the tools as committed and a runtime built from the branch's Rust sources. The comparison covers every field of those three score receipts, guide step 5 on the later job included: 141, 87 and 87 fields, none of which differs. These receipts have no `tools_sha256`; the second ones do, and it is the one field the comparison leaves out. Every selected half and every per-pass prediction is the same too, byte for byte. Two things are not the same. Besides `tools_sha256`, the second receipts carry three fields the first do not have, `label` and two `heartbeat_replay` entries. The trained models have one more metadata field, `nextn`, with every other value equal (`receipts/rescore.json`). The analysis script that ran the control, the diagnostic and the tick-phase replays wrote the library's hash into their receipts as `runtime_library`. `adapt_gbdt.py` does not write that field; it was run with the same library. | measured; the source of the build and the row-for-row check are derived; the `adapt_gbdt.py` library is declared; the second scoring is measured |
| Raw data | The captures are on the cluster scratch file system and in a private working copy. They are not published. The scoring run recorded the sha256 of each of the 18 capture files; that record is not published here either. The client's raw request exports stayed on the cluster. | measured |
| SGLang comparison capture | Job 5520049, run on 1 November 2026 (UTC). It is the deployment in the SGLang column of [Tested identities](../../../docs/perf-model/fpm-self-service/native-pd-setup.md#tested-identities): the same model revision, image digest `sha256:b9ddf09444b4c454605b68ab2dbd7e99b6bdbe5fa7a459935edaa78c61592549`, SGLang `0.0.0.dev1+ge087e662b`, Dynamo 1.5.0, Mooncake transfer, eight B200s of one host with four per role, TP4/EP4. Load: the same trace and client revisions as above, client seed 42, 16, 32, 64 and 128 lanes for 1,200 s each; 2,703 measured requests, no errors. After 33 smoke passes were dropped, 20,254 prefill and 611,590 decode passes were scored. The capture is not in this repository. It is in the public dataset `ai-dynamo/aisim-data` ([pull request 9](https://huggingface.co/datasets/ai-dynamo/aisim-data/discussions/9), merged on 1 December 2026). The receipts of the SGLang runs, which are not published here, carry the hash of the replayed half only, not of the capture. | measured in that job's own records, which are not published here; not rechecked for this folder |

### Requests per job and tier

| Job | Deployment | Seed | Lanes | Sending | Warmup | Completed | Errors | Prompt tokens | Output tokens | In flight |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6418388 | Aggregated | 42 | 15 | 3,600 s | 16 | 537 | 0 | 362 / 103,153 / 254,198 | 1 / 406 / 32,370 | 2.8 / 8 |
| 6418389 | Aggregated | 7 | 15 | 3,600 s | 16 | 497 | 0 | 360 / 98,339 / 254,176 | 1 / 390 / 26,571 | 2.1 / 7 |
| 6418390 | Aggregated | 11 | 15 | 3,600 s | 14 | 456 | 0 | 361 / 96,072.5 / 254,201 | 1 / 441.5 / 32,370 | 1.9 / 6 |
| 6418391 | P/D | 42 | 16 | 1,200 s | 16 | 133 | 0 | 489 / 82,981 / 246,805 | 2 / 395 / 26,571 | 1.6 / 3 |
| 6418391 | P/D | 42 | 32 | 1,200 s | 31 | 663 | 0 | 297 / 62,842 / 246,806 | 2 / 208 / 26,571 | 6.9 / 16 |
| 6418391 | P/D | 42 | 64 | 1,200 s | 62 | 644 | 0 | 296 / 91,778.5 / 250,306 | 2 / 384.5 / 26,571 | 21.8 / 36 |
| 6418391 | P/D | 42 | 128 | 1,200 s | 126 | 801 | 0 | 299 / 79,440 / 254,182 | 3 / 394 / 59,903 | 68.9 / 121 |
| 6418392 | P/D | 7 | 16 | 1,200 s | 16 | 157 | 0 | 489 / 89,123 / 246,749 | 2 / 260 / 26,571 | 1.6 / 4 |
| 6418392 | P/D | 7 | 32 | 1,200 s | 33 | 592 | 0 | 298 / 78,591.5 / 246,746 | 1 / 240.5 / 26,571 | 6.8 / 14 |
| 6418392 | P/D | 7 | 64 | 1,200 s | 64 | 657 | 0 | 169 / 89,829 / 247,237 | 1 / 316 / 26,571 | 23.2 / 41 |
| 6418392 | P/D | 7 | 128 | 1,200 s | 137 | 835 | 0 | 171 / 71,767 / 254,200 | 1 / 344 / 59,725 | 61.9 / 103 |
| 6418394 | P/D | 11 | 16 | 1,200 s | 15 | 168 | 0 | 490 / 83,748 / 254,206 | 2 / 332.5 / 10,393 | 1.5 / 4 |
| 6418394 | P/D | 11 | 32 | 1,200 s | 37 | 700 | 0 | 360 / 66,647 / 254,206 | 2 / 205.5 / 24,654 | 8.4 / 19 |
| 6418394 | P/D | 11 | 64 | 1,200 s | 72 | 770 | 0 | 299 / 77,240 / 254,205 | 2 / 274 / 13,753 | 28.5 / 39 |
| 6418394 | P/D | 11 | 128 | 1,200 s | 140 | 912 | 0 | 359 / 60,848.5 / 254,207 | 2 / 397 / 59,903 | 77.5 / 128 |

One row per client run. Lanes is the requested concurrency (session lanes).
Sending is the requested sending time; the measured time was within 3 ms of
it. Warmup is the client's own warmup requests before the tier, not counted in
Completed. Prompt and output tokens are min / median / max over the completed
requests, as counted by the server. In flight is the mean / max number of
requests in flight as the client reported it.

### Smoke, warmup and drain passes per capture

| Job | Role | Seed | Smoke passes dropped | Selected passes | From client warmup | While sending | From drain | Just after a tier ended |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6418388 | Aggregated | 42 | 66 | 249,137 | 224 (0.09%) | 240,303 | 8,610 (3.5%) | 0 |
| 6418389 | Aggregated | 7 | 66 | 249,857 | 218 (0.09%) | 247,489 | 2,150 (0.9%) | 0 |
| 6418390 | Aggregated | 11 | 66 | 272,957 | 204 (0.07%) | 267,491 | 5,254 (1.9%) | 8 |
| 6418391 | P/D prefill | 42 | 6 | 53,346 | 6,948 (13.02%) | 44,050 | 2,348 (4.4%) | 0 |
| 6418391 | P/D decode | 42 | 60 | 392,925 | 235 (0.06%) | 358,263 | 34,423 (8.8%) | 4 |
| 6418392 | P/D prefill | 7 | 6 | 52,913 | 7,088 (13.40%) | 43,634 | 2,191 (4.1%) | 0 |
| 6418392 | P/D decode | 7 | 60 | 429,204 | 250 (0.06%) | 358,743 | 70,207 (16.4%) | 4 |
| 6418394 | P/D prefill | 11 | 6 | 54,704 | 7,520 (13.75%) | 44,797 | 2,387 (4.4%) | 0 |
| 6418394 | P/D decode | 11 | 60 | 406,535 | 264 (0.06%) | 354,165 | 52,103 (12.8%) | 3 |

Selected passes equal the Captures table of the README, and the last four
columns add up to them. Each busy pass is placed by its publication time.
Client warmup runs from the client's warmup start to the start of sending,
summed over the job's tiers. Drain runs from the end of sending to the tier's
last response. The last column holds passes published 1 to 17 ms after a
tier's last response; they are kept. On P/D decode the warmup count equals the
number of warmup requests, one pass each. The publication time can trail the
pass by up to a few hundred milliseconds.

### Client-side latency per tier (not scored)

| Job | Lanes | Completed requests | TTFT (s) | Inter-token latency (ms) | Request latency (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6418388 | 15 | 537 | 1.68 / 1.50 / 3.62 | 16.8 / 13.7 / 24.4 | 19.1 / 8.5 / 34.8 |
| 6418389 | 15 | 497 | 1.38 / 1.00 / 3.33 | 16.6 / 13.4 / 25.9 | 15.3 / 7.4 / 26.8 |
| 6418390 | 15 | 456 | 1.25 / 0.98 / 2.88 | 14.4 / 12.3 / 20.9 | 15.3 / 7.4 / 34.9 |
| 6418391 | 16 | 133 | 1.41 / 0.98 / 3.74 | 11.5 / 11.1 / 13.1 | 14.3 / 6.1 / 27.4 |
| 6418391 | 32 | 663 | 3.31 / 2.74 / 6.58 | 13.6 / 13.7 / 14.6 | 13.1 / 6.6 / 25.1 |
| 6418391 | 64 | 644 | 29.03 / 27.65 / 40.95 | 14.0 / 14.0 / 15.2 | 42.3 / 36.8 / 63.0 |
| 6418391 | 128 | 801 | 112.86 / 122.41 / 138.32 | 15.4 / 15.6 / 17.2 | 132.0 / 131.0 / 163.1 |
| 6418392 | 16 | 157 | 1.29 / 0.38 / 3.33 | 11.4 / 11.1 / 13.1 | 12.3 / 4.6 / 21.4 |
| 6418392 | 32 | 592 | 4.43 / 3.63 / 9.61 | 13.3 / 13.4 / 14.0 | 14.4 / 8.4 / 27.7 |
| 6418392 | 64 | 657 | 32.73 / 33.69 / 44.17 | 13.8 / 13.7 / 15.1 | 44.7 / 40.3 / 64.2 |
| 6418392 | 128 | 835 | 124.62 / 131.99 / 147.50 | 14.6 / 14.8 / 15.6 | 139.9 / 139.8 / 170.8 |
| 6418394 | 16 | 168 | 1.18 / 0.76 / 2.91 | 11.0 / 10.9 / 12.5 | 10.5 / 5.0 / 24.1 |
| 6418394 | 32 | 700 | 5.44 / 3.76 / 12.13 | 13.5 / 13.7 / 14.4 | 14.9 / 8.6 / 26.7 |
| 6418394 | 64 | 770 | 37.62 / 38.15 / 46.71 | 13.8 / 13.8 / 14.7 | 47.7 / 44.1 / 63.7 |
| 6418394 | 128 | 912 | 125.91 / 137.49 / 150.20 | 14.8 / 15.0 / 15.6 | 141.2 / 145.4 / 169.6 |

Each cell is mean / median / P90 as printed by the client; TTFT and request
latency are converted from milliseconds to seconds. The client prints no
sample count per metric. Completed requests is the number of requests in the
tier, and the client's coverage line gives 99.7 to 100.0% for TTFT and 100.0%
for inter-token latency. The client prints no TPOT row. These numbers are not
part of any score in the README.

## Effective settings

| Setting | Requested | Observed |
| --- | --- | --- |
| TensorRT-LLM | 1.4.0rc2, PyTorch backend | 1.4.0rc2 (installed package and start-up banner). Log: "Using LLM with PyTorch backend" |
| Dynamo | 1.7.0 with four worker files from `a00ba2c` | `ai-dynamo` 1.7.0 and `ai-dynamo-runtime` 1.7.0 installed. Each job replaced the four files and checked their hashes. The hashes are the same in every job and equal the files at `a00ba2c` (derived: compared with that commit) |
| Container image | `nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime@sha256:f49b925f4b87dddc8e4ce22bfdfa263720608fcad57126b56fa240032b380157` | null: the jobs did not hash the image they ran |
| PyTorch | Not set (from the image) | 2.14.0a0+b2c75dd062.nv26.09, named in a start-up notice |
| Python | Not set (from the image) | 3.12 (derived: read from the installed package path). Patch level: null |
| CUDA runtime, GPU driver, NIXL and UCX versions | Not set | null: no record of these jobs names them |
| GPUs | Four B200 per worker | "NVIDIA B200", compute capability 10.0, 183,359 MiB each: 4 in an aggregated job, 8 in a P/D job |
| Weights precision | Original checkpoint, no quantization or dtype option | null: not logged. The log shows a Hugging Face checkpoint of 48 shards |
| KV cache dtype | Not set | null: the dtype the engine chose is not logged. The aggregated worker's argument list prints `dtype='auto'`; the P/D argument list has no dtype entry |
| TP | 4 | 4 passed to the engine; 4 MPI ranks per worker |
| PP | 1 | 1 passed to the engine. No engine report |
| EP | 4 | 4 passed to the engine. No engine report |
| Attention DP | Off | Off in the arguments passed to the engine. Every pass record has `dp_rank` 0. The worker's `data_parallel_size: 1` line repeats the argument |
| CP, DCP | Not set. The TRT-LLM worker has no such option | null |
| CUDA graph | Padding on. Batch sizes 1, 2, 4, 8, 16 (aggregated) and 1, 2, 4, 8, 16, 32, 64, 128 (P/D) | Same values passed to the engine. Captured sizes: null, no capture line is logged. Largest decode batch in a pass (derived): 6 to 8 (aggregated), 18 to 25 (P/D decode) |
| Kernel autotuning | Not set | The FlashInfer autotuner logged 16 runs per worker, all before the first request (`mxfp8_gemm`) |
| Running requests | `max_batch_size: 256` | 256 passed to the engine. Dynamo's admission gate lists 256; that line repeats the argument. Most requests in one pass (derived): 8 (aggregated), 6 (P/D prefill), 25 (P/D decode) |
| Prefill tokens per pass | `max_num_tokens: 8192` (aggregated), `4096` (P/D) | Same values passed to the engine. Largest prefill pass (derived): 8,192 and 4,096 tokens. No pass is above the limit |
| Context | `max_seq_len: 262144` | 262,144 passed to the engine. The frontend lists 262,144; that value repeats the argument. Longest prompt served: 254,207 tokens |
| Scheduling | Chunked prefill on, overlap scheduler off, no speculation | Same values passed to the engine. No engine report |
| Scheduler policy | Set by the Dynamo worker, not by the engine file | Passed to the engine: `GUARANTEED_NO_EVICT`, first come first served, batch-size tuning on, token-budget tuning off |
| KV memory share | `free_gpu_memory_fraction: 0.6` | 0.6 passed to the engine. Size of the allocation: null, not logged. GPU memory in use after load: 121,502 to 123,190 MiB of 183,359 MiB. In job 6418389 PyTorch logged one failed allocation during the measured hour (4,047,503,360 bytes asked, 4,041,408,512 bytes free on device 0); the worker kept running |
| KV block size | 128 tokens | 128 tokens (engine report) |
| Max KV tokens | Not set | 42,182,784 or 42,367,744 (aggregated), 43,066,880 (each P/D role). This is blocks times block size of the engine's GPU pool; see the next table |
| Host KV cache | `host_cache_size: 0` (aggregated), `2147483648` bytes (P/D; the setup page reads this as 2 GiB per rank) | Same values passed to the engine. The P/D workers log a host tier, without its size; the aggregated worker logs none |
| Prefix reuse | On, partial reuse off | On in the arguments passed to the engine. The server counted 27.7 to 39.7% of prompt tokens as cached (aggregated) and 5.5 to 6.4% (P/D; derived per job) |
| KV transfer (P/D) | NIXL over UCX, one thread, Python transceiver, 1,800 s timeout | Both roles log "using NIXL backend: UCX" and `num_threads: 1`. Transceiver and timeout: passed to the engine, no engine report. No transfer error line. Each prefill worker logged a 30 s drain time-out at shutdown, after the client had finished |
| Timing label | `gpuForwardTimeMS` | The publisher logs `wall_time=gpuForwardTimeMS / 1000 (seconds)` |

This applies to all six measured jobs; a role is named where roles differ.
Requested values are declared (engine file, launch command or launch script).
Observed values are measured unless a cell says derived. "Passed to the
engine" means the argument list the worker logged before it started TRT-LLM:
the effective request, not an engine report. "Repeats the argument" marks a
line that prints the request back.

### KV tokens per job

The comments in `engine/aggregated.yaml` and `engine/pd.yaml` say that 0.6
gave 37.4M KV tokens in the pilot. That figure is from the experiment of 24
November 2026 (jobs 6375594, 6375596, 6375598 and 6375600, not published
here), which ran a smaller engine file: 8 running requests, 2,048 prefill
tokens per pass, an 8,192-token context and prefix reuse off. Its workers
reported 291,947 or 291,959 blocks of 128 tokens, which is 37,369,216 or
37,370,752 tokens. With the limits used here the same fraction gave 12.9 to
15.2% more. Why is not recorded.

| Job | Role | Client seed | KV blocks | Block size | Max KV tokens | GPU memory in use after load |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 6418388 | Aggregated | 42 | 329,553 | 128 | 42,182,784 | 121,502 to 123,190 MiB |
| 6418389 | Aggregated | 7 | 330,998 | 128 | 42,367,744 | 121,630 to 122,448 MiB |
| 6418390 | Aggregated | 11 | 330,998 | 128 | 42,367,744 | 121,628 to 122,448 MiB |
| 6418391 | P/D prefill and P/D decode, each | 42 | 336,460 | 128 | 43,066,880 | 121,708 to 122,662 MiB |
| 6418392 | P/D prefill and P/D decode, each | 7 | 336,460 | 128 | 43,066,880 | 121,838 to 122,688 MiB |
| 6418394 | P/D prefill and P/D decode, each | 11 | 336,460 | 128 | 43,066,880 | 121,842 to 122,658 MiB |

Measured. Each worker logs one start-up line with the block count and block
size it read from the engine's GPU pool; max KV tokens is their product. The
P/D host tier is not part of it. GPU memory is the lowest and highest
`nvidia-smi` reading over all GPUs of the job when the workers had registered.
Capacity per rank and the allocation in bytes are not recorded.

### Cached prompt tokens

| Job | Client seed | Concurrency | Requests | Prompt tokens | Cached prompt tokens | Cached share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6418388 | 42 | 15 | 537 | 56,349,301 | 15,622,400 | 27.7% |
| 6418389 | 7 | 15 | 497 | 49,497,809 | 19,649,024 | 39.7% |
| 6418390 | 11 | 15 | 456 | 45,332,044 | 17,921,408 | 39.5% |
| 6418391 | 42 | 16 | 133 | 12,005,202 | 4,277,888 | 35.6% |
| 6418391 | 42 | 32 | 663 | 50,962,310 | 4,075,136 | 8.0% |
| 6418391 | 42 | 64 | 644 | 66,013,039 | 855,424 | 1.3% |
| 6418391 | 42 | 128 | 801 | 71,387,266 | 1,949,824 | 2.7% |
| 6418391 | 42 | all four | | 200,367,817 | 11,158,272 | 5.6% |
| 6418392 | 7 | 16 | 157 | 14,467,231 | 6,708,480 | 46.4% |
| 6418392 | 7 | 32 | 592 | 49,640,148 | 3,989,632 | 8.0% |
| 6418392 | 7 | 64 | 657 | 65,286,832 | 496,128 | 0.8% |
| 6418392 | 7 | 128 | 835 | 70,320,678 | 1,638,528 | 2.3% |
| 6418392 | 7 | all four | | 199,714,889 | 12,832,768 | 6.4% |
| 6418394 | 11 | 16 | 168 | 14,558,786 | 6,038,784 | 41.5% |
| 6418394 | 11 | 32 | 700 | 53,340,844 | 2,753,536 | 5.2% |
| 6418394 | 11 | 64 | 770 | 65,190,576 | 752,896 | 1.2% |
| 6418394 | 11 | 128 | 912 | 70,476,074 | 1,649,152 | 2.3% |
| 6418394 | 11 | all four | | 203,566,280 | 11,194,368 | 5.5% |

These are the totals the AgentX client printed at the end of each tier, from
the server's token counts. Cached share is derived: 100 x cached / prompt.
The "all four" rows are derived sums over a job's tiers. Warmup requests are
not in these totals. Why the P/D share drops above 16 lanes is not
investigated.

## GPU time

| Job | Layout | Run | GPUs | Wall s | GPU-s | Load s | Warm-up s | Measure s | Idle s | Teardown s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6418388 | Aggregated | Capture, client seed 42 | 4 x B200 | 5,094 | 20,376 | 1,011 | 36 | 3,703 | 284 | 60 |
| 6418389 | Aggregated | Capture, client seed 7 | 4 x B200 | 4,610 | 18,440 | 609 | 35 | 3,623 | 282 | 60 |
| 6418390 | Aggregated | Capture, client seed 11 | 4 x B200 | 4,651 | 18,604 | 614 | 34 | 3,654 | 288 | 61 |
| 6418391 | P/D | Capture, client seed 42 | 8 x B200 | 7,395 | 59,160 | 1,051 | 549 | 5,251 | 409 | 134 |
| 6418392 | P/D | Capture, client seed 7 | 8 x B200 | 7,401 | 59,208 | 660 | 558 | 5,638 | 409 | 135 |
| 6418394 | P/D | Capture, client seed 11 | 8 x B200 | 7,233 | 57,864 | 657 | 599 | 5,432 | 408 | 137 |
| 6406962 | Aggregated | Pilot checks and 15-minute rehearsal | 4 x B200 | at least 2,672 | at least 10,688 | 1,270 | 65 | 922 | 313 | at least 101 |
| 6406963 | P/D | Pilot checks and 15-minute rehearsal | 8 x B200 | at least 2,976 | at least 23,808 | 1,369 | 69 | 1,016 | 278 | at least 244 |

Total: 233,652 GPU-seconds (64.9 GPU-hours) for the six captures and at least
34,496 (9.6) for the two pilot jobs. Queue wait is excluded.

- **Labels.** Wall is measured, except in the two pilot rows: it is Slurm's
  elapsed time from job start to job end. GPU-s is derived, wall x GPUs. The
  phases are derived from timestamps the run recorded, and each is rounded to
  the second, so a row can be 1 s off its wall time. No cell is a requested
  value.
- **Load** is job start until the workers have registered the model:
  container start, runtime checks, client plan and model load. The first
  capture job on each node took about 400 s longer to load than the next two.
- **Warm-up** is four smoke requests and a 5 s pause (9 s, left out of the
  capture) plus the AgentX client's own warmup requests before each tier (kept
  in the capture). In the two pilot rows it also holds the 41 check requests
  (33 s and 26 s).
- **Measure** is the client's sending and drain windows. Sending is the
  requested 3,600 s (aggregated), 4 x 1,200 s (P/D) or 900 s (rehearsal).
- **Idle** is the time with the model loaded while the client starts up before
  each tier and closes after it. The workers ran at most 10 forward passes per
  capture job in these intervals.
- **Teardown** is client exit until the job ends.
- **Pilot jobs.** 6406962 and 6406963 ran the [capture checks](capture-checks.md)
  and a 15-minute rehearsal before the captures, and each loads the model
  twice. Slurm's elapsed time for them was not saved, so their wall time is a
  derived lower bound: Slurm's start to the run's last file write. On the six
  captures Slurm's end came 8 to 11 s after that write.
- **Failed and retried attempts.** No job of this campaign failed or was
  retried.

An earlier experiment on 24 November 2026 tried the deployment with a smaller
engine file and a synthetic workload. None of its data is used here. Its GPU
time is listed so that failed attempts are counted:

| Job | Layout | Run | GPUs | Wall s | GPU-s  |
| --- | --- | --- | ---: | ---: | ---:  |
| 6373481 | not recorded | Earlier pilot: first preflight (failed) | 4 x B200 | 172 | 688  |
| 6373668 | not recorded | Earlier pilot: second attempt (cancelled) | 4, type not recorded | 674 | 2,696  |
| 6374250 | Aggregated | Earlier pilot: aggregated, 500 GiB host memory (failed) | 4 x B200 | 1,916 | 7,664  |
| 6375594 | Aggregated | Earlier pilot: aggregated, retry (completed) | 4 x B200 | 1,030 | 4,120  |
| 6375596 | P/D | Earlier pilot: P/D (completed) | 8 x B200 | 1,068 | 8,544  |
| 6375598 | Aggregated | Earlier pilot: aggregated, three short windows (completed) | 4 x B200 | 1,288 | 5,152  |
| 6375600 | P/D | Earlier pilot: P/D, three short windows (completed) | 8 x B200 | 1,613 | 12,904  |

That is 41,768 GPU-seconds (11.6 GPU-hours), of which 11,048 (3.1) in three
failed or cancelled jobs. With it the total is at least 309,916 GPU-seconds
(86.1 GPU-hours). For 6373481 and 6373668 only a summary of the Slurm record
was kept: their layout and allocation were not saved, the GPU count is what
the run saw, and the GPU type of 6373668 was not recorded. No GPU time is
recorded here for the SGLang capture (job 5520049) that the README compares
against.

## Run completion

| Job | Role | Seed | Scheduler | Process exits | Requests | Errors | Capture report | Records | Counters | Gaps |
| --- | --- | ---: | --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| 6418388 | Aggregated | 42 | COMPLETED, 0:0 | all 0 | 537 | 0 | valid, no issues | 249,649 | 1 to 249,649 | 0 |
| 6418389 | Aggregated | 7 | COMPLETED, 0:0 | all 0 | 497 | 0 | valid, no issues | 250,411 | 1 to 250,411 | 0 |
| 6418390 | Aggregated | 11 | COMPLETED, 0:0 | all 0 | 456 | 0 | valid, no issues | 273,572 | 1 to 273,572 | 0 |
| 6418391 | P/D prefill | 42 | COMPLETED, 0:0 | all 0 | 2,241 | 0 | valid, no issues | 55,361 | 1 to 55,361 | 0 |
| 6418391 | P/D decode | 42 | COMPLETED, 0:0 | all 0 | 2,241 | 0 | valid, no issues | 393,931 | 1 to 393,931 | 0 |
| 6418392 | P/D prefill | 7 | COMPLETED, 0:0 | all 0 | 2,241 | 0 | valid, no issues | 55,351 | 1 to 55,351 | 0 |
| 6418392 | P/D decode | 7 | COMPLETED, 0:0 | all 0 | 2,241 | 0 | valid, no issues | 430,242 | 1 to 430,242 | 0 |
| 6418394 | P/D prefill | 11 | COMPLETED, 0:0 | all 0 | 2,550 | 0 | valid, no issues | 56,796 | 1 to 56,796 | 0 |
| 6418394 | P/D decode | 11 | COMPLETED, 0:0 | all 0 | 2,550 | 0 | valid, no issues | 407,628 | 1 to 407,628 | 0 |

Requests and Errors are per job: the AgentX requests of the measured phase
over all tiers. Warmup requests and the four smoke requests are not counted.
The two P/D rows of a job repeat them. Records include idle heartbeats.
The requests, errors and warmup requests per tier are under
[Requests per job and tier](#requests-per-job-and-tier). The summary file they
were compiled into is not published here.

- **Labels.** Seed is declared. Scheduler state and exit code, process exits,
  capture report and Records are measured. Requests and Errors are measured
  for the aggregated jobs (one tier) and derived for the P/D jobs (the sum of
  the four tiers). Counters and Gaps are derived from a scan of the raw
  segments; the last counter is also in the capture report and agrees.
- **Scheduler state.** It was read from the accounting record after the last
  job ended.
- **What the counter check shows.** Counters 1 to N are all in the files. It
  does not show that the publisher dropped nothing before writing: the capture
  reports mark that as not proven.
- **One warning.** In job 6418389 PyTorch logged one failed GPU allocation
  during the measured hour (4,047,503,360 bytes asked, 4,041,408,512 free on
  device 0). The worker kept running: the pass counter has no gap, the client
  recorded no error and the worker exited 0.

## Tools and receipts

The table lists what the scoring run wrote, not what this folder holds. Three
of the receipts are kept here: `ROLE.selfservice.json` for the captures with
client seed 42 (jobs 6418388 and 6418391). `tables.md` is kept too. The other
receipts are in the private working copy. `receipts/rescore.json` is not one
of them: it is the record of the second scoring of 3 December (UTC),
described in the AISim row above, and it does record the hashes of the tools
it ran.

| Tool | In the repository | Receipts | Files |
| --- | --- | --- | ---: |
| `scripts/fpm_self_service/adapt_gbdt.py` | yes | `ROLE.bc-planner-rule.adaptation.json` (9, TRT-LLM jobs), `ROLE.later-capture.adaptation.json` (3) | 12 |
| `scripts/fpm_accuracy/prepare_native_training.py` | yes | `ROLE.selection.json` (9), `ROLE.later-capture.selection.json` (3) | 12 |
| `score_selfservice.py` (the runner) | no | `ROLE.selfservice.json` (9), `ROLE.evaluate.log` (9) | 18 |
| `stage_windows.py` | no | `ROLE.identity.json` (9), `ROLE.capture-selection.json` (9) | 18 |
| `adapt_scheduled.py` | no | `ROLE.bc-control-gym-rule.adaptation.json` (9), `ROLE.bc-diagnostic-no-pause.adaptation.json` (5), `ROLE.bc-phase-SECONDS.adaptation.json` (12), SGLang `ROLE.bc-planner-rule.adaptation.json` (2) | 28 |
| `label_bias.py` | no | `ROLE.bc-label-bias.json` (9, and 2 for SGLang), `ROLE.bc-phase-SECONDS-label-bias.json` (12), `ROLE.bc-control-gym-rule-label-bias.json` (9) | 32 |
| `sglang_b_only.py` | no | SGLang `ROLE.b-only.json` | 2 |
| not kept | no | SGLang `bc-split.json` | 1 |
| `results_tables.py` | no | `tables.md` | 1 |

123 receipts plus `tables.md`. Two tools in this repository wrote 24 of them.
The other 99, and `tables.md`, come from scripts that are not in the
repository. The counts are derived: the writer of each file was read from the
tool sources and confirmed by the fields the tool leaves in the receipt.
`ROLE.evaluate.log` is the repository's `fpm_learned evaluate` report, written
to a file by the runner.

- **No tool revision in the receipts.** No receipt of the scoring run records
  the hash or revision of the tool that wrote it. The tools behind the first
  scores can therefore not be verified from this folder. What the
  [AISim row](#workload-and-provenance) says about them is derived or
  declared, with one exception: the 28 `adapt_scheduled.py` receipts record
  the runtime library's sha256, and they are not published here. The second
  scoring is a separate record.
  `receipts/rescore.json` names its tools by sha256 and compares its receipts
  with the first ones; it replaces none of them.
- **Commands.** The two tools in this repository ran with the guide's
  commands, as the README says under How it was scored: step 2 for
  `prepare_native_training.py` and
  `adapt_gbdt.py --admission planner-tick --tick-seconds 5 --record-predictions`.
  The command lines of the scripts that are not in the repository were not
  kept (null). Their settings are in each receipt: `rule`,
  `admit_every_seconds`, `tick_offset_seconds` and, for the diagnostic,
  `max_pause_ms` in the `admission` block of the replay receipts, and `gap_ms`
  in the label reports.
- **Runtime library.** All 28 `adapt_scheduled.py` receipts record one runtime
  library sha256. The 12 `adapt_gbdt.py` receipts record none.
- **What changed on publication.** The three kept receipts are copies of the
  scoring run's files. The absolute path of the run folder was cut from their
  path fields; nothing else was changed. The relative paths that remain name
  files of the run folder, which is not published.
  `tables.md` and the two engine files are byte for byte their originals.
- **Added afterwards.** Two summaries were compiled from the run records for
  this page and the README: the completion facts per job and tier, and the
  label bias split by publication gap. Neither is published here. The nine
  control label reports were written on 1 December 2026 by `label_bias.py`
  from the control replays' stored per-pass predictions; `tables.md` was not
  regenerated and does not show them.
- **Identity files.** `ROLE.identity.json` was used for training and scoring
  only. It has no `kv_block_size`, which Replay puts into the identity it
  resolves, so a model trained with it does not load in Replay as it is.
