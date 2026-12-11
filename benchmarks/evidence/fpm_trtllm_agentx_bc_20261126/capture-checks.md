<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Capture checks for the TRT-LLM deployment

The [setup page](../../../docs/perf-model/fpm-self-service/native-trtllm-setup.md#qualify-the-native-capture)
asks for pilot checks before a capture is trusted. This page records them as
they passed for the runs of this folder. The label check here compared the
label with `gpuForwardTimeMS / 1000`, which these runs published. The setup
page's label check, against the iteration timer, was run on 2 December 2026
and is in
[the folder for the released label](../fpm_trtllm_agentx_iterlatency_20261202/capture-checks.md).
The frozen-model score of these runs is in the
[README](README.md#b-only). The checks ran on
25 November 2026 (UTC), before the captures, in two jobs: 6406962 (aggregated)
and 6406963 (P/D). Each job started the workers with the raw-stats tap on,
sent the 41 pilot requests, stopped the workers and ran the checks.

Both jobs loaded the files in `engine/` byte for byte and used the same
container image, Dynamo change and source package as the six capture jobs.
Neither pilot ran on the node of the captures it qualifies. The aggregated
pilot ran on the node the P/D captures used later. The captures ran with the
pilot settings off: no raw-stats tap and, for P/D, no transfer records and the
default log level. So the checks qualify the configuration, not each capture.

| Check | Aggregated | Prefill | Decode |
| --- | --- | --- | --- |
| Job | 6406962 | 6406963 | 6406963 |
| Worker loads and registers | Context 262,144, batch 256, 42,367,744 KV tokens | Context 262,144, batch 256, 43,066,880 KV tokens | Context 262,144, batch 256, 43,066,880 KV tokens |
| Requests sent / failed | 41 / 0 | 41 / 0 | Same client |
| Two streaming chat requests | 16 and 16 output tokens, with usage | 16 and 16 output tokens, with usage | Same client |
| 250,000-token request | 250,000 prompt and 16 output tokens | 250,000 prompt and 16 output tokens | KV receipt of 918,317,056 bytes reported by each of four ranks |
| Busy passes matched to the engine | 325 of 325 | 169 of 169 | 772 of 772 |
| Prefill tokens skipped (minimum to pass) | 199,808 (199,488) | 199,808 (199,488) | Not applicable |
| Cached prefix reported as existing context | 99,840 and 99,968 tokens | 99,840 and 99,968 tokens | Not applicable |
| KV transfer receipts | Not applicable | 41 of 41 requests sent by ranks 0 to 3 | 41 of 41 requests on ranks 0 to 3; multi-chunk request 60,850,176 bytes reported by each rank |

- Context and batch are the `max_seq_len` and `max_batch_size` arguments each
  worker logged before it built the engine. KV tokens are the capacity the
  engine reported after load. The frontend listed the model with a
  262,144-token context window, which is the worker's setting passed on.
- The largest batch the pilot scheduled in one pass was 30 requests
  (aggregated), 2 (prefill) and 6 (decode). Batch 256 loaded; the pilot did not
  reach it.
- A pass is matched when its five counters and its label in the native trace
  equal the engine's raw stats, with the label equal to
  `gpuForwardTimeMS / 1000`. The iteration timer (`iterLatencyMS`) differed
  from the GPU timer on every busy pass, so the two cannot be confused.
- With reuse on, the repeat and the extension of the 100,000-token prompt must
  together skip at least 199,488 tokens. That is twice 99,744, which is
  100,000 less two 128-token blocks. The server reported 99,840 and 99,968
  cached tokens for them.
- The KV byte figures are the `kv_cache_size` column of each decode rank's
  receipt. Each of the four prefill ranks logged a send of one quarter of that
  figure: 229,579,264 bytes for the 250,000-token request and 15,212,544 for
  the multi-chunk request. Read it as the size each rank reported, not as
  bytes each rank received.
- The P/D job has one client for both roles.

The jobs ran earlier copies of the tools in
`scripts/fpm_self_service/trtllm_pilot/`. The current reuse check reproduces
the two reuse reports byte for byte from the pilot's files. The three timing
reports were written by the earlier version of `check_pilot_timing.py`, which
compared the label with `gpuForwardTimeMS / 1000`. The current tool expects
the iteration timer and rejects these traces.

The pilot jobs did not run the shared validator, which is the first command
of the setup page's check block. Run later on these three traces, with the
identity in the worker logs, it reports each of them valid with no issues.

The pilot's files are not published here: the timing, reuse and hand-off
reports, the client's request records, the tap's raw engine stats, the native
traces, TRT-LLM's KV transfer records and the worker logs. The
[folder for the released label](../fpm_trtllm_agentx_iterlatency_20261202/capture-checks.md#receipts)
keeps the timing and reuse reports of its own pilot.

## The 41 pilot requests

| Pilot request | Aggregated (6406962) | P/D (6406963) |
| --- | ---: | ---: |
| Requests sent / failed | 41 / 0 | 41 / 0 |
| Warm-up: prompt / output tokens | 128 / 16 | 128 / 16 |
| Chat 1: prompt / output tokens / chunks | 46 / 16 / 17 | 46 / 16 / 17 |
| Chat 2: prompt / output tokens / chunks | 41 / 16 / 17 | 41 / 16 / 17 |
| Multi-chunk prompt (three prefill budgets) | 24,576 | 12,288 |
| Long prompt, cold: prompt / cached tokens | 100,000 / 0 | 100,000 / 0 |
| Long prompt, repeat: prompt / cached tokens | 100,000 / 99,840 | 100,000 / 99,840 |
| Long prompt, extension: prompt / cached tokens | 104,096 / 99,968 | 102,048 / 99,968 |
| Near the limit: prompt / output tokens | 250,000 / 16 | 250,000 / 16 |
| Near the limit: seconds | 4.17 | 5.81 |
| Burst: requests / output tokens each | 32 / 64 | 32 / 64 |
| Burst: prompt tokens | 4,096 to 32,768 | 2,048 to 16,384 |
| After the idle pause: prompt / output tokens | 512 / 16 | 512 / 16 |
| Prompt tokens sent, all requests | 1,169,223 | 859,975 |
| Prefill tokens computed by the worker | 969,415 | 660,167 |
| Client time, first start to last end (s) | 32.6 | 25.6 |

Token counts are the server's usage, as the pilot client recorded it for each
request. Totals and seconds are derived from those records. Prefill tokens
computed is `prefill_tokens_computed` in the reuse report. The exact repeat of
the long prompt returned different text from the cold request in both jobs
(`repeat_text_matches_cold` is false); the reuse check does not require the
texts to match, and the cause was not looked into.
