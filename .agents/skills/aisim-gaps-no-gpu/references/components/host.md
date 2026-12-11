<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Host CPU overhead

Reference of [`aisim-gaps-no-gpu`](../../SKILL.md). What AISim predicts here: CPU time outside the
GPU. Before the engine: tokenization, prefix-cache hashing, chat template and JSON, HTTP and client
delay, a frontend, and API-server load. Inside a step: host gaps between kernels (launch,
synchronization, scheduler CPU). Check it in every E2E analysis, not only when TTFT misses.

**AISim ships no CPU-overhead default yet.** Without collected data, replay prices no host CPU
time before the engine, and predicted TTFT reads low by about the per-request host cost, which
grows with prompt length. Collect it with
[`aisim-onboard-cpu-overhead-collect`](../../../aisim-onboard-cpu-overhead-collect/SKILL.md).
That data reaches replay only when the configuration sets `engine.tokenization` and
`engine.extra_cpu_overhead`, or when the caller opts in to measured host-cost data
([measured CPU overhead](../../../../../docs/replay/engine/README.md#measured-cpu-overhead)).
`aisim predict` never opts in.

<!-- example -->
One vLLM campaign on B300: the forward pass was priced right and about 175 ms of TTFT was on the
host (tokenization about 96 ms and prefix hashing about 27 ms, linear at 1.44-1.6 µs per token;
HTTP and client about 35 ms). Pricing tokenization and the request path took point TTFT from 39 %
low to within 3.2 %; per-request error stayed at 12-13 %.
<!-- /example -->

## Patterns

Read the [host fit](../triage-statistics.md#host-fit) first.

| What you see | Likely cause | Next check |
|---|---|---|
| Missing TTFT grows with input tokens, at a per-token cost like measured tokenizer costs | tokenization and prefix-cache hashing | whether `engine.tokenization` was priced; whether measured data exists for this deployment key, and at which framework version |
| A constant part of TTFT is missing | the request path: HTTP, client, frontend (GAP-014); at points whose priced host cost was fitted on their own requests (in-sample), the engine side instead | the client against the server TTFT boundary in the truth; whether `engine.extra_cpu_overhead` was priced, and from which runs; if in-sample, [rung 1](../ladder.md#rung-1-step-on-its-own-batches) on the prefill side |
| Client TPOT is tiny while TTFT grows | shared API CPU work buffers ready outputs (GAP-024) | the server-ready against the client-receipt clocks, where the truth recorded both |
| `host_gap` owns a step's difference (per-family records) | launch, synchronization or scheduler CPU between kernels | the eager against the graph path and rank waiting (GAP-007; [step](step.md)) |
| The TTFT miss is far larger than host cost could carry ([host-cost bound](../triage-statistics.md#host-fit)) | host is not the main owner | price host cost anyway, then prefill, prefix and queue ([serving](serving.md)) |

## Analysis checks

- **Read what the replay priced:** `engine.tokenization` (`workers`, `base_ms`,
  `per_input_token_us`), `engine.extra_cpu_overhead`, `engine.detokenization`, the source of their
  values, the serving CPU and the frontend
  ([request tokenization](../../../../../docs/replay/engine/README.md#tokenization),
  [extra CPU overhead](../../../../../docs/replay/engine/README.md#extra-cpu-overhead)). A stage the
  configuration does not set was not priced. SGLang workers with `frontend` or `host_profile`
  price their frontend stages, the tokenizer included, in the host loop instead
  ([SGLang host loop](../../../../../docs/replay/engine/sglang-vl-host-loop.md)).
- **Match the key.** Host costs depend on the CPU, tokenizer, engine version, prompt text, hash
  algorithm and block size. When a caller opts in, replay matches the framework, GPU system,
  endpoint, host CPU and tokenizer exactly. For an uncollected framework version it reuses the
  closest collected one (at or below, else the nearest above) for each block, without a
  declaration, and its output does not say so
  ([no default from a neighbour](../../../aisim-onboard-cpu-overhead-collect/SKILL.md#rules-for-every-part)).
  Replay keys host cost by `engine.backend_version`, which also selects the performance data and
  can differ from the version the truth was served on
  ([backend versions](../../../../../docs/replay/engine/README.md#backend-versions)). Call
  `aisim_core.host_cost.replay.measured_overhead(...)` with the deployment's arguments, once at the
  resolved version replay keyed by (operation-level timing reports it as `data_version` in
  `prediction_provenance`) and once at the served version, and report each block's
  `reused_version` from its `provenance` (`None` for an exact match). Label a value from another
  CPU or another framework version as
  [host CPU overhead](../../../aisim-onboard-validate/references/scoring.md#host-cpu-overhead) of
  `aisim-onboard-validate` says. A different CPU count or affinity is measured, never corrected
  with a blanket multiplier.
- **Read the entry, not only its values.** `measured_overhead(...).provenance` names each block's
  entry by `configuration_id`; `catalog/host-cost/index.json` of the host-cost revision maps it to
  the entry's manifest ([host-cost data](../../../../../docs/reference/host-cost-schema.md)). Read
  its `identity.effective_settings.cpu_model`, and in the `engine.extra_cpu_overhead` entry,
  `provenance.host_cost.method`: it says which runs produced the fit (published entries state
  `measure` and `in_sample`). Points whose own runs produced the fit are in-sample: label them as
  **No tuning** below says. Their time outside the engine was fitted on the same requests, so a
  mean TTFT residual left there points at the engine side (prefill, admission) before the request
  path.
- **Serving CPU not recorded.** The lookup matches the CPU string the caller passes, and neither
  its result nor replay's output shows whether that CPU served the truth. When the truth did not
  record its CPU, a value looked up for an assumed CPU is estimated, as
  [host CPU overhead](../../../aisim-onboard-validate/references/scoring.md#host-cpu-overhead)
  says for another CPU: name the assumed CPU on every number that uses it, keep the replay without
  host cost beside it, and list the serving CPU as an evidence gap.
- **Replay with and without it.** When measured data applies, at the served or a reused version,
  replay on CPU with it and without it and compare TTFT per request. The vLLM tokenizer
  measurement includes prefix-cache hashing, so it overstates the cost when prefix caching is off.
- **Tokenizer workers.** `engine.tokenization.workers` sets how many requests a worker tokenizes at
  once; with one, a long prompt delays every request behind it. Compare it with the engine's own
  option in the truth run's launch.
- **Gaps inside a step.** Kernel names after a gap and sampled call stacks show where the host was,
  not how long the work took or whether the thread was descheduled. Attributing host gaps needs CPU
  samples and context-switch data for the serving threads.
- **No tuning.** Never fit host costs to the TTFT they are judged on. Label in-sample results as
  [host CPU overhead](../../../aisim-onboard-validate/references/scoring.md#host-cpu-overhead)
  says.
- After host cost is priced, check that the percentile errors moved, not only the mean.

## Clears when

Host cost is priced from a measurement of this deployment key, and the host fit shows no remaining
input-token slope or constant beyond its standard error.

## Settling measurements (aisim-gaps-with-gpu)

- Host costs measured on the serving host's CPU:
  [`aisim-onboard-cpu-overhead-collect`](../../../aisim-onboard-cpu-overhead-collect/SKILL.md).
- CPU samples and context switches of the serving threads during the failing steps.
- Server-ready and client-receipt clocks for the requests, when the truth did not record them.
