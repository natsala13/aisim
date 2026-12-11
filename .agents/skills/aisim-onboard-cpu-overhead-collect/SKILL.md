---
name: aisim-onboard-cpu-overhead-collect
description: Collects the host-CPU time a serving deployment spends on each request before the engine, which replay prices as CPU overhead - the queued tokenizer cost (engine.tokenization, from the host-cost harness) and the unqueued request-path cost (engine.extra_cpu_overhead, from client TTFT minus engine time at one lane). Optional step 4 of aisim-onboard. Use when collecting or refreshing CPU-overhead data for vLLM, SGLang or TRT-LLM on a serving host's CPU, or when TTFT is predicted too fast by a roughly constant fraction even at one lane. Not for GPU kernel or step timing (aisim-onboard-op-data-collect, or the FPM route of aisim-onboard), response detokenization, the simulator's own execution speed (aisim-dev-host-performance), or accuracy validation as a whole (aisim-onboard-validate).
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [aisim, host-cost, cpu-overhead, tokenization, replay]
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISim onboard: CPU overhead collection

Optional step 4 of [`aisim-onboard`](../aisim-onboard/SKILL.md).

Follow the [rules for every step](../aisim-onboard/SKILL.md#rules-for-every-step) of
`aisim-onboard`; this skill adds the rules of step 4.

A serving deployment spends host-CPU time on every request before the scheduler sees it. Replay
prices it in front of the engine, separately from the forward-pass model:

| Part | Replay field | Behaviour | How to collect |
|---|---|---|---|
| Tokenizer (chat template, encode, prefix-cache hashing) | `engine.tokenization` | Queued: a tokenizer server with `workers` workers | [references/tokenizer.md](references/tokenizer.md) |
| Everything else on the request path (HTTP receive, parsing, input processing, first-chunk work) | `engine.extra_cpu_overhead` | Unqueued: every request pays it whatever the load | [references/unqueued.md](references/unqueued.md) |

Collect the tokenizer first: the unqueued terms are the measured totals less the tokenizer's.

This skill does not authorize a GPU allocation beyond the approved plan, an upload or a dataset
publish. Ask before spending more.

Run every GPU job through the
[collection route](../aisim-onboard/references/gpu-jobs.md#collection-route) chosen in planning;
it meets the [job contract](../aisim-onboard/references/gpu-jobs.md#job-contract). The result
destination is the user's choice: ask where the public rows and the private evidence go, and
stage public rows with [`aisim-dev-publish-aisim-data`](../aisim-dev-publish-aisim-data/SKILL.md).

## If you skip this step

AISim ships no CPU-overhead default yet. Without collected data, replay prices no host CPU time
before the engine, and predicted TTFT reads low by about the per-request host cost, which grows
with prompt length. This skill collects it.

The data this skill collects reaches replay in only two ways
([measured CPU overhead](../../../docs/replay/engine/README.md#measured-cpu-overhead)):

- you set `engine.tokenization` and `engine.extra_cpu_overhead` in the config from a measurement
  of your deployment; or
- a caller opts in with the request endpoint and the serving nodes' host CPU model, through
  `prediction_to_replay_spec(config, cpu_overhead_endpoint=..., cpu_overhead_host_cpu=...)` or
  the AgentX accuracy harness's `--serving-host-cpu` (`aisim predict` cannot), and the host-cost
  data replay reads holds a measurement that
  [no default from a neighbour](#rules-for-every-part) allows.

Otherwise both blocks stay unset, even when published data matches the deployment.

What collecting costs:

- The tokenizer measurement runs on the serving node's CPU and launches no GPU kernels; a GPU
  node is held only so that the CPU is the serving node's.
- The request-path term needs one served lane: the deployment on its GPUs, serving one request
  at a time ([unqueued](references/unqueued.md)).

## Rules for every part

- **One deployment key.** Coefficients belong to one (framework, framework version, GPU system,
  endpoint, host CPU, tokenizer). Record all six with every result.
- **No default from a neighbour.** Replay uses a measurement only when the framework, GPU system,
  endpoint, host CPU and tokenizer match exactly. It takes the tokenizer from `engine.model`:
  `TOKENIZER_BY_MODEL` in `aisim_core.host_cost.lookup`, else the tokenizer entry measured from
  that Hugging Face repository. Any other deployment has no coefficient. The framework version is
  the exception:
  - When: once a caller opts in, replay takes the closest collected version (at or below the
    requested one, else the nearest above), with no declaration, for each block on its own.
  - Label: replay's output does not show the reuse. `measured_overhead(...)`, called with the
    deployment's arguments, does in its `provenance`: `requested_version`, and for each block the
    entry (`configuration_id`), its `version` and `reused_version` (`None` for an exact match).
  - Check: replay keys by `engine.backend_version`, the version that also selects the performance
    data ([backend versions](../../../docs/replay/engine/README.md#backend-versions)); never change
    it for host cost. When it is not the served version, call `measured_overhead(...)` with the
    served version and set both blocks by hand from its result: a set block always wins. Report
    every `reused_version`, and label it as
    [host CPU overhead](../aisim-onboard-validate/references/scoring.md#host-cpu-overhead) says.
    To avoid a reuse, collect the served version.
- **Evidence stays private.** Fitted numbers and CPU facts may be public. Host names, job IDs,
  node load and local paths go to a private location the user names, never to `docs/` or the
  public dataset.
- **Check that replay reads it.** Register the new entries, and the tokenizer entry an unqueued
  entry pairs with, in a dataset-layout tree
  (`aisim_core.data.host_cost.register_entries(root, [manifest paths])`; the tree needs a
  `catalog/dataset.json`) and point `AISIM_HOST_COST_LOCAL` at it. Call
  `aisim_core.host_cost.replay.measured_overhead(backend=..., backend_version=..., endpoint=...,
  system=..., host_cpu=..., model=...)` with the served version. Confirm that `provenance` names
  the new entries (`configuration_id`). A block not collected at the served version shows a
  `reused_version`: report it as no default from a neighbour says. Then validate on replay with
  the opt-in [above](#if-you-skip-this-step), or with both blocks set by hand when
  `engine.backend_version` is not the served version.
- **Validate on replay before hand-off.** Replay and score as
  [host CPU overhead](../aisim-onboard-validate/references/scoring.md#host-cpu-overhead) and
  [score](../aisim-onboard-validate/references/scoring.md#score) describe. A point whose own data
  produced a coefficient is in-sample: mark it so in every report.
