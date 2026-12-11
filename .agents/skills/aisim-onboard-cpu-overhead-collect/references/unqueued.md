<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Unqueued request overhead

Produce `base_ms` and `per_input_token_us` for
[`engine.extra_cpu_overhead`](../../../../docs/replay/engine/README.md#extra-cpu-overhead) for one
deployment key, and show what it does to TTFT. Replay applies it before the engine, after the
queued `engine.tokenization`, and it never queues. Collect the tokenizer stage first
([tokenizer.md](tokenizer.md)): this measurement is split against it.

## What is measured

Per request at **one lane**, where nothing queues in front of the engine:

| Term | From |
|---|---|
| Request start, client TTFT, input tokens | The load generator's per-request export (AIPerf `profile_export.jsonl`) |
| Engine prefill span | The first prefill step's schedule time to the last prefill step's emit time |
| Outside the engine | Client TTFT minus the engine prefill span (before plus after) |

- Fit `outside = base_ms + total_us × input tokens` with **total** input tokens, cached included.
  Agentic prompts are mostly cached, so the cost follows prompt length, not prefill work.
- The unqueued terms are the fitted totals less the paired tokenizer stage, both terms:
  `base_ms` = fitted base − tokenizer `base_ms`, and `per_input_token_us` = `total_us` −
  tokenizer slope, as `aisim_core.host_cost.lookup.overhead` splits a stored entry.
  `measure_unqueued.py` subtracts only the slope, so subtract the tokenizer `base_ms` yourself
  when you set `engine.extra_cpu_overhead` by hand.
- Expect almost all of it before the engine. After the engine is about 2 ms on SGLang; a large
  after-engine term means a detokenization or streaming cost, which belongs elsewhere.

## Before the run

1. Pick the deployment exactly as the E2E points ran it: image, server arguments, endpoint
   (chat or completions), load generator version and corpus. Record the host CPU model, and the
   CPUs each server process may use (count and affinity); a different count or affinity is
   measured, never scaled.
2. Confirm engine step timestamps exist for each step. The SGLang FPM step hooks record
   `host_scheduled_at_s` and `host_emitted_at_s`; the recorder keeps the clock pair that maps
   them to wall time. The fit needs, per request, when its first prefill step was scheduled and
   when its last prefill step was emitted. For an engine without per-step host timestamps, take
   both from engine-side per-request timestamps instead and say so. An arrival time replaces
   neither: it would count queueing or prefill compute as CPU overhead. When the engine records
   no such pair, this measurement does not apply: say so.
3. Use capture runs that are **not** the E2E points you will score. Fitting on the scored points
   makes the TTFT check in-sample; if unavoidable, mark those points in-sample in every report.

## Run

- Serve one lane for the duration and number of independent runs (different seeds or a fresh
  server) the user or the approved plan sets: at least two, so the spread can be reported. Exclude
  the load generator's warm-up. Lane 1 of a step capture campaign already qualifies.
- Measure each run:

  ```bash
  python .agents/skills/aisim-onboard-cpu-overhead-collect/scripts/measure_unqueued.py \
      --client <run>/c1/aiperf_artifacts/profile_export.jsonl \
      --steps <run>/fpm.jsonl --tokenizer-us <queued tokenizer slope> --output <run>/unqueued.json
  ```

- Gate each run: the script refuses fewer than 30 matched requests; the fit-quality pass line
  (R²) comes from the user or the approved plan. Report every run's R² and the runs that fail; do
  not average them in.

  <!-- example -->
  One campaign used 15 minutes of profiling per run and R² of at least 0.8.
  <!-- /example -->

- An agent lane can have several requests in flight (subagents run beside the main chain). The
  script drops a request that overlaps another one and reports `overlapping_dropped`: its time
  outside the engine includes waiting behind the other request. On one one-lane AgentX capture
  about 40 % of the requests overlapped, and keeping them gave R² near 0 (a few waits of seconds
  dominate the fit) where the isolated requests gave R² 0.84 and 0.97. `--keep-overlapping`
  restores the old behaviour. The test compares each request's whole start-to-end interval; a
  record without `request_end_ns` cannot be shown to be alone, so it is dropped too (counted in
  `overlapping_dropped`).

## Result

- Use the mean over the runs (what `write_unqueued_entry` stores) and report the spread.
- Write the public entry with `aisim_core.data.host_cost.write_unqueued_entry(root,
  framework=..., version=<served version>, system=..., endpoint=..., model=<Hugging Face repo>,
  runs=[{run, requests, base_ms, total_per_input_token_us, r2}], tokenizer_manifest=<the paired
  host-cost-profile manifest, same framework and system>, method={"measure": <how the runs were
  measured and which runs; no hosts or jobs>, "in_sample": <true when the runs include E2E points
  you will score>})`. Per run, take `base_ms` and `total_per_input_token_us` from the script's
  `outside_engine_fit` (`base_ms`, `us_per_token`), `r2` from the same fit and `requests` from
  `matched`; never from its `extra_cpu_overhead` block, which already subtracts the tokenizer
  slope. Validate the tree with `aisim_core.data.mirror.validate_tree(..., profile="public")`.
- Record the per-run JSON, the run identities and the host CPU with the campaign evidence,
  following the evidence rules in [SKILL.md](../SKILL.md).

## Validate

Replay the E2E points twice, tokenizer only and then tokenizer plus `engine.extra_cpu_overhead`,
and report as [SKILL.md](../SKILL.md) describes. Name what is left. A gap that stays at high lane
counts while one lane closes is queueing or cache behaviour, not request overhead.

Measured B300 coefficients are in the
[measured CPU overhead](../../../../docs/replay/engine/README.md#measured-cpu-overhead) table.

<!-- example -->
One B300 campaign validated this way, with coefficients that differ slightly from the published
ones. Pricing both stages took the TTFT e2e error of vLLM 0.31.0 chat (Qwen3.5, learned FPM) from
about 40% to 0.6–11% (lanes 1 and 4 in-sample), and of SGLang 0.5.20 chat (GLM-5.3 MTP, learned
FPM) from 24.7% to 13.0% on average, out of sample.
<!-- /example -->
