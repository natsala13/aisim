<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Capture serving steps for validation

Part of [`aisim-onboard-validate`](../SKILL.md). A step capture records each forward step the
serving scheduler ran, with its scheduled work per request and its measured time, so the
predictor can price that same work ([step MAPE](scoring.md#step-mape)).

Capture only when the user wants step MAPE and no usable step truth exists: published captures,
or earlier held-out captures whose own provenance matches the target runtime (image digest,
framework SHA, flags and resolved settings) for the same model, GPU, parallelism and workload. A
new AISim commit or data pin needs only re-scoring, not a new capture. A capture costs GPU
time. It needs the user's authorization and runs under the
[job contract](../../aisim-onboard/references/gpu-jobs.md#job-contract).

## Tools in this checkout

| Piece | What it does |
| --- | --- |
| `python/aisim/src/aisim_core/fpm_hooks/` | Adds per-request lengths to the forward-pass metrics stream of stock SGLang and Dynamo vLLM without patching them, and for SGLang also accepted tokens and per-category device time. `python -m aisim_core.fpm_hooks <module> -- <args>` runs a server module with the hooks; `python -m aisim_core.fpm_hooks record --endpoint <endpoint> --output <file>` records the stream |
| `scripts/fpm_accuracy/build_sglang_step_shards.py` | Splits an SGLang capture run into warm-up and profiling shards per seed and load tier, with a hash manifest. It reads each tier's windows from the AgentX client log |
| `scripts/fpm_accuracy/score_sglang_steps.py` | Prices each captured step (`score`) and pools cells (`merge`) |
| `scripts/fpm_accuracy/write_step_eval_records.py` | Writes the step record ([eval records](evaluate.md)) |

[SGLang serving-step scoring](../../../../scripts/fpm_accuracy/README.md#sglang-serving-step-scoring)
gives the commands, options and failure modes. For another framework, look among the scorers that
[step MAPE](scoring.md#step-mape) lists for one that reads your capture. Without one, the step
layer stays an evidence gap.

## Plan the capture

1. Run on the target runtime ([freeze the comparison](scoring.md#freeze-the-comparison)). Record
   any difference from the runtime of the end-to-end truth or of the performance data as a caveat
   on the cell.
2. Check that the scorer can read the cell. The SGLang scorer rejects attention DP above 1, scores
   speculation only as a nextn/MTP chain and prices only the `op_level` and `fpm_learned`
   estimation modes, and the shard builder needs the AgentX client log of every tier
   ([SGLang serving-step scoring](../../../../scripts/fpm_accuracy/README.md#sglang-serving-step-scoring)).
   If it cannot, do not capture: report the step layer as an evidence gap.
3. Start with the simplest deployment per GPU.
4. Capture two disjoint sets, for example two client seeds: a calibration set for diagnosis and a
   held-out set for scoring. Only the held-out set scores. Records of the calibration set carry
   `diagnostic` = `true` ([eval records](evaluate.md)). With the in-repo SGLang scorer and step
   writer, the held-out set is client seed 7 in the profiling window (`HELD_OUT_SEED` in
   `score_sglang_steps.py`), and seed 42 is the documented diagnosis seed. The writer refuses any
   other result unless `--allow-diagnostic` is given. Capture the held-out set with seed 7 and the
   calibration set with another seed, such as 42.
5. List only the phases the cell serves: prefill, decode and mixed, or with speculative decoding
   the forward passes of each round (for example verify and draft). With speculative decoding the
   target model may run only in verify, so a plain decode phase can have no cases. A capture that
   never schedules a mixed step has none. A listed phase with no steps is pending evidence, not a
   pass.
6. Write a stop rule per cell before the first job: how many hangs or failed windows you accept
   before you stop. The number comes from the user or an approved plan.

## Run windows

- Drive load with the workload's own client at each load tier. Run each window for at least the
  client's minimum duration
  ([run each job](../../aisim-onboard/references/gpu-jobs.md#run-each-job), item 6).
- Stop the client when the window ends, so the allocation does not sit idle.
- For a slow checkpoint load, prewarm the checkpoint and allow a long health timeout on the
  slowest GPU.

## Capture hazards

- **Profilers change the workload.** A full trace can stall the serving scheduler at the start of
  its capture range. Prefer a quiesced-start window, or a light timer (for SGLang, the hooks'
  device-time categories) that you calibrated against a full trace, term by term, on one cell
  before you trust it on other cells.
- **Label quiesced starts.** A quiesced start turns each window's start into a synchronized prefill
  burst. Label those captures, and do not compare them with free-running windows as one workload.
- **Record every hang.** Record each scheduler hang with its cell, window and profiler, and count it
  against the cell's stop rule.
- **Graph padding.** When the runtime pads a batch to a captured graph size (speculative tokens
  included), price graph-replayed operations at the padded batch, not at the live request count.
- **Price what the timer measures.** Work outside the step timer, for example an eager state update
  after a graph replay, is not part of that phase's price. It belongs to the iteration time that
  end-to-end replay sees.
- **Effective settings.** Record the settings the server resolved for every capture, not the
  requested ones.

## Check provenance before scoring

Read each capture's own provenance, not its metadata.

| Recorded with the capture | Compare with |
| --- | --- |
| Image digest | The target runtime's image |
| Framework version and source SHA, read inside the image, with local patches | The target framework release |
| Every environment variable and CLI flag the server ran with | The recipe's flags that exist in the target release |
| The settings the server resolved | The cell's settings |

Matching SHAs are not enough: compare the effective settings too. A flag that does not exist in
the target release, or a setting that differs, makes the capture a different cell. Recapture it,
or label it and say why. A capture that records no image digest or framework source SHA cannot
be matched to the target runtime: its score validates only the build it names, so say so on its
records. Keep the comparison with the records.

Carry the provenance into every record you write from the capture: the image digest, the
framework source SHA, and the environment variables and CLI flags the server ran with as one
name-to-value map. A record written with the library holds them as `Assumption` entries of kind
`truth` and status `verified`. The step writer takes extra facts only as estimated calibration
notes (`--assumption NAME=TEXT`): pass them there. Raw captures are deleted once processed
([rules for every step](../../aisim-onboard/SKILL.md#rules-for-every-step)), so a later reuse or
audit can repeat this check only from what the record holds. A stored record never changes: for a
record that may be published, first replace each local path or host name in the flags with a
public identifier ([scrub rule](../../aisim-dev-publish-aisim-data/SKILL.md#rules)).

## Score with a pinned scorer

- Score one validation with one pinned scorer build, and record that build (the SGLang scorer
  records its file digest and commit). Never merge results from different scorer builds.
- Give the scorer the timing configuration that replay compiles (`--timing-config`: the
  `ForwardPassPerfModelConfig` mapping of model, system, backend, version, parallelism,
  quantization and speculation). Step and end-to-end scores then judge one model.
- Pass `--gate` only when the user or an approved plan gave a threshold, and set `--min-steps`
  from the same source. The scorer's verdict uses its own tolerances: a phase passes up to the
  gate plus one point, and is judged only when `MIN_COVERAGE` of its priceable steps have a
  prediction. Report the measured MAPE, its standard error and coverage. Decide pass or fail
  yourself against the user's threshold and coverage
  ([decide](scoring.md#decide-and-hand-off)), and never quote the scorer's pass as the user's.
  Without a threshold the result is `measured, no threshold`.
- Exclude a known disturbance inside a window, for example a kernel compile or an allocator retry
  that the server logged, only through the scorer's `--exclude-intervals`, with a reason. The
  scorer counts each drop.
