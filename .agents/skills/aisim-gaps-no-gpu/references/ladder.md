<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# The ladder on CPU

Reference of [`aisim-gaps-no-gpu`](../SKILL.md). The ladder orders the checks for one failing
point from cheap to costly. This skill runs the CPU rungs. The GPU rungs belong to
[`aisim-gaps-with-gpu`](../../aisim-gaps-with-gpu/SKILL.md): name them in the report, do not run
them here.

| Rung | Question | Runs in | Cost |
|---|---|---|---|
| 0 Truth audit | Is the measurement the experiment AISim predicts? | this skill; re-collecting a flagged point runs in aisim-gaps-with-gpu | CPU |
| 1 Step on its own batches | Does AISim price the failing point's own steps correctly? | this skill when step records exist; the step capture runs in aisim-gaps-with-gpu | CPU, or one capture |
| 2 Kernel term | Which op term owns the step error? | aisim-gaps-with-gpu | one trace per term |
| 3 Serving breakdown | The steps pass; where do TTFT and TPOT go? | this skill; serving stages the truth lacks are measured in aisim-gaps-with-gpu | CPU |
| 4 Controlled experiment | A named hypothesis that the workload cannot vary | aisim-gaps-with-gpu | GPU |
| 5 Score a fix | Does the fix hold on every cell? | aisim-gaps-with-gpu | CPU |

- Start every failing point at rung 0. Climb one rung at a time and stop at the first rung that
  explains the miss.
- Never reach for a costlier rung while a cheaper one is unanswered for the same point.
- Compare adjacent layers only: never attribute a residual across more than one rung.
- The failing metric does not name the owner: a scheduler or prefill error can move TPOT, and a
  kernel error can move TTFT. Let each rung's evidence pick the component.

## Rung 0: truth audit

Is the measurement the thing AISim predicts? Read the truth run's own provenance: its launch
command, server log, client output and image. Metadata fields that describe a run are claims about
it ([records are claims](../SKILL.md#claims)); when they disagree with the run's own output, the
run's output wins. Use the rows of the
[benchmark guidelines](../../../../docs/perf-model/collector/README.md#benchmark-guidelines) as the
list of facts a measurement must state. A fact the run did not record stays unknown; never fill it
with a default.

0. **Record integrity.** Before reading a truth record that has a `manifest.json`, validate it
   offline inside its dataset tree, where its artifact paths resolve:
   `aisim data validate <entry directory or manifest.json>` checks the schema, the hash of
   `identity` against `configuration_id`, and each artifact's size, SHA-256 and row count
   ([validate a dataset](../../../../docs/reference/cli.md#validate-dataset)). Read the record only
   when the output shows `"ok": true` and `"manifests"` above 0; reading the JSON by hand checks
   nothing. A `configuration identity hash mismatch` means that the identity (framework version,
   parallelism, precision, deployment, settings) changed after the record was written. Then read
   none of its identity fields as fact: report the point as an evidence gap, ask the producer for
   the original record or the server log, and set no prediction input from it.
1. **Runtime and model.** The image digest; the framework version and source commit read inside
   the image or from the server log, with any local patch or build suffix. A nightly or custom
   build is not its nearest release. The revisions of the checkpoint, any draft model and the
   tokenizer that the server loaded: a model name does not pin them. On the prediction side: the
   AISim commit, its native build and the data revisions it read.
2. **Flags.** Every server argument and environment variable of the launch. Check in the framework
   source at the run's own version whether each one exists and is active there: a flag that the
   release does not have did nothing, and a flag that the prediction ignores is a mismatch.
3. **Effective settings.** What the server logged, not what the launch asked for, for every
   setting a matched comparison needs
   ([freeze the comparison](../../aisim-onboard-validate/references/scoring.md#freeze-the-comparison)):
   above all the rank groups (attention TP and DP, MoE TP and EP; GAP-003), the precision of each
   component and of the KV cache, graph mode and captured sizes per phase, the scheduler limits
   and hardware-dependent defaults (GAP-002), KV capacity, and the speculative method, depth and
   acceptance. Compare each with the prediction's configuration and its effective values. Replay
   is configured from these values as
   [configure replay](../../aisim-onboard-validate/references/scoring.md#configure-replay-from-the-servers-resolved-settings)
   describes.
4. **Workload.** Actual input and output lengths per request (not the requested ones), arrival
   times or concurrency, request count, seed, the trace or corpus with its hash (a name does not
   pin it), chat template, multi-turn structure, and the warm-up and cache state when measurement
   started (GAP-016, GAP-027).
5. **Timing boundary.** Client or server clock, the events that start and stop TTFT, the TPOT
   definition, units, and the same statistic on both sides (GAP-014, GAP-026).
6. **Request accounting.** Every request the client sent appears in the truth with its lengths and
   status. Failed, cancelled and single-token requests are counted, never dropped (GAP-021).
7. **Host.** The serving host's CPU model, the CPUs each server process may use, the frontend and
   the client version. The [host component](components/host.md) needs them.
8. **Version distance.** When the truth ran a nightly or another release than the one the
   performance data was collected on, diff the kernels and modules the model uses between the two
   (attention and its variants, linear attention, MoE, quantized GEMM, embeddings, speculative
   decoding). Each difference is a caveat on that point; it becomes a cause only when a check ties
   it to the error.
9. **Series consistency.** When several points share one deployment, diff their prediction
   configurations and their truth manifests key by key, leaving out paths and the per-point load
   fields (lanes, cursors, selections). A key that differs at one point only is a lead for that
   point before any statistic: a missing host-cost block, another `engine.backend_version` or
   estimator setting, another framework version or commit. An error that looks like its
   neighbors' does not clear it.

| Finding | Action |
|---|---|
| The prediction's inputs differ from the truth run's effective settings, or from the other points of the same deployment without a recorded reason | correct the prediction's configuration with the values the run's provenance shows, or, for an input the run does not record (such as host cost), with the other points' values, labelled as an estimate. `engine.backend_version` follows [its own rule](../../aisim-onboard-validate/references/scoring.md#configure-replay-from-the-servers-resolved-settings). Rerun on CPU and report both predictions. Use the corrected prediction for every later rung and statistic at that point; when the correction is such an estimate, report each statistic with and without it. This is not an AISim fix |
| The truth ran, or is recorded as running, something other than the deployment under test (runtime, flags, workload, boundary) | a non-model cause for that point. Check the record first (item 0 above, and the run's own logs): a label that fails its record check or contradicts the run's output is unconfirmed. The settling measurement is a re-collection on the intended runtime (aisim-gaps-with-gpu); the user decides whether to accept the cause. Until then, keep the point out of every statistic used for a shared cause, or report each such statistic with and without it |
| A fact the comparison needs is unknown | an evidence gap in the report; name the record or log that would close it |
| No mismatch | rung 1, except a TTFT miss that is constant per request ([host fit](triage-statistics.md#host-fit)): rung 3. Without step records of the failing point, name a step capture there as rung 1's settling measurement (aisim-gaps-with-gpu), then run rung 3 on CPU under its [entry rule](#rung-3-serving-breakdown) |

<!-- example -->
From one earlier campaign's third round: 5 E2E points had run a nightly runtime. Re-collecting them
on the pinned release gave 5 of the 6 points that started passing in that round.
<!-- /example -->

## Rung 1: step on its own batches

Does AISim price the failing point's own steps correctly? Run this rung only when measured step
records of the failing cell already exist. Without them, the settling measurement is a step capture
at the failing point, named for aisim-gaps-with-gpu. Records of the same cell at another load hold
other batches: read them as a neighbor, not as the point.

1. Use held-out records. A record marked diagnostic (a calibration seed or a warm-up window) is
   in-sample: read it only as a diagnostic. Check the capture against the
   [capture hazards](../../aisim-onboard-validate/references/step-capture.md#capture-hazards)
   and its
   [provenance](../../aisim-onboard-validate/references/step-capture.md#check-provenance-before-scoring)
   before reading it.
2. Price each measured step with the per-request lengths it actually ran, through AISim's
   per-iteration query: one `ForwardPassMetrics` per attention-DP rank, idle ranks included, never
   averaged or reduced before the call
   ([per-iteration queries](../../../../docs/perf-model/configuration.md#per-iteration-queries)).
   The rank rules of [step MAPE](../../aisim-onboard-validate/references/scoring.md#step-mape)
   say which rank is the measured step.
3. Use the same timing configuration as the replay that missed, so that step and E2E numbers come
   from one model, and one pinned scorer build
   ([pinned scorer](../../aisim-onboard-validate/references/step-capture.md#score-with-a-pinned-scorer)).
   For SGLang step shards,
   `python -m scripts.fpm_accuracy.score_sglang_steps score ... --pairs-out <file>` writes every
   priced step.
4. Compare by phase and by regime, and fit the residual
   ([per-phase residual fit](triage-statistics.md#per-phase-residual-fit)).
5. Read the evidence of the worst steps: `estimate_forward_pass_detailed(metrics_by_rank)` returns
   each rank's operations with their source (operation-level models) or the direct lookups with
   their supporting measurements (whole-forward FPM)
   ([direct FPM query evidence](../../../../docs/perf-model/api/python.md#direct-fpm-query-evidence)).

| Result | Next |
|---|---|
| Steps match by phase and regime | the miss is not in the step model: rung 3 |
| The error sits in one phase and one batch or context range | read the selected rows for that range ([op](components/op.md)); the kernel term (rung 2) settles it |
| A constant offset per step everywhere | suggests per-step overhead ([step](components/step.md); GAP-007, GAP-030) but does not establish it; rung 2 confirms the term before anyone prices it |
| A proportional error | a missing or mispriced op, dtype or layer mix ([step](components/step.md)) |
| An FPM profile prices the steps | [fpm](components/fpm.md) |

## Rung 3: serving breakdown

Rung 3 reads the serving layer after rung 1 has shown that the failing point's own steps pass, or
that their error does not explain the miss
([side error](triage-statistics.md#side-error-and-propagation)). This holds for a TPOT miss and for
a TTFT miss that grows with prompt tokens. A TTFT miss that is constant per request
([host fit](triage-statistics.md#host-fit)) needs no step check first. Without step records of the
failing point, still run the checks below on CPU, but:

- mark each serving finding (host, prefix, queue, acceptance) as resting on unverified steps:
  TTFT, queue time and TPOT all inherit step time;
- list the step capture at the failing point as the first settling measurement in the report: the
  prefill side for TTFT, the decode side for TPOT;
- hand off no serving fix until that capture shows that the steps pass.

Everything here is replay on CPU and reading. Read the workload's reference alongside this rung:
[static workloads](static-workloads.md), such as InferenceX, or
[agentic workloads](agentic-replay.md), such as AgentX.

1. **Predictor.** AISim engine replay (`aisim predict --stack engine`), never `cli_estimate`
   ([the predictor](../../aisim-onboard-validate/references/scoring.md#the-predictor)), configured
   from the run's resolved settings
   ([configure replay](../../aisim-onboard-validate/references/scoring.md#configure-replay-from-the-servers-resolved-settings)).
2. **Host cost first.** State what the replay priced: `engine.tokenization`,
   `engine.extra_cpu_overhead`, `engine.detokenization`. AISim has no default yet, so unset means
   no host cost. Fit the missing TTFT ([host fit](triage-statistics.md#host-fit)) and read the
   [host component](components/host.md).
3. **Stages per request.** Rerun with `--capture-per-request` and read `requests.jsonl`:
   `arrival_time_ms`, `tokenized_ms` (the request reached its worker's engine, after
   `engine.tokenization` and `engine.extra_cpu_overhead`; present when either is priced),
   `first_admit_ms`, `first_token_ms`, `ttft_ms`, `first_admission_reused_input_tokens`. SGLang
   workers with `host_loop` add their own stage timestamps
   ([prediction directory](../../../../docs/reference/cli.md#prediction-directory)). Compare each
   stage with the truth's per-request rows where the truth recorded it.
4. **Arrivals.** Replay open loop with the measured arrival times
   ([trace source](../../../../docs/replay/workloads.md#trace-source)). For multi-turn workloads,
   compare the arrival gaps per turn.
5. **Prefix reuse.** Per request, measured cached tokens against replay's
   `first_admission_reused_input_tokens`
   ([prefix and queue deltas](triage-statistics.md#prefix-and-queue-deltas)).
6. **Queue and admission.** Measured queue time against replay's `first_admit_ms` minus
   `tokenized_ms` (or minus `arrival_time_ms` when the record has no `tokenized_ms`), on the same
   boundary.
7. **KV capacity.** Replay once with the runtime's logged KV capacity, as usable blocks per
   attention-DP rank at the runtime's block size
   (`engine.workers.<role>.kv_cache.capacity: {type: fixed, blocks: <n>}`,
   [KV cache](../../../../docs/replay/engine/kv-cache.md#gpu-cache-g1)). Subtract the blocks the
   runtime reserves: vLLM's block count includes one null block that no request uses, and
   replay's pool has none. A hybrid model's recurrent state takes blocks from the same pool: set
   `state_cache` as well, so that replay charges each request's state against those blocks
   ([state cache](../../../../docs/replay/engine/kv-cache.md#state-cache)). If the miss closes,
   the scheduler is cleared and capacity estimation owns it ([memory](components/memory.md)).
8. **Speculative acceptance.** Compare the measured accepted length per round with what replay
   used, plus the base token ([acceptance](triage-statistics.md#acceptance)). Replay takes the
   acceptance that the benchmark pinned or measured, as configuring replay requires.
9. **Source.** Read the engine's and the load generator's source at the pinned versions for the
   behavior in question: admission, chunking, prefix reuse, speculative acceptance, the timing
   boundary.

Then read the patterns in [serving](components/serving.md). When every check ran and none explains
the miss, return to rung 0 (recipe or workload mismatch) before naming a controlled experiment
(rung 4) for aisim-gaps-with-gpu.
