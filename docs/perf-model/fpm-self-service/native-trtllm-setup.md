<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Collect native TRT-LLM forward-pass measurements

This is the qualified configuration for the original `deepseek-ai/DeepSeek-V4.1-Flash`
checkpoint and tokenizer at revision `fb2764a5cf321eaa5070ca8f9e892818f477c16d`.
It serves on four B200s for aggregated inference and on eight B200s of one
host for separate prefill and decode. Its workload limits are a
262,144-token context, 256 running requests and prefix reuse. Qualified
means two things here: the capture checks below passed, and a frozen model
trained on the capture was scored on held-out passes of the same workload.
Both were done with the label Dynamo 1.7.0 publishes, TRT-LLM's iteration
timer. The scores are in the
[measured results](../../../benchmarks/evidence/fpm_trtllm_agentx_iterlatency_20261202/README.md).
Read them with the timer's
[known limit](e2e-gbdt.md#trt-llm-iteration-timing).
Replay with a TRT-LLM model has not been run. Training, evaluation and
online updates then follow the [shared walkthrough](e2e-gbdt.md). Repeat the
capture checks below when qualifying another deployment. The upstream TP4
transfer example uses an NVFP4 checkpoint.
[Checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/fb2764a5cf321eaa5070ca8f9e892818f477c16d) ·
[Upstream P/D test](https://github.com/NVIDIA/TensorRT-LLM/blob/b96ba434e8a05e2ab52d2082bd8d70b1d844739b/tests/integration/defs/disaggregated/test_disaggregated.py#L3066-L3133) ·
[Upstream engine settings](https://github.com/NVIDIA/TensorRT-LLM/blob/b96ba434e8a05e2ab52d2082bd8d70b1d844739b/tests/integration/defs/deepseek_v41_serving.py#L42-L75) ·
[Capture checks](../../../benchmarks/evidence/fpm_trtllm_agentx_iterlatency_20261202/capture-checks.md) ·
[Measured results](../../../benchmarks/evidence/fpm_trtllm_agentx_iterlatency_20261202/README.md) ·
[Timer report](../../../benchmarks/evidence/fpm_trtllm_agentx_iterlatency_20261202/iteration-timer.md) ·
[Earlier results with the forward-only GPU label](../../../benchmarks/evidence/fpm_trtllm_agentx_bc_20261126/README.md)

## Prepare the worker and frontend

Use Dynamo 1.7.0 and the TRT-LLM 1.4.0rc2 PyTorch backend as released. The
linux/amd64 image is
`nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime@sha256:f49b925f4b87dddc8e4ce22bfdfa263720608fcad57126b56fa240032b380157`.
It needs no change: Dynamo 1.7.0 publishes TRT-LLM's iteration timer,
`iterLatencyMS`, as the label. Read its
[known limit](e2e-gbdt.md#trt-llm-iteration-timing) before you use the
labels.

Use the image's Python environment for serving. Save the image digest and
these package versions with the capture, because a later release may change
what the timer measures under the same name. The frontend block below writes
the versions to `$RUN/versions.txt`.

```bash
source /opt/dynamo/venv/bin/activate
python3 -c 'from importlib.metadata import version as v; print(v("ai-dynamo"), v("ai-dynamo-runtime"), v("tensorrt-llm"))'
```

This image prints `1.7.0 1.7.0 1.4.0rc2`.

In Bash, set `MODEL_PATH` to the local pinned snapshot and `RUN` to a new,
absolute path on a writable volume. All processes in these examples share a
filesystem and network namespace. Start each topology and each run in its own
directory. Use the GPU ordinals visible inside the allocation.

```bash
export MODEL=deepseek-ai/DeepSeek-V4.1-Flash
mkdir "${RUN:?set RUN to a fresh absolute path}"
python3 -c 'from importlib.metadata import version as v; print(v("ai-dynamo"), v("ai-dynamo-runtime"), v("tensorrt-llm"))' >"$RUN/versions.txt"
test -r "${MODEL_PATH:?set MODEL_PATH to the mounted snapshot}/config.json"
export DYN_NAMESPACE=trt-bc DYN_DISCOVERY_BACKEND=file DYN_FILE_KV="$RUN/discovery"
export DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq
mkdir "$DYN_FILE_KV"
DYN_SYSTEM_PORT=8080 DYN_HTTP_PORT=8000 python3 -m dynamo.frontend --http-host 127.0.0.1 \
  >"$RUN/frontend.log" 2>&1 & frontend=$!
```

Save the aggregated settings as `$RUN/engine.yaml`. They start from the
upstream test settings for this model, linked above, with the limits raised
and prefix reuse turned on. For P/D, change
`max_num_tokens` to 4096 and the CUDA Graph `batch_sizes` to
`[1, 2, 4, 8, 16, 32, 64, 128]`; both roles then load that file. List CUDA
Graph sizes up to your largest decode batch. The model's configuration
selects its attention layout and weight format. Capture the engine's
effective settings, including KV dtype and CUDA Graph sizes, in each role's
startup log.

```yaml
tensor_parallel_size: 4
pipeline_parallel_size: 1
moe_expert_parallel_size: 4
enable_attention_dp: false
max_batch_size: 256
max_num_tokens: 8192
max_seq_len: 262144
enable_chunked_prefill: true
disable_overlap_scheduler: true
speculative_config: null
enable_iter_perf_stats: true
iter_perf_stats_interval: 1
attn_backend: TRTLLM
allreduce_strategy: NCCL
trust_remote_code: true
custom_tokenizer: deepseek_v41
cuda_graph_config:
  enable_padding: true
  batch_sizes: [1, 2, 4, 8, 16]
kv_cache_config:
  host_cache_size: 0
  tokens_per_block: 128
  enable_block_reuse: true
  enable_partial_reuse: false
  free_gpu_memory_fraction: 0.6
```

`free_gpu_memory_fraction` is a share of the GPU memory left after the
weights load, not of the GPU's total memory.

## Start the measured workers

Set `AIS_REPO` to the AISim checkout in the serving environment. For the
pilot run, tap the worker's existing stats reader to record raw iteration
IDs, the iteration and GPU-forward timers, and batch counters. The pilot tap writes to
disk synchronously. Set `FPM_PILOT=0` for the measured run. The two parser
arguments give chat requests this model's reasoning and tool-call parsing.

```bash
PILOT_TOOLS="${AIS_REPO:?set AIS_REPO to the mounted AISim checkout}/scripts/fpm_self_service/trtllm_pilot"
FPM_PILOT=1
export DYN_FPM_TRACE=1 DYN_FPM_MODE=full
export DYN_FPM_MAX_SEGMENTS=64 DYN_FPM_JSONL_GZ_ROLL_BYTES=134217728
worker() {
  local role=$1
  shift
  local -a entry=(-m dynamo.trtllm)
  if [[ $FPM_PILOT == 1 ]]; then
    entry=("$PILOT_TOOLS/probe_worker.py" "$RUN/$role/engine-pilot.jsonl")
    if [[ $role != aggregated ]]; then
      export DYN_LOG=info TLLM_ENABLE_CACHE_TRANSFER_PERF_INFO=1
      export TRTLLM_KVCACHE_TIME_OUTPUT_PATH="$RUN/$role/transfers"
      mkdir "$TRTLLM_KVCACHE_TIME_OUTPUT_PATH" || return 1
    fi
  fi
  exec python3 "${entry[@]}" --model-path "$MODEL_PATH" --served-model-name "$MODEL" \
    --extra-engine-args "$RUN/engine.yaml" --kv-block-size 128 --gpus-per-node 4 \
    --dyn-reasoning-parser deepseek_v41 --dyn-tool-call-parser deepseek_v41 "$@"
}
```

For aggregated serving, start one worker.

```bash
mkdir -p "$RUN/aggregated/traces"
CUDA_VISIBLE_DEVICES=0,1,2,3 DYN_SYSTEM_PORT=8081 DYN_FPM_OUTPUT_PATH="$RUN/aggregated/traces/fpm" \
  worker aggregated --disaggregation-mode agg >"$RUN/aggregated.log" 2>&1 & aggregated=$!
```

For P/D, start one worker per role with disjoint GPU masks. Both use
the NIXL Python transceiver and UCX. The override raises the KV transfer
wait from 60 s to 1,800 s, for long prompts that queue behind each other. It
also enables a 2 GiB host KV tier per TP rank, or 8 GiB per role and 16 GiB
across both roles. The common YAML explicitly disables this tier for
aggregated serving. Reserve additional host RAM for checkpoint loading,
pinned model tables and engine warmup. The runtime can size an unspecified
KV tier using node memory even if the job has a lower cgroup limit. The
pilot saves transfer CSVs under each role's `transfers/` directory and
records request-to-engine ID mappings in the worker logs.

```bash
mkdir -p "$RUN"/{prefill,decode}/traces
pd='{"cache_transceiver_config":{"backend":"NIXL","transceiver_runtime":"PYTHON","kv_transfer_timeout_ms":1800000},"kv_cache_config":{"host_cache_size":2147483648}}'
export TRTLLM_NIXL_KVCACHE_BACKEND=UCX TRTLLM_NIXL_NUM_THREADS=1
CUDA_VISIBLE_DEVICES=0,1,2,3 DYN_SYSTEM_PORT=8081 DYN_FPM_OUTPUT_PATH="$RUN/prefill/traces/fpm" \
  worker prefill --disaggregation-mode prefill --override-engine-args "$pd" >"$RUN/prefill.log" 2>&1 & prefill=$!
CUDA_VISIBLE_DEVICES=4,5,6,7 DYN_SYSTEM_PORT=8082 DYN_FPM_OUTPUT_PATH="$RUN/decode/traces/fpm" \
  worker decode --disaggregation-mode decode --override-engine-args "$pd" >"$RUN/decode.log" 2>&1 & decode=$!
```

### Start ranks explicitly on Slurm

On a host where the default TRT-LLM executor stalls while spawning its MPI
children, start the four ranks with the release's `trtllm-llmapi-launch`.
Use the image's matching Open MPI binaries and libraries. On a single
Pyxis node, launch the container with `srun --mpi=none` and run each local
`mpirun` outside the outer task's MPI rank environment. The measured runs
did that in their driver, which removed every `SLURM_*`, `PMI_*`, `PMIX_*`
and `OMPI_*` variable inside the container before anything else. In Bash
that is:

```bash
unset $(compgen -e | grep -E '^(SLURM|PMI|PMIX|OMPI)_')
```

Set each role's GPU mask and its transfer variables before starting
`mpirun` so that every rank inherits them. With an MPI environment
allowlist, also pass the role's `DYN_*`, NIXL and transfer-report settings
explicitly with `-x NAME`. P/D uses two independent four-rank groups.
[TRT-LLM Slurm launcher](https://github.com/NVIDIA/TensorRT-LLM/blob/b96ba434e8a05e2ab52d2082bd8d70b1d844739b/examples/disaggregated/README.md#launching-disaggregated-servers-on-slurm-clusters)

The measured single-node runs used 56 CPUs and 1,000 GiB of host RAM for
aggregated serving, and 112 CPUs and 1,800 GiB for the P/D pair. An earlier
aggregated launch reached a 500 GiB host-memory limit during startup.
After the `unset` above, both topologies set `OMPI_MCA_pml=ob1`,
`OMPI_MCA_btl=self,tcp` and `OMPI_MCA_btl_tcp_if_include=lo` for MPI
control traffic on that host. P/D transferred KV blocks with NIXL/UCX.

For that launch mode, replace the final `exec python3` in the Bash
`worker` function with the following command. The application writes its
PID before starting Dynamo. After the client drains, signal the PID in
`$RUN/$role/app.pid` and wait for the outer launcher to exit. This lets
the worker close its native traces. A root-mapped container requires the
Open MPI root-launch settings for that environment.
Clear the outer Slurm rank and size in each MPI child immediately before
the TRT-LLM launcher. That launcher prefers `SLURM_PROCID` and `SLURM_NTASKS`
over Open MPI's rank and size; inheriting `0` and `1` from the outer task
would make every child start the rank-zero application. The measured runs
did not have this `env -u`: after the `unset` above the two variables were
already gone. It was checked against the release's launcher script and has
not been run on a cluster.

```bash
exec mpirun --bind-to none -np 4 -x CUDA_VISIBLE_DEVICES \
  env -u SLURM_PROCID -u SLURM_NTASKS trtllm-llmapi-launch \
  bash -c 'printf "%s\n" "$$" > "$1"; shift; exec "$@"' bash "$RUN/$role/app.pid" \
  python3 "${entry[@]}" --model-path "$MODEL_PATH" --served-model-name "$MODEL" \
  --extra-engine-args "$RUN/engine.yaml" --kv-block-size 128 --gpus-per-node 4 \
  --dyn-reasoning-parser deepseek_v41 --dyn-tool-call-parser deepseek_v41 "$@"
```

## Qualify the native capture

The pilot client waits for the named model at `/v1/models` and sends 41
bounded requests: a short warm-up completion, two streaming chat requests, a
prompt three prefill budgets long, a 100,000-token prompt with its exact
repeat and an extension, a 250,000-token prompt, a 32-request burst and a
request after an idle pause. Set `BUDGET` to the measured role's
`max_num_tokens`. After the client finishes, send SIGTERM to each worker and
wait for it to close its traces. Then stop the frontend. Keep all worker exit
statuses and logs.

```bash
BUDGET=8192  # 4096 in the P/D deployment
python3 "$PILOT_TOOLS/smoke_long_context.py" --mode pilot --model "$MODEL" \
  --budget "$BUDGET" --wait-seconds 5400 --output "$RUN/client.jsonl"
# In the aggregated deployment:
kill -TERM "$aggregated"
wait "$aggregated"
# In the P/D deployment, use these two commands instead:
# kill -TERM "$prefill" "$decode"
# wait "$prefill"; wait "$decode"
kill -TERM "$frontend"
wait "$frontend"
```

For a deployment with a smaller context limit, lower `--long-tokens`
(100,000 by default) and `--near-max-tokens` (250,000 by default). Three
things must fit in the context limit:

- the near-limit prompt and its 16 output tokens;
- the extension, which is `--long-tokens` plus half a budget, and its 16
  output tokens;
- the burst prompts, which are up to four budgets long with 64 output tokens.

With reuse on, `check_reuse.py` also needs `--long-tokens` to be at least
four budgets plus 256 tokens, and more than 256 tokens above a multiple of
the budget. It rejects the receipt otherwise, after the pilot has run.
Together these need a context limit a little over four and a half budgets:
about 37,150 tokens at a budget of 8,192.

Read the component and producer ID from each worker's
`FPM trace initialized` log entry, and the worker ID from the
`FPM direct publisher started` entry logged just after it. In the measured
runs the worker ID was the same number as the producer ID. Set them as
`COMPONENT`, `PRODUCER_ID` and `WORKER_ID` for the role you are checking.
Check role registration and record each worker lifetime. Run the shared
validator with the expected identity, then compare raw busy stats with the
five exported counters and the iteration timer in seconds. Repeat for each
role. On the aggregated or prefill role, check that
the repeat and the extension skipped the shared prefix. For P/D, match the
completed multi-chunk request to the worker transfer ID and to a receipt
with a positive size from each of the four decode ranks.

```bash
FPM_ROLE=aggregated  # prefill, then decode, in the P/D deployment
python3 "$AIS_REPO/scripts/fpm_accuracy/validate_native_capture.py" \
  --trace-dir "$RUN/$FPM_ROLE/traces" \
  --expect "$FPM_ROLE" "$DYN_NAMESPACE" "${COMPONENT:?}" "${PRODUCER_ID:?}" "${WORKER_ID:?}" 0 \
  --report "$RUN/$FPM_ROLE/capture.json"
python3 "$PILOT_TOOLS/check_pilot_timing.py" --role "$FPM_ROLE" \
  --raw "$RUN/$FPM_ROLE/engine-pilot.jsonl" "$RUN/$FPM_ROLE"/traces/*.jsonl.gz \
  >"$RUN/$FPM_ROLE/timing-check.json"
# Aggregated or prefill role:
python3 "$PILOT_TOOLS/check_reuse.py" --client "$RUN/client.jsonl" --reuse on --budget "$BUDGET" \
  "$RUN/$FPM_ROLE"/traces/*.jsonl.gz >"$RUN/$FPM_ROLE/reuse-check.json"
# P/D pilot only:
python3 "$PILOT_TOOLS/check_handoff.py" "$RUN/decode/transfers" --client "$RUN/client.jsonl" \
  --prefill-log "$RUN/prefill.log" --decode-log "$RUN/decode.log" --budget "$BUDGET" \
  >"$RUN/handoff.json"
```

The pilot passes when all of these hold:

| Check | It passes when |
| --- | --- |
| The deployment loads at the 262,144-token context and batch 256 | The workers register. |
| The chat endpoint works | Both streaming chat requests return 16 tokens with usage. |
| A 250,000-token prompt completes | It returns 16 tokens. |
| The native trace is valid | The validator exits 0 and `capture.json` has `"status": "valid"`. |
| Label and counters match the engine | `timing-check.json` reports every busy pass matched. |
| Prefix reuse works and is counted | `reuse-check.json` shows the skipped prefix reported as existing context. |
| Real KV transfer (P/D) | `handoff.json` has receipts on all four decode ranks for the multi-chunk request, and its `transfer_requests` equals the 41 requests in `client.jsonl`. |

Inspect the reported work classes before training. The timing checker
requires a prefill pass with existing context (a continued chunk or a reused
prefix) on prefill-capable workers and decode work on decode-capable workers.

Dynamo 1.7.0 also publishes TRT-LLM's start-up statistics row, which has no
scheduled work and a zero label. It is the `engine_idle: 1` in
`timing-check.json` and one of the idle records in `capture.json`. Step 2
leaves it out with the heartbeats.

`timing-check.json` also compares each label with the forward-only GPU time
of the same pass, under `label_vs_gpu_forward`. The
[timer report](../../../benchmarks/evidence/fpm_trtllm_agentx_iterlatency_20261202/iteration-timer.md#how-it-shows-in-the-pilot)
says how to read it.

## Run the workload

The measured run is a new run. Set `RUN` to a new path, repeat the frontend
block and save `engine.yaml` there again. Set `FPM_PILOT=0`, then start the
workers with the same start commands. In a new shell, paste the block that
defines `worker` first. That block sets `FPM_PILOT=1`, so set it to 0 after
it. Send the short requests, wait at least five seconds, then start your
own workload client as in the
[shared walkthrough](e2e-gbdt.md#smoke-then-run-your-workload). Stop the
workers with SIGTERM after the client drains. Find each role's smoke
boundary afterwards, in the closed traces, as described below.

```bash
python3 "$PILOT_TOOLS/smoke_long_context.py" --mode window --model "$MODEL" \
  --budget "${BUDGET:?set BUDGET to max_num_tokens of the measured role}" --wait-seconds 5400 \
  --output "$RUN/smoke.jsonl"
```

Keep the workload client stopped for at least five seconds after these
requests return, while each role's pending engine statistics and FPM
publications drain. The smoke rows end at a worker-side boundary, not at
the client's last `finished_ns`: busy records can be published after the
final HTTP response. In the measured runs the last two or three smoke
passes of each aggregated and decode worker were published up to 20 ms
after it
([run record](../../../benchmarks/evidence/fpm_trtllm_agentx_bc_20261126/provenance.md#workload-and-provenance)).

For every role (both prefill and decode in P/D), the boundary is an idle
heartbeat: a record with no scheduled prefill or decode request, published
after the last smoke response by the same worker and rank. Its other
scheduled-work counters and its `wall_time` are zero too. An idle record
before the smoke requests complete is not this boundary. If another smoke
pass follows an idle record, the next idle heartbeat replaces it. The wait
is not a drain signal and proves nothing by itself; the heartbeat does.
After the workers close their traces, find it in each role's native files
and keep the report with the run:

```bash
FPM_ROLE=aggregated  # prefill, then decode, in the P/D deployment
python3 "$PILOT_TOOLS/smoke_boundary.py" --smoke "$RUN/smoke.jsonl" \
  "$RUN/$FPM_ROLE"/traces/fpm.*.jsonl.gz >"$RUN/smoke-boundary.$FPM_ROLE.json"
```

The report holds the heartbeat's file, line, `counter_id` and
`observed_at_unix_ms`. In step 2, start the role's selection at the
`first_file` and `first_line` it prints. That excludes the boundary itself
and all preceding smoke rows, including busy rows published after the HTTP
response. `busy_rows_before` is the excluded count for the role.

The command counts every pass published less than a second after the last
response as a smoke pass. `last_smoke_pass_ms_after_response` is the figure
to check: it was at most 20 in the measured runs. If it is in the hundreds,
a smoke pass was published late, or the workload started in that second and
its passes were counted as smoke.

The first pass after the boundary has to be the workload's, and a record
does not say which request its pass served. The command goes by your wait
instead. It fails when that pass was published sooner after the last smoke
response than `--workload-wait-seconds`, five by default: such a pass is a
smoke pass published late or a workload started early. If you waited longer,
pass your own wait. The report gives the pass's delay as
`first_pass_ms_after_response`; it was 259 to 287 seconds in the measured
runs.

The command also fails when a pass comes a second or more after the last
response and no idle record lies after both that response and the last
smoke pass, and when no pass follows the boundary. Nothing then marks where
the smoke ends or where the workload begins.

The boundary above is for the smoke requests only. If your workload client
has a warmup phase of its own, leave its passes out as well and say how many
they are. With several load tiers in one capture, each tier's warmup sits
inside the trace file; give the file one line range per stretch you keep
([step 2](e2e-gbdt.md#2-check-and-prepare-the-data)). State with the scores
whether the drain passes are included. The 2 December runs leave the warmup
out and keep the drain
([counts](../../../benchmarks/evidence/fpm_trtllm_agentx_iterlatency_20261202/README.md#captures)).
The 25 November runs kept both
([counts](../../../benchmarks/evidence/fpm_trtllm_agentx_bc_20261126/provenance.md#workload-and-provenance)).

## Train, evaluate and update online

Follow [steps 2, 3 and 5](e2e-gbdt.md#2-check-and-prepare-the-data) of the
shared walkthrough. The training identity uses `backend: trtllm`,
`backend_version: 1.4.0rc2`, the actual serving role and the resolved
per-worker topology. Step 4, Replay, has not been run with a TRT-LLM model,
so its TTFT and TPOT are not qualified here.

| Result | Steps | What they do |
| --- | --- | --- |
| B only | 2 and 3 | Alternate the passes of each work kind into a training and a test half, train on one and score the frozen model on the other. |
| B+C | 5 | Start from the B-only model, predict every pass of a strictly later capture, then approximate planner admission from the busy records. |

An aggregated worker schedules prefill and decode in the same pass, so its
model needs three stores: prefill only, decode only and mixed. The trainer
builds a store only when the training half holds at least 20 passes of that
kind, and skips a smaller one with only a warning. Check the `mixed` count
in the capture report before training. Claim support for mixed passes only
when both the training and the test half contain them.

Step 5 needs a second, strictly later run with the same settings; it rejects
the capture used for training.

In step 5, add the approximate planner admission rule to the update command:

```bash
python "$AIS_REPO/scripts/fpm_self_service/adapt_gbdt.py" \
  --run-dir "$FPM_RUN" --role "$FPM_ROLE" \
  --output-dir "$FPM_RUN/models/$FPM_ROLE.adapted" \
  --admission planner-tick --record-predictions
```

This busy-only rule approximates heartbeat expiry from publication age; it
does not replay the actual idle heartbeat stream. Read the
[admission limits](e2e-gbdt.md#5-optional-adapt-and-save) before interpreting
its label selection as planner behavior.

The receipt `adaptation.json` then holds the frozen and the adaptive error
on every later pass, and the number of labels admitted. Compare the two
before you use the updated model. For this deployment the
[measured results](../../../benchmarks/evidence/fpm_trtllm_agentx_iterlatency_20261202/README.md#bc-with-the-planners-rule)
score B+C within one capture: the first half of the passes in capture order
trains a separate seed and the second half is replayed. Updating online did
not lower the mean error on the aggregated and decode workers, and on the
prefill worker the two models were close. So B only is the qualified result
for this deployment. The earlier runs with the forward-only GPU label also
ran step 5 on a later job.

For the decode role, part of the cause is known. A decode worker's records
reach the planner in bursts. Often nothing is published for about 115 ms
while the worker keeps running, then about seven records arrive together.
The last record before such a gap reports a pass that took longer than
average, and it stays the worker's latest record for the whole gap. The
planner reads each worker's latest record once per tick, so it reads this
record more often than its share. The online decode model then predicts
high.
[Measured results](../../../benchmarks/evidence/fpm_trtllm_agentx_iterlatency_20261202/README.md) ·
[Earlier results with the forward-only GPU label](../../../benchmarks/evidence/fpm_trtllm_agentx_bc_20261126/README.md)
