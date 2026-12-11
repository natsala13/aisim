<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GPU jobs: route, contract and GPU time

Part of [`aisim-onboard`](../SKILL.md). Every AISim step that runs a GPU job follows this page:
ask for the collection route once, check that it meets the job contract, run and monitor each job,
and record its GPU time from the scheduler's record.

Run GPU jobs only for what the approved plan lists, within the user's go-ahead and each step's
estimate. The catalog groups feed that list but do not bound it: a catalog row covers a framework,
not one of its versions; a new GPU system has no rows; and collector smokes, host CPU overhead runs
and FPM probes are not catalog cells. An unknown cell is not authorization to collect it.

## Collection route

AISim does not know your cluster. Ask these questions once, in one message, while planning. Skip
any the user already answered. Save the answers with the plan; every later step uses them.

1. **Which skill or written instructions run GPU jobs?** For example an installed skill for the
   user's Slurm cluster, a Kubernetes runbook, or plain commands. If none exists, the user writes
   the steps down once.
2. **How is each job's GPU time read?** From the scheduler's own record: Slurm accounting, or the
   Kubernetes Job and Pod status. Never from wall time you measured yourself.
3. **Where may results go?** Local only, a private location, or a dataset repository; and whether
   benchmark outputs may leave the machine.
4. **Limits.** GPU types and counts, the per-job wall-clock limit, the queue or namespace, the
   container registry and image import method, and where model weights are cached.

If the user names no route, do not guess a cluster, scheduler, account or credentials: the plan
has no GPU steps.

On the FPM route, `aisim onboard probe-runtime`, `collect-fpm` and `validate-collection` launch GPU
work with `--execute`. Pick the `--executor` that the `probe-runtime` and `collect-fpm` help lists
for the user's route; `validate-collection` reuses the collection's deployment. With Slurm they
run inside an allocation the route provides and do not submit one: record that allocation's job.

## Job contract

The route must do five things. Check each against the user's skill or instructions before the first
GPU job. Do not improvise cluster access, accounts, partitions, namespaces or storage.

| Step | The route must | Used for |
| --- | --- | --- |
| Submit | Run a command in a named image with explicit resources: GPU type and count, nodes, CPU, memory, wall time and environment | Every collection, capture and truth run |
| Identify | Return a job ID that is unique on that cluster, and the cluster's name. Record the job as `<cluster>:<job id>`: the same ID can exist on another cluster | GPU-time records, resume, the recheck before a retry |
| Observe | Give the job's logs and its terminal exit status | Findings, failure handling |
| Account | Give the GPU-hours from the scheduler's own record of the job: never a wall clock around the submit command, never a typed number | [GPU time](#record-gpu-time-automatic-from-the-job-record) |
| Release | Stop the job and free its GPUs on request | Idle allocations, stopping a run |

A route that cannot return the scheduler's record leaves `gpu_time` `declared` (values the user
stated) or unknown; say so in the plan.

When the route has its own submit command, submit through it: it may set the job name, log paths
and `--parsable` itself, and refuse them as `sbatch` options. The other commands below still
observe, account and release the job, unless the route gives its own.

Slurm, for example:

```bash
JOB=$(sbatch --parsable --job-name=<run>-<step>-<what> --nodes=1 --gpus-per-node=<N> \
  --time=<hh:mm:ss> run.sh)
squeue -j "$JOB"                                                # observe while it runs
sacct -j "$JOB" --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES  # terminal state and exit code
sacct -D -j "$JOB" --parsable2 \
  -o JobID,JobName,State,Submit,Start,End,ElapsedRaw,Elapsed,NNodes,AllocTRES > sacct.txt  # account
scancel "$JOB"                                                  # release, when asked
```

Kubernetes, for example (a `batch/v1` Job whose container requests its GPUs under
`resources.limits`):

```bash
kubectl apply -f job.yaml
kubectl get job <name> -o jsonpath='{.status.conditions[*].type}'  # wait for Complete or Failed
kubectl logs job/<name> > job.log
kubectl get job <name> -o json > job.json
kubectl get pods -l job-name=<name> -o json > pods.json
kubectl delete job <name>                                          # release, after the saves above
```

## Run each job

1. Name every job by the route's naming rule. When the route has none, use one pattern for the
   whole onboarding, `<run>-<step>-<what>`, so its GPU time is easy to find. Save the job ID as
   `<cluster>:<job id>` as soon as the job is submitted. Use that form wherever you record the
   job: beside the GPU-time output (the helper's provenance holds bare job IDs, with no cluster),
   in the hand-off, and in every recheck before a retry. Job IDs and cluster names are private run
   evidence: keep them out of public text, as
   [`aisim-dev-publish-aisim-data`](../../aisim-dev-publish-aisim-data/SKILL.md#rules) says.
2. Run the image by the digests that [resolve the target](plan.md#resolve-the-target) pinned, and
   check the digest after import. Check CPU architecture support (for example arm64 hosts)
   separately from amd64 hosts instead of assuming one tag runs on both. Hash every other staged
   runtime input (manifests, wheels, scripts) and verify the hashes inside the job.
3. Smoke first, at the smallest scope that runs the job's path. For a serving run, a small shape
   and one client request: check that rank, step, token-count and timing fields exist and that
   exported client metrics are complete. For op collection, the smoke of
   [`aisim-onboard-op-data-collect`](../../aisim-onboard-op-data-collect/SKILL.md#5-smoke-then-collect).
   For `aisim onboard`, the guide's
   [readiness smoke](../../../../docs/perf-model/fpm-self-service/implementation.md#check-timing-readiness-before-full-collection).
   Then the measured run.
4. Before the measured run, answer each
   [benchmark guidelines](../../../../docs/perf-model/collector/README.md#benchmark-guidelines) row
   in the run's manifest: observed (not requested) settings, workload, warmup count and cache state,
   timed region, timed ranks.
5. Set only flags that exist in the pinned runtime release. Do not invent instrumentation flags, and
   do not reuse one framework's log parser for another without checking its schema.
6. Check the workload client's own limits, such as its minimum measurement window, before launch: a
   run the client rejects still costs the model load and the queue wait.
7. Run enough independent repeats or seeds per cell to show run-to-run noise, and report the spread
   beside each value: one run cannot separate a model error from measurement variation.
8. For a multi-part diagnostic, hold one allocation and run the parts inside it, with an explicit
   release condition, instead of queueing each part. Release an allocation as soon as it is idle;
   a server that is up with nothing to do is idle.

## Monitor to completion

- Track every job to a terminal state. Judge a run by its outputs (row counts, done and failed case
  lists, exported metrics), not by the exit code or the scheduler state: a finished batch script can
  still hold failed cells. Reconcile scheduled, completed and failed cells against the frozen
  matrix.
- An unreachable scheduler or a monitoring timeout is unknown, not failed. Recheck the same job
  before any retry, and never queue a duplicate.
- When a pipeline dispatches child pipelines or scheduler jobs, track each level to its own
  terminal state. A green parent means dispatch only, and a pending manual publish step does not
  mean that collection is still running.
- Launch long collections from an immutable tag or a full commit SHA, not a moving branch: CI that
  cancels on new pushes can cancel queued collection jobs.
- Record each server error, warning or failed job as a finding when you see it, including errors
  the server recovered from. Paraphrase; never paste logs.
- On a repeated identical failure, keep the evidence and fix the cause before retrying. Routine
  in-scope retries stay within the existing go-ahead; more GPU time does not.
- If compute is unavailable, finish the resolved configs and commands and report which cells remain
  pending, with their resume locations. Never claim GPU validation from CPU fixture tests.
- Collection and local scoring do not authorize uploads, data pull requests or dashboards. Check
  reused pipelines for automatic publication switches before launching them.

## Record GPU time (automatic, from the job record)

After the job reaches a terminal state, save the scheduler output and run the helper. It calls
`gpu_time_from_sacct` or `gpu_time_from_kubernetes` and prints the `GpuTime` plus its findings at
the archival and qualification levels:

```bash
S=.agents/skills/aisim-onboard/scripts/record_gpu_time.py
python/aisim/.venv/bin/python $S slurm --sacct sacct.txt --gpu-type <observed type>
python/aisim/.venv/bin/python $S k8s --job job.json --pods pods.json --gpu-type <observed type>
```

- Run the helper once per result: the job that completed, plus the failed, cancelled and requeued
  attempts before it, saved in one record (the Slurm example's `sacct -D` command with
  `-j <id>,<id>,...`). Completed jobs in one call must have the same GPU count. Failed and
  cancelled jobs become `failed` attempts and requeued jobs `retried` attempts, not part of the
  result. Queue wait is excluded by construction.
- The helper classifies jobs by the scheduler state only. A job the scheduler reports `COMPLETED`
  whose outputs failed the checks of [monitor to completion](#monitor-to-completion) still counts
  in the result: the total is right, but not its split. Name that job and the check it failed
  beside the output, and never edit the saved record. Make each job script exit with the measured
  command's exit code, so the scheduler state agrees with the outputs.
- The helper refuses a Slurm record with no `COMPLETED` job, and a Kubernetes Job that did not
  complete. Keep that saved record and its job IDs, and report that GPU time as unknown; never
  type it.
- The Kubernetes reader needs a batch Job and the Pods it owns, and counts GPUs from the GPU
  resource the Pods request. The FPM route's Kubernetes executor starts Pods, LeaderWorkerSets or
  PodCliqueSets instead: their GPU time is `declared` (values the user states) or unknown.
- A parser error (an unfinished job, an unknown state, a GPU-count mismatch) means the time is not
  final: fix the cause or leave `gpu_time` unknown. Never type seconds by hand to fill a gap.
- `--gpu-type` comes from node inventory or `nvidia-smi` in the job log. Without it the type stays
  null.
- If no job record exists (a laptop, or a scheduler that keeps no such record),
  `GpuTime(authority="declared", ...)` is allowed only with values the user stated, and it warns at
  qualification. Otherwise use `GpuTime.unknown()`.
- The phase split (setup, warmup, measure, teardown) is optional; record it only from timestamps in
  the logs.

Store the output beside the run's manifest. Hand-off: the run directory, job IDs as
`<cluster>:<job id>`, `gpu_time`, findings, and failed cells against the frozen matrix. A
successful collection does not show coverage or accuracy.
