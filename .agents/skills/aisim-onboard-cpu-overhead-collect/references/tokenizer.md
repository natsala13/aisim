<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Queued tokenizer cost

Produce `host-cost` entries: per-request component times for one
(framework, framework version, system, tokenizer) on that system's host CPU, plus the
regression `base_ms + per_input_token_us × tokens`. The harness is `collector/host_cpu/`; the
fit is `aisim_core.host_cost.fit`; storage is the `host-cost` category
(`aisim_core.data.host_cost`).

## What is measured, and what is not

- The harness runs the framework's own request code from its pinned image (never a
  reimplementation), on a real chat payload set shared by every tokenizer so tokenizers see the
  same text.
- Queued replay cost is `template + encode + hash` (`engine.tokenization`). `json` and `validate`
  are recorded but not fitted; they belong to the unqueued overhead, which is collected
  separately.
- Idle single-thread cost only. Contention under load is not measured. Say so in any report.
- A GPU is held only because the host CPU must be the serving node's. The measurement uses no
  GPU kernels.

## Before the run

1. Freeze scope: frameworks and versions (Dynamo 1.6.0: vLLM 0.31.0, SGLang 0.5.21, TRT-LLM
   1.3.0rc29), tokenizer families, systems. Read `collector/host_cpu/config.py`.
2. Audit each framework's request path from the installed source in its image: where the request
   arrival is stamped relative to chat-template rendering and tokenization, tokenizer worker
   defaults, and whether prompt hashing happens before scheduling. Write the map to
   `benchmarks/evidence/<campaign>/request-path-<framework>.md`. Do not write an adapter from
   memory.
3. Prefetch tokenizer files only (`python -m collector.host_cpu.prefetch`). Gated repos need a
   mirror with the same `tokenizer.json`; record the mirror and the file hashes.
4. Run one canary entry on one system. Reproduce a known number or explain the difference before
   spending more allocation.

## Run

One job per system, on one of that system's GPU nodes (its host CPU is what is measured). Run
every job through the
[collection route](../../aisim-onboard/references/gpu-jobs.md#collection-route) chosen in
planning; it meets the [job contract](../../aisim-onboard/references/gpu-jobs.md#job-contract).
Each job runs the frameworks in order, each in its pinned image, looping every tokenizer with
`collector/host_cpu/slurm/run_entries.sh` (which calls `python -m collector.host_cpu.run` per
entry and appends each entry's wall seconds to `entries.txt`). On Slurm,
`collector/host_cpu/slurm/collect.sbatch` is a ready launcher for that loop; on another
scheduler, run the same script once per framework image. Keep each job inside its wall limit and
record each job's ID.

## After the run

1. Stage: `python -m collector.host_cpu.stage --campaign <dir> --output <public root>
   --evidence <reports> [--internal <private root>]` merges the runs, fits, gates and writes each
   entry. Rejected entries (the gate in `stage.py`: a fit that fails, r below 0.98, more than 5%
   of requests dropped as outliers) are recorded in `failed.md`, never averaged in. `stage.py`
   reads each job's Slurm record (`sacct.txt` beside `job.txt` and `entries.txt`) for its
   ledger. With another scheduler, do the same steps with the library: merge runs with
   `collector.host_cpu.merge`, apply the same gate, and write each entry with
   `aisim_core.data.host_cost.write_entry(..., gpu_time=...)`, taking `gpu_time` from
   `record_gpu_time.py` of `aisim-onboard`
   ([GPU time](../../aisim-onboard/references/gpu-jobs.md#record-gpu-time-automatic-from-the-job-record);
   `declared` or unknown when the scheduler keeps no record); say that the ledger was not
   automated.
2. Keep cluster facts private. The public entry names the tokenizer by its Hugging Face
   repository and keeps only CPU facts; host names, job IDs, node load, local paths and the
   scheduler records go to `evidence/<entry>/` under `--internal`, a private root the user names
   (omit it to keep them only in the campaign directory). `write_entry` refuses a local path as
   the model and job IDs in `gpu_time`.
3. Ledger: on Slurm, `collector/host_cpu/ledger.py` combines `sacct` and `entries.txt`; per-entry
   cost plus the unattributed remainder must equal the allocation. Record the grand total
   GPU-hours.
4. Validate the public tree with `aisim_core.data.mirror.validate_tree(..., profile="public")`:
   the redaction scan refuses host names, job IDs, node load and local paths. Validate a private
   tree's `evidence/` with `aisim_core.data.evidence.check_evidence`.
5. Public rows go to the dataset the user names (for `ai-dynamo/aisim-data`, through
   [`aisim-dev-publish-aisim-data`](../../aisim-dev-publish-aisim-data/SKILL.md)); run reports and
   scheduler records go only to the private location the user names, never to `docs/` or the
   public dataset.

## Using a result

Replay reads an entry only as [SKILL.md](../SKILL.md#if-you-skip-this-step) describes. To set
`engine.tokenization` by hand from a staged tree, keep only the entries of the deployment's GPU
system, then look up: `lookup([e for e in load_entries(root) if e.system == "<system>"],
framework=..., version=..., tokenizer=..., cpu_model=..., endpoint=...).engine_tokenization()`
(`aisim_core.host_cost.lookup`). `lookup` itself does not match the system, so without that filter
it can return another system's coefficients, which
[no default from a neighbour](../SKILL.md#rules-for-every-part) forbids. Pass `endpoint`, or any
endpoint matches. `lookup` reuses another framework version the way that rule describes for
replay: report its `reused_version`, or pass `allow_version_reuse=False` to require the exact
version.
