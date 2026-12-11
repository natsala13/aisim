<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Library functions the onboarding steps call

Part of [`aisim-onboard`](../SKILL.md). All names below were checked with `grep` on this branch
under `python/aisim/src/aisim_core/data/`. Run them with that package on the path (for example
`python/aisim/.venv/bin/python`). Re-grep before relying on a name that is not listed; if a function
you expect is absent, report the gap instead of re-implementing it.

| Need | API | Used in |
| --- | --- | --- |
| Coverage query | `catalog.Catalog(root).rows / empty_cells / stale_cells / unevaluated_cells / worst_cells / systems / hardware` | [Step 0](plan.md), through `scripts/plan_catalog.py` |
| Catalog build and size | `catalog.build_catalog`, `catalog.check_catalog_size` | [Publishing](../../aisim-dev-publish-aisim-data/SKILL.md) |
| Select and fetch data | `fetch.Selection`, `fetch.plan`, `fetch.fetch` (selectors required; `max_bytes`, `offline`) | Step 0 and every step that reads published data |
| Slurm GPU time | `gpu_time.parse_sacct`, `gpu_time.gpu_time_from_sacct`, `gpu_time.gpu_time_from_slurm` | [GPU jobs](gpu-jobs.md#record-gpu-time-automatic-from-the-job-record), through `scripts/record_gpu_time.py` |
| Kubernetes GPU time | `gpu_time.gpu_time_from_kubernetes`, `gpu_time.capture_gpu_time_kubernetes` (with a `KubeReader`) | [GPU jobs](gpu-jobs.md#record-gpu-time-automatic-from-the-job-record), through `scripts/record_gpu_time.py` |
| GPU time model and checks | `gpu_time.GpuTime` (`authority`: measured, declared, unknown), `check_gpu_time(gpu_time, "archival"\|"qualification")`, `gpu_time_ok` | GPU jobs, validation, publishing |
| Eval record | `eval.EvalRecord`, `PredictionIdentity.build`, `prediction_fingerprint`, `write_truth_table`, `compute_results` | [Validation](../../aisim-onboard-validate/SKILL.md) |
| Store and read | `eval.write_record` (content-addressed, never overwrites), `load_record`, `current_records` | Validation |
| Verify and promote tier | `eval.verify_record`, `eval.attest`, `eval.check_record_gpu_time` | Validation |
| Parallelism validity | `registry.evaluate(Context(...))` returns a `Report` (`blocks_import`, `blocks_qualification`) | Publishing |
| Manifest checks | `aisim_core.data.check_manifest` (op-latency and FPM manifests) | Publishing |
| Dataset integrity | `aisim_core.data.check_dataset` (all indexed categories; E2E through `load_e2e`) | Publishing |
| System spec sync | `systems.check_published_systems`, `systems.publish_system_spec` | Publishing, [op data](../../aisim-onboard-op-data-collect/SKILL.md) |

Not in this library: a Hugging Face upload function. Do not call or imitate one; publishing
follows [`aisim-dev-publish-aisim-data`](../../aisim-dev-publish-aisim-data/SKILL.md).
`aisim data fetch` exists and is supported: it downloads and verifies selected dataset files into
the local cache (`aisim data fetch --help`, [CLI reference](../../../../docs/reference/cli.md)) and
never uploads.

Catalog accuracy fields summarize only complete records. `acc_prediction_fingerprint` is nullable
for older catalogs and includes the selected record's predictor `code_version`, spec and profile
hashes. A null or mismatched fingerprint requires re-evaluation before reuse.
