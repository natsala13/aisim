<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Write and check eval records

Part of [`aisim-onboard-validate`](../SKILL.md). The [scoring reference](scoring.md) decides what
to compare and how to score; this page turns a score into an `aisim-eval/v1` record that anyone
can check. Library names are in the
[library reference](../../aisim-onboard/references/library.md).

## Record shapes

| Truth | Writer | One case per |
| --- | --- | --- |
| Steps scored by `score_sglang_steps.py` | `scripts/fpm_accuracy/write_step_eval_records.py` | Forward pass of one worker |
| Other step truth | The library (steps below) | Measured step |
| End-to-end truth with per-request rows | The library | Request, case ID `<point>:<request id>` |
| End-to-end truth with point statistics only | The library | Point and statistic |

- End-to-end: one record per truth metric (TTFT, TPOT) per cell. A cell's TTFT and TPOT records
  carry the same points and request IDs. This checkout has no end-to-end record writer script:
  build each record with the library as the [steps](#steps) say, and use the library calls of
  `scripts/fpm_accuracy/write_step_eval_records.py` as an example.
- The record schema has no metric field. Name each end-to-end record's truth metric in a truth
  `Assumption` named `metric`, with value `ttft_ms` or `tpot_ms` and status `verified`. This is
  how a reader tells a cell's TTFT and TPOT records apart.
- A record that keeps its predictions links a per-case file in `findings`, as the step writer
  does: Parquet, role `per-case`, schema `aisim-eval-cases/v1`. It holds one row for each case ID
  of the truth table and no other rows. Its columns are `case_id` and `predicted`, in the units of
  `truth_value`; the step writer's other columns are optional. `predicted` is null when a case was
  not predicted, and that case is then an exclusion.
- A record with per-request cases reports the request-level MAPE in `mape_pct`. Label it so, and
  report the other statistics from [scoring](scoring.md#score) next to it.
- The step writer names the capture by its `aisim-manifest.json` and the aisim-data revision that
  holds it, and writes held-out results only unless `--allow-diagnostic` is given. Until the
  capture is staged, keep the scorer's result and pairs file as the step evidence. Read its
  `--help` and the
  [writer notes](../../../../scripts/fpm_accuracy/README.md#sglang-serving-step-scoring).

## Steps

1. Freeze the comparison as the [scoring reference](scoring.md#freeze-the-comparison) describes.
   Keep calibration inputs apart from truth inputs and list them as `Assumption` entries (`kind`
   `calibration` or `truth`, `status` `verified` or `estimated`). A record that is not a held-out
   result (a calibration-seed or warm-up score) carries the truth assumption `diagnostic` with
   value `true`; the catalog never shows it as a cell's accuracy.
2. Pin the prediction identity with
   `PredictionIdentity.build(code_path, data_pins, spec_sha256, code_version=...)`. `code_path`
   names the prediction path, never a commit SHA (the step writer uses `op_model_step`).
   `data_pins` are SHA-256 of the exact profiles and tables used. Published data read at the
   revision of its pin file (`python/aisim/src/aisim_core/data/op_latency_pin.json`,
   `host_cost_pin.json`) is pinned by the SHA-256 of that pin file, as the step writer does: the
   revision fixes every table. This holds only when no local root or other revision replaced it
   ([default operation data](../../../../docs/reference/cli.md#default-operation-data),
   [measured CPU overhead](../../../../docs/replay/engine/README.md#measured-cpu-overhead)). Hash
   local or unpublished files one by one. `code_version` changes whenever estimation logic
   changes. The fingerprint hashes `code_path`, `code_version`, `data_pins` and `spec_sha256`.
   With a release or behavior version as `code_version`, unrelated commits leave it unchanged.
   The step writer sets `code_version` to the full commit SHA, so its records match only a
   prediction at that exact commit.
3. Reuse an existing record instead of writing a new one only when the
   [plan's reuse rules](../../aisim-onboard/references/plan.md) allow it. Retry failed or partial
   records after fixing their cause; keep the earlier attempt and set the new record's
   `supersedes` to its record ID.
4. Write truth with `write_truth_table` (columns `case_id`, `inputs_json`, `truth_value`), score
   with `compute_results`. Rows without truth or prediction become exclusions with reasons, never
   zero. Pass each exclusion that the metric's definition names to
   `compute_results(cases, exclusions=[...])` as an `Exclusion` (from `aisim_core.data.eval`) with
   that reason. For AgentX TPOT, that means silicon TPOT under the floor in
   `scripts/e2e_accuracy/agentx_metrics.py`. Then `mape_pct` scores the same requests as the
   statistics in [scoring](scoring.md#score). Put collection quality, resolved memory and replay
   coverage in their own `Results` fields.
   State host cost on every end-to-end record as `Assumption` entries
   ([host CPU overhead](scoring.md#host-cpu-overhead)).
5. Build `EvalRecord` at tier `submitted`, with `gpu_time` from the collection jobs (`None` or
   unknown if never recorded; [GPU jobs](../../aisim-onboard/references/gpu-jobs.md)),
   `simulation_cost`, and `producer` (`kind="agent"`, skill `aisim-onboard-validate`, evaluator
   revision). Partial or failed attempts are kept with `status_reason`.
6. Store: `write_record(dataset_root, record)`. It is content-addressed and refuses overwrites.
   Pass each linked file the record declares, such as a findings file with the per-case
   predictions, as `sidecars={path: bytes}` rather than writing it beside the records: it is then
   published under the record lock, and a hash-named file written by hand reads as a corrupt
   record to a competing writer.
7. Check every stored record:

   ```bash
   S=.agents/skills/aisim-onboard-validate/scripts/check_eval_record.py
   python/aisim/.venv/bin/python $S <record.json>
   python/aisim/.venv/bin/python $S <record.json> --truth-root <dir> --predictor <predictor.py> \
     --attest-root <dataset_root>
   ```

   - Without `--predictor` the script loads the record, checks that its file name is its content
     hash and prints `gpu_time` findings. Step records from the writer, and records whose
     predictions come from a whole replay, have no per-case predictor in this checkout: their
     check ends here, at tier `submitted`.
   - With `--predictor`, it recomputes every case. `predictor.py` exposes `predict(inputs)` and
     `fingerprint()` from the same predictor as step 2, built through the canonical
     `best_available` interface. With `--attest-root` it writes the superseding `verified` record,
     for `status == "complete"` only. Keep partial and failed attempts stored for retry; do not
     call `attest` on them. The script can verify their metrics but skips promotion, even with
     `--attest-root`.
   - Exit code 1 means recomputation disagrees with the claim: fix the record, do not edit the
     check.
   - The script checks neither the `metric` assumption nor the per-case file
     ([record shapes](#record-shapes)). Check both yourself before you report the record.
8. `qualified` needs a recorded `gpu_time` (the model rejects it otherwise), a threshold the user
   or an approved plan set, and a maintainer decision. Use `attest(record, report, "qualified")`
   only when the user asks for it; a library cannot qualify itself.

## Report

Per cell: MAPE with `n_scored / n_total`, coverage, exclusions, tier, record ID, `gpu_time` and its
authority. Without a threshold write "measured, no threshold".
