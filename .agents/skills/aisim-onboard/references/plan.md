<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Step 0: plan

Step 0 of [`aisim-onboard`](../SKILL.md). It turns a request into a plan: the frozen target, what
already exists, the route, the steps to run and their GPU-hours. Planning uses no GPU and needs no
go-ahead. Do not re-collect what exists.

## Resolve the target

Read the sources before asking the user anything. Ask only for what none of them give, and take
unstated values from supplied configs instead of defaulting them.

1. **Model.** From `config.json` and the model card: architecture, layer mix, attention type, MoE
   layout, speculative decoding (a draft model or MTP layers), context length, and the checkpoint
   per precision with its quantization exclusions. Record the repository ID and the resolved full
   commit of each checkpoint and tokenizer; a moving label such as `main` is not a pin.
2. **Serving recipe.** From the framework's published serving recipes (for vLLM, the
   `vllm-project/recipes` repository) and the model card's serving section, each at a pinned
   revision: the recipe per GPU (parallelism, deployment, worker roles, flags). A recipe that
   names no GPU is a candidate for each GPU it fits; record its source. When no source gives a
   configuration for a GPU, ask the user for the configuration they serve, or scope that GPU out.
   A published truth's resolved settings describe that run: use them to match validation, and as
   the user's configuration only when the user agrees.
3. **Runtime.** One runtime per (GPU, framework). Read the image from the registry: its
   reference, its multi-architecture index digest and the child digest for each CPU architecture
   (amd64, arm64). A tag or a metadata field is not a pin. Grace-based systems, such as `gb200`
   and `gb300`, have arm64 hosts and run the arm64 child. Read the framework version and full
   source SHA inside the image, with any local patch or custom-build suffix, before the first
   measured run: from the image itself, or in the job's first step.
   - Version: `importlib.metadata.version(<package>)`.
   - SHA: `vcs_info.commit_id` in the package's `direct_url.json`
     (`importlib.metadata.distribution(<package>).read_text("direct_url.json")`) when it records
     VCS info. Otherwise read the source tree the image ships: `git -C <dir> rev-parse HEAD`, or
     `<dir>/.git/HEAD` and the ref it names when the image has no git. SGLang images keep it in
     `/sgl-workspace/sglang`. `git -C <dir> status --porcelain` shows local changes. A vLLM
     release wheel records no VCS info, but `__commit_id__` in `vllm/_version.py` can name an
     abbreviated commit: `g`, then the commit's first hex digits (`gdb9527a46` in 0.31.0, commit
     `db9527a46`). Record it as abbreviated, never extended
     ([full SHAs](../SKILL.md#rules-for-every-step)). With no full source, the full SHA stays
     unknown.

   Never label a custom or nightly build with its nearest release. Keep the runtime version apart
   from the version of the op data.
4. **AISim.** This checkout's full SHA (`git rev-parse HEAD`) and whether the tree has local
   changes (`git status --porcelain`); a result from a changed tree names its diff as well as the
   commit. Run the `aisim` CLI (`<python> -m aisim`) and the scripts with an interpreter that
   imports this checkout (`<python> -c 'import aisim_core; print(aisim_core.__file__)'`), never a
   separately installed release. Also check whether the GPU has a system spec
   (`python/aisim/src/aisim_core/systems/<system>.yaml`). A missing spec is a gap to report; step 3
   adds it.
5. **Cells.** Freeze one cell per (GPU system, framework, version, precision, parallelism,
   deployment), and name the layers each cell needs: `op`, `fpm`, `e2e`.

## Ask for the collection route

Ask the [collection-route questions](gpu-jobs.md#collection-route) once, in one message. With no
route, the plan has no GPU steps: it reuses published data and existing results only, and says so.

## Find what exists

1. **Coverage catalog.** Get a populated local catalog: `catalog/systems.parquet` and the coverage
   shards `catalog/{op-latency,fpm,e2e}/<hardware>.parquet`. For a remote dataset, download
   `catalog/**` from one immutable commit (a full SHA: the pinned revision `aisim data status`
   shows, or a newer one the user chooses) with
   `huggingface_hub.snapshot_download(repo_type="dataset", repo_id=..., revision=<full-commit>,
   allow_patterns=["catalog/**"], local_dir=<root>)`. `fetch.plan` and `fetch.fetch` retrieve
   indexes and payloads, not these coverage shards. If no catalog is reachable, say so and treat
   every cell as unknown, not missing.
2. **Query it:**

   ```bash
   python/aisim/.venv/bin/python .agents/skills/aisim-onboard/scripts/plan_catalog.py \
     --dataset-root <root> --hardware <system> --model <hf-id> --framework <fw>
   ```

   If the script says to fetch the catalog with `aisim_core.data.fetch`, use `snapshot_download` as
   in item 1 instead: `fetch` does not download the coverage shards.

   Pass `--prediction-fingerprint <fingerprint>` when the catalog lists an accuracy record for the
   cell (`acc_prediction_fingerprint` is not null). Build the `PredictionIdentity` of the
   predictor you would run now, as
   [eval records, step 2](../../aisim-onboard-validate/references/evaluate.md#steps) says. From
   the record you want to match, take only its `code_path`, its `data_pins` keys and the kind of
   its `code_version` (a full commit SHA, or a release or behavior version). Take every value
   from your own build, data and system spec: a `code_version` of that kind, the `data_pins`
   digests and the `spec_sha256`. Pass that identity's fingerprint. Never pass the catalog's
   `acc_prediction_fingerprint`, and never build with a digest or version copied from the record:
   a match through a copied value proves nothing. Without a record, or when you cannot build the
   identity, omit the flag and say so in the plan: every `have` row then groups as
   `evaluate_only`, and the plan reuses no accuracy. Without a matching fingerprint the helper
   requires re-evaluation, even if the system spec is unchanged.

   The output groups cells into `reuse` (data and complete accuracy evidence with a matching
   fingerprint), `evaluate_only` (data, but no complete evidence or no matching fingerprint),
   `recollect_or_reevaluate` (`stale`: the system spec changed since the last record) and
   `collect` (`missing`). A row can combine several framework versions and configurations
   (`multi_version`), and its tier belongs to one latest record. A model listed under
   `not_in_catalog` has never appeared in the catalog: treat its cells as unknown.
3. **Published data.** `aisim data status` shows the dataset revision AISim reads.
   `aisim data fetch --dry-run` plans a selection and downloads only catalog and manifest files:
   - op tables: `--hardware <system> --framework <fw> --framework-version <version>`;
   - FPM profiles and native step captures: `--category fpm --hardware <system> --model <hf-id>`;
   - E2E truth and eval records: `--category e2e` (or `eval`) `--purpose full-evidence` with
     `--hardware <system> --model <hf-id>`. The default purpose, `prediction`, has no data for
     these categories, and `data fetch` does not support `validation` or `results` yet.

   Selectors match exactly, so spell them as the catalog does. Exit 2 with `selection matched no
   catalog entries` means the revision publishes nothing under those values, and
   `dataset has no '<category>' category` means it has no such category. Record both as none
   published at that revision, not as an error.

   `aisim perf-model fetch --list` lists the FPM profiles this package pins.
4. **Host CPU overhead.** Check whether the pinned host-cost data holds a measurement for the
   deployment (`aisim_core.host_cost.replay.measured_overhead` returns `None` when it does not;
   [measured CPU overhead](../../../../docs/replay/engine/README.md#measured-cpu-overhead)).
   Which measurement replay uses, a closest-version reuse included, follows
   [no default from a neighbour](../../aisim-onboard-cpu-overhead-collect/SKILL.md#rules-for-every-part);
   record such a reuse. The lookup needs the serving host's CPU model and the request endpoint:
   take both from the user's deployment, or ask. Without them, report what the host-cost data
   holds for the system and model: the framework versions, endpoints, `cpu_model` and
   `tokenizer_key` values in `catalog/host-cost/index.json` at the revision in
   `python/aisim/src/aisim_core/data/host_cost_pin.json` (download it as item 1 does). Never pick
   a host CPU for the user.
5. **Measured results.** Look for public E2E results before planning a run, as
   [`aisim-onboard-validate`](../../aisim-onboard-validate/SKILL.md) describes, and ask the user for
   their own measurements and step captures.
6. **Code support.** Whether this checkout builds and prices the model: run the CPU checks of
   [step 1](../../aisim-onboard-model-code/SKILL.md#1-check-what-already-works) for each cell. The
   packaged support matrices under `python/aisim/src/aisim_core/systems/` record earlier probes:
   `fpe_support_matrix/<system>.csv` with the source SHA each row ran at (`SourceSHA`), and
   `support_matrix/<system>.csv` with no SHA, from the older `aiconfigurator cli default` command
   rather than engine replay. A passing row is not accuracy; a missing row is unknown, not
   unsupported.

## Decide reuse

- **Accuracy.** Reuse a cell's accuracy only with a complete, verified record for the exact
  requested identity, whose prediction fingerprint matches the current predictor (`code_version`,
  spec and profile hashes) and whose truth snapshot, truth artifact hashes and comparison workload
  match the request. Confirm these against the record's truth inputs even when the catalog groups
  the cell as `reuse`; unchanged truth and workload stay reusable, changed or unverified ones need
  re-evaluation. The requested version needs its own manifest and an evaluation record naming that
  exact identity. A `have` status, an unchanged spec or a `submitted` record is not evidence.
- **Op data.** Decide per table with the
  [reuse audit](../../aisim-onboard-op-data-collect/references/reuse-audit.md).
- **FPM profile or step captures.** A profile, or a GBDT trained from captures, serves only the
  identity it measured.
- **Measured results.** Reuse them only under the match rules of
  [`aisim-onboard-validate`](../../aisim-onboard-validate/SKILL.md).

Collect only what these decisions leave uncovered: cells the catalog marks `missing` or `stale`; a
requested version, identity or GPU system that no manifest names, even when its row reads `have`
(one row can list other versions); tables the reuse audit sends to collection; and
`not_in_catalog` cells the user approves.

## Choose the route and the steps

Choose the op or FPM route per cell with the [route table](../SKILL.md#choose-the-route) and record
why. Then list each step from the [steps table](../SKILL.md#steps) as run, skipped (with the
default AISim then uses) or blocked (with the reason).

## Estimate GPU-hours

1. For each step that runs GPU jobs (on the FPM route: the runtime probe when the guide needs one,
   smoke and formal collection, the full-grid repeats the validation policy asks for, and the
   stage 6 serving run), and each GPU type, estimate GPUs x wall hours with `plan_catalog.py`
   (`--gpus`, `--wall-hours` and `--retry-margin` for that step's allocation), or with the same
   arithmetic by hand when no catalog is reachable. The result is `estimated`; queue wait is
   excluded. Always pass `--retry-margin` with the retry fraction the user expects (`0` when
   none); omitted, the script adds its own default margin. Give each job a wall-clock cap within
   the route's per-job limit, and list it with the estimate.
2. Include smoke runs, the measured runs, repeats that show run-to-run noise, and expected retries.
   Count the GPUs the scheduler bills, which can be more than a job uses.
3. Plan step capture and E2E truth as one instrumented serving run when its overhead and trace
   contract are understood; otherwise plan matched separate runs.
4. Show `prior_recorded_gpu_seconds` of comparable cells as a reference only. A null prior means
   "never recorded", not zero.
5. List the
   [benchmark guidelines](../../../../docs/perf-model/collector/README.md#benchmark-guidelines)
   rows each planned run will answer: settings, workload, warmup, boundaries, ranks.
6. Compare with the compute the user has. A step that compute cannot run stays in the plan as
   pending, with its estimate. Never shrink a step by changing the model, precision or hardware.

## Output

Write the plan to the run's output directory, never `docs/`. Per cell:

- the target with full pins;
- what exists, and the reuse decision per layer with its catalog group;
- the route and why;
- each step's action: run, skipped with the default AISim then uses, or blocked with the reason;
- the commands for the user's collection route;
- GPU-hours per step, with their inputs;
- the user's thresholds, or "measured, no threshold";
- what is scoped out, and why.

Stop for the user's go-ahead before the first GPU job. It covers the GPU jobs the plan lists, within
each step's estimate; more GPU time needs a new go-ahead.
