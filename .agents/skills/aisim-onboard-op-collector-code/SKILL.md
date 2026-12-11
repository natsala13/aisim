---
name: aisim-onboard-op-collector-code
description: Designs, adds, reviews or modifies AISim collector operations and their case population - backend registry entries, collector/cases YAML, case generators and getters, pruning and deduplication, persisted perf keys, framework-version routing, audits of generated cases against the Python and Rust consumers, and the op-path harness (collector/opharness serving probes and path gates). Step 2 of aisim-onboard, only when an op is new to the collector or the model's shapes need new collector cases. Use when a model needs an op that no collector measures or shapes that no case file plans, or when writing or reviewing collector op code. Running collection on GPUs, reusing published op data and fixing failures found during a run is aisim-onboard-op-data-collect; model support code is aisim-onboard-model-code.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags: [aisim, collector, op-plan, opharness]
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# AISim onboard: op collector code

Step 2 of [`aisim-onboard`](../aisim-onboard/SKILL.md), only when an op is new to the collector or
the model's shapes need new collector cases.

Follow the [rules for every step](../aisim-onboard/SKILL.md#rules-for-every-step) of
`aisim-onboard`; this skill adds the rules of step 2.

Build the smallest collector change whose benchmark invocations are valid and
whose persisted rows satisfy the existing AISim consumer contract.

Paths below are relative to `python/aisim/`, and commands run from there, unless they
start with `docs/` or `crates/` (repository root).

## If you skip this step

An op that no collector measures has no measured table, and a shape that no case file plans has
rows only where shared base grids or another model's cases already cover it. Queries outside the
measured coverage fail with a coverage error, or use a fallback where the configuration allows
one and an estimate is implemented; the prediction's provenance labels the fallback. The FPM
route of [`aisim-onboard`](../aisim-onboard/SKILL.md) times whole forward passes and needs no op
collector.

## Required reading

Before editing, read:

1. `.claude/rules/collector/overview.md` (the five things, the failure
   principle, the rules), then `layer_permissions.md`,
   `failure_handling.md` and `case_authoring.md` in the same directory — the
   repository-owned policy. It is authoritative over anything restated in
   this skill.
2. `collector/README.md`
3. `collector/cases/README.md`
4. `docs/perf-model/collector/data-format.md`, especially **Identity layers**
   and **Deviations**
5. The relevant `collector/<backend>/registry.py`, collector module, and model/base
   case YAML
6. Every Python and Rust loader/query that consumes the op's perf file

To prove that a collector runs the kernels serving runs (serving probes, path gates,
run diffs), read the [op-path harness reference](references/opharness.md).
If the task proceeds to GPU collection, also use step 3,
[`$aisim-onboard-op-data-collect`](../aisim-onboard-op-data-collect/SKILL.md).

## Non-negotiable rules

- Treat Collector output as an existing-consumer contract. Do not modify SDK,
  Rust, EngineSpec, or Dynamo Planner merely to make a generated case useful.
  Consumer changes require separate explicit scope.
- Do not call a case invalid merely because the synthetic collector cannot run
  it. If the framework and consumer support the shape, fix or record the
  Collector gap instead of pruning coverage.
- Do not restore coverage with a different kernel under the same logical label.
  Persisted quant/backend labels must describe the invocation that actually ran.
- Do not modify historical snapshots to make an alignment test pass. Use
  read-only comparisons as review evidence.
- Do not add permanent `legacy_*` runtime concepts for a one-time migration.
  Put production defaults in normal base-op YAML and keep migration comparisons
  outside the runtime schema.
- Do not ship a deduplication path unless current repository-owned YAML produces
  at least one duplicate invocation. Record that stage's before/after counts
  and prove that the unique invocation and persisted-key sets are unchanged.
  Remove no-op deduplication instead of manufacturing duplicate-only fixtures
  for it.
- Treat the public getter and any subprocess or inner re-expansion as one
  population contract. Full/raw and targeted entry paths must consume the same
  resolved YAML quantization and SM gates; do not reconstruct the policy with a
  second hard-coded hardware heuristic.
- A case-population change may touch `collector/collect.py` only for model/op
  plan selection required by the resolved case plan. Generic resume, retry,
  checkpoint, logging, and output-finalization behavior require separate
  explicit scope.
- Anchor collector behavior to the requested framework version: pin exactly
  one release (`__compat__ = "<fw>==<version>"`, see the "Version contract"
  section of `.claude/rules/collector/layer_permissions.md`).

## Step 1: Establish the consumer contract

Search from the perf filename and op name through both producers and consumers:

```bash
rg -n "<op_name>|<perf_filename>|query_<op>" collector src tests ../../crates/core/src
rg -n "PerfFile|PerfDataFilename|log_perf" collector src ../../crates/core/src
```

Record a temporary contract table; do not commit it unless it is useful product
documentation:

| Axis | Recipe source | Changes invocation? | Persisted key? | Consumer query values | Evidence |
|---|---|---:|---:|---|---|

Answer before coding:

- Which columns form the exact lookup key?
- Which axes interpolate, and which require an exact bucket?
- Which TP, EP, head, window, quant, dtype, phase, and backend values can the
  consumer request?
- Does a missing key fail, use an empirical fallback, or silently select another
  path?
- Does the op have a production consumer? If not, keep it registry-only or
  explicitly experimental instead of adding it to default model plans.

Never assume an adjacent key is a fallback. Verify it in the loader/query code.

## Step 2: Define three identities

Keep these separate:

1. **Recipe identity**: why YAML requested the work.
2. **Benchmark invocation identity**: every value that can change the executed
   model, kernel, runtime setup, or quantization.
3. **Persisted physical key**: the columns used by current consumers.

Deduplicate only when both invocation identity and persisted key are equivalent.
A persisted-key collision is a bug unless the invocations are proven identical.
If repository-owned cases map distinct invocation identities to one consumer
key, fail population with the conflicting owners and key. Do not silently use
first-wins or widen the SDK/Rust schema inside a Collector-only change.

Examples:

- Model aliases may collapse for a shape-only synthetic benchmark.
- Checkpoint paths must remain separate while native quantization or module
  behavior is path-dependent.
- W4A16 and W4A8 are distinct when activation precision changes.
- NVFP4, MXFP4, FP8, and INT4 labels are not interchangeable because geometry
  happens to match.

## Step 3: Design cases without accidental Cartesian products

- Keep independent workload axes such as batch or token count as lists.
- Keep correlated structural axes in one profile. Typical correlated fields are
  `(heads, KV heads, head dimension, window, TP)` and
  `(experts, top-k, hidden, intermediate, TP, EP, quant)`.
- Put shared production defaults in `collector/cases/base_ops/<op>.yaml`.
- Put model-native topology and artifact policy in
  `collector/cases/models/*_cases.yaml`.
- Make targeted structural population exact when a model profile exists; it
  may still reuse shared workload sweeps. Full/raw collection may union
  defaults and model profiles, then stably deduplicate.
- Use stable first-wins deduplication on the real invocation/key identity.
  When equivalent recipe representations collapse, document the canonical
  representative (for example the smallest TP for a local-head key).
- Add a generic synthetic default only when a consumer or interpolation need is
  demonstrated.

For an existing op, compare current and candidate physical key sets during the
change. This is change-specific evidence, not a permanent compatibility mode.
Report `kept`, `added`, `removed`, and `deduplicated` separately; totals alone
cannot reveal coverage loss. Migration baselines, exact V1 totals, and
historical snapshots are review evidence, not permanent unit-test contracts
unless an unchanged consumer explicitly depends on that exact inventory.

## Step 4: Implement one vertical slice

Touch only the layers the op needs:

1. Base/model YAML and model-plan selection
2. Case generator/getter when YAML cannot express the required correlation
3. Backend collector implementation
4. Backend registry and exact framework version route
5. Persisted schema/logging
6. Focused tests for generated cases and consumer-visible keys

Before adding a helper, schema field, or filter—and again before finalizing—find
its producer in current repository-owned YAML and its reader on a production
population path. If a later design decision removes either side, delete the
orphan. Do not retain speculative aliases, phase selectors, compatibility
modes, or one-time audit scaffolding.

## Step 5: Plan the op; skip only through collector/skips.py

Every op is on an op plan (`case_authoring.md`, "Op plans"): its getters are
the one-line `plan_cases` call, a backend whose run function needs more than
the case declares `rows` or `batch_rows`, and the kernel or runner serving
selects goes in `dispatch`. A queued case has two legal collector outcomes:
execute it, or raise (`layer_permissions.md`).

- **Cases that cannot or should not run** get a `collector/skips.py` entry
  with the reason and source as the comment above it
  (`layer_permissions.md`, "Leaving cases out"). Never filter in a getter or
  with a hard-coded SM check.
- **Everything finer runs.** A shape boundary, a head count or one framework's
  own limit fails and is recorded. Do not prune it and do not narrow a shared
  grid for one framework. Count failures per consumer key and name the
  unavailable keys.
- **Capacity** is refused in the worker before allocation
  (`layer_permissions.md`, "Capacity").
- The other auditable homes stay: registry `unverified` / `unverified_sms`
  markers, declared model correlations, and deduplication backed by a proven
  invocation or key duplicate (Step 2).

An op with no production consumer stays registry-only or explicitly
experimental instead of joining default model plans. Keep shared generators
deterministic; avoid framework imports or runtime availability probes in
shared YAML population.

Pay special attention to boundaries:

- `EP>1` and `TP>1`, including combinations queried independently
- Per-rank dimensions after TP/EP sharding
- Global versus sliding-window attention
- Hopper versus Blackwell quantization support
- Native versus converted checkpoint artifacts
- Context versus generation phases

If the framework supports a boundary but the collector harness does not, file a
TODO/issue and keep the missing coverage visible. Do not describe it as pruned
unsupported input.

## Step 6: Validate in layers

### Static population

- Generate full/raw and representative targeted plans through each changed
  op's registry/public getter; testing only a shared case generator is not
  sufficient.
- Count generator recipes, raw getter tasks, scheduled tasks (after
  `collector/skips.py` and registry maturity markers),
  token-expanded benchmark invocations, and unique persisted keys separately.
- For every deduplication, record stage-local before/after, unique invocation,
  and unique persisted-key counts using repository-owned inputs. Name the
  stage being counted (generator recipes, raw getter tasks, scheduled tasks,
  or token-expanded invocations). If the count at the dedupe stage does not
  decrease, remove the deduplication path.
- When a runtime or subprocess expands an inner sweep, compare its quantization
  and SM policy with the outer getter. Test both sides of every changed hardware
  gate and assert that unsupported precision labels are absent.
- Apply model plan selection, `collector/skips.py` and registry maturity
  markers before reporting a count as the final scheduled queue; raw
  getter counts are not final plan counts.
- Assert invocation IDs and persisted keys have no unexplained duplicates.
- Assert required consumer query keys are covered.
- Assert unrelated model dimensions never cross.
- Assert targeted plans do not inherit unrelated defaults or ops.

### Unit checks

Prefer behavior tests over copied migration inventories or AST tests of which
helper a function calls. Keep focused tests for:

- Structural correlation and boundary TP/EP values
- Quant/artifact policy
- Alias versus path-sensitive behavior
- Stable deduplication on the real invocation/key identity
- Registry/version routing and plan selection
- Persisted key names and local/global dimension semantics

Run at minimum:

```bash
.venv/bin/pytest -q tests/unit/collector
.venv/bin/ruff check collector tests/unit/collector
.venv/bin/ruff format --check collector tests/unit/collector
git diff --check
```

### Runtime smoke

The smoke is a GPU job: run it through the
[collection route](../aisim-onboard/references/gpu-jobs.md#collection-route) and
[job contract](../aisim-onboard/references/gpu-jobs.md#job-contract), and record its
[GPU time](../aisim-onboard/references/gpu-jobs.md#record-gpu-time-automatic-from-the-job-record).
After the GPU-free plan ([static population](#static-population) and
`collector/collect.py --plan-only` with the plan selector of the new cases), run the targeted
smoke on one system per GPU generation. Without a selector `--plan-only` exits 2
([step 4](../aisim-onboard-op-data-collect/SKILL.md#4-audit-reuse-then-plan) of
`aisim-onboard-op-data-collect`). For a model case file, pass `--model-cases <file>`, or
`--model-path <hf-id>` when the file lists that id. A model path that matches no case file plans
base op cases only, so check that the printed `model_cases_paths` names the new file.

Run inside the exact target framework image and record the installed package
version. Include representative cases for every material branch, not merely the
smallest cases:

- Each quantization/kernel path
- EP1 and EP>1 when supported
- Low and high TP
- Global and each supported window family
- Context and generation
- At least one model/artifact per path-sensitive branch

Judge the smoke by the checkpoint's done and failed lists and the
`--case-filter kept N/M` count against the plan, never by the exit code
([step 5](../aisim-onboard-op-data-collect/SKILL.md#5-smoke-then-collect) of
`aisim-onboard-op-data-collect`).
Then verify the produced rows can be loaded and queried by the unchanged AISim
consumer. A successful kernel timing alone is insufficient.

## Definition of done

Do not call the op complete until the handoff states:

- Exact framework version, GPU/SM, backend, and `__compat__` route
- Consumer lookup contract and fallback behavior
- Case counts by backend/op: kept, added, removed, deduplicated, skipped
- The `collector/skips.py` entry behind every filter and the reason behind
  every guard; failure counts per consumer key, with unavailable keys named
- Unit/lint/runtime-smoke results
- A real consumer query or support-matrix sanity check
- Remaining gaps, especially required EP/TP/quant/window buckets
- Whether the change touched Collector only; if not, why broader scope was
  explicitly authorized
- The pages the change affects, updated in the same PR
  ([documentation](../aisim-onboard-model-code/SKILL.md#7-documentation) of
  `aisim-onboard-model-code`)
- A final changed-file and changed-symbol audit that accounts for every
  production Python change and finds no orphan schema/helper, no no-op
  deduplication, and no unrelated orchestration behavior
