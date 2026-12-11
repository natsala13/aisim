<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# FPM prediction

Reference of [`aisim-gaps-no-gpu`](../../SKILL.md). What AISim predicts here: whole-forward step
time from an FPM profile, by direct lookup and interpolation between measured steps. The profile is
a published one (`aisim perf-model fetch`) or one collected with `aisim onboard` (the FPM route of
[`aisim-onboard`](../../../aisim-onboard/SKILL.md)). The op-level checks (per-family attribution,
selected op rows) do not apply.

## Patterns

Read the step records per cell and phase, with the
[residual fit](../triage-statistics.md#per-phase-residual-fit), then name one next check.

| What you see | Likely cause | Next check |
|---|---|---|
| Misses cluster where the profile has no bracket (batch, tokens, context) | missing measurements | the profile's coverage at those coordinates |
| Misses at the edge of the collected domain | the domain boundary (GAP-010) | the profile's identity and its collected support at that edge |
| Valid steps miss although nearby brackets exist | inexact query inputs or synthetic baselines (GAP-009) | the exact scheduler token and KV totals against the lookup query |
| Only mixed or recompute steps miss | the phase composition (GAP-011) | how the mixed price is composed and how the logged steps were reconstructed |
| Every step misses by a similar share | the wrong profile, or the wrong estimator served | profile identity and `prediction_provenance` |

## Analysis checks

- **What served.** `prediction_provenance` names the estimator and the profile revision
  (`data_version`, `data_identity`). With `estimation_mode: auto`, op-level timing comes first; an
  FPM profile prices the steps only when op-level was not selected
  ([selection and fallback](../../../../../docs/perf-model/configuration.md#selection-and-fallback)).
- **Identity.** The profile must match the model, hardware, literal backend version, topology and
  quantization of the deployment.
- **Coverage.** Enable query coverage (`collect_coverage: true` in the FPM interpolation controls);
  CLI prediction then saves `fpm-coverage.json`: measured, interpolated and unsupported lookups per
  phase, and the gaps with their coordinates
  ([direct-FPM query coverage](../../../../../docs/perf-model/methods/whole-forward.md#direct-fpm-query-coverage)).
  A count is of native lookups, not of steps or requests. Coverage does not establish accuracy.
- **Lookup evidence.** `estimate_forward_pass_detailed(metrics_by_rank)`, or `--detail time` on a
  replay, records each lookup's resolution (exact, within-curve, cross-KV, cross-batch,
  KV-first), its requested coordinates and its supporting measurements with their weights
  ([direct FPM query evidence](../../../../../docs/perf-model/api/python.md#direct-fpm-query-evidence)).
  Check how far the support lies from the query.
- **Query inputs (GAP-009).** Compare the exact scheduler token and KV totals and the baseline
  composition with the lookup query. Whole-model FPM reads decode past KV without each request's
  current token, clamped to the scheduler's KV bound
  ([engine replay timing](../../../../../docs/perf-model/configuration.md#engine-replay-timing)).
- **Separate the reasons.** Missing measurements, identity mismatch, an unsupported domain, rounded
  scheduler inputs and errors in reconstructing the steps are different causes.
- **Grid against workload.** Compare the distribution of context length, batch and tokens that the
  measured steps actually ran (read it from the step records, not from the requested input and
  output lengths) with the collected grid, and report the share of steps priced beyond it as
  unmeasured.
- **Speculative decoding from a non-speculative profile.** The `draft_length` estimate is an
  approximation with calibration limits, not a measured speculative round
  ([estimate speculative decode](../../../../../docs/perf-model/methods/whole-forward.md#estimate-speculative-decode-from-an-stp-fpm)).
- **Onboarding checks.** For a profile collected with `aisim onboard`, `aisim onboard validate-fpm`
  checks query coverage on a local trace, and `aisim onboard validate-collection` without
  `--execute` assesses collection and interpolation offline
  ([validate collection and serving accuracy](../../../../../docs/perf-model/fpm-self-service/implementation.md#validate-collection-and-serving-accuracy)).
- **Reconstructed steps.** When the steps were reconstructed from aggregate logs, read the exact
  and inferred steps apart, as the reconstruction rules of
  [step MAPE](../../../aisim-onboard-validate/references/scoring.md#step-mape) require: an error
  that sits only on inferred steps may be the reconstruction, not the profile.

## Clears when

Every failing step resolves from measured support near its coordinates, with exact query inputs,
and the profile's identity matches the deployment.

## Settling measurements (aisim-gaps-with-gpu)

- FPM collection that fills the missing coordinates (`aisim onboard`, the FPM route of
  [`aisim-onboard`](../../../aisim-onboard/SKILL.md)).
- A step capture at the failing point, when no step records exist.
