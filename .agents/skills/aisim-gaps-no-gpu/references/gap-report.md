<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Gap report template

Reference of [`aisim-gaps-no-gpu`](../SKILL.md). The report is the skill's output and the input of
[`aisim-gaps-with-gpu`](../../aisim-gaps-with-gpu/SKILL.md). Write it where the user asks; keep run
logs and results out of `docs/`.

Rules for every report:

- Label every number with its statistic, its population (held-out or in-sample, which window),
  the AISim build, the data revisions and the cell. A worst case is not a mean.
- Copy full commit SHAs and digests from command output, never from memory or a short prefix.
- Keep the three claim types apart ([claims](../SKILL.md#claims)) and give every cause a
  confidence word from the [catalog](gap-causes.md#status-words).
- State the ranking basis of the causes: measured impact on the requested cells, or diagnostic
  priority when the impact is unknown.
- List what was ruled out and in what scope, and what is still unknown. A short report never hides
  a cell that got worse or a request that was excluded.

## Template

```markdown
# Gap report: <model> on <system>, <framework> <version>

## Summary
- Failing point: <cell, point or phase, metric, statistic, signed error>
- Evidence usable: <yes, or what is flagged and why>
- Leading cause: <GAP-NNN or a new mechanism>, <claim>, <confidence>
- Next check: <the one settling measurement, and where it runs>

## Question
- Miss: <metric (step phase, TTFT, TPOT)>, <cells and points>, <statistic>, <signed error>
- Thresholds: <from the user or the approved plan, or "measured, no threshold">
- Asked by and scope: <who asked, which cells are in scope>

## Comparison
| | Truth | Prediction |
|---|---|---|
| Build | <image digest, framework version and source commit> | <AISim commit, native build> |
| Data | n/a | <op-latency revision, FPM profile revision, host-cost revision> |
| Estimator | n/a | <estimator, timing source, database mode per role> |
| Effective settings | <from the server log> | <from the configuration> |
| Workload | <lengths, arrivals or concurrency, requests, seed, cache state> | <same fields> |
| Timing boundary | <clock, TTFT and TPOT definitions> | <same fields> |
| Records | <record IDs, paths, hashes> | <prediction output, record IDs> |

## Truth audit (rung 0)
- Records validated: <`aisim data validate` result per truth record; each finding and the point
  it removes from shared statistics>
- Mismatches: <field, truth value, prediction value, effect if known>
- Series differences: <keys that differ at one point of the deployment only, and their reason>
- Unknowns: <fact, the record or log that would close it>
- Host cost in-sample: <points whose own runs produced the host-cost fit, from the entry's
  `provenance.host_cost.method`; or none>
- Prediction corrected to the run's settings: <yes or no; before and after>

## Reproduction
- <reproduced case by case, or the difference found>

## Triage statistics
| Cell | Phase or metric | Statistic | Value ± SE | n | Population |
|---|---|---|---|---|---|
| <cell> | <decode> | residual fit a (ms), b, R² | <...> | <...> | <held-out> |
| <cell> | <TTFT> | host fit c0 (ms), c1, c2 (µs/token), t | <...> | <...> | <...> |
| <cell> | <TTFT> | prefix delta (tokens), queue delta (ms) | <...> | <...> | <...> |
| <cell> | <TPOT> | side error S (without and with mixed steps), acceptance R, expected TPOT error | <...> | <...> | <...> |

## Likely causes
Ranking basis: <measured impact | diagnostic priority>

| # | Cause | Component | Evidence | Claim | Confidence | Settling measurement | Runs on |
|---|---|---|---|---|---|---|---|
| 1 | <GAP-NNN or a new mechanism> | <component> | <what was seen, with numbers> | <reported, reproduced, hypothesis> | <suspected, supported, confirmed> | <the one check that would settle it> | <CPU here, or GPU in aisim-gaps-with-gpu> |

Joint effects: <which results come from several changes together; no single share isolated>

## Ruled out
| Cause | Check | Result | Scope (runtime, cells) |
|---|---|---|---|

## Unknowns and evidence gaps
- <what is missing, and the record, log or measurement that would close it>

## Hand-off
- To aisim-gaps-with-gpu: <settling measurements in order, each with its expected result and what
  it would change>
- Catalog proposals: <mechanism, layer, signal, discriminating check; no case evidence>
```
