<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Triage statistics by hand

Reference of [`aisim-gaps-no-gpu`](../SKILL.md). These statistics point a gap at a component.
Compute them from paired rows that already exist. Each one gives a direction and a next check,
never a cause. Thresholds for reading them come from the user; this file sets none.

## Inputs: paired rows

| Layer | One row per | Measured side | Predicted side | Fields used |
|---|---|---|---|---|
| Step | measured forward step | step records, or the step scorer's pairs | the per-iteration price of the same scheduled work ([rung 1](ladder.md#rung-1-step-on-its-own-batches)) | phase, batch size, context or prefill tokens, measured and predicted ms |
| Op family | op family in one captured step | per-family records from a trace | the model's price of that family in the same step | step ID, family, measured and predicted ms |
| E2E | request | per-request truth rows ([E2E schema](../../../../docs/reference/e2e-schema.md)); accepted length from step records or the server log | replay `requests.jsonl` (`--capture-per-request`); accepted length from the replay configuration | input tokens, cached tokens, TTFT, TPOT, queue time, accepted length |

- An `aisim-eval/v1` record names its truth table (`case_id`, `inputs_json`, `truth_value`).
  Records that keep their predictions add a `per-case` artifact (`aisim-eval-cases/v1`: `case_id`,
  `predicted`, and where recorded `predicted_cached_tokens`, `predicted_queue_ms`,
  `predicted_accept_len`). A record without it holds summary numbers only.
- Pair rows by identity (step or request ID), never by position or rank. The error definitions
  (signed error, APE, MAPE) and the pairing rules are in the scoring rules of
  `aisim-onboard-validate`
  ([step MAPE](../../aisim-onboard-validate/references/scoring.md#step-mape),
  [E2E score](../../aisim-onboard-validate/references/scoring.md#score)). Below, signed error is in
  percent, `100 * (p - y) / y`, as defined there: negative means AISim predicts too fast.
- Use held-out rows. A record marked diagnostic (a calibration seed or a warm-up window) is
  in-sample.
- Count unpaired, unavailable and excluded rows next to every statistic.
- Label every number as the [gap report rules](gap-report.md) say.
- Give each mean its standard error. For multi-turn workloads, cluster by conversation:
  `SE = sqrt(g / (g - 1) * sum_c (sum_{i in c} (v_i - mean))^2) / n` over `g` conversations and
  `n` rows. A difference within its noise is not a finding.

Least squares with standard errors, for the fits below:

```python
import numpy as np

def ols(columns, y):
    """Fit y = b0 + b1*x1 + ...; return coefficients, standard errors and R^2."""
    y = np.asarray(y, dtype=float)
    x = np.column_stack([np.ones(len(y)), *[np.asarray(c, dtype=float) for c in columns]])
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank < x.shape[1] or len(y) <= x.shape[1]:
        raise ValueError("dependent columns or too few rows: coefficients are not identifiable")
    resid = y - x @ beta
    sigma2 = resid @ resid / (len(y) - x.shape[1])
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(x.T @ x)))
    r2 = 1.0 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))
    return beta, se, r2
```

- A refused fit, such as one whose input length never varies, has no coefficients: report them
  as unknown.
- The standard errors assume independent rows. In an agentic workload the turns of one
  conversation share residuals: fit one row per conversation (its means), or use
  conversation-clustered standard errors; otherwise read each standard error as a lower bound.

## Per-phase residual fit

For one cell and one phase, fit `residual_ms = a + b * truth_ms`, where
`residual_ms = predicted_ms - truth_ms` per step: `ols([truth], predicted - truth)`.

- `a` (ms) is an offset per step; `b` is a proportional share of step time.
- Compare `|a|` with `|b * median(truth_ms)|`: the larger term dominates at the median step.
- Report `a`, `b`, both standard errors, R², `n`, the median step and the dominant term.
- Noise in the measured step time sits on both sides of the fit and pulls `b` toward negative
  values: confirm a proportional reading with the regime bins below.

| Dominant term | Points at | Next |
|---|---|---|
| `a`, an offset per step | per-step overhead: framework kernels in a serving graph (GAP-030), host launch gaps or eager against graph timing (GAP-007) | [step](components/step.md): graph mode per phase, what the rows already time |
| `b`, a proportional share | a missing or mispriced op, dtype or layer mix (GAP-001, GAP-013, GAP-028) | [step](components/step.md) and [op](components/op.md): the op list and the selected rows |
| neither (low R²) | the error depends on shape, not on step time | the regime bins below |

**Regime bins.** Per phase, the signed mean error with its standard error in bins: decode-side
phases by batch size, prefill-side phases by context length. A jump between adjacent bins with no
workload change points at a kernel-regime switch (GAP-031), graph padding, or a coverage edge
(GAP-033): read the selected rows on both sides ([op](components/op.md)).

## Side error and propagation

Does a step error explain the E2E error? Prefill and mixed steps are the prefill side (TTFT);
decode and the speculative phases (verify, draft, draft extend) are the decode side (TPOT).
Mixed steps also carry decode requests: for TPOT, compute `S` a second time with the mixed steps
included, and report both.

- Side error, time-weighted: `S = 100 * sum(p - y) / sum(y)` over the steps of the side.
- `E` is the signed error of the matching E2E metric: TTFT for the prefill side, TPOT for the
  decode side.
- The side's steps are only part of the E2E metric. Let `f` be their time-weighted share of it
  over the side's requests: prefill step time over TTFT, or decode step time over decode time.
  The expected E2E error is `f * S`; with speculative decoding, the expected TPOT error is
  `100 * ((1 + f * S / 100) * R - 1)`, with `R` from [acceptance](#acceptance). Without
  per-request step times `f` is unknown: report `S` and leave the ownership open.
- When the expected error has the sign of `E` and explains most of it, the step model owns the E2E
  error: go to [rung 1](ladder.md#rung-1-step-on-its-own-batches) on that side. Report the ratio.

## Acceptance

`R = mean measured accepted length / mean predicted accepted length`, per round, over the same
requests. Accepted length is the number of tokens a request commits per round, base token
included (between one and the draft depth plus one). Replay's `engine.nextn_accepted` and
`engine.speculation.expected_accepted_tokens` count accepted draft tokens only
([speculation fields](../../../../docs/replay/engine/speculation.md#speculation-fields)): add one
before forming `R`. Replay's `requests.jsonl` has no accepted length; the predicted side is that
configured value plus one, or `predicted_accept_len` of a per-case artifact once you confirm that
it includes the base token.

The part of the TPOT error that acceptance carries is `100 * (R - 1)`. When it has the sign of the
TPOT error and explains most of it, acceptance owns the miss (GAP-022;
[serving](components/serving.md)). Without a measured accepted length, the TPOT attribution is
incomplete: say so.

## Host fit

Missing TTFT per request: `m = measured_ttft_ms - predicted_ttft_ms`. Uncached tokens:
`u = input_tokens - cached_tokens` (measured). Fit both slopes together:
`ols([input_tokens, u], m)`, giving `m = c0 + c1 * input_tokens + c2 * u`.

- `c1` is a cost per input token: host-like, since every token is tokenized and hashed.
- `c2` is a cost per uncached token, the tokens prefill computes: prefill-like.
- `c0` is a cost per request: the request path.
- Report `c0` (ms), `c1` and `c2` (µs per token: the fitted ms per token times 1000), each with
  its standard error and `t = coef / SE`, R², `n` and the median of `m`. A coefficient within a
  few standard errors of zero is not established.
- Without measured cached tokens, fit `ols([input_tokens], m)`: `c1` then mixes host and prefill
  cost. When nearly no request has cached tokens, the two columns are almost the same and the fit
  cannot separate them: say so instead of reading `c1` or `c2`.

| Fit shows | Points at | Next |
|---|---|---|
| `c1` established, at a per-token cost like measured tokenizer costs for this framework, tokenizer and CPU | tokenization and prefix-cache hashing | [host](components/host.md) |
| `c0` established | the request path: HTTP, client, frontend (GAP-014) | [host](components/host.md) |
| `c2` established and larger than host-like per-token costs | prefill is under-priced | [rung 1](ladder.md#rung-1-step-on-its-own-batches), prefill side |
| nothing established, each coefficient bounded well below the host-like and prefill-like costs | not host and not prefill-shaped | [prefix and queue deltas](#prefix-and-queue-deltas), then [serving](components/serving.md) |
| nothing established, with wide standard errors | inconclusive: neither host nor prefill is ruled out | report the fit as inconclusive and name the data that would separate them: more requests, or more spread in input and cached tokens |

**Several coefficients established.** Read them in this order, and refit after each step:

1. Host cost: priced, with its source read ([host](components/host.md)).
2. `c2`, fitted only on the requests whose measured cached tokens and replay's
   `first_admission_reused_input_tokens` differ by less than one block. A hit on one side and a
   miss on the other puts a whole prefill into `m` and inflates `c2`.
3. What remains.

On long cached histories, prefill work that grows with the cached context also loads on `c1`, so
`c1` is host-like only when it matches the measured per-token host cost of this deployment.

**Constant per request.** The [ladder](ladder.md#rung-0-truth-audit) sends a TTFT miss that is
constant per request to rung 3. At the median request, compare `|c0|` with
`|c1 * median(input_tokens) + c2 * median(u)|`, counting only established coefficients. The miss
is constant per request when `c0` is established and is the larger term; report both terms.
Otherwise it grows with prompt tokens.

**Host-cost bound.** When the replay priced no host cost, bound what host cost could carry: the
measured per-token and fixed host costs of this deployment (or of the nearest comparable one,
labelled estimated) at the median input length. If the bound is a small share of the median
missing TTFT, host cost still has to be priced, but the main owner is elsewhere.

## Prefix and queue deltas

- Prefix: the mean over requests of replay's `first_admission_reused_input_tokens` minus the
  measured cached tokens. A difference that is large against the block size points at prefix and
  KV reuse (GAP-005, GAP-023, GAP-025).
- Queue: the mean over requests of replay's queue time (`first_admit_ms` minus `tokenized_ms`, or
  minus `arrival_time_ms` when the record has no `tokenized_ms`) minus the measured queue time, on
  the same boundary. A difference that is large against the TTFT miss points at admission and
  cadence (GAP-006, GAP-026).
- Missing inputs (no measured cached tokens or queue times) leave the attribution incomplete: name
  them.

## Per-family attribution

Only when per-family records already exist; they come from a trace of a few of the worst steps.
Each instant of a step belongs to exactly one family, plus `other` (kernels in no family) and
`host_gap` (wall time with no kernel running), so the measured families add up to the step's wall
time. The predicted `other` and `host_gap` are the model's value or zero, never missing. Before
trusting a trace, apply the measurement parity checklist of aisim-gaps-with-gpu.

For one cell and phase, over the captured steps only:

- `D_f`: the mean over captured steps of `predicted - measured` for family `f`.
- `D`: the mean over the same steps of `predicted - measured` for the whole step.
- `U = D - sum_f D_f`: the part of the step difference in no family.

| Largest share of `D` | Points at | Next |
|---|---|---|
| one op family | that family's op timing | [op](components/op.md), starting with its worst case |
| `host_gap` | host gaps between kernels | [host](components/host.md) |
| `other` | overlap and composition, kernels no module prices (GAP-030) | [step](components/step.md) |
| `U` is most of `D` | a capture or identity problem | [evidence](components/evidence.md): check the family mapping (GAP-035) |

Matching totals prove nothing: a double count and a missing kernel can cancel. Per family, report
the MAPE, the signed median and 90th percentile, and the worst case with its inputs.

## E2E shape

- **Mean against percentiles.** A small error on the mean with a large error on the percentiles:
  the spread across requests is wrong; split by turn and by prefix hit. The reverse: a few
  requests dominate the mean; read the worst requests and audit them (rung 0).
- **Load.** An error that rises with concurrency points at queueing and admission.
- **Coverage.** The share of measured requests that replay completed. A low share is an evidence
  problem before it is an accuracy problem.
- **Only summaries.** Without per-request rows, none of the request statistics above can be
  computed: ask for them.
