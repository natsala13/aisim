<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Experiments: one hypothesis, one pre-registered change

An experiment tests one hypothesis. Its rule is written before any job; it changes one thing,
scores every cell on held-out data, is reviewed by another agent, and ends kept or reverted. A fix
that needs no GPU is an experiment too, with a GPU cap of 0.

| Kind | What it does | Its rule |
| --- | --- | --- |
| Attempt | changes code, data or a constant to close a gap | metric rules on the targets, the non-regression rule over all cells, and the cells that must not move |
| Check | measures something to settle a hypothesis and changes no prediction (a trace, a microbenchmark) | its pass line in words, with the reference, the measurement and the if-pass and if-fail actions |
| Diagnostic | captures calibration or development records, which are in-sample | as for a check; its records never score |
| Collection | re-collects data or truth through a step skill | as for a check, plus the step skill's own quality gates |
| Revert | undoes a kept change | the cells it touched return to their scores before that change |

## 1. State the hypothesis

1. Name the mechanism, starting from the gap report. Link catalog causes by the
   [reading rules](../../aisim-gaps-no-gpu/references/gap-causes.md#how-to-read-an-entry) of the
   `aisim-gaps-no-gpu` catalog.
2. Write it as one line: the cause and the number it predicts, that is, which metric moves by how
   much on which cells.
3. Name the targets (every cell and phase, or end-to-end point, that the change will touch, and
   only those) and the cells you develop the change on, so the scores show whether it helps only
   where it was developed.
4. Fixes that only work together are one experiment that names every target they touch. Report
   its result as a joint effect ([claims](../../aisim-gaps-no-gpu/SKILL.md#claims)).

## 2. Write the rule before any job

Write the rule file and record its digest (the commit that holds it, or its SHA-256) before the
experiment's first job or record. Never edit it after results exist: a different rule is a new
experiment.

```yaml
id: <short experiment id>
kind: attempt   # attempt, check, diagnostic, collection or revert
question: <the cause and the number it predicts: which metric moves by how much on which cells>
targets: [<cell and phase, or end-to-end point, that the change should fix>]
developed_on: [<cells used while making the change>]
reference: <what the result is compared with, like for like>
measurement: <cells, shapes, tool, window; held-out or calibration set>
rules:
  - R1: <metric> on <targets> is at most <the user's pass line>
  - R2: <metric> on every cell and phase gets worse by at most <the user's tolerance>
must_not_move: [<cells, phases or queries that must reproduce exactly>]
if_pass: <the change that follows>
if_fail: <the next action, which may be to drop this cause>
gpu_cap_h: <the user's cap; 0 for CPU only>
stop_rule: <when a cell is abandoned, for example after N profiler hangs>
```

- **The number.** A rule that predicts no number cannot fail. Pass lines and tolerances come from
  the user; without them, state the predicted number and report "measured, no threshold".
- **Like-for-like reference.** Same kernels, same call, same KV path, same timing boundary, same
  bins. A reference run where the mechanism was off (for example nothing reserved) cannot validate
  a model of that mechanism.
- **Non-regression.** Every experiment that changes timing has a one-sided non-regression rule
  over all cells and phases, not only the targets: `R2` above. Only a cell that gets worse counts
  against it.
- **Cells that must not move.** Name the cells, phases or queries the change must not touch, and
  check that they reproduce exactly. Any drift there means the change is wider than its
  hypothesis.
- **Checks, diagnostics and collections** change no prediction, so they have no metric to test.
  Their pass line goes in the rule as text (for example each term within a stated tolerance of the
  reference), with the reference, the measurement and the if-pass and if-fail actions. The reviewer
  judges them against that text.
- **Cap and stop rule.** The GPU-hour cap is the user's. The stop rule says when a cell is
  abandoned, such as after repeated profiler hangs. A bigger plan is a new decision for the user.

## 3. Measure what the change needs

Any GPU measurement the change needs, such as a trace, a microbenchmark or new op rows, runs first
in its own check, diagnostic or collection experiment. The attempt's change is then fixed before
its first scoring job.

### Measured, not fitted

- A constant comes from its own measurement: collector rows, a trace or a microbenchmark, taken
  from existing calibration records or from an experiment decided before this one's change.
  Calibration records may supply measurements; held-out records only score.
- Record one finding per new or changed constant: its source, the cells, the value with its unit,
  and its validity range. For a term fitted on its own measurements, such as host time against
  input tokens, the finding keeps the fit's residuals. The code carries the constant with its
  source.
- Never fit a term on step or end-to-end error, and never choose a change by its held-out error.
- Never calibrate a floor on captures. Price a host floor as a measured per-launch cost times the
  launch count ([host gaps](ladder.md#trace-checks)).
- Inside the measured range a term follows the data. Outside it, the term stays flat or its value
  is labelled unmeasured. The report counts every use outside the range, such as a prompt longer
  than any the fit saw: never clip or drop one silently.
- A constant measured from serving traces, such as a graph kernel's latency, goes into model code
  with its source, never into an op table: op rows come only from the collector (the quality gates
  of [`aisim-onboard-op-data-collect`](../../aisim-onboard-op-data-collect/SKILL.md)).

<!-- example -->
An overlap term fitted on step error (0.19) was rejected. Measuring it from prefill timelines gave
0.16 to 0.18, and showed that it depends on which side, host or GPU, is longer.
<!-- /example -->

## 4. Make one change

1. Make one discriminating change on its own branch, in the component the analysis named.
2. Re-collect data only through the
   [step skills](../SKILL.md#re-collect-data-through-the-step-skills).
3. Follow [`aisim-onboard-model-code`](../../aisim-onboard-model-code/SKILL.md) for tests,
   documentation and pull request rules. Before changing a performance model or one of its
   callers, read [`perfmodel-api.md`](../../../../python/aisim/.claude/rules/perfmodel-api.md).
4. Record the change's identity: the full 40-character commit SHA, copied from command output, and
   the SHA-256 of every data file the scoring reads. Give each experiment its own pair of commit
   and data, so every scored record matches exactly one experiment.

### Keep each event on its clock

A replay change that adds time between the engine and the client, such as output processing,
keeps two clocks apart, as
[response detokenization](../../../../docs/replay/engine/README.md#detokenization) already does.

| Clock | Events |
| --- | --- |
| GPU | forward passes, KV allocation and release, placement retirement, P/D transfers and server cleanup |
| Client | token receipt (TTFT and TPOT), the request's terminal, and what waits on it: the next request of a closed-loop slot, a session's next turn, a dependent agentic request |

- **Delay client events only.** A finished request frees its KV and retires its placement on the
  GPU clock, even while its response is still on its way to the client. Never subtract a constant
  from TPOT, or move pass times, to imitate a client delay.
- **Cancellation.** A cancellation suppresses the request's later output and never rewinds a pass
  that already ran: committed work keeps its times, and a request with committed work counts once
  as unsettled server work
  ([continuous profiles](../../../../docs/replay/agentic/continuous-profiles.md#lanes-and-virtual-time)).
  It can come while the engine still runs the request or when only client delivery remains;
  handle both. `traffic.load.agentic_profile` rejects `engine.detokenization` because profile
  cancellation does not see responses on their way to the client: a change that lifts this check
  must handle them. An audit of pending outputs bounds the client work left, not the unsettled
  server work or GPU cleanup.
- **No late tokens, no duplicate terminals.** After its terminal a request emits no token, and it
  has exactly one terminal, after its last token. The agentic driver rejects a second causal
  terminal, and a quiescence before it
  ([lifecycle invariants](../../../../docs/replay/extending.md#timestamp-and-lifecycle-invariants)).
- **The stage's own rules.** State whether the new stage serializes the outputs of one pass, shares
  CPU with input processing, and keeps the server time of cancelled work. Charge per-output work
  once per request and pass: the tokens that one speculative pass accepts for a request are one
  output. Charge first-output work, such as a streaming decoder's
  [prompt decode at the first token](../../aisim-gaps-no-gpu/references/agentic-replay.md#visible-response-clocks),
  once per request, never per pass or per accepted token. A residual measured from engine output
  to client receipt can already hold queueing; a queue model on top of it counts that queueing
  twice.
- **What must not move.** With fixed arrivals, a change that moves only client times leaves the
  passes and the KV evidence exactly as they were: list them in the rule's `must_not_move`. In a
  closed loop, client times change later arrivals, so later batches can move.
- **Tests.** Run the cases that [validation](../../../../docs/replay/extending.md#validation)
  lists on a small fixture before the full workload. Add, at each clock boundary: both
  cancellations above, a speculative burst, and a response still on its way to the client at the
  warmup barrier and at the grace deadline. Then run
  [`aisim-dev-replay-parity`](../../aisim-dev-replay-parity/SKILL.md), and
  [`aisim-dev-host-performance`](../../aisim-dev-host-performance/SKILL.md) when the change touches
  replay execution code.

### Order equal-time arrivals

A replay change to how requests that become ready at the same virtual time are ordered or priced,
such as a term that counts pending peers, starts from the
[equal-time ties](../../aisim-gaps-no-gpu/references/agentic-replay.md#equal-time-arrival-ties)
analysis of `aisim-gaps-no-gpu`.

- Test a stable tie rule. Keep the causal arrival times, and refit no unrelated cost.
- Count only earlier eligible peers: never the request itself or work that is already due.
- Keep the existing cancellation and release order
  ([request tokenization](../../../../docs/replay/engine/README.md#tokenization)).

## 5. Score every cell on held-out data

1. Build AISim at the change's commit, and read the experiment's data
   ([locally](../SKILL.md#re-collect-data-through-the-step-skills)), not the published default.
2. Check the mechanism first. At that build, what the change corrects must now meet the clearing
   condition of its component: the `Clears when` section of the
   [component file](../../aisim-gaps-no-gpu/SKILL.md#which-component-first) that the gap report
   names. For a memory fix, reconcile the corrected capacity with the runtime's logged memory lines
   ([engine memory lines](ladder.md#engine-memory-lines)), per rank, and add the result to the
   [memory ledger](../../aisim-gaps-no-gpu/references/components/memory.md#memory-ledger) as a row
   of this experiment. When the condition does not hold, the mechanism does not explain the change:
   a linked cause cannot become `mitigated`, whatever the scores.
3. Score every expected cell and phase (step) or point (end-to-end), not only the targets, on
   held-out records. Follow the
   [scoring rules](../../aisim-onboard-validate/references/scoring.md) of
   `aisim-onboard-validate`: engine replay only for end-to-end, the same statistic against the same
   statistic, exclusions counted.
4. Score every truth basis that the user or the approved plan declares for a metric. A basis is an
   accounting of the truth as
   [freeze the comparison](../../aisim-onboard-validate/references/scoring.md#freeze-the-comparison)
   defines it, such as one that leaves out warm-up requests. Without a declared variant, the
   benchmark's own accounting is the only basis. The basis they name decides the rules; report
   every other basis beside it, with the same cells and statistics. A basis that cannot be
   computed is reported unavailable, with its reason, and is never replaced with another basis.
5. Check that the cells that must not move reproduce exactly.
6. Run the repository's regression and parity tests for the changed path
   ([`aisim-dev-replay-parity`](../../aisim-dev-replay-parity/SKILL.md) for replay semantics, and
   the [clock tests](#keep-each-event-on-its-clock) for a replay timing change). When the change
   could move neighboring shapes or concurrencies outside the cells, score them too, within the
   GPU cap.
7. Evaluate the rules one by one from the paired rows.

## 6. Review by another agent

Before the decision, an agent that did not write the change (another session or a subagent, on the
strongest model available) reviews it under the repository's
[review contract](../../../../REVIEW.md):

- **Premise:** does the evidence show the mechanism per op and per cell, not only in totals?
- **Mechanism:** does the change act on that mechanism and nothing else?
- **Code:** is it correct and tested, and does every new constant match its finding?

Give the reviewer the code and the evidence, not your conclusion. The review ends in one of three
outcomes:

| Outcome | Next |
| --- | --- |
| Approved | the premise, the mechanism and the code hold; decide by the rules ([keep or revert](#7-keep-or-revert)) |
| Changes requested | make the changes as a new experiment with its own rule, change identity and scoring; do not keep this one as reviewed |
| Premise refuted | final, whatever the scores: revert and withdraw the claim |

<!-- example -->
A verify-phase attempt removed a term because the per-site totals matched. The review found that
the per-op rows were already below serving, so the match was a coincidence; the attempt was
reverted.
<!-- /example -->

## 7. Keep or revert

Read the rows top to bottom; the first that matches applies.

| Decision | When |
| --- | --- |
| Revert | the review refuted the premise; withdraw the claim |
| Hold for the user | the non-regression rule failed (another point moved away from silicon; for a fix of a proven defect, name the offsetting error), another [stop rule](#stop-rules) says hold, or the user set no pass line |
| Revert | the target rule failed, a cell that must not move changed, or the review requested changes; withdraw the claim |
| Keep | every rule passes, the cells that must not move reproduce, and the review approved the premise, the mechanism and the code |

Hold wins over Revert, except after a refuted premise: never revert a fix of a proven defect only
because it exposed an offsetting error.

Then update each linked cause with the
[status words](../../aisim-gaps-no-gpu/references/gap-causes.md#status-words) of the catalog:

| The experiment | Cause outcome |
| --- | --- |
| Kept, and the mechanism explains the change: its [mechanism check](#5-score-every-cell-on-held-out-data) holds | `mitigated` |
| Not kept or held, or its mechanism check fails, and the mechanism is still plausible | `open` |
| The review refuted the premise, or the check came out against the cause | `disproven` |
| Another cause explains the same gap better | `superseded` |

- Raise a cause's confidence only with a recorded finding that carries the evidence. `verified`
  waits for the user to accept the result.
- After a kept step fix, re-score the end-to-end points on the new build before working on
  end-to-end gaps: end-to-end inherits step error.
- Kept code reaches a pull request, and kept data a publication candidate
  ([`aisim-dev-publish-aisim-data`](../../aisim-dev-publish-aisim-data/SKILL.md)), only with the
  user's authorization.

## Stop rules

| Condition | Action |
| --- | --- |
| The experiment's GPU cap is used | stop and write the stop report |
| The error is within the noise band the user set for the pass line (a stated multiple of the measurement's standard error, or its run-to-run spread), or moves only with replay reshuffling | name it a limit in the report; do not tune it. Without a band, report the distance to the pass line in standard errors and leave the call to the user. |
| A fix moves another point away from silicon | hold the experiment for the user's decision |
| A fix that corrects a proven defect makes other cells worse | it exposed an offsetting error: name that error and hold the experiment for the user; never keep the defect as compensation |
| Two experiments on one cause without gain | the change missed the owning component: go back down the ladder and pick another cause |

The stop report holds the error after each experiment, the GPU time spent, the leading remaining
cause and the next idea.

## Report each experiment

Keep every experiment in the report, kept or not:

- the kind, the hypothesis, the rule and its digest;
- the change: the full commit SHA and the data file hashes;
- the mechanism check: what was compared, the numbers, and whether it holds;
- before and after for every cell and phase or point, each with its statistic, truth basis,
  `n_scored / n_total`, set (held-out or calibration) and build; the check of the cells that must
  not move;
- the review outcome and the decision;
- each job's ID and GPU time with its authority, recorded as
  [gpu-jobs.md](../../aisim-onboard/references/gpu-jobs.md) describes;
- one finding per new or changed constant;
- what was not verified.

Label every number by the rules of the
[gap report](../../aisim-gaps-no-gpu/references/gap-report.md).

### Bound the claim

- For an agentic workload, report every experiment's result, kept or not, by the report rules of
  [agentic replay](../../aisim-gaps-no-gpu/references/agentic-replay.md) in `aisim-gaps-no-gpu`:
  the statistics beyond those the rules test, the claims kept apart, and what a pass on the means
  does not show.
- Keep each job's terminal and cleanup records, and a recipe, with its environment's versions, that
  reproduces the result into a fresh output directory. A temporary path, or a command that
  overwrites earlier results, is not a record.
