#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Adapt an existing seed using a complete, validated file of later observations.

No telemetry is collected. The caller validates/selects ROLE.online.jsonl and
keeps it separate from offline training and held-out evaluation. This example
starts from the original seed and processes the file once; it is not a live
stream resumer. Applications own admission cursors and must coordinate them
with saved checkpoints to avoid repeated feedback. Failed outputs are partial.

Every observation is predicted before its label can reach the model. By
default every label is then admitted. With --admission planner-tick the
worker's latest published pass at each tick is admitted if it is under a
second old. This busy-only approximation does not replay idle heartbeats.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

# Approximate heartbeat expiry from busy publication time. The actual timer
# starts at snapshot receipt, before the publisher drains its queue.
HEARTBEAT_SECONDS = 1.0
PLANNER_TICK_SECONDS = 5.0


def fingerprint(path):
    digest, rows = hashlib.sha256(), 0
    with path.open("rb") as source:
        for line in source:
            digest.update(line)
            rows += bool(line.strip())
    return digest.hexdigest(), rows


def compatible_busy(row, role):
    scheduled = row["scheduled_requests"]
    prefill = int(scheduled["sum_prefill_tokens"]) > 0
    decode = int(scheduled["num_decode_requests"]) > 0
    duration = float(row["wall_time"])
    return (
        math.isfinite(duration)
        and duration > 0
        and (prefill or decode)
        and (role != "prefill" or not decode)
        and (role != "decode" or not prefill)
    )


def write_json(path, value):
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


class PlannerTick:
    """Approximate planner admission from one worker's busy records.

    The worker publishes a record for every completed pass, and a heartbeat
    on a separate idle timer. The planner keeps only the worker's latest
    record and reads it on a fixed tick. Here a tick admits
    the last pass published before it, and nothing when that record is at
    least the heartbeat interval old. Ticks start one interval after the first
    pass. Times are observed_at_unix_ms, when a record was published, which is
    what a planner sees; it can be later than when the pass completed.

    Idle heartbeats were removed during input selection. Expiry inferred
    from busy publication age can differ from the direct publisher's timer,
    which starts at snapshot receipt before queueing for publication. A vLLM
    worker also holds an empty heartbeat back while requests are running.
    """

    def __init__(self, tick_seconds):
        if not math.isfinite(tick_seconds) or tick_seconds < HEARTBEAT_SECONDS:
            # A shorter tick could read one pass twice, which this replay does not model.
            raise ValueError(f"--tick-seconds must be at least {HEARTBEAT_SECONDS:g}")
        # Record times are whole milliseconds, so the grid is kept in whole milliseconds and every
        # comparison is exact. As a float, 1000 * 1.001 is 1000.9999999999999, a tick just before 1001.
        self.tick_ms = round(1000.0 * tick_seconds)
        if abs(1000.0 * tick_seconds - self.tick_ms) > 1e-6:
            raise ValueError("--tick-seconds must be a whole number of milliseconds")
        self.last_ms = self.next_tick_ms = None
        self.idle_ticks = 0

    def advance(self, observed_ms):
        """Move to the pass published at observed_ms. True if a tick read the pass before it."""
        if not math.isfinite(observed_ms):
            raise ValueError("observed_at_unix_ms is not a finite number")
        previous, self.last_ms = self.last_ms, observed_ms
        if previous is None:
            self.next_tick_ms = observed_ms + self.tick_ms
            return False
        if observed_ms < previous:
            raise ValueError("Feedback goes backward in observed time")
        taken = False
        while self.next_tick_ms < observed_ms:
            if self.next_tick_ms - previous < 1000.0 * HEARTBEAT_SECONDS:
                taken = True
            else:
                self.idle_ticks += 1
            self.next_tick_ms += self.tick_ms
        return taken

    def finish(self):
        """Settle a tick at EOF, after all records in its millisecond; invent no later ticks."""
        if self.last_ms is not None and self.next_tick_ms == self.last_ms:
            self.next_tick_ms += self.tick_ms
            return True
        return False


class Errors:
    """Absolute percentage error per store, with the statistics `fpm_learned evaluate` reports."""

    def __init__(self):
        self.values = defaultdict(list)

    def add(self, kind, prediction_ms, wall_time_s):
        truth_ms = 1000.0 * float(wall_time_s)
        error = abs(prediction_ms - truth_ms) / truth_ms
        self.values[kind].append(error)
        self.values["_all"].append(error)

    def summary(self):
        result = {}
        for kind, values in sorted(self.values.items()):
            ordered = sorted(values)
            n = len(ordered)
            result[kind] = {
                "n": float(n),
                "mape_pct": 100.0 * sum(ordered) / n,
                "median_ape_pct": 100.0 * ordered[n // 2],
                "p95_ape_pct": 100.0 * ordered[min(n - 1, int(0.95 * (n - 1)))],
            }
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--role", choices=("aggregated", "prefill", "decode"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for this adaptation attempt")
    parser.add_argument("--flush-updates", action="store_true", help="fit a pending partial update batch before saving")
    parser.add_argument(
        "--record-predictions",
        action="store_true",
        help="write predictions.jsonl with frozen and adaptive estimates before each feedback update",
    )
    parser.add_argument(
        "--admission",
        choices=("every-pass", "planner-tick"),
        default="every-pass",
        help="which labels reach the model: all, or latest per tick with approximate busy-age heartbeat expiry",
    )
    parser.add_argument(
        "--tick-seconds",
        type=float,
        help=(
            f"with planner-tick: seconds of observed time between ticks (default {PLANNER_TICK_SECONDS:g}); "
            f"at least {HEARTBEAT_SECONDS:g}, in whole milliseconds"
        ),
    )
    args = parser.parse_args()
    if args.tick_seconds is not None and args.admission != "planner-tick":
        parser.error("--tick-seconds needs --admission planner-tick")

    from aisim_core.sdk import RustForwardPassPerfModel
    from aisim_core.sdk.fpm_learned import classify_workload, iter_fpm_records

    run, role, output = args.run_dir.resolve(), args.role, args.output_dir.resolve()
    source = run / "selected" / f"{role}.online.jsonl"
    seed = run / "models" / f"{role}.online-seed"
    config = json.loads((run / f"{role}.identity.json").read_text())
    if config.get("worker_type") != role or not seed.is_dir():
        raise ValueError("Require a matching role identity and existing online-seed directory")
    if output.is_relative_to(seed):
        raise ValueError("Keep adaptation outputs outside the original seed directory")
    tick_seconds = PLANNER_TICK_SECONDS if args.tick_seconds is None else args.tick_seconds
    planner = PlannerTick(tick_seconds) if args.admission == "planner-tick" else None
    source_hash, source_rows = fingerprint(source)
    if not source_rows:
        raise ValueError("No feedback observations")
    output.mkdir(parents=True, exist_ok=False)
    config.update(estimation_mode="fpm_learned", fallback_policy="deny")
    config["estimator_config"] = {
        "fpm_learned": {"checkpoint_path": str(seed), "adaptation": "online"},
        "correction": {"enabled": False},
    }
    online = RustForwardPassPerfModel.best_available(config)
    pending_predictions = output / "predictions.jsonl.partial"
    if args.record_predictions:
        frozen_config = deepcopy(online.diagnostics()["provenance"]["config"])
        frozen_config["estimator_config"]["fpm_learned"]["adaptation"] = "frozen"
        frozen = RustForwardPassPerfModel.best_available(frozen_config)

    errors = {"frozen": Errors(), "adaptive": Errors()}
    admitted_by_store = defaultdict(int)
    scored, admitted, last_admitted, query = 0, 0, None, None
    stream = None
    held = None  # planner-tick: the latest pass, until the next one shows whether a tick read it

    with pending_predictions.open("x", encoding="utf-8") if args.record_predictions else nullcontext() as scores:

        def settle(pending, taken):
            nonlocal admitted, last_admitted
            row, record, kind, index = pending
            if record is not None:
                record["admitted"] = taken
                scores.write(json.dumps(record, allow_nan=False) + "\n")
            if taken:
                online.tune_with_fpms([[row]])
                admitted_by_store[kind] += 1
                admitted, last_admitted = admitted + 1, index

        for row in iter_fpm_records([source]):
            if not compatible_busy(row, role):
                raise ValueError(f"Feedback observation {scored} is not role-compatible busy work")
            if planner is not None:
                if row.get("observed_at_unix_ms") is None:
                    raise ValueError(f"Feedback observation {scored} has no observed_at_unix_ms for planner-tick")
                if stream is None:
                    stream = (row["worker_id"], row["dp_rank"])
                elif stream != (row["worker_id"], row["dp_rank"]):
                    raise ValueError("planner-tick admission replays one worker and rank; split the feedback first")
                # A tick may have read the pass before this one. Its label enters before this prediction.
                taken = planner.advance(float(row["observed_at_unix_ms"]))
                if held is not None:
                    settle(held, taken)
            query = [{key: value for key, value in row.items() if key != "wall_time"}]
            prediction = online.estimate_forward_pass_time_ms(query)
            if prediction is None or not math.isfinite(prediction) or prediction <= 0:
                raise ValueError(f"No valid prediction for feedback observation {scored}; inspect seed stores")
            kind = classify_workload(query, role) if planner is not None or scores is not None else None
            record = None
            if scores is not None:
                baseline = frozen.estimate_forward_pass_time_ms(query)
                if baseline is None or not math.isfinite(baseline) or baseline <= 0:
                    raise ValueError(f"No valid frozen prediction for feedback observation {scored}")
                errors["frozen"].add(kind, baseline, row["wall_time"])
                errors["adaptive"].add(kind, prediction, row["wall_time"])
                record = {
                    "observation_index": scored,
                    "worker_id": row["worker_id"],
                    "dp_rank": row["dp_rank"],
                    "counter_id": row.get("counter_id"),
                    "workload_kind": kind,
                    "wall_time": row["wall_time"],
                    "frozen_prediction_ms": baseline,
                    "adaptive_prediction_ms": prediction,
                }
            if planner is None:
                if record is not None:
                    scores.write(json.dumps(record, allow_nan=False) + "\n")
                # Predict before the measured seconds-valued label enters fitting state.
                online.tune_with_fpms([[row]])
                admitted, last_admitted = admitted + 1, scored
            else:
                if record is not None:
                    record["observed_at_unix_ms"] = row["observed_at_unix_ms"]
                held = (row, record, kind, scored)
            scored += 1
        if held is not None:
            settle(held, planner.finish())
    if scored != source_rows or fingerprint(source) != (source_hash, source_rows):
        raise ValueError("Feedback changed or the parser skipped records; inspect the validated source")
    if args.flush_updates:
        online.flush_updates()

    checkpoint = output / "checkpoint"
    online.save_online_checkpoint(checkpoint)
    write_json(output / "model.json", online.export_learned_artifact())
    restore_config = deepcopy(online.diagnostics()["provenance"]["config"])
    learned = restore_config["estimator_config"]["fpm_learned"]
    learned.pop("artifact_path", None)
    learned.pop("source_sha256", None)
    learned["checkpoint_path"] = str(checkpoint)
    restored = RustForwardPassPerfModel.best_available(restore_config)
    expected = online.estimate_forward_pass_time_ms(query)
    actual = restored.estimate_forward_pass_time_ms(query)
    if expected is None or actual is None or not math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-12):
        raise RuntimeError("Restored prediction does not match the saved model")
    write_json(output / "restore-config.json", restored.diagnostics()["provenance"]["config"])
    receipt = {
        "role": role,
        "seed": str(seed),
        "feedback": str(source),
        "feedback_sha256": source_hash,
        "admitted_observations": admitted,
        "last_admitted_observation_index": last_admitted,
        "flushed_updates": args.flush_updates,
        "restored_prediction_ms": actual,
        "restore_check": "last observation prediction only; not an accuracy qualification",
    }
    if planner is not None:
        receipt["scored_observations"] = scored
        receipt["admission"] = {
            "rule": "planner-tick",
            "tick_seconds": tick_seconds,
            "heartbeat_seconds": HEARTBEAT_SECONDS,
            "heartbeat_replay": "approximated_from_busy_publication_age",
            "admitted_by_store": dict(sorted(admitted_by_store.items())),
            "idle_ticks": planner.idle_ticks,
        }
    if args.record_predictions:
        predictions = output / "predictions.jsonl"
        pending_predictions.rename(predictions)
        receipt["predictions"] = {"file": predictions.name, "sha256": fingerprint(predictions)[0]}
        receipt["scores"] = {name: errors[name].summary() for name in ("frozen", "adaptive")}
    write_json(output / "adaptation.json", receipt)
    print(json.dumps({"output_dir": str(output), **receipt}, indent=2))


if __name__ == "__main__":
    main()
