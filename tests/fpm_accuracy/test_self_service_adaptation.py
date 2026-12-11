# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the runnable adaptation caller, keeping fitting behind an SDK double."""

import hashlib
import json
import os
import sys
from copy import deepcopy
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.fpm_self_service import adapt_gbdt

# Pages has no SDK; the wheel contracts shard must exercise these caller tests.
if "AISIM_TEST_WHEEL" in os.environ:
    sdk = import_module("aisim_core.sdk")
else:
    pytest.importorskip("aisim._runtime")
    sdk = pytest.importorskip("aisim_core.sdk")


@pytest.fixture
def adaptation(tmp_path, monkeypatch, request):
    role = getattr(request, "param", "decode")
    run = tmp_path / "run"
    seed = run / "models" / f"{role}.online-seed"
    seed.mkdir(parents=True)
    (seed / "original.txt").write_text("keep the original seed")
    source = run / "selected" / f"{role}.online.jsonl"
    source.parent.mkdir()
    rows = [
        {
            "version": 1,
            "worker_id": "test-worker",
            "dp_rank": 0,
            "counter_id": index,
            "wall_time": 0.01 + index / 1000,
            "scheduled_requests": {
                "sum_prefill_tokens": 128 if role == "prefill" else 0,
                "num_decode_requests": 0 if role == "prefill" else index + 1,
                "sum_decode_kv_tokens": 0 if role == "prefill" else 128 * (index + 1),
            },
        }
        for index in range(2)
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    identity = run / f"{role}.identity.json"
    identity.write_text(json.dumps({"model": "fixture/model", "system": "fixture_system", "worker_type": role}))
    case = SimpleNamespace(
        run=run,
        role=role,
        seed=seed,
        source=source,
        rows=rows,
        identity=identity,
        output=tmp_path / "adapted",
        models=[],
        prediction=10.0,
        restore_delta=0,
        on_tune=lambda: None,
    )

    class Model:
        def __init__(self, config, state, *, restored):
            self.config = deepcopy(config)
            self.rows = state["rows"]
            self.flushed = state["flushed"]
            self.restored = restored
            self.events = []

        def estimate_forward_pass_time_ms(self, query):
            self.events.append(("predict", deepcopy(query), len(self.rows)))
            if case.prediction is None:
                return None
            return case.prediction + len(self.rows) + self.flushed + (case.restore_delta if self.restored else 0)

        def tune_with_fpms(self, iterations):
            self.events.append(("tune", deepcopy(iterations), len(self.rows)))
            self.rows.extend(deepcopy(iterations))
            case.on_tune()

        def flush_updates(self):
            self.flushed = True

        def save_online_checkpoint(self, path):
            path.mkdir()
            (path / "state.json").write_text(json.dumps({"rows": self.rows, "flushed": self.flushed}))

        def export_learned_artifact(self):
            return {"observations": len(self.rows), "flushed": self.flushed}

        def diagnostics(self):
            return {"provenance": {"config": deepcopy(self.config)}}

    def best_available(config):
        checkpoint = Path(config["estimator_config"]["fpm_learned"]["checkpoint_path"])
        restored = checkpoint != seed
        state = json.loads((checkpoint / "state.json").read_text()) if restored else {"rows": [], "flushed": False}
        model = Model(config, state, restored=restored)
        case.models.append(model)
        return model

    # Patch the lazy SDK export without loading the optional compiled model.
    monkeypatch.setitem(sdk.__dict__, "RustForwardPassPerfModel", SimpleNamespace(best_available=best_available))

    def invoke(*options):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "adapt_gbdt.py",
                "--run-dir",
                str(run),
                "--role",
                role,
                "--output-dir",
                str(case.output),
                *options,
            ],
        )
        adapt_gbdt.main()

    case.invoke = invoke
    return case


@pytest.mark.parametrize("adaptation", ["aggregated", "prefill", "decode"], indirect=True)
@pytest.mark.parametrize("flush", [False, True])
def test_adaptation_predicts_before_feedback_and_persists_restorable_outputs(adaptation, flush, capsys):
    case = adaptation
    original_feedback = case.source.read_bytes()
    case.invoke(*(["--flush-updates"] if flush else []))

    online, restored = case.models
    # Each measurement is predicted using only earlier observations. Labels in
    # seconds reach admission unchanged, and never enter a prediction query.
    for index, row in enumerate(case.rows):
        prediction, admission = online.events[2 * index : 2 * index + 2]
        assert prediction[0] == "predict"
        assert prediction[2] == index
        assert "wall_time" not in prediction[1][0]
        assert prediction[1][0]["scheduled_requests"] == row["scheduled_requests"]
        assert admission[0] == "tune"
        assert admission[2] == index
        assert admission[1][0][0]["wall_time"] == row["wall_time"]
    assert restored.rows == online.rows
    assert online.flushed is restored.flushed is flush
    assert json.loads((case.output / "model.json").read_text()) == {"observations": 2, "flushed": flush}
    restore_config = json.loads((case.output / "restore-config.json").read_text())
    assert restore_config == restored.config
    assert restore_config["model"] == "fixture/model"
    assert restore_config["system"] == "fixture_system"
    assert restore_config["worker_type"] == case.role
    assert restore_config["estimation_mode"] == "fpm_learned"
    assert restore_config["fallback_policy"] == "deny"
    assert restore_config["estimator_config"]["fpm_learned"]["checkpoint_path"] == str(case.output / "checkpoint")
    assert restore_config["estimator_config"]["fpm_learned"]["adaptation"] == "online"
    assert restore_config["estimator_config"]["correction"] == {"enabled": False}

    receipt = json.loads((case.output / "adaptation.json").read_text())
    assert receipt["role"] == case.role
    assert receipt["feedback_sha256"] == hashlib.sha256(original_feedback).hexdigest()
    assert receipt["admitted_observations"] == 2
    assert receipt["last_admitted_observation_index"] == 1
    assert receipt["flushed_updates"] is flush
    assert receipt["restored_prediction_ms"] == 12.0 + flush
    assert "predictions" not in receipt
    assert not (case.output / "predictions.jsonl").exists()
    assert json.loads(capsys.readouterr().out) == {"output_dir": str(case.output), **receipt}
    assert case.source.read_bytes() == original_feedback
    assert list(case.seed.iterdir()) == [case.seed / "original.txt"]
    assert (case.seed / "original.txt").read_text() == "keep the original seed"


def test_record_predictions_pairs_the_frozen_seed_with_each_pre_update_estimate(adaptation):
    case = adaptation
    case.invoke("--record-predictions")
    online, frozen, restored = case.models
    assert not frozen.rows
    assert frozen.config["estimator_config"]["fpm_learned"] == {
        "checkpoint_path": str(case.seed),
        "adaptation": "frozen",
    }
    path = case.output / "predictions.jsonl"
    scores = [json.loads(line) for line in path.read_text().splitlines()]
    receipt = json.loads((case.output / "adaptation.json").read_text())
    assert receipt["predictions"] == {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    assert receipt["admitted_observations"] == len(scores) == len(case.rows)
    for index, score in enumerate(scores):
        assert frozen.events[index][1] == online.events[2 * index][1]
        assert "wall_time" not in frozen.events[index][1][0]
        assert score == {
            "observation_index": index,
            "worker_id": "test-worker",
            "dp_rank": 0,
            "counter_id": index,
            "workload_kind": "pure_decode",
            "wall_time": case.rows[index]["wall_time"],
            "frozen_prediction_ms": 10.0,
            "adaptive_prediction_ms": 10.0 + index,
        }
    # The receipt carries both errors in every admission mode, not only with planner-tick.
    assert receipt["scores"]["adaptive"]["_all"] == {
        "n": 2.0,
        "mape_pct": 0.0,
        "median_ape_pct": 0.0,
        "p95_ape_pct": 0.0,
    }
    assert receipt["scores"]["frozen"]["pure_decode"]["mape_pct"] == pytest.approx(100 / 22)
    assert restored.rows == online.rows
    assert not (case.output / "predictions.jsonl.partial").exists()


@pytest.mark.parametrize("problem", ["role", "missing_seed", "inside_seed", "existing_output", "empty_feedback"])
def test_adaptation_rejects_invalid_run_before_loading_or_admitting(adaptation, problem):
    case = adaptation
    error = ValueError
    if problem == "role":
        case.identity.write_text(json.dumps({"worker_type": "prefill"}))
    elif problem == "missing_seed":
        case.seed.rename(case.seed.with_name("unavailable-seed"))
    elif problem == "inside_seed":
        case.output = case.seed / "adapted"
    elif problem == "existing_output":
        case.output.mkdir()
        (case.output / "existing.txt").write_text("preserve existing output")
        error = FileExistsError
    else:
        case.source.write_text("\n")

    with pytest.raises(error):
        case.invoke()
    assert not case.models
    assert not (case.output / "adaptation.json").exists()
    if problem == "existing_output":
        assert (case.output / "existing.txt").read_text() == "preserve existing output"


@pytest.mark.parametrize("problem", ["opposite_role", "idle", "invalid_duration", "uncovered"])
def test_invalid_feedback_is_not_admitted_or_published(adaptation, problem):
    case = adaptation
    row = case.rows[0]
    if problem == "opposite_role":
        row["scheduled_requests"].update(sum_prefill_tokens=128, num_decode_requests=0)
    elif problem == "idle":
        row["scheduled_requests"]["num_decode_requests"] = 0
    elif problem == "invalid_duration":
        row["wall_time"] = 0
    else:
        case.prediction = None
    case.source.write_text(json.dumps(row) + "\n")

    with pytest.raises(ValueError, match="role-compatible busy work|No valid prediction"):
        case.invoke()
    assert not case.models[0].rows
    assert not list(case.output.iterdir())


@pytest.mark.parametrize("problem", ["skipped_record", "source_mutation"])
def test_feedback_integrity_failure_prevents_checkpoint_and_success_receipt(adaptation, problem):
    case = adaptation
    if problem == "skipped_record":
        with case.source.open("a") as output:
            output.write("not a JSON record\n")
    else:
        # A blank line changes the hash without changing the admitted row count.
        def mutate_source():
            with case.source.open("a") as output:
                output.write("\n")

        case.on_tune = mutate_source

    with pytest.raises(ValueError, match="Feedback changed or the parser skipped records"):
        case.invoke()
    assert len(case.models[0].rows) == 2
    assert not list(case.output.iterdir())


def test_restore_mismatch_leaves_partial_outputs_without_success_receipt(adaptation, capsys):
    case = adaptation
    case.restore_delta = 1
    with pytest.raises(RuntimeError, match="Restored prediction does not match"):
        case.invoke()
    assert (case.output / "checkpoint" / "state.json").is_file()
    assert (case.output / "model.json").is_file()
    assert not (case.output / "restore-config.json").exists()
    assert not (case.output / "adaptation.json").exists()
    assert not capsys.readouterr().out


def test_record_predictions_finishes_only_after_restore_succeeds(adaptation):
    case = adaptation
    case.restore_delta = 1
    with pytest.raises(RuntimeError, match="Restored prediction does not match"):
        case.invoke("--record-predictions")
    assert (case.output / "predictions.jsonl.partial").is_file()
    assert not (case.output / "predictions.jsonl").exists()
    assert not (case.output / "adaptation.json").exists()


def write_timed_feedback(case, times_ms):
    rows = [
        {
            "version": 1,
            "worker_id": "test-worker",
            "dp_rank": 0,
            "counter_id": index,
            "observed_at_unix_ms": observed,
            "wall_time": 0.01,
            "scheduled_requests": {"sum_prefill_tokens": 0, "num_decode_requests": 1, "sum_decode_kv_tokens": 128},
        }
        for index, observed in enumerate(times_ms)
    ]
    case.source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def test_planner_tick_reads_the_latest_pass_at_each_tick_and_nothing_once_idle():
    planner = adapt_gbdt.PlannerTick(5.0)
    # Ticks fall at 5000, 10000, ... ms after the first pass. Only the tick at
    # 5000 finds a pass under a second old (the one that completed at 4970).
    completed = [0, 4970, 5100, 5110, 12000, 15400, 30100]
    assert [planner.advance(at) for at in completed] == [False, False, True, False, False, False, False]
    assert planner.idle_ticks == 5
    with pytest.raises(ValueError, match="goes backward"):
        planner.advance(30099)

    after_idle = adapt_gbdt.PlannerTick(5.0)
    # The tick at 5000 is idle; the one at 10000 reads the pass from 9500.
    assert [after_idle.advance(at) for at in (0, 9500, 10200)] == [False, False, True]
    assert after_idle.idle_ticks == 1

    burst = adapt_gbdt.PlannerTick(5.0)
    # Records published in the same millisecond are in order. The tick at 5000 reads the last of them.
    assert [burst.advance(at) for at in (0, 4990, 5000, 5000, 5010)] == [False, False, False, False, True]
    gap = adapt_gbdt.PlannerTick(5.0)
    # One pass is read once: the tick at 5000 takes the pass from 4990, the ticks at 10000 and 15000 are idle.
    assert [gap.advance(at) for at in (0, 4990, 16000)] == [False, False, True]
    assert gap.idle_ticks == 2
    # The grid is in whole milliseconds. As a float, the first tick of a 1.001 s grid falls just
    # before 1001: it would be spent before the pass published at 1001 and never settled on it.
    exact = adapt_gbdt.PlannerTick(1.001)
    assert [exact.advance(at) for at in (0, 1001)] == [False, False]
    assert exact.finish() and exact.idle_ticks == 0
    assert not adapt_gbdt.PlannerTick(5.0).finish()
    # A fresh planner each time: without the check, a non-finite time after a pass would never return.
    for bad in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="not a finite number"):
            adapt_gbdt.PlannerTick(5.0).advance(bad)


def test_planner_tick_pins_the_heartbeat_boundary_a_tick_on_a_pass_and_the_fixed_grid():
    start = 1_795_630_001_234
    boundary = adapt_gbdt.PlannerTick(5.0)
    # The tick at +5000 reads a pass 999 ms old. The one at +10000 finds a pass exactly 1000 ms old: idle.
    assert [boundary.advance(start + at) for at in (0, 4001, 5500, 9000, 10500)] == [False, False, True, False, False]
    assert boundary.idle_ticks == 1
    on_tick = adapt_gbdt.PlannerTick(5.0)
    # A tick on a pass's own millisecond reads that pass, not the one before it.
    assert [on_tick.advance(start + at) for at in (0, 4500, 5000, 5100)] == [False, False, False, True]
    grid = adapt_gbdt.PlannerTick(5.0)
    # The grid does not restart at an admission: the tick at +10000 reads the pass from +9995.
    times = (0, 4990, 5010, 9980, 9995, 10010)
    assert [grid.advance(start + at) for at in times] == [False, False, True, False, False, True]


def test_planner_tick_scores_every_pass_and_admits_only_what_a_tick_read(adaptation):
    case = adaptation
    write_timed_feedback(case, [0, 4970, 5100, 5110, 12000])
    case.invoke("--admission", "planner-tick", "--record-predictions")

    online, frozen, restored = case.models
    assert [event[1][0][0]["counter_id"] for event in online.events if event[0] == "tune"] == [1]
    # The label read at the first tick enters after its own prediction and
    # before the next pass is predicted.
    assert [event[0] for event in online.events[:4]] == ["predict", "predict", "tune", "predict"]
    assert not frozen.rows
    assert restored.rows == online.rows

    scores = [json.loads(line) for line in (case.output / "predictions.jsonl").read_text().splitlines()]
    assert [score["admitted"] for score in scores] == [False, True, False, False, False]
    assert [score["adaptive_prediction_ms"] for score in scores] == [10.0, 10.0, 11.0, 11.0, 11.0]
    assert [score["frozen_prediction_ms"] for score in scores] == [10.0] * 5
    assert [score["observed_at_unix_ms"] for score in scores] == [0, 4970, 5100, 5110, 12000]

    receipt = json.loads((case.output / "adaptation.json").read_text())
    assert receipt["scored_observations"] == 5
    assert receipt["admitted_observations"] == 1
    assert receipt["last_admitted_observation_index"] == 1
    assert receipt["admission"] == {
        "rule": "planner-tick",
        "tick_seconds": 5.0,
        "heartbeat_seconds": 1.0,
        "heartbeat_replay": "approximated_from_busy_publication_age",
        "admitted_by_store": {"pure_decode": 1},
        "idle_ticks": 1,
    }
    assert receipt["scores"]["frozen"]["_all"] == {"n": 5.0, "mape_pct": 0.0, "median_ape_pct": 0.0, "p95_ape_pct": 0.0}
    assert receipt["scores"]["adaptive"]["pure_decode"]["mape_pct"] == pytest.approx(6.0)


def test_planner_tick_reads_the_last_of_several_records_published_together(adaptation):
    case = adaptation
    write_timed_feedback(case, [0, 4990, 5000, 5000, 5010])
    case.invoke("--admission", "planner-tick")
    online = case.models[0]
    assert [event[1][0][0]["counter_id"] for event in online.events if event[0] == "tune"] == [3]


@pytest.mark.parametrize("ending", [[5000], [5000, 5000], [5000, 5000, 5001], [4999]])
def test_planner_tick_settles_a_tick_at_eof_after_all_tied_records(adaptation, ending):
    case = adaptation
    times = [0, 4990, *ending]
    write_timed_feedback(case, times)
    case.invoke("--admission", "planner-tick", "--record-predictions")
    expected = [max(index for index, at in enumerate(times) if at == 5000)] if 5000 in times else []
    online, _, restored = case.models
    assert [event[1][0][0]["counter_id"] for event in online.events if event[0] == "tune"] == expected
    predictions = [json.loads(line) for line in (case.output / "predictions.jsonl").read_text().splitlines()]
    assert [row["observation_index"] for row in predictions if row["admitted"]] == expected
    receipt = json.loads((case.output / "adaptation.json").read_text())
    assert receipt["admitted_observations"] == len(expected)
    assert receipt["last_admitted_observation_index"] == (expected[-1] if expected else None)
    assert restored.rows == online.rows


@pytest.mark.parametrize("problem", ["no_time", "two_workers", "two_ranks", "backward"])
def test_planner_tick_rejects_feedback_it_cannot_replay(adaptation, problem):
    case = adaptation
    rows = write_timed_feedback(case, [0, 4970, 5100])
    if problem == "no_time":
        del rows[1]["observed_at_unix_ms"]
    elif problem == "two_workers":
        rows[1]["worker_id"] = "other-worker"
    elif problem == "two_ranks":
        rows[1]["dp_rank"] = 1
    else:
        rows[2]["observed_at_unix_ms"] = 4000
    case.source.write_text("".join(json.dumps(row) + "\n" for row in rows))

    with pytest.raises(ValueError, match="observed_at_unix_ms|one worker and rank|goes backward"):
        case.invoke("--admission", "planner-tick")
    assert not case.models[0].rows
    assert not (case.output / "adaptation.json").exists()


def test_planner_tick_uses_the_given_tick_and_reports_stores_without_recording(adaptation):
    case = adaptation
    write_timed_feedback(case, [0, 1990, 2010, 2020])
    case.invoke("--admission", "planner-tick", "--tick-seconds", "2")
    online, restored = case.models
    assert [event[1][0][0]["counter_id"] for event in online.events if event[0] == "tune"] == [1]
    assert restored.rows == online.rows
    receipt = json.loads((case.output / "adaptation.json").read_text())
    assert receipt["admitted_observations"] == 1
    assert receipt["admission"] == {
        "rule": "planner-tick",
        "tick_seconds": 2.0,
        "heartbeat_seconds": 1.0,
        "heartbeat_replay": "approximated_from_busy_publication_age",
        "admitted_by_store": {"pure_decode": 1},
        "idle_ticks": 0,
    }
    assert "scores" not in receipt
    assert not (case.output / "predictions.jsonl").exists()


def test_tick_seconds_needs_the_planner_rule_and_at_least_a_heartbeat(adaptation):
    case = adaptation
    with pytest.raises(SystemExit):
        case.invoke("--tick-seconds", "5")
    with pytest.raises(ValueError, match="at least 1"):
        case.invoke("--admission", "planner-tick", "--tick-seconds", "0.5")
    # Record times are whole milliseconds; a tick between two of them would have no exact reading.
    with pytest.raises(ValueError, match="whole number of milliseconds"):
        case.invoke("--admission", "planner-tick", "--tick-seconds", "5.0005")
    assert not case.models
    assert not case.output.exists()


def test_recorded_scores_use_the_evaluators_statistics():
    fpm_learned = import_module("aisim_core.sdk.fpm_learned")
    artifact = {
        "schema": fpm_learned.SCHEMA_NAME,
        "schema_version": fpm_learned.SCHEMA_VERSION,
        "worker_type": "aggregated",
        "target": "log_ms",
        "features": ["num_decode_requests"],
        "stores": {"pure_decode": {"baseline": 1.0, "trees": []}},
    }
    decode = {"num_decode_requests": 1, "sum_decode_kv_tokens": 32}
    prefill = {"num_prefill_requests": 1, "sum_prefill_tokens": 32}
    groups, predictions, errors = [], {}, adapt_gbdt.Errors()
    for counter in range(41):
        wall = 0.002 + 0.0001 * counter
        row = {"version": 1, "worker_id": "w", "dp_rank": 0, "counter_id": counter, "wall_time": wall}
        groups.append([row | {"scheduled_requests": prefill if counter % 7 == 0 else decode}])
        predictions[counter] = 1.5 + 0.13 * ((counter * 5) % 11)
        errors.add(fpm_learned.classify_workload(groups[-1], "aggregated"), predictions[counter], wall)

    expected = fpm_learned.evaluate(artifact, groups, predict=lambda ranks: predictions[ranks[0]["counter_id"]])
    summary = errors.summary()
    assert set(summary) == set(expected) == {"_all", "pure_decode", "pure_prefill"}
    for kind, statistics in expected.items():
        assert summary[kind] == pytest.approx(statistics)
