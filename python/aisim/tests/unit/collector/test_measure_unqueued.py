# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

SCRIPT = (
    Path(__file__).resolve().parents[5]
    / ".agents"
    / "skills"
    / "aisim-onboard-cpu-overhead-collect"
    / "scripts"
    / "measure_unqueued.py"
)


@pytest.fixture(scope="module")
def measure():
    spec = importlib.util.spec_from_file_location("measure_unqueued", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _record(start_s, end_s, ttft_ms, tokens, *, phase="profiling", cancelled=False):
    """An AIPerf record: ``time_to_first_token`` is in ms; ``end_s=None`` leaves ``request_end_ns`` out."""
    metadata = {
        "benchmark_phase": phase,
        "was_cancelled": cancelled,
        "request_start_ns": int(start_s * 1e9),
    }
    if end_s is not None:
        metadata["request_end_ns"] = int(end_s * 1e9)
    return {
        "metadata": metadata,
        "metrics": {
            "time_to_first_token": {"value": ttft_ms, "unit": "ms"},
            "input_sequence_length": {"value": tokens},
        },
    }


def _write(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return path


def test_requests_overlapping_another_in_flight_request_are_dropped_and_counted(measure, tmp_path):
    client = _write(
        tmp_path / "export.jsonl",
        [
            _record(0.0, 5.0, 400, 50_000),  # alone
            _record(10.0, 20.0, 400, 60_000),  # overlaps the next
            _record(12.0, 18.0, 400, 70_000),
            _record(30.0, 33.0, 400, 80_000),  # alone, though a warm-up request ran before it
            _record(25.0, 31.0, 400, 5_000, phase="warmup"),  # overlaps the previous: counted as in flight
            _record(40.0, 45.0, 400, 90_000, cancelled=True),  # cancelled: never a row
        ],
    )
    rows, dropped = measure.client_requests(client, "profiling")
    assert dropped == 3 and [tokens for _, _, tokens in rows] == [50_000]
    rows, dropped = measure.client_requests(client, "profiling", isolated=False)
    assert dropped == 0 and [tokens for _, _, tokens in rows] == [50_000, 60_000, 70_000, 80_000]


def test_a_request_without_an_end_is_dropped_and_still_blocks_the_one_queued_behind_it(measure, tmp_path):
    client = _write(
        tmp_path / "export.jsonl",
        [
            _record(0.0, None, 8000, 50_000),  # no request_end_ns: cannot be shown to be alone
            _record(2.0, 9.0, 400, 60_000),  # starts while the first is still waiting for its first token
        ],
    )
    rows, dropped = measure.client_requests(client, "profiling")
    assert rows == [] and dropped == 2


def test_requests_that_only_touch_are_not_overlapping_and_a_request_never_overlaps_itself(measure, tmp_path):
    client = _write(
        tmp_path / "export.jsonl",
        [_record(0.0, 10.0, 400, 50_000), _record(10.0, 20.0, 400, 60_000), _record(30.0, 30.0, 0, 70_000)],
    )
    rows, dropped = measure.client_requests(client, "profiling")
    assert dropped == 0 and [tokens for _, _, tokens in rows] == [50_000, 60_000, 70_000]


def _capture(tmp_path, base_ms=20.0, us_per_token=1.5):
    """40 isolated requests with a linear outside time, then two that overlap (the second queued behind the first)."""
    records, steps, clock = [], [], 0.0
    for index in range(40):
        tokens = 20_000 + 3_000 * index
        scheduled = clock + (base_ms + us_per_token * tokens / 1e3) / 1e3
        emitted = scheduled + 0.2
        records.append(_record(clock, emitted + 1.0, (emitted - clock) * 1e3, tokens))
        steps.append((scheduled, emitted))
        clock += 5.0
    # The queued request waits seconds before its prefill step: it overlaps and must not be fit.
    records.append(_record(clock, clock + 8.0, 4000, 30_000))
    records.append(_record(clock + 1.0, clock + 6.0, 4000, 30_000))
    steps += [(clock + 4.0, clock + 4.2), (clock + 5.0, clock + 5.2)]
    client = _write(tmp_path / "export.jsonl", records)
    fpm = tmp_path / "fpm.jsonl"
    fpm.write_text(
        "".join(
            json.dumps(
                {
                    "received_unix_s": 100.0,
                    "received_monotonic_s": 0.0,
                    "fpm": {
                        "scheduled_requests": {
                            "num_prefill_requests": 1,
                            "host_scheduled_at_s": scheduled - 100.0,
                            "host_emitted_at_s": emitted - 100.0,
                        }
                    },
                }
            )
            + "\n"
            for scheduled, emitted in steps
        )
    )
    return client, fpm


def test_the_fit_recovers_a_linear_outside_time_from_isolated_requests_only(measure, tmp_path):
    import numpy as np

    base_ms, us_per_token = 20.0, 1.5
    client, fpm = _capture(tmp_path, base_ms, us_per_token)
    rows, _ = measure.client_requests(client, "profiling")
    prefill = measure.prefill_steps(fpm)
    outside = []
    for start, ttft, tokens in rows:
        inside = prefill[(prefill[:, 0] >= start) & (prefill[:, 0] <= start + ttft)]
        outside.append((tokens / 1e3, (inside[:, 0].min() - start) * 1e3))
    result = measure.fit(np.asarray([x for x, _ in outside]), np.asarray([y for _, y in outside]))
    assert len(rows) == 40
    assert result["base_ms"] == pytest.approx(base_ms, abs=0.5) and result["us_per_token"] == pytest.approx(
        us_per_token, abs=0.01
    )
    assert result["r2"] > 0.999


@pytest.mark.parametrize(("extra", "dropped", "requests"), [([], 2, 40), (["--keep-overlapping"], 0, 42)])
def test_the_cli_reports_how_many_overlapping_requests_it_dropped(
    measure, tmp_path, monkeypatch, extra, dropped, requests
):
    client, fpm = _capture(tmp_path)
    output = tmp_path / "result.json"
    argv = ["measure_unqueued.py", "--client", str(client), "--steps", str(fpm), "--tokenizer-us", "1.0"]
    monkeypatch.setattr("sys.argv", argv + ["--output", str(output), *extra])
    measure.main()
    result = json.loads(output.read_text())
    assert result["overlapping_dropped"] == dropped and result["requests"] == requests
