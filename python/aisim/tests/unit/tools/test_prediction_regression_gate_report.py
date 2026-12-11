# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the prediction-regression-gate snapshot report / gate driver."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
from tools.prediction_regression_gate import compare, grid, report

pytestmark = pytest.mark.unit

COMBO = "h200_sxm/trtllm/1.3.0rc10.csv"
TIER1_HEADER = [*compare.KEY_FIELDS, "status", "value_ms", "err"]


def _tier1_row(status: str = "OK", value_ms: str = "10.000000", err: str = "", **overrides) -> dict:
    row = dict.fromkeys(compare.KEY_FIELDS, "1")
    row.update(model="org/model", quant="default", phase="ctx", moe_tp="", moe_ep="")
    row.update(status=status, value_ms=value_ms, err=err)
    row.update(overrides)
    return row


def _write_snapshot(root: Path, combos: dict[str, list[dict]]) -> Path:
    for relpath, rows in combos.items():
        path = root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=TIER1_HEADER, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return root


def test_combo_only_on_one_side_reported_not_blocking(tmp_path: Path) -> None:
    old = _write_snapshot(tmp_path / "old", {COMBO: [_tier1_row()]})
    new = _write_snapshot(tmp_path / "new", {COMBO: [_tier1_row()], "b200_sxm/vllm/0.19.0.csv": [_tier1_row()]})
    results = report.compare_snapshots(old, new, rtol=1e-4)
    categories = [d.category for r in results for d in r.diffs]
    assert categories == ["ROWS_ADDED"]
    assert not any(c in compare.BLOCKING_CATEGORIES for c in categories)


def _write_retired_files(root: Path) -> Path:
    """Add the root-level files that a revision from before the tier-2 and silicon retirement still writes."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "tier2.csv").write_text("id,status,ttft_ms,tpot_ms\ndense_agg_c8,OK,100.0,10.0\n")
    (root / "silicon_accuracy.csv").write_text("id,status,ttft_rel_err,tpot_rel_err\nref1,OK,0.30,0.10\n")
    return root


def test_retired_tier2_and_silicon_files_are_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def run(old: Path, new: Path) -> tuple[int, dict[str, str]]:
        report_dir = tmp_path / f"report-{old.name}-{new.name}"
        argv = ["report.py", "--old", str(old), "--new", str(new), "--report-dir", str(report_dir)]
        monkeypatch.setattr("sys.argv", argv)
        return report.main(), {path.name: path.read_text() for path in report_dir.iterdir()}

    plain_old = _write_snapshot(tmp_path / "plain-old", {COMBO: [_tier1_row()]})
    retired_old = _write_retired_files(_write_snapshot(tmp_path / "retired-old", {COMBO: [_tier1_row()]}))
    clean_new = _write_snapshot(tmp_path / "clean-new", {COMBO: [_tier1_row()]})
    broken_new = _write_snapshot(tmp_path / "broken-new", {COMBO: [_tier1_row(status="DATA_MISS", value_ms="")]})

    # The retired files change neither the verdict nor one byte of the report.
    for new, exit_code in ((clean_new, 0), (broken_new, 1)):
        code, files = run(retired_old, new)
        assert code == exit_code
        assert files.keys() == {"drift_report.csv", "summary.md"}
        assert (code, files) == run(plain_old, new)

    # Nor do they count as a snapshot: an old side that holds nothing else still fails closed.
    assert run(_write_retired_files(tmp_path / "only-retired"), clean_new) == (2, {})


def test_declared_rename_reported_not_blocking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compare, "MODEL_RELABELS", {"org/m-FP8": "org/m", "org/m": "org/m-BF16"})
    old = _write_snapshot(
        tmp_path / "old",
        {COMBO: [_tier1_row(model="org/m-FP8", status="DATA_MISS", value_ms=""), _tier1_row(model="org/m")]},
    )
    new = _write_snapshot(
        tmp_path / "new",
        {COMBO: [_tier1_row(model="org/m", status="DATA_MISS", value_ms=""), _tier1_row(model="org/m-BF16")]},
    )
    results = report.compare_snapshots(old, new, rtol=1e-4)
    assert [d.category for r in results for d in r.diffs] == ["RELABELED", "RELABELED"]
    assert "| RELABELED | 2 | report-only |" in report.render_markdown(results, blocking=[])


def test_main_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def run(old: Path, new: Path) -> int:
        monkeypatch.setattr(
            "sys.argv",
            ["report.py", "--old", str(old), "--new", str(new), "--report-dir", str(tmp_path / "rep")],
        )
        return report.main()

    clean_old = _write_snapshot(tmp_path / "o1", {COMBO: [_tier1_row()]})
    clean_new = _write_snapshot(tmp_path / "n1", {COMBO: [_tier1_row()]})
    assert run(clean_old, clean_new) == 0

    drift_new = _write_snapshot(tmp_path / "n2", {COMBO: [_tier1_row(value_ms="12.000000")]})
    assert run(clean_old, drift_new) == 0  # drift reports, never blocks

    broken_new = _write_snapshot(tmp_path / "n3", {COMBO: [_tier1_row(status="INVALID", value_ms="", err="E")]})
    assert run(clean_old, broken_new) == 1  # OK -> INVALID blocks

    no_harness_old = tmp_path / "o-empty"
    assert run(no_harness_old, clean_new) == 2  # missing snapshot is not proof of an old harness
    no_harness_old.mkdir()
    assert run(no_harness_old, clean_new) == 2
    (no_harness_old / "NO_HARNESS.txt").touch()
    assert run(no_harness_old, clean_new) == 0  # the collection job confirmed the harness is absent
    assert "no snapshot" in (tmp_path / "rep" / "summary.md").read_text()
    assert run(no_harness_old, tmp_path / "missing-new") == 2


def test_version_sort_is_version_aware() -> None:
    ordered = sorted(["0.5.9", "0.5.10", "1.3.0", "1.3.0rc10", "1.3.0rc2"], key=grid._version_sort_key)
    assert ordered == ["0.5.9", "0.5.10", "1.3.0rc2", "1.3.0rc10", "1.3.0"]
