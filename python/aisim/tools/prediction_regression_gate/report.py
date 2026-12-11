#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare two prediction-regression-gate snapshots and produce the gate report.

Inputs are two snapshot directories (see collect_static.py):

  <side>/<system>/<backend>/<version>.csv   one file per combo

Only those combo files are read. Anything else in a snapshot directory is
ignored, including the tier2.csv and silicon_accuracy.csv that a revision
from before their retirement may still write.

Outputs:
  <report-dir>/drift_report.csv   every difference, category-tagged
  <report-dir>/summary.md         markdown for the CI step summary / PR comment

Exit code is 1 only if a blocking difference exists (REGRESSION: a combo that
ran OK on the old side stopped working on the new side). Everything else —
drift, gains, added/removed rows — is reported for human review, never blocked
on: with old-vs-new there is no baseline to refresh, the report itself is the
review artifact.

If the old side has no snapshot, the collection job's NO_HARNESS.txt marker
must confirm that the base predates the harness before the report degrades to
new-side statistics and exits 0. Missing snapshots without that marker exit 2.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))  # make `tools.` importable when run as a script

from tools.prediction_regression_gate import compare

CATEGORY_ORDER = ("REGRESSION", "STATUS_CHANGE", "DRIFT", "GAIN", "ROWS_ADDED", "ROWS_REMOVED", "RELABELED")
MAX_INLINE_DIFFS = 50


def _combo_relpaths(root: Path) -> set[str]:
    if not root.is_dir():
        return set()
    return {str(p.relative_to(root)) for p in root.rglob("*.csv") if len(p.relative_to(root).parts) == 3}


def _snapshot_stats(root: Path) -> dict[str, int]:
    stats: dict[str, int] = {}
    for relpath in _combo_relpaths(root):
        with (root / relpath).open(newline="") as f:
            for row in csv.DictReader(f):
                stats[row["status"]] = stats.get(row["status"], 0) + 1
    return stats


def compare_snapshots(old_dir: Path, new_dir: Path, rtol: float) -> list[compare.ComboResult]:
    results: list[compare.ComboResult] = []
    old_combos, new_combos = _combo_relpaths(old_dir), _combo_relpaths(new_dir)

    for relpath in sorted(old_combos - new_combos):
        results.append(
            compare.ComboResult(
                relpath,
                diffs=[compare.Diff(relpath, ("*",), "ROWS_REMOVED", "combo present on old side, absent on new")],
            )
        )
    for relpath in sorted(new_combos - old_combos):
        results.append(
            compare.ComboResult(
                relpath,
                diffs=[compare.Diff(relpath, ("*",), "ROWS_ADDED", "combo produced on new side, absent on old")],
            )
        )
    for relpath in sorted(old_combos & new_combos):
        results.append(compare.compare_combo(relpath, old_dir / relpath, new_dir / relpath, rtol=rtol))
    return results


def render_markdown(results: list[compare.ComboResult], blocking: list[compare.Diff]) -> str:
    total_counts: dict[str, int] = {}
    for result in results:
        for category, count in result.counts.items():
            total_counts[category] = total_counts.get(category, 0) + count

    lines = ["## AIC Prediction Regression Gate (old vs new)", ""]
    rows_compared = sum(r.rows_compared for r in results)
    lines.append(f"Compared {rows_compared} rows across {len(results)} combos.")
    lines.append("")

    if not total_counts:
        lines.append("**No differences.**")
        return "\n".join(lines)

    lines.append("| category | count | gate |")
    lines.append("|---|---|---|")
    for category in CATEGORY_ORDER:
        if category in total_counts:
            gate = "**blocking**" if category in compare.BLOCKING_CATEGORIES else "report-only"
            lines.append(f"| {category} | {total_counts[category]} | {gate} |")
    lines.append("")

    if blocking:
        lines.append(f"### Blocking regressions ({len(blocking)})")
        lines.append("")
        for diff in blocking[:MAX_INLINE_DIFFS]:
            lines.append(f"- `{diff.render()}`")
        if len(blocking) > MAX_INLINE_DIFFS:
            lines.append(f"- ... and {len(blocking) - MAX_INLINE_DIFFS} more (see drift_report.csv artifact)")
        lines.append("")

    reported = [d for r in results for d in r.diffs if d.category not in compare.BLOCKING_CATEGORIES]
    if reported:
        lines.append(f"### Reported changes ({len(reported)})")
        lines.append("")
        by_combo: dict[str, dict[str, int]] = {}
        for diff in reported:
            combo_counts = by_combo.setdefault(diff.combo, {})
            combo_counts[diff.category] = combo_counts.get(diff.category, 0) + 1
        for combo in sorted(by_combo):
            counts = ", ".join(f"{cat}: {n}" for cat, n in sorted(by_combo[combo].items()))
            lines.append(f"- `{combo}` — {counts}")
        lines.append("")
        lines.append("Full detail in the `drift_report.csv` artifact.")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old", type=Path, required=True, help="Snapshot dir collected on the base revision.")
    parser.add_argument("--new", type=Path, required=True, help="Snapshot dir collected on the head revision.")
    parser.add_argument("--report-dir", type=Path, default=Path("gate_report"))
    parser.add_argument("--rtol", type=float, default=compare.DEFAULT_RTOL)
    args = parser.parse_args()

    args.report_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.report_dir / "summary.md"

    if not _combo_relpaths(args.new):
        print(f"error: new-side snapshot {args.new} is empty or missing", file=sys.stderr)
        return 2

    if not _combo_relpaths(args.old):
        if not (args.old / "NO_HARNESS.txt").is_file():
            print(f"error: old-side snapshot {args.old} is empty or missing without NO_HARNESS.txt", file=sys.stderr)
            return 2
        stats = _snapshot_stats(args.new)
        summary = (
            "## AIC Prediction Regression Gate (old vs new)\n\n"
            "Old side has no snapshot (base revision predates the prediction-regression-gate harness).\n"
            f"New-side statistics: {stats}\n"
        )
        summary_path.write_text(summary)
        print(summary)
        return 0

    results = compare_snapshots(args.old, args.new, rtol=args.rtol)
    blocking = [d for r in results for d in r.diffs if d.category in compare.BLOCKING_CATEGORIES]

    compare.write_report(results, args.report_dir / "drift_report.csv")
    summary = render_markdown(results, blocking)
    summary_path.write_text(summary + "\n")
    print(summary)

    if blocking:
        print(f"\nFAIL: {len(blocking)} blocking regression(s)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
