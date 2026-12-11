#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility stub for the retired tier-2 scheduling collector.

Tier 2 is retired and nothing on this revision runs this script. It stays
because the gate workflow of a branch cut before the retirement still calls it
on that branch's old side, which is main; without it every such branch would
fail a required check until it is rebased. Delete it together with the legacy
CLI.

It accepts the arguments those workflows pass and writes a header-only
``<output-dir>/tier2.csv``. The report.py of such a branch reads that as an old
side without tier-2 configs and lists its own as ROWS_ADDED, which is
report-only. Standard library only: no legacy CLI, no AIC SDK.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

TIER2_FILENAME = "tier2.csv"
TIER2_FIELDS = ["id", "status", "ttft_ms", "tpot_ms"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("gate_snapshot"),
        help=f"Directory to write the header-only {TIER2_FILENAME} into.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / TIER2_FILENAME
    with out_path.open("w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerow(TIER2_FIELDS)
    print(f"tier2: retired; wrote a header-only {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
