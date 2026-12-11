# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contract of the compatibility stubs left by the tier-2 and silicon retirement.

The prediction regression gate of a branch cut before the retirement runs that
branch's workflow, whose collect step still calls both scripts on its old
side, which is main. If either is missing, exits non-zero or writes a row, such
branches fail a required check. Delete this file with the stubs, when the
legacy CLI goes.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

PACKAGE_ROOT = Path(__file__).resolve().parents[3]  # python/aisim, the working directory of the collect step

# Script as the older workflows name it -> the file it writes and the columns the older report.py reads from it.
STUBS = {
    "tools/prediction_regression_gate/run_tier2.py": ("tier2.csv", "id,status,ttft_ms,tpot_ms"),
    "tools/accuracy_tracking/run_silicon.py": (
        "silicon_accuracy.csv",
        "id,status,predicted_ttft_ms,predicted_tpot_ms,silicon_ttft_ms,silicon_tpot_ms,"
        "ttft_rel_err,tpot_rel_err,predicted_with_version,err",
    ),
}


def _run(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    # -I -S leaves only the standard library importable: no site-packages and no PYTHONPATH, so a stub that
    # reaches for aisim.legacy_cli, the AIC SDK or PyYAML fails here.
    command = [sys.executable, "-I", "-S", script, *args]
    return subprocess.run(command, cwd=PACKAGE_ROOT, capture_output=True, text=True, check=False)


def test_stubs_complete_the_collect_step_of_an_older_workflow(tmp_path: Path) -> None:
    snapshot = tmp_path / "gate-snapshot"
    combo = snapshot / "h200_sxm" / "trtllm" / "1.0.csv"  # collect_static.py runs first in that step
    combo.parent.mkdir(parents=True)
    combo.write_text("model,status\n")

    for script in STUBS:
        result = _run(script, "--output-dir", str(snapshot))
        assert result.returncode == 0, result.stderr

    # Header-only: with no old-side row, the older report cannot find an OK -> not-OK regression to block on.
    written = {path.relative_to(snapshot).as_posix(): path.read_text() for path in snapshot.rglob("*.csv")}
    assert written == {
        "h200_sxm/trtllm/1.0.csv": "model,status\n",
        **{filename: f"{header}\n" for filename, header in STUBS.values()},
    }
