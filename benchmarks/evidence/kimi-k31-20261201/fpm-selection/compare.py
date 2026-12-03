# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reproduce the base and candidate profile-selection results.

Run this harness from the revision containing this evidence, with separate
clean SDK checkouts. BASE must be at fb56645d50ea9344968305f86e28f29f13b5b57f
and CANDIDATE at 27c6006bb1e09371882a4018089783ac0e83d7b3. Set both to absolute paths.
Use PYTHON from a project development environment with the SDK dependencies,
PyArrow and pytest installed. Each SDK must load its own matching native extension.
On Linux the following builds each extension and writes the paired result::

    harness="$(git rev-parse --show-toplevel)/benchmarks/evidence/kimi-k31-20261201/fpm-selection"
    output=$(mktemp -d)
    for side in base candidate; do
        if [ "$side" = base ]; then tree="$BASE"; else tree="$CANDIDATE"; fi
        (
            set -e
            cd "$tree"
            PYO3_PYTHON="$PYTHON" cargo rustc --locked --target-dir target -p aisim-core \
                --features extension-module,jemalloc --lib --crate-type cdylib
            cp target/debug/libaisim_core.so python/aisim/src/aisim/_runtime.abi3.so
            PYTHONPATH="$tree/python/aisim/src:$tree/python/aisim:$tree/python/aisim/collector" \
                "$PYTHON" "$harness/compare.py" > "$output/$side.json"
        ) || exit 1
    done
    "$PYTHON" "$harness/pair.py" "$output/base.json" "$output/candidate.json" > "$output/results.json"

Both runs use the same harness, pytest fixtures, system specs and bundled checkpoint metadata.
PYTHONPATH selects the SDK under test. The timing rows are synthetic.
"""

import json
import math
import os
import runpy
import shutil
import subprocess
import tempfile
from pathlib import Path

from aisim_core import sdk

# Use the same checkpoint metadata, timing rows and request fixture for both revisions.
ROOT = Path(__file__).resolve().parents[4]
FIXTURES = runpy.run_path(str(ROOT / "python/aisim/tests/unit/sdk/test_fpm_profile.py"))
CHECKPOINTS = (
    "moonshotai--Kimi-K2.5",
    "moonshotai--Kimi-K3",
    "Qwen--Qwen3.5-27B",
    "Qwen--Qwen3.5-35B-A3B",
    "nvidia--NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "nvidia--NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4",
)
ANCHORS = [(1, 4, 3.0), (1, 256, 4.0), (4, 4, 6.0), (4, 256, 8.0)]
GRID = [(batch, batch * length) for batch in (1, 2, 4) for length in (4, 32, 64)]


def loaded_sdk_commit():
    module = Path(sdk.__file__).resolve()
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=module.parent, text=True).strip())
    if module != root / "python/aisim/src/aisim_core/sdk/__init__.py":
        raise ValueError(f"the imported SDK must come from a source checkout: {module}")
    inputs = [".cargo", "Cargo.lock", "Cargo.toml", "crates", "python/aisim/src"]
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal", "--", *inputs], cwd=root):
        raise ValueError(f"the SDK checkout has uncommitted source changes: {root}")
    return subprocess.check_output(["git", "rev-parse", "--verify", "HEAD^{commit}"], cwd=root, text=True).strip()


def run(directory, name, scope):
    checkpoint = directory / name
    checkpoint.mkdir(exist_ok=True)
    bundled = ROOT / "python/aisim/src/aisim_core/model_configs"
    for source in bundled.glob(f"{name}_*.json"):
        shutil.copyfile(source, checkpoint / source.name.removeprefix(f"{name}_"))
    raw = json.loads((checkpoint / "config.json").read_text())
    decoder = raw.get("text_config", raw.get("llm_config", {}))
    profile = FIXTURES["profile_dict"].__wrapped__({})
    profile.update(model=str(checkpoint), architecture=(decoder.get("architectures") or raw["architectures"])[0])
    profile["deployments"][0]["system"] = "h200_sxm"
    parquet = FIXTURES["_write_external_profile_pair"](profile, directory, decode_points=ANCHORS)
    request = FIXTURES["_request"](profile)
    controls = request["estimator_config"]["fpm_interpolation"]
    controls.update(fpm_parquet_path=str(parquet))
    if scope == "text_only":
        controls["text_only"] = True
    result = {}
    model = None
    try:
        result["method"] = sdk.RustForwardPassPerfModel.normalize_config(request)["estimator_config"][
            "fpm_interpolation"
        ]["method"]
        model = sdk.RustForwardPassPerfModel.best_available(request)
        values = []
        errors = {}
        for index, (batch, kv) in enumerate(GRID):
            query = {"scheduled_requests": {"num_decode_requests": batch, "sum_decode_kv_tokens": kv}}
            try:
                value = model.estimate_forward_pass_time_ms([query])
            except (ValueError, RuntimeError) as error:
                errors[str(index)] = str(error).replace(str(directory), "<fixture>")
                value = None
            values.append(value)
        result["latency_ms"] = values
        if errors:
            result["query_errors"] = errors
        observed = [(key, value) for key, value in zip(GRID, values, strict=True) if value is not None]
        result["finite_positive_on_returned_points"] = bool(observed) and all(
            math.isfinite(value) and value > 0 for _, value in observed
        )
        result["nondecreasing_on_returned_points"] = bool(observed) and all(
            left <= right
            for left_key, left in observed
            for right_key, right in observed
            if left_key[0] <= right_key[0] and left_key[1] // left_key[0] <= right_key[1] // right_key[0]
        )
    except (ValueError, RuntimeError, KeyError) as error:
        result["error"] = str(error).replace(str(directory), "<fixture>")
    finally:
        if model is not None:
            model.close()
    return result


if __name__ == "__main__":
    os.environ["AIC_ALLOW_UNLISTED_VERSIONS"] = "1"
    os.environ["AICONFIGURATOR_SYSTEMS_PATH"] = str(ROOT / "python/aisim/src/aisim_core/systems")
    commit = loaded_sdk_commit()
    with tempfile.TemporaryDirectory() as workspace:
        cases = {
            name: {scope: run(Path(workspace), name, scope) for scope in ("default", "text_only")}
            for name in CHECKPOINTS
        }
    print(
        json.dumps(
            {"sdk_commit": commit, "decode_anchors_batch_kv_ms": ANCHORS, "query_batch_total_kv": GRID, "cases": cases},
            indent=2,
        )
    )
