# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify per-source and per-repeat integrity of the grouped replay evidence."""

import gzip
import hashlib
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EVIDENCE = Path(__file__).resolve().parents[1] / "benchmarks/evidence/grouped-pd-replay"


def verify_copy(copied):
    return subprocess.run(
        [sys.executable, copied / "replay.py", "verify"], cwd=EVIDENCE.parents[2], capture_output=True, text=True
    )


@pytest.mark.parametrize(
    ("file", "fault", "error"),
    [
        ("predictions.json.gz", "missing source", "prediction sources differ for short"),
        ("comparisons.json.gz", "invented intermediate value", "stage attribution differs for short"),
        ("comparisons.json.gz", "wrong queue control digest", "queue control output digest differs for short"),
        ("comparisons.json.gz", "missing queue control digest", "queue control output digest differs for short"),
        ("comparisons.json.gz", "wrong prefill timing control", "decode prefill timing control differs for short"),
        ("comparisons.json.gz", "wrong first prompt sample", "diagnostic evidence differs for short"),
        ("comparisons.json.gz", "wrong decode-cold output", "diagnostic evidence differs for short"),
        ("comparisons.json.gz", "missing decode-cold output", "diagnostic evidence differs for short"),
        ("comparisons.json.gz", "long mask endpoint", "diagnostic evidence differs for pd"),
        ("comparisons.json.gz", "long mask digest", "diagnostic evidence differs for pd"),
        ("comparisons.json.gz", "long restoring mask", "diagnostic evidence differs for pd"),
        ("comparisons.json.gz", "missing request endpoint", "diagnostic evidence differs for short"),
        ("comparisons.json.gz", "wrong request endpoint", "diagnostic evidence differs for short"),
        ("cli-runs.json.gz", "wrong digest", "CLI output digests differ for pd"),
        ("cli-runs.json.gz", "missing repeat", "CLI output digests differ for pd"),
        ("cli-runs.json.gz", "missing suite", "matrix suites differ"),
        ("cli-runs.json.gz", "null suite", "CLI cases differ for pd"),
        ("cli-runs.json.gz", "list suite", "CLI cases differ for pd"),
        ("cli-runs.json.gz", "missing raw checksums", "invalid raw CLI checksums for pd"),
        ("cli-runs.json.gz", "missing host metrics", "invalid CLI host metrics for pd"),
    ],
)
def test_rehashed_evidence_must_still_match_the_recorded_runs(tmp_path, file, fault, error):
    copied = tmp_path / "evidence"
    shutil.copytree(EVIDENCE, copied)
    path = copied / file
    with gzip.open(path, "rt") as stream:
        data = json.load(stream)
    if fault == "missing source":
        del data["short"]["b9aa0cc1e"]
    elif fault == "invented intermediate value":
        stages = data["short"]["0.31.0 full_conv_ring both True False"]["stages"]
        field = "committed_prefill_tokens"
        assert [stage["fields"][field] for stage in stages] == [[100, 114], [114, 98]]
        stages[0]["fields"][field][1] = stages[1]["fields"][field][0] = 110
    elif fault.startswith("long "):
        stages = data["pd"]["tight-coarse-on-async"]["stages"]
        stage = next(stage for stage in stages if stage["cause"] == "destination_admission")
        control = stage["control_masks"]["0"]
        if fault == "long mask endpoint":
            pair = control["different_from_prior"]["committed_prefill_tokens"]
            assert pair == [42523860, 41919253]
            pair[1] = 42019253
        elif fault == "long mask digest":
            control["output_sha256"] = stage["control_masks"]["1"]["output_sha256"]
        else:
            assert stage["restoring_mask"] == 1
            stage["restoring_mask"] = 0
    elif fault.endswith("request endpoint"):
        stages = data["short"]["0.31.0 state_window both True True"]["stages"]
        stage = next(stage for stage in stages if stage["cause"] == "resident_recurrent_state")
        pair = stage["changed_requests"]["r10"]["decode_admit_ms"]
        assert pair == [235.91230158730158, 236.41230158730158]
        if fault == "missing request endpoint":
            pair.pop()
        else:
            pair[1] = pair[0]
    elif fault in {"wrong prefill timing control", "wrong first prompt sample"}:
        stages = data["short"]["0.31.0 full_state_window both True False"]["stages"]
        stage = next(stage for stage in stages if stage["cause"] == "decode_handoff_prefill_time")
        if fault == "wrong prefill timing control":
            stage["zero_price_control_output_sha256"] = "0" * 64
        else:
            stage["first_changed_sample"]["first_token_ms"][1] += 1
    elif file == "comparisons.json.gz":
        row = data["short"]["0.31.0 full_state_window both True False"]
        stage = next(stage for stage in row["stages"] if stage["cause"] == "destination_waiting_queue")
        assert stage["fields"]["committed_prefill_tokens"] == [200, 232]
        if fault == "wrong queue control digest":
            assert stage["queue_control_output_sha256"] == row["output_sha256"]["178c225c8"][0]
            stage["queue_control_output_sha256"] = row["output_sha256"]["1fd677fe6"][0]
        elif fault == "missing queue control digest":
            del stage["queue_control_output_sha256"]
        elif fault == "wrong decode-cold output":
            assert stage["decode_cold_output"]["committed_prefill_tokens"] == 228
            stage["decode_cold_output"]["committed_prefill_tokens"] = 232
        else:
            del stage["decode_cold_output"]
    elif fault == "missing suite":
        del data["pd"]
    elif fault == "null suite":
        data["pd"] = None
    elif fault == "list suite":
        data["pd"] = []
    else:
        run = next(iter(data["pd"].values()))["4c830ee59"]
        if fault == "wrong digest":
            run["output_sha256"][0] = "0" * 64
        elif fault == "missing raw checksums":
            del run["raw_sha256"]
        elif fault == "missing host metrics":
            del run["host_metrics"]
        else:
            run["output_sha256"].pop()
    with gzip.open(path, "wt", compresslevel=1) as stream:
        json.dump(data, stream)
    manifest_path = copied / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["hashes"][file] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))

    result = verify_copy(copied)
    assert result.returncode == 1
    assert error in result.stderr


@pytest.mark.parametrize("filename", ["kimi.jsonl.gz", "short.json.gz"])
@pytest.mark.parametrize("edit", [False, True])
def test_recompressed_workload_matches_the_recorded_bytes(tmp_path, filename, edit):
    copied = tmp_path / "evidence"
    shutil.copytree(EVIDENCE, copied)
    path = copied / "inputs" / filename
    payload = gzip.decompress(path.read_bytes())
    if edit and filename == "kimi.jsonl.gz":
        changed = payload.replace(b'"output_length": 7', b'"output_length": 2', 1)
        assert changed != payload and len(changed) == len(payload)
        payload = changed
    elif edit:
        payload += b"\n"
    path.write_bytes(gzip.compress(payload, compresslevel=1, mtime=1))
    manifest_path = copied / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["hashes"]["inputs/" + filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))

    result = verify_copy(copied)
    if edit:
        assert result.returncode == 1
        assert "uncompressed workload digest differs" in result.stderr
    else:
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("prefix", "drop_rows", "count", "error"),
    [
        ("\u2003\r\n".encode(), 0, 32, None),
        (b" \t\r\n", 1, 32, "workload request count differs"),
        (b"\n", 0, 33, "workload request count differs"),
        (b"[]\n", 1, 32, "must be a JSON object"),
        (b"{\n", 1, 32, "invalid Mooncake request"),
        (b"\xff\n", 1, 32, "invalid Mooncake request"),
        (b"\x1c\n", 0, 32, "invalid Mooncake request"),
        (b'{"timestamp":NaN,"input_length":1,"output_length":7,"hash_ids":[0]}\n', 1, 32, "invalid Mooncake request"),
        (
            b'{"timestamp":Infinity,"input_length":1,"output_length":7,"hash_ids":[0]}\n',
            1,
            32,
            "invalid Mooncake request",
        ),
        (
            b'{"timestamp":-Infinity,"input_length":1,"output_length":7,"hash_ids":[0]}\n',
            1,
            32,
            "invalid Mooncake request",
        ),
        (b'{"timestamp":1e400}\n', 1, 32, "invalid Mooncake request"),
        (b'{"timestamp":' + b"9" * 400 + b"}\n", 1, 32, "invalid Mooncake request"),
        (b'{"timestamp":1e-400,"input_length":1,"output_length":7,"hash_ids":[0]}\n', 1, 32, None),
        (b" \n", 32, 0, "does not contain any Mooncake requests"),
    ],
)
def test_verify_counts_mooncake_json_records(tmp_path, prefix, drop_rows, count, error):
    copied = tmp_path / "evidence"
    shutil.copytree(EVIDENCE, copied)
    filename = "inputs/kimi.jsonl.gz"
    path = copied / filename
    rows = gzip.decompress(path.read_bytes()).splitlines(keepends=True)
    assert len(rows) == 32
    raw = prefix + b"".join(rows[drop_rows:]).rstrip(b"\n")
    path.write_bytes(gzip.compress(raw, mtime=0))
    manifest_path = copied / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["hashes"][filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest["traces"]["kimi"].update(requests=count, uncompressed_sha256=hashlib.sha256(raw).hexdigest())
    manifest_path.write_text(json.dumps(manifest))

    result = verify_copy(copied)
    if error:
        assert result.returncode == 1
        assert error in result.stderr
    else:
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("target", "other", "error"),
    [
        ("system_sha256", "kimi_config_sha256", "H200 system configuration differs"),
        ("kimi_config_sha256", "system_sha256", "Kimi architecture configuration differs"),
        ("system_file", "kimi_config", "H200 system configuration differs"),
        ("kimi_config", "system_file", "Kimi architecture configuration differs"),
    ],
)
def test_verify_checks_the_recorded_checkout_inputs(tmp_path, target, other, error):
    copied = tmp_path / "evidence"
    shutil.copytree(EVIDENCE, copied)
    manifest_path = copied / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    fixture = manifest["portable_forward_fixture"]
    fixture[target] = fixture[other]
    manifest_path.write_text(json.dumps(manifest))

    result = verify_copy(copied)
    assert result.returncode == 1
    assert error in result.stderr


def test_verify_copied_evidence_against_an_explicit_checkout(tmp_path):
    copied = tmp_path / "evidence"
    shutil.copytree(EVIDENCE, copied)
    result = subprocess.run(
        [sys.executable, copied / "replay.py", "verify", "--checkout", EVIDENCE.parents[2]],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_verify_standalone_export_with_repository_paths_from_checkout(tmp_path):
    copied = tmp_path / "benchmarks/evidence/grouped-pd-replay"
    shutil.copytree(EVIDENCE, copied)

    result = verify_copy(copied)
    assert result.returncode == 0, result.stderr
    assert "short: 288 verified inputs" in result.stdout


@pytest.mark.parametrize("fault", [None, "missing system", "changed Kimi"])
def test_verify_uses_the_enclosing_source_snapshot(tmp_path, fault):
    checkout = EVIDENCE.parents[2]
    copied = tmp_path / "benchmarks/evidence/grouped-pd-replay"
    shutil.copytree(EVIDENCE, copied)
    fixture = json.loads((copied / "manifest.json").read_bytes())["portable_forward_fixture"]
    for name in (fixture["system_file"], fixture["kimi_config"]):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(checkout / name, target)
    if fault == "missing system":
        (tmp_path / fixture["system_file"]).unlink()
    elif fault == "changed Kimi":
        (tmp_path / fixture["kimi_config"]).write_text("{}")

    result = subprocess.run(
        [sys.executable, copied / "replay.py", "verify"],
        cwd=checkout if fault else copied,
        capture_output=True,
        text=True,
    )
    if fault:
        assert result.returncode == 1
        error = "h200_sxm.yaml" if fault == "missing system" else "Kimi architecture configuration differs"
        assert error in result.stderr
    else:
        assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "fault",
    ["missing trace", "wrong path", "missing file and checksum", "wrong count", "missing raw checksum"],
)
def test_verify_requires_the_recorded_trace_and_request_count(tmp_path, fault):
    copied = tmp_path / "evidence"
    shutil.copytree(EVIDENCE, copied)
    manifest_path = copied / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    trace = manifest["traces"]["warm"]
    if fault == "missing trace":
        del manifest["traces"]["warm"]
    elif fault == "wrong path":
        trace["file"] = manifest["traces"]["cold"]["file"]
    elif fault == "missing file and checksum":
        (copied / trace["file"]).unlink()
        del manifest["hashes"][trace["file"]]
    elif fault == "wrong count":
        trace["requests"] -= 1
    else:
        del trace["uncompressed_sha256"]
    manifest_path.write_text(json.dumps(manifest))

    result = verify_copy(copied)
    assert result.returncode == 1
    assert "workload" in result.stderr


@pytest.mark.parametrize("filename", ["inputs/checkpoint.json", "inputs/forward-timings.json.gz"])
def test_verify_requires_the_packaged_replay_input(tmp_path, filename):
    copied = tmp_path / "evidence"
    shutil.copytree(EVIDENCE, copied)
    (copied / filename).unlink()
    manifest_path = copied / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    del manifest["hashes"][filename]
    manifest_path.write_text(json.dumps(manifest))

    result = verify_copy(copied)
    assert result.returncode == 1
    assert "missing workload file checksum" in result.stderr


@pytest.mark.parametrize("refresh_row_count", [False, True])
def test_verify_checks_the_number_of_archived_forward_timings(tmp_path, refresh_row_count):
    copied = tmp_path / "evidence"
    shutil.copytree(EVIDENCE, copied)
    filename = "inputs/forward-timings.json.gz"
    path = copied / filename
    timings = json.loads(gzip.decompress(path.read_bytes()))
    timings["rows"].pop()
    if refresh_row_count:
        timings["metadata"]["row_count"] = len(timings["rows"])
    path.write_bytes(gzip.compress(json.dumps(timings).encode(), mtime=0))
    manifest_path = copied / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["hashes"][filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))

    result = verify_copy(copied)
    assert result.returncode == 1
    assert "forward timing row count differs" in result.stderr


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("recompress", None),
        ("null row", "invalid archived forward timing record"),
        ("changed latency", "normalized forward timing data differs"),
        ("changed timing metadata", "normalized forward timing data differs"),
    ],
)
def test_verify_checks_the_normalized_forward_timing_data(tmp_path, change, error):
    copied = tmp_path / "evidence"
    shutil.copytree(EVIDENCE, copied)
    filename = "inputs/forward-timings.json.gz"
    path = copied / filename
    timings = json.loads(gzip.decompress(path.read_bytes()))
    if change == "null row":
        timings["rows"][-1] = None
    elif change == "changed latency":
        timings["rows"][0]["latency_ms"] += 1
    elif change == "changed timing metadata":
        timings["metadata"]["schema_version"] += 1
    path.write_bytes(gzip.compress(json.dumps(timings, indent=2).encode(), mtime=1))
    manifest_path = copied / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["hashes"][filename] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))

    result = verify_copy(copied)
    if error:
        assert result.returncode == 1
        assert error in result.stderr
    else:
        assert result.returncode == 0, result.stderr


def test_short_matrix_verifies_without_separate_cli_runs():
    result = subprocess.run([sys.executable, EVIDENCE / "replay.py", "verify"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "short: 288 verified inputs, 1 run(s) per case and source" in result.stdout


def test_long_admission_controls_reconstruct_measured_outputs():
    verifier = runpy.run_path(str(EVIDENCE / "replay.py"))
    read = verifier["read"]
    name = "tight-coarse-on-async"
    stages = read(EVIDENCE / "comparisons.json.gz")["pd"][name]["stages"]
    stage = next(stage for stage in stages if stage["cause"] == "destination_admission")
    predictions = read(EVIDENCE / "predictions.json.gz")["pd"]
    prior, scheduled = (predictions[source][name] for source in ("0b17c18d4", "b9aa0cc1e"))
    check = verifier["verify_admission_controls"]
    check(stage, prior, scheduled, name)
    with pytest.raises(ValueError, match="does not reproduce the source prediction"):
        check(stage, prior, prior, name)
    stage["control_masks"]["0"]["different_from_prior"]["committed_prefill_tokens"][0] += 1
    with pytest.raises(ValueError, match="admission control 0 differs"):
        check(stage, prior, scheduled, name)


@pytest.mark.parametrize(
    ("suite", "name", "stage_index", "fault"),
    [
        ("pd", "tight-coarse-on-async", 0, "missing"),
        ("pd", "tight-coarse-on-async", 0, "duplicate"),
        ("aggregate", "glm-0.31.0-coarse-off-async", 0, "incorrect cause"),
        ("short", "0.31.0 full_conv_ring neither True True", 1, "incorrect restoring mask"),
    ],
)
def test_recorded_stages_follow_adjacent_source_predictions(suite, name, stage_index, fault):
    verifier = runpy.run_path(str(EVIDENCE / "replay.py"))
    read = verifier["read"]
    inputs = (
        read(EVIDENCE / "inputs/short.json.gz")
        if suite == "short"
        else read(EVIDENCE / "inputs/configs.json.gz")[suite]
    )
    row = read(EVIDENCE / "comparisons.json.gz")[suite][name]
    predictions = read(EVIDENCE / "predictions.json.gz")[suite]
    masks = read(EVIDENCE / "manifest.json")["controls"]["admission-and-prefix"]["short_restoring_masks"]
    diagnostics = read(EVIDENCE / "controls/stage-diagnostics.json")["cases"][suite].get(name, {})
    check = verifier["verify_stages"]
    check(suite, name, inputs[name], row, predictions, masks, diagnostics)
    stages = row["stages"]
    if fault == "missing":
        stages.pop(stage_index)
    elif fault == "duplicate":
        stages.insert(stage_index, stages[stage_index])
    elif fault == "incorrect cause":
        stages[stage_index]["cause"] = "aggregate_prefix_and_admission"
    else:
        assert stages[stage_index]["restoring_mask"] == 1
        stages[stage_index]["restoring_mask"] = 5
    with pytest.raises(ValueError, match="stage attribution differs|restoring mask differs"):
        check(suite, name, inputs[name], row, predictions, masks, diagnostics)


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("raw_sha256", None, "invalid raw CLI checksums"),
        ("raw_sha256", "a" * 64, "invalid raw CLI checksums"),
        ("raw_sha256", ["a" * 64], "invalid raw CLI checksums"),
        ("raw_sha256", ["a" * 64, "A" * 64], "invalid raw CLI checksums"),
        ("raw_sha256", ["a" * 64, "g" * 64], "invalid raw CLI checksums"),
        ("raw_sha256", ["a" * 64, "a" * 63], "invalid raw CLI checksums"),
        ("raw_sha256", ["a" * 64, 1], "invalid raw CLI checksums"),
        ("host_metrics", None, "invalid CLI host metrics"),
        ("host_metrics", {}, "invalid CLI host metrics"),
        ("host_metrics", [{}], "invalid CLI host metrics"),
        ("host_metrics", [{}, {}], "missing CLI host metrics"),
        ("wall_time_ms", True, "invalid CLI host metric wall_time_ms"),
        ("wall_time_ms", "3", "invalid CLI host metric wall_time_ms"),
        ("wall_time_ms", float("inf"), "invalid CLI host metric wall_time_ms"),
        ("wall_time_ms", float("nan"), "invalid CLI host metric wall_time_ms"),
        ("wall_time_ms", 10**400, None),
    ],
)
def test_per_repeat_cli_measurements(field, value, error):
    verify_cli_run = runpy.run_path(str(EVIDENCE / "replay.py"))["verify_cli_run"]
    expected = ["b" * 64] * 2
    run = {
        "output_sha256": expected,
        "raw_sha256": ["a" * 64] * 2,
        "host_metrics": [
            {"processed_output_tokens_per_s": 1.5, "processed_tokens_per_s": 4.5, "wall_time_ms": 42} for _ in expected
        ],
    }
    if field == "wall_time_ms":
        run["host_metrics"][1][field] = value
    else:
        run[field] = value
    if error:
        with pytest.raises(ValueError, match=error):
            verify_cli_run(run, expected, "pd fixture")
    else:
        verify_cli_run(run, expected, "pd fixture")


@pytest.mark.parametrize("fault", ["missing revision", "missing build", "invalid digest", "wrong commit"])
def test_verify_requires_the_native_build_that_produced_every_matrix_source(tmp_path, fault):
    copied = tmp_path / "evidence"
    shutil.copytree(EVIDENCE, copied)
    path = copied / "manifest.json"
    manifest = json.loads(path.read_text())
    source = "2b0cf36cf"
    if fault == "missing revision":
        del manifest["revisions"][source]
    elif fault == "missing build":
        del manifest["native_builds"][source]
    elif fault == "invalid digest":
        manifest["native_builds"][source]["native_sha256"] = "not a digest"
    else:
        manifest["native_builds"][source]["source"] = manifest["implementation"]
    path.write_text(json.dumps(manifest))
    result = verify_copy(copied)
    assert result.returncode == 1
    assert "invalid revision or native build for short 2b0cf36cf" in result.stderr


def test_diagnostic_run_receipt_reconstructs_staged_and_unstaged_sources(tmp_path, monkeypatch):
    runtime = pytest.importorskip("aisim._runtime")
    checkout = tmp_path / "checkout"
    package = checkout / "python/aisim/src/aisim"
    package.mkdir(parents=True)
    shutil.copyfile(EVIDENCE.parents[2] / "python/aisim/src/aisim/__init__.py", package / "__init__.py")
    native = Path(runtime.__file__)
    shutil.copyfile(native, package / native.name)
    monkeypatch.setenv("PYTHONPATH", str(package.parent))
    payload = package / "diagnostic.bin"
    payload.write_bytes(b"\x00original\r\n")

    def git(*args, **kwargs):
        return subprocess.run(["git", "-C", checkout, *args], check=True, capture_output=True, **kwargs)

    git("init", "-q")
    (checkout / ".gitignore").write_text("__pycache__/\n")
    git("add", ".gitignore", "python/aisim/src/aisim")
    git(
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        "baseline",
    )
    name = next(iter(runpy.run_path(EVIDENCE / "replay.py")["read"](EVIDENCE / "inputs/short.json.gz")))

    def run(label):
        out = tmp_path / label
        subprocess.run(
            [
                sys.executable,
                EVIDENCE / "replay.py",
                "run",
                "--checkout",
                checkout,
                "--out",
                out,
                "--suite",
                "short",
                "--case",
                name,
            ],
            check=True,
            capture_output=True,
        )
        return json.loads((out / "receipt.json").read_bytes())

    monkeypatch.setenv("AICONFIGURATOR_SYSTEMS_PATH", str(tmp_path / "unrelated-systems"))
    clean = run("clean")
    assert clean["replay_environment"]["AICONFIGURATOR_SYSTEMS_PATH"] == str(package.parent / "aisim_core/systems")
    assert clean["source_changes"] == "" and clean["untracked_sha256"] == {}
    untracked = package / "plugin.py"
    untracked.write_bytes(b"setting = 3\n")
    source_link = package / "plugin_alias.py"
    source_link.symlink_to(untracked.name)
    extra = package / "control.py"
    extra.write_bytes(b"setting = 1\r\n")
    git("add", str(extra))
    payload.write_bytes(b"\x00changed\xfe\r\n")
    diagnostic = run("diagnostic")
    assert diagnostic["untracked_sha256"] == {
        path.relative_to(checkout).as_posix(): hashlib.sha256(untracked.read_bytes()).hexdigest()
        for path in (untracked, source_link)
    }
    patch = diagnostic["source_changes"].encode("utf-8", "surrogateescape")
    git("apply", "--reverse", "-", input=patch)
    assert not extra.exists() and payload.read_bytes() == b"\x00original\r\n"
    git("apply", "-", input=patch)
    assert extra.read_bytes() == b"setting = 1\r\n" and payload.read_bytes() == b"\x00changed\xfe\r\n"
