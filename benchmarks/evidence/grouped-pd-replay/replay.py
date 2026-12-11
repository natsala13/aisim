# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay the archived grouped-cache fixtures against a source checkout."""

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
TRACE_NAMES = ("warm", "cold", "kimi")
WALL = {"wall_time_ms", "processed_tokens_per_s", "processed_output_tokens_per_s"}
STAGE_SOURCES = {
    "aggregate": ("48d70f8ce", "366606e69", "178c225c8", "1fd677fe6", "4c830ee59", "3a7498c97"),
    "pd": ("da8b34af7", "0b17c18d4", "b9aa0cc1e", "178c225c8", "1fd677fe6", "4c830ee59", "3a7498c97"),
    "short": ("da8b34af7", "0b17c18d4", "b9aa0cc1e", "2b0cf36cf", "178c225c8", "1fd677fe6", "4c830ee59", "3a7498c97"),
}


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def stable(report, checkpoint):
    result = {k: v for k, v in report.items() if k not in WALL | {"per_request", "request_records"}}
    # CLI reports retain the path used to select the synthetic model in provenance.
    for binding in result.get("prediction_provenance", {}).values():
        if isinstance(binding, dict) and binding.get("data_identity", {}).get("model") == str(checkpoint):
            binding["data_identity"]["model"] = "@checkpoint"
    return result


def verify_checkout_inputs(checkout, fixture):
    system = "python/aisim/src/aisim_core/systems/h200_sxm.yaml"
    kimi = "python/aisim/src/aisim_core/model_configs/moonshotai--Kimi-K3_config.json"
    for path, field, checksum, name in (
        (system, "system_file", "system_sha256", "H200 system configuration"),
        (kimi, "kimi_config", "kimi_config_sha256", "Kimi architecture configuration"),
    ):
        if fixture.get(field) != path or hashlib.sha256((checkout / path).read_bytes()).hexdigest() != fixture.get(
            checksum
        ):
            raise ValueError(f"{name} differs from the archived input")


def read_forward_timings(fixture):
    timings = read(HERE / "inputs/forward-timings.json.gz")
    rows = timings["rows"]
    counts = (timings["metadata"].get("row_count"), fixture.get("rows_per_version"))
    if not isinstance(rows, list) or any(type(count) is not int or count != len(rows) for count in counts):
        raise ValueError("forward timing row count differs from the recorded fixture")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("invalid archived forward timing record")
    if digest(timings) != fixture.get("normalized_timing_sha256"):
        raise ValueError("normalized forward timing data differs from the archived tables")
    return timings


def prepare(root, checkout):
    import pyarrow as pa
    import pyarrow.parquet as pq

    fixture = read(HERE / "manifest.json")["portable_forward_fixture"]
    verify_checkout_inputs(checkout, fixture)
    root.mkdir(parents=True, exist_ok=True)
    for name in TRACE_NAMES:
        with gzip.open(HERE / f"inputs/{name}.jsonl.gz", "rb") as src, (root / f"{name}.jsonl").open("wb") as dst:
            shutil.copyfileobj(src, dst)
    checkpoint = root / "checkpoint"
    checkpoint.mkdir(exist_ok=True)
    shutil.copyfile(HERE / "inputs/checkpoint.json", checkpoint / "config.json")
    system = root / "systems"
    system.mkdir(exist_ok=True)
    shutil.copyfile(checkout / fixture["system_file"], system / "h200_sxm.yaml")
    timings = read_forward_timings(fixture)
    for version in ("0.31.0", "0.32.0", "0.33.0"):
        folder = system / "data/h200_sxm/vllm" / version
        folder.mkdir(parents=True, exist_ok=True)
        rows = [dict(row, backend_version=version, model_path=str(checkpoint)) for row in timings["rows"]]
        table = folder / "fpm_forward_perf.parquet"
        pq.write_table(pa.Table.from_pylist(rows), table)
        metadata = dict(
            timings["metadata"], backend_version=version, parquet_sha256=hashlib.sha256(table.read_bytes()).hexdigest()
        )
        table.with_suffix(".metadata.json").write_text(json.dumps(metadata))


def substitute(value, root):
    if isinstance(value, dict):
        return {k: substitute(v, root) for k, v in value.items()}
    if isinstance(value, list):
        return [substitute(v, root) for v in value]
    if isinstance(value, str) and value.startswith("@"):
        return str(root / value[1:])
    return value


def differences(before, after):
    if before.keys() != after.keys():
        raise ValueError("different metric names in the two predictions")
    return {key: [before[key], after[key]] for key in sorted(before) if before[key] != after[key]}


def run(args):
    from aisim import _runtime

    checkout = args.checkout.resolve()
    source = checkout / "python/aisim/src"
    if not Path(_runtime.__file__).resolve().is_relative_to(source):
        raise ValueError(f"build the selected checkout first and set PYTHONPATH={source}")
    work = args.out.resolve()
    work.mkdir(parents=True, exist_ok=False)
    inputs = work / "inputs"
    configs = read(HERE / "inputs/configs.json.gz")
    configs["short"] = read(HERE / "inputs/short.json.gz")
    if args.suite != "short":
        prepare(inputs, checkout)
    settings = dict(
        PYTHONPATH=str(source),
        HF_HUB_OFFLINE="1",
        AISIM_DATA_OFFLINE="1",
        AIC_ALLOW_UNLISTED_VERSIONS="1",
        AISIM_DATA_CACHE=str(work / "empty-cache"),
        AICONFIGURATOR_SYSTEMS_PATH=str(source / "aisim_core/systems"),
    )
    env = {**os.environ, **settings}
    env.pop("AISIM_OP_LATENCY_LOCAL", None)
    cases = configs[args.suite]
    if args.control and args.suite != "short":
        raise ValueError("request controls require the short suite")
    if args.case:
        cases = {name: cases[name] for name in args.case}
    expected = read(HERE / "predictions.json.gz")[args.suite][args.expect] if args.expect else None
    summaries = {}
    native = Path(_runtime.__file__).resolve()
    untracked = subprocess.check_output(["git", "-C", checkout, "ls-files", "--others", "--exclude-standard", "-z"])
    untracked_hashes = {}
    for path in filter(None, os.fsdecode(untracked).split("\0")):
        entry = checkout / path
        if not entry.is_file():
            raise ValueError(f"cannot hash untracked checkout input {path!r}")
        with entry.open("rb") as handle:
            untracked_hashes[path] = hashlib.file_digest(handle, "sha256").hexdigest()
    receipt = {
        "untracked_sha256": untracked_hashes,
        "checkout": subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip(),
        "tree": subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD^{tree}"], text=True).strip(),
        "native_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
        "python": sys.version.split()[0],
        "source_changes": subprocess.check_output(
            [
                "git",
                "-C",
                checkout,
                "diff",
                "--binary",
                "--full-index",
                "--no-ext-diff",
                "--no-textconv",
                "--no-color",
                "--no-renames",
                "--src-prefix=a/",
                "--dst-prefix=b/",
                "HEAD",
                "--",
            ]
        ).decode("utf-8", "surrogateescape"),
        "control": args.control,
        "replay_environment": {**settings, "AISIM_OP_LATENCY_LOCAL": None},
        "control_environment": {
            k: os.environ[k]
            for k in ("AISIM_DIAGNOSTIC_REVERT", "AISIM_DIAGNOSTIC_DROP_WINDOW_HITS")
            if k in os.environ
        },
        "cases": {},
    }
    for name, config in cases.items():
        reports = []
        if args.suite == "short":
            ranks = config["spec"]["engine"]
            if args.control == "decode-cold":
                ranks["decode"]["rank"]["enable_prefix_caching"] = False
                ranks["decode"]["rank"].pop("prefix_match_unit", None)
            if args.control == "zero-decode-prefill":
                timing = ranks["decode"]["rank"]["timing_model"]
                if timing["type"] != "fixed":
                    raise ValueError("zero-decode-prefill requires a fixed decode timing model")
                timing["prefill_ms"] = 0
            if args.control == "full-prompt":
                for role in ("prefill", "decode"):
                    ranks[role]["rank"]["kv_transfer_timing_mode"] = "full_prompt"
            with patch.dict(os.environ, env, clear=True):
                result = json.loads(_runtime.run_replay_json(json.dumps(config)))
            reports.append(stable(result, inputs / "checkpoint"))
        else:
            config_path = work / f"{name}.json"
            config_path.write_text(json.dumps(substitute(config, inputs)))
            for repeat in (1, 2):
                out = work / f"{name}-{repeat}"
                with (work / f"{name}-{repeat}.log").open("w") as log:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "aisim",
                            "predict",
                            "--stack",
                            "engine",
                            "-c",
                            config_path,
                            "--output-dir",
                            out,
                        ],
                        cwd=work,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                reports.append(stable(read(out / "prediction.json"), inputs / "checkpoint"))
        if any(result != reports[0] for result in reports):
            raise ValueError(f"repeated predictions differ for {name}")
        if expected is not None and reports[0] != expected[name]:
            raise ValueError(f"{name} differs from {args.expect}: {differences(expected[name], reports[0])}")
        receipt["cases"][name] = {"input_sha256": digest(config), "output_sha256": [digest(item) for item in reports]}
        summaries[name] = reports[0]
        print(name, digest(reports[0]), flush=True)
    (work / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (work / "predictions.json").write_text(json.dumps(summaries, sort_keys=True, allow_nan=False) + "\n")


def compare(args):
    before, after = read(args.before), read(args.after)
    if before.keys() != after.keys():
        raise ValueError("comparison inputs contain different cases")
    changes = {name: differences(before[name], after[name]) for name in sorted(before)}
    args.out.write_text(json.dumps(changes, indent=2, allow_nan=False) + "\n")
    print(f"{sum(bool(row) for row in changes.values())} of {len(changes)} cases changed")


def verify_cli_run(run, expected, case):
    if not isinstance(run, dict) or run.get("output_sha256") != expected:
        raise ValueError(f"CLI output digests differ for {case}")
    checksums = run.get("raw_sha256")
    if (
        not isinstance(checksums, list)
        or len(checksums) != len(expected)
        or not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in checksums)
    ):
        raise ValueError(f"invalid raw CLI checksums for {case}")
    metrics = run.get("host_metrics")
    if not isinstance(metrics, list) or len(metrics) != len(expected):
        raise ValueError(f"invalid CLI host metrics for {case}")
    for sample in metrics:
        if not isinstance(sample, dict) or not WALL.issubset(sample):
            raise ValueError(f"missing CLI host metrics for {case}")
        for key in WALL:
            value = sample[key]
            if type(value) is not int and not (isinstance(value, float) and math.isfinite(value)):
                raise ValueError(f"invalid CLI host metric {key} for {case}")


def verify_admission_controls(stage, prior, scheduled, name):
    controls = stage["control_masks"]
    for mask, control in controls.items():
        changes = control["different_from_prior"]
        report = prior | {field: pair[1] for field, pair in changes.items()}
        if digest(differences(prior, report)) != digest(changes) or digest(report) != control["output_sha256"]:
            raise ValueError(f"admission control {mask} differs for pd {name}")
    zero = controls["0"]["output_sha256"]
    restored = controls[str(stage["restoring_mask"])]["output_sha256"]
    if zero != digest(scheduled) or restored != digest(prior):
        raise ValueError(f"admission control does not reproduce the source prediction for pd {name}")


def verify_stages(suite, name, payload, row, predictions, short_masks, diagnostic_hashes):
    sources = STAGE_SOURCES[suite]
    if suite == "aggregate":
        warm = payload["engine"]["workers"]["aggregated"]["kv_cache"]["prefix_caching"]
        first = "aggregate_prefix_and_admission" if warm else "aggregate_sequence_admission"
        causes = (first, "input_prefix_reuse", None, None, None)
    elif suite == "pd":
        causes = ("input_prefix_reuse", "destination_admission", "destination_window", None, None, None)
    else:
        groups = payload["spec"]["engine"]["decode"]["rank"]["kv_cache_groups"]
        recurrent = any(group["kind"] == "state" and group["prefix_cacheable"] for group in groups)
        if row.get("cacheable_mamba") is not recurrent:
            raise ValueError(f"cacheable Mamba state differs for {suite} {name}")
        causes = (
            "complete_local_transfer" if recurrent else "decode_final_prompt_token",
            "usable_destination_prefix" if short_masks.get(name) == 4 else "destination_admission",
            "resident_recurrent_state",
            "destination_window",
            "destination_waiting_queue",
            None,
            "decode_handoff_prefill_time",
        )

    stages = row.get("stages")
    error = f"stage attribution differs for {suite} {name}"
    if not isinstance(stages, list):
        raise ValueError(error)
    index = 0
    for before, after, cause in zip(sources[:-1], sources[1:], causes, strict=True):
        fields = differences(predictions[before][name], predictions[after][name])
        mask_stage = suite == "short" and after == "b9aa0cc1e"
        if mask_stage and bool(fields) != (name in short_masks):
            raise ValueError(f"restoring mask inventory differs for {suite} {name}")
        if not fields:
            continue
        if cause is None or index >= len(stages) or not isinstance(stages[index], dict):
            raise ValueError(error)
        stage = stages[index]
        if stage.get("cause") != cause or digest(stage.get("fields")) != digest(fields):
            raise ValueError(error)
        if mask_stage and (
            type(stage.get("restoring_mask")) is not int or stage["restoring_mask"] != short_masks[name]
        ):
            raise ValueError(f"restoring mask differs for {suite} {name}")
        if cause == "destination_waiting_queue" and stage.get("queue_control_output_sha256") != digest(
            predictions[before][name]
        ):
            raise ValueError(f"queue control output digest differs for {suite} {name}")
        if cause == "decode_handoff_prefill_time" and stage.get("zero_price_control_output_sha256") != digest(
            predictions[before][name]
        ):
            raise ValueError(f"decode prefill timing control differs for {suite} {name}")
        details = {key: value for key, value in stage.items() if key not in {"cause", "fields"}}
        if (digest(details) if details else None) != diagnostic_hashes.get(cause):
            raise ValueError(f"diagnostic evidence differs for {suite} {name} {cause}")
        if suite == "pd" and cause == "destination_admission":
            verify_admission_controls(stage, predictions[before][name], predictions[after][name], name)
        index += 1
    if index != len(stages) or diagnostic_hashes.keys() - {stage["cause"] for stage in stages}:
        raise ValueError(error)


def finite_json_number(token):
    number = float(token)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON number {token}")
    return number


def verify_workload_inputs(manifest):
    traces = manifest.get("traces")
    if not isinstance(traces, dict) or traces.keys() != set(TRACE_NAMES):
        raise ValueError("workload trace inventory differs")
    files = ["checkpoint.json", "configs.json.gz", "forward-timings.json.gz", "short.json.gz"]
    files.extend(f"{name}.jsonl.gz" for name in TRACE_NAMES)
    for filename in files:
        if f"inputs/{filename}" not in manifest["hashes"]:
            raise ValueError(f"missing workload file checksum for {filename}")

    for name, trace in traces.items():
        filename = f"inputs/{name}.jsonl.gz"
        if not isinstance(trace, dict) or trace.get("file") != filename:
            raise ValueError(f"workload trace file differs for {name}")
        checksum = hashlib.sha256()
        requests = 0
        with gzip.open(HERE / filename, "rb") as stream:
            for number, raw in enumerate(stream, start=1):
                checksum.update(raw)
                try:
                    line = raw.decode("utf-8")
                    # Rust's Unicode whitespace rule retains the ASCII information separators.
                    if not line.strip() and not any("\x1c" <= char <= "\x1f" for char in line):
                        continue
                    row = json.loads(
                        line,
                        parse_int=finite_json_number,
                        parse_float=finite_json_number,
                        parse_constant=finite_json_number,
                    )
                except ValueError as exc:
                    raise ValueError(f"invalid Mooncake request in {filename} at line {number}: {exc}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"Mooncake request in {filename} at line {number} must be a JSON object")
                requests += 1
        if checksum.hexdigest() != trace.get("uncompressed_sha256"):
            raise ValueError(f"uncompressed workload digest differs for {name}")
        if not requests:
            raise ValueError(f"{filename} does not contain any Mooncake requests")
        if type(trace.get("requests")) is not int or trace["requests"] != requests:
            raise ValueError(f"workload request count differs for {name}")

    with gzip.open(HERE / "inputs/short.json.gz", "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest.get("native_short_input_sha256"):
            raise ValueError("uncompressed workload digest differs for the short inputs")
    read_forward_timings(manifest["portable_forward_fixture"])


def verify(args):
    manifest = read(HERE / "manifest.json")
    for name, expected in manifest["hashes"].items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"file digest differs for {name}")
    verify_workload_inputs(manifest)
    verify_checkout_inputs(args.checkout, manifest["portable_forward_fixture"])
    results = read(HERE / "predictions.json.gz")
    comparisons = read(HERE / "comparisons.json.gz")
    diagnostics = read(HERE / "controls/stage-diagnostics.json")["cases"]
    runs = read(HERE / "cli-runs.json.gz")
    inputs = read(HERE / "inputs/configs.json.gz")
    inputs["short"] = read(HERE / "inputs/short.json.gz")
    suites = manifest["matrices"].keys()
    if (
        STAGE_SOURCES.keys() != suites
        or inputs.keys() != suites
        or comparisons.keys() != suites
        or diagnostics.keys() != suites
        or results.keys() != suites
        or runs.keys() != suites - {"short"}
    ):
        raise ValueError("matrix suites differ between the manifest, inputs and results")
    current = manifest["implementation"][:9]
    short_masks = manifest["controls"]["admission-and-prefix"]["short_restoring_masks"]
    if not short_masks.keys() <= inputs["short"].keys():
        raise ValueError("unknown short restoring mask case")
    for suite, cases in inputs.items():
        matrix = manifest["matrices"][suite]
        if (
            len(cases) != matrix["cases"]
            or cases.keys() != comparisons[suite].keys()
            or diagnostics[suite].keys() - cases.keys()
        ):
            raise ValueError(f"inconsistent {suite} inventory")
        sources = set(matrix["sources"])
        if len(sources) != len(matrix["sources"]) or sources != results[suite].keys():
            raise ValueError(f"prediction sources differ for {suite}")
        for source in sources:
            revision = manifest["revisions"].get(source, {})
            build = manifest["native_builds"].get(source, {})
            if (
                re.fullmatch(r"[0-9a-f]{40}", revision.get("commit", "")) is None
                or not revision["commit"].startswith(source)
                or re.fullmatch(r"[0-9a-f]{40}", revision.get("tree", "")) is None
                or build.get("source") != revision["commit"]
                or re.fullmatch(r"[0-9a-f]{64}", build.get("native_sha256", "")) is None
            ):
                raise ValueError(f"invalid revision or native build for {suite} {source}")
        expected_sources = STAGE_SOURCES[suite]
        references = (
            {"different_from_base": expected_sources[0], "different_from_archived": expected_sources[1]}
            if suite == "aggregate"
            else {"different_from_archived": expected_sources[0], "different_from_reviewed": "178c225c8"}
        )
        if (
            tuple(matrix["sources"]) != expected_sources
            or current != expected_sources[-1]
            or matrix["comparisons"] != references
        ):
            raise ValueError(f"stage source sequence or references differ for {suite}")
        for revision, predictions in results[suite].items():
            if predictions.keys() != cases.keys():
                raise ValueError(f"prediction cases differ for {suite} {revision}")
        cli = runs.get(suite)
        if suite != "short" and (not isinstance(cli, dict) or cli.keys() != cases.keys()):
            raise ValueError(f"CLI cases differ for {suite}")
        for name, payload in cases.items():
            row = comparisons[suite][name]
            if digest(payload) != row["input_sha256"]:
                raise ValueError(f"input digest differs for {name}")
            if row["output_sha256"].keys() != sources:
                raise ValueError(f"comparison sources differ for {suite} {name}")
            if suite != "short" and cli[name].keys() != sources:
                raise ValueError(f"CLI sources differ for {suite} {name}")
            for revision, predictions in results[suite].items():
                expected = [digest(predictions[name])] * matrix["repeats"]
                if row["output_sha256"][revision] != expected:
                    raise ValueError(f"output digest differs for {suite} {revision} {name}")
                if suite != "short":
                    verify_cli_run(cli[name][revision], expected, f"{suite} {revision} {name}")
            verify_stages(suite, name, payload, row, results[suite], short_masks, diagnostics[suite].get(name, {}))
            for reference, revision in matrix["comparisons"].items():
                fields = differences(results[suite][revision][name], results[suite][current][name])
                if digest(fields) != digest(row[reference]):
                    raise ValueError(f"field values differ for {suite} {reference} {name}")
        print(f"{suite}: {len(cases)} verified inputs, {matrix['repeats']} run(s) per case and source")


def main():
    checkout = HERE.parent.parent.parent
    if checkout / "benchmarks/evidence/grouped-pd-replay" != HERE or not (checkout / "python/aisim").is_dir():
        checkout = Path.cwd()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("verify", help="check the committed file, input, output and field-level comparisons")
    check.set_defaults(function=verify)
    check.add_argument(
        "--checkout",
        type=Path,
        default=checkout,
        help="checkout supplying the recorded H200 and Kimi inputs for a copied benchmark",
    )
    execute = commands.add_parser("run", help="run a matrix using this interpreter's selected native extension")
    execute.set_defaults(function=run)
    execute.add_argument("--checkout", required=True, type=Path)
    execute.add_argument("--suite", choices=["pd", "aggregate", "short"], required=True)
    execute.add_argument("--out", required=True, type=Path, help="new output directory")
    execute.add_argument("--case", action="append", help="run only this matrix key (repeatable)")
    execute.add_argument("--expect", help="check every retained result against this revision key in manifest.json")
    execute.add_argument(
        "--control", choices=["decode-cold", "full-prompt", "zero-decode-prefill"], help="alter only this input setting"
    )
    diff = commands.add_parser("compare", help="emit every changed field and its before/after values")
    diff.set_defaults(function=compare)
    diff.add_argument("before", type=Path)
    diff.add_argument("after", type=Path)
    diff.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
