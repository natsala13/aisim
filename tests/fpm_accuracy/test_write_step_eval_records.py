# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Step eval records: C1 per-case Parquet, C3 inputs, C6 exclusions and the written record."""

import gzip
import hashlib
import json
from pathlib import Path

import pytest

# The Pages job installs no AISim package; these tests need the native runtime's data layer.
pq = pytest.importorskip("pyarrow.parquet")
writer = pytest.importorskip("scripts.fpm_accuracy.write_step_eval_records")
eval_data = pytest.importorskip("aisim_core.data.eval")
load_record, is_diagnostic, DIAGNOSTIC_ASSUMPTION = (
    eval_data.load_record,
    eval_data.is_diagnostic,
    eval_data.DIAGNOSTIC_ASSUMPTION,
)
scorer = pytest.importorskip("scripts.fpm_accuracy.score_sglang_steps")
systems = pytest.importorskip("aisim_core.data.systems")

SHA = "ab" * 20
PIN = json.dumps({"repo_id": "ai-dynamo/aisim-data", "revision": SHA}, indent=2).encode() + b"\n"


def row(index, phase, measured, predicted, status="scored", reason=None, level="forward", accept=None):
    return {
        "case_id": f"cell:s7:c8:i{index}:{phase}",
        "index": index,
        "level": level,
        "phase": phase,
        "kind": "decode" if phase in ("verify", "draft", "draft_extend") else phase,
        "batch_size": 4,
        "num_tokens": 16,
        "context_len": 4000,
        "lanes": 8,
        "seed": 7,
        "window": "profiling",
        "verify_width": 4,
        "accept_length": accept,
        "measured_ms": measured,
        "predicted_ms": predicted,
        "status": status,
        "reason": reason,
    }


ROWS = [
    row(0, "verify", 7.0, 7.5, accept=2.3),
    row(0, "draft", 2.0, 1.9, accept=2.3),
    row(0, "draft_extend", 0.5, None, status="unavailable", reason="prediction_unsupported:mtp_phase_breakdown"),
    row(1, "prefill", 50.0, None, status="unavailable", reason="ValueError: no silicon data"),
    row(1, "verify", None, None, status="invalid", reason="no target_verify device time"),
    row(2, "prefill", 40.0, 44.0, status="scored"),
    row(3, "prefill", 41.0, None, status="dropped", reason="shifted"),
    row(9, "decode", 10.0, 10.0, level="iteration"),
]

MANIFEST = {
    "schema_version": "aisim-artifact-manifest/v1",
    "category": "fpm",
    "purpose": "execution-profile",
    "configuration_id": "cfg-" + "1" * 64,
    "identity": {
        "hardware": "h200_sxm",
        "framework": "sglang",
        "framework_version": "0.5.23",
        "operation_family": None,
        "model": "Qwen/Qwen3.8-Flash-Next-FP8",
        "effective_settings": {"speculative_algorithm": "NEXTN", "speculative_num_steps": 3},
        "unresolved_identity": None,
        "parallelism": {"aggregated": {"tp": 2, "ep": 2}},
        "deployment": "aggregated",
        "offload_mode": "off",
    },
    "artifacts": [
        {
            "artifact_id": "step-capture/seed7/c8/profiling.jsonl.gz",
            "path": "data/fpm/m/step-capture/seed7/c8/profiling.jsonl.gz",
            "role": "step-capture",
            "format": "jsonl.gz",
            "schema": "aisim_core.fpm_hooks.record",
            "sha256": "2" * 64,
            "bytes": 10,
            "rows": 3,
        }
    ],
}
RESULT = {
    "schema": scorer.SCHEMA,
    "label": "cell",
    "seeds": [7],
    "window": "profiling",
    "gates_percent": {"prefill": 10.0},
    "inputs": {
        "shards": {"step-capture/seed7/c8/profiling.jsonl.gz": "2" * 64},
        "timing_config": {
            "nextn": 3,
            "systems_paths": ["/here"],
            "system": "h200_sxm",
            "tp": 2,
            "moe_tp_size": 1,
            "moe_ep_size": 2,
            "estimation_mode": "op_level",
            "fallback_policy": "deny",
        },
        "phase_ops": {},
        "system_spec_sha256": "3" * 64,  # the digest of KWARGS["spec_sha256"]: the scorer resolved the supplied spec
    },
    "outputs": {"pairs_sha256": "4" * 64},
}
KWARGS = {
    "dataset_revision": SHA,
    "code_version": SHA,
    "op_latency_pin_bytes": PIN,
    "spec_sha256": "3" * 64,
    "evaluator_revision": SHA,
    "producer_name": "test-producer",
}


def test_cases_keep_c3_inputs_and_report_every_exclusion_and_drop():
    truth, per_case, exclusions, drops = writer.build_cases(ROWS)
    assert [t[0].split(":")[-1] for t in truth] == ["verify", "draft", "draft_extend", "prefill", "prefill"]
    assert truth[0][1] == {
        "phase": "verify",
        "batch_size": 4,
        "num_tokens": 16,
        "context_len": 4000,
        "lanes": 8,
        "num_draft_tokens": 4,
        "accept_len": 2.3,
    }
    assert [p for _, p in per_case] == [7.5, 1.9, None, None, 44.0]
    assert {e.case_id.split(":")[-2:][0]: e.reason for e in exclusions} == {
        "i0": "prediction_unsupported:mtp_phase_breakdown",
        "i1": "prediction_error:ValueError: no silicon data",
    }
    # the iteration row is not a forward pass
    assert drops == {"invalid: no target_verify device time": 1, "dropped: shifted": 1}


def test_the_record_is_written_with_a_per_case_parquet_that_matches_the_truth_table(tmp_path):
    record, sidecars = writer.build_record(
        ROWS,
        RESULT,
        MANIFEST,
        dataset_revision=SHA,
        code_version=SHA,
        op_latency_pin_bytes=PIN,
        spec_sha256="3" * 64,
        evaluator_revision=SHA,
        producer_name="test-producer",
        work=tmp_path / "work",
        created_at="2026-12-01T00:00:00Z",
        pairs_sha256="4" * 64,
        notes=[("draft_decode_qsa_pricing", "priced from target QSA rows")],
    )
    assert record.prediction.code_path == "op_model_step" and record.prediction.code_version == SHA
    assert record.prediction.data_pins == {
        "op": hashlib.sha256(PIN).hexdigest(),
        "timing_config": writer.timing_config_pin(RESULT["inputs"]["timing_config"]),
        "phase_ops": writer._digest({}),
    }
    assert record.producer.name == "test-producer"
    assert (record.results.n_total, record.results.n_scored) == (5, 3)
    assert [e.reason for e in record.results.exclusions][0].startswith("prediction_")
    assumptions = {a.name: a for a in record.assumptions}
    assert assumptions["truth_drops"].value == {"invalid: no target_verify device time": 1, "dropped: shifted": 1}
    assert assumptions["draft_decode_qsa_pricing"].status == "estimated"
    root = tmp_path / "eval-root"
    path = writer.write_record(root, record, sidecars=sidecars)
    loaded = load_record(path)
    assert loaded == record
    assert (
        path.parent.relative_to(root).parts[0] == "eval" and path.parent.name == "ep2-tp2"
    )  # the dimensions are sorted by name
    per_case = path.parent / record.findings[0].path
    table = pq.read_table(per_case)
    assert table.column_names == list(writer.PER_CASE_COLUMNS)
    truth_path = path.parent / next(a for a in record.truth.artifacts if a.role == "truth-table").path
    assert set(table.column("case_id").to_pylist()) == set(pq.read_table(truth_path).column("case_id").to_pylist())


def test_the_op_data_pin_is_the_hash_of_the_pin_file_and_needs_a_full_commit():
    pin, revision = writer.op_latency_pin(PIN)
    assert (pin, revision) == (hashlib.sha256(PIN).hexdigest(), SHA)
    with pytest.raises(ValueError, match="40-hex"):
        writer.op_latency_pin(b'{"repo_id": "r", "revision": "364147cc"}')
    other = PIN.replace(b"ab", b"cd")
    assert writer.op_latency_pin(other)[0] != pin


def test_pairs_round_trip(tmp_path):
    path = tmp_path / "pairs.jsonl.gz"
    with gzip.open(path, "wt") as stream:
        for item in ROWS:
            stream.write(json.dumps(item) + "\n")
    assert writer.read_pairs(path) == ROWS


def test_only_held_out_results_with_matching_rows_become_records(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    with pytest.raises(ValueError, match="held-out"):
        writer.build_record(ROWS, {**RESULT, "seeds": [42]}, MANIFEST, **kwargs)
    with pytest.raises(ValueError, match="held-out"):
        writer.build_record(ROWS, {**RESULT, "window": "warmup"}, MANIFEST, **kwargs)
    with pytest.raises(ValueError, match="do not belong"):
        writer.build_record(ROWS, {**RESULT, "label": "other"}, MANIFEST, **kwargs)
    shard42 = "step-capture/seed42/c8/profiling.jsonl.gz"
    manifest42 = {**MANIFEST, "artifacts": [{**MANIFEST["artifacts"][0], "artifact_id": shard42}]}
    diagnostic = {**RESULT, "seeds": [42], "inputs": {**RESULT["inputs"], "shards": {shard42: "2" * 64}}}
    rows = [{**r, "seed": 42, "case_id": r["case_id"].replace(":s7:", ":s42:")} for r in ROWS]
    record, _ = writer.build_record(rows, diagnostic, manifest42, allow_diagnostic=True, **kwargs)
    assert {a.name: a.value for a in record.assumptions}["seed"] == [42]
    assert is_diagnostic(record)  # a reader that shows one accuracy per cell can tell it from the held-out score
    held_out, _ = writer.build_record(ROWS, RESULT, MANIFEST, **kwargs)
    assert not is_diagnostic(held_out) and DIAGNOSTIC_ASSUMPTION not in {a.name for a in held_out.assumptions}
    forced, _ = writer.build_record(ROWS, RESULT, MANIFEST, allow_diagnostic=True, **kwargs)
    assert not is_diagnostic(forced)  # the flag allows a diagnostic record; a held-out result is not made one by it
    warmup_shard = "step-capture/seed7/c8/warmup.jsonl.gz"  # the held-out seed, but the warm-up window
    warmup_manifest = {**MANIFEST, "artifacts": [{**MANIFEST["artifacts"][0], "artifact_id": warmup_shard}]}
    warmup = {**RESULT, "window": "warmup", "inputs": {**RESULT["inputs"], "shards": {warmup_shard: "2" * 64}}}
    warmup_rows = [{**r, "window": "warmup"} for r in ROWS]
    warm_record, _ = writer.build_record(warmup_rows, warmup, warmup_manifest, allow_diagnostic=True, **kwargs)
    assert is_diagnostic(warm_record)
    # evidence of another seed must not be labelled with the declared one
    read_seven = {**diagnostic, "inputs": {**RESULT["inputs"]}}  # declares seed 42 but read the seed 7 shard
    with pytest.raises(ValueError, match="outside its seeds"):
        writer.build_record(rows, read_seven, MANIFEST, allow_diagnostic=True, **kwargs)
    with pytest.raises(ValueError, match="outside its seeds"):
        writer.build_record(
            ROWS, {**RESULT, "inputs": {**RESULT["inputs"], "shards": {shard42: "2" * 64}}}, manifest42, **kwargs
        )
    relabelled = [{**r, "seed": 42} for r in ROWS]  # rows say seed 42, their case IDs say seed 7
    with pytest.raises(ValueError, match="do not belong"):
        writer.build_record(relabelled, diagnostic, manifest42, allow_diagnostic=True, **kwargs)


def test_the_timing_configuration_and_phase_patterns_are_part_of_the_prediction_identity(tmp_path):
    def pins(timing=None, phase_ops=None):
        inputs = {**RESULT["inputs"], "timing_config": {**RESULT["inputs"]["timing_config"], **(timing or {})}}
        inputs["phase_ops"] = phase_ops or {}
        record, _ = writer.build_record(ROWS, {**RESULT, "inputs": inputs}, MANIFEST, work=tmp_path, **KWARGS)
        return record.prediction

    base = pins()
    assert pins({"systems_paths": ["/elsewhere"]}) == base  # a machine-local path is not an input
    other_backend = pins({"fpm_fmha_quant_mode": "fp8"})
    other_patterns = pins(phase_ops={"decode:draft": "draft_x_"})
    assert len({base.data_pins["timing_config"], other_backend.data_pins["timing_config"]}) == 2
    assert other_patterns.data_pins["phase_ops"] != base.data_pins["phase_ops"]
    assert len({base.fingerprint, other_backend.fingerprint, other_patterns.fingerprint}) == 3


def test_rows_result_manifest_and_pairs_must_belong_together(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    with pytest.raises(ValueError, match="window"):
        writer.build_record([{**r, "window": "warmup"} for r in ROWS], RESULT, MANIFEST, **kwargs)
    with pytest.raises(ValueError, match="pairs file"):
        writer.build_record(ROWS, RESULT, MANIFEST, pairs_sha256="5" * 64, **kwargs)
    other = {**MANIFEST, "artifacts": [{**MANIFEST["artifacts"][0], "sha256": "6" * 64}]}
    with pytest.raises(ValueError, match="does not list shards"):
        writer.build_record(ROWS, RESULT, other, **kwargs)
    with pytest.raises(ValueError, match="does not list shards"):
        writer.build_record(ROWS, RESULT, {**MANIFEST, "artifacts": []}, **kwargs)


def test_the_op_revision_must_be_the_one_the_result_read(tmp_path):
    timing = {
        **RESULT["inputs"]["timing_config"],
        "systems_paths": [f"/cache/ai-dynamo__aisim-data-{SHA}-0123456789ab"],
    }
    result = {**RESULT, "inputs": {**RESULT["inputs"], "timing_config": timing}}
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    writer.build_record(ROWS, result, MANIFEST, **kwargs)
    with pytest.raises(ValueError, match="differs from the data the result read"):
        writer.build_record(ROWS, result, MANIFEST, **{**kwargs, "op_latency_pin_bytes": PIN.replace(b"ab", b"cd")})


def test_a_local_model_directory_is_pinned_by_its_config_json_not_its_path(tmp_path):
    def digest(directory):
        return hashlib.sha256((directory / "config.json").read_bytes()).hexdigest()

    first, second = tmp_path / "a" / "ckpt", tmp_path / "b" / "ckpt"
    for directory in (first, second):
        directory.mkdir(parents=True)
        (directory / "config.json").write_text('{"architectures": ["X"]}')
    base = {"nextn": 3}
    pin = writer.timing_config_pin({**base, "model": str(first)}, digest(first))
    assert pin == writer.timing_config_pin(
        {**base, "model": str(second)}, digest(second)
    )  # the same architecture elsewhere
    (second / "config.json").write_text('{"architectures": ["Y"]}')
    assert pin != writer.timing_config_pin({**base, "model": str(second)}, digest(second))
    assert writer.timing_config_pin({**base, "model": "Qwen/Qwen3.8-Flash-Next-FP8"}) != pin  # a hub id is kept as is


def test_a_local_model_config_is_pinned_as_scored_not_as_exported(tmp_path):
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text('{"architectures": ["X"]}')
    scored = hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest()
    config = {"nextn": 3, "model": str(checkpoint)}
    pin = writer.timing_config_pin(config, scored)
    (checkpoint / "config.json").write_text('{"architectures": ["Y"]}')  # changed after scoring
    assert writer.timing_config_pin(config, scored) == pin  # the digest recorded at scoring time wins
    (checkpoint / "config.json").unlink()
    assert writer.timing_config_pin(config, scored) == pin  # a moved checkpoint keeps its pin
    # a result without the recorded digest is not pinned by today's file: it must be scored again
    with pytest.raises(ValueError, match="score it again"):
        writer.timing_config_pin(config)
    (checkpoint / "config.json").write_text('{"architectures": ["X"]}')
    with pytest.raises(ValueError, match="score it again"):
        writer.timing_config_pin(config)


def test_a_result_that_skipped_a_listed_held_out_shard_is_not_a_record(tmp_path):
    listed = [
        {**MANIFEST["artifacts"][0]},
        {**MANIFEST["artifacts"][0], "artifact_id": "step-capture/seed7/c16/profiling.jsonl.gz", "sha256": "7" * 64},
        {**MANIFEST["artifacts"][0], "artifact_id": "step-capture/seed42/c16/profiling.jsonl.gz", "sha256": "8" * 64},
        {**MANIFEST["artifacts"][0], "artifact_id": "step-capture/seed7/c16/warmup.jsonl.gz", "sha256": "9" * 64},
    ]
    with pytest.raises(ValueError, match="did not score .*c16/profiling"):
        writer.build_record(
            ROWS, RESULT, {**MANIFEST, "artifacts": listed}, work=tmp_path, **KWARGS
        )  # c16 never scored


def test_the_measured_accept_length_averages_only_the_steps_in_the_truth_table(tmp_path):
    rows = [*ROWS, row(5, "verify", 7.0, 7.0, status="dropped", reason="shifted", accept=9.0)]
    record, _ = writer.build_record(rows, RESULT, MANIFEST, work=tmp_path, **KWARGS)
    assert {a.name: a.value for a in record.assumptions}["measured_accept_len_mean"] == pytest.approx(2.3)


def test_the_op_revision_must_also_match_the_data_the_estimator_resolved(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    other = "cd" * 20
    pinned = {**RESULT, "runtime": {"estimator": "X", "dataset_revisions": {"op-latency": SHA, "fpm": other}}}
    writer.build_record(ROWS, pinned, MANIFEST, **kwargs)  # only the operation tables are compared
    swapped = {**RESULT, "runtime": {"estimator": "X", "dataset_revisions": {"op-latency": other}}}
    with pytest.raises(ValueError, match="differs from the data the estimator resolved"):
        writer.build_record(ROWS, swapped, MANIFEST, **kwargs)
    writer.build_record(ROWS, {**RESULT, "runtime": {"dataset_revisions": {}}}, MANIFEST, **kwargs)  # asserted pin


def test_the_timing_configuration_must_describe_the_published_cell(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}

    def result(drop=(), **timing):
        config = {k: v for k, v in RESULT["inputs"]["timing_config"].items() if k not in drop}
        return {**RESULT, "inputs": {**RESULT["inputs"], "timing_config": {**config, **timing}}}

    writer.build_record(ROWS, result(), MANIFEST, **kwargs)
    writer.build_record(ROWS, result(drop=("tp",), tp_size=2), MANIFEST, **kwargs)  # the tp_size alias
    for wrong in ({"system": "b200_sxm"}, {"tp": 4}, {"moe_tp_size": 2, "moe_ep_size": 1}):
        with pytest.raises(ValueError, match="does not describe the published cell"):
            writer.build_record(ROWS, result(**wrong), MANIFEST, **kwargs)
    # a size that is omitted or ambiguous is refused: the estimator would apply its default (tp 1), requires the two
    # MoE sizes together and infers neither
    for omitted in (("tp",), ("moe_ep_size", "moe_tp_size"), ("moe_ep_size",), ("moe_tp_size",)):
        with pytest.raises(ValueError, match="omits or leaves it ambiguous"):
            writer.build_record(ROWS, result(drop=omitted), MANIFEST, **kwargs)
    single = {**MANIFEST, "identity": {**MANIFEST["identity"], "parallelism": {"aggregated": {"tp": 1, "ep": 1}}}}
    unsized = result(drop=("moe_ep_size", "moe_tp_size"), tp=1)
    writer.build_record(ROWS, unsized, single, **kwargs)  # on one GPU an unset expert size is 1


def test_the_builder_manifest_is_not_the_publication_manifest(tmp_path):
    builder_manifest = {"schema": "aisim.sglang-step-shards/v1", "shards": [{"path": "p", "sha256": "2" * 64}]}
    with pytest.raises(ValueError, match="aisim-manifest.json of the published configuration"):
        writer.build_record(ROWS, RESULT, builder_manifest, work=tmp_path, **KWARGS)


def scored_cell(tmp_path, monkeypatch, **timing_extra):
    """Score a small speculative capture with the real scorer; returns ``(scorer, shard, pairs, result path)``.

    ``timing_extra`` adds keys to the timing configuration (for example an ``estimator_config``)."""
    scorer = pytest.importorskip("scripts.fpm_accuracy.score_sglang_steps")

    class Estimator:
        def estimate_forward_pass_time_ms(self, metrics):
            return 10.0

        def estimate_forward_pass_detailed(self, metrics):
            names = {
                "generation_qsa": 6.0,
                "generation_moe": 2.0,
                "draft_mtp_decode_qsa": 1.5,
                "draft_mtp_extend_qsa": 0.5,
            }
            operations = [{"name": n, "latency_ms": v, "source": "silicon"} for n, v in names.items()]
            return {"max_rank": 0, "ranks": [{"operations": operations}]}

    categories = {"target_verify": 0.008, "eagle_draft": 0.002, "eagle_draft_extend": 0.0004}
    scheduled = {
        "num_prefill_requests": 0,
        "sum_prefill_tokens": 0,
        "var_prefill_length": 0.0,
        "sum_prefill_kv_tokens": 0,
        "num_decode_requests": 2,
        "sum_decode_kv_tokens": 40,
        "var_decode_kv_tokens": 0.0,
        "spec_num_draft_tokens": 4,
        "spec_accept_lengths": [2.0, 3.0],
    }
    shard = tmp_path / "step-capture" / "seed7" / "c8" / "profiling.jsonl.gz"
    shard.parent.mkdir(parents=True)
    with gzip.open(shard, "wt") as stream:
        for index in range(3):
            fpm = {"wall_time": 0.011, "scheduled_requests": {**scheduled, "device_time_s_by_category": categories}}
            stream.write(json.dumps({"sequence": index, "received_unix_s": 100.0 + index, "fpm": fpm}) + "\n")
    systems = pytest.importorskip("aisim_core.data.systems")
    roots = tmp_path / "systems"  # an explicit root that holds the spec, so the scorer can name it
    roots.mkdir()
    (roots / "h200_sxm.yaml").write_bytes((systems.PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml").read_bytes())
    timing = tmp_path / "timing.json"
    timing.write_text(
        json.dumps(
            {
                "nextn": 3,
                "systems_paths": [str(roots)],
                "system": "h200_sxm",
                "tp": 2,
                "moe_tp_size": 1,
                "moe_ep_size": 2,
                "estimation_mode": "op_level",
                "fallback_policy": "deny",
                **timing_extra,
            }
        )
    )
    monkeypatch.setattr(scorer, "build_estimator", lambda cfg: Estimator())
    pairs, out = tmp_path / "pairs.jsonl.gz", tmp_path / "result.json"
    command = ["score", "--shards", str(tmp_path), "--timing-config", str(timing), "--cell", "cell"]
    scorer.main([*command, "--out", str(out), "--pairs-out", str(pairs), "--gate", "verify=5"])
    return scorer, shard, pairs, out


def recorded_scorer_revision(result):
    """The commit the scorer recorded for itself, or ``SHA`` where it ran from a copy that is not a checkout."""
    return result["runtime"]["scorer"]["git_revision"] or SHA


def test_real_scorer_output_becomes_a_record(tmp_path, monkeypatch):
    """The writer reads what the scorer writes: its ``--pairs-out`` rows and result, with the manifest hashes."""
    scorer, shard, pairs, out = scored_cell(tmp_path, monkeypatch)
    result = json.loads(out.read_text())
    manifest = {**MANIFEST, "artifacts": [{**MANIFEST["artifacts"][0], "sha256": scorer.sha256_file(shard)}]}
    spec = result["inputs"]["system_spec_sha256"]  # the h200_sxm spec of the explicit root the scorer resolved
    assert isinstance(spec, str) and len(spec) == 64
    record, _ = writer.build_record(
        writer.read_pairs(pairs),
        result,
        manifest,
        work=tmp_path / "work",
        pairs_sha256=scorer.sha256_file(pairs),
        **{**KWARGS, "spec_sha256": spec, "evaluator_revision": recorded_scorer_revision(result)},
    )
    assert (record.results.n_total, record.results.n_scored) == (9, 9)  # three forward passes of each of three rounds
    assumptions = {a.name: a.value for a in record.assumptions}
    assert assumptions["measured_accept_len_mean"] == pytest.approx(2.5) and assumptions["truth_drops"] == {}


def test_real_scorer_output_for_a_restored_state_snapshot_needs_the_spec_and_revision_asserted(tmp_path, monkeypatch):
    systems = pytest.importorskip("aisim_core.data.systems")
    snapshot = {"state_snapshot": {"path": "/snapshots/one", "sha256": "ab" * 32}}
    scorer, shard, pairs, out = scored_cell(tmp_path, monkeypatch, estimator_config=snapshot)
    result = json.loads(out.read_text())
    # the configuration names an explicit root and a system, yet a packed snapshot would replace that root: not recorded
    assert result["inputs"]["timing_config"]["systems_paths"] and result["inputs"]["timing_config"]["system"]
    assert result["inputs"]["systems_roots"] is None and result["inputs"]["system_spec_sha256"] is None
    manifest = {**MANIFEST, "artifacts": [{**MANIFEST["artifacts"][0], "sha256": scorer.sha256_file(shard)}]}
    spec = systems.spec_file_sha256(systems.PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml")
    kwargs = {**KWARGS, "spec_sha256": spec, "evaluator_revision": recorded_scorer_revision(result)}
    rows = writer.read_pairs(pairs)
    with pytest.raises(ValueError, match="recorded no digest of the system spec"):
        writer.build_record(rows, result, manifest, work=tmp_path / "refused", **kwargs)
    record, _ = writer.build_record(
        rows,
        result,
        manifest,
        work=tmp_path / "work",
        assert_system_spec=True,
        pairs_sha256=scorer.sha256_file(pairs),
        **kwargs,
    )
    assert (record.results.n_total, record.results.n_scored) == (9, 9)
    checks = {a.name: (a.value, a.status) for a in record.assumptions}
    assert checks["op_data_revision_check"] == ("asserted by the producer", "estimated")
    assert (
        checks["system_spec_check"][1] == "estimated" and "asserted by the producer" in checks["system_spec_check"][0]
    )
    # the same result through the command: refused without the flag, written with it
    pin = tmp_path / "op_latency_pin.json"
    pin.write_bytes(PIN)
    manifest_path = tmp_path / "aisim-manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    command = [
        "--pairs", str(pairs), "--result", str(out), "--manifest", str(manifest_path), "--dataset-revision", SHA,
        "--code-version", SHA, "--op-latency-pin", str(pin), "--root", str(tmp_path / "dataset"),
        "--evaluator-revision", kwargs["evaluator_revision"],
        "--system-spec", str(systems.PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml"), "--producer-name", "test-producer",
    ]  # fmt: skip
    with pytest.raises(ValueError, match="recorded no digest of the system spec"):
        writer.main(command)
    assert writer.main([*command, "--assert-system-spec"]) == 0


def test_the_writer_command_publishes_scorer_output_and_refuses_a_changed_pairs_file(tmp_path, monkeypatch):
    systems = pytest.importorskip("aisim_core.data.systems")
    scorer, shard, pairs, out = scored_cell(tmp_path, monkeypatch)
    manifest = tmp_path / "aisim-manifest.json"
    artifact = {**MANIFEST["artifacts"][0], "sha256": scorer.sha256_file(shard)}
    manifest.write_text(json.dumps({**MANIFEST, "artifacts": [artifact]}))
    pin = tmp_path / "op_latency_pin.json"
    pin.write_bytes(PIN)
    root = tmp_path / "dataset"
    command = [
        "--pairs", str(pairs), "--result", str(out), "--manifest", str(manifest), "--dataset-revision", SHA,
        "--code-version", SHA, "--op-latency-pin", str(pin), "--root", str(root),
        "--evaluator-revision", recorded_scorer_revision(json.loads(out.read_text())),
        "--system-spec", str(systems.PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml"), "--producer-name", "test-producer",
    ]  # fmt: skip
    assert writer.main(command) == 0
    (published,) = list(root.rglob("eval/**/*.json"))
    record = load_record(published)
    assert (record.results.n_total, record.results.n_scored) == (9, 9)
    assert record.producer.name == "test-producer" and record.prediction.code_version == SHA
    before = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())

    # change only the pairs file (one forward-pass measurement) and the command refuses it without publishing
    rows = writer.read_pairs(pairs)
    rows[0]["measured_ms"] = rows[0]["measured_ms"] + 1.0
    with gzip.open(pairs, "wt", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row) + "\n" for row in rows)
    with pytest.raises(ValueError, match="not the one the result wrote"):
        writer.main(command)
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()) == before


def test_only_an_op_level_result_becomes_an_operation_model_record(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    config = {k: v for k, v in RESULT["inputs"]["timing_config"].items() if k != "estimation_mode"}
    for mode in ("fpm_learned", "fpm_interpolation", "auto", None):  # a whole-forward or learned FPM, or unresolved
        timing = {**config, **({} if mode is None else {"estimation_mode": mode})}
        with pytest.raises(ValueError, match="only op_level results qualify"):
            writer.build_record(
                ROWS, {**RESULT, "inputs": {**RESULT["inputs"], "timing_config": timing}}, MANIFEST, **kwargs
            )
    writer.build_record(ROWS, RESULT, MANIFEST, **kwargs)


def test_a_result_that_allowed_a_fallback_estimator_is_not_an_operation_model_record(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    config = {k: v for k, v in RESULT["inputs"]["timing_config"].items() if k != "fallback_policy"}
    for policy in ("allow", "warn", None):  # the runtime does not report the estimator it selected
        timing = {**config, **({} if policy is None else {"fallback_policy": policy})}
        with pytest.raises(ValueError, match="fallback_policy"):
            writer.build_record(
                ROWS, {**RESULT, "inputs": {**RESULT["inputs"], "timing_config": timing}}, MANIFEST, **kwargs
            )


def test_systems_paths_that_name_several_revisions_are_refused(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    other = "cd" * 20

    def result(*revisions):
        paths = [f"/cache/ai-dynamo__aisim-data-{r}-0123456789ab" for r in revisions]
        timing = {**RESULT["inputs"]["timing_config"], "systems_paths": paths}
        return {**RESULT, "inputs": {**RESULT["inputs"], "timing_config": timing}}

    writer.build_record(ROWS, result(SHA), MANIFEST, **kwargs)  # one revision, the pinned one, and no data pin
    for order in ((other, SHA), (SHA, other)):  # the estimator reads the first usable root
        with pytest.raises(ValueError, match="several operation-data revisions"):
            writer.build_record(ROWS, result(*order), MANIFEST, **kwargs)


def test_a_revision_is_verified_only_from_the_roots_the_scorer_recorded(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    read = tmp_path / f"ai-dynamo__aisim-data-{SHA}-0123456789ab"
    read.mkdir()  # a root this machine can read, where it points
    named = f"/cache/ai-dynamo__aisim-data-{SHA}-0123456789ab"

    def check(path, *roots):
        timing = {**RESULT["inputs"]["timing_config"], "systems_paths": [str(path)]}
        inputs = {**RESULT["inputs"], "timing_config": timing, **({"systems_roots": roots[0]} if roots else {})}
        record, _ = writer.build_record(ROWS, {**RESULT, "inputs": inputs}, MANIFEST, **kwargs)
        return next(a for a in record.assumptions if a.name == "op_data_revision_check")

    recorded = check(read, [str(read.resolve())])  # the scorer found this directory
    assert (recorded.value, recorded.status) == (["systems_paths"], "verified")
    on_another_host = check(named, [named])  # recorded on the scoring host, which this machine cannot see
    assert (on_another_host.value, on_another_host.status) == (["systems_paths"], "verified")
    for unbound in (check(read), check(read, [None]), check(named, [None])):  # not recorded, or absent when scored
        assert (unbound.value, unbound.status) == ([writer.EXPORT_TIME], "estimated")
    other = "cd" * 20
    with pytest.raises(ValueError, match="differs from the data the result read"):  # a contradicting name is refused
        check(f"/cache/ai-dynamo__aisim-data-{other}-0123456789ab")
    with pytest.raises(ValueError, match="differs from the data the result read"):
        check(read, [f"/cache/ai-dynamo__aisim-data-{other}-0123456789ab"])  # what the scorer found wins over the link
    for malformed in ([], [str(read), str(read)], "x", [3]):
        with pytest.raises(ValueError, match="systems_roots"):
            check(read, malformed)


def test_a_restored_state_snapshot_makes_the_configured_roots_no_evidence_of_the_op_revision(tmp_path):
    named = f"/cache/ai-dynamo__aisim-data-{SHA}-0123456789ab"
    other = f"/cache/ai-dynamo__aisim-data-{'cd' * 20}-0123456789ab"
    snapshot = {"estimator_config": {"state_snapshot": {"path": "/snapshots/one", "sha256": "ab" * 32}}}
    for path in (named, other):  # neither a matching nor a contradicting configured root says what the snapshot read
        config = {"systems_paths": [path], **snapshot}
        assert writer.check_op_revision(config, SHA, None, [path]) == []
    with pytest.raises(ValueError, match="differs from the data the result read"):  # without a snapshot it is refused
        writer.check_op_revision({"systems_paths": [other]}, SHA, None, [other])
    # the runtime's own report of a resolved revision still decides
    with pytest.raises(ValueError, match="differs from the data the estimator resolved"):
        writer.check_op_revision({"systems_paths": [named], **snapshot}, SHA, {"op-latency": "cd" * 20})
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    timing = {**RESULT["inputs"]["timing_config"], "systems_paths": [named], **snapshot}
    # what the scorer records for a restored snapshot: no roots and no spec digest (see the real-scorer test below)
    inputs = {**RESULT["inputs"], "timing_config": timing, "systems_roots": None, "system_spec_sha256": None}
    record, _ = writer.build_record(ROWS, {**RESULT, "inputs": inputs}, MANIFEST, assert_system_spec=True, **kwargs)
    check = next(a for a in record.assumptions if a.name == "op_data_revision_check")
    assert (check.value, check.status) == ("asserted by the producer", "estimated")
    # even a recorded root that names the pinned revision is not evidence once a snapshot is restored
    with_roots = {**inputs, "systems_roots": [named]}
    record, _ = writer.build_record(ROWS, {**RESULT, "inputs": with_roots}, MANIFEST, assert_system_spec=True, **kwargs)
    check = next(a for a in record.assumptions if a.name == "op_data_revision_check")
    assert (check.value, check.status) == ("asserted by the producer", "estimated")


def test_a_root_retargeted_after_scoring_is_judged_by_what_the_scorer_found(tmp_path):
    first = tmp_path / f"ai-dynamo__aisim-data-{SHA}-0123456789ab"
    second = tmp_path / f"ai-dynamo__aisim-data-{'cd' * 20}-0123456789ab"
    for directory in (first, second):
        directory.mkdir()
    link = tmp_path / "systems"
    link.symlink_to(second)  # the link points at B on the day of the export
    config = {"systems_paths": [str(link)]}
    scored = [str(first.resolve())]  # and pointed at A when the scorer ran
    assert writer.check_op_revision(config, SHA, None, scored) == ["systems_paths"]  # the pin A is what was read
    with pytest.raises(ValueError, match="differs from the data the result read"):
        writer.check_op_revision(config, "cd" * 20, None, scored)  # a pin of B, which the link names now, is refused
    # a result that recorded nothing can only be judged by the link as it is now, which does not verify
    assert writer.check_op_revision(config, "cd" * 20, None) == [writer.EXPORT_TIME]


def test_the_op_pin_records_whether_a_source_checked_it(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}

    def check(result):
        record, _ = writer.build_record(ROWS, result, MANIFEST, **kwargs)
        return next(a for a in record.assumptions if a.name == "op_data_revision_check")

    asserted = check(RESULT)  # systems_paths names no revision and no data pin was recorded
    assert (asserted.value, asserted.status) == ("asserted by the producer", "estimated")
    named = {**RESULT["inputs"]["timing_config"], "systems_paths": [f"/cache/ai-dynamo__aisim-data-{SHA}-0123456789ab"]}
    by_path = check({**RESULT, "inputs": {**RESULT["inputs"], "timing_config": named}})
    assert (by_path.value, by_path.status) == ([writer.EXPORT_TIME], "estimated")  # the scorer recorded no root
    roots = named["systems_paths"]
    recorded = check({**RESULT, "inputs": {**RESULT["inputs"], "timing_config": named, "systems_roots": roots}})
    assert (recorded.value, recorded.status) == (["systems_paths"], "verified")
    by_pin = check({**RESULT, "runtime": {"dataset_revisions": {"op-latency": SHA}}})
    assert (by_pin.value, by_pin.status) == (["data pin"], "verified")


def test_the_system_spec_must_belong_to_the_cells_system(tmp_path):
    config = {"system": "h200_sxm"}

    def spec(name, text):
        path = tmp_path / name / "spec.yaml"
        path.parent.mkdir()
        path.write_text(text)
        return path

    for value in ("data/h200_sxm # relative to systems_dir", '"data/h200_sxm"', "'data/h200_sxm'  # quoted"):
        writer.check_system_spec(config, spec(f"ok{abs(hash(value))}", f"data_dir: {value}\ngpu: {{}}\n"))
    writer.check_system_spec(config, spec("bare", "gpu: {}\n"))  # no data_dir: nothing to compare
    for wrong in ("data/b200_sxm", '"data/b200_sxm"', "'data/b200_sxm'"):
        with pytest.raises(ValueError, match="b200_sxm"):
            writer.check_system_spec(config, spec(f"bad{abs(hash(wrong))}", f"data_dir: {wrong}\n"))


def test_the_pairs_are_parsed_from_the_bytes_that_are_hashed(tmp_path):
    path = tmp_path / "pairs.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps({"case_id": "\u0410:x"}, ensure_ascii=False) + "\n")  # a literal Cyrillic capital A
    data = path.read_bytes()
    assert b"\xd0\x90" in gzip.decompress(data)  # the UTF-8 bytes, not a \\u escape
    assert writer.parse_pairs(data) == writer.read_pairs(path) == [{"case_id": "\u0410:x"}]


def test_the_expert_size_follows_what_the_real_estimator_accepts():
    """``effective_parallelism`` must not accept a layout that the native estimator refuses to build."""
    pytest.importorskip("aisim._runtime")  # building an estimator needs the native runtime (the Pages job has none)
    pytest.importorskip("aisim_core.sdk.rust_engine_step")
    base = {
        "model": "Qwen/Qwen3.8-Flash-Next-FP8",
        "system": "h200_sxm",
        "backend": "sglang",
        "backend_version": "0.5.23",
        "worker_type": "aggregated",
        "tp": 2,
    }
    for sizes in ({"moe_tp_size": 1}, {"moe_ep_size": 2}):  # one MoE size without the other
        assert writer.effective_parallelism({**base, **sizes}) == (2, None)
        with pytest.raises(ValueError, match="must be configured together"):
            scorer.build_estimator({**base, **sizes})
    assert writer.effective_parallelism({**base, "moe_tp_size": 1, "moe_ep_size": 2}) == (2, 2)
    assert writer.effective_parallelism({**base, "tp": 1}) == (1, 1)  # neither set: known on one GPU only
    assert writer.effective_parallelism(base) == (2, None)


def test_mixed_systems_paths_are_refused_because_the_estimator_reads_the_first_usable_root(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    named = f"/cache/ai-dynamo__aisim-data-{SHA}-0123456789ab"

    def result(*paths):
        timing = {**RESULT["inputs"]["timing_config"], "systems_paths": list(paths)}
        return {**RESULT, "inputs": {**RESULT["inputs"], "timing_config": timing}}

    writer.build_record(ROWS, result(named), MANIFEST, **kwargs)
    writer.build_record(ROWS, result("/data/unversioned"), MANIFEST, **kwargs)  # no revision claimed: asserted
    for order in (("/data/unversioned", named), (named, "/data/unversioned")):
        with pytest.raises(ValueError, match="mix a revision-named root"):
            writer.build_record(ROWS, result(*order), MANIFEST, **kwargs)


def test_the_speculation_of_the_configuration_must_match_the_published_capture(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}

    def result(**timing):
        config = {**RESULT["inputs"]["timing_config"], **timing}
        return {**RESULT, "inputs": {**RESULT["inputs"], "timing_config": config}}

    writer.build_record(ROWS, result(nextn=3), MANIFEST, **kwargs)  # the published capture declares 3 steps
    for wrong in (0, 1, None):  # a prefill-only result scored as a plain cell would use the wall time
        with pytest.raises(ValueError, match="speculation depth: configuration"):
            writer.build_record(ROWS, result(nextn=wrong), MANIFEST, **kwargs)
    canonical = {"kind": "mtp", "params": {"depth": 3}}  # the canonical identity of the same speculation
    writer.build_record(ROWS, result(nextn=None, speculation=canonical), MANIFEST, **kwargs)
    wrong = {"kind": "mtp", "params": {"depth": 1}}
    with pytest.raises(ValueError, match="speculation depth: configuration 1, published 3"):
        writer.build_record(ROWS, result(nextn=None, speculation=wrong), MANIFEST, **kwargs)
    plain = {**MANIFEST, "identity": {**MANIFEST["identity"], "effective_settings": {}}}
    writer.build_record(ROWS, result(nextn=0), plain, **kwargs)  # nothing declared: nothing to compare


def test_the_supplied_system_spec_must_be_the_one_the_scorer_resolved(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}

    def result(digest):
        inputs = {**RESULT["inputs"], "system_spec_sha256": digest}
        return {**RESULT, "inputs": inputs}

    writer.build_record(ROWS, result(kwargs["spec_sha256"]), MANIFEST, **kwargs)  # the same spec, wherever it lives
    writer.build_record(ROWS, RESULT, MANIFEST, **kwargs)  # the fixture's scorer resolved that spec
    for unresolved in (
        result(None),
        {**RESULT, "inputs": {k: v for k, v in RESULT["inputs"].items() if k != "system_spec_sha256"}},
    ):
        with pytest.raises(
            ValueError, match="recorded no digest of the system spec"
        ):  # nothing ties the spec to the run
            writer.build_record(ROWS, unresolved, MANIFEST, **kwargs)
        writer.build_record(ROWS, unresolved, MANIFEST, assert_system_spec=True, **kwargs)  # the producer asserts it
    with pytest.raises(ValueError, match="not the system spec the scorer resolved"):
        writer.build_record(ROWS, result("9" * 64), MANIFEST, **kwargs)  # same data_dir, other contents


def test_a_restored_state_snapshot_must_be_pinned_by_its_digest(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}

    def result(snapshot):
        config = {**RESULT["inputs"]["timing_config"], "estimator_config": {"state_snapshot": snapshot}}
        return {**RESULT, "inputs": {**RESULT["inputs"], "timing_config": config}}

    writer.build_record(ROWS, result(None), MANIFEST, **kwargs)  # no snapshot restored
    writer.build_record(ROWS, result({"path": "/snap", "sha256": "ab" * 32}), MANIFEST, **kwargs)
    for unpinned in ({"path": "/snap"}, {"path": "/snap", "sha256": None}, {"path": "/snap", "sha256": ""}):
        with pytest.raises(ValueError, match="state snapshot without its sha256"):
            writer.build_record(ROWS, result(unpinned), MANIFEST, **kwargs)


def test_a_pin_revision_must_be_a_string_commit():
    assert writer.op_latency_pin(PIN)[1] == SHA
    for revision in (["a"] * 40, ("a" * 40,), 123, None, {"a": "a" * 40}):
        with pytest.raises(ValueError, match="40-hex"):
            writer.op_latency_pin(json.dumps({"revision": revision}).encode())


def test_a_data_pin_that_replaced_the_requested_roots_is_compared_with_the_resolved_revision(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    requested, resolved = SHA, "cd" * 20  # systems_paths named A; the data pin selected B before construction
    timing = {
        **RESULT["inputs"]["timing_config"],
        "systems_paths": [f"/cache/ai-dynamo__aisim-data-{requested}-0123456789ab"],
    }
    result = {
        **RESULT,
        "inputs": {**RESULT["inputs"], "timing_config": timing},
        "runtime": {"dataset_revisions": {"op-latency": resolved}},
    }
    pin_b = PIN.replace(SHA.encode(), resolved.encode())
    record, _ = writer.build_record(ROWS, result, MANIFEST, **{**kwargs, "op_latency_pin_bytes": pin_b})
    check = next(a for a in record.assumptions if a.name == "op_data_revision_check")
    assert check.value == ["data pin"]  # the paths were not read, so only the resolved revision was compared
    with pytest.raises(ValueError, match="differs from the data the estimator resolved"):
        writer.build_record(ROWS, result, MANIFEST, **kwargs)  # the pin names A, the unused path
    # without a runtime revision the configured roots are still the source
    paths_only = {**result, "runtime": {"dataset_revisions": {}}}
    writer.build_record(ROWS, paths_only, MANIFEST, **kwargs)
    with pytest.raises(ValueError, match="differs from the data the result read"):
        writer.build_record(ROWS, paths_only, MANIFEST, **{**kwargs, "op_latency_pin_bytes": pin_b})


def assumption(record, name):
    return next(a for a in record.assumptions if a.name == name)


def test_the_record_names_no_backend_the_estimator_does_not_define(tmp_path):
    record, _ = writer.build_record(ROWS, RESULT, MANIFEST, work=tmp_path, **KWARGS)
    assert "linear_attention_backends" not in {a.name for a in record.assumptions}


def test_an_unresolved_system_spec_is_a_producer_assertion(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}

    def check(result, **extra):
        record, _ = writer.build_record(ROWS, result, MANIFEST, **{**kwargs, **extra})
        return assumption(record, "system_spec_check")

    resolved = check({**RESULT, "inputs": {**RESULT["inputs"], "system_spec_sha256": kwargs["spec_sha256"]}})
    assert resolved.status == "verified"
    unresolved = {**RESULT, "inputs": {**RESULT["inputs"], "system_spec_sha256": None}}  # a data pin replaced the roots
    with pytest.raises(ValueError, match="--assert-system-spec"):
        check(unresolved)
    asserted = check(unresolved, assert_system_spec=True)
    assert asserted.status == "estimated" and "asserted by the producer" in asserted.value


def test_the_system_spec_is_read_once_for_the_hardware_check_and_the_digest(tmp_path):
    path = tmp_path / "spec.yaml"
    path.write_text("data_dir: data/h200_sxm\ngpu: {}\nnode: {}\n")
    spec, digest = writer.read_system_spec(path)
    assert digest == systems.spec_file_sha256(path)
    path.write_text("data_dir: data/b200_sxm\ngpu: {}\nnode: {}\n")  # replaced after the read
    writer.check_system_spec({"system": "h200_sxm"}, spec)  # still the mapping that was hashed
    with pytest.raises(ValueError, match="b200_sxm"):
        writer.check_system_spec({"system": "h200_sxm"}, path)
    path.write_text("- not\n- a mapping\n")
    with pytest.raises(ValueError, match="mapping"):
        writer.read_system_spec(path)


def test_a_relative_checkpoint_directory_is_pinned_like_an_absolute_one(tmp_path):
    config = {"nextn": 3, "model": "./checkpoint"}
    digest = hashlib.sha256(b'{"architectures": ["X"]}').hexdigest()
    pin = writer.timing_config_pin(config, digest, True)  # the scorer found a directory
    assert pin == writer.timing_config_pin({**config, "model": "../elsewhere/checkpoint"}, digest, True)
    for model_local in (True, None):  # recorded as local, or a path that says so itself
        with pytest.raises(ValueError, match="score it again"):
            writer.timing_config_pin(config, None, model_local)
    with pytest.raises(ValueError, match="score it again"):
        writer.timing_config_pin(
            {"nextn": 3, "model": "checkpoint"}, None, True
        )  # a bare name the SDK read as a directory
    hub = {"nextn": 3, "model": "org/name"}
    assert writer.timing_config_pin(hub) == writer.timing_config_pin(hub, None, False)  # not a directory: kept as is
    # and a record refuses such a result without the digest, accepts it with the digest
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    timing = {**RESULT["inputs"]["timing_config"], "model": "./checkpoint"}
    local = {**RESULT["inputs"], "timing_config": timing, "model_local": True}
    with pytest.raises(ValueError, match="score it again"):
        writer.build_record(ROWS, {**RESULT, "inputs": local}, MANIFEST, **kwargs)
    writer.build_record(ROWS, {**RESULT, "inputs": {**local, "model_config_sha256": digest}}, MANIFEST, **kwargs)


def test_a_revision_path_that_resolution_removes_does_not_verify_the_pin(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    named = f"/cache/ai-dynamo__aisim-data-{SHA}-0123456789ab"

    def result(*roots):
        timing = {**RESULT["inputs"]["timing_config"], "systems_paths": list(roots)}
        return {**RESULT, "inputs": {**RESULT["inputs"], "timing_config": timing}}

    record, _ = writer.build_record(ROWS, result(f"{named}/../override"), MANIFEST, **kwargs)
    check = assumption(record, "op_data_revision_check")  # the root is /cache/override: no revision is named
    assert (check.value, check.status) == ("asserted by the producer", "estimated")
    with pytest.raises(ValueError, match="mix a revision-named root"):
        writer.build_record(ROWS, result(named, f"{named}/../override"), MANIFEST, **kwargs)


def test_the_revisions_are_checked_against_what_the_scorer_recorded(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    distribution = {"name": "aisim", "version": "0.15.0"}

    def check(scorer_identity, **override):
        runtime = {"scorer": scorer_identity, "distribution": distribution}
        record, _ = writer.build_record(ROWS, {**RESULT, "runtime": runtime}, MANIFEST, **{**kwargs, **override})
        return assumption(record, "evaluator_revision_check"), assumption(record, "code_version_check")

    committed = {"sha256": "1" * 64, "git_revision": SHA, "file_modified": False}
    evaluator, code = check(committed)
    assert evaluator.status == "verified" and code.status == "estimated"
    assert code.value == {"asserted_by_producer": SHA, "evaluated_distribution": distribution}
    with pytest.raises(ValueError, match="not the scorer revision"):
        check({**committed, "git_revision": "cd" * 20})  # scored at one commit, exported as another
    for unverifiable in (
        {**committed, "git_revision": "cd" * 20, "file_modified": True},  # the file differed from its commit
        {"sha256": "1" * 64, "git_revision": None, "file_modified": None},  # not a checkout
    ):
        evaluator, _ = check(unverifiable)
        assert evaluator.status == "estimated"
    record, _ = writer.build_record(ROWS, RESULT, MANIFEST, **kwargs)  # an older result records no evidence
    assert assumption(record, "evaluator_revision_check").status == "estimated"
    assert assumption(record, "code_version_check").value["evaluated_distribution"] is None


def test_both_spellings_of_the_estimation_mode_are_read(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}

    def result(**modes):
        timing = {k: v for k, v in RESULT["inputs"]["timing_config"].items() if k != "estimation_mode"}
        return {**RESULT, "inputs": {**RESULT["inputs"], "timing_config": {**timing, **modes}}}

    writer.build_record(ROWS, result(forward_model="op_level"), MANIFEST, **kwargs)
    writer.build_record(ROWS, result(estimation_mode="op_level"), MANIFEST, **kwargs)
    for learned in ("estimation_mode", "forward_model"):
        with pytest.raises(ValueError, match="cannot become an op_model_step record"):
            writer.build_record(ROWS, result(**{learned: scorer.LEARNED}), MANIFEST, **kwargs)
    with pytest.raises(ValueError, match="both estimation_mode and forward_model"):
        writer.build_record(ROWS, result(estimation_mode="op_level", forward_model="op_level"), MANIFEST, **kwargs)


def test_a_prediction_beyond_the_error_range_keeps_its_measurement_in_truth():
    rows = [
        row(0, "verify", 10.0, None, status="unavailable", reason=scorer.OUT_OF_RANGE),
        row(1, "verify", 10.0, 10.0),
    ]
    truth, per_case, exclusions, drops = writer.build_cases(rows)
    assert [case_id.split(":")[-2] for case_id, _, _ in truth] == ["i0", "i1"]
    assert [p for _, p in per_case] == [None, 10.0]  # the usable measurement counts against coverage
    assert [e.reason for e in exclusions] == [scorer.OUT_OF_RANGE] and drops == {}


def test_an_overflowing_accept_length_mean_is_not_recorded(tmp_path):
    rows = [row(0, "verify", 7.0, 7.5, accept=1e308), row(1, "verify", 7.0, 7.5, accept=1e308)]
    record, _ = writer.build_record(rows, RESULT, MANIFEST, work=tmp_path, **KWARGS)
    assert "measured_accept_len_mean" not in {a.name for a in record.assumptions}  # the sum is infinite
    record, _ = writer.build_record([row(0, "verify", 7.0, 7.5, accept=2.0)], RESULT, MANIFEST, work=tmp_path, **KWARGS)
    assert assumption(record, "measured_accept_len_mean").value == 2.0


def test_roots_with_different_specs_reach_the_record_as_a_producer_assertion(tmp_path):
    """The scorer names no spec when the native constructor could have used either root; the writer must not either."""
    roots = []
    for name, text in (
        ("first", "data_dir: data/h200_sxm\ngpu: {}\nnode: {}\n"),
        ("second", "data_dir: data/h200_sxm\ngpu: {x: 1}\nnode: {}\n"),
    ):
        root = tmp_path / name
        root.mkdir()
        (root / "h200_sxm.yaml").write_text(text)
        roots.append(str(root))
    timing = {**RESULT["inputs"]["timing_config"], "systems_paths": roots}
    assert scorer.system_spec_sha256(timing) is None  # two different files: the one that built the estimator is unknown
    inputs = {**RESULT["inputs"], "timing_config": timing, "system_spec_sha256": scorer.system_spec_sha256(timing)}
    spec, digest = writer.read_system_spec(tmp_path / "first" / "h200_sxm.yaml")
    with pytest.raises(ValueError, match="--assert-system-spec"):  # nothing ties the supplied spec to the run
        writer.build_record(
            ROWS, {**RESULT, "inputs": inputs}, MANIFEST, work=tmp_path / "work", **{**KWARGS, "spec_sha256": digest}
        )
    record, _ = writer.build_record(
        ROWS,
        {**RESULT, "inputs": inputs},
        MANIFEST,
        work=tmp_path / "work",
        assert_system_spec=True,
        **{**KWARGS, "spec_sha256": digest},
    )
    check = assumption(record, "system_spec_check")  # the supplied spec is accepted, and recorded as asserted
    assert check.status == "estimated" and "asserted by the producer" in check.value
    same = tmp_path / "same"
    same.mkdir()
    (same / "h200_sxm.yaml").write_text((tmp_path / "first" / "h200_sxm.yaml").read_text())
    assert (
        scorer.system_spec_sha256({**timing, "systems_paths": [roots[0], str(same)]}) == digest
    )  # agreeing roots name it


def test_a_manifest_that_lists_an_artifact_twice_is_refused_in_either_order(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    good = MANIFEST["artifacts"][0]
    conflicting = {**good, "sha256": "6" * 64}
    for artifacts in ([good, conflicting], [conflicting, good], [good, good]):
        with pytest.raises(ValueError, match="same artifact more than once"):
            writer.build_record(ROWS, RESULT, {**MANIFEST, "artifacts": artifacts}, **kwargs)


def test_a_result_that_does_not_say_whether_its_model_was_a_directory_must_be_scored_again(tmp_path):
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    timing = {
        **RESULT["inputs"]["timing_config"],
        "model": "checkpoint",
    }  # a hub ID or a directory: only the scorer saw
    ambiguous = {**RESULT, "inputs": {**RESULT["inputs"], "timing_config": timing}}
    with pytest.raises(ValueError, match="score it again with this scorer"):
        writer.build_record(ROWS, ambiguous, MANIFEST, **kwargs)
    hub = {**RESULT, "inputs": {**ambiguous["inputs"], "model_local": False}}
    writer.build_record(ROWS, hub, MANIFEST, **kwargs)
    digest = hashlib.sha256(b"{}").hexdigest()
    local = {**RESULT, "inputs": {**ambiguous["inputs"], "model_local": True, "model_config_sha256": digest}}
    writer.build_record(ROWS, local, MANIFEST, **kwargs)


def test_the_writer_command_takes_assumptions_and_the_system_spec_assertion(tmp_path, monkeypatch):
    systems = pytest.importorskip("aisim_core.data.systems")
    scorer_module, shard, pairs, out = scored_cell(tmp_path, monkeypatch)
    result = json.loads(out.read_text())
    manifest = tmp_path / "aisim-manifest.json"
    manifest.write_text(
        json.dumps(
            {**MANIFEST, "artifacts": [{**MANIFEST["artifacts"][0], "sha256": scorer_module.sha256_file(shard)}]}
        )
    )
    pin = tmp_path / "op_latency_pin.json"
    pin.write_bytes(PIN)
    command = [
        "--pairs", str(pairs), "--manifest", str(manifest), "--dataset-revision", SHA, "--code-version", SHA,
        "--op-latency-pin", str(pin), "--evaluator-revision", recorded_scorer_revision(result),
        "--system-spec", str(systems.PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml"), "--producer-name", "test-producer",
    ]  # fmt: skip
    root = tmp_path / "dataset"
    assert writer.main([*command, "--result", str(out), "--root", str(root), "--assumption", "pricing=a shortcut"]) == 0
    (published,) = list(root.rglob("eval/**/*.json"))
    assert {a.name: a.value for a in load_record(published).assumptions}["pricing"] == "a shortcut"
    for malformed in ("no-separator", "=text", "name="):
        with pytest.raises(SystemExit, match="NAME=TEXT"):
            writer.main([*command, "--result", str(out), "--root", str(tmp_path / "other"), "--assumption", malformed])
    unresolved = tmp_path / "unresolved.json"  # a scorer that recorded no digest of the system spec
    unresolved.write_text(json.dumps({**result, "inputs": {**result["inputs"], "system_spec_sha256": None}}))
    with pytest.raises(ValueError, match="--assert-system-spec"):
        writer.main([*command, "--result", str(unresolved), "--root", str(tmp_path / "refused")])
    assert (
        writer.main(
            [*command, "--result", str(unresolved), "--root", str(tmp_path / "asserted"), "--assert-system-spec"]
        )
        == 0
    )


def test_only_the_per_cell_result_of_score_becomes_a_record(tmp_path, monkeypatch):
    systems = pytest.importorskip("aisim_core.data.systems")
    scorer_module, shard, pairs, out = scored_cell(tmp_path, monkeypatch)
    result = json.loads(out.read_text())
    kwargs = {**KWARGS, "work": tmp_path / "work"}
    merged = {
        "schema": result["schema"],
        "label": "pool",
        "seeds": [7],
        "window": "profiling",
        "pooled_from": ["a", "b"],
    }
    for bad, message in (
        (merged, "merged result"),
        ({k: v for k, v in result.items() if k != "schema"}, "schema"),
        ({**result, "schema": "aisim.sglang-step-accuracy/v1"}, "schema"),
        ({k: v for k, v in result.items() if k != "inputs"}, "lacks"),
        ([result], "JSON object"),
    ):
        with pytest.raises(ValueError, match=message):
            writer.build_record(ROWS, bad, MANIFEST, **kwargs)
    pooled = tmp_path / "merged.json"
    pooled.write_text(json.dumps(merged))
    command = [
        "--pairs", str(tmp_path / "no-such-pairs.jsonl.gz"), "--manifest", str(tmp_path / "unused.json"),
        "--dataset-revision", SHA,
        "--code-version", SHA,
        "--op-latency-pin", str(tmp_path / "unused-pin.json"), "--evaluator-revision", SHA,
        "--system-spec", str(systems.PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml"), "--producer-name", "test-producer",
        "--root", str(tmp_path / "dataset"),
    ]  # fmt: skip
    with pytest.raises(ValueError, match="merged result"):  # refused before anything else is read
        writer.main([*command, "--result", str(pooled)])


def test_the_writer_command_builds_its_parquet_files_in_the_work_directory(tmp_path, monkeypatch):
    systems = pytest.importorskip("aisim_core.data.systems")
    scorer_module, shard, pairs, out = scored_cell(tmp_path, monkeypatch)
    manifest = tmp_path / "aisim-manifest.json"
    manifest.write_text(
        json.dumps(
            {**MANIFEST, "artifacts": [{**MANIFEST["artifacts"][0], "sha256": scorer_module.sha256_file(shard)}]}
        )
    )
    pin = tmp_path / "op_latency_pin.json"
    pin.write_bytes(PIN)
    work = tmp_path / "scratch"
    work.mkdir()
    command = [
        "--pairs", str(pairs), "--result", str(out), "--manifest", str(manifest), "--dataset-revision", SHA,
        "--code-version", SHA, "--op-latency-pin", str(pin),
        "--evaluator-revision", recorded_scorer_revision(json.loads(out.read_text())),
        "--system-spec", str(systems.PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml"), "--producer-name", "test-producer",
        "--root", str(tmp_path / "dataset"), "--work", str(work),
    ]  # fmt: skip
    assert writer.main(command) == 0
    assert list(work.iterdir()) == []  # each export builds its Parquet files in a directory of its own, then removes it


def test_a_linked_root_is_read_where_it_points(tmp_path):
    named = tmp_path / f"ai-dynamo__aisim-data-{SHA}-0123456789ab"
    named.mkdir()  # a real directory named after the revision
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    link = tmp_path / f"ai-dynamo__aisim-data-{SHA}-linked"
    link.symlink_to(elsewhere)  # named after the revision, reads another directory

    def checked(root):
        return writer.check_op_revision({"systems_paths": [str(root)]}, SHA)

    assert checked(named) == [writer.EXPORT_TIME]  # resolved now, not recorded by the scorer
    assert checked(link) == []  # the estimator reads `elsewhere`, which names no revision: the pin is asserted
    assert checked(f"/cache/ai-dynamo__aisim-data-{SHA}-0123456789ab") == [writer.EXPORT_TIME]  # only a name
    assert writer.check_op_revision({"systems_paths": [str(link)]}, SHA, None, [str(named.resolve())]) == [
        "systems_paths"
    ]  # the scorer found the real directory behind the link


def test_exports_that_share_a_work_directory_do_not_read_each_others_parquet_files(tmp_path, monkeypatch):
    work = tmp_path / "shared"
    other_rows = [row(0, "verify", 70.0, 7.5, accept=2.3), *ROWS[1:]]  # another truth table
    real_write = writer.write_truth_table
    nested = {}

    def write_while_another_export_runs(path, truth):
        artifact = real_write(path, truth)
        if "started" not in nested:  # a second export into the same work directory, between this one's write and read
            nested["started"] = True
            nested["outcome"] = writer.build_record(other_rows, RESULT, MANIFEST, **{**KWARGS, "work": work})
        return artifact

    monkeypatch.setattr(writer, "write_truth_table", write_while_another_export_runs)
    outer = writer.build_record(ROWS, RESULT, MANIFEST, **{**KWARGS, "work": work})
    for name, (_, sidecars) in (("outer", outer), ("nested", nested["outcome"])):
        assert len(sidecars) == 2, name
        for path, content in sidecars.items():  # every sidecar is the file its name (its digest) says
            assert hashlib.sha256(content).hexdigest() == Path(path).stem, (name, path)
    assert list(outer[1]) != list(nested["outcome"][1])  # the two exports really differ
    assert list(work.iterdir()) == []


def test_a_scratch_directory_that_cannot_be_removed_is_reported_with_its_path(tmp_path, monkeypatch):
    work = tmp_path / "shared"
    kwargs = {**KWARGS, "work": work}

    def refuses(path, ignore_errors=False, **kwds):
        if ignore_errors:
            return None  # as shutil does: the failure would pass unseen
        raise PermissionError("busy")

    monkeypatch.setattr(writer.shutil, "rmtree", refuses)
    with pytest.warns(
        RuntimeWarning, match=r"The record was built, but the scratch directory .*step-record-.*busy"
    ) as warned:
        record, sidecars = writer.build_record(ROWS, RESULT, MANIFEST, **kwargs)  # the record itself is complete
    assert record.results.n_scored == 3 and len(sidecars) == 2
    (retained,) = work.iterdir()
    assert str(retained) in str(warned[0].message)  # the warning names the directory that remains
    with pytest.raises(ValueError, match="Rows are not all from") as raised:  # construction fails and so does cleanup
        writer.build_record([], RESULT, MANIFEST, **kwargs)
    assert any("scratch directory" in note and "could not be removed" in note for note in raised.value.__notes__)
    monkeypatch.undo()
    writer.build_record(ROWS, RESULT, MANIFEST, **kwargs)  # the next export is not affected by the retained directories


def test_a_revision_is_named_only_by_a_whole_aisim_data_path_component():
    def named(path):
        return writer.check_op_revision({"systems_paths": [path]}, SHA)

    assert named(f"/cache/ai-dynamo__aisim-data-{SHA}-0123456789ab") == [writer.EXPORT_TIME]
    assert named(f"/cache/aisim-data-{SHA}/systems") == [writer.EXPORT_TIME]
    other = "cd" * 20  # two adjacent components: the separator after the first is not consumed, so the second is found
    with pytest.raises(ValueError, match="several operation-data revisions"):
        named(f"/cache/aisim-data-{SHA}/aisim-data-{other}/systems")
    assert named(f"/cache/aisim-data-{SHA}/systems/aisim-data-{SHA}") == [writer.EXPORT_TIME]  # the same revision twice
    with pytest.raises(ValueError, match="upper case"):  # the revision is lower-case hex: refused, not read as unnamed
        named(f"/cache/aisim-data-{SHA.upper()}/systems")
    with pytest.raises(ValueError, match="upper case"):
        named(f"/cache/ai-dynamo__aisim-data-{SHA.upper()}-0123456789AB")
    for path in (
        f"/cache/experiments-aisim-data-{SHA}-notes/systems",  # a suffix after the revision
        f"/cache/aisim-data-{SHA}extra",
        f"/cache/not-ai-dynamo-aisim-data-{SHA}",  # a prefix before the name
        f"/cache/aisim-data-{SHA[:-1]}/systems",  # not a whole revision
    ):
        assert named(path) == [], path


# The readers of ``aisim-eval/v1`` records in this repository do not look at the prediction path: a step record is an
# ordinary ``fpm``-layer record to them. These tests run the writer's real output through each of them.


def written_step_record(tmp_path, monkeypatch):
    """Real scorer output through the writer command into a dataset root: ``(root, record file, record)``."""
    systems = pytest.importorskip("aisim_core.data.systems")
    scorer, shard, pairs, out = scored_cell(tmp_path, monkeypatch)
    manifest = tmp_path / "aisim-manifest.json"
    artifact = {**MANIFEST["artifacts"][0], "sha256": scorer.sha256_file(shard)}
    manifest.write_text(json.dumps({**MANIFEST, "artifacts": [artifact]}))
    pin = tmp_path / "op_latency_pin.json"
    pin.write_bytes(PIN)
    root = tmp_path / "dataset"
    command = [
        "--pairs", str(pairs), "--result", str(out), "--manifest", str(manifest), "--dataset-revision", SHA,
        "--code-version", SHA, "--op-latency-pin", str(pin), "--root", str(root),
        "--evaluator-revision", recorded_scorer_revision(json.loads(out.read_text())),
        "--system-spec", str(systems.PACKAGED_SYSTEMS_DIR / "h200_sxm.yaml"), "--producer-name", "test-producer",
    ]  # fmt: skip
    assert writer.main(command) == 0
    (published,) = list(root.rglob("eval/**/*.json"))
    return root, published, load_record(published)


def test_the_catalog_reads_a_step_record_as_the_accuracy_of_its_fpm_cell(tmp_path, monkeypatch):
    catalog = pytest.importorskip("aisim_core.data.catalog")
    root, _, record = written_step_record(tmp_path, monkeypatch)
    identity = record.truth.identity
    assert (record.truth.layer, record.prediction.code_path, record.tier) == ("fpm", writer.CODE_PATH, "submitted")
    rows = catalog.build_catalog(root, write=False)
    key = ("fpm", identity.model, identity.hardware, identity.framework)
    (row,) = [r for r in rows if (r.layer, r.model, r.hardware, r.framework) == key]
    # nothing in the catalog tells the prediction path apart: the latest complete scored record is the cell's accuracy
    assert (row.acc_record_id, row.acc_tier, row.acc_mape_pct) == (
        record.record_id,
        "submitted",
        record.results.mape_pct,
    )
    assert row.acc_prediction_fingerprint == record.prediction.fingerprint and row.n_eval_records == 1
    assert (row.status, row.stale_reason) == ("have", None)  # the record's spec is the packaged one
    assert [r.acc_record_id for r in rows if r.acc_record_id is not None] == [record.record_id]  # no other cell moves


def test_a_newer_diagnostic_step_record_does_not_replace_the_held_out_one_in_the_catalog(tmp_path, monkeypatch):
    catalog = pytest.importorskip("aisim_core.data.catalog")
    root, _, held_out = written_step_record(tmp_path, monkeypatch)
    shard42 = "step-capture/seed42/c8/profiling.jsonl.gz"
    manifest42 = {**MANIFEST, "artifacts": [{**MANIFEST["artifacts"][0], "artifact_id": shard42}]}
    result42 = {**RESULT, "seeds": [42], "inputs": {**RESULT["inputs"], "shards": {shard42: "2" * 64}}}
    rows42 = [{**r, "seed": 42, "case_id": r["case_id"].replace(":s7:", ":s42:")} for r in ROWS]
    diagnostic, sidecars = writer.build_record(
        rows42,
        result42,
        manifest42,
        allow_diagnostic=True,
        work=tmp_path / "work",
        created_at="2099-01-01T00:00:00Z",
        **KWARGS,
    )
    eval_data.write_record(root, diagnostic, sidecars=sidecars)
    assert diagnostic.created_at > held_out.created_at and diagnostic.truth.identity == held_out.truth.identity
    identity = held_out.truth.identity
    (row,) = [
        r
        for r in catalog.build_catalog(root, write=False)
        if (r.layer, r.model, r.hardware, r.framework) == ("fpm", identity.model, identity.hardware, identity.framework)
    ]
    assert row.n_eval_records == 2  # the diagnostic is a current record of the cell
    assert (row.acc_record_id, row.acc_mape_pct) == (
        held_out.record_id,
        held_out.results.mape_pct,
    )  # but not its accuracy


def test_the_mirror_tree_check_accepts_a_step_record_and_refuses_a_changed_file(tmp_path, monkeypatch):
    mirror = pytest.importorskip("aisim_core.data.mirror")
    root, published, record = written_step_record(tmp_path, monkeypatch)

    def eval_findings():
        report = mirror.validate_tree(root, profile="mirror", allow_empty=True)
        return report.eval_records, [f.code for f in report.errors if f.code.startswith("eval-")]

    assert eval_findings() == (1, [])  # at its identity path, every artifact verifies, no competing successor
    per_case = published.parent / record.findings[0].path
    per_case.write_bytes(per_case.read_bytes() + b"x")
    assert eval_findings() == (0, ["eval-record-invalid"])


def test_a_step_record_is_promoted_only_with_all_its_files_and_the_configuration_it_evaluated(tmp_path, monkeypatch):
    promote = pytest.importorskip("aisim_core.data.promote")
    root, _, record = written_step_record(tmp_path, monkeypatch)
    request = promote.PromotionRequest(
        target_repo="ai-dynamo/aisim-data", source_commit="a" * 40, directories=["eval"], requested_by="test"
    )
    files = {p.relative_to(root).as_posix(): "0" * 64 for p in root.rglob("*") if p.is_file()}

    def codes(selected):
        plan = promote.PromotionPlan(request, files=dict(selected))
        promote._check_closure(root, plan, {})
        return sorted({f.code for f in plan.findings})

    # the record names the configuration it evaluated, which has to be promoted with it (none is in this tree)
    assert record.truth.configuration_ids and codes(files) == ["eval-truth-not-selected"]
    without_tables = {name: digest for name, digest in files.items() if not name.endswith(".parquet")}
    assert codes(without_tables) == ["closure", "eval-truth-not-selected"]  # a file the record points at is left out
