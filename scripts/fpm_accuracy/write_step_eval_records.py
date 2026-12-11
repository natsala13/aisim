# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write one ``aisim-eval/v1`` step record per capture configuration from ``score_sglang_steps`` per-step rows.

The record layout follows the AISimLab producer conventions: predictor identity (P1), the cell identity of the
published step-capture configuration (P2), a per-case Parquet of predictions (C1), the step ``inputs_json`` keys (C3)
and ``prediction_unsupported:`` / ``prediction_error:`` exclusion reasons (C6). Only forward-pass rows enter the truth
table, one case per forward pass of one worker; the whole-iteration wall time stays in the scorer result. Cases whose
measurement is unusable (``invalid``, ``dropped``) are counted in the ``truth_drops`` assumption, not scored as zero.
The record is self-contained as AISimLab reads it: its truth artifacts are the truth table beside it, and the captured
steps are named by the published configuration's ID and the dataset revision, not copied.

Usage::

    python -m scripts.fpm_accuracy.write_step_eval_records --pairs pairs.jsonl.gz --result result.json \\
        --manifest aisim-manifest.json --dataset-revision <aisim-data commit> --code-version <aisim commit> \\
        --op-latency-pin op_latency_pin.json --system-spec h200_sxm.yaml --evaluator-revision <commit> \\
        --producer-name <name> --root <dir> [--assumption NAME=TEXT ...]
"""

import argparse
import datetime as dt
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
import warnings
from collections import Counter
from pathlib import Path

import pyarrow as pa

from aisim_core.data import Artifact, Identity
from aisim_core.data.eval import (
    DIAGNOSTIC_ASSUMPTION,
    Assumption,
    EvalRecord,
    Exclusion,
    PredictionIdentity,
    Producer,
    SimulationCost,
    TruthIdentity,
    compute_results,
    write_record,
    write_truth_table,
)
from aisim_core.data.parquet import write_parquet
from aisim_core.data.systems import spec_sha256 as canonical_spec_sha256
from scripts.fpm_accuracy.score_sglang_steps import HELD_OUT_SEED, SCHEMA, estimation_mode, speculation_depth

CODE_PATH = "op_model_step"
PER_CASE_SCHEMA = "aisim-eval-cases/v1"
PER_CASE_COLUMNS = ("case_id", "predicted", "predicted_cached_tokens", "predicted_queue_ms", "predicted_accept_len")


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


EXPORT_TIME = "systems_paths (export-time)"
# an aisim-data cache directory is a whole path component: ``[<owner>__]aisim-data-<40 hex>[-<12 hex>]``; the hex is
# matched in either case so that an upper-case revision is found and refused (the revision is lower-case hex)
# the separator after it is only looked at, so an adjacent ``/aisim-data-<A>/aisim-data-<B>`` finds both
OP_REVISION_IN_PATH = re.compile(
    r"(?:^|/)(?:[A-Za-z0-9_.-]+__)?aisim-data-([0-9a-fA-F]{40})(?:-[0-9a-fA-F]{12})?(?=/|$)"
)


def is_local_model(model, model_local=None):
    """Whether ``model`` names a checkpoint directory.

    The scorer records what the SDK did (``model_local``: an existing directory, a relative path included). A result
    without that record is classified by the path alone: absolute, or relative with a leading ``./`` or ``../``.
    """
    if not isinstance(model, str):
        return False
    if model_local is not None:
        return bool(model_local)
    return model.startswith(("/", "./", "../"))


def timing_config_pin(timing_config, model_config_sha256=None, model_local=None):
    """SHA-256 of the timing configuration, without its machine-local parts.

    ``systems_paths`` is left out (the operation data is pinned separately). A ``model`` that is a local directory is
    replaced by the SHA-256 of its ``config.json``, so the same architecture hashes the same wherever the checkpoint
    lives and a changed ``config.json`` changes the pin. The scorer records that digest when it builds the estimator
    (``model_config_sha256``) and it is required for a local model (a result without it must be scored again), so a
    ``config.json`` that changes between scoring and export does not take over predictions made with the old one. A
    changed backend,
    quantization or speculation setting changes the pin.
    """
    config = {key: value for key, value in timing_config.items() if key != "systems_paths"}
    model = config.get("model")
    if is_local_model(model, model_local):
        if model_config_sha256 is None:
            # hashing today's config.json would pin the checkpoint as it is now, not as it predicted
            raise ValueError(
                f"The result does not record the config.json digest of the local model {model} from scoring time; "
                "score it again with this scorer"
            )
        config["model"] = {"config_json_sha256": model_config_sha256}
    return _digest(config)


def check_op_revision(timing_config, op_revision, dataset_revisions=None, scored_roots=None):
    """Refuse an operation-data revision that the result contradicts.

    Two sources can name the data the estimator read: the timing configuration's systems path (a data cache directory
    named after the dataset commit) and the revisions the scorer recorded from the data pin (``dataset_revisions``,
    keyed by category: ``op-latency``). A data pin replaces the configured paths before the estimator is built, so when
    the runtime reports the resolved revision it is the only source compared (the paths were not read); otherwise the
    paths are checked. A result with neither (an explicit path that names no revision, no pin) cannot be checked: its
    ``op`` pin is asserted by the producer. Returns the sources that checked the pin (``systems_paths``, ``data pin``),
    empty when it was only asserted.

    ``scored_roots`` is what the scorer found at each configured root when it started (``inputs.systems_roots``: the
    real path; the scorer refuses a root that does not exist). The revision is read from those, so a link that was
    retargeted since is not what the result read, and the source is ``systems_paths``. A root the scorer did not record
    (a result from before it did, or a null entry) is resolved here instead, at export time: that still
    refuses a contradiction, but its source is ``systems_paths (export-time)`` (``EXPORT_TIME``), which does not verify
    what the scorer read. A revision in upper case is refused: the revision is lower-case hex. With a restored
    state snapshot the configured roots are not evidence (a packed native snapshot replaces them): the pin is only
    asserted.
    """
    resolved = (dataset_revisions or {}).get("op-latency")
    if resolved is not None:
        if resolved != op_revision:
            raise ValueError(
                f"The pinned operation data {op_revision} differs from the data the estimator resolved: {resolved}"
            )
        return ["data pin"]
    if (timing_config.get("estimator_config") or {}).get("state_snapshot"):
        # a restored state snapshot may carry its own roots (a packed native one replaces systems_paths), so the
        # configured roots are not evidence of what the estimator read: the pin is asserted by the producer
        return []
    configured = timing_config.get("systems_paths") or []
    if scored_roots is not None and (
        not isinstance(scored_roots, list)
        or len(scored_roots) != len(configured)
        or any(not (r is None or isinstance(r, str)) for r in scored_roots)
    ):
        raise ValueError(
            f"inputs.systems_roots {scored_roots!r} does not match systems_paths {configured!r}; score it again"
        )
    # a root the scorer recorded is the directory it found; any other is resolved now: a root that exists is read where
    # it really is (a link named after the revision can point anywhere), one that does not can only be read by its name
    roots, recorded = [], []
    for index, path in enumerate(configured):
        found = scored_roots[index] if scored_roots else None
        recorded.append(found is not None)
        roots.append(found if found is not None else os.path.realpath(path) if os.path.exists(path) else str(path))
    # a ``..`` component can remove the component that names the revision (``/cache/aisim-data-<sha>/../other``), so a
    # path that has one names no revision: which directory it resolves to is not known from the string
    versioned = [p for p in roots if ".." not in Path(p).parts]
    named = {m for path in versioned for m in OP_REVISION_IN_PATH.findall(path)}
    upper = sorted(m for m in named if m != m.lower())
    if upper:
        raise ValueError(f"systems_paths name the revision {upper} in upper case; the revision is lower-case hex")
    unversioned = [p for p in roots if p not in versioned or not OP_REVISION_IN_PATH.search(p)]
    if named and unversioned:
        # the estimator reads the first usable root, which may be one that names no revision
        raise ValueError(f"systems_paths mix a revision-named root with roots that name none: {unversioned[:2]}")
    if len(named) > 1:
        # the estimator reads the first usable root, so which of several revisions it used is not recorded
        raise ValueError(f"systems_paths name several operation-data revisions {sorted(named)}; keep one")
    if named and op_revision not in named:
        raise ValueError(
            f"The pinned operation data {op_revision} differs from the data the result read: {sorted(named)}"
        )
    if not named:
        return []
    bound = all(rec for path, rec in zip(roots, recorded, strict=True) if OP_REVISION_IN_PATH.search(path))
    return ["systems_paths" if bound else EXPORT_TIME]


def check_system_spec(timing_config, spec_path):
    """Refuse a system spec file of other hardware than the cell's ``system``.

    A spec names its data directory after the system (``data_dir: data/h200_sxm``), so a B200 file given for an H200
    cell is caught before its digest enters the prediction identity. The same spec at another path passes; a spec
    without a ``data_dir`` cannot be checked. ``build_record`` additionally compares the digest of the spec with the
    one the scorer recorded (``system_spec_sha256``), which this name check does not see.
    """
    import yaml

    system = timing_config.get("system")
    # a mapping read by the caller is used as it is, so the check and the digest see one read of the file
    spec = spec_path if isinstance(spec_path, dict) else yaml.safe_load(Path(spec_path).read_text(encoding="utf-8"))
    data_dir = spec.get("data_dir") if isinstance(spec, dict) else None
    if system and isinstance(data_dir, str) and Path(data_dir).name != system:
        raise ValueError(f"--system-spec is for {Path(data_dir).name!r}, but the cell's system is {system!r}")


def check_result(result):
    """Refuse anything but the per-cell result of ``score_sglang_steps.py score`` before it is read any further.

    A record describes one cell: its shards, timing configuration and pairs file. The output of ``merge`` pools several
    cells (``pooled_from``) and holds none of those, so it cannot become a record.
    """
    if not isinstance(result, dict):
        raise ValueError("--result must hold the JSON object that score_sglang_steps.py score wrote")
    if "pooled_from" in result:
        raise ValueError(
            f"--result is a merged result (pooled from {result['pooled_from'][:3]}); only the per-cell result of "
            "score_sglang_steps.py score becomes a record"
        )
    if result.get("schema") != SCHEMA:
        raise ValueError(f"--result has schema {result.get('schema')!r}, expected {SCHEMA!r}")
    missing = [key for key in ("label", "seeds", "window", "inputs", "gates_percent", "outputs") if key not in result]
    if missing:
        raise ValueError(f"--result is not a per-cell score result: it lacks {missing}")
    return result


def read_system_spec(path):
    """``(mapping, canonical SHA-256)`` of one read of a system spec YAML."""
    import yaml

    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    return spec, canonical_spec_sha256(spec)


def revision_assumptions(result, code_version, evaluator_revision):
    """Assumptions naming how far ``code_version`` and ``evaluator_revision`` are checked against the scoring run.

    A result records the scorer file's digest and, in a git checkout, its commit and whether the file differed from it
    (``runtime.scorer``), and the installed AISim distribution (``runtime.distribution``). A scorer that ran from a
    committed, unmodified checkout must be the revision the export names; a mismatch means the rows came from other
    code than the record says. The distribution's version does not name a commit, so ``code_version`` stays the
    producer's assertion beside the recorded distribution. A result without the evidence (an older one) records both
    as producer assertions; score it again to verify.
    """
    runtime = result.get("runtime") or {}
    scorer, distribution = runtime.get("scorer"), runtime.get("distribution")
    recorded = scorer.get("git_revision") if isinstance(scorer, dict) else None
    if recorded and scorer.get("file_modified") is False and recorded != evaluator_revision:
        raise ValueError(
            f"--evaluator-revision {evaluator_revision} is not the scorer revision {recorded} that the result recorded"
        )
    checked = bool(recorded) and scorer.get("file_modified") is False
    return [
        Assumption(
            name="evaluator_revision_check",
            value="the scorer ran from this commit, unmodified"
            if checked
            else "asserted by the producer: the result does not name a committed, unmodified scorer",
            status="verified" if checked else "estimated",
            kind="calibration",
        ),
        Assumption(
            name="code_version_check",
            value={"asserted_by_producer": code_version, "evaluated_distribution": distribution},
            status="estimated",
            kind="calibration",
        ),
    ]


def _size(value):
    """A parallel size as an int, or None when it is omitted or not a number (``"unknown"``)."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def effective_parallelism(timing_config):
    """``(tp, ep)`` the estimator is built with, or None for a size that the configuration leaves ambiguous.

    ``tp`` defaults to 1 when omitted, so an omitted value is not the published one. The estimator requires
    ``moe_tp_size`` and ``moe_ep_size`` together and does not infer one from the other, so the expert size is known
    when both are set, and, with neither set, only on a single GPU (``tp * attention_dp * cp_size == 1``). The
    ``tp_size`` and ``attention_dp_size`` spellings are aliases.
    """
    tp = _size(timing_config.get("tp", timing_config.get("tp_size")))
    moe_tp, moe_ep = _size(timing_config.get("moe_tp_size")), _size(timing_config.get("moe_ep_size"))
    if moe_tp is not None and moe_ep is not None:
        return tp, moe_ep
    if moe_tp is None and moe_ep is None and tp is not None:
        dp = max(_size(timing_config.get(key)) or 1 for key in ("attention_dp", "attention_dp_size"))
        if tp * dp * (_size(timing_config.get("cp_size")) or 1) == 1:
            return tp, 1
    return tp, None


def check_identity(timing_config, identity):
    """Refuse a result whose timing configuration declares other hardware or parallelism than the published cell.

    ``identity`` is the manifest's identity (the truth side). The record pairs it with predictions made from the
    timing configuration, so the system, the speculation (``nextn`` or the MTP depth against the published
    ``speculative_num_steps``, which decides how a prefill is timed) and the tensor and expert parallel sizes must
    agree. A size that the
    configuration omits or leaves ambiguous (``effective_parallelism``) is refused when the published cell declares
    it, because the estimator would apply a default. The model is not compared: a configuration may name a local
    checkpoint directory, which the record pins by its ``config.json`` instead.
    """
    aggregated = (identity.get("parallelism") or {}).get("aggregated") or {}
    tp, ep = effective_parallelism(timing_config)
    problems = []
    steps = _size((identity.get("effective_settings") or {}).get("speculative_num_steps"))
    depth = speculation_depth(timing_config)
    if steps is not None and steps != depth:
        problems.append(f"speculation depth: configuration {depth}, published {steps}")
    system, hardware = timing_config.get("system"), identity.get("hardware")
    if system and hardware and system != hardware:
        problems.append(f"system: configuration {system!r}, published {hardware!r}")
    for name, configured, published in (("tp", tp, aggregated.get("tp")), ("ep", ep, aggregated.get("ep"))):
        if published is None:
            continue
        if configured is None:
            problems.append(f"{name}: the configuration omits or leaves it ambiguous, published {published!r}")
        elif configured != published:
            problems.append(f"{name}: configuration {configured!r}, published {published!r}")
    if problems:
        raise ValueError("The timing configuration does not describe the published cell: " + "; ".join(problems))


def op_latency_pin(pin_bytes):
    """``(op data pin, revision)`` from the bytes of ``op_latency_pin.json`` as it is at the record's code version.

    The ``op`` data pin is the SHA-256 of that file (the AISimLab rule shared with the E2E records, so a step and an
    E2E record of one attempt carry the same pin). The revision it names must be a full commit.
    """
    revision = json.loads(pin_bytes)["revision"]
    if not isinstance(revision, str) or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError(f"op_latency_pin.json must name a full 40-hex commit, got {revision!r}")
    return hashlib.sha256(pin_bytes).hexdigest(), revision


def step_inputs(row):
    """The C3 ``inputs_json`` keys of one forward-pass row."""
    return {
        "phase": row["phase"],
        "batch_size": row["batch_size"],
        "num_tokens": row["num_tokens"],
        "context_len": row["context_len"],
        "lanes": row["lanes"],
        "num_draft_tokens": row.get("verify_width") or None,
        "accept_len": row.get("accept_length"),
    }


def exclusion_reason(row):
    reason = row.get("reason") or "no prediction"
    if reason.startswith(("prediction_unsupported:", "prediction_error:")):
        return reason
    return "prediction_error:" + reason[:120]


def build_cases(rows):
    """``(truth rows, per-case rows, exclusions, drops)`` from the forward-level step rows of one cell."""
    truth, per_case, exclusions, drops = [], [], [], Counter()
    for row in rows:
        if row["level"] != "forward":
            continue
        if row["status"] in ("invalid", "dropped"):
            drops[f"{row['status']}: {(row.get('reason') or '')[:60]}"] += 1
            continue
        measured = row["measured_ms"]
        if not (measured is not None and math.isfinite(measured) and measured > 0):
            drops["invalid: non-positive measurement"] += 1
            continue
        truth.append((row["case_id"], step_inputs(row), measured))
        predicted = row["predicted_ms"] if row["status"] == "scored" else None
        per_case.append((row["case_id"], predicted))
        if predicted is None:
            exclusions.append(Exclusion(case_id=row["case_id"], reason=exclusion_reason(row)))
    return truth, per_case, exclusions, dict(drops)


def per_case_table(per_case, path):
    """The C1 findings artifact and its bytes."""
    table = pa.table(
        {
            "case_id": pa.array([c for c, _ in per_case], pa.string()),
            "predicted": pa.array([p for _, p in per_case], pa.float64()),
            "predicted_cached_tokens": pa.array([None] * len(per_case), pa.int64()),
            "predicted_queue_ms": pa.array([None] * len(per_case), pa.float64()),
            "predicted_accept_len": pa.array([None] * len(per_case), pa.float64()),
        }
    )
    written = write_parquet(table, path, PER_CASE_SCHEMA)
    data = written.read_bytes()
    return data, len(per_case)


def build_record(rows, result, manifest, *, work, **kwargs):
    """``(EvalRecord, sidecars)``; see ``_build_record``. The Parquet files are built in a directory of their own under
    ``work`` that is removed afterwards, so exports that share a ``work`` directory cannot read each other's files.

    A directory that cannot be removed is reported with its path: as a warning when the record was built (the record is
    complete, only scratch files remain), as a note on the error that is propagating when it was not.
    """
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="step-record-", dir=work))
    try:
        return _build_record(rows, result, manifest, work=scratch, **kwargs)
    finally:
        active = sys.exc_info()[1]  # the construction error that is propagating, if any (not the handler's own)
        try:
            shutil.rmtree(scratch)
        except OSError as error:
            note = f"the scratch directory {scratch} could not be removed ({error}); remove it by hand"
            if active is None:
                warnings.warn(f"The record was built, but {note}", RuntimeWarning, stacklevel=2)
            else:
                active.add_note(note[0].upper() + note[1:])  # the construction error stays the error


def _build_record(
    rows,
    result,
    manifest,
    *,
    dataset_revision,
    code_version,
    op_latency_pin_bytes,
    spec_sha256,
    evaluator_revision,
    work,
    producer_name,
    created_at=None,
    allow_diagnostic=False,
    pairs_sha256=None,
    notes=(),
    assert_system_spec=False,
):
    """``(EvalRecord, sidecars)`` for one capture configuration; ``work`` is a scratch directory for Parquet files.

    ``pairs_sha256`` is the digest of the pairs file ``rows`` came from; it must be the one the result wrote.
    ``notes`` are ``(name, text)`` estimated-calibration assumptions the producer wants on the record, for example
    a pricing shortcut of the evaluated op model. ``assert_system_spec`` lets a result export that records no digest of
    the system spec the estimator read (a data pin replaced the roots, or the roots were not explicit): the supplied
    spec then enters the prediction identity as the producer's assertion, which the record says. Without it such a
    result is refused, because the identity would name a spec that nothing ties to the predictions.
    """
    work = Path(work)
    check_result(result)
    if not (
        isinstance(manifest.get("artifacts"), list) and manifest.get("identity") and manifest.get("configuration_id")
    ):
        raise ValueError(
            "--manifest must be the aisim-manifest.json of the published configuration (artifacts, identity and "
            "configuration_id), not the shard builder's step-capture/manifest-<run>.json"
        )
    held_out = result["seeds"] == [HELD_OUT_SEED] and result["window"] == "profiling"
    if not allow_diagnostic and not held_out:
        raise ValueError(
            f"Only held-out results (seed 7, profiling window) become records; got seeds {result['seeds']}, "
            f"window {result['window']!r}. Pass allow_diagnostic to write a diagnostic record."
        )
    stray = [r["case_id"] for r in rows if not r["case_id"].startswith(f"{result['label']}:s{r['seed']}:")]
    if stray or any(r["seed"] not in result["seeds"] for r in rows):
        raise ValueError(f"Rows do not belong to the result {result['label']!r}: {stray[:3]}")
    if {r.get("window") for r in rows} != {result["window"]}:
        raise ValueError(f"Rows are not all from the result's {result['window']!r} window")
    written = (result.get("outputs") or {}).get("pairs_sha256")
    if pairs_sha256 is not None and pairs_sha256 != written:
        raise ValueError("The pairs file is not the one the result wrote (SHA-256 differs)")
    read_shards = re.compile(rf"step-capture/seed(\d+)/c\d+/{result['window']}\.jsonl\.gz$")
    outside = sorted(
        path
        for path in result["inputs"]["shards"]
        if not (m := read_shards.search(path)) or int(m.group(1)) not in result["seeds"]
    )
    if outside:
        raise ValueError(f"The result read shards outside its seeds and window: {outside[:3]}")
    artifact_ids = [a["artifact_id"] for a in manifest["artifacts"]]
    repeated = sorted({i for i in artifact_ids if artifact_ids.count(i) > 1})
    if repeated:
        # a dictionary would keep the last hash of a repeated ID, whichever order they came in
        raise ValueError(f"The manifest lists the same artifact more than once: {repeated[:3]}")
    listed = {a["artifact_id"]: a["sha256"] for a in manifest["artifacts"]}
    unlisted = [path for path, digest in result["inputs"]["shards"].items() if listed.get(path) != digest]
    if unlisted:
        raise ValueError(f"The manifest does not list shards {unlisted[:3]} with the hash the result read")
    window_shards = re.compile(rf"step-capture/seed(\d+)/c\d+/{result['window']}\.jsonl\.gz$")
    unscored = sorted(
        path
        for path in listed
        if (m := window_shards.search(path))
        and int(m.group(1)) in result["seeds"]
        and path not in result["inputs"]["shards"]
    )
    if unscored:
        raise ValueError(f"The result did not score {unscored[:3]}, which the manifest lists for its seeds and window")
    timing_config = result["inputs"]["timing_config"]
    op_pin, op_revision = op_latency_pin(op_latency_pin_bytes)
    snapshot = (timing_config.get("estimator_config") or {}).get("state_snapshot")
    if snapshot and not snapshot.get("sha256"):
        # the estimator fills in the manifest digest itself, so a snapshot replaced at the same path would give other
        # predictions under the same prediction identity
        raise ValueError(
            "A result that restored a state snapshot without its sha256 cannot become a record: "
            "pin estimator_config.state_snapshot.sha256 so the identity names the state that predicted"
        )
    mode = estimation_mode(timing_config)
    if timing_config.get("fallback_policy") != "deny":
        # estimation_mode is the request: with fallback allowed the estimator may be a whole-forward one, and the
        # runtime does not report which was selected, so only a configuration that rules fallback out qualifies
        raise ValueError(
            f"A result with fallback_policy {timing_config.get('fallback_policy')!r} cannot become an op_model_step "
            "record: the estimator that ran may not be the operation model; set fallback_policy to 'deny'"
        )
    if mode != "op_level":
        # the identity below pins operation data and phase patterns, not the data of a whole-forward or learned FPM
        raise ValueError(
            f"A result with estimation_mode {mode!r} cannot become an op_model_step record: "
            "its prediction identity pins operation data, so only op_level results qualify"
        )
    op_checked = check_op_revision(
        timing_config,
        op_revision,
        (result.get("runtime") or {}).get("dataset_revisions"),
        result["inputs"].get("systems_roots"),
    )
    check_identity(timing_config, manifest["identity"])
    model_config_sha256 = result["inputs"].get("model_config_sha256")
    model_local = result["inputs"].get("model_local")
    if isinstance(timing_config.get("model"), str) and model_local is None:
        # a bare relative name is a hub ID or a directory depending on the machine that scored it; only the scorer
        # saw which
        raise ValueError(
            "The result does not record whether the SDK read the model as a local directory; "
            "score it again with this scorer"
        )
    resolved_spec = result["inputs"].get("system_spec_sha256")
    if resolved_spec is not None and resolved_spec != spec_sha256:
        # the prediction identity pins the supplied spec, which must be the file the estimator read
        raise ValueError(f"--system-spec ({spec_sha256}) is not the system spec the scorer resolved ({resolved_spec})")
    if resolved_spec is None and not assert_system_spec:
        raise ValueError(
            "The scorer recorded no digest of the system spec the estimator read, so the supplied spec cannot be tied "
            "to the predictions; pass --assert-system-spec to export it as the producer's assertion"
        )
    truth, per_case, exclusions, drops = build_cases(rows)
    if not truth:
        raise ValueError("no scoreable forward-pass cases in the scorer rows")
    truth_artifact = write_truth_table(work / "truth.parquet", truth)
    per_case_bytes, n_rows = per_case_table(per_case, work / "per-case.parquet")
    per_case_sha = hashlib.sha256(per_case_bytes).hexdigest()
    per_case_artifact = Artifact(
        artifact_id="per-case",
        path=f"cases/{per_case_sha}.parquet",
        role="per-case",
        format="parquet",
        schema=PER_CASE_SCHEMA,
        sha256=per_case_sha,
        bytes=len(per_case_bytes),
        rows=n_rows,
    )
    truth_bytes = (work / "truth.parquet").read_bytes()
    truth_artifact = truth_artifact.model_copy(update={"path": f"truth/{truth_artifact.sha256}.parquet"})
    identity = Identity.model_validate(manifest["identity"])
    gates = result.get("gates_percent") or {}
    in_truth = {case_id for case_id, _, _ in truth}
    accept = [
        r["accept_length"]
        for r in rows
        if r["level"] == "forward" and r["case_id"] in in_truth and r.get("accept_length") is not None
    ]
    cases = [(c, t, p) for (c, _, t), (_, p) in zip(truth, per_case, strict=True)]
    scored = compute_results(cases, exclusions)
    assumptions = [
        Assumption(name="seed", value=sorted(result["seeds"]), status="verified", kind="truth"),
        Assumption(name="window", value=result["window"], status="verified", kind="truth"),
        Assumption(name="truth_drops", value=drops, status="verified", kind="truth"),
        Assumption(name="phase_gates_percent", value=gates, status="verified", kind="calibration"),
        Assumption(
            name="timing_config_sha256",
            value=timing_config_pin(timing_config, model_config_sha256, model_local),
            status="verified",
            kind="calibration",
        ),
        Assumption(
            name="op_data_revision_check",
            value=op_checked or "asserted by the producer",
            # a root resolved only at export (not recorded when the scorer ran) does not verify the data that was read
            status="verified" if set(op_checked) - {EXPORT_TIME} else "estimated",
            kind="calibration",
        ),
        Assumption(
            name="system_spec_check",
            value="the supplied spec is the one the scorer resolved"
            if resolved_spec is not None
            else "asserted by the producer (--assert-system-spec): the scorer could not name the loaded spec",
            status="verified" if resolved_spec is not None else "estimated",
            kind="calibration",
        ),
        *revision_assumptions(result, code_version, evaluator_revision),
        *(Assumption(name=name, value=text, status="estimated", kind="calibration") for name, text in notes),
    ]
    if not held_out:
        # a score on the calibration seed or the warm-up window is not the held-out accuracy of its cell: say so, so
        # that a reader that shows one accuracy per cell can leave it out
        assumptions.append(Assumption(name=DIAGNOSTIC_ASSUMPTION, value=True, status="verified", kind="truth"))
    if accept and math.isfinite(mean_accept := sum(accept) / len(accept)):  # a sum of finite values can overflow
        assumptions.append(
            Assumption(name="measured_accept_len_mean", value=mean_accept, status="verified", kind="truth")
        )
    record = EvalRecord(
        schema_version="aisim-eval/v1",
        prediction=PredictionIdentity.build(
            CODE_PATH,
            {
                "op": op_pin,
                "timing_config": timing_config_pin(timing_config, model_config_sha256, model_local),
                "phase_ops": _digest(result["inputs"].get("phase_ops") or {}),
            },
            spec_sha256,
            code_version,
        ),
        truth=TruthIdentity(
            layer="fpm",
            snapshot_id=dataset_revision,
            configuration_ids=[manifest["configuration_id"]],
            identity=identity,
            artifacts=[truth_artifact],
            truth_table_artifact_id="truth-table",
        ),
        results=scored,
        assumptions=assumptions,
        simulation_cost=SimulationCost(wall_seconds=None, gpu_seconds=0.0),
        producer=Producer(kind="agent", name=producer_name, skill="aisim-eval", evaluator_revision=evaluator_revision),
        tier="submitted",
        created_at=created_at or dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        findings=[per_case_artifact],
    )
    return record, {truth_artifact.path: truth_bytes, per_case_artifact.path: per_case_bytes}


def parse_pairs(data):
    """The step rows of the bytes of one ``--pairs-out`` file."""
    with gzip.open(io.BytesIO(data), "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def read_pairs(path):
    return parse_pairs(Path(path).read_bytes())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", required=True, type=Path, help="score_sglang_steps --pairs-out of one cell")
    parser.add_argument("--result", required=True, type=Path, help="score_sglang_steps result of the same cell")
    parser.add_argument(
        "--manifest", required=True, type=Path, help="aisim-manifest.json of the published configuration"
    )
    parser.add_argument("--dataset-revision", required=True, help="aisim-data commit that holds the configuration")
    parser.add_argument("--code-version", required=True, help="full aisim commit SHA the prediction ran at")
    parser.add_argument(
        "--op-latency-pin",
        required=True,
        type=Path,
        help="op_latency_pin.json as it is at --code-version (its SHA-256 is the op data pin)",
    )
    parser.add_argument("--system-spec", required=True, type=Path, help="system spec YAML of the cell's hardware")
    parser.add_argument("--evaluator-revision", required=True, help="commit of the scorer that produced the rows")
    parser.add_argument("--root", required=True, type=Path, help="dataset root; the record goes under eval/")
    parser.add_argument("--work", type=Path, help="scratch directory for the Parquet files")
    parser.add_argument("--producer-name", required=True, help="producer name recorded on the record")
    parser.add_argument(
        "--assumption",
        action="append",
        default=[],
        metavar="NAME=TEXT",
        help="estimated-calibration assumption to record, for example a pricing shortcut of the evaluated op model",
    )
    parser.add_argument("--allow-diagnostic", action="store_true", help="write a calibration-seed or warm-up record")
    parser.add_argument(
        "--assert-system-spec",
        action="store_true",
        help="export a result with no recorded system spec digest, --system-spec being the producer's assertion",
    )
    args = parser.parse_args(argv)
    started = time.monotonic()
    result = check_result(json.loads(args.result.read_text(encoding="utf-8")))  # refused before the pairs are read
    pairs_bytes = args.pairs.read_bytes()  # one read: the exported rows are the bytes that were hashed
    spec, spec_digest = read_system_spec(
        args.system_spec
    )  # one read: the hardware check and the digest see the same file
    check_system_spec(result["inputs"]["timing_config"], spec)

    with tempfile.TemporaryDirectory() as scratch:
        notes = []
        for item in args.assumption:
            name, sep, text = item.partition("=")
            if not sep or not name or not text:
                raise SystemExit(f"--assumption expects NAME=TEXT, got {item!r}")
            notes.append((name, text))
        record, sidecars = build_record(
            parse_pairs(pairs_bytes),
            result,
            json.loads(args.manifest.read_text(encoding="utf-8")),
            dataset_revision=args.dataset_revision,
            code_version=args.code_version,
            op_latency_pin_bytes=args.op_latency_pin.read_bytes(),
            spec_sha256=spec_digest,
            evaluator_revision=args.evaluator_revision,
            work=args.work or scratch,
            producer_name=args.producer_name,
            allow_diagnostic=args.allow_diagnostic,
            pairs_sha256=hashlib.sha256(pairs_bytes).hexdigest(),
            notes=notes,
            assert_system_spec=args.assert_system_spec,
        )
        path = write_record(args.root, record, sidecars=sidecars)
    print(
        f"{path} ({time.monotonic() - started:.1f} s): {record.results.n_scored}/{record.results.n_total} cases scored"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
