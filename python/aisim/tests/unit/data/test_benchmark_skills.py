# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dry-run walkthrough of the onboarding skill helpers on fixtures (no GPUs, no network).

aisim-onboard: plan (catalog) -> record GPU time (sacct and Kubernetes documents);
aisim-onboard-validate: store, verify and attest an eval record. This exercises the
deterministic checks the skills call; it does not replace a run on a real model and GPU.
"""

import hashlib
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

from aisim_core.data import Artifact, _verify
from aisim_core.data.catalog import build_catalog
from aisim_core.data.eval import (
    EvalRecord,
    PredictionIdentity,
    current_records,
    load_record,
    record_dir,
    verify_record,
    write_record,
)
from tests.unit.data.test_catalog import (
    NEW,
    dataset,  # noqa: F401  (fixture)
)
from tests.unit.data.test_eval import _predict
from tests.unit.data.test_eval import built as built_record  # noqa: F401  (fixture)

pytestmark = pytest.mark.unit

SKILLS = Path(__file__).resolve().parents[5] / ".agents" / "skills"
QWEN = "Qwen/Qwen3-32B"
# The skills that hold the stages of the retired aisim-benchmark and aisim-agentx-collect skills:
# (references their SKILL.md links, helper scripts, sibling skills their SKILL.md links).
SUCCESSORS = {
    "aisim-onboard": (
        ("plan", "gpu-jobs", "library"),
        ("plan_catalog.py", "record_gpu_time.py"),
        ("aisim-onboard-validate", "aisim-dev-publish-aisim-data"),
    ),
    "aisim-onboard-validate": (
        ("evaluate", "scoring", "record-fields", "agentx-collect"),
        ("check_eval_record.py",),
        (),
    ),
    "aisim-dev-publish-aisim-data": ((), (), ()),
}
# Retired skill names: no skill folder or link may start with one. The AgentX gap checks now live
# in aisim-gaps-no-gpu (references/agentic-replay.md) and aisim-gaps-with-gpu.
RETIRED = ("aisim-benchmark", "aisim-agentx-collect", "aisim-agentx-gap-debug", "aisim-gaps-agentx")


def _script(skill: str, name: str):
    path = SKILLS / skill / "scripts" / name
    spec = importlib.util.spec_from_file_location(name[:-3], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_retired_skills_are_gone():
    for root in (SKILLS, SKILLS.parents[1] / ".claude" / "skills"):
        assert not [path.name for path in root.iterdir() if path.name.startswith(RETIRED)]


@pytest.mark.parametrize("name", sorted(SUCCESSORS))
def test_skill_frontmatter_and_links(name):
    skill = SKILLS / name
    references, scripts, siblings = SUCCESSORS[name]
    text = (skill / "SKILL.md").read_text(encoding="utf-8")
    assert re.match(rf"---\nname: {name}\ndescription: .+\n", text)
    assert len(text.splitlines()) < 500  # an entry point; the detail lives in references/
    assert (skill / "agents" / "openai.yaml").is_file()
    link = SKILLS.parents[1] / ".claude" / "skills" / name
    assert link.is_symlink() and link.resolve() == skill.resolve()
    for stage in references:
        assert f"references/{stage}.md" in text
        assert (skill / "references" / f"{stage}.md").is_file()
    for script in scripts:
        assert (skill / "scripts" / script).is_file()
    for sibling in siblings:
        assert f"../{sibling}/SKILL.md" in text


def test_plan_groups_cells_and_budget(built_catalog, capsys):
    root, systems = built_catalog
    plan = _script("aisim-onboard", "plan_catalog.py")
    assert (
        plan.main(
            [
                "--dataset-root",
                str(root),
                "--hardware",
                "b200_sxm",
                "--model",
                QWEN,
                "--gpus",
                "8",
                "--wall-hours",
                "2",
                "--prediction-fingerprint",
                PredictionIdentity.build("fpm_interpolation", {"p": "b" * 64}, NEW).fingerprint,
            ]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    cells = out["cells"]
    assert {(c["layer"], c["model"]) for c in cells["reuse"]} == {("fpm", QWEN), ("e2e", QWEN)}
    assert out["budget"]["authority"] == "estimated" and out["budget"]["gpu_seconds"] == 8 * 2 * 3600 * 1.25
    assert out["prior_recorded_gpu_seconds"] == 2400.0
    assert plan.main(["--dataset-root", str(root / "missing"), "--hardware", "b200_sxm"]) == 2


def test_plan_rejects_bad_budget_and_reports_unknown_model_and_zero_gpu_time(built_catalog, capsys):
    root, _ = built_catalog
    plan = _script("aisim-onboard", "plan_catalog.py")
    base = ["--dataset-root", str(root), "--hardware", "b200_sxm"]
    for bad in (
        ["--gpus", "8"],
        ["--wall-hours", "2"],
        ["--gpus", "0", "--wall-hours", "2"],
        ["--gpus", "8", "--wall-hours", "-1"],
        ["--gpus", "8", "--wall-hours", "nan"],
        ["--gpus", "8", "--wall-hours", "2", "--retry-margin", "-1"],
        ["--gpus", "8", "--wall-hours", "2", "--retry-margin", "inf"],
    ):
        with pytest.raises(SystemExit) as exc:
            plan.main([*base, *bad])
        assert exc.value.code == 2
    capsys.readouterr()
    assert plan.main([*base, "--model", "Brand/New-Model"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert {c["layer"] for c in out["not_in_catalog"]} == {"fpm", "e2e"}


@pytest.fixture
def built_catalog(dataset):  # noqa: F811
    root, systems = dataset
    # Synthetic tier labels for planner tests, not an attestation of real measurements.
    for path in root.glob("eval/**/*.json"):
        record = load_record(path)
        path.unlink()
        write_record(root, _with_catalog_tier(record, "verified"))
    build_catalog(root, systems_dir=systems)
    return root, systems


def _with_catalog_tier(record, tier):
    doc = record.model_dump(by_alias=True)
    doc.update(tier=tier, verification=None)
    if tier != "submitted":
        doc["verification"] = {
            "verifier_version": "synthetic-planner-fixture",
            "recomputed_fingerprint": record.prediction.fingerprint,
            "verified_record_id": record.record_id,
        }
    return EvalRecord.model_validate(doc)


@pytest.mark.parametrize("tier,reuse", [("submitted", False), ("verified", True), ("qualified", True)])
def test_planner_reuse_requires_verified_tier(built_catalog, capsys, tier, reuse):
    root, systems = built_catalog
    for path in root.glob("eval/**/*.json"):
        record = load_record(path)
        if record.truth.layer == "fpm" and record.truth.identity.model == QWEN:
            path.unlink()
            write_record(root, _with_catalog_tier(record, tier))
    build_catalog(root, systems_dir=systems)
    fingerprint = PredictionIdentity.build("fpm_interpolation", {"p": "b" * 64}, NEW).fingerprint
    tool = _script("aisim-onboard", "plan_catalog.py")
    assert (
        tool.main(
            [
                "--dataset-root",
                str(root),
                "--hardware",
                "b200_sxm",
                "--model",
                QWEN,
                "--layer",
                "fpm",
                "--prediction-fingerprint",
                fingerprint,
            ]
        )
        == 0
    )
    cells = json.loads(capsys.readouterr().out)["cells"]
    assert {r["layer"] for r in cells["reuse"]} == ({"fpm"} if reuse else set())
    assert {r["layer"] for r in cells["evaluate_only"]} == (set() if reuse else {"fpm"})


SACCT_HEADER = "JobID|JobName|State|Submit|Start|End|ElapsedRaw|Elapsed|NNodes|AllocTRES"
SACCT = "\n".join(
    [
        SACCT_HEADER,
        "1|b|FAILED|2026-01-01T00:00:00|2026-01-01T00:00:00|2026-01-01T00:10:00|600|00:10:00|1|gres/gpu=8",
        "2|b|COMPLETED|2026-01-01T00:20:00|2026-01-01T01:00:00|2026-01-01T02:00:00|3600|01:00:00|1|gres/gpu=8",
        "2.batch|batch|COMPLETED|2026-01-01T01:00:00|2026-01-01T01:00:00|2026-01-01T02:00:00|3600|01:00:00|1|gres/gpu=8",
    ]
)


def test_record_gpu_time_slurm_and_unfinished(tmp_path, capsys):
    tool = _script("aisim-onboard", "record_gpu_time.py")
    sacct = tmp_path / "sacct.txt"
    sacct.write_text(SACCT + "\n")
    assert tool.main(["slurm", "--sacct", str(sacct), "--gpu-type", "b200"]) == 0
    out = json.loads(capsys.readouterr().out)
    gt = out["gpu_time"]
    assert gt["authority"] == "measured" and gt["gpu_seconds"] == 3600 * 8
    assert gt["failed"]["gpu_seconds"] == 600 * 8 and gt["failed"]["count"] == 1
    assert out["findings"]["qualification"] == []

    sacct.write_text(SACCT_HEADER + "\n3|b|RUNNING|x|x|Unknown|10|00:00:10|1|gres/gpu=8\n")
    assert tool.main(["slurm", "--sacct", str(sacct)]) == 2  # not final: no number invented


def test_requeued_attempt_with_same_job_id_is_a_retry_not_the_result():
    from aisim_core.data.gpu_time import gpu_time_from_sacct

    text = "\n".join(
        [
            SACCT_HEADER,
            "7|b|REQUEUED|2026-01-01T00:00:00|2026-01-01T00:00:00|2026-01-01T00:10:00|600|00:10:00|1|gres/gpu=8",
            "7|b|COMPLETED|2026-01-01T00:20:00|2026-01-01T01:00:00|2026-01-01T02:00:00|3600|01:00:00|1|gres/gpu=8",
        ]
    )
    gt = gpu_time_from_sacct(text)
    assert gt.retried is not None and gt.retried.count == 1 and gt.gpu_seconds == 3600 * 8


@pytest.mark.parametrize("container_times", [True, False])
def test_record_gpu_time_kubernetes(tmp_path, capsys, container_times):
    tool = _script("aisim-onboard", "record_gpu_time.py")
    job = {
        "metadata": {"name": "j", "namespace": "ns", "uid": "job-a"},
        "status": {
            "succeeded": 1,
            "conditions": [{"type": "Complete", "status": "True"}],
            "startTime": "2025-12-31T23:00:00Z",
            "completionTime": "2026-01-01T00:30:00Z",
        },
        "spec": {"template": {"spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "4"}}}]}}},
    }
    pod = {
        "metadata": {"name": "j-abc", "ownerReferences": [{"kind": "Job", "uid": "job-a"}]},
        "spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "4"}}}]},
        "status": {
            "phase": "Succeeded",
            "containerStatuses": [
                {"state": {"terminated": {"startedAt": "2026-01-01T00:00:00Z", "finishedAt": "2026-01-01T00:30:00Z"}}}
            ],
        },
    }
    if not container_times:
        del pod["status"]["containerStatuses"]
    (tmp_path / "job.json").write_text(json.dumps(job))
    (tmp_path / "pods.json").write_text(json.dumps({"items": [pod]}))
    if not container_times:
        assert tool.main(["k8s", "--job", str(tmp_path / "job.json"), "--pods", str(tmp_path / "pods.json")]) == 2
        captured = capsys.readouterr()
        assert not captured.out and "no terminated container times" in captured.err
        return
    assert tool.main(["k8s", "--job", str(tmp_path / "job.json"), "--pods", str(tmp_path / "pods.json")]) == 0
    gt = json.loads(capsys.readouterr().out)["gpu_time"]
    assert gt["gpu_count"] == 4 and gt["gpu_seconds"] == 1800 * 4 and gt["gpu_type"] is None
    pod["metadata"]["ownerReferences"][0]["uid"] = "job-b"
    (tmp_path / "pods.json").write_text(json.dumps({"items": [pod]}))
    assert tool.main(["k8s", "--job", str(tmp_path / "job.json"), "--pods", str(tmp_path / "pods.json")]) == 2
    assert "owner" in capsys.readouterr().err


@pytest.mark.parametrize("restarts", [0, 1])
def test_record_gpu_time_rejects_restarted_pods(tmp_path, capsys, restarts):
    tool = _script("aisim-onboard", "record_gpu_time.py")
    job = {
        "metadata": {"name": "j", "namespace": "ns", "uid": "job-a"},
        "status": {"succeeded": 1, "conditions": [{"type": "Complete", "status": "True"}]},
        "spec": {"template": {"spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "4"}}}]}}},
    }
    pod = {
        "metadata": {"name": "j-abc", "ownerReferences": [{"kind": "Job", "uid": "job-a"}]},
        "spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "4"}}}]},
        "status": {
            "phase": "Succeeded",
            # A failed 30-minute attempt preceded this 10-minute one; its GPU time is not in the terminated state.
            "containerStatuses": [
                {
                    "restartCount": restarts,
                    "state": {
                        "terminated": {"startedAt": "2026-01-01T00:20:00Z", "finishedAt": "2026-01-01T00:30:00Z"}
                    },
                }
            ],
        },
    }
    (tmp_path / "job.json").write_text(json.dumps(job))
    (tmp_path / "pods.json").write_text(json.dumps({"items": [pod]}))
    status = tool.main(["k8s", "--job", str(tmp_path / "job.json"), "--pods", str(tmp_path / "pods.json")])
    captured = capsys.readouterr()
    if restarts:
        assert status == 2 and not captured.out and "restarted" in captured.err
    else:
        assert status == 0 and json.loads(captured.out)["gpu_time"]["gpu_seconds"] == 600 * 4


@pytest.mark.parametrize("restarts", [0, 1])
def test_record_gpu_time_rejects_a_restarted_failed_pod_before_its_replacement(tmp_path, capsys, restarts):
    tool = _script("aisim-onboard", "record_gpu_time.py")
    job = {
        "metadata": {"name": "j", "namespace": "ns", "uid": "job-a"},
        "status": {"succeeded": 1, "conditions": [{"type": "Complete", "status": "True"}]},
        "spec": {"template": {"spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "4"}}}]}}},
    }

    def pod(name, phase, start, end, restart_count):
        return {
            "metadata": {"name": name, "ownerReferences": [{"kind": "Job", "uid": "job-a"}]},
            "spec": {"containers": [{"resources": {"limits": {"nvidia.com/gpu": "4"}}}]},
            "status": {
                "phase": phase,
                "containerStatuses": [
                    {"restartCount": restart_count, "state": {"terminated": {"startedAt": start, "finishedAt": end}}}
                ],
            },
        }

    # The failed Pod's final 10-minute execution is all the parser sees; a restart hid an earlier 30-minute one.
    failed = pod("j-a", "Failed", "2026-01-01T00:20:00Z", "2026-01-01T00:30:00Z", restarts)
    replacement = pod("j-b", "Succeeded", "2026-01-01T00:40:00Z", "2026-01-01T01:00:00Z", 0)
    (tmp_path / "job.json").write_text(json.dumps(job))
    (tmp_path / "pods.json").write_text(json.dumps({"items": [failed, replacement]}))
    status = tool.main(["k8s", "--job", str(tmp_path / "job.json"), "--pods", str(tmp_path / "pods.json")])
    captured = capsys.readouterr()
    if restarts:
        assert status == 2 and not captured.out and "restarted" in captured.err
    else:
        assert status == 0 and json.loads(captured.out)["gpu_time"]["failed"]["gpu_seconds"] == 600 * 4


@pytest.mark.parametrize(
    "job,pods",
    [
        ('{"metadata":', "[]"),
        ("[]", "[]"),
        ('{"metadata":{"uid":"j"}}', "[1]"),
        ('{"metadata":{"uid":"j"}}', '{"items":null}'),
        (None, "[]"),
        ('{"metadata":{"uid":"j"}}', None),
    ],
)
def test_gpu_time_bad_input_returns_status_two(tmp_path, capsys, job, pods):
    tool = _script("aisim-onboard", "record_gpu_time.py")
    for name, text in (("job", job), ("pods", pods)):
        if text is not None:
            (tmp_path / f"{name}.json").write_text(text)
    assert tool.main(["k8s", "--job", str(tmp_path / "job.json"), "--pods", str(tmp_path / "pods.json")]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.startswith("error:")
    assert tool.main(["slurm", "--sacct", str(tmp_path / "missing.txt")]) == 2


def test_store_verify_attest_walkthrough(built_record, tmp_path, capsys):  # noqa: F811
    root, record = built_record
    path = write_record(root, record)
    tool = _script("aisim-onboard-validate", "check_eval_record.py")

    assert tool.main([str(path)]) == 0  # load + findings only
    info = json.loads(capsys.readouterr().out)
    assert info["tier"] == "submitted" and info["gpu_time_findings"]["qualification"][0]["severity"] == "error"

    good = tmp_path / "good.py"
    good.write_text(
        "from __future__ import annotations\nfrom dataclasses import dataclass\n"
        "@dataclass\nclass Predictor:\n    scale: float = 1.1\n"
        "def predict(inputs):\n"
        "    return inputs['tokens'] * Predictor().scale + (5.0 if inputs['tokens'] == 40 else 0.0)\n"
        f"def fingerprint():\n    return {record.prediction.fingerprint!r}\n"
    )
    assert tool.main([str(path), "--truth-root", str(root), "--predictor", str(good), "--attest-root", str(root)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verification"]["ok"] and out["verified_record_id"]
    assert [r.tier for r in current_records(path.parent)] == ["verified"]

    from aisim_core.data.eval import attest
    from aisim_core.data.gpu_time import GpuTime

    verified = load_record(out["verified_record_path"])
    recorded = verified.model_copy(
        update={
            "gpu_time": GpuTime(authority="measured", gpu_count=4, wall_seconds=1.0),
            "supersedes": verified.record_id,
        }
    )
    write_record(root, recorded)
    qualified = attest(
        recorded, verify_record(recorded, root, _predict, recorded.prediction.fingerprint), tier="qualified"
    )
    qualified_path = write_record(root, qualified)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(SystemExit) as exc:
        tool.main([str(qualified_path), "--predictor", str(good), "--attest-root", str(root)])
    assert exc.value.code == 2
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    assert [r.tier for r in current_records(path.parent)] == ["qualified"]
    assert tool.main([str(qualified_path), "--truth-root", str(root), "--predictor", str(good)]) == 0
    assert json.loads(capsys.readouterr().out)["verification"]["ok"]

    bad = tmp_path / "bad.py"
    bad.write_text(good.read_text().replace("1.1", "1.5"))
    assert tool.main([str(path), "--truth-root", str(root), "--predictor", str(bad)]) == 1
    assert _predict({"tokens": 10}) == pytest.approx(11.0)


@pytest.mark.parametrize("status", ["partial", "failed"])
def test_incomplete_attempt_is_verified_but_not_attested(built_record, tmp_path, capsys, status):  # noqa: F811
    root, record = built_record
    record = record.model_copy(update={"status": status, "status_reason": "synthetic interrupted attempt"})
    path = write_record(root, record)
    predictor = tmp_path / "predictor.py"
    predictor.write_text(
        "def predict(inputs):\n    return inputs['tokens'] * 1.1 + (5.0 if inputs['tokens'] == 40 else 0.0)\n"
        f"def fingerprint():\n    return {record.prediction.fingerprint!r}\n"
    )
    destination = tmp_path / "attested"
    tool = _script("aisim-onboard-validate", "check_eval_record.py")
    assert (
        tool.main(
            [str(path), "--truth-root", str(root), "--predictor", str(predictor), "--attest-root", str(destination)]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["verification"]["ok"] and out["status"] == status
    assert "verified_record_id" not in out and "verified_record_path" not in out
    assert not destination.exists() and load_record(path) == record


@pytest.mark.parametrize("has_previous", [False, True, None])
def test_failed_predictor_import_restores_module(tmp_path, monkeypatch, has_previous):
    tool = _script("aisim-onboard-validate", "check_eval_record.py")
    previous = None if has_previous is None else object()
    if has_previous is not False:
        monkeypatch.setitem(sys.modules, "benchmark_predictor", previous)
    else:
        monkeypatch.delitem(sys.modules, "benchmark_predictor", raising=False)
    predictor = tmp_path / "broken.py"
    predictor.write_text("raise RuntimeError('synthetic import failure')\n")
    with pytest.raises(RuntimeError, match="synthetic import failure"):
        tool._load_predictor(predictor)
    assert sys.modules.get("benchmark_predictor") is (previous if has_previous else None)
    assert ("benchmark_predictor" in sys.modules) == (has_previous is not False)


def test_attestation_requires_a_predictor_and_copies_the_predecessor(built_record, tmp_path, capsys):  # noqa: F811
    root, record = built_record
    finding_bytes = b'{"reason":"fixture interruption"}'
    (root / "findings.json").write_bytes(finding_bytes)
    finding = Artifact(
        artifact_id="findings",
        path="findings.json",
        role="findings",
        format="json",
        schema="fixture-findings/v1",
        sha256=hashlib.sha256(finding_bytes).hexdigest(),
        bytes=len(finding_bytes),
    )
    previous = record.model_copy(
        update={"status": "failed", "status_reason": "temporary fixture failure", "findings": [finding]}
    )
    write_record(root, previous)
    record = record.model_copy(update={"supersedes": previous.record_id})
    path = write_record(root, record)
    tool = _script("aisim-onboard-validate", "check_eval_record.py")
    dest = tmp_path / "separate-dataset"
    with pytest.raises(SystemExit) as exc:
        tool.main([str(path), "--attest-root", str(dest)])
    assert exc.value.code == 2 and not dest.exists()
    predictor = tmp_path / "predictor.py"
    predictor.write_text(
        "def predict(inputs):\n    return inputs['tokens'] * 1.1 + (5.0 if inputs['tokens'] == 40 else 0.0)\n"
        f"def fingerprint():\n    return {record.prediction.fingerprint!r}\n"
    )
    assert tool.main([str(path), "--truth-root", str(root), "--predictor", str(predictor)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["verification"]["ok"] and "verified_record_path" not in info
    assert (
        tool.main([str(path), "--truth-root", str(root), "--predictor", str(predictor), "--attest-root", str(dest)])
        == 0
    )
    verified = load_record(json.loads(capsys.readouterr().out)["verified_record_path"])
    assert verified.supersedes == record.record_id
    predecessor = next(dest.rglob(f"{record.record_id}.json"))
    assert load_record(predecessor) == record and path.is_file()
    assert load_record(predecessor.parent / f"{previous.record_id}.json") == previous
    shutil.rmtree(root / "eval")
    for artifact in record.truth.artifacts:
        (root / artifact.path).unlink()
    (root / finding.path).unlink()
    assert _verify(predecessor.parent, finding).read_bytes() == finding_bytes
    assert verify_record(verified, predecessor.parent, _predict, verified.prediction.fingerprint).ok
    for historical in (previous, record):
        assert verify_record(historical, predecessor.parent, _predict, historical.prediction.fingerprint).ok


def test_attestation_rejects_conflicting_destination_artifact(built_record, tmp_path):  # noqa: F811
    root, record = built_record
    path = write_record(root, record)
    from aisim_core.data.eval import record_dir

    destination = tmp_path / "attested"
    target = record_dir(destination, record.truth.identity) / record.truth.artifacts[0].path
    target.parent.mkdir(parents=True)
    target.write_bytes(b"conflicting bytes")
    predictor = tmp_path / "predict.py"
    predictor.write_text(
        "def predict(inputs):\n    return inputs['tokens'] * 1.1 + (5.0 if inputs['tokens'] == 40 else 0.0)\n"
        f"def fingerprint():\n    return {record.prediction.fingerprint!r}\n"
    )
    with pytest.raises(ValueError, match="integrity mismatch"):
        _script("aisim-onboard-validate", "check_eval_record.py").main(
            [str(path), "--truth-root", str(root), "--predictor", str(predictor), "--attest-root", str(destination)]
        )
    assert target.read_bytes() == b"conflicting bytes" and not list(destination.rglob("*.json"))


@pytest.mark.parametrize("same_content", [False, True])
def test_concurrent_attestations_never_replace_published_artifacts(built_record, tmp_path, monkeypatch, same_content):  # noqa: F811
    root, record = built_record
    tool = _script("aisim-onboard-validate", "check_eval_record.py")
    content = b'{"writer":"A"}'
    (root / "finding.json").write_bytes(content)
    finding = Artifact(
        artifact_id="finding", path="finding.json", role="finding", format="json", schema="finding/v1",
        sha256=hashlib.sha256(content).hexdigest(), bytes=len(content),
    )  # fmt: skip
    record = record.model_copy(update={"findings": [finding]})
    first_path = write_record(root, record)
    second_root = tmp_path / "writer-b"
    second_root.mkdir()
    for artifact in record.truth.artifacts:
        shutil.copyfile(root / artifact.path, second_root / artifact.path)
    other_content = content if same_content else b'{"writer":"B"}'
    (second_root / finding.path).write_bytes(other_content)
    other_finding = finding.model_copy(update={"sha256": hashlib.sha256(other_content).hexdigest()})
    other_record = record.model_copy(update={"findings": [other_finding]})
    second_path = write_record(second_root, other_record)
    predictor = tmp_path / "predict.py"
    predictor.write_text(
        "def predict(inputs):\n    return inputs['tokens'] * 1.1 + (5.0 if inputs['tokens'] == 40 else 0.0)\n"
        f"def fingerprint():\n    return {record.prediction.fingerprint!r}\n"
    )
    destination = tmp_path / "attested"
    target = record_dir(destination, record.truth.identity) / finding.path
    original = tool.write_record
    winners = []

    def interleave(root, item, **kwargs):
        # A competing writer publishes its own finding at the same path after this attestation's preflight.
        if not winners:
            winners.append(other_record.record_id)
            assert (
                tool.main(
                    [
                        str(second_path),
                        "--truth-root",
                        str(second_root),
                        "--predictor",
                        str(predictor),
                        "--attest-root",
                        str(destination),
                    ]
                )
                == 0
            )
        return original(root, item, **kwargs)

    monkeypatch.setattr(tool, "write_record", interleave)
    args = [
        str(first_path),
        "--truth-root",
        str(root),
        "--predictor",
        str(predictor),
        "--attest-root",
        str(destination),
    ]
    if same_content:
        assert tool.main(args) == 0
    else:
        with pytest.raises(FileExistsError, match="refusing to overwrite"):
            tool.main(args)
    assert winners and target.read_bytes() == other_content
    assert not list(destination.rglob("*.tmp"))
    for path in destination.rglob("*.json"):
        if path == target:
            continue
        published = load_record(path)
        for artifact in [*published.truth.artifacts, *published.findings]:
            _verify(path.parent, artifact)
        assert verify_record(published, path.parent, _predict, published.prediction.fingerprint).ok


def test_planner_requires_current_fingerprint_and_reads_only_selected_layer(built_catalog, capsys, monkeypatch):
    root, _ = built_catalog
    plan = _script("aisim-onboard", "plan_catalog.py")
    original_glob = Path.glob

    def glob(path, pattern):
        paths = list(original_glob(path, pattern))
        if path == root and pattern == "eval/**/*.json":
            paths.sort(key=lambda p: load_record(p).truth.identity.model == QWEN)
        return iter(paths)

    monkeypatch.setattr(Path, "glob", glob)
    records = [load_record(p) for p in root.glob("eval/**/*.json")]
    assert records[0].truth.identity.model != QWEN
    record = next(r for r in records if r.truth.layer == "fpm" and r.truth.identity.model == QWEN)
    base = ["--dataset-root", str(root), "--hardware", "b200_sxm", "--model", QWEN, "--layer", "fpm"]
    for fingerprints, reuse in [([], False), (["0" * 64], False), ([record.prediction.fingerprint], True)]:
        argv = [*base, *[v for f in fingerprints for v in ("--prediction-fingerprint", f)]]
        assert plan.main(argv) == 0
        cells = json.loads(capsys.readouterr().out)["cells"]
        assert bool(cells["reuse"]) is reuse
        assert bool(cells["evaluate_only"]) is not reuse
    op = root / "catalog/op-latency/b200_sxm.parquet"
    op.parent.mkdir(exist_ok=True)
    op.write_bytes(b"incompatible schema")
    assert plan.main(base) == 0
    capsys.readouterr()
    with pytest.raises(ValueError, match="Parquet"):
        plan.main(base[:-2])  # an unfiltered plan still consumes op coverage


def test_evaluation_reuse_requires_complete_status_and_matching_behavior(built_record):  # noqa: F811
    root, record = built_record
    for status in ("failed", "partial"):
        previous = record.model_copy(update={"status": status, "status_reason": "temporary unavailable input"})
        path = write_record(root / status, previous)
        current = current_records(path.parent)
        assert previous in current and not [r for r in current if r.status == "complete"]
        retry = record.model_copy(update={"supersedes": previous.record_id})
        write_record(root / status, retry)
        assert retry in current_records(path.parent) and previous not in current_records(path.parent)
    identity = PredictionIdentity.build("fpm_interpolation", {"p": "b" * 64}, "a" * 64, code_version="behavior-v1")
    assert identity == PredictionIdentity.build(
        "fpm_interpolation", {"p": "b" * 64}, "a" * 64, code_version="behavior-v1"
    )
    assert (
        identity.fingerprint
        != PredictionIdentity.build(
            "fpm_interpolation", {"p": "b" * 64}, "a" * 64, code_version="behavior-v2"
        ).fingerprint
    )


def test_partial_accuracy_is_evaluate_only_and_catalog_download_is_sufficient(built_catalog, tmp_path, capsys):
    from aisim_core.data.catalog import Catalog

    root, systems = built_catalog
    for path in root.glob("eval/**/*.json"):
        record = load_record(path)
        if record.truth.layer == "fpm" and record.truth.identity.model == QWEN:
            path.unlink()
            write_record(root, record.model_copy(update={"status": "partial", "status_reason": "interrupted fixture"}))
    build_catalog(root, systems_dir=systems)
    downloaded = tmp_path / "downloaded"
    shutil.copytree(root / "catalog", downloaded / "catalog")
    fingerprint = PredictionIdentity.build("fpm_interpolation", {"p": "b" * 64}, NEW).fingerprint
    assert (
        _script("aisim-onboard", "plan_catalog.py").main(
            [
                "--dataset-root",
                str(downloaded),
                "--hardware",
                "b200_sxm",
                "--model",
                QWEN,
                "--prediction-fingerprint",
                fingerprint,
            ]
        )
        == 0
    )
    cells = json.loads(capsys.readouterr().out)["cells"]
    assert [r["layer"] for r in cells["reuse"]] == ["e2e"]
    assert [r["layer"] for r in cells["evaluate_only"]] == ["fpm"]
    assert next(r for r in Catalog(downloaded).rows(model=QWEN) if r.layer == "fpm").acc_mape_pct is None
    changed = PredictionIdentity.build("fpm_interpolation", {"p": "b" * 64}, NEW, code_version="new-behavior")
    assert (
        _script("aisim-onboard", "plan_catalog.py").main(
            [
                "--dataset-root",
                str(downloaded),
                "--hardware",
                "b200_sxm",
                "--model",
                QWEN,
                "--prediction-fingerprint",
                changed.fingerprint,
            ]
        )
        == 0
    )
    assert not json.loads(capsys.readouterr().out)["cells"]["reuse"]


@pytest.mark.parametrize("escape", ["absolute", "parent", "symlink"])
def test_attestation_confines_identity_directories(built_record, tmp_path, escape):  # noqa: F811
    from aisim_core.data import Identity

    root, record = built_record
    outside = tmp_path / "outside"
    destination = tmp_path / "attested"
    hardware = str(outside) if escape == "absolute" else "../../outside" if escape == "parent" else "linked"
    identity = Identity.model_validate(
        {**record.truth.identity.model_dump(), "model": None, "hardware": hardware, "operation_family": "gemm"}
    )
    record = record.model_copy(update={"truth": record.truth.model_copy(update={"identity": identity})})
    # The supplied record is valid and content addressed, but need not be stored at its identity path.
    path = root / f"{record.record_id}.json"
    path.write_text(record.model_dump_json(by_alias=True))
    predictor = tmp_path / "predict.py"
    predictor.write_text(
        "def predict(inputs):\n    return inputs['tokens'] * 1.1 + (5.0 if inputs['tokens'] == 40 else 0.0)\n"
        f"def fingerprint():\n    return {record.prediction.fingerprint!r}\n"
    )
    if escape == "symlink":
        outside.mkdir()
        (destination / "eval").mkdir(parents=True)
        (destination / "eval/linked").symlink_to(outside, target_is_directory=True)
    args = [str(path), "--truth-root", str(root), "--predictor", str(predictor), "--attest-root", str(destination)]
    if escape != "symlink":
        # Identity values never form a path: separators are flattened, so the record lands under the attest root.
        _script("aisim-onboard-validate", "check_eval_record.py").main(args)
        written = list(destination.rglob("*.json"))
        assert written and all(destination in p.parents for p in written)
        assert not outside.exists()
        return
    with pytest.raises(ValueError, match="unsafe|symlink|escapes"):
        _script("aisim-onboard-validate", "check_eval_record.py").main(args)
    assert not outside.exists() or not list(outside.iterdir())
    assert not list(destination.rglob("*.parquet")) and not list(destination.rglob("*.json"))


def test_changed_source_is_not_published_to_the_final_path(built_record, tmp_path, monkeypatch):  # noqa: F811
    root, record = built_record
    path = write_record(root, record)
    tool = _script("aisim-onboard-validate", "check_eval_record.py")
    predictor = tmp_path / "predict.py"
    predictor.write_text(
        "def predict(inputs):\n    return inputs['tokens'] * 1.1 + (5.0 if inputs['tokens'] == 40 else 0.0)\n"
        f"def fingerprint():\n    return {record.prediction.fingerprint!r}\n"
    )
    destination = tmp_path / "attested"
    truth = root / record.truth.artifacts[0].path
    original = tool._verify
    preflight = [0]

    def change_after_preflight(source_root, artifact):
        checked = original(source_root, artifact)
        preflight[0] += 1
        if preflight[0] == 2:  # the record and its attestation each verify the truth table; then publication starts
            truth.write_bytes(b"changed after preflight")
        return checked

    monkeypatch.setattr(tool, "_verify", change_after_preflight)
    args = [str(path), "--truth-root", str(root), "--predictor", str(predictor), "--attest-root", str(destination)]
    with pytest.raises(ValueError, match="integrity mismatch"):
        tool.main(args)
    assert not list(destination.rglob("*"))  # nothing reached the final paths, so a retry needs no cleanup


def test_history_import_publishes_each_record_with_its_hash_named_findings(built_record, tmp_path, capsys):  # noqa: F811
    root, record = built_record
    payload = b'{"reason": "synthetic findings named by their hash"}'
    digest = hashlib.sha256(payload).hexdigest()
    (root / f"{digest}.json").write_bytes(payload)  # content-addressed, like a record file's name
    findings = Artifact(
        artifact_id="findings",
        path=f"{digest}.json",
        role="findings",
        format="json",
        schema="fixture-findings/v1",
        sha256=digest,
        bytes=len(payload),
    )
    # A valid history P -> M -> C whose last record declares the hash-named findings file.
    first = record.model_copy(update={"status": "failed", "status_reason": "synthetic first attempt"})
    middle = record.model_copy(
        update={"status": "partial", "status_reason": "synthetic second attempt", "supersedes": first.record_id}
    )
    last = record.model_copy(update={"findings": [findings], "supersedes": middle.record_id})
    for item in (first, middle, last):
        write_record(root, item)
    path = write_record(root, last)
    predictor = tmp_path / "predictor.py"
    predictor.write_text(
        "def predict(inputs):\n    return inputs['tokens'] * 1.1 + (5.0 if inputs['tokens'] == 40 else 0.0)\n"
        f"def fingerprint():\n    return {record.prediction.fingerprint!r}\n"
    )
    destination = tmp_path / "fresh-attest-root"
    tool = _script("aisim-onboard-validate", "check_eval_record.py")
    args = [str(path), "--truth-root", str(root), "--predictor", str(predictor), "--attest-root", str(destination)]
    assert tool.main(args) == 0
    out = json.loads(capsys.readouterr().out)
    verified = load_record(out["verified_record_path"])
    directory = Path(out["verified_record_path"]).parent
    assert verified.supersedes == last.record_id
    assert {p.stem for p in directory.glob("*.json")} == {
        first.record_id,
        middle.record_id,
        last.record_id,
        verified.record_id,
        digest,
    }
    assert (directory / f"{digest}.json").read_bytes() == payload
    assert [r.record_id for r in current_records(directory)] == [verified.record_id]
    assert not [p for p in directory.iterdir() if p.name.startswith(".")]
    # A retry changes nothing and fails on nothing.
    assert tool.main(args) == 0
    assert [r.record_id for r in current_records(directory)] == [verified.record_id]
