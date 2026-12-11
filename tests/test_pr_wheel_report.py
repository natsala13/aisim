# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the PR wheel report without reading or writing to GitHub."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml

from scripts.ci import report_pr_wheels as reporter

ROOT = Path(__file__).resolve().parents[1]
REPO = "ai-dynamo/aisim"
SHA = "a" * 40
PR = 42


@pytest.fixture(autouse=True)
def offline_receipts(monkeypatch):
    monkeypatch.setattr(reporter, "wheel_filenames", lambda *args, **kwargs: ())


def test_trusted_workflow_uses_default_branch_code_and_limited_permissions():
    workflow = yaml.safe_load((ROOT / ".github/workflows/pr-wheel-report.yml").read_text())
    # PyYAML reads the plain "on" key as boolean True under YAML 1.1.
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"workflow_run"}
    trigger = triggers["workflow_run"]
    assert set(trigger["types"]) == {"in_progress", "completed"}
    assert trigger["branches"] == ["pull-request/**"]
    assert {"Full CI", "Simulation Performance (advisory)"} == set(trigger["workflows"])

    (job,) = workflow["jobs"].values()
    assert job.get("permissions", workflow.get("permissions")) == {
        "actions": "read",
        "contents": "read",
        "pull-requests": "write",
    }
    actions = [step for step in job["steps"] if "uses" in step]
    (checkout,) = actions
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["ref"] == "${{ github.workflow_sha }}"
    assert checkout["with"]["persist-credentials"] is False
    commands = [step["run"] for step in job["steps"] if "run" in step]
    assert any("scripts/ci/report_pr_wheels.py" in cmd or "-m scripts.ci.report_pr_wheels" in cmd for cmd in commands)
    assert all("${{" not in cmd for cmd in commands)


def run_record(run_id=100, **changes):
    return {
        "id": run_id,
        "run_attempt": 1,
        "workflow_id": 123,
        "name": "Full CI",
        "path": ".github/workflows/ci.yml",
        "event": "push",
        "head_branch": f"pull-request/{PR}",
        "head_sha": SHA,
        "head_repository": {"full_name": REPO},
        "repository": {"full_name": REPO},
        "html_url": f"https://github.com/{REPO}/actions/runs/{run_id}",
        "status": "completed",
        "conclusion": "success",
        "created_at": "2026-12-09T18:00:00Z",
        **changes,
    }


def triggering_event(run=None, **changes):
    return {
        "action": "completed",
        "repository": {"full_name": REPO},
        "workflow_run": run if run is not None else run_record(),
        **changes,
    }


def wheel_job(run, job_id, name, *, conclusion="success", status="completed", steps=()):
    return {
        "id": job_id,
        "run_id": run["id"],
        "run_attempt": run["run_attempt"],
        "head_sha": run["head_sha"],
        "name": name,
        "status": status,
        "conclusion": conclusion,
        "steps": list(steps),
        "html_url": f"https://github.com/{REPO}/actions/runs/{run['id']}/job/{job_id}",
    }


def step(name, conclusion="success"):
    return {"name": name, "status": "completed", "conclusion": conclusion}


class GitHub:
    def __init__(self):
        self.full = run_record()
        self.simulation = run_record(
            200,
            workflow_id=456,
            name="Simulation Performance (advisory)",
            path=".github/workflows/simulation-performance.yml",
        )
        self.pull = {"number": PR, "state": "open", "head": {"sha": SHA}, "base": {"repo": {"full_name": REPO}}}
        self.jobs = {100: [], 200: []}
        self.artifacts = {100: [], 200: []}
        self.comments = []
        self.writes = []
        self.reads = []

    def api(self, method, endpoint, body=None):
        uri = urlsplit(endpoint)
        prefix = f"repos/{REPO}/"
        assert uri.path.startswith(prefix)
        path = uri.path.removeprefix(prefix)
        query = parse_qs(uri.query)
        if method in {"POST", "PATCH"}:
            self.writes.append((method, path, body["body"]))
            return {"id": 987}
        assert method == "GET"
        self.reads.append((path, query))
        page = int(query.get("page", ["1"])[0])
        if path == f"pulls/{PR}":
            return self.pull
        if path == f"issues/{PR}/comments":
            return self.comments[(page - 1) * 100 : page * 100]
        for run in (self.full, self.simulation):
            if path == f"actions/workflows/{Path(run['path']).name}/runs":
                assert query["branch"] == [f"pull-request/{PR}"] and query["head_sha"] == [SHA]
                assert query["event"] == ["push"]
                return {"total_count": 1, "workflow_runs": [run]}
            for kind, records in (("jobs", self.jobs), ("artifacts", self.artifacts)):
                if path == f"actions/runs/{run['id']}/{kind}":
                    if kind == "jobs":
                        assert query["filter"] == ["all"]
                    rows = records[run["id"]]
                    return {"total_count": len(rows), kind: rows[(page - 1) * 100 : page * 100]}
        pytest.fail(f"Unexpected GitHub lookup: {endpoint}")


@pytest.mark.parametrize(
    "override",
    [
        {"head_branch": "main"},
        {"head_branch": "pull-request/42-extra"},
        {"event": "pull_request"},
        {"path": ".github/workflows/unrelated.yml"},
        {"head_repository": {"full_name": "other/repo"}},
    ],
)
def test_ignores_workflows_outside_the_copied_pr(override):
    github = GitHub()
    reporter.report(triggering_event(run_record(**override)), REPO, github.api)
    assert not github.writes


@pytest.mark.parametrize("state,head", [("closed", SHA), ("open", "b" * 40)])
def test_will_not_update_closed_pr_or_obsolete_sha(state, head):
    github = GitHub()
    github.pull.update(state=state, head={"sha": head})
    reporter.report(triggering_event(), REPO, github.api)
    assert not github.writes


def manifest(run, artifact_id, name, *, expired=False):
    return {
        "id": artifact_id,
        "name": name,
        "expired": expired,
        "created_at": "2026-12-09T18:00:50Z",
        "workflow_run": {
            "id": run["id"],
            "head_branch": run["head_branch"],
            "head_sha": run["head_sha"],
        },
    }


def app_job(run, job_id=301):
    return wheel_job(run, job_id, "Application Test Wheel (amd64)", steps=[step("Run ./.github/actions/wheel-storage")])


def bot_comment(body, *, comment_id=987, bot=True):
    return {
        "id": comment_id,
        "body": body,
        "user": (
            {"id": 41898282, "login": "github-actions[bot]", "type": "Bot"}
            if bot
            else {"id": 7000, "login": "contributor", "type": "User"}
        ),
    }


def test_refreshes_own_comment_on_later_page_and_is_idempotent():
    github = GitHub()
    github.jobs[100] = [app_job(github.full)]
    github.artifacts[100] = [manifest(github.full, 401, "application-test-wheel-amd64-manifest")]
    marker = "<!-- aisim-pr-wheels:v1 -->"
    github.comments = [bot_comment(marker, comment_id=k, bot=False) for k in range(1, 101)]
    reporter.report(triggering_event(), REPO, github.api)
    [(method, target, body)] = github.writes
    assert (method, target) == ("POST", f"issues/{PR}/comments")
    assert body.startswith(marker)

    github.comments.append(bot_comment(marker + "\nolder snapshot"))
    github.writes.clear()
    reporter.report(triggering_event(), REPO, github.api)
    assert github.writes == [("PATCH", "issues/comments/987", body)]
    github.writes.clear()
    github.comments[-1]["body"] = body
    reporter.report(triggering_event(), REPO, github.api)
    assert not github.writes


def test_report_distinguishes_staging_cache_failure_and_queued_producers(monkeypatch):
    github = GitHub()
    github.jobs[100] = [
        app_job(github.full),
        wheel_job(github.full, 302, "Application Test Wheel (arm64)", status="queued", conclusion=None),
        wheel_job(
            github.full,
            303,
            "readme-commands / README / dynamo",
            steps=[
                step("Restore verified pinned Dynamo RC wheels"),
                step("Preserve tested pinned Dynamo RC wheels", "skipped"),
            ],
        ),
        wheel_job(github.full, 304, "Application Tests (amd64, integration-build, 1)"),
    ]
    github.artifacts[100] = [manifest(github.full, 401, "application-test-wheel-amd64-manifest")]
    github.jobs[200] = [
        wheel_job(github.simulation, 501, "Build simulation wheel (base)", steps=[step("Upload exact wheel")]),
        wheel_job(
            github.simulation,
            502,
            "Build simulation wheel (head)",
            conclusion="failure",
            steps=[step("Upload exact wheel", "failure")],
        ),
    ]
    base_sha = "b" * 40
    github.artifacts[200] = [manifest(github.simulation, 601, f"simulation-wheel-base-{base_sha}-manifest")]
    wheel = "aisim-0.14.0-cp312-cp312-manylinux_2_28_x86_64.whl"

    def receipts(repository, run_id, artifact_id, **identity):
        assert repository == REPO and identity["pr_number"] == PR
        assert identity["commit"] == SHA and identity["attempt"] == 1
        if (run_id, artifact_id) == (100, 401):
            assert identity["name"] == "application-test-wheel-amd64" and identity["source_sha"] == SHA
            return (wheel,)
        assert (run_id, artifact_id) == (200, 601)
        assert identity["name"] == f"simulation-wheel-base-{base_sha}" and identity["source_sha"] == base_sha
        return ()

    monkeypatch.setattr(reporter, "wheel_filenames", receipts)
    reporter.report(triggering_event(), REPO, github.api)
    [(_, _, body)] = github.writes
    rows = [line for line in body.splitlines() if "/job/" in line]
    assert len(rows) == 5
    expected = [
        ("AISim application tests", wheel, "Linux amd64", "Staged", "/job/301", "/artifacts/401"),
        ("AISim application tests", "Linux arm64", "Queued", "/job/302"),
        ("Dynamo README RC", "Restored from cache", "/job/303"),
        ("Simulation base", base_sha[:12], "Staged", "/job/501", "/artifacts/601"),
        ("Simulation head", "Failed", "/job/502"),
    ]
    for fragments in expected:
        assert any(all(s in row for s in fragments) for row in rows), fragments
    assert "/job/304" not in body


def test_unselected_workflows_distinguish_waiting_from_finished():
    github = GitHub()
    reporter.report(triggering_event(), REPO, github.api)
    assert not github.writes

    github.simulation["status"] = "in_progress"
    reporter.report(triggering_event(github.simulation, action="in_progress"), REPO, github.api)
    [(method, _, body)] = github.writes
    assert method == "POST" and "Awaiting wheel job selection" in body and "Simulation Performance" in body
    assert "Staged" not in body

    github.comments = [bot_comment(body)]
    github.writes.clear()
    github.simulation["status"] = "completed"
    reporter.report(triggering_event(github.simulation), REPO, github.api)
    [(method, path, body)] = github.writes
    assert (method, path) == ("PATCH", "issues/comments/987")
    assert SHA in body and "No wheel staging was reported" in body
    assert "Awaiting" not in body


def test_retry_reports_latest_producer_and_requires_its_own_manifest():
    github = GitHub()
    first = app_job(github.full)
    github.full["run_attempt"] = 2
    # Simulate >100 job records, as with a full-matrix retry.
    unrelated = [wheel_job(github.full, n, f"Other {n}") for n in range(1000, 1099)]
    latest = dict(app_job(github.full, 802), started_at="2026-12-09T19:00:00Z", completed_at="2026-12-09T19:03:00Z")
    # Rerun-failed-jobs retained the first attempt's successful arm64 wheel.
    old_arm = {**first, "id": 305, "name": "Application Test Wheel (arm64)"}
    github.jobs[100] = [first, *unrelated, latest, old_arm]
    github.artifacts[100] = [
        manifest(github.full, 401, "application-test-wheel-amd64-manifest"),
        manifest(github.full, 405, "application-test-wheel-arm64-manifest"),
    ]
    reporter.report(triggering_event(github.full), REPO, github.api)
    [(_, _, body)] = github.writes
    assert "/job/802" in body and "/job/301" not in body
    assert "Upload succeeded, manifest unavailable" in body and "/artifacts/401" not in body
    assert "/job/305" in body and "/artifacts/405" in body

    github.writes.clear()
    reporter.report(triggering_event(run_record(run_attempt=1)), REPO, github.api)
    assert not github.writes


def test_pull_head_changing_before_write_cancels_comment():
    github = GitHub()
    github.jobs[100] = [app_job(github.full)]
    responses = iter([github.pull, {**github.pull, "head": {"sha": "b" * 40}}])

    def api(method, endpoint, body=None):
        if endpoint.endswith(f"/pulls/{PR}"):
            return next(responses)
        return github.api(method, endpoint, body)

    reporter.report(triggering_event(), REPO, api)
    assert not github.writes
