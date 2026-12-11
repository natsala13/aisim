#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Report wheel staging on copied PR heads using GitHub Actions metadata."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import urlencode

from scripts.ci.pr_wheel_manifest import wheel_filenames

REPOSITORY = "ai-dynamo/aisim"
MARKER = "<!-- aisim-pr-wheels:v1 -->"
WORKFLOWS = ("ci.yml", "simulation-performance.yml")
SHA = r"[0-9a-f]{40}"
BUNDLE = "AISim, ai-dynamo, ai-dynamo-runtime"


def github_api(method, endpoint, body=None):
    command = ["gh", "api", "--method", method, endpoint]
    if body is not None:
        command.extend(["--input", "-"])
    response = subprocess.run(
        command,
        input=json.dumps(body) if body is not None else None,
        capture_output=True,
        text=True,
        check=True,
        timeout=45,
    )
    return json.loads(response.stdout)


def positive(value):
    return type(value) is int and value > 0


def page_items(api, endpoint, key=None):
    page = 1
    while True:
        data = api("GET", endpoint if page == 1 else f"{endpoint}&page={page}")
        items = data[key] if key else data
        yield from items
        if len(items) < 100:
            return
        page += 1


def copied_run(run, workflow, branch, sha):
    return (
        positive(run.get("id"))
        and positive(run.get("run_attempt"))
        and run.get("event") == "push"
        and run.get("path") == f".github/workflows/{workflow}"
        and run.get("head_sha") == sha
        and run.get("head_branch") == branch
        and (run.get("repository") or {}).get("full_name") == REPOSITORY
        and (run.get("head_repository") or {}).get("full_name") == REPOSITORY
    )


def wheel_job(workflow, job, sha):
    """Return the fixed display label, architecture, manifest pattern and upload step names."""
    name = job["name"]
    if workflow == "ci.yml":
        application = re.fullmatch(r"Application Test Wheel \((amd64|arm64)\)", name)
        if application:
            arch = application[1]
            return (
                "AISim application tests",
                arch,
                f"application-test-wheel-{arch}-manifest",
                (
                    "Stage AISim test wheel",
                    "Run ./.github/actions/wheel-storage",
                ),
            )
        if name == "readme-commands / README / dynamo":
            # A published-package README job with the same name has no storage steps.
            upload = "Preserve tested pinned Dynamo RC wheels"
            if any(step["name"] == upload for step in job.get("steps", [])):
                return f"Dynamo README RC ({BUNDLE})", "amd64", r"readme-rc-wheels-[0-9a-f]{64}-manifest", (upload,)
    else:
        simulation = re.fullmatch(r"Build simulation wheel \((base|head)\)", name)
        if simulation:
            side = simulation[1]
            source = sha if side == "head" else SHA
            return (
                f"Simulation {side} ({BUNDLE})",
                "amd64",
                f"simulation-wheel-{side}-({source})-manifest",
                (
                    "Stage simulation wheel",
                    "Upload exact wheel",
                ),
            )
    return None


def matching_manifest(artifacts, pattern, run, job):
    candidates = []
    for artifact in artifacts:
        match = re.fullmatch(pattern, artifact.get("name", ""))
        if not match or not positive(artifact.get("id")) or artifact.get("expired") is not False:
            continue
        producer = artifact.get("workflow_run") or {}
        if producer and (
            producer.get("id") != run["id"]
            or producer.get("head_sha") != run["head_sha"]
            or producer.get("head_branch") != run["head_branch"]
        ):
            continue
        # Artifacts are listed for the entire run, including prior attempts.
        created = artifact.get("created_at")
        started = job.get("started_at")
        finished = job.get("completed_at")
        if (created and started and created < started) or (created and finished and created > finished):
            continue
        if job["run_attempt"] > 1 and not (started and created):
            continue
        candidates.append((artifact, match[1] if match.groups() else None))
    return candidates[0] if len(candidates) == 1 else (None, None)


def wheel_state(job, upload, restore, manifest):
    if upload == "success":
        return "Staged" if manifest else "Upload succeeded, manifest unavailable"
    if upload in {"failure", "timed_out"}:
        return "Failed"
    if restore == "success" and upload == "skipped":
        return "Restored from cache"
    if job.get("status") != "completed":
        return "Running" if job.get("status") == "in_progress" else "Queued"
    if job.get("conclusion") in {"cancelled", "skipped"}:
        return job["conclusion"].capitalize()
    if job.get("conclusion") in {"failure", "timed_out", "action_required", "startup_failure"}:
        return "Failed"
    return "Skipped" if upload == "skipped" else "No staging evidence"


def wheel_rows(api, root, workflow, run):
    run_id = run["id"]
    endpoint = f"{root}/actions/runs/{run_id}"
    jobs = {}
    # Failed-job retries omit producers that previously succeeded. Keep the latest job
    # for each name, so a retried producer supersedes its own previous outcome.
    for job in page_items(api, f"{endpoint}/jobs?filter=all&per_page=100", "jobs"):
        if (
            not positive(job.get("id"))
            or not positive(job.get("run_attempt"))
            or job["run_attempt"] > run["run_attempt"]
        ):
            continue
        previous = jobs.get(job["name"])
        if previous is None or (job["run_attempt"], job["id"]) > (previous["run_attempt"], previous["id"]):
            jobs[job["name"]] = job
    artifacts = list(page_items(api, f"{endpoint}/artifacts?per_page=100", "artifacts"))
    rows = []
    for _, job in sorted(jobs.items()):
        wheel = wheel_job(workflow, job, run["head_sha"])
        if not wheel:
            continue
        label, arch, pattern, uploads = wheel
        steps = {step["name"]: step.get("conclusion") for step in job.get("steps", [])}
        upload = next((steps[key] for key in uploads if key in steps), None)
        restore = steps.get("Restore verified pinned Dynamo RC wheels")
        artifact, source = matching_manifest(artifacts, pattern, run, job) if upload == "success" else (None, None)
        state = wheel_state(job, upload, restore, artifact)
        url = f"https://github.com/{REPOSITORY}/actions/runs/{run_id}"
        evidence = f"[Job]({url}/job/{job['id']})"
        if run["run_attempt"] > 1:
            evidence += f" (attempt {job['run_attempt']})"
        if artifact:
            evidence += f" · [Manifest]({url}/artifacts/{artifact['id']})"
            handoff = artifact["name"].removesuffix("-manifest")
            expected_source = run["head_sha"] if handoff.startswith("application-test-wheel-") else source
            filenames = wheel_filenames(
                REPOSITORY,
                run_id,
                artifact["id"],
                pr_number=int(run["head_branch"].split("/")[1]),
                commit=run["head_sha"],
                name=handoff,
                source_sha=expected_source,
                attempt=job["run_attempt"],
                architecture=arch,
                repository_id=run["repository"].get("id"),
            )
            if filenames:
                label += "<br>" + "<br>".join(f"`{filename}`" for filename in filenames)
        if source:
            label += f"<br>Source `{source[:12]}`"
        rows.append((state, f"| {label} | Linux {arch} | {state} | {evidence} |"))
    return rows


def report(event, repository, api=github_api):
    if repository != REPOSITORY or (event.get("repository") or {}).get("full_name") != REPOSITORY:
        return
    trigger = event.get("workflow_run") or {}
    branch, sha = trigger.get("head_branch") or "", trigger.get("head_sha") or ""
    match = re.fullmatch(r"pull-request/([1-9][0-9]*)", branch)
    if not match or not re.fullmatch(SHA, sha) or event.get("action") not in {"requested", "in_progress", "completed"}:
        return
    if not any(copied_run(trigger, wf, branch, sha) for wf in WORKFLOWS):
        return
    root = f"repos/{REPOSITORY}"
    number = match[1]

    def current_head():
        pr = api("GET", f"{root}/pulls/{number}")
        return pr.get("state") == "open" and (pr.get("head") or {}).get("sha") == sha

    if not current_head():
        return
    query = urlencode({"branch": branch, "event": "push", "head_sha": sha, "per_page": 1})
    rows = []
    pending = []
    current_trigger = False
    for workflow in WORKFLOWS:
        runs = api("GET", f"{root}/actions/workflows/{workflow}/runs?{query}")["workflow_runs"]
        if not runs or not copied_run(runs[0], workflow, branch, sha):
            continue
        run = runs[0]
        if (run["id"], run["run_attempt"]) == (trigger["id"], trigger["run_attempt"]):
            current_trigger = True
        workflow_rows = wheel_rows(api, root, workflow, run)
        rows.extend(workflow_rows)
        if not workflow_rows and run.get("status") != "completed":
            if workflow == "ci.yml":
                label, plan = "Full CI", "AISim application test wheels for Linux amd64 and arm64"
            else:
                label, plan = "Simulation Performance", f"Linux amd64 base and head comparison bundles ({BUNDLE})"
            link = f"[{label}](https://github.com/{REPOSITORY}/actions/runs/{run['id']})"
            pending.append(f"{link} may stage {plan}.")
    if not current_trigger:
        return
    lines = [
        MARKER,
        "### PR wheel staging",
        "",
        f"Temporary CI wheels in PR-scoped Artifactory for commit [`{sha[:12]}`](https://github.com/{REPOSITORY}/commit/{sha}).",
    ]
    if rows:
        lines.extend(
            [
                "",
                "| Wheel purpose and packages | Architecture | Status | Evidence |",
                "| --- | --- | --- | --- |",
                *(row for _, row in rows),
            ]
        )
    if pending:
        lines.extend(["", "Awaiting wheel job selection or scheduling. " + " ".join(pending)])
    elif not rows:
        lines.extend(["", "No wheel staging was reported for this commit."])
    body = "\n".join(lines)
    comments = f"{root}/issues/{number}/comments"
    existing = next(
        (
            comment
            for comment in page_items(api, f"{comments}?per_page=100")
            if comment.get("user", {}).get("id") == 41898282
            and comment["user"].get("login") == "github-actions[bot]"
            and comment.get("body", "").splitlines()[:1] == [MARKER]
            and positive(comment.get("id"))
        ),
        None,
    )
    if existing and existing["body"] == body:
        return
    if not existing and not pending and not any(state != "Skipped" for state, _ in rows):
        return
    if current_head():
        if existing:
            api("PATCH", f"{root}/issues/comments/{existing['id']}", {"body": body})
        else:
            api("POST", comments, {"body": body})


if __name__ == "__main__":
    report(json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()), os.environ["GITHUB_REPOSITORY"])
