# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check optional PR wheel filenames against the manifest produced by wheel-storage."""

import io
import json
import zipfile
from unittest.mock import MagicMock

import pytest

from scripts.ci import pr_wheel_manifest as reader

REPO = "ai-dynamo/aisim"
HEAD = "a" * 40
BASE = "b" * 40
NAME = f"simulation-wheel-base-{BASE}"
WHEELS = (
    "aisim-0.16.0-cp311-abi3-manylinux_2_34_x86_64.whl",
    "ai_dynamo-1.8.0-py3-none-any.whl",
    "ai_dynamo_runtime-1.8.0-cp311-abi3-manylinux_2_39_x86_64.whl",
)


def manifest(**changes):
    return {
        "schema": 4,
        "scope": "pr",
        "pr_number": "42",
        "run_id": "100",
        "commit": HEAD,
        "repository": REPO,
        "repository_id": "93",
        "name": NAME,
        "attempt": "2",
        "source_sha": BASE,
        "architecture": "amd64",
        "files": [{"path": path} for path in (*WHEELS, "provenance.json")],
        **changes,
    }


def archive(data, *, member="wheel-manifest.json"):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zipped:
        zipped.writestr(member, data)
    return buffer.getvalue()


def lookup(monkeypatch, payload, **changes):
    monkeypatch.setattr(reader, "_download", lambda repo, artifact_id: payload)
    options = dict(pr_number=42, name=NAME, commit=HEAD, attempt=2, source_sha=BASE, architecture="amd64")
    return reader.wheel_filenames(REPO, 100, 17, **(options | changes))


def test_base_and_pinned_rc_can_differ_from_workflow_head(monkeypatch):
    payload = archive(json.dumps(manifest()))
    assert lookup(monkeypatch, payload, repository_id=93) == WHEELS
    assert lookup(monkeypatch, payload, source_sha=None) == WHEELS
    assert lookup(monkeypatch, payload, source_sha=HEAD) == ()
    assert lookup(monkeypatch, payload, repository_id=91) == ()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema", 3),
        ("schema", 4.0),
        ("run_id", "101"),
        ("pr_number", "43"),
        ("repository", "org/other"),
        ("scope", "preview"),
        ("commit", BASE),
        ("name", "other"),
        ("attempt", "1"),
        ("architecture", "arm64"),
    ],
)
def test_identity_mismatch_omits_filenames(monkeypatch, field, value):
    assert lookup(monkeypatch, archive(json.dumps(manifest(**{field: value})))) == ()


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"unavailable",
        archive("not JSON"),
        archive("[]"),
        archive("{}", member="notes.txt"),
        archive(" " * (reader.MAX_JSON + 1)),
        archive(json.dumps(manifest(files=[]))),
        archive(json.dumps(manifest(files=[{"path": "version 1.whl"}]))),
        archive(json.dumps(manifest(files=[{"path": WHEELS[0]}] * 2))),
        archive(json.dumps(manifest(files=[{"path": "a" * 200 + WHEELS[0]}]))),
        archive(json.dumps(manifest(files=[{"path": f"package_{index}-1-py3-none-any.whl"} for index in range(13)]))),
    ],
    ids=[
        "missing",
        "not-zip",
        "not-json",
        "not-object",
        "wrong-member",
        "large-json",
        "empty",
        "bad-name",
        "duplicate",
        "long-name",
        "many-wheels",
    ],
)
def test_unavailable_or_invalid_manifest_omits_filenames(monkeypatch, payload):
    assert lookup(monkeypatch, payload) == ()


def test_multiple_archive_members_are_rejected(monkeypatch):
    buf = io.BytesIO(archive(json.dumps(manifest())))
    with zipfile.ZipFile(buf, "a") as zipped:
        zipped.writestr("notes.txt", "other file")
    assert lookup(monkeypatch, buf.getvalue()) == ()


@pytest.mark.parametrize(("size", "status", "expected"), [(8, 0, 8), (8, 1, 0), (reader.MAX_ARCHIVE + 20, 0, 0)])
def test_gh_reads_only_bounded_archive_on_success(monkeypatch, size, status, expected):
    popen = MagicMock()
    process = popen.return_value.__enter__.return_value
    process.stdout = io.BytesIO(b"x" * size)
    process.wait.return_value = status
    monkeypatch.setattr(reader.subprocess, "Popen", popen)
    assert len(reader._download(REPO, 17)) == expected
    assert process.stdout.tell() <= reader.MAX_ARCHIVE + 1
    assert popen.call_args.args[0] == [
        "gh",
        "api",
        "--allow-escape-sequences",
        "repos/ai-dynamo/aisim/actions/artifacts/17/zip",
    ]
    assert process.kill.called == (size > reader.MAX_ARCHIVE)
