# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read displayable wheel filenames from a matched GitHub Actions manifest artifact."""

from __future__ import annotations

import io
import json
import re
import subprocess
import threading
import zipfile
import zlib

MAX_ARCHIVE = 64 * 1024
MAX_JSON = 64 * 1024
WHEEL = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_.]*-[A-Za-z0-9][A-Za-z0-9_.+!]*(?:-[0-9][A-Za-z0-9_]*)?"
    r"(?:-[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*){3}\.whl"
)


def _download(repository: str, artifact_id: int) -> bytes:
    endpoint = f"repos/{repository}/actions/artifacts/{artifact_id}/zip"
    with subprocess.Popen(
        ["gh", "api", "--allow-escape-sequences", endpoint],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as process:
        # Bound the network wait and bytes read even if the artifact metadata is stale.
        timeout = threading.Timer(20, process.kill)
        timeout.start()
        try:
            data = process.stdout.read(MAX_ARCHIVE + 1)
            if len(data) > MAX_ARCHIVE:
                process.kill()
                return b""
            return data if process.wait() == 0 else b""
        finally:
            timeout.cancel()


def _manifest(archive: bytes) -> dict:
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        (member,) = zipped.infolist()
        if (
            member.orig_filename != "wheel-manifest.json"
            or member.file_size > MAX_JSON
            or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
            or member.flag_bits & 1
        ):
            return {}
        with zipped.open(member) as stream:
            data = stream.read(MAX_JSON + 1)
        if len(data) > MAX_JSON:
            return {}
        manifest = json.loads(data.decode("utf-8"))
        return manifest if isinstance(manifest, dict) else {}


def wheel_filenames(
    repository: str,
    run_id: int,
    artifact_id: int,
    *,
    pr_number: int,
    commit: str,
    name: str,
    source_sha: str | None = None,
    attempt: int | None = None,
    architecture: str | None = None,
    repository_id: int | None = None,
) -> tuple[str, ...]:
    """Return filenames for a run-scoped artifact, or an empty tuple when unavailable."""
    if (
        type(artifact_id) is not int
        or artifact_id <= 0
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", repository)
    ):
        return ()
    try:
        manifest = _manifest(_download(repository, artifact_id))
    except (OSError, ValueError, zipfile.BadZipFile, EOFError, RuntimeError, zlib.error):
        return ()
    expected = {"scope": "pr", "pr_number": str(pr_number), "run_id": str(run_id), "name": name, "commit": commit}
    if repository_id is None or "repository" in manifest:
        expected["repository"] = repository
    if repository_id is not None:
        expected["repository_id"] = str(repository_id)
    if source_sha is not None:
        expected["source_sha"] = source_sha
    if attempt is not None:
        expected["attempt"] = str(attempt)
    if architecture is not None:
        expected["architecture"] = architecture
    if type(manifest.get("schema")) is not int or manifest["schema"] != 4:
        return ()
    if any(manifest.get(key) != value for key, value in expected.items()):
        return ()
    if (
        not isinstance(manifest.get("source_sha"), str)
        or not re.fullmatch(r"[0-9a-f]{40}", manifest["source_sha"])
        or not isinstance(manifest.get("attempt"), str)
        or not re.fullmatch(r"[1-9][0-9]*", manifest["attempt"])
        or manifest.get("architecture") not in ("amd64", "arm64")
    ):
        return ()
    entries = manifest.get("files")
    if not isinstance(entries, list) or not 1 <= len(entries) <= 128:
        return ()
    wheels = []
    for entry in entries:
        path = entry.get("path") if isinstance(entry, dict) else None
        if not isinstance(path, str):
            return ()
        if path.endswith(".whl"):
            if len(path) > 200 or not WHEEL.fullmatch(path) or path in wheels or len(wheels) == 12:
                return ()
            wheels.append(path)
    return tuple(wheels)
