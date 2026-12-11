# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind data labels to separately observed collection-runtime versions."""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import uuid
from functools import partial
from pathlib import Path

from .schema import FPMDeployment, SupportRequest

_BINDING = "runtime-version.json"
_MARKER = "AISIM_RUNTIME_VERSION="
_PROBE = """import importlib.metadata as m, json
result = {"backend_version": m.version("vllm")}
try:
    result["dynamo_version"] = m.version("ai-dynamo")
except m.PackageNotFoundError:
    pass
print("AISIM_RUNTIME_VERSION=" + json.dumps(result, sort_keys=True))
"""
# A cold pull of a multi-GB serving image (about 11.5 GB for a vLLM runtime)
# can take several minutes before the metadata probe even starts.
PROBE_TIMEOUT_ENV = "AISIM_RUNTIME_PROBE_TIMEOUT_SECONDS"
_DEFAULT_PROBE_TIMEOUT_SECONDS = 900
_IMAGE_PULL_FAILURES = {"ErrImagePull", "ImagePullBackOff", "InvalidImageName", "ErrImageNeverPull"}
_STARTING = {"ContainerCreating", "PodInitializing"}
_KUBERNETES_ARCH = {"x86_64": "amd64", "amd64": "amd64", "arm64": "arm64", "aarch64": "arm64"}
# These aliases identify the profile's exact GPU product. Other family aliases
# can share architecture/tolerations, but cannot share a product node selector.
_PROBE_PRODUCT_ALIASES = {
    "h100_sxm": "h100",
    "h200_sxm": "h200",
    "h20_3e": "h20",
    "b200_sxm": "b200",
    "gb200_sxm": "gb200",
    "rtx_pro_6000_server": "sm120",
}


def _probe_timeout_seconds() -> int:
    raw = os.environ.get(PROBE_TIMEOUT_ENV)
    if raw is None:
        return _DEFAULT_PROBE_TIMEOUT_SECONDS
    if not re.fullmatch(r"[1-9][0-9]{0,4}", raw.strip()):
        raise ValueError(f"{PROBE_TIMEOUT_ENV} must be a positive integer number of seconds")
    return int(raw)


def _probe_scheduling(gpu: str | None) -> tuple[dict[str, str], list[dict]]:
    """Return the target hardware's node selector and tolerations for the probe Pod.

    The probe must run on a node that can execute the collection image: an
    arm64-only digest never starts on an amd64 node of a mixed-arch cluster.
    An exact product selector also pre-pulls the image on the worker nodes.
    Family aliases retain architecture without selecting a different product.
    """
    if not gpu:
        return {}, []
    import yaml

    from aisim.generator.facts import request_resolution

    facts = Path(request_resolution.__file__).with_name("hardware.yaml")
    profiles = (yaml.safe_load(facts.read_text(encoding="utf-8")) or {}).get("profiles") or {}
    hardware_key = request_resolution.hardware_key_for_system(gpu)
    profile = profiles.get(hardware_key)
    if not isinstance(profile, dict):
        return {}, []
    selector = {}
    arch = _KUBERNETES_ARCH.get(str(profile.get("arch") or "").lower())
    if arch:
        selector["kubernetes.io/arch"] = arch
    if _PROBE_PRODUCT_ALIASES.get(gpu, gpu) == hardware_key:
        selector.update({str(key): str(value) for key, value in (profile.get("node_selector") or {}).items()})
    tolerations = [dict(item) for item in profile.get("tolerations") or ()]
    if selector:
        # This GPU-free Pod does not benefit from admission's GPU-request
        # toleration, even when its selector places it on a tainted GPU node.
        gpu_toleration = {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}
        if gpu_toleration not in tolerations:
            tolerations.append(gpu_toleration)
    return selector, tolerations


def _probe_wait_headline(status: dict, image: str, timeout: int) -> str | None:
    """Name the startup state that stopped the probe, beyond a generic wait timeout."""
    containers = status.get("initContainerStatuses", []) + status.get("containerStatuses", [])
    waiting = {item.get("state", {}).get("waiting", {}).get("reason") for item in containers}
    if waiting & _IMAGE_PULL_FAILURES:
        return f"runtime version probe could not pull image {image}"
    conditions = status.get("conditions", [])
    if any(item.get("type") == "PodScheduled" and item.get("status") == "False" for item in conditions):
        return (
            "runtime version probe Pod could not be scheduled; check that a node matches the target hardware "
            "node selector and tolerations and the image architecture"
        )
    if waiting & _STARTING or (status.get("phase") == "Pending" and not containers):
        return (
            f"runtime version probe image {image} was still pulling or starting after {timeout}s; pre-pull the "
            f"image on the target nodes or raise {PROBE_TIMEOUT_ENV}"
        )
    return None


def _redact_diagnostic(
    diagnostic: str, sensitive_values: tuple[str, ...], sensitive_names: tuple[str, ...] = ()
) -> str:
    from collector.fpm_forward.private_inputs import diagnostic_text_values, diagnostic_value_forms, redact_ansi_c_words

    variants: dict[str, bool] = {}
    private_values = set()
    for index, value in enumerate(sensitive_values):
        if not value:
            continue
        name = sensitive_names[index] if index < len(sensitive_names) else None
        public_flag = name in {"HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"} and value in {"0", "1"}
        for variant in diagnostic_text_values((value, value.replace("$", "$$"))):
            if not public_flag:
                private_values.add(variant)
            for encoded in diagnostic_value_forms(variant):
                variants[encoded] = variants.get(encoded, False) or not public_flag
    diagnostic = redact_ansi_c_words(diagnostic, private_values)
    for value in sorted(variants, key=len, reverse=True):
        if variants[value]:
            diagnostic = diagnostic.replace(value, "<redacted>")
        elif sensitive_names:
            names = "|".join(re.escape(name) for name in sensitive_names)
            diagnostic = re.sub(
                r"(\b(?:" + names + r")[=]['\"]?)" + re.escape(value) + r"(?=$|[\s'\",}\]])",
                r"\1<redacted>",
                diagnostic,
            )
            diagnostic = re.sub(
                r'("value"\s*:\s*)' + re.escape(json.dumps(value)),
                r'\1"<redacted>"',
                diagnostic,
            )
    return diagnostic


def _run(
    command: list[str],
    *,
    payload: str | None = None,
    sensitive_values: tuple[str, ...] = (),
    sensitive_names: tuple[str, ...] = (),
) -> str:
    try:
        result = subprocess.run(
            command, input=payload, text=True, capture_output=True, timeout=_probe_timeout_seconds() + 60, check=True
        )
    except (OSError, subprocess.SubprocessError) as exc:
        diagnostic = getattr(exc, "stderr", None) or (
            f"{type(exc).__name__} (returncode={getattr(exc, 'returncode', None)})"
        )
        if isinstance(diagnostic, bytes):
            diagnostic = diagnostic.decode(errors="replace")
        diagnostic = _redact_diagnostic(diagnostic, sensitive_values, sensitive_names)
    else:
        return result.stdout
    # Raise outside the handler: subprocess errors retain the full command
    # and potentially the manifest in stderr, even as a suppressed context.
    raise ValueError(f"collection image runtime version detection failed: {diagnostic}") from None


def detect_runtime_versions(deployment: FPMDeployment, *, gpu: str | None = None) -> dict[str, str]:
    """Read package metadata in the target image without loading a model/GPU.

    ``gpu`` is the target system name. On Kubernetes the probe Pod is scheduled
    with that hardware's node selector (including its architecture) and tolerations.
    """
    if deployment.image is None:
        raise ValueError("runtime version detection requires --image for the actual collection container")
    private_names = {
        item["name"] for item in _archived_deployment(deployment).get("extra_env", ()) if "value_from_env" in item
    }
    if any("value_from_env" in item for item in deployment.extra_env or ()):
        from collector.fpm_forward.config import resolve_archived_generator_overrides

        names = {item["name"] for item in deployment.extra_env}
        resolved = resolve_archived_generator_overrides({"K8sConfig": {"extra_env": deployment.extra_env}})
        deployment = deployment.model_copy(
            update={"extra_env": [item for item in resolved["K8sConfig"]["extra_env"] if item["name"] in names]}
        )
    sensitive_values = tuple(item["value"] for item in deployment.extra_env or ())
    sensitive_names = tuple(item["name"] for item in deployment.extra_env or ())
    run = partial(_run, sensitive_values=sensitive_values, sensitive_names=sensitive_names)
    if deployment.executor == "slurm":
        if not os.environ.get("SLURM_JOB_ID"):
            raise ValueError("runtime version detection requires a caller-owned Slurm allocation")
        command = [
            "srun",
            "--nodes=1",
            "--ntasks=1",
            "--cpus-per-task=1",
            "--gpus=0",
            "--overlap",
            f"--container-image={deployment.image}",
        ]
        if deployment.container_mount:
            command.append("--container-mounts=" + ",".join(deployment.container_mount))
        environment = "".join(
            f"export {item['name']}={shlex.quote(item['value'])}\n" for item in deployment.extra_env or ()
        )
        if environment:
            command.append("--input=all")
        output = run(
            [*command, "bash", "-c", "set -e; source /dev/stdin; exec python3 -c " + shlex.quote(_PROBE)],
            payload=environment,
        )
    else:
        name = "ais-fpm-version-" + uuid.uuid4().hex[:12]
        namespace = deployment.namespace or "default"
        timeout = _probe_timeout_seconds()
        # The Pod deadline covers the image pull, the wait and a private-input exec.
        deadline = timeout + 120
        manifest = {
            "apiVersion": "v1",
            "kind": "Pod",
            "metadata": {"name": name, "namespace": namespace},
            "spec": {
                "restartPolicy": "Never",
                "activeDeadlineSeconds": deadline,
                "containers": [
                    {
                        "name": "probe",
                        "image": deployment.image,
                        "command": ["python3", "-c", _PROBE],
                        "resources": {"requests": {"cpu": "1", "memory": "128Mi"}},
                    }
                ],
            },
        }
        private_env = {
            item["name"]: item["value"] for item in deployment.extra_env or () if item["name"] in private_names
        }
        public_env = [
            {**item, "value": item["value"].replace("$", "$$")}
            for item in deployment.extra_env or ()
            if item["name"] not in private_names
        ]
        container = manifest["spec"]["containers"][0]
        if public_env:
            container["env"] = public_env
        if private_env:
            # Private inputs enter only the exec stream, after scheduling. The
            # deadline also stops a waiting probe if the caller disappears.
            container["command"] = ["python3", "-c", f"import time; time.sleep({deadline})"]
        prefix = ["kubectl", "--namespace", namespace]
        if deployment.model_cache:
            # Collection mounts the entire PVC; the optional third component
            # selects the model directory within it, not a volume subPath.
            parts = deployment.model_cache.split(":")
            # A GPU-free probe must never become a delayed-binding PVC's
            # first consumer. The collection workload must establish its
            # GPU/volume topology before this metadata-only Pod can mount it.
            claim = json.loads(run([*prefix, "get", "pvc", parts[0], "-o", "json"]))
            if claim.get("status", {}).get("phase") != "Bound" or not claim.get("spec", {}).get("volumeName"):
                raise ValueError(
                    "runtime version probe requires a model-cache PVC already bound for the collection GPU topology; "
                    "initialize it with the collection workload before probing"
                )
            modes = claim.get("spec", {}).get("accessModes", [])
            if "ReadWriteMany" not in modes:
                if modes != ["ReadWriteOnce"]:
                    raise ValueError("runtime version probe requires a ReadWriteMany or ReadWriteOnce model-cache PVC")
                # RWO shares a volume only within one node. Retain the live
                # consumer's node while leaving normal volume topology checks
                # to the scheduler. RWOP cannot share a live consumer at all.
                pods = json.loads(run([*prefix, "get", "pods", "-o", "json"]))["items"]
                consumers = [
                    pod
                    for pod in pods
                    if pod.get("status", {}).get("phase") not in {"Succeeded", "Failed"}
                    and any(
                        volume.get("persistentVolumeClaim", {}).get("claimName") == parts[0]
                        for volume in pod.get("spec", {}).get("volumes", [])
                    )
                ]
                nodes = {pod.get("spec", {}).get("nodeName") for pod in consumers}
                if nodes and (None in nodes or len(nodes) != 1):
                    raise ValueError(
                        "runtime version probe cannot establish one node for the ReadWriteOnce PVC consumers"
                    )
                if not nodes:
                    # A bound local volume can still select a GPU node after
                    # its last consumer exits. Honor the standard NVIDIA taint.
                    manifest["spec"]["tolerations"] = [
                        {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}
                    ]
                if nodes:
                    # The probe requests no GPUs, so admission may not add the
                    # tolerations that placed the cache consumer on this node.
                    # Reuse one consumer's scheduling policy within the same-node affinity.
                    consumer = next(
                        (pod for pod in consumers if pod.get("status", {}).get("phase") == "Running"), consumers[0]
                    )
                    tolerations = consumer["spec"].get("tolerations")
                    if tolerations:
                        manifest["spec"]["tolerations"] = tolerations
                    manifest["spec"]["affinity"] = {
                        "nodeAffinity": {
                            "requiredDuringSchedulingIgnoredDuringExecution": {
                                "nodeSelectorTerms": [
                                    {
                                        "matchFields": [
                                            {"key": "metadata.name", "operator": "In", "values": sorted(nodes)}
                                        ]
                                    }
                                ]
                            }
                        }
                    }
            manifest["spec"]["volumes"] = [{"name": "model-cache", "persistentVolumeClaim": {"claimName": parts[0]}}]
            manifest["spec"]["containers"][0]["volumeMounts"] = [
                {
                    "name": "model-cache",
                    "mountPath": parts[1] if len(parts) > 1 and parts[1] else "/workspace/model_cache",
                }
            ]
        node_selector, tolerations = _probe_scheduling(gpu)
        if node_selector:
            manifest["spec"]["nodeSelector"] = node_selector
        for toleration in tolerations:
            existing = manifest["spec"].setdefault("tolerations", [])
            if toleration not in existing:
                existing.append(toleration)
        if deployment.image_pull_secret:
            manifest["spec"]["imagePullSecrets"] = [{"name": deployment.image_pull_secret}]
        created = False
        try:
            run([*prefix, "create", "-f", "-"], payload=json.dumps(manifest))
            created = True
            # Waiting for termination covers both success and a missing package.
            try:
                run(
                    [
                        *prefix,
                        "wait",
                        f"pod/{name}",
                        "--for=condition=Ready"
                        if private_env
                        else "--for=jsonpath={.status.containerStatuses[0].state.terminated.exitCode}",
                        f"--timeout={timeout}s",
                    ]
                )
            except ValueError as wait_error:
                headline = None
                try:
                    status = json.loads(run([*prefix, "get", "pod", name, "-o", "json"])).get("status", {})
                    headline = _probe_wait_headline(status, deployment.image, timeout)
                    containers = status.get("initContainerStatuses", []) + status.get("containerStatuses", [])
                    problems = [item.get("state", {}).get("waiting", {}) for item in containers]
                    problems.extend(item for item in status.get("conditions", []) if item.get("status") == "False")
                    detail = "; ".join(
                        ": ".join(str(item[key]) for key in ("reason", "message") if item.get(key))
                        for item in problems
                        if item.get("reason") or item.get("message")
                    )
                except (AttributeError, TypeError, ValueError):
                    detail = ""
                lead = f"{headline}: " if headline else ""
                if detail:
                    detail = _redact_diagnostic(detail, sensitive_values, sensitive_names)
                    raise ValueError(f"{lead}{wait_error}; pod status: {detail}") from wait_error
                if headline:
                    raise ValueError(f"{lead}{wait_error}") from wait_error
                raise
            if private_env:
                # Start a fresh interpreter so PATH, PYTHONPATH and PYTHONUSERBASE
                # affect package discovery exactly as they do in the worker.
                bootstrap = (
                    "import json,os,sys; "
                    "os.execvpe('python3', ['python3', '-c', sys.argv[1]], {**os.environ, **json.load(sys.stdin)})"
                )
                output = run(
                    [*prefix, "exec", "-i", name, "--", "python3", "-c", bootstrap, _PROBE],
                    payload=json.dumps(private_env),
                )
            else:
                output = run([*prefix, "logs", name])
                status = json.loads(run([*prefix, "get", "pod", name, "-o", "json"]))
                terminated = status["status"]["containerStatuses"][0]["state"]["terminated"]
                if terminated["exitCode"] != 0:
                    diagnostic = _redact_diagnostic(output.strip(), sensitive_values, sensitive_names)
                    raise ValueError(f"collection image runtime version detection failed: {diagnostic}")
        finally:
            if created:
                run([*prefix, "delete", "pod", name, "--ignore-not-found", "--wait=false"])
    markers = (_MARKER, "AISIMULATE_RUNTIME_VERSION=")
    lines = [line[len(marker) :] for line in output.splitlines() for marker in markers if line.startswith(marker)]
    if len(lines) != 1:
        raise ValueError("collection image did not report one runtime version; no local/latest fallback is allowed")
    result = json.loads(lines[0])
    if (
        not isinstance(result, dict)
        or not isinstance(result.get("backend_version"), str)
        or not result["backend_version"].strip()
    ):
        raise ValueError("collection image reported an empty or invalid backend version")
    return result


def _archived_deployment(deployment: FPMDeployment) -> dict:
    payload = deployment.model_dump(mode="json", exclude_none=True, exclude={"dynamo_version"})
    if "extra_env" in payload:
        from collector.fpm_forward.config import archive_generator_overrides

        names = {item["name"] for item in payload["extra_env"]}
        archived = archive_generator_overrides({"K8sConfig": {"extra_env": payload["extra_env"]}})
        payload["extra_env"] = [item for item in archived["K8sConfig"]["extra_env"] if item["name"] in names]
    return payload


def _deployment_identity(deployment: FPMDeployment) -> dict:
    from collector.fpm_forward.config import generator_environment_identity

    payload = deployment.model_dump(mode="json", exclude_none=True, exclude={"dynamo_version"})
    payload["extra_env"] = generator_environment_identity(deployment.extra_env or [])
    return payload


def runtime_deployment(deployment: FPMDeployment | None, output_dir: str | Path) -> FPMDeployment | None:
    """Reuse frozen launch inputs, including when addressed by the child path."""
    from .plan import request_id

    root = Path(output_dir).expanduser().resolve()
    binding = root / _BINDING
    child_path = False
    if not binding.exists() and root.name == "runtime-resolved":
        binding = root.parent / _BINDING
        child_path = True
    if not binding.exists():
        return deployment
    if binding.is_symlink():
        raise ValueError("refusing a symlinked runtime version binding")
    value = json.loads(binding.read_text())
    if child_path:
        child = SupportRequest.from_yaml(root / "request.yaml")
        if request_id(child) != value.get("resolved_request_id"):
            raise ValueError("resolved runtime request differs from its deployment binding")
    frozen = FPMDeployment.model_validate(value["deployment"])
    if deployment is not None:
        selected = deployment.model_dump(exclude_none=True, exclude_defaults=True, exclude={"dynamo_version"})
        supplied_identity = _deployment_identity(deployment)
        frozen_identity = _deployment_identity(frozen)
        for key in selected:
            if frozen_identity.get(key) != supplied_identity[key]:
                raise ValueError("collection deployment differs from the runtime version probe; use a fresh plan")
        if "extra_env" in selected:
            frozen = frozen.model_copy(update={"extra_env": deployment.extra_env})
    if deployment is not None and deployment.dynamo_version is not None:
        frozen = frozen.model_copy(update={"dynamo_version": deployment.dynamo_version})
    return frozen


def bound_runtime_request(
    request: SupportRequest,
    deployment: FPMDeployment | None,
    output_dir: str | Path,
) -> tuple[SupportRequest, Path] | None:
    """Reuse only an intact child bound to this registration and deployment."""
    from .plan import check_plan, request_id

    root = Path(output_dir).expanduser().resolve()
    binding = root / _BINDING
    if not binding.exists():
        return None
    if binding.is_symlink():
        raise ValueError("refusing a symlinked runtime version binding")
    check_plan(request, root)
    value = json.loads(binding.read_text())
    if value.get("source_request_id") != request_id(request):
        raise ValueError("runtime version binding belongs to a different registration")
    if deployment is not None and _deployment_identity(
        FPMDeployment.model_validate(value["deployment"])
    ) != _deployment_identity(deployment):
        raise ValueError("collection deployment differs from the runtime version probe; use a fresh plan")
    resolved_root = root / "runtime-resolved"
    if resolved_root.is_symlink():
        raise ValueError("refusing a symlinked resolved runtime plan")
    resolved = SupportRequest.from_yaml(resolved_root / "request.yaml")
    if request_id(resolved) != value.get("resolved_request_id"):
        raise ValueError("resolved runtime request differs from its version binding")
    check_plan(resolved, resolved_root)
    return resolved, resolved_root


def resolve_runtime_request(
    request: SupportRequest,
    deployment: FPMDeployment | None,
    output_dir: str | Path,
) -> tuple[SupportRequest, Path]:
    """Observe runtime, then freeze a separate plan; never rewrite registration."""
    from .plan import check_plan, create_plan, plan_lock, request_id

    root = Path(output_dir).expanduser().resolve()
    existing = bound_runtime_request(request, deployment, root)
    if existing is not None:
        return existing
    deployment = deployment or FPMDeployment()
    with plan_lock(root):
        existing = bound_runtime_request(request, deployment, root)
        if existing is not None:
            return existing
        check_plan(request, root)
        # A legacy in-progress campaign cannot acquire new identity silently.
        if any((root / name).exists() and any((root / name).iterdir()) for name in ("fpm-checkpoint", "fpm-artifacts")):
            raise ValueError("existing collection artifacts require their original runtime-bound plan")
        observed = detect_runtime_versions(deployment, gpu=request.identity.gpu)
        actual = observed.get("backend_version")
        if not isinstance(actual, str) or not actual.strip():
            raise ValueError("target runtime backend version detection returned no version")
        payload = request.model_dump(mode="json")
        label = request.identity.framework_version or actual
        payload["identity"].update(framework_version=label, runtime_framework_version=actual)
        if payload.get("fpm_profile"):
            profile = payload["fpm_profile"]
            for item in profile["deployments"]:
                if item["backend_version"] is None:
                    item["backend_version"] = label
            # Only update our structured derivation provenance; opaque user
            # provenance remains authoritative and is never discarded.
            for holder in [profile, *(item["resources"] for item in profile["deployments"])]:
                try:
                    provenance = json.loads(holder["provenance"])
                except (TypeError, ValueError):
                    continue
                if isinstance(provenance, dict) and "deployment_identity" in provenance:
                    provenance["deployment_identity"] = payload["identity"]
                    holder["provenance"] = json.dumps(provenance, sort_keys=True)
        resolved = SupportRequest.model_validate(payload)
        resolved_root = root / "runtime-resolved"
        # Interrupted creation is recoverable only if all existing child bytes
        # match this same fully resolved request (create_plan verifies them).
        create_plan(resolved, resolved_root, overwrite=resolved_root.exists())
        record = {
            "schema_version": 1,
            "source_request_id": request_id(request),
            "resolved_request_id": request_id(resolved),
            "deployment": _archived_deployment(deployment),
            "runtime": observed,
            "dynamo_version": deployment.dynamo_version or observed.get("dynamo_version"),
        }
        binding = root / _BINDING
        if binding.is_symlink():
            raise ValueError("refusing a symlinked runtime version binding")
        temporary = root / (".runtime-version-" + uuid.uuid4().hex + ".json")
        try:
            temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
            temporary.replace(binding)
        finally:
            temporary.unlink(missing_ok=True)
    return resolved, resolved_root
