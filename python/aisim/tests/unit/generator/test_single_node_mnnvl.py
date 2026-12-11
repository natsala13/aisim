# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GB200 hardware-fact NCCL env for single-node workers and explicit extra_env precedence.

The GB200 facts enable MNNVL, which needs the IMEX channel of a ComputeDomain.
Only multinode workers claim one, so a single-node worker must not force MNNVL:
NCCL would fail ncclCommInitRank ("MNNVL ... is available but not working").
"""

from __future__ import annotations

import copy

import pytest
import yaml

from aisim.fpm_contract import FPM_MANIFEST_FILENAME, FPM_RUN_SCRIPT_FILENAME
from aisim.generator.rendering.engine import render_backend_templates

from .test_fpm_artifacts import _export_value, _params, _render

pytestmark = pytest.mark.unit

_VERSIONS = {"vllm": "0.20.1", "sglang": None, "trtllm": None}


def _gb200_params(gpus: int) -> dict:
    params = _params()
    params["NodeConfig"].update({"system_name": "gb200", "num_gpus_per_node": 4})
    params["WorkerConfig"]["agg_gpus_per_worker"] = gpus
    params["params"]["agg"].update({"gpus_per_worker": gpus, "tensor_parallel_size": gpus})
    return params


def _worker_env(backend: str, params: dict) -> tuple[list[tuple[str, str]], list[str]]:
    params = copy.deepcopy(params)
    params["params"]["agg"].pop("extra_cli_args")
    artifacts = render_backend_templates(params, backend, version=_VERSIONS[backend])
    documents = [document for document in yaml.safe_load_all(artifacts["k8s_deploy.yaml"]) if document]
    kinds = [document["kind"] for document in documents]
    (dgd,) = [document for document in documents if document["kind"] == "DynamoGraphDeployment"]
    workers = [
        service
        for name, service in dgd["spec"]["services"].items()
        if name != "Frontend" and service.get("componentType") == "worker"
    ]
    assert len(workers) == 1
    env = workers[0]["extraPodSpec"]["mainContainer"]["env"]
    return [(entry["name"], entry["value"]) for entry in env], kinds


@pytest.mark.parametrize("backend", sorted(_VERSIONS))
def test_single_node_gb200_worker_disables_mnnvl_without_compute_domain(backend):
    env, kinds = _worker_env(backend, _gb200_params(2))
    assert "ComputeDomain" not in kinds
    assert [value for name, value in env if name == "NCCL_MNNVL_ENABLE"] == ["0"]


@pytest.mark.parametrize("backend", sorted(_VERSIONS))
def test_multinode_gb200_worker_keeps_mnnvl_with_compute_domain(backend):
    env, kinds = _worker_env(backend, _gb200_params(8))
    assert "ComputeDomain" in kinds
    assert [value for name, value in env if name == "NCCL_MNNVL_ENABLE"] == ["1"]


@pytest.mark.parametrize("backend", sorted(_VERSIONS))
def test_explicit_extra_env_replaces_same_named_hardware_fact_env(backend):
    params = _gb200_params(8)
    params["K8sConfig"]["extra_env"] = [
        {"name": "NCCL_P2P_LEVEL", "value": "SYS"},
        {"name": "NCCL_MNNVL_ENABLE", "value": "0"},
    ]
    env, _ = _worker_env(backend, params)
    assert [value for name, value in env if name == "NCCL_P2P_LEVEL"] == ["SYS"]
    assert [value for name, value in env if name == "NCCL_MNNVL_ENABLE"] == ["0"]
    # Untouched facts are still emitted.
    assert ("NCCL_CUMEM_ENABLE", "1") in env


def test_fpm_single_node_gb200_run_script_disables_mnnvl():
    artifacts = _render(_gb200_params(2))
    assert "ComputeDomain" not in artifacts[FPM_MANIFEST_FILENAME]
    # _export_value fails on a duplicate export, so the fact value is exported once.
    assert _export_value(artifacts[FPM_RUN_SCRIPT_FILENAME], "NCCL_MNNVL_ENABLE") == "0"
    assert _export_value(artifacts[FPM_RUN_SCRIPT_FILENAME], "NCCL_NVLS_ENABLE") == "1"


def test_fpm_run_script_exports_explicit_extra_env_instead_of_hardware_fact():
    params = _gb200_params(2)
    params["K8sConfig"]["extra_env"].append({"name": "NCCL_P2P_LEVEL", "value": "SYS"})
    assert _export_value(_render(params)[FPM_RUN_SCRIPT_FILENAME], "NCCL_P2P_LEVEL") == "SYS"
