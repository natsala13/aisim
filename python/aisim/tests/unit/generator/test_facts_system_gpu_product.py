# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Systems that share another product's hardware profile select their own GPU product.

b300_sxm, gb300 and h100_pcie reuse the b200, gb200 and h100 profiles for their silicon facts, but those
profiles pin ``nvidia.com/gpu.product`` to NVIDIA-B200, NVIDIA-GB200 and NVIDIA-H100-SXM5-80GB, so a DGD
generated for them could only schedule on the other product's nodes."""

import pytest
import yaml

from aisim.generator.facts.request_resolution import resolve_facts_for_request
from aisim.generator.facts.resolve import _FACTS_DIR, load_backend_version_matrix
from aisim.generator.rendering.engine import render_backend_templates

pytestmark = pytest.mark.unit

_PRODUCT = "nvidia.com/gpu.product"


def _known_dynamo() -> str:
    matrix = load_backend_version_matrix(str(_FACTS_DIR / "runtimes" / "dynamo.yaml"))
    return next(v for v, backends in matrix.items() if "vllm" in backends)


def _facts(system: str, version: str | None):
    return resolve_facts_for_request({"NodeConfig": {"system_name": system}}, "vllm", version)


@pytest.mark.parametrize("version", [None, "known"])
@pytest.mark.parametrize(
    ("system", "family", "product"),
    [
        ("b300_sxm", "b200", "NVIDIA-B300"),
        ("b300", "b200", "NVIDIA-B300"),
        ("gb300", "gb200", "NVIDIA-GB300"),
        ("h100_pcie", "h100", "NVIDIA-H100-PCIe"),
    ],
)
def test_shared_profile_system_selects_its_own_gpu_product(system, family, product, version):
    facts = _facts(system, _known_dynamo() if version == "known" else version)
    family_facts = _facts(family, None)
    # The silicon facts and the model-default match key still come from the shared profile.
    assert facts.hardware_key == family
    assert facts.hardware.get("nccl_env") == family_facts.hardware.get("nccl_env")
    assert facts.hardware.get("tolerations") == family_facts.hardware.get("tolerations")
    assert facts.hardware["node_selector"][_PRODUCT] == product
    other = {k: v for k, v in facts.hardware["node_selector"].items() if k != _PRODUCT}
    assert other == {k: v for k, v in family_facts.hardware["node_selector"].items() if k != _PRODUCT}


@pytest.mark.parametrize(
    ("system", "product"),
    [
        ("b200_sxm", "NVIDIA-B200"),
        ("gb200", "NVIDIA-GB200"),
        ("h100_sxm", "NVIDIA-H100-SXM5-80GB"),
        ("h200_sxm", "NVIDIA-H200"),
    ],
)
def test_profile_owner_keeps_the_profile_gpu_product(system, product):
    assert _facts(system, None).hardware["node_selector"][_PRODUCT] == product


def test_override_does_not_leak_into_the_shared_profile():
    _facts("b300_sxm", None)
    assert _facts("b200_sxm", None).hardware["node_selector"][_PRODUCT] == "NVIDIA-B200"


def _render_params(system: str, gpus_per_node: int) -> dict:
    return {
        "ServiceConfig": {
            "model_path": "Qwen/Qwen3-32B-FP8",
            "served_model_path": "Qwen/Qwen3-32B-FP8",
            "served_model_name": "Qwen3-32B-FP8",
            "include_frontend": True,
        },
        "K8sConfig": {"name_prefix": "test", "k8s_namespace": "default"},
        "DynConfig": {"mode": "agg"},
        "WorkerConfig": {"agg_workers": 1, "agg_gpus_per_worker": 4},
        "NodeConfig": {"num_gpus_per_node": gpus_per_node, "system_name": system},
        "SlaConfig": {"isl": 1024, "osl": 256},
        "ModelConfig": {"is_moe": False, "prefix": 0},
        "BenchConfig": {},
        "params": {
            "agg": {
                "tensor_parallel_size": 4,
                "pipeline_parallel_size": 1,
                "data_parallel_size": 1,
                "max_batch_size": 32,
                "max_num_tokens": 4096,
                "max_seq_len": 4096,
            },
        },
    }


@pytest.mark.parametrize(
    ("system", "gpus_per_node", "selector"),
    [
        ("b300_sxm", 8, {_PRODUCT: "NVIDIA-B300"}),
        ("gb300", 4, {"kubernetes.io/arch": "arm64", _PRODUCT: "NVIDIA-GB300"}),
        ("h100_pcie", 8, {_PRODUCT: "NVIDIA-H100-PCIe"}),
    ],
)
def test_generated_dgd_selects_the_requested_gpu_product(system, gpus_per_node, selector):
    artifacts = render_backend_templates(_render_params(system, gpus_per_node), "vllm", version=None)
    services = yaml.safe_load(artifacts["k8s_deploy.yaml"])["spec"]["services"]
    assert services
    for service in services.values():
        assert service["extraPodSpec"]["nodeSelector"] == selector
