# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Artifact-level MTP regression tests.

These assert on the experiment config a task serializes — the text users
keep for repro — rather than on in-memory task state.
"""

import pytest
import yaml

from aisim.sdk.task_v2 import Task

pytestmark = pytest.mark.unit


def _task(**speculation) -> Task:
    return Task(
        serving_mode="agg",
        model_path="nvidia/GLM-5.2-NVFP4",
        system_name="gb200",
        backend_name="vllm",
        backend_version="current",
        total_gpus=1,
        database_mode="SOL",
        ttft=2000.0,
        tpot=30.0,
        **speculation,
    )


def _dump_exp_config(task: Task) -> dict:
    return yaml.safe_load(task.to_yaml())


def test_mtp_checkpoint_stays_off_in_dumped_exp_config():
    """GLM-5.2 ships num_nextn_predict_layers=1; without an explicit nextn the
    dumped exp_config must record MTP off (never auto-enabled)."""
    task = _task()
    assert task.nextn == 0

    dumped = _dump_exp_config(task)
    assert dumped["nextn"] == 0


def test_explicit_nextn_is_preserved_in_dumped_exp_config():
    task = _task(nextn=1, nextn_accepted=0.7)
    assert task.nextn == 1
    assert task.nextn_accepted == 0.7

    dumped = _dump_exp_config(task)
    assert dumped["nextn"] == 1
    assert dumped["nextn_accepted"] == 0.7
