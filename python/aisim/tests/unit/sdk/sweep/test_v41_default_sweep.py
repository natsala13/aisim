# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""DeepSeek-V4.1 default sweep with automatic MoE parallelism."""

import logging

import pytest

from aisim.sdk.picking import pick_default
from aisim.sdk.task_v2 import Task

pytestmark = pytest.mark.unit

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"


@pytest.mark.timeout(90)
@pytest.mark.parametrize("total_gpus", [4, 32])
def test_v41_sol_default_accepts_automatic_moe_parallelism(total_gpus, caplog):
    """Exercise the actual default sweep: model construction alone missed this bug."""
    task = Task(
        serving_mode="agg",
        model_path=MODEL,
        system_name="gb300",
        backend_name="sglang",
        total_gpus=total_gpus,
        database_mode="SOL",
        isl=1024,
        osl=128,
        ttft=2000.0,
        tpot=30.0,
        nextn=0,
    )
    assert task.is_moe

    with caplog.at_level(logging.INFO):
        pareto_df = task.run()
    assert "Parallelism width mismatch" not in caplog.text
    assert pareto_df is not None and not pareto_df.empty

    # Require actual ranked results and the correct topology, not only a
    # sweep that returns.
    top = pick_default(
        pareto_df=pareto_df,
        total_gpus=task.total_gpus,
        serving_mode=task.serving_mode,
        target_tpot=task.tpot,
        target_request_latency=task.request_latency,
        top_n=5,
    )["best_config_df"]
    assert not top.empty
    layouts = list(zip(top["tp"], top["pp"], top["dp"], top["moe_tp"], top["moe_ep"], strict=True))
    assert (4, 1, 1, 1, 4) in layouts, layouts
    # GPU accounting is total (used = replicas x GPUs per replica): replicas
    # of four GPUs fill the whole budget.
    gpus_per_replica = int(top["num_total_gpus"].iloc[layouts.index((4, 1, 1, 1, 4))])
    assert gpus_per_replica == 4
    assert (total_gpus // gpus_per_replica) * gpus_per_replica == total_gpus
