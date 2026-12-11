# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
E2E tests for the three picking modes: default, load-match, and autoscale.

Each test runs the full pipeline (model + traffic + SLA -> picking result)
and optionally saves DGD configs to a temporary directory for inspection.
"""

import dataclasses
import os

import pandas as pd
import pytest
import yaml

from aisim.generator.api import generate_backend_artifacts
from aisim.generator.module_bridge import task_config_to_generator_config
from aisim.sdk.picking import pick_default, pick_load_match
from aisim.sdk.task_v2 import Task
from aisim_core.sdk.perf_database import load_system_spec

pytestmark = pytest.mark.integration

MODEL = "Qwen/Qwen3-32B"
SYSTEM = "h200_sxm"
BACKEND = "trtllm"


def _default_tasks(
    *,
    total_gpus: int,
    ttft: float,
    tpot: float = 30.0,
    request_latency: float | None = None,
    database_mode: str = "SILICON",
) -> dict[str, Task]:
    """One aggregated and one disaggregated task for the model under test."""
    workload = dict(
        isl=4000,
        osl=1000,
        ttft=ttft,
        tpot=tpot,
        request_latency=request_latency,
        total_gpus=total_gpus,
        database_mode=database_mode,
    )
    return {
        "agg": Task(serving_mode="agg", model_path=MODEL, system_name=SYSTEM, backend_name=BACKEND, **workload),
        "disagg": Task(
            serving_mode="disagg",
            prefill_model_path=MODEL,
            decode_model_path=MODEL,
            prefill_system_name=SYSTEM,
            decode_system_name=SYSTEM,
            prefill_backend_name=BACKEND,
            decode_backend_name=BACKEND,
            **workload,
        ),
    }


def _single_node_tasks() -> dict[str, Task]:
    """Tasks budgeted to one node whose workers use power-of-two GPU counts."""
    gpus_per_node = load_system_spec(SYSTEM)["node"]["num_gpus_per_node"]
    sizes = [size for size in (1, 2, 4, 8, 16, 32, 64) if size <= gpus_per_node]
    tasks = _default_tasks(total_gpus=gpus_per_node, ttft=2000, tpot=50, database_mode="HYBRID")
    return {
        "agg": dataclasses.replace(tasks["agg"], agg_num_gpu_candidates=sizes),
        "disagg": dataclasses.replace(
            tasks["disagg"],
            agg_num_gpu_candidates=sizes,
            prefill_num_gpu_candidates=sizes,
            decode_num_gpu_candidates=sizes,
        ),
    }


def _sweep(tasks: dict[str, Task]) -> dict[str, pd.DataFrame]:
    """Sweep every task; a task whose sweep returns no rows is left out."""
    frames = {name: task.run() for name, task in tasks.items()}
    return {name: frame for name, frame in frames.items() if frame is not None and not frame.empty}


def _pick(
    tasks: dict[str, Task],
    frames: dict[str, pd.DataFrame],
    *,
    top_n: int,
    target_request_rate: float | None = None,
    target_concurrency: float | None = None,
    max_total_gpus: int | None = None,
):
    """Pick the top configs of every swept task and choose the best task.

    A load target selects load-match picking; otherwise the GPU budget of the
    task is filled. Returns the chosen task name, the top configs per task and
    the latencies of each task's first config.
    """
    load_match = target_request_rate is not None or target_concurrency is not None
    best_configs, best_throughputs, best_latencies = {}, {}, {}
    for name, frame in frames.items():
        task = tasks[name]
        if load_match:
            picked = pick_load_match(
                pareto_df=frame,
                serving_mode=task.serving_mode,
                target_tpot=task.tpot,
                target_request_latency=task.request_latency,
                target_request_rate=target_request_rate,
                target_concurrency=target_concurrency,
                max_total_gpus=max_total_gpus,
                top_n=top_n,
            )
        else:
            picked = pick_default(
                pareto_df=frame,
                total_gpus=task.total_gpus,
                serving_mode=task.serving_mode,
                target_tpot=task.tpot,
                target_request_latency=task.request_latency,
                top_n=top_n,
            )
        best_configs[name] = picked["best_config_df"]
        best_throughputs[name] = picked["best_throughput"]
        best_latencies[name] = picked["best_latencies"]
    chosen = max(best_throughputs, key=best_throughputs.get, default=None)
    return chosen, best_configs, best_latencies


def _save_chosen_dgd(best_configs, tasks, chosen_exp, output_dir):
    """Save the rank-1 DGD config for the chosen experiment."""
    config_df = best_configs.get(chosen_exp)
    if config_df is None or config_df.empty:
        return

    if "backend" in config_df.columns and not config_df.empty:
        first_backend = config_df["backend"].iloc[0]
        tc_key = f"{chosen_exp}_{first_backend}"
        tc = tasks.get(tc_key, tasks.get(chosen_exp))
    else:
        tc = tasks[chosen_exp]

    row = config_df.iloc[0]

    # For load-match: use total_gpus_needed instead of sweep ceiling
    original_total_gpus = tc.total_gpus
    if "total_gpus_needed" in row.index and row["total_gpus_needed"] > 0:
        tc.total_gpus = int(row["total_gpus_needed"])

    cfg = task_config_to_generator_config(task_config=tc, result_df=row)
    tc.total_gpus = original_total_gpus

    exp_dir = os.path.join(output_dir, chosen_exp)
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(exp_dir, "generator_config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    try:
        generate_backend_artifacts(
            params=cfg,
            backend=tc.primary_backend_name,
            backend_version=tc.primary_backend_version,
            output_dir=exp_dir,
        )
    except Exception:
        pass  # artifact generation may fail without dynamo; config is the main output


class TestDefaultPicking:
    """Default mode: maximize throughput for N GPUs under SLA."""

    def test_agg_vs_disagg(self, tmp_path):
        """8 GPUs, compare agg vs disagg under relaxed SLA."""
        tasks = _default_tasks(total_gpus=8, ttft=2000, tpot=50)
        chosen, best_configs, best_latencies = _pick(tasks, _sweep(tasks), top_n=3)
        assert chosen in ("agg", "disagg")
        assert best_latencies[chosen]["ttft"] > 0
        assert best_latencies[chosen]["tpot"] > 0

        _save_chosen_dgd(best_configs, tasks, chosen, str(tmp_path))
        assert (tmp_path / chosen / "generator_config.yaml").exists()

    def test_request_latency_constraint(self, tmp_path):
        """Default mode with request_latency as the SLA constraint."""
        request_latency = 35000
        tasks = _default_tasks(total_gpus=8, ttft=request_latency, request_latency=request_latency)
        chosen, best_configs, _ = _pick(tasks, _sweep(tasks), top_n=3)
        assert chosen in ("agg", "disagg")

        _save_chosen_dgd(best_configs, tasks, chosen, str(tmp_path))
        assert (tmp_path / chosen / "generator_config.yaml").exists()


class TestLoadMatchPicking:
    """Load-match mode: minimize GPUs for a target load under SLA."""

    def test_by_request_rate(self, tmp_path):
        """Find min GPUs for target_request_rate=5.0 req/s."""
        tasks = _default_tasks(total_gpus=64, ttft=2000, tpot=50)
        chosen, best_configs, best_latencies = _pick(
            tasks,
            _sweep(tasks),
            top_n=3,
            target_request_rate=5.0,
            max_total_gpus=64,
        )
        for df in best_configs.values():
            if df is not None and not df.empty:
                assert "replicas_needed" in df.columns
                assert "total_gpus_needed" in df.columns

        assert "total_gpus_needed" in best_latencies[chosen]

        _save_chosen_dgd(best_configs, tasks, chosen, str(tmp_path))
        assert (tmp_path / chosen / "generator_config.yaml").exists()

    def test_by_concurrency(self, tmp_path):
        """Find min GPUs for target_concurrency=50."""
        tasks = _default_tasks(total_gpus=64, ttft=2000, tpot=50)
        chosen, best_configs, _ = _pick(
            tasks,
            _sweep(tasks),
            top_n=3,
            target_concurrency=50,
            max_total_gpus=64,
        )
        for df in best_configs.values():
            if df is not None and not df.empty:
                assert "replicas_needed" in df.columns
                assert "total_gpus_needed" in df.columns

        _save_chosen_dgd(best_configs, tasks, chosen, str(tmp_path))
        assert (tmp_path / chosen / "generator_config.yaml").exists()


class TestRecommendPicking:
    """Sizing: find minimum GPUs for a target load, searched within one node."""

    def test_recommend_by_request_rate(self):
        """Sizing should return results with total_gpus_needed."""
        tasks = _single_node_tasks()
        chosen, best_configs, _ = _pick(tasks, _sweep(tasks), top_n=5, target_request_rate=5.0)

        assert chosen in best_configs
        has_results = False
        for mode, df in best_configs.items():
            if df is not None and not df.empty:
                has_results = True
                assert "replicas_needed" in df.columns, f"{mode} missing replicas_needed"
                assert "total_gpus_needed" in df.columns, f"{mode} missing total_gpus_needed"
                assert (df["total_gpus_needed"] > 0).all(), f"{mode} has zero GPU recommendations"
                assert (df["replicas_needed"] >= 1).all(), f"{mode} has replicas < 1"
        assert has_results, "recommend returned no results"

    def test_recommend_higher_rate_needs_more_gpus(self):
        """Doubling the target rate should need at least as many GPUs."""
        tasks = _single_node_tasks()
        frames = _sweep(tasks)
        _, configs_low, _ = _pick(tasks, frames, top_n=5, target_request_rate=2.0)
        _, configs_high, _ = _pick(tasks, frames, top_n=5, target_request_rate=20.0)

        def min_gpus(best_configs):
            totals = [
                int(df["total_gpus_needed"].min())
                for df in best_configs.values()
                if df is not None and not df.empty and "total_gpus_needed" in df.columns
            ]
            return min(totals) if totals else 0

        low_gpus = min_gpus(configs_low)
        high_gpus = min_gpus(configs_high)
        assert high_gpus >= low_gpus, (
            f"Higher rate (20 req/s) recommended fewer GPUs ({high_gpus}) than lower rate (2 req/s, {low_gpus})"
        )


class TestAutoscalePicking:
    """Autoscale mode: independent P/D picking, 1 replica each."""

    def test_autoscale(self, tmp_path):
        """Relaxed SLA: should find valid P and D engines."""
        task = Task(
            serving_mode="disagg",
            prefill_model_path=MODEL,
            decode_model_path=MODEL,
            prefill_system_name=SYSTEM,
            decode_system_name=SYSTEM,
            prefill_backend_name=BACKEND,
            decode_backend_name=BACKEND,
            total_gpus=8,
            isl=4000,
            osl=1000,
            ttft=2000,
            tpot=50,
        )
        pareto_df = task.run(autoscale=True)
        assert pareto_df is not None and not pareto_df.empty
        assert (pareto_df["(p)workers"] == 1).all()
        assert (pareto_df["(d)workers"] == 1).all()

        best_row = pareto_df.iloc[0]
        assert best_row["ttft"] > 0
        assert best_row["tpot"] > 0

        _save_chosen_dgd({"disagg": pareto_df.head(1)}, {"disagg": task}, "disagg", str(tmp_path))
        assert (tmp_path / "disagg" / "generator_config.yaml").exists()

    def test_autoscale_tight_sla(self):
        """Tight SLA: should still return closest-match configs (not empty)."""
        task = Task(
            serving_mode="disagg",
            prefill_model_path=MODEL,
            decode_model_path=MODEL,
            prefill_system_name=SYSTEM,
            decode_system_name=SYSTEM,
            prefill_backend_name=BACKEND,
            decode_backend_name=BACKEND,
            total_gpus=8,
            isl=4000,
            osl=1000,
            ttft=600,
            tpot=25,
        )
        pareto_df = task.run(autoscale=True)
        # With closest-match fallback, should always return something
        assert pareto_df is not None and not pareto_df.empty
        assert (pareto_df["(p)workers"] == 1).all()
        assert (pareto_df["(d)workers"] == 1).all()
