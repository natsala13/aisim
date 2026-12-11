# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from scripts.fpm_self_service.trtllm_pilot import probe_worker
from scripts.fpm_self_service.trtllm_pilot.check_pilot_timing import FIELDS, verify


class PilotTimingTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.raw = Path(self.temp.name) / "engine.jsonl"
        self.trace = Path(self.temp.name) / "trace.jsonl.gz"
        self.stats, self.rows = [], []
        for index, shape in enumerate([(1, 0, 2048, 0, 0), (1, 0, 1024, 2048, 0), (0, 1, 0, 0, 3072)]):
            self.stats.append(
                {
                    "iter": 20 + index,
                    "schedulerMode": "non_overlap",
                    "gpuForwardTimeMS": 2.5,
                    "iterLatencyMS": 5.0,
                    "inflightBatchingStats": dict(zip((f for f, _ in FIELDS), shape, strict=True)),
                }
            )
            self.rows.append(
                {
                    "event": {
                        "schema": "dynamo.fpm.trace.v1",
                        "capture_mode": "full",
                        "source": {
                            "namespace": "test",
                            "component": "worker",
                            "producer_id": "1",
                        },
                        "fpm": {
                            "worker_id": "1",
                            "dp_rank": 0,
                            "counter_id": 3 + 2 * index,
                            "scheduled_requests": dict(zip((f for _, f in FIELDS), shape, strict=True)),
                            "wall_time": 0.005,
                        },
                    }
                }
            )

    def check(self, role):
        self.raw.write_text("".join(json.dumps(row) + "\n" for row in self.stats))
        with gzip.open(self.trace, "wt") as stream:
            stream.writelines(json.dumps(row) + "\n" for row in self.rows)
        return verify(self.raw, [self.trace], role)

    def test_role_work_and_scheduler(self):
        self.assertEqual(self.check("aggregated")["matched_prefill_with_prior_context"], 1)
        # Decode workers may also run prefill admission. Role labels describe
        # deployment, while the capture records the pass type independently.
        self.assertEqual(self.check("decode")["matched_decode"], 1)
        self.stats.pop()
        self.rows.pop()
        self.assertEqual(self.check("prefill")["matched_prefill"], 2)
        with self.assertRaisesRegex(ValueError, "No measured decode"):
            self.check("aggregated")
        self.stats.pop()
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "prefill pass with existing context"):
            self.check("prefill")
        self.stats[0]["schedulerMode"] = "overlap"
        with self.assertRaisesRegex(ValueError, "serial scheduler"):
            self.check("prefill")

    def test_distinguish_raw_and_native_sequences(self):
        self.stats[1]["iter"] = self.stats[0]["iter"]
        with self.assertRaisesRegex(ValueError, "increasing measured engine"):
            self.check("aggregated")
        self.stats[1]["iter"] += 1
        self.rows[1]["event"]["fpm"]["counter_id"] = self.rows[0]["event"]["fpm"]["counter_id"]
        with self.assertRaisesRegex(ValueError, "increasing native FPM"):
            self.check("aggregated")

    def test_label_is_the_iteration_timer(self):
        self.stats[0]["iterLatencyMS"] = 2005.0
        self.rows[0]["event"]["fpm"]["wall_time"] = 2.005
        del self.stats[2]["gpuForwardTimeMS"]
        report = self.check("aggregated")
        self.assertEqual(report["matched_busy"], 3)
        self.assertEqual(
            report["label_vs_gpu_forward"],
            {
                "passes_compared": 2,
                "label_seconds": 2.01,
                "gpu_forward_seconds": 0.005,
                "passes_with_label_over_twice_gpu_forward": 1,
                "largest_extra_ms": 2002.5,
                "largest_extra_iter": 20,
            },
        )
        # A stream that publishes the forward-only timer is a different label.
        self.rows[1]["event"]["fpm"]["wall_time"] = 0.0025
        with self.assertRaisesRegex(ValueError, "FPM counter 5: .*the trace label is gpuForwardTimeMS / 1000"):
            self.check("aggregated")
        self.rows[1]["event"]["fpm"]["wall_time"] = 0.005
        del self.stats[1]["iterLatencyMS"]
        with self.assertRaisesRegex(ValueError, "no positive iterLatencyMS"):
            self.check("aggregated")

    def test_queue_snapshot_rows(self):
        idle = dict.fromkeys((f for f, _ in FIELDS), 0)
        self.stats.insert(0, {"iter": 0, "isQueueSnapshot": True, "iterLatencyMS": 0.0, "inflightBatchingStats": idle})
        report = self.check("aggregated")
        self.assertEqual((report["queue_snapshots"], report["engine_idle"], report["matched_busy"]), (1, 1, 3))
        self.stats[1]["isQueueSnapshot"] = True
        with self.assertRaisesRegex(ValueError, "Queue snapshot with scheduled work on iter 20"):
            self.check("aggregated")

    def test_released_trace_has_startup_and_heartbeat_records(self):
        # Released Dynamo publishes every stats row, so the start-up row becomes a
        # zero-count record with wall_time 0.0. Heartbeats have the same shape.
        idle = dict.fromkeys((f for f, _ in FIELDS), 0)
        self.stats.insert(
            0, {"iter": 20, "schedulerMode": "non_overlap", "iterLatencyMS": 0.0, "inflightBatchingStats": idle}
        )
        for counter in (1, 4):
            row = json.loads(json.dumps(self.rows[0]))
            row["event"]["fpm"] |= {"counter_id": counter, "wall_time": 0.0}
            row["event"]["fpm"]["scheduled_requests"] = dict.fromkeys((f for _, f in FIELDS), 0)
            self.rows.insert(0 if counter == 1 else 2, row)
        report = self.check("aggregated")
        self.assertEqual((report["engine_idle"], report["trace_idle"], report["matched_busy"]), (1, 2, 3))

    def test_label_and_forward_time_must_be_positive(self):
        for value in (0.0, -1.0, float("nan"), float("inf"), True):
            self.stats[1]["iterLatencyMS"] = value
            with self.assertRaisesRegex(ValueError, "Busy iter 21 has no positive iterLatencyMS"):
                self.check("aggregated")
        self.stats[1]["iterLatencyMS"] = 5.0
        for index, value in enumerate((0.0, -1.0, True)):
            self.stats[index]["gpuForwardTimeMS"] = value
        self.assertEqual(
            self.check("aggregated")["label_vs_gpu_forward"],
            {
                "passes_compared": 0,
                "label_seconds": 0.0,
                "gpu_forward_seconds": 0.0,
                "passes_with_label_over_twice_gpu_forward": 0,
                "largest_extra_ms": None,
                "largest_extra_iter": None,
            },
        )

    def test_one_complete_rank_zero_worker_lifetime(self):
        self.stats[1]["attentionDpRank"] = 1
        with self.assertRaisesRegex(ValueError, "one attention-DP rank"):
            self.check("aggregated")
        del self.stats[1]["attentionDpRank"]
        for path, value in ((("fpm", "dp_rank"), 1), (("source", "producer_id"), "2")):
            self.rows[1]["event"][path[0]][path[1]] = value
            with self.assertRaisesRegex(ValueError, "one DP1 worker lifetime"):
                self.check("aggregated")
            self.rows[1]["event"][path[0]][path[1]] = self.rows[0]["event"][path[0]][path[1]]
        self.rows[1]["event"]["capture_mode"] = "sampled"
        with self.assertRaisesRegex(ValueError, "full native FPM trace"):
            self.check("aggregated")
        self.rows[1]["event"]["capture_mode"] = "full"
        dropped = self.rows.pop()
        with self.assertRaisesRegex(ValueError, "diverged after 2 matches"):
            self.check("aggregated")
        self.rows.append(dropped)
        self.stats.pop()
        with self.assertRaisesRegex(ValueError, "diverged after 2 matches"):
            self.check("aggregated")

    def test_worker_tap_preserves_the_single_stats_reader(self):
        stats = self.stats[0] | {"unrelated": "keep on worker"}
        observed = []

        class BaseLLM:
            async def get_stats_async(self, timeout):
                observed.append(timeout)
                yield stats

        get_stats = BaseLLM.get_stats_async
        module = ModuleType("tensorrt_llm.llmapi.llm")
        module.BaseLLM = BaseLLM

        async def drain():
            self.assertEqual([row async for row in BaseLLM().get_stats_async(timeout=1)], [stats])

        def run_worker(name, run_name, alter_sys):
            self.assertEqual((name, run_name, alter_sys), ("dynamo.trtllm", "__main__", True))
            self.assertEqual(probe_worker.sys.argv[1:], ["--model", "test-model"])
            asyncio.run(drain())
            raise RuntimeError("worker stopped")

        with (
            patch.dict(probe_worker.sys.modules, {module.__name__: module}),
            patch.object(
                probe_worker.sys,
                "argv",
                ["probe_worker.py", str(self.raw), "--model", "test-model"],
            ),
            patch.object(probe_worker.runpy, "run_module", run_worker),
            self.assertRaisesRegex(RuntimeError, "worker stopped"),
        ):
            probe_worker.main()
        self.assertEqual(observed, [1])
        self.assertIs(BaseLLM.get_stats_async, get_stats)
        self.assertEqual(json.loads(self.raw.read_text()), self.stats[0])


if __name__ == "__main__":
    unittest.main()
