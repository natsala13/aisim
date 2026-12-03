#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a disposable Dynamo TRT-LLM pilot worker and retain its raw timing inputs.

Usage: python probe_worker.py NEW_RAW_JSONL [normal dynamo.trtllm worker args ...]
"""

import json
import runpy
import sys


def main():
    if sys.argv[1:] in (["--help"], ["-h"]):
        print(__doc__)
        return
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    path = sys.argv.pop(1)

    from tensorrt_llm.llmapi.llm import BaseLLM

    get_stats = BaseLLM.get_stats_async
    fields = (
        "iter",
        "attentionDpRank",
        "schedulerMode",
        "isQueueSnapshot",
        "gpuForwardTimeMS",
        "iterLatencyMS",
        "inflightBatchingStats",
    )
    with open(path, "x", encoding="utf-8", buffering=1) as output:
        # Observe the exact stream that the worker already drains. A second reader can
        # consume stats before the FPM publisher sees them. This tap is for the pilot.
        async def capture(self, *args, **kwargs):
            async for row in get_stats(self, *args, **kwargs):
                output.write(json.dumps({key: row[key] for key in fields if key in row}) + "\n")
                yield row

        BaseLLM.get_stats_async = capture
        try:
            runpy.run_module("dynamo.trtllm", run_name="__main__", alter_sys=True)
        finally:
            BaseLLM.get_stats_async = get_stats


if __name__ == "__main__":
    main()
