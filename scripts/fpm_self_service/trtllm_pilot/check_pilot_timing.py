#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-check one DP1 worker's raw pilot stats against its complete, validated FPM files.

Dynamo publishes wall_time = iterLatencyMS / 1000 for a TRT-LLM pass. The report also
compares that label with the forward-only gpuForwardTimeMS of the same raw row, which
shows how much of the label is not forward time (host work, and the wait for a request
when the worker was idle).
"""

import argparse
import gzip
import json
import math
from collections import Counter
from itertools import zip_longest
from pathlib import Path

FIELDS = (
    ("numContextRequests", "num_prefill_requests"),
    ("numGenRequests", "num_decode_requests"),
    ("numCtxTokens", "sum_prefill_tokens"),
    ("numCtxKvTokens", "sum_prefill_kv_tokens"),
    ("numGenKvTokens", "sum_decode_kv_tokens"),
)


def read_rows(paths):
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as source:
            for line in source:
                yield json.loads(line)


def positive_time(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def measured_stats(path, counts):
    previous_iteration = -1
    for raw in read_rows([path]):
        counts["engine_rows"] += 1
        if raw.get("attentionDpRank", 0) != 0:
            raise ValueError("Expected one attention-DP rank, rank 0")
        shape = tuple(raw["inflightBatchingStats"][field] for field, _ in FIELDS)
        if raw.get("isQueueSnapshot"):
            counts["queue_snapshots"] += 1
            # TRT-LLM 1.4.0rc2 does not set this key and Dynamo 1.7.0 does not read it,
            # so a flagged row with scheduled work would be published as a pass.
            if any(shape[:2]):
                raise ValueError(f"Queue snapshot with scheduled work on iter {raw.get('iter')}")
        if not any(shape[:2]):
            counts["engine_idle"] += 1
            continue
        if raw.get("schedulerMode") != "non_overlap":
            raise ValueError(f"Expected serial schedulerMode=non_overlap on busy iter {raw.get('iter')}")
        label_ms = raw.get("iterLatencyMS")
        if not positive_time(label_ms):
            raise ValueError(f"Busy iter {raw.get('iter')} has no positive iterLatencyMS")
        iteration = raw["iter"]
        if type(iteration) is not int or iteration <= previous_iteration:
            raise ValueError(
                f"Expected increasing measured engine iterations, found {iteration} after {previous_iteration}"
            )
        previous_iteration = iteration
        gpu_ms = raw.get("gpuForwardTimeMS")
        yield iteration, shape, label_ms, gpu_ms if positive_time(gpu_ms) else None


def measured_fpms(paths, counts):
    identity = None
    previous_counter = -1
    for raw in read_rows(paths):
        event = raw["event"]
        if event["schema"] != "dynamo.fpm.trace.v1" or event["capture_mode"] != "full":
            raise ValueError("Expected a full native FPM trace")
        fpm, source = event["fpm"], event["source"]
        stream = (source["namespace"], source["component"], source["producer_id"], fpm["worker_id"])
        if fpm["dp_rank"] != 0 or (identity is not None and stream != identity):
            raise ValueError("Supply one DP1 worker lifetime, one role and all of its segments in order")
        identity = stream
        counter = fpm["counter_id"]
        if type(counter) is not int or counter <= previous_counter:
            raise ValueError(f"Expected increasing native FPM counters, found {counter} after {previous_counter}")
        previous_counter = counter
        shape = tuple(fpm["scheduled_requests"][field] for _, field in FIELDS)
        if not any(shape[:2]):
            counts["trace_idle"] += 1
            continue
        yield counter, shape, fpm["wall_time"]


def verify(raw_path, fpm_paths, role):
    if role not in ("aggregated", "prefill", "decode"):
        raise ValueError(f"Unknown worker role {role!r}")
    counts = Counter()
    raw = measured_stats(raw_path, counts)
    native = measured_fpms(fpm_paths, counts)
    compared = over_twice = 0
    label_seconds = gpu_seconds = 0.0
    largest_extra_ms = largest_extra_iter = None
    for expected, actual in zip_longest(raw, native):
        if expected is None or actual is None:
            raise ValueError(f"Busy row counts diverged after {counts['matched_busy']} matches")
        iteration, expected_shape, label_ms, gpu_ms = expected
        counter, observed_shape, seconds = actual
        if expected_shape != observed_shape or not math.isclose(seconds, label_ms / 1000, rel_tol=1e-9):
            forward_label = gpu_ms is not None and math.isclose(seconds, gpu_ms / 1000, rel_tol=1e-9)
            raise ValueError(
                f"Engine iter {iteration} and FPM counter {counter}: expected "
                f"{expected_shape}, {label_ms / 1000} s; found {observed_shape}, {seconds} s"
                + (" (the trace label is gpuForwardTimeMS / 1000, not the iteration timer)" if forward_label else "")
            )
        counts["matched_busy"] += 1
        prefill, decode, _, prior_prefill_tokens, _ = observed_shape
        kind = "mixed" if prefill and decode else "prefill" if prefill else "decode"
        counts[f"matched_{kind}"] += 1
        if prefill and prior_prefill_tokens > 0:
            counts["matched_prefill_with_prior_context"] += 1
        if gpu_ms is None:
            continue
        compared += 1
        label_seconds += label_ms / 1000
        gpu_seconds += gpu_ms / 1000
        over_twice += label_ms > 2 * gpu_ms
        if largest_extra_ms is None or label_ms - gpu_ms > largest_extra_ms:
            largest_extra_ms, largest_extra_iter = label_ms - gpu_ms, iteration
    # Prior context on an active prefill row means a prompt spanned chunks or,
    # with prefix reuse on, started from a cached prefix.
    if role in ("aggregated", "prefill") and not counts["matched_prefill_with_prior_context"]:
        raise ValueError(f"No measured prefill pass with existing context in the {role} pilot")
    if role in ("aggregated", "decode") and not (counts["matched_decode"] or counts["matched_mixed"]):
        raise ValueError(f"No measured decode work in the {role} pilot")
    return {
        "role": role,
        **counts,
        "label_vs_gpu_forward": {
            "passes_compared": compared,
            "label_seconds": round(label_seconds, 6),
            "gpu_forward_seconds": round(gpu_seconds, 6),
            "passes_with_label_over_twice_gpu_forward": over_twice,
            "largest_extra_ms": None if largest_extra_ms is None else round(largest_extra_ms, 3),
            "largest_extra_iter": largest_extra_iter,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--role", choices=("aggregated", "prefill", "decode"), required=True)
    parser.add_argument("segments", type=Path, nargs="+", help="One worker's native segments, in rotation order")
    args = parser.parse_args()
    print(json.dumps(verify(args.raw, args.segments, args.role), indent=2))
