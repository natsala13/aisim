#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check a single-host TP4 pilot's decode-side TRT-LLM KV transfer receipts.

The loop over the decode ranks' transfer summaries is adapted from
`_deepseek_v41_handoff` in TensorRT-LLM v1.4.0rc2 (Apache-2.0, Copyright NVIDIA
CORPORATION & AFFILIATES):
https://github.com/NVIDIA/TensorRT-LLM/blob/b96ba434e8a05e2ab52d2082bd8d70b1d844739b/tests/integration/defs/disaggregated/test_disaggregated.py#L3066-L3123
Modified here: it keeps every request's receipts with their file hashes and ties
the checked request to the Dynamo request ID.
"""

import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def multi_chunk_receipt(path, budget):
    """The completed multi_chunk request, which must be longer than one prefill budget."""
    matches = []
    with path.open() as source:
        for line, raw in enumerate(source, 1):
            row = json.loads(raw)
            if row["name"] == "multi_chunk":
                matches.append((line, row))
    if len(matches) != 1:
        raise ValueError("Expected exactly one multi_chunk client receipt")
    line, row = matches[0]
    if (
        row.get("error")
        or row["finish_reason"] != "length"
        or row["usage"]["prompt_tokens"] != row["prompt_tokens"]
        or row["prompt_tokens"] <= budget
        or row["max_tokens"] <= 1
        or row["usage"]["completion_tokens"] != row["max_tokens"]
    ):
        raise ValueError("The multi_chunk request did not complete with its declared token counts")
    if not row["id"].startswith("cmpl-") or not row["id"].removeprefix("cmpl-"):
        raise ValueError("Expected a Dynamo completion ID in the multi_chunk receipt")
    return {"path": str(path), "sha256": file_hash(path), "line": line, "receipt": row}


def engine_mapping(path, request_id):
    pattern = re.compile(r"Engine ID map: request_id=(\S+) trtllm_client_id=(\S+) disagg_request_id=(\d+)\b")
    matches = []
    with path.open(errors="replace") as log:
        for line, text in enumerate(log, 1):
            found = pattern.search(text)
            if found and found[1] == request_id:
                matches.append({"line": line, "trtllm_client_id": found[2], "disagg_request_id": found[3]})
    if len(matches) != 1:
        raise ValueError(f"Expected one Engine ID map for {request_id!r} in {path}, found {len(matches)}")
    return {"path": str(path), "sha256": file_hash(path), **matches[0]}


def check(directory, client, prefill_log, decode_log, budget):
    completed = multi_chunk_receipt(client, budget)
    # Dynamo's single-prompt completion ID is "cmpl-" plus the canonical context ID.
    # Client-supplied x-request-id is a separate correlation header.
    request_id = completed["receipt"]["id"].removeprefix("cmpl-")
    prefill = engine_mapping(prefill_log, request_id)
    decode = engine_mapping(decode_log, request_id)
    expected = prefill["disagg_request_id"]
    if decode["disagg_request_id"] != expected:
        raise ValueError(f"Prefill and decode mappings disagree for {request_id}")
    transfers = defaultdict(dict)
    evidence = {}
    # Adapted from TensorRT-LLM's `_deepseek_v41_handoff` (see the module docstring).
    for path in sorted(directory.glob("*_gen_transfer_summary.csv")):
        rank = int(path.name.removesuffix("_gen_transfer_summary.csv").rsplit("_", 1)[-1])
        with path.open(newline="") as source:
            for line, row in enumerate(csv.DictReader(source), 2):
                request = row["RequestID"]
                size = int(row["kv_cache_size"])
                if not request or size <= 0 or rank in transfers[request]:
                    raise ValueError(f"Invalid or duplicate KV receipt for {request!r}, rank {rank}: {row}")
                transfers[request][rank] = size
                if request == expected:
                    evidence[rank] = {"path": str(path), "line": line, "sha256": file_hash(path), "bytes": size}
    if not transfers:
        raise ValueError(f"No decode transfer receipts in {directory}")
    for request, ranks in transfers.items():
        if set(ranks) != {0, 1, 2, 3}:
            raise ValueError(f"Request {request} has receipts from ranks {sorted(ranks)}")
    if expected not in transfers:
        raise ValueError(f"No decode receipts for completed request {request_id}, transfer {expected}")
    return {
        "transfer_requests": len(transfers),
        "bytes_reported_by_rank": dict(transfers),
        "request_id": request_id,
        "client": completed,
        "prefill": prefill,
        "decode": decode,
        "matched_transfer": {"disagg_request_id": expected, "ranks": evidence},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Closed decode/transfers directory")
    parser.add_argument("--client", type=Path, required=True, help="Finished smoke client JSONL")
    parser.add_argument("--prefill-log", type=Path, required=True)
    parser.add_argument("--decode-log", type=Path, required=True)
    parser.add_argument(
        "--budget",
        type=int,
        required=True,
        help="The prefill role's max_num_tokens, as passed to smoke_long_context.py",
    )
    args = parser.parse_args()
    if args.budget < 1:
        parser.error("--budget must be positive")
    print(json.dumps(check(args.directory, args.client, args.prefill_log, args.decode_log, args.budget), indent=2))
