# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Combine the two single-revision compare.py outputs into results.json."""

import argparse
import json
from pathlib import Path

BASE_COMMIT = "fb56645d50ea9344968305f86e28f29f13b5b57f"
CANDIDATE_COMMIT = "27c6006bb1e09371882a4018089783ac0e83d7b3"


def pair(base, candidate):
    for label, result, expected in (("base", base, BASE_COMMIT), ("candidate", candidate, CANDIDATE_COMMIT)):
        if result.get("sdk_commit") != expected:
            raise ValueError(f"{label} SDK commit must be {expected}, got {result.get('sdk_commit')!r}")
    for field in ("query_batch_total_kv", "decode_anchors_batch_kv_ms"):
        if base[field] != candidate[field]:
            raise ValueError(f"base and candidate used different {field}")
    if base["cases"].keys() != candidate["cases"].keys():
        raise ValueError("base and candidate used different checkpoints")
    cases = {}
    for checkpoint, scopes in candidate["cases"].items():
        previous = base["cases"][checkpoint]
        if scopes.keys() != previous.keys():
            raise ValueError(f"base and candidate used different scopes for {checkpoint}")
        cases[checkpoint] = {scope: {"base": previous[scope], "candidate": result} for scope, result in scopes.items()}
    return {
        "scope": "SDK routing regression with bundled metadata and synthetic decode timing anchors. "
        "Latencies below are fixture outputs in ms. No silicon accuracy or hardware qualification is inferred.",
        "base_commit": base["sdk_commit"],
        "candidate_commit": candidate["sdk_commit"],
        "reproduce": "Follow the commands at the top of compare.py in the checkout containing this evidence. "
        "Both runs use its fixtures and checkpoint metadata with the SDK and native extension built from each "
        "pinned checkout. pair.py verifies the recorded revisions.",
        "query_batch_total_kv": candidate["query_batch_total_kv"],
        "decode_anchors_batch_kv_ms": candidate["decode_anchors_batch_kv_ms"],
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(pair(json.loads(args.base.read_text()), json.loads(args.candidate.read_text())), indent=2))
