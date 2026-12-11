#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check prefix reuse from the smoke_long_context.py receipt and the worker's native trace.

With reuse off, the worker computes every prompt token, so prompt tokens sent and
prefill tokens computed are equal; that equality is the whole check. With reuse
on, the exact repeat and the extension of the long prompt should each skip almost
the whole shared prefix, and their prefill passes should report that prefix as
existing context (`sum_prefill_kv_tokens`).

Use it on the aggregated or prefill role. A decode-only worker computes no prefill.
"""

import argparse
import gzip
import json
from pathlib import Path


def read_rows(paths):
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as source:
            for line in source:
                yield json.loads(line)


def summarize(client, segments, reuse, block=128, budget=None):
    requests = [json.loads(line) for line in client.read_text().splitlines() if line.strip()]
    failed = [row["name"] for row in requests if "error" in row]
    if failed:
        raise ValueError(f"Client receipt contains failed requests: {failed}")
    by_name = {row["name"]: row for row in requests}
    for name in ("long_cold", "long_repeat", "long_extend"):
        if name not in by_name:
            raise ValueError(f"Client receipt has no {name} request; run smoke_long_context.py --mode pilot")
    long_tokens = by_name["long_cold"]["prompt_tokens"]
    # A pass counts as reusing the long prompt when it reports this much existing context or more.
    floor = long_tokens - 2 * block
    # Only the reuse-on check reads existing context, so only it needs these two lengths ruled out.
    if reuse == "on":
        if budget is not None and long_tokens // budget * budget >= floor:
            raise ValueError(
                f"A multiple of the {budget}-token prefill budget lies within two blocks below the long prompt's "
                f"{long_tokens} tokens, so a pass that reused nothing would look like one that reused the prompt; "
                "repeat the pilot with a different --long-tokens"
            )
        burst = max((row["prompt_tokens"] for row in requests if row["name"].startswith("burst_")), default=0)
        if burst > floor:
            raise ValueError(
                f"A burst prompt has {burst} tokens, more than the long prompt's {long_tokens} less two blocks, so "
                "one of its passes that reused nothing could look like one that reused the long prompt; repeat the "
                "pilot with a longer --long-tokens"
            )
    if by_name["long_repeat"]["prompt_sha256"] != by_name["long_cold"]["prompt_sha256"]:
        raise ValueError("long_repeat did not resend the long_cold prompt")
    prompt_total = sum(row["usage"]["prompt_tokens"] for row in requests)

    computed = 0
    hits = []
    for raw in read_rows(segments):
        fpm = raw["event"]["fpm"]
        scheduled = fpm["scheduled_requests"]
        computed += scheduled["sum_prefill_tokens"]
        prior = scheduled["sum_prefill_kv_tokens"]
        # A prompt sent alone that reuses nothing reaches this much context only at multiples
        # of the prefill budget, which --budget rules out. Burst prompts share their passes with
        # other requests, so their chunks vary; the check above keeps them shorter than this range.
        # With reuse off the same context is ordinary chunk progress, so no pass is counted.
        if reuse == "on" and scheduled["num_prefill_requests"] == 1 and floor <= prior <= long_tokens:
            hits.append(
                {
                    "counter_id": fpm["counter_id"],
                    "new_tokens": scheduled["sum_prefill_tokens"],
                    "existing_context_tokens": prior,
                }
            )
    skipped = prompt_total - computed
    expected = 2 * (long_tokens - 2 * block)
    report = {
        "reuse": reuse,
        "block_tokens": block,
        "long_prompt_tokens": long_tokens,
        "prompt_tokens_sent": prompt_total,
        "prefill_tokens_computed": computed,
        "prefill_tokens_skipped": skipped,
        "minimum_skipped_with_reuse": expected,
        "passes_reporting_the_cached_prefix": hits,
        "server_cached_tokens": {
            name: ((by_name[name]["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))
            for name in ("long_cold", "long_repeat", "long_extend")
        },
        "repeat_text_matches_cold": by_name["long_repeat"].get("text_sha256")
        == by_name["long_cold"].get("text_sha256"),
    }
    if reuse == "off":
        if skipped != 0:
            raise ValueError(f"Reuse is off but prompt and computed tokens differ: {json.dumps(report)}")
    else:
        if skipped < expected or skipped > prompt_total:
            raise ValueError(
                f"Reuse is on but the worker skipped {skipped} tokens, expected at least {expected}: "
                f"{json.dumps(report)}"
            )
        if len(hits) < 2:
            raise ValueError(
                "Reuse is on but fewer than two prefill passes reported the cached prefix as "
                f"existing context: {json.dumps(report)}"
            )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", type=Path, required=True, help="Finished smoke_long_context.py pilot receipt")
    parser.add_argument(
        "--reuse", choices=("on", "off"), required=True, help="The role's kv_cache_config.enable_block_reuse"
    )
    parser.add_argument("--block", type=int, default=128, help="kv_cache_config.tokens_per_block")
    parser.add_argument(
        "--budget",
        type=int,
        help="The role's max_num_tokens. With --reuse on, checks the long prompt's length against it",
    )
    parser.add_argument("segments", type=Path, nargs="+", help="The role's native segments, in rotation order")
    args = parser.parse_args(argv)
    print(json.dumps(summarize(args.client, args.segments, args.reuse, args.block, args.budget), indent=2))


if __name__ == "__main__":
    main()
