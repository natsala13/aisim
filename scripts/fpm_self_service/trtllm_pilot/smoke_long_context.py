#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded requests that check a long-context deployment before any long run.

`--mode pilot` sends a short completion, two streaming chat requests, a prompt
three prefill budgets long, a long prompt with its exact repeat and an
extension (prefix reuse), a prompt near the context limit, a burst wider than
eight requests and a request after an idle pause. `--mode window` sends only
the short requests that precede a measured run.

Prompts are deterministic token IDs. Every request is recorded in a JSONL
receipt; the first failed request stops the run.
"""

import argparse
import hashlib
import http.client
import json
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
# The frontend is reached directly. A proxy configured for outside traffic must not intercept it.
DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def token_ids(seed, count):
    rng = random.Random(seed)
    return [rng.randrange(1024, 32768) for _ in range(count)]


def post(url, body, timeout):
    encoded = json.dumps(body, separators=(",", ":")).encode()
    request = urllib.request.Request(url, data=encoded, headers={"Content-Type": "application/json"})
    return DIRECT.open(request, timeout=timeout)


def wait_for_model(base_url, model, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            with DIRECT.open(base_url + "/v1/models", timeout=5) as response:
                listing = json.load(response)
            if any(item.get("id") == model for item in listing["data"]):
                return
        except (OSError, KeyError, ValueError, http.client.HTTPException):
            pass
        time.sleep(1)
    raise RuntimeError(f"{model} did not register at {base_url} within {seconds}s")


def guarded(row, call):
    """Run one request, storing any failure in the receipt row instead of raising."""
    row["started_ns"] = time.time_ns()
    try:
        call(row)
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read(2000).decode(errors="replace")
        except (OSError, http.client.HTTPException) as cut:
            detail = f"body not readable ({type(cut).__name__})"
        row["error"] = f"HTTP {exc.code}: {detail}"
    except (OSError, ValueError, KeyError, IndexError, TypeError, http.client.HTTPException) as exc:
        # A reply cut short raises an HTTPException, which is not an OSError.
        row["error"] = f"{type(exc).__name__}: {exc}"
    row["finished_ns"] = time.time_ns()
    return row


def complete(base_url, model, name, parts, output_tokens, timeout):
    """Token-ID completion. `parts` is a list of (seed, count); a shared first part is a shared prefix."""
    prompt = [token for seed, count in parts for token in token_ids(seed, count)]
    row = {
        "name": name,
        "api": "completions",
        "parts": [list(part) for part in parts],
        "prompt_tokens": len(prompt),
        "max_tokens": output_tokens,
        "prompt_sha256": hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
    }

    def call(row):
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": output_tokens,
            "temperature": 0,
            "ignore_eos": True,
            "stream": False,
        }
        with post(base_url + "/v1/completions", payload, timeout) as response:
            reply = json.load(response)
        usage = reply["usage"]
        text = reply["choices"][0].get("text") or ""
        row.update(
            id=reply["id"],
            finish_reason=reply["choices"][0]["finish_reason"],
            usage=usage,
            text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        )
        if usage["prompt_tokens"] != len(prompt) or usage["completion_tokens"] != output_tokens:
            raise ValueError(f"Unexpected token counts: {usage}")
        if row["finish_reason"] != "length":
            raise ValueError(f"Unexpected finish reason: {row['finish_reason']}")

    return guarded(row, call)


def chat_stream(base_url, model, name, question, output_tokens, timeout):
    """Streaming chat completion with usage, the request shape the AgentX client sends."""
    row = {"name": name, "api": "chat", "max_tokens": output_tokens, "question": question}

    def call(row):
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a careful assistant."},
                {"role": "user", "content": question},
            ],
            "max_tokens": output_tokens,
            "temperature": 0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        usage, finish, chunks = None, None, 0
        done, event = False, "message"
        with post(base_url + "/v1/chat/completions", payload, timeout) as response:
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    event = "message"
                    continue
                if line.startswith("event:"):
                    event = line[6:].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if event == "error":
                    raise ValueError(f"Streamed error: {data}")
                if data == "[DONE]":
                    done = True
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    raise ValueError(f"Streamed error: {chunk['error']}")
                chunks += 1
                row.setdefault("id", chunk.get("id"))
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices") or []:
                    finish = choice.get("finish_reason") or finish
        row.update(stream_chunks=chunks, finish_reason=finish, usage=usage)
        if not done:
            raise ValueError("Stream ended before data: [DONE]")
        if not usage or usage.get("completion_tokens") != output_tokens or not usage.get("prompt_tokens"):
            raise ValueError(f"Unexpected streamed usage: {usage}")
        if finish != "length":
            raise ValueError(f"Unexpected finish reason: {finish}")
        row["prompt_tokens"] = usage["prompt_tokens"]

    return guarded(row, call)


def plan(mode, budget, long_tokens, near_max_tokens, burst):
    """The ordered requests for one mode. Returned as data so tests can inspect it."""
    steps = [
        ("complete", "warmup", [(1, 128)], 16),
        ("chat", "chat_stream_1", "List the integers from 1 to 8.", 16),
        ("chat", "chat_stream_2", "Name three primary colours.", 16),
        # check_handoff.py correlates the request named multi_chunk with decode KV receipts.
        ("complete", "multi_chunk", [(3, 3 * budget)], 16),
    ]
    if mode == "window":
        return steps
    extension = budget // 2
    steps += [
        ("complete", "long_cold", [(4, long_tokens)], 16),
        ("complete", "long_repeat", [(4, long_tokens)], 16),
        ("complete", "long_extend", [(4, long_tokens), (5, extension)], 16),
        ("complete", "near_max", [(6, near_max_tokens)], 16),
        ("burst", "burst", [[(100 + i, (budget // 2) * (1 + i % 8))] for i in range(burst)], 64),
        ("pause", "idle", 2, None),
        ("complete", "after_idle", [(7, 512)], 16),
    ]
    return steps


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True, help="New client JSONL receipt")
    parser.add_argument("--model", default=MODEL, help="Served model name to wait for and to request")
    parser.add_argument("--mode", choices=("pilot", "window"), required=True)
    parser.add_argument(
        "--budget", type=int, required=True, help="The measured role's max_num_tokens (8192 aggregated, 4096 P/D)"
    )
    parser.add_argument("--long-tokens", type=int, default=100000)
    parser.add_argument(
        "--near-max-tokens", type=int, default=250000, help="A prompt close to the deployment's context limit"
    )
    parser.add_argument("--burst", type=int, default=32)
    parser.add_argument("--wait-seconds", type=int, default=900, help="Frontend readiness timeout")
    parser.add_argument("--timeout", type=int, default=1800, help="Per-request timeout in seconds")
    args = parser.parse_args(argv)
    base = args.base_url.rstrip("/")
    wait_for_model(base, args.model, args.wait_seconds)
    with args.output.open("x", buffering=1) as target:

        def record(rows):
            for row in rows:
                target.write(json.dumps(row) + "\n")
            for row in rows:
                if "error" in row:
                    raise RuntimeError(f"{row['name']}: {row['error']}")

        count = 0
        for kind, name, detail, output_tokens in plan(
            args.mode, args.budget, args.long_tokens, args.near_max_tokens, args.burst
        ):
            if kind == "complete":
                rows = [complete(base, args.model, name, detail, output_tokens, args.timeout)]
            elif kind == "chat":
                rows = [chat_stream(base, args.model, name, detail, output_tokens, args.timeout)]
            elif kind == "burst":
                with ThreadPoolExecutor(max_workers=len(detail)) as pool:
                    futures = [
                        pool.submit(complete, base, args.model, f"{name}_{i}", parts, output_tokens, args.timeout)
                        for i, parts in enumerate(detail)
                    ]
                    rows = [future.result() for future in futures]
            else:
                time.sleep(detail)
                continue
            record(rows)
            count += len(rows)
    print(f"All {count} requests passed. Receipts: {args.output}")


if __name__ == "__main__":
    main()
