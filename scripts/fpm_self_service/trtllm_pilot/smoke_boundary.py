#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Find where the workload rows of one role begin in a capture that starts with smoke requests.

The client can receive the last smoke response before the worker has published
that request's last pass, so the client's finish time is not a safe place to
cut. A worker publishes its records in order, and a heartbeat, a record with
no scheduled requests, about a second after it last received a pass.

Every pass published less than a second after the last smoke response is
counted as a smoke pass. The boundary is the first idle record after that
response which no such pass follows, and the workload rows begin on the line
after it. A record is after the response when its timestamp is later than
the response's millisecond, rounded up.

The first pass after the boundary has to be the workload's, and a record does
not say which request its pass served. The command goes by the wait between
the smoke and the workload client (--workload-wait-seconds, five by default):
a pass published sooner than that after the last smoke response is a smoke
pass published late or a workload started early, and the command fails.

    python3 smoke_boundary.py --smoke RUN/smoke.jsonl RUN/decode/traces/fpm.*.jsonl.gz

Pass one role's closed segments in rotation order. The report names the idle
record and the first line to select. It gives two delays after the last smoke
response: of the last pass counted as smoke, a few milliseconds in a clean
capture, and of the first pass after the boundary. The command also fails
when a pass comes a second or more after the response and no idle record lies
after both the response and the last smoke pass, and when no pass follows the
boundary: nothing then marks where the smoke ends or the workload begins.
"""

import argparse
import gzip
import json
from pathlib import Path

# The worker's idle-heartbeat interval. A pass published within this long after
# the last smoke response is counted as smoke.
HEARTBEAT_MS = 1000


def last_response_ms(smoke):
    rows = [json.loads(line) for line in smoke.read_text().splitlines() if line.strip()]
    if not rows or any("error" in row or "finished_ns" not in row for row in rows):
        raise ValueError(f"{smoke} is not the receipt of a smoke run in which every request passed")
    return -(-max(row["finished_ns"] for row in rows) // 1_000_000)  # round up


def records(segments):
    for segment in segments:
        with gzip.open(segment, "rt", encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                event = json.loads(line)["event"]
                scheduled = event["fpm"]["scheduled_requests"]
                busy = bool(scheduled["num_prefill_requests"] or scheduled["num_decode_requests"])
                yield segment, number, event, busy


def find(smoke, segments, wait_ms=5000):
    end_ms = last_response_ms(smoke)
    counts = {
        "busy_rows_before": 0,
        "busy_rows_after_the_last_response": 0,
        "last_smoke_pass_ms_after_response": None,
    }
    idle_record = first = None  # the boundary, and the first record after it
    for segment, number, event, busy in records(segments):
        observed = event["observed_at_unix_ms"]
        if busy and observed - end_ms < HEARTBEAT_MS:
            # Counted as a smoke pass, also when it was published just after the response.
            # An idle record that came before it is then not the boundary.
            counts["busy_rows_before"] += 1
            counts["busy_rows_after_the_last_response"] += observed > end_ms
            counts["last_smoke_pass_ms_after_response"] = observed - end_ms
            idle_record = first = None
        elif idle_record is None:
            if busy:
                raise ValueError(
                    f"{segment.name} line {number} is a pass published {observed - end_ms} ms after the last "
                    "smoke response with no idle record after that response and the last smoke pass: nothing "
                    "marks where the smoke ends, so its passes cannot be told from the workload's"
                )
            if observed > end_ms:
                idle_record = {
                    "file": segment.name,
                    "line": number,
                    "counter_id": event["fpm"].get("counter_id"),
                    "observed_at_unix_ms": observed,
                }
        else:
            first = first or {"first_file": segment.name, "first_line": number}
            if busy and observed - end_ms < wait_ms:
                raise ValueError(
                    f"{segment.name} line {number} is a pass published {observed - end_ms} ms after the last smoke "
                    f"response, sooner than the {wait_ms} ms wait before the workload: it is a smoke pass published "
                    "late or a workload started early, and the records do not say which"
                )
            if busy:
                # The workload's first pass. Idle records between the boundary and it are heartbeats of the wait.
                report = {"last_smoke_response_unix_ms": end_ms, **counts, "idle_record": idle_record, **first}
                return {**report, "first_pass_ms_after_response": observed - end_ms}
    if idle_record is None:
        raise ValueError(
            "No idle record follows the last smoke response and the last smoke pass; pass the role's closed segments"
        )
    raise ValueError("No pass follows the idle record after the smoke: the segments hold no workload rows")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", type=Path, required=True, help="Receipt of smoke_long_context.py --mode window")
    parser.add_argument("segments", type=Path, nargs="+", help="One role's native segments, in rotation order")
    parser.add_argument(
        "--workload-wait-seconds",
        type=float,
        default=5.0,
        help="Your wait between the smoke and the workload client, 1 to 86400; a sooner pass after the boundary fails",
    )
    args = parser.parse_args(argv)
    if not HEARTBEAT_MS / 1000 <= args.workload_wait_seconds <= 86400:
        # Every pass in the second after the smoke counts as smoke, so a shorter wait cannot be checked.
        parser.error("--workload-wait-seconds must be from 1 to 86400")
    print(json.dumps(find(args.smoke, args.segments, round(1000 * args.workload_wait_seconds)), indent=2))


if __name__ == "__main__":
    main()
