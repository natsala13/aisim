<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Failure patterns and table checks

Reference of [`aisim-onboard-op-data-collect`](../SKILL.md). Use these as starting hypotheses,
then verify against the actual runtime source and logs. The collector rules
(`python/aisim/.claude/rules/collector/`) decide what may change.

## Classify each failure group

- **collector_bug**: import, API, mock object, signature or case-generation issue.
- **unsupported_config**: the case is invalid for this SM, backend or kernel.
- **framework_bug**: the framework kernel crashes on or rejects a valid production-like case.
- **resource_issue**: OOM, shared memory, graph capture, worker restart, timeout.
- **transient**: a rare cache, race or infrastructure issue that passes on retry.

Guard `importlib.util.find_spec("a.b.c")` with `try/except ModuleNotFoundError`; a partially
installed package can make it raise. A collector helper that silently returns `None` after a
dry run or subprocess failure must raise instead, so failed coverage stays visible.

## TensorRT-LLM

- Compute-scale latency can legitimately be zero when `max(0, dynamic_quantize - static_quantize)`
  clamps a dynamic path that measured faster than the static baseline. Verify by remeasuring; do
  not invent a positive latency.
- Some GDN collectors need a newer release than the image provides: route by framework version
  instead of registering an unusable op.
- DSA or sparse MLA modules may be unsupported for a new SM and runtime: a `collector/skips.py`
  entry with the runtime limitation as its reason.
- For Blackwell or SM120 attention and FP8/FP4 paths, check per-rank dimensions, KV dtype and
  kernel architecture support before collecting.

## SGLang

- DeepGEMM, FlashInfer, DeepSeek-V4, MHC and MLA paths can exist in source but be unavailable for
  the active SM or installed package set.
- MLA prefill or generation may hard-code head or group constraints on new architectures; a case
  that crashes CUDA fatally is a skip entry with its source, not a silent restriction.
- With a partially installed `sglang` in a unit-test image, `sglang.srt...` probes can raise.
  Runtime availability checks belong in the backend collector wrappers, not in shared case
  generation.
- Distinguish "the case grid exists" from "the runtime module exists"; unit tests may assert the
  former while the collector enforces the latter.

## vLLM

- Newer ops such as GDN may not exist in older images: add version routing.
- FP8 block and quantized GEMM paths can use a lot of memory or time differently in graph and
  eager mode. Use the runtime-supported timing mode and reduce memory pressure without reducing
  intended coverage.
- FP8 KV-cache attention or MLA module combinations may not be supported by the installed runtime.
- Generation module cases above runtime limits (very large `batch * sequence`) are refused by the
  worker before allocation (`layer_permissions.md`, "Capacity").
- Scan final tables for duplicate keys; some repeated collection paths produce duplicate shape rows.

## Latency and schema check

Run on one staged version directory
([quality gates](../SKILL.md#7-quality-gates-judge-content-not-status), item 3):

```bash
python3 - <<'PY'
import math
from pathlib import Path

import pyarrow.parquet as pq

ZERO_LATENCY_FILES = {"computescale_perf.parquet"}
root = Path("<staging data root>/<system>/<family>/<backend>/<version>")
failed = False
paths = sorted(root.glob("*_perf.parquet"))
if not paths:
    print(root, "ERROR no_perf_files")
    failed = True
for path in paths:
    table = pq.read_table(path)
    if table.num_rows == 0 or "latency" not in table.column_names:
        print(path.name, "rows", table.num_rows, "ERROR empty_or_missing_latency")
        failed = True
        continue
    allow_zero = path.name in ZERO_LATENCY_FILES
    bad = [
        v
        for v in table.column("latency").to_pylist()
        if v is None or not math.isfinite(float(v)) or float(v) < 0 or (float(v) == 0 and not allow_zero)
    ]
    print(path.name, "rows", table.num_rows, "bad_latency", len(bad))
    failed |= bool(bad)
if failed:
    raise SystemExit(1)
PY
```

Run a duplicate-key scan with the loader's key columns when possible; otherwise group rows by all
non-metric columns and report duplicates per file. Do not deduplicate before understanding whether
the repeated dimensions differ by dtype, backend, parallelism or model field. Compare row counts
and latency ranges with nearby systems of the same architecture.
