<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Grouped P/D replay comparison

These CPU simulations compare implementation `3a7498c97baad2367e04e540fe14d7c4d2239433` (Git tree `392d3b8fcd14c571c558dd4e286592fb8f3c187c`) with archived predictions. Every CLI configuration ran twice on each compared source. All 81 deterministic CLI report fields match between repetitions. The short fixtures each ran once per source. The manifest records each source commit, tree and available native build digest. [Run manifest](manifest.json)

| Suite | Workload | Compared with archived predictions | Compared with reviewed `178c225c8` |
| --- | --- | --- | --- |
| P/D | 34 configurations × 12,000 requests, two repeats (68 runs) | 22 configurations differ, including 17 with a duration change | All 34 match |
| Aggregate | 12 GLM configurations × 12,000 requests and 10 Kimi configurations × 32 requests, two repeats (44 runs) | Six differ only in input prefix reuse | All 22 match |
| Short P/D | 288 configurations × 14 requests | 175 differ. All 144 without cacheable Mamba state differ, 30 in duration. Of 144 with cacheable Mamba state, 31 differ, all in duration | Twelve differ in work or latency fields. All twelve retain their duration |

The 288 short cases span three vLLM releases, six cache layouts, four choices of which rank caches prefixes, two pool sizes and sync/async scheduling. All complete 14 requests and process 373 tokens. Each workload starts with fresh worker state and includes its own prefix reuse. The CLI runs start with a fresh simulator and recycle requests according to the configured concurrency. Timings, request latencies and token counts are simulator outputs. There were no GPU runs or model weights in these comparisons.

The 400-run comparison used implementation `3a7498c97` (288 short, 68 P/D, 44 aggregate). The optimized native libraries built from `cbc75aff9` and `2492cb85a` each reproduced all 400 predictions. The `verify` command checks archived evidence. The `run` commands below execute the selected native.

In a separate 24-case activation comparison, three vLLM 0.31.0 handoffs changed from 2 ms to 7 ms. Each transferred zero bytes and processed 2, 3 or 16 prompt positions while sampling the first output. The other 21 cases retained their 2 ms duration. For the three-position case, the decode worker reused 32 positions of the 35-token prompt, executed three positions, and sampled one output in the 7 ms prefill forward. Reproduce the timing and token counts with `cargo test --manifest-path crates/core/Cargo.toml --features embed-python --lib activated_grouped_decode_prices_the_prompt_positions_actually_computed_when_sampling`.

## Inspect or reproduce

`predictions.json.gz` holds the full deterministic reports at each recorded stage. `comparisons.json.gz` keys its entries by suite and case. Each changed field holds `[before, after]`. Each case also records its input SHA-256, per-repeat output SHA-256 and ordered changes with a cause. `cli-runs.json.gz` retains the original report file checksums and three measured host counters for each CLI run. Portably comparing a report omits `wall_time_ms`, `processed_tokens_per_s` and `processed_output_tokens_per_s`. The short native envelopes disable request records. In the reports, `@checkpoint` stands for the relocated synthetic checkpoint. SHA-256 of a JSON value uses UTF-8 Python JSON, ASCII escapes, sorted keys and comma/colon separators without spaces.

Run from a clone containing the evidence commit. The first command checks every input, output and numerical diff with the Python standard library. The verifier hashes every uncompressed Mooncake byte and counts nonblank UTF-8 JSON object records in each trace. It checks those counts and checksums, the exact uncompressed short-input checksum, the forward timing row count and normalized contents, and the H200 system and Kimi architecture files in the evidence checkout. Replay interprets each request's fields. For a standalone copy of this directory, run from the checkout root or use `verify --checkout PATH` to select the source files. Use Python 3.13, Rust and `uv` to run the simulator. A local installation of the corresponding AISim native extension is required for each source. A fresh, empty data cache suffices for prediction. The archived source bundle has one commit containing the original **exact tree**. Its five prerequisite commits are available from the public repository. Fetching them also works from a single-branch clone.

```bash
repo=$(git rev-parse --show-toplevel)
evidence="$repo/benchmarks/evidence/grouped-pd-replay"
python3 "$evidence/replay.py" verify
scratch=$(mktemp -d)
product=3a7498c97baad2367e04e540fe14d7c4d2239433
git -C "$repo" worktree add --detach "$scratch/current" "$product"
for parent in $(python3 -c 'import json,sys; print(*json.load(open(sys.argv[1]))["archived_source_prerequisites"])' "$evidence/manifest.json")
do
    git -C "$repo" fetch origin "$parent"
done
git -C "$repo" fetch "$evidence/controls/historical-source.bundle" refs/heads/evidence/grouped-archived-replay-tree
git -C "$repo" worktree add --detach "$scratch/archived" FETCH_HEAD
test "$(git -C "$scratch/archived" rev-parse 'HEAD^{tree}')" = 1324ba2ab13e2a46e4a6607c1092e62d3be72ac4
git -C "$repo" worktree add --detach "$scratch/aggregate-before" 366606e69fcbf1bf2e1a89f76db3426e21e2bfc8
build() {
    uv sync --project "$1/python/aisim" --python 3.13
}
replay() {
    checkout=$1
    shift
    PYTHONPATH="$checkout/python/aisim/src" "$checkout/python/aisim/.venv/bin/python" \
        "$evidence/replay.py" run --checkout "$checkout" "$@"
}
build "$scratch/current"
build "$scratch/archived"
build "$scratch/aggregate-before"
for suite in pd short aggregate
do
    replay "$scratch/current" --suite "$suite" --out "$scratch/new-$suite" --expect 3a7498c97
done
replay "$scratch/current" --suite short --control zero-decode-prefill --expect 4c830ee59 --out "$scratch/zero-decode-prefill"
for suite in pd short
do
    replay "$scratch/archived" --suite "$suite" --out "$scratch/old-$suite" --expect da8b34af7
done
replay "$scratch/aggregate-before" --suite aggregate --out "$scratch/old-aggregate" --expect 366606e69
for suite in pd short aggregate
do
    python3 "$evidence/replay.py" compare "$scratch/old-$suite/predictions.json" \
        "$scratch/new-$suite/predictions.json" --out "$scratch/$suite-field-diffs.json"
done
```

The archived P/D and short native came from commit `da8b34af7a1d1b77e58bfe368025cd42cf0c332a`, the integration of five historical public branches including `1d0b4ad76`. Its tree is the one checked above. Both archived P/D reruns match the original reports for all 34 cases. The aggregate archive at public `366606e69` matches both original `b12cc9555` repeats in every deterministic field. The separate aggregate base comparison uses `48d70f8ce`, which matches all 44 base runs at `94f5b57d9`. To rerun any other available source, substitute its manifest commit and `--expect` key. To run one case, add, for example, `--case v033ckpt-fine4-on-sync` for P/D.

The CLI inputs preserve the YAML configurations as JSON objects and the three original Mooncake traces as gzipped JSONL. Traces contain timestamps, lengths and synthetic block IDs. A one-field GLM checkpoint config identifies the architecture. The original Parquet tables and their metadata sidecars for all three versions produce the same canonical JSON digest, recorded as `portable_forward_fixture.normalized_timing_sha256`. To reproduce it, keep all 272 synthetic rows in order, remove `model_path` and `backend_version` from each row, and remove `parquet_sha256` and `backend_version` from the table metadata. Hash the resulting JSON object with keys `rows` and `metadata` using the serialization above. Those rows contain batch size, total prefill/KV-read tokens and latency in milliseconds for prefill or decode. The runner materializes version-specific Parquet plus its checksum sidecar and uses the checked-in H200 system configuration. Kimi uses fixed timing and its packaged architecture config. Case names distinguish coarse 2,176-token and fine four-token hashes, warm and cold traces, 48- and 512-page pools, checkpoint profiles on 0.32.0/0.33.0, and explicit transfer configuration in the two stop cases. The native short inputs retain the original canonical JSON bytes, SHA-256 `32a2acae3003a86d84559e13d23f5066a633095b8c88bbcce35cbba6a41c8afc`.

## Causes and controls

The verifier checks each stage's diagnostic fields against the archived digests of the controls and request traces. For the zero-decode-prefill stage, the verifier compares the stored control-output digest with the preceding saved prediction. The [reproduction commands](#inspect-or-reproduce) run that control on the selected native with `--control zero-decode-prefill`. For each suite, case and stage, the reference file gives the canonical JSON digest of all stage members except `cause` and `fields`. This covers the complete request-event pairs, control reports and restoring masks. For all 63 long P/D mask runs, the verifier applies the recorded field changes to the preceding prediction and checks the resulting report digest. Mask 0 must reproduce the scheduled prediction and the restoring mask must reproduce its predecessor. Each short queue-restoration digest must also match its preceding prediction. [Diagnostic references](controls/stage-diagnostics.json)

A case's `stages` list names each transition relevant to that case. It records the actual before/after values for every field changed at that transition, including changes later offset by another stage.

- **Input prefix reuse.** Clamp reused tokens to each request's original input length on readmission. Generated tokens could previously enter the numerator. In the six aggregate cases, the excluded count is 225 on 0.31.0 and 25 on 0.32.0/0.33.0, divided by 94,317,357 input tokens. The affected request ordinals and their previous and corrected counts accompany each case. Against the earlier aggregate base, sequence-length admission changes six cold predictions. Whole-sequence admission, full/partial prefix keys and generated-token reuse affect six warm predictions.
- **One final prompt token.** In each of the 144 short cases without cacheable Mamba state, the initial transition charges one final prompt token on decode for each of 14 full loads. Committed work initially rises by 14. In three tight async full-attention/window cases, the eight-token decode pass first diverges at pass 117 and takes another simulated millisecond. Nine of the 144 subsequently change at the admission stage and 24 at the window stage. The per-case stage list gives the individual timing and work changes, including overlapping stages, for all 30 cases with a net duration difference.
- **Complete local transfer.** The earliest change in 24 short cases with cacheable Mamba state skips the remote KV read on a complete decode-side hit. All 24 have a tight 36-page pool, a window group and decode prefix caching. Charging full-prompt bytes on both sources restores identical predictions for these cases. Earlier release of pages allows one 0.31.0 async case to reuse 16 more prompt tokens.
- **Destination admission and usable prefix.** A pass can admit multiple fitting destinations. A local state hit can also cover more tokens than the corresponding attention hit that the decoder can actually use. Restoring one admission per retry restores all affected fields in 15 of the 17 changed long cases. Two sync checkpoint cases also need the unrounded earlier lookup. Of 31 short cases affected at this stage, 19 restore with mask 1, 11 with mask 4 and one with mask 5. The long case entries include the first differing request event and the number of requests affected by each event.
- **Resident recurrent state and sliding windows.** Five short workloads change when a locally restored recurrent state resumes decode. Each records the six requests with changed timestamps. Retaining usable local window pages through transfer changes 40 short cases and two long window cases. On the sliding-window control, dropping only those pages restores the preceding reports on all 288 short inputs, including the 248 which already matched.
- **Destination waiting queue.** Eight tight workloads combine full attention, recurrent state and sliding windows with a warm decode cache. Since `1fd677fe6`, activated handoffs that already own pages or await their first prefix lookup participate in the reserved-destination queue. That changes when competing requests get scheduled. At `4c830ee59`, restoring only the earlier classification, `owns_destination_capacity() = prompt_is_prebuilt()`, reproduces every `178c225c8` field for all 288 cases. It restores the eight changed cases and preserves the other 280. Of the control binary's 287 embedded source inputs, 286 match the signed implementation byte-for-byte and one matches the patch. Each changed row also records a separate input control. Disabling decode prefix caching produces identical reports on all three sources. The implementation at `4c830ee59` matches `1fd677fe6` on every stable field in all 288 cases.

- **Prompt work after a destination handoff.** A never-preempted decode worker can recover attention through token 64 while its reusable state ends at 32. For a 65-token prompt it executes a 32-token intermediate forward and then samples on the final token. With a 7 ms decode-rank prefill price and a 2 ms decode price, the first sample arrives 9 ms after activation. A state already cached through token 64 needs only the 2 ms sampling pass. All 12 affected short cases have full attention, state, a sliding window and a warm decode cache. Eight also change the amount of prompt work executed as other requests pass through the worker. On the v0.31 synchronous case with both caches enabled (`0.31.0 full_state_window both True False`), request `r11` activates at 336.7 ms in both runs and its first sample moves from 337.7 to 339.7 ms. The table of per-stage fields records the first changed sample for each affected configuration. Setting only the decode worker’s fixed prefill price to zero reproduces every `4c830ee59` field for all 288 short configurations. Both repeats of all 34 long P/D and 22 aggregate configurations still match. vLLM submits the scheduled chunk to the worker and records an intermediate chunk as prefill. [v0.31 scheduler](https://github.com/vllm-project/vllm/blob/db9527a46873454610df6dbedf79a36d6bf1a7f6/vllm/v1/core/sched/scheduler.py#L1601) · [v0.32 execution](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/v1/engine/core.py#L668) · [v0.33 scheduler](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/v1/core/sched/scheduler.py#L1863)

Each run receipt records the Git revision, its tree and the full binary-capable Git patch for staged and unstaged tracked changes. New receipts also record the path and SHA-256 digest of each nonignored untracked file. The diagnostic patches preserve the exact controlled source trees. Each applies to the parent SHA in the manifest. In the admission build, bits 1, 2, 4, 8 and 16 independently restore one destination per retry, admission inside a pass, the earlier unrounded lookup, whole-suffix recomputation and bypass of fixed transfer latency on a local hit. Zero selects the measured new behavior. Masks combine bits. The manifest records the minimum restoring mask for each of the 31 short cases that changed at this stage. The verifier checks those masks, the cause of each transition and its changed fields against the adjacent source predictions. The sliding-window build retains hits unless the drop variable is present. Its drop setting reproduces all 288 short predictions recorded at `2b0cf36cf`. Restoring that intermediate from a public clone requires its two merge parents. The commands below fetch both and verify the reconstructed Git tree.

```bash
window_parent_a=93f91cb03c5c096f0d047d4abf40467d91dbe91c
window_parent_b=ecd83204d2333caf7789cd56ff30ee530e92f041
git -C "$repo" fetch origin "$window_parent_a"
git -C "$repo" fetch origin "$window_parent_b"
test "$(git -C "$repo" merge-tree --write-tree "$window_parent_a" "$window_parent_b")" = 040da90d1fb600322e29b09f8f90179bcef3464b
git -C "$repo" worktree add --detach "$scratch/admission" b9aa0cc1e29bfd421fc68bb436b98c4c65b24cc7
git -C "$scratch/admission" apply --index "$evidence/controls/admission-and-prefix.patch"
git -C "$repo" worktree add --detach "$scratch/window" 130bd3b799d7f5d628dc269072aef746def92392
git -C "$scratch/window" apply --index "$evidence/controls/sliding-window.patch"
build "$scratch/admission"
build "$scratch/window"
AISIM_DIAGNOSTIC_REVERT=5 replay "$scratch/admission" --suite short \
    --case '0.31.0 full_state_window both True False' --expect 0b17c18d4 --out "$scratch/mask5"
AISIM_DIAGNOSTIC_REVERT=1 replay "$scratch/admission" --suite pd \
    --case v033ckpt-coarse-on-async --expect 0b17c18d4 --out "$scratch/fifo"
AISIM_DIAGNOSTIC_DROP_WINDOW_HITS=1 replay "$scratch/window" --suite short \
    --expect 2b0cf36cf --out "$scratch/window-drop"
git -C "$repo" worktree add --detach "$scratch/queue" 4c830ee5919714658a2127b02e70ba136e3adacd
git -C "$scratch/queue" apply --index "$evidence/controls/destination-queue.patch"
test "$(git -C "$scratch/queue" write-tree)" = f82e115a3f92eb02e115adb7429f55ce5650ae26
build "$scratch/queue"
replay "$scratch/queue" --suite short --expect 178c225c8 --out "$scratch/earlier-queue"
```

For an input control, pass `--control decode-cold` or `--control full-prompt` to a short replay on each source. This changes only decode prefix caching and its match unit, or the two ranks' transfer timing mode, respectively. Use `compare` to compare the outputs.

## Transfer bytes and startup expectations

The independent GLM-5.3-Flash capture used TP4 on each GB300 server, FP8 KV cache, DS convolution layout and vLLM 0.33.0. Arm C recorded all six groups in each of 24 rank-level transfers. The attention group used 21,978,496 bytes per moved block, the ring 92,288, and each of four KDA groups 9,768,960. For a fresh 1,000-token prompt, one attention block and five fixed groups give 61,146,624 bytes per rank, or 61.146624 ms at a modeled decimal 1 GB/s. The log covers four ranks and six requests. Across all 28 requests in the three arms, the measured total was `21,978,496 × attention_blocks + 39,168,128`. The 0.32.0 capture measured the total, with its allocation among the state groups derived from connector code. The 0.33.0 per-group logs independently confirm those values. The test helpers `glm_transfer_bytes` and `measured_rows` share a 0.32.0/0.33.0 match arm for these equal group constants and request totals. The per-group capture validates each value used by that arm at 0.33.0. The synthetic TP2 CLI profiles independently use their declared group bytes and the synthetic forward timings above. [0.33.0 group measurements](../nixl-pd-transfer-bytes-20261117/measurements.json) · [Rank logs](../nixl-pd-transfer-bytes-20261117/captures/connector-ranks.txt) · [0.31.0/0.32.0 measurements](../nixl-pd-transfer-bytes-20261115/README.md) · [Transfer tests](../../../crates/core/src/engine/kv_manager/grouped_transfer.rs)

At context length `L`, block size `B`, window `W` and batch token limit `T`, the earlier steady bound used `min(ceil(L/B), ceil((W−1+T+B−1)/B))` pages. The startup peak now uses `ceil(min(L,W−1+2T)/B)+1`. Full attention still needs `ceil(L/B)` pages. The startup calculation allows two batches in flight and the extra window page reserved by vLLM. [Rust cache budget](../../../crates/core/src/perfmodel/fpm/resources.rs)

| Fixture | Earlier calculation | Startup calculation |
| --- | --- | --- |
| Grouped SDK budget and runtime grouped budget, `L=64,T=16` | Full, local and convolution groups give `4×32 + 4×16 + 6×8 = 240 B` | `4×32 + 5×16 + 10×8 = 288 B` |
| Grouped SDK budget, `L=64,T=1` | `4×32 + 3×16 + 2×8 = 192 B` | `4×32 + 4×16 + 3×8 = 216 B` |
| Rust runtime and decomposition budgets, `L=4096,W=32,B=16,T=128` | `11×160 = 1,760 B` | `19×160 = 3,040 B` |
| Workflow with recurrent state, `T=128` | `2048 + 656 + 272 + 128 = 3,104 B` | `2048 + 784 + 528 + 128 = 3,488 B`. The fixture reduces communication overhead from 50 B to 48 B, so the available pool moves from 3,486 B to the 3,488 B admission boundary. |
| GLM TP4 startup with one checkpoint | `482 attention + 1 ring + 4×1 state = 487` pages | Each aligned state group budgets `2 + 1 checkpoint` pages, yielding `482 + 1 + 4×3 = 495` pages of 13,516,800 B. A 490-page pool fails fresh admission. |

The grouped scheduler tests exercise individual cache states and event transitions. Their inline derivations specify block IDs, retained boundaries, inactive hits, copy allocations and remaining pool pages for each fixture. [SDK expectations](../../../python/aisim/tests/unit/sdk/test_fpm_profile.py) · [Onboarding expectations](../../../python/aisim/tests/unit/test_onboard_runtime.py) · [Workflow fixture](../../../tests/test_fpm_grouped_workflow.py) · [Scheduler cases](../../../crates/core/src/engine/scheduler/vllm/grouped_tests.rs)

## Source-bound tests

The local source build at `4c830ee59` passed the 557-test vLLM scheduler suite, the 98-test NIXL suite and the three SDK peak-budget tests named below. The checkout and native SHA-256 used for the replay matrix are in the manifest. The first command checks that the original evidence export at `47e305740` matches its product parent on every tracked path outside this directory.

```bash
git -C "$repo" diff --exit-code 4c830ee5919714658a2127b02e70ba136e3adacd 47e305740ac40a14fb559785736b1276ac1638ec -- . ':(exclude)benchmarks/evidence/grouped-pd-replay/**'
git -C "$repo" worktree add --detach "$scratch/source-tests" 4c830ee5919714658a2127b02e70ba136e3adacd
build "$scratch/source-tests"
cargo test --manifest-path "$scratch/source-tests/Cargo.toml" -p aisim-core --locked --lib engine::scheduler::vllm
cargo test --manifest-path "$scratch/source-tests/Cargo.toml" -p aisim-core --locked --lib perfmodel::fpm::nixl
uv run --project "$scratch/source-tests/python/aisim" --extra dev python -m pytest -q \
    "$scratch/source-tests/python/aisim/tests/unit/sdk/test_fpm_profile.py" \
    -k 'grouped_profile_memory_keeps_byte_budget_and_context_bound or runtime_grouped_memory_keeps_layout_and_transient_pages or grouped_budget_canonical_identity_and_bounds'
```
