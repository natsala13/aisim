# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""InferenceX AgentX points read from the private cache: verified inputs, replay config and silicon rows."""

import copy
import gzip
import hashlib
import json
import sys
from pathlib import Path

import blake3
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_agentx_inputs import sglang_replay_inputs

from scripts.e2e_accuracy import agentx_cache_points as cache
from scripts.e2e_accuracy.agentx_contract import score
from scripts.e2e_accuracy.agentx_inputs import replay_config as bundle_replay_config

REVISION = "a" * 40
CORPUS_REVISION = "b" * 40
NAMESPACES = {
    "trace-a": "weka:1111111111111111",
    "trace-b": "weka:2222222222222222",
    "trace-c": "weka:3333333333333333",
}
FIXTURE = Path(__file__).parent / "fixtures" / "agentx_cache" / "workload-manifest-447793.json"


def corpus_bytes():
    """Three plays with the requests the fixture timeline addresses (outer 5 has a subagent with three requests)."""

    def request(**extra):
        return {"out": 10, **extra}

    main_chain = [request() for _ in range(9)]
    main_chain[5] = request(requests=[request(), request(), request()])
    plays = [
        {"id": "trace-a", "block_size": 64, "requests": main_chain},
        {"id": "trace-b", "block_size": 64, "requests": []},
        {"id": "trace-c", "block_size": 64, "requests": [request() for _ in range(9)]},
    ]
    return "".join(json.dumps(play) + "\n" for play in plays).encode()


def workload(**changes):
    """A two-lane TP2/EP2 SGLang point with MTP, in the manifest's v1 schema."""
    value = {
        "schema": cache.WORKLOAD_SCHEMA,
        "point": {
            "id": "900001",
            "hardware": "h200",
            "precision": "fp8",
            "framework": "sglang",
            "conc": 2,
            "decode_tp": 2,
            "decode_ep": 2,
            "offload_mode": "off",
            "spec_method": "mtp",
        },
        "corpus": {
            "repository": "owner/corpus",
            "revision": CORPUS_REVISION,
            "filename": "traces.jsonl",
            "sha256": hashlib.sha256(corpus_bytes()).hexdigest(),
        },
        "harness": {"random_seed": 42},
        "profile": {
            "concurrency": 2,
            "duration_seconds": 3600.0,
            "grace_period_seconds": 30.0,
            "system_idle_gap_cap_seconds": 10.0,
            "trace_idle_gap_cap_seconds": 300.0,
            "random_seed": 42,
        },
        "lanes": [
            {
                "lane": 0,
                "trace_id": "trace-a",
                "corpus_index": 0,
                "namespace": NAMESPACES["trace-a"],
                "t_star_ms": 5.0e6,
            },
            {
                "lane": 1,
                "trace_id": "trace-b",
                "corpus_index": 4,
                "namespace": NAMESPACES["trace-b"],
                "t_star_ms": 7.5e6,
            },
        ],
        "lanes_in_corpus_order": True,
        "corpus_cursor": 5,
        "plays": {
            "trace-a": {"corpus_index": 0, "namespace": NAMESPACES["trace-a"]},
            "trace-b": {"corpus_index": 4, "namespace": NAMESPACES["trace-b"]},
            "trace-c": {"corpus_index": 9, "namespace": NAMESPACES["trace-c"]},
        },
        "kv": {"pool_tokens_per_rank": 6400, "pool_tokens_all_ranks": 12800, "rest_equals_per_rank_times_tp": True},
        "server": {
            "model_repo": None,
            "args": {"served-model-name": "Qwen/Qwen3.8-Flash-Next-FP8"},
            "simulated_acceptance_length": 2.32,
            "env_sglang": {"SGLANG_SIMULATE_ACC_LEN": "2.32", "SGLANG_SIMULATE_ACC_METHOD": "match-expected"},
            "sglang_runtime_version": "0.5.23",
            "effective": {
                "server_args": {
                    "tp_size": 2,
                    "ep_size": 2,
                    "dp_size": 1,
                    "pp_size": 1,
                    "page_size": 64,
                    "chunked_prefill_size": 8192,
                    "max_running_requests": 16,
                    "disable_radix_cache": False,
                    "enable_hierarchical_cache": False,
                    "kv_cache_dtype": "auto",
                    "enable_dp_attention": False,
                    "speculative_algorithm": "EAGLE",
                    "speculative_num_steps": 3,
                    "speculative_eagle_topk": 1,
                    "speculative_num_draft_tokens": 4,
                    "mamba_ssm_dtype": "float32",
                },
                "kv_cache": {"allocated_dtype": "bfloat16"},
                "startup": {
                    "max_total_num_tokens_per_rank": 6400,
                    "chunked_prefill_size": 8192,
                    "max_prefill_tokens": 16384,
                    "max_running_requests": 16,
                    "context_len": 262144,
                },
            },
        },
    }
    for path, replacement in changes.items():
        target = value
        *parents, last = path.split(".")
        for name in parents:
            target = target[name]
        target[last] = replacement
    return value


def timeline():
    def row(phase, outer, trace="trace-a", **extra):
        base = {
            "srcTrace": trace,
            "srcOuter": outer,
            "srcKind": "weka_main",
            "phase": phase,
            "isl": 1000 + outer,
            "osl": 20,
            "ttftMs": 100.0,
            "tpotMs": 10.0,
            "cancelled": False,
            "start": 2_000_000_000,
            "end": 4_000_000_000,
        }
        base.update(extra)
        return base

    return [
        row("warmup", 3, osl=1, tpotMs=None),
        row("profiling", 4),
        row("profiling", 5, srcKind="weka_subagent", srcInner=2, ttftMs=250.0, tpotMs=20.0),
        row("profiling", 6, trace="trace-c", srcKind="weka_flat"),
        row("profiling", 7, cancelled=True, ttftMs=None, tpotMs=None),
        row("profiling", 8, ttftMs=None, tpotMs=None),
    ]


def build_remote(tmp_path, *, point=None, requests=None, corpus=None, pins=None, **overrides):
    """A fake HF snapshot: cache manifest, one point and the corpus, plus the download function over it."""
    remote = tmp_path / "remote"
    base = remote / cache.BASE / cache.MODEL_DIR
    point = point or workload(**overrides)
    requests = timeline() if requests is None else requests
    files = {
        "points/900001/workload-manifest.json": json.dumps(point).encode(),
        "points/900001/request-timeline.json": gzip.compress(json.dumps({"requests": requests}).encode()),
    }
    manifest = {
        "schema": cache.RAW_SCHEMA,
        "pins": {"corpus": {**(pins or workload()["corpus"]), "stored_here": False}},
        "files": [
            {"path": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "kind": "x"}
            for name, data in files.items()
        ],
    }
    files["manifest.json"] = json.dumps(manifest).encode()
    for name, data in files.items():
        (base / name).parent.mkdir(parents=True, exist_ok=True)
        (base / name).write_bytes(data)
    corpus_file = remote / "corpus" / "traces.jsonl"
    corpus_file.parent.mkdir(parents=True)
    corpus_file.write_bytes(corpus_bytes() if corpus is None else corpus)
    calls = []

    def download(repo, name, revision):
        calls.append((repo, name, revision))
        return remote / (name if repo == cache.CACHE_REPO else "corpus/traces.jsonl")

    return download, calls, remote


def fetched(tmp_path, **kwargs):
    download, _, _ = build_remote(tmp_path, **kwargs)
    root = tmp_path / "root"
    cache.fetch(REVISION, root, ["900001"], download=download)
    return root


def loaded(tmp_path, **kwargs):
    return cache.load_point(fetched(tmp_path, **kwargs), "900001")


def config(point, **kwargs):
    return cache.replay_config(
        point, corpus_path=kwargs.pop("corpus_path", "traces.jsonl"), database_version="0.5.23", **kwargs
    )


def test_fetch_verifies_files_and_pins_every_download_to_the_revision(tmp_path):
    download, calls, _ = build_remote(tmp_path)
    root = tmp_path / "root"
    document = cache.fetch(REVISION, root, ["900001"], download=download)
    assert document["pins"]["corpus"]["revision"] == CORPUS_REVISION
    assert {(repo, revision) for repo, _, revision in calls if repo == cache.CACHE_REPO} == {
        (cache.CACHE_REPO, REVISION)
    }
    assert ("owner/corpus", "traces.jsonl", CORPUS_REVISION) in calls
    point = cache.load_point(root, "900001")
    assert point["workload"]["point"]["id"] == "900001" and len(point["timeline"]) == 6
    assert (root / cache.CORPUS_FILE).read_bytes() == corpus_bytes()


@pytest.mark.parametrize("revision", ["main", "abc", "A" * 40, "a" * 39, ""])
def test_fetch_requires_an_immutable_revision(tmp_path, revision):
    download, calls, _ = build_remote(tmp_path)
    with pytest.raises(ValueError, match="immutable"):
        cache.fetch(revision, tmp_path / "root", ["900001"], download=download)
    assert not calls


@pytest.mark.parametrize("point_id", ["900002", "../x", "9;1"])
def test_fetch_rejects_a_point_the_manifest_does_not_list(tmp_path, point_id):
    download, _, _ = build_remote(tmp_path)
    with pytest.raises(ValueError):
        cache.fetch(REVISION, tmp_path / "root", [point_id], download=download)


def test_fetch_rejects_a_file_that_differs_from_the_manifest(tmp_path):
    download, _, remote = build_remote(tmp_path)
    path = remote / cache.BASE / cache.MODEL_DIR / "points/900001/workload-manifest.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="checksum"):
        cache.fetch(REVISION, tmp_path / "root", ["900001"], download=download)


def test_load_rechecks_files_after_fetch(tmp_path):
    root = fetched(tmp_path)
    target = root / cache.BASE / cache.MODEL_DIR / "points/900001/request-timeline.json"
    target.write_bytes(gzip.compress(json.dumps({"requests": []}).encode()))
    with pytest.raises(ValueError, match="checksum"):
        cache.load_point(root, "900001")


def test_fetch_rejects_a_corpus_that_differs_from_the_pin(tmp_path):
    download, _, _ = build_remote(tmp_path, corpus=corpus_bytes() + b"\n")
    with pytest.raises(ValueError, match="corpus checksum"):
        cache.fetch(REVISION, tmp_path / "root", ["900001"], download=download)
    assert not (tmp_path / "root" / cache.CORPUS_FILE).exists()


def test_fetch_rejects_a_corpus_with_another_block_size(tmp_path):
    odd = (json.dumps({"id": "t", "block_size": 16, "requests": []}) + "\n").encode()
    point = workload()
    point["corpus"]["sha256"] = hashlib.sha256(odd).hexdigest()
    download, _, _ = build_remote(tmp_path, point=point, corpus=odd, pins=point["corpus"])
    with pytest.raises(ValueError, match="block size"):
        cache.fetch(REVISION, tmp_path / "root", ["900001"], download=download)


def test_fetch_can_skip_the_corpus(tmp_path):
    download, calls, _ = build_remote(tmp_path)
    cache.fetch(REVISION, tmp_path / "root", ["900001"], download=download, corpus=False)
    assert all(repo == cache.CACHE_REPO for repo, _, _ in calls)


def test_replay_config_maps_the_resolved_settings(tmp_path):
    result = config(loaded(tmp_path), corpus_path=tmp_path / "traces.jsonl")
    engine = result["engine"]
    assert (engine["backend"], engine["hardware"], engine["model"]) == (
        "sglang",
        "h200_sxm",
        "Qwen/Qwen3.8-Flash-Next-FP8",
    )
    assert (engine["backend_version"], result["prediction_database_version"]) == ("0.5.23", "0.5.23")
    assert engine["context_length"] == 262144
    assert engine["nextn"] == 3 and engine["nextn_accepted"] == pytest.approx(1.32)
    worker = engine["workers"]["aggregated"]
    assert worker["parallelism"] == {"tensor": 2, "moe_tensor": 1, "moe_expert": 2, "attention_data": 1, "replicas": 1}
    assert worker["kv_cache"] == {
        "block_size": 64,
        "prefix_caching": True,
        "capacity": {"type": "fixed", "blocks": 100},
    }
    assert worker["scheduler"] == {"max_batched_tokens": 8192, "max_sequences": 16}
    source, load = result["traffic"]["source"], result["traffic"]["load"]
    assert source["paths"] == [str((tmp_path / "traces.jsonl").resolve())]
    assert (source["format"], source["block_size"], source["nested_timestamp_basis"]) == ("weka", 64, "absolute")
    assert source["client"] == "agentx"
    assert load["agentic_lanes"] == 2 and load["agentic_warmup_policy"] == "live_trajectory_v1"
    assert load["agentic_snapshot"] == {
        "seed": 42,
        "corpus_cursor": 5,
        "initial_selections": [
            {"source_play_id": "weka:1111111111111111:play:trace-a", "t_star_ms": 5.0e6},
            {"source_play_id": "weka:2222222222222222:play:trace-b", "t_star_ms": 7.5e6},
        ],
    }
    assert load["agentic_profile"] == {
        "duration_seconds": 3600.0,
        "global_idle_cap_seconds": 10.0,
        "tree_idle_cap_seconds": 300.0,
        "response_grace_seconds": 30.0,
        "cancel_drain_seconds": 10,
    }


@pytest.mark.usefixtures("raw_data_coordinates")
@pytest.mark.parametrize("client,expected_gap_ms", [(None, 0.0), ("recorded", 500.0)])
def test_cache_point_nested_play_uses_agentx_spawn_and_join_timing(tmp_path, client, expected_gap_ms):
    pytest.importorskip("aisim._runtime")
    from aisim import CorePredictionConfig, EngineReplayRunnerFactory, ReplayOutputRequirements
    from aisim.compiler import prediction_to_replay_spec

    def request(t, hashes, output, api_time):
        return {
            "t": t,
            "type": "s",
            "model": "Qwen/Qwen3-0.6B",
            "in": 64 * len(hashes),
            "out": output,
            "api_time": api_time,
            "hash_ids": hashes,
        }

    # The recorded client waits 500 ms before spawning and after joining. AgentX
    # releases the child as the main turn returns and joins it without that gap.
    play = {
        "id": "nested",
        "block_size": 64,
        "hash_id_scope": "local",
        "requests": [
            request(0.0, [1, 2], 2, 1.0),
            {
                "t": 1.5,
                "type": "subagent",
                "agent_id": "worker",
                "subagent_type": "Explore",
                "duration_ms": 500,
                "status": "completed",
                "requests": [request(1.5, [10, 11], 20, 0.5)],
            },
            request(2.5, [1, 2, 3], 2, 1.0),
        ],
    }
    # Start the lane in a filler, then consume the nested play from its root.
    filler = {**play, "id": "filler", "requests": [request(0.0, [99], 2, 1.0), request(1.0, [99, 100], 2, 1.0)]}
    corpus = (json.dumps(filler) + "\n" + json.dumps(play) + "\n").encode()
    namespace = "weka:fffc8b0f1578cbcf"  # BLAKE3 of traces.jsonl#000000, as in the real cache manifest.
    manifest = workload(**{"server.effective.server_args.speculative_algorithm": None})
    manifest["point"]["conc"] = 1
    manifest["profile"].update(concurrency=1, duration_seconds=4.0)
    manifest["corpus"]["sha256"] = hashlib.sha256(corpus).hexdigest()
    manifest["lanes"] = [{"lane": 0, "namespace": namespace, "trace_id": "filler", "corpus_index": 0, "t_star_ms": 1.0}]
    manifest["plays"] = {
        "filler": {"corpus_index": 0, "namespace": namespace},
        "nested": {"corpus_index": 1, "namespace": "weka:a16362af2eafb047"},
    }
    manifest["corpus_cursor"] = 1
    root = fetched(tmp_path, point=manifest, corpus=corpus, pins=manifest["corpus"], requests=[])
    raw = config(cache.load_point(root, "900001"), corpus_path=root / cache.CORPUS_FILE, model="Qwen/Qwen3-0.6B")
    # Isolate the traffic consumer from performance data and model downloads.
    raw["engine"]["workers"]["aggregated"]["timing"] = {"type": "fixed", "prefill_ms": 100, "decode_ms": 100}
    for field in ("estimation_mode", "estimator_config", "kvcache_quant_mode", "systems_paths"):
        raw["engine"].pop(field)  # Performance-model controls do not apply to fixed timing.
    if client is not None:
        raw["traffic"]["source"]["client"] = client
    spec = prediction_to_replay_spec(CorePredictionConfig.model_validate({k: raw[k] for k in ("engine", "traffic")}))
    native = (
        EngineReplayRunnerFactory()
        .create(0)
        .run(spec, output_requirements=ReplayOutputRequirements(include_raw_report=True, capture_per_request=True))
        .metadata["native_report"]
    )
    # Inspect the first nested play consumed after the selected filler.
    by_play = {}
    for record in native["per_request"]:
        agentic = record["agentic"]
        key = agentic["request_id"].rsplit(":request:", 1)[1]
        by_play.setdefault(agentic["play_id"], {})[key] = record
    nested = [rows for rows in by_play.values() if "outer:1:inner:0" in rows]
    assert nested, {play_id: list(rows) for play_id, rows in by_play.items()}
    first = min(nested, key=lambda rows: min(row["arrival_time_ms"] for row in rows.values()))
    assert set(first) == {"outer:0", "outer:1:inner:0", "outer:2"}
    assert all(row["terminal_status"] == "completed" for row in first.values())
    parent, child, joined = (first[key] for key in ("outer:0", "outer:1:inner:0", "outer:2"))
    assert child["arrival_time_ms"] - (parent["arrival_time_ms"] + parent["e2e_latency_ms"]) == pytest.approx(
        expected_gap_ms
    )
    # The long child response, rather than the main chain's think time, holds the join.
    assert joined["arrival_time_ms"] - (child["arrival_time_ms"] + child["e2e_latency_ms"]) == pytest.approx(
        expected_gap_ms
    )
    # Synthetic silicon identities must match the real consumer's main and nested
    # request IDs through the same normalization and scorer used by run_point.
    from scripts.e2e_accuracy.run_agentx_accuracy import normalize_native

    observations = cache.silicon_observations(
        {
            "workload": manifest,
            "timeline": [
                {
                    "srcTrace": "nested",
                    "srcOuter": outer,
                    "srcInner": inner,
                    "phase": "profiling",
                    "isl": tokens,
                    "osl": output,
                    "ttftMs": 100.0,
                    "tpotMs": 100.0,
                    "start": 0,
                    "end": 3_000_000_000,
                }
                for outer, inner, tokens, output in ((0, None, 128, 2), (1, 0, 128, 20), (2, None, 192, 2))
            ],
        }
    )
    predicted = normalize_native({"per_request": list(first.values())}, observations, "official")
    scores = score(observations, predicted, "successful_profile_span")
    assert scores["coverage"]["matched"] == 3
    assert all(pair["input_length_matches"] for pair in scores["pairs"])


def test_replay_config_without_speculation_has_no_acceptance(tmp_path):
    point = loaded(tmp_path)
    args = point["workload"]["server"]["effective"]["server_args"]
    args.update(speculative_algorithm=None, speculative_num_steps=None, speculative_num_draft_tokens=None)
    engine = config(point)["engine"]
    assert engine["nextn"] == 0 and "nextn_accepted" not in engine


def test_replay_config_follows_the_reviewed_glm_policy_for_the_same_facts(tmp_path):
    """The cache path and the bundle path derive the same engine and traffic from equal measured facts."""
    run = sglang_replay_inputs(tmp_path, acceptance={"verification_depth": 3, "accepted_draft_tokens": 1.32})
    expected = bundle_replay_config(tmp_path, run)
    point = loaded(tmp_path / "cache")
    server = point["workload"]["server"]
    args = server["effective"]["server_args"]
    args.update(tp_size=8, ep_size=1, chunked_prefill_size=512, max_running_requests=32)
    server["effective"]["startup"].update(chunked_prefill_size=512, max_running_requests=32, context_len=8192)
    server["effective"]["startup"]["max_total_num_tokens_per_rank"] = 8192 // 8
    point["workload"]["kv"]["pool_tokens_per_rank"] = 8192 // 8
    point["workload"]["lanes"] = point["workload"]["lanes"][:1]
    point["workload"]["profile"].update(
        concurrency=1, duration_seconds=60.0, system_idle_gap_cap_seconds=2.0, grace_period_seconds=5.0
    )
    point["workload"]["lanes"][0].update(namespace="weka:1111111111111111", trace_id="trace")
    point["workload"]["corpus_cursor"] = 1
    point["workload"]["point"]["hardware"] = "b300"
    actual = cache.replay_config(
        point, corpus_path="traces.jsonl", database_version="0.5.21", model="nvidia/GLM-5.3-NVFP4"
    )
    assert run["tensor_parallel"] == 8 and run["hardware"] == "B300"
    for config_ in (expected, actual):
        config_["traffic"]["load"]["agentic_snapshot"]["initial_selections"][0]["t_star_ms"] = 0
        config_["traffic"]["source"]["paths"] = ["traces.jsonl"]
        config_["engine"]["backend_version"] = "x"
    assert actual.pop("op_data_probe") is None
    assert actual["engine"].pop("kvcache_quant_mode") == "bfloat16"
    # Cache points select the measured client instead of the legacy bundle's default.
    assert actual["traffic"]["source"].pop("client") == "agentx"
    assert actual["engine"].pop("nextn_accepted") == pytest.approx(expected["engine"].pop("nextn_accepted"))
    assert actual == expected


@pytest.mark.parametrize(
    "path,value,message",
    [
        ("server.effective.server_args.enable_hierarchical_cache", True, "HiCache"),
        ("server.effective.server_args.dp_size", 2, "parallelism"),
        ("server.effective.server_args.pp_size", 2, "parallelism"),
        ("server.effective.server_args.enable_dp_attention", True, "parallelism"),
        ("server.effective.server_args.ep_size", 3, "parallelism"),
        ("server.effective.server_args.speculative_eagle_topk", 2, "speculative"),
        ("server.effective.server_args.speculative_num_draft_tokens", 5, "speculative"),
        ("server.effective.server_args.speculative_algorithm", "NGRAM", "speculative"),
        ("server.simulated_acceptance_length", None, "acceptance"),
        ("server.simulated_acceptance_length", 0.5, "acceptance"),
        ("server.simulated_acceptance_length", 4.5, "acceptance"),
        ("server.simulated_acceptance_length", float("nan"), "acceptance"),
        ("server.simulated_acceptance_length", True, "acceptance"),
        ("server.env_sglang.SGLANG_SIMULATE_ACC_METHOD", "multinomial", "match-expected"),
        ("server.env_sglang.SGLANG_SIMULATE_ACC_METHOD", None, "match-expected"),
        ("server.env_sglang.SGLANG_SIMULATE_ACC_LEN", "2.06", "match-expected"),
        ("server.env_sglang", {}, "match-expected"),
        ("server.env_sglang.SGLANG_SIMULATE_ACC_LEN", "abc", "match-expected"),
        ("server.env_sglang.SGLANG_SIMULATE_ACC_LEN", None, "match-expected"),
        ("server.args.served-model-name", None, "model identity"),
    ],
)
def test_replay_config_refuses_what_the_replay_cannot_represent(tmp_path, path, value, message):
    point = loaded(tmp_path)
    target = point["workload"]
    *parents, last = path.split(".")
    for name in parents:
        target = target[name]
    target[last] = value
    with pytest.raises(ValueError, match=message):
        config(point)


def hicache_changes():
    """Workload changes that turn the fixture into a single-rank HiCache point with the worker's host pools."""
    args = "server.effective.server_args."
    return {
        args + "tp_size": 1,
        args + "ep_size": 1,
        args + "enable_hierarchical_cache": True,
        args + "hicache_size": 200,
        args + "hicache_ratio": 2.0,
        args + "hicache_write_policy": "write_back",
        args + "hicache_storage_backend": None,
        args + "hicache_io_backend": "kernel",
        "server.effective.hicache": {
            "host_kv_pool_tokens": 8977536,
            "host_kv_pool_gb": 119.51,
            "host_mamba_state_slots": 1227,
            "host_mamba_gb": 72.42,
            "host_indexer_pages": 140274,
            "host_indexer_gb": 7.47,
        },
    }


def test_a_hicache_point_maps_the_host_kv_pool_the_worker_allocated(tmp_path):
    point = loaded(tmp_path, **hicache_changes())
    engine = config(point)["engine"]["workers"]["aggregated"]["kv_cache"]
    # 8,977,536 host tokens in 64-token pages; the device capacity is unchanged.
    assert engine["hicache"] == {"num_host_blocks": 140274, "write_policy": "write_back"}
    assert engine["capacity"] == {"type": "fixed", "blocks": 100}
    # (119.51 + 7.47) GB over 8,977,536 tokens: 13 layers of FP8 K and V (13,312 B) plus the indexer key (832 B).
    assert engine["bytes_per_token"] == 14144
    modeled = cache.not_modeled(point["workload"])
    assert modeled["hicache_host_mamba_state_slots"] == {
        "slots": 1227,
        "host_kv_tokens_per_slot": 7317,
        "note": "not modeled; may cap host prefix reuse below the host KV pool",
    }
    assert modeled["hicache_host_indexer_pages"] == 140274
    assert "page bytes = measured host KV and indexer bytes per token" in modeled["hicache_transfer"]
    assert "without the Mamba-state bytes" in modeled["hicache_transfer"]
    assert set(modeled) == {
        "hicache_io_backend",
        "hicache_host_mamba_state_slots",
        "hicache_host_indexer_pages",
        "hicache_transfer",
        "mamba_ssm_dtype",
    }


def test_a_point_without_hicache_has_no_hicache_block_or_fixed_bytes_per_token(tmp_path):
    kv_cache = config(loaded(tmp_path))["engine"]["workers"]["aggregated"]["kv_cache"]
    assert "hicache" not in kv_cache and "bytes_per_token" not in kv_cache


@pytest.mark.parametrize(
    "allocated,requested,mode",
    [
        ("bfloat16", "auto", "bfloat16"),
        ("bfloat16", "bfloat16", "bfloat16"),
        ("float8_e4m3fn", "fp8_e4m3", "fp8"),
        ("float8_e4m3fn", "auto", "fp8"),
    ],
)
def test_the_engine_kv_precision_is_the_dtype_the_worker_allocated(tmp_path, allocated, requested, mode):
    changes = {
        "server.effective.kv_cache.allocated_dtype": allocated,
        "server.effective.server_args.kv_cache_dtype": requested,
    }
    assert config(loaded(tmp_path, **changes))["engine"]["kvcache_quant_mode"] == mode


@pytest.mark.parametrize(
    "path,value,message",
    [
        ("server.effective.kv_cache", None, "missing or not mapped"),
        ("server.effective.kv_cache", {}, "missing or not mapped"),
        ("server.effective.kv_cache.allocated_dtype", "float16", "missing or not mapped"),
        ("server.effective.kv_cache.allocated_dtype", None, "missing or not mapped"),
        ("server.effective.server_args.kv_cache_dtype", "fp8_e4m3", "disagrees with the KV pool dtype"),
        ("server.effective.server_args.kv_cache_dtype", "fp8_e5m2", "disagrees with the KV pool dtype"),
    ],
)
def test_loading_refuses_an_unmapped_or_inconsistent_kv_pool_dtype(tmp_path, path, value, message):
    with pytest.raises(ValueError, match=message):
        loaded(tmp_path, **{path: value})


@pytest.mark.parametrize("policy", sorted(cache.HICACHE_WRITE_POLICIES))
def test_every_supported_hicache_write_policy_is_passed_through(tmp_path, policy):
    point = loaded(tmp_path, **{**hicache_changes(), "server.effective.server_args.hicache_write_policy": policy})
    assert config(point)["engine"]["workers"]["aggregated"]["kv_cache"]["hicache"]["write_policy"] == policy


@pytest.mark.parametrize(
    "path,value",
    [
        ("server.effective.server_args.tp_size", 2),
        ("server.effective.server_args.hicache_storage_backend", "file"),
        ("server.effective.server_args.disable_radix_cache", True),
        ("server.effective.server_args.hicache_write_policy", "write_around"),
        ("server.effective.server_args.hicache_write_policy", None),
        ("server.effective.hicache.host_kv_pool_tokens", 8977537),
    ],
)
def test_a_hicache_point_the_replay_cannot_map_is_refused(tmp_path, path, value):
    point = loaded(tmp_path, **hicache_changes())
    target = point["workload"]
    *parents, last = path.split(".")
    for name in parents:
        target = target[name]
    target[last] = value
    with pytest.raises(ValueError, match="HiCache"):
        config(point)


@pytest.mark.parametrize(
    "path,value,message",
    [
        ("server.effective.hicache", None, "not recorded"),
        ("server.effective.hicache.host_kv_pool_tokens", 0, "not recorded"),
        ("server.effective.hicache.host_mamba_state_slots", 1.5, "not recorded"),
        ("server.effective.hicache.host_indexer_gb", None, "not recorded"),
        ("server.effective.hicache.host_kv_pool_gb", float("nan"), "not recorded"),
        # The pools add up to 199.4 GB of the 200 GB host size; 5% off is another run's log.
        ("server.effective.hicache.host_kv_pool_gb", 129.51, "disagree with the configured host size"),
        ("server.effective.server_args.hicache_size", None, "disagree with the configured host size"),
        ("server.effective.server_args.hicache_size", 0, "disagree with the configured host size"),
    ],
)
def test_loading_refuses_host_pools_that_are_missing_or_disagree_with_the_host_size(tmp_path, path, value, message):
    with pytest.raises(ValueError, match=message):
        loaded(tmp_path, **{**hicache_changes(), path: value})


def test_an_indexer_pool_that_does_not_cover_the_kv_pool_pages_is_refused(tmp_path):
    point = loaded(tmp_path, **hicache_changes())
    point["workload"]["server"]["effective"]["hicache"]["host_indexer_pages"] = 130000
    with pytest.raises(ValueError, match="indexer pool does not cover the same pages"):
        config(point)


def test_a_host_pool_of_less_than_a_byte_per_token_is_refused(tmp_path):
    point = loaded(tmp_path, **hicache_changes())
    point["workload"]["server"]["effective"]["hicache"].update(host_kv_pool_gb=1e-4, host_indexer_gb=1e-4)
    with pytest.raises(ValueError, match="less than one byte per token"):
        config(point)


def test_loading_refuses_host_pools_recorded_for_a_point_without_hicache(tmp_path):
    changes = {"server.effective.hicache": hicache_changes()["server.effective.hicache"]}
    with pytest.raises(ValueError, match="without HiCache"):
        loaded(tmp_path, **changes)


def test_replay_config_accepts_an_explicit_model_identity(tmp_path):
    point = loaded(tmp_path)
    point["workload"]["server"]["args"] = {}
    assert config(point, model="Qwen/Qwen3.8-Flash-Next-FP8")["engine"]["model"] == "Qwen/Qwen3.8-Flash-Next-FP8"


def test_resolved_model_identity_precedes_endpoint_alias_and_recipe(tmp_path):
    point = loaded(tmp_path, **{"server.effective.server_args.model_path": "Qwen/Qwen3-0.6B"})
    point["workload"]["server"].update(model_repo="recipe/model", args={"served-model-name": "endpoint-alias"})
    assert config(point)["engine"]["model"] == "Qwen/Qwen3-0.6B"
    assert config(point, model="explicit/model")["engine"]["model"] == "explicit/model"
    assert "model_path" not in cache.not_modeled(point["workload"])


@pytest.mark.parametrize("declared", [None, 262144])
def test_declared_context_length_agrees_with_startup(tmp_path, declared):
    point = loaded(tmp_path, **{"server.effective.server_args.context_length": declared})
    assert config(point)["engine"]["context_length"] == 262144


def test_context_length_disagreement_is_rejected_at_load_and_config(tmp_path):
    with pytest.raises(ValueError, match="startup record"):
        loaded(tmp_path, **{"server.effective.server_args.context_length": 4096})
    point = loaded(tmp_path / "valid")
    point["workload"]["server"]["effective"]["server_args"]["context_length"] = 4096
    with pytest.raises(ValueError, match="context_length"):
        config(point)


@pytest.mark.parametrize("disabled", [None, "false", 0, 1])
def test_radix_cache_flag_requires_a_boolean(tmp_path, disabled):
    with pytest.raises(ValueError, match="disable_radix_cache"):
        loaded(tmp_path, **{"server.effective.server_args.disable_radix_cache": disabled})


@pytest.mark.parametrize("disabled", [False, True])
def test_boolean_radix_cache_flag_maps_to_prefix_caching(tmp_path, disabled):
    point = loaded(tmp_path, **{"server.effective.server_args.disable_radix_cache": disabled})
    assert config(point)["engine"]["workers"]["aggregated"]["kv_cache"]["prefix_caching"] is (not disabled)


@pytest.mark.parametrize("probe", ["/absolute", "../escape", "tables\\file", "{unknown}", "{", 42])
def test_invalid_op_data_probe_fails_before_starting_replay(tmp_path, monkeypatch, probe):
    root = fetched(tmp_path / "fetched")
    monkeypatch.setattr(cache.subprocess, "run", lambda *a, **k: pytest.fail("replay must not start"))
    with pytest.raises(ValueError, match="op_data_probe"):
        cache.run_point(root, "900001", tmp_path / "out", database_version="0.5.23", timeout=5, op_data_probe=probe)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("probe", [None, "{hardware}/attention/sglang/{version}/context_attention_perf.parquet"])
def test_valid_op_data_probe_is_preserved(tmp_path, probe):
    assert config(loaded(tmp_path), op_data_probe=probe)["op_data_probe"] == probe


def test_every_resolved_setting_no_mapping_consumes_is_reported_not_modeled(tmp_path):
    point = loaded(tmp_path)
    assert cache.not_modeled(point["workload"]) == {"mamba_ssm_dtype": "float32"}
    point["workload"]["server"]["effective"]["server_args"].update(
        quantization="modelopt_mixed",
        attention_backend="trtllm_mha",
        mem_fraction_static=0.88,
    )
    assert set(cache.not_modeled(point["workload"])) == {
        "attention_backend",
        "mamba_ssm_dtype",
        "mem_fraction_static",
        "quantization",
    }


@pytest.mark.parametrize(
    "path,value",
    [
        ("schema", "other/v1"),
        ("point.id", "900002"),
        ("point.framework", "vllm"),
        ("point.hardware", "mi355x"),
        ("corpus.revision", "c" * 40),
        ("corpus.sha256", "0" * 64),
        ("profile.concurrency", 3),
        ("profile.duration_seconds", 0),
        ("profile.random_seed", 7),
        ("point.conc", 3),
        ("lanes_in_corpus_order", False),
        ("corpus_cursor", 6),
        ("kv.rest_equals_per_rank_times_tp", False),
        ("kv.pool_tokens_per_rank", 0),
        ("server.effective.startup.max_running_requests", 8),
        ("server.effective.startup.max_total_num_tokens_per_rank", 100),
        ("server.effective.startup", None),
    ],
)
def test_workload_validation_rejects_inconsistent_manifests(tmp_path, path, value):
    point = workload()
    target = point
    *parents, last = path.split(".")
    for name in parents:
        target = target[name]
    target[last] = value
    download, _, _ = build_remote(tmp_path, point=point)
    with pytest.raises(ValueError):
        cache.fetch(REVISION, tmp_path / "root", ["900001"], download=download)
        cache.load_point(tmp_path / "root", "900001")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p["lanes"][1].update(namespace="weka:9999999999999999"),
        lambda p: p["lanes"][1].update(corpus_index=0),
        lambda p: p["lanes"][1].update(trace_id="missing"),
        lambda p: p["lanes"][1].update(t_star_ms=0),
        lambda p: p["lanes"][0].update(lane=3),
        lambda p: p["plays"]["trace-c"].update(namespace=NAMESPACES["trace-a"]),
        lambda p: p["plays"]["trace-c"].update(namespace="weka:xyz"),
    ],
)
def test_workload_validation_rejects_bad_lane_or_play_identity(tmp_path, mutate):
    point = workload()
    mutate(point)
    download, _, _ = build_remote(tmp_path, point=point)
    root = tmp_path / "root"
    cache.fetch(REVISION, root, ["900001"], download=download)
    with pytest.raises(ValueError):
        cache.load_point(root, "900001")


def test_manifest_validation_rejects_unsafe_and_duplicate_entries():
    entry = {"path": "a.json", "bytes": 1, "sha256": "0" * 64}
    pins = {"corpus": {"repository": "r", "revision": "b" * 40, "filename": "f", "sha256": "0" * 64}}
    base = {"schema": cache.RAW_SCHEMA, "pins": pins, "files": [entry]}
    assert list(cache.validate_manifest(base)) == ["a.json"]
    for bad in (
        {**base, "schema": "x"},
        {**base, "files": []},
        {**base, "files": [entry, entry]},
        {**base, "files": [{**entry, "path": "../a.json"}]},
        {**base, "files": [{**entry, "path": "/a.json"}]},
        {**base, "files": [{**entry, "path": "a\\b.json"}]},
        {**base, "files": [{**entry, "sha256": "short"}]},
        {**base, "files": [{**entry, "bytes": "1"}]},
        {**base, "pins": {"corpus": {**pins["corpus"], "revision": "main"}}},
        {**base, "pins": {}},
    ):
        with pytest.raises(ValueError):
            cache.validate_manifest(bad)


def test_silicon_rows_are_keyed_like_replay_request_ids(tmp_path):
    rows = {row["key"]: row for row in cache.silicon_observations(loaded(tmp_path))}
    assert set(rows) == {
        "weka:1111111111111111:request:outer:3",
        "weka:1111111111111111:request:outer:4",
        "weka:1111111111111111:request:outer:5:inner:2",
        "weka:3333333333333333:request:outer:6",
        "weka:1111111111111111:request:outer:7",
        "weka:1111111111111111:request:outer:8",
    }
    assert rows["weka:1111111111111111:request:outer:3"]["phase"] == "preparation"
    main = rows["weka:1111111111111111:request:outer:4"]
    assert (main["phase"], main["status"], main["ttft_ms"], main["tpot_ms"]) == ("profile", "completed", 100.0, 10.0)
    assert (main["input_length"], main["output_length"], main["start_ms"], main["end_ms"]) == (1004, 20, 2000.0, 4000.0)
    assert rows["weka:1111111111111111:request:outer:5:inner:2"]["ttft_ms"] == 250.0
    cancelled = rows["weka:1111111111111111:request:outer:7"]
    assert (cancelled["status"], cancelled["failure_reason"], cancelled["ttft_ms"]) == (
        "cancelled",
        "measurement_cancelled",
        None,
    )
    missing = rows["weka:1111111111111111:request:outer:8"]
    assert (missing["status"], missing["failure_reason"]) == ("failed", "measurement_metrics_unavailable")


@pytest.mark.parametrize(
    "change",
    [{"srcTrace": "unknown"}, {"phase": "cooldown"}, {"srcOuter": "4"}, {"srcOuter": None}],
)
def test_silicon_rows_reject_requests_the_manifest_cannot_name(tmp_path, change):
    requests = timeline()
    requests[1].update(change)
    point = loaded(tmp_path, requests=requests)
    with pytest.raises(ValueError, match="outside"):
        cache.silicon_observations(point)


def test_silicon_rows_score_against_replay_rows_with_the_existing_scorer(tmp_path):
    observations = cache.silicon_observations(loaded(tmp_path))
    predictions = [
        {
            "key": row["key"],
            "phase": row["phase"],
            "status": "completed",
            "input_length": row["input_length"],
            "output_length": row["output_length"],
            "ttft_ms": 110.0,
            "tpot_ms": 9.0,
        }
        for row in observations
        if row["status"] == "completed"
    ]
    scores = score(observations, predictions, "successful_profile_span")
    assert scores["coverage"]["measured"] == 5 and scores["coverage"]["matched"] == 3
    assert (
        scores["coverage"]["measurement_cancelled"] == 1 and scores["coverage"]["measurement_metrics_unavailable"] == 1
    )
    matched = [pair for pair in scores["pairs"] if pair["status"] == "matched"]
    assert [round(pair["ttft_ms_ape"], 6) for pair in matched[:1]] == [10.0]
    assert round(matched[0]["tpot_ms_ape"], 6) == 10.0


def test_the_real_manifest_satisfies_the_contract_and_maps_to_a_config():
    """Point 447793 as published at cache commit 23701438e2d208cc1c0de2173e00116bb6a38b91 (H200 FP8, TP2/EP2, MTP)."""
    real = json.loads(FIXTURE.read_text())
    document = {"pins": {"corpus": real["corpus"]}}
    cache.validate_workload(real, document, "447793")
    result = cache.replay_config({"workload": real}, corpus_path="traces.jsonl", database_version="0.5.23")
    engine = result["engine"]
    assert engine["model"] == "Qwen/Qwen3.8-Flash-Next-FP8" and engine["hardware"] == "h200_sxm"
    assert engine["workers"]["aggregated"]["parallelism"]["moe_expert"] == 2
    assert engine["workers"]["aggregated"]["kv_cache"]["capacity"]["blocks"] == 2895232 // 64
    assert engine["nextn"] == 3 and engine["nextn_accepted"] == pytest.approx(1.32)
    assert engine["context_length"] == 262144
    assert result["traffic"]["load"]["agentic_snapshot"]["initial_selections"][0]["source_play_id"] == (
        "weka:fffc8b0f1578cbcf:play:002001296e8a8c38ad9d7cc436d691afc602"
    )
    # Hybrid-state settings the replay cannot represent yet stay visible instead of being dropped.
    assert {"mamba_ssm_dtype", "mem_fraction_static"} <= set(cache.not_modeled(real))
    # The KV precision is the dtype the worker allocated (``auto`` resolved to bfloat16 here), not a dropped setting.
    assert engine["kvcache_quant_mode"] == "bfloat16" and "kv_cache_dtype" not in cache.not_modeled(real)


def fake_replay(tmp_path, monkeypatch, *, outcome="completed", status="completed", returncode=0, extra=None):
    """Replace the isolated predict process with one that writes the files the real one writes.

    Its request IDs are the replay's native format, written out literally, not derived from the silicon rows.
    """
    native_ids = {
        "weka:1111111111111111:request:outer:4": (1004, 20),
        "weka:1111111111111111:request:outer:5:inner:2": (1005, 20),
        "weka:3333333333333333:request:outer:6": (1006, 20),
    }

    def run(command, **kwargs):
        directory = Path(command[-1])
        if outcome is not None:
            (directory / "outcome.json").write_text(json.dumps({"outcome": outcome, "reason": None, **(extra or {})}))
        if outcome == "completed":
            rows = [
                {
                    "request_id": request_id,
                    "phase": "profile",
                    "terminal_status": "completed",
                    "arrival_time_ms": 2000.0,
                    "terminal_time_ms": 4000.0,
                    "input_length": lengths[0],
                    "output_length": lengths[1],
                    "ttft_ms": 120.0,
                    "itl_ms": 8.0,
                }
                for request_id, lengths in native_ids.items()
            ]
            (directory / "native.json").write_text(
                json.dumps({"telemetry": {"completion_status": status, "requests": rows}})
            )
        return type("Completed", (), {"returncode": returncode})()

    monkeypatch.setattr(cache.subprocess, "run", run)


def test_run_point_replays_scores_and_writes_a_result(tmp_path, monkeypatch):
    root = fetched(tmp_path / "fetched")
    fake_replay(tmp_path, monkeypatch)
    result = cache.run_point(root, "900001", tmp_path / "out", database_version="0.5.23", timeout=5)
    assert result["schema"] == cache.RESULT_SCHEMA and result["outcome"] == "completed"
    assert result["pins"]["corpus"]["revision"] == CORPUS_REVISION and result["measured_runtime"] == "0.5.23"
    assert result["coverage"]["measured"] == 5 and result["coverage"]["matched"] == 3
    assert result["request_metrics"]["ttft_ms"]["n"] == 3
    assert (
        result["per_request_errors"]["ttft_ms"]["n"] == 3 and result["per_request_errors"]["tpot_ms"]["se"] is not None
    )
    assert result["not_modeled"] == {"mamba_ssm_dtype": "float32"}
    assert result["pins"]["cache"] == {
        "repository": cache.CACHE_REPO,
        "revision": REVISION,
        "manifest_sha256": hashlib.sha256(
            (root / cache.BASE / cache.MODEL_DIR / "manifest.json").read_bytes()
        ).hexdigest(),
    }
    stored = json.loads((tmp_path / "out" / "result.json").read_text())
    assert stored["benchmark_id"] == "900001" and stored["pairs"]
    written = json.loads((tmp_path / "out" / "input-config.json").read_text())
    assert written["engine"]["nextn"] == 3


def test_run_point_reports_warmup_metrics_beside_the_official_ones(tmp_path, monkeypatch):
    # The fixture issues all three scored requests together, so W1 would drop more than the two lanes allow (V1) and
    # is unavailable; the official metrics are unaffected.
    root = fetched(tmp_path / "fetched")
    fake_replay(tmp_path, monkeypatch)
    together = cache.run_point(root, "900001", tmp_path / "together", database_version="0.5.23", timeout=5)
    assert together["warmup_metrics"] is None and together["request_metrics"]["ttft_ms"]["n"] == 3
    # Two requests issued before the first first token (100 ms after the first issue), one after.
    rows = timeline()
    rows[2]["start"] = 2_050_000_000
    rows[3]["start"] = 5_000_000_000
    spaced = fetched(tmp_path / "spaced", requests=rows)
    result = cache.run_point(spaced, "900001", tmp_path / "out", database_version="0.5.23", timeout=5)
    warmup = result["warmup_metrics"]
    assert warmup["rule"] == "W1" and warmup["requests"] == [1, 2] and warmup["excluded_matched"] == 2
    assert warmup["window_s"] == pytest.approx(0.1)
    assert warmup["ttft_ms"]["n"] == 1 and result["request_metrics"]["ttft_ms"]["n"] == 3


def test_run_point_records_the_serving_host_cpu_and_the_host_cost_the_prediction_used(tmp_path, monkeypatch):
    root = fetched(tmp_path / "fetched")
    used = {"serving_host_cpu": "Neoverse-V2", "from_lookup": ["tokenization"], "tokenization": {"workers": 6}}
    fake_replay(tmp_path, monkeypatch, extra={"host_cost": used})
    result = cache.run_point(
        root, "900001", tmp_path / "out", database_version="0.5.23", timeout=5, serving_host_cpu=" Neoverse-V2 "
    )
    assert result["serving_host_cpu"] == "Neoverse-V2" and result["host_cost"] == used
    written = json.loads((tmp_path / "out" / "input-config.json").read_text())
    assert written["serving_host_cpu"] == "Neoverse-V2"
    fake_replay(tmp_path, monkeypatch)
    plain = cache.run_point(root, "900001", tmp_path / "plain", database_version="0.5.23", timeout=5)
    assert plain["serving_host_cpu"] is None and plain["host_cost"] is None


@pytest.mark.parametrize(
    "outcome,status,returncode,reason",
    [
        ("failed", "completed", 0, None),
        ("unsupported", "completed", 0, None),
        (None, "completed", 1, "replay_process_failed"),
        ("completed", "completed", 1, "replay_process_failed"),
        ("completed", "server_unsettled", 0, "replay_incomplete"),
    ],
)
def test_run_point_reports_unavailable_predictions_instead_of_scoring_them(
    tmp_path, monkeypatch, outcome, status, returncode, reason
):
    root = fetched(tmp_path / "fetched")
    fake_replay(tmp_path, monkeypatch, outcome=outcome, status=status, returncode=returncode)
    result = cache.run_point(root, "900001", tmp_path / "out", database_version="0.5.23", timeout=5)
    assert (
        result["outcome"] != "completed"
        and result["request_metrics"] is None
        and result["warmup_metrics"] is None
        and result["per_request_errors"] is None
    )
    assert result["coverage"]["matched"] == 0 and result["coverage"]["missing_prediction"] == 3
    if reason:
        assert result["reason"] == reason


def test_run_point_reports_a_replay_timeout(tmp_path, monkeypatch):
    import subprocess

    root = fetched(tmp_path / "fetched")

    def run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(cache.subprocess, "run", run)
    result = cache.run_point(root, "900001", tmp_path / "out", database_version="0.5.23", timeout=1)
    assert (result["outcome"], result["reason"]) == ("failed", "replay_timeout")


def test_observed_output_changes_cover_the_completed_requests(tmp_path):
    point = loaded(tmp_path)
    # The cancelled and the failed request keep the recorded length.
    assert cache.observed_output_changes(point) == [
        {"play": "trace-a", "outer": 3, "inner": None, "output": 1},
        {"play": "trace-a", "outer": 4, "inner": None, "output": 20},
        {"play": "trace-a", "outer": 5, "inner": 2, "output": 20},
        {"play": "trace-c", "outer": 6, "inner": None, "output": 20},
    ]


def test_a_request_observed_twice_with_different_lengths_keeps_the_recorded_length(tmp_path):
    rows = timeline()
    rows.append({**rows[1], "osl": 21})
    changes = cache.observed_output_changes(loaded(tmp_path, requests=rows))
    assert {(c["play"], c["outer"], c["inner"]) for c in changes} == {
        ("trace-a", 3, None),
        ("trace-a", 5, 2),
        ("trace-c", 6, None),
    }
    # The same length twice is not a conflict.
    rows = timeline()
    rows.append(dict(rows[1]))
    assert ("trace-a", 4, None) in {
        (c["play"], c["outer"], c["inner"])
        for c in cache.observed_output_changes(loaded(tmp_path / "again", requests=rows))
    }


def capture_replay_corpus(monkeypatch):
    """Replace the replay process with one that records the corpus the configuration names."""
    seen = {}

    def run(command, **kwargs):
        directory = Path(command[-1])
        path = Path(json.loads((directory / "input-config.json").read_text())["traffic"]["source"]["paths"][0])
        seen["path"] = path
        if path.exists():
            plays = {json.loads(line)["id"]: json.loads(line) for line in path.read_text().splitlines()}
            seen["outputs"] = (
                plays["trace-a"]["requests"][3]["out"],
                plays["trace-a"]["requests"][5]["requests"][2]["out"],
                plays["trace-c"]["requests"][6]["out"],
                plays["trace-a"]["requests"][0]["out"],
            )
        return type("Completed", (), {"returncode": 1})()

    monkeypatch.setattr(cache.subprocess, "run", run)
    return seen


def test_run_point_replays_the_observed_output_lengths_and_removes_the_corpus_copy(tmp_path, monkeypatch):
    root = fetched(tmp_path / "fetched")
    seen = capture_replay_corpus(monkeypatch)
    out = tmp_path / "out"
    cache.run_point(root, "900001", out, database_version="0.5.23", timeout=5)
    assert seen["path"] == (out / "traces.jsonl").resolve()
    # Observed lengths replace the recorded 10; a request the silicon never completed keeps its recorded length.
    assert seen["outputs"] == (1, 20, 20, 10)
    assert not seen["path"].exists()
    assert json.loads((out / "overrides.json").read_text())[0] == {
        "play": "trace-a",
        "outer": 3,
        "inner": None,
        "output": 1,
    }
    replay_corpus = json.loads((out / "result.json").read_text())["replay_corpus"]
    assert replay_corpus["observed_outputs"] is True and replay_corpus["overrides"] == 4
    assert replay_corpus["overrides_sha256"] == hashlib.sha256((out / "overrides.json").read_bytes()).hexdigest()
    # The copy differs from the recorded corpus, and both digests are recorded.
    assert replay_corpus["recorded_corpus_sha256"] == hashlib.sha256(corpus_bytes()).hexdigest()
    assert replay_corpus["corpus_sha256"] != replay_corpus["recorded_corpus_sha256"]


def test_run_point_can_replay_the_recorded_trace_lengths(tmp_path, monkeypatch):
    root = fetched(tmp_path / "fetched")
    seen = capture_replay_corpus(monkeypatch)
    out = tmp_path / "out"
    result = cache.run_point(root, "900001", out, database_version="0.5.23", timeout=5, observed_outputs=False)
    assert seen["path"] == (root / cache.CORPUS_FILE).resolve() and seen["outputs"] == (10, 10, 10, 10)
    assert not (out / "overrides.json").exists()
    assert result["replay_corpus"] == {
        "observed_outputs": False,
        "corpus_sha256": hashlib.sha256(corpus_bytes()).hexdigest(),
    }


def test_a_substitution_that_cannot_apply_leaves_no_run_directory_so_the_run_can_be_repeated(tmp_path, monkeypatch):
    rows = timeline()
    rows.append({**rows[1], "srcOuter": 99})
    root = fetched(tmp_path / "fetched", requests=rows)
    monkeypatch.setattr(cache.subprocess, "run", lambda *a, **k: pytest.fail("replay must not start"))
    with pytest.raises(ValueError, match="missing from the replay corpus"):
        cache.run_point(root, "900001", tmp_path / "out", database_version="0.5.23", timeout=5)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "outer,inner", [(-1, None), (0, -1), (None, None), ("0", None), (False, None), (0, "0"), (0, False)]
)
def test_output_substitution_rejects_invalid_indices_before_writing(tmp_path, outer, inner):
    from scripts.e2e_accuracy.run_agentx_accuracy import apply_output_overrides

    source = tmp_path / "source.jsonl"
    target = tmp_path / "target.jsonl"
    source.write_text(json.dumps({"id": "play", "requests": [{"out": 2, "requests": [{"out": 3}]}]}) + "\n")
    with pytest.raises(ValueError, match="nonnegative integers"):
        apply_output_overrides(source, target, [{"play": "play", "outer": outer, "inner": inner, "output": 9}])
    assert not target.exists()


def test_output_substitution_accepts_zero_indices_and_null_inner(tmp_path):
    from scripts.e2e_accuracy.run_agentx_accuracy import apply_output_overrides

    source = tmp_path / "source.jsonl"
    target = tmp_path / "target.jsonl"
    source.write_text(json.dumps({"id": "play", "requests": [{"out": 2, "requests": [{"out": 3}]}]}) + "\n")
    apply_output_overrides(
        source,
        target,
        [
            {"play": "play", "outer": 0, "inner": None, "output": 8},
            {"play": "play", "outer": 0, "inner": 0, "output": 9},
        ],
    )
    assert json.loads(target.read_text())["requests"] == [{"out": 8, "requests": [{"out": 9}]}]
    assert json.loads(source.read_text())["requests"] == [{"out": 2, "requests": [{"out": 3}]}]


@pytest.mark.parametrize("failure", [OSError("disk"), KeyboardInterrupt()])
def test_the_corpus_copy_is_removed_when_the_replay_process_fails_unexpectedly(tmp_path, monkeypatch, failure):
    root = fetched(tmp_path / "fetched")
    seen = {}

    def run(command, **kwargs):
        directory = Path(command[-1])
        seen["copy"] = directory / "traces.jsonl"
        assert seen["copy"].exists()
        raise failure

    monkeypatch.setattr(cache.subprocess, "run", run)
    with pytest.raises(type(failure)):
        cache.run_point(root, "900001", tmp_path / "out", database_version="0.5.23", timeout=5)
    assert not seen["copy"].exists()


def test_the_corpus_copy_can_be_kept(tmp_path, monkeypatch):
    root = fetched(tmp_path / "fetched")
    capture_replay_corpus(monkeypatch)
    cache.run_point(root, "900001", tmp_path / "out", database_version="0.5.23", timeout=5, keep_corpus=True)
    assert (tmp_path / "out" / "traces.jsonl").is_file()


def test_engine_overrides_add_fields_but_cannot_replace_a_mapped_one(tmp_path):
    point = loaded(tmp_path)
    engine = config(point, engine_overrides={"linear_attention_prefill_backend": "flashinfer"})["engine"]
    assert engine["linear_attention_prefill_backend"] == "flashinfer" and engine["nextn"] == 3
    for name in ("nextn", "workers", "kvcache_quant_mode"):
        with pytest.raises(ValueError, match="would replace"):
            config(point, engine_overrides={name: 1})


def test_a_serving_host_cpu_becomes_the_top_level_key_the_prediction_process_looks_host_costs_up_with(tmp_path):
    point = loaded(tmp_path)
    assert "serving_host_cpu" not in config(point)
    assert config(point, serving_host_cpu="Neoverse-V2")["serving_host_cpu"] == "Neoverse-V2"
    for bad in ("", "  ", 7):
        with pytest.raises(ValueError, match="non-empty CPU model"):
            config(point, serving_host_cpu=bad)
    root = fetched(tmp_path / "again")
    output = tmp_path / "config.json"
    cache.main(
        [
            "config",
            "--root",
            str(root),
            "--point",
            "900001",
            "--database-version",
            "0.5.23",
            "--serving-host-cpu",
            "X",
            "--output",
            str(output),
        ]
    )
    assert json.loads(output.read_text())["serving_host_cpu"] == "X"


def test_cli_passes_engine_set_values_as_json_and_rejects_others(tmp_path):
    root = fetched(tmp_path / "fetched")
    output = tmp_path / "config.json"
    base = ["config", "--root", str(root), "--point", "900001", "--database-version", "0.5.23", "--output", str(output)]
    cache.main([*base, "--engine-set", 'extra_cpu_overhead={"base_ms": 12.5}'])
    assert json.loads(output.read_text())["engine"]["extra_cpu_overhead"] == {"base_ms": 12.5}
    for bad in ("nopair", "x=notjson", "=1"):
        with pytest.raises(SystemExit):
            cache.main([*base, "--engine-set", bad])


def test_run_point_refuses_a_config_it_cannot_build_before_starting_any_process(tmp_path, monkeypatch):
    root = fetched(tmp_path / "fetched", **{"server.effective.server_args.dp_size": 2})
    monkeypatch.setattr(cache.subprocess, "run", lambda *a, **k: pytest.fail("replay must not start"))
    with pytest.raises(ValueError, match="parallelism"):
        cache.run_point(root, "900001", tmp_path / "out", database_version="0.5.23", timeout=5)
    assert not (tmp_path / "out").exists()


def test_cli_writes_a_canonical_config(tmp_path):
    root = fetched(tmp_path / "fetched")
    output = tmp_path / "config.json"
    cache.main(
        ["config", "--root", str(root), "--point", "900001", "--database-version", "0.5.23", "--output", str(output)]
    )
    value = json.loads(output.read_text())
    assert value["engine"]["workers"]["aggregated"]["scheduler"]["max_sequences"] == 16
    assert value["traffic"]["source"]["paths"] == [str((root / cache.CORPUS_FILE).resolve())]
    assert output.read_bytes() == (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def test_config_does_not_mutate_the_loaded_manifest(tmp_path):
    point = loaded(tmp_path)
    before = copy.deepcopy(point)
    config(point)["engine"]["workers"]["aggregated"]["scheduler"]["max_sequences"] = 1
    assert point == before


def test_per_request_errors_are_unsigned_with_a_standard_error_and_exclude_burst_tpot():
    def pair(silicon, predicted, tpot=(10.0, 10.0), status="matched"):
        return {
            "status": status,
            "silicon_ttft_ms": silicon,
            "predicted_ttft_ms": predicted,
            "ttft_ms_ape": abs(predicted / silicon - 1) * 100,
            "silicon_tpot_ms": tpot[0],
            "predicted_tpot_ms": tpot[1],
            "tpot_ms_ape": abs(tpot[1] / tpot[0] - 1) * 100,
        }

    pairs = [
        pair(100.0, 110.0, tpot=(10.0, 12.0)),
        pair(100.0, 80.0, tpot=(10.0, 5.0)),
        pair(200.0, 220.0, tpot=(0.5, 9.0)),
        pair(50.0, 1.0, status="missing_prediction"),
    ]
    errors = cache.per_request_errors(pairs)
    ttft = errors["ttft_ms"]
    assert (ttft["n"], ttft["excluded"]) == (3, 0)
    assert ttft["mean_ape"] == pytest.approx(40 / 3) and ttft["median_ape"] == pytest.approx(10.0)
    assert ttft["se"] == pytest.approx(
        (((10 - 40 / 3) ** 2 + (20 - 40 / 3) ** 2 + (10 - 40 / 3) ** 2) / 2) ** 0.5 / 3**0.5
    )
    tpot = errors["tpot_ms"]
    assert (tpot["n"], tpot["excluded"]) == (2, 1)
    assert tpot["mean_ape"] == pytest.approx(35.0) and tpot["median_ape"] == pytest.approx(35.0)


def test_per_request_errors_without_enough_requests_have_no_standard_error():
    errors = cache.per_request_errors([])
    assert errors["ttft_ms"] == {
        "n": 0,
        "excluded": 0,
        "mean_ape": None,
        "se": None,
        "bootstrap_se": None,
        "median_ape": None,
    }


def test_the_bootstrap_standard_error_is_deterministic_and_matches_the_analytic_one_for_many_requests():
    pairs = [
        {
            "status": "matched",
            "silicon_ttft_ms": 100.0,
            "predicted_ttft_ms": 100.0 + (index % 17),
            "ttft_ms_ape": float(index % 17),
            "silicon_tpot_ms": 10.0,
            "predicted_tpot_ms": 10.0 + (index % 5) / 10,
            "tpot_ms_ape": (index % 5) * 1.0,
        }
        for index in range(400)
    ]
    first, second = cache.per_request_errors(pairs), cache.per_request_errors(pairs)
    assert first == second
    for metric in ("ttft_ms", "tpot_ms"):
        assert first[metric]["bootstrap_se"] == pytest.approx(first[metric]["se"], rel=0.15)
    one = cache.per_request_errors(pairs[:1])
    assert one["ttft_ms"]["bootstrap_se"] is None and one["ttft_ms"]["se"] is None


def test_a_corpus_fetched_by_hand_or_edited_later_is_rejected_before_any_run(tmp_path, monkeypatch):
    download, _, _ = build_remote(tmp_path)
    root = tmp_path / "root"
    cache.fetch(REVISION, root, ["900001"], download=download, corpus=False)
    monkeypatch.setattr(cache.subprocess, "run", lambda *a, **k: pytest.fail("replay must not start"))
    with pytest.raises(ValueError, match="corpus is missing"):
        cache.run_point(root, "900001", tmp_path / "out0", database_version="0.5.23", timeout=5)
    (root / "corpus").mkdir()
    (root / cache.CORPUS_FILE).write_bytes(corpus_bytes() + b"\n")
    with pytest.raises(ValueError, match="corpus checksum"):
        cache.run_point(root, "900001", tmp_path / "out1", database_version="0.5.23", timeout=5)
    argv = ["config", "--root", str(root), "--point", "900001", "--database-version", "0.5.23"]
    with pytest.raises(ValueError, match="corpus checksum"):
        cache.main([*argv, "--output", str(tmp_path / "config.json")])
    assert not (tmp_path / "out1").exists() and not (tmp_path / "config.json").exists()


def test_a_loaded_point_is_tied_to_the_fetch_record(tmp_path):
    root = fetched(tmp_path)
    point = cache.load_point(root, "900001")
    assert point["pins"]["cache"]["revision"] == REVISION
    record = root / cache.BASE / cache.MODEL_DIR / cache.FETCH_RECORD
    saved = record.read_bytes()
    record.unlink()
    with pytest.raises(ValueError, match="fetch record"):
        cache.load_point(root, "900001")
    for change in ({"revision": "main"}, {"manifest_sha256": "0" * 64}, {"repository": "other/repo"}, {"schema": "x"}):
        record.write_bytes(json.dumps({**json.loads(saved), **change}).encode())
        with pytest.raises(ValueError, match="fetch record"):
            cache.load_point(root, "900001")
    record.write_bytes(saved)
    manifest = root / cache.BASE / cache.MODEL_DIR / "manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b" ")
    with pytest.raises(ValueError, match="fetch record"):
        cache.load_point(root, "900001")


def test_replay_config_carries_the_operation_data_probe(tmp_path):
    point = loaded(tmp_path)
    assert config(point)["op_data_probe"] is None
    probe = "{hardware}/gemm/sglang/{version}/gemm_perf.parquet"
    assert config(point, op_data_probe=probe)["op_data_probe"] == probe


def test_manifest_namespaces_follow_the_replay_hash_of_file_name_and_line():
    real = json.loads(FIXTURE.read_text())
    for play in real["plays"].values():
        expected = "weka:" + blake3.blake3(f"traces.jsonl#{play['corpus_index']:06}".encode()).hexdigest()[:16]
        assert play["namespace"] == expected


@pytest.mark.parametrize(
    "recorded,length,accepted",
    [("2.320", 2.32, 1.32), (2.32, 2.32, 1.32), ("2", 2, 1.0), ("3.0", 3, 2.0)],
)
def test_the_pinned_acceptance_matches_however_the_environment_value_is_written(tmp_path, recorded, length, accepted):
    point = loaded(tmp_path)
    server = point["workload"]["server"]
    server["env_sglang"]["SGLANG_SIMULATE_ACC_LEN"] = recorded
    server["simulated_acceptance_length"] = length
    assert config(point)["engine"]["nextn_accepted"] == pytest.approx(accepted)


CAVEAT = {
    "reference_runtime": "0.5.23",
    "measured_runtime": "0.0.0.dev1+g797af7170",
    "kind": "nightly-fast-paths",
    "reasons": ["GDN prefill CUDA graph absent in v0.5.23"],
    "source": "AISIM-2533 write-up",
}
ACCEPTANCE = {"pinned_length": 2.32, "method": "match-expected", "mechanism": "SGLang simulated acceptance"}


def test_the_runtime_caveat_and_acceptance_provenance_reach_the_result(tmp_path, monkeypatch):
    root = fetched(tmp_path / "fetched", **{"runtime_caveat": CAVEAT, "acceptance": ACCEPTANCE})
    fake_replay(tmp_path, monkeypatch)
    result = cache.run_point(root, "900001", tmp_path / "out", database_version="0.5.23", timeout=5)
    assert result["runtime_caveat"] == CAVEAT and result["acceptance"] == ACCEPTANCE


def test_points_without_a_caveat_report_none(tmp_path, monkeypatch):
    root = fetched(tmp_path / "fetched")
    fake_replay(tmp_path, monkeypatch)
    result = cache.run_point(root, "900001", tmp_path / "out", database_version="0.5.23", timeout=5)
    assert result["runtime_caveat"] is None and result["acceptance"] is None


@pytest.mark.parametrize(
    "path,value",
    [
        ("runtime_caveat", "nightly"),
        ("runtime_caveat", {**CAVEAT, "reasons": []}),
        ("runtime_caveat", {**CAVEAT, "reasons": [""]}),
        ("runtime_caveat", {**CAVEAT, "source": ""}),
        ("runtime_caveat", {k: v for k, v in CAVEAT.items() if k != "measured_runtime"}),
        ("acceptance", "simulated"),
        ("acceptance", {**ACCEPTANCE, "pinned_length": 2.06}),
        ("acceptance", {**ACCEPTANCE, "method": "multinomial"}),
        ("acceptance", {"method": "match-expected"}),
        ("acceptance", {**ACCEPTANCE, "pinned_length": None}),
        ("acceptance", {**ACCEPTANCE, "logged": {"mean_accept_len": 1.0}}),
        ("acceptance", {**ACCEPTANCE, "logged": {"mean_accept_len": 2.4}}),
        ("acceptance", {**ACCEPTANCE, "logged": {"mean_accept_len": None}}),
        ("acceptance", {**ACCEPTANCE, "logged": "2.32"}),
    ],
)
def test_malformed_or_disagreeing_provenance_blocks_are_rejected(tmp_path, path, value):
    root = tmp_path / "root"
    download, _, _ = build_remote(tmp_path, **{path: value})
    cache.fetch(REVISION, root, ["900001"], download=download)
    with pytest.raises(ValueError, match="caveat|provenance"):
        cache.load_point(root, "900001")


def test_a_real_nightly_point_carries_its_caveat_and_acceptance_provenance():
    """Point 447135 (B300 FP4, TP1 c1) as published at cache commit 23701438e2d208cc1c0de2173e00116bb6a38b91.

    Host names, addresses, scratch paths and an internal comment id are redacted in both fixtures; nothing the loader
    reads differs from the published manifests.
    """
    real = json.loads((FIXTURE.parent / "workload-manifest-447135.json").read_text())
    cache.validate_workload(real, {"pins": {"corpus": real["corpus"]}}, "447135")
    caveat = real["runtime_caveat"]
    assert caveat["reference_runtime"] == "0.5.23" and caveat["measured_runtime"].startswith("0.0.0.dev1+g586355a8")
    assert caveat["evidence_env"]["SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH"] == "1"
    acceptance = real["acceptance"]
    assert acceptance["pinned_length"] == 2.32 and acceptance["method"] == "match-expected"
    assert acceptance["golden_curve"]["values"]["3"] == 2.32
    assert abs(acceptance["logged"]["mean_accept_len"] - 2.32) < 0.01
    engine = cache.replay_config({"workload": real}, corpus_path="traces.jsonl", database_version="0.5.23")["engine"]
    assert engine["model"] == "nvidia/Qwen3.8-Flash-Next-NVFP4" and engine["hardware"] == "b300_sxm"
    assert engine["nextn"] == 3 and engine["nextn_accepted"] == pytest.approx(1.32)


def test_a_logged_accept_length_within_tolerance_is_accepted(tmp_path):
    point = {**ACCEPTANCE, "logged": {"mean_accept_len": 2.321, "intervals": 100}}
    assert loaded(tmp_path, acceptance=point)["workload"]["acceptance"] == point
