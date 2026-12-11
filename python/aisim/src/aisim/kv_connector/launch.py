# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Start and stop the connector workers of one prediction (``engine.kv_connector.launch``)."""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import psutil

from ..compiler import _kv_geometry_controls
from ..config.engine import fpm_profile_deployment, resolve_block_size
from ..supervision import terminate_processes

# How long a worker may take to leave after a finished run and after a failed one.
_CLOSE_SECONDS = 30.0
_LEAVE_SECONDS = 1.0
# The torch dtype with the element size of each KV quantization; vLLM stores an fp8 cache as bytes.
_KV_DTYPES = {"bfloat16": "bfloat16", "fp8": "uint8", "int8": "int8"}


class Workers:
    """One worker for each replica and attention-DP rank; nothing without ``launch``."""

    def __init__(self, config):
        connector = config.engine.kv_connector
        self._launch = connector.launch if connector is not None else None
        self.config = config
        self._processes: list[subprocess.Popen] = []
        self.finished = False  # set once the run has returned
        if self._launch is None:
            return
        engine = config.engine
        worker = engine.workers.aggregated
        quantization = _kv_geometry_controls(engine, worker)["kvcache_quant_mode"]
        if quantization is None and engine.fpm_profile is not None:
            quantization = fpm_profile_deployment(engine, worker, "aggregated").kv_cache_dtype
        # Without an override or profile, the worker takes the checkpoint dtype, as the engine does.
        if quantization is not None and quantization not in _KV_DTYPES:
            raise ValueError(f"engine.kv_connector.launch does not support kvcache_quant_mode={quantization}")
        self._kv_dtype = _KV_DTYPES.get(quantization)
        # Not under the output directory: a Unix socket path holds about 100 bytes.
        self._sockets = Path(tempfile.gettempdir(), f"aisim-kvs-{uuid.uuid4().hex[:8]}")
        endpoint = str(self._sockets / "{worker}-{dp_rank}.sock")
        connector = connector.model_copy(update={"endpoint": endpoint, "launch": None})
        self.config = config.model_copy(update={"engine": config.engine.model_copy(update={"kv_connector": connector})})

    def start(self) -> None:
        launch = self._launch
        if launch is None:
            return
        from .server import clear_reports

        engine = self.config.engine
        worker = engine.workers.aggregated
        parallel = worker.parallelism
        self._sockets.mkdir(mode=0o700)
        env = dict(os.environ)
        if launch.hash_seed is not None:
            env["PYTHONHASHSEED"] = str(launch.hash_seed)
        waiting = []
        for name in (f"{w}-{d}" for w in range(parallel.replicas) for d in range(parallel.attention_data)):
            out_dir = Path(launch.out_dir, name)
            out_dir.mkdir(parents=True, exist_ok=True)
            clear_reports(out_dir)
            socket = self._sockets / f"{name}.sock"
            # The launch arguments come last, so they override the values taken from the engine.
            command = [launch.python or sys.executable, "-m", "aisim.kv_connector"]
            command += ["--socket", str(socket), "--out-dir", str(out_dir)]
            command += ["--block-size", str(resolve_block_size(engine.backend, worker.kv_cache.block_size))]
            command += ["--model", engine.model, "--tp", str(parallel.tensor), "--engine", launch.engine]
            if launch.lmcache_config is not None:
                command += ["--lmcache-config", launch.lmcache_config]
            if self._kv_dtype is not None:
                command += ["--kv-dtype", self._kv_dtype]
            command += launch.args
            with open(out_dir / "worker.log", "wb") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            self._processes.append(process)
            waiting.append((process, socket, out_dir / "worker.log"))
        deadline = time.monotonic() + launch.startup_timeout_s
        for process, socket, log in waiting:
            # The worker creates the socket file once a connect can succeed.
            while not socket.exists():
                if process.poll() is not None:
                    problem = f"exited with status {process.returncode}"
                elif time.monotonic() > deadline:
                    problem = f"was not ready after {launch.startup_timeout_s:g} s"
                else:
                    time.sleep(0.05)
                    continue
                tail = "\n".join(log.read_text(errors="replace").splitlines()[-20:])
                raise RuntimeError(f"KV connector worker {socket.stem} {problem}; see {log}\n{tail}")

    def stop(self) -> None:
        if self._launch is None:
            return
        roots, children = [], []
        for process in self._processes:
            with contextlib.suppress(psutil.Error):
                root = psutil.Process(process.pid)
                roots.append(root)
                children += root.children(recursive=True)
        try:
            # A worker that the engine closed or left writes its results and exits by itself.
            psutil.wait_procs(roots, timeout=_CLOSE_SECONDS if self.finished else _LEAVE_SECONDS)
            terminate_processes(roots)  # a worker told to stop still writes its statistics
            terminate_processes(children)
        finally:
            for process in self._processes:
                if process.poll() is None:
                    process.kill()
                process.wait()
            shutil.rmtree(self._sockets, ignore_errors=True)
