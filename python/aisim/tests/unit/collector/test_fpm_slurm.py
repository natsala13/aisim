# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import sysconfig
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from collector.fpm_forward.slurm import SlurmCellRunner

pytestmark = pytest.mark.unit


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "1234")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "test-node")
    monkeypatch.setenv("SLURM_JOB_CPUS_PER_NODE", "16")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        json.dumps(
            {
                "kind": "LeaderWorkerSet",
                "metadata": {"name": "cell"},
                "spec": {"replicas": 1, "leaderWorkerTemplate": {"size": 1}},
            }
        )
    )
    return SlurmCellRunner(
        manifest,
        tmp_path,
        image="image@sha256:abc",
        mounts=("/cache:/cache",),
        total_gpus=4,
        cpus_per_task=16,
        cpu_bind="cores",
        attention_tp=1,
    )


def test_slurm_requires_scheduler_allocation(runner, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID")
    with pytest.raises(ValueError, match="existing sbatch/salloc"):
        SlurmCellRunner(runner.cell_dir / "manifest.yaml", runner.cell_dir, image=runner.image, mounts=(), total_gpus=4)


def test_slurm_stage_and_argv_keep_shared_result_unit_identity(runner, monkeypatch):
    commands = []

    def command(args, **kwargs):
        commands.append(args)
        return SimpleNamespace(
            stdout="JobId=1234 JobState=RUNNING NodeList=test-node" if "job" in args else "test-node\n", stderr=""
        )

    monkeypatch.setattr(runner, "_command", command)
    units = runner.wait_ready(1)
    source = runner.cell_dir / "fpm_exec.sh"
    source.write_text("exit 0\n")
    startup = runner.cell_dir / "collector-runtime-env.sh"
    startup.write_text("export FPM_READINESS_TIMEOUT_SECONDS=600\n")
    runner.stage(units, [source, startup])
    assert (runner.cell_dir / "slurm-runtime" / startup.name).read_bytes() == startup.read_bytes()
    runner._exec(units[0], ["bash", "/tmp/fpm-bench/fpm_exec.sh"], timeout=10)
    assert units == ["node0000"]
    assert (runner.cell_dir / "slurm-runtime" / source.name).read_text() == source.read_text()
    argv = commands[-1]
    assert "--jobid=1234" in argv and "--gpus-per-node=4" in argv
    assert "--cpus-per-task=16" in argv and "--cpu-bind=cores" in argv
    assert "FPM_NODE_RANK=0" in argv and "FPM_MASTER_ADDR=test-node" in argv
    assert f"{runner.cell_dir}/raw/node0000:/results" in next(a for a in argv if a.startswith("--container-mounts="))


@pytest.mark.parametrize("environment", [{}, {"DECLARED_SETTING": "synthetic-value"}])
def test_slurm_worker_stdin_precedes_inherited_input_policy(runner, monkeypatch, environment):
    monkeypatch.setenv("SRUN_INPUT", "none")
    runner.hosts = ["test-node"]
    runner._worker_environment = environment
    calls = []
    monkeypatch.setattr(runner, "_command", lambda argv, **kw: calls.append((argv, kw)))
    runner._exec("node0000", ["true"], timeout=5)
    ((argv, options),) = calls
    assert [arg for arg in argv if arg.startswith("--input=")] == (["--input=all"] if environment else [])
    if environment:
        assert json.loads(options["stdin_text"]) == environment
    else:
        assert "stdin_text" not in options


def test_private_output_keeps_slurm_ownership_bound_to_the_retained_cell(runner, tmp_path, monkeypatch):
    ownership = (runner.step_name, runner.owner_path)
    runner.output_dir = tmp_path / "private-diagnostics"
    runner.output_dir.mkdir()
    runner.runtime_dir = tmp_path / "private-runtime"
    runner.hosts = ["test-node"]
    script = tmp_path / "run.sh"
    script.write_text("exit 0\n")
    runner.stage(["node0000"], [script])
    commands = []
    monkeypatch.setattr(runner, "_command", lambda args, **kwargs: commands.append(args))
    runner._exec("node0000", ["true"], timeout=10)
    mounts = next(arg for arg in commands[0] if arg.startswith("--container-mounts="))
    assert f"{runner.output_dir}/raw/node0000:/results" in mounts
    assert f"{runner.cell_dir}/raw/node0000:/results" not in mounts
    diagnostic = runner.output_dir / "raw/node0000/resolved-config.json"
    diagnostic.write_text('{"synthetic": true}')
    assert set(runner._remote_result_manifest("node0000")) == {diagnostic.name}
    assert (runner.step_name, runner.owner_path) == ownership


@pytest.mark.parametrize("allocation", ["1", "8", "16(x0)", "sixteen", "16,16"])
def test_slurm_rejects_small_or_malformed_allocated_cpu_pool(runner, monkeypatch, allocation):
    monkeypatch.setenv("SLURM_JOB_CPUS_PER_NODE", allocation)
    monkeypatch.setattr(
        runner,
        "_command",
        lambda args, **kwargs: SimpleNamespace(
            stdout="JobId=1234 JobState=RUNNING NodeList=test-node" if "job" in args else "test-node"
        ),
    )
    with pytest.raises(ValueError, match="CPU"):
        runner.wait_ready(1)
    assert runner.hosts == []


def test_slurm_two_node_cpu_allocation_preserves_host_specific_pool(runner, monkeypatch):
    runner.node_count = 2
    monkeypatch.setenv("SLURM_JOB_CPUS_PER_NODE", "32,16")
    monkeypatch.setattr(
        runner,
        "_command",
        lambda args, **kwargs: SimpleNamespace(
            stdout="JobId=1234 JobState=RUNNING NodeList=node-a,node-b" if "job" in args else "node-a node-b"
        ),
    )
    assert runner.wait_ready(2) == ["node0000", "node0001"]
    report = json.loads((runner.cell_dir / "slurm-cpu-allocation.json").read_text())
    assert report["allocated_cpus_per_node"] == {"node-a": 32, "node-b": 16}


def test_slurm_reads_allocated_cpu_ids_when_job_env_is_absent(runner, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_CPUS_PER_NODE")

    def command(args, **kwargs):
        if "--details" in args:
            return SimpleNamespace(stdout="JobId=1234\n Nodes=test-node CPU_IDs=32-39,64-71 Mem=0")
        return SimpleNamespace(
            stdout="JobId=1234 JobState=RUNNING NodeList=test-node" if "job" in args else "test-node"
        )

    monkeypatch.setattr(runner, "_command", command)
    assert runner.wait_ready(1) == ["node0000"]
    report = json.loads((runner.cell_dir / "slurm-cpu-allocation.json").read_text())
    assert report["allocated_cpus_per_node"] == {"test-node": 16}
    assert "CPU_IDs" in report["source"]


def test_slurm_expands_grouped_cpu_allocation_by_host(runner, monkeypatch):
    runner.node_count = 3
    monkeypatch.delenv("SLURM_JOB_CPUS_PER_NODE")

    def command(args, **kwargs):
        if "--details" in args:
            return SimpleNamespace(
                stdout=("JobId=1234\n Nodes=node3 CPU_IDs=64-95 Mem=0\n Nodes=node[1-2] CPU_IDs=0-15 Mem=0")
            )
        if "job" in args:
            return SimpleNamespace(stdout="JobId=1234 JobState=RUNNING NodeList=node[1-3]")
        return SimpleNamespace(
            stdout={"node[1-3]": "node1 node2 node3", "node[1-2]": "node1 node2", "node3": "node3"}[args[-1]]
        )

    monkeypatch.setattr(runner, "_command", command)
    assert runner.wait_ready(3) == ["node0000", "node0001", "node0002"]
    report = json.loads((runner.cell_dir / "slurm-cpu-allocation.json").read_text())
    assert report["allocated_cpus_per_node"] == {"node1": 16, "node2": 16, "node3": 32}


@pytest.mark.parametrize("cpus,binding", [(0, "cores"), (True, "cores"), (16, "mask_cpu:1"), (1, "cores")])
def test_slurm_rejects_invalid_policy_or_less_than_local_dp_schedulers(runner, cpus, binding):
    with pytest.raises(ValueError, match="CPU|cpu"):
        SlurmCellRunner(
            runner.cell_dir / "manifest.yaml",
            runner.cell_dir,
            image=runner.image,
            mounts=(),
            total_gpus=4,
            cpus_per_task=cpus,
            cpu_bind=binding,
            attention_tp=1,
        )


@pytest.mark.skipif(os.name != "posix", reason="POSIX container entrypoint")
def test_slurm_container_entrypoint_ignores_shadowed_env_on_caller_path(runner, monkeypatch):
    host_bin = runner.cell_dir / "host-bin"
    host_bin.mkdir()
    shadowed_env = host_bin / "env"
    shadowed_env.write_text("#!/bin/sh\nexit 13\n")
    shadowed_env.chmod(0o755)
    monkeypatch.setenv("PATH", f"{host_bin}:{os.environ['PATH']}")
    runner.hosts = ["test-node"]

    def command(args, *, timeout):
        # Execute the emitted payload after the Slurm options so PATH lookup
        # and environment injection remain real.
        executable_index = next(index for index, arg in enumerate(args[1:], 1) if not arg.startswith("--"))
        return subprocess.run(args[executable_index:], check=True, capture_output=True, text=True, timeout=timeout)

    monkeypatch.setattr(runner, "_command", command)
    result = runner._exec(
        "node0000",
        [
            sys.executable,
            "-c",
            "import json, os; print(json.dumps([os.environ['FPM_NODE_RANK'], os.environ['FPM_MASTER_ADDR']]))",
        ],
        timeout=10,
    )
    assert json.loads(result.stdout) == ["0", "test-node"]


def test_slurm_cleanup_cancels_only_receipted_steps_and_verifies_exit(runner, monkeypatch):
    runner.owner_path.parent.mkdir(parents=True, exist_ok=True)
    runner.owner_path.write_text(json.dumps({"job_id": "1233", "step_name": runner.step_name}))
    commands = []
    snapshots = iter(
        [f"1234.2|{runner.step_name}\n1233.1|{runner.step_name}\n1234.4|other\n1234.batch|{runner.step_name}\n", ""]
    )

    def command(args, **kwargs):
        commands.append(args)
        return SimpleNamespace(stdout=next(snapshots) if args[0] == "squeue" else "", stderr="")

    monkeypatch.setattr(runner, "_command", command)
    runner.cleanup()
    assert [args for args in commands if args[0] == "scancel"] == [["scancel", "1234.2"], ["scancel", "1233.1"]]
    assert len([args for args in commands if args[0] == "squeue"]) == 2


def test_slurm_cleanup_tolerates_a_step_that_finished_before_scancel(runner, monkeypatch):
    snapshots = iter([f"1234.3|{runner.step_name}\n", ""])
    checks = []

    def command(args, *, check=True, **kwargs):
        if args[0] == "scancel":
            checks.append(check)
            if check:
                raise subprocess.CalledProcessError(225, args, stderr="Invalid job id specified")
            return SimpleNamespace(stdout="", stderr="scancel: error: Invalid job id specified", returncode=225)
        return SimpleNamespace(stdout=next(snapshots), stderr="")

    monkeypatch.setattr(runner, "_command", command)
    runner.cleanup()
    assert checks == [False]


def test_slurm_cleanup_reports_leaked_steps(runner, monkeypatch):
    monkeypatch.setattr(
        runner, "_command", lambda *a, **k: SimpleNamespace(stdout=f"1234.2|{runner.step_name}", stderr="")
    )
    clock = iter([0, 61])
    monkeypatch.setattr("collector.fpm_forward.slurm.time.monotonic", lambda: next(clock))
    with pytest.raises(RuntimeError, match="remain after cleanup"):
        runner.cleanup()


def test_slurm_refuses_allocation_geometry_mismatch(runner, monkeypatch):
    monkeypatch.setattr(
        runner,
        "_command",
        lambda args, **k: SimpleNamespace(
            stdout="JobId=1234 JobState=RUNNING NodeList=node-a,node-b" if "job" in args else "node-a node-b"
        ),
    )
    with pytest.raises(ValueError, match="exactly 1 allocated nodes"):
        runner.wait_ready(1)


def test_preparation_preserves_slurm_failure_streams_across_retries(runner, monkeypatch):
    runner.hosts = ["test-node"]
    errors = [
        subprocess.CalledProcessError(1, ["srun"], output="preparation started", stderr="task resource conflict"),
        subprocess.TimeoutExpired(["srun"], 300, output=b"waiting", stderr=b"container startup stalled"),
    ]
    for failure in errors:

        def fail(*args, **kwargs):
            raise failure

        monkeypatch.setattr("collector.fpm_forward.runner._run_command", fail)
        with pytest.raises(type(failure)) as caught:
            runner.prepare_attempt(runner.pods(), cell_id="cell", plan_sha256="plan", attempt_id="attempt")
        assert caught.value is failure
    records = list((runner.cell_dir / "logs" / "transport-failures").iterdir())
    assert len(records) == 2
    assert {path.joinpath("stderr.log").read_text() for path in records} == {
        "task resource conflict",
        "container startup stalled",
    }
    assert {path.joinpath("stdout.log").read_text() for path in records} == {"preparation started", "waiting"}
    assert all(json.loads(path.joinpath("failure.json").read_text())["executable"] == "srun" for path in records)


@pytest.mark.parametrize("overlay", [False, True], ids=["image-only", "pythonpath-overlay"])
def test_detection_and_attempt_provenance_use_the_same_runtime_environment(runner, monkeypatch, overlay):
    from aisimulate.support import versioning
    from aisimulate.support.schema import FPMDeployment
    from collector.fpm_forward.runner import RUNTIME_ENV_FILENAME, _write_runtime_environment

    # Real Python startup and importlib.metadata, with tiny synthetic package
    # metadata standing in for the image and its mounted runtime overlay.
    image = runner.cell_dir / "image metadata"
    mounted = runner.cell_dir / "overlay metadata"
    for directory, version in ((image, "0.25.1"), (mounted, "0.25.1+overlay")):
        info = directory / f"vllm-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: vllm\nVersion: {version}\n")
    monkeypatch.setenv("PYTHONPATH", str(image))
    extra_env = [{"name": "PYTHONPATH", "value": str(mounted) + os.pathsep + str(image)}] if overlay else []
    deployment = FPMDeployment(executor="slurm", image=runner.image, extra_env=extra_env or None)

    def detect(command, **kwargs):
        return subprocess.run(
            command[command.index("bash") :],
            input=kwargs["payload"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout

    monkeypatch.setattr(versioning, "_run", detect)
    detected = versioning.detect_runtime_versions(deployment)["backend_version"]
    assert detected == ("0.25.1+overlay" if overlay else "0.25.1")
    _write_runtime_environment(runner.cell_dir, {"K8sConfig": {"extra_env": extra_env}})
    runner.hosts = ["test-node"]
    runner.stage(runner.pods(), [runner.cell_dir / RUNTIME_ENV_FILENAME])
    raw = runner.cell_dir / "raw/node0000"
    staged = runner.cell_dir / "slurm-runtime"

    def execute(command, **kwargs):
        # Substitute only the container mounts; execute the emitted environment,
        # shell and Python command instead of mocking metadata/version results.
        program = [
            arg.replace(
                f"/tmp/fpm-bench/{RUNTIME_ENV_FILENAME}", shlex.quote(str(staged / RUNTIME_ENV_FILENAME))
            ).replace("/results", str(raw))
            for arg in command[command.index("/usr/bin/env") :]
        ]
        return subprocess.run(program, check=True, capture_output=True, text=True, timeout=10)

    monkeypatch.setattr(runner, "_command", execute)
    runner.prepare_attempt(
        runner.pods(), cell_id="cell", plan_sha256="plan", attempt_id="attempt", runtime_backend_version=detected
    )
    provenance = json.loads((raw / "collector-provenance.json").read_text())
    assert provenance["runtime"]["backend_version"] == detected
    assert provenance["attempt_id"] == "attempt"


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_wait_ready_rejects_unbounded_or_invalid_timeout(runner, timeout):
    with pytest.raises(ValueError, match="finite and positive"):
        runner.wait_ready(1, timeout_seconds=timeout)


def test_wait_ready_waits_for_allocation_and_shares_one_deadline(runner, monkeypatch):
    clock = [0.0]
    commands = []
    states = iter(["PENDING", "CONFIGURING", "RUNNING"])
    monkeypatch.setattr("collector.fpm_forward.slurm.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "collector.fpm_forward.slurm.time.sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )

    def command(args, *, timeout):
        commands.append((args, timeout))
        clock[0] += 0.25
        text = f"JobId=1234 JobState={next(states)} NodeList=test-node" if "job" in args else "test-node"
        return SimpleNamespace(stdout=text)

    monkeypatch.setattr(runner, "_command", command)
    assert runner.wait_ready(1, timeout_seconds=5) == ["node0000"]
    assert [timeout for _, timeout in commands] == [5, 3.75, 2.5, 2.25]
    assert commands[-1][0] == ["scontrol", "show", "hostnames", "test-node"]


def test_wait_ready_pending_allocation_expires_without_adopting_nodes(runner, monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("collector.fpm_forward.slurm.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "collector.fpm_forward.slurm.time.sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    )
    monkeypatch.setattr(
        runner, "_command", lambda *args, **kwargs: SimpleNamespace(stdout="JobId=1234 JobState=PENDING")
    )
    with pytest.raises(TimeoutError, match="not ready before deadline: PENDING"):
        runner.wait_ready(1, timeout_seconds=0.5)
    assert clock[0] == 0.5 and runner.hosts == []


@pytest.mark.parametrize("snapshot", ["JobId=1234 JobState=FAILED", "JobId=4567 JobState=RUNNING NodeList=test-node"])
def test_wait_ready_rejects_terminal_or_foreign_allocation(runner, monkeypatch, snapshot):
    monkeypatch.setattr(runner, "_command", lambda *args, **kwargs: SimpleNamespace(stdout=snapshot))
    with pytest.raises((ValueError, RuntimeError)):
        runner.wait_ready(1)
    assert runner.hosts == []


@pytest.mark.skipif(os.name != "posix", reason="POSIX transport process groups")
def test_execute_observes_later_node_failure_while_first_node_is_alive(runner, monkeypatch):
    from collector.fpm_forward import runner as campaign

    readiness = runner.cell_dir / "first-node-ready"
    children, failures, cancellations = {}, {}, []
    original_popen = subprocess.Popen
    original_cancel = campaign.CommandScope.cancel
    monkeypatch.setattr(campaign, "_COMMAND_TERMINATION_GRACE_SECONDS", 0.1)

    def popen(args, **kwargs):
        child = original_popen(args, **kwargs)
        children[args[-1]] = child
        return child

    def cancel(scope):
        cancellations.append((scope, children["node0000"].poll() is None))
        return original_cancel(scope)

    def command(unit, _command, *, timeout):
        script = (
            "import pathlib,sys,time; "
            "print(sys.argv[-1] + ' stdout', flush=True); "
            "print(sys.argv[-1] + ' stderr', file=sys.stderr, flush=True); "
        )
        if unit == "node0000":
            script += "pathlib.Path(sys.argv[1]).write_text('ready'); time.sleep(30)"
        else:
            deadline = time.monotonic() + 5
            while not readiness.exists():
                assert time.monotonic() < deadline, "first node did not start"
                time.sleep(0.005)
            script += "sys.exit(17)"
        try:
            return campaign._run_command([sys.executable, "-c", script, str(readiness), unit], timeout=timeout)
        except subprocess.CalledProcessError as error:
            failures[unit] = error
            raise

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(campaign.CommandScope, "cancel", cancel)
    monkeypatch.setattr(runner, "_exec", command)
    try:
        # A broken executor is bounded by the first node's command timeout.
        with pytest.raises(subprocess.CalledProcessError) as caught:
            runner.execute(["node0000", "node0001"], timeout_seconds=5)
    finally:
        for child in children.values():
            if child.poll() is None:
                child.kill()
            child.wait(timeout=2)

    assert caught.value is failures["node0001"]
    assert caught.value.returncode == 17
    assert len(cancellations) == 1 and cancellations[0][1]
    scope = cancellations[0][0]
    assert scope.cancelled and scope.inflight == 0 and not scope.processes
    assert children["node0000"].returncode == -signal.SIGTERM
    assert children["node0001"].returncode == 17
    for unit in ("node0000", "node0001"):
        for stream in ("stdout", "stderr"):
            assert (runner.cell_dir / "logs" / f"{unit}.{stream}.log").read_text() == f"{unit} {stream}\n"
    with campaign._ACTIVE_COMMANDS_LOCK:
        assert not campaign._ACTIVE_COMMANDS


def test_execute_retains_all_successful_node_logs(runner, monkeypatch):
    second_started = threading.Event()
    finished = []

    def command(unit, _command, *, timeout):
        if unit == "node0000":
            assert second_started.wait(5)
        else:
            second_started.set()
        finished.append(unit)
        return subprocess.CompletedProcess([], 0, stdout=f"{unit} stdout\n", stderr=f"{unit} stderr\n")

    monkeypatch.setattr(runner, "_exec", command)
    runner.execute(["node0000", "node0001"])
    assert sorted(finished) == ["node0000", "node0001"]
    for unit in finished:
        for stream in ("stdout", "stderr"):
            assert (runner.cell_dir / "logs" / f"{unit}.{stream}.log").read_text() == f"{unit} {stream}\n"


@contextlib.contextmanager
def _main_thread_takes(signum):
    """Let the main thread take ``signum`` through Python's handler, whatever signal state it inherited.

    The tests below interrupt the main thread from another thread. ``os.kill`` of the whole process depended on
    state that an earlier test or library in the same pytest worker can leave behind: the handler the OS runs
    for SIGINT (``_sigterm_as_interrupt`` installs only SIGTERM's), the signal mask, and the thread the kernel
    picks. When the interrupt missed Python's handler, ``execute`` was never cancelled. Here SIGINT gets
    Python's default handler again, the signal is unblocked in this thread, and the sender targets this thread
    with ``signal.pthread_kill``.
    """
    previous = signal.signal(signal.SIGINT, signal.default_int_handler) if signum == signal.SIGINT else None
    mask = signal.pthread_sigmask(signal.SIG_UNBLOCK, {signum})
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        if previous is not None:
            signal.signal(signal.SIGINT, previous)


@pytest.mark.parametrize("interrupt", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("child_mode", ["cooperative", "ignore_term", "pipe_descendant"])
@pytest.mark.skipif(os.name != "posix", reason="POSIX transport process groups")
def test_execute_interrupt_stops_live_children_before_join(runner, monkeypatch, interrupt, child_mode):
    from collector.fpm_forward import runner as campaign

    stopped = threading.Event()
    children = []
    signalled_at = []
    readiness = runner.cell_dir / "child-ready"
    monkeypatch.setattr(campaign, "_COMMAND_TERMINATION_GRACE_SECONDS", 0.2)

    def live_command(_unit, _command, *, timeout):
        child = (
            "import os,pathlib,signal,sys,time; "
            + ("signal.signal(signal.SIGTERM,signal.SIG_IGN); " if child_mode != "cooperative" else "")
            + "pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)"
        )
        if child_mode == "pipe_descendant":
            # The direct transport exits on TERM; its descendant ignores TERM
            # and retains stdout/stderr, which would block communicate/join.
            child = (
                "import subprocess,sys,time; "
                f"subprocess.Popen([sys.executable,'-c',{child!r},sys.argv[1]]); time.sleep(30)"
            )
        return campaign._run_command([sys.executable, "-c", child, str(readiness)], timeout=timeout)

    def force_cleanup():
        # Keep a broken implementation bounded without trusting its helper.
        for process in children:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.kill()
        if readiness.exists():
            try:
                os.kill(int(readiness.read_text()), signal.SIGKILL)
            except ProcessLookupError:
                pass

    def interrupt_after_spawn():
        deadline = time.monotonic() + 5
        while not stopped.wait(0.01):
            with campaign._ACTIVE_COMMANDS_LOCK:
                children[:] = campaign._ACTIVE_COMMANDS
            if children and readiness.exists() and readiness.read_text():
                signalled_at.append(time.monotonic())
                signal.pthread_kill(threading.main_thread().ident, interrupt)
                # Bound the failing regression as well: the broken executor
                # otherwise waits for the child's entire 30-second lifetime.
                if not stopped.wait(5):
                    force_cleanup()
                return
            if time.monotonic() >= deadline:
                return

    monkeypatch.setattr(runner, "_exec", live_command)
    interrupter = threading.Thread(target=interrupt_after_spawn)
    try:
        with pytest.raises(KeyboardInterrupt), campaign._sigterm_as_interrupt(), _main_thread_takes(interrupt):
            interrupter.start()
            runner.execute(["node0000"])
    finally:
        returned_at = time.monotonic()
        stopped.set()
        interrupter.join(timeout=6)
        campaign.terminate_active_commands()
        force_cleanup()

    assert not interrupter.is_alive()
    assert len(children) == 1 and len(signalled_at) == 1
    assert returned_at - signalled_at[0] < 4
    expected_signal = signal.SIGKILL if child_mode == "ignore_term" else signal.SIGTERM
    assert children[0].returncode == -expected_signal
    with campaign._ACTIVE_COMMANDS_LOCK:
        assert not campaign._ACTIVE_COMMANDS


@pytest.mark.parametrize("backend", ["slurm", "kubernetes"])
@pytest.mark.parametrize("interrupt", [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize("window", ["prelaunch", "inflight", "registered"])
@pytest.mark.skipif(os.name != "posix", reason="POSIX transport process groups")
def test_execute_closes_concurrent_launch_admission(runner, monkeypatch, backend, interrupt, window):
    from collector.fpm_forward import runner as campaign

    arrived = threading.Barrier(3)
    released = threading.Event()
    finished = threading.Event()
    children = []
    scopes = []
    original_popen = subprocess.Popen
    original_init = campaign.CommandScope.__init__
    original_cancel = campaign.CommandScope.cancel
    monkeypatch.setattr(campaign, "_COMMAND_TERMINATION_GRACE_SECONDS", 0.1)

    def scope_init(self):
        original_init(self)
        scopes.append(self)

    def cancel(self):
        try:
            return original_cancel(self)
        finally:
            released.set()

    def popen(*args, **kwargs):
        child = original_popen(*args, **kwargs)
        children.append(child)
        if window == "inflight":
            arrived.wait(timeout=5)
            assert released.wait(5)
        return child

    def command(unit, *args, **kwargs):
        if window == "prelaunch":
            arrived.wait(timeout=5)
            assert released.wait(5)
        result = campaign._run_command([sys.executable, "-c", "import time; time.sleep(30)"], check=False)
        return (unit, result) if backend == "kubernetes" else result

    def interrupt_workers():
        try:
            if window == "registered":
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    if scopes:
                        with scopes[0].lock:
                            if len(scopes[0].processes) == 2:
                                break
                    time.sleep(0.005)
                else:
                    return
            else:
                arrived.wait(timeout=5)
            signal.pthread_kill(threading.main_thread().ident, interrupt)
            if not finished.wait(5):
                released.set()
                for child in children:
                    child.kill()
        except threading.BrokenBarrierError:
            released.set()

    monkeypatch.setattr(campaign.CommandScope, "__init__", scope_init)
    monkeypatch.setattr(campaign.CommandScope, "cancel", cancel)
    monkeypatch.setattr(subprocess, "Popen", popen)
    if backend == "kubernetes":
        cell_dir = runner.cell_dir
        runner = object.__new__(campaign.KubernetesCellRunner)
        runner.cell_dir = cell_dir
        runner.output_dir = cell_dir
        monkeypatch.setattr(runner, "_run_pod", command)
    else:
        monkeypatch.setattr(runner, "_exec", command)
    interrupter = threading.Thread(target=interrupt_workers)
    try:
        with pytest.raises(KeyboardInterrupt), campaign._sigterm_as_interrupt(), _main_thread_takes(interrupt):
            interrupter.start()
            runner.execute(["node0000", "node0001"])
    finally:
        finished.set()
        released.set()
        interrupter.join(timeout=6)
        for child in children:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=2)
    assert not interrupter.is_alive()
    assert len(children) == (0 if window == "prelaunch" else 2)
    assert all(child.returncode != 0 for child in children)
    assert scopes[0].cancelled and scopes[0].inflight == 0 and not scopes[0].processes
    with campaign._ACTIVE_COMMANDS_LOCK:
        assert not campaign._ACTIVE_COMMANDS
    # Cancellation cannot poison salvage, scancel, or a subsequent invocation.
    monkeypatch.setattr(subprocess, "Popen", original_popen)
    assert campaign._run_command([sys.executable, "-c", "pass"]).returncode == 0
    assert campaign.CommandScope().run(campaign._run_command, [sys.executable, "-c", "pass"]).returncode == 0


def test_cleanup_permission_error_is_reported_without_losing_interrupt(monkeypatch):
    from collector.fpm_forward import runner as campaign

    stopped = []

    class Child:
        def wait(self, timeout):
            stopped.append("wait")

    child = Child()
    monkeypatch.setattr(campaign, "_signal_command", lambda process, force: stopped.append(force))

    def denied(process):
        raise PermissionError("injected group probe denied")

    monkeypatch.setattr(campaign, "_command_group_running", denied)
    scope = campaign.CommandScope()
    scope.processes.add(child)
    error = KeyboardInterrupt()
    campaign._cancel_preserving_interrupt(scope, error)
    assert stopped == [False, True, "wait"]
    assert scope.cancelled
    assert any("PermissionError" in note for note in error.__notes__)


@pytest.mark.skipif(
    not (hasattr(os, "waitid") and hasattr(os, "WNOWAIT")),
    reason="Requires waitid without reaping to stage the real exit race",
)
def test_darwin_probe_reaps_child_that_exits_between_poll_and_killpg(monkeypatch):
    from collector.fpm_forward import runner as campaign

    child = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.buffer.read(1)"],
        stdin=subprocess.PIPE,
        start_new_session=True,
    )
    poll, killpg = child.poll, os.killpg
    probes = []
    polls = []

    def exit_after_live_poll():
        status = poll()
        polls.append(status)
        if len(polls) == 1:
            assert status is None  # The actual process is alive at the first poll.
            child.stdin.write(b"x")
            child.stdin.flush()
            os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
            # It is now an unreaped zombie, before the group probe runs.
        return status

    def darwin_probe(pid, sig):
        assert pid == child.pid and sig == 0
        probes.append(child.returncode)
        if child.returncode is None:
            raise PermissionError("simulated Darwin zombie-only group")
        return killpg(pid, sig)  # Real ESRCH after the direct child was reaped.

    monkeypatch.setattr(campaign, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(child, "poll", exit_after_live_poll)
    monkeypatch.setattr(os, "killpg", darwin_probe)
    try:
        assert campaign._command_group_running(child) is False
        assert polls == [None, 0]
        assert probes == [None, 0]
    finally:
        child.stdin.close()
        child.wait(timeout=3)


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.skipif(not (hasattr(os, "waitid") and hasattr(os, "WNOWAIT")), reason="Requires a real unreaped child")
def test_darwin_signal_accepts_only_reaped_disappeared_group(monkeypatch, force):
    from collector.fpm_forward import runner as campaign

    child = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
    killpg = os.killpg
    signals = []

    def darwin_signal(pid, sig):
        signals.append(sig)
        if child.returncode is None:
            raise PermissionError("simulated Darwin zombie-only group")
        return killpg(pid, sig)

    monkeypatch.setattr(campaign, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(os, "killpg", darwin_signal)
    try:
        campaign._signal_command(child, force=force)
        assert signals == [signal.SIGKILL if force else signal.SIGTERM, 0]
        assert child.returncode == 0
    finally:
        child.wait(timeout=3)


@pytest.mark.parametrize("platform", ["darwin", "linux"])
@pytest.mark.parametrize("reprobe", ["denied", "surviving_group"])
@pytest.mark.parametrize("operation", ["probe", "term", "kill"])
def test_group_permission_denial_is_not_hidden_by_direct_child_exit(monkeypatch, platform, reprobe, operation):
    from collector.fpm_forward import runner as campaign

    calls = []
    child = SimpleNamespace(pid=123456789, poll=lambda: 0)

    def denied(pid, sig):
        calls.append(sig)
        if len(calls) == 1 or reprobe == "denied":
            raise PermissionError("permission genuinely denied")
        # Direct child is gone, but another process still occupies the group.
        return None

    monkeypatch.setattr(campaign, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(os, "killpg", denied)
    with pytest.raises(PermissionError, match="genuinely denied"):
        if operation == "probe":
            campaign._command_group_running(child)
        else:
            campaign._signal_command(child, force=operation == "kill")
    assert len(calls) == (2 if platform == "darwin" else 1)


@pytest.mark.skipif(os.name != "posix", reason="POSIX transport process groups")
def test_darwin_cleanup_waits_for_communicate_owner_to_reap(monkeypatch):
    """Portable reproduction of Darwin EPERM while communicate owns waitpid."""
    from collector.fpm_forward import runner as campaign

    owner_waiting = threading.Event()
    release_owner = threading.Event()
    children, results, failures = [], [], []
    real_popen, real_killpg = subprocess.Popen, os.killpg
    denied = []

    def popen(*args, **kwargs):
        child = real_popen(*args, **kwargs)
        children.append(child)
        real_wait = child._wait

        def wait(timeout):
            # communicate() calls this wait. Keep its owner's waitpid lock
            # across the first cleanup signal/probe without using waitid.
            with child._waitpid_lock:
                owner_waiting.set()
                assert release_owner.wait(5)
            return real_wait(timeout)

        child._wait = wait
        return child

    def killpg(pid, sig):
        if not release_owner.is_set():
            if sig == signal.SIGTERM:
                real_killpg(pid, sig)
            elif sig == 0:
                release_owner.set()
            denied.append(sig)
            raise PermissionError("Darwin zombie awaiting communicate owner")
        return real_killpg(pid, sig)

    def run():
        try:
            results.append(
                campaign._run_command(
                    [sys.executable, "-c", "import os, time; os.close(1); os.close(2); time.sleep(30)"], check=False
                )
            )
        except BaseException as error:
            failures.append(error)

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(os, "killpg", killpg)
    monkeypatch.setattr(campaign, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(campaign, "_COMMAND_TERMINATION_GRACE_SECONDS", 1)
    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert owner_waiting.wait(5)
        campaign._stop_commands(children)
    finally:
        release_owner.set()
        for child in children:
            if child.poll() is None:
                real_killpg(child.pid, signal.SIGKILL)
        worker.join(5)
    assert not worker.is_alive()
    assert not failures
    assert results[0].returncode == -signal.SIGTERM
    assert denied[:2] == [signal.SIGTERM, 0]


@pytest.mark.parametrize("actual_version", ["0.25.1", "0.24.0"])
def test_profile_campaign_observes_slurm_version_before_native_collection(tmp_path, monkeypatch, actual_version):
    """Run the real profile campaign; only external Slurm/container operations are faked."""
    from dataclasses import replace
    from pathlib import Path

    from collector.fpm_forward import cli
    from collector.fpm_forward import runner as campaign
    from collector.fpm_forward.config import FPMCollectionOptions

    from .test_fpm_profile_collection import _argv, _plan, _profile
    from .test_fpm_runner import _native_payload

    profile = _profile()
    options = FPMCollectionOptions.from_args(
        cli._parser().parse_args(
            [
                *_argv(profile),
                "--fpm-executor",
                "slurm",
                "--fpm-slurm-container-image",
                "image@sha256:synthetic",
            ]
        )
    )
    plan = _plan(
        profile,
        options=replace(options, parallel_presets=("tep",)),
        collector_config={"runtime_backend_version": "0.25.1"},
    )
    commands = []
    executed = []
    monkeypatch.setenv("SLURM_JOB_ID", "1234")
    monkeypatch.setenv("SLURM_JOB_CPUS_PER_NODE", "16")
    monkeypatch.setattr("collector.fpm_forward.slurm.shutil.which", lambda name: f"/fake/{name}")
    monkeypatch.setattr(campaign.time, "sleep", lambda _seconds: None)
    import importlib.metadata

    real_version = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata, "version", lambda name: actual_version if name == "vllm" else real_version(name)
    )

    def command(args, **_kwargs):
        commands.append(args)
        stdout = ""
        if args[0] == "scontrol":
            stdout = "JobId=1234 JobState=RUNNING NodeList=test-node" if "job" in args else "test-node"
        elif args[0] == "squeue":
            pass
        else:
            assert args[0] == "srun", args
            assert "--jobid=1234" in args and "--gpus-per-node=8" in args
            assert "--container-image=image@sha256:synthetic" in args
            mounts = next(value.split("=", 1)[1] for value in args if value.startswith("--container-mounts="))
            raw = Path(
                next(value.removesuffix(":/results") for value in mounts.split(",") if value.endswith(":/results"))
            )
            assert raw.name == "node0000"
            program = args[args.index("/usr/bin/env") + 6 :]
            if program[:2] == ["bash", "-c"]:
                assert program[3] == "fpm-attempt-provenance"
                assert "source /tmp/fpm-bench/collector-runtime-env.sh" in program[2]
                program = program[4:]
            if program[:2] == ["python3", "-c"]:
                # Execute the emitted program with the container's result mount mapped to disk.
                with monkeypatch.context() as patch:
                    patch.setattr(sys, "argv", ["-c", *program[3:]])
                    try:
                        exec(program[2].replace("/results", str(raw)), {})
                    except RuntimeError as error:
                        raise subprocess.CalledProcessError(1, args, output="prepared", stderr=str(error)) from error
            else:
                assert program == ["bash", "/tmp/fpm-bench/fpm_exec.sh"]
                cell = next(item for item in plan.cells if item.cell_id == raw.parent.parent.name)
                executed.append(cell.cell_id)
                (raw / "benchmark.json").write_text(json.dumps(_native_payload(phase=cell.workload_kind, rank=0, dp=1)))
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(campaign, "_run_command", command)
    errors = campaign.run_collection(
        plan,
        generator_overrides={},
        checkpoint_dir=str(tmp_path / "checkpoints"),
        artifact_root=str(tmp_path / "artifacts"),
        database_root=str(tmp_path / "data"),
        resume=False,
        retry_failed=False,
    )
    checkpoint = json.loads((tmp_path / "checkpoints/fpm_forward.json").read_text())
    if actual_version == "0.25.1":
        assert errors == []
        assert executed == [cell.cell_id for cell in plan.cells]
        assert checkpoint["database"]["status"] == "passed"
        assert {entry["status"] for entry in checkpoint["cells"].values()} == {"passed"}
    else:
        assert len(errors) == 2 and all(error["classification"] == "campaign_cell_failed" for error in errors)
        assert executed == [] and "database" not in checkpoint
        for entry in checkpoint["cells"].values():
            failures = list(Path(entry["artifact_dir"]).glob("logs/transport-failures/*/stderr.log"))
            assert len(failures) == 1 and "FPM observed runtime changed" in failures[0].read_text()
    for cell in plan.cells:
        entry = checkpoint["cells"][cell.cell_id]
        provenance = json.loads((Path(entry["artifact_dir"]) / "raw/node0000/collector-provenance.json").read_text())
        assert provenance["runtime"] == {"backend": "vllm", "backend_version": actual_version}
        assert provenance["plan_sha256"] == plan.sha256 and provenance["attempt_id"] == entry["attempt_id"]
    assert all(args[0] in {"srun", "squeue", "scontrol"} for args in commands)


def test_attempt_provenance_uses_configured_interpreter_path(runner, tmp_path, monkeypatch):
    from collector.fpm_forward import runner as fpm_runner

    interpreter = tmp_path / "runtime-bin"
    interpreter.mkdir()
    python = interpreter / "python3"
    python.write_text('#!/bin/sh\nprintf "selected-runtime-python\\n"\n')
    python.chmod(0o755)
    startup = {"K8sConfig": {"extra_env": [{"name": "PATH", "value": str(interpreter)}]}}
    fpm_runner._write_runtime_environment(runner.cell_dir, startup)
    calls = []

    def execute(_unit, command, **kwargs):
        assert command[0] == "bash"
        command = list(command)
        command[2] = command[2].replace(
            f"/tmp/fpm-bench/{fpm_runner.RUNTIME_ENV_FILENAME}",
            shlex.quote(str(runner.cell_dir / fpm_runner.RUNTIME_ENV_FILENAME)),
        )
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        calls.append(result.stdout)

    monkeypatch.setattr(runner, "_exec", execute)
    runner.prepare_attempt(["node0000"], cell_id="cell", plan_sha256="plan", attempt_id="attempt")
    assert calls == ["selected-runtime-python\n"]


def test_version_probe_and_attempt_provenance_share_startup_environment(runner, tmp_path, monkeypatch):
    from aisimulate.support import versioning
    from aisimulate.support.schema import FPMDeployment
    from collector.fpm_forward import runner as fpm_runner

    # Two runnable Python homes share the host stdlib but have independent
    # site-packages and package metadata. PYTHONHOME can switch between them.
    homes = []
    for name, version in (("selected", "0.28.0"), ("other", "0.29.0")):
        home = tmp_path / name
        binary = home / "bin/python3"
        binary.parent.mkdir(parents=True)
        shutil.copy2(sys._base_executable, binary)
        library = home / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
        library.mkdir(parents=True)
        for item in Path(sysconfig.get_path("stdlib")).iterdir():
            if item.name != "site-packages":
                (library / item.name).symlink_to(item, target_is_directory=item.is_dir())
        metadata = library / "site-packages" / f"vllm-{version}.dist-info"
        metadata.mkdir(parents=True)
        (metadata / "METADATA").write_text(f"Name: vllm\nVersion: {version}\n")
        clean = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
        actual = subprocess.run(
            [str(binary), "-c", versioning._PROBE], env=clean, check=True, capture_output=True, text=True
        )
        assert f'"backend_version": "{version}"' in actual.stdout
        homes.append(home)
    selected, other = homes
    # Prove this unsupported setting would change the metadata probe.
    cross = subprocess.run(
        [str(selected / "bin/python3"), "-c", versioning._PROBE],
        env={**clean, "PYTHONHOME": str(other)},
        check=True,
        capture_output=True,
        text=True,
    )
    assert '"backend_version": "0.29.0"' in cross.stdout
    monkeypatch.delenv("PYTHONHOME", raising=False)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    environment = [
        {"name": "PATH", "value": str(selected / "bin") + os.pathsep + os.environ["PATH"]},
    ]
    with pytest.raises(ValueError, match="PYTHONHOME"):
        FPMDeployment(
            executor="slurm",
            image="synthetic.sqsh",
            extra_env=[*environment, {"name": "PYTHONHOME", "value": str(other)}],
        )
    deployment = FPMDeployment(executor="slurm", image="synthetic.sqsh", extra_env=environment)
    run = subprocess.run

    def probe(command, **kwargs):
        return run(command[command.index("bash") :], **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(versioning.subprocess, "run", probe)
        detected = versioning.detect_runtime_versions(deployment)
    assert detected["backend_version"] == "0.28.0"
    fpm_runner._write_runtime_environment(runner.cell_dir, {"K8sConfig": {"extra_env": environment}})
    assert "PYTHONHOME" not in (runner.cell_dir / fpm_runner.RUNTIME_ENV_FILENAME).read_text()
    result_dir = tmp_path / "provenance"
    result_dir.mkdir()

    def execute(_unit, command, **kwargs):
        command = [
            part.replace(
                f"/tmp/fpm-bench/{fpm_runner.RUNTIME_ENV_FILENAME}",
                shlex.quote(str(runner.cell_dir / fpm_runner.RUNTIME_ENV_FILENAME)),
            )
            for part in command
        ]
        command = [part.replace(fpm_runner.FPM_RESULTS_DIR, str(result_dir)) for part in command]
        run(command, check=True, capture_output=True, text=True)

    monkeypatch.setattr(runner, "_exec", execute)
    runner.prepare_attempt(
        ["node0000"],
        cell_id="cell",
        plan_sha256="plan",
        attempt_id="attempt",
        runtime_backend_version=detected["backend_version"],
    )
    provenance = json.loads((result_dir / fpm_runner.COLLECTOR_PROVENANCE_FILENAME).read_text())
    assert provenance["runtime"]["backend_version"] == detected["backend_version"]
