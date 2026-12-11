# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the worker's processes and their memory on one NUMA node (Linux)."""

from __future__ import annotations

import ctypes
import os
import re
import warnings
from pathlib import Path

_NODES = Path("/sys/devices/system/node")
_STATUS = Path("/proc/self/status")
_SET_MEMPOLICY = {"x86_64": 238, "aarch64": 237}  # syscall numbers; libc has no wrapper
_GET_MEMPOLICY = {"x86_64": 239, "aarch64": 236}
_MPOL_BIND = 2


def node_option(text: str) -> str | int:
    return text if text in ("auto", "off") else int(text)


def _ids(text: str) -> set[int]:
    """The CPUs or nodes of a kernel list such as ``0-3,8``."""
    ids: set[int] = set()
    for part in filter(None, text.strip().split(",")):
        first, _, last = part.partition("-")
        ids.update(range(int(first), int(last or first) + 1))
    return ids


def usable_nodes() -> dict[int, tuple[set[int], int]]:
    """CPUs this process may run on and free kB, for every node it may also allocate from."""
    if not _NODES.exists():  # not Linux, or a kernel without NUMA
        return {}
    affinity = os.sched_getaffinity(0)
    nodes = {}
    for node in _ids(re.search(r"Mems_allowed_list:\s*(\S+)", _STATUS.read_text())[1]):
        if cpus := affinity & _ids((_NODES / f"node{node}/cpulist").read_text()):
            free = re.search(r"MemFree:\s*(\d+)", (_NODES / f"node{node}/meminfo").read_text())
            nodes[node] = (cpus, int(free[1]))
    return nodes


def _apply(node: int, cpus: set[int]) -> None:
    """Both are per thread and inherited: call before any other thread or process exists."""
    if (number := _SET_MEMPOLICY.get(os.uname().machine)) is None:
        raise OSError(f"set_mempolicy is not known on {os.uname().machine}")
    mask = (ctypes.c_ulong * 16)()
    mask[node // 64] = 1 << node % 64
    syscall = ctypes.CDLL(None, use_errno=True).syscall
    previous_mode = ctypes.c_int()
    previous_mask = (ctypes.c_ulong * 16)()
    if syscall(
        ctypes.c_long(_GET_MEMPOLICY[os.uname().machine]), ctypes.byref(previous_mode), previous_mask,
        ctypes.c_ulong(1024), ctypes.c_void_p(), ctypes.c_ulong(0),
    ):  # fmt: skip
        raise OSError(ctypes.get_errno(), f"get_mempolicy: {os.strerror(ctypes.get_errno())}")
    if syscall(ctypes.c_long(number), ctypes.c_long(_MPOL_BIND), mask, ctypes.c_ulong(1024)):
        raise OSError(ctypes.get_errno(), f"set_mempolicy(MPOL_BIND): {os.strerror(ctypes.get_errno())}")
    try:
        os.sched_setaffinity(0, cpus)
    except OSError:
        if syscall(ctypes.c_long(number), ctypes.c_long(previous_mode.value), previous_mask, ctypes.c_ulong(1024)):
            # Do not let auto report an unbound worker while MPOL_BIND is still installed.
            raise RuntimeError(f"cannot restore NUMA memory policy: {os.strerror(ctypes.get_errno())}") from None
        raise


def bind(
    choice: str | int, nodes: dict[int, tuple[set[int], int]] | None = None, apply=_apply, need_kb: int = 0
) -> dict:
    """Bind this thread, and all it starts later, to one node; return what ``stats.json`` records.

    ``auto`` takes the usable node with the most free memory, leaves the worker unbound when that node
    cannot hold ``need_kb`` or binding is refused; a named node must work. Failure to restore the
    previous memory policy is fatal even with ``auto``.
    """
    if choice == "off":
        return {"node": None, "reason": "--numa-node off"}
    try:
        nodes = usable_nodes() if nodes is None else nodes
    except (OSError, TypeError, ValueError) as error:  # a /proc or /sys without the NUMA files
        if choice != "auto":
            raise
        return {"node": None, "reason": f"the NUMA nodes cannot be read: {error}"}
    if choice == "auto":
        if len(nodes) < 2:
            return {"node": None, "reason": f"{len(nodes)} usable NUMA nodes"}
        node = max(nodes, key=lambda node: nodes[node][1])
        if nodes[node][1] < need_kb:  # a strict binding would fail the pool's allocation
            return {"node": None, "reason": f"no NUMA node has {need_kb} kB free for the pool"}
    elif choice in nodes:
        node = choice
    else:
        raise RuntimeError(f"--numa-node {choice}: the usable NUMA nodes are {sorted(nodes)}")
    try:
        apply(node, nodes[node][0])
    except OSError as error:
        if choice != "auto":
            raise
        warnings.warn(f"not bound to NUMA node {node}, storage timing may be slow or vary: {error}", stacklevel=2)
        return {"node": None, "reason": f"binding to node {node} was refused: {error}"}
    return {"node": node, "cpus": len(nodes[node][0])}
