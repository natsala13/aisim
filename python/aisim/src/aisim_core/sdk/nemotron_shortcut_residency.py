# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Routed-expert storage a Nemotron shortcut MoE kernel keeps beyond the checkpoint tensors.

vLLM's ``nemotron_shortcut`` loads each MXFP8 routed-expert layer as FP8 values
plus one E8M0 scale byte per ``MXFP8_BLOCK_SIZE`` values, and the model entry
counts exactly that. An MoE kernel may keep more resident: a copy of the block
scales converted to its own layout beside the originals, or per-expert FP32
GEMM scalars. The checkpoint does not say which kernel serves it, so that
storage is an explicit setting, not inferred.
"""

from __future__ import annotations

from dataclasses import dataclass

_FP32 = 4


@dataclass(frozen=True, kw_only=True)
class NemotronShortcutResidency:
    """Extra resident storage per MXFP8 routed-expert layer on one rank.

    retained_scale_copies: copies of the E8M0 block scales held besides the
        checkpoint's (1 for a kernel that converts them to another layout and
        keeps both).
    fp32_scalars_per_expert: FP32 values held per local expert (1 for a single
        per-expert alpha shared by both expert GEMMs).
    The defaults add nothing.
    """

    retained_scale_copies: int = 0
    fp32_scalars_per_expert: int = 0

    def __post_init__(self) -> None:
        for name in ("retained_scale_copies", "fp32_scalars_per_expert"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")

    def extra_bytes(self, scale_bytes: int, local_experts: int) -> int:
        """Bytes added to one MXFP8 expert layer holding ``scale_bytes`` of block scales."""
        return self.retained_scale_copies * scale_bytes + self.fp32_scalars_per_expert * local_experts * _FP32
