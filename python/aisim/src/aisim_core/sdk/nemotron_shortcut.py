# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
"""Nemotron shortcut decoder geometry from the ``text_config`` of ``Nemotron4ForConditionalGeneration``.

Field meanings follow vLLM's ``nemotron_shortcut`` model (Apache-2.0) at
https://github.com/vllm-project/vllm/tree/418af607309d819bf091229bcc3d8ca8e5ce007f/vllm/models/nemotron_shortcut/nvidia
(``model.py`` and ``gdp.py``), modified to describe the layers without building them.
"""

from __future__ import annotations

from dataclasses import dataclass

ARCHITECTURE = "Nemotron4ForConditionalGeneration"
# vLLM's ALL_LAYER_TYPES. GDP is the gated delta product mixer. Internal checkpoints spell full attention "attn".
GDP_LAYER_KINDS = frozenset({"linear_attention", "shortcut_moe_gdp"})
ATTENTION_LAYER_KINDS = frozenset({"attn", "full_attention", "shortcut_moe_attn"})
MOE_LAYER_KINDS = frozenset({"shortcut_moe_attn", "shortcut_moe_gdp"})
MLP_LAYER_KINDS = frozenset({"mlp"})
LAYER_KINDS = GDP_LAYER_KINDS | ATTENTION_LAYER_KINDS | MLP_LAYER_KINDS
# vLLM builds the sparse-attention indexer as 128-dim query and key heads.
INDEXER_HEAD_DIM = 128


@dataclass(frozen=True)
class NemotronShortcutConfig:
    """Nemotron shortcut fields beyond the common decoder ones.

    layer_types: one block per layer, from vLLM's kinds: ``linear_attention``
        (GDP mixer), ``mlp`` (dense MLP), ``full_attention`` or ``attn`` (attention) and the shortcut
        MoE blocks ``shortcut_moe_attn`` / ``shortcut_moe_gdp`` (that mixer plus
        a routed-expert MoE with one shared expert).
    gdp_*: the gated delta product mixer: heads, key groups (equal to heads in
        vLLM), key and value head dims, convolution kernel and Householder
        steps per token.
    moe_latent_size: routed experts run in this width between the replicated
        latent projections; moe_shared_expert_intermediate_size is the shared
        expert's width.
    wide_residual_num_streams: residual streams (learned read/retention/write
        logits per residual connection).
    index_head_dim: the sparse-attention indexer key width.
    """

    layer_types: tuple[str, ...]
    gdp_num_heads: int
    gdp_num_groups: int
    gdp_key_head_dim: int
    gdp_head_dim: int
    gdp_conv_kernel: int
    gdp_num_householder: int
    moe_latent_size: int
    moe_shared_expert_intermediate_size: int
    wide_residual_num_streams: int
    index_head_dim: int = INDEXER_HEAD_DIM
    tie_word_embeddings: bool = False

    @classmethod
    def from_text_config(cls, config: dict) -> NemotronShortcutConfig:
        layer_types = config.get("layer_types")
        if not isinstance(layer_types, list) or not layer_types:
            raise ValueError("Nemotron shortcut config needs a non-empty layer_types list")
        if not all(isinstance(kind, str) for kind in layer_types):
            raise ValueError("Nemotron shortcut layer_types entries must be strings")
        if unknown := sorted(set(layer_types) - LAYER_KINDS):
            raise ValueError(f"Unknown Nemotron shortcut layer types: {unknown}; known: {sorted(LAYER_KINDS)}")
        if config.get("num_hidden_layers") not in (None, len(layer_types)):
            raise ValueError("Nemotron shortcut num_hidden_layers must equal len(layer_types)")
        values = {
            name: config[name]
            for name in (
                "gdp_num_heads",
                "gdp_num_groups",
                "gdp_key_head_dim",
                "gdp_head_dim",
                "gdp_conv_kernel",
                "gdp_num_householder",
                "moe_latent_size",
                "moe_shared_expert_intermediate_size",
                "wide_residual_num_streams",
            )
        }
        for name, value in values.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"Nemotron shortcut {name} must be a positive integer, got {value!r}")
        if values["gdp_num_groups"] != values["gdp_num_heads"]:
            raise ValueError("Nemotron shortcut GDP needs gdp_num_groups equal to gdp_num_heads, as vLLM does")
        index_head_dim = config.get("index_head_dim") or INDEXER_HEAD_DIM
        if index_head_dim != INDEXER_HEAD_DIM:
            raise ValueError(f"vLLM builds a {INDEXER_HEAD_DIM}-dim indexer; got index_head_dim {index_head_dim}")
        return cls(
            layer_types=tuple(layer_types),
            **values,
            index_head_dim=index_head_dim,
            tie_word_embeddings=bool(config.get("tie_word_embeddings", False)),
        )

    def count(self, kinds: frozenset[str]) -> int:
        return sum(kind in kinds for kind in self.layer_types)

    @property
    def gdp_conv_dim(self) -> int:
        """Convolution channels: queries once, keys and values once per Householder step."""
        steps = self.gdp_num_householder
        return (
            self.gdp_key_head_dim * self.gdp_num_groups * (1 + steps) + self.gdp_head_dim * self.gdp_num_heads * steps
        )

    @property
    def gdp_in_proj_rows(self) -> int:
        """vLLM's packed in_proj: gate, convolution inputs, per-step betas and the decay."""
        return (
            self.gdp_head_dim * self.gdp_num_heads
            + self.gdp_conv_dim
            + self.gdp_num_heads * (self.gdp_num_householder + 1)
        )
