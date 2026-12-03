# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-License-Identifier: Apache-2.0
"""Nemotron shortcut (vLLM ``nemotron_shortcut``).

The entry gives AISimulate what it cannot time: attention KV per token and the
resident weights (for memory-derived capacity). By default it refuses op-level
timing; time it with a fitted estimator. The explicit ``nemotron_shortcut_graph``
policy exposes an incomplete source-ordered graph for inspection; its missing
scopes still refuse full timing.

Adapted from vLLM (Apache-2.0) at 418af607309d819bf091229bcc3d8ca8e5ce007f,
modified to describe the layers without building them:
- vllm/models/nemotron_shortcut/nvidia/{model,gdp}.py and moe/layer.py: layer
  blocks, tensor-parallel sharding and the sparse-attention indexer;
- vllm/model_executor/layers/quantization/modelopt.py: module exclusion matching.
"""

from __future__ import annotations

from fnmatch import fnmatch
from typing import TYPE_CHECKING

from aisim_core.sdk.models.base import BaseModel, register_model
from aisim_core.sdk.models.helpers import MXFP8_BLOCK_SIZE, quant_exclude_patterns
from aisim_core.sdk.nemotron_shortcut import ATTENTION_LAYER_KINDS, GDP_LAYER_KINDS, MLP_LAYER_KINDS, MOE_LAYER_KINDS

if TYPE_CHECKING:
    from aisim_core.sdk.nemotron_shortcut import NemotronShortcutConfig

OP_LEVEL_REFUSAL = (
    "Nemotron shortcut has no op-level graph (no gated delta product or one-KV-head sparse-attention operator data); "
    "time it with a fitted estimator: estimation_mode fpm_regression or fpm_learned"
)
_LAYERS = "model.language_model.layers"
_BF16 = 2
_FP32 = 4
# Linear modules vLLM can quantize, per block kind; the routed experts are handled per layer.
_GDP_LINEARS = ("mixer.in_proj", "mixer.out_proj")
_ATTENTION_LINEARS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
_MLP_LINEARS = ("mlp.up_proj", "mlp.down_proj")
_MOE_LINEARS = (
    "moe.fc1_latent_proj",
    "moe.fc2_latent_proj",
    "moe.shared_experts.up_proj",
    "moe.shared_experts.down_proj",
)


@register_model("NEMOTRONSHORTCUT")
class NemotronShortcutModel(BaseModel):
    """Nemotron shortcut: GDP and sparse-attention mixers, shortcut latent MoE, wide residual streams."""

    @classmethod
    def create(cls, model_info: dict, model_config, backend_name: str) -> BaseModel:
        model = cls(
            model_info["topk"],
            model_info["num_experts"],
            model_info["moe_inter_size"],
            model_info.get("raw_config") or {},
            model_info["model_path"],
            model_info["model_family"],
            model_info["architecture"],
            model_info["layers"],
            model_info["n"],
            model_info["n_kv"],
            model_info["d"],
            model_info["hidden_size"],
            model_info["inter_size"],
            model_info["vocab"],
            model_info["context"],
            model_config,
            extra_params=model_info["extra_params"],
        )
        model._backend_name = backend_name
        return model

    def __init__(self, topk: int, num_experts: int, moe_inter_size: int, raw_config: dict, *args, extra_params) -> None:
        self._shortcut: NemotronShortcutConfig = extra_params
        super().__init__(*args, extra_params=extra_params)
        self._topk = topk
        self._num_experts = num_experts
        self._moe_inter_size = moe_inter_size
        quant_algo = raw_config.get("quant_algo")
        if quant_algo not in (None, "mxfp8"):
            raise ValueError(f"Nemotron shortcut resident weights model BF16 or MXFP8 checkpoints, not {quant_algo!r}")
        self._mxfp8 = quant_algo == "mxfp8"
        self._excluded = tuple(dict.fromkeys(quant_exclude_patterns(raw_config)))
        self._excluded_names = frozenset(self._excluded)
        if self._mxfp8:
            for index, kind in enumerate(self._shortcut.layer_types):
                names = (
                    (_GDP_LINEARS if kind in GDP_LAYER_KINDS else ())
                    + (_ATTENTION_LINEARS if kind in ATTENTION_LAYER_KINDS else ())
                    + (_MLP_LINEARS if kind in MLP_LAYER_KINDS else ())
                    + (_MOE_LINEARS if kind in MOE_LAYER_KINDS else ())
                )
                for name in names:
                    if not self._is_excluded(f"{_LAYERS}.{index}.{name}"):
                        raise ValueError(
                            f"Nemotron shortcut resident weights model MXFP8 routed experts only; "
                            f"{_LAYERS}.{index}.{name} is quantized in this checkpoint"
                        )

    # Default refusal: BaseModel may assign empty op lists; any read or non-empty write refuses.
    # The opt-in graph exposes source order without timing qualification.
    @property
    def context_ops(self):
        return self._ordered_ops("prefill")

    @context_ops.setter
    def context_ops(self, ops) -> None:
        if ops:
            raise NotImplementedError(OP_LEVEL_REFUSAL)

    @property
    def generation_ops(self):
        return self._ordered_ops("decode")

    @generation_ops.setter
    def generation_ops(self, ops) -> None:
        if ops:
            raise NotImplementedError(OP_LEVEL_REFUSAL)

    def _ordered_ops(self, phase):
        policy = getattr(self.config, "nemotron_shortcut_graph", None)
        if policy is None:
            raise NotImplementedError(OP_LEVEL_REFUSAL)
        from aisim_core.sdk.nemotron_shortcut_graph import build_occurrences

        cache = self.__dict__.setdefault("_ordered_graph_ops", {})
        if phase not in cache:
            cache[phase] = build_occurrences(self, phase, policy)
        return cache[phase]

    def _is_excluded(self, module: str) -> bool:
        """vLLM's ModelOpt rule: an exact name, a substring of the module name, or a wildcard."""
        return module in self._excluded_names or any(
            pattern in module or fnmatch(module, pattern) for pattern in self._excluded
        )

    def _require_ungraphed_cache(self):
        if self.config.nemotron_shortcut_graph is not None:
            raise ValueError(
                "Nemotron shortcut source graph does not qualify cache capacity; GDP/indexer allocator and "
                "non-weight overhead require their explicit runtime contract"
            )

    def get_kvcache_bytes_per_sequence(self, seq_len):
        self._require_ungraphed_cache()
        return super().get_kvcache_bytes_per_sequence(seq_len)

    def get_kvcache_max_tokens(self, kv_budget_bytes):
        self._require_ungraphed_cache()
        return super().get_kvcache_max_tokens(kv_budget_bytes)

    def get_kvcache_batch_capacity(self, kv_budget_bytes, max_batch_size):
        self._require_ungraphed_cache()
        return super().get_kvcache_batch_capacity(kv_budget_bytes, max_batch_size)

    def get_kvcache_elements_per_token(self) -> int:
        # Attention KV only; GDP states and the indexer are sized by the state cache.
        kv_heads = max(1, self._num_kv_heads // self.config.tp_size)
        return self._shortcut.count(ATTENTION_LAYER_KINDS) * 2 * kv_heads * self._head_size

    def get_resident_weights_bytes(self) -> float:
        """Language-model weights on one rank, as vLLM shards and stores them.

        Tensor parallelism shards the vocabulary, GDP mixers, attention Q/O,
        dense MLPs and shared experts; the single KV head, the indexer, the
        latent projections, router gates and norms are replicated; routed
        experts split over MoE TP x EP, sized for the EP rank holding the most
        experts. Routed experts are MXFP8 (one E8M0 scale
        byte per ``MXFP8_BLOCK_SIZE`` weights) unless the checkpoint excludes
        that layer's experts; everything else is BF16. The vision tower is not
        loaded (language-model-only), and MTP weights are not counted.
        """
        cfg = self._shortcut
        tp = self.config.tp_size
        moe_tp, moe_ep = self.config.moe_tp_size or 1, self.config.moe_ep_size or 1
        hidden = self._hidden_size
        streams = cfg.wide_residual_num_streams
        # VocabParallelEmbedding pads the vocabulary to 64 rows, then splits it.
        padded_vocab = -(-self._vocab_size // 64) * 64
        vocab_rows = -(-padded_vocab // tp)
        total = vocab_rows * hidden * _BF16 * (1 if cfg.tie_word_embeddings else 2)
        total += hidden * _BF16 + streams * _FP32  # final norm, residual readout
        value_dim = cfg.gdp_num_heads * cfg.gdp_head_dim
        gdp = (
            (cfg.gdp_in_proj_rows * hidden + hidden * value_dim + cfg.gdp_conv_dim * cfg.gdp_conv_kernel + value_dim)
            * _BF16
            # A_log and dt_bias are held in FP32.
            + 2 * cfg.gdp_num_heads * _FP32
        ) // tp
        q_dim = self._num_heads * self._head_size
        attention = (
            2 * q_dim * hidden * _BF16 // tp
            + (2 * max(1, self._num_kv_heads // tp) * self._head_size + 2 * cfg.index_head_dim) * hidden * _BF16
        )
        mlp = 2 * hidden * self._inter_size * _BF16 // tp
        # Uneven EP or MoE-TP splits leave some ranks larger; memory feasibility is set by those.
        local_experts = -(-self._num_experts // moe_ep)
        local_inter = -(-self._moe_inter_size // moe_tp)
        expert_weights = local_experts * 2 * cfg.moe_latent_size * local_inter
        moe_rest = (
            (2 * cfg.moe_latent_size * hidden + cfg.moe_latent_size + self._num_experts * hidden) * _BF16
            + self._num_experts * _FP32  # router score-correction bias
            + 2 * hidden * cfg.moe_shared_expert_intermediate_size * _BF16 // tp
            + 2 * hidden * _BF16  # pre-MoE and shortcut input norms
        )
        for index, kind in enumerate(cfg.layer_types):
            total += hidden * _BF16  # input norm
            total += gdp if kind in GDP_LAYER_KINDS else 0
            total += attention if kind in ATTENTION_LAYER_KINDS else 0
            total += mlp if kind in MLP_LAYER_KINDS else 0
            if kind in MOE_LAYER_KINDS:
                if self._mxfp8 and not self._is_excluded(f"{_LAYERS}.{index}.moe.experts"):
                    total += expert_weights + expert_weights // MXFP8_BLOCK_SIZE
                else:
                    total += expert_weights * _BF16
                # Mixer and MoE residual connections plus the shortcut read.
                total += moe_rest + 7 * streams * _FP32
            else:
                total += 3 * streams * _FP32
        return float(total)
