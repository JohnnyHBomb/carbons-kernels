"""Run Thinking Machines' Inkling-2-Mini (NVFP4 + MXFP8 Looped MoE) natively on SM 7.5 Turing GPUs.

Keeps all 20 NVFP4 expert layers packed in 4-bit E2M1 + per-16 E4M3 scales (zero weight dequant,
executing directly on Turing Tensor Cores via `carbons_kernels.mxfp4_tc.turing_nvfp4_gemm`) and all
4 MXFP8 expert layers packed in 8-bit E4M3 + per-32 UE8M0 scales, while prepacking BF16 attention,
loop controller, and unembedding projections onto SM 7.5 `HMMA.1688.F32` (`carbons_kernels.bf16_tc`).

Supports both:
  - 2x 16 GB Turing split (`--devices cuda:0,cuda:1`): places all 12 looped core layers (layers 6..17,
    36 effective layer applications per token) on `cuda:0` with zero inter-GPU hops during looping,
    and layers 0..5 + 18..23 on `cuda:1` (~8.7 GiB + ~8.9 GiB VRAM).
  - Single 24+ GB Turing card (`--devices cuda:0`): runs the full 20 GB checkpoint on one GPU.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, DynamicCache, Inkling2LoopForCausalLM
from transformers.masking_utils import (
    create_causal_mask,
    create_recurrent_attention_mask,
    create_sliding_window_causal_mask,
)
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSoftcappedSwiGLU,
    get_relative_distance,
)


PROMPTS: list[tuple[str, str, int, bool]] = [
    (
        "letter_count",
        'How many times does the letter e appear in this sentence: '
        '"The seven sleepy sheep were seen near the steep street."? '
        'Reply with the integer only.',
        512,
        False,
    ),
    (
        "pelican_svg",
        "Create a self-contained HTML file with a 2D SVG animation of a pelican riding a bicycle.",
        2048,
        True,
    ),
    (
        "spinning_hexagon",
        "Write an HTML page (single file, canvas + JS) that shows a ball bouncing inside a "
        "spinning hexagon. The ball should be affected by gravity and friction, and it must "
        "bounce off the rotating walls realistically.",
        2048,
        True,
    ),
    (
        "voxel_pagoda",
        "Design and create a very creative, elaborate, and detailed voxel art scene of a "
        "pagoda in a beautiful garden with trees, including some cherry blossoms. Make the "
        "scene impressive and varied and use colorful voxels. Use whatever libraries to get "
        "this done but make sure I can paste it all into a single HTML file and open it in Chrome.",
        2560,
        True,
    ),
]


def query_all_gpu_telemetry() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        rows = []
        for line in out.splitlines():
            p = [x.strip() for x in line.split(",")]
            rows.append(
                {
                    "index": int(p[0]),
                    "name": p[1],
                    "sm_mhz": float(p[2]),
                    "mem_mhz": float(p[3]),
                    "power_w": float(p[4]),
                    "power_limit_w": float(p[5]),
                    "temp_c": float(p[6]),
                    "vram_used_mib": float(p[7]),
                    "vram_total_mib": float(p[8]),
                }
            )
        return rows
    except Exception as exc:
        return [{"error": str(exc)}]


class CarbonBF16Linear(nn.Module):
    """Inference-only prepacked SM 7.5 BF16 Tensor Core linear (`HMMA.1688.F32`)."""

    def __init__(self, weight_bf16: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        from carbons_kernels.bf16_tc import prepack_bf16_weight

        self.in_features = int(weight_bf16.shape[1])
        self.out_features = int(weight_bf16.shape[0])
        self.packed = prepack_bf16_weight(
            weight_bf16.to(torch.bfloat16).contiguous(), mode="rowcol_cublas", include_bwd=False
        )
        # Tiny 0-element dtype/device stub for HF modules that inspect `linear.weight.dtype`
        self.register_buffer("weight", torch.empty(0, device=weight_bf16.device, dtype=torch.bfloat16), persistent=False)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from carbons_kernels.bf16_tc import turing_bf16_gemm_prepacked_b

        orig_shape = x.shape
        orig_dtype = x.dtype
        x_2d = x.reshape(-1, orig_shape[-1])
        if x_2d.dtype != torch.bfloat16:
            x_2d = x_2d.to(torch.bfloat16)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        y_2d = turing_bf16_gemm_prepacked_b(x_2d, self.packed, forward_nt=True, out_dtype="bf16")
        if self.bias is not None:
            y_2d = y_2d + self.bias
        out = y_2d.reshape(*orig_shape[:-1], self.out_features)
        return out if out.dtype == orig_dtype else out.to(orig_dtype)


def _resolve_softcaps(act_fn: nn.Module, config: Any) -> tuple[float, float]:
    def _unwrap(val: Any, default: float) -> float:
        if val is None:
            return default
        if hasattr(val, "softcap"):
            val = val.softcap
        return float(val)

    gate_cap = _unwrap(getattr(act_fn, "gate_softcap", getattr(config, "mlp_gate_softcap", 4.0)), 4.0)
    up_cap = _unwrap(getattr(act_fn, "up_softcap", getattr(config, "mlp_up_softcap", 25.0)), 25.0)
    return gate_cap, up_cap


class CarbonNVFP4Experts(nn.Module):
    """Zero-copy NVFP4 MoE experts executed directly on SM 7.5 Tensor Cores (`mxfp4_tc`)."""

    def __init__(
        self,
        config: Any,
        w13_weight: torch.Tensor,
        w13_scale: torch.Tensor,
        w13_factor: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor,
        w2_factor: torch.Tensor,
        *,
        moe_backend: str = "fused",
        moe_mode: str = "auto",
    ) -> None:
        super().__init__()
        self.num_experts = int(config.n_routed_experts)
        self.act_fn = Inkling2LoopSoftcappedSwiGLU(config)
        self.gate_softcap, self.up_softcap = _resolve_softcaps(self.act_fn, config)
        self.moe_backend = moe_backend
        self.moe_mode = moe_mode
        self.register_buffer("w13_weight", w13_weight.contiguous())
        self.register_buffer("w13_scale", w13_scale.contiguous())
        self.register_buffer("w13_factor", w13_factor.detach().float().contiguous())
        self.w13_factor_list = [float(x) for x in self.w13_factor.cpu().tolist()]
        self.register_buffer("w2_weight", w2_weight.contiguous())
        self.register_buffer("w2_scale", w2_scale.contiguous())
        self.register_buffer("w2_factor", w2_factor.detach().float().contiguous())
        self.w2_factor_list = [float(x) for x in self.w2_factor.cpu().tolist()]

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        if self.moe_backend == "fused":
            from carbons_kernels.mxfp4_tc import turing_nvfp4_moe

            return turing_nvfp4_moe(
                hidden_states,
                self.w13_weight,
                self.w13_scale,
                self.w13_factor,
                self.w2_weight,
                self.w2_scale,
                self.w2_factor,
                top_k_index,
                top_k_weights,
                gate_up_layout="interleaved",
                activation="softcapped_swiglu",
                gate_softcap=self.gate_softcap,
                up_softcap=self.up_softcap,
                mode=self.moe_mode,
            )

        from carbons_kernels.mxfp4_tc import turing_nvfp4_gemm

        # Legacy eager loop path (kept for paired Pass #4 before/after A/B benchmarks)
        if hidden_states.shape[0] == 1:
            e_ids = top_k_index[0].tolist()
            e_ws = top_k_weights[0].to(torch.float32)
            acc = torch.zeros_like(hidden_states, dtype=torch.float32)
            for slot, e in enumerate(e_ids):
                if e == self.num_experts:
                    continue
                w13_out = turing_nvfp4_gemm(
                    hidden_states, self.w13_weight[e], self.w13_scale[e], self.w13_factor_list[e], mode="hmma", out_dtype="bf16"
                )
                h = self.act_fn(w13_out[..., 0::2], w13_out[..., 1::2])
                out = turing_nvfp4_gemm(
                    h, self.w2_weight[e], self.w2_scale[e], self.w2_factor_list[e], mode="hmma", out_dtype="fp32"
                )
                acc.add_(out * e_ws[slot])
            return acc.to(hidden_states.dtype)

        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()

        for e in expert_hit:
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur_x = hidden_states[token_idx]
            mode = "hmma" if cur_x.shape[0] <= 16 else "imma"
            # Raw checkpoint rows are interleaved [g0, u0, g1, u1, ...] so 0::2=gate, 1::2=up
            w13_out = turing_nvfp4_gemm(
                cur_x, self.w13_weight[e], self.w13_scale[e], self.w13_factor_list[e], mode=mode, out_dtype="bf16"
            )
            h = self.act_fn(w13_out[..., 0::2], w13_out[..., 1::2])
            out = turing_nvfp4_gemm(
                h, self.w2_weight[e], self.w2_scale[e], self.w2_factor_list[e], mode=mode, out_dtype="fp32"
            )
            out = out * top_k_weights[token_idx, top_k_pos, None].to(torch.float32)
            final_hidden_states.index_add_(0, token_idx, out)

        return final_hidden_states.to(hidden_states.dtype)


class CarbonMXFP8Experts(nn.Module):
    """Zero-copy OCP MXFP8 (E4M3 + per-32 UE8M0) MoE experts via Pass #4B `turing_mxfp8_moe`."""

    def __init__(
        self,
        config: Any,
        w13_weight: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_scale: torch.Tensor,
        *,
        moe_backend: str = "fused",
        moe_mode: str = "auto",
    ) -> None:
        super().__init__()
        self.num_experts = int(config.n_routed_experts)
        self.act_fn = Inkling2LoopSoftcappedSwiGLU(config)
        self.gate_softcap, self.up_softcap = _resolve_softcaps(self.act_fn, config)
        self.moe_backend = moe_backend
        self.moe_mode = moe_mode
        self.register_buffer("w13_weight", w13_weight.contiguous())
        self.register_buffer("w13_scale", w13_scale.contiguous())
        self.register_buffer("w2_weight", w2_weight.contiguous())
        self.register_buffer("w2_scale", w2_scale.contiguous())

    @staticmethod
    def _dequant_mxfp8_active_f16(w_fp8: torch.Tensor, scale_ue8m0: torch.Tensor) -> torch.Tensor:
        # Exact IEEE UE8M0 decoding: 2^(scale - 127) via bitshift into FP32 exponent
        raw = scale_ue8m0.to(torch.int32)
        s_f32 = (raw << 23).view(torch.float32)
        w_f32 = w_fp8.to(torch.float32).view(w_fp8.shape[0], scale_ue8m0.shape[1], 32)
        return (w_f32 * s_f32.unsqueeze(-1)).reshape(w_fp8.shape[0], w_fp8.shape[1]).to(torch.float16)

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        if self.moe_backend == "fused":
            from carbons_kernels.fp8_tc import turing_mxfp8_moe

            return turing_mxfp8_moe(
                hidden_states,
                self.w13_weight,
                self.w13_scale,
                self.w2_weight,
                self.w2_scale,
                top_k_index,
                top_k_weights,
                gate_up_layout="interleaved",
                activation="softcapped_swiglu",
                gate_softcap=self.gate_softcap,
                up_softcap=self.up_softcap,
                mode=self.moe_mode,
            )

        if hidden_states.shape[0] == 1:
            e_ids = top_k_index[0].tolist()
            e_ws = top_k_weights[0].to(torch.float32)
            cur_x = hidden_states.to(torch.float16)
            acc = torch.zeros_like(hidden_states, dtype=torch.float32)
            for slot, e in enumerate(e_ids):
                if e == self.num_experts:
                    continue
                w13_f16 = self._dequant_mxfp8_active_f16(self.w13_weight[e], self.w13_scale[e])
                w13_out = F.linear(cur_x, w13_f16).to(torch.bfloat16)
                h = self.act_fn(w13_out[..., 0::2], w13_out[..., 1::2]).to(torch.float16)
                w2_f16 = self._dequant_mxfp8_active_f16(self.w2_weight[e], self.w2_scale[e])
                out = F.linear(h, w2_f16).to(torch.float32)
                acc.add_(out * e_ws[slot])
            return acc.to(hidden_states.dtype)

        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()

        for e in expert_hit:
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur_x = hidden_states[token_idx].to(torch.float16)
            w13_f16 = self._dequant_mxfp8_active_f16(self.w13_weight[e], self.w13_scale[e])
            w13_out = F.linear(cur_x, w13_f16).to(torch.bfloat16)
            h = self.act_fn(w13_out[..., 0::2], w13_out[..., 1::2]).to(torch.float16)
            w2_f16 = self._dequant_mxfp8_active_f16(self.w2_weight[e], self.w2_scale[e])
            out = F.linear(h, w2_f16).to(torch.float32)
            out = out * top_k_weights[token_idx, top_k_pos, None].to(torch.float32)
            final_hidden_states.index_add_(0, token_idx, out)

        return final_hidden_states.to(hidden_states.dtype)


def rename_inkling2_llm_key(key: str) -> str | None:
    """Exact parity with transformers conversion_mapping.py for non-expert Inkling2LoopText keys."""
    if not key.startswith("model.llm."):
        return None
    if ".mlp.experts.w" in key:
        return None
    if key in ("model.llm.middle_cycle_cross_pass_queries", "model.llm.middle_cycle_cross_pass_kv_queries"):
        return None

    k = key
    if k.startswith("model.llm.unembed."):
        return "lm_head." + k[len("model.llm.unembed.") :]

    k = "model." + k[len("model.llm.") :]

    # Loop controller renames
    k = re.sub(r"controllers\.attn\.", "q_message_gate.", k)
    k = re.sub(r"controllers\.k\.", "k_message_gate.", k)
    k = re.sub(r"controllers\.v\.", "v_message_gate.", k)
    k = re.sub(r"controllers\.mlp\.", "mlp_message_gate.", k)
    k = re.sub(r"_message_gate\.down_weight", "_message_gate.down_proj.weight", k)
    k = re.sub(r"_message_gate\.gain_weight", "_message_gate.message_gate_proj.weight", k)
    k = re.sub(r"_message_gate\.forget_weight", "_message_gate.forget_gate_proj.weight", k)

    # Inkling2 text renames
    k = re.sub(r"embed\.weight", "embed_tokens.weight", k)
    k = re.sub(r"embed_norm\.", "embed_tokens.embed_norm.", k)
    k = re.sub(r"mlp\.gate\.bias", "mlp.gate.e_score_correction_bias", k)
    k = re.sub(r"\.attn\.", ".self_attn.", k)
    k = re.sub(r"self_attn\.wq_du", "self_attn.q_proj.linear", k)
    k = re.sub(r"self_attn\.wk_dv", "self_attn.k_proj.linear", k)
    k = re.sub(r"self_attn\.wv_dv", "self_attn.v_proj.linear", k)
    k = re.sub(r"self_attn\.k_sconv\.", "self_attn.k_proj.sconv.", k)
    k = re.sub(r"self_attn\.v_sconv\.", "self_attn.v_proj.sconv.", k)
    k = re.sub(r"self_attn\.rel_logits_proj\.", "self_attn.relative_position_bias.", k)
    k = re.sub(r"self_attn\.wr_du", "self_attn.relative_position_bias.linear", k)
    k = re.sub(r"self_attn\.q_l2_clip\.", "self_attn.q_proj.norm.", k)
    k = re.sub(r"self_attn\.rel_l2_clip\.", "self_attn.relative_position_bias.norm.", k)
    k = re.sub(r"self_attn\.wo_ud", "self_attn.o_proj.linear", k)
    k = re.sub(r"self_attn\.gate_attn", "self_attn.o_proj.gate_proj", k)
    k = re.sub(r"self_attn\.attn_sink_proj", "self_attn.sink_proj", k)
    k = re.sub(r"attn_sconv\.", "post_attention_convolution.", k)
    k = re.sub(r"mlp_sconv\.", "post_mlp_convolution.", k)
    k = re.sub(r"(convolution|sconv)\.weight(?!_)", r"\1.conv1d.weight", k)
    k = re.sub(r"(convolution|sconv)\.static_w", r"\1.static_weight", k)
    k = re.sub(r"(convolution|sconv)\.weight_proj", r"\1.weight_proj.weight", k)
    k = re.sub(r"mlp_norm", "post_attention_layernorm", k)
    k = re.sub(r"attn_norm", "input_layernorm", k)
    k = re.sub(r"(q|k|v)_input_norm", r"\1_input_layernorm", k)

    m = re.search(r"attn_res\.attn_queries\.(\d+)", k)
    if m:
        idx = int(m.group(1)) + 1
        k = re.sub(r"attn_res\.attn_queries\.\d+", f"layers.{idx}.attention_input.query", k)
    k = re.sub(r"attn_res\.mlp_queries\.(\d+)", r"layers.\1.mlp_input.query", k)
    k = re.sub(r"attn_res\.output_query", "final_input.query", k)
    return k


def _set_module_tensor(model: nn.Module, name: str, tensor: torch.Tensor) -> None:
    parts = name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    leaf = parts[-1]
    if leaf in parent._parameters:
        parent._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in parent._buffers:
        parent._buffers[leaf] = tensor
    else:
        raise KeyError(f"Unknown param/buffer {name}")


def _patch_bf16_linears_in_module(module: nn.Module) -> int:
    count = 0
    for child_name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and child.weight.dtype == torch.bfloat16:
            setattr(module, child_name, CarbonBF16Linear(child.weight.data, child.bias))
            del child
            count += 1
        else:
            count += _patch_bf16_linears_in_module(child)
    return count


def _move_tensor(t: torch.Tensor | None, dev: torch.device) -> torch.Tensor | None:
    if t is None:
        return None
    return t if t.device == dev else t.to(dev)


def install_multigpu_forward(text_model: nn.Module, layer_devices: list[torch.device], core_device: torch.device) -> None:
    """Replace Inkling2LoopTextModel.forward with exact loop-aware multi-GPU pipeline execution."""

    def multigpu_forward(
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Any,
    ) -> MoeModelOutputWithPast:
        if inputs_embeds is None:
            inputs_embeds = text_model.embed_tokens(input_ids.to(core_device))
        else:
            inputs_embeds = inputs_embeds.to(core_device)

        if use_cache and cache is None:
            cache = DynamicCache(config=text_model.config)

        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=core_device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)
        else:
            position_ids = position_ids.to(core_device)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": text_model.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": _move_tensor(attention_mask, core_device),
                "cache": cache,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
        relative_distance_mapping = {
            "full_attention": get_relative_distance(inputs_embeds, cache, is_sliding=False),
            "sliding_attention": get_relative_distance(inputs_embeds, cache, is_sliding=True),
        }

        loop_start = text_model.config.loop_layer_index_start
        loop_end = text_model.config.loop_layer_index_end
        num_loop_layers = loop_end - loop_start

        if cache is not None and len(cache.layers) == text_model.config.num_hidden_layers:
            loop_cache_layers = cache.layers[loop_start:loop_end]
            cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (text_model.config.loop_num_passes - 1)]

        # Cache per-device masks/position_ids once per step
        mask_cache: dict[torch.device, dict[str, Any]] = {}
        rel_cache: dict[torch.device, dict[str, Any]] = {}
        pos_cache: dict[torch.device, torch.Tensor] = {}

        def get_dev_aux(dev: torch.device):
            if dev not in pos_cache:
                pos_cache[dev] = _move_tensor(position_ids, dev)
                mask_cache[dev] = {k: _move_tensor(v, dev) for k, v in causal_mask_mapping.items()}
                rel_cache[dev] = {k: _move_tensor(v, dev) for k, v in relative_distance_mapping.items()}
            return mask_cache[dev], rel_cache[dev], pos_cache[dev]

        hidden_states = inputs_embeds
        block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

        def run_layer(idx: int, hs: torch.Tensor, bs: torch.Tensor, messages=None, cache_offset: int = 0):
            layer = text_model.layers[idx]
            dev = layer_devices[idx]
            hs = _move_tensor(hs, dev)
            bs = _move_tensor(bs, dev)
            masks, rels, pos = get_dev_aux(dev)
            if messages is None:
                new_hs = layer(
                    hs,
                    bs,
                    attention_mask=masks[layer.attention_type],
                    relative_distance=rels[layer.attention_type],
                    conv_mask=masks["linear_attention"],
                    cache=cache,
                    position_ids=pos,
                    **kwargs,
                )
            else:
                new_hs = layer(
                    hs,
                    bs,
                    _move_tensor(messages, dev),
                    attention_mask=masks[layer.attention_type],
                    relative_distance=rels[layer.attention_type],
                    conv_mask=masks["linear_attention"],
                    cache=cache,
                    cache_offset=cache_offset,
                    position_ids=pos,
                    **kwargs,
                )
            if layer.is_block_boundary:
                bs = torch.cat([bs, hs.unsqueeze(-2)], dim=-2)
            return new_hs, bs

        # 1. Pre-loop layers (0..loop_start-1)
        for i in range(0, loop_start):
            hidden_states, block_states = run_layer(i, hidden_states, block_states)

        pre_loop_hidden_states = _move_tensor(hidden_states, core_device)
        pre_loop_block_states = _move_tensor(block_states, core_device)
        num_pre_loop_blocks = pre_loop_block_states.shape[-2]

        # 2. First pass over loop layers (loop_start..loop_end-1) — all on core_device!
        hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states
        for i in range(loop_start, loop_end):
            hidden_states, block_states = run_layer(i, hidden_states, block_states)

        # 3. Remaining loop passes (1..num_passes-1) — 0 PCIe hops!
        for loop_idx in range(1, text_model.config.loop_num_passes):
            previous_block_states = _move_tensor(block_states[..., num_pre_loop_blocks + 1 :, :], core_device)
            previous_hidden_states = _move_tensor(hidden_states, core_device)
            hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states
            cache_offset = text_model.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
            for loop_layer_idx, i in enumerate(range(loop_start, loop_end)):
                messages = text_model.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)
                hidden_states, block_states = run_layer(
                    i, hidden_states, block_states, messages=messages, cache_offset=cache_offset
                )

        # 4. Post-loop layers (loop_end..num_layers-1)
        for i in range(loop_end, len(text_model.layers)):
            hidden_states, block_states = run_layer(i, hidden_states, block_states)

        # 5. Final residual + norm on core_device
        hidden_states = _move_tensor(hidden_states, core_device)
        block_states = _move_tensor(block_states, core_device)
        hidden_states = text_model.final_input(block_states, hidden_states)[0]
        hidden_states = text_model.norm(hidden_states).to(inputs_embeds.dtype)
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

    text_model.forward = multigpu_forward  # type: ignore[method-assign]


def load_inkling2_carbon(
    model_dir: Path,
    devices: list[torch.device],
    *,
    moe_backend: str = "fused",
    moe_mode: str = "auto",
) -> Inkling2LoopForCausalLM:
    cfg = AutoConfig.from_pretrained(str(model_dir))
    text_cfg = cfg.text_config
    text_cfg._attn_implementation = "eager"

    core_dev = devices[0]
    edge_dev = devices[1] if len(devices) > 1 else devices[0]
    loop_start = int(text_cfg.loop_layer_index_start)
    loop_end = int(text_cfg.loop_layer_index_end)
    layer_devices = [
        core_dev if (loop_start <= i < loop_end) else edge_dev for i in range(text_cfg.num_hidden_layers)
    ]

    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(text_cfg)

    expected_keys = {
        k for k in model.state_dict().keys() if not (".mlp.experts.gate_up_proj" in k or ".mlp.experts.down_proj" in k)
    }
    param_dtypes = {k: v.dtype for k, v in model.state_dict().items()}

    sf_path = model_dir / "model-00001-of-00001.safetensors"
    loaded_keys: set[str] = set()
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        all_keys = set(f.keys())

        # 1. Load & place non-expert parameters
        for src_k in sorted(all_keys):
            dst_k = rename_inkling2_llm_key(src_k)
            if dst_k is None:
                continue
            if dst_k not in expected_keys:
                raise KeyError(f"Unexpected mapped key {src_k} -> {dst_k}")
            t = f.get_tensor(src_k)
            if dst_k == "lm_head.weight":
                t = t[: text_cfg.unpadded_vocab_size].contiguous()
            # Target device — preserve safetensors' native BF16/FP32 dtype (only router & attn_res are FP32!)
            m_layer = re.match(r"model\.layers\.(\d+)\.", dst_k)
            dev = layer_devices[int(m_layer.group(1))] if m_layer else core_dev
            if any(x in dst_k for x in (".mlp.gate.", ".attention_input.query", ".mlp_input.query", "final_input.query")):
                t = t.to(torch.float32)
            _set_module_tensor(model, dst_k, t.to(dev))
            loaded_keys.add(dst_k)

        # 2. Merge middle_cycle_cross_pass_queries -> model.message_input.query
        q_main = f.get_tensor("model.llm.middle_cycle_cross_pass_queries")
        q_kv = f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries")
        # Inkling2LoopMergeMessageQueries exact order: [q, k, v, mlp]
        n_loop = loop_end - loop_start
        merged_q = torch.empty((n_loop, 4, text_cfg.hidden_size), dtype=q_main.dtype)
        q_main_2 = q_main.view(n_loop, 2, text_cfg.hidden_size)
        q_kv_2 = q_kv.view(n_loop, 2, text_cfg.hidden_size)
        merged_q[:, 0, :] = q_main_2[:, 0, :]
        merged_q[:, 1, :] = q_kv_2[:, 0, :]
        merged_q[:, 2, :] = q_kv_2[:, 1, :]
        merged_q[:, 3, :] = q_main_2[:, 1, :]
        _set_module_tensor(model, "model.message_input.query", merged_q.to(device=core_dev, dtype=torch.bfloat16))
        loaded_keys.add("model.message_input.query")

        missing = expected_keys - loaded_keys
        if missing:
            raise RuntimeError(f"Missing non-expert keys ({len(missing)}): {sorted(missing)[:10]}")

        # 3. Load NVFP4 (0..19) & MXFP8 (20..23) experts zero-copy directly onto target GPU!
        n_nvfp4 = 0
        n_mxfp8 = 0
        for i, layer in enumerate(model.model.layers):
            dev = layer_devices[i]
            prefix = f"model.llm.layers.{i}.mlp.experts"
            if f"{prefix}.w13_weight_amax" in all_keys:
                w13 = f.get_tensor(f"{prefix}.w13_weight").to(dev)
                s13 = f.get_tensor(f"{prefix}.w13_weight_scale").to(dev)
                f13 = (
                    f.get_tensor(f"{prefix}.w13_weight_amax").float()
                    / f.get_tensor(f"{prefix}.w13_weight_outer_scale_denominator").float()
                ).to(dev)
                w2 = f.get_tensor(f"{prefix}.w2_weight").to(dev)
                s2 = f.get_tensor(f"{prefix}.w2_weight_scale").to(dev)
                f2 = (
                    f.get_tensor(f"{prefix}.w2_weight_amax").float()
                    / f.get_tensor(f"{prefix}.w2_weight_outer_scale_denominator").float()
                ).to(dev)
                layer.mlp.experts = CarbonNVFP4Experts(
                    text_cfg, w13, s13, f13, w2, s2, f2, moe_backend=moe_backend, moe_mode=moe_mode
                )
                n_nvfp4 += 1
            else:
                w13 = f.get_tensor(f"{prefix}.w13_weight").to(dev)
                s13 = f.get_tensor(f"{prefix}.w13_weight_scale").to(dev)
                w2 = f.get_tensor(f"{prefix}.w2_weight").to(dev)
                s2 = f.get_tensor(f"{prefix}.w2_weight_scale").to(dev)
                layer.mlp.experts = CarbonMXFP8Experts(
                    text_cfg, w13, s13, w2, s2, moe_backend=moe_backend, moe_mode=moe_mode
                )
                n_mxfp8 += 1

    # 4. Prepack all BF16 nn.Linear layers (attention, controllers, lm_head) onto HMMA.1688.F32
    n_bf16_lin = _patch_bf16_linears_in_module(model)
    install_multigpu_forward(model.model, layer_devices, core_dev)
    model.eval()
    gc.collect()
    for d in devices:
        torch.cuda.empty_cache()
    ex0 = model.model.layers[0].mlp.experts
    print(
        f"[Inkling-2-Mini loaded] non_expert={len(loaded_keys)} nvfp4_layers={n_nvfp4} "
        f"mxfp8_layers={n_mxfp8} bf16_tc_linears={n_bf16_lin} moe_backend={moe_backend} "
        f"moe_mode={moe_mode} softcap=({ex0.gate_softcap},{ex0.up_softcap})",
        flush=True,
    )
    return model


@torch.inference_mode()
def verify_real_moe_parity(model: Inkling2LoopForCausalLM) -> dict[str, dict[str, float]]:
    """Verify Pass #4 fused grouped MoE against legacy per-expert loop on real checkpoint layers."""
    report: dict[str, dict[str, float]] = {}
    targets: list[tuple[str, nn.Module]] = []
    for idx, layer in enumerate(model.model.layers):
        exp = layer.mlp.experts
        if isinstance(exp, CarbonNVFP4Experts) and not any(k.startswith("nvfp4") for k, _ in targets):
            targets.append((f"nvfp4_layer{idx}", exp))
        elif isinstance(exp, CarbonMXFP8Experts) and not any(k.startswith("mxfp8") for k, _ in targets):
            targets.append((f"mxfp8_layer{idx}", exp))
        if len(targets) >= 2:
            break

    for name, exp in targets:
        dev = exp.w13_weight.device
        k_dim = int(exp.w2_weight.shape[1])
        prev_backend = exp.moe_backend
        res: dict[str, float] = {}
        for m in (1, 16):
            g = torch.Generator(device=dev).manual_seed(42 + m)
            x = torch.randn((m, k_dim), device=dev, dtype=torch.bfloat16, generator=g) * 0.5
            ids = torch.randint(0, exp.num_experts, (m, 8), device=dev, dtype=torch.int64, generator=g)
            wts = torch.softmax(torch.randn((m, 8), device=dev, dtype=torch.float32, generator=g), dim=-1)
            exp.moe_backend = "loop"
            y_ref = exp(x, ids, wts).float()
            exp.moe_backend = "fused"
            y_fused = exp(x, ids, wts).float()
            cos = float(F.cosine_similarity(y_ref.reshape(-1), y_fused.reshape(-1), dim=0).item())
            rel = float((y_ref - y_fused).norm().item() / max(y_ref.norm().item(), 1e-12))
            nf = int((~torch.isfinite(y_fused)).sum().item())
            res[f"m{m}_cos"] = round(cos, 7)
            res[f"m{m}_rel_frob"] = round(rel, 6)
            res[f"m{m}_nonfinite"] = nf
        exp.moe_backend = prev_backend
        report[name] = res
        print(f"  [moe_parity {name}] {res}", flush=True)
    return report


def extract_html(text: str) -> str | None:
    m = re.search(r"```html\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"(<!DOCTYPE html>.*?</html>)", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    return None


@torch.inference_mode()
def greedy_generate(
    model: Inkling2LoopForCausalLM,
    input_ids: torch.Tensor,
    eos_ids: set[int],
    max_new_tokens: int,
) -> tuple[list[int], float, float]:
    dev0 = input_ids.device
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)
    t0 = time.perf_counter()
    out = model(input_ids=input_ids, use_cache=True)
    cache = out.cache
    next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)
    ttft_s = time.perf_counter() - t0

    generated = [next_tok]
    if next_tok in eos_ids or max_new_tokens <= 1:
        return generated, ttft_s, 0.0

    tok_buf = torch.empty((1, 1), device=dev0, dtype=torch.long)
    t1 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        tok_buf.fill_(next_tok)
        out = model(input_ids=tok_buf, cache=cache, use_cache=True)
        cache = out.cache
        next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        generated.append(next_tok)
        if next_tok in eos_ids:
            break
    for i in range(torch.cuda.device_count()):
        torch.cuda.synchronize(i)
    decode_s = time.perf_counter() - t1
    return generated, ttft_s, decode_s


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--devices", default="cuda:0,cuda:1")
    parser.add_argument("--prompts", default="all")
    parser.add_argument("--decode-cap", type=int, default=0)
    parser.add_argument("--reasoning-effort", default="low", help="none|minimal|low|medium|high|xhigh")
    parser.add_argument("--moe-backend", choices=("fused", "loop"), default="fused")
    parser.add_argument("--moe-mode", default="auto", help="auto|gemv|hmma|imma|decode|prefill")
    parser.add_argument("--verify-moe-parity", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    devices = [torch.device(d.strip()) for d in args.devices.split(",") if d.strip()]
    for d in devices:
        _ = torch.empty(0, device=d)
        torch.cuda.reset_peak_memory_stats(d)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    model = load_inkling2_carbon(
        args.model_dir, devices, moe_backend=args.moe_backend, moe_mode=args.moe_mode
    )
    load_s = time.perf_counter() - t0
    parity_report = verify_real_moe_parity(model) if args.verify_moe_parity else None

    cfg = AutoConfig.from_pretrained(str(args.model_dir))
    eos_ids = {int(cfg.eos_token_id)} if isinstance(cfg.eos_token_id, int) else {int(x) for x in cfg.eos_token_id}
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))

    per_gpu_static = {
        str(d): round(torch.cuda.memory_allocated(d) / (1024**3), 3) for d in devices
    }
    print(f"[load_s={load_s:.2f}s] static_alloc_gib={per_gpu_static}", flush=True)

    wanted = None if args.prompts == "all" else {s.strip() for s in args.prompts.split(",") if s.strip()}
    selected = [p for p in PROMPTS if wanted is None or p[0] in wanted]

    results = []
    tot_dec_toks = 0
    tot_dec_s = 0.0
    for slug, prompt_text, default_cap, expect_html in selected:
        msgs = [{"role": "user", "content": prompt_text}]
        text_in = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            reasoning_effort=args.reasoning_effort,
        )
        in_ids = tokenizer(text_in, return_tensors="pt").input_ids.to(devices[0])
        cap = default_cap if args.decode_cap <= 0 else args.decode_cap
        gen_ids, ttft_s, dec_s = greedy_generate(model, in_ids, eos_ids, cap)
        out_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        n_gen = len(gen_ids)
        dec_toks = max(0, n_gen - 1)
        tok_s = (dec_toks / dec_s) if dec_s > 0 else 0.0
        tot_dec_toks += dec_toks
        tot_dec_s += dec_s

        (args.out_dir / f"{slug}.txt").write_text(out_text, encoding="utf-8")
        html = extract_html(out_text) if expect_html else None
        if html:
            (args.out_dir / f"{slug}.html").write_text(html, encoding="utf-8")

        extra: dict[str, Any] = {}
        if slug == "letter_count":
            extra["reply_tail"] = out_text.strip()[-200:]
        elif expect_html:
            extra["html_extracted"] = html is not None
            extra["html_bytes"] = len(html.encode("utf-8")) if html else 0

        row = {
            "slug": slug,
            "prompt_tokens": int(in_ids.shape[1]),
            "generated_tokens": n_gen,
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "decode_s": round(dec_s, 3),
            "decode_tok_s": round(tok_s, 2),
            **extra,
        }
        results.append(row)
        print(
            f"  [Inkling-2-Mini {slug}] in={row['prompt_tokens']} out={n_gen} "
            f"ttft={row['ttft_ms']:.1f}ms decode={row['decode_tok_s']:.2f} tok/s {extra}",
            flush=True,
        )

    per_gpu_peak = {
        str(d): round(torch.cuda.max_memory_allocated(d) / (1024**3), 3) for d in devices
    }
    summary = {
        "model": args.model_dir.name,
        "devices": [str(d) for d in devices],
        "moe_backend": args.moe_backend,
        "moe_mode": args.moe_mode,
        "moe_parity": parity_report,
        "load_s": round(load_s, 2),
        "static_alloc_gib": per_gpu_static,
        "peak_alloc_gib": per_gpu_peak,
        "overall_decode_tok_s": round(tot_dec_toks / tot_dec_s, 2) if tot_dec_s > 0 else 0.0,
        "telemetry": query_all_gpu_telemetry(),
        "prompts": results,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
