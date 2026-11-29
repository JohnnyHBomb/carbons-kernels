"""End-to-end SM 7.5 (Turing) LLM chatbot benchmark on HuggingFace Qwen3 (BF16 & FP8).

Compares stock PyTorch BF16/FP8 behavior on Turing GPUs (e.g. Tesla T4, TITAN RTX, RTX 8000)
against Carbon's Kernels stacks:
  - stock_bf16          : Unmodified HuggingFace Qwen3ForCausalLM (bfloat16, PyTorch SDPA)
  - carbon_bf16_lossless: bf16_tc prepacked linears + bf16_sdpa(flash) + fused RMSNorm/SwiGLU
  - carbon_bf16_sage    : bf16_tc prepacked linears + SageKVCache Split-KV + fused RMSNorm/SwiGLU
  - carbon_fp8_sage     : Zero-dequant native block-128 E4M3 fp8_tc + SageKVCache + fused prims
  - stock_fp8_dequant   : Stock transformers load of FP8 checkpoint on Turing (control)

Measures:
  1. Synthetic long-context prefill throughput (S = 512, 2048, 4096) & decode tok/s
  2. Real greedy chatbot generation on 6 viral community prompts (Pelican SVG, Spinning Hexagon,
     Voxel Pagoda Garden, Three.js Kart Racer, Self-Solving Rubik's Cube, 15-'e' Letter Count)
  3. Peak VRAM, live GPU telemetry (clock/power/temp), and saved HTML/text artifacts for inspection.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3ForCausalLM,
    Qwen3MLP,
    Qwen3RMSNorm,
    apply_rotary_pos_emb,
)


@dataclass(frozen=True)
class ChatPrompt:
    slug: str
    title: str
    prompt: str
    max_new_tokens: int
    expect_html: bool


VIRAL_X_PROMPTS: list[ChatPrompt] = [
    ChatPrompt(
        slug="letter_count",
        title="Letter count (chatbot trap, exact=15)",
        prompt=(
            'How many times does the letter e appear in this sentence: '
            '"The seven sleepy sheep were seen near the steep street."? '
            'Reply with the integer only.'
        ),
        max_new_tokens=64,
        expect_html=False,
    ),
    ChatPrompt(
        slug="pelican_svg",
        title="SVG pelican on a bicycle",
        prompt="Create a self-contained HTML file with a 2D SVG animation of a pelican riding a bicycle.",
        max_new_tokens=1024,
        expect_html=True,
    ),
    ChatPrompt(
        slug="spinning_hexagon",
        title="Ball in a spinning hexagon",
        prompt=(
            "Write an HTML page (single file, canvas + JS) that shows a ball bouncing inside a "
            "spinning hexagon. The ball should be affected by gravity and friction, and it must "
            "bounce off the rotating walls realistically."
        ),
        max_new_tokens=1024,
        expect_html=True,
    ),
    ChatPrompt(
        slug="voxel_pagoda",
        title="Voxel pagoda garden",
        prompt=(
            "Design and create a very creative, elaborate, and detailed voxel art scene of a "
            "pagoda in a beautiful garden with trees, including some cherry blossoms. Make the "
            "scene impressive and varied and use colorful voxels. Use whatever libraries to get "
            "this done but make sure I can paste it all into a single HTML file and open it in Chrome."
        ),
        max_new_tokens=1280,
        expect_html=True,
    ),
    ChatPrompt(
        slug="kart_racer",
        title="One-shot Three.js kart racer",
        prompt="Create a Mario Kart-style kart racing game in a single HTML file using Three.js.",
        max_new_tokens=1280,
        expect_html=True,
    ),
    ChatPrompt(
        slug="rubiks_cube",
        title="Self-solving Rubik's cube",
        prompt=(
            "Create a single HTML file that uses Three.js to visualize a Rubik's Cube with "
            "realistic lighting and interactive controls. The cube should be built from 27 cubies "
            "with standard Rubik's Cube coloring. Include buttons for standard moves "
            "(U, U', D, D', L, L', R, R', F, F', B, B') that animate a 90 degree rotation on the "
            "appropriate face. Also, implement a scramble function that performs a series of random "
            "moves (recording each move), and an automatic unscrambler that, every 500 ms, applies "
            "the inverse of the recorded moves until the cube is solved. The solved state should be "
            "determined by comparing each cubie's current world position and rotation with its "
            "originally stored 'solved' state (using a small tolerance). Use Three.js r128 and "
            "OrbitControls from a CDN. Provide the complete, self-contained HTML file."
        ),
        max_new_tokens=1536,
        expect_html=True,
    ),
]


def query_gpu_telemetry() -> dict[str, Any]:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={vis}",
                "--query-gpu=name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0],
            "sm_mhz": float(parts[1]),
            "mem_mhz": float(parts[2]),
            "power_w": float(parts[3]),
            "power_limit_w": float(parts[4]),
            "temp_c": float(parts[5]),
            "vram_used_mib": float(parts[6]),
            "vram_total_mib": float(parts[7]),
        }
    except Exception as exc:
        return {"error": str(exc)}


class CarbonBF16Linear(nn.Module):
    """Drop-in SM 7.5 prepacked BF16 Tensor Core linear (inference-only, 1x static VRAM)."""

    def __init__(self, weight_bf16: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        from carbons_kernels.bf16_tc import prepack_bf16_weight

        self.in_features = int(weight_bf16.shape[1])
        self.out_features = int(weight_bf16.shape[0])
        self.packed = prepack_bf16_weight(
            weight_bf16.contiguous(), mode="rowcol_cublas", include_bwd=False
        )
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.bfloat16).contiguous())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from carbons_kernels.bf16_tc import turing_bf16_gemm_prepacked_b

        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        y_2d = turing_bf16_gemm_prepacked_b(x_2d, self.packed, forward_nt=True, out_dtype="bf16")
        if self.bias is not None:
            y_2d = y_2d + self.bias
        return y_2d.reshape(*orig_shape[:-1], self.out_features)


class CarbonFP8Block128Linear(nn.Module):
    """Drop-in SM 7.5 native block-128 E4M3 FP8 Tensor Core linear (zero weight dequant)."""

    def __init__(
        self,
        weight_fp8: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(weight_fp8.shape[1])
        self.out_features = int(weight_fp8.shape[0])
        self.register_buffer("weight", weight_fp8.contiguous())
        self.register_buffer("weight_scale_inv", weight_scale_inv.to(torch.float32).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float32).contiguous())
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from carbons_kernels.fp8_tc import turing_fp8_block128_gemm

        return turing_fp8_block128_gemm(
            x,
            self.weight,
            scale_a=None,
            scale_b=self.weight_scale_inv,
            bias=self.bias,
            transpose_b=True,
            mode="auto",
            out_dtype="bf16",
        )


class CarbonRMSNorm(nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float) -> None:
        super().__init__()
        self.register_buffer("weight", weight.detach().to(torch.bfloat16).contiguous())
        self.variance_epsilon = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from carbons_kernels.bf16_sdpa import turing_bf16_rmsnorm

        orig_shape = x.shape
        y = turing_bf16_rmsnorm(x.reshape(-1, orig_shape[-1]), self.weight, eps=self.variance_epsilon)
        return y.reshape(orig_shape)


class CarbonSwiGLUMLP(nn.Module):
    def __init__(self, gate_proj: nn.Module, up_proj: nn.Module, down_proj: nn.Module) -> None:
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj
        self.down_proj = down_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from carbons_kernels.bf16_sdpa import turing_bf16_swiglu

        g = self.gate_proj(x)
        u = self.up_proj(x)
        act = turing_bf16_swiglu(g.reshape(-1, g.shape[-1]), u.reshape(-1, u.shape[-1])).reshape(g.shape)
        return self.down_proj(act)


class CarbonAttentionWrapper(nn.Module):
    """Drop-in Qwen3 attention using either bf16_sdpa(flash) or incremental SageKVCache."""

    def __init__(self, orig_attn: Qwen3Attention, mode: str, max_seq_len: int) -> None:
        super().__init__()
        self.layer_idx = orig_attn.layer_idx
        self.head_dim = orig_attn.head_dim
        self.scaling = orig_attn.scaling
        self.num_heads = orig_attn.config.num_attention_heads
        self.num_kv_heads = orig_attn.config.num_key_value_heads
        self.mode = mode  # "bf16_flash" or "sage_kvcache"
        self.max_seq_len = max_seq_len

        self.q_proj = orig_attn.q_proj
        self.k_proj = orig_attn.k_proj
        self.v_proj = orig_attn.v_proj
        self.o_proj = orig_attn.o_proj
        self.q_norm = orig_attn.q_norm
        self.k_norm = orig_attn.k_norm

        self._sage_cache = None
        self._bf16_k = None
        self._bf16_v = None
        self._seq_len = 0

    def reset_cache(self) -> None:
        self._sage_cache = None
        self._bf16_k = None
        self._bf16_v = None
        self._seq_len = 0

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        past_key_values: Any = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, None]:
        bsz, q_len, _ = hidden_states.shape
        hidden_shape = (bsz, q_len, -1, self.head_dim)

        q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2).contiguous()
        k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2).contiguous()
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2).contiguous()

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if self.mode == "sage_kvcache":
            from carbons_kernels.sage_sm75 import SageKVCache

            if self._sage_cache is None or self._sage_cache.batch_size != bsz:
                self._sage_cache = SageKVCache(
                    batch_size=bsz,
                    num_kv_heads=self.num_kv_heads,
                    max_seq_len=self.max_seq_len,
                    head_dim=self.head_dim,
                    device=q.device,
                    smooth_k=True,
                )
            out = self._sage_cache.attention(
                q,
                k_new=k,
                v_new=v,
                is_causal=(q_len > 1),
                sm_scale=self.scaling,
            )
            self._seq_len = self._sage_cache.seq_len
        else:
            from carbons_kernels.bf16_sdpa import turing_bf16_sdpa

            if self._bf16_k is None or self._bf16_k.shape[0] != bsz:
                self._bf16_k = torch.empty(
                    (bsz, self.num_kv_heads, self.max_seq_len, self.head_dim),
                    device=q.device,
                    dtype=torch.bfloat16,
                )
                self._bf16_v = torch.empty_like(self._bf16_k)
                self._seq_len = 0
            start = self._seq_len
            end = start + q_len
            self._bf16_k[:, :, start:end, :].copy_(k)
            self._bf16_v[:, :, start:end, :].copy_(v)
            self._seq_len = end
            k_all = self._bf16_k[:, :, :end, :]
            v_all = self._bf16_v[:, :, :end, :]
            out = turing_bf16_sdpa(
                q,
                k_all,
                v_all,
                is_causal=(q_len > 1),
                scale=self.scaling,
                mode="flash",
            )

        out = out.transpose(1, 2).reshape(bsz, q_len, -1).contiguous()
        out = self.o_proj(out)
        return out, None


def reset_carbon_caches(model: nn.Module) -> None:
    for mod in model.modules():
        if isinstance(mod, CarbonAttentionWrapper):
            mod.reset_cache()


def patch_bf16_qwen3(model: Qwen3ForCausalLM, attn_mode: str, max_seq_len: int) -> Qwen3ForCausalLM:
    """Convert loaded BF16 Qwen3ForCausalLM in-place to Carbon's Kernels (1x VRAM)."""
    for layer in model.model.layers:
        layer.input_layernorm = CarbonRMSNorm(layer.input_layernorm.weight, layer.input_layernorm.variance_epsilon)
        layer.post_attention_layernorm = CarbonRMSNorm(
            layer.post_attention_layernorm.weight, layer.post_attention_layernorm.variance_epsilon
        )
        attn = layer.self_attn
        attn.q_norm = CarbonRMSNorm(attn.q_norm.weight, attn.q_norm.variance_epsilon)
        attn.k_norm = CarbonRMSNorm(attn.k_norm.weight, attn.k_norm.variance_epsilon)
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            lin = getattr(attn, proj_name)
            setattr(attn, proj_name, CarbonBF16Linear(lin.weight.data, lin.bias))
            del lin
        layer.self_attn = CarbonAttentionWrapper(attn, mode=attn_mode, max_seq_len=max_seq_len)

        mlp = layer.mlp
        gate = CarbonBF16Linear(mlp.gate_proj.weight.data, mlp.gate_proj.bias)
        up = CarbonBF16Linear(mlp.up_proj.weight.data, mlp.up_proj.bias)
        down = CarbonBF16Linear(mlp.down_proj.weight.data, mlp.down_proj.bias)
        layer.mlp = CarbonSwiGLUMLP(gate, up, down)
        del mlp

    model.model.norm = CarbonRMSNorm(model.model.norm.weight, model.model.norm.variance_epsilon)
    model.lm_head = CarbonBF16Linear(model.lm_head.weight.data, getattr(model.lm_head, "bias", None))
    gc.collect()
    torch.cuda.empty_cache()
    return model


def load_fp8_qwen3_carbon(model_dir: Path, max_seq_len: int, device: torch.device) -> Qwen3ForCausalLM:
    """Load native block-128 E4M3 Qwen3-FP8 directly onto SM 7.5 with zero BF16 dequant."""
    cfg_dict = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg_dict.pop("quantization_config", None)
    cfg = AutoConfig.for_model(**cfg_dict)
    cfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)

    idx_path = model_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        weight_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
        shard_files = sorted(set(weight_map.values()))
    else:
        shard_files = ["model.safetensors"]
        weight_map = {}

    tensors: dict[str, torch.Tensor] = {}
    for sf in shard_files:
        with safe_open(str(model_dir / sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                tensors[k] = f.get_tensor(k)

    # Embeddings & final norm & lm_head
    model.model.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size, device=device, dtype=torch.bfloat16)
    model.model.embed_tokens.weight.data.copy_(tensors.pop("model.embed_tokens.weight").to(torch.bfloat16))
    model.model.norm = CarbonRMSNorm(tensors.pop("model.norm.weight").to(device=device), cfg.rms_norm_eps)
    lm_w = tensors.pop("lm_head.weight").to(device=device, dtype=torch.bfloat16)
    model.lm_head = CarbonBF16Linear(lm_w)
    del lm_w

    # Re-initialize rotary_emb on GPU
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    model.model.rotary_emb = Qwen3RotaryEmbedding(config=cfg, device=device)

    for i, layer in enumerate(model.model.layers):
        p = f"model.layers.{i}"
        layer.input_layernorm = CarbonRMSNorm(
            tensors.pop(f"{p}.input_layernorm.weight").to(device=device), cfg.rms_norm_eps
        )
        layer.post_attention_layernorm = CarbonRMSNorm(
            tensors.pop(f"{p}.post_attention_layernorm.weight").to(device=device), cfg.rms_norm_eps
        )

        attn = layer.self_attn
        attn.q_norm = CarbonRMSNorm(tensors.pop(f"{p}.self_attn.q_norm.weight").to(device=device), cfg.rms_norm_eps)
        attn.k_norm = CarbonRMSNorm(tensors.pop(f"{p}.self_attn.k_norm.weight").to(device=device), cfg.rms_norm_eps)
        for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            w = tensors.pop(f"{p}.self_attn.{proj_name}.weight").to(device=device)
            s_key = f"{p}.self_attn.{proj_name}.weight_scale_inv"
            if s_key in tensors:
                s = tensors.pop(s_key).to(device=device)
                setattr(attn, proj_name, CarbonFP8Block128Linear(w, s))
            else:
                setattr(attn, proj_name, CarbonBF16Linear(w.to(torch.bfloat16)))
        layer.self_attn = CarbonAttentionWrapper(attn, mode="sage_kvcache", max_seq_len=max_seq_len)

        mlp_mods = {}
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            w = tensors.pop(f"{p}.mlp.{proj_name}.weight").to(device=device)
            s_key = f"{p}.mlp.{proj_name}.weight_scale_inv"
            if s_key in tensors:
                s = tensors.pop(s_key).to(device=device)
                mlp_mods[proj_name] = CarbonFP8Block128Linear(w, s)
            else:
                mlp_mods[proj_name] = CarbonBF16Linear(w.to(torch.bfloat16))
        layer.mlp = CarbonSwiGLUMLP(mlp_mods["gate_proj"], mlp_mods["up_proj"], mlp_mods["down_proj"])

    if tensors:
        raise RuntimeError(f"Unconsumed safetensors keys: {list(tensors)[:10]}")
    model.eval()
    gc.collect()
    torch.cuda.empty_cache()
    return model


@torch.inference_mode()
def greedy_generate(
    model: Qwen3ForCausalLM,
    input_ids: torch.Tensor,
    eos_ids: set[int],
    max_new_tokens: int,
    use_carbon_cache: bool,
) -> tuple[list[int], float, float]:
    """Deterministic greedy decode measuring exact TTFT (prefill) and decode wall time."""
    if use_carbon_cache:
        reset_carbon_caches(model)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(input_ids=input_ids, use_cache=False)
        next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        torch.cuda.synchronize()
        ttft_s = time.perf_counter() - t0

        generated = [next_tok]
        if next_tok in eos_ids or max_new_tokens <= 1:
            return generated, ttft_s, 0.0

        cur_pos = int(input_ids.shape[1])
        tok_buf = torch.empty((1, 1), device=input_ids.device, dtype=torch.long)
        pos_buf = torch.empty((1, 1), device=input_ids.device, dtype=torch.long)
        t1 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            tok_buf.fill_(next_tok)
            pos_buf.fill_(cur_pos)
            out = model(input_ids=tok_buf, position_ids=pos_buf, use_cache=False)
            next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
            generated.append(next_tok)
            cur_pos += 1
            if next_tok in eos_ids:
                break
        torch.cuda.synchronize()
        decode_s = time.perf_counter() - t1
        return generated, ttft_s, decode_s

    # Stock transformers DynamicCache path
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(input_ids=input_ids, use_cache=True)
    past = out.past_key_values
    next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
    torch.cuda.synchronize()
    ttft_s = time.perf_counter() - t0

    generated = [next_tok]
    if next_tok in eos_ids or max_new_tokens <= 1:
        return generated, ttft_s, 0.0

    tok_buf = torch.empty((1, 1), device=input_ids.device, dtype=torch.long)
    t1 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        tok_buf.fill_(next_tok)
        out = model(input_ids=tok_buf, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        generated.append(next_tok)
        if next_tok in eos_ids:
            break
    torch.cuda.synchronize()
    decode_s = time.perf_counter() - t1
    return generated, ttft_s, decode_s


@torch.inference_mode()
def bench_prefill_lengths(
    model: Qwen3ForCausalLM,
    lengths: list[int],
    use_carbon_cache: bool,
    device: torch.device,
) -> list[dict[str, Any]]:
    rows = []
    for seq_len in lengths:
        ids = torch.randint(100, 10000, (1, seq_len), device=device, dtype=torch.long)
        # Warmup
        if use_carbon_cache:
            reset_carbon_caches(model)
            _ = model(input_ids=ids, use_cache=False)
        else:
            _ = model(input_ids=ids, use_cache=True)
        torch.cuda.synchronize()

        times = []
        for _ in range(3):
            if use_carbon_cache:
                reset_carbon_caches(model)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(input_ids=ids, use_cache=not use_carbon_cache)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        med = sorted(times)[1]
        rows.append(
            {
                "seq_len": seq_len,
                "median_ms": round(med * 1000.0, 2),
                "prefill_tok_s": round(seq_len / med, 2),
            }
        )
    return rows


def extract_html(text: str) -> str | None:
    m = re.search(r"```html\s*(.*?)```", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"(<!DOCTYPE html>.*?</html>)", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--stack",
        choices=["stock_bf16", "carbon_bf16_lossless", "carbon_bf16_sage", "carbon_fp8_sage"],
        required=True,
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-seq-len", type=int, default=4608)
    parser.add_argument("--prefill-lengths", default="512,2048,4096")
    parser.add_argument("--prompts", default="all", help="'all' or comma-separated slugs")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--decode-cap", type=int, default=0, help="Optional override for max_new_tokens")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_dir))
    eos_ids = set()
    if tokenizer.eos_token_id is not None:
        eos_ids.add(int(tokenizer.eos_token_id))
    cfg = AutoConfig.from_pretrained(str(args.model_dir))
    if isinstance(cfg.eos_token_id, list):
        eos_ids.update(int(x) for x in cfg.eos_token_id)
    elif cfg.eos_token_id is not None:
        eos_ids.add(int(cfg.eos_token_id))

    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    use_carbon_cache = args.stack != "stock_bf16"
    if args.stack == "carbon_fp8_sage":
        model = load_fp8_qwen3_carbon(args.model_dir, max_seq_len=args.max_seq_len, device=device)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(args.model_dir),
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(device)
        model.eval()
        if args.stack == "carbon_bf16_lossless":
            model = patch_bf16_qwen3(model, attn_mode="bf16_flash", max_seq_len=args.max_seq_len)
        elif args.stack == "carbon_bf16_sage":
            model = patch_bf16_qwen3(model, attn_mode="sage_kvcache", max_seq_len=args.max_seq_len)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0
    static_alloc_gib = torch.cuda.memory_allocated() / (1024**3)
    print(f"[loaded {args.stack}] {load_s:.1f}s | static_alloc={static_alloc_gib:.2f} GiB", flush=True)

    # 1. Prefill micro-benchmark
    prefill_lengths = [int(x) for x in args.prefill_lengths.split(",") if x.strip()]
    prefill_rows = bench_prefill_lengths(model, prefill_lengths, use_carbon_cache, device)
    for r in prefill_rows:
        print(f"  [prefill S={r['seq_len']}] {r['median_ms']:.2f} ms ({r['prefill_tok_s']:.1f} tok/s)", flush=True)

    # 2. Viral X prompts
    if args.prompts == "all":
        selected = VIRAL_X_PROMPTS
    else:
        wanted = {s.strip() for s in args.prompts.split(",") if s.strip()}
        selected = [p for p in VIRAL_X_PROMPTS if p.slug in wanted]

    prompt_results = []
    total_gen_tokens = 0
    total_decode_s = 0.0
    for p in selected:
        msgs = [{"role": "user", "content": p.prompt}]
        try:
            text_in = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=args.enable_thinking,
            )
        except TypeError:
            text_in = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        in_ids = tokenizer(text_in, return_tensors="pt").input_ids.to(device)
        cap = p.max_new_tokens if args.decode_cap <= 0 else args.decode_cap

        gen_ids, ttft_s, decode_s = greedy_generate(
            model, in_ids, eos_ids, max_new_tokens=cap, use_carbon_cache=use_carbon_cache
        )
        out_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        n_gen = len(gen_ids)
        dec_tokens = max(0, n_gen - 1)
        dec_tok_s = (dec_tokens / decode_s) if decode_s > 0 else 0.0
        total_gen_tokens += dec_tokens
        total_decode_s += decode_s

        (args.out_dir / f"{p.slug}.txt").write_text(out_text, encoding="utf-8")
        html = extract_html(out_text) if p.expect_html else None
        if html:
            (args.out_dir / f"{p.slug}.html").write_text(html, encoding="utf-8")

        extra: dict[str, Any] = {}
        if p.slug == "letter_count":
            extra["reply_stripped"] = out_text.strip()
            extra["exact_15"] = out_text.strip() == "15"
        elif p.expect_html:
            extra["html_extracted"] = html is not None
            extra["html_bytes"] = len(html.encode("utf-8")) if html else 0

        row = {
            "slug": p.slug,
            "prompt_tokens": int(in_ids.shape[1]),
            "generated_tokens": n_gen,
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "decode_s": round(decode_s, 3),
            "decode_tok_s": round(dec_tok_s, 2),
            **extra,
        }
        prompt_results.append(row)
        print(
            f"  [prompt {p.slug}] in={row['prompt_tokens']} out={n_gen} "
            f"ttft={row['ttft_ms']:.1f}ms decode={row['decode_tok_s']:.2f} tok/s {extra}",
            flush=True,
        )

    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024**3)
    peak_res_gib = torch.cuda.max_memory_reserved() / (1024**3)
    telem = query_gpu_telemetry()
    summary = {
        "model_dir": args.model_dir.name,
        "stack": args.stack,
        "enable_thinking": args.enable_thinking,
        "load_s": round(load_s, 2),
        "static_alloc_gib": round(static_alloc_gib, 3),
        "peak_alloc_gib": round(peak_alloc_gib, 3),
        "peak_reserved_gib": round(peak_res_gib, 3),
        "overall_decode_tok_s": round(total_gen_tokens / total_decode_s, 2) if total_decode_s > 0 else 0.0,
        "telemetry": telem,
        "prefill_bench": prefill_rows,
        "prompts": prompt_results,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
