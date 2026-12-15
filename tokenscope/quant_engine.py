"""
TokenScope Deterministic Exact-INT8 Transformer Engine (TS02 Spec).

Key properties:
  1. Associative exact int8 x int8 -> int32 matrix multiplication:
     - Decode / small batch (M <= 16): vectorized int4 __dp4a GEMV/GEMM + Q22 shift + bias
     - Prefill / large batch (M > 16): NVIDIA INT8 Tensor Cores (torch._int_mm) + fused Q22 epilogue
     - 0-bit identical across B=1, B=8, B=32, single-pass prefill, and pure-integer CPU reference.
  2. Exact Q14 residual stream + Q22 weight scales + platform-independent canonical 65,536-entry
     integer LUTs + exact Q14 integer RoPE + exact 14-bit Flash-Style O(S) integer attention.
  3. CUDA-Graph captured batched decode with preallocated ExactKVCache (zero per-token Python/KV allocs).
  4. Zero-runtime-cost SmoothQuant folding support via tokenscope.smoothquant.
  5. Deterministic T=0 (greedy) and T>0 (SHA-256 counter PRNG + exact integer top_p CDF) sampling.
"""
import hashlib
import math
import struct
import numpy as np
import torch

from tokenscope.canonical_luts import (
    Q_BITS,
    Q_SCALE,
    LUT_SIZE,
    build_canonical_luts_numpy,
    build_canonical_rope_numpy,
)
from tokenscope.cuda_exact_ops import (
    launch_embed_lookup,
    launch_exact_flash_attn,
    launch_exact_flash_attn_prefill_q4,
    launch_exact_linear_from_i8,
    launch_fused_quant_act,
    launch_fused_rmsnorm_quant,
    launch_qkv_rope_kvcache,
    launch_swiglu_quant,
)

from tokenscope.weight_quantization import SHIFT_W, quantize_rows


def build_public_luts(device="cuda"):
    """Load platform-independent canonical 65,536-entry integer LUTs (pinned SHA-256)."""
    luts_np = build_canonical_luts_numpy()
    return {
        k: torch.tensor(v, device=device, dtype=torch.int32)
        for k, v in luts_np.items()
    }


def build_rope_tables_q14(max_pos: int, head_dim: int, theta: float, device="cuda"):
    """Build platform-independent Q14 RoPE cos/sin tables via 40-digit Decimal."""
    cos_np, sin_np = build_canonical_rope_numpy(max_pos, head_dim, f"{theta:.1f}")
    return (
        torch.tensor(cos_np, device=device, dtype=torch.int32),
        torch.tensor(sin_np, device=device, dtype=torch.int32),
    )


def exact_int8_mm(A_i8: torch.Tensor, W_i8: torch.Tensor) -> torch.Tensor:
    """Exact associative int8 x int8 -> int32 matmul via NVIDIA INT8 Tensor Cores (torch._int_mm)."""
    M, K = A_i8.shape
    N, K2 = W_i8.shape
    assert K == K2 and A_i8.dtype == torch.int8 and W_i8.dtype == torch.int8
    M_pad = max(32, ((M + 15) // 16) * 16)
    K_pad = ((K + 15) // 16) * 16
    N_pad = ((N + 15) // 16) * 16

    if M_pad != M or K_pad != K:
        A_p = torch.zeros((M_pad, K_pad), device=A_i8.device, dtype=torch.int8)
        A_p[:M, :K] = A_i8
    else:
        A_p = A_i8.contiguous()

    if N_pad != N or K_pad != K:
        W_p = torch.zeros((N_pad, K_pad), device=W_i8.device, dtype=torch.int8)
        W_p[:N, :K] = W_i8
    else:
        W_p = W_i8.contiguous()

    Y_p = torch._int_mm(A_p, W_p.t())
    return Y_p[:M, :N].contiguous()


def quantize_weight_per_channel(w_tensor: torch.Tensor, chunk_rows: int = 32768, *, model_type="qwen2"):
    """Bound host memory during conversion of vocabulary-sized projections."""
    rows = w_tensor.shape[0]
    weights = torch.empty_like(w_tensor, dtype=torch.int8, memory_format=torch.contiguous_format)
    scales = torch.empty(rows, device=w_tensor.device, dtype=torch.int32)
    for start in range(0, rows, chunk_rows):
        part = slice(start, start + chunk_rows)
        source = w_tensor[part].detach().cpu()
        if source.dtype == torch.bfloat16:
            source = source.float()
        w, mw = quantize_rows(source.numpy(), model_type=model_type)
        weights[part].copy_(torch.from_numpy(w))
        scales[part].copy_(torch.from_numpy(mw))
    return weights, scales


def quantize_act_per_token_q14(x_q14: torch.Tensor):
    if x_q14.is_cuda:
        M, D = x_q14.shape
        x_i8 = torch.empty((M, D), device=x_q14.device, dtype=torch.int8)
        step = torch.empty((M,), device=x_q14.device, dtype=torch.int32)
        launch_fused_quant_act(x_q14.contiguous(), x_i8, step)
        return x_i8, step
    amax = x_q14.abs().amax(dim=1, keepdim=True)
    step = torch.clamp((amax + 126) // 127, min=1)
    half = step // 2
    num = torch.where(x_q14 >= 0, x_q14 + half, x_q14 - half)
    q = torch.div(num, step, rounding_mode="trunc").clamp(-127, 127).to(torch.int8)
    return q.contiguous(), step.squeeze(1).to(torch.int32).contiguous()


def exact_linear_q14(x_q14: torch.Tensor, W_i8: torch.Tensor, mult_w_q22: torch.Tensor, bias_q14: torch.Tensor = None, trace=None, name=None):
    """Exact deterministic linear layer matching both decode and prefill bit-for-bit."""
    x_i8, step_x = quantize_act_per_token_q14(x_q14)
    M = x_i8.shape[0]
    N = W_i8.shape[0]

    if trace is None and x_q14.is_cuda:
        y_q14 = torch.empty((M, N), device=x_q14.device, dtype=torch.int32)
        return launch_exact_linear_from_i8(x_i8, step_x, W_i8, mult_w_q22, bias_q14, y_q14)

    y_i32 = exact_int8_mm(x_i8, W_i8)
    prod = y_i32.to(torch.int64) * step_x.to(torch.int64).unsqueeze(1) * mult_w_q22.to(torch.int64).unsqueeze(0)
    y_q14 = ((prod + (1 << (SHIFT_W - 1))) >> SHIFT_W).to(torch.int32)
    if bias_q14 is not None:
        y_q14 = y_q14 + bias_q14.unsqueeze(0)
    if trace is not None and name is not None:
        trace[name] = {"x_i8": x_i8, "step_x": step_x, "y_i32": y_i32, "y_q14": y_q14}
    return y_q14


def exact_rmsnorm_q14(x_q14: torch.Tensor, gamma_q14: torch.Tensor, lut_inv_rms: torch.Tensor, trace=None, name=None):
    M, D = x_q14.shape
    out_q14 = torch.empty((M, D), device=x_q14.device, dtype=torch.int32)
    out_i8 = torch.empty((M, D), device=x_q14.device, dtype=torch.int8)
    out_step = torch.empty((M,), device=x_q14.device, dtype=torch.int32)
    launch_fused_rmsnorm_quant(x_q14.contiguous(), None, gamma_q14, lut_inv_rms, out_q14, out_i8, out_step)
    if trace is not None and name is not None:
        x_q12 = (x_q14 >> 2).to(torch.int64)
        ms = torch.clamp((x_q12 * x_q12).sum(dim=1) // D, min=1).cpu().tolist()
        idx_list = []
        for v in ms:
            e = int(v).bit_length() - 1
            e_even = e & ~1
            sh = e_even - 14
            mant = (int(v) >> sh) if sh >= 0 else (int(v) << (-sh))
            idx_list.append(max(1, min(65535, mant)))
        trace[name] = {"idx_u16": torch.tensor(idx_list, device=x_q14.device, dtype=torch.int32), "out_q14": out_q14}
    return out_q14


def sample_deterministic_i32(
    logits_row_q14: torch.Tensor,
    lut_exp_q14: torch.Tensor,
    client_seed: bytes,
    step_idx: int,
    temp_q10: int = 0,
    top_p_q14: int = 16384,
) -> int:
    """
    Deterministic token sampling for greedy (temp_q10 == 0) and seeded non-greedy decoding:
      - temp_q10 == 0: exact argmax (lowest token ID breaks ties deterministically).
      - temp_q10 > 0: exact integer exp_q14 weights, optional integer top_p_q14 nucleus
        filtering (16384 == 1.0), SHA-256(b"TS01-SAMPLE:" || client_seed || u32_le(step_idx))
        counter PRNG, and exact integer CDF selection.
    """
    if temp_q10 <= 0:
        return int(torch.argmax(logits_row_q14).item())
    logits_i64 = logits_row_q14.to(torch.int64)
    max_l = logits_i64.amax()
    diff_q12 = torch.clamp(((max_l - logits_i64) * 256) // int(temp_q10), 0, LUT_SIZE - 1)
    weights = lut_exp_q14[diff_q12].to(torch.int64)
    total = int(weights.sum().item())
    if total <= 0:
        return int(torch.argmax(logits_row_q14).item())

    if 0 < top_p_q14 < Q_SCALE:
        sorted_w, sorted_idx = torch.sort(weights, descending=True, stable=True)
        cum_w = torch.cumsum(sorted_w, dim=0)
        threshold = (total * int(top_p_q14) + Q_SCALE - 1) // Q_SCALE
        k = int(torch.searchsorted(cum_w, threshold, right=False).item()) + 1
        k = max(1, min(k, int(sorted_w.numel())))
        keep_w = sorted_w[:k]
        keep_idx = sorted_idx[:k]
        keep_total = int(keep_w.sum().item())
        h = hashlib.sha256(b"TS01-SAMPLE:" + client_seed + struct.pack("<I", step_idx)).digest()
        u64 = struct.unpack("<Q", h[:8])[0]
        target = int(u64 % keep_total)
        cdf = torch.cumsum(keep_w, dim=0)
        pos = int(torch.searchsorted(cdf, target, right=True).item())
        pos = min(pos, k - 1)
        return int(keep_idx[pos].item())

    h = hashlib.sha256(b"TS01-SAMPLE:" + client_seed + struct.pack("<I", step_idx)).digest()
    u64 = struct.unpack("<Q", h[:8])[0]
    target = int(u64 % total)
    cdf = torch.cumsum(weights, dim=0)
    idx = int(torch.searchsorted(cdf, target, right=True).item())
    return min(idx, int(logits_row_q14.numel()) - 1)


class ExactKVCache:
    """
    Preallocated static exact-INT8/Q14 KV cache for batched CUDA-Graph decoding.
    Stores (k_i8, k_step, v_q14) per layer with zero per-token reallocations.
    """
    def __init__(self, n_layers: int, batch_size: int, max_seq_len: int, H_kv: int, hd: int, device="cuda"):
        self.n_layers = n_layers
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.H_kv = H_kv
        self.hd = hd
        self.device = device
        self.k_i8 = [torch.empty((batch_size, max_seq_len, H_kv, hd), device=device, dtype=torch.int8) for _ in range(n_layers)]
        self.k_step = [torch.ones((batch_size, max_seq_len, H_kv), device=device, dtype=torch.int32) for _ in range(n_layers)]
        self.v_q14 = [torch.empty((batch_size, max_seq_len, H_kv, hd), device=device, dtype=torch.int32) for _ in range(n_layers)]


class _DecodeGraphState:
    """Captured CUDA Graph and static scratch buffers for a fixed (batch_size, kv_cache)."""
    def __init__(self, model, kv_cache: ExactKVCache):
        B = kv_cache.batch_size
        dev = model.device
        self.B = B
        self.kv_cache = kv_cache
        self.tok_in = torch.zeros((B,), device=dev, dtype=torch.int32)
        self.pos_in = torch.zeros((B,), device=dev, dtype=torch.int32)
        self.seq_in = torch.arange(B, device=dev, dtype=torch.int32)

        self.h_q14 = torch.empty((B, model.D), device=dev, dtype=torch.int32)
        self.norm_q14 = torch.empty((B, model.D), device=dev, dtype=torch.int32)
        self.x_i8 = torch.empty((B, model.D), device=dev, dtype=torch.int8)
        self.x_step = torch.empty((B,), device=dev, dtype=torch.int32)
        self.qkv_q14 = torch.empty((B, model.D + 2 * model.D_kv), device=dev, dtype=torch.int32)
        self.q_i8 = torch.empty((B, model.H, model.hd), device=dev, dtype=torch.int8)
        self.q_step = torch.empty((B, model.H), device=dev, dtype=torch.int32)
        self.attn_q14 = torch.empty((B, model.H, model.hd), device=dev, dtype=torch.int32)
        self.o_q14 = torch.empty((B, model.D), device=dev, dtype=torch.int32)
        self.gate_up_q14 = torch.empty((B, 2 * model.D_ffn), device=dev, dtype=torch.int32)
        self.swiglu_q14 = torch.empty((B, model.D_ffn), device=dev, dtype=torch.int32)
        self.swiglu_i8 = torch.empty((B, model.D_ffn), device=dev, dtype=torch.int8)
        self.swiglu_step = torch.empty((B,), device=dev, dtype=torch.int32)
        self.down_q14 = torch.empty((B, model.D), device=dev, dtype=torch.int32)
        self.logits_q14 = torch.empty((B, model.vocab_size), device=dev, dtype=torch.int32)

        # Save and restore position-0 KV entries so lazy graph capture never clobbers a prefilled cache
        saved_k_i8 = [t[:, 0].clone() for t in kv_cache.k_i8]
        saved_k_step = [t[:, 0].clone() for t in kv_cache.k_step]
        saved_v_q14 = [t[:, 0].clone() for t in kv_cache.v_q14]
        torch.cuda.synchronize(dev)

        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._run_ops(model)
        torch.cuda.synchronize(dev)

        with torch.cuda.graph(self.graph, stream=stream):
            self._run_ops(model)
        torch.cuda.synchronize(dev)

        for l_idx in range(len(saved_k_i8)):
            kv_cache.k_i8[l_idx][:, 0].copy_(saved_k_i8[l_idx])
            kv_cache.k_step[l_idx][:, 0].copy_(saved_k_step[l_idx])
            kv_cache.v_q14[l_idx][:, 0].copy_(saved_v_q14[l_idx])
        torch.cuda.synchronize(dev)

    def _run_ops(self, model):
        kv = self.kv_cache
        launch_embed_lookup(model.embed_q14, self.tok_in, self.h_q14)
        for l_idx, ld in enumerate(model.layers):
            add_prev = None if l_idx == 0 else self.down_q14
            launch_fused_rmsnorm_quant(
                self.h_q14, add_prev, ld["in_ln_gamma"], model.luts["inv_rms_q14"],
                self.norm_q14, self.x_i8, self.x_step,
            )
            launch_exact_linear_from_i8(
                self.x_i8, self.x_step, ld["qkv_w"], ld["qkv_mw"], ld["qkv_b"], self.qkv_q14
            )
            launch_qkv_rope_kvcache(
                self.qkv_q14, model.cos_q14, model.sin_q14, self.pos_in, self.seq_in,
                self.q_i8, self.q_step, kv.k_i8[l_idx], kv.k_step[l_idx], kv.v_q14[l_idx],
                model.H, model.H_kv, model.hd,
            )
            launch_exact_flash_attn(
                self.q_i8, self.q_step, kv.k_i8[l_idx], kv.k_step[l_idx], kv.v_q14[l_idx],
                self.pos_in, self.seq_in, model.luts["exp_q14"], self.attn_q14,
                model.H, model.H_kv, model.hd, model.inv_sqrt_hd_q14,
            )
            launch_fused_quant_act(self.attn_q14.view(self.B, model.D), self.x_i8, self.x_step)
            launch_exact_linear_from_i8(
                self.x_i8, self.x_step, ld["o_proj_w"], ld["o_proj_mw"], ld["o_proj_b"], self.o_q14
            )
            launch_fused_rmsnorm_quant(
                self.h_q14, self.o_q14, ld["post_ln_gamma"], model.luts["inv_rms_q14"],
                self.norm_q14, self.x_i8, self.x_step,
            )
            launch_exact_linear_from_i8(
                self.x_i8, self.x_step, ld["gate_up_w"], ld["gate_up_mw"], ld["gate_up_b"], self.gate_up_q14
            )
            launch_swiglu_quant(
                self.gate_up_q14, model.luts["silu_q9"], self.swiglu_q14,
                self.swiglu_i8, self.swiglu_step, model.D_ffn,
            )
            launch_exact_linear_from_i8(
                self.swiglu_i8, self.swiglu_step, ld["down_proj_w"], ld["down_proj_mw"], ld["down_proj_b"], self.down_q14
            )

        launch_fused_rmsnorm_quant(
            self.h_q14, self.down_q14, model.final_ln_gamma, model.luts["inv_rms_q14"],
            self.norm_q14, self.x_i8, self.x_step,
        )
        launch_exact_linear_from_i8(
            self.x_i8, self.x_step, model.lm_head_w, model.lm_head_mw, None, self.logits_q14
        )


class ExactInt8QwenModel:
    """
    Deterministic exact-INT8 Qwen2.5 Transformer (TS02) with full parameter commitment,
    batched CUDA-Graph decode, O(S) exact 14-bit Flash-style integer attention, and
    0-bit identical single-pass causal prefill replay.
    """
    def __init__(self, hf_model, max_seq_len=2048, device="cuda"):
        self.device = device
        self.max_seq_len = max_seq_len
        cfg = hf_model.config
        model_type = getattr(cfg, "model_type", "qwen2")
        self.model_id = getattr(cfg, "_name_or_path", "unknown")
        self.n_layers = cfg.num_hidden_layers
        self.D = cfg.hidden_size
        self.D_ffn = cfg.intermediate_size
        self.H = cfg.num_attention_heads
        self.H_kv = cfg.num_key_value_heads
        self.hd = self.D // self.H
        self.D_kv = self.H_kv * self.hd
        self.gqa = self.H // self.H_kv
        self.vocab_size = cfg.vocab_size
        self.rope_theta = float(getattr(cfg, "rope_theta", 1000000.0))
        self.inv_sqrt_hd_q14 = int(round((1.0 / math.sqrt(self.hd)) * Q_SCALE))

        self.luts = build_public_luts(device=device)
        self.cos_q14, self.sin_q14 = build_rope_tables_q14(max_seq_len, self.hd, self.rope_theta, device=device)

        emb_w = hf_model.model.embed_tokens.weight.detach()
        self.embed_q14 = torch.round(emb_w.float() * Q_SCALE).to(torch.int32).to(device).contiguous()
        del emb_w
        hf_model.model.embed_tokens.weight = None
        torch.cuda.empty_cache()

        self.layers = []
        hasher = hashlib.sha256()
        hasher.update(
            f"TS02:{self.n_layers}:{self.D}:{self.D_ffn}:{self.H}:{self.H_kv}:{self.vocab_size}:{SHIFT_W}:{self.rope_theta:.1f}".encode()
        )
        for k in ("inv_rms_q14", "silu_q9", "exp_q14", "id_u16"):
            hasher.update(self.luts[k].cpu().numpy().tobytes())
        rope_prefix = min(1024, max_seq_len)
        hasher.update(self.cos_q14[:rope_prefix].cpu().numpy().tobytes())
        hasher.update(self.sin_q14[:rope_prefix].cpu().numpy().tobytes())
        hasher.update(self.embed_q14.cpu().numpy().tobytes())

        for l_idx in range(self.n_layers):
            blk = hf_model.model.layers[l_idx]
            ld = {}

            in_g = blk.input_layernorm.weight.detach().float()
            post_g = blk.post_attention_layernorm.weight.detach().float()
            ld["in_ln_gamma"] = torch.round(in_g * Q_SCALE).to(torch.int32).to(device).contiguous()
            ld["post_ln_gamma"] = torch.round(post_g * Q_SCALE).to(torch.int32).to(device).contiguous()
            hasher.update(ld["in_ln_gamma"].cpu().numpy().tobytes())
            hasher.update(ld["post_ln_gamma"].cpu().numpy().tobytes())

            for pname, mod in [
                ("q_proj", blk.self_attn.q_proj),
                ("k_proj", blk.self_attn.k_proj),
                ("v_proj", blk.self_attn.v_proj),
                ("o_proj", blk.self_attn.o_proj),
                ("gate_proj", blk.mlp.gate_proj),
                ("up_proj", blk.mlp.up_proj),
                ("down_proj", blk.mlp.down_proj),
            ]:
                w_src = mod.weight.detach()
                wi8, mw = quantize_weight_per_channel(w_src, model_type=model_type)
                del w_src
                ld[f"{pname}_w"] = wi8.to(device)
                ld[f"{pname}_mw"] = mw.to(device)
                hasher.update(wi8.cpu().numpy().tobytes())
                hasher.update(mw.cpu().numpy().tobytes())
                if mod.bias is not None:
                    b_q14 = torch.round(mod.bias.detach().float() * Q_SCALE).to(torch.int32).to(device).contiguous()
                    ld[f"{pname}_b"] = b_q14
                    hasher.update(b"\x01")
                    hasher.update(b_q14.cpu().numpy().tobytes())
                else:
                    ld[f"{pname}_b"] = None
                    hasher.update(b"\x00")
                mod.weight = None
                if mod.bias is not None:
                    mod.bias = None

            self.layers.append(ld)
            hf_model.model.layers[l_idx] = None
            if l_idx % 4 == 3:
                torch.cuda.empty_cache()

        torch.cuda.empty_cache()
        self.final_ln_gamma = torch.round(hf_model.model.norm.weight.detach().float() * Q_SCALE).to(torch.int32).to(device).contiguous()
        hasher.update(self.final_ln_gamma.cpu().numpy().tobytes())
        lm_w, lm_mw = quantize_weight_per_channel(hf_model.lm_head.weight, model_type=model_type)
        self.lm_head_w = lm_w.to(device)
        self.lm_head_mw = lm_mw.to(device)
        hasher.update(self.lm_head_w.cpu().numpy().tobytes())
        hasher.update(self.lm_head_mw.cpu().numpy().tobytes())
        self.model_digest = hasher.hexdigest()

        self._graph_cache = {}  # (B, id(kv_cache)) -> _DecodeGraphState
        del hf_model
        self.refresh_stacked_weights()
        torch.cuda.empty_cache()

    @classmethod
    def from_reference(cls, model, device="cuda"):
        """Copy the exact proof tensors to the serving device without requantization."""
        obj = cls.__new__(cls)
        obj.device = device
        obj.max_seq_len = len(model.cos_q14)
        obj.model_digest = model.compute_digest()
        obj._graph_cache = {}
        for attr in ("model_id", "n_layers", "D", "D_ffn", "H", "H_kv", "hd", "D_kv",
                     "gqa", "vocab_size", "rope_theta", "inv_sqrt_hd_q14"):
            setattr(obj, attr, getattr(model, attr))

        def tensor(a):
            return None if a is None else torch.tensor(a, device=device).contiguous()

        for attr in ("cos_q14", "sin_q14", "embed_q14", "final_ln_gamma", "lm_head_w", "lm_head_mw"):
            setattr(obj, attr, tensor(getattr(model, attr)))
        obj.luts = {k: tensor(v) for k, v in model.luts.items()}
        obj.layers = [{k: tensor(v) for k, v in layer.items()} for layer in model.layers]
        obj.refresh_stacked_weights()
        return obj

    def refresh_stacked_weights(self):
        """Re-sync stacked QKV/gate_up views after any in-place weight edit."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._graph_cache.clear()
        for ld in self.layers:
            ld["qkv_w"] = torch.cat([ld["q_proj_w"], ld["k_proj_w"], ld["v_proj_w"]], dim=0).contiguous()
            ld["qkv_mw"] = torch.cat([ld["q_proj_mw"], ld["k_proj_mw"], ld["v_proj_mw"]], dim=0).contiguous()
            ld["qkv_b"] = None
            if any(ld[f"{p}_b"] is not None for p in ("q_proj", "k_proj", "v_proj")):
                ld["qkv_b"] = torch.cat([
                    ld[f"{p}_b"] if ld[f"{p}_b"] is not None else torch.zeros_like(ld[f"{p}_mw"])
                    for p in ("q_proj", "k_proj", "v_proj")
                ], dim=0).contiguous()
            ld["gate_up_w"] = torch.cat([ld["gate_proj_w"], ld["up_proj_w"]], dim=0).contiguous()
            ld["gate_up_mw"] = torch.cat([ld["gate_proj_mw"], ld["up_proj_mw"]], dim=0).contiguous()
            ld["gate_up_b"] = None
            if any(ld[f"{p}_b"] is not None for p in ("gate_proj", "up_proj")):
                ld["gate_up_b"] = torch.cat([
                    ld[f"{p}_b"] if ld[f"{p}_b"] is not None else torch.zeros_like(ld[f"{p}_mw"])
                    for p in ("gate_proj", "up_proj")
                ], dim=0).contiguous()
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def ensure_rope_len(self, needed_len: int):
        if needed_len > self.cos_q14.shape[0]:
            new_len = max(needed_len, self.cos_q14.shape[0] * 2)
            self.cos_q14, self.sin_q14 = build_rope_tables_q14(new_len, self.hd, self.rope_theta, device=self.device)
            self.max_seq_len = new_len
            self._graph_cache.clear()

    def allocate_kv_cache(self, batch_size: int = 1, max_seq_len: int = None) -> ExactKVCache:
        ml = max_seq_len or self.max_seq_len
        self.ensure_rope_len(ml)
        return ExactKVCache(self.n_layers, batch_size, ml, self.H_kv, self.hd, device=self.device)

    @torch.no_grad()
    def forward_fused_prefill(
        self,
        token_ids: torch.Tensor,
        kv_cache: ExactKVCache = None,
        seq_idx: int = 0,
        pos_offset: int = 0,
        logits_start: int = 0,
    ) -> torch.Tensor:
        """
        Fused single-pass causal prefill using O(S) exact 14-bit Flash-style integer attention.
        logits_start allows replay auditing or prompt prefill to compute lm_head only on
        positions [logits_start : S], cutting VRAM and FLOPs dramatically on long contexts.
        """
        if token_ids.ndim == 2:
            assert token_ids.shape[0] == 1
            token_ids = token_ids[0]
        S = int(token_ids.shape[0])
        self.ensure_rope_len(pos_offset + S)
        dev = self.device

        own_kv = kv_cache is None
        if own_kv:
            kv = ExactKVCache(1, 1, pos_offset + S, self.H_kv, self.hd, device=dev)
        else:
            kv = kv_cache

        tok_i32 = token_ids.to(device=dev, dtype=torch.int32).contiguous()
        pos_ids = torch.arange(pos_offset, pos_offset + S, device=dev, dtype=torch.int32)
        seq_ids = torch.full((S,), seq_idx, device=dev, dtype=torch.int32)

        h_q14 = torch.empty((S, self.D), device=dev, dtype=torch.int32)
        norm_q14 = torch.empty((S, self.D), device=dev, dtype=torch.int32)
        x_i8 = torch.empty((S, self.D), device=dev, dtype=torch.int8)
        x_step = torch.empty((S,), device=dev, dtype=torch.int32)
        qkv_q14 = torch.empty((S, self.D + 2 * self.D_kv), device=dev, dtype=torch.int32)
        q_i8 = torch.empty((S, self.H, self.hd), device=dev, dtype=torch.int8)
        q_step = torch.empty((S, self.H), device=dev, dtype=torch.int32)
        attn_q14 = torch.empty((S, self.H, self.hd), device=dev, dtype=torch.int32)
        o_q14 = torch.empty((S, self.D), device=dev, dtype=torch.int32)
        gate_up_q14 = torch.empty((S, 2 * self.D_ffn), device=dev, dtype=torch.int32)
        swiglu_q14 = torch.empty((S, self.D_ffn), device=dev, dtype=torch.int32)
        swiglu_i8 = torch.empty((S, self.D_ffn), device=dev, dtype=torch.int8)
        swiglu_step = torch.empty((S,), device=dev, dtype=torch.int32)
        down_q14 = torch.empty((S, self.D), device=dev, dtype=torch.int32)

        launch_embed_lookup(self.embed_q14, tok_i32, h_q14)

        use_q4_attn = (S >= 128 and self.hd <= 128)
        for l_idx, ld in enumerate(self.layers):
            kv_l = 0 if own_kv else l_idx
            add_prev = None if l_idx == 0 else down_q14
            launch_fused_rmsnorm_quant(
                h_q14, add_prev, ld["in_ln_gamma"], self.luts["inv_rms_q14"],
                norm_q14, x_i8, x_step,
            )
            launch_exact_linear_from_i8(x_i8, x_step, ld["qkv_w"], ld["qkv_mw"], ld["qkv_b"], qkv_q14)
            launch_qkv_rope_kvcache(
                qkv_q14, self.cos_q14, self.sin_q14, pos_ids, seq_ids,
                q_i8, q_step, kv.k_i8[kv_l], kv.k_step[kv_l], kv.v_q14[kv_l],
                self.H, self.H_kv, self.hd,
            )
            if use_q4_attn:
                launch_exact_flash_attn_prefill_q4(
                    q_i8, q_step, kv.k_i8[kv_l], kv.k_step[kv_l], kv.v_q14[kv_l],
                    seq_idx, pos_offset, self.luts["exp_q14"], attn_q14,
                    self.H, self.H_kv, self.hd, self.inv_sqrt_hd_q14,
                )
            else:
                launch_exact_flash_attn(
                    q_i8, q_step, kv.k_i8[kv_l], kv.k_step[kv_l], kv.v_q14[kv_l],
                    pos_ids, seq_ids, self.luts["exp_q14"], attn_q14,
                    self.H, self.H_kv, self.hd, self.inv_sqrt_hd_q14,
                )
            launch_fused_quant_act(attn_q14.view(S, self.D), x_i8, x_step)
            launch_exact_linear_from_i8(x_i8, x_step, ld["o_proj_w"], ld["o_proj_mw"], ld["o_proj_b"], o_q14)
            launch_fused_rmsnorm_quant(
                h_q14, o_q14, ld["post_ln_gamma"], self.luts["inv_rms_q14"],
                norm_q14, x_i8, x_step,
            )
            launch_exact_linear_from_i8(x_i8, x_step, ld["gate_up_w"], ld["gate_up_mw"], ld["gate_up_b"], gate_up_q14)
            launch_swiglu_quant(
                gate_up_q14, self.luts["silu_q9"], swiglu_q14, swiglu_i8, swiglu_step, self.D_ffn,
            )
            launch_exact_linear_from_i8(
                swiglu_i8, swiglu_step, ld["down_proj_w"], ld["down_proj_mw"], ld["down_proj_b"], down_q14
            )

        ls = max(0, min(int(logits_start), S - 1))
        M_out = S - ls
        h_slice = h_q14[ls:].contiguous()
        down_slice = down_q14[ls:].contiguous()
        norm_out = torch.empty((M_out, self.D), device=dev, dtype=torch.int32)
        xi8_out = torch.empty((M_out, self.D), device=dev, dtype=torch.int8)
        xst_out = torch.empty((M_out,), device=dev, dtype=torch.int32)
        launch_fused_rmsnorm_quant(
            h_slice, down_slice, self.final_ln_gamma, self.luts["inv_rms_q14"],
            norm_out, xi8_out, xst_out,
        )

        # Chunk lm_head in 512-row blocks to cap peak VRAM on long contexts (S=8192+)
        logits_q14 = torch.empty((M_out, self.vocab_size), device=dev, dtype=torch.int32)
        chunk = 512
        for r0 in range(0, M_out, chunk):
            r1 = min(M_out, r0 + chunk)
            launch_exact_linear_from_i8(
                xi8_out[r0:r1].contiguous(),
                xst_out[r0:r1].contiguous(),
                self.lm_head_w,
                self.lm_head_mw,
                None,
                logits_q14[r0:r1],
            )
        return logits_q14

    def ensure_decode_graph(self, kv_cache: ExactKVCache):
        """Capture CUDA Graph for (batch_size, kv_cache) before prefill so warmup never overwrites KV."""
        key = (kv_cache.batch_size, id(kv_cache))
        gs = self._graph_cache.get(key)
        if gs is None:
            gs = _DecodeGraphState(self, kv_cache)
            self._graph_cache[key] = gs
        return gs

    @torch.no_grad()
    def decode_step_batch(
        self,
        token_ids_b: torch.Tensor,
        pos_ids_b: torch.Tensor,
        kv_cache: ExactKVCache,
        use_cuda_graph: bool = True,
    ) -> torch.Tensor:
        """
        Run one batched decode step for B sequences in parallel (0-bit batch-invariant).
        Captures a reusable CUDA Graph keyed by (B, id(kv_cache)) on first call.
        """
        B = kv_cache.batch_size
        assert int(token_ids_b.shape[0]) == B and int(pos_ids_b.shape[0]) == B
        if use_cuda_graph:
            gs = self.ensure_decode_graph(kv_cache)
            gs.tok_in.copy_(token_ids_b.to(dtype=torch.int32))
            gs.pos_in.copy_(pos_ids_b.to(dtype=torch.int32))
            gs.graph.replay()
            return gs.logits_q14

        # Non-graph fallback (identical kernels)
        gs = _DecodeGraphState.__new__(_DecodeGraphState)
        dev = self.device
        gs.B = B
        gs.kv_cache = kv_cache
        gs.tok_in = token_ids_b.to(device=dev, dtype=torch.int32).contiguous()
        gs.pos_in = pos_ids_b.to(device=dev, dtype=torch.int32).contiguous()
        gs.seq_in = torch.arange(B, device=dev, dtype=torch.int32)
        gs.h_q14 = torch.empty((B, self.D), device=dev, dtype=torch.int32)
        gs.norm_q14 = torch.empty((B, self.D), device=dev, dtype=torch.int32)
        gs.x_i8 = torch.empty((B, self.D), device=dev, dtype=torch.int8)
        gs.x_step = torch.empty((B,), device=dev, dtype=torch.int32)
        gs.qkv_q14 = torch.empty((B, self.D + 2 * self.D_kv), device=dev, dtype=torch.int32)
        gs.q_i8 = torch.empty((B, self.H, self.hd), device=dev, dtype=torch.int8)
        gs.q_step = torch.empty((B, self.H), device=dev, dtype=torch.int32)
        gs.attn_q14 = torch.empty((B, self.H, self.hd), device=dev, dtype=torch.int32)
        gs.o_q14 = torch.empty((B, self.D), device=dev, dtype=torch.int32)
        gs.gate_up_q14 = torch.empty((B, 2 * self.D_ffn), device=dev, dtype=torch.int32)
        gs.swiglu_q14 = torch.empty((B, self.D_ffn), device=dev, dtype=torch.int32)
        gs.swiglu_i8 = torch.empty((B, self.D_ffn), device=dev, dtype=torch.int8)
        gs.swiglu_step = torch.empty((B,), device=dev, dtype=torch.int32)
        gs.down_q14 = torch.empty((B, self.D), device=dev, dtype=torch.int32)
        gs.logits_q14 = torch.empty((B, self.vocab_size), device=dev, dtype=torch.int32)
        gs._run_ops(self)
        return gs.logits_q14

    @torch.no_grad()
    def forward_tokens(self, token_ids: torch.Tensor, kv_cache=None, record_trace=False):
        """
        Unified forward entrypoint:
          - record_trace=False, kv_cache=None: fast O(S) fused prefill (used by replay_auditor)
          - record_trace=True: full trace capture for TS02 proving
        """
        if not record_trace and kv_cache is None:
            logits = self.forward_fused_prefill(token_ids, kv_cache=None)
            return logits, None, None

        if token_ids.ndim == 2:
            assert token_ids.shape[0] == 1
            token_ids = token_ids[0]
        S = int(token_ids.shape[0])
        self.ensure_rope_len(S)
        dev = self.device
        pos_ids = torch.arange(S, device=dev, dtype=torch.int32)
        seq_ids = torch.zeros((S,), device=dev, dtype=torch.int32)
        kv = ExactKVCache(1, 1, S, self.H_kv, self.hd, device=dev)

        h_q14 = self.embed_q14[token_ids].clone()
        trace = {"seq_tokens": token_ids.detach().cpu().tolist(), "embed_q14": h_q14.clone(), "layers": []}

        for l_idx, ld in enumerate(self.layers):
            t_l = {"res_in_q14": h_q14.clone()}
            h_norm = exact_rmsnorm_q14(h_q14, ld["in_ln_gamma"], self.luts["inv_rms_q14"], trace=t_l, name="in_rmsnorm")

            q = exact_linear_q14(h_norm, ld["q_proj_w"], ld["q_proj_mw"], ld["q_proj_b"], trace=t_l, name="q_proj")
            k = exact_linear_q14(h_norm, ld["k_proj_w"], ld["k_proj_mw"], ld["k_proj_b"], trace=t_l, name="k_proj")
            v = exact_linear_q14(h_norm, ld["v_proj_w"], ld["v_proj_mw"], ld["v_proj_b"], trace=t_l, name="v_proj")

            qkv_q14 = torch.cat([q, k, v], dim=1).contiguous()
            q_i8 = torch.empty((S, self.H, self.hd), device=dev, dtype=torch.int8)
            q_step = torch.empty((S, self.H), device=dev, dtype=torch.int32)
            launch_qkv_rope_kvcache(
                qkv_q14, self.cos_q14, self.sin_q14, pos_ids, seq_ids,
                q_i8, q_step, kv.k_i8[0], kv.k_step[0], kv.v_q14[0],
                self.H, self.H_kv, self.hd,
            )
            attn_3d = torch.empty((S, self.H, self.hd), device=dev, dtype=torch.int32)
            launch_exact_flash_attn(
                q_i8, q_step, kv.k_i8[0], kv.k_step[0], kv.v_q14[0],
                pos_ids, seq_ids, self.luts["exp_q14"], attn_3d,
                self.H, self.H_kv, self.hd, self.inv_sqrt_hd_q14,
            )
            attn_out = attn_3d.reshape(S, self.D).contiguous()
            t_l["attn"] = {
                "q_i8": q_i8.clone(),
                "q_step": q_step.clone(),
                "k_i8": kv.k_i8[0][0, :S].clone(),
                "k_step": kv.k_step[0][0, :S].clone(),
                "v_q14": kv.v_q14[0][0, :S].clone(),
                "attn_q14": attn_out.clone(),
            }

            o_out = exact_linear_q14(attn_out, ld["o_proj_w"], ld["o_proj_mw"], ld["o_proj_b"], trace=t_l, name="o_proj")
            h_q14 = h_q14 + o_out

            h_norm2 = exact_rmsnorm_q14(h_q14, ld["post_ln_gamma"], self.luts["inv_rms_q14"], trace=t_l, name="post_rmsnorm")
            gate = exact_linear_q14(h_norm2, ld["gate_proj_w"], ld["gate_proj_mw"], ld["gate_proj_b"], trace=t_l, name="gate_proj")
            up = exact_linear_q14(h_norm2, ld["up_proj_w"], ld["up_proj_mw"], ld["up_proj_b"], trace=t_l, name="up_proj")

            gate_idx = torch.clamp((gate >> 5) + 32768, 0, LUT_SIZE - 1).to(torch.int64)
            silu_q9 = self.luts["silu_q9"][gate_idx].to(torch.int64)
            swiglu_q14 = ((silu_q9 * up.to(torch.int64) + 256) >> 9).to(torch.int32)
            t_l["silu"] = {"idx_u16": gate_idx.to(torch.int32), "swiglu_q14": swiglu_q14}

            down = exact_linear_q14(swiglu_q14, ld["down_proj_w"], ld["down_proj_mw"], ld["down_proj_b"], trace=t_l, name="down_proj")
            h_q14 = h_q14 + down
            t_l["res_out_q14"] = h_q14.clone()
            trace["layers"].append(t_l)

        h_final = exact_rmsnorm_q14(h_q14, self.final_ln_gamma, self.luts["inv_rms_q14"], trace=trace, name="final_rmsnorm")
        logits_q14 = exact_linear_q14(h_final, self.lm_head_w, self.lm_head_mw, None, trace=trace, name="lm_head")
        trace["logits_q14"] = logits_q14
        return logits_q14, None, trace

    @torch.no_grad()
    def generate_batch(
        self,
        prompt_list: list,
        max_new_tokens: int = 32,
        client_seeds: list = None,
        temp_q10: int = 0,
        top_p_q14: int = 16384,
        eos_token_id: int = None,
        kv_cache: ExactKVCache = None,
        use_cuda_graph: bool = True,
        return_logits: bool = False,
        include_prompt_logits: bool = False,
    ):
        """
        Batched exact-INT8 generation with CUDA-Graph decode (0-bit batch-invariant).
        With return_logits, include_prompt_logits retains the entire TS03 trace of
        prompt and decode scores. Otherwise only rows predicting outputs are returned.
        """
        if include_prompt_logits and not return_logits:
            raise ValueError("include_prompt_logits requires return_logits")
        B = len(prompt_list)
        assert B >= 1
        max_prompt = max(len(p) for p in prompt_list)
        needed = max_prompt + max_new_tokens - 1
        if kv_cache is None or kv_cache.batch_size != B or kv_cache.max_seq_len < needed:
            kv = self.allocate_kv_cache(batch_size=B, max_seq_len=max(needed, self.max_seq_len))
        else:
            kv = kv_cache

        if use_cuda_graph and max_new_tokens > 1:
            self.ensure_decode_graph(kv)

        seeds = client_seeds if client_seeds is not None else [b""] * B
        gen_seqs = [[] for _ in range(B)]
        logits_seqs = [[] for _ in range(B)] if return_logits else None
        done = [False] * B
        finish_reasons = ["length"] * B
        next_toks = torch.zeros((B,), device=self.device, dtype=torch.int32)
        pos_ids = torch.zeros((B,), device=self.device, dtype=torch.int32)

        # Prefill each prompt into its KV slot
        for b, p in enumerate(prompt_list):
            p_t = p.to(self.device) if isinstance(p, torch.Tensor) else torch.tensor(p, device=self.device, dtype=torch.long)
            if p_t.ndim == 2:
                p_t = p_t[0]
            logits_p = self.forward_fused_prefill(p_t, kv_cache=kv, seq_idx=b, pos_offset=0, logits_start=0 if include_prompt_logits else int(p_t.shape[0]) - 1)
            row = logits_p[-1]
            tok = sample_deterministic_i32(row, self.luts["exp_q14"], seeds[b], 0, temp_q10, top_p_q14)
            gen_seqs[b].append(tok)
            if return_logits:
                logits_seqs[b].extend(logits_p.unbind())
            next_toks[b] = tok
            pos_ids[b] = int(p_t.shape[0])
            if eos_token_id is not None and tok == eos_token_id:
                done[b] = True
                finish_reasons[b] = "stop"

        # Batched CUDA-Graph decode steps
        for step_i in range(1, max_new_tokens):
            if all(done):
                break
            logits_b = self.decode_step_batch(next_toks, pos_ids, kv, use_cuda_graph=use_cuda_graph)
            if temp_q10 <= 0:
                # Vectorized argmax on GPU avoids B separate syncs
                argmax_b = torch.argmax(logits_b, dim=-1).cpu().tolist()
            else:
                argmax_b = None

            new_next = []
            for b in range(B):
                if done[b]:
                    new_next.append(int(next_toks[b].item()))
                    continue
                if argmax_b is not None:
                    tok = int(argmax_b[b])
                else:
                    tok = sample_deterministic_i32(logits_b[b], self.luts["exp_q14"], seeds[b], step_i, temp_q10, top_p_q14)
                gen_seqs[b].append(tok)
                if return_logits:
                    logits_seqs[b].append(logits_b[b].clone())
                new_next.append(tok)
                if eos_token_id is not None and tok == eos_token_id:
                    done[b] = True
                    finish_reasons[b] = "stop"

            next_toks.copy_(torch.tensor(new_next, device=self.device, dtype=torch.int32))
            # Advance pos_ids only for active slots so finished slots stay in bounds
            active_inc = torch.tensor([0 if d else 1 for d in done], device=self.device, dtype=torch.int32)
            pos_ids.add_(active_inc)

        if return_logits:
            stacked = [torch.stack(ls, dim=0) for ls in logits_seqs]
            return gen_seqs, finish_reasons, stacked
        return gen_seqs, finish_reasons

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 48,
        client_seed: bytes = b"",
        temp_q10: int = 0,
        top_p_q14: int = 16384,
        eos_token_id: int = None,
        kv_cache: ExactKVCache = None,
        use_cuda_graph: bool = True,
    ):
        gen_seqs, _, stacked = self.generate_batch(
            [prompt_ids],
            max_new_tokens=max_new_tokens,
            client_seeds=[client_seed],
            temp_q10=temp_q10,
            top_p_q14=top_p_q14,
            eos_token_id=eos_token_id,
            kv_cache=kv_cache,
            use_cuda_graph=use_cuda_graph,
            return_logits=True,
        )
        return gen_seqs[0], stacked[0]
