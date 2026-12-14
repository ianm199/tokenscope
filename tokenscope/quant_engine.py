"""
TokenScope Deterministic Exact-INT8 Transformer Engine (TS01 Spec).

Key properties:
  1. Associative exact int8 x int8 -> int32 matrix multiplication:
     - Prefill / large batch (M > 8): NVIDIA INT8 Tensor Cores (torch._int_mm)
     - Decode / small batch (M <= 8): Fused warp-parallel __dp4a exact-INT8 GEMV + Q22 shift + bias
       in ONE CUDA kernel (10x+ faster decode, 0-bit identical to torch._int_mm!)
  2. Exact Q14 residual stream + Q22 weight scales + deterministic 65,536-entry integer LUTs
     (RMSNorm rsqrt, SiLU, Softmax exp) + exact Q14 integer RoPE.
  3. Deterministic T=0 (greedy) AND T>0 (SHA-256 counter PRNG + exact integer CDF) sampling!
"""
import hashlib
import math
import struct
import cupy as cp
import numpy as np
import torch

Q_BITS = 14
Q_SCALE = 1 << Q_BITS  # 16384
SHIFT_W = 22           # Q22 weight scale shift
LUT_SIZE = 65536

EXACT_OPS_CUDA = r'''
// Fused warp-parallel exact int8 x int8 -> int32 GEMV + Q22 fixed-point shift + bias using __dp4a!
// Computes exact int32 dot products bit-for-bit identical to torch._int_mm, with zero padding
// and zero intermediate HBM allocation for small-batch decode (M <= 8).
// K must be a multiple of 4 (true for all Qwen/Llama/Mistral/SmolLM projections).
extern "C" __global__
void fused_dp4a_exact_linear_q14(const signed char* __restrict__ X_i8,    // [M, K]
                                 const int* __restrict__ step_x,          // [M]
                                 const signed char* __restrict__ W_i8,    // [N, K]
                                 const int* __restrict__ mult_w,          // [N]
                                 const int* __restrict__ bias_q14,        // [N] or dummy
                                 int has_bias,
                                 int* __restrict__ Y_q14,                 // [M, N]
                                 int M, int N, int K) {
    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warps_per_blk = blockDim.x >> 5;
    int row = blockIdx.x * warps_per_blk + warp_in_blk;
    if (row >= N) return;

    int k4 = K >> 2;
    const int* w4 = reinterpret_cast<const int*>(W_i8 + (size_t)row * K);

    int acc[8];
    #pragma unroll
    for (int m = 0; m < 8; m++) acc[m] = 0;

    for (int i = lane; i < k4; i += 32) {
        int wv = __ldg(&w4[i]);
        for (int m = 0; m < M; m++) {
            const int* x4 = reinterpret_cast<const int*>(X_i8 + (size_t)m * K);
            int xv = __ldg(&x4[i]);
            acc[m] = __dp4a(xv, wv, acc[m]);
        }
    }

    int mw = mult_w[row];
    int b_val = has_bias ? bias_q14[row] : 0;
    for (int m = 0; m < M; m++) {
        int sum = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
        }
        if (lane == 0) {
            long long prod = (long long)sum * (long long)step_x[m] * (long long)mw;
            int q14 = (int)((prod + (1LL << 21)) >> 22) + b_val;
            Y_q14[(size_t)m * N + row] = q14;
        }
    }
}

// Batched exact int8 x int8 -> int32 matmul across all H heads in ONE kernel launch.
extern "C" __global__
void batched_exact_int8_bmm(const signed char* __restrict__ A,
                            const signed char* __restrict__ B,
                            int* __restrict__ C,
                            int H, int M, int N, int K) {
    int h = blockIdx.z;
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H || m >= M || n >= N) return;
    const signed char* a_row = A + ((size_t)h * M + m) * K;
    const signed char* b_row = B + ((size_t)h * N + n) * K;
    int acc = 0;
    for (int k = 0; k < K; k++) {
        acc += (int)a_row[k] * (int)b_row[k];
    }
    C[((size_t)h * M + m) * N + n] = acc;
}

// GPU-native exact even-exponent extraction for RMSNorm (zero CPU-GPU sync stalls).
extern "C" __global__
void rms_extract_exp_mant(const long long* __restrict__ ms_q24,
                          int* __restrict__ out_idx,
                          int* __restrict__ out_shift,
                          int S) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= S) return;
    unsigned long long v = (ms_q24[t] > 1LL) ? (unsigned long long)ms_q24[t] : 1ULL;
    int e = 63 - __clzll(v);
    int e_even = e & ~1;
    int sh = e_even - 14;
    unsigned long long mant = (sh >= 0) ? (v >> sh) : (v << (-sh));
    if (mant < 1ULL) mant = 1ULL;
    if (mant > 65535ULL) mant = 65535ULL;
    out_idx[t] = (int)mant;
    out_shift[t] = 12 - (e_even >> 1);
}
'''

_EXACT_MOD = None
_K_DP4A = None
_K_BMM = None
_K_RMS = None


def _get_exact_kernels():
    global _EXACT_MOD, _K_DP4A, _K_BMM, _K_RMS
    if _EXACT_MOD is None:
        _EXACT_MOD = cp.RawModule(code=EXACT_OPS_CUDA)
        _K_DP4A = _EXACT_MOD.get_function("fused_dp4a_exact_linear_q14")
        _K_BMM = _EXACT_MOD.get_function("batched_exact_int8_bmm")
        _K_RMS = _EXACT_MOD.get_function("rms_extract_exp_mant")
    return _K_DP4A, _K_BMM, _K_RMS


def batched_exact_int8_mm(A_i8: torch.Tensor, B_i8: torch.Tensor) -> torch.Tensor:
    H, M, K = A_i8.shape
    H2, N, K2 = B_i8.shape
    assert H == H2 and K == K2
    _, k_bmm, _ = _get_exact_kernels()
    C = torch.empty((H, M, N), device=A_i8.device, dtype=torch.int32)
    bx, by = 16, 16
    grid = ((N + bx - 1) // bx, (M + by - 1) // by, H)
    k_bmm(grid, (bx, by, 1), (cp.asarray(A_i8.contiguous()), cp.asarray(B_i8.contiguous()), cp.asarray(C), np.int32(H), np.int32(M), np.int32(N), np.int32(K)))
    return C


def build_public_luts(device="cuda"):
    """Build deterministic public 65,536-entry integer LUTs (canonical TS01 spec)."""
    u = np.arange(LUT_SIZE, dtype=np.float64)
    m_norm = np.maximum(u, 1.0) / 16384.0
    inv_rms_q14 = np.clip(np.round((1.0 / np.sqrt(m_norm)) * Q_SCALE), 1, (1 << 20) - 1).astype(np.int32)

    x_silu = (u - 32768.0) / 512.0
    sig = 1.0 / (1.0 + np.exp(-np.clip(x_silu, -40.0, 40.0)))
    silu_q9 = np.round((x_silu * sig) * 512.0).astype(np.int32)

    d_exp = u / 4096.0
    exp_q14 = np.clip(np.round(np.exp(-d_exp) * Q_SCALE), 0, Q_SCALE).astype(np.int32)

    # Identity range table [0..65535] for 16-bit limb LogUp range proofs (scale-bind + argmax)
    id_u16 = np.arange(LUT_SIZE, dtype=np.int32)

    return {
        "inv_rms_q14": torch.tensor(inv_rms_q14, device=device, dtype=torch.int32),
        "silu_q9": torch.tensor(silu_q9, device=device, dtype=torch.int32),
        "exp_q14": torch.tensor(exp_q14, device=device, dtype=torch.int32),
        "id_u16": torch.tensor(id_u16, device=device, dtype=torch.int32),
    }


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


def quantize_weight_per_channel(w_tensor: torch.Tensor, chunk_rows: int = 32768):
    N, K = w_tensor.shape
    dev = w_tensor.device
    w_i8 = torch.empty((N, K), device=dev, dtype=torch.int8)
    mult_w = torch.empty((N,), device=dev, dtype=torch.int32)
    scale_mul = float(1 << SHIFT_W)
    for r0 in range(0, N, chunk_rows):
        r1 = min(N, r0 + chunk_rows)
        w = w_tensor[r0:r1].detach().float()
        amax = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-7)
        sc = amax / 127.0
        w_i8[r0:r1] = torch.clamp(torch.round(w / sc), -127, 127).to(torch.int8)
        mult_w[r0:r1] = torch.clamp(torch.round(sc.squeeze(1) * scale_mul), 1, (1 << 30) - 1).to(torch.int32)
        del w, amax, sc
    return w_i8.contiguous(), mult_w.contiguous()


def quantize_act_per_token_q14(x_q14: torch.Tensor):
    amax = x_q14.abs().amax(dim=1, keepdim=True)
    step = torch.clamp((amax + 126) // 127, min=1)
    half = step // 2
    num = torch.where(x_q14 >= 0, x_q14 + half, x_q14 - half)
    q = torch.div(num, step, rounding_mode="trunc").clamp(-127, 127).to(torch.int8)
    return q.contiguous(), step.squeeze(1).to(torch.int32).contiguous()


def exact_linear_q14(x_q14: torch.Tensor, W_i8: torch.Tensor, mult_w_q22: torch.Tensor, bias_q14: torch.Tensor = None, trace=None, name=None):
    """
    Exact deterministic linear layer:
      - Fast path (trace is None and M <= 8 and K % 4 == 0): fused __dp4a GEMV + Q22 shift + bias in 1 kernel!
      - Prefill / trace path: NVIDIA INT8 Tensor Cores (torch._int_mm) — 0-bit identical to fast path!
    """
    x_i8, step_x = quantize_act_per_token_q14(x_q14)
    M, K = x_i8.shape
    N = W_i8.shape[0]

    if trace is None and M <= 8 and (K & 3) == 0:
        k_dp4a, _, _ = _get_exact_kernels()
        y_q14 = torch.empty((M, N), device=x_q14.device, dtype=torch.int32)
        warps_per_blk = 8
        grid = ((N + warps_per_blk - 1) // warps_per_blk,)
        has_b = 1 if bias_q14 is not None else 0
        b_ref = bias_q14 if has_b else mult_w_q22
        k_dp4a(
            grid, (warps_per_blk * 32,),
            (cp.asarray(x_i8), cp.asarray(step_x), cp.asarray(W_i8), cp.asarray(mult_w_q22),
             cp.asarray(b_ref), np.int32(has_b), cp.asarray(y_q14), np.int32(M), np.int32(N), np.int32(K)),
        )
        return y_q14

    y_i32 = exact_int8_mm(x_i8, W_i8)
    prod = y_i32.to(torch.int64) * step_x.to(torch.int64).unsqueeze(1) * mult_w_q22.to(torch.int64).unsqueeze(0)
    y_q14 = ((prod + (1 << (SHIFT_W - 1))) >> SHIFT_W).to(torch.int32)
    if bias_q14 is not None:
        y_q14 = y_q14 + bias_q14.unsqueeze(0)
    if trace is not None and name is not None:
        trace[name] = {"x_i8": x_i8, "step_x": step_x, "y_i32": y_i32, "y_q14": y_q14}
    return y_q14


def exact_rmsnorm_q14(x_q14: torch.Tensor, gamma_q14: torch.Tensor, lut_inv_rms: torch.Tensor, trace=None, name=None):
    S, D = x_q14.shape
    x_q12 = (x_q14 >> 2).to(torch.int64)
    mean_sq_q24 = torch.clamp((x_q12 * x_q12).sum(dim=1) // D, min=1).contiguous()

    _, _, k_rms = _get_exact_kernels()
    idx_i32 = torch.empty((S,), device=x_q14.device, dtype=torch.int32)
    sh_i32 = torch.empty((S,), device=x_q14.device, dtype=torch.int32)
    grid = ((S + 127) // 128,)
    k_rms(grid, (128,), (cp.asarray(mean_sq_q24), cp.asarray(idx_i32), cp.asarray(sh_i32), np.int32(S)))

    base_inv = lut_inv_rms[idx_i32.to(torch.int64)].to(torch.int64)
    sh_out = sh_i32.to(torch.int64)
    inv_rms = torch.where(sh_out >= 0, base_inv << sh_out.clamp(min=0), base_inv >> (-sh_out).clamp(min=0)).unsqueeze(1)

    normed = (x_q14.to(torch.int64) * inv_rms + (1 << (Q_BITS - 1))) >> Q_BITS
    out_q14 = ((normed * gamma_q14.to(torch.int64).unsqueeze(0) + (1 << (Q_BITS - 1))) >> Q_BITS).to(torch.int32)
    if trace is not None and name is not None:
        trace[name] = {"idx_u16": idx_i32, "out_q14": out_q14}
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
    max_l = logits_row_q14.amax()
    diff_q12 = torch.clamp(((max_l - logits_row_q14).to(torch.int64) * 256) // int(temp_q10), 0, LUT_SIZE - 1)
    weights = lut_exp_q14[diff_q12].to(torch.int64)
    total = int(weights.sum().item())
    if total <= 0:
        return int(torch.argmax(logits_row_q14).item())

    if 0 < top_p_q14 < Q_SCALE:
        # Exact deterministic integer nucleus filtering (stable descending sort breaks ties by token ID)
        sorted_w, sorted_idx = torch.sort(weights, descending=True, stable=True)
        cum_w = torch.cumsum(sorted_w, dim=0)
        threshold = (total * int(top_p_q14) + Q_SCALE - 1) // Q_SCALE
        # Keep prefix up to and including the first token reaching threshold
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


def build_rope_tables_q14(max_pos: int, head_dim: int, theta: float, device="cuda"):
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    t = np.arange(max_pos, dtype=np.float64)
    freqs = np.outer(t, inv_freq)
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos_q14 = np.round(np.cos(emb) * Q_SCALE).astype(np.int32)
    sin_q14 = np.round(np.sin(emb) * Q_SCALE).astype(np.int32)
    return (
        torch.tensor(cos_q14, device=device, dtype=torch.int32),
        torch.tensor(sin_q14, device=device, dtype=torch.int32),
    )


def apply_exact_rope_q14(x_q14: torch.Tensor, cos_q14: torch.Tensor, sin_q14: torch.Tensor, pos_offset: int):
    S, H, hd = x_q14.shape
    half = hd // 2
    c = cos_q14[pos_offset : pos_offset + S].to(torch.int64).unsqueeze(1)
    s = sin_q14[pos_offset : pos_offset + S].to(torch.int64).unsqueeze(1)
    x64 = x_q14.to(torch.int64)
    rot = torch.cat([-x64[:, :, half:], x64[:, :, :half]], dim=-1)
    return ((x64 * c + rot * s + (1 << (Q_BITS - 1))) >> Q_BITS).to(torch.int32)


class ExactInt8QwenModel:
    """
    Deterministic exact-INT8 Qwen2.5 Transformer with full parameter commitment (model_digest),
    fast __dp4a KV-cache decode, and 0-bit identical single-pass causal prefill replay.
    """
    def __init__(self, hf_model, max_seq_len=1024, device="cuda"):
        self.device = device
        cfg = hf_model.config
        self.model_id = getattr(cfg, "_name_or_path", "unknown")
        self.n_layers = cfg.num_hidden_layers
        self.D = cfg.hidden_size
        self.D_ffn = cfg.intermediate_size
        self.H = cfg.num_attention_heads
        self.H_kv = cfg.num_key_value_heads
        self.hd = self.D // self.H
        self.gqa = self.H // self.H_kv
        self.vocab_size = cfg.vocab_size
        self.rope_theta = float(getattr(cfg, "rope_theta", 1000000.0))

        self.luts = build_public_luts(device=device)
        self.cos_q14, self.sin_q14 = build_rope_tables_q14(max_seq_len, self.hd, self.rope_theta, device=device)

        emb_w = hf_model.model.embed_tokens.weight.detach()
        self.embed_q14 = torch.round(emb_w.float() * Q_SCALE).to(torch.int32).to(device).contiguous()
        del emb_w
        hf_model.model.embed_tokens.weight = None
        torch.cuda.empty_cache()

        self.layers = []
        hasher = hashlib.sha256()
        hasher.update(f"TS01:{self.n_layers}:{self.D}:{self.D_ffn}:{self.H}:{self.H_kv}:{self.vocab_size}:{SHIFT_W}:{self.rope_theta:.1f}".encode())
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
                wi8, mw = quantize_weight_per_channel(w_src)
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
        lm_w, lm_mw = quantize_weight_per_channel(hf_model.lm_head.weight, chunk_rows=32768)
        self.lm_head_w = lm_w.to(device)
        self.lm_head_mw = lm_mw.to(device)
        hasher.update(self.lm_head_w.cpu().numpy().tobytes())
        hasher.update(self.lm_head_mw.cpu().numpy().tobytes())
        self.model_digest = hasher.hexdigest()

        del hf_model
        torch.cuda.empty_cache()

    def _exact_attention(self, q_rot, k_full, v_full, pos_offset, trace_layer=None):
        S_q, H, hd = q_rot.shape
        S_k = k_full.shape[0]
        inv_sqrt_hd_q14 = int(round((1.0 / math.sqrt(hd)) * Q_SCALE))

        q_i8, q_step = quantize_act_per_token_q14(q_rot.reshape(S_q * H, hd))
        q_i8 = q_i8.reshape(S_q, H, hd)
        q_step = q_step.reshape(S_q, H)

        k_i8, k_step = quantize_act_per_token_q14(k_full.reshape(S_k * self.H_kv, hd))
        k_i8 = k_i8.reshape(S_k, self.H_kv, hd)
        k_step = k_step.reshape(S_k, self.H_kv)

        if self.gqa > 1:
            k_i8_h = k_i8.repeat_interleave(self.gqa, dim=1)
            k_step_h = k_step.repeat_interleave(self.gqa, dim=1)
        else:
            k_i8_h, k_step_h = k_i8, k_step

        q_ht = q_i8.permute(1, 0, 2).contiguous()
        k_ht = k_i8_h.permute(1, 0, 2).contiguous()
        qk_i32 = batched_exact_int8_mm(q_ht, k_ht)

        qs = q_step.permute(1, 0).to(torch.int64).unsqueeze(2)
        ks = k_step_h.permute(1, 0).to(torch.int64).unsqueeze(1)
        scores_q12 = ((qk_i32.to(torch.int64) * qs * ks) >> 16)
        scores_q12 = (scores_q12 * inv_sqrt_hd_q14) >> 14

        q_pos = torch.arange(pos_offset, pos_offset + S_q, device=self.device).unsqueeze(1)
        k_pos = torch.arange(0, S_k, device=self.device).unsqueeze(0)
        causal_mask = k_pos > q_pos
        scores_q12 = scores_q12.masked_fill(causal_mask.unsqueeze(0), -(1 << 30))

        max_s = scores_q12.amax(dim=-1, keepdim=True)
        diff_q12 = torch.clamp(max_s - scores_q12, 0, LUT_SIZE - 1)
        exp_w = self.luts["exp_q14"][diff_q12].to(torch.int64)
        exp_w = exp_w.masked_fill(causal_mask.unsqueeze(0), 0)
        denom = exp_w.sum(dim=-1, keepdim=True).clamp(min=1)
        p_i8 = torch.clamp((exp_w * 127 + (denom // 2)) // denom, 0, 127).to(torch.int8).contiguous()

        v_full_h = v_full.repeat_interleave(self.gqa, dim=1) if self.gqa > 1 else v_full
        v_q9 = (v_full_h >> 5).clamp(-16255, 16255)
        v_hi = torch.div(v_q9, 128, rounding_mode="trunc").to(torch.int8)
        v_lo = (v_q9 - v_hi.to(torch.int32) * 128).to(torch.int8)
        v_hi_ht = v_hi.permute(1, 2, 0).contiguous()
        v_lo_ht = v_lo.permute(1, 2, 0).contiguous()

        pv_hi = batched_exact_int8_mm(p_i8, v_hi_ht)
        pv_lo = batched_exact_int8_mm(p_i8, v_lo_ht)
        pv_i32 = pv_hi * 128 + pv_lo
        attn_q14 = torch.div(pv_i32.to(torch.int64) * 32 + 63, 127, rounding_mode="trunc").to(torch.int32)
        attn_q14 = attn_q14.permute(1, 0, 2).reshape(S_q, self.D).contiguous()

        if trace_layer is not None:
            trace_layer["attn"] = {
                "q_i8": q_ht,
                "k_i8": k_ht,
                "qk_i32": qk_i32,
                "exp_idx": diff_q12.to(torch.int32),
                "p_i8": p_i8,
                "v_hi_i8": v_hi_ht,
                "v_lo_i8": v_lo_ht,
                "pv_hi_i32": pv_hi,
                "pv_lo_i32": pv_lo,
            }
        return attn_q14

    def forward_tokens(self, token_ids: torch.Tensor, kv_cache=None, record_trace=False):
        if token_ids.ndim == 2:
            assert token_ids.shape[0] == 1
            token_ids = token_ids[0]
        S = token_ids.shape[0]
        pos_offset = 0 if kv_cache is None else kv_cache[0][0].shape[0]

        h_q14 = self.embed_q14[token_ids].clone()
        new_kv = [] if kv_cache is not None or not record_trace else None
        trace = {"seq_tokens": token_ids.detach().cpu().tolist(), "embed_q14": h_q14.clone(), "layers": []} if record_trace else None

        for l_idx, ld in enumerate(self.layers):
            t_l = {} if record_trace else None
            if record_trace:
                t_l["res_in_q14"] = h_q14.clone()

            h_norm = exact_rmsnorm_q14(h_q14, ld["in_ln_gamma"], self.luts["inv_rms_q14"], trace=t_l, name="in_rmsnorm")

            q = exact_linear_q14(h_norm, ld["q_proj_w"], ld["q_proj_mw"], ld["q_proj_b"], trace=t_l, name="q_proj")
            k = exact_linear_q14(h_norm, ld["k_proj_w"], ld["k_proj_mw"], ld["k_proj_b"], trace=t_l, name="k_proj")
            v = exact_linear_q14(h_norm, ld["v_proj_w"], ld["v_proj_mw"], ld["v_proj_b"], trace=t_l, name="v_proj")

            q_rot = apply_exact_rope_q14(q.reshape(S, self.H, self.hd), self.cos_q14, self.sin_q14, pos_offset)
            k_rot = apply_exact_rope_q14(k.reshape(S, self.H_kv, self.hd), self.cos_q14, self.sin_q14, pos_offset)
            v_3d = v.reshape(S, self.H_kv, self.hd)

            if kv_cache is not None:
                k_full = torch.cat([kv_cache[l_idx][0], k_rot], dim=0)
                v_full = torch.cat([kv_cache[l_idx][1], v_3d], dim=0)
            else:
                k_full, v_full = k_rot, v_3d
            if new_kv is not None:
                new_kv.append((k_full, v_full))

            attn_out = self._exact_attention(q_rot, k_full, v_full, pos_offset, trace_layer=t_l)
            o_out = exact_linear_q14(attn_out, ld["o_proj_w"], ld["o_proj_mw"], ld["o_proj_b"], trace=t_l, name="o_proj")
            h_q14 = h_q14 + o_out

            h_norm2 = exact_rmsnorm_q14(h_q14, ld["post_ln_gamma"], self.luts["inv_rms_q14"], trace=t_l, name="post_rmsnorm")
            gate = exact_linear_q14(h_norm2, ld["gate_proj_w"], ld["gate_proj_mw"], ld["gate_proj_b"], trace=t_l, name="gate_proj")
            up = exact_linear_q14(h_norm2, ld["up_proj_w"], ld["up_proj_mw"], ld["up_proj_b"], trace=t_l, name="up_proj")

            gate_idx = torch.clamp((gate >> 5) + 32768, 0, LUT_SIZE - 1).to(torch.int64)
            silu_q9 = self.luts["silu_q9"][gate_idx].to(torch.int64)
            swiglu_q14 = ((silu_q9 * up.to(torch.int64) + 256) >> 9).to(torch.int32)
            if record_trace:
                t_l["silu"] = {"idx_u16": gate_idx.to(torch.int32), "swiglu_q14": swiglu_q14}

            down = exact_linear_q14(swiglu_q14, ld["down_proj_w"], ld["down_proj_mw"], ld["down_proj_b"], trace=t_l, name="down_proj")
            h_q14 = h_q14 + down

            if record_trace:
                t_l["res_out_q14"] = h_q14.clone()
                trace["layers"].append(t_l)

        h_final = exact_rmsnorm_q14(h_q14, self.final_ln_gamma, self.luts["inv_rms_q14"], trace=trace, name="final_rmsnorm")
        logits_q14 = exact_linear_q14(h_final, self.lm_head_w, self.lm_head_mw, None, trace=trace, name="lm_head")
        if record_trace:
            trace["logits_q14"] = logits_q14
        return logits_q14, new_kv, trace

    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 48,
        client_seed: bytes = b"",
        temp_q10: int = 0,
        top_p_q14: int = 16384,
    ):
        logits, kv, _ = self.forward_tokens(prompt_ids, kv_cache=None, record_trace=False)
        gen_tokens = []
        decode_logits = []
        next_tok = sample_deterministic_i32(logits[-1], self.luts["exp_q14"], client_seed, 0, temp_q10, top_p_q14)
        gen_tokens.append(next_tok)
        decode_logits.append(logits[-1].clone())

        for step_i in range(1, max_new_tokens):
            t_in = torch.tensor([next_tok], device=self.device, dtype=torch.long)
            logits, kv, _ = self.forward_tokens(t_in, kv_cache=kv, record_trace=False)
            next_tok = sample_deterministic_i32(logits[-1], self.luts["exp_q14"], client_seed, step_i, temp_q10, top_p_q14)
            gen_tokens.append(next_tok)
            decode_logits.append(logits[-1].clone())

        return gen_tokens, torch.stack(decode_logits, dim=0)
