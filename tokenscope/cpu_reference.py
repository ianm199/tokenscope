"""
Pure-integer NumPy CPU reference implementation of TokenScope TS02 exact arithmetic.

Requires zero GPU / PyTorch / CUDA. Used for:
  1. Cross-platform determinism verification (CPU == NVIDIA L4 == NVIDIA T4).
  2. Fast (< 1 s) unit testing and fuzzing of every fused CUDA kernel and TS02 layer.
"""
import math
import numpy as np
from tokenscope.canonical_luts import Q_BITS, Q_SCALE, LUT_SIZE

SHIFT_W = 22


def cpu_quantize_act_per_token_q14(x_q14: np.ndarray):
    x64 = x_q14.astype(np.int64)
    amax = np.max(np.abs(x64), axis=1, keepdims=True)
    step = np.maximum(1, (amax + 126) // 127)
    half = step // 2
    num = np.where(x64 >= 0, x64 + half, x64 - half)
    # Truncating division toward zero (matches C/CUDA `/` and torch.div(..., rounding_mode='trunc'))
    q = np.sign(num) * (np.abs(num) // step)
    q = np.clip(q, -127, 127).astype(np.int8)
    return q, step[:, 0].astype(np.int32)


def cpu_exact_linear_q14(x_i8: np.ndarray, step_x: np.ndarray, w_i8: np.ndarray, mult_w: np.ndarray, bias_q14=None):
    y_i32 = (x_i8.astype(np.int64) @ w_i8.astype(np.int64).T).astype(np.int64)
    prod = y_i32 * step_x.astype(np.int64)[:, None] * mult_w.astype(np.int64)[None, :]
    y_q14 = ((prod + (1 << (SHIFT_W - 1))) >> SHIFT_W).astype(np.int32)
    if bias_q14 is not None:
        y_q14 = (y_q14.astype(np.int64) + bias_q14.astype(np.int64)[None, :]).astype(np.int32)
    return y_q14


def cpu_exact_rmsnorm_q14(x_q14: np.ndarray, gamma_q14: np.ndarray, lut_inv_rms: np.ndarray):
    S, D = x_q14.shape
    x_q12 = (x_q14.astype(np.int64) >> 2)
    ms = np.maximum(1, np.sum(x_q12 * x_q12, axis=1) // D)
    inv_rms = np.empty(S, dtype=np.int64)
    for t in range(S):
        v = int(ms[t])
        e = v.bit_length() - 1
        e_even = e & ~1
        sh = e_even - 14
        mant = (v >> sh) if sh >= 0 else (v << (-sh))
        mant = max(1, min(65535, mant))
        base_inv = int(lut_inv_rms[mant])
        sh_out = 12 - (e_even >> 1)
        inv_rms[t] = (base_inv << sh_out) if sh_out >= 0 else (base_inv >> (-sh_out))
    normed = (x_q14.astype(np.int64) * inv_rms[:, None] + 8192) >> 14
    out_q14 = ((normed * gamma_q14.astype(np.int64)[None, :] + 8192) >> 14).astype(np.int32)
    return out_q14


def cpu_apply_rope_q14(x_q14: np.ndarray, cos_q14: np.ndarray, sin_q14: np.ndarray, pos_ids: np.ndarray):
    M, H, hd = x_q14.shape
    half = hd // 2
    c = cos_q14[pos_ids].astype(np.int64)[:, None, :]
    s = sin_q14[pos_ids].astype(np.int64)[:, None, :]
    x64 = x_q14.astype(np.int64)
    rot = np.concatenate([-x64[:, :, half:], x64[:, :, :half]], axis=-1)
    return ((x64 * c + rot * s + 8192) >> 14).astype(np.int32)


def cpu_exact_flash_attn(
    q_i8: np.ndarray,       # [M, H, hd]
    q_step: np.ndarray,     # [M, H]
    k_i8_cache: np.ndarray, # [B, max_pos, H_kv, hd]
    k_step_cache: np.ndarray, # [B, max_pos, H_kv]
    v_q14_cache: np.ndarray,  # [B, max_pos, H_kv, hd]
    pos_ids: np.ndarray,    # [M]
    seq_ids: np.ndarray,    # [M]
    lut_exp_q14: np.ndarray,
    H: int,
    H_kv: int,
    hd: int,
):
    M = q_i8.shape[0]
    gqa = H // H_kv
    inv_sqrt_hd_q14 = int(round((1.0 / math.sqrt(hd)) * Q_SCALE))
    out = np.empty((M, H, hd), dtype=np.int32)
    for m in range(M):
        seq = int(seq_ids[m])
        k_len = int(pos_ids[m]) + 1
        for h in range(H):
            kv_h = h // gqa
            q_vec = q_i8[m, h].astype(np.int64)
            qs = int(q_step[m, h])
            k_mat = k_i8_cache[seq, :k_len, kv_h].astype(np.int64)  # [k_len, hd]
            ks = k_step_cache[seq, :k_len, kv_h].astype(np.int64)   # [k_len]
            dots = k_mat @ q_vec                                    # [k_len]
            sc = ((dots * qs * ks) >> 16)
            sc = (sc * inv_sqrt_hd_q14) >> 14
            max_s = int(np.max(sc))
            diff = np.clip(max_s - sc, 0, LUT_SIZE - 1)
            w = lut_exp_q14[diff].astype(np.int64)                  # [k_len]
            denom = max(1, int(np.sum(w)))
            v_mat = v_q14_cache[seq, :k_len, kv_h].astype(np.int64) # [k_len, hd]
            acc = w @ v_mat                                         # [hd]
            half = denom >> 1
            res = np.where(acc >= 0, (acc + half) // denom, -((-acc + half) // denom))
            out[m, h] = res.astype(np.int32)
    return out


def cpu_swiglu_q14(gate_q14: np.ndarray, up_q14: np.ndarray, lut_silu_q9: np.ndarray):
    idx = np.clip((gate_q14.astype(np.int64) >> 5) + 32768, 0, LUT_SIZE - 1)
    s9 = lut_silu_q9[idx].astype(np.int64)
    return ((s9 * up_q14.astype(np.int64) + 256) >> 9).astype(np.int32)
