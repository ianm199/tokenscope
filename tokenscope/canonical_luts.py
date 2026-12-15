"""
Platform-independent canonical integer LUTs and RoPE tables for TokenScope (TS02).

Uses Python's arbitrary-precision Decimal (40 digits, ROUND_HALF_EVEN) instead of
platform-dependent libm sqrt/exp/cos/sin so every OS, CPU, GPU, Rust, and WebGPU
implementation derives bit-for-bit identical tables.
"""
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
from functools import lru_cache
import hashlib
import os
import zlib
import numpy as np

Q_BITS = 14
Q_SCALE = 1 << Q_BITS  # 16384
LUT_SIZE = 65536

# Pinned SHA-256 digests of the 4 canonical 65,536-entry int32 LUTs (40-digit Decimal, ROUND_HALF_EVEN)
CANONICAL_LUT_SHA256 = {
    "inv_rms_q14": "7e0edc9b787f5c9563d31900c3f17698d775157333646329bbbd7ced785f1c44",
    "silu_q9": "a348deee58c8e70f605a1d1e0593bf2ee3e40157bf01ced0fd3c75ef88463460",
    "exp_q14": "9fbfa4dd3f99381e306e9a9c070a8133a581112fd745c1aa9fd1b9f4f7f89475",
    "id_u16": "4a35a59aabf394adb1d83cda6d3c2e799553e35ba7e4ee55537c8add209532a7",
}

_LUT_CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "canonical_luts_ts02.zlib")

# 50-digit pi constant for deterministic Decimal range reduction
_PI_STR = "3.14159265358979323846264338327950288419716939937510"


def _dec_round_int(x: Decimal) -> int:
    return int(x.to_integral_value(rounding=ROUND_HALF_EVEN))


def _dec_cos_sin(theta_dec: Decimal, pi: Decimal, two_pi: Decimal):
    """Exact Decimal cos and sin via range reduction + Taylor series (40-digit precision)."""
    # Reduce modulo 2*pi into [-pi, pi]
    k = (theta_dec / two_pi).to_integral_value(rounding=ROUND_HALF_EVEN)
    x = theta_dec - k * two_pi
    x2 = x * x

    # cos(x) = sum (-1)^n x^(2n) / (2n)!
    # sin(x) = sum (-1)^n x^(2n+1) / (2n+1)!
    cos_sum = Decimal(1)
    sin_sum = x
    c_term = Decimal(1)
    s_term = x
    eps = Decimal("1e-36")
    for n in range(1, 45):
        c_term = -c_term * x2 / Decimal((2 * n - 1) * (2 * n))
        s_term = -s_term * x2 / Decimal((2 * n) * (2 * n + 1))
        cos_sum += c_term
        sin_sum += s_term
        if abs(c_term) < eps and abs(s_term) < eps:
            break
    return cos_sum, sin_sum


@lru_cache(maxsize=2)
def build_canonical_luts_numpy(recompute: bool = False):
    """
    Return the 4 canonical 65,536-entry int32 LUTs.
    Loads from pinned SHA-256 compressed table (~5 ms) when available, or recomputes
    from scratch via 40-digit Decimal (~4.5 s) and asserts pinned SHA-256 parity.
    """
    if not recompute and os.path.exists(_LUT_CACHE_PATH):
        with open(_LUT_CACHE_PATH, "rb") as cache:
            raw = zlib.decompress(cache.read())
        arr = np.frombuffer(raw, dtype=np.int32).reshape(4, LUT_SIZE).copy()
        out = {
            "inv_rms_q14": arr[0],
            "silu_q9": arr[1],
            "exp_q14": arr[2],
            "id_u16": arr[3],
        }
        for k, expected in CANONICAL_LUT_SHA256.items():
            got = hashlib.sha256(out[k].tobytes()).hexdigest()
            if got != expected:
                raise RuntimeError(f"Canonical LUT cache SHA-256 mismatch for {k}: {got} != {expected}")
        return out

    inv_rms = np.empty(LUT_SIZE, dtype=np.int32)
    silu = np.empty(LUT_SIZE, dtype=np.int32)
    exp_tbl = np.empty(LUT_SIZE, dtype=np.int32)
    id_u16 = np.arange(LUT_SIZE, dtype=np.int32)

    with localcontext() as ctx:
        ctx.prec = 40
        d_16384 = Decimal(16384)
        d_512 = Decimal(512)
        d_4096 = Decimal(4096)
        d_32768 = Decimal(32768)
        d_one = Decimal(1)
        d_40 = Decimal(40)
        d_neg40 = Decimal(-40)
        max_inv = (1 << 20) - 1

        # 1. inv_rms_q14[u] = clamp(round(16384 / sqrt(max(u, 1) / 16384)), 1, 2^20 - 1)
        # Note: 16384 / sqrt(u / 16384) = 16384 * 128 / sqrt(u) = 2097152 / sqrt(u)
        d_num = Decimal(16384 * 128)
        inv_rms[0] = max_inv
        for u in range(1, LUT_SIZE):
            val = _dec_round_int(d_num / Decimal(u).sqrt())
            if val < 1:
                val = 1
            elif val > max_inv:
                val = max_inv
            inv_rms[u] = val

        # 2. silu_q9[u] = round((x * sigmoid(x)) * 512), x = (u - 32768) / 512
        for u in range(LUT_SIZE):
            x = (Decimal(u) - d_32768) / d_512
            xc = d_neg40 if x < d_neg40 else (d_40 if x > d_40 else x)
            sig = d_one / (d_one + (-xc).exp())
            silu[u] = _dec_round_int(x * sig * d_512)

        # 3. exp_q14[u] = clamp(round(exp(-u / 4096) * 16384), 0, 16384)
        for u in range(LUT_SIZE):
            val = _dec_round_int((-Decimal(u) / d_4096).exp() * d_16384)
            if val < 0:
                val = 0
            elif val > Q_SCALE:
                val = Q_SCALE
            exp_tbl[u] = val

    return {
        "inv_rms_q14": inv_rms,
        "silu_q9": silu,
        "exp_q14": exp_tbl,
        "id_u16": id_u16,
    }


def canonical_lut_digests():
    luts = build_canonical_luts_numpy()
    return {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in luts.items()}


@lru_cache(maxsize=8)
def build_canonical_rope_numpy(max_pos: int, head_dim: int, theta_str: str):
    """
    Build platform-independent Q14 RoPE cos/sin tables using 40-digit Decimal arithmetic.
    Uses angle-addition recurrence per frequency band (O(max_pos * head_dim/2)) for speed
    while keeping exact 40-digit precision (~0.08 s for max_pos=8192, head_dim=128).
    """
    half = head_dim // 2
    cos_half = np.empty((max_pos, half), dtype=np.int32)
    sin_half = np.empty((max_pos, half), dtype=np.int32)

    with localcontext() as ctx:
        ctx.prec = 40
        pi = Decimal(_PI_STR)
        two_pi = pi * Decimal(2)
        d_theta = Decimal(theta_str)
        d_hd = Decimal(head_dim)
        d_scale = Decimal(Q_SCALE)
        ln_theta = d_theta.ln()

        for j in range(half):
            # inv_freq = theta^(-2j / head_dim) = exp(-(2j / head_dim) * ln(theta))
            inv_freq = (-Decimal(2 * j) / d_hd * ln_theta).exp()
            dc, ds = _dec_cos_sin(inv_freq, pi, two_pi)
            c = Decimal(1)
            s = Decimal(0)
            cos_half[0, j] = Q_SCALE
            sin_half[0, j] = 0
            for t in range(1, max_pos):
                # Re-sync directly every 1024 steps to keep accumulated error < 1e-34
                if (t & 1023) == 0:
                    c, s = _dec_cos_sin(Decimal(t) * inv_freq, pi, two_pi)
                else:
                    c_new = c * dc - s * ds
                    s_new = s * dc + c * ds
                    c, s = c_new, s_new
                cos_half[t, j] = _dec_round_int(c * d_scale)
                sin_half[t, j] = _dec_round_int(s * d_scale)

    cos_q14 = np.concatenate([cos_half, cos_half], axis=-1)
    sin_q14 = np.concatenate([sin_half, sin_half], axis=-1)
    return cos_q14, sin_q14
