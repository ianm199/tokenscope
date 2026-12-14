"""
TokenScope TS03 Compressed Witness Arena Layout (Virtual _c Complements + Real-Model Bounds).

Upgrades over TS02 layout:
  1. Virtual range-check complements: deletes ALL 24+ `_c` complement slices from
     `U16_POOL`, replacing them with a public piecewise-constant slice bound table
     `u16_bounds[slice_name] = C_s` checked via a second GKR-LogUp tree `gkr:u16_c`
     over the virtual array `B[i] - U16_POOL[i]`. Cuts U16_POOL by ~30%.
  2. Real-model activation bounds (verified empirically across all 30 layers of
     SmolLM2-135M-Instruct):
       - RMSNorm `h_q12` in [-2^30, 2^30) (`h_q12_hi <= 32767`)
       - ActQuant `|H|` in [0, 2^30) (`ab_p_hi <= 16383`), `step - 1` in [0, 2^24)
         (2 limbs), `qrem_p`/`qrem_m` in [0, 2^25) (2 limbs)
       - Attention `exp_diff` clamped to [0, 65535] via boolean indicator `ed_clamped`
         and 2-limb non-negative overflow `(ed_ov_lo, ed_ov_hi)`.
"""
import numpy as np

from tokenscope.canonical_luts import LUT_SIZE
from tokenscope.ts02_field import P, FP2_ZERO, FP2_ONE, fp2_add, fp2_mul
from tokenscope.ts02_pcs import _eval_eq_point
from tokenscope.ts02_sumcheck import WitnessArenaLayout, _next_pow2


def build_ts03_main_layout(arch: dict, S: int, Sg: int, lut_size: int = LUT_SIZE):
    """
    Deterministic TS03 witness arena layout shared identically by Prover and Rust/WASM Verifier.
    Returns (main_layout, u16_inner, u16_bounds) where u16_bounds maps each slice name in
    u16_inner to its integer upper bound C_s in [0, 65535].
    """
    L = int(arch["n_layers"])
    D = int(arch["D"])
    D_ffn = int(arch["D_ffn"])
    H = int(arch["H"])
    H_kv = int(arch["H_kv"])
    hd = D // H
    D_kv = H_kv * hd
    V = int(arch["vocab_size"])

    S_p, Sg_p = _next_pow2(S), _next_pow2(Sg)
    D_p, Dkv_p, Dffn_p, V_p = _next_pow2(D), _next_pow2(D_kv), _next_pow2(D_ffn), _next_pow2(V)
    H_p, Hkv_p, hd_p = _next_pow2(H), _next_pow2(H_kv), _next_pow2(hd)

    u16_specs = []
    u16_bounds = {}
    other_specs = [("res_0", S_p * D_p)]

    def _add_u(name: str, length: int, upper: int = 65535):
        u16_specs.append((name, length))
        u16_bounds[name] = int(upper)

    def _add_aq(prefix: str, R_p: int, C_p: int):
        other_specs.append((f"{prefix}:x_i8", R_p * C_p))
        other_specs.append((f"{prefix}:step", R_p))
        other_specs.append((f"{prefix}:qrem", R_p * C_p))
        other_specs.append((f"{prefix}:sgn", R_p * C_p))
        other_specs.append((f"{prefix}:abs_h", R_p * C_p))
        # Bounded slices (virtual upper bounds enforced via gkr:u16_c!)
        _add_u(f"{prefix}:x_off", R_p * C_p, 254)
        _add_u(f"{prefix}:step_m1_lo", R_p, 65535)
        _add_u(f"{prefix}:step_m1_hi", R_p, 255)      # step in [1, 2^24]
        _add_u(f"{prefix}:s_neg", R_p * C_p, 1)
        _add_u(f"{prefix}:qrem_p_lo", R_p * C_p, 65535)
        _add_u(f"{prefix}:qrem_p_hi", R_p * C_p, 511)  # 2*step < 2^25
        _add_u(f"{prefix}:qrem_m_lo", R_p * C_p, 65535)
        _add_u(f"{prefix}:qrem_m_hi", R_p * C_p, 511)
        _add_u(f"{prefix}:ab_p_lo", R_p * C_p, 65535)
        _add_u(f"{prefix}:ab_p_hi", R_p * C_p, 16383)  # |H| < 2^30
        _add_u(f"{prefix}:ab_m_lo", R_p * C_p, 65535)
        _add_u(f"{prefix}:ab_m_hi", R_p * C_p, 32767)  # 127*step - |H| < 2^31

    def _add_lin(prefix: str, N_p: int, K_p: int, share_input_from=None):
        if share_input_from is None:
            _add_aq(prefix, S_p, K_p)
        other_specs.append((f"{prefix}:y_i32", S_p * N_p))
        other_specs.append((f"{prefix}:y_q14", S_p * N_p))
        _add_u(f"{prefix}:r_hi", S_p * N_p, 63)
        _add_u(f"{prefix}:r_lo", S_p * N_p, 65535)
        _add_u(f"{prefix}:y_hi", S_p * N_p, 32767)
        _add_u(f"{prefix}:y_lo", S_p * N_p, 65535)

    def _add_rmsnorm(prefix: str):
        other_specs.append((f"{prefix}:h_q12", S_p * D_p))
        _add_u(f"{prefix}:r_q12", S_p * D_p, 3)
        _add_u(f"{prefix}:h_q12_lo", S_p * D_p, 65535)
        _add_u(f"{prefix}:h_q12_hi", S_p * D_p, 32767)  # h_q12 in [-2^30, 2^30)
        other_specs.append((f"{prefix}:sum_sq", S_p))
        other_specs.append((f"{prefix}:inv_rms", S_p))
        other_specs.append((f"{prefix}:normed", S_p * D_p))
        other_specs.append((f"{prefix}:out_q14", S_p * D_p))
        _add_u(f"{prefix}:rem_n", S_p * D_p, 16383)
        _add_u(f"{prefix}:rem_g", S_p * D_p, 16383)
        _add_u(f"{prefix}:n_lo", S_p * D_p, 65535)
        _add_u(f"{prefix}:n_hi", S_p * D_p, 32767)

    for l in range(L):
        _add_rmsnorm(f"L{l}:in_norm")
        _add_lin(f"L{l}:q_proj", D_p, D_p)
        _add_lin(f"L{l}:k_proj", Dkv_p, D_p, share_input_from=f"L{l}:q_proj")
        _add_lin(f"L{l}:v_proj", Dkv_p, D_p, share_input_from=f"L{l}:q_proj")

        for rp_pfx, dim_p in ((f"L{l}:q_rope", D_p), (f"L{l}:k_rope", Dkv_p)):
            other_specs.append((f"{rp_pfx}:rot", S_p * dim_p))
            other_specs.append((f"{rp_pfx}:swap", S_p * dim_p))
            _add_u(f"{rp_pfx}:rem", S_p * dim_p, 16383)

        _add_aq(f"L{l}:qaq", S_p * H_p, hd_p)
        _add_aq(f"L{l}:kaq", S_p * Hkv_p, hd_p)
        other_specs.append((f"L{l}:qk_i32", H_p * S_p * S_p))
        other_specs.append((f"L{l}:t1", H_p * S_p * S_p))
        _add_u(f"L{l}:rem_t1", H_p * S_p * S_p, 65535)
        _add_u(f"L{l}:t1_lo", H_p * S_p * S_p, 65535)
        _add_u(f"L{l}:t1_hi", H_p * S_p * S_p, 32767)
        other_specs.append((f"L{l}:score", H_p * S_p * S_p))
        _add_u(f"L{l}:rem_sc", H_p * S_p * S_p, 16383)
        _add_u(f"L{l}:sc_lo", H_p * S_p * S_p, 65535)
        _add_u(f"L{l}:sc_hi", H_p * S_p * S_p, 32767)
        other_specs.append((f"L{l}:max_s", H_p * S_p))
        _add_u(f"L{l}:exp_diff", H_p * S_p * S_p, 65535)
        _add_u(f"L{l}:ed_clamped", H_p * S_p * S_p, 1)
        _add_u(f"L{l}:ed_ov_lo", H_p * S_p * S_p, 65535)
        _add_u(f"L{l}:ed_ov_hi", H_p * S_p * S_p, 32767)
        other_specs.append((f"L{l}:exp_w_raw", H_p * S_p * S_p))
        other_specs.append((f"L{l}:exp_w", H_p * S_p * S_p))
        other_specs.append((f"L{l}:denom", H_p * S_p))
        other_specs.append((f"L{l}:acc_v", H_p * S_p * hd_p))
        other_specs.append((f"L{l}:r_attn", H_p * S_p * hd_p))
        other_specs.append((f"L{l}:sgn_a", H_p * S_p * hd_p))
        other_specs.append((f"L{l}:abs_acc", H_p * S_p * hd_p))
        _add_u(f"L{l}:s_neg_a", H_p * S_p * hd_p, 1)
        _add_u(f"L{l}:aa_lo", H_p * S_p * hd_p, 65535)
        _add_u(f"L{l}:aa_mid", H_p * S_p * hd_p, 65535)
        _add_u(f"L{l}:aa_hi", H_p * S_p * hd_p, 65535)
        _add_u(f"L{l}:ra_p_hi", H_p * S_p * hd_p, 65535)
        _add_u(f"L{l}:ra_p_lo", H_p * S_p * hd_p, 65535)
        _add_u(f"L{l}:ra_m_hi", H_p * S_p * hd_p, 65535)
        _add_u(f"L{l}:ra_m_lo", H_p * S_p * hd_p, 65535)
        other_specs.append((f"L{l}:attn_out", S_p * D_p))

        _add_lin(f"L{l}:o_proj", D_p, D_p)
        other_specs.append((f"L{l}:res_mid", S_p * D_p))
        _add_rmsnorm(f"L{l}:post_norm")
        _add_lin(f"L{l}:gate_proj", Dffn_p, D_p)
        _add_lin(f"L{l}:up_proj", Dffn_p, D_p, share_input_from=f"L{l}:gate_proj")
        _add_u(f"L{l}:silu_idx", S_p * Dffn_p, 65535)
        _add_u(f"L{l}:r_g", S_p * Dffn_p, 31)
        other_specs.append((f"L{l}:silu_val", S_p * Dffn_p))
        other_specs.append((f"L{l}:swiglu_q14", S_p * Dffn_p))
        _add_u(f"L{l}:rem_sw", S_p * Dffn_p, 511)
        _add_lin(f"L{l}:down_proj", D_p, Dffn_p)
        other_specs.append((f"res_{l + 1}", S_p * D_p))

    _add_rmsnorm("final_norm")
    _add_lin("lm_head", V_p, D_p)
    _add_u("am_hi", Sg_p * V_p, 16383)
    _add_u("am_lo", Sg_p * V_p, 65535)

    u16_inner = WitnessArenaLayout(u16_specs)
    top_specs = [("U16_POOL", u16_inner.total_pow2)] + other_specs + [
        ("m_u16", lut_size),
        ("m_u16_c", lut_size),
        ("silu_q_idx", _next_pow2(L * S_p * Dffn_p)),
        ("silu_q_val", _next_pow2(L * S_p * Dffn_p)),
        ("m_silu", lut_size),
        ("exp_q_idx", _next_pow2(L * H_p * S_p * S_p)),
        ("exp_q_val", _next_pow2(L * H_p * S_p * S_p)),
        ("m_exp", lut_size),
    ]
    main_layout = WitnessArenaLayout(top_specs)
    return main_layout, u16_inner, u16_bounds


def build_u16_bounds_array(u16_inner: WitnessArenaLayout, u16_bounds: dict) -> np.ndarray:
    """Build the deterministic integer upper-bound vector B[0..u16_inner.total_pow2-1]."""
    b = np.zeros(u16_inner.total_pow2, dtype=np.int64)
    for name, info in u16_inner.slices.items():
        off = info["offset"]
        sz = info["pow2_len"]
        b[off : off + sz] = int(u16_bounds[name])
    return b


def eval_u16_bounds_mle(u16_inner: WitnessArenaLayout, u16_bounds: dict, r_vec: list):
    """
    Evaluate MLE of the piecewise-constant upper-bound vector B over U16_POOL at r_vec
    in O(#slices * log_total) time — zero allocation, mirrored identically in Rust/WASM!
    """
    acc = FP2_ZERO
    for name, info in u16_inner.slices.items():
        c = int(u16_bounds[name])
        if c == 0:
            continue
        k = info["log_len"]
        hi_bits = u16_inner.high_bits_for(name)
        w_hi = _eval_eq_point(hi_bits, r_vec[k:])
        acc = fp2_add(acc, fp2_mul((c, 0), w_hi))
    return acc
