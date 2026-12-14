"""
TokenScope TS02 Sound Composed Proof-of-Inference Protocol over F_{p^2}.

Complete zero-gap end-to-end cryptographic wiring for Exact-INT8 Transformers:
  1. F_{p^2} (p = 2^61 - 1, u^2 + 1 = 0, ~122-bit field soundness) challenges throughout.
  2. Two-phase transparent Reed-Solomon Ligero Merkle PCS (rate 1/8, SHA-256 Merkle tree)
     committing ALL intermediate wires and LUT multiplicities in W_main BEFORE any
     challenge, and ALL LogUp inverses in W_inv AFTER (alpha, beta) are squeezed.
  3. Zero unconstrained witness wires across the entire forward pass:
     - Public embed_q14[seq_tokens] -> res_0
     - RMSNorm: res = 4*h_q12 + r_q12 -> sum_d h_q12^2 == sum_sq -> exact O(S) inv_rms_q14
       LUT + shift check -> normed * 16384 + rem_n == res * inv_rms + 8192 ->
       out_q14 * 16384 + rem_g == normed * gamma_pub + 8192 (binds public gamma + inv_rms LUT)
     - Activation Quantization: H == x_i8 * step + qrem with x_i8 in [-127..127],
       |2*qrem| <= step, and boolean-point amax witness proving exact minimal step
     - Linear Matmul: Y_i32 == X_i8 @ W_pub^T (opens public W_i8 directly)
     - Scale-Bind + Bias: 2^22*(Y_q14 - B_pub) + r_hi*65536 + r_lo == Y_i32*step*mw_pub + 2^21
       with r_hi in [0..63], r_lo in [0..65535], |Y_q14| < 2^30 (zero M61 wraparound!)
     - RoPE: q_rot/k_rot bound to q/k and public cos_q14, sin_q14 (exact half-swap check)
     - Exact 14-bit Causal Attention: q_i8 @ k_i8^T -> score_q12 -> causal exp_q14 LUT ->
       denom & acc_v = exp_w @ v_q14 -> attn_out * denom + r_attn == acc_v (|2*r_attn| <= denom)
     - SwiGLU: gate -> exact clamped silu_idx -> public silu_q9 LUT -> swiglu * 512 + rem == silu*up + 256
     - Residual adds: res_mid == res_in + o_out, res_out == res_mid + down_out
     - Strict lowest-ID Argmax: logits[g0+i, gen_tokens[i]] == claimed_max[i] at exact
       boolean coordinates, and claimed_max[i] - logits[g0+i, v] - 1[v < gen_tokens[i]] in [0..2^30)
  4. Sound 2-Phase LogUp-PIOP with explicit zerocheck H * denom == 1 for id_u16, silu_q9, and exp_q14.
"""
import hashlib
import math
import time
import numpy as np

from tokenscope.canonical_luts import Q_BITS, Q_SCALE, LUT_SIZE, build_canonical_luts_numpy, build_canonical_rope_numpy
from tokenscope.cpu_reference import (
    SHIFT_W,
    cpu_quantize_act_per_token_q14,
    cpu_apply_rope_q14,
)
from tokenscope.ts02_field import (
    P,
    FP2_ZERO,
    FP2_ONE,
    fp2_add,
    fp2_sub,
    fp2_mul,
    fp2_neg,
    fp2_from_i64,
    fp2_arr_add,
    fp2_arr_sub,
    fp2_arr_mul,
    fp2_arr_from_i64,
    fp2_eq_table,
    TS02Transcript,
)
from tokenscope.ts02_pcs import (
    LigeroCommitment,
    pcs_batch_open,
    pcs_batch_verify,
    _dot_fp2,
    _eval_eq_point,
    PCS_NUM_QUERIES,
)
from tokenscope.ts02_sumcheck import (
    _next_pow2,
    WitnessArenaLayout,
    prove_general_sumcheck,
    verify_general_sumcheck,
    eval_mle_matrix_fp2,
    prove_matmul_fp2,
    verify_matmul_fp2,
    build_logup_inverses_fp2,
    prove_logup_piop,
    verify_logup_piop,
)

Y_Q14_OFFSET = 1 << 30
SCORE_OFFSET = 1 << 30


def _pad_mat_to_pow2(arr_2d: np.ndarray, pad_val: int = 0) -> np.ndarray:
    R, C = arr_2d.shape
    R_p, C_p = _next_pow2(R), _next_pow2(C)
    out = np.full((R_p, C_p), pad_val, dtype=np.int64)
    out[:R, :C] = arr_2d.astype(np.int64)
    return out.reshape(-1)


def _pad_vec_to_pow2(arr_1d: np.ndarray, pad_val: int = 0) -> np.ndarray:
    L = int(arr_1d.shape[0])
    L_p = _next_pow2(L)
    out = np.full(L_p, pad_val, dtype=np.int64)
    out[:L] = arr_1d.astype(np.int64)
    return out


def _eval_vec_mle_fp2(vec_i64: np.ndarray, r_vec: list):
    eq = fp2_eq_table(r_vec, length=len(vec_i64))
    return _dot_fp2(eq, fp2_arr_from_i64(vec_i64))


def _bool_pt(val: int, n_bits: int) -> list:
    return [FP2_ONE if ((val >> b) & 1) else FP2_ZERO for b in range(n_bits)]


def _expected_inv_rms_from_sum_sq(sum_sq_val: int, D: int, inv_rms_lut: np.ndarray) -> int:
    ms = max(1, int(sum_sq_val) // int(D))
    e = ms.bit_length() - 1
    e_even = e & ~1
    sh = e_even - 14
    mant = max(1, min(65535, (ms >> sh) if sh >= 0 else (ms << (-sh))))
    bi = int(inv_rms_lut[mant])
    sh_out = 12 - (e_even >> 1)
    return (bi << sh_out) if sh_out >= 0 else (bi >> (-sh_out))


class ExactInt8CpuModel:
    """Pure-integer CPU exact-INT8 Transformer model matching ExactInt8QwenModel bit-for-bit."""
    def __init__(self, n_layers: int, D: int, D_ffn: int, H: int, H_kv: int, vocab_size: int, seed: int = 42, max_seq_len: int = 64):
        rng = np.random.default_rng(seed)
        self.model_id = f"tokenscope-toy-{n_layers}L-d{D}"
        self.n_layers = n_layers
        self.D = D
        self.D_ffn = D_ffn
        self.H = H
        self.H_kv = H_kv
        self.hd = D // H
        self.D_kv = H_kv * self.hd
        self.gqa = H // H_kv
        self.vocab_size = vocab_size
        self.rope_theta = 1000000.0
        self.inv_sqrt_hd_q14 = int(round((1.0 / math.sqrt(self.hd)) * Q_SCALE))

        self.luts = build_canonical_luts_numpy()
        self.cos_q14, self.sin_q14 = build_canonical_rope_numpy(max_seq_len, self.hd, f"{self.rope_theta:.1f}")
        self.embed_q14 = rng.integers(-8000, 8000, size=(vocab_size, D), dtype=np.int32)

        self.layers = []
        for _ in range(n_layers):
            ld = {
                "in_ln_gamma": rng.integers(12000, 20000, size=(D,), dtype=np.int32),
                "post_ln_gamma": rng.integers(12000, 20000, size=(D,), dtype=np.int32),
            }
            for pname, N_out, K_in, has_b in [
                ("q_proj", D, D, True),
                ("k_proj", self.D_kv, D, True),
                ("v_proj", self.D_kv, D, True),
                ("o_proj", D, D, False),
                ("gate_proj", D_ffn, D, False),
                ("up_proj", D_ffn, D, False),
                ("down_proj", D, D_ffn, False),
            ]:
                ld[f"{pname}_w"] = rng.integers(-64, 65, size=(N_out, K_in), dtype=np.int8)
                ld[f"{pname}_mw"] = rng.integers(800, 3000, size=(N_out,), dtype=np.int32)
                ld[f"{pname}_b"] = rng.integers(-1000, 1000, size=(N_out,), dtype=np.int32) if has_b else None
            self.layers.append(ld)

        self.final_ln_gamma = rng.integers(12000, 20000, size=(D,), dtype=np.int32)
        self.lm_head_w = rng.integers(-64, 65, size=(vocab_size, D), dtype=np.int8)
        self.lm_head_mw = rng.integers(800, 3000, size=(vocab_size,), dtype=np.int32)
        self.model_digest = self.compute_digest()

    def compute_digest(self) -> str:
        h = hashlib.sha256()
        h.update(f"TS02:{self.n_layers}:{self.D}:{self.D_ffn}:{self.H}:{self.H_kv}:{self.vocab_size}:{SHIFT_W}:{self.rope_theta:.1f}".encode())
        for k in ("inv_rms_q14", "silu_q9", "exp_q14", "id_u16"):
            h.update(self.luts[k].tobytes())
        rp = min(1024, self.cos_q14.shape[0])
        h.update(self.cos_q14[:rp].tobytes())
        h.update(self.sin_q14[:rp].tobytes())
        h.update(self.embed_q14.tobytes())
        for ld in self.layers:
            h.update(ld["in_ln_gamma"].tobytes())
            h.update(ld["post_ln_gamma"].tobytes())
            for p in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                h.update(ld[f"{p}_w"].tobytes())
                h.update(ld[f"{p}_mw"].tobytes())
                if ld[f"{p}_b"] is not None:
                    h.update(b"\x01")
                    h.update(ld[f"{p}_b"].tobytes())
                else:
                    h.update(b"\x00")
        h.update(self.final_ln_gamma.tobytes())
        h.update(self.lm_head_w.tobytes())
        h.update(self.lm_head_mw.tobytes())
        return h.hexdigest()

    def forward_with_witness(self, seq_tokens: list) -> dict:
        S = len(seq_tokens)
        pos_ids = np.arange(S, dtype=np.int32)
        h = self.embed_q14[np.array(seq_tokens, dtype=np.int64)].copy()
        w = {"res_0": h.copy(), "layers": []}

        def _do_rmsnorm(x_q14, gamma_q14):
            x64 = x_q14.astype(np.int64)
            x_q12 = x64 >> 2
            r_q12 = x64 - (x_q12 << 2)
            sum_sq = np.sum(x_q12 * x_q12, axis=1)
            inv_rms = np.array([_expected_inv_rms_from_sum_sq(int(sum_sq[t]), self.D, self.luts["inv_rms_q14"]) for t in range(S)], dtype=np.int64)
            num_n = x64 * inv_rms[:, None] + 8192
            normed = num_n >> 14
            rem_n = num_n - (normed << 14)
            num_g = normed * gamma_q14.astype(np.int64)[None, :] + 8192
            out_q14 = (num_g >> 14).astype(np.int32)
            rem_g = num_g - (out_q14.astype(np.int64) << 14)
            return {
                "h_q12": x_q12,
                "r_q12": r_q12,
                "sum_sq": sum_sq,
                "inv_rms": inv_rms,
                "normed": normed,
                "rem_n": rem_n,
                "out_q14": out_q14,
                "rem_g": rem_g,
            }

        def _do_act_quant(x_q14):
            x_i8, step_x = cpu_quantize_act_per_token_q14(x_q14)
            x64 = x_q14.astype(np.int64)
            qrem = x64 - x_i8.astype(np.int64) * step_x.astype(np.int64)[:, None]
            # Exact argmax index per row proving minimal step
            abs_x = np.abs(x64)
            imax = np.argmax(abs_x, axis=1).astype(np.int64)
            h_max = np.array([int(x64[r, imax[r]]) for r in range(x64.shape[0])], dtype=np.int64)
            return {"x_in": x64, "x_i8": x_i8, "step_x": step_x, "qrem": qrem, "imax": imax, "h_max": h_max}

        def _do_linear(x_q14, w_i8, mw, bias):
            aq = _do_act_quant(x_q14)
            y_i32 = (aq["x_i8"].astype(np.int64) @ w_i8.astype(np.int64).T).astype(np.int64)
            num = y_i32 * aq["step_x"].astype(np.int64)[:, None] * mw.astype(np.int64)[None, :] + (1 << (SHIFT_W - 1))
            y_unb = num >> SHIFT_W
            rem = num - (y_unb << SHIFT_W)
            y_q14 = (y_unb + (bias.astype(np.int64)[None, :] if bias is not None else 0)).astype(np.int32)
            y_sh = y_q14.astype(np.int64) + Y_Q14_OFFSET
            aq.update({
                "y_i32": y_i32.astype(np.int32),
                "y_q14": y_q14,
                "r_hi": rem >> 16,
                "r_lo": rem & 65535,
                "y_hi": y_sh >> 16,
                "y_lo": y_sh & 65535,
            })
            return aq

        def _do_rope(x_2d, n_heads):
            x3 = x_2d.reshape(S, n_heads, self.hd).astype(np.int64)
            half = self.hd // 2
            x_swap = np.concatenate([-x3[:, :, half:], x3[:, :, :half]], axis=-1)
            c = self.cos_q14[pos_ids].astype(np.int64)[:, None, :]
            s = self.sin_q14[pos_ids].astype(np.int64)[:, None, :]
            num = x3 * c + x_swap * s + 8192
            rot = (num >> 14).astype(np.int32)
            rem = num - (rot.astype(np.int64) << 14)
            return {
                "rot": rot.reshape(S, n_heads * self.hd),
                "swap": x_swap.reshape(S, n_heads * self.hd),
                "rem": rem.reshape(S, n_heads * self.hd),
            }

        for l_idx, ld in enumerate(self.layers):
            lw = {}
            in_rm = _do_rmsnorm(h, ld["in_ln_gamma"])
            lw["in_norm"] = in_rm

            q_l = _do_linear(in_rm["out_q14"], ld["q_proj_w"], ld["q_proj_mw"], ld["q_proj_b"])
            k_l = _do_linear(in_rm["out_q14"], ld["k_proj_w"], ld["k_proj_mw"], ld["k_proj_b"])
            v_l = _do_linear(in_rm["out_q14"], ld["v_proj_w"], ld["v_proj_mw"], ld["v_proj_b"])
            lw["q_proj"], lw["k_proj"], lw["v_proj"] = q_l, k_l, v_l

            q_rp = _do_rope(q_l["y_q14"], self.H)
            k_rp = _do_rope(k_l["y_q14"], self.H_kv)
            lw["q_rope"], lw["k_rope"] = q_rp, k_rp

            # Exact 14-bit causal attention with full witness!
            qaq = _do_act_quant(q_rp["rot"].reshape(S * self.H, self.hd))
            kaq = _do_act_quant(k_rp["rot"].reshape(S * self.H_kv, self.hd))
            q_i8_3 = qaq["x_i8"].reshape(S, self.H, self.hd)
            q_st_2 = qaq["step_x"].reshape(S, self.H)
            k_i8_3 = kaq["x_i8"].reshape(S, self.H_kv, self.hd)
            k_st_2 = kaq["step_x"].reshape(S, self.H_kv)
            v_3 = v_l["y_q14"].reshape(S, self.H_kv, self.hd).astype(np.int64)

            qk_i32 = np.zeros((self.H, S, S), dtype=np.int64)
            t1_arr = np.zeros((self.H, S, S), dtype=np.int64)
            rem_t1 = np.zeros((self.H, S, S), dtype=np.int64)
            score_q12 = np.zeros((self.H, S, S), dtype=np.int64)
            rem_sc = np.zeros((self.H, S, S), dtype=np.int64)
            max_s = np.zeros((self.H, S), dtype=np.int64)
            k_argmax = np.zeros((self.H, S), dtype=np.int64)
            diff_q12 = np.zeros((self.H, S, S), dtype=np.int64)
            exp_w = np.zeros((self.H, S, S), dtype=np.int64)
            denom = np.zeros((self.H, S), dtype=np.int64)
            acc_v = np.zeros((self.H, S, self.hd), dtype=np.int64)
            attn_out_3 = np.zeros((S, self.H, self.hd), dtype=np.int32)
            r_attn = np.zeros((self.H, S, self.hd), dtype=np.int64)

            for hh in range(self.H):
                kvh = hh // self.gqa
                q_mat = q_i8_3[:, hh, :].astype(np.int64)     # [S, hd]
                k_mat = k_i8_3[:, kvh, :].astype(np.int64)    # [S, hd]
                dots = q_mat @ k_mat.T                        # [S, S]
                qk_i32[hh] = dots
                prod = dots * q_st_2[:, hh].astype(np.int64)[:, None] * k_st_2[:, kvh].astype(np.int64)[None, :]
                t1 = prod >> 16
                t1_arr[hh] = t1
                rem_t1[hh] = prod - (t1 << 16)
                p2 = t1 * self.inv_sqrt_hd_q14
                sc = p2 >> 14
                score_q12[hh] = sc
                rem_sc[hh] = p2 - (sc << 14)

                for sq in range(S):
                    row_sc = sc[sq, : sq + 1]
                    ka = int(np.argmax(row_sc))
                    ms = int(row_sc[ka])
                    max_s[hh, sq] = ms
                    k_argmax[hh, sq] = ka
                    for sk in range(sq + 1):
                        d = ms - int(sc[sq, sk])
                        assert 0 <= d < LUT_SIZE, f"Attention diff {d} exceeded LUT_SIZE"
                        diff_q12[hh, sq, sk] = d
                        exp_w[hh, sq, sk] = int(self.luts["exp_q14"][d])
                    den = int(np.sum(exp_w[hh, sq, : sq + 1]))
                    denom[hh, sq] = den
                    av = exp_w[hh, sq, : sq + 1] @ v_3[: sq + 1, kvh, :]
                    acc_v[hh, sq] = av
                    half_d = den >> 1
                    ao = np.where(av >= 0, (av + half_d) // den, -((-av + half_d) // den))
                    attn_out_3[sq, hh] = ao.astype(np.int32)
                    r_attn[hh, sq] = av - ao * den

            attn_out = attn_out_3.reshape(S, self.D)
            lw["attn"] = {
                "qaq": qaq, "kaq": kaq,
                "qk_i32": qk_i32, "t1": t1_arr, "rem_t1": rem_t1,
                "score_q12": score_q12, "rem_sc": rem_sc,
                "max_s": max_s, "k_argmax": k_argmax,
                "diff_q12": diff_q12, "exp_w": exp_w,
                "denom": denom, "acc_v": acc_v, "r_attn": r_attn,
                "attn_out": attn_out,
            }

            o_l = _do_linear(attn_out, ld["o_proj_w"], ld["o_proj_mw"], ld["o_proj_b"])
            lw["o_proj"] = o_l
            res_mid = (h.astype(np.int64) + o_l["y_q14"].astype(np.int64)).astype(np.int32)
            lw["res_mid"] = res_mid

            post_rm = _do_rmsnorm(res_mid, ld["post_ln_gamma"])
            lw["post_norm"] = post_rm
            gate_l = _do_linear(post_rm["out_q14"], ld["gate_proj_w"], ld["gate_proj_mw"], ld["gate_proj_b"])
            up_l = _do_linear(post_rm["out_q14"], ld["up_proj_w"], ld["up_proj_mw"], ld["up_proj_b"])
            lw["gate_proj"], lw["up_proj"] = gate_l, up_l

            g64 = gate_l["y_q14"].astype(np.int64)
            g_sh = g64 >> 5
            r_g = g64 - (g_sh << 5)
            g_idx = g_sh + 32768
            assert np.all((g_idx >= 0) & (g_idx < LUT_SIZE)), "SiLU index out of [0..65535]"
            s9 = self.luts["silu_q9"][g_idx].astype(np.int64)
            num_sw = s9 * up_l["y_q14"].astype(np.int64) + 256
            swiglu = (num_sw >> 9).astype(np.int32)
            rem_sw = num_sw - (swiglu.astype(np.int64) << 9)
            lw["silu"] = {"idx": g_idx, "r_g": r_g, "val": s9, "swiglu_q14": swiglu, "rem_sw": rem_sw}

            down_l = _do_linear(swiglu, ld["down_proj_w"], ld["down_proj_mw"], ld["down_proj_b"])
            lw["down_proj"] = down_l
            h = (res_mid.astype(np.int64) + down_l["y_q14"].astype(np.int64)).astype(np.int32)
            lw["res_out"] = h.copy()
            w["layers"].append(lw)

        fin_rm = _do_rmsnorm(h, self.final_ln_gamma)
        w["final_norm"] = fin_rm
        lm_l = _do_linear(fin_rm["out_q14"], self.lm_head_w, self.lm_head_mw, None)
        w["lm_head"] = lm_l
        w["logits_q14"] = lm_l["y_q14"]
        return w


# ---------- Deterministic Arena Layout (ALL wires + U16_POOL + LUT pools) ----------

def build_ts02_main_layout(arch: dict, S: int, Sg: int, lut_size: int = LUT_SIZE):
    L = arch["n_layers"]
    D = arch["D"]
    D_ffn = arch["D_ffn"]
    H = arch["H"]
    H_kv = arch["H_kv"]
    hd = D // H
    D_kv = H_kv * hd
    V = arch["vocab_size"]

    S_p, Sg_p = _next_pow2(S), _next_pow2(Sg)
    D_p, Dkv_p, Dffn_p, V_p = _next_pow2(D), _next_pow2(D_kv), _next_pow2(D_ffn), _next_pow2(V)
    H_p, Hkv_p, hd_p = _next_pow2(H), _next_pow2(H_kv), _next_pow2(hd)

    u16_specs = []
    other_specs = [("res_0", S_p * D_p)]

    def _add_aq(prefix: str, R_p: int, C_p: int):
        other_specs.append((f"{prefix}:x_i8", R_p * C_p))
        other_specs.append((f"{prefix}:step", R_p))
        other_specs.append((f"{prefix}:qrem", R_p * C_p))
        other_specs.append((f"{prefix}:sgn", R_p * C_p))
        other_specs.append((f"{prefix}:abs_h", R_p * C_p))
        u16_specs.append((f"{prefix}:x_off", R_p * C_p))
        u16_specs.append((f"{prefix}:x_off_c", R_p * C_p))
        u16_specs.append((f"{prefix}:step_m1", R_p))
        u16_specs.append((f"{prefix}:step_m1_c", R_p))
        u16_specs.append((f"{prefix}:s_neg", R_p * C_p))
        u16_specs.append((f"{prefix}:s_neg_c", R_p * C_p))
        u16_specs.append((f"{prefix}:qrem_p", R_p * C_p))
        u16_specs.append((f"{prefix}:qrem_m", R_p * C_p))
        u16_specs.append((f"{prefix}:ab_p_lo", R_p * C_p))
        u16_specs.append((f"{prefix}:ab_p_hi", R_p * C_p))
        u16_specs.append((f"{prefix}:ab_p_hi_c", R_p * C_p))
        u16_specs.append((f"{prefix}:ab_m_lo", R_p * C_p))
        u16_specs.append((f"{prefix}:ab_m_hi", R_p * C_p))

    def _add_lin(prefix: str, N_p: int, K_p: int, share_input_from: str = None):
        if share_input_from is None:
            _add_aq(prefix, S_p, K_p)
        other_specs.append((f"{prefix}:y_i32", S_p * N_p))
        other_specs.append((f"{prefix}:y_q14", S_p * N_p))
        u16_specs.append((f"{prefix}:r_hi", S_p * N_p))
        u16_specs.append((f"{prefix}:r_hi_c", S_p * N_p))
        u16_specs.append((f"{prefix}:r_lo", S_p * N_p))
        u16_specs.append((f"{prefix}:y_hi", S_p * N_p))
        u16_specs.append((f"{prefix}:y_hi_c", S_p * N_p))
        u16_specs.append((f"{prefix}:y_lo", S_p * N_p))

    def _add_rmsnorm(prefix: str):
        other_specs.append((f"{prefix}:h_q12", S_p * D_p))
        u16_specs.append((f"{prefix}:r_q12", S_p * D_p))
        u16_specs.append((f"{prefix}:r_q12_c", S_p * D_p))
        u16_specs.append((f"{prefix}:h_q12_lo", S_p * D_p))
        u16_specs.append((f"{prefix}:h_q12_hi", S_p * D_p))
        u16_specs.append((f"{prefix}:h_q12_hi_c", S_p * D_p))
        other_specs.append((f"{prefix}:sum_sq", S_p))
        other_specs.append((f"{prefix}:inv_rms", S_p))
        other_specs.append((f"{prefix}:normed", S_p * D_p))
        other_specs.append((f"{prefix}:out_q14", S_p * D_p))
        u16_specs.append((f"{prefix}:rem_n", S_p * D_p))
        u16_specs.append((f"{prefix}:rem_n_c", S_p * D_p))
        u16_specs.append((f"{prefix}:rem_g", S_p * D_p))
        u16_specs.append((f"{prefix}:rem_g_c", S_p * D_p))
        u16_specs.append((f"{prefix}:n_lo", S_p * D_p))
        u16_specs.append((f"{prefix}:n_hi", S_p * D_p))
        u16_specs.append((f"{prefix}:n_hi_c", S_p * D_p))

    def _add_rope(prefix: str, tot_dim_p: int):
        other_specs.append((f"{prefix}:rot", S_p * tot_dim_p))
        other_specs.append((f"{prefix}:swap", S_p * tot_dim_p))
        u16_specs.append((f"{prefix}:rem", S_p * tot_dim_p))
        u16_specs.append((f"{prefix}:rem_c", S_p * tot_dim_p))

    for l in range(L):
        _add_rmsnorm(f"L{l}:in_norm")
        _add_lin(f"L{l}:q_proj", D_p, D_p)
        _add_lin(f"L{l}:k_proj", Dkv_p, D_p, share_input_from=f"L{l}:q_proj")
        _add_lin(f"L{l}:v_proj", Dkv_p, D_p, share_input_from=f"L{l}:q_proj")
        _add_rope(f"L{l}:q_rope", D_p)
        _add_rope(f"L{l}:k_rope", Dkv_p)
        # Attention tensors:
        _add_aq(f"L{l}:qaq", S_p * H_p, hd_p)
        _add_aq(f"L{l}:kaq", S_p * Hkv_p, hd_p)
        other_specs.append((f"L{l}:qk_i32", H_p * S_p * S_p))
        other_specs.append((f"L{l}:t1", H_p * S_p * S_p))
        u16_specs.append((f"L{l}:rem_t1", H_p * S_p * S_p))
        u16_specs.append((f"L{l}:t1_lo", H_p * S_p * S_p))
        u16_specs.append((f"L{l}:t1_hi", H_p * S_p * S_p))
        u16_specs.append((f"L{l}:t1_hi_c", H_p * S_p * S_p))
        other_specs.append((f"L{l}:score", H_p * S_p * S_p))
        u16_specs.append((f"L{l}:rem_sc", H_p * S_p * S_p))
        u16_specs.append((f"L{l}:rem_sc_c", H_p * S_p * S_p))
        u16_specs.append((f"L{l}:sc_lo", H_p * S_p * S_p))
        u16_specs.append((f"L{l}:sc_hi", H_p * S_p * S_p))
        u16_specs.append((f"L{l}:sc_hi_c", H_p * S_p * S_p))
        other_specs.append((f"L{l}:max_s", H_p * S_p))
        u16_specs.append((f"L{l}:exp_diff", H_p * S_p * S_p))
        other_specs.append((f"L{l}:exp_w_raw", H_p * S_p * S_p))
        other_specs.append((f"L{l}:exp_w", H_p * S_p * S_p))
        other_specs.append((f"L{l}:denom", H_p * S_p))
        other_specs.append((f"L{l}:acc_v", H_p * S_p * hd_p))
        other_specs.append((f"L{l}:r_attn", H_p * S_p * hd_p))
        other_specs.append((f"L{l}:sgn_a", H_p * S_p * hd_p))
        other_specs.append((f"L{l}:abs_acc", H_p * S_p * hd_p))
        u16_specs.append((f"L{l}:s_neg_a", H_p * S_p * hd_p))
        u16_specs.append((f"L{l}:s_neg_a_c", H_p * S_p * hd_p))
        u16_specs.append((f"L{l}:aa_lo", H_p * S_p * hd_p))
        u16_specs.append((f"L{l}:aa_mid", H_p * S_p * hd_p))
        u16_specs.append((f"L{l}:aa_hi", H_p * S_p * hd_p))
        # Unique round-half-away-from-zero |2*r_attn| bound via 2-limb (hi, lo) for arbitrary S!
        u16_specs.append((f"L{l}:ra_p_hi", H_p * S_p * hd_p))
        u16_specs.append((f"L{l}:ra_p_lo", H_p * S_p * hd_p))
        u16_specs.append((f"L{l}:ra_m_hi", H_p * S_p * hd_p))
        u16_specs.append((f"L{l}:ra_m_lo", H_p * S_p * hd_p))
        other_specs.append((f"L{l}:attn_out", S_p * D_p))

        _add_lin(f"L{l}:o_proj", D_p, D_p)
        other_specs.append((f"L{l}:res_mid", S_p * D_p))
        _add_rmsnorm(f"L{l}:post_norm")
        _add_lin(f"L{l}:gate_proj", Dffn_p, D_p)
        _add_lin(f"L{l}:up_proj", Dffn_p, D_p, share_input_from=f"L{l}:gate_proj")
        u16_specs.append((f"L{l}:silu_idx", S_p * Dffn_p))
        u16_specs.append((f"L{l}:r_g", S_p * Dffn_p))
        u16_specs.append((f"L{l}:r_g_c", S_p * Dffn_p))
        other_specs.append((f"L{l}:silu_val", S_p * Dffn_p))
        other_specs.append((f"L{l}:swiglu_q14", S_p * Dffn_p))
        u16_specs.append((f"L{l}:rem_sw", S_p * Dffn_p))
        u16_specs.append((f"L{l}:rem_sw_c", S_p * Dffn_p))
        _add_lin(f"L{l}:down_proj", D_p, Dffn_p)
        other_specs.append((f"res_{l + 1}", S_p * D_p))

    _add_rmsnorm("final_norm")
    _add_lin("lm_head", V_p, D_p)

    u16_specs.append(("am_hi", Sg_p * V_p))
    u16_specs.append(("am_hi_c", Sg_p * V_p))
    u16_specs.append(("am_lo", Sg_p * V_p))

    u16_inner = WitnessArenaLayout(u16_specs)
    top_specs = [("U16_POOL", u16_inner.total_pow2)] + other_specs + [
        ("m_u16", lut_size),
        ("silu_q_idx", _next_pow2(L * S_p * Dffn_p)),
        ("silu_q_val", _next_pow2(L * S_p * Dffn_p)),
        ("m_silu", lut_size),
        ("exp_q_idx", _next_pow2(L * H_p * S_p * S_p)),
        ("exp_q_val", _next_pow2(L * H_p * S_p * S_p)),
        ("m_exp", lut_size),
    ]
    main_layout = WitnessArenaLayout(top_specs)
    return main_layout, u16_inner


def _sub_claim_in_u16(main_layout: WitnessArenaLayout, u16_inner: WitnessArenaLayout, name: str, r_local: list, val):
    r_in_pool, _ = u16_inner.to_global_claim(name, r_local, val)
    return main_layout.to_global_claim("U16_POOL", r_in_pool, val)


# ---------- Elementwise Zerocheck Helpers ----------

def _prove_scale_bind_zerocheck(y_i32_pad, y_q14_pad, r_hi_pad, r_lo_pad, step_pad, mw_pad, bias_pad, S_p, N_p, tr, tag):
    s_bits, n_bits = S_p.bit_length() - 1, N_p.bit_length() - 1
    rz_n = tr.squeeze_fp2_vec(tag + b":rz_n", n_bits)
    rz_s = tr.squeeze_fp2_vec(tag + b":rz_s", s_bits)
    eq_z = fp2_eq_table(rz_n + rz_s)

    yq, yi = fp2_arr_from_i64(y_q14_pad), fp2_arr_from_i64(y_i32_pad)
    rh, rl = fp2_arr_from_i64(r_hi_pad), fp2_arr_from_i64(r_lo_pad)
    st_fp2 = fp2_arr_from_i64(np.repeat(step_pad, N_p))
    mw_fp2 = fp2_arr_from_i64(np.tile(mw_pad, S_p))
    b_fp2 = fp2_arr_from_i64(np.tile(bias_pad, S_p))

    c_22 = np.array((1 << SHIFT_W, 0), dtype=np.uint64)
    c_16 = np.array((65536, 0), dtype=np.uint64)
    c_21 = np.array((1 << (SHIFT_W - 1), 0), dtype=np.uint64)

    def zc_fn(xs):
        eq_a, yq_a, yi_a, rh_a, rl_a, st_a, mw_a, b_a = xs
        lhs = fp2_arr_add(fp2_arr_add(fp2_arr_mul(fp2_arr_sub(yq_a, b_a), c_22), fp2_arr_mul(rh_a, c_16)), rl_a)
        rhs = fp2_arr_add(fp2_arr_mul(fp2_arr_mul(yi_a, st_a), mw_a), c_21[None, :])
        return fp2_arr_mul(eq_a, fp2_arr_sub(lhs, rhs))

    z_sum, polys, r_pt, fins = prove_general_sumcheck(
        [eq_z, yq, yi, rh, rl, st_fp2, mw_fp2, b_fp2], zc_fn, degree=4, tr=tr, tag=tag + b":zc"
    )
    assert z_sum == FP2_ZERO, f"{tag.decode()}: scale_bind zerocheck nonzero: {z_sum}"
    return {"polys": polys, "fins": fins}, r_pt, r_pt[n_bits:], r_pt[:n_bits], fins


def _verify_scale_bind_zerocheck(proof, mw_pad, bias_pad, S_p, N_p, tr, tag):
    s_bits, n_bits = S_p.bit_length() - 1, N_p.bit_length() - 1
    rz_n = tr.squeeze_fp2_vec(tag + b":rz_n", n_bits)
    rz_s = tr.squeeze_fp2_vec(tag + b":rz_s", s_bits)
    fins = [tuple(x) for x in proof["fins"]]
    if len(fins) != 8:
        return False, f"{tag.decode()}: wrong fins len", None, None, None, None
    ok, msg, r_pt, exp_fin = verify_general_sumcheck(FP2_ZERO, proof["polys"], fins, degree=4, k=s_bits + n_bits, tr=tr, tag=tag + b":zc")
    if not ok:
        return False, msg, None, None, None, None
    r_n, r_s = r_pt[:n_bits], r_pt[n_bits:]
    ver_eq = _eval_eq_point(rz_n + rz_s, r_pt)
    if fins[0] != ver_eq:
        return False, f"{tag.decode()}: eq eval mismatch", None, None, None, None
    ver_mw = _eval_vec_mle_fp2(mw_pad, r_n)
    ver_b = _eval_vec_mle_fp2(bias_pad, r_n)
    if fins[6] != ver_mw:
        return False, f"{tag.decode()}: public mult_w mismatch", None, None, None, None
    if fins[7] != ver_b:
        return False, f"{tag.decode()}: public bias mismatch", None, None, None, None
    _, v_yq, v_yi, v_rh, v_rl, v_st, _, _ = fins
    lhs = fp2_add(fp2_add(fp2_mul(fp2_sub(v_yq, ver_b), (1 << SHIFT_W, 0)), fp2_mul(v_rh, (65536, 0))), v_rl)
    rhs = fp2_add(fp2_mul(fp2_mul(v_yi, v_st), ver_mw), (1 << (SHIFT_W - 1), 0))
    if fp2_mul(ver_eq, fp2_sub(lhs, rhs)) != exp_fin:
        return False, f"{tag.decode()}: algebraic identity mismatch", None, None, None, None
    return True, "ok", r_pt, r_s, r_n, fins


def _prove_deg3_bilin_zerocheck(a_arr, b_arr, c_arr, d_arr, scale_c: int, const_bias: int, tr, tag):
    """Prove scale_c * C(x) + D(x) - A(x) * B(x) - const_bias == 0 everywhere."""
    k = int(a_arr.shape[0]).bit_length() - 1
    rz = tr.squeeze_fp2_vec(tag + b":rz", k)
    eq_z = fp2_eq_table(rz)
    sc_arr = np.array((scale_c % P, 0), dtype=np.uint64)
    cb_arr = np.array((const_bias % P, 0), dtype=np.uint64)

    def zc_fn(xs):
        eq_a, a, b, c, d = xs
        lhs = fp2_arr_add(fp2_arr_mul(c, sc_arr), d)
        rhs = fp2_arr_add(fp2_arr_mul(a, b), cb_arr[None, :])
        return fp2_arr_mul(eq_a, fp2_arr_sub(lhs, rhs))

    z_sum, polys, r_pt, fins = prove_general_sumcheck([eq_z, a_arr, b_arr, c_arr, d_arr], zc_fn, degree=3, tr=tr, tag=tag + b":zc")
    assert z_sum == FP2_ZERO, f"{tag.decode()}: deg3 zerocheck nonzero: {z_sum}"
    return {"polys": polys, "fins": fins}, r_pt, fins


def _verify_deg3_bilin_zerocheck(proof, k: int, scale_c: int, const_bias: int, tr, tag):
    rz = tr.squeeze_fp2_vec(tag + b":rz", k)
    fins = [tuple(x) for x in proof["fins"]]
    if len(fins) != 5:
        return False, f"{tag.decode()}: wrong fins len", None, None
    ok, msg, r_pt, exp_fin = verify_general_sumcheck(FP2_ZERO, proof["polys"], fins, degree=3, k=k, tr=tr, tag=tag + b":zc")
    if not ok:
        return False, msg, None, None
    ver_eq = _eval_eq_point(rz, r_pt)
    if fins[0] != ver_eq:
        return False, f"{tag.decode()}: eq mismatch", None, None
    _, va, vb, vc, vd = fins
    lhs = fp2_add(fp2_mul(vc, (scale_c % P, 0)), vd)
    rhs = fp2_add(fp2_mul(va, vb), (const_bias % P, 0))
    if fp2_mul(ver_eq, fp2_sub(lhs, rhs)) != exp_fin:
        return False, f"{tag.decode()}: identity mismatch", None, None
    return True, "ok", r_pt, fins


def _eval_lt_const_fp2(r_bits: list, bound: int):
    """Exact O(len(r_bits)) MLE of 1[x < bound] over {0,1}^b (LSB-first r_bits)."""
    b = len(r_bits)
    if bound <= 0:
        return FP2_ZERO
    if bound >= (1 << b):
        return FP2_ONE
    eq_p, lt_p = FP2_ONE, FP2_ZERO
    for i in range(b - 1, -1, -1):
        bi = (bound >> i) & 1
        ri = r_bits[i]
        one_m = fp2_sub(FP2_ONE, ri)
        if bi == 1:
            lt_p = fp2_add(lt_p, fp2_mul(eq_p, one_m))
            eq_p = fp2_mul(eq_p, ri)
        else:
            eq_p = fp2_mul(eq_p, one_m)
    return lt_p


def _eval_causal_mask_mle_fp2(r_cm: list, s_bits: int, S: int, H: int):
    """Zero-allocation O(h_bits + s_bits) MLE of M[h, sq, sk] = 1[h < H and sq < S and sk <= sq]."""
    r_sk = r_cm[:s_bits]
    r_sq = r_cm[s_bits : 2 * s_bits]
    r_h = r_cm[2 * s_bits :]
    h_factor = _eval_lt_const_fp2(r_h, H)
    if S <= 0:
        return FP2_ZERO
    if S >= (1 << s_bits):
        eq_q, lt_q = FP2_ONE, FP2_ZERO
        for i in range(s_bits - 1, -1, -1):
            rk, rq = r_sk[i], r_sq[i]
            nk, nq = fp2_sub(FP2_ONE, rk), fp2_sub(FP2_ONE, rq)
            w_eq = fp2_add(fp2_mul(nk, nq), fp2_mul(rk, rq))
            w_lt = fp2_mul(nk, rq)
            lt_q = fp2_add(lt_q, fp2_mul(eq_q, w_lt))
            eq_q = fp2_mul(eq_q, w_eq)
        return fp2_mul(h_factor, fp2_add(eq_q, lt_q))
    es_eq, es_lt, ls_eq, ls_lt = FP2_ONE, FP2_ZERO, FP2_ZERO, FP2_ZERO
    for i in range(s_bits - 1, -1, -1):
        si = (S >> i) & 1
        rk, rq = r_sk[i], r_sq[i]
        nk, nq = fp2_sub(FP2_ONE, rk), fp2_sub(FP2_ONE, rq)
        w00, w01, w10, w11 = fp2_mul(nk, nq), fp2_mul(nk, rq), fp2_mul(rk, nq), fp2_mul(rk, rq)
        nes_eq = FP2_ZERO
        nes_lt = FP2_ZERO
        nls_eq = fp2_mul(ls_eq, fp2_add(w00, w11))
        nls_lt = fp2_add(ls_lt, fp2_mul(ls_eq, w01))
        if si == 0:
            # bq == 0 stays equal to S_prefix; bq == 1 exceeds S_prefix
            nes_eq = fp2_mul(es_eq, w00)
            nes_lt = fp2_mul(es_lt, fp2_add(w00, w10))
        else:
            # bq == 1 stays equal to S_prefix; bq == 0 becomes strictly < S_prefix
            nes_eq = fp2_mul(es_eq, w11)
            nes_lt = fp2_add(fp2_mul(es_eq, w01), fp2_mul(es_lt, fp2_add(w01, w11)))
            nls_eq = fp2_add(nls_eq, fp2_mul(es_eq, w00))
            nls_lt = fp2_add(nls_lt, fp2_mul(es_lt, fp2_add(w00, w10)))
        es_eq, es_lt, ls_eq, ls_lt = nes_eq, nes_lt, nls_eq, nls_lt
    return fp2_mul(h_factor, fp2_add(ls_eq, ls_lt))


# ---------- Full Zero-Gap Composed TS02 Prover & Verifier ----------

def prove_ts02_inference(model: ExactInt8CpuModel, prompt_tokens: list, gen_tokens: list, num_queries: int = PCS_NUM_QUERIES) -> dict:
    t0 = time.perf_counter()
    if num_queries != PCS_NUM_QUERIES:
        raise ValueError(f"TS02 requires protocol constant num_queries={PCS_NUM_QUERIES}, got {num_queries}")
    seq_tokens = list(prompt_tokens) + list(gen_tokens[:-1])
    S, Sg, g0 = len(seq_tokens), len(gen_tokens), len(prompt_tokens) - 1
    if S < 2 or S > 1024 or (S & (S - 1)) != 0:
        raise ValueError(f"TS02 requires power-of-two sequence length S in [2, 1024], got S={S}")
    S_p, Sg_p = _next_pow2(S), _next_pow2(Sg)
    D_p, Dkv_p, Dffn_p, V_p = _next_pow2(model.D), _next_pow2(model.D_kv), _next_pow2(model.D_ffn), _next_pow2(model.vocab_size)
    H_p, Hkv_p, hd_p = _next_pow2(model.H), _next_pow2(model.H_kv), _next_pow2(model.hd)

    arch = {"n_layers": model.n_layers, "D": model.D, "D_ffn": model.D_ffn, "H": model.H, "H_kv": model.H_kv, "vocab_size": model.vocab_size}
    wit = model.forward_with_witness(seq_tokens)
    logits = wit["logits_q14"]
    claimed_max = [int(logits[g0 + i, gen_tokens[i]]) for i in range(Sg)]

    main_layout, u16_inner = build_ts02_main_layout(arch, S, Sg)
    u16_arrays, main_arrays = {}, {}

    def _pack_aq(prefix, aq_dict, R, C):
        R_p, C_p = _next_pow2(R), _next_pow2(C)
        x_in = _pad_mat_to_pow2(aq_dict["x_in"])
        xi = _pad_mat_to_pow2(aq_dict["x_i8"])
        st = np.ones(R_p, dtype=np.int64); st[:R] = aq_dict["step_x"].astype(np.int64)
        qr = _pad_mat_to_pow2(aq_dict["qrem"])
        st_2d = np.repeat(st, C_p)
        s_neg = (x_in < 0).astype(np.int64)
        sgn = 1 - 2 * s_neg
        abs_h = np.abs(x_in)
        qp = st_2d - s_neg + 2 * qr
        qm = st_2d - 1 + s_neg - 2 * qr
        assert np.all((qp >= 0) & (qp < LUT_SIZE)) and np.all((qm >= 0) & (qm < LUT_SIZE)), f"{prefix}: unique tie-break qrem bound out of u16"
        rem_cap = 127 * st_2d - abs_h
        assert np.all((abs_h >= 0) & ((abs_h >> 16) <= 255)), f"{prefix}: |H| exceeds 2^24"
        assert np.all((rem_cap >= 0) & ((rem_cap >> 16) < LUT_SIZE)), f"{prefix}: |H| <= 127*step bound violated"
        main_arrays[f"{prefix}:x_i8"] = fp2_arr_from_i64(xi)
        main_arrays[f"{prefix}:step"] = fp2_arr_from_i64(st)
        main_arrays[f"{prefix}:qrem"] = fp2_arr_from_i64(qr)
        main_arrays[f"{prefix}:sgn"] = fp2_arr_from_i64(sgn)
        main_arrays[f"{prefix}:abs_h"] = fp2_arr_from_i64(abs_h)
        u16_arrays[f"{prefix}:x_off"] = fp2_arr_from_i64(xi + 127)
        u16_arrays[f"{prefix}:x_off_c"] = fp2_arr_from_i64(254 - (xi + 127))
        u16_arrays[f"{prefix}:step_m1"] = fp2_arr_from_i64(st - 1)
        u16_arrays[f"{prefix}:step_m1_c"] = fp2_arr_from_i64(32767 - (st - 1))
        u16_arrays[f"{prefix}:s_neg"] = fp2_arr_from_i64(s_neg)
        u16_arrays[f"{prefix}:s_neg_c"] = fp2_arr_from_i64(1 - s_neg)
        u16_arrays[f"{prefix}:qrem_p"] = fp2_arr_from_i64(qp)
        u16_arrays[f"{prefix}:qrem_m"] = fp2_arr_from_i64(qm)
        ab_hi = abs_h >> 16
        u16_arrays[f"{prefix}:ab_p_lo"] = fp2_arr_from_i64(abs_h & 0xFFFF)
        u16_arrays[f"{prefix}:ab_p_hi"] = fp2_arr_from_i64(ab_hi)
        u16_arrays[f"{prefix}:ab_p_hi_c"] = fp2_arr_from_i64(255 - ab_hi)
        u16_arrays[f"{prefix}:ab_m_lo"] = fp2_arr_from_i64(rem_cap & 0xFFFF)
        u16_arrays[f"{prefix}:ab_m_hi"] = fp2_arr_from_i64(rem_cap >> 16)

    def _pack_rmsnorm(prefix, rm):
        hq12 = _pad_mat_to_pow2(rm["h_q12"])
        hq_sh = hq12 + (1 << 23)
        assert np.all((hq_sh >= 0) & ((hq_sh >> 16) <= 255)), f"{prefix}: h_q12 out of [-2^23, 2^23)"
        hq_hi = hq_sh >> 16
        main_arrays[f"{prefix}:h_q12"] = fp2_arr_from_i64(hq12)
        rq = _pad_mat_to_pow2(rm["r_q12"], pad_val=0)
        u16_arrays[f"{prefix}:r_q12"] = fp2_arr_from_i64(rq)
        u16_arrays[f"{prefix}:r_q12_c"] = fp2_arr_from_i64(3 - rq)
        u16_arrays[f"{prefix}:h_q12_lo"] = fp2_arr_from_i64(hq_sh & 0xFFFF)
        u16_arrays[f"{prefix}:h_q12_hi"] = fp2_arr_from_i64(hq_hi)
        u16_arrays[f"{prefix}:h_q12_hi_c"] = fp2_arr_from_i64(255 - hq_hi)
        main_arrays[f"{prefix}:sum_sq"] = fp2_arr_from_i64(_pad_vec_to_pow2(rm["sum_sq"]))
        main_arrays[f"{prefix}:inv_rms"] = fp2_arr_from_i64(_pad_vec_to_pow2(rm["inv_rms"]))
        nm = _pad_mat_to_pow2(rm["normed"])
        nm_sh = nm + (1 << 30)
        assert np.all((nm_sh >= 0) & ((nm_sh >> 16) <= 32767)), f"{prefix}: normed out of [-2^30, 2^30)"
        nm_hi = nm_sh >> 16
        main_arrays[f"{prefix}:normed"] = fp2_arr_from_i64(nm)
        main_arrays[f"{prefix}:out_q14"] = fp2_arr_from_i64(_pad_mat_to_pow2(rm["out_q14"]))
        rn = _pad_mat_to_pow2(rm["rem_n"], pad_val=8192)
        rg = _pad_mat_to_pow2(rm["rem_g"], pad_val=8192)
        u16_arrays[f"{prefix}:rem_n"] = fp2_arr_from_i64(rn)
        u16_arrays[f"{prefix}:rem_n_c"] = fp2_arr_from_i64(16383 - rn)
        u16_arrays[f"{prefix}:rem_g"] = fp2_arr_from_i64(rg)
        u16_arrays[f"{prefix}:rem_g_c"] = fp2_arr_from_i64(16383 - rg)
        u16_arrays[f"{prefix}:n_lo"] = fp2_arr_from_i64(nm_sh & 0xFFFF)
        u16_arrays[f"{prefix}:n_hi"] = fp2_arr_from_i64(nm_hi)
        u16_arrays[f"{prefix}:n_hi_c"] = fp2_arr_from_i64(32767 - nm_hi)

    def _pack_lin(prefix, lin, N, K, share_input_from=None):
        if share_input_from is None:
            _pack_aq(prefix, lin, S, K)
        main_arrays[f"{prefix}:y_i32"] = fp2_arr_from_i64(_pad_mat_to_pow2(lin["y_i32"]))
        main_arrays[f"{prefix}:y_q14"] = fp2_arr_from_i64(_pad_mat_to_pow2(lin["y_q14"]))
        rh = _pad_mat_to_pow2(lin["r_hi"], pad_val=32)
        rl = _pad_mat_to_pow2(lin["r_lo"], pad_val=0)
        yh = _pad_mat_to_pow2(lin["y_hi"], pad_val=16384)
        yl = _pad_mat_to_pow2(lin["y_lo"], pad_val=0)
        u16_arrays[f"{prefix}:r_hi"] = fp2_arr_from_i64(rh)
        u16_arrays[f"{prefix}:r_hi_c"] = fp2_arr_from_i64(63 - rh)
        u16_arrays[f"{prefix}:r_lo"] = fp2_arr_from_i64(rl)
        u16_arrays[f"{prefix}:y_hi"] = fp2_arr_from_i64(yh)
        u16_arrays[f"{prefix}:y_hi_c"] = fp2_arr_from_i64(32767 - yh)
        u16_arrays[f"{prefix}:y_lo"] = fp2_arr_from_i64(yl)

    def _pack_rope(prefix, rp):
        main_arrays[f"{prefix}:rot"] = fp2_arr_from_i64(_pad_mat_to_pow2(rp["rot"]))
        main_arrays[f"{prefix}:swap"] = fp2_arr_from_i64(_pad_mat_to_pow2(rp["swap"]))
        rr = _pad_mat_to_pow2(rp["rem"], pad_val=8192)
        u16_arrays[f"{prefix}:rem"] = fp2_arr_from_i64(rr)
        u16_arrays[f"{prefix}:rem_c"] = fp2_arr_from_i64(16383 - rr)

    def _pad_3d(arr3, d0_p, d1_p, d2_p, pad_val=0):
        out = np.full((d0_p, d1_p, d2_p), pad_val, dtype=np.int64)
        a, b, c = arr3.shape
        out[:a, :b, :c] = arr3.astype(np.int64)
        return out.reshape(-1)

    main_arrays["res_0"] = fp2_arr_from_i64(_pad_mat_to_pow2(wit["res_0"]))
    all_silu_idx, all_silu_val = [], []
    all_exp_idx, all_exp_val = [], []

    for l in range(model.n_layers):
        lw = wit["layers"][l]
        _pack_rmsnorm(f"L{l}:in_norm", lw["in_norm"])
        _pack_lin(f"L{l}:q_proj", lw["q_proj"], model.D, model.D)
        _pack_lin(f"L{l}:k_proj", lw["k_proj"], model.D_kv, model.D, share_input_from=f"L{l}:q_proj")
        _pack_lin(f"L{l}:v_proj", lw["v_proj"], model.D_kv, model.D, share_input_from=f"L{l}:q_proj")
        _pack_rope(f"L{l}:q_rope", lw["q_rope"])
        _pack_rope(f"L{l}:k_rope", lw["k_rope"])

        # Pack attention tensors
        at = lw["attn"]
        _pack_aq(f"L{l}:qaq", at["qaq"], S * model.H, model.hd)
        _pack_aq(f"L{l}:kaq", at["kaq"], S * model.H_kv, model.hd)
        main_arrays[f"L{l}:qk_i32"] = fp2_arr_from_i64(_pad_3d(at["qk_i32"], H_p, S_p, S_p))
        t1_arr = _pad_3d(at["t1"], H_p, S_p, S_p)
        t1_sh = t1_arr + (1 << 30)
        assert np.all((t1_sh >= 0) & ((t1_sh >> 16) <= 32767)), f"L{l}: t1 out of [-2^30, 2^30)"
        t1_hi = t1_sh >> 16
        main_arrays[f"L{l}:t1"] = fp2_arr_from_i64(t1_arr)
        u16_arrays[f"L{l}:rem_t1"] = fp2_arr_from_i64(_pad_3d(at["rem_t1"], H_p, S_p, S_p))
        u16_arrays[f"L{l}:t1_lo"] = fp2_arr_from_i64(t1_sh & 0xFFFF)
        u16_arrays[f"L{l}:t1_hi"] = fp2_arr_from_i64(t1_hi)
        u16_arrays[f"L{l}:t1_hi_c"] = fp2_arr_from_i64(32767 - t1_hi)
        sc_arr = _pad_3d(at["score_q12"], H_p, S_p, S_p)
        sc_sh = sc_arr + (1 << 30)
        assert np.all((sc_sh >= 0) & ((sc_sh >> 16) <= 32767)), f"L{l}: score out of [-2^30, 2^30)"
        sc_hi = sc_sh >> 16
        main_arrays[f"L{l}:score"] = fp2_arr_from_i64(sc_arr)
        rsc = _pad_3d(at["rem_sc"], H_p, S_p, S_p)
        u16_arrays[f"L{l}:rem_sc"] = fp2_arr_from_i64(rsc)
        u16_arrays[f"L{l}:rem_sc_c"] = fp2_arr_from_i64(16383 - rsc)
        u16_arrays[f"L{l}:sc_lo"] = fp2_arr_from_i64(sc_sh & 0xFFFF)
        u16_arrays[f"L{l}:sc_hi"] = fp2_arr_from_i64(sc_hi)
        u16_arrays[f"L{l}:sc_hi_c"] = fp2_arr_from_i64(32767 - sc_hi)
        main_arrays[f"L{l}:max_s"] = fp2_arr_from_i64(_pad_mat_to_pow2(at["max_s"]))

        ed = _pad_3d(at["diff_q12"], H_p, S_p, S_p, pad_val=0)
        # Raw LUT output exp_q14[ed] before causal mask (always in exp_q14 table even for masked slots!)
        ew_raw = model.luts["exp_q14"][ed].astype(np.int64)
        ew = _pad_3d(at["exp_w"], H_p, S_p, S_p, pad_val=0)
        u16_arrays[f"L{l}:exp_diff"] = fp2_arr_from_i64(ed)
        main_arrays[f"L{l}:exp_w_raw"] = fp2_arr_from_i64(ew_raw)
        main_arrays[f"L{l}:exp_w"] = fp2_arr_from_i64(ew)
        all_exp_idx.append(ed)
        all_exp_val.append(ew_raw)

        den_p = _pad_mat_to_pow2(at["denom"], pad_val=1)
        main_arrays[f"L{l}:denom"] = fp2_arr_from_i64(den_p)
        acc_arr = _pad_3d(at["acc_v"], H_p, S_p, hd_p)
        main_arrays[f"L{l}:acc_v"] = fp2_arr_from_i64(acc_arr)
        ra = _pad_3d(at["r_attn"], H_p, S_p, hd_p)
        main_arrays[f"L{l}:r_attn"] = fp2_arr_from_i64(ra)
        s_neg_a = (acc_arr < 0).astype(np.int64)
        sgn_a = 1 - 2 * s_neg_a
        abs_acc = np.abs(acc_arr)
        assert np.all((abs_acc >= 0) & ((abs_acc >> 32) < LUT_SIZE)), f"L{l}: |acc_v| exceeds 2^48"
        main_arrays[f"L{l}:sgn_a"] = fp2_arr_from_i64(sgn_a)
        main_arrays[f"L{l}:abs_acc"] = fp2_arr_from_i64(abs_acc)
        u16_arrays[f"L{l}:s_neg_a"] = fp2_arr_from_i64(s_neg_a)
        u16_arrays[f"L{l}:s_neg_a_c"] = fp2_arr_from_i64(1 - s_neg_a)
        u16_arrays[f"L{l}:aa_lo"] = fp2_arr_from_i64(abs_acc & 0xFFFF)
        u16_arrays[f"L{l}:aa_mid"] = fp2_arr_from_i64((abs_acc >> 16) & 0xFFFF)
        u16_arrays[f"L{l}:aa_hi"] = fp2_arr_from_i64(abs_acc >> 32)
        den_3d = np.repeat(den_p, hd_p)
        ra_p = den_3d - s_neg_a + 2 * ra
        ra_m = den_3d - 1 + s_neg_a - 2 * ra
        assert np.all(ra_p >= 0) and np.all(ra_m >= 0), "Attention unique tie-break rounding remainder violated"
        u16_arrays[f"L{l}:ra_p_hi"] = fp2_arr_from_i64(ra_p >> 16)
        u16_arrays[f"L{l}:ra_p_lo"] = fp2_arr_from_i64(ra_p & 65535)
        u16_arrays[f"L{l}:ra_m_hi"] = fp2_arr_from_i64(ra_m >> 16)
        u16_arrays[f"L{l}:ra_m_lo"] = fp2_arr_from_i64(ra_m & 65535)
        main_arrays[f"L{l}:attn_out"] = fp2_arr_from_i64(_pad_mat_to_pow2(at["attn_out"]))

        _pack_lin(f"L{l}:o_proj", lw["o_proj"], model.D, model.D)
        main_arrays[f"L{l}:res_mid"] = fp2_arr_from_i64(_pad_mat_to_pow2(lw["res_mid"]))
        _pack_rmsnorm(f"L{l}:post_norm", lw["post_norm"])
        _pack_lin(f"L{l}:gate_proj", lw["gate_proj"], model.D_ffn, model.D)
        _pack_lin(f"L{l}:up_proj", lw["up_proj"], model.D_ffn, model.D, share_input_from=f"L{l}:gate_proj")

        si = _pad_mat_to_pow2(lw["silu"]["idx"], pad_val=32768)
        rg = _pad_mat_to_pow2(lw["silu"]["r_g"], pad_val=0)
        sv = _pad_mat_to_pow2(lw["silu"]["val"], pad_val=0)
        sw = _pad_mat_to_pow2(lw["silu"]["swiglu_q14"])
        rsw = _pad_mat_to_pow2(lw["silu"]["rem_sw"], pad_val=256)
        u16_arrays[f"L{l}:silu_idx"] = fp2_arr_from_i64(si)
        u16_arrays[f"L{l}:r_g"] = fp2_arr_from_i64(rg)
        u16_arrays[f"L{l}:r_g_c"] = fp2_arr_from_i64(31 - rg)
        main_arrays[f"L{l}:silu_val"] = fp2_arr_from_i64(sv)
        main_arrays[f"L{l}:swiglu_q14"] = fp2_arr_from_i64(sw)
        u16_arrays[f"L{l}:rem_sw"] = fp2_arr_from_i64(rsw)
        u16_arrays[f"L{l}:rem_sw_c"] = fp2_arr_from_i64(511 - rsw)
        all_silu_idx.append(si)
        all_silu_val.append(sv)

        _pack_lin(f"L{l}:down_proj", lw["down_proj"], model.D, model.D_ffn)
        main_arrays[f"res_{l + 1}"] = fp2_arr_from_i64(_pad_mat_to_pow2(lw["res_out"]))

    _pack_rmsnorm("final_norm", wit["final_norm"])
    _pack_lin("lm_head", wit["lm_head"], model.vocab_size, model.D)

    am_hi = np.zeros((Sg_p, V_p), dtype=np.int64)
    am_lo = np.zeros((Sg_p, V_p), dtype=np.int64)
    for i in range(Sg):
        row = logits[g0 + i].astype(np.int64)
        tie = (np.arange(model.vocab_size) < gen_tokens[i]).astype(np.int64)
        gap = int(claimed_max[i]) - row - tie
        if np.any(gap < 0):
            raise ValueError(f"Argmax violated at gen pos {i}: min gap={int(np.min(gap))}")
        am_hi[i, : model.vocab_size] = gap >> 16
        am_lo[i, : model.vocab_size] = gap & 65535
    am_hi_f, am_lo_f = am_hi.reshape(-1), am_lo.reshape(-1)
    u16_arrays["am_hi"] = fp2_arr_from_i64(am_hi_f)
    u16_arrays["am_hi_c"] = fp2_arr_from_i64(16383 - am_hi_f)
    u16_arrays["am_lo"] = fp2_arr_from_i64(am_lo_f)

    u16_buf = u16_inner.pack(u16_arrays)
    u16_ints = u16_buf[:, 0].astype(np.int64)
    assert np.all((u16_ints >= 0) & (u16_ints < LUT_SIZE))
    m_u16 = np.bincount(u16_ints, minlength=LUT_SIZE).astype(np.int64)

    def _pad_lut_pool(idx_list, val_list, lut_tbl):
        qi = np.concatenate(idx_list)
        qv = np.concatenate(val_list)
        qlen = _next_pow2(len(qi))
        if qlen > len(qi):
            pad_n = qlen - len(qi)
            qi_p = np.concatenate([qi, np.zeros(pad_n, dtype=np.int64)])
            qv_p = np.concatenate([qv, np.full(pad_n, int(lut_tbl[0]), dtype=np.int64)])
        else:
            qi_p, qv_p = qi, qv
        m_tbl = np.bincount(qi_p, minlength=LUT_SIZE).astype(np.int64)
        return qi, qv, qi_p, qv_p, m_tbl

    silu_qi, silu_qv, silu_qi_p, silu_qv_p, m_silu = _pad_lut_pool(all_silu_idx, all_silu_val, model.luts["silu_q9"])
    exp_qi, exp_qv, exp_qi_p, exp_qv_p, m_exp = _pad_lut_pool(all_exp_idx, all_exp_val, model.luts["exp_q14"])

    main_arrays["U16_POOL"] = u16_buf
    main_arrays["m_u16"] = fp2_arr_from_i64(m_u16)
    main_arrays["silu_q_idx"] = fp2_arr_from_i64(silu_qi_p)
    main_arrays["silu_q_val"] = fp2_arr_from_i64(silu_qv_p)
    main_arrays["m_silu"] = fp2_arr_from_i64(m_silu)
    main_arrays["exp_q_idx"] = fp2_arr_from_i64(exp_qi_p)
    main_arrays["exp_q_val"] = fp2_arr_from_i64(exp_qv_p)
    main_arrays["m_exp"] = fp2_arr_from_i64(m_exp)

    # ---------- PHASE 1 COMMITMENT ----------
    buf_main = main_layout.pack(main_arrays)
    comm_main = LigeroCommitment(buf_main)

    tr = TS02Transcript(b"TOKENSCOPE-TS02-FP2")
    tr.absorb_bytes(b"model_digest", model.model_digest.encode("ascii"))
    tr.absorb_i32(b"arch", [model.n_layers, model.D, model.D_ffn, model.H, model.H_kv, model.vocab_size, S, Sg, len(prompt_tokens)])
    tr.absorb_i32(b"seq_tokens", seq_tokens)
    tr.absorb_i32(b"gen_tokens", gen_tokens)
    tr.absorb_i32(b"claimed_max", claimed_max)
    tr.absorb_bytes(b"root_main", comm_main.root)

    alpha_u16, beta_u16 = tr.squeeze_fp2(b"lu:u16:a"), tr.squeeze_fp2(b"lu:u16:b")
    alpha_silu, beta_silu = tr.squeeze_fp2(b"lu:silu:a"), tr.squeeze_fp2(b"lu:silu:b")
    alpha_exp, beta_exp = tr.squeeze_fp2(b"lu:exp:a"), tr.squeeze_fp2(b"lu:exp:b")

    # ---------- PHASE 2 COMMITMENT ----------
    id_u16_tbl = np.arange(LUT_SIZE, dtype=np.int64)
    hw_u16, ht_u16, _ = build_logup_inverses_fp2(u16_ints, None, id_u16_tbl, None, m_u16, alpha_u16, beta_u16)
    hw_silu, ht_silu, _ = build_logup_inverses_fp2(silu_qi_p, silu_qv_p, id_u16_tbl, model.luts["silu_q9"].astype(np.int64), m_silu, alpha_silu, beta_silu)
    hw_exp, ht_exp, _ = build_logup_inverses_fp2(exp_qi_p, exp_qv_p, id_u16_tbl, model.luts["exp_q14"].astype(np.int64), m_exp, alpha_exp, beta_exp)

    inv_layout = WitnessArenaLayout([
        ("hw_u16", len(hw_u16)), ("ht_u16", len(ht_u16)),
        ("hw_silu", len(hw_silu)), ("ht_silu", len(ht_silu)),
        ("hw_exp", len(hw_exp)), ("ht_exp", len(ht_exp)),
    ])
    buf_inv = inv_layout.pack({
        "hw_u16": hw_u16, "ht_u16": ht_u16,
        "hw_silu": hw_silu, "ht_silu": ht_silu,
        "hw_exp": hw_exp, "ht_exp": ht_exp,
    })
    comm_inv = LigeroCommitment(buf_inv)
    tr.absorb_bytes(b"root_inv", comm_inv.root)

    main_claims, inv_claims = [], []

    def _add_main(name, r_local, val):
        main_claims.append(main_layout.to_global_claim(name, r_local, val))

    def _add_u16(name, r_local, val):
        main_claims.append(_sub_claim_in_u16(main_layout, u16_inner, name, r_local, val))

    def _eval_main(name, r_local):
        pt, _ = main_layout.to_global_claim(name, r_local, FP2_ZERO)
        return comm_main.eval_mle(pt)

    def _eval_u16(name, r_local):
        pt, _ = _sub_claim_in_u16(main_layout, u16_inner, name, r_local, FP2_ZERO)
        return comm_main.eval_mle(pt)

    s_bits, sg_bits = S_p.bit_length() - 1, Sg_p.bit_length() - 1
    d_bits, dkv_bits, dffn_bits, v_bits = D_p.bit_length() - 1, Dkv_p.bit_length() - 1, Dffn_p.bit_length() - 1, V_p.bit_length() - 1
    h_bits, hkv_bits, hd_bits = H_p.bit_length() - 1, Hkv_p.bit_length() - 1, hd_p.bit_length() - 1

    # 1. Embed Binding
    r_es = tr.squeeze_fp2_vec(b"emb:s", s_bits)
    r_ed = tr.squeeze_fp2_vec(b"emb:d", d_bits)
    emb_eval = eval_mle_matrix_fp2(wit["res_0"], r_es, r_ed)
    _add_main("res_0", r_ed + r_es, emb_eval)
    tr.absorb_fp2(b"emb:eval", emb_eval)

    def _prove_aq_block(prefix, aq_dict, input_name, R, C):
        R_p, C_p = _next_pow2(R), _next_pow2(C)
        r_b, c_b = R_p.bit_length() - 1, C_p.bit_length() - 1
        tag = prefix.encode()

        # Linear range, |H| <= 127*step, and unique round-half-away-from-zero checks in U16_POOL!
        r_aq = tr.squeeze_fp2_vec(tag + b":aq", c_b + r_b)
        r_row = r_aq[c_b:]
        v_xi = _eval_main(f"{prefix}:x_i8", r_aq)
        v_qr = _eval_main(f"{prefix}:qrem", r_aq)
        v_sgn = _eval_main(f"{prefix}:sgn", r_aq)
        v_abh = _eval_main(f"{prefix}:abs_h", r_aq)
        v_xo = _eval_u16(f"{prefix}:x_off", r_aq)
        v_xoc = _eval_u16(f"{prefix}:x_off_c", r_aq)
        v_sn = _eval_u16(f"{prefix}:s_neg", r_aq)
        v_snc = _eval_u16(f"{prefix}:s_neg_c", r_aq)
        v_qp = _eval_u16(f"{prefix}:qrem_p", r_aq)
        v_qm = _eval_u16(f"{prefix}:qrem_m", r_aq)
        v_pl = _eval_u16(f"{prefix}:ab_p_lo", r_aq)
        v_ph = _eval_u16(f"{prefix}:ab_p_hi", r_aq)
        v_phc = _eval_u16(f"{prefix}:ab_p_hi_c", r_aq)
        v_ml = _eval_u16(f"{prefix}:ab_m_lo", r_aq)
        v_mh = _eval_u16(f"{prefix}:ab_m_hi", r_aq)
        v_st = _eval_main(f"{prefix}:step", r_row)
        v_stm1 = _eval_u16(f"{prefix}:step_m1", r_row)
        v_stm1c = _eval_u16(f"{prefix}:step_m1_c", r_row)
        _add_main(f"{prefix}:x_i8", r_aq, v_xi)
        _add_main(f"{prefix}:qrem", r_aq, v_qr)
        _add_main(f"{prefix}:sgn", r_aq, v_sgn)
        _add_main(f"{prefix}:abs_h", r_aq, v_abh)
        _add_u16(f"{prefix}:x_off", r_aq, v_xo)
        _add_u16(f"{prefix}:x_off_c", r_aq, v_xoc)
        _add_u16(f"{prefix}:s_neg", r_aq, v_sn)
        _add_u16(f"{prefix}:s_neg_c", r_aq, v_snc)
        _add_u16(f"{prefix}:qrem_p", r_aq, v_qp)
        _add_u16(f"{prefix}:qrem_m", r_aq, v_qm)
        _add_u16(f"{prefix}:ab_p_lo", r_aq, v_pl)
        _add_u16(f"{prefix}:ab_p_hi", r_aq, v_ph)
        _add_u16(f"{prefix}:ab_p_hi_c", r_aq, v_phc)
        _add_u16(f"{prefix}:ab_m_lo", r_aq, v_ml)
        _add_u16(f"{prefix}:ab_m_hi", r_aq, v_mh)
        _add_main(f"{prefix}:step", r_row, v_st)
        _add_u16(f"{prefix}:step_m1", r_row, v_stm1)
        _add_u16(f"{prefix}:step_m1_c", r_row, v_stm1c)
        aq_vals = (v_xi, v_qr, v_sgn, v_abh, v_xo, v_xoc, v_sn, v_snc, v_qp, v_qm, v_pl, v_ph, v_phc, v_ml, v_mh, v_st, v_stm1, v_stm1c)
        tr.absorb_fp2(tag + b":aq_v", aq_vals)

        # Degree-3 zerocheck: input - qrem == x_i8 * step
        st_1d = main_arrays[f"{prefix}:step"][:, 0].astype(np.int64)
        aq_zc, r_aqz, fins_aq = _prove_deg3_bilin_zerocheck(
            main_arrays[f"{prefix}:x_i8"], fp2_arr_from_i64(np.repeat(st_1d, C_p)),
            main_arrays[f"{prefix}:qrem"], main_arrays[input_name],
            scale_c=P - 1, const_bias=0, tr=tr, tag=tag + b":aqzc"
        )
        _add_main(f"{prefix}:x_i8", r_aqz, fins_aq[1])
        _add_main(f"{prefix}:step", r_aqz[c_b:], fins_aq[2])
        _add_main(f"{prefix}:qrem", r_aqz, fins_aq[3])
        _add_main(input_name, r_aqz, fins_aq[4])

        # Degree-3 zerocheck: abs_h == sgn * input (exact sign consistency over Z)
        sgn_zc, r_sgz, fins_sg = _prove_deg3_bilin_zerocheck(
            main_arrays[f"{prefix}:sgn"], main_arrays[input_name],
            main_arrays[f"{prefix}:abs_h"], main_arrays[f"{prefix}:abs_h"],
            scale_c=0, const_bias=0, tr=tr, tag=tag + b":sgnzc"
        )
        _add_main(f"{prefix}:sgn", r_sgz, fins_sg[1])
        _add_main(input_name, r_sgz, fins_sg[2])
        _add_main(f"{prefix}:abs_h", r_sgz, fins_sg[3])
        _add_main(f"{prefix}:abs_h", r_sgz, fins_sg[4])

        # Exact minimal-step witness per row (boolean point opening of input[r, imax[r]] and step[r])
        imax_l = [int(x) for x in aq_dict["imax"][:R]]
        hmax_l = [int(x) for x in aq_dict["h_max"][:R]]
        step_l = [int(x) for x in aq_dict["step_x"][:R]]
        for r_idx in range(R):
            _add_main(input_name, _bool_pt(imax_l[r_idx], c_b) + _bool_pt(r_idx, r_b), fp2_from_i64(hmax_l[r_idx]))
            _add_main(f"{prefix}:step", _bool_pt(r_idx, r_b), fp2_from_i64(step_l[r_idx]))
        tr.absorb_i32(tag + b":imax", imax_l)
        tr.absorb_i32(tag + b":hmax", hmax_l)
        tr.absorb_i32(tag + b":step", step_l)
        return {"aq_vals": aq_vals, "aq_zc": aq_zc, "sgn_zc": sgn_zc, "imax": imax_l, "hmax": hmax_l, "step": step_l}

    def _prove_lin_block(prefix, lin, W_i8, mw, bias, N, K, input_name, share_input_from=None):
        N_p, K_p = _next_pow2(N), _next_pow2(K)
        n_b = N_p.bit_length() - 1
        in_pfx = share_input_from or prefix
        tag = prefix.encode()

        mm_p, y_cl, x_cl, _ = prove_matmul_fp2(lin["x_i8"], W_i8, lin["y_i32"], tr, tag + b":mm")
        _add_main(f"{prefix}:y_i32", y_cl[0], y_cl[1])
        _add_main(f"{in_pfx}:x_i8", x_cl[0], x_cl[1])

        rh = _pad_mat_to_pow2(lin["r_hi"], pad_val=32)
        rl = _pad_mat_to_pow2(lin["r_lo"], pad_val=0)
        st = np.ones(S_p, dtype=np.int64); st[:S] = lin["step_x"].astype(np.int64)
        mw_p = _pad_vec_to_pow2(mw)
        b_p = _pad_vec_to_pow2(bias) if bias is not None else np.zeros(N_p, dtype=np.int64)
        sb_p, r_pt, r_s, r_n, fins = _prove_scale_bind_zerocheck(
            _pad_mat_to_pow2(lin["y_i32"]), _pad_mat_to_pow2(lin["y_q14"]),
            rh, rl, st, mw_p, b_p, S_p, N_p, tr, tag + b":sb"
        )
        _add_main(f"{prefix}:y_q14", r_pt, fins[1])
        _add_main(f"{prefix}:y_i32", r_pt, fins[2])
        _add_u16(f"{prefix}:r_hi", r_pt, fins[3])
        _add_u16(f"{prefix}:r_lo", r_pt, fins[4])
        _add_main(f"{in_pfx}:step", r_s, fins[5])

        r_rc = tr.squeeze_fp2_vec(tag + b":rc", n_b + s_bits)
        rc_vals = (
            _eval_main(f"{prefix}:y_q14", r_rc), _eval_u16(f"{prefix}:r_hi", r_rc),
            _eval_u16(f"{prefix}:r_hi_c", r_rc), _eval_u16(f"{prefix}:y_hi", r_rc),
            _eval_u16(f"{prefix}:y_hi_c", r_rc), _eval_u16(f"{prefix}:y_lo", r_rc),
        )
        _add_main(f"{prefix}:y_q14", r_rc, rc_vals[0])
        for nm, v in zip(("r_hi", "r_hi_c", "y_hi", "y_hi_c", "y_lo"), rc_vals[1:]):
            _add_u16(f"{prefix}:{nm}", r_rc, v)
        tr.absorb_fp2(tag + b":rc_v", rc_vals)

        aq_blk = _prove_aq_block(prefix, lin, input_name, S, K) if share_input_from is None else None
        return {"mm": mm_p, "sb": sb_p, "rc_vals": rc_vals, "aq": aq_blk}

    def _prove_rmsnorm_block(prefix, rm, res_name, gamma_q14):
        tag = prefix.encode()
        # (a) res == 4 * h_q12 + r_q12 with r_q12 in [0..3] AND h_q12 in [-2^23, 2^23-1]
        r_sh = tr.squeeze_fp2_vec(tag + b":sh", d_bits + s_bits)
        sh_vals = (
            _eval_main(res_name, r_sh), _eval_main(f"{prefix}:h_q12", r_sh),
            _eval_u16(f"{prefix}:r_q12", r_sh), _eval_u16(f"{prefix}:r_q12_c", r_sh),
            _eval_u16(f"{prefix}:h_q12_lo", r_sh), _eval_u16(f"{prefix}:h_q12_hi", r_sh),
            _eval_u16(f"{prefix}:h_q12_hi_c", r_sh),
        )
        _add_main(res_name, r_sh, sh_vals[0])
        _add_main(f"{prefix}:h_q12", r_sh, sh_vals[1])
        for nm, v in zip(("r_q12", "r_q12_c", "h_q12_lo", "h_q12_hi", "h_q12_hi_c"), sh_vals[2:]):
            _add_u16(f"{prefix}:{nm}", r_sh, v)
        tr.absorb_fp2(tag + b":sh_v", sh_vals)

        # (b) sum_d h_q12[s, d]^2 == sum_sq[s] via degree-2 Sumcheck over d at random r_ss!
        r_ss = tr.squeeze_fp2_vec(tag + b":ss", s_bits)
        eq_ss = fp2_eq_table(r_ss)
        hq12_mat = main_arrays[f"{prefix}:h_q12"].reshape(S_p, D_p, 2)
        # Prove sum_{s, d} eq(r_ss, s) * h_q12[s, d]^2 == sum_sq(r_ss)
        eq_2d = np.repeat(eq_ss, D_p, axis=0)
        sq_sum, sq_polys, r_sqpt, sq_fins = prove_general_sumcheck(
            [eq_2d, main_arrays[f"{prefix}:h_q12"]],
            lambda xs: fp2_arr_mul(xs[0], fp2_arr_mul(xs[1], xs[1])),
            degree=3, tr=tr, tag=tag + b":sq"
        )
        _add_main(f"{prefix}:sum_sq", r_ss, sq_sum)
        _add_main(f"{prefix}:h_q12", r_sqpt, sq_fins[1])

        # (c) Exact O(S) binding of sum_sq[s] -> inv_rms[s] via public inv_rms_q14 LUT!
        sum_sq_l = [int(x) for x in rm["sum_sq"][:S]]
        inv_rms_l = [int(x) for x in rm["inv_rms"][:S]]
        for s_i in range(S):
            _add_main(f"{prefix}:sum_sq", _bool_pt(s_i, s_bits), fp2_from_i64(sum_sq_l[s_i]))
            _add_main(f"{prefix}:inv_rms", _bool_pt(s_i, s_bits), fp2_from_i64(inv_rms_l[s_i]))
        tr.absorb_u64(tag + b":ssq_i", [x % P for x in sum_sq_l])
        tr.absorb_u64(tag + b":inv_i", [x % P for x in inv_rms_l])

        # (d) normed * 16384 + rem_n == res * inv_rms + 8192
        inv_2d = fp2_arr_from_i64(np.repeat(main_arrays[f"{prefix}:inv_rms"][:, 0].astype(np.int64), D_p))
        zc1, r1, f1 = _prove_deg3_bilin_zerocheck(
            main_arrays[res_name], inv_2d, main_arrays[f"{prefix}:normed"], u16_arrays[f"{prefix}:rem_n"],
            scale_c=16384, const_bias=8192, tr=tr, tag=tag + b":rn"
        )
        _add_main(res_name, r1, f1[1])
        _add_main(f"{prefix}:inv_rms", r1[d_bits:], f1[2])
        _add_main(f"{prefix}:normed", r1, f1[3])
        _add_u16(f"{prefix}:rem_n", r1, f1[4])

        # (e) out_q14 * 16384 + rem_g == normed * gamma_pub + 8192
        gam_2d = fp2_arr_from_i64(np.tile(_pad_vec_to_pow2(gamma_q14), S_p))
        zc2, r2, f2 = _prove_deg3_bilin_zerocheck(
            main_arrays[f"{prefix}:normed"], gam_2d, main_arrays[f"{prefix}:out_q14"], u16_arrays[f"{prefix}:rem_g"],
            scale_c=16384, const_bias=8192, tr=tr, tag=tag + b":rg"
        )
        _add_main(f"{prefix}:normed", r2, f2[1])
        _add_main(f"{prefix}:out_q14", r2, f2[3])
        _add_u16(f"{prefix}:rem_g", r2, f2[4])

        r_c = tr.squeeze_fp2_vec(tag + b":rc", d_bits + s_bits)
        rc_vals = (
            _eval_u16(f"{prefix}:rem_n", r_c), _eval_u16(f"{prefix}:rem_n_c", r_c),
            _eval_u16(f"{prefix}:rem_g", r_c), _eval_u16(f"{prefix}:rem_g_c", r_c),
            _eval_main(f"{prefix}:normed", r_c), _eval_u16(f"{prefix}:n_lo", r_c),
            _eval_u16(f"{prefix}:n_hi", r_c), _eval_u16(f"{prefix}:n_hi_c", r_c),
        )
        for nm, v in zip(("rem_n", "rem_n_c", "rem_g", "rem_g_c"), rc_vals[:4]):
            _add_u16(f"{prefix}:{nm}", r_c, v)
        _add_main(f"{prefix}:normed", r_c, rc_vals[4])
        for nm, v in zip(("n_lo", "n_hi", "n_hi_c"), rc_vals[5:]):
            _add_u16(f"{prefix}:{nm}", r_c, v)
        tr.absorb_fp2(tag + b":rc_v", rc_vals)
        return {
            "sh_vals": sh_vals, "sq_sum": sq_sum, "sq_polys": sq_polys, "sq_fins": sq_fins,
            "sum_sq_l": sum_sq_l, "inv_rms_l": inv_rms_l, "zc_n": zc1, "zc_g": zc2, "rc_vals": rc_vals,
        }

    def _prove_rope_block(prefix, src_name, n_heads):
        nh_p = _next_pow2(n_heads)
        nh_b = nh_p.bit_length() - 1
        tot_b = hd_bits + nh_b + s_bits
        tag = prefix.encode()

        # (a) Exact half-swap check: swap(r_dlo, r_bh, r_h, r_s) == (1-r_bh)*(-src(r_dlo, 1, r_h, r_s)) + r_bh*src(r_dlo, 0, r_h, r_s)
        r_swp = tr.squeeze_fp2_vec(tag + b":swp", tot_b)
        b_hi = hd_bits - 1
        pt_src0 = r_swp[:b_hi] + [FP2_ZERO] + r_swp[b_hi + 1 :]
        pt_src1 = r_swp[:b_hi] + [FP2_ONE] + r_swp[b_hi + 1 :]
        v_swp = _eval_main(f"{prefix}:swap", r_swp)
        v_s0 = _eval_main(src_name, pt_src0)
        v_s1 = _eval_main(src_name, pt_src1)
        _add_main(f"{prefix}:swap", r_swp, v_swp)
        _add_main(src_name, pt_src0, v_s0)
        _add_main(src_name, pt_src1, v_s1)
        tr.absorb_fp2(tag + b":swp_v", (v_swp, v_s0, v_s1))

        # (b) Exact RoPE zerocheck: rot*16384 + rem - src*cos_pub - swap*sin_pub - 8192 == 0
        cos_3d = np.zeros((S_p, nh_p, hd_p), dtype=np.int64)
        sin_3d = np.zeros((S_p, nh_p, hd_p), dtype=np.int64)
        cos_3d[:S, :n_heads, : model.hd] = model.cos_q14[:S][:, None, :]
        sin_3d[:S, :n_heads, : model.hd] = model.sin_q14[:S][:, None, :]
        cos_fp2 = fp2_arr_from_i64(cos_3d.reshape(-1))
        sin_fp2 = fp2_arr_from_i64(sin_3d.reshape(-1))

        rz = tr.squeeze_fp2_vec(tag + b":rz", tot_b)
        eq_z = fp2_eq_table(rz)
        c14 = np.array((16384, 0), dtype=np.uint64)
        c8k = np.array((8192, 0), dtype=np.uint64)

        def rope_zc(xs):
            eq_a, src_a, swp_a, rot_a, rem_a, c_a, s_a = xs
            lhs = fp2_arr_add(fp2_arr_mul(rot_a, c14), rem_a)
            rhs = fp2_arr_add(fp2_arr_add(fp2_arr_mul(src_a, c_a), fp2_arr_mul(swp_a, s_a)), c8k[None, :])
            return fp2_arr_mul(eq_a, fp2_arr_sub(lhs, rhs))

        z_s, z_p, r_pt, z_f = prove_general_sumcheck(
            [eq_z, main_arrays[src_name], main_arrays[f"{prefix}:swap"], main_arrays[f"{prefix}:rot"], u16_arrays[f"{prefix}:rem"], cos_fp2, sin_fp2],
            rope_zc, degree=3, tr=tr, tag=tag + b":zc"
        )
        assert z_s == FP2_ZERO, f"{prefix}: rope zerocheck nonzero"
        _add_main(src_name, r_pt, z_f[1])
        _add_main(f"{prefix}:swap", r_pt, z_f[2])
        _add_main(f"{prefix}:rot", r_pt, z_f[3])
        _add_u16(f"{prefix}:rem", r_pt, z_f[4])

        r_rc = tr.squeeze_fp2_vec(tag + b":rc", tot_b)
        rc_v = (_eval_u16(f"{prefix}:rem", r_rc), _eval_u16(f"{prefix}:rem_c", r_rc))
        _add_u16(f"{prefix}:rem", r_rc, rc_v[0])
        _add_u16(f"{prefix}:rem_c", r_rc, rc_v[1])
        tr.absorb_fp2(tag + b":rc_v", rc_v)
        return {"swp_v": (v_swp, v_s0, v_s1), "zc_polys": z_p, "zc_fins": z_f, "rc_v": rc_v}

    def _prove_attn_block(l_idx, at):
        ltag = f"L{l_idx}:attn".encode()
        # 1. Exact Q/K activation quantization from q_rope:rot and k_rope:rot
        qaq_p = _prove_aq_block(f"L{l_idx}:qaq", at["qaq"], f"L{l_idx}:q_rope:rot", S * model.H, model.hd)
        kaq_p = _prove_aq_block(f"L{l_idx}:kaq", at["kaq"], f"L{l_idx}:k_rope:rot", S * model.H_kv, model.hd)

        # 2. QK dot-product Sumcheck over d at random (r_sk, r_sq, r_h):
        #    qk_i32[h, sq, sk] == sum_d q_i8[sq, h, d] * k_i8[sk, h//gqa, d]
        r_sk = tr.squeeze_fp2_vec(ltag + b":qk:sk", s_bits)
        r_sq = tr.squeeze_fp2_vec(ltag + b":qk:sq", s_bits)
        r_h = tr.squeeze_fp2_vec(ltag + b":qk:h", h_bits)
        eq_h = fp2_eq_table(r_h, length=model.H)
        eq_sq = fp2_eq_table(r_sq, length=S)
        eq_sk = fp2_eq_table(r_sk, length=S)
        # Fold q_i8 along (sq, h) and k_i8 along (sk, kv_h) per head -> wait: kv_h = h // gqa depends on h!
        # So prove sum_{h, d} eq(r_h, h) * Q_sq(h, d) * K_sk(h//gqa, d) == qk_i32(r_sk, r_sq, r_h)!
        q_i8_3 = main_arrays[f"L{l_idx}:qaq:x_i8"].reshape(S_p, H_p, hd_p, 2)
        k_i8_3 = main_arrays[f"L{l_idx}:kaq:x_i8"].reshape(S_p, Hkv_p, hd_p, 2)
        eq_sq_p = fp2_eq_table(r_sq)  # [S_p, 2]
        eq_sk_p = fp2_eq_table(r_sk)  # [S_p, 2]
        eq_h_p = fp2_eq_table(r_h)    # [H_p, 2]

        # Fold q_i8 along S_p with eq_sq_p -> [H_p, hd_p, 2]
        q_fold = np.zeros((H_p, hd_p, 2), dtype=np.uint64)
        for sq_i in range(S_p):
            q_fold = fp2_arr_add(q_fold, fp2_arr_mul(q_i8_3[sq_i], eq_sq_p[sq_i][None, None, :]))
        k_fold_kv = np.zeros((Hkv_p, hd_p, 2), dtype=np.uint64)
        for sk_i in range(S_p):
            k_fold_kv = fp2_arr_add(k_fold_kv, fp2_arr_mul(k_i8_3[sk_i], eq_sk_p[sk_i][None, None, :]))
        # Expand k_fold_kv across gqa -> [H_p, hd_p, 2]
        k_fold = np.repeat(k_fold_kv, model.gqa, axis=0)[:H_p]
        eq_h_2d = np.repeat(eq_h_p, hd_p, axis=0)
        qk_sum, qk_polys, r_qkd, qk_fins = prove_general_sumcheck(
            [eq_h_2d, q_fold.reshape(-1, 2), k_fold.reshape(-1, 2)],
            lambda xs: fp2_arr_mul(xs[0], fp2_arr_mul(xs[1], xs[2])),
            degree=3, tr=tr, tag=ltag + b":qk"
        )
        r_d_qk, r_h_qk = r_qkd[:hd_bits], r_qkd[hd_bits:]
        gqa_bits = model.gqa.bit_length() - 1
        _add_main(f"L{l_idx}:qk_i32", r_sk + r_sq + r_h, qk_sum)
        _add_main(f"L{l_idx}:qaq:x_i8", r_d_qk + r_h_qk + r_sq, qk_fins[1])
        # k_fold at (r_d_qk, r_h_qk) == k_i8 at (r_d_qk, r_h_qk[gqa_bits:], r_sk)!
        _add_main(f"L{l_idx}:kaq:x_i8", r_d_qk + r_h_qk[gqa_bits:] + r_sk, qk_fins[2])

        # 3. Score shift checks:
        #    (a) t1 * 65536 + rem_t1 == qk_i32 * q_step * k_step (deg-4 zerocheck over [H_p, S_p, S_p])
        tot_hss = h_bits + 2 * s_bits
        rz_s1 = tr.squeeze_fp2_vec(ltag + b":sc1:rz", tot_hss)
        eq_s1 = fp2_eq_table(rz_s1)
        qst_2 = main_arrays[f"L{l_idx}:qaq:step"].reshape(S_p, H_p, 2).transpose(1, 0, 2)  # [H_p, S_p, 2]
        kst_2 = main_arrays[f"L{l_idx}:kaq:step"].reshape(S_p, Hkv_p, 2).transpose(1, 0, 2) # [Hkv_p, S_p, 2]
        kst_h = np.repeat(kst_2, model.gqa, axis=0)[:H_p]                                   # [H_p, S_p, 2]
        qst_3 = np.repeat(qst_2[:, :, None, :], S_p, axis=2).reshape(-1, 2)
        kst_3 = np.repeat(kst_h[:, None, :, :], S_p, axis=1).reshape(-1, 2)
        c65536 = np.array((65536, 0), dtype=np.uint64)

        def sc1_zc(xs):
            eq_a, t1_a, rt1_a, qk_a, qs_a, ks_a = xs
            lhs = fp2_arr_add(fp2_arr_mul(t1_a, c65536), rt1_a)
            rhs = fp2_arr_mul(fp2_arr_mul(qk_a, qs_a), ks_a)
            return fp2_arr_mul(eq_a, fp2_arr_sub(lhs, rhs))

        z_s1, p_s1, r_s1, f_s1 = prove_general_sumcheck(
            [eq_s1, main_arrays[f"L{l_idx}:t1"], u16_arrays[f"L{l_idx}:rem_t1"], main_arrays[f"L{l_idx}:qk_i32"], qst_3, kst_3],
            sc1_zc, degree=4, tr=tr, tag=ltag + b":sc1"
        )
        assert z_s1 == FP2_ZERO, f"L{l_idx}: attn sc1 zerocheck nonzero"
        r_s1_sk, r_s1_sq, r_s1_h = r_s1[:s_bits], r_s1[s_bits : 2 * s_bits], r_s1[2 * s_bits :]
        _add_main(f"L{l_idx}:t1", r_s1, f_s1[1])
        _add_u16(f"L{l_idx}:rem_t1", r_s1, f_s1[2])
        _add_main(f"L{l_idx}:qk_i32", r_s1, f_s1[3])
        _add_main(f"L{l_idx}:qaq:step", r_s1_h + r_s1_sq, f_s1[4])
        _add_main(f"L{l_idx}:kaq:step", r_s1_h[gqa_bits:] + r_s1_sk, f_s1[5])

        #    (b) score * 16384 + rem_sc == t1 * inv_sqrt_hd_q14 AND rem_sc in [0..16383] AND t1, score in [-2^30, 2^30-1]
        r_s2 = tr.squeeze_fp2_vec(ltag + b":sc2", tot_hss)
        sc2_v = (
            _eval_main(f"L{l_idx}:score", r_s2), _eval_main(f"L{l_idx}:t1", r_s2),
            _eval_u16(f"L{l_idx}:rem_sc", r_s2), _eval_u16(f"L{l_idx}:rem_sc_c", r_s2),
            _eval_u16(f"L{l_idx}:t1_lo", r_s2), _eval_u16(f"L{l_idx}:t1_hi", r_s2),
            _eval_u16(f"L{l_idx}:t1_hi_c", r_s2),
            _eval_u16(f"L{l_idx}:sc_lo", r_s2), _eval_u16(f"L{l_idx}:sc_hi", r_s2),
            _eval_u16(f"L{l_idx}:sc_hi_c", r_s2),
        )
        _add_main(f"L{l_idx}:score", r_s2, sc2_v[0])
        _add_main(f"L{l_idx}:t1", r_s2, sc2_v[1])
        for nm, v in zip(("rem_sc", "rem_sc_c", "t1_lo", "t1_hi", "t1_hi_c", "sc_lo", "sc_hi", "sc_hi_c"), sc2_v[2:]):
            _add_u16(f"L{l_idx}:{nm}", r_s2, v)
        tr.absorb_fp2(ltag + b":sc2_v", sc2_v)

        # 4. Causal softmax binding:
        #    (a) Causal mask M(sq, sk) = 1[sk <= sq and sq < S and sk < S]:
        #        M * (max_s - score - exp_diff) == 0 AND exp_w == M * exp_w_raw (deg-3 zerochecks!)
        mask_3d = np.zeros((H_p, S_p, S_p), dtype=np.int64)
        for sq_i in range(S):
            mask_3d[: model.H, sq_i, : sq_i + 1] = 1
        mask_fp2 = fp2_arr_from_i64(mask_3d.reshape(-1))
        maxs_3d = np.repeat(main_arrays[f"L{l_idx}:max_s"].reshape(H_p, S_p, 1, 2), S_p, axis=2).reshape(-1, 2)

        rz_cm = tr.squeeze_fp2_vec(ltag + b":cm:rz", tot_hss)
        eq_cm = fp2_eq_table(rz_cm)
        rho_cm = tr.squeeze_fp2(ltag + b":cm:rho")
        rho_arr = np.array(rho_cm, dtype=np.uint64)

        def cm_zc(xs):
            eq_a, m_a, ms_a, sc_a, ed_a, ewr_a, ew_a = xs
            c1 = fp2_arr_mul(m_a, fp2_arr_sub(fp2_arr_sub(ms_a, sc_a), ed_a))
            c2 = fp2_arr_sub(ew_a, fp2_arr_mul(m_a, ewr_a))
            return fp2_arr_mul(eq_a, fp2_arr_add(c1, fp2_arr_mul(c2, rho_arr)))

        z_cm, p_cm, r_cm, f_cm = prove_general_sumcheck(
            [eq_cm, mask_fp2, maxs_3d, main_arrays[f"L{l_idx}:score"], u16_arrays[f"L{l_idx}:exp_diff"],
             main_arrays[f"L{l_idx}:exp_w_raw"], main_arrays[f"L{l_idx}:exp_w"]],
            cm_zc, degree=3, tr=tr, tag=ltag + b":cm"
        )
        assert z_cm == FP2_ZERO, f"L{l_idx}: causal mask zerocheck nonzero"
        _add_main(f"L{l_idx}:max_s", r_cm[s_bits:], f_cm[2])
        _add_main(f"L{l_idx}:score", r_cm, f_cm[3])
        _add_u16(f"L{l_idx}:exp_diff", r_cm, f_cm[4])
        _add_main(f"L{l_idx}:exp_w_raw", r_cm, f_cm[5])
        _add_main(f"L{l_idx}:exp_w", r_cm, f_cm[6])

        #    (b) Attained max_s[hh, sq] == score[hh, sq, k_argmax[hh, sq]] with 0 <= k_argmax <= sq!
        k_am_list, ms_list = [], []
        for hh in range(model.H):
            for sq_i in range(S):
                ka = int(at["k_argmax"][hh, sq_i])
                msv = int(at["max_s"][hh, sq_i])
                k_am_list.append(ka)
                ms_list.append(msv)
                _add_main(f"L{l_idx}:max_s", _bool_pt(sq_i, s_bits) + _bool_pt(hh, h_bits), fp2_from_i64(msv))
                _add_main(f"L{l_idx}:score", _bool_pt(ka, s_bits) + _bool_pt(sq_i, s_bits) + _bool_pt(hh, h_bits), fp2_from_i64(msv))
        tr.absorb_i32(ltag + b":kam", k_am_list)
        tr.absorb_i32(ltag + b":msv", ms_list)

        # 5. denom[h, sq] == sum_{sk} exp_w[h, sq, sk] (at random r_dh, r_dsq)
        r_dsq = tr.squeeze_fp2_vec(ltag + b":den:sq", s_bits)
        r_dh = tr.squeeze_fp2_vec(ltag + b":den:h", h_bits)
        ew_3 = main_arrays[f"L{l_idx}:exp_w"].reshape(H_p, S_p, S_p, 2)
        eq_dhsq = fp2_eq_table(r_dsq + r_dh).reshape(H_p, S_p, 2)
        ew_sum_sk = np.zeros((S_p, 2), dtype=np.uint64)
        for hh in range(H_p):
            for sq_i in range(S_p):
                ew_sum_sk = fp2_arr_add(ew_sum_sk, fp2_arr_mul(ew_3[hh, sq_i], eq_dhsq[hh, sq_i][None, :]))
        den_sum, den_polys, r_dsk, (v_ew_den,) = prove_general_sumcheck(
            [ew_sum_sk], lambda xs: xs[0], degree=1, tr=tr, tag=ltag + b":den"
        )
        _add_main(f"L{l_idx}:denom", r_dsq + r_dh, den_sum)
        _add_main(f"L{l_idx}:exp_w", r_dsk + r_dsq + r_dh, v_ew_den)

        # 6. acc_v[h, sq, d] == sum_{sk} exp_w[h, sq, sk] * v_proj[sk, h//gqa, d]
        r_vd = tr.squeeze_fp2_vec(ltag + b":pv:d", hd_bits)
        r_vsq = tr.squeeze_fp2_vec(ltag + b":pv:sq", s_bits)
        r_vh = tr.squeeze_fp2_vec(ltag + b":pv:h", h_bits)
        eq_vsq = fp2_eq_table(r_vsq)
        eq_vh = fp2_eq_table(r_vh)
        eq_vd = fp2_eq_table(r_vd)
        # Fold exp_w along sq -> [H_p, S_p, 2], fold v_proj along d -> [S_p, Hkv_p, 2] -> expand to [H_p, S_p, 2]
        ew_pv = np.zeros((H_p, S_p, 2), dtype=np.uint64)
        for sq_i in range(S_p):
            ew_pv = fp2_arr_add(ew_pv, fp2_arr_mul(ew_3[:, sq_i, :, :], eq_vsq[sq_i][None, None, :]))
        v_3 = main_arrays[f"L{l_idx}:v_proj:y_q14"].reshape(S_p, Hkv_p, hd_p, 2)
        v_pv_kv = np.zeros((Hkv_p, S_p, 2), dtype=np.uint64)
        for d_i in range(hd_p):
            v_pv_kv = fp2_arr_add(v_pv_kv, fp2_arr_mul(v_3[:, :, d_i, :].transpose(1, 0, 2), eq_vd[d_i][None, None, :]))
        v_pv = np.repeat(v_pv_kv, model.gqa, axis=0)[:H_p]
        eq_vh_2d = np.repeat(eq_vh, S_p, axis=0)
        pv_sum, pv_polys, r_pv, pv_fins = prove_general_sumcheck(
            [eq_vh_2d, ew_pv.reshape(-1, 2), v_pv.reshape(-1, 2)],
            lambda xs: fp2_arr_mul(xs[0], fp2_arr_mul(xs[1], xs[2])),
            degree=3, tr=tr, tag=ltag + b":pv"
        )
        r_pv_sk, r_pv_h = r_pv[:s_bits], r_pv[s_bits:]
        _add_main(f"L{l_idx}:acc_v", r_vd + r_vsq + r_vh, pv_sum)
        _add_main(f"L{l_idx}:exp_w", r_pv_sk + r_vsq + r_pv_h, pv_fins[1])
        _add_main(f"L{l_idx}:v_proj:y_q14", r_vd + r_pv_h[gqa_bits:] + r_pv_sk, pv_fins[2])

        # 7. Exact attention division: attn_out[sq, h, d] * denom[h, sq] + r_attn[h, sq, d] == acc_v[h, sq, d]
        #    AND |2 * r_attn| <= denom via 2-limb U16_POOL!
        ao_hsd = main_arrays[f"L{l_idx}:attn_out"].reshape(S_p, H_p, hd_p, 2).transpose(1, 0, 2, 3).reshape(-1, 2)
        den_3d = np.repeat(main_arrays[f"L{l_idx}:denom"].reshape(H_p, S_p, 1, 2), hd_p, axis=2).reshape(-1, 2)
        div_zc, r_div, f_div = _prove_deg3_bilin_zerocheck(
            ao_hsd, den_3d, main_arrays[f"L{l_idx}:acc_v"],
            fp2_arr_sub(np.zeros_like(main_arrays[f"L{l_idx}:r_attn"]), main_arrays[f"L{l_idx}:r_attn"]),
            scale_c=1, const_bias=0, tr=tr, tag=ltag + b":div"
        )
        r_dv_d, r_dv_sq, r_dv_h = r_div[:hd_bits], r_div[hd_bits : hd_bits + s_bits], r_div[hd_bits + s_bits :]
        _add_main(f"L{l_idx}:attn_out", r_dv_d + r_dv_h + r_dv_sq, f_div[1])
        _add_main(f"L{l_idx}:denom", r_dv_sq + r_dv_h, f_div[2])
        _add_main(f"L{l_idx}:acc_v", r_div, f_div[3])
        _add_main(f"L{l_idx}:r_attn", r_div, fp2_neg(f_div[4]))

        # Exact sign consistency: abs_acc == sgn_a * acc_v
        sgn_a_zc, r_sga, f_sga = _prove_deg3_bilin_zerocheck(
            main_arrays[f"L{l_idx}:sgn_a"], main_arrays[f"L{l_idx}:acc_v"],
            main_arrays[f"L{l_idx}:abs_acc"], main_arrays[f"L{l_idx}:abs_acc"],
            scale_c=0, const_bias=0, tr=tr, tag=ltag + b":sgna"
        )
        _add_main(f"L{l_idx}:sgn_a", r_sga, f_sga[1])
        _add_main(f"L{l_idx}:acc_v", r_sga, f_sga[2])
        _add_main(f"L{l_idx}:abs_acc", r_sga, f_sga[3])
        _add_main(f"L{l_idx}:abs_acc", r_sga, f_sga[4])

        # Linear check: unique round-half-away-from-zero bounds on r_attn & sign of acc_v
        r_rb = tr.squeeze_fp2_vec(ltag + b":rb", hd_bits + s_bits + h_bits)
        rb_vals = (
            _eval_main(f"L{l_idx}:denom", r_rb[hd_bits:]),
            _eval_main(f"L{l_idx}:r_attn", r_rb),
            _eval_main(f"L{l_idx}:sgn_a", r_rb),
            _eval_main(f"L{l_idx}:abs_acc", r_rb),
            _eval_u16(f"L{l_idx}:s_neg_a", r_rb), _eval_u16(f"L{l_idx}:s_neg_a_c", r_rb),
            _eval_u16(f"L{l_idx}:aa_lo", r_rb), _eval_u16(f"L{l_idx}:aa_mid", r_rb), _eval_u16(f"L{l_idx}:aa_hi", r_rb),
            _eval_u16(f"L{l_idx}:ra_p_hi", r_rb), _eval_u16(f"L{l_idx}:ra_p_lo", r_rb),
            _eval_u16(f"L{l_idx}:ra_m_hi", r_rb), _eval_u16(f"L{l_idx}:ra_m_lo", r_rb),
        )
        _add_main(f"L{l_idx}:denom", r_rb[hd_bits:], rb_vals[0])
        _add_main(f"L{l_idx}:r_attn", r_rb, rb_vals[1])
        _add_main(f"L{l_idx}:sgn_a", r_rb, rb_vals[2])
        _add_main(f"L{l_idx}:abs_acc", r_rb, rb_vals[3])
        for nm, v in zip(("s_neg_a", "s_neg_a_c", "aa_lo", "aa_mid", "aa_hi", "ra_p_hi", "ra_p_lo", "ra_m_hi", "ra_m_lo"), rb_vals[4:]):
            _add_u16(f"L{l_idx}:{nm}", r_rb, v)
        tr.absorb_fp2(ltag + b":rb_v", rb_vals)

        return {
            "qaq": qaq_p, "kaq": kaq_p,
            "qk_sum": qk_sum, "qk_polys": qk_polys, "qk_fins": qk_fins,
            "sc1_polys": p_s1, "sc1_fins": f_s1, "sc2_v": sc2_v,
            "cm_polys": p_cm, "cm_fins": f_cm, "k_am": k_am_list, "ms_l": ms_list,
            "den_sum": den_sum, "den_polys": den_polys, "v_ew_den": v_ew_den,
            "pv_sum": pv_sum, "pv_polys": pv_polys, "pv_fins": pv_fins,
            "div_zc": div_zc, "sgn_a_zc": sgn_a_zc, "rb_vals": rb_vals,
        }

    # 2. Prove all L layers
    layer_proofs = []
    for l in range(model.n_layers):
        ld, lw = model.layers[l], wit["layers"][l]
        ltag = f"L{l}".encode()

        in_norm_p = _prove_rmsnorm_block(f"L{l}:in_norm", lw["in_norm"], f"res_{l}", ld["in_ln_gamma"])
        q_p = _prove_lin_block(f"L{l}:q_proj", lw["q_proj"], ld["q_proj_w"], ld["q_proj_mw"], ld["q_proj_b"], model.D, model.D, f"L{l}:in_norm:out_q14")
        k_p = _prove_lin_block(f"L{l}:k_proj", lw["k_proj"], ld["k_proj_w"], ld["k_proj_mw"], ld["k_proj_b"], model.D_kv, model.D, f"L{l}:in_norm:out_q14", share_input_from=f"L{l}:q_proj")
        v_p = _prove_lin_block(f"L{l}:v_proj", lw["v_proj"], ld["v_proj_w"], ld["v_proj_mw"], ld["v_proj_b"], model.D_kv, model.D, f"L{l}:in_norm:out_q14", share_input_from=f"L{l}:q_proj")
        q_rp_p = _prove_rope_block(f"L{l}:q_rope", f"L{l}:q_proj:y_q14", model.H)
        k_rp_p = _prove_rope_block(f"L{l}:k_rope", f"L{l}:k_proj:y_q14", model.H_kv)
        attn_p = _prove_attn_block(l, lw["attn"])
        o_p = _prove_lin_block(f"L{l}:o_proj", lw["o_proj"], ld["o_proj_w"], ld["o_proj_mw"], ld["o_proj_b"], model.D, model.D, f"L{l}:attn_out")

        r_m1 = tr.squeeze_fp2_vec(ltag + b":res1", d_bits + s_bits)
        res1_vals = (_eval_main(f"res_{l}", r_m1), _eval_main(f"L{l}:o_proj:y_q14", r_m1), _eval_main(f"L{l}:res_mid", r_m1))
        for nm, v in zip((f"res_{l}", f"L{l}:o_proj:y_q14", f"L{l}:res_mid"), res1_vals):
            _add_main(nm, r_m1, v)
        tr.absorb_fp2(ltag + b":res1_v", res1_vals)

        post_norm_p = _prove_rmsnorm_block(f"L{l}:post_norm", lw["post_norm"], f"L{l}:res_mid", ld["post_ln_gamma"])
        gate_p = _prove_lin_block(f"L{l}:gate_proj", lw["gate_proj"], ld["gate_proj_w"], ld["gate_proj_mw"], ld["gate_proj_b"], model.D_ffn, model.D, f"L{l}:post_norm:out_q14")
        up_p = _prove_lin_block(f"L{l}:up_proj", lw["up_proj"], ld["up_proj_w"], ld["up_proj_mw"], ld["up_proj_b"], model.D_ffn, model.D, f"L{l}:post_norm:out_q14", share_input_from=f"L{l}:gate_proj")

        # Link gate_proj:y_q14 == 32*(silu_idx - 32768) + r_g AND r_g + r_g_c == 31!
        r_gl = tr.squeeze_fp2_vec(ltag + b":glink", dffn_bits + s_bits)
        gl_vals = (
            _eval_main(f"L{l}:gate_proj:y_q14", r_gl), _eval_u16(f"L{l}:silu_idx", r_gl),
            _eval_u16(f"L{l}:r_g", r_gl), _eval_u16(f"L{l}:r_g_c", r_gl),
        )
        _add_main(f"L{l}:gate_proj:y_q14", r_gl, gl_vals[0])
        for nm, v in zip(("silu_idx", "r_g", "r_g_c"), gl_vals[1:]):
            _add_u16(f"L{l}:{nm}", r_gl, v)
        tr.absorb_fp2(ltag + b":glink_v", gl_vals)

        sw_zc, r_sw, f_sw = _prove_deg3_bilin_zerocheck(
            main_arrays[f"L{l}:silu_val"], main_arrays[f"L{l}:up_proj:y_q14"],
            main_arrays[f"L{l}:swiglu_q14"], u16_arrays[f"L{l}:rem_sw"],
            scale_c=512, const_bias=256, tr=tr, tag=ltag + b":swiglu"
        )
        _add_main(f"L{l}:silu_val", r_sw, f_sw[1])
        _add_main(f"L{l}:up_proj:y_q14", r_sw, f_sw[2])
        _add_main(f"L{l}:swiglu_q14", r_sw, f_sw[3])
        _add_u16(f"L{l}:rem_sw", r_sw, f_sw[4])

        r_swc = tr.squeeze_fp2_vec(ltag + b":swc", dffn_bits + s_bits)
        swc_vals = (_eval_u16(f"L{l}:rem_sw", r_swc), _eval_u16(f"L{l}:rem_sw_c", r_swc))
        _add_u16(f"L{l}:rem_sw", r_swc, swc_vals[0])
        _add_u16(f"L{l}:rem_sw_c", r_swc, swc_vals[1])
        tr.absorb_fp2(ltag + b":swc_v", swc_vals)

        down_p = _prove_lin_block(f"L{l}:down_proj", lw["down_proj"], ld["down_proj_w"], ld["down_proj_mw"], ld["down_proj_b"], model.D, model.D_ffn, f"L{l}:swiglu_q14")

        r_m2 = tr.squeeze_fp2_vec(ltag + b":res2", d_bits + s_bits)
        res2_vals = (_eval_main(f"L{l}:res_mid", r_m2), _eval_main(f"L{l}:down_proj:y_q14", r_m2), _eval_main(f"res_{l + 1}", r_m2))
        for nm, v in zip((f"L{l}:res_mid", f"L{l}:down_proj:y_q14", f"res_{l + 1}"), res2_vals):
            _add_main(nm, r_m2, v)
        tr.absorb_fp2(ltag + b":res2_v", res2_vals)

        layer_proofs.append({
            "in_norm": in_norm_p, "q_proj": q_p, "k_proj": k_p, "v_proj": v_p,
            "q_rope": q_rp_p, "k_rope": k_rp_p, "attn": attn_p, "o_proj": o_p,
            "res1_vals": res1_vals, "post_norm": post_norm_p,
            "gate_proj": gate_p, "up_proj": up_p, "gl_vals": gl_vals,
            "swiglu_zc": sw_zc, "swc_vals": swc_vals, "down_proj": down_p, "res2_vals": res2_vals,
        })

    # 3. Final RMSNorm + lm_head + Argmax
    fin_norm_p = _prove_rmsnorm_block("final_norm", wit["final_norm"], f"res_{model.n_layers}", model.final_ln_gamma)
    lm_p = _prove_lin_block("lm_head", wit["lm_head"], model.lm_head_w, model.lm_head_mw, None, model.vocab_size, model.D, "final_norm:out_q14")

    for i in range(Sg):
        _add_main("lm_head:y_q14", _bool_pt(int(gen_tokens[i]), v_bits) + _bool_pt(g0 + i, s_bits), fp2_from_i64(claimed_max[i]))

    r_am_v = tr.squeeze_fp2_vec(b"am:v", v_bits)
    r_am_g = tr.squeeze_fp2_vec(b"am:g", sg_bits)
    v_am_hi, v_am_hic, v_am_lo = _eval_u16("am_hi", r_am_v + r_am_g), _eval_u16("am_hi_c", r_am_v + r_am_g), _eval_u16("am_lo", r_am_v + r_am_g)
    _add_u16("am_hi", r_am_v + r_am_g, v_am_hi)
    _add_u16("am_hi_c", r_am_v + r_am_g, v_am_hic)
    _add_u16("am_lo", r_am_v + r_am_g, v_am_lo)
    am_logit_rows = []
    for i in range(Sg):
        pt_row = r_am_v + _bool_pt(g0 + i, s_bits)
        vr = _eval_main("lm_head:y_q14", pt_row)
        _add_main("lm_head:y_q14", pt_row, vr)
        am_logit_rows.append(vr)
    tr.absorb_fp2(b"am:vals", [v_am_hi, v_am_hic, v_am_lo] + am_logit_rows)

    # 4. Link layer LUT slices to pooled silu_q and exp_q
    l_bits = max(1, (model.n_layers - 1).bit_length()) if model.n_layers > 1 else 0
    r_sil = tr.squeeze_fp2_vec(b"silu_link", dffn_bits + s_bits)
    silu_link_vals = []
    for l in range(model.n_layers):
        vi, vv = _eval_u16(f"L{l}:silu_idx", r_sil), _eval_main(f"L{l}:silu_val", r_sil)
        _add_u16(f"L{l}:silu_idx", r_sil, vi)
        _add_main(f"L{l}:silu_val", r_sil, vv)
        pt = r_sil + (_bool_pt(l, l_bits) if l_bits > 0 else [])
        _add_main("silu_q_idx", pt, vi)
        _add_main("silu_q_val", pt, vv)
        silu_link_vals.append((vi, vv))
    tr.absorb_fp2(b"silu_link_v", [x for p in silu_link_vals for x in p])

    r_exl = tr.squeeze_fp2_vec(b"exp_link", h_bits + 2 * s_bits)
    exp_link_vals = []
    for l in range(model.n_layers):
        vi, vv = _eval_u16(f"L{l}:exp_diff", r_exl), _eval_main(f"L{l}:exp_w_raw", r_exl)
        _add_u16(f"L{l}:exp_diff", r_exl, vi)
        _add_main(f"L{l}:exp_w_raw", r_exl, vv)
        pt = r_exl + (_bool_pt(l, l_bits) if l_bits > 0 else [])
        _add_main("exp_q_idx", pt, vi)
        _add_main("exp_q_val", pt, vv)
        exp_link_vals.append((vi, vv))
    tr.absorb_fp2(b"exp_link_v", [x for p in exp_link_vals for x in p])

    # 5. Sound 2-Phase LogUp-PIOPs (id_u16, silu_q9, exp_q14)
    id_fp2 = fp2_arr_from_i64(id_u16_tbl)
    lu_u16_p, mc1, ic1 = prove_logup_piop(u16_buf, None, id_fp2, None, main_arrays["m_u16"], hw_u16, ht_u16, alpha_u16, beta_u16, tr, b"lu:u16")
    for nm, pt, v in mc1: _add_main("U16_POOL" if nm == "qk" else "m_u16", pt, v)
    for nm, pt, v in ic1: inv_claims.append(inv_layout.to_global_claim("hw_u16" if nm == "hw" else "ht_u16", pt, v))

    lu_silu_p, mc2, ic2 = prove_logup_piop(
        fp2_arr_from_i64(silu_qi_p), fp2_arr_from_i64(silu_qv_p), id_fp2, fp2_arr_from_i64(model.luts["silu_q9"].astype(np.int64)),
        main_arrays["m_silu"], hw_silu, ht_silu, alpha_silu, beta_silu, tr, b"lu:silu"
    )
    for nm, pt, v in mc2: _add_main({"qk": "silu_q_idx", "qv": "silu_q_val", "m": "m_silu"}[nm], pt, v)
    for nm, pt, v in ic2: inv_claims.append(inv_layout.to_global_claim("hw_silu" if nm == "hw" else "ht_silu", pt, v))

    lu_exp_p, mc3, ic3 = prove_logup_piop(
        fp2_arr_from_i64(exp_qi_p), fp2_arr_from_i64(exp_qv_p), id_fp2, fp2_arr_from_i64(model.luts["exp_q14"].astype(np.int64)),
        main_arrays["m_exp"], hw_exp, ht_exp, alpha_exp, beta_exp, tr, b"lu:exp"
    )
    for nm, pt, v in mc3: _add_main({"qk": "exp_q_idx", "qv": "exp_q_val", "m": "m_exp"}[nm], pt, v)
    for nm, pt, v in ic3: inv_claims.append(inv_layout.to_global_claim("hw_exp" if nm == "hw" else "ht_exp", pt, v))

    # 6. Final Batch PCS Openings
    op_main = pcs_batch_open(comm_main, main_claims, tr, b"pcs:main", num_queries=num_queries)
    op_inv = pcs_batch_open(comm_inv, inv_claims, tr, b"pcs:inv", num_queries=num_queries)

    return {
        "spec_version": "TS02",
        "model_digest": model.model_digest,
        "arch": arch,
        "prompt_len": len(prompt_tokens),
        "seq_tokens": seq_tokens,
        "gen_tokens": list(gen_tokens),
        "claimed_max": claimed_max,
        "root_main": comm_main.root.hex(),
        "root_inv": comm_inv.root.hex(),
        "emb_eval": emb_eval,
        "layers": layer_proofs,
        "final_norm": fin_norm_p,
        "lm_head": lm_p,
        "argmax": {"v_am_hi": v_am_hi, "v_am_hic": v_am_hic, "v_am_lo": v_am_lo, "am_logit_rows": am_logit_rows},
        "silu_link_vals": silu_link_vals,
        "exp_link_vals": exp_link_vals,
        "lu_u16": lu_u16_p,
        "lu_silu": lu_silu_p,
        "lu_exp": lu_exp_p,
        "op_main": op_main,
        "op_inv": op_inv,
        "stats": {
            "prove_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "main_claims_n": len(main_claims),
            "inv_claims_n": len(inv_claims),
            "w_main_elems": comm_main.total_len,
            "w_inv_elems": comm_inv.total_len,
        },
    }


def verify_ts02_inference(model: ExactInt8CpuModel, proof: dict, expected_prompt_tokens: list = None, expected_gen_tokens: list = None, num_queries: int = PCS_NUM_QUERIES) -> dict:
    t0 = time.perf_counter()
    if proof.get("spec_version") != "TS02":
        return {"accepted": False, "failed_check": "invalid_spec_version"}
    if proof.get("model_digest") != model.model_digest:
        return {"accepted": False, "failed_check": "model_digest_mismatch"}

    seq_tokens, gen_tokens, claimed_max = list(proof["seq_tokens"]), list(proof["gen_tokens"]), list(proof["claimed_max"])
    prompt_len = int(proof["prompt_len"])
    S, Sg, g0 = len(seq_tokens), len(gen_tokens), prompt_len - 1
    if expected_prompt_tokens is not None:
        exp_seq = list(expected_prompt_tokens) + list((expected_gen_tokens or gen_tokens)[:-1])
        if seq_tokens != exp_seq or prompt_len != len(expected_prompt_tokens):
            return {"accepted": False, "failed_check": "prompt_or_seq_tokens_mismatch"}
    if expected_gen_tokens is not None and gen_tokens != list(expected_gen_tokens):
        return {"accepted": False, "failed_check": "gen_tokens_mismatch"}
    if len(claimed_max) != Sg or S < 2 or S > 1024 or (S & (S - 1)) != 0 or Sg == 0 or g0 < 0 or g0 + Sg > S:
        return {"accepted": False, "failed_check": "invalid_token_lengths"}
    for cm_v in claimed_max:
        if not (-(1 << 31) <= int(cm_v) < (1 << 31)):
            return {"accepted": False, "failed_check": "claimed_max_out_of_i32_range"}
    for i in range(Sg - 1):
        if int(seq_tokens[prompt_len + i]) != int(gen_tokens[i]):
            return {"accepted": False, "failed_check": f"autoregressive_seq_mismatch_at_{i}"}
    for t in seq_tokens + gen_tokens:
        if not (0 <= int(t) < model.vocab_size):
            return {"accepted": False, "failed_check": "token_out_of_vocab"}
    if model.hd < 2 or (model.hd & (model.hd - 1)) != 0 or (model.gqa & (model.gqa - 1)) != 0:
        return {"accepted": False, "failed_check": "invalid_arch_pow2_constraints"}

    arch = {"n_layers": model.n_layers, "D": model.D, "D_ffn": model.D_ffn, "H": model.H, "H_kv": model.H_kv, "vocab_size": model.vocab_size}
    S_p, Sg_p = _next_pow2(S), _next_pow2(Sg)
    D_p, Dkv_p, Dffn_p, V_p = _next_pow2(model.D), _next_pow2(model.D_kv), _next_pow2(model.D_ffn), _next_pow2(model.vocab_size)
    H_p, Hkv_p, hd_p = _next_pow2(model.H), _next_pow2(model.H_kv), _next_pow2(model.hd)
    s_bits, sg_bits = S_p.bit_length() - 1, Sg_p.bit_length() - 1
    d_bits, dkv_bits, dffn_bits, v_bits = D_p.bit_length() - 1, Dkv_p.bit_length() - 1, Dffn_p.bit_length() - 1, V_p.bit_length() - 1
    h_bits, hkv_bits, hd_bits = H_p.bit_length() - 1, Hkv_p.bit_length() - 1, hd_p.bit_length() - 1
    gqa_bits = model.gqa.bit_length() - 1

    main_layout, u16_inner = build_ts02_main_layout(arch, S, Sg)
    silu_q_len = _next_pow2(model.n_layers * S_p * Dffn_p)
    exp_q_len = _next_pow2(model.n_layers * H_p * S_p * S_p)
    inv_layout = WitnessArenaLayout([
        ("hw_u16", u16_inner.total_pow2), ("ht_u16", LUT_SIZE),
        ("hw_silu", silu_q_len), ("ht_silu", LUT_SIZE),
        ("hw_exp", exp_q_len), ("ht_exp", LUT_SIZE),
    ])

    root_main, root_inv = bytes.fromhex(proof["root_main"]), bytes.fromhex(proof["root_inv"])
    tr = TS02Transcript(b"TOKENSCOPE-TS02-FP2")
    tr.absorb_bytes(b"model_digest", model.model_digest.encode("ascii"))
    tr.absorb_i32(b"arch", [model.n_layers, model.D, model.D_ffn, model.H, model.H_kv, model.vocab_size, S, Sg, prompt_len])
    tr.absorb_i32(b"seq_tokens", seq_tokens)
    tr.absorb_i32(b"gen_tokens", gen_tokens)
    tr.absorb_i32(b"claimed_max", claimed_max)
    tr.absorb_bytes(b"root_main", root_main)

    alpha_u16, beta_u16 = tr.squeeze_fp2(b"lu:u16:a"), tr.squeeze_fp2(b"lu:u16:b")
    alpha_silu, beta_silu = tr.squeeze_fp2(b"lu:silu:a"), tr.squeeze_fp2(b"lu:silu:b")
    alpha_exp, beta_exp = tr.squeeze_fp2(b"lu:exp:a"), tr.squeeze_fp2(b"lu:exp:b")
    tr.absorb_bytes(b"root_inv", root_inv)

    main_claims, inv_claims = [], []

    def _add_main(name, r_local, val):
        main_claims.append(main_layout.to_global_claim(name, r_local, val))

    def _add_u16(name, r_local, val):
        main_claims.append(_sub_claim_in_u16(main_layout, u16_inner, name, r_local, val))

    # 1. Public embedding check
    r_es = tr.squeeze_fp2_vec(b"emb:s", s_bits)
    r_ed = tr.squeeze_fp2_vec(b"emb:d", d_bits)
    emb_eval = tuple(proof["emb_eval"])
    if emb_eval != eval_mle_matrix_fp2(model.embed_q14[np.array(seq_tokens, dtype=np.int64)], r_es, r_ed):
        return {"accepted": False, "failed_check": "embed_lookup_mismatch"}
    _add_main("res_0", r_ed + r_es, emb_eval)
    tr.absorb_fp2(b"emb:eval", emb_eval)

    def _verify_aq_block(prefix, aq, input_name, R, C):
        R_p, C_p = _next_pow2(R), _next_pow2(C)
        r_b, c_b = R_p.bit_length() - 1, C_p.bit_length() - 1
        tag = prefix.encode()

        r_aq = tr.squeeze_fp2_vec(tag + b":aq", c_b + r_b)
        r_row = r_aq[c_b:]
        if len(aq["aq_vals"]) != 18:
            return False, f"{prefix}: aq_vals len != 18"
        (v_xi, v_qr, v_sgn, v_abh, v_xo, v_xoc, v_sn, v_snc, v_qp, v_qm,
         v_pl, v_ph, v_phc, v_ml, v_mh, v_st, v_stm1, v_stm1c) = [tuple(x) for x in aq["aq_vals"]]
        if fp2_add(v_xi, (127, 0)) != v_xo or fp2_add(v_xo, v_xoc) != (254, 0):
            return False, f"{prefix}: x_i8 range mismatch"
        if fp2_sub(v_st, FP2_ONE) != v_stm1 or fp2_add(v_stm1, v_stm1c) != (32767, 0):
            return False, f"{prefix}: step range mismatch"
        if fp2_add(v_sn, v_snc) != FP2_ONE:
            return False, f"{prefix}: s_neg boolean bound mismatch"
        if fp2_add(v_sgn, fp2_add(v_sn, v_sn)) != FP2_ONE:
            return False, f"{prefix}: sgn link mismatch"
        if fp2_add(v_ph, v_phc) != (255, 0) or v_abh != fp2_add(v_pl, fp2_mul(v_ph, (65536, 0))):
            return False, f"{prefix}: abs_h non-negativity bound mismatch"
        s127 = fp2_mul(v_st, (127, 0))
        if fp2_sub(s127, v_abh) != fp2_add(v_ml, fp2_mul(v_mh, (65536, 0))):
            return False, f"{prefix}: |H| <= 127*step bound mismatch"
        two_qr = fp2_add(v_qr, v_qr)
        if fp2_add(fp2_sub(v_st, v_sn), two_qr) != v_qp:
            return False, f"{prefix}: unique tie-break qrem_p mismatch"
        if fp2_sub(fp2_add(fp2_sub(v_st, FP2_ONE), v_sn), two_qr) != v_qm:
            return False, f"{prefix}: unique tie-break qrem_m mismatch"
        _add_main(f"{prefix}:x_i8", r_aq, v_xi)
        _add_main(f"{prefix}:qrem", r_aq, v_qr)
        _add_main(f"{prefix}:sgn", r_aq, v_sgn)
        _add_main(f"{prefix}:abs_h", r_aq, v_abh)
        _add_u16(f"{prefix}:x_off", r_aq, v_xo)
        _add_u16(f"{prefix}:x_off_c", r_aq, v_xoc)
        _add_u16(f"{prefix}:s_neg", r_aq, v_sn)
        _add_u16(f"{prefix}:s_neg_c", r_aq, v_snc)
        _add_u16(f"{prefix}:qrem_p", r_aq, v_qp)
        _add_u16(f"{prefix}:qrem_m", r_aq, v_qm)
        _add_u16(f"{prefix}:ab_p_lo", r_aq, v_pl)
        _add_u16(f"{prefix}:ab_p_hi", r_aq, v_ph)
        _add_u16(f"{prefix}:ab_p_hi_c", r_aq, v_phc)
        _add_u16(f"{prefix}:ab_m_lo", r_aq, v_ml)
        _add_u16(f"{prefix}:ab_m_hi", r_aq, v_mh)
        _add_main(f"{prefix}:step", r_row, v_st)
        _add_u16(f"{prefix}:step_m1", r_row, v_stm1)
        _add_u16(f"{prefix}:step_m1_c", r_row, v_stm1c)
        tr.absorb_fp2(tag + b":aq_v", (
            v_xi, v_qr, v_sgn, v_abh, v_xo, v_xoc, v_sn, v_snc, v_qp, v_qm,
            v_pl, v_ph, v_phc, v_ml, v_mh, v_st, v_stm1, v_stm1c
        ))

        ok, msg, r_aqz, fins_aq = _verify_deg3_bilin_zerocheck(aq["aq_zc"], c_b + r_b, P - 1, 0, tr, tag + b":aqzc")
        if not ok:
            return False, msg
        _add_main(f"{prefix}:x_i8", r_aqz, fins_aq[1])
        _add_main(f"{prefix}:step", r_aqz[c_b:], fins_aq[2])
        _add_main(f"{prefix}:qrem", r_aqz, fins_aq[3])
        _add_main(input_name, r_aqz, fins_aq[4])

        ok, msg, r_sgz, fins_sg = _verify_deg3_bilin_zerocheck(aq["sgn_zc"], c_b + r_b, 0, 0, tr, tag + b":sgnzc")
        if not ok:
            return False, msg
        _add_main(f"{prefix}:sgn", r_sgz, fins_sg[1])
        _add_main(input_name, r_sgz, fins_sg[2])
        _add_main(f"{prefix}:abs_h", r_sgz, fins_sg[3])
        _add_main(f"{prefix}:abs_h", r_sgz, fins_sg[4])

        imax_l, hmax_l, step_l = aq["imax"], aq["hmax"], aq["step"]
        if len(imax_l) != R or len(hmax_l) != R or len(step_l) != R:
            return False, f"{prefix}: invalid minimal-step witness lengths"
        for r_idx in range(R):
            im, hm, stv = int(imax_l[r_idx]), int(hmax_l[r_idx]), int(step_l[r_idx])
            if not (0 <= im < C):
                return False, f"{prefix}: imax out of bounds"
            exp_st = max(1, (abs(hm) + 126) // 127)
            if stv != exp_st:
                return False, f"{prefix}: step minimality violated at row {r_idx} ({stv} != {exp_st})"
            _add_main(input_name, _bool_pt(im, c_b) + _bool_pt(r_idx, r_b), fp2_from_i64(hm))
            _add_main(f"{prefix}:step", _bool_pt(r_idx, r_b), fp2_from_i64(stv))
        tr.absorb_i32(tag + b":imax", imax_l)
        tr.absorb_i32(tag + b":hmax", hmax_l)
        tr.absorb_i32(tag + b":step", step_l)
        return True, "ok"

    def _verify_lin_block(prefix, blk, W_i8, mw, bias, N, K, input_name, share_input_from=None):
        N_p, K_p = _next_pow2(N), _next_pow2(K)
        n_b = N_p.bit_length() - 1
        in_pfx = share_input_from or prefix
        tag = prefix.encode()

        ok, msg, y_cl, x_cl = verify_matmul_fp2(blk["mm"], W_i8, S, tr, tag + b":mm")
        if not ok: return False, msg
        _add_main(f"{prefix}:y_i32", y_cl[0], y_cl[1])
        _add_main(f"{in_pfx}:x_i8", x_cl[0], x_cl[1])

        mw_p = _pad_vec_to_pow2(mw)
        b_p = _pad_vec_to_pow2(bias) if bias is not None else np.zeros(N_p, dtype=np.int64)
        ok, msg, r_pt, r_s, r_n, fins = _verify_scale_bind_zerocheck(blk["sb"], mw_p, b_p, S_p, N_p, tr, tag + b":sb")
        if not ok: return False, msg
        _add_main(f"{prefix}:y_q14", r_pt, fins[1])
        _add_main(f"{prefix}:y_i32", r_pt, fins[2])
        _add_u16(f"{prefix}:r_hi", r_pt, fins[3])
        _add_u16(f"{prefix}:r_lo", r_pt, fins[4])
        _add_main(f"{in_pfx}:step", r_s, fins[5])

        r_rc = tr.squeeze_fp2_vec(tag + b":rc", n_b + s_bits)
        v_yq, v_rh, v_rhc, v_yh, v_yhc, v_yl = [tuple(x) for x in blk["rc_vals"]]
        if fp2_add(v_rh, v_rhc) != (63, 0) or fp2_add(v_yh, v_yhc) != (32767, 0):
            return False, f"{prefix}: range complement mismatch"
        if fp2_add(v_yq, (Y_Q14_OFFSET, 0)) != fp2_add(fp2_mul(v_yh, (65536, 0)), v_yl):
            return False, f"{prefix}: y_q14 limb decomposition mismatch"
        _add_main(f"{prefix}:y_q14", r_rc, v_yq)
        for nm, v in zip(("r_hi", "r_hi_c", "y_hi", "y_hi_c", "y_lo"), (v_rh, v_rhc, v_yh, v_yhc, v_yl)):
            _add_u16(f"{prefix}:{nm}", r_rc, v)
        tr.absorb_fp2(tag + b":rc_v", (v_yq, v_rh, v_rhc, v_yh, v_yhc, v_yl))

        if share_input_from is None:
            ok, msg = _verify_aq_block(prefix, blk["aq"], input_name, S, K)
            if not ok: return False, msg
        return True, "ok"

    def _verify_rmsnorm_block(prefix, blk, res_name, gamma_q14):
        tag = prefix.encode()
        r_sh = tr.squeeze_fp2_vec(tag + b":sh", d_bits + s_bits)
        if len(blk["sh_vals"]) != 7:
            return False, f"{prefix}: sh_vals len != 7"
        v_res, v_hq12, v_rq12, v_rq12c, v_hlo, v_hhi, v_hhic = [tuple(x) for x in blk["sh_vals"]]
        if fp2_add(v_rq12, v_rq12c) != (3, 0) or fp2_add(fp2_mul(v_hq12, (4, 0)), v_rq12) != v_res:
            return False, f"{prefix}: h_q12 shift mismatch"
        if fp2_add(v_hhi, v_hhic) != (255, 0) or fp2_add(v_hq12, (1 << 23, 0)) != fp2_add(v_hlo, fp2_mul(v_hhi, (65536, 0))):
            return False, f"{prefix}: h_q12 range bound mismatch"
        _add_main(res_name, r_sh, v_res)
        _add_main(f"{prefix}:h_q12", r_sh, v_hq12)
        for nm, v in zip(("r_q12", "r_q12_c", "h_q12_lo", "h_q12_hi", "h_q12_hi_c"), (v_rq12, v_rq12c, v_hlo, v_hhi, v_hhic)):
            _add_u16(f"{prefix}:{nm}", r_sh, v)
        tr.absorb_fp2(tag + b":sh_v", (v_res, v_hq12, v_rq12, v_rq12c, v_hlo, v_hhi, v_hhic))

        r_ss = tr.squeeze_fp2_vec(tag + b":ss", s_bits)
        sq_sum = tuple(blk["sq_sum"])
        sq_fins = [tuple(x) for x in blk["sq_fins"]]
        ok, msg, r_sqpt, exp_sq = verify_general_sumcheck(sq_sum, blk["sq_polys"], sq_fins, degree=3, k=d_bits + s_bits, tr=tr, tag=tag + b":sq")
        if not ok: return False, msg
        ver_eq_ss = _eval_eq_point(r_ss, r_sqpt[d_bits:])
        if sq_fins[0] != ver_eq_ss or fp2_mul(ver_eq_ss, fp2_mul(sq_fins[1], sq_fins[1])) != exp_sq:
            return False, f"{prefix}: sum_sq sumcheck identity mismatch"
        _add_main(f"{prefix}:sum_sq", r_ss, sq_sum)
        _add_main(f"{prefix}:h_q12", r_sqpt, sq_fins[1])

        sum_sq_l, inv_rms_l = blk["sum_sq_l"], blk["inv_rms_l"]
        if len(sum_sq_l) != S or len(inv_rms_l) != S:
            return False, f"{prefix}: invalid sum_sq/inv_rms lengths"
        for s_i in range(S):
            ssq = int(sum_sq_l[s_i])
            if ssq < 0 or ssq >= P:
                return False, f"{prefix}: out-of-range sum_sq at pos {s_i}"
            exp_inv = _expected_inv_rms_from_sum_sq(ssq, model.D, model.luts["inv_rms_q14"])
            if int(inv_rms_l[s_i]) != exp_inv:
                return False, f"{prefix}: inv_rms LUT/shift mismatch at pos {s_i} ({inv_rms_l[s_i]} != {exp_inv})"
            _add_main(f"{prefix}:sum_sq", _bool_pt(s_i, s_bits), fp2_from_i64(ssq))
            _add_main(f"{prefix}:inv_rms", _bool_pt(s_i, s_bits), fp2_from_i64(exp_inv))
        tr.absorb_u64(tag + b":ssq_i", [x % P for x in sum_sq_l])
        tr.absorb_u64(tag + b":inv_i", [x % P for x in inv_rms_l])

        ok, msg, r1, f1 = _verify_deg3_bilin_zerocheck(blk["zc_n"], d_bits + s_bits, 16384, 8192, tr, tag + b":rn")
        if not ok: return False, msg
        _add_main(res_name, r1, f1[1])
        _add_main(f"{prefix}:inv_rms", r1[d_bits:], f1[2])
        _add_main(f"{prefix}:normed", r1, f1[3])
        _add_u16(f"{prefix}:rem_n", r1, f1[4])

        ok, msg, r2, f2 = _verify_deg3_bilin_zerocheck(blk["zc_g"], d_bits + s_bits, 16384, 8192, tr, tag + b":rg")
        if not ok: return False, msg
        if f2[2] != _eval_vec_mle_fp2(_pad_vec_to_pow2(gamma_q14), r2[:d_bits]):
            return False, f"{prefix}: public gamma_q14 mismatch"
        _add_main(f"{prefix}:normed", r2, f2[1])
        _add_main(f"{prefix}:out_q14", r2, f2[3])
        _add_u16(f"{prefix}:rem_g", r2, f2[4])

        r_c = tr.squeeze_fp2_vec(tag + b":rc", d_bits + s_bits)
        if len(blk["rc_vals"]) != 8:
            return False, f"{prefix}: rc_vals len != 8"
        rn, rnc, rg, rgc, v_nm, v_nlo, v_nhi, v_nhic = [tuple(x) for x in blk["rc_vals"]]
        if fp2_add(rn, rnc) != (16383, 0) or fp2_add(rg, rgc) != (16383, 0):
            return False, f"{prefix}: rmsnorm remainder complement mismatch"
        if fp2_add(v_nhi, v_nhic) != (32767, 0) or fp2_add(v_nm, (1 << 30, 0)) != fp2_add(v_nlo, fp2_mul(v_nhi, (65536, 0))):
            return False, f"{prefix}: rmsnorm normed range bound mismatch"
        for nm, v in zip(("rem_n", "rem_n_c", "rem_g", "rem_g_c"), (rn, rnc, rg, rgc)):
            _add_u16(f"{prefix}:{nm}", r_c, v)
        _add_main(f"{prefix}:normed", r_c, v_nm)
        for nm, v in zip(("n_lo", "n_hi", "n_hi_c"), (v_nlo, v_nhi, v_nhic)):
            _add_u16(f"{prefix}:{nm}", r_c, v)
        tr.absorb_fp2(tag + b":rc_v", (rn, rnc, rg, rgc, v_nm, v_nlo, v_nhi, v_nhic))
        return True, "ok"

    def _verify_rope_block(prefix, blk, src_name, n_heads):
        nh_p = _next_pow2(n_heads)
        nh_b = nh_p.bit_length() - 1
        tot_b = hd_bits + nh_b + s_bits
        tag = prefix.encode()

        r_swp = tr.squeeze_fp2_vec(tag + b":swp", tot_b)
        b_hi = hd_bits - 1
        r_bh = r_swp[b_hi]
        pt_src0 = r_swp[:b_hi] + [FP2_ZERO] + r_swp[b_hi + 1 :]
        pt_src1 = r_swp[:b_hi] + [FP2_ONE] + r_swp[b_hi + 1 :]
        v_swp, v_s0, v_s1 = [tuple(x) for x in blk["swp_v"]]
        exp_swp = fp2_add(fp2_mul(fp2_sub(FP2_ONE, r_bh), fp2_neg(v_s1)), fp2_mul(r_bh, v_s0))
        if v_swp != exp_swp:
            return False, f"{prefix}: half-swap identity mismatch"
        _add_main(f"{prefix}:swap", r_swp, v_swp)
        _add_main(src_name, pt_src0, v_s0)
        _add_main(src_name, pt_src1, v_s1)
        tr.absorb_fp2(tag + b":swp_v", (v_swp, v_s0, v_s1))

        rz = tr.squeeze_fp2_vec(tag + b":rz", tot_b)
        z_f = [tuple(x) for x in blk["zc_fins"]]
        ok, msg, r_pt, exp_z = verify_general_sumcheck(FP2_ZERO, blk["zc_polys"], z_f, degree=3, k=tot_b, tr=tr, tag=tag + b":zc")
        if not ok: return False, msg
        ver_eq = _eval_eq_point(rz, r_pt)
        if z_f[0] != ver_eq:
            return False, f"{prefix}: rope eq mismatch"

        # Independently open public cos_q14 and sin_q14!
        r_d, r_nh, r_s = r_pt[:hd_bits], r_pt[hd_bits : hd_bits + nh_b], r_pt[hd_bits + nh_b :]
        eq_nh = fp2_eq_table(r_nh, length=n_heads)
        sum_nh = (int(np.sum(eq_nh[:, 0], dtype=object) % P), int(np.sum(eq_nh[:, 1], dtype=object) % P))
        ver_cos = fp2_mul(sum_nh, eval_mle_matrix_fp2(model.cos_q14[:S], r_s, r_d))
        ver_sin = fp2_mul(sum_nh, eval_mle_matrix_fp2(model.sin_q14[:S], r_s, r_d))
        if z_f[5] != ver_cos or z_f[6] != ver_sin:
            return False, f"{prefix}: public RoPE cos/sin opening mismatch"
        lhs = fp2_add(fp2_mul(z_f[3], (16384, 0)), z_f[4])
        rhs = fp2_add(fp2_add(fp2_mul(z_f[1], ver_cos), fp2_mul(z_f[2], ver_sin)), (8192, 0))
        if fp2_mul(ver_eq, fp2_sub(lhs, rhs)) != exp_z:
            return False, f"{prefix}: rope identity mismatch"
        _add_main(src_name, r_pt, z_f[1])
        _add_main(f"{prefix}:swap", r_pt, z_f[2])
        _add_main(f"{prefix}:rot", r_pt, z_f[3])
        _add_u16(f"{prefix}:rem", r_pt, z_f[4])

        r_rc = tr.squeeze_fp2_vec(tag + b":rc", tot_b)
        rv0, rv1 = [tuple(x) for x in blk["rc_v"]]
        if fp2_add(rv0, rv1) != (16383, 0):
            return False, f"{prefix}: rope rem complement mismatch"
        _add_u16(f"{prefix}:rem", r_rc, rv0)
        _add_u16(f"{prefix}:rem_c", r_rc, rv1)
        tr.absorb_fp2(tag + b":rc_v", (rv0, rv1))
        return True, "ok"

    def _verify_attn_block(l_idx, atp):
        ltag = f"L{l_idx}:attn".encode()
        ok, msg = _verify_aq_block(f"L{l_idx}:qaq", atp["qaq"], f"L{l_idx}:q_rope:rot", S * model.H, model.hd)
        if not ok: return False, msg
        ok, msg = _verify_aq_block(f"L{l_idx}:kaq", atp["kaq"], f"L{l_idx}:k_rope:rot", S * model.H_kv, model.hd)
        if not ok: return False, msg

        r_sk = tr.squeeze_fp2_vec(ltag + b":qk:sk", s_bits)
        r_sq = tr.squeeze_fp2_vec(ltag + b":qk:sq", s_bits)
        r_h = tr.squeeze_fp2_vec(ltag + b":qk:h", h_bits)
        qk_sum = tuple(atp["qk_sum"])
        qk_fins = [tuple(x) for x in atp["qk_fins"]]
        ok, msg, r_qkd, exp_qk = verify_general_sumcheck(qk_sum, atp["qk_polys"], qk_fins, degree=3, k=hd_bits + h_bits, tr=tr, tag=ltag + b":qk")
        if not ok: return False, msg
        r_d_qk, r_h_qk = r_qkd[:hd_bits], r_qkd[hd_bits:]
        ver_eq_h = _eval_eq_point(r_h, r_h_qk)
        if qk_fins[0] != ver_eq_h or fp2_mul(ver_eq_h, fp2_mul(qk_fins[1], qk_fins[2])) != exp_qk:
            return False, f"L{l_idx}: attn qk identity mismatch"
        _add_main(f"L{l_idx}:qk_i32", r_sk + r_sq + r_h, qk_sum)
        _add_main(f"L{l_idx}:qaq:x_i8", r_d_qk + r_h_qk + r_sq, qk_fins[1])
        _add_main(f"L{l_idx}:kaq:x_i8", r_d_qk + r_h_qk[gqa_bits:] + r_sk, qk_fins[2])

        tot_hss = h_bits + 2 * s_bits
        rz_s1 = tr.squeeze_fp2_vec(ltag + b":sc1:rz", tot_hss)
        f_s1 = [tuple(x) for x in atp["sc1_fins"]]
        ok, msg, r_s1, exp_s1 = verify_general_sumcheck(FP2_ZERO, atp["sc1_polys"], f_s1, degree=4, k=tot_hss, tr=tr, tag=ltag + b":sc1")
        if not ok: return False, msg
        ver_eq_s1 = _eval_eq_point(rz_s1, r_s1)
        if f_s1[0] != ver_eq_s1:
            return False, f"L{l_idx}: sc1 eq mismatch"
        lhs = fp2_add(fp2_mul(f_s1[1], (65536, 0)), f_s1[2])
        rhs = fp2_mul(fp2_mul(f_s1[3], f_s1[4]), f_s1[5])
        if fp2_mul(ver_eq_s1, fp2_sub(lhs, rhs)) != exp_s1:
            return False, f"L{l_idx}: sc1 identity mismatch"
        r_s1_sk, r_s1_sq, r_s1_h = r_s1[:s_bits], r_s1[s_bits : 2 * s_bits], r_s1[2 * s_bits :]
        _add_main(f"L{l_idx}:t1", r_s1, f_s1[1])
        _add_u16(f"L{l_idx}:rem_t1", r_s1, f_s1[2])
        _add_main(f"L{l_idx}:qk_i32", r_s1, f_s1[3])
        _add_main(f"L{l_idx}:qaq:step", r_s1_h + r_s1_sq, f_s1[4])
        _add_main(f"L{l_idx}:kaq:step", r_s1_h[gqa_bits:] + r_s1_sk, f_s1[5])

        r_s2 = tr.squeeze_fp2_vec(ltag + b":sc2", tot_hss)
        if len(atp["sc2_v"]) != 10:
            return False, f"L{l_idx}: sc2_v len != 10"
        v_sc, v_t1, v_rsc, v_rscc, v_t1lo, v_t1hi, v_t1hic, v_sclo, v_schi, v_schic = [tuple(x) for x in atp["sc2_v"]]
        if fp2_add(v_rsc, v_rscc) != (16383, 0):
            return False, f"L{l_idx}: rem_sc complement mismatch"
        if fp2_add(fp2_mul(v_sc, (16384, 0)), v_rsc) != fp2_mul(v_t1, (model.inv_sqrt_hd_q14, 0)):
            return False, f"L{l_idx}: score inv_sqrt_hd identity mismatch"
        if fp2_add(v_t1hi, v_t1hic) != (32767, 0) or fp2_add(v_t1, (1 << 30, 0)) != fp2_add(v_t1lo, fp2_mul(v_t1hi, (65536, 0))):
            return False, f"L{l_idx}: t1 range bound mismatch"
        if fp2_add(v_schi, v_schic) != (32767, 0) or fp2_add(v_sc, (1 << 30, 0)) != fp2_add(v_sclo, fp2_mul(v_schi, (65536, 0))):
            return False, f"L{l_idx}: score range bound mismatch"
        _add_main(f"L{l_idx}:score", r_s2, v_sc)
        _add_main(f"L{l_idx}:t1", r_s2, v_t1)
        for nm, v in zip(("rem_sc", "rem_sc_c", "t1_lo", "t1_hi", "t1_hi_c", "sc_lo", "sc_hi", "sc_hi_c"), (v_rsc, v_rscc, v_t1lo, v_t1hi, v_t1hic, v_sclo, v_schi, v_schic)):
            _add_u16(f"L{l_idx}:{nm}", r_s2, v)
        tr.absorb_fp2(ltag + b":sc2_v", (v_sc, v_t1, v_rsc, v_rscc, v_t1lo, v_t1hi, v_t1hic, v_sclo, v_schi, v_schic))

        rz_cm = tr.squeeze_fp2_vec(ltag + b":cm:rz", tot_hss)
        rho_cm = tr.squeeze_fp2(ltag + b":cm:rho")
        f_cm = [tuple(x) for x in atp["cm_fins"]]
        if len(f_cm) != 7:
            return False, f"L{l_idx}: cm_fins len != 7"
        ok, msg, r_cm, exp_cm = verify_general_sumcheck(FP2_ZERO, atp["cm_polys"], f_cm, degree=3, k=tot_hss, tr=tr, tag=ltag + b":cm")
        if not ok: return False, msg
        ver_eq_cm = _eval_eq_point(rz_cm, r_cm)
        if f_cm[0] != ver_eq_cm:
            return False, f"L{l_idx}: causal mask eq mismatch"
        # Evaluate public causal mask at r_cm in O(h_bits + s_bits) with zero allocation
        ver_m = _eval_causal_mask_mle_fp2(r_cm, s_bits, S, model.H)
        if f_cm[1] != ver_m:
            return False, f"L{l_idx}: public causal mask opening mismatch"
        c1 = fp2_mul(ver_m, fp2_sub(fp2_sub(f_cm[2], f_cm[3]), f_cm[4]))
        c2 = fp2_sub(f_cm[6], fp2_mul(ver_m, f_cm[5]))
        if fp2_mul(ver_eq_cm, fp2_add(c1, fp2_mul(c2, rho_cm))) != exp_cm:
            return False, f"L{l_idx}: causal mask identity mismatch"
        _add_main(f"L{l_idx}:max_s", r_cm[s_bits:], f_cm[2])
        _add_main(f"L{l_idx}:score", r_cm, f_cm[3])
        _add_u16(f"L{l_idx}:exp_diff", r_cm, f_cm[4])
        _add_main(f"L{l_idx}:exp_w_raw", r_cm, f_cm[5])
        _add_main(f"L{l_idx}:exp_w", r_cm, f_cm[6])

        k_am_list, ms_list = atp["k_am"], atp["ms_l"]
        if len(k_am_list) != model.H * S or len(ms_list) != model.H * S:
            return False, f"L{l_idx}: invalid k_argmax length"
        idx_k = 0
        for hh in range(model.H):
            for sq_i in range(S):
                ka, msv = int(k_am_list[idx_k]), int(ms_list[idx_k])
                idx_k += 1
                if not (0 <= ka <= sq_i):
                    return False, f"L{l_idx}: causal k_argmax violation ({ka} > {sq_i})"
                if not (-(1 << 30) <= msv < (1 << 30)):
                    return False, f"L{l_idx}: max_s out of [-2^30, 2^30) range ({msv})"
                _add_main(f"L{l_idx}:max_s", _bool_pt(sq_i, s_bits) + _bool_pt(hh, h_bits), fp2_from_i64(msv))
                _add_main(f"L{l_idx}:score", _bool_pt(ka, s_bits) + _bool_pt(sq_i, s_bits) + _bool_pt(hh, h_bits), fp2_from_i64(msv))
        tr.absorb_i32(ltag + b":kam", k_am_list)
        tr.absorb_i32(ltag + b":msv", ms_list)

        r_dsq = tr.squeeze_fp2_vec(ltag + b":den:sq", s_bits)
        r_dh = tr.squeeze_fp2_vec(ltag + b":den:h", h_bits)
        den_sum, v_ew_den = tuple(atp["den_sum"]), tuple(atp["v_ew_den"])
        ok, msg, r_dsk, exp_den = verify_general_sumcheck(den_sum, atp["den_polys"], [v_ew_den], degree=1, k=s_bits, tr=tr, tag=ltag + b":den")
        if not ok or v_ew_den != exp_den:
            return False, f"L{l_idx}: denom sumcheck mismatch"
        _add_main(f"L{l_idx}:denom", r_dsq + r_dh, den_sum)
        _add_main(f"L{l_idx}:exp_w", r_dsk + r_dsq + r_dh, v_ew_den)

        r_vd = tr.squeeze_fp2_vec(ltag + b":pv:d", hd_bits)
        r_vsq = tr.squeeze_fp2_vec(ltag + b":pv:sq", s_bits)
        r_vh = tr.squeeze_fp2_vec(ltag + b":pv:h", h_bits)
        pv_sum, pv_fins = tuple(atp["pv_sum"]), [tuple(x) for x in atp["pv_fins"]]
        ok, msg, r_pv, exp_pv = verify_general_sumcheck(pv_sum, atp["pv_polys"], pv_fins, degree=3, k=s_bits + h_bits, tr=tr, tag=ltag + b":pv")
        if not ok: return False, msg
        r_pv_sk, r_pv_h = r_pv[:s_bits], r_pv[s_bits:]
        ver_eq_vh = _eval_eq_point(r_vh, r_pv_h)
        if pv_fins[0] != ver_eq_vh or fp2_mul(ver_eq_vh, fp2_mul(pv_fins[1], pv_fins[2])) != exp_pv:
            return False, f"L{l_idx}: pv sumcheck identity mismatch"
        _add_main(f"L{l_idx}:acc_v", r_vd + r_vsq + r_vh, pv_sum)
        _add_main(f"L{l_idx}:exp_w", r_pv_sk + r_vsq + r_pv_h, pv_fins[1])
        _add_main(f"L{l_idx}:v_proj:y_q14", r_vd + r_pv_h[gqa_bits:] + r_pv_sk, pv_fins[2])

        ok, msg, r_div, f_div = _verify_deg3_bilin_zerocheck(atp["div_zc"], hd_bits + s_bits + h_bits, 1, 0, tr, ltag + b":div")
        if not ok: return False, msg
        r_dv_d, r_dv_sq, r_dv_h = r_div[:hd_bits], r_div[hd_bits : hd_bits + s_bits], r_div[hd_bits + s_bits :]
        _add_main(f"L{l_idx}:attn_out", r_dv_d + r_dv_h + r_dv_sq, f_div[1])
        _add_main(f"L{l_idx}:denom", r_dv_sq + r_dv_h, f_div[2])
        _add_main(f"L{l_idx}:acc_v", r_div, f_div[3])
        _add_main(f"L{l_idx}:r_attn", r_div, fp2_neg(f_div[4]))

        ok, msg, r_sga, f_sga = _verify_deg3_bilin_zerocheck(atp["sgn_a_zc"], hd_bits + s_bits + h_bits, 0, 0, tr, ltag + b":sgna")
        if not ok: return False, msg
        _add_main(f"L{l_idx}:sgn_a", r_sga, f_sga[1])
        _add_main(f"L{l_idx}:acc_v", r_sga, f_sga[2])
        _add_main(f"L{l_idx}:abs_acc", r_sga, f_sga[3])
        _add_main(f"L{l_idx}:abs_acc", r_sga, f_sga[4])

        r_rb = tr.squeeze_fp2_vec(ltag + b":rb", hd_bits + s_bits + h_bits)
        if len(atp["rb_vals"]) != 13:
            return False, f"L{l_idx}: rb_vals len != 13"
        (v_den, v_ra, v_sgna, v_absa, v_sna, v_snac, v_aal, v_aam, v_aah,
         v_rph, v_rpl, v_rmh, v_rml) = [tuple(x) for x in atp["rb_vals"]]
        if fp2_add(v_sna, v_snac) != FP2_ONE:
            return False, f"L{l_idx}: s_neg_a boolean mismatch"
        if fp2_add(v_sgna, fp2_add(v_sna, v_sna)) != FP2_ONE:
            return False, f"L{l_idx}: sgn_a link mismatch"
        if v_absa != fp2_add(v_aal, fp2_add(fp2_mul(v_aam, (65536, 0)), fp2_mul(v_aah, (1 << 32, 0)))):
            return False, f"L{l_idx}: abs_acc non-negativity bound mismatch"
        two_ra = fp2_add(v_ra, v_ra)
        if fp2_add(fp2_sub(v_den, v_sna), two_ra) != fp2_add(fp2_mul(v_rph, (65536, 0)), v_rpl):
            return False, f"L{l_idx}: r_attn unique tie-break upper bound mismatch"
        if fp2_sub(fp2_add(fp2_sub(v_den, FP2_ONE), v_sna), two_ra) != fp2_add(fp2_mul(v_rmh, (65536, 0)), v_rml):
            return False, f"L{l_idx}: r_attn unique tie-break lower bound mismatch"
        _add_main(f"L{l_idx}:denom", r_rb[hd_bits:], v_den)
        _add_main(f"L{l_idx}:r_attn", r_rb, v_ra)
        _add_main(f"L{l_idx}:sgn_a", r_rb, v_sgna)
        _add_main(f"L{l_idx}:abs_acc", r_rb, v_absa)
        for nm, v in zip(("s_neg_a", "s_neg_a_c", "aa_lo", "aa_mid", "aa_hi", "ra_p_hi", "ra_p_lo", "ra_m_hi", "ra_m_lo"),
                         (v_sna, v_snac, v_aal, v_aam, v_aah, v_rph, v_rpl, v_rmh, v_rml)):
            _add_u16(f"L{l_idx}:{nm}", r_rb, v)
        tr.absorb_fp2(ltag + b":rb_v", (
            v_den, v_ra, v_sgna, v_absa, v_sna, v_snac, v_aal, v_aam, v_aah, v_rph, v_rpl, v_rmh, v_rml
        ))
        return True, "ok"

    # 2. Verify all L layers
    if len(proof["layers"]) != model.n_layers:
        return {"accepted": False, "failed_check": "layer_count_mismatch"}

    for l in range(model.n_layers):
        ld, lp = model.layers[l], proof["layers"][l]
        ltag = f"L{l}".encode()

        ok, msg = _verify_rmsnorm_block(f"L{l}:in_norm", lp["in_norm"], f"res_{l}", ld["in_ln_gamma"])
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}

        for pname, N, K, inp, share in [
            ("q_proj", model.D, model.D, f"L{l}:in_norm:out_q14", None),
            ("k_proj", model.D_kv, model.D, f"L{l}:in_norm:out_q14", f"L{l}:q_proj"),
            ("v_proj", model.D_kv, model.D, f"L{l}:in_norm:out_q14", f"L{l}:q_proj"),
        ]:
            ok, msg = _verify_lin_block(f"L{l}:{pname}", lp[pname], ld[f"{pname}_w"], ld[f"{pname}_mw"], ld[f"{pname}_b"], N, K, inp, share)
            if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}

        ok, msg = _verify_rope_block(f"L{l}:q_rope", lp["q_rope"], f"L{l}:q_proj:y_q14", model.H)
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}
        ok, msg = _verify_rope_block(f"L{l}:k_rope", lp["k_rope"], f"L{l}:k_proj:y_q14", model.H_kv)
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}
        ok, msg = _verify_attn_block(l, lp["attn"])
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}

        ok, msg = _verify_lin_block(f"L{l}:o_proj", lp["o_proj"], ld["o_proj_w"], ld["o_proj_mw"], ld["o_proj_b"], model.D, model.D, f"L{l}:attn_out", None)
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}

        r_m1 = tr.squeeze_fp2_vec(ltag + b":res1", d_bits + s_bits)
        rv1 = [tuple(x) for x in lp["res1_vals"]]
        if fp2_add(rv1[0], rv1[1]) != rv1[2]:
            return {"accepted": False, "failed_check": f"L{l}:res1_mismatch", "failed_layer": l}
        for nm, v in zip((f"res_{l}", f"L{l}:o_proj:y_q14", f"L{l}:res_mid"), rv1):
            _add_main(nm, r_m1, v)
        tr.absorb_fp2(ltag + b":res1_v", rv1)

        ok, msg = _verify_rmsnorm_block(f"L{l}:post_norm", lp["post_norm"], f"L{l}:res_mid", ld["post_ln_gamma"])
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}

        for pname, N, K, inp, share in [
            ("gate_proj", model.D_ffn, model.D, f"L{l}:post_norm:out_q14", None),
            ("up_proj", model.D_ffn, model.D, f"L{l}:post_norm:out_q14", f"L{l}:gate_proj"),
        ]:
            ok, msg = _verify_lin_block(f"L{l}:{pname}", lp[pname], ld[f"{pname}_w"], ld[f"{pname}_mw"], ld[f"{pname}_b"], N, K, inp, share)
            if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}

        r_gl = tr.squeeze_fp2_vec(ltag + b":glink", dffn_bits + s_bits)
        v_gt, v_si, v_rg, v_rgc = [tuple(x) for x in lp["gl_vals"]]
        if fp2_add(v_rg, v_rgc) != (31, 0):
            return {"accepted": False, "failed_check": f"L{l}:r_g_complement_mismatch", "failed_layer": l}
        if fp2_add(fp2_mul(fp2_sub(v_si, (32768, 0)), (32, 0)), v_rg) != v_gt:
            return {"accepted": False, "failed_check": f"L{l}:silu_idx_gate_link_mismatch", "failed_layer": l}
        _add_main(f"L{l}:gate_proj:y_q14", r_gl, v_gt)
        for nm, v in zip(("silu_idx", "r_g", "r_g_c"), (v_si, v_rg, v_rgc)):
            _add_u16(f"L{l}:{nm}", r_gl, v)
        tr.absorb_fp2(ltag + b":glink_v", (v_gt, v_si, v_rg, v_rgc))

        ok, msg, r_sw, f_sw = _verify_deg3_bilin_zerocheck(lp["swiglu_zc"], dffn_bits + s_bits, 512, 256, tr, ltag + b":swiglu")
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}
        _add_main(f"L{l}:silu_val", r_sw, f_sw[1])
        _add_main(f"L{l}:up_proj:y_q14", r_sw, f_sw[2])
        _add_main(f"L{l}:swiglu_q14", r_sw, f_sw[3])
        _add_u16(f"L{l}:rem_sw", r_sw, f_sw[4])

        r_swc = tr.squeeze_fp2_vec(ltag + b":swc", dffn_bits + s_bits)
        swcv = [tuple(x) for x in lp["swc_vals"]]
        if fp2_add(swcv[0], swcv[1]) != (511, 0):
            return {"accepted": False, "failed_check": f"L{l}:rem_sw_complement_mismatch", "failed_layer": l}
        _add_u16(f"L{l}:rem_sw", r_swc, swcv[0])
        _add_u16(f"L{l}:rem_sw_c", r_swc, swcv[1])
        tr.absorb_fp2(ltag + b":swc_v", swcv)

        ok, msg = _verify_lin_block(f"L{l}:down_proj", lp["down_proj"], ld["down_proj_w"], ld["down_proj_mw"], ld["down_proj_b"], model.D, model.D_ffn, f"L{l}:swiglu_q14", None)
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}

        r_m2 = tr.squeeze_fp2_vec(ltag + b":res2", d_bits + s_bits)
        rv2 = [tuple(x) for x in lp["res2_vals"]]
        if fp2_add(rv2[0], rv2[1]) != rv2[2]:
            return {"accepted": False, "failed_check": f"L{l}:res2_mismatch", "failed_layer": l}
        for nm, v in zip((f"L{l}:res_mid", f"L{l}:down_proj:y_q14", f"res_{l + 1}"), rv2):
            _add_main(nm, r_m2, v)
        tr.absorb_fp2(ltag + b":res2_v", rv2)

    # 3. Verify final RMSNorm + lm_head + Argmax
    ok, msg = _verify_rmsnorm_block("final_norm", proof["final_norm"], f"res_{model.n_layers}", model.final_ln_gamma)
    if not ok: return {"accepted": False, "failed_check": msg}
    ok, msg = _verify_lin_block("lm_head", proof["lm_head"], model.lm_head_w, model.lm_head_mw, None, model.vocab_size, model.D, "final_norm:out_q14", None)
    if not ok: return {"accepted": False, "failed_check": msg}

    for i in range(Sg):
        _add_main("lm_head:y_q14", _bool_pt(int(gen_tokens[i]), v_bits) + _bool_pt(g0 + i, s_bits), fp2_from_i64(claimed_max[i]))

    r_am_v = tr.squeeze_fp2_vec(b"am:v", v_bits)
    r_am_g = tr.squeeze_fp2_vec(b"am:g", sg_bits)
    am = proof["argmax"]
    v_am_hi, v_am_hic, v_am_lo = tuple(am["v_am_hi"]), tuple(am["v_am_hic"]), tuple(am["v_am_lo"])
    am_rows = [tuple(x) for x in am["am_logit_rows"]]
    if len(am_rows) != Sg or fp2_add(v_am_hi, v_am_hic) != (16383, 0):
        return {"accepted": False, "failed_check": "argmax_bounds_mismatch"}

    _add_u16("am_hi", r_am_v + r_am_g, v_am_hi)
    _add_u16("am_hi_c", r_am_v + r_am_g, v_am_hic)
    _add_u16("am_lo", r_am_v + r_am_g, v_am_lo)

    eq_g = fp2_eq_table(r_am_g, length=Sg)
    eq_v = fp2_eq_table(r_am_v, length=model.vocab_size)
    sum_eq_v = (int(np.sum(eq_v[:, 0], dtype=object) % P), int(np.sum(eq_v[:, 1], dtype=object) % P))
    pref0 = np.cumsum(np.concatenate([[0], eq_v[:, 0].astype(object)])) % P
    pref1 = np.cumsum(np.concatenate([[0], eq_v[:, 1].astype(object)])) % P
    exp_gap = FP2_ZERO
    for i in range(Sg):
        eg = (int(eq_g[i, 0]), int(eq_g[i, 1]))
        cm_row = fp2_mul(fp2_from_i64(claimed_max[i]), sum_eq_v)
        tie_row = (int(pref0[gen_tokens[i]]), int(pref1[gen_tokens[i]]))
        exp_gap = fp2_add(exp_gap, fp2_mul(eg, fp2_sub(fp2_sub(cm_row, am_rows[i]), tie_row)))
        _add_main("lm_head:y_q14", r_am_v + _bool_pt(g0 + i, s_bits), am_rows[i])
    if exp_gap != fp2_add(fp2_mul(v_am_hi, (65536, 0)), v_am_lo):
        return {"accepted": False, "failed_check": "argmax_gap_identity_mismatch"}
    tr.absorb_fp2(b"am:vals", [v_am_hi, v_am_hic, v_am_lo] + am_rows)

    # 4. Link LUT pools
    l_bits = max(1, (model.n_layers - 1).bit_length()) if model.n_layers > 1 else 0
    r_sil = tr.squeeze_fp2_vec(b"silu_link", dffn_bits + s_bits)
    s_links = [(tuple(a), tuple(b)) for a, b in proof["silu_link_vals"]]
    if len(s_links) != model.n_layers:
        return {"accepted": False, "failed_check": "silu_link_count_mismatch"}
    for l, (vi, vv) in enumerate(s_links):
        _add_u16(f"L{l}:silu_idx", r_sil, vi)
        _add_main(f"L{l}:silu_val", r_sil, vv)
        pt = r_sil + (_bool_pt(l, l_bits) if l_bits > 0 else [])
        _add_main("silu_q_idx", pt, vi)
        _add_main("silu_q_val", pt, vv)
    tr.absorb_fp2(b"silu_link_v", [x for p in s_links for x in p])

    r_exl = tr.squeeze_fp2_vec(b"exp_link", h_bits + 2 * s_bits)
    e_links = [(tuple(a), tuple(b)) for a, b in proof["exp_link_vals"]]
    if len(e_links) != model.n_layers:
        return {"accepted": False, "failed_check": "exp_link_count_mismatch"}
    for l, (vi, vv) in enumerate(e_links):
        _add_u16(f"L{l}:exp_diff", r_exl, vi)
        _add_main(f"L{l}:exp_w_raw", r_exl, vv)
        pt = r_exl + (_bool_pt(l, l_bits) if l_bits > 0 else [])
        _add_main("exp_q_idx", pt, vi)
        _add_main("exp_q_val", pt, vv)
    tr.absorb_fp2(b"exp_link_v", [x for p in e_links for x in p])

    # 5. Verify ALL 3 Sound 2-Phase LogUp-PIOPs
    id_fp2 = fp2_arr_from_i64(np.arange(LUT_SIZE, dtype=np.int64))
    ok, msg, mc1, ic1 = verify_logup_piop(proof["lu_u16"], u16_inner.log_total, id_fp2, None, alpha_u16, beta_u16, tr, b"lu:u16")
    if not ok: return {"accepted": False, "failed_check": msg}
    for nm, pt, v in mc1: _add_main("U16_POOL" if nm == "qk" else "m_u16", pt, v)
    for nm, pt, v in ic1: inv_claims.append(inv_layout.to_global_claim("hw_u16" if nm == "hw" else "ht_u16", pt, v))

    ok, msg, mc2, ic2 = verify_logup_piop(proof["lu_silu"], silu_q_len.bit_length() - 1, id_fp2, fp2_arr_from_i64(model.luts["silu_q9"].astype(np.int64)), alpha_silu, beta_silu, tr, b"lu:silu")
    if not ok: return {"accepted": False, "failed_check": msg}
    for nm, pt, v in mc2: _add_main({"qk": "silu_q_idx", "qv": "silu_q_val", "m": "m_silu"}[nm], pt, v)
    for nm, pt, v in ic2: inv_claims.append(inv_layout.to_global_claim("hw_silu" if nm == "hw" else "ht_silu", pt, v))

    ok, msg, mc3, ic3 = verify_logup_piop(proof["lu_exp"], exp_q_len.bit_length() - 1, id_fp2, fp2_arr_from_i64(model.luts["exp_q14"].astype(np.int64)), alpha_exp, beta_exp, tr, b"lu:exp")
    if not ok: return {"accepted": False, "failed_check": msg}
    for nm, pt, v in mc3: _add_main({"qk": "exp_q_idx", "qv": "exp_q_val", "m": "m_exp"}[nm], pt, v)
    for nm, pt, v in ic3: inv_claims.append(inv_layout.to_global_claim("hw_exp" if nm == "hw" else "ht_exp", pt, v))

    # 6. Canonical < P check on every direct claim value & verify BOTH Ligero Merkle PCS Batch Openings
    for _, v in main_claims:
        if not (0 <= int(v[0]) < P and 0 <= int(v[1]) < P):
            return {"accepted": False, "failed_check": "non_canonical_main_claim_value"}
    for _, v in inv_claims:
        if not (0 <= int(v[0]) < P and 0 <= int(v[1]) < P):
            return {"accepted": False, "failed_check": "non_canonical_inv_claim_value"}
    ok, msg = pcs_batch_verify(root_main, main_claims, proof["op_main"], tr, b"pcs:main", num_queries=num_queries, expected_total=main_layout.total_pow2)
    if not ok: return {"accepted": False, "failed_check": f"pcs_main:{msg}"}
    ok, msg = pcs_batch_verify(root_inv, inv_claims, proof["op_inv"], tr, b"pcs:inv", num_queries=num_queries, expected_total=inv_layout.total_pow2)
    if not ok: return {"accepted": False, "failed_check": f"pcs_inv:{msg}"}

    return {
        "accepted": True,
        "spec_version": "TS02",
        "protocol_status": "zero_gap_composed_fp2_ligero_pcs",
        "weight_openings_verified": True,
        "failed_check": None,
        "verify_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "main_claims_verified": len(main_claims),
        "inv_claims_verified": len(inv_claims),
    }
