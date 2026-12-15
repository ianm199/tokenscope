"""
TokenScope TS03 Composed Proof-of-Inference Protocol (M2: GKR-LogUp, Virtual _c Complements,
General GQA, Real-Model Clamping Gadgets, Arbitrary Sequence Length S, Zero Bundled Weights).

Key properties:
  1. Zero bundled weights (`0 bytes` in TS03B): offline BaseFold pre-committed weights
     pinned by a 32-byte `model_weight_digest`.
  2. M61 base witness (`8 B/elem`) + GKR-LogUp (zero `W_inv` commitment) + virtual
     range-check complements (`gkr:u16_c` over `B[i] - U16_POOL[i]`, zero `_c` slices).
  3. Arbitrary GQA ratio (`gqa = H // H_kv`, including non-pow2 `gqa = 3, 6, 7` for
     SmolLM2-135M and Qwen2.5-0.5B/1.5B/7B) via degree-2 grouped QK and PV Sumchecks.
  4. Runtime-exact real-model bounds and clamping:
       - RMSNorm `h_q12` in [-2^30, 2^30), ActQuant `|H| < 2^30`, `step <= 2^24`
       - Exact boolean `exp_diff = min(mask * (max_s - score), 65535)` clamping gadget
       - Arbitrary sequence length `2 <= S <= rope_max_pos` (non-power-of-two supported)
"""
import math
import time
import numpy as np

from tokenscope.ts03_capacity import check_capacity
from tokenscope.ts03_receipt import token_ids
from tokenscope.canonical_luts import Q_SCALE, LUT_SIZE, build_canonical_luts_numpy
from tokenscope.cpu_reference import SHIFT_W, cpu_quantize_act_per_token_q14
from tokenscope.ts02_field import (
    P,
    FP2_ZERO,
    FP2_ONE,
    fp2_add,
    fp2_sub,
    fp2_mul,
    fp2_inv,
    fp2_neg,
    fp2_from_i64,
    fp2_arr_add,
    fp2_arr_sub,
    fp2_arr_mul,
    fp2_arr_from_i64,
    fp2_eq_table,
    TS02Transcript,
)
from tokenscope.ts02_pcs import _eval_eq_point
from tokenscope.ts02_sumcheck import (
    _next_pow2,
    prove_general_sumcheck,
    verify_general_sumcheck,
    prove_matmul_fp2,
)
from tokenscope.ts02_protocol import (
    Y_Q14_OFFSET,
    SCORE_OFFSET,
    ExactInt8CpuModel,
    _pad_mat_to_pow2,
    _pad_vec_to_pow2,
    _bool_pt,
    _expected_inv_rms_from_sum_sq,
    _prove_deg3_bilin_zerocheck,
    _verify_deg3_bilin_zerocheck,
    _prove_scale_bind_zerocheck,
    _sub_claim_in_u16,
)
from tokenscope.ts03_basefold import (
    BaseFoldCommitment,
    basefold_batch_open,
    basefold_batch_verify,
    BASEFOLD_NUM_QUERIES,
)
from tokenscope.ts03_gkr_logup import prove_gkr_logup, verify_gkr_logup
from tokenscope.ts03_layout import (
    build_ts03_main_layout,
    build_u16_bounds_array,
    eval_u16_bounds_mle,
)
from tokenscope.ts03_weights import (
    PublicWeightCommitment,
    build_ts03_weight_layout,
    compute_ts03_weight_digest,
)

TS03_DOMAIN_SEP = b"TOKENSCOPE-TS03-M2-BASEFOLD"


def forward_with_witness_ts03(model: ExactInt8CpuModel, seq_tokens: list) -> dict:
    """
    Runtime-exact pure-integer Transformer forward pass recording all TS03 witness tensors,
    including clamped attention `exp_diff = min(raw_diff, 65535)` and `ed_ov`, `ed_clamped`.
    """
    S = len(seq_tokens)
    pos_ids = np.arange(S, dtype=np.int32)
    h = model.embed_q14[np.array(seq_tokens, dtype=np.int64)].copy()
    w = {"res_0": h.copy(), "layers": []}

    def _do_rmsnorm(x_q14, gamma_q14):
        x64 = x_q14.astype(np.int64)
        x_q12 = x64 >> 2
        r_q12 = x64 - (x_q12 << 2)
        sum_sq = np.sum(x_q12 * x_q12, axis=1)
        inv_rms = np.array(
            [_expected_inv_rms_from_sum_sq(int(sum_sq[t]), model.D, model.luts["inv_rms_q14"]) for t in range(S)],
            dtype=np.int64,
        )
        num_n = x64 * inv_rms[:, None] + 8192
        normed = num_n >> 14
        rem_n = num_n - (normed << 14)
        num_g = normed * gamma_q14.astype(np.int64)[None, :] + 8192
        out_q14 = (num_g >> 14).astype(np.int32)
        rem_g = num_g - (out_q14.astype(np.int64) << 14)
        return {
            "h_q12": x_q12, "r_q12": r_q12, "sum_sq": sum_sq, "inv_rms": inv_rms,
            "normed": normed, "rem_n": rem_n, "out_q14": out_q14, "rem_g": rem_g,
        }

    def _do_act_quant(x_q14):
        x_i8, step_x = cpu_quantize_act_per_token_q14(x_q14)
        x64 = x_q14.astype(np.int64)
        qrem = x64 - x_i8.astype(np.int64) * step_x.astype(np.int64)[:, None]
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
        x3 = x_2d.reshape(S, n_heads, model.hd).astype(np.int64)
        half = model.hd // 2
        x_swap = np.concatenate([-x3[:, :, half:], x3[:, :, :half]], axis=-1)
        c = model.cos_q14[pos_ids].astype(np.int64)[:, None, :]
        s = model.sin_q14[pos_ids].astype(np.int64)[:, None, :]
        num = x3 * c + x_swap * s + 8192
        rot = (num >> 14).astype(np.int32)
        rem = num - (rot.astype(np.int64) << 14)
        return {
            "rot": rot.reshape(S, n_heads * model.hd),
            "swap": x_swap.reshape(S, n_heads * model.hd),
            "rem": rem.reshape(S, n_heads * model.hd),
        }

    for ld in model.layers:
        lw = {}
        in_rm = _do_rmsnorm(h, ld["in_ln_gamma"])
        lw["in_norm"] = in_rm

        q_l = _do_linear(in_rm["out_q14"], ld["q_proj_w"], ld["q_proj_mw"], ld["q_proj_b"])
        k_l = _do_linear(in_rm["out_q14"], ld["k_proj_w"], ld["k_proj_mw"], ld["k_proj_b"])
        v_l = _do_linear(in_rm["out_q14"], ld["v_proj_w"], ld["v_proj_mw"], ld["v_proj_b"])
        lw["q_proj"], lw["k_proj"], lw["v_proj"] = q_l, k_l, v_l

        q_rp = _do_rope(q_l["y_q14"], model.H)
        k_rp = _do_rope(k_l["y_q14"], model.H_kv)
        lw["q_rope"], lw["k_rope"] = q_rp, k_rp

        qaq = _do_act_quant(q_rp["rot"].reshape(S * model.H, model.hd))
        kaq = _do_act_quant(k_rp["rot"].reshape(S * model.H_kv, model.hd))
        q_i8_3 = qaq["x_i8"].reshape(S, model.H, model.hd)
        q_st_2 = qaq["step_x"].reshape(S, model.H)
        k_i8_3 = kaq["x_i8"].reshape(S, model.H_kv, model.hd)
        k_st_2 = kaq["step_x"].reshape(S, model.H_kv)
        v_3 = v_l["y_q14"].reshape(S, model.H_kv, model.hd).astype(np.int64)

        qk_i32 = np.zeros((model.H, S, S), dtype=np.int64)
        t1_arr = np.zeros((model.H, S, S), dtype=np.int64)
        rem_t1 = np.zeros((model.H, S, S), dtype=np.int64)
        score_q12 = np.zeros((model.H, S, S), dtype=np.int64)
        rem_sc = np.zeros((model.H, S, S), dtype=np.int64)
        max_s = np.zeros((model.H, S), dtype=np.int64)
        k_argmax = np.zeros((model.H, S), dtype=np.int64)
        diff_q12 = np.zeros((model.H, S, S), dtype=np.int64)
        ed_clamped = np.zeros((model.H, S, S), dtype=np.int64)
        ed_ov = np.zeros((model.H, S, S), dtype=np.int64)
        exp_w = np.zeros((model.H, S, S), dtype=np.int64)
        denom = np.zeros((model.H, S), dtype=np.int64)
        acc_v = np.zeros((model.H, S, model.hd), dtype=np.int64)
        attn_out_3 = np.zeros((S, model.H, model.hd), dtype=np.int32)
        r_attn = np.zeros((model.H, S, model.hd), dtype=np.int64)

        for hh in range(model.H):
            kvh = hh // model.gqa
            dots = q_i8_3[:, hh, :].astype(np.int64) @ k_i8_3[:, kvh, :].astype(np.int64).T
            qk_i32[hh] = dots
            prod = dots * q_st_2[:, hh].astype(np.int64)[:, None] * k_st_2[:, kvh].astype(np.int64)[None, :]
            t1 = prod >> 16
            t1_arr[hh] = t1
            rem_t1[hh] = prod - (t1 << 16)
            p2 = t1 * model.inv_sqrt_hd_q14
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
                    raw_d = ms - int(sc[sq, sk])
                    if raw_d >= LUT_SIZE - 1:
                        diff_q12[hh, sq, sk] = LUT_SIZE - 1
                        ed_clamped[hh, sq, sk] = 1
                        ed_ov[hh, sq, sk] = raw_d - (LUT_SIZE - 1)
                    else:
                        diff_q12[hh, sq, sk] = raw_d
                        ed_clamped[hh, sq, sk] = 0
                        ed_ov[hh, sq, sk] = 0
                    exp_w[hh, sq, sk] = int(model.luts["exp_q14"][diff_q12[hh, sq, sk]])
                den = int(np.sum(exp_w[hh, sq, : sq + 1]))
                denom[hh, sq] = den
                av = exp_w[hh, sq, : sq + 1] @ v_3[: sq + 1, kvh, :]
                acc_v[hh, sq] = av
                half_d = den >> 1
                ao = np.where(av >= 0, (av + half_d) // den, -((-av + half_d) // den))
                attn_out_3[sq, hh] = ao.astype(np.int32)
                r_attn[hh, sq] = av - ao * den

        attn_out = attn_out_3.reshape(S, model.D)
        lw["attn"] = {
            "qaq": qaq, "kaq": kaq,
            "qk_i32": qk_i32, "t1": t1_arr, "rem_t1": rem_t1,
            "score_q12": score_q12, "rem_sc": rem_sc,
            "max_s": max_s, "k_argmax": k_argmax,
            "diff_q12": diff_q12, "ed_clamped": ed_clamped, "ed_ov": ed_ov,
            "exp_w": exp_w, "denom": denom, "acc_v": acc_v, "r_attn": r_attn,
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
        if not np.all((g_idx >= 0) & (g_idx < LUT_SIZE)):
            raise ValueError(f"SiLU idx out of [0..65535]: [{int(g_idx.min())}, {int(g_idx.max())}]")
        s9 = model.luts["silu_q9"][g_idx].astype(np.int64)
        num_sw = s9 * up_l["y_q14"].astype(np.int64) + 256
        swiglu = (num_sw >> 9).astype(np.int32)
        rem_sw = num_sw - (swiglu.astype(np.int64) << 9)
        lw["silu"] = {"idx": g_idx, "r_g": r_g, "val": s9, "swiglu_q14": swiglu, "rem_sw": rem_sw}

        down_l = _do_linear(swiglu, ld["down_proj_w"], ld["down_proj_mw"], ld["down_proj_b"])
        lw["down_proj"] = down_l
        h = (res_mid.astype(np.int64) + down_l["y_q14"].astype(np.int64)).astype(np.int32)
        lw["res_out"] = h.copy()
        w["layers"].append(lw)

    fin_rm = _do_rmsnorm(h, model.final_ln_gamma)
    w["final_norm"] = fin_rm
    lm_l = _do_linear(fin_rm["out_q14"], model.lm_head_w, model.lm_head_mw, None)
    w["lm_head"] = lm_l
    w["logits_q14"] = lm_l["y_q14"]
    return w


def _verify_matmul_no_weights(proof: dict, M: int, N: int, K: int, tr: TS02Transcript, tag: bytes):
    m_bits = _next_pow2(M).bit_length() - 1
    n_bits = _next_pow2(N).bit_length() - 1
    k_bits = _next_pow2(K).bit_length() - 1

    r_row = tr.squeeze_fp2_vec(tag + b":r_row", m_bits)
    r_col = tr.squeeze_fp2_vec(tag + b":r_col", n_bits)

    claimed_y = tuple(proof["claimed_y"])
    v_x = tuple(proof["v_x"])
    v_w = tuple(proof["v_w"])
    ok, msg, r_k, exp_final = verify_general_sumcheck(
        claimed_y, proof["polys"], [v_x, v_w], degree=2, k=k_bits, tr=tr, tag=tag + b":sc"
    )
    if not ok:
        return False, msg, None, None, None
    if fp2_mul(v_x, v_w) != exp_final:
        return False, f"{tag.decode()}: final product mismatch", None, None, None
    return True, "ok", (r_col + r_row, claimed_y), (r_k + r_row, v_x), (r_k + r_col, v_w)


def _eval_lt_const(r_bits: list, bound: int):
    b = len(r_bits)
    if bound <= 0:
        return FP2_ZERO
    if bound >= (1 << b):
        return FP2_ONE
    eq_p = FP2_ONE
    lt_p = FP2_ZERO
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


def _prove_scale_bind_zerocheck_ts03(y_i32_pad, y_q14_pad, r_hi_pad, r_lo_pad, step_pad, mw_pad, bias_pad, S, S_p, N_p, tr, tag):
    s_bits, n_bits = S_p.bit_length() - 1, N_p.bit_length() - 1
    rz_n = tr.squeeze_fp2_vec(tag + b":rz_n", n_bits)
    rz_s = tr.squeeze_fp2_vec(tag + b":rz_s", s_bits)
    eq_z = fp2_eq_table(rz_n + rz_s)

    yq, yi = fp2_arr_from_i64(y_q14_pad), fp2_arr_from_i64(y_i32_pad)
    rh, rl = fp2_arr_from_i64(r_hi_pad), fp2_arr_from_i64(r_lo_pad)
    st_fp2 = fp2_arr_from_i64(np.repeat(step_pad, N_p))
    mw_fp2 = fp2_arr_from_i64(np.tile(mw_pad, S_p))
    b_mat = np.zeros((S_p, N_p), dtype=np.int64)
    b_mat[:S, :] = bias_pad[None, :]
    b_fp2 = fp2_arr_from_i64(b_mat.reshape(-1))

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


def _verify_scale_bind_no_weights(proof: dict, S: int, S_p: int, N_p: int, has_bias: bool, tr: TS02Transcript, tag: bytes):
    s_bits = S_p.bit_length() - 1
    n_bits = N_p.bit_length() - 1
    tot_bits = s_bits + n_bits
    rz_n = tr.squeeze_fp2_vec(tag + b":rz_n", n_bits)
    rz_s = tr.squeeze_fp2_vec(tag + b":rz_s", s_bits)
    rz = rz_n + rz_s
    fins = [tuple(x) for x in proof["fins"]]
    ok, msg, r_pt, exp_val = verify_general_sumcheck(
        FP2_ZERO, proof["polys"], fins, degree=4, k=tot_bits, tr=tr, tag=tag + b":zc"
    )
    if not ok:
        return False, msg, None, None, None, None, FP2_ZERO
    if len(fins) != 8:
        return False, f"{tag.decode()}: expected 8 final evals", None, None, None, None, FP2_ZERO
    r_n = r_pt[:n_bits]
    r_s = r_pt[n_bits:]
    ver_eq = _eval_eq_point(rz, r_pt)
    if fins[0] != ver_eq:
        return False, f"{tag.decode()}: eq mismatch", None, None, None, None, FP2_ZERO
    if not has_bias and fins[7] != FP2_ZERO:
        return False, f"{tag.decode()}: nonzero bias eval on bias-free projection", None, None, None, None, FP2_ZERO
    lhs = fp2_add(
        fp2_add(fp2_mul(fp2_sub(fins[1], fins[7]), (1 << 22, 0)), fp2_mul(fins[3], (65536, 0))),
        fins[4],
    )
    rhs = fp2_add(fp2_mul(fp2_mul(fins[2], fins[5]), fins[6]), (1 << 21, 0))
    if fp2_mul(ver_eq, fp2_sub(lhs, rhs)) != exp_val:
        return False, f"{tag.decode()}: scale-bind algebraic identity mismatch", None, None, None, None, FP2_ZERO
    v_b = FP2_ZERO
    if has_bias:
        sum_s = _eval_lt_const(r_s, S)
        if sum_s == FP2_ZERO:
            return False, f"{tag.decode()}: zero valid_s factor", None, None, None, None, FP2_ZERO
        v_b = fp2_mul(fins[7], fp2_inv(sum_s))
    return True, "ok", r_pt, r_s, r_n, fins, v_b


def prove_ts03_inference(
    model: ExactInt8CpuModel,
    w_comm: PublicWeightCommitment,
    prompt_tokens: list,
    gen_tokens: list,
    num_queries: int = BASEFOLD_NUM_QUERIES,
    use_cuda: bool = False,
    verbose: bool = False,
) -> dict:
    """Generate a zero-bundled-weight TS03 BaseFold + GKR-LogUp proof for exact-INT8 inference."""
    t0 = time.perf_counter()
    prompt_tokens = token_ids(prompt_tokens, model.vocab_size)
    gen_tokens = token_ids(gen_tokens, model.vocab_size)
    seq_tokens = prompt_tokens + gen_tokens[:-1]
    S = len(seq_tokens)
    Sg = len(gen_tokens)
    g0 = len(prompt_tokens) - 1
    arch = w_comm.arch
    rmp = arch["rope_max_pos"]

    if S < 2 or S > rmp or Sg < 1 or g0 < 0 or g0 + Sg > S:
        raise ValueError(f"TS03 requires 2 <= S <= {rmp}, got S={S}, Sg={Sg}")

    main_layout, u16_inner, u16_bounds = build_ts03_main_layout(arch, S, Sg)
    check_capacity(main_layout.total_pow2, use_cuda)

    wit = forward_with_witness_ts03(model, seq_tokens)
    logits = wit["logits_q14"]
    claimed_max = [int(logits[g0 + i, gen_tokens[i]]) for i in range(Sg)]

    S_p, Sg_p = _next_pow2(S), _next_pow2(Sg)
    D_p, Dkv_p, Dffn_p, V_p = _next_pow2(model.D), _next_pow2(model.D_kv), _next_pow2(model.D_ffn), _next_pow2(model.vocab_size)
    H_p, Hkv_p, hd_p = _next_pow2(model.H), _next_pow2(model.H_kv), _next_pow2(model.hd)

    main_arrays = {}
    u16_arrays = {}

    def _pack_aq(prefix, aq, R_outer, R_inner, C):
        R_op, R_ip, C_p = _next_pow2(R_outer), _next_pow2(R_inner), _next_pow2(C)
        R_p = R_op * R_ip
        if R_inner == 1:
            x_i8 = _pad_mat_to_pow2(aq["x_i8"])
            st = _pad_vec_to_pow2(aq["step_x"], pad_val=1)
            qr = _pad_mat_to_pow2(aq["qrem"])
            h_in = _pad_mat_to_pow2(aq["x_in"])
        else:
            def _pad_grid(mat_2d, pad_v=0):
                out = np.full((R_op, R_ip, C_p), pad_v, dtype=np.int64)
                out[:R_outer, :R_inner, :C] = mat_2d.reshape(R_outer, R_inner, C).astype(np.int64)
                return out.reshape(-1)
            x_i8 = _pad_grid(aq["x_i8"])
            qr = _pad_grid(aq["qrem"])
            h_in = _pad_grid(aq["x_in"])
            st_2 = np.full((R_op, R_ip), 1, dtype=np.int64)
            st_2[:R_outer, :R_inner] = aq["step_x"].reshape(R_outer, R_inner).astype(np.int64)
            st = st_2.reshape(-1)
        s_neg = (h_in < 0).astype(np.int64)
        sgn = 1 - 2 * s_neg
        abs_h = np.abs(h_in)
        main_arrays[f"{prefix}:x_i8"] = fp2_arr_from_i64(x_i8)
        main_arrays[f"{prefix}:step"] = fp2_arr_from_i64(st)
        main_arrays[f"{prefix}:qrem"] = fp2_arr_from_i64(qr)
        main_arrays[f"{prefix}:sgn"] = fp2_arr_from_i64(sgn)
        main_arrays[f"{prefix}:abs_h"] = fp2_arr_from_i64(abs_h)

        st_m1 = st - 1
        assert np.all((st_m1 >= 0) & ((st_m1 >> 16) <= 255)), f"{prefix}: step out of [1, 2^24]"
        st_rep = np.repeat(st, C_p)
        qrem_p = st_rep - s_neg + 2 * qr
        qrem_m = st_rep - 1 + s_neg - 2 * qr
        assert np.all((qrem_p >= 0) & ((qrem_p >> 16) <= 511)), f"{prefix}: qrem_p out of [0, 2^25)"
        assert np.all((qrem_m >= 0) & ((qrem_m >> 16) <= 511)), f"{prefix}: qrem_m out of [0, 2^25)"
        rem_cap = 127 * st_rep - abs_h
        assert np.all((abs_h >= 0) & ((abs_h >> 16) <= 16383)), f"{prefix}: |H| exceeds 2^30"
        assert np.all((rem_cap >= 0) & ((rem_cap >> 16) <= 32767)), f"{prefix}: |H| <= 127*step bound violated"

        u16_arrays[f"{prefix}:x_off"] = fp2_arr_from_i64(x_i8 + 127)
        u16_arrays[f"{prefix}:step_m1_lo"] = fp2_arr_from_i64(st_m1 & 0xFFFF)
        u16_arrays[f"{prefix}:step_m1_hi"] = fp2_arr_from_i64(st_m1 >> 16)
        u16_arrays[f"{prefix}:s_neg"] = fp2_arr_from_i64(s_neg)
        u16_arrays[f"{prefix}:qrem_p_lo"] = fp2_arr_from_i64(qrem_p & 0xFFFF)
        u16_arrays[f"{prefix}:qrem_p_hi"] = fp2_arr_from_i64(qrem_p >> 16)
        u16_arrays[f"{prefix}:qrem_m_lo"] = fp2_arr_from_i64(qrem_m & 0xFFFF)
        u16_arrays[f"{prefix}:qrem_m_hi"] = fp2_arr_from_i64(qrem_m >> 16)
        u16_arrays[f"{prefix}:ab_p_lo"] = fp2_arr_from_i64(abs_h & 0xFFFF)
        u16_arrays[f"{prefix}:ab_p_hi"] = fp2_arr_from_i64(abs_h >> 16)
        u16_arrays[f"{prefix}:ab_m_lo"] = fp2_arr_from_i64(rem_cap & 0xFFFF)
        u16_arrays[f"{prefix}:ab_m_hi"] = fp2_arr_from_i64(rem_cap >> 16)

    def _pack_rmsnorm(prefix, rm):
        hq12 = _pad_mat_to_pow2(rm["h_q12"])
        hq_sh = hq12 + (1 << 30)
        assert np.all((hq_sh >= 0) & ((hq_sh >> 16) <= 32767)), f"{prefix}: h_q12 out of [-2^30, 2^30)"
        main_arrays[f"{prefix}:h_q12"] = fp2_arr_from_i64(hq12)
        rq = _pad_mat_to_pow2(rm["r_q12"], pad_val=0)
        u16_arrays[f"{prefix}:r_q12"] = fp2_arr_from_i64(rq)
        u16_arrays[f"{prefix}:h_q12_lo"] = fp2_arr_from_i64(hq_sh & 0xFFFF)
        u16_arrays[f"{prefix}:h_q12_hi"] = fp2_arr_from_i64(hq_sh >> 16)
        main_arrays[f"{prefix}:sum_sq"] = fp2_arr_from_i64(_pad_vec_to_pow2(rm["sum_sq"], pad_val=0))
        main_arrays[f"{prefix}:inv_rms"] = fp2_arr_from_i64(_pad_vec_to_pow2(rm["inv_rms"], pad_val=0))
        nm = _pad_mat_to_pow2(rm["normed"])
        nm_sh = nm + (1 << 30)
        assert np.all((nm_sh >= 0) & ((nm_sh >> 16) <= 32767)), f"{prefix}: normed out of [-2^30, 2^30)"
        main_arrays[f"{prefix}:normed"] = fp2_arr_from_i64(nm)
        main_arrays[f"{prefix}:out_q14"] = fp2_arr_from_i64(_pad_mat_to_pow2(rm["out_q14"]))
        rn = _pad_mat_to_pow2(rm["rem_n"], pad_val=8192)
        rg = _pad_mat_to_pow2(rm["rem_g"], pad_val=8192)
        u16_arrays[f"{prefix}:rem_n"] = fp2_arr_from_i64(rn)
        u16_arrays[f"{prefix}:rem_g"] = fp2_arr_from_i64(rg)
        u16_arrays[f"{prefix}:n_lo"] = fp2_arr_from_i64(nm_sh & 0xFFFF)
        u16_arrays[f"{prefix}:n_hi"] = fp2_arr_from_i64(nm_sh >> 16)

    def _pack_lin(prefix, lin, N, K, share_input_from=None):
        if share_input_from is None:
            _pack_aq(prefix, lin, S, 1, K)
        main_arrays[f"{prefix}:y_i32"] = fp2_arr_from_i64(_pad_mat_to_pow2(lin["y_i32"]))
        main_arrays[f"{prefix}:y_q14"] = fp2_arr_from_i64(_pad_mat_to_pow2(lin["y_q14"]))
        u16_arrays[f"{prefix}:r_hi"] = fp2_arr_from_i64(_pad_mat_to_pow2(lin["r_hi"], pad_val=32))
        u16_arrays[f"{prefix}:r_lo"] = fp2_arr_from_i64(_pad_mat_to_pow2(lin["r_lo"], pad_val=0))
        u16_arrays[f"{prefix}:y_hi"] = fp2_arr_from_i64(_pad_mat_to_pow2(lin["y_hi"], pad_val=16384))
        u16_arrays[f"{prefix}:y_lo"] = fp2_arr_from_i64(_pad_mat_to_pow2(lin["y_lo"], pad_val=0))

    def _pack_rope(prefix, rp):
        main_arrays[f"{prefix}:rot"] = fp2_arr_from_i64(_pad_mat_to_pow2(rp["rot"]))
        main_arrays[f"{prefix}:swap"] = fp2_arr_from_i64(_pad_mat_to_pow2(rp["swap"]))
        u16_arrays[f"{prefix}:rem"] = fp2_arr_from_i64(_pad_mat_to_pow2(rp["rem"], pad_val=8192))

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

        at = lw["attn"]
        _pack_aq(f"L{l}:qaq", at["qaq"], S, model.H, model.hd)
        _pack_aq(f"L{l}:kaq", at["kaq"], S, model.H_kv, model.hd)
        main_arrays[f"L{l}:qk_i32"] = fp2_arr_from_i64(_pad_3d(at["qk_i32"], H_p, S_p, S_p))
        t1_arr = _pad_3d(at["t1"], H_p, S_p, S_p)
        t1_sh = t1_arr + (1 << 30)
        assert np.all((t1_sh >= 0) & ((t1_sh >> 16) <= 32767))
        main_arrays[f"L{l}:t1"] = fp2_arr_from_i64(t1_arr)
        u16_arrays[f"L{l}:rem_t1"] = fp2_arr_from_i64(_pad_3d(at["rem_t1"], H_p, S_p, S_p))
        u16_arrays[f"L{l}:t1_lo"] = fp2_arr_from_i64(t1_sh & 0xFFFF)
        u16_arrays[f"L{l}:t1_hi"] = fp2_arr_from_i64(t1_sh >> 16)

        sc_arr = _pad_3d(at["score_q12"], H_p, S_p, S_p)
        sc_sh = sc_arr + (1 << 30)
        assert np.all((sc_sh >= 0) & ((sc_sh >> 16) <= 32767))
        main_arrays[f"L{l}:score"] = fp2_arr_from_i64(sc_arr)
        u16_arrays[f"L{l}:rem_sc"] = fp2_arr_from_i64(_pad_3d(at["rem_sc"], H_p, S_p, S_p))
        u16_arrays[f"L{l}:sc_lo"] = fp2_arr_from_i64(sc_sh & 0xFFFF)
        u16_arrays[f"L{l}:sc_hi"] = fp2_arr_from_i64(sc_sh >> 16)
        main_arrays[f"L{l}:max_s"] = fp2_arr_from_i64(_pad_mat_to_pow2(at["max_s"]))

        ed = _pad_3d(at["diff_q12"], H_p, S_p, S_p, pad_val=0)
        ed_cl = _pad_3d(at["ed_clamped"], H_p, S_p, S_p, pad_val=0)
        ed_ov_arr = _pad_3d(at["ed_ov"], H_p, S_p, S_p, pad_val=0)
        assert np.all((ed_ov_arr >= 0) & ((ed_ov_arr >> 16) <= 32767))
        ew_raw = model.luts["exp_q14"][ed].astype(np.int64)
        ew = _pad_3d(at["exp_w"], H_p, S_p, S_p, pad_val=0)
        u16_arrays[f"L{l}:exp_diff"] = fp2_arr_from_i64(ed)
        u16_arrays[f"L{l}:ed_clamped"] = fp2_arr_from_i64(ed_cl)
        u16_arrays[f"L{l}:ed_ov_lo"] = fp2_arr_from_i64(ed_ov_arr & 0xFFFF)
        u16_arrays[f"L{l}:ed_ov_hi"] = fp2_arr_from_i64(ed_ov_arr >> 16)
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
        assert np.all((abs_acc >= 0) & ((abs_acc >> 32) < LUT_SIZE))
        main_arrays[f"L{l}:sgn_a"] = fp2_arr_from_i64(sgn_a)
        main_arrays[f"L{l}:abs_acc"] = fp2_arr_from_i64(abs_acc)
        u16_arrays[f"L{l}:s_neg_a"] = fp2_arr_from_i64(s_neg_a)
        u16_arrays[f"L{l}:aa_lo"] = fp2_arr_from_i64(abs_acc & 0xFFFF)
        u16_arrays[f"L{l}:aa_mid"] = fp2_arr_from_i64((abs_acc >> 16) & 0xFFFF)
        u16_arrays[f"L{l}:aa_hi"] = fp2_arr_from_i64(abs_acc >> 32)
        den_3d = np.repeat(den_p, hd_p)
        ra_p = den_3d - s_neg_a + 2 * ra
        ra_m = den_3d - 1 + s_neg_a - 2 * ra
        assert np.all(ra_p >= 0) and np.all(ra_m >= 0)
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
        main_arrays[f"L{l}:silu_val"] = fp2_arr_from_i64(sv)
        main_arrays[f"L{l}:swiglu_q14"] = fp2_arr_from_i64(sw)
        u16_arrays[f"L{l}:rem_sw"] = fp2_arr_from_i64(rsw)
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
    u16_arrays["am_hi"] = fp2_arr_from_i64(am_hi.reshape(-1))
    u16_arrays["am_lo"] = fp2_arr_from_i64(am_lo.reshape(-1))

    # Pack U16_POOL and compute BOTH direct and virtual-complement histograms!
    u16_buf = u16_inner.pack(u16_arrays)
    u16_ints = u16_buf[:, 0].astype(np.int64)
    b_ints = build_u16_bounds_array(u16_inner, u16_bounds)
    u16_comp_ints = b_ints - u16_ints
    assert np.all((u16_ints >= 0) & (u16_ints < LUT_SIZE)), "U16_POOL lower bound violated"
    assert np.all((u16_comp_ints >= 0) & (u16_comp_ints < LUT_SIZE)), "U16_POOL virtual upper bound violated"
    m_u16 = np.bincount(u16_ints, minlength=LUT_SIZE).astype(np.int64)
    m_u16_c = np.bincount(u16_comp_ints, minlength=LUT_SIZE).astype(np.int64)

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
        return qi_p, qv_p, m_tbl

    silu_qi_p, silu_qv_p, m_silu = _pad_lut_pool(all_silu_idx, all_silu_val, model.luts["silu_q9"])
    exp_qi_p, exp_qv_p, m_exp = _pad_lut_pool(all_exp_idx, all_exp_val, model.luts["exp_q14"])

    main_arrays["U16_POOL"] = u16_buf
    main_arrays["m_u16"] = fp2_arr_from_i64(m_u16)
    main_arrays["m_u16_c"] = fp2_arr_from_i64(m_u16_c)
    main_arrays["silu_q_idx"] = fp2_arr_from_i64(silu_qi_p)
    main_arrays["silu_q_val"] = fp2_arr_from_i64(silu_qv_p)
    main_arrays["m_silu"] = fp2_arr_from_i64(m_silu)
    main_arrays["exp_q_idx"] = fp2_arr_from_i64(exp_qi_p)
    main_arrays["exp_q_val"] = fp2_arr_from_i64(exp_qv_p)
    main_arrays["m_exp"] = fp2_arr_from_i64(m_exp)

    # ---------- BASEFOLD COMMITMENT (M61 base field, ZERO W_inv!) ----------
    t_pack = time.perf_counter()
    if use_cuda:
        from tokenscope.ts03_cuda_pcs import (
            CudaBaseFoldCommitment,
            cuda_basefold_batch_open,
            cuda_prove_gkr_logup,
        )
        from tokenscope.ts03_cuda_sumcheck import (
            cuda_prove_matmul_fp2,
            cuda_prove_scale_bind_zerocheck_ts03,
            cuda_prove_deg3_bilin_zerocheck,
        )
        _mm_fn = cuda_prove_matmul_fp2
        _sb_fn = cuda_prove_scale_bind_zerocheck_ts03
        _bilin_fn = lambda a, b, c, d, scale_c, const_bias, tr, tag: (
            cuda_prove_deg3_bilin_zerocheck(a, b, c, d, scale_c, const_bias, tr, tag)
            if int(a.shape[0]) >= 8192
            else _prove_deg3_bilin_zerocheck(a, b, c, d, scale_c, const_bias, tr, tag)
        )
        buf_main_m61 = np.zeros(main_layout.total_pow2, dtype=np.uint64)
        for nm, info in main_layout.slices.items():
            off = info["offset"]
            buf_main_m61[off : off + info["raw_len"]] = main_arrays[nm][:, 0]
        comm_main = CudaBaseFoldCommitment(buf_main_m61)
    else:
        _mm_fn = prove_matmul_fp2
        _sb_fn = _prove_scale_bind_zerocheck_ts03
        _bilin_fn = _prove_deg3_bilin_zerocheck
        buf_main_fp2 = main_layout.pack(main_arrays)
        comm_main = BaseFoldCommitment(buf_main_fp2[:, 0].copy())
    t_comm = time.perf_counter()
    if verbose:
        print(f"  [TS03] pack={t_pack - t0:.2f}s | commit_main(2^{main_layout.log_total})={t_comm - t_pack:.2f}s", flush=True)

    tr = TS02Transcript(TS03_DOMAIN_SEP)
    tr.absorb_bytes(b"weight_digest", bytes.fromhex(w_comm.model_weight_digest))
    tr.absorb_bytes(b"weight_root", w_comm.weight_root)
    tr.absorb_i32(b"arch", [
        arch["n_layers"], arch["D"], arch["D_ffn"], arch["H"], arch["H_kv"],
        arch["vocab_size"], arch["rope_max_pos"], arch["bias_mask"],
        S, Sg, len(prompt_tokens),
    ])
    tr.absorb_i32(b"seq_tokens", seq_tokens)
    tr.absorb_i32(b"gen_tokens", gen_tokens)
    tr.absorb_i32(b"claimed_max", claimed_max)
    tr.absorb_bytes(b"root_main", comm_main.root)

    alpha_u16, beta_u16 = tr.squeeze_fp2(b"lu:u16:a"), tr.squeeze_fp2(b"lu:u16:b")
    alpha_u16c, beta_u16c = tr.squeeze_fp2(b"lu:u16c:a"), tr.squeeze_fp2(b"lu:u16c:b")
    alpha_silu, beta_silu = tr.squeeze_fp2(b"lu:silu:a"), tr.squeeze_fp2(b"lu:silu:b")
    alpha_exp, beta_exp = tr.squeeze_fp2(b"lu:exp:a"), tr.squeeze_fp2(b"lu:exp:b")

    id_u16_tbl = np.arange(LUT_SIZE, dtype=np.int64)
    main_claims, weight_claims = [], []

    def _add_main(name, r_local, val):
        main_claims.append(main_layout.to_global_claim(name, r_local, val))

    def _add_u16(name, r_local, val):
        main_claims.append(_sub_claim_in_u16(main_layout, u16_inner, name, r_local, val))

    def _add_wgt(name, r_local, val):
        weight_claims.append(w_comm.to_global_claim(name, r_local, val))

    def _eval_main(name, r_local):
        pt, _ = main_layout.to_global_claim(name, r_local, FP2_ZERO)
        return comm_main.eval_mle(pt)

    def _eval_u16(name, r_local):
        pt, _ = _sub_claim_in_u16(main_layout, u16_inner, name, r_local, FP2_ZERO)
        return comm_main.eval_mle(pt)

    s_bits, sg_bits = S_p.bit_length() - 1, Sg_p.bit_length() - 1
    rmp_bits = rmp.bit_length() - 1
    d_bits, dffn_bits, v_bits = D_p.bit_length() - 1, Dffn_p.bit_length() - 1, V_p.bit_length() - 1
    h_bits, hkv_bits, hd_bits = H_p.bit_length() - 1, Hkv_p.bit_length() - 1, hd_p.bit_length() - 1

    # 1. Pre-Committed Embedding Binding
    r_es = tr.squeeze_fp2_vec(b"emb:s", s_bits)
    r_ed = tr.squeeze_fp2_vec(b"emb:d", d_bits)
    eq_es = fp2_eq_table(r_es, length=S)
    emb_row_evals = []
    emb_eval = FP2_ZERO
    for s_i in range(S):
        tok = int(seq_tokens[s_i])
        pt_emb = r_ed + _bool_pt(tok, v_bits)
        rv = w_comm.eval_slice("embed_q14", pt_emb)
        emb_row_evals.append(rv)
        _add_wgt("embed_q14", pt_emb, rv)
        emb_eval = fp2_add(emb_eval, fp2_mul((int(eq_es[s_i, 0]), int(eq_es[s_i, 1])), rv))
    _add_main("res_0", r_ed + r_es, emb_eval)
    tr.absorb_fp2(b"emb:rows", emb_row_evals)

    def _prove_aq_block(prefix, aq_dict, input_name, R_outer, R_inner, C):
        R_op, R_ip, C_p = _next_pow2(R_outer), _next_pow2(R_inner), _next_pow2(C)
        R_p = R_op * R_ip
        r_b, c_b = R_p.bit_length() - 1, C_p.bit_length() - 1
        tag = prefix.encode()

        r_aq = tr.squeeze_fp2_vec(tag + b":aq", c_b + r_b)
        r_row = r_aq[c_b:]
        v_xi = _eval_main(f"{prefix}:x_i8", r_aq)
        v_qr = _eval_main(f"{prefix}:qrem", r_aq)
        v_sgn = _eval_main(f"{prefix}:sgn", r_aq)
        v_abh = _eval_main(f"{prefix}:abs_h", r_aq)
        v_xo = _eval_u16(f"{prefix}:x_off", r_aq)
        v_sn = _eval_u16(f"{prefix}:s_neg", r_aq)
        v_qpl = _eval_u16(f"{prefix}:qrem_p_lo", r_aq)
        v_qph = _eval_u16(f"{prefix}:qrem_p_hi", r_aq)
        v_qml = _eval_u16(f"{prefix}:qrem_m_lo", r_aq)
        v_qmh = _eval_u16(f"{prefix}:qrem_m_hi", r_aq)
        v_pl = _eval_u16(f"{prefix}:ab_p_lo", r_aq)
        v_ph = _eval_u16(f"{prefix}:ab_p_hi", r_aq)
        v_ml = _eval_u16(f"{prefix}:ab_m_lo", r_aq)
        v_mh = _eval_u16(f"{prefix}:ab_m_hi", r_aq)
        v_st = _eval_main(f"{prefix}:step", r_row)
        v_stm1l = _eval_u16(f"{prefix}:step_m1_lo", r_row)
        v_stm1h = _eval_u16(f"{prefix}:step_m1_hi", r_row)
        _add_main(f"{prefix}:x_i8", r_aq, v_xi)
        _add_main(f"{prefix}:qrem", r_aq, v_qr)
        _add_main(f"{prefix}:sgn", r_aq, v_sgn)
        _add_main(f"{prefix}:abs_h", r_aq, v_abh)
        for nm, v in (
            ("x_off", v_xo), ("s_neg", v_sn),
            ("qrem_p_lo", v_qpl), ("qrem_p_hi", v_qph),
            ("qrem_m_lo", v_qml), ("qrem_m_hi", v_qmh),
            ("ab_p_lo", v_pl), ("ab_p_hi", v_ph),
            ("ab_m_lo", v_ml), ("ab_m_hi", v_mh),
        ):
            _add_u16(f"{prefix}:{nm}", r_aq, v)
        _add_main(f"{prefix}:step", r_row, v_st)
        _add_u16(f"{prefix}:step_m1_lo", r_row, v_stm1l)
        _add_u16(f"{prefix}:step_m1_hi", r_row, v_stm1h)
        aq_vals = (
            v_xi, v_qr, v_sgn, v_abh, v_xo, v_sn,
            v_qpl, v_qph, v_qml, v_qmh,
            v_pl, v_ph, v_ml, v_mh,
            v_st, v_stm1l, v_stm1h,
        )
        tr.absorb_fp2(tag + b":aq_v", aq_vals)

        st_1d = main_arrays[f"{prefix}:step"][:, 0].astype(np.int64)
        aq_zc, r_aqz, fins_aq = _bilin_fn(
            main_arrays[f"{prefix}:x_i8"], fp2_arr_from_i64(np.repeat(st_1d, C_p)),
            main_arrays[f"{prefix}:qrem"], main_arrays[input_name],
            scale_c=P - 1, const_bias=0, tr=tr, tag=tag + b":aqzc"
        )
        _add_main(f"{prefix}:x_i8", r_aqz, fins_aq[1])
        _add_main(f"{prefix}:step", r_aqz[c_b:], fins_aq[2])
        _add_main(f"{prefix}:qrem", r_aqz, fins_aq[3])
        _add_main(input_name, r_aqz, fins_aq[4])

        sgn_zc, r_sgz, fins_sg = _bilin_fn(
            main_arrays[f"{prefix}:sgn"], main_arrays[input_name],
            main_arrays[f"{prefix}:abs_h"], main_arrays[f"{prefix}:abs_h"],
            scale_c=0, const_bias=0, tr=tr, tag=tag + b":sgnzc"
        )
        _add_main(f"{prefix}:sgn", r_sgz, fins_sg[1])
        _add_main(input_name, r_sgz, fins_sg[2])
        _add_main(f"{prefix}:abs_h", r_sgz, fins_sg[3])
        _add_main(f"{prefix}:abs_h", r_sgz, fins_sg[4])

        R = R_outer * R_inner
        imax_l = [int(x) for x in aq_dict["imax"][:R]]
        hmax_l = [int(x) for x in aq_dict["h_max"][:R]]
        step_l = [int(x) for x in aq_dict["step_x"][:R]]
        for ro in range(R_outer):
            for ri in range(R_inner):
                flat_i = ro * R_inner + ri
                r_idx = ro * R_ip + ri
                _add_main(input_name, _bool_pt(imax_l[flat_i], c_b) + _bool_pt(r_idx, r_b), fp2_from_i64(hmax_l[flat_i]))
                _add_main(f"{prefix}:step", _bool_pt(r_idx, r_b), fp2_from_i64(step_l[flat_i]))
        tr.absorb_i32(tag + b":imax", imax_l)
        tr.absorb_i32(tag + b":hmax", hmax_l)
        tr.absorb_i32(tag + b":step", step_l)
        return {"aq_vals": aq_vals, "aq_zc": aq_zc, "sgn_zc": sgn_zc, "imax": imax_l, "hmax": hmax_l, "step": step_l}

    def _prove_lin_block(prefix, lin, W_i8, mw, bias, N, K, input_name, share_input_from=None):
        N_p, K_p = _next_pow2(N), _next_pow2(K)
        n_b = N_p.bit_length() - 1
        in_pfx = share_input_from or prefix
        tag = prefix.encode()

        mm_p, y_cl, x_cl, (r_col, r_k, v_w) = _mm_fn(lin["x_i8"], W_i8, lin["y_i32"], tr, tag + b":mm")
        _add_main(f"{prefix}:y_i32", y_cl[0], y_cl[1])
        _add_main(f"{in_pfx}:x_i8", x_cl[0], x_cl[1])
        _add_wgt(f"{prefix}:w", r_k + r_col, v_w)

        rh = _pad_mat_to_pow2(lin["r_hi"], pad_val=32)
        rl = _pad_mat_to_pow2(lin["r_lo"], pad_val=0)
        st = np.ones(S_p, dtype=np.int64); st[:S] = lin["step_x"].astype(np.int64)
        mw_p = _pad_vec_to_pow2(mw)
        b_p = _pad_vec_to_pow2(bias) if bias is not None else np.zeros(N_p, dtype=np.int64)
        sb_p, r_pt, r_s, r_n, fins = _sb_fn(
            _pad_mat_to_pow2(lin["y_i32"]), _pad_mat_to_pow2(lin["y_q14"]),
            rh, rl, st, mw_p, b_p, S, S_p, N_p, tr, tag + b":sb"
        )
        _add_main(f"{prefix}:y_q14", r_pt, fins[1])
        _add_main(f"{prefix}:y_i32", r_pt, fins[2])
        _add_u16(f"{prefix}:r_hi", r_pt, fins[3])
        _add_u16(f"{prefix}:r_lo", r_pt, fins[4])
        _add_main(f"{in_pfx}:step", r_s, fins[5])
        _add_wgt(f"{prefix}:mw", r_n, fins[6])
        if bias is not None:
            sum_s = _eval_lt_const(r_s, S)
            v_b = fp2_mul(fins[7], fp2_inv(sum_s))
            _add_wgt(f"{prefix}:b", r_n, v_b)

        r_rc = tr.squeeze_fp2_vec(tag + b":rc", n_b + s_bits)
        rc_vals = (
            _eval_main(f"{prefix}:y_q14", r_rc),
            _eval_u16(f"{prefix}:y_hi", r_rc),
            _eval_u16(f"{prefix}:y_lo", r_rc),
        )
        _add_main(f"{prefix}:y_q14", r_rc, rc_vals[0])
        _add_u16(f"{prefix}:y_hi", r_rc, rc_vals[1])
        _add_u16(f"{prefix}:y_lo", r_rc, rc_vals[2])
        tr.absorb_fp2(tag + b":rc_v", rc_vals)

        aq_blk = _prove_aq_block(prefix, lin, input_name, S, 1, K) if share_input_from is None else None
        return {"mm": mm_p, "sb": sb_p, "rc_vals": rc_vals, "aq": aq_blk}

    def _prove_rmsnorm_block(prefix, rm, res_name, gamma_q14, gamma_wgt_name):
        tag = prefix.encode()
        r_sh = tr.squeeze_fp2_vec(tag + b":sh", d_bits + s_bits)
        sh_vals = (
            _eval_main(res_name, r_sh), _eval_main(f"{prefix}:h_q12", r_sh),
            _eval_u16(f"{prefix}:r_q12", r_sh),
            _eval_u16(f"{prefix}:h_q12_lo", r_sh), _eval_u16(f"{prefix}:h_q12_hi", r_sh),
        )
        _add_main(res_name, r_sh, sh_vals[0])
        _add_main(f"{prefix}:h_q12", r_sh, sh_vals[1])
        for nm, v in zip(("r_q12", "h_q12_lo", "h_q12_hi"), sh_vals[2:]):
            _add_u16(f"{prefix}:{nm}", r_sh, v)
        tr.absorb_fp2(tag + b":sh_v", sh_vals)

        r_ss = tr.squeeze_fp2_vec(tag + b":ss", s_bits)
        eq_ss = fp2_eq_table(r_ss)
        eq_2d = np.repeat(eq_ss, D_p, axis=0)
        sq_sum, sq_polys, r_sqpt, sq_fins = prove_general_sumcheck(
            [eq_2d, main_arrays[f"{prefix}:h_q12"]],
            lambda xs: fp2_arr_mul(xs[0], fp2_arr_mul(xs[1], xs[1])),
            degree=3, tr=tr, tag=tag + b":sq"
        )
        _add_main(f"{prefix}:sum_sq", r_ss, sq_sum)
        _add_main(f"{prefix}:h_q12", r_sqpt, sq_fins[1])

        sum_sq_l = [int(x) for x in rm["sum_sq"][:S]]
        inv_rms_l = [int(x) for x in rm["inv_rms"][:S]]
        for s_i in range(S):
            _add_main(f"{prefix}:sum_sq", _bool_pt(s_i, s_bits), fp2_from_i64(sum_sq_l[s_i]))
            _add_main(f"{prefix}:inv_rms", _bool_pt(s_i, s_bits), fp2_from_i64(inv_rms_l[s_i]))
        tr.absorb_u64(tag + b":ssq_i", [x % P for x in sum_sq_l])
        tr.absorb_u64(tag + b":inv_i", [x % P for x in inv_rms_l])

        inv_2d = fp2_arr_from_i64(np.repeat(main_arrays[f"{prefix}:inv_rms"][:, 0].astype(np.int64), D_p))
        zc1, r1, f1 = _bilin_fn(
            main_arrays[res_name], inv_2d, main_arrays[f"{prefix}:normed"], u16_arrays[f"{prefix}:rem_n"],
            scale_c=16384, const_bias=8192, tr=tr, tag=tag + b":rn"
        )
        _add_main(res_name, r1, f1[1])
        _add_main(f"{prefix}:inv_rms", r1[d_bits:], f1[2])
        _add_main(f"{prefix}:normed", r1, f1[3])
        _add_u16(f"{prefix}:rem_n", r1, f1[4])

        gam_2d = fp2_arr_from_i64(np.tile(_pad_vec_to_pow2(gamma_q14), S_p))
        zc2, r2, f2 = _bilin_fn(
            main_arrays[f"{prefix}:normed"], gam_2d, main_arrays[f"{prefix}:out_q14"], u16_arrays[f"{prefix}:rem_g"],
            scale_c=16384, const_bias=8192, tr=tr, tag=tag + b":rg"
        )
        _add_main(f"{prefix}:normed", r2, f2[1])
        _add_wgt(gamma_wgt_name, r2[:d_bits], f2[2])
        _add_main(f"{prefix}:out_q14", r2, f2[3])
        _add_u16(f"{prefix}:rem_g", r2, f2[4])

        r_c = tr.squeeze_fp2_vec(tag + b":rc", d_bits + s_bits)
        rc_vals = (
            _eval_main(f"{prefix}:normed", r_c),
            _eval_u16(f"{prefix}:n_lo", r_c),
            _eval_u16(f"{prefix}:n_hi", r_c),
        )
        _add_main(f"{prefix}:normed", r_c, rc_vals[0])
        _add_u16(f"{prefix}:n_lo", r_c, rc_vals[1])
        _add_u16(f"{prefix}:n_hi", r_c, rc_vals[2])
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

        # Populate all S_p rows so cos_q14/sin_q14 open cleanly for arbitrary non-pow2 S!
        cos_3d = np.zeros((S_p, nh_p, hd_p), dtype=np.int64)
        sin_3d = np.zeros((S_p, nh_p, hd_p), dtype=np.int64)
        cos_3d[:S_p, :n_heads, : model.hd] = model.cos_q14[:S_p][:, None, :]
        sin_3d[:S_p, :n_heads, : model.hd] = model.sin_q14[:S_p][:, None, :]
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

        r_d, r_s = r_pt[:hd_bits], r_pt[hd_bits + nh_b :]
        pt_cs = r_d + r_s + [FP2_ZERO] * (rmp_bits - s_bits)
        cos_eval = w_comm.eval_slice("cos_q14", pt_cs)
        sin_eval = w_comm.eval_slice("sin_q14", pt_cs)
        _add_wgt("cos_q14", pt_cs, cos_eval)
        _add_wgt("sin_q14", pt_cs, sin_eval)
        tr.absorb_fp2(tag + b":cs_v", (cos_eval, sin_eval))

        return {
            "swp_v": (v_swp, v_s0, v_s1),
            "zc_polys": z_p, "zc_fins": z_f,
            "cos_eval": cos_eval, "sin_eval": sin_eval,
        }

    def _prove_attn_block(l_idx, at):
        ltag = f"L{l_idx}:attn".encode()
        qaq_p = _prove_aq_block(f"L{l_idx}:qaq", at["qaq"], f"L{l_idx}:q_rope:rot", S, model.H, model.hd)
        kaq_p = _prove_aq_block(f"L{l_idx}:kaq", at["kaq"], f"L{l_idx}:k_rope:rot", S, model.H_kv, model.hd)

        # General GQA QK dot product (works for ANY gqa = 1, 2, 3, 6, 7, ...; degree-2 Sumcheck!)
        r_sk = tr.squeeze_fp2_vec(ltag + b":qk:sk", s_bits)
        r_sq = tr.squeeze_fp2_vec(ltag + b":qk:sq", s_bits)
        r_h = tr.squeeze_fp2_vec(ltag + b":qk:h", h_bits)
        q_i8_3 = main_arrays[f"L{l_idx}:qaq:x_i8"].reshape(S_p, H_p, hd_p, 2)
        k_i8_3 = main_arrays[f"L{l_idx}:kaq:x_i8"].reshape(S_p, Hkv_p, hd_p, 2)
        eq_sq_p = fp2_eq_table(r_sq)
        eq_sk_p = fp2_eq_table(r_sk)
        eq_h_p = fp2_eq_table(r_h)

        q_fold = np.zeros((H_p, hd_p, 2), dtype=np.uint64)
        for sq_i in range(S_p):
            q_fold = fp2_arr_add(q_fold, fp2_arr_mul(q_i8_3[sq_i], eq_sq_p[sq_i][None, None, :]))
        k_fold_kv = np.zeros((Hkv_p, hd_p, 2), dtype=np.uint64)
        for sk_i in range(S_p):
            k_fold_kv = fp2_arr_add(k_fold_kv, fp2_arr_mul(k_i8_3[sk_i], eq_sk_p[sk_i][None, None, :]))

        # Group-fold Q into [Hkv_p, hd_p, 2]: Q_grp[kvh, d] = sum_{g=0}^{gqa-1} eq(r_h, kvh*gqa + g) * q_fold[kvh*gqa + g, d]
        q_grp = np.zeros((Hkv_p, hd_p, 2), dtype=np.uint64)
        for hh in range(model.H):
            kvh = hh // model.gqa
            q_grp[kvh] = fp2_arr_add(q_grp[kvh], fp2_arr_mul(q_fold[hh], eq_h_p[hh][None, :]))

        qk_sum, qk_polys, r_qkd, qk_fins = prove_general_sumcheck(
            [q_grp.reshape(-1, 2), k_fold_kv.reshape(-1, 2)],
            lambda xs: fp2_arr_mul(xs[0], xs[1]),
            degree=2, tr=tr, tag=ltag + b":qk"
        )
        r_d_qk, r_kvh_qk = r_qkd[:hd_bits], r_qkd[hd_bits:]
        _add_main(f"L{l_idx}:qk_i32", r_sk + r_sq + r_h, qk_sum)
        _add_main(f"L{l_idx}:kaq:x_i8", r_d_qk + r_kvh_qk + r_sk, qk_fins[1])

        # Open Q at boolean heads h = 0..H-1 to bind qk_fins[0] == Q_grp(r_d_qk, r_kvh_qk)
        qk_q_heads = []
        for hh in range(model.H):
            pt_qh = r_d_qk + _bool_pt(hh, h_bits) + r_sq
            vh = _eval_main(f"L{l_idx}:qaq:x_i8", pt_qh)
            qk_q_heads.append(vh)
            _add_main(f"L{l_idx}:qaq:x_i8", pt_qh, vh)
        tr.absorb_fp2(ltag + b":qk:qh", qk_q_heads)

        # sc1 zerocheck with general GQA k_step expansion!
        tot_hss = h_bits + 2 * s_bits
        rz_s1 = tr.squeeze_fp2_vec(ltag + b":sc1:rz", tot_hss)
        eq_s1 = fp2_eq_table(rz_s1)
        qst_2 = main_arrays[f"L{l_idx}:qaq:step"].reshape(S_p, H_p, 2).transpose(1, 0, 2)
        kst_2 = main_arrays[f"L{l_idx}:kaq:step"].reshape(S_p, Hkv_p, 2).transpose(1, 0, 2)
        kst_h = np.zeros((H_p, S_p, 2), dtype=np.uint64)
        for hh in range(model.H):
            kst_h[hh] = kst_2[hh // model.gqa]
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
        assert z_s1 == FP2_ZERO
        r_s1_sk, r_s1_sq, r_s1_h = r_s1[:s_bits], r_s1[s_bits : 2 * s_bits], r_s1[2 * s_bits :]
        _add_main(f"L{l_idx}:t1", r_s1, f_s1[1])
        _add_u16(f"L{l_idx}:rem_t1", r_s1, f_s1[2])
        _add_main(f"L{l_idx}:qk_i32", r_s1, f_s1[3])
        _add_main(f"L{l_idx}:qaq:step", r_s1_h + r_s1_sq, f_s1[4])

        # Open kaq:step at boolean kv_h = 0..H_kv-1 to bind f_s1[5] for arbitrary gqa!
        sc1_kst_kv = []
        for kvh in range(model.H_kv):
            pt_kvh = _bool_pt(kvh, hkv_bits) + r_s1_sk
            vk = _eval_main(f"L{l_idx}:kaq:step", pt_kvh)
            sc1_kst_kv.append(vk)
            _add_main(f"L{l_idx}:kaq:step", pt_kvh, vk)
        tr.absorb_fp2(ltag + b":sc1:kvh", sc1_kst_kv)

        r_sc2 = tr.squeeze_fp2_vec(ltag + b":sc2", tot_hss)
        sc2_v = (
            _eval_main(f"L{l_idx}:t1", r_sc2), _eval_main(f"L{l_idx}:score", r_sc2),
            _eval_u16(f"L{l_idx}:rem_sc", r_sc2),
            _eval_u16(f"L{l_idx}:t1_lo", r_sc2), _eval_u16(f"L{l_idx}:t1_hi", r_sc2),
            _eval_u16(f"L{l_idx}:sc_lo", r_sc2), _eval_u16(f"L{l_idx}:sc_hi", r_sc2),
        )
        _add_main(f"L{l_idx}:t1", r_sc2, sc2_v[0])
        _add_main(f"L{l_idx}:score", r_sc2, sc2_v[1])
        for nm, v in zip(("rem_sc", "t1_lo", "t1_hi", "sc_lo", "sc_hi"), sc2_v[2:]):
            _add_u16(f"L{l_idx}:{nm}", r_sc2, v)
        tr.absorb_fp2(ltag + b":sc2_v", sc2_v)

        # Causal softmax + exact exp_diff = min(mask*(max_s - score), 65535) clamping zerocheck!
        cm_mask = np.zeros((H_p, S_p, S_p), dtype=np.int64)
        for sq_i in range(S):
            cm_mask[: model.H, sq_i, : sq_i + 1] = 1
        cm_fp2 = fp2_arr_from_i64(cm_mask.reshape(-1))
        ms_3d = np.repeat(main_arrays[f"L{l_idx}:max_s"].reshape(H_p, S_p, 1, 2), S_p, axis=2).reshape(-1, 2)
        rz_cm = tr.squeeze_fp2_vec(ltag + b":cm:rz", tot_hss)
        eq_cm = fp2_eq_table(rz_cm)
        b1 = tr.squeeze_fp2(ltag + b":cm:beta")
        b2 = fp2_mul(b1, b1)
        b3 = fp2_mul(b2, b1)
        b1_a = np.array(b1, dtype=np.uint64)
        b2_a = np.array(b2, dtype=np.uint64)
        b3_a = np.array(b3, dtype=np.uint64)
        c65535 = np.array((65535, 0), dtype=np.uint64)
        c1 = np.array((1, 0), dtype=np.uint64)

        def cm_zc(xs):
            eq_a, m_a, ms_a, sc_a, ed_a, cl_a, ovl_a, ovh_a, ewr_a, ew_a = xs
            ov = fp2_arr_add(ovl_a, fp2_arr_mul(ovh_a, c65536))
            e1 = fp2_arr_sub(fp2_arr_mul(m_a, fp2_arr_sub(ms_a, sc_a)), fp2_arr_add(ed_a, ov))
            e2 = fp2_arr_sub(fp2_arr_mul(m_a, ewr_a), ew_a)
            e3 = fp2_arr_mul(cl_a, fp2_arr_sub(c65535[None, :], ed_a))
            e4 = fp2_arr_mul(fp2_arr_sub(c1[None, :], cl_a), ov)
            comb = fp2_arr_add(
                fp2_arr_add(e1, fp2_arr_mul(b1_a, e2)),
                fp2_arr_add(fp2_arr_mul(b2_a, e3), fp2_arr_mul(b3_a, e4)),
            )
            return fp2_arr_mul(eq_a, comb)

        z_cm, p_cm, r_cm, f_cm = prove_general_sumcheck(
            [
                eq_cm, cm_fp2, ms_3d, main_arrays[f"L{l_idx}:score"],
                u16_arrays[f"L{l_idx}:exp_diff"], u16_arrays[f"L{l_idx}:ed_clamped"],
                u16_arrays[f"L{l_idx}:ed_ov_lo"], u16_arrays[f"L{l_idx}:ed_ov_hi"],
                main_arrays[f"L{l_idx}:exp_w_raw"], main_arrays[f"L{l_idx}:exp_w"],
            ],
            cm_zc, degree=3, tr=tr, tag=ltag + b":cm"
        )
        assert z_cm == FP2_ZERO, f"L{l_idx}: causal softmax clamp zerocheck nonzero"
        _add_main(f"L{l_idx}:max_s", r_cm[s_bits:], f_cm[2])
        _add_main(f"L{l_idx}:score", r_cm, f_cm[3])
        _add_u16(f"L{l_idx}:exp_diff", r_cm, f_cm[4])
        _add_u16(f"L{l_idx}:ed_clamped", r_cm, f_cm[5])
        _add_u16(f"L{l_idx}:ed_ov_lo", r_cm, f_cm[6])
        _add_u16(f"L{l_idx}:ed_ov_hi", r_cm, f_cm[7])
        _add_main(f"L{l_idx}:exp_w_raw", r_cm, f_cm[8])
        _add_main(f"L{l_idx}:exp_w", r_cm, f_cm[9])

        k_am_list, ms_list = [], []
        for h_i in range(model.H):
            for sq_i in range(S):
                k_star = int(at["k_argmax"][h_i, sq_i])
                ms_v = int(at["max_s"][h_i, sq_i])
                k_am_list.append(k_star)
                ms_list.append(ms_v)
                _add_main(f"L{l_idx}:score", _bool_pt(k_star, s_bits) + _bool_pt(sq_i, s_bits) + _bool_pt(h_i, h_bits), fp2_from_i64(ms_v))
                _add_main(f"L{l_idx}:max_s", _bool_pt(sq_i, s_bits) + _bool_pt(h_i, h_bits), fp2_from_i64(ms_v))
        tr.absorb_i32(ltag + b":k_am", k_am_list)
        tr.absorb_i32(ltag + b":ms_l", ms_list)

        r_dsq = tr.squeeze_fp2_vec(ltag + b":den:sq", s_bits)
        r_dh = tr.squeeze_fp2_vec(ltag + b":den:h", h_bits)
        eq_dsq = fp2_eq_table(r_dsq, length=S)
        eq_dh = fp2_eq_table(r_dh, length=model.H)
        ew_3d = main_arrays[f"L{l_idx}:exp_w"].reshape(H_p, S_p, S_p, 2)
        ew_fold_sk = np.zeros((S_p, 2), dtype=np.uint64)
        for h_i in range(model.H):
            for sq_i in range(S):
                w_hs = fp2_mul((int(eq_dh[h_i, 0]), int(eq_dh[h_i, 1])), (int(eq_dsq[sq_i, 0]), int(eq_dsq[sq_i, 1])))
                ew_fold_sk = fp2_arr_add(ew_fold_sk, fp2_arr_mul(ew_3d[h_i, sq_i], np.array(w_hs, dtype=np.uint64)))
        # Wait: denom[h, sq] has pad_val=1 for h>=H or sq>=S! Keep denom check on real S/H or pad exp_w[h>=H or sq>=S, sk=0]=1?
        # Even cleaner: set denom pad_val=0 on h>=H or sq>=S when packing (and keep den_3d>=1 for r_attn only where active? No: if denom[pad]=1, then denom(r_dsq, r_dh) = sum_{sk} exp_w + pad_1!)
        # Actually let's compute pad_1 directly in verifier using eval_lt_const! Wait:
        # denom[h, sq] = sum_{sk} exp_w[h, sq, sk]  on (h < H, sq < S), and = 1 on pad!
        # Let's include exact full-grid sum so padded denom=1 matches if we instead use:
        # For padded (h >= H or sq >= S): denom = 1, acc_v = 0, attn_out = 0, r_attn = 0.
        # In denom check: denom(r_dsq, r_dh) = sum_{h < H, sq < S} eq(r_dh, h)*eq(r_dsq, sq)*sum_{sk} exp_w[h, sq, sk] + (1 - lt(r_dh, H)*lt(r_dsq, S))!
        # Check that! For S=pow2 & H=pow2, lt(r_dh, H)=1 and lt(r_dsq, S)=1 so pad_term = 0!
        # For non-pow2 H=9 or non-pow2 S=5, pad_term = 1 - lt(r_dh, H)*lt(r_dsq, S) is exact!
        den_sum, den_polys, r_dsk, (v_ew_den,) = prove_general_sumcheck(
            [ew_fold_sk], lambda xs: xs[0], degree=1, tr=tr, tag=ltag + b":den"
        )
        # Note: sum_{h<H, sq<S} eq(r_dh, h)*eq(r_dsq, sq)*exp_w[h, sq, r_dsk] == exp_w(r_dsk, r_dsq, r_dh)
        # because exp_w is 0 whenever h >= H or sq >= S!
        # And denom(r_dsq, r_dh) = den_sum + (1 - sum_h_lt * sum_sq_lt) since denom pad_val = 1!
        sum_dh = (int(np.sum(eq_dh[:, 0], dtype=object) % P), int(np.sum(eq_dh[:, 1], dtype=object) % P))
        sum_dsq = (int(np.sum(eq_dsq[:, 0], dtype=object) % P), int(np.sum(eq_dsq[:, 1], dtype=object) % P))
        den_pad = fp2_sub(FP2_ONE, fp2_mul(sum_dh, sum_dsq))
        _add_main(f"L{l_idx}:denom", r_dsq + r_dh, fp2_add(den_sum, den_pad))
        _add_main(f"L{l_idx}:exp_w", r_dsk + r_dsq + r_dh, v_ew_den)

        # General GQA PV dot product (degree-2 Sumcheck over [Hkv_p, S_p]!)
        r_vd = tr.squeeze_fp2_vec(ltag + b":pv:d", hd_bits)
        r_vsq = tr.squeeze_fp2_vec(ltag + b":pv:sq", s_bits)
        r_vh = tr.squeeze_fp2_vec(ltag + b":pv:h", h_bits)
        eq_vd = fp2_eq_table(r_vd)
        eq_vsq = fp2_eq_table(r_vsq)
        eq_vh = fp2_eq_table(r_vh)
        p_fold = np.zeros((H_p, S_p, 2), dtype=np.uint64)
        for sq_i in range(S_p):
            p_fold = fp2_arr_add(p_fold, fp2_arr_mul(ew_3d[:, sq_i, :], eq_vsq[sq_i][None, None, :]))
        p_grp = np.zeros((Hkv_p, S_p, 2), dtype=np.uint64)
        for hh in range(model.H):
            kvh = hh // model.gqa
            p_grp[kvh] = fp2_arr_add(p_grp[kvh], fp2_arr_mul(p_fold[hh], eq_vh[hh][None, :]))

        v_3d = main_arrays[f"L{l_idx}:v_proj:y_q14"].reshape(S_p, Hkv_p, hd_p, 2)
        v_fold_kv = np.zeros((Hkv_p, S_p, 2), dtype=np.uint64)
        for d_i in range(hd_p):
            v_fold_kv = fp2_arr_add(v_fold_kv, fp2_arr_mul(v_3d[:, :, d_i].transpose(1, 0, 2), eq_vd[d_i][None, None, :]))

        pv_sum, pv_polys, r_pv, pv_fins = prove_general_sumcheck(
            [p_grp.reshape(-1, 2), v_fold_kv.reshape(-1, 2)],
            lambda xs: fp2_arr_mul(xs[0], xs[1]),
            degree=2, tr=tr, tag=ltag + b":pv"
        )
        r_pv_sk, r_pv_kvh = r_pv[:s_bits], r_pv[s_bits:]
        _add_main(f"L{l_idx}:acc_v", r_vd + r_vsq + r_vh, pv_sum)
        _add_main(f"L{l_idx}:v_proj:y_q14", r_vd + r_pv_kvh + r_pv_sk, pv_fins[1])

        pv_p_heads = []
        for hh in range(model.H):
            pt_ph = r_pv_sk + r_vsq + _bool_pt(hh, h_bits)
            vp = _eval_main(f"L{l_idx}:exp_w", pt_ph)
            pv_p_heads.append(vp)
            _add_main(f"L{l_idx}:exp_w", pt_ph, vp)
        tr.absorb_fp2(ltag + b":pv:ph", pv_p_heads)

        ao_hsd = main_arrays[f"L{l_idx}:attn_out"].reshape(S_p, H_p, hd_p, 2).transpose(1, 0, 2, 3).reshape(-1, 2)
        den_3d = np.repeat(main_arrays[f"L{l_idx}:denom"].reshape(H_p, S_p, 1, 2), hd_p, axis=2).reshape(-1, 2)
        div_zc, r_div, f_div = _bilin_fn(
            ao_hsd, den_3d, main_arrays[f"L{l_idx}:acc_v"],
            fp2_arr_sub(np.zeros_like(main_arrays[f"L{l_idx}:r_attn"]), main_arrays[f"L{l_idx}:r_attn"]),
            scale_c=1, const_bias=0, tr=tr, tag=ltag + b":div"
        )
        r_dv_d, r_dv_sq, r_dv_h = r_div[:hd_bits], r_div[hd_bits : hd_bits + s_bits], r_div[hd_bits + s_bits :]
        _add_main(f"L{l_idx}:attn_out", r_dv_d + r_dv_h + r_dv_sq, f_div[1])
        _add_main(f"L{l_idx}:denom", r_dv_sq + r_dv_h, f_div[2])
        _add_main(f"L{l_idx}:acc_v", r_div, f_div[3])
        _add_main(f"L{l_idx}:r_attn", r_div, fp2_neg(f_div[4]))

        sgn_a_zc, r_sga, f_sga = _bilin_fn(
            main_arrays[f"L{l_idx}:sgn_a"], main_arrays[f"L{l_idx}:acc_v"],
            main_arrays[f"L{l_idx}:abs_acc"], main_arrays[f"L{l_idx}:abs_acc"],
            scale_c=0, const_bias=0, tr=tr, tag=ltag + b":sgna"
        )
        _add_main(f"L{l_idx}:sgn_a", r_sga, f_sga[1])
        _add_main(f"L{l_idx}:acc_v", r_sga, f_sga[2])
        _add_main(f"L{l_idx}:abs_acc", r_sga, f_sga[3])
        _add_main(f"L{l_idx}:abs_acc", r_sga, f_sga[4])

        r_rb = tr.squeeze_fp2_vec(ltag + b":rb", hd_bits + s_bits + h_bits)
        rb_vals = (
            _eval_main(f"L{l_idx}:denom", r_rb[hd_bits:]),
            _eval_main(f"L{l_idx}:r_attn", r_rb),
            _eval_main(f"L{l_idx}:sgn_a", r_rb),
            _eval_main(f"L{l_idx}:abs_acc", r_rb),
            _eval_u16(f"L{l_idx}:s_neg_a", r_rb),
            _eval_u16(f"L{l_idx}:aa_lo", r_rb), _eval_u16(f"L{l_idx}:aa_mid", r_rb), _eval_u16(f"L{l_idx}:aa_hi", r_rb),
            _eval_u16(f"L{l_idx}:ra_p_hi", r_rb), _eval_u16(f"L{l_idx}:ra_p_lo", r_rb),
            _eval_u16(f"L{l_idx}:ra_m_hi", r_rb), _eval_u16(f"L{l_idx}:ra_m_lo", r_rb),
        )
        _add_main(f"L{l_idx}:denom", r_rb[hd_bits:], rb_vals[0])
        _add_main(f"L{l_idx}:r_attn", r_rb, rb_vals[1])
        _add_main(f"L{l_idx}:sgn_a", r_rb, rb_vals[2])
        _add_main(f"L{l_idx}:abs_acc", r_rb, rb_vals[3])
        for nm, v in zip(("s_neg_a", "aa_lo", "aa_mid", "aa_hi", "ra_p_hi", "ra_p_lo", "ra_m_hi", "ra_m_lo"), rb_vals[4:]):
            _add_u16(f"L{l_idx}:{nm}", r_rb, v)
        tr.absorb_fp2(ltag + b":rb_v", rb_vals)

        return {
            "qaq": qaq_p, "kaq": kaq_p,
            "qk_sum": qk_sum, "qk_polys": qk_polys, "qk_fins": qk_fins, "qk_q_heads": qk_q_heads,
            "sc1_polys": p_s1, "sc1_fins": f_s1, "sc1_kst_kv": sc1_kst_kv, "sc2_v": sc2_v,
            "cm_polys": p_cm, "cm_fins": f_cm, "k_am": k_am_list, "ms_l": ms_list,
            "den_sum": den_sum, "den_polys": den_polys, "v_ew_den": v_ew_den,
            "pv_sum": pv_sum, "pv_polys": pv_polys, "pv_fins": pv_fins, "pv_p_heads": pv_p_heads,
            "div_zc": div_zc, "sgn_a_zc": sgn_a_zc, "rb_vals": rb_vals,
        }

    # 2. Prove all L layers
    layer_proofs = []
    for l in range(model.n_layers):
        ld, lw = model.layers[l], wit["layers"][l]
        ltag = f"L{l}".encode()

        in_norm_p = _prove_rmsnorm_block(f"L{l}:in_norm", lw["in_norm"], f"res_{l}", ld["in_ln_gamma"], f"L{l}:in_ln_gamma")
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

        post_norm_p = _prove_rmsnorm_block(f"L{l}:post_norm", lw["post_norm"], f"L{l}:res_mid", ld["post_ln_gamma"], f"L{l}:post_ln_gamma")
        gate_p = _prove_lin_block(f"L{l}:gate_proj", lw["gate_proj"], ld["gate_proj_w"], ld["gate_proj_mw"], ld["gate_proj_b"], model.D_ffn, model.D, f"L{l}:post_norm:out_q14")
        up_p = _prove_lin_block(f"L{l}:up_proj", lw["up_proj"], ld["up_proj_w"], ld["up_proj_mw"], ld["up_proj_b"], model.D_ffn, model.D, f"L{l}:post_norm:out_q14", share_input_from=f"L{l}:gate_proj")

        r_gl = tr.squeeze_fp2_vec(ltag + b":glink", dffn_bits + s_bits)
        gl_vals = (
            _eval_main(f"L{l}:gate_proj:y_q14", r_gl),
            _eval_u16(f"L{l}:silu_idx", r_gl),
            _eval_u16(f"L{l}:r_g", r_gl),
        )
        _add_main(f"L{l}:gate_proj:y_q14", r_gl, gl_vals[0])
        _add_u16(f"L{l}:silu_idx", r_gl, gl_vals[1])
        _add_u16(f"L{l}:r_g", r_gl, gl_vals[2])
        tr.absorb_fp2(ltag + b":glink_v", gl_vals)

        sw_zc, r_sw, f_sw = _bilin_fn(
            main_arrays[f"L{l}:silu_val"], main_arrays[f"L{l}:up_proj:y_q14"],
            main_arrays[f"L{l}:swiglu_q14"], u16_arrays[f"L{l}:rem_sw"],
            scale_c=512, const_bias=256, tr=tr, tag=ltag + b":swiglu"
        )
        _add_main(f"L{l}:silu_val", r_sw, f_sw[1])
        _add_main(f"L{l}:up_proj:y_q14", r_sw, f_sw[2])
        _add_main(f"L{l}:swiglu_q14", r_sw, f_sw[3])
        _add_u16(f"L{l}:rem_sw", r_sw, f_sw[4])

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
            "swiglu_zc": sw_zc, "down_proj": down_p, "res2_vals": res2_vals,
        })

    # 3. Final RMSNorm + lm_head + Argmax
    fin_norm_p = _prove_rmsnorm_block("final_norm", wit["final_norm"], f"res_{model.n_layers}", model.final_ln_gamma, "final_ln_gamma")
    lm_p = _prove_lin_block("lm_head", wit["lm_head"], model.lm_head_w, model.lm_head_mw, None, model.vocab_size, model.D, "final_norm:out_q14")

    for i in range(Sg):
        _add_main("lm_head:y_q14", _bool_pt(int(gen_tokens[i]), v_bits) + _bool_pt(g0 + i, s_bits), fp2_from_i64(claimed_max[i]))

    r_am_v = tr.squeeze_fp2_vec(b"am:v", v_bits)
    r_am_g = tr.squeeze_fp2_vec(b"am:g", sg_bits)
    v_am_hi, v_am_lo = _eval_u16("am_hi", r_am_v + r_am_g), _eval_u16("am_lo", r_am_v + r_am_g)
    _add_u16("am_hi", r_am_v + r_am_g, v_am_hi)
    _add_u16("am_lo", r_am_v + r_am_g, v_am_lo)
    am_logit_rows = []
    for i in range(Sg):
        pt_row = r_am_v + _bool_pt(g0 + i, s_bits)
        vr = _eval_main("lm_head:y_q14", pt_row)
        _add_main("lm_head:y_q14", pt_row, vr)
        am_logit_rows.append(vr)
    tr.absorb_fp2(b"am:vals", [v_am_hi, v_am_lo] + am_logit_rows)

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

    # 5. Four GKR-LogUp Rational Sum Proofs (u16, virtual u16_c, silu, exp — ZERO W_inv!)
    t_sc_end = time.perf_counter()
    if verbose:
        print(f"  [TS03] transformer_sumchecks={t_sc_end - t_comm:.2f}s", flush=True)
    if use_cuda:
        def _to_m61_u64(arr_i64):
            a = np.asarray(arr_i64, dtype=np.int64)
            return np.where(a < 0, a + P, a).astype(np.uint64)

        id_u64 = id_u16_tbl.astype(np.uint64)
        lu_u16_p, mc1 = cuda_prove_gkr_logup(
            u16_buf[:, 0], None, id_u64, None, main_arrays["m_u16"][:, 0], alpha_u16, beta_u16, tr, b"gkr:u16"
        )
        for nm, pt, v in mc1:
            _add_main("U16_POOL" if nm == "qk" else "m_u16", pt, v)

        lu_u16c_p, mc1c = cuda_prove_gkr_logup(
            _to_m61_u64(u16_comp_ints), None, id_u64, None, main_arrays["m_u16_c"][:, 0], alpha_u16c, beta_u16c, tr, b"gkr:u16c"
        )
        for nm, pt, v in mc1c:
            if nm == "qk":
                b_eval = eval_u16_bounds_mle(u16_inner, u16_bounds, pt)
                _add_main("U16_POOL", pt, fp2_sub(b_eval, v))
            else:
                _add_main("m_u16_c", pt, v)

        lu_silu_p, mc2 = cuda_prove_gkr_logup(
            _to_m61_u64(silu_qi_p), _to_m61_u64(silu_qv_p), id_u64, _to_m61_u64(model.luts["silu_q9"]),
            main_arrays["m_silu"][:, 0], alpha_silu, beta_silu, tr, b"gkr:silu"
        )
        for nm, pt, v in mc2:
            _add_main({"qk": "silu_q_idx", "qv": "silu_q_val", "m": "m_silu"}[nm], pt, v)

        lu_exp_p, mc3 = cuda_prove_gkr_logup(
            _to_m61_u64(exp_qi_p), _to_m61_u64(exp_qv_p), id_u64, _to_m61_u64(model.luts["exp_q14"]),
            main_arrays["m_exp"][:, 0], alpha_exp, beta_exp, tr, b"gkr:exp"
        )
        for nm, pt, v in mc3:
            _add_main({"qk": "exp_q_idx", "qv": "exp_q_val", "m": "m_exp"}[nm], pt, v)

        t_gkr_end = time.perf_counter()
        if verbose:
            print(f"  [TS03] 4x_gkr_logup_gpu={t_gkr_end - t_sc_end:.2f}s", flush=True)

        from tokenscope.ts03_receipt import derive_receipt_fp_point, compute_logits_eval_fp
        r_fp_v, r_fp_s, r_fp = derive_receipt_fp_point(
            w_comm.model_weight_digest, list(prompt_tokens), list(gen_tokens), model.vocab_size
        )
        eval_fp = compute_logits_eval_fp(wit["logits_q14"], r_fp_v, r_fp_s, expected_shape=(S, model.vocab_size))
        tr.absorb_fp2(b"receipt:eval_fp", eval_fp)
        _add_main("lm_head:y_q14", r_fp, eval_fp)

        op_main = cuda_basefold_batch_open(comm_main, main_claims, tr, b"bf:main", num_queries=num_queries)
        t_om = time.perf_counter()
        op_wgt = cuda_basefold_batch_open(w_comm.comm, weight_claims, tr, b"bf:wgt", num_queries=num_queries)
        t_ow = time.perf_counter()
        if verbose:
            print(f"  [TS03] open_main={t_om - t_gkr_end:.2f}s | open_wgt={t_ow - t_om:.2f}s | TOTAL={t_ow - t0:.2f}s", flush=True)
    else:
        id_fp2 = fp2_arr_from_i64(id_u16_tbl)
        lu_u16_p, mc1 = prove_gkr_logup(u16_buf, None, id_fp2, None, main_arrays["m_u16"], alpha_u16, beta_u16, tr, b"gkr:u16")
        for nm, pt, v in mc1:
            _add_main("U16_POOL" if nm == "qk" else "m_u16", pt, v)

        # Virtual complement GKR-LogUp: proves (B[i] - U16_POOL[i]) in [0..65535] -> emits claim on U16_POOL!
        lu_u16c_p, mc1c = prove_gkr_logup(
            fp2_arr_from_i64(u16_comp_ints), None, id_fp2, None, main_arrays["m_u16_c"], alpha_u16c, beta_u16c, tr, b"gkr:u16c"
        )
        for nm, pt, v in mc1c:
            if nm == "qk":
                b_eval = eval_u16_bounds_mle(u16_inner, u16_bounds, pt)
                _add_main("U16_POOL", pt, fp2_sub(b_eval, v))
            else:
                _add_main("m_u16_c", pt, v)

        lu_silu_p, mc2 = prove_gkr_logup(
            fp2_arr_from_i64(silu_qi_p), fp2_arr_from_i64(silu_qv_p), id_fp2, fp2_arr_from_i64(model.luts["silu_q9"].astype(np.int64)),
            main_arrays["m_silu"], alpha_silu, beta_silu, tr, b"gkr:silu"
        )
        for nm, pt, v in mc2:
            _add_main({"qk": "silu_q_idx", "qv": "silu_q_val", "m": "m_silu"}[nm], pt, v)

        lu_exp_p, mc3 = prove_gkr_logup(
            fp2_arr_from_i64(exp_qi_p), fp2_arr_from_i64(exp_qv_p), id_fp2, fp2_arr_from_i64(model.luts["exp_q14"].astype(np.int64)),
            main_arrays["m_exp"], alpha_exp, beta_exp, tr, b"gkr:exp"
        )
        for nm, pt, v in mc3:
            _add_main({"qk": "exp_q_idx", "qv": "exp_q_val", "m": "m_exp"}[nm], pt, v)

        from tokenscope.ts03_receipt import derive_receipt_fp_point, compute_logits_eval_fp
        r_fp_v, r_fp_s, r_fp = derive_receipt_fp_point(
            w_comm.model_weight_digest, list(prompt_tokens), list(gen_tokens), model.vocab_size
        )
        eval_fp = compute_logits_eval_fp(wit["logits_q14"], r_fp_v, r_fp_s, expected_shape=(S, model.vocab_size))
        tr.absorb_fp2(b"receipt:eval_fp", eval_fp)
        _add_main("lm_head:y_q14", r_fp, eval_fp)

        # 6. Final BaseFold PCS Openings (witness + pre-committed weights ONLY!)
        op_main = basefold_batch_open(comm_main, main_claims, tr, b"bf:main", num_queries=num_queries)
        op_wgt = basefold_batch_open(w_comm.comm, weight_claims, tr, b"bf:wgt", num_queries=num_queries)

    return {
        "spec_version": "TS03",
        "arch": arch,
        "weight_root": w_comm.weight_root.hex(),
        "model_weight_digest": w_comm.model_weight_digest,
        "prompt_len": len(prompt_tokens),
        "seq_tokens": seq_tokens,
        "gen_tokens": list(gen_tokens),
        "claimed_max": claimed_max,
        "root_main": comm_main.root.hex(),
        "emb_row_evals": emb_row_evals,
        "layers": layer_proofs,
        "final_norm": fin_norm_p,
        "lm_head": lm_p,
        "argmax": {"v_am_hi": v_am_hi, "v_am_lo": v_am_lo, "am_logit_rows": am_logit_rows},
        "silu_link_vals": silu_link_vals,
        "exp_link_vals": exp_link_vals,
        "lu_u16": lu_u16_p,
        "lu_u16_c": lu_u16c_p,
        "lu_silu": lu_silu_p,
        "lu_exp": lu_exp_p,
        "eval_fp": eval_fp,
        "op_main": op_main,
        "op_wgt": op_wgt,
        "stats": {
            "prove_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "main_claims_n": len(main_claims),
            "inv_claims_n": 0,
            "weight_claims_n": len(weight_claims),
            "w_main_elems": comm_main.total_len,
            "w_wgt_elems": w_comm.comm.total_len,
        },
    }


def verify_ts03_inference(
    proof: dict,
    expected_weight_digest: str = None,
    expected_prompt_tokens: list = None,
    expected_gen_tokens: list = None,
    num_queries: int = BASEFOLD_NUM_QUERIES,
    allow_unpinned: bool = False,
) -> dict:
    """Verify a TS03 proof with ZERO downloaded model weights."""
    t0 = time.perf_counter()
    if proof.get("spec_version") != "TS03":
        return {"accepted": False, "failed_check": "invalid_spec_version"}

    arch = proof["arch"]
    n_layers = int(arch["n_layers"])
    D = int(arch["D"])
    D_ffn = int(arch["D_ffn"])
    H = int(arch["H"])
    H_kv = int(arch["H_kv"])
    V = int(arch["vocab_size"])
    rmp = int(arch["rope_max_pos"])
    bias_mask = int(arch["bias_mask"])
    if n_layers < 1 or n_layers > 256 or D < 2 or D_ffn < 2 or H < 1 or H > 128 or H_kv < 1 or V < 2:
        return {"accepted": False, "failed_check": "invalid_arch"}
    if bias_mask < 0 or (bias_mask & ~0x7F) != 0:
        return {"accepted": False, "failed_check": "invalid_bias_mask"}
    if D % H != 0 or H % H_kv != 0 or rmp < 2 or (rmp & (rmp - 1)) != 0:
        return {"accepted": False, "failed_check": "invalid_arch_dims"}
    hd = D // H
    D_kv = H_kv * hd
    gqa = H // H_kv
    if hd < 2 or (hd & (hd - 1)) != 0:
        return {"accepted": False, "failed_check": "invalid_head_dim"}
    inv_sqrt_hd_q14 = int(round((1.0 / math.sqrt(hd)) * Q_SCALE))

    weight_root = bytes.fromhex(proof["weight_root"])
    if len(weight_root) != 32:
        return {"accepted": False, "failed_check": "invalid_weight_root_len"}
    computed_digest = compute_ts03_weight_digest(arch, weight_root)
    if proof.get("model_weight_digest") != computed_digest:
        return {"accepted": False, "failed_check": "weight_digest_self_mismatch"}
    if expected_weight_digest is None:
        if not allow_unpinned:
            return {"accepted": False, "failed_check": "expected_weight_digest_required"}
    elif computed_digest != expected_weight_digest:
        return {"accepted": False, "failed_check": "expected_weight_digest_mismatch"}

    try:
        seq_tokens = token_ids(proof["seq_tokens"], V)
        gen_tokens = token_ids(proof["gen_tokens"], V)
    except ValueError:
        return {"accepted": False, "failed_check": "invalid_token_ids"}
    claimed_max = [int(x) for x in proof["claimed_max"]]
    prompt_len = proof["prompt_len"]
    if type(prompt_len) is not int:
        return {"accepted": False, "failed_check": "invalid_prompt_len"}
    S, Sg, g0 = len(seq_tokens), len(gen_tokens), prompt_len - 1

    if len(claimed_max) != Sg or S < 2 or S > rmp or Sg == 0 or prompt_len <= 0 or S != prompt_len + Sg - 1:
        return {"accepted": False, "failed_check": "invalid_token_lengths"}
    if seq_tokens[prompt_len:] != gen_tokens[:-1]:
        return {"accepted": False, "failed_check": "autoregressive_seq_gen_mismatch"}
    try:
        if expected_prompt_tokens is not None and seq_tokens[:prompt_len] != token_ids(expected_prompt_tokens, V):
            return {"accepted": False, "failed_check": "prompt_or_seq_tokens_mismatch"}
        if expected_gen_tokens is not None and gen_tokens != token_ids(expected_gen_tokens, V):
            return {"accepted": False, "failed_check": "gen_tokens_mismatch"}
    except ValueError:
        return {"accepted": False, "failed_check": "invalid_expected_token_ids"}

    luts = build_canonical_luts_numpy()
    wgt_layout = build_ts03_weight_layout(arch)
    main_layout, u16_inner, u16_bounds = build_ts03_main_layout(arch, S, Sg)

    S_p, Sg_p = _next_pow2(S), _next_pow2(Sg)
    D_p, Dkv_p, Dffn_p, V_p = _next_pow2(D), _next_pow2(D_kv), _next_pow2(D_ffn), _next_pow2(V)
    H_p, Hkv_p, hd_p = _next_pow2(H), _next_pow2(H_kv), _next_pow2(hd)
    s_bits, sg_bits = S_p.bit_length() - 1, Sg_p.bit_length() - 1
    rmp_bits = rmp.bit_length() - 1
    d_bits, dffn_bits, v_bits = D_p.bit_length() - 1, Dffn_p.bit_length() - 1, V_p.bit_length() - 1
    h_bits, hkv_bits, hd_bits = H_p.bit_length() - 1, Hkv_p.bit_length() - 1, hd_p.bit_length() - 1

    silu_q_len = _next_pow2(n_layers * S_p * Dffn_p)
    exp_q_len = _next_pow2(n_layers * H_p * S_p * S_p)

    root_main = bytes.fromhex(proof["root_main"])
    if len(root_main) != 32:
        return {"accepted": False, "failed_check": "invalid_witness_root_len"}

    tr = TS02Transcript(TS03_DOMAIN_SEP)
    tr.absorb_bytes(b"weight_digest", bytes.fromhex(computed_digest))
    tr.absorb_bytes(b"weight_root", weight_root)
    tr.absorb_i32(b"arch", [
        n_layers, D, D_ffn, H, H_kv, V, rmp, bias_mask, S, Sg, prompt_len
    ])
    tr.absorb_i32(b"seq_tokens", seq_tokens)
    tr.absorb_i32(b"gen_tokens", gen_tokens)
    tr.absorb_i32(b"claimed_max", claimed_max)
    tr.absorb_bytes(b"root_main", root_main)

    alpha_u16, beta_u16 = tr.squeeze_fp2(b"lu:u16:a"), tr.squeeze_fp2(b"lu:u16:b")
    alpha_u16c, beta_u16c = tr.squeeze_fp2(b"lu:u16c:a"), tr.squeeze_fp2(b"lu:u16c:b")
    alpha_silu, beta_silu = tr.squeeze_fp2(b"lu:silu:a"), tr.squeeze_fp2(b"lu:silu:b")
    alpha_exp, beta_exp = tr.squeeze_fp2(b"lu:exp:a"), tr.squeeze_fp2(b"lu:exp:b")

    main_claims, weight_claims = [], []

    def _add_main(name, r_local, val):
        main_claims.append(main_layout.to_global_claim(name, r_local, val))

    def _add_u16(name, r_local, val):
        main_claims.append(_sub_claim_in_u16(main_layout, u16_inner, name, r_local, val))

    def _add_wgt(name, r_local, val):
        weight_claims.append(wgt_layout.to_global_claim(name, r_local, val))

    # 1. Pre-committed embedding check
    r_es = tr.squeeze_fp2_vec(b"emb:s", s_bits)
    r_ed = tr.squeeze_fp2_vec(b"emb:d", d_bits)
    emb_row_evals = [tuple(x) for x in proof["emb_row_evals"]]
    if len(emb_row_evals) != S:
        return {"accepted": False, "failed_check": "emb_row_evals_len_mismatch"}
    eq_es = fp2_eq_table(r_es, length=S)
    emb_eval = FP2_ZERO
    for s_i in range(S):
        rv = emb_row_evals[s_i]
        _add_wgt("embed_q14", r_ed + _bool_pt(int(seq_tokens[s_i]), v_bits), rv)
        emb_eval = fp2_add(emb_eval, fp2_mul((int(eq_es[s_i, 0]), int(eq_es[s_i, 1])), rv))
    _add_main("res_0", r_ed + r_es, emb_eval)
    tr.absorb_fp2(b"emb:rows", emb_row_evals)

    def _verify_aq_block(prefix, aq, input_name, R_outer, R_inner, C):
        R_op, R_ip, C_p = _next_pow2(R_outer), _next_pow2(R_inner), _next_pow2(C)
        R_p = R_op * R_ip
        r_b, c_b = R_p.bit_length() - 1, C_p.bit_length() - 1
        tag = prefix.encode()

        r_aq = tr.squeeze_fp2_vec(tag + b":aq", c_b + r_b)
        r_row = r_aq[c_b:]
        if len(aq["aq_vals"]) != 17:
            return False, f"{prefix}: aq_vals len != 17"
        (
            v_xi, v_qr, v_sgn, v_abh, v_xo, v_sn,
            v_qpl, v_qph, v_qml, v_qmh,
            v_pl, v_ph, v_ml, v_mh,
            v_st, v_stm1l, v_stm1h,
        ) = [tuple(x) for x in aq["aq_vals"]]
        if fp2_add(v_xi, (127, 0)) != v_xo:
            return False, f"{prefix}: x_i8 offset mismatch"
        if fp2_sub(v_st, FP2_ONE) != fp2_add(v_stm1l, fp2_mul(v_stm1h, (65536, 0))):
            return False, f"{prefix}: step limb mismatch"
        if fp2_add(v_sgn, fp2_add(v_sn, v_sn)) != FP2_ONE:
            return False, f"{prefix}: sgn link mismatch"
        if v_abh != fp2_add(v_pl, fp2_mul(v_ph, (65536, 0))):
            return False, f"{prefix}: abs_h limb mismatch"
        s127 = fp2_mul(v_st, (127, 0))
        if fp2_sub(s127, v_abh) != fp2_add(v_ml, fp2_mul(v_mh, (65536, 0))):
            return False, f"{prefix}: |H| <= 127*step mismatch"
        two_qr = fp2_add(v_qr, v_qr)
        if fp2_add(fp2_sub(v_st, v_sn), two_qr) != fp2_add(v_qpl, fp2_mul(v_qph, (65536, 0))):
            return False, f"{prefix}: unique tie-break qrem_p mismatch"
        if fp2_sub(fp2_add(fp2_sub(v_st, FP2_ONE), v_sn), two_qr) != fp2_add(v_qml, fp2_mul(v_qmh, (65536, 0))):
            return False, f"{prefix}: unique tie-break qrem_m mismatch"

        _add_main(f"{prefix}:x_i8", r_aq, v_xi)
        _add_main(f"{prefix}:qrem", r_aq, v_qr)
        _add_main(f"{prefix}:sgn", r_aq, v_sgn)
        _add_main(f"{prefix}:abs_h", r_aq, v_abh)
        for nm, v in (
            ("x_off", v_xo), ("s_neg", v_sn),
            ("qrem_p_lo", v_qpl), ("qrem_p_hi", v_qph),
            ("qrem_m_lo", v_qml), ("qrem_m_hi", v_qmh),
            ("ab_p_lo", v_pl), ("ab_p_hi", v_ph),
            ("ab_m_lo", v_ml), ("ab_m_hi", v_mh),
        ):
            _add_u16(f"{prefix}:{nm}", r_aq, v)
        _add_main(f"{prefix}:step", r_row, v_st)
        _add_u16(f"{prefix}:step_m1_lo", r_row, v_stm1l)
        _add_u16(f"{prefix}:step_m1_hi", r_row, v_stm1h)
        tr.absorb_fp2(tag + b":aq_v", (
            v_xi, v_qr, v_sgn, v_abh, v_xo, v_sn,
            v_qpl, v_qph, v_qml, v_qmh,
            v_pl, v_ph, v_ml, v_mh,
            v_st, v_stm1l, v_stm1h,
        ))

        ok, msg, r_aqz, fins_aq = _verify_deg3_bilin_zerocheck(aq["aq_zc"], c_b + r_b, P - 1, 0, tr, tag + b":aqzc")
        if not ok: return False, msg
        _add_main(f"{prefix}:x_i8", r_aqz, fins_aq[1])
        _add_main(f"{prefix}:step", r_aqz[c_b:], fins_aq[2])
        _add_main(f"{prefix}:qrem", r_aqz, fins_aq[3])
        _add_main(input_name, r_aqz, fins_aq[4])

        ok, msg, r_sgz, fins_sg = _verify_deg3_bilin_zerocheck(aq["sgn_zc"], c_b + r_b, 0, 0, tr, tag + b":sgnzc")
        if not ok: return False, msg
        _add_main(f"{prefix}:sgn", r_sgz, fins_sg[1])
        _add_main(input_name, r_sgz, fins_sg[2])
        _add_main(f"{prefix}:abs_h", r_sgz, fins_sg[3])
        _add_main(f"{prefix}:abs_h", r_sgz, fins_sg[4])

        R = R_outer * R_inner
        imax_l, hmax_l, step_l = aq["imax"], aq["hmax"], aq["step"]
        if len(imax_l) != R or len(hmax_l) != R or len(step_l) != R:
            return False, f"{prefix}: invalid minimal-step witness lengths"
        for ro in range(R_outer):
            for ri in range(R_inner):
                flat_i = ro * R_inner + ri
                r_idx = ro * R_ip + ri
                im, hm, stv = int(imax_l[flat_i]), int(hmax_l[flat_i]), int(step_l[flat_i])
                if not (0 <= im < C):
                    return False, f"{prefix}: imax out of bounds"
                exp_st = max(1, (abs(hm) + 126) // 127)
                if stv != exp_st:
                    return False, f"{prefix}: step minimality violated at row {flat_i}"
                _add_main(input_name, _bool_pt(im, c_b) + _bool_pt(r_idx, r_b), fp2_from_i64(hm))
                _add_main(f"{prefix}:step", _bool_pt(r_idx, r_b), fp2_from_i64(stv))
        tr.absorb_i32(tag + b":imax", imax_l)
        tr.absorb_i32(tag + b":hmax", hmax_l)
        tr.absorb_i32(tag + b":step", step_l)
        return True, "ok"

    def _verify_lin_block(prefix, blk, N, K, has_bias, input_name, share_input_from=None):
        N_p, K_p = _next_pow2(N), _next_pow2(K)
        n_b = N_p.bit_length() - 1
        in_pfx = share_input_from or prefix
        tag = prefix.encode()

        ok, msg, y_cl, x_cl, w_cl = _verify_matmul_no_weights(blk["mm"], S, N, K, tr, tag + b":mm")
        if not ok: return False, msg
        _add_main(f"{prefix}:y_i32", y_cl[0], y_cl[1])
        _add_main(f"{in_pfx}:x_i8", x_cl[0], x_cl[1])
        _add_wgt(f"{prefix}:w", w_cl[0], w_cl[1])

        ok, msg, r_pt, r_s, r_n, fins, v_b = _verify_scale_bind_no_weights(blk["sb"], S, S_p, N_p, has_bias, tr, tag + b":sb")
        if not ok: return False, msg
        _add_main(f"{prefix}:y_q14", r_pt, fins[1])
        _add_main(f"{prefix}:y_i32", r_pt, fins[2])
        _add_u16(f"{prefix}:r_hi", r_pt, fins[3])
        _add_u16(f"{prefix}:r_lo", r_pt, fins[4])
        _add_main(f"{in_pfx}:step", r_s, fins[5])
        _add_wgt(f"{prefix}:mw", r_n, fins[6])
        if has_bias:
            _add_wgt(f"{prefix}:b", r_n, v_b)

        r_rc = tr.squeeze_fp2_vec(tag + b":rc", n_b + s_bits)
        if len(blk["rc_vals"]) != 3:
            return False, f"{prefix}: rc_vals len != 3"
        v_yq, v_yh, v_yl = [tuple(x) for x in blk["rc_vals"]]
        if fp2_add(v_yq, (Y_Q14_OFFSET, 0)) != fp2_add(fp2_mul(v_yh, (65536, 0)), v_yl):
            return False, f"{prefix}: y_q14 limb decomposition mismatch"
        _add_main(f"{prefix}:y_q14", r_rc, v_yq)
        _add_u16(f"{prefix}:y_hi", r_rc, v_yh)
        _add_u16(f"{prefix}:y_lo", r_rc, v_yl)
        tr.absorb_fp2(tag + b":rc_v", (v_yq, v_yh, v_yl))

        if share_input_from is None:
            ok, msg = _verify_aq_block(prefix, blk["aq"], input_name, S, 1, K)
            if not ok: return False, msg
        return True, "ok"

    def _verify_rmsnorm_block(prefix, blk, res_name, gamma_wgt_name):
        tag = prefix.encode()
        r_sh = tr.squeeze_fp2_vec(tag + b":sh", d_bits + s_bits)
        if len(blk["sh_vals"]) != 5:
            return False, f"{prefix}: sh_vals len != 5"
        v_res, v_hq12, v_rq12, v_hlo, v_hhi = [tuple(x) for x in blk["sh_vals"]]
        if fp2_add(fp2_mul(v_hq12, (4, 0)), v_rq12) != v_res:
            return False, f"{prefix}: h_q12 shift mismatch"
        if fp2_add(v_hq12, (1 << 30, 0)) != fp2_add(v_hlo, fp2_mul(v_hhi, (65536, 0))):
            return False, f"{prefix}: h_q12 range bound mismatch"
        _add_main(res_name, r_sh, v_res)
        _add_main(f"{prefix}:h_q12", r_sh, v_hq12)
        for nm, v in zip(("r_q12", "h_q12_lo", "h_q12_hi"), (v_rq12, v_hlo, v_hhi)):
            _add_u16(f"{prefix}:{nm}", r_sh, v)
        tr.absorb_fp2(tag + b":sh_v", (v_res, v_hq12, v_rq12, v_hlo, v_hhi))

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
            exp_inv = _expected_inv_rms_from_sum_sq(ssq, D, luts["inv_rms_q14"])
            if int(inv_rms_l[s_i]) != exp_inv:
                return False, f"{prefix}: inv_rms LUT/shift mismatch at pos {s_i}"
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
        _add_main(f"{prefix}:normed", r2, f2[1])
        _add_wgt(gamma_wgt_name, r2[:d_bits], f2[2])
        _add_main(f"{prefix}:out_q14", r2, f2[3])
        _add_u16(f"{prefix}:rem_g", r2, f2[4])

        r_c = tr.squeeze_fp2_vec(tag + b":rc", d_bits + s_bits)
        if len(blk["rc_vals"]) != 3:
            return False, f"{prefix}: rc_vals len != 3"
        v_nm, v_nlo, v_nhi = [tuple(x) for x in blk["rc_vals"]]
        if fp2_add(v_nm, (1 << 30, 0)) != fp2_add(v_nlo, fp2_mul(v_nhi, (65536, 0))):
            return False, f"{prefix}: rmsnorm normed range bound mismatch"
        _add_main(f"{prefix}:normed", r_c, v_nm)
        _add_u16(f"{prefix}:n_lo", r_c, v_nlo)
        _add_u16(f"{prefix}:n_hi", r_c, v_nhi)
        tr.absorb_fp2(tag + b":rc_v", (v_nm, v_nlo, v_nhi))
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
        if len(blk["swp_v"]) != 3:
            return False, f"{prefix}: swp_v len != 3"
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

        r_d, r_nh, r_s = r_pt[:hd_bits], r_pt[hd_bits : hd_bits + nh_b], r_pt[hd_bits + nh_b :]
        eq_nh = fp2_eq_table(r_nh, length=n_heads)
        sum_nh = (int(np.sum(eq_nh[:, 0], dtype=object) % P), int(np.sum(eq_nh[:, 1], dtype=object) % P))
        cos_eval = tuple(blk["cos_eval"])
        sin_eval = tuple(blk["sin_eval"])
        if z_f[5] != fp2_mul(sum_nh, cos_eval) or z_f[6] != fp2_mul(sum_nh, sin_eval):
            return False, f"{prefix}: pre-committed RoPE cos/sin binding mismatch"
        lhs = fp2_add(fp2_mul(z_f[3], (16384, 0)), z_f[4])
        rhs = fp2_add(fp2_add(fp2_mul(z_f[1], z_f[5]), fp2_mul(z_f[2], z_f[6])), (8192, 0))
        if fp2_mul(ver_eq, fp2_sub(lhs, rhs)) != exp_z:
            return False, f"{prefix}: rope identity mismatch"
        _add_main(src_name, r_pt, z_f[1])
        _add_main(f"{prefix}:swap", r_pt, z_f[2])
        _add_main(f"{prefix}:rot", r_pt, z_f[3])
        _add_u16(f"{prefix}:rem", r_pt, z_f[4])

        pt_cs = r_d + r_s + [FP2_ZERO] * (rmp_bits - s_bits)
        _add_wgt("cos_q14", pt_cs, cos_eval)
        _add_wgt("sin_q14", pt_cs, sin_eval)
        tr.absorb_fp2(tag + b":cs_v", (cos_eval, sin_eval))
        return True, "ok"

    def _verify_attn_block(l_idx, atp):
        ltag = f"L{l_idx}:attn".encode()
        ok, msg = _verify_aq_block(f"L{l_idx}:qaq", atp["qaq"], f"L{l_idx}:q_rope:rot", S, H, hd)
        if not ok: return False, msg
        ok, msg = _verify_aq_block(f"L{l_idx}:kaq", atp["kaq"], f"L{l_idx}:k_rope:rot", S, H_kv, hd)
        if not ok: return False, msg

        r_sk = tr.squeeze_fp2_vec(ltag + b":qk:sk", s_bits)
        r_sq = tr.squeeze_fp2_vec(ltag + b":qk:sq", s_bits)
        r_h = tr.squeeze_fp2_vec(ltag + b":qk:h", h_bits)
        qk_sum = tuple(atp["qk_sum"])
        qk_fins = [tuple(x) for x in atp["qk_fins"]]
        if len(qk_fins) != 2:
            return False, f"L{l_idx}: qk_fins len != 2"
        ok, msg, r_qkd, exp_qk = verify_general_sumcheck(qk_sum, atp["qk_polys"], qk_fins, degree=2, k=hd_bits + hkv_bits, tr=tr, tag=ltag + b":qk")
        if not ok: return False, msg
        if fp2_mul(qk_fins[0], qk_fins[1]) != exp_qk:
            return False, f"L{l_idx}: qk sumcheck product mismatch"
        r_d_qk, r_kvh_qk = r_qkd[:hd_bits], r_qkd[hd_bits:]
        _add_main(f"L{l_idx}:qk_i32", r_sk + r_sq + r_h, qk_sum)
        _add_main(f"L{l_idx}:kaq:x_i8", r_d_qk + r_kvh_qk + r_sk, qk_fins[1])

        qk_q_heads = [tuple(x) for x in atp["qk_q_heads"]]
        if len(qk_q_heads) != H:
            return False, f"L{l_idx}: qk_q_heads len != H"
        eq_h_v = fp2_eq_table(r_h, length=H)
        eq_kvh_v = fp2_eq_table(r_kvh_qk, length=H_kv)
        acc_qgrp = FP2_ZERO
        for hh in range(H):
            kvh = hh // gqa
            w_h = fp2_mul((int(eq_h_v[hh, 0]), int(eq_h_v[hh, 1])), (int(eq_kvh_v[kvh, 0]), int(eq_kvh_v[kvh, 1])))
            acc_qgrp = fp2_add(acc_qgrp, fp2_mul(w_h, qk_q_heads[hh]))
            _add_main(f"L{l_idx}:qaq:x_i8", r_d_qk + _bool_pt(hh, h_bits) + r_sq, qk_q_heads[hh])
        if acc_qgrp != qk_fins[0]:
            return False, f"L{l_idx}: qk grouped Q head binding mismatch"
        tr.absorb_fp2(ltag + b":qk:qh", qk_q_heads)

        tot_hss = h_bits + 2 * s_bits
        rz_s1 = tr.squeeze_fp2_vec(ltag + b":sc1:rz", tot_hss)
        f_s1 = [tuple(x) for x in atp["sc1_fins"]]
        if len(f_s1) != 6:
            return False, f"L{l_idx}: sc1_fins len != 6"
        ok, msg, r_s1, exp_s1 = verify_general_sumcheck(FP2_ZERO, atp["sc1_polys"], f_s1, degree=4, k=tot_hss, tr=tr, tag=ltag + b":sc1")
        if not ok: return False, msg
        ver_eq_s1 = _eval_eq_point(rz_s1, r_s1)
        if f_s1[0] != ver_eq_s1:
            return False, f"L{l_idx}: sc1 eq mismatch"
        lhs_s1 = fp2_add(fp2_mul(f_s1[1], (65536, 0)), f_s1[2])
        rhs_s1 = fp2_mul(fp2_mul(f_s1[3], f_s1[4]), f_s1[5])
        if fp2_mul(ver_eq_s1, fp2_sub(lhs_s1, rhs_s1)) != exp_s1:
            return False, f"L{l_idx}: sc1 identity mismatch"
        r_s1_sk, r_s1_sq, r_s1_h = r_s1[:s_bits], r_s1[s_bits : 2 * s_bits], r_s1[2 * s_bits :]
        _add_main(f"L{l_idx}:t1", r_s1, f_s1[1])
        _add_u16(f"L{l_idx}:rem_t1", r_s1, f_s1[2])
        _add_main(f"L{l_idx}:qk_i32", r_s1, f_s1[3])
        _add_main(f"L{l_idx}:qaq:step", r_s1_h + r_s1_sq, f_s1[4])

        sc1_kst_kv = [tuple(x) for x in atp["sc1_kst_kv"]]
        if len(sc1_kst_kv) != H_kv:
            return False, f"L{l_idx}: sc1_kst_kv len != H_kv"
        eq_s1_h = fp2_eq_table(r_s1_h, length=H)
        acc_kst = FP2_ZERO
        for kvh in range(H_kv):
            w_grp = FP2_ZERO
            for g in range(gqa):
                hh = kvh * gqa + g
                w_grp = fp2_add(w_grp, (int(eq_s1_h[hh, 0]), int(eq_s1_h[hh, 1])))
            acc_kst = fp2_add(acc_kst, fp2_mul(w_grp, sc1_kst_kv[kvh]))
            _add_main(f"L{l_idx}:kaq:step", _bool_pt(kvh, hkv_bits) + r_s1_sk, sc1_kst_kv[kvh])
        if acc_kst != f_s1[5]:
            return False, f"L{l_idx}: sc1 GQA k_step binding mismatch"
        tr.absorb_fp2(ltag + b":sc1:kvh", sc1_kst_kv)

        r_sc2 = tr.squeeze_fp2_vec(ltag + b":sc2", tot_hss)
        if len(atp["sc2_v"]) != 7:
            return False, f"L{l_idx}: sc2_v len != 7"
        v_t1, v_sc, v_rsc, v_tlo, v_thi, v_slo, v_shi = [tuple(x) for x in atp["sc2_v"]]
        if fp2_add(v_t1, (1 << 30, 0)) != fp2_add(v_tlo, fp2_mul(v_thi, (65536, 0))):
            return False, f"L{l_idx}: t1 range bound mismatch"
        if fp2_add(v_sc, (SCORE_OFFSET, 0)) != fp2_add(v_slo, fp2_mul(v_shi, (65536, 0))):
            return False, f"L{l_idx}: score range bound mismatch"
        if fp2_add(fp2_mul(v_sc, (16384, 0)), v_rsc) != fp2_mul(v_t1, (inv_sqrt_hd_q14, 0)):
            return False, f"L{l_idx}: score scaling mismatch"
        _add_main(f"L{l_idx}:t1", r_sc2, v_t1)
        _add_main(f"L{l_idx}:score", r_sc2, v_sc)
        for nm, v in zip(("rem_sc", "t1_lo", "t1_hi", "sc_lo", "sc_hi"), (v_rsc, v_tlo, v_thi, v_slo, v_shi)):
            _add_u16(f"L{l_idx}:{nm}", r_sc2, v)
        tr.absorb_fp2(ltag + b":sc2_v", (v_t1, v_sc, v_rsc, v_tlo, v_thi, v_slo, v_shi))

        rz_cm = tr.squeeze_fp2_vec(ltag + b":cm:rz", tot_hss)
        b1 = tr.squeeze_fp2(ltag + b":cm:beta")
        b2 = fp2_mul(b1, b1)
        b3 = fp2_mul(b2, b1)
        f_cm = [tuple(x) for x in atp["cm_fins"]]
        if len(f_cm) != 10:
            return False, f"L{l_idx}: cm_fins len != 10"
        ok, msg, r_cm, exp_cm = verify_general_sumcheck(FP2_ZERO, atp["cm_polys"], f_cm, degree=3, k=tot_hss, tr=tr, tag=ltag + b":cm")
        if not ok: return False, msg
        ver_eq_cm = _eval_eq_point(rz_cm, r_cm)
        r_cm_sk, r_cm_sq, r_cm_h = r_cm[:s_bits], r_cm[s_bits : 2 * s_bits], r_cm[2 * s_bits :]
        eq_h_cm = fp2_eq_table(r_cm_h, length=H)
        sum_h_cm = (int(np.sum(eq_h_cm[:, 0], dtype=object) % P), int(np.sum(eq_h_cm[:, 1], dtype=object) % P))
        eq_sq_cm = fp2_eq_table(r_cm_sq, length=S)
        eq_sk_cm = fp2_eq_table(r_cm_sk, length=S)
        tri = FP2_ZERO
        sk_pref = FP2_ZERO
        for sq_i in range(S):
            sk_pref = fp2_add(sk_pref, (int(eq_sk_cm[sq_i, 0]), int(eq_sk_cm[sq_i, 1])))
            tri = fp2_add(tri, fp2_mul((int(eq_sq_cm[sq_i, 0]), int(eq_sq_cm[sq_i, 1])), sk_pref))
        ver_mask = fp2_mul(sum_h_cm, tri)
        if f_cm[0] != ver_eq_cm or f_cm[1] != ver_mask:
            return False, f"L{l_idx}: causal mask opening mismatch"
        ov = fp2_add(f_cm[6], fp2_mul(f_cm[7], (65536, 0)))
        e1 = fp2_sub(fp2_mul(ver_mask, fp2_sub(f_cm[2], f_cm[3])), fp2_add(f_cm[4], ov))
        e2 = fp2_sub(fp2_mul(ver_mask, f_cm[8]), f_cm[9])
        e3 = fp2_mul(f_cm[5], fp2_sub((65535, 0), f_cm[4]))
        e4 = fp2_mul(fp2_sub(FP2_ONE, f_cm[5]), ov)
        comb_cm = fp2_add(fp2_add(e1, fp2_mul(b1, e2)), fp2_add(fp2_mul(b2, e3), fp2_mul(b3, e4)))
        if fp2_mul(ver_eq_cm, comb_cm) != exp_cm:
            return False, f"L{l_idx}: causal softmax clamp identity mismatch"
        _add_main(f"L{l_idx}:max_s", r_cm[s_bits:], f_cm[2])
        _add_main(f"L{l_idx}:score", r_cm, f_cm[3])
        _add_u16(f"L{l_idx}:exp_diff", r_cm, f_cm[4])
        _add_u16(f"L{l_idx}:ed_clamped", r_cm, f_cm[5])
        _add_u16(f"L{l_idx}:ed_ov_lo", r_cm, f_cm[6])
        _add_u16(f"L{l_idx}:ed_ov_hi", r_cm, f_cm[7])
        _add_main(f"L{l_idx}:exp_w_raw", r_cm, f_cm[8])
        _add_main(f"L{l_idx}:exp_w", r_cm, f_cm[9])

        k_am_list, ms_list = atp["k_am"], atp["ms_l"]
        if len(k_am_list) != H * S or len(ms_list) != H * S:
            return False, f"L{l_idx}: invalid k_am/ms_l lengths"
        idx_m = 0
        for h_i in range(H):
            for sq_i in range(S):
                k_star, ms_v = int(k_am_list[idx_m]), int(ms_list[idx_m])
                idx_m += 1
                if not (0 <= k_star <= sq_i):
                    return False, f"L{l_idx}: causal argmax k_star out of bounds"
                if not (-SCORE_OFFSET <= ms_v < SCORE_OFFSET):
                    return False, f"L{l_idx}: max_s out of range"
                _add_main(f"L{l_idx}:score", _bool_pt(k_star, s_bits) + _bool_pt(sq_i, s_bits) + _bool_pt(h_i, h_bits), fp2_from_i64(ms_v))
                _add_main(f"L{l_idx}:max_s", _bool_pt(sq_i, s_bits) + _bool_pt(h_i, h_bits), fp2_from_i64(ms_v))
        tr.absorb_i32(ltag + b":k_am", k_am_list)
        tr.absorb_i32(ltag + b":ms_l", ms_list)

        r_dsq = tr.squeeze_fp2_vec(ltag + b":den:sq", s_bits)
        r_dh = tr.squeeze_fp2_vec(ltag + b":den:h", h_bits)
        den_sum = tuple(atp["den_sum"])
        v_ew_den = tuple(atp["v_ew_den"])
        ok, msg, r_dsk, exp_den = verify_general_sumcheck(den_sum, atp["den_polys"], [v_ew_den], degree=1, k=s_bits, tr=tr, tag=ltag + b":den")
        if not ok: return False, msg
        if v_ew_den != exp_den:
            return False, f"L{l_idx}: denom sumcheck final mismatch"
        eq_dh_v = fp2_eq_table(r_dh, length=H)
        eq_dsq_v = fp2_eq_table(r_dsq, length=S)
        sum_dh_v = (int(np.sum(eq_dh_v[:, 0], dtype=object) % P), int(np.sum(eq_dh_v[:, 1], dtype=object) % P))
        sum_dsq_v = (int(np.sum(eq_dsq_v[:, 0], dtype=object) % P), int(np.sum(eq_dsq_v[:, 1], dtype=object) % P))
        den_pad = fp2_sub(FP2_ONE, fp2_mul(sum_dh_v, sum_dsq_v))
        _add_main(f"L{l_idx}:denom", r_dsq + r_dh, fp2_add(den_sum, den_pad))
        _add_main(f"L{l_idx}:exp_w", r_dsk + r_dsq + r_dh, v_ew_den)

        r_vd = tr.squeeze_fp2_vec(ltag + b":pv:d", hd_bits)
        r_vsq = tr.squeeze_fp2_vec(ltag + b":pv:sq", s_bits)
        r_vh = tr.squeeze_fp2_vec(ltag + b":pv:h", h_bits)
        pv_sum = tuple(atp["pv_sum"])
        pv_fins = [tuple(x) for x in atp["pv_fins"]]
        if len(pv_fins) != 2:
            return False, f"L{l_idx}: pv_fins len != 2"
        ok, msg, r_pv, exp_pv = verify_general_sumcheck(pv_sum, atp["pv_polys"], pv_fins, degree=2, k=s_bits + hkv_bits, tr=tr, tag=ltag + b":pv")
        if not ok: return False, msg
        if fp2_mul(pv_fins[0], pv_fins[1]) != exp_pv:
            return False, f"L{l_idx}: pv sumcheck product mismatch"
        r_pv_sk, r_pv_kvh = r_pv[:s_bits], r_pv[s_bits:]
        _add_main(f"L{l_idx}:acc_v", r_vd + r_vsq + r_vh, pv_sum)
        _add_main(f"L{l_idx}:v_proj:y_q14", r_vd + r_pv_kvh + r_pv_sk, pv_fins[1])

        pv_p_heads = [tuple(x) for x in atp["pv_p_heads"]]
        if len(pv_p_heads) != H:
            return False, f"L{l_idx}: pv_p_heads len != H"
        eq_vh_v = fp2_eq_table(r_vh, length=H)
        eq_pvkvh_v = fp2_eq_table(r_pv_kvh, length=H_kv)
        acc_pgrp = FP2_ZERO
        for hh in range(H):
            kvh = hh // gqa
            w_h = fp2_mul((int(eq_vh_v[hh, 0]), int(eq_vh_v[hh, 1])), (int(eq_pvkvh_v[kvh, 0]), int(eq_pvkvh_v[kvh, 1])))
            acc_pgrp = fp2_add(acc_pgrp, fp2_mul(w_h, pv_p_heads[hh]))
            _add_main(f"L{l_idx}:exp_w", r_pv_sk + r_vsq + _bool_pt(hh, h_bits), pv_p_heads[hh])
        if acc_pgrp != pv_fins[0]:
            return False, f"L{l_idx}: pv grouped P head binding mismatch"
        tr.absorb_fp2(ltag + b":pv:ph", pv_p_heads)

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
        if len(atp["rb_vals"]) != 12:
            return False, f"L{l_idx}: rb_vals len != 12"
        (v_den, v_ra, v_sgna, v_absa, v_sna, v_aal, v_aam, v_aah,
         v_rph, v_rpl, v_rmh, v_rml) = [tuple(x) for x in atp["rb_vals"]]
        if fp2_add(v_sgna, fp2_add(v_sna, v_sna)) != FP2_ONE:
            return False, f"L{l_idx}: sgn_a link mismatch"
        if v_absa != fp2_add(v_aal, fp2_add(fp2_mul(v_aam, (65536, 0)), fp2_mul(v_aah, (1 << 32, 0)))):
            return False, f"L{l_idx}: abs_acc non-negativity bound mismatch"
        two_ra = fp2_add(v_ra, v_ra)
        if fp2_add(fp2_sub(v_den, v_sna), two_ra) != fp2_add(fp2_mul(v_rph, (65536, 0)), v_rpl):
            return False, f"L{l_idx}: r_attn upper bound mismatch"
        if fp2_sub(fp2_add(fp2_sub(v_den, FP2_ONE), v_sna), two_ra) != fp2_add(fp2_mul(v_rmh, (65536, 0)), v_rml):
            return False, f"L{l_idx}: r_attn lower bound mismatch"
        _add_main(f"L{l_idx}:denom", r_rb[hd_bits:], v_den)
        _add_main(f"L{l_idx}:r_attn", r_rb, v_ra)
        _add_main(f"L{l_idx}:sgn_a", r_rb, v_sgna)
        _add_main(f"L{l_idx}:abs_acc", r_rb, v_absa)
        for nm, v in zip(("s_neg_a", "aa_lo", "aa_mid", "aa_hi", "ra_p_hi", "ra_p_lo", "ra_m_hi", "ra_m_lo"),
                         (v_sna, v_aal, v_aam, v_aah, v_rph, v_rpl, v_rmh, v_rml)):
            _add_u16(f"L{l_idx}:{nm}", r_rb, v)
        tr.absorb_fp2(ltag + b":rb_v", (
            v_den, v_ra, v_sgna, v_absa, v_sna, v_aal, v_aam, v_aah, v_rph, v_rpl, v_rmh, v_rml
        ))
        return True, "ok"

    # 2. Verify all L layers
    if len(proof["layers"]) != n_layers:
        return {"accepted": False, "failed_check": "layer_count_mismatch"}

    for l in range(n_layers):
        lp = proof["layers"][l]
        ltag = f"L{l}".encode()

        ok, msg = _verify_rmsnorm_block(f"L{l}:in_norm", lp["in_norm"], f"res_{l}", f"L{l}:in_ln_gamma")
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}

        for pname, N_o, K_i, bit, inp, share in [
            ("q_proj", D, D, 0, f"L{l}:in_norm:out_q14", None),
            ("k_proj", D_kv, D, 1, f"L{l}:in_norm:out_q14", f"L{l}:q_proj"),
            ("v_proj", D_kv, D, 2, f"L{l}:in_norm:out_q14", f"L{l}:q_proj"),
        ]:
            ok, msg = _verify_lin_block(f"L{l}:{pname}", lp[pname], N_o, K_i, bool((bias_mask >> bit) & 1), inp, share)
            if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}

        ok, msg = _verify_rope_block(f"L{l}:q_rope", lp["q_rope"], f"L{l}:q_proj:y_q14", H)
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}
        ok, msg = _verify_rope_block(f"L{l}:k_rope", lp["k_rope"], f"L{l}:k_proj:y_q14", H_kv)
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}
        ok, msg = _verify_attn_block(l, lp["attn"])
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}

        ok, msg = _verify_lin_block(f"L{l}:o_proj", lp["o_proj"], D, D, bool((bias_mask >> 3) & 1), f"L{l}:attn_out", None)
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}

        r_m1 = tr.squeeze_fp2_vec(ltag + b":res1", d_bits + s_bits)
        rv1 = [tuple(x) for x in lp["res1_vals"]]
        if len(rv1) != 3:
            return {"accepted": False, "failed_check": f"L{l}:res1_vals_len", "failed_layer": l}
        if fp2_add(rv1[0], rv1[1]) != rv1[2]:
            return {"accepted": False, "failed_check": f"L{l}:res1_mismatch", "failed_layer": l}
        for nm, v in zip((f"res_{l}", f"L{l}:o_proj:y_q14", f"L{l}:res_mid"), rv1):
            _add_main(nm, r_m1, v)
        tr.absorb_fp2(ltag + b":res1_v", rv1)

        ok, msg = _verify_rmsnorm_block(f"L{l}:post_norm", lp["post_norm"], f"L{l}:res_mid", f"L{l}:post_ln_gamma")
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}

        for pname, N_o, K_i, bit, inp, share in [
            ("gate_proj", D_ffn, D, 4, f"L{l}:post_norm:out_q14", None),
            ("up_proj", D_ffn, D, 5, f"L{l}:post_norm:out_q14", f"L{l}:gate_proj"),
        ]:
            ok, msg = _verify_lin_block(f"L{l}:{pname}", lp[pname], N_o, K_i, bool((bias_mask >> bit) & 1), inp, share)
            if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}

        r_gl = tr.squeeze_fp2_vec(ltag + b":glink", dffn_bits + s_bits)
        if len(lp["gl_vals"]) != 3:
            return {"accepted": False, "failed_check": f"L{l}:gl_vals_len", "failed_layer": l}
        v_gt, v_si, v_rg = [tuple(x) for x in lp["gl_vals"]]
        if fp2_add(fp2_mul(fp2_sub(v_si, (32768, 0)), (32, 0)), v_rg) != v_gt:
            return {"accepted": False, "failed_check": f"L{l}:silu_idx_gate_link_mismatch", "failed_layer": l}
        _add_main(f"L{l}:gate_proj:y_q14", r_gl, v_gt)
        _add_u16(f"L{l}:silu_idx", r_gl, v_si)
        _add_u16(f"L{l}:r_g", r_gl, v_rg)
        tr.absorb_fp2(ltag + b":glink_v", (v_gt, v_si, v_rg))

        ok, msg, r_sw, f_sw = _verify_deg3_bilin_zerocheck(lp["swiglu_zc"], dffn_bits + s_bits, 512, 256, tr, ltag + b":swiglu")
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}
        _add_main(f"L{l}:silu_val", r_sw, f_sw[1])
        _add_main(f"L{l}:up_proj:y_q14", r_sw, f_sw[2])
        _add_main(f"L{l}:swiglu_q14", r_sw, f_sw[3])
        _add_u16(f"L{l}:rem_sw", r_sw, f_sw[4])

        ok, msg = _verify_lin_block(f"L{l}:down_proj", lp["down_proj"], D, D_ffn, bool((bias_mask >> 6) & 1), f"L{l}:swiglu_q14", None)
        if not ok: return {"accepted": False, "failed_check": msg, "failed_layer": l}

        r_m2 = tr.squeeze_fp2_vec(ltag + b":res2", d_bits + s_bits)
        rv2 = [tuple(x) for x in lp["res2_vals"]]
        if len(rv2) != 3:
            return {"accepted": False, "failed_check": f"L{l}:res2_vals_len", "failed_layer": l}
        if fp2_add(rv2[0], rv2[1]) != rv2[2]:
            return {"accepted": False, "failed_check": f"L{l}:res2_mismatch", "failed_layer": l}
        for nm, v in zip((f"L{l}:res_mid", f"L{l}:down_proj:y_q14", f"res_{l + 1}"), rv2):
            _add_main(nm, r_m2, v)
        tr.absorb_fp2(ltag + b":res2_v", rv2)

    # 3. Final RMSNorm + lm_head + Argmax
    ok, msg = _verify_rmsnorm_block("final_norm", proof["final_norm"], f"res_{n_layers}", "final_ln_gamma")
    if not ok: return {"accepted": False, "failed_check": msg}
    ok, msg = _verify_lin_block("lm_head", proof["lm_head"], V, D, False, "final_norm:out_q14", None)
    if not ok: return {"accepted": False, "failed_check": msg}

    for i in range(Sg):
        _add_main("lm_head:y_q14", _bool_pt(int(gen_tokens[i]), v_bits) + _bool_pt(g0 + i, s_bits), fp2_from_i64(claimed_max[i]))

    r_am_v = tr.squeeze_fp2_vec(b"am:v", v_bits)
    r_am_g = tr.squeeze_fp2_vec(b"am:g", sg_bits)
    am = proof["argmax"]
    v_am_hi, v_am_lo = tuple(am["v_am_hi"]), tuple(am["v_am_lo"])
    am_rows = [tuple(x) for x in am["am_logit_rows"]]
    if len(am_rows) != Sg:
        return {"accepted": False, "failed_check": "argmax_rows_len_mismatch"}
    _add_u16("am_hi", r_am_v + r_am_g, v_am_hi)
    _add_u16("am_lo", r_am_v + r_am_g, v_am_lo)

    eq_g = fp2_eq_table(r_am_g, length=Sg)
    eq_v = fp2_eq_table(r_am_v, length=V)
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
    tr.absorb_fp2(b"am:vals", [v_am_hi, v_am_lo] + am_rows)

    # 4. Link LUT pools
    l_bits = max(1, (n_layers - 1).bit_length()) if n_layers > 1 else 0
    r_sil = tr.squeeze_fp2_vec(b"silu_link", dffn_bits + s_bits)
    s_links = [(tuple(a), tuple(b)) for a, b in proof["silu_link_vals"]]
    if len(s_links) != n_layers:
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
    if len(e_links) != n_layers:
        return {"accepted": False, "failed_check": "exp_link_count_mismatch"}
    for l, (vi, vv) in enumerate(e_links):
        _add_u16(f"L{l}:exp_diff", r_exl, vi)
        _add_main(f"L{l}:exp_w_raw", r_exl, vv)
        pt = r_exl + (_bool_pt(l, l_bits) if l_bits > 0 else [])
        _add_main("exp_q_idx", pt, vi)
        _add_main("exp_q_val", pt, vv)
    tr.absorb_fp2(b"exp_link_v", [x for p in e_links for x in p])

    # 5. Verify ALL 4 GKR-LogUp Rational Sum Proofs (u16, virtual u16_c, silu, exp)
    id_fp2 = fp2_arr_from_i64(np.arange(LUT_SIZE, dtype=np.int64))
    ok, msg, mc1 = verify_gkr_logup(proof["lu_u16"], u16_inner.log_total, id_fp2, None, alpha_u16, beta_u16, tr, b"gkr:u16")
    if not ok: return {"accepted": False, "failed_check": msg}
    for nm, pt, v in mc1:
        _add_main("U16_POOL" if nm == "qk" else "m_u16", pt, v)

    ok, msg, mc1c = verify_gkr_logup(proof["lu_u16_c"], u16_inner.log_total, id_fp2, None, alpha_u16c, beta_u16c, tr, b"gkr:u16c")
    if not ok: return {"accepted": False, "failed_check": msg}
    for nm, pt, v in mc1c:
        if nm == "qk":
            b_eval = eval_u16_bounds_mle(u16_inner, u16_bounds, pt)
            _add_main("U16_POOL", pt, fp2_sub(b_eval, v))
        else:
            _add_main("m_u16_c", pt, v)

    ok, msg, mc2 = verify_gkr_logup(proof["lu_silu"], silu_q_len.bit_length() - 1, id_fp2, fp2_arr_from_i64(luts["silu_q9"].astype(np.int64)), alpha_silu, beta_silu, tr, b"gkr:silu")
    if not ok: return {"accepted": False, "failed_check": msg}
    for nm, pt, v in mc2:
        _add_main({"qk": "silu_q_idx", "qv": "silu_q_val", "m": "m_silu"}[nm], pt, v)

    ok, msg, mc3 = verify_gkr_logup(proof["lu_exp"], exp_q_len.bit_length() - 1, id_fp2, fp2_arr_from_i64(luts["exp_q14"].astype(np.int64)), alpha_exp, beta_exp, tr, b"gkr:exp")
    if not ok: return {"accepted": False, "failed_check": msg}
    for nm, pt, v in mc3:
        _add_main({"qk": "exp_q_idx", "qv": "exp_q_val", "m": "m_exp"}[nm], pt, v)

    # 5b. Bind commit-and-prove receipt fingerprint eval_fp = MLE(lm_head:y_q14)(r_fp)
    raw_efp = proof.get("eval_fp")
    if not isinstance(raw_efp, (list, tuple)) or len(raw_efp) != 2:
        return {"accepted": False, "failed_check": "missing_or_invalid_eval_fp"}
    eval_fp = (int(raw_efp[0]), int(raw_efp[1]))
    if not (0 <= eval_fp[0] < P and 0 <= eval_fp[1] < P):
        return {"accepted": False, "failed_check": "non_canonical_eval_fp"}
    from tokenscope.ts03_receipt import derive_receipt_fp_point
    _, _, r_fp = derive_receipt_fp_point(computed_digest, seq_tokens[:prompt_len], gen_tokens, V)
    tr.absorb_fp2(b"receipt:eval_fp", eval_fp)
    _add_main("lm_head:y_q14", r_fp, eval_fp)

    # 6. Canonical < P check & verify BOTH BaseFold PCS Openings!
    for label, clist in (("main", main_claims), ("wgt", weight_claims)):
        for _, v in clist:
            if not (0 <= int(v[0]) < P and 0 <= int(v[1]) < P):
                return {"accepted": False, "failed_check": f"non_canonical_{label}_claim_value"}

    ok, msg = basefold_batch_verify(root_main, main_claims, proof["op_main"], tr, b"bf:main", num_queries=num_queries, expected_log_n=main_layout.log_total)
    if not ok: return {"accepted": False, "failed_check": f"bf_main:{msg}"}
    ok, msg = basefold_batch_verify(weight_root, weight_claims, proof["op_wgt"], tr, b"bf:wgt", num_queries=num_queries, expected_log_n=wgt_layout.log_total)
    if not ok: return {"accepted": False, "failed_check": f"bf_wgt:{msg}"}

    return {
        "accepted": True,
        "spec_version": "TS03",
        "protocol_status": "zero_weight_basefold_gkr_logup_virtual_c_pcs",
        "bundled_weight_bytes": 0,
        "model_weight_digest": computed_digest,
        "prompt_len": prompt_len,
        "seq_tokens": seq_tokens,
        "gen_tokens": gen_tokens,
        "eval_fp": [eval_fp[0], eval_fp[1]],
        "eval_fp_str": [str(eval_fp[0]), str(eval_fp[1])],
        "failed_check": None,
        "verify_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "main_claims_verified": len(main_claims),
        "inv_claims_verified": 0,
        "weight_claims_verified": len(weight_claims),
    }
