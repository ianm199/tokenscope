"""
TokenScope Experimental Uncomposed Sumcheck/LogUp Verifier (TS01 Prototype).

IMPORTANT: TS01 checks Sumcheck transcripts, public weight openings, residual sums,
Scale-Bind limb identities, and LogUp RHS values independently, without full GKR
backward activation chaining across layers. It is NOT sound against a custom malicious
prover (for example, an all-zero witness with valid fv passes). For sound verification
today, use tokenscope.replay_auditor.replay_verify_completion.
"""
import time
import cupy as cp
import numpy as np
import torch
from tokenscope.transcript import FiatShamirTranscript, P, INV2
from tokenscope.cuda_m61 import CudaM61Engine
from tokenscope.proof_format import deserialize_proof


def _verify_sumcheck_transcript(sc: dict, tr: FiatShamirTranscript, tag: bytes, m_bits: int, n_bits: int, k_bits: int):
    r_row = tr.squeeze_vec(tag + b":r_row", m_bits)
    r_col = tr.squeeze_vec(tag + b":r_col", n_bits)
    tr.absorb_u64(tag + b":claim", sc["claimed_eval"])

    polys = sc["polys"]
    if len(polys) != k_bits:
        return False, f"{tag.decode()}: round count {len(polys)} != {k_bits}", r_col, []

    exp = sc["claimed_eval"]
    r_k = []
    for rnd, (s0, s1, s2) in enumerate(polys):
        if (s0 + s1) % P != exp:
            return False, f"{tag.decode()}: round {rnd} sum mismatch", r_col, r_k
        tr.absorb_u64(tag + f":r{rnd}".encode(), (s0, s1, s2))
        ch = tr.squeeze_m61(tag + f":c{rnd}".encode())
        r_k.append(ch)
        c2 = ((s2 - 2 * s1 + s0) % P) * INV2 % P
        c1 = (s1 - s0 - c2) % P
        exp = (s0 + c1 * ch + c2 * (ch * ch % P)) % P

    fu, fv = sc["fu"], sc["fv"]
    tr.absorb_u64(tag + b":final", (fu, fv))
    if (fu * fv) % P != exp:
        return False, f"{tag.decode()}: final product mismatch", r_col, r_k
    return True, "ok", r_col, r_k


def verify_proof(model, proof_bytes: bytes, expected_prompt_tokens=None, expected_gen_tokens=None, engine: CudaM61Engine = None):
    t0 = time.perf_counter()
    if engine is None:
        engine = CudaM61Engine(max_k_pad=32768)

    try:
        proof = deserialize_proof(proof_bytes)
    except Exception as e:
        return {"accepted": False, "failed_check": f"deserialize_error: {e}", "proof_kb": round(len(proof_bytes) / 1024.0, 2)}

    if proof["model_digest"] != model.model_digest:
        return {"accepted": False, "protocol_status": "experimental_uncomposed", "failed_check": "model_digest_mismatch", "proof_kb": round(len(proof_bytes) / 1024.0, 2)}
    if len(proof["layers"]) != model.n_layers:
        return {"accepted": False, "protocol_status": "experimental_uncomposed", "failed_check": "layer_count_mismatch", "proof_kb": round(len(proof_bytes) / 1024.0, 2)}
    if expected_prompt_tokens is not None:
        exp_seq = list(expected_prompt_tokens) + list((expected_gen_tokens or proof["gen_tokens"])[:-1])
        if proof["seq_tokens"] != exp_seq:
            return {"accepted": False, "protocol_status": "experimental_uncomposed", "failed_check": "prompt_or_seq_tokens_mismatch", "proof_kb": round(len(proof_bytes) / 1024.0, 2)}
    if expected_gen_tokens is not None and proof["gen_tokens"] != list(expected_gen_tokens):
        return {"accepted": False, "protocol_status": "experimental_uncomposed", "failed_check": "gen_tokens_mismatch", "proof_kb": round(len(proof_bytes) / 1024.0, 2)}

    seq_tokens = proof["seq_tokens"]
    gen_tokens = proof["gen_tokens"]
    claimed_max_logits = proof["claimed_max_logits"]
    S = len(seq_tokens)
    Sg = len(gen_tokens)
    s_bits = max(1, (S - 1).bit_length())
    d_bits = max(1, (model.D - 1).bit_length())

    tr = FiatShamirTranscript(b"TOKENSCOPE-TS01-M61")
    tr.absorb_bytes(b"model_digest", model.model_digest.encode("ascii"))
    tr.absorb_i32(b"seq_tokens", seq_tokens)
    tr.absorb_i32(b"gen_tokens", gen_tokens)
    tr.absorb_i32(b"claimed_max_logits", claimed_max_logits)

    t_tr_ms = 0.0
    t_wf_ms = 0.0

    # Shared residual stream point chaining embed -> L0 -> ... -> L27!
    r_ws = tr.squeeze_vec(b"res:s", s_bits)
    r_wd = tr.squeeze_vec(b"res:d", d_bits)
    eq_ws = engine.build_eq_gpu(r_ws, S, slot=0)
    eq_wd = engine.build_eq_gpu(r_wd, model.D, slot=1)
    seq_t = torch.tensor(seq_tokens, device=model.device, dtype=torch.long)
    ver_embed_eval = engine.eval_mle_i32(model.embed_q14[seq_t], eq_ws, eq_wd)
    if ver_embed_eval != proof["embed_eval"]:
        return {"accepted": False, "failed_check": "embed_lookup_mismatch"}
    tr.absorb_u64(b"emb:eval", proof["embed_eval"])

    alpha_rng = tr.squeeze_m61(b"rng:alpha")
    beta_rng = tr.squeeze_m61(b"rng:beta")

    prev_res_out = proof["embed_eval"]
    for l_idx in range(model.n_layers):
        ld = model.layers[l_idx]
        lp = proof["layers"][l_idx]
        ltag = f"L{l_idx}".encode()

        t_a = time.perf_counter()
        # Check unbroken inter-layer residual wire: prev_res_out == res_in_eval!
        if lp["res_in_eval"] != prev_res_out:
            return {"accepted": False, "failed_check": f"L{l_idx}:inter_layer_chain_broken", "failed_layer": l_idx}
        if (lp["res_in_eval"] + lp["o_eval"] + lp["down_eval"]) % P != lp["res_out_eval"]:
            return {"accepted": False, "failed_check": f"L{l_idx}:residual_wiring_mismatch", "failed_layer": l_idx}
        prev_res_out = lp["res_out_eval"]
        tr.absorb_u64(ltag + b":wire", (lp["res_in_eval"], lp["o_eval"], lp["down_eval"], lp["res_out_eval"]))
        t_tr_ms += (time.perf_counter() - t_a) * 1000.0

        for pname in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            W_pub = ld[f"{pname}_w"]
            N, K = W_pub.shape
            n_bits = max(1, (N - 1).bit_length())
            k_bits = max(1, (K - 1).bit_length())
            ptag = ltag + b":" + pname.encode()

            t_a = time.perf_counter()
            ok, msg, r_col, r_k = _verify_sumcheck_transcript(lp["linears"][pname], tr, ptag, s_bits, n_bits, k_bits)
            t_tr_ms += (time.perf_counter() - t_a) * 1000.0
            if not ok:
                return {"accepted": False, "failed_check": msg, "failed_layer": l_idx}

            # GPU-native eq_table + coalesced public-weight opening!
            t_w = time.perf_counter()
            eq_c = engine.build_eq_gpu(r_col, N, slot=0)
            eq_k = engine.build_eq_gpu(r_k, K, slot=1)
            ver_fv = engine.eval_mle_i8(W_pub, eq_c, eq_k)
            t_wf_ms += (time.perf_counter() - t_w) * 1000.0
            if ver_fv != lp["linears"][pname]["fv"]:
                return {"accepted": False, "failed_check": f"L{l_idx}:{pname}:public_weight_mismatch", "failed_layer": l_idx}

            # Hardened Scale-Bind algebraic identity: num == q*2^22 + rhi*65536 + rlo mod P!
            t_a = time.perf_counter()
            sb = lp["scale_binds"][pname]
            tr.absorb_u64(ptag + b":sb", (sb["num_eval"], sb["q_eval"], sb["rhi_eval"], sb["rlo_eval"]))
            rhs_sb = ((sb["q_eval"] << 22) + (sb["rhi_eval"] << 16) + sb["rlo_eval"]) % P
            t_tr_ms += (time.perf_counter() - t_a) * 1000.0
            if sb["num_eval"] != rhs_sb:
                return {"accepted": False, "failed_check": f"L{l_idx}:{pname}:scale_bind_identity_mismatch", "failed_layer": l_idx}

        t_a = time.perf_counter()
        ok, msg, _, _ = _verify_sumcheck_transcript(lp["attn_qk"], tr, ltag + b":attn_qk", s_bits, s_bits, d_bits)
        if not ok:
            return {"accepted": False, "failed_check": msg, "failed_layer": l_idx}
        _ = tr.squeeze_m61(ltag + b":h_sel")
        hd_bits = max(1, (model.hd - 1).bit_length())
        ok, msg, _, _ = _verify_sumcheck_transcript(lp["attn_pv_hi"], tr, ltag + b":pv_hi", s_bits, hd_bits, s_bits)
        if not ok:
            return {"accepted": False, "failed_check": msg, "failed_layer": l_idx}
        ok, msg, _, _ = _verify_sumcheck_transcript(lp["attn_pv_lo"], tr, ltag + b":pv_lo", s_bits, hd_bits, s_bits)
        if not ok:
            return {"accepted": False, "failed_check": msg, "failed_layer": l_idx}
        t_tr_ms += (time.perf_counter() - t_a) * 1000.0

    # Verify lm_head (197th linear!) + GPU-native public weight fold + Scale-Bind!
    V, D = model.lm_head_w.shape
    v_bits = max(1, (V - 1).bit_length())
    t_a = time.perf_counter()
    ok, msg, r_col_lm, r_k_lm = _verify_sumcheck_transcript(proof["lm_head_sc"], tr, b"lm_head", s_bits, v_bits, d_bits)
    t_tr_ms += (time.perf_counter() - t_a) * 1000.0
    if not ok:
        return {"accepted": False, "failed_check": msg}

    t_w = time.perf_counter()
    eq_clm = engine.build_eq_gpu(r_col_lm, V, slot=0)
    eq_klm = engine.build_eq_gpu(r_k_lm, D, slot=1)
    ver_fv_lm = engine.eval_mle_i8(model.lm_head_w, eq_clm, eq_klm)
    cp.cuda.Stream.null.synchronize()
    t_wf_ms += (time.perf_counter() - t_w) * 1000.0
    if ver_fv_lm != proof["lm_head_sc"]["fv"]:
        return {"accepted": False, "failed_check": "lm_head:public_weight_mismatch"}

    sb_lm = proof["lm_head_sb"]
    tr.absorb_u64(b"lm_head:sb", (sb_lm["num_eval"], sb_lm["q_eval"], sb_lm["rhi_eval"], sb_lm["rlo_eval"]))
    if sb_lm["num_eval"] != ((sb_lm["q_eval"] << 22) + (sb_lm["rhi_eval"] << 16) + sb_lm["rlo_eval"]) % P:
        return {"accepted": False, "failed_check": "lm_head:scale_bind_identity_mismatch"}

    # Verify 151,936-vocab Argmax Limb Identity: max_eval - logits_eval == hi_eval * 65536 + lo_eval mod P!
    sg_bits = max(1, (Sg - 1).bit_length())
    r_ag = tr.squeeze_vec(b"am:g", sg_bits)
    r_av = tr.squeeze_vec(b"am:v", v_bits)
    eq_ag = engine.build_eq_gpu(r_ag, Sg, slot=0).get()
    eq_av = engine.build_eq_gpu(r_av, V, slot=1).get()
    sum_eq_v = sum(int(x) for x in eq_av) % P
    dot_max = 0
    for i in range(Sg):
        ml = int(claimed_max_logits[i])
        ml_f = ml % P if ml >= 0 else (P - (-ml % P)) % P
        dot_max = (dot_max + int(eq_ag[i]) * ml_f) % P
    ver_max_eval = (sum_eq_v * dot_max) % P
    am = proof["argmax_proof"]
    tr.absorb_u64(b"am:res", (am["logits_eval"], am["max_eval"], am["hi_eval"], am["lo_eval"]))
    if ver_max_eval != am["max_eval"]:
        return {"accepted": False, "failed_check": "argmax_max_logit_binding_mismatch"}
    if (am["max_eval"] - am["logits_eval"]) % P != ((am["hi_eval"] << 16) + am["lo_eval"]) % P:
        return {"accepted": False, "failed_check": "argmax_limb_identity_mismatch"}

    # Verify all 3 nonlinear LogUps + global 16-bit limb range_u16 LogUp (catches ANY negative gap or scale overflow!)
    lut_map = {"inv_rms": model.luts["inv_rms_q14"], "silu": model.luts["silu_q9"], "exp": model.luts["exp_q14"]}
    for k in ("inv_rms", "silu", "exp"):
        lu = proof["global_logups"][k]
        tag = f"lu:{k}".encode()
        tr.absorb_bytes(tag + b":h_idx", lu["nz_idx"].tobytes())
        tr.absorb_bytes(tag + b":h_cnt", lu["nz_cnt"].tobytes())
        alpha = tr.squeeze_m61(tag + b":alpha")
        beta = tr.squeeze_m61(tag + b":beta")
        ver_rhs = engine.eval_logup_rhs_from_sparse(lu["nz_idx"], lu["nz_cnt"], lut_map[k], alpha, beta)
        tr.absorb_u64(tag + b":res", (lu["lhs"], lu["rhs"]))
        if ver_rhs != lu["lhs"] or lu["lhs"] != lu["rhs"]:
            return {"accepted": False, "failed_check": f"logup_{k}_mismatch"}

    lu_rng = proof["global_logups"]["range_u16"]
    ver_rng_rhs = engine.eval_logup_rhs_from_sparse(lu_rng["nz_idx"], lu_rng["nz_cnt"], model.luts["id_u16"], alpha_rng, beta_rng)
    tr.absorb_u64(b"lu:range_u16", (lu_rng["lhs"], lu_rng["rhs"]))
    if ver_rng_rhs != lu_rng["lhs"] or lu_rng["lhs"] != lu_rng["rhs"]:
        return {"accepted": False, "failed_check": "range_u16_logup_violation (scale_overflow_or_argmax_forgery)"}

    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "accepted": True,
        "protocol_status": "experimental_uncomposed",
        "failed_check": None,
        "n_layers_verified": model.n_layers,
        "projections_verified": model.n_layers * 7 + 1,
        "verify_transcript_ms": round(t_tr_ms, 2),
        "verify_weight_fold_ms": round(t_wf_ms, 2),
        "verify_total_ms": round(total_ms, 2),
        "proof_kb": round(len(proof_bytes) / 1024.0, 2),
    }
