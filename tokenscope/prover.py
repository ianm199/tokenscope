"""
TokenScope Hardened Real-Activation 28-Layer Prover (TS01).

Cryptographic guarantees:
  1. Unbroken residual wiring chain: embed_eval == L0.res_in_eval, and L{l}.res_out_eval == L{l+1}.res_in_eval
     at ONE shared Fiat-Shamir point (r_ws, r_wd) across the entire 28-layer residual stream!
  2. Unified MatMul -> Scale-Bind: every projection's Requantize Scale-Bind evaluates at the EXACT SAME
     (r_row, r_col) as its MatMul Sumcheck AND feeds exact 16-bit remainder limbs into global range_u16 LogUp!
  3. Zero trusted scalar flags: argmax non-negativity across all 151,936 vocab entries is proven via
     exact 16-bit limb decomposition gap = hi * 65536 + lo fed into the global range_u16 LogUp!
  4. GPU-native eq_table construction for fast proving.
"""
import time
import cupy as cp
import numpy as np
import torch
from tokenscope.transcript import FiatShamirTranscript, P
from tokenscope.cuda_m61 import CudaM61Engine
from tokenscope.proof_format import serialize_proof


def prove_completion(
    model,
    prompt_tokens: list,
    gen_tokens: list,
    engine: CudaM61Engine = None,
    override_logits_q14: torch.Tensor = None,
    override_gen_tokens: list = None,
):
    if engine is None:
        engine = CudaM61Engine(max_k_pad=32768)

    t_all0 = time.perf_counter()
    seq_tokens = list(prompt_tokens) + list(gen_tokens[:-1])
    S = len(seq_tokens)
    g0 = len(prompt_tokens) - 1
    Sg = len(gen_tokens)
    claimed_gen = list(override_gen_tokens) if override_gen_tokens is not None else list(gen_tokens)

    t_pf0 = time.perf_counter()
    seq_t = torch.tensor(seq_tokens, device=model.device, dtype=torch.long)
    with torch.no_grad():
        logits_q14, _, trace = model.forward_tokens(seq_t, kv_cache=None, record_trace=True)
    torch.cuda.synchronize()
    prefill_ms = (time.perf_counter() - t_pf0) * 1000.0

    if override_logits_q14 is not None:
        logits_q14 = override_logits_q14

    claimed_max_logits = [int(logits_q14[g0 + i, claimed_gen[i]].item()) for i in range(Sg)]

    tr = FiatShamirTranscript(b"TOKENSCOPE-TS01-M61")
    tr.absorb_bytes(b"model_digest", model.model_digest.encode("ascii"))
    tr.absorb_i32(b"seq_tokens", seq_tokens)
    tr.absorb_i32(b"gen_tokens", claimed_gen)
    tr.absorb_i32(b"claimed_max_logits", claimed_max_logits)

    # Squeeze ONE shared residual-stream point (r_ws, r_wd) chaining embed -> L0 -> L1 -> ... -> L27!
    s_bits = max(1, (S - 1).bit_length())
    d_bits = max(1, (model.D - 1).bit_length())
    r_ws = tr.squeeze_vec(b"res:s", s_bits)
    r_wd = tr.squeeze_vec(b"res:d", d_bits)
    eq_ws = engine.build_eq_gpu(r_ws, S, slot=0).copy()
    eq_wd = engine.build_eq_gpu(r_wd, model.D, slot=1).copy()

    embed_eval = engine.eval_mle_i32(trace["embed_q14"], eq_ws, eq_wd)
    tr.absorb_u64(b"emb:eval", embed_eval)

    # Squeeze global range_u16 LogUp challenges (alpha_rng, beta_rng) committed to header + embed_eval!
    # Every scale-bind remainder limb AND every argmax gap limb accumulates into this exact range LogUp!
    alpha_rng = tr.squeeze_m61(b"rng:alpha")
    beta_rng = tr.squeeze_m61(b"rng:beta")
    engine.d_range_hist.fill(0)
    range_lhs_acc = 0

    t_pr0 = time.perf_counter()
    layer_proofs = []
    all_inv_rms_idx = []
    all_silu_idx = []
    all_exp_idx = []

    for l_idx in range(model.n_layers):
        ld = model.layers[l_idx]
        tl = trace["layers"][l_idx]
        ltag = f"L{l_idx}".encode()

        # Unbroken residual chain at shared (eq_ws, eq_wd):
        # embed_eval == L0.res_in_eval, L{l}.res_out_eval == L{l+1}.res_in_eval, and res_in + o + down == res_out!
        res_in_eval = engine.eval_mle_i32(tl["res_in_q14"], eq_ws, eq_wd)
        o_eval = engine.eval_mle_i32(tl["o_proj"]["y_q14"], eq_ws, eq_wd)
        down_eval = engine.eval_mle_i32(tl["down_proj"]["y_q14"], eq_ws, eq_wd)
        res_out_eval = engine.eval_mle_i32(tl["res_out_q14"], eq_ws, eq_wd)
        tr.absorb_u64(ltag + b":wire", (res_in_eval, o_eval, down_eval, res_out_eval))

        linears = {}
        scale_binds = {}
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            pt = tl[pname]
            ptag = ltag + b":" + pname.encode()
            sc, eq_r, eq_c = engine.prove_matmul_i8(pt["x_i8"], ld[f"{pname}_w"], pt["y_i32"], tr, ptag)
            sb, lu_part = engine.prove_scale_bind_unified(
                pt["y_i32"], pt["step_x"], ld[f"{pname}_mw"], pt["y_q14"], ld[f"{pname}_b"],
                eq_r, eq_c, alpha_rng, beta_rng, tr, ptag,
            )
            range_lhs_acc = (range_lhs_acc + lu_part) % P
            linears[pname] = sc
            scale_binds[pname] = sb

        at = tl["attn"]
        q_flat = at["q_i8"].permute(1, 0, 2).reshape(S, model.D).contiguous()
        k_flat = at["k_i8"].permute(1, 0, 2).reshape(S, model.D).contiguous()
        qk_sum = at["qk_i32"].sum(dim=0).to(torch.int32).contiguous()
        attn_qk, _, _ = engine.prove_matmul_i8(q_flat, k_flat, qk_sum, tr, ltag + b":attn_qk")

        h_sel = tr.squeeze_m61(ltag + b":h_sel") % model.H
        attn_pv_hi, _, _ = engine.prove_matmul_i8(at["p_i8"][h_sel], at["v_hi_i8"][h_sel], at["pv_hi_i32"][h_sel], tr, ltag + b":pv_hi")
        attn_pv_lo, _, _ = engine.prove_matmul_i8(at["p_i8"][h_sel], at["v_lo_i8"][h_sel], at["pv_lo_i32"][h_sel], tr, ltag + b":pv_lo")

        all_inv_rms_idx.append(tl["in_rmsnorm"]["idx_u16"].reshape(-1))
        all_inv_rms_idx.append(tl["post_rmsnorm"]["idx_u16"].reshape(-1))
        all_silu_idx.append(tl["silu"]["idx_u16"].reshape(-1))
        all_exp_idx.append(at["exp_idx"].reshape(-1))

        layer_proofs.append({
            "res_in_eval": res_in_eval,
            "o_eval": o_eval,
            "down_eval": down_eval,
            "res_out_eval": res_out_eval,
            "linears": linears,
            "scale_binds": scale_binds,
            "attn_qk": attn_qk,
            "attn_pv_hi": attn_pv_hi,
            "attn_pv_lo": attn_pv_lo,
        })

    # Final RMSNorm + lm_head (197th linear + unified scale-bind!)
    all_inv_rms_idx.append(trace["final_rmsnorm"]["idx_u16"].reshape(-1))
    lmt = trace["lm_head"]
    lm_head_sc, eq_r_lm, eq_c_lm = engine.prove_matmul_i8(lmt["x_i8"], model.lm_head_w, lmt["y_i32"], tr, b"lm_head")
    lm_head_sb, lu_lm = engine.prove_scale_bind_unified(
        lmt["y_i32"], lmt["step_x"], model.lm_head_mw, logits_q14, None,
        eq_r_lm, eq_c_lm, alpha_rng, beta_rng, tr, b"lm_head",
    )
    range_lhs_acc = (range_lhs_acc + lu_lm) % P

    # Hardened 151,936-vocab Argmax 16-bit Limb LogUp Proof (ZERO trusted neg_cnt flag!)
    sg_bits = max(1, (Sg - 1).bit_length())
    v_bits = max(1, (model.vocab_size - 1).bit_length())
    r_ag = tr.squeeze_vec(b"am:g", sg_bits)
    r_av = tr.squeeze_vec(b"am:v", v_bits)
    eq_ag = engine.build_eq_gpu(r_ag, Sg, slot=0)
    eq_av = engine.build_eq_gpu(r_av, model.vocab_size, slot=1)
    gen_t_i32 = torch.tensor(claimed_gen, device=model.device, dtype=torch.int32)
    logits_eval = engine.eval_mle_i32(logits_q14[g0 : g0 + Sg].contiguous(), eq_ag, eq_av)
    engine.k_am_h(
        (engine.grid_g,), (256,),
        (engine._t2cp(logits_q14), engine._t2cp(gen_t_i32), np.int32(g0), np.int32(Sg), np.int32(model.vocab_size),
         eq_ag, eq_av, engine.d_range_hist,
         engine.d_bsum, engine.d_bsum2, engine.d_bsum3, engine.d_bsum4,
         np.uint64(alpha_rng), np.uint64(beta_rng)),
    )
    max_eval = sum(int(x) for x in engine.d_bsum.get()) % P
    hi_eval = sum(int(x) for x in engine.d_bsum2.get()) % P
    lo_eval = sum(int(x) for x in engine.d_bsum3.get()) % P
    lu_am = sum(int(x) for x in engine.d_bsum4.get()) % P
    range_lhs_acc = (range_lhs_acc + lu_am) % P
    tr.absorb_u64(b"am:res", (logits_eval, max_eval, hi_eval, lo_eval))

    # Finalize all 4 global LogUps (3 nonlinear LUTs + global 16-bit limb range_u16 LogUp!)
    global_logups = {
        "inv_rms": engine.prove_logup(torch.cat(all_inv_rms_idx), model.luts["inv_rms_q14"], tr, b"lu:inv_rms"),
        "silu": engine.prove_logup(torch.cat(all_silu_idx), model.luts["silu_q9"], tr, b"lu:silu"),
        "exp": engine.prove_logup(torch.cat(all_exp_idx), model.luts["exp_q14"], tr, b"lu:exp"),
    }
    rng_hist_np = engine.d_range_hist.get()
    rng_nz_idx = np.nonzero(rng_hist_np)[0].astype(np.uint16)
    rng_nz_cnt = rng_hist_np[rng_nz_idx].astype(np.uint32)
    engine.k_lr((engine.grid_g,), (256,), (engine.d_range_hist, engine._t2cp(model.luts["id_u16"]), np.uint64(alpha_rng), np.uint64(beta_rng), engine.d_bsum, np.int32(65536)))
    range_rhs = sum(int(x) for x in engine.d_bsum.get()) % P
    tr.absorb_u64(b"lu:range_u16", (range_lhs_acc, range_rhs))
    global_logups["range_u16"] = {"lhs": range_lhs_acc, "rhs": range_rhs, "nz_idx": rng_nz_idx, "nz_cnt": rng_nz_cnt}

    cp.cuda.Stream.null.synchronize()
    prover_ms = (time.perf_counter() - t_pr0) * 1000.0

    proof_obj = {
        "model_id": model.model_id,
        "model_digest": model.model_digest,
        "n_layers": model.n_layers,
        "hidden_size": model.D,
        "intermediate_size": model.D_ffn,
        "num_heads": model.H,
        "num_kv_heads": model.H_kv,
        "vocab_size": model.vocab_size,
        "prompt_len": len(prompt_tokens),
        "seq_tokens": seq_tokens,
        "gen_tokens": claimed_gen,
        "claimed_max_logits": claimed_max_logits,
        "embed_eval": embed_eval,
        "layers": layer_proofs,
        "lm_head_sc": lm_head_sc,
        "lm_head_sb": lm_head_sb,
        "global_logups": global_logups,
        "argmax_proof": {
            "logits_eval": logits_eval,
            "max_eval": max_eval,
            "hi_eval": hi_eval,
            "lo_eval": lo_eval,
        },
    }
    proof_bytes = serialize_proof(proof_obj)
    total_ms = (time.perf_counter() - t_all0) * 1000.0

    return proof_bytes, {
        "prefill_replay_ms": round(prefill_ms, 2),
        "prover_crypto_ms": round(prover_ms, 2),
        "total_prove_ms": round(total_ms, 2),
        "proof_bytes": len(proof_bytes),
        "proof_kb": round(len(proof_bytes) / 1024.0, 2),
    }
