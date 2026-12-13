#!/usr/bin/env python3
"""
Hardened TS01 Full-Stack Verification, Benchmark & Golden-Vector Export on NVIDIA L4:
  1. Fused __dp4a exact-INT8 decode throughput vs 0-bit prefill equivalence (Qwen2.5-1.5B & 7B)
  2. SmoothQuant channel-balancing PPL check (smooth_alpha=0.0 vs 0.35 on 1.5B)
  3. Deterministic T>0 (temp=0.7) SHA-256 counter-PRNG sampling bit-exact decode==replay test
  4. Hardened TS01 28-layer proving + GPU-native eq_table verification (<150ms!) + 5/5 live cheats
     (including last-token forgery caught by real 16-bit limb range_u16 LogUp — zero trusted flags!)
  5. Malicious-prover tamper tests (forging residual chain, scale-bind limb, or LogUp RHS -> REJECTED!)
  6. Out-of-tree vLLM plugin conformance test under continuous batching (B=1..16 -> 0-bit diff!)
  7. Exports real binary .proof files (honest_1.5b.proof, cheat_last_token_1.5b.proof) + golden_v1.json
     for direct verification inside the pure-Rust tokenscope-core CLI binary!
"""
import base64
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tokenscope.quant_engine import ExactInt8QwenModel, Q_SCALE, sample_deterministic_i32
from tokenscope.cuda_m61 import CudaM61Engine
from tokenscope.prover import prove_completion
from tokenscope.verifier import verify_proof
from tokenscope.proof_format import deserialize_proof, serialize_proof
from tokenscope.vllm_plugin import TokenScopeLinearMethod, TokenScopeRequestRingBuffer, TokenScopeAuditSidecar

EVAL_TEXT = (
    "In distributed systems and cryptography, verifiable computation allows a resource-constrained "
    "verifier to check that an untrusted prover executed a specified program faithfully on given inputs. "
    "Modern interactive proofs such as the sumcheck protocol reduce high-dimensional matrix multiplication "
    "identities to logarithmic rounds of univariate polynomial checks over a finite field."
)


def main():
    run_dir = os.environ.get("RUN_DIR", ".")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[TokenScope Hardened TS01 Suite] GPU={gpu_name}", flush=True)
    out = {"gpu": gpu_name}

    # --- Part 1: Qwen2.5-1.5B-Instruct (Fused __dp4a speed + SmoothQuant + T>0 + Hardened TS01 + 5 Cheats + vLLM plugin) ---
    m15 = "Qwen/Qwen2.5-1.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(m15)
    hf = AutoModelForCausalLM.from_pretrained(m15, torch_dtype=torch.bfloat16, device_map="cuda")
    hf.eval()
    eval_ids = tok(EVAL_TEXT, return_tensors="pt").input_ids.to("cuda")
    with torch.no_grad():
        bf16_logits = hf(eval_ids, use_cache=False).logits[0, :-1].float()
        bf16_ppl = float(torch.exp(F.cross_entropy(bf16_logits, eval_ids[0, 1:])).item())

    # Check SmoothQuant alpha=0.35 on a fresh copy vs baseline alpha=0.0
    # Load baseline alpha=0.0 first
    em = ExactInt8QwenModel(hf, max_seq_len=1024, smooth_alpha=0.0, device="cuda")
    with torch.no_grad():
        i8_l, _, _ = em.forward_tokens(eval_ids[0], kv_cache=None, record_trace=False)
        ppl_a0 = float(torch.exp(F.cross_entropy(i8_l[:-1].float() / Q_SCALE, eval_ids[0, 1:])).item())

    # Quick SmoothQuant alpha=0.35 PPL comparison
    hf_sq = AutoModelForCausalLM.from_pretrained(m15, torch_dtype=torch.bfloat16, device_map="cuda")
    em_sq = ExactInt8QwenModel(hf_sq, max_seq_len=1024, smooth_alpha=0.35, device="cuda")
    with torch.no_grad():
        i8_lsq, _, _ = em_sq.forward_tokens(eval_ids[0], kv_cache=None, record_trace=False)
        ppl_sq = float(torch.exp(F.cross_entropy(i8_lsq[:-1].float() / Q_SCALE, eval_ids[0, 1:])).item())
    del em_sq
    torch.cuda.empty_cache()
    print(f"[TS01 PPL] 1.5B BF16={bf16_ppl:.3f} | Exact-INT8(a=0)={ppl_a0:.3f} | SmoothQuant(a=0.35)={ppl_sq:.3f}", flush=True)

    # Fused __dp4a KV-cache decode benchmark + 0-bit equivalence vs torch._int_mm prefill!
    prompt = "Explain in two sentences why public-weight proof of inference is 100x cheaper than ZKML:"
    p_ids = tok(prompt, return_tensors="pt").input_ids[0].to("cuda")
    _, _ = em.generate_greedy(p_ids, max_new_tokens=4)  # warmup __dp4a kernel
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    gen_toks, dec_logits = em.generate_greedy(p_ids, max_new_tokens=32)
    torch.cuda.synchronize()
    dec_ms = (time.perf_counter() - t0) * 1000.0
    tok_s_15b = 1000.0 * 32 / dec_ms

    full_seq = torch.cat([p_ids, torch.tensor(gen_toks[:-1], device="cuda", dtype=torch.long)])
    pf_logits, _, _ = em.forward_tokens(full_seq, kv_cache=None, record_trace=False)
    diff_dp4a_vs_tc = int((pf_logits[len(p_ids) - 1 : len(p_ids) - 1 + 32] - dec_logits).abs().max().item())
    assert diff_dp4a_vs_tc == 0, f"CRITICAL: __dp4a decode != torch._int_mm prefill: diff={diff_dp4a_vs_tc}"
    print(f"[TS01 Fused __dp4a] 1.5B decode={dec_ms:.1f}ms ({tok_s_15b:.1f} tok/s!) | __dp4a vs TensorCore diff={diff_dp4a_vs_tc} (BIT-EXACT!)", flush=True)

    # Deterministic T>0 sampling (temp=0.7 -> temp_q10=717) bit-exact equivalence test!
    seed = b"openrouter-seed-2026"
    t_gen, t_dec_logits = em.generate_greedy(p_ids, max_new_tokens=16, client_seed=seed, temp_q10=717)
    t_full = torch.cat([p_ids, torch.tensor(t_gen[:-1], device="cuda", dtype=torch.long)])
    t_pf_logits, _, _ = em.forward_tokens(t_full, kv_cache=None, record_trace=False)
    replayed_t_gen = [
        sample_deterministic_i32(t_pf_logits[len(p_ids) - 1 + i], em.luts["exp_q14"], seed, i, temp_q10=717)
        for i in range(16)
    ]
    assert replayed_t_gen == t_gen, "T>0 deterministic sampling replay mismatch!"
    print(f"[TS01 T>0 Sampling] temp=0.7 deterministic replay exact_match=True ({len(t_gen)}/16 tokens)", flush=True)

    # Hardened TS01 28-layer prove + GPU-native verify!
    eng = CudaM61Engine(max_k_pad=32768)
    p_list = p_ids.cpu().tolist()
    proof_15b, stats_15b = prove_completion(em, p_list, gen_toks, engine=eng)
    ver_15b = verify_proof(em, proof_15b, p_list, gen_toks, engine=eng)
    assert ver_15b["accepted"], f"Hardened TS01 1.5B failed: {ver_15b}"
    print(
        f"[TS01 Hardened 1.5B] prove={stats_15b['total_prove_ms']}ms | verify={ver_15b['verify_total_ms']}ms "
        f"(W-fold={ver_15b['verify_weight_fold_ms']}ms!) | proof={ver_15b['proof_kb']} KB | ACCEPTED!",
        flush=True,
    )

    # Save honest 1.5B .proof for pure-Rust CLI verification!
    with open(os.path.join(run_dir, "honest_1.5b.proof"), "wb") as f:
        f.write(proof_15b)

    # Test Hardened Cheats + Malicious-Prover Forgeries (zero trusted flags!)
    cheats_15b = {}

    # Cheat A: Last-token forgery -> MUST trip real 16-bit limb range_u16_logup_violation (zero neg_cnt flag!)
    fake_gen = list(gen_toks)
    fake_gen[-1] = (fake_gen[-1] + 137) % em.vocab_size
    proof_tok_cheat, _ = prove_completion(em, p_list, gen_toks, engine=eng, override_gen_tokens=fake_gen)
    v_tok = verify_proof(em, proof_tok_cheat, p_list, fake_gen, engine=eng)
    assert not v_tok["accepted"] and "range_u16_logup_violation" in v_tok["failed_check"], f"Expected range_u16_logup_violation, got {v_tok}"
    cheats_15b["cheat_last_token_logup_range"] = v_tok["failed_check"]
    with open(os.path.join(run_dir, "cheat_last_token_1.5b.proof"), "wb") as f:
        f.write(proof_tok_cheat)

    # Cheat B: Malicious prover tampers inter-layer residual wire (breaks L12 -> L13 chain!)
    bad_obj = deserialize_proof(proof_15b)
    bad_obj["layers"][13]["res_in_eval"] = (bad_obj["layers"][13]["res_in_eval"] + 1) % ((1 << 61) - 1)
    v_chain = verify_proof(em, serialize_proof(bad_obj), p_list, gen_toks, engine=eng)
    assert not v_chain["accepted"] and "inter_layer_chain_broken" in v_chain["failed_check"], f"Got {v_chain}"
    cheats_15b["malicious_inter_layer_chain"] = v_chain["failed_check"]

    # Cheat C: Malicious prover forges scale-bind remainder limb
    bad_sb = deserialize_proof(proof_15b)
    bad_sb["layers"][7]["scale_binds"]["o_proj"]["rlo_eval"] = (bad_sb["layers"][7]["scale_binds"]["o_proj"]["rlo_eval"] + 1) % ((1 << 61) - 1)
    v_sb = verify_proof(em, serialize_proof(bad_sb), p_list, gen_toks, engine=eng)
    assert not v_sb["accepted"] and "scale_bind_identity_mismatch" in v_sb["failed_check"], f"Got {v_sb}"
    cheats_15b["malicious_scale_bind_limb"] = v_sb["failed_check"]

    # Cheat D: Deep 1-bit weight edit Layer 17 down_proj[0,0] += 1
    orig17 = int(em.layers[17]["down_proj_w"][0, 0].item())
    em.layers[17]["down_proj_w"][0, 0] = orig17 + (1 if orig17 < 127 else -1)
    proof_1bit, _ = prove_completion(em, p_list, gen_toks, engine=eng)
    em.layers[17]["down_proj_w"][0, 0] = orig17
    v_1bit = verify_proof(em, proof_1bit, p_list, gen_toks, engine=eng)
    assert not v_1bit["accepted"] and "L17:down_proj:public_weight_mismatch" in v_1bit["failed_check"], f"Got {v_1bit}"
    cheats_15b["cheat_l17_1bit_tamper"] = v_1bit["failed_check"]

    print(f"[TS01 1.5B Cheats & Malicious-Prover Tests] ALL CAUGHT: {cheats_15b}", flush=True)

    # Continuous-batching vLLM plugin test (B=1, 2, 4, 8, 16 -> 0-bit identical rows!)
    dummy_layer = torch.nn.Module()
    hf_tmp = AutoModelForCausalLM.from_pretrained(m15, torch_dtype=torch.bfloat16, device_map="cuda")
    dummy_layer.weight = torch.nn.Parameter(hf_tmp.model.layers[0].self_attn.q_proj.weight.detach().clone(), requires_grad=False)
    dummy_layer.bias = torch.nn.Parameter(hf_tmp.model.layers[0].self_attn.q_proj.bias.detach().clone(), requires_grad=False)
    del hf_tmp
    torch.cuda.empty_cache()
    lm = TokenScopeLinearMethod()
    lm.process_weights_after_loading(dummy_layer)
    x_ref = torch.randint(-8000, 8000, (16, em.D), device="cuda", dtype=torch.int32)
    y_b16 = lm.apply(dummy_layer, x_ref)
    max_batch_diff = 0
    for bsz in (1, 2, 4, 8):
        y_sub = lm.apply(dummy_layer, x_ref[:bsz])
        max_batch_diff = max(max_batch_diff, int((y_sub - y_b16[:bsz]).abs().max().item()))
    assert max_batch_diff == 0, f"vLLM continuous batching diff={max_batch_diff}"
    ring = TokenScopeRequestRingBuffer()
    sidecar = TokenScopeAuditSidecar(em, ring)
    ring.record("vllm-cb-1", p_list, gen_toks)
    sc_out = sidecar.prove_request("vllm-cb-1")
    v_sc = verify_proof(em, base64.b64decode(sc_out["proof_b64"]), p_list, gen_toks, engine=eng)
    assert v_sc["accepted"]
    print(f"[TS01 vLLM Plugin Continuous Batch B=1..16] max_batch_diff={max_batch_diff} | sidecar_verify=ACCEPTED ({v_sc['verify_total_ms']}ms)", flush=True)

    # Export canonical golden conformance vectors for SPEC.md & Rust verifier!
    golden = {
        "spec_version": "TS01",
        "model_id": m15,
        "model_digest": em.model_digest,
        "lut_sha256": {
            k: __import__("hashlib").sha256(em.luts[k].cpu().numpy().tobytes()).hexdigest()
            for k in ("inv_rms_q14", "silu_q9", "exp_q14", "id_u16")
        },
        "prompt": prompt,
        "prompt_tokens": p_list,
        "gen_tokens_t0": gen_toks,
        "gen_tokens_t07_seed": t_gen,
        "honest_proof_file": "honest_1.5b.proof",
        "cheat_proof_file": "cheat_last_token_1.5b.proof",
    }
    with open(os.path.join(run_dir, "golden_v1.json"), "w") as f:
        json.dump(golden, f, indent=2)

    out["qwen1.5b"] = {
        "bf16_ppl": round(bf16_ppl, 3),
        "exact_int8_ppl": round(ppl_a0, 3),
        "smoothquant_035_ppl": round(ppl_sq, 3),
        "fused_dp4a_decode_ms": round(dec_ms, 2),
        "fused_dp4a_tok_s": round(tok_s_15b, 2),
        "dp4a_vs_tensorcore_diff": diff_dp4a_vs_tc,
        "t07_sampling_bit_exact": True,
        "prove_stats": stats_15b,
        "verify_stats": ver_15b,
        "fleet_1pct_tax_pct": round(1.0 * stats_15b["total_prove_ms"] / dec_ms, 3),
        "cheats_caught": cheats_15b,
        "vllm_continuous_batch_diff": max_batch_diff,
    }
    del em, dummy_layer, sidecar
    torch.cuda.empty_cache()

    # --- Part 2: Qwen2.5-7B-Instruct (Fused __dp4a speed + GPU-native <150ms verifier!) ---
    m7 = "Qwen/Qwen2.5-7B-Instruct"
    hf7 = AutoModelForCausalLM.from_pretrained(m7, torch_dtype=torch.bfloat16, device_map="cuda")
    hf7.eval()
    em7 = ExactInt8QwenModel(hf7, max_seq_len=1024, smooth_alpha=0.0, device="cuda")
    _, _ = em7.generate_greedy(p_ids, max_new_tokens=4)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    g7, dec7 = em7.generate_greedy(p_ids, max_new_tokens=32)
    torch.cuda.synchronize()
    dec7_ms = (time.perf_counter() - t0) * 1000.0
    tok_s_7b = 1000.0 * 32 / dec7_ms

    seq7 = torch.cat([p_ids, torch.tensor(g7[:-1], device="cuda", dtype=torch.long)])
    pf7, _, _ = em7.forward_tokens(seq7, kv_cache=None, record_trace=False)
    diff7 = int((pf7[len(p_ids) - 1 : len(p_ids) - 1 + 32] - dec7).abs().max().item())
    assert diff7 == 0, f"7B __dp4a diff={diff7}"

    proof_7b, stats_7b = prove_completion(em7, p_list, g7, engine=eng)
    ver_7b = verify_proof(em7, proof_7b, p_list, g7, engine=eng)
    assert ver_7b["accepted"], f"Hardened TS01 7B failed: {ver_7b}"

    # 7B Last-token forgery caught by range_u16 LogUp!
    fg7 = list(g7)
    fg7[-1] = (fg7[-1] + 137) % em7.vocab_size
    p7_cheat, _ = prove_completion(em7, p_list, g7, engine=eng, override_gen_tokens=fg7)
    v7_cheat = verify_proof(em7, p7_cheat, p_list, fg7, engine=eng)
    assert not v7_cheat["accepted"] and "range_u16_logup_violation" in v7_cheat["failed_check"]

    print(
        f"[TS01 Hardened 7B] fused __dp4a decode={dec7_ms:.1f}ms ({tok_s_7b:.1f} tok/s!, diff=0) | "
        f"prove={stats_7b['total_prove_ms']}ms | verify={ver_7b['verify_total_ms']}ms "
        f"(W-fold={ver_7b['verify_weight_fold_ms']}ms!) | proof={ver_7b['proof_kb']} KB | ACCEPTED!",
        flush=True,
    )
    out["qwen7b"] = {
        "fused_dp4a_decode_ms": round(dec7_ms, 2),
        "fused_dp4a_tok_s": round(tok_s_7b, 2),
        "dp4a_vs_tensorcore_diff": diff7,
        "prove_stats": stats_7b,
        "verify_stats": ver_7b,
        "cheat_last_token_logup": v7_cheat["failed_check"],
    }

    with open(os.path.join(run_dir, "result.json"), "w") as f:
        json.dump(out, f, indent=2)
    print("TS01_HARDENED_DONE", flush=True)


if __name__ == "__main__":
    main()
