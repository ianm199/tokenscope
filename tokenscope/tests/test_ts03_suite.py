#!/usr/bin/env python3
"""
TokenScope TS03 Adversarial Verification & Soundness Test Suite (Python + Native Rust).

Tests:
  1. Honest zero-weight TS03 proof generation & verification (Python + Rust CLI).
  2. 22 adversarial attacks (forged tokens, model swap, 1-bit L1 weight flip,
     tampered embed/RoPE/gamma/scale/bias/argmax/residual/LogUp/BaseFold/Merkle/
     non-canonical >= P/trailing bytes/wrong pinned digest) — all must be rejected
     by BOTH Python and Rust verifiers.
"""
import copy
import json
import os
import struct
import subprocess
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from tokenscope.ts02_field import P, FP2_ZERO, FP2_ONE, fp2_add
from tokenscope.ts02_protocol import ExactInt8CpuModel
from tokenscope.ts03_weights import PublicWeightCommitment
from tokenscope.ts03_protocol import prove_ts03_inference, verify_ts03_inference, forward_with_witness_ts03
from tokenscope.ts03_codec import serialize_ts03_bundle, deserialize_ts03_bundle
from tokenscope.ts03_receipt import (
    ed25519_public_key,
    ed25519_verify,
    issue_signed_receipt,
    verify_signed_receipt,
    verify_fraud_proof_against_receipt,
)

RUST_BIN = os.path.join(ROOT, "crates", "tokenscope-core", "target", "release", "tokenscope-verify")


def run_rust_verify(bundle_bytes: bytes, expected_digest: str = None) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".ts03b", delete=False) as f:
        f.write(bundle_bytes)
        path = f.name
    try:
        cmd = [RUST_BIN, path]
        if expected_digest is not None:
            cmd += ["--expected-digest", expected_digest]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return json.loads(proc.stdout.strip())
    finally:
        os.unlink(path)


def main():
    m = ExactInt8CpuModel(n_layers=2, D=16, D_ffn=32, H=2, H_kv=1, vocab_size=32, seed=7)
    prompt = [3, 11, 5]
    w0 = m.forward_with_witness(prompt)
    t0 = int(np.argmax(w0["logits_q14"][-1]))
    w1 = m.forward_with_witness(prompt + [t0])
    t1 = int(np.argmax(w1["logits_q14"][-1]))
    gen = [t0, t1]

    w_comm = PublicWeightCommitment(m)
    proof = prove_ts03_inference(m, w_comm, prompt, gen)
    bundle = serialize_ts03_bundle(proof)

    # 1. Honest pass (Python + Rust)
    ver_py = verify_ts03_inference(
        proof,
        expected_weight_digest=w_comm.model_weight_digest,
        expected_prompt_tokens=prompt,
        expected_gen_tokens=gen,
    )
    assert ver_py["accepted"], f"Honest Python verify failed: {ver_py}"
    ver_rs = run_rust_verify(bundle, expected_digest=w_comm.model_weight_digest)
    assert ver_rs["accepted"], f"Honest Rust verify failed: {ver_rs}"
    assert ver_rs["bundled_weight_bytes"] == 0
    print(f"PASS HONEST: Python={ver_py['verify_ms']}ms | Rust={ver_rs['rust_verify_ms']}ms | bundle={len(bundle)/1024:.1f}KB (0 B weights)")

    # 2. 22 Adversarial attacks
    attacks = []

    def add_proof_attack(name, mutator, exp_digest=w_comm.model_weight_digest, exp_prompt=prompt, exp_gen=gen):
        p2 = copy.deepcopy(proof)
        mutator(p2)
        attacks.append((name, p2, None, exp_digest, exp_prompt, exp_gen))

    # A1: Wrong pinned weight digest (model swap)
    add_proof_attack("A01_wrong_pinned_digest", lambda p: None, exp_digest="0" * 64)

    # A2: 1-bit deep weight edit (L1 down_proj_w[0,0] ^= 1) proved against cheated model, verified against honest pinned digest!
    m_cheat = copy.deepcopy(m)
    m_cheat.layers[1]["down_proj_w"][0, 0] = np.int8(int(m_cheat.layers[1]["down_proj_w"][0, 0]) ^ 1)
    w_cheat = PublicWeightCommitment(m_cheat)
    assert w_cheat.model_weight_digest != w_comm.model_weight_digest
    p_cheat = prove_ts03_inference(m_cheat, w_cheat, prompt, gen)
    attacks.append(("A02_1bit_L1_weight_swap_vs_pinned_root", p_cheat, None, w_comm.model_weight_digest, prompt, gen))

    # A3: Forged gen token
    add_proof_attack("A03_forged_gen_token", lambda p: p["gen_tokens"].__setitem__(0, (p["gen_tokens"][0] + 1) % 32), exp_gen=None)

    # A4: Forged claimed_max logit
    add_proof_attack("A04_forged_claimed_max", lambda p: p["claimed_max"].__setitem__(0, p["claimed_max"][0] + 1))

    # A5: Forged prompt token
    add_proof_attack("A05_forged_prompt_token", lambda p: p["seq_tokens"].__setitem__(0, (p["seq_tokens"][0] + 1) % 32), exp_prompt=None)

    # A6: Tampered embed row eval
    add_proof_attack("A06_tampered_embed_row_eval", lambda p: p["emb_row_evals"].__setitem__(0, fp2_add(p["emb_row_evals"][0], FP2_ONE)))

    # A7: Tampered L0 RMSNorm gamma opening (zc_g fin[2])
    add_proof_attack("A07_tampered_rmsnorm_gamma", lambda p: p["layers"][0]["in_norm"]["zc_g"]["fins"].__setitem__(2, fp2_add(p["layers"][0]["in_norm"]["zc_g"]["fins"][2], FP2_ONE)))

    # A8: Tampered L0 q_proj matmul weight eval v_w
    add_proof_attack("A08_tampered_matmul_v_w", lambda p: p["layers"][0]["q_proj"]["mm"].__setitem__("v_w", fp2_add(p["layers"][0]["q_proj"]["mm"]["v_w"], FP2_ONE)))

    # A9: Tampered L0 q_proj scale-bind mw (sb fin[6])
    add_proof_attack("A09_tampered_scale_mw", lambda p: p["layers"][0]["q_proj"]["sb"]["fins"].__setitem__(6, fp2_add(p["layers"][0]["q_proj"]["sb"]["fins"][6], FP2_ONE)))

    # A10: Tampered L0 q_proj bias (sb fin[7])
    add_proof_attack("A10_tampered_bias_b", lambda p: p["layers"][0]["q_proj"]["sb"]["fins"].__setitem__(7, fp2_add(p["layers"][0]["q_proj"]["sb"]["fins"][7], FP2_ONE)))

    # A11: Tampered L0 RoPE cos_eval
    add_proof_attack("A11_tampered_rope_cos", lambda p: p["layers"][0]["q_rope"].__setitem__("cos_eval", fp2_add(p["layers"][0]["q_rope"]["cos_eval"], FP2_ONE)))

    # A12: Tampered L0 RoPE sin_eval
    add_proof_attack("A12_tampered_rope_sin", lambda p: p["layers"][0]["k_rope"].__setitem__("sin_eval", fp2_add(p["layers"][0]["k_rope"]["sin_eval"], FP2_ONE)))

    # A13: Tampered L1 attention causal argmax k_am
    add_proof_attack("A13_tampered_causal_k_am", lambda p: p["layers"][1]["attn"]["k_am"].__setitem__(0, 3))

    # A14: Tampered L1 residual add res2_vals
    add_proof_attack("A14_tampered_res2_add", lambda p: p["layers"][1].__setitem__("res2_vals", (p["layers"][1]["res2_vals"][0], p["layers"][1]["res2_vals"][1], fp2_add(p["layers"][1]["res2_vals"][2], FP2_ONE))))

    # A15: Tampered GKR-LogUp u16 tree root p_root
    add_proof_attack("A15_tampered_gkr_logup_u16_root", lambda p: p["lu_u16"]["tree_w"].__setitem__("p_root", fp2_add(p["lu_u16"]["tree_w"]["p_root"], FP2_ONE)))

    # A16: Tampered op_main BaseFold sumcheck poly
    def _mut_bf_sc(p):
        s0, s1, s2 = p["op_main"]["sumcheck_polys"][0]
        p["op_main"]["sumcheck_polys"][0] = (fp2_add(s0, FP2_ONE), s1, s2)
    add_proof_attack("A16_tampered_bf_main_sumcheck", _mut_bf_sc)

    # A17: Tampered op_main BaseFold final coeff
    add_proof_attack("A17_tampered_bf_main_final_coeff", lambda p: p["op_main"]["final_coeffs"].__setitem__(0, fp2_add(p["op_main"]["final_coeffs"][0], FP2_ONE)))

    # A18: Tampered op_wgt BaseFold opened coset leaf
    add_proof_attack("A18_tampered_bf_wgt_coset_leaf", lambda p: p["op_wgt"]["layer_openings"][0]["cosets"][0][0].__setitem__(0, (p["op_wgt"]["layer_openings"][0]["cosets"][0][0][0] + 1) % P))

    # A19: Zero-denominator attack on GKR-LogUp silu tree q_root
    add_proof_attack("A19_zero_denom_gkr_logup_silu", lambda p: p["lu_silu"]["tree_w"].__setitem__("q_root", FP2_ZERO))

    # A20: Trailing unused aux hash in BaseFold multi-proof
    add_proof_attack("A20_trailing_bf_aux_hash", lambda p: p["op_wgt"]["layer_openings"][0]["aux_hashes"].append("00" * 32))

    # A21: Non-canonical >= P field element in BaseFold opened coset
    add_proof_attack("A21_non_canonical_bf_coset", lambda p: p["op_main"]["layer_openings"][0]["cosets"][0][0].__setitem__(0, P))

    # A22: Tampered weight_root with forged self-digest (tries to bypass architecture binding)
    def _mut_wroot(p):
        wr = bytes.fromhex(p["weight_root"])
        p["weight_root"] = (bytes([wr[0] ^ 1]) + wr[1:]).hex()
    add_proof_attack("A22_tampered_weight_root", _mut_wroot)

    # A23: Tampered virtual _c complement GKR-LogUp tree root (upper-bound check bypass attempt)
    add_proof_attack("A23_tampered_gkr_u16c_root", lambda p: p["lu_u16_c"]["tree_w"].__setitem__("p_root", fp2_add(p["lu_u16_c"]["tree_w"]["p_root"], FP2_ONE)))

    # A24: Tampered general-GQA qk_q_heads binding
    add_proof_attack("A24_tampered_gqa_qk_q_heads", lambda p: p["layers"][0]["attn"]["qk_q_heads"].__setitem__(0, fp2_add(p["layers"][0]["attn"]["qk_q_heads"][0], FP2_ONE)))

    # A25: Tampered exp_diff clamping indicator ed_clamped in cm_fins[5]
    add_proof_attack("A25_tampered_exp_diff_clamp_bit", lambda p: p["layers"][0]["attn"]["cm_fins"].__setitem__(5, fp2_add(p["layers"][0]["attn"]["cm_fins"][5], FP2_ONE)))

    # A26: Tampered embedded eval_fp claim (C2)
    add_proof_attack("A26_tampered_embedded_eval_fp", lambda p: p.__setitem__("eval_fp", fp2_add(p["eval_fp"], FP2_ONE)))

    # A27: Autoregressive seq_tokens/gen_tokens desync (C1 / V4C: seq_tokens[prompt_len] != gen_tokens[0])
    add_proof_attack(
        "A27_autoregressive_seq_gen_desync",
        lambda p: p["seq_tokens"].__setitem__(p["prompt_len"], (p["gen_tokens"][0] + 1) % 32),
        exp_prompt=None,
        exp_gen=None,
    )

    # A28: Trailing context token injection (C1 / V4D: S > prompt_len + Sg - 1)
    add_proof_attack(
        "A28_trailing_context_token_injection",
        lambda p: p["seq_tokens"].append(0),
        exp_prompt=None,
        exp_gen=None,
    )

    # A29: Unused bias_mask upper bit set (V7B2)
    add_proof_attack(
        "A29_bias_mask_unused_upper_bit",
        lambda p: p["arch"].__setitem__("bias_mask", p["arch"]["bias_mask"] | 128),
    )

    passed_rejects = 0
    for name, p_atk, raw_override, exp_dig, exp_p, exp_g in attacks:
        r_py = verify_ts03_inference(p_atk, expected_weight_digest=exp_dig, expected_prompt_tokens=exp_p, expected_gen_tokens=exp_g)
        assert not r_py["accepted"], f"PYTHON ACCEPTED ATTACK {name}!"
        b_atk = raw_override if raw_override is not None else serialize_ts03_bundle(p_atk)
        r_rs = run_rust_verify(b_atk, expected_digest=exp_dig)
        assert not r_rs["accepted"], f"RUST ACCEPTED ATTACK {name}!"
        passed_rejects += 1
        print(f"  [OK] {name:38s} | py={r_py['failed_check']} | rs={r_rs['failed_check']}")

    # H1: Unpinned verification must be rejected by default in BOTH Python and Rust!
    r_unp_py = verify_ts03_inference(proof)
    assert not r_unp_py["accepted"] and r_unp_py["failed_check"] == "expected_weight_digest_required", r_unp_py
    r_unp_rs = run_rust_verify(bundle, expected_digest=None)
    assert not r_unp_rs["accepted"] and r_unp_rs["failed_check"] == "expected_weight_digest_required", r_unp_rs
    print("  [OK] H1_unpinned_rejected_by_default       | py=expected_weight_digest_required | rs=expected_weight_digest_required")

    # Round-trip Python deserialization + negative element safety (V6_PY_NEG)
    decoded = deserialize_ts03_bundle(bundle)
    r_dec = verify_ts03_inference(decoded, expected_weight_digest=w_comm.model_weight_digest, expected_prompt_tokens=prompt)
    assert r_dec["accepted"] and tuple(r_dec["eval_fp"]) == tuple(ver_rs["eval_fp"]), (r_dec, ver_rs)
    p_neg = copy.deepcopy(proof)
    p_neg["layers"][0]["in_norm"]["sq_sum"] = (-1, 0)
    r_neg = verify_ts03_inference(p_neg, expected_weight_digest=w_comm.model_weight_digest)
    assert not r_neg["accepted"], "Python accepted negative field element"
    print(f"  [OK] V6_PY_NEG_and_codec_roundtrip         | eval_fp={r_dec['eval_fp']} | neg={r_neg['failed_check']}")

    # TS03R Commit-and-Prove Receipt & Fraud Proof Adjudication Hardening Suite (C2, H2, H3, M1, V8D, V8F, V8G, V8H)
    seed32 = b"tokenscope-test-provider-seed-32"
    pub_hex = ed25519_public_key(seed32).hex()
    w_full = forward_with_witness_ts03(m, prompt + gen[:-1])
    honest_rcpt = issue_signed_receipt(
        seed32, w_comm.model_weight_digest, prompt, gen, w_full["logits_q14"], m.vocab_size, sampling_seed=0, timestamp_ms=1700000000000
    )
    assert tuple(honest_rcpt["eval_fp"]) == tuple(ver_rs["eval_fp"]), "Receipt eval_fp != TS03 proven eval_fp!"

    # 1. Honest receipt verifies & honest fraud adjudication does NOT convict
    rv_ok = verify_signed_receipt(honest_rcpt, prompt, w_comm.model_weight_digest, pub_hex)
    assert rv_ok["accepted"], rv_ok
    fp_ok = verify_fraud_proof_against_receipt(
        honest_rcpt, prompt, w_comm.model_weight_digest, pub_hex, ts03_bundle_bytes=bundle
    )
    assert not fp_ok["fraud_proven"] and fp_ok["reason"] == "receipt_consistent_with_verified_ts03_proof", fp_ok

    # 2. C2: Cheated receipt with same gen_tokens but shifted logits_q14 IS convicted by the real TS03 bundle!
    bad_logits = w_full["logits_q14"].copy()
    bad_logits[0, 0] += 1
    bad_fp_rcpt = issue_signed_receipt(
        seed32, w_comm.model_weight_digest, prompt, gen, bad_logits, m.vocab_size, sampling_seed=0, timestamp_ms=1700000000001
    )
    fp_convict_fp = verify_fraud_proof_against_receipt(
        bad_fp_rcpt, prompt, w_comm.model_weight_digest, pub_hex, ts03_bundle_bytes=bundle
    )
    assert fp_convict_fp["fraud_proven"] and fp_convict_fp["reason"] == "signed_eval_fp_contradicts_verified_ts03_proof", fp_convict_fp

    # 3. C2: Cheated receipt with wrong greedy gen_tokens IS convicted, while corrupted TS03 bundle is NOT trusted!
    bad_tok_rcpt = issue_signed_receipt(
        seed32, w_comm.model_weight_digest, prompt, [gen[0], (gen[1] + 1) % 32], w_full["logits_q14"], m.vocab_size, sampling_seed=0, timestamp_ms=1700000000002
    )
    fp_convict_tok = verify_fraud_proof_against_receipt(
        bad_tok_rcpt, prompt, w_comm.model_weight_digest, pub_hex, ts03_bundle_bytes=bundle
    )
    assert fp_convict_tok["fraud_proven"] and fp_convict_tok["reason"] == "signed_greedy_gen_tokens_contradict_verified_ts03_proof", fp_convict_tok
    fp_bad_bundle = verify_fraud_proof_against_receipt(
        bad_tok_rcpt, prompt, w_comm.model_weight_digest, pub_hex, ts03_bundle_bytes=bundle[:-1]
    )
    assert not fp_bad_bundle["fraud_proven"], fp_bad_bundle

    # 4. H2: Different-length receipt does NOT get falsely convicted
    w_short = forward_with_witness_ts03(m, prompt)
    short_rcpt = issue_signed_receipt(
        seed32, w_comm.model_weight_digest, prompt, [gen[0]], w_short["logits_q14"], m.vocab_size, sampling_seed=0, timestamp_ms=1700000000003
    )
    fp_len = verify_fraud_proof_against_receipt(
        short_rcpt, prompt, w_comm.model_weight_digest, pub_hex, ts03_bundle_bytes=bundle
    )
    assert not fp_len["fraud_proven"] and fp_len["reason"] == "completion_length_mismatch_cannot_adjudicate", fp_len

    # 5. V8H: Stochastic receipt (sampling_seed != 0) with different gen_tokens is NOT falsely convicted as greedy fraud
    stoch_rcpt = issue_signed_receipt(
        seed32, w_comm.model_weight_digest, prompt, [gen[0], (gen[1] + 1) % 32], w_full["logits_q14"], m.vocab_size, sampling_seed=42, timestamp_ms=1700000000004
    )
    fp_stoch = verify_fraud_proof_against_receipt(
        stoch_rcpt, prompt, w_comm.model_weight_digest, pub_hex, ts03_bundle_bytes=bundle
    )
    assert not fp_stoch["fraud_proven"] and fp_stoch["reason"] == "stochastic_sampling_tokens_differ_cannot_convict_greedy", fp_stoch

    # 6. M1 / V8G: Identity / small-order Ed25519 pubkey & nonce rejected
    ident_pk = (1).to_bytes(32, "little")
    assert not ed25519_verify(ident_pk, b"hello", ident_pk + bytes(32))

    # 7. V8D: Tampered JSON metadata (prompt_sha256, prompt_len, eval_fp_str) rejected
    for field, bad_val in [("prompt_sha256", "00" * 32), ("prompt_len", 999), ("eval_fp_str", ["0", "0"])]:
        rm = copy.deepcopy(honest_rcpt)
        rm[field] = bad_val
        assert not verify_signed_receipt(rm, prompt, w_comm.model_weight_digest, pub_hex)["accepted"], f"Accepted tampered {field}"

    # 8. V8F: sampling_seed / timestamp_ms mod 2^64 malleability rejected
    for field in ("sampling_seed", "timestamp_ms"):
        rm = copy.deepcopy(honest_rcpt)
        rm[field] = rm[field] + (1 << 64)
        assert not verify_signed_receipt(rm, prompt, w_comm.model_weight_digest, pub_hex)["accepted"], f"Accepted mod-2^64 {field}"

    print("  [OK] TS03R_receipt_and_fraud_hardening     | C2+H2+H3+M1+V8D+V8F+V8G+V8H ALL PASSED")

    # Extra M2 real-model regime tests (Python + Rust): non-pow2 GQA=3 + S=5, and forced exp_diff > 65535 clamping!
    m_gqa = ExactInt8CpuModel(n_layers=2, D=48, D_ffn=64, H=6, H_kv=2, vocab_size=32, seed=11)
    pr_g = [1, 4, 9, 2]
    g_g = []
    cur = list(pr_g)
    for _ in range(2):
        w = forward_with_witness_ts03(m_gqa, cur)
        nxt = int(np.argmax(w["logits_q14"][-1]))
        g_g.append(nxt)
        cur.append(nxt)
    wc_g = PublicWeightCommitment(m_gqa)
    p_g = prove_ts03_inference(m_gqa, wc_g, pr_g, g_g)
    b_g = serialize_ts03_bundle(p_g)
    r_g_py = verify_ts03_inference(p_g, expected_weight_digest=wc_g.model_weight_digest, expected_prompt_tokens=pr_g, expected_gen_tokens=g_g)
    r_g_rs = run_rust_verify(b_g, expected_digest=wc_g.model_weight_digest)
    assert r_g_py["accepted"] and r_g_rs["accepted"], f"GQA=3 S=5 failed: py={r_g_py} rs={r_g_rs}"
    print(f"PASS GQA=3 H=6 H_kv=2 S=5: Python={r_g_py['verify_ms']}ms | Rust={r_g_rs['rust_verify_ms']}ms | bundle={len(b_g)/1024:.1f}KB")

    m_cl = ExactInt8CpuModel(n_layers=2, D=16, D_ffn=32, H=2, H_kv=1, vocab_size=32, seed=7)
    m_cl.layers[0]["q_proj_mw"] = m_cl.layers[0]["q_proj_mw"] * 80
    m_cl.layers[0]["k_proj_mw"] = m_cl.layers[0]["k_proj_mw"] * 80
    pr_c = [3, 11, 5, 2]
    g_c = []
    cur = list(pr_c)
    for _ in range(2):
        w = forward_with_witness_ts03(m_cl, cur)
        nxt = int(np.argmax(w["logits_q14"][-1]))
        g_c.append(nxt)
        cur.append(nxt)
    wc_c = PublicWeightCommitment(m_cl)
    p_c = prove_ts03_inference(m_cl, wc_c, pr_c, g_c)
    b_c = serialize_ts03_bundle(p_c)
    r_c_py = verify_ts03_inference(p_c, expected_weight_digest=wc_c.model_weight_digest, expected_prompt_tokens=pr_c, expected_gen_tokens=g_c)
    r_c_rs = run_rust_verify(b_c, expected_digest=wc_c.model_weight_digest)
    assert r_c_py["accepted"] and r_c_rs["accepted"], f"Forced clamp S=5 failed: py={r_c_py} rs={r_c_rs}"
    print(f"PASS Forced exp_diff>65535 Clamp S=5: Python={r_c_py['verify_ms']}ms | Rust={r_c_rs['rust_verify_ms']}ms | bundle={len(b_c)/1024:.1f}KB")

    # Extra binary-only attacks on Rust parser (trailing byte, truncated bundle, flipped magic)
    for bname, bmod in [
        ("B01_trailing_byte", bundle + b"\x00"),
        ("B02_truncated_bundle", bundle[:-17]),
        ("B03_bad_magic", b"TS99B\x00\x00\x01" + bundle[8:]),
    ]:
        r_rs = run_rust_verify(bmod, expected_digest=w_comm.model_weight_digest)
        assert not r_rs["accepted"], f"RUST ACCEPTED BINARY ATTACK {bname}!"
        print(f"  [OK] {bname:38s} | rs={r_rs['failed_check']}")

    print(f"\nALL TS03 TESTS PASSED: 3/3 honest regimes + {passed_rejects}/{len(attacks)} dual (Python+Rust) attacks + 3/3 binary attacks rejected!")


if __name__ == "__main__":
    main()
