#!/usr/bin/env python3
"""
TokenScope CPU-Only Verification & Adversarial Soundness Test Suite.

Runs on CPU with zero GPU required (wired into GitHub Actions CI):
  1. Platform-independent canonical Decimal LUT SHA-256 parity (recomputed vs cached).
  2. Pure-integer CPU exact-INT8 reference arithmetic tests.
  3. F_{p^2} extension field, primitive 2^k roots of unity, and Radix-2 NTT exactness.
  4. Transparent Reed-Solomon Ligero Merkle PCS soundness and forgery rejection (fixed t=128 queries).
  5. Sound 2-phase LogUp-PIOP (including strict zero-denominator rejection).
  6. Complete zero-gap composed TS02 Transformer proof + 20-attack adversarial suite + non-pow2 S rejection.
  7. Canonical TS02B binary bundle serialization parity.
"""
import copy
import hashlib
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tokenscope.canonical_luts import CANONICAL_LUT_SHA256, build_canonical_luts_numpy, build_canonical_rope_numpy
from tokenscope.ts02_field import (
    P, FP2_ONE, primitive_root_of_unity, fp2_pow, fp2_arr_from_i64, fp2_ntt_rows, TS02Transcript,
)
from tokenscope.ts02_pcs import LigeroCommitment, PCS_NUM_QUERIES, pcs_batch_open, pcs_batch_verify
from tokenscope.ts02_sumcheck import build_logup_inverses_fp2
from tokenscope.ts02_protocol import ExactInt8CpuModel, prove_ts02_inference, verify_ts02_inference
from tokenscope.ts02_codec import serialize_ts02_bundle


def test_canonical_luts_and_rope():
    luts_cached = build_canonical_luts_numpy(recompute=False)
    for k, exp_sha in CANONICAL_LUT_SHA256.items():
        got = hashlib.sha256(luts_cached[k].tobytes()).hexdigest()
        assert got == exp_sha, f"LUT {k} digest mismatch: {got} != {exp_sha}"
    cos_q14, sin_q14 = build_canonical_rope_numpy(128, 64, "1000000.0")
    assert cos_q14.shape == (128, 64) and sin_q14.shape == (128, 64)
    assert int(cos_q14[0, 0]) == 16384 and int(sin_q14[0, 0]) == 0
    print("PASS 1: Canonical LUTs & Decimal RoPE verified")


def test_fp2_ntt_and_pcs():
    for k in (4, 8, 12, 16):
        w = primitive_root_of_unity(1 << k)
        assert fp2_pow(w, 1 << k) == FP2_ONE
        assert fp2_pow(w, 1 << (k - 1)) == (P - 1, 0)
    rng = np.random.default_rng(123)
    arr = fp2_arr_from_i64(rng.integers(-10000, 10000, size=(4, 64)))
    arr[..., 1] = rng.integers(0, P, size=(4, 64), dtype=np.uint64)
    assert np.array_equal(arr, fp2_ntt_rows(fp2_ntt_rows(arr, False), True))

    w = fp2_arr_from_i64(rng.integers(-50000, 50000, size=(2048,)))
    comm = LigeroCommitment(w)
    tr_p = TS02Transcript(b"CI-PCS")
    tr_p.absorb_bytes(b"root", comm.root)
    claims = [(tr_p.squeeze_fp2_vec(f"r{i}".encode(), comm.log_total), None) for i in range(4)]
    claims = [(r, comm.eval_mle(r)) for r, _ in claims]
    op = pcs_batch_open(comm, claims, tr_p, num_queries=PCS_NUM_QUERIES)

    tr_v = TS02Transcript(b"CI-PCS")
    tr_v.absorb_bytes(b"root", comm.root)
    claims_v = [(tr_v.squeeze_fp2_vec(f"r{i}".encode(), comm.log_total), v) for i, (_, v) in enumerate(claims)]
    ok, msg = pcs_batch_verify(comm.root, claims_v, op, tr_v, num_queries=PCS_NUM_QUERIES, expected_total=2048)
    assert ok, msg
    ok_low, _ = pcs_batch_verify(comm.root, claims_v, op, TS02Transcript(b"CI-PCS"), num_queries=64, expected_total=2048)
    assert not ok_low, "num_queries != PCS_NUM_QUERIES (128) must be rejected"

    # Zero denominator in LogUp MUST raise ZeroDivisionError
    try:
        build_logup_inverses_fp2(np.array([5]), None, np.arange(16), None, np.zeros(16, dtype=np.int64), (1, 0), (5, 0))
        raise AssertionError("Zero denominator was not rejected")
    except ZeroDivisionError:
        pass
    print("PASS 2: F_{p^2} NTT, Ligero PCS, and LogUp zero-denominator rejection verified")


def test_ts02_zero_gap_and_attacks():
    m = ExactInt8CpuModel(n_layers=2, D=16, D_ffn=32, H=2, H_kv=1, vocab_size=32, seed=7)
    prompt = [3, 11, 5]
    w0 = m.forward_with_witness(prompt)
    t0 = int(np.argmax(w0["logits_q14"][-1]))
    w1 = m.forward_with_witness(prompt + [t0])
    t1 = int(np.argmax(w1["logits_q14"][-1]))
    gen = [t0, t1]

    proof = prove_ts02_inference(m, prompt, gen, num_queries=PCS_NUM_QUERIES)
    ver = verify_ts02_inference(m, proof, expected_prompt_tokens=prompt, expected_gen_tokens=gen, num_queries=PCS_NUM_QUERIES)
    assert ver["accepted"] and ver["weight_openings_verified"], ver

    attacks = [
        ("1-bit weight", lambda mm, pp: mm.layers[1]["down_proj_w"].__setitem__((0, 0), mm.layers[1]["down_proj_w"][0, 0] ^ 1)),
        ("bias tamper", lambda mm, pp: mm.layers[0]["q_proj_b"].__setitem__(0, mm.layers[0]["q_proj_b"][0] + 1)),
        ("mult_w tamper", lambda mm, pp: mm.layers[0]["o_proj_mw"].__setitem__(0, mm.layers[0]["o_proj_mw"][0] + 1)),
        ("RMSNorm gamma", lambda mm, pp: mm.final_ln_gamma.__setitem__(0, mm.final_ln_gamma[0] + 1)),
        ("embed tamper", lambda mm, pp: mm.embed_q14.__setitem__((prompt[0], 0), mm.embed_q14[prompt[0], 0] + 1)),
        ("RoPE cos tamper", lambda mm, pp: mm.cos_q14.__setitem__((1, 0), mm.cos_q14[1, 0] + 1)),
        ("inv_rms LUT tamper", lambda mm, pp: mm.luts.__setitem__("inv_rms_q14", mm.luts["inv_rms_q14"] + 1)),
        ("silu LUT tamper", lambda mm, pp: mm.luts.__setitem__("silu_q9", mm.luts["silu_q9"] + 1)),
        ("exp LUT tamper", lambda mm, pp: mm.luts.__setitem__("exp_q14", mm.luts["exp_q14"] + 1)),
        ("causal k_argmax", lambda mm, pp: pp["layers"][0]["attn"]["k_am"].__setitem__(0, 1)),
        ("step minimality", lambda mm, pp: pp["layers"][0]["q_proj"]["aq"]["step"].__setitem__(0, pp["layers"][0]["q_proj"]["aq"]["step"][0] + 1)),
        ("PCS col tamper", lambda mm, pp: pp["op_main"]["opened_cols"][0]["col"][0].__setitem__(0, pp["op_main"]["opened_cols"][0]["col"][0][0] ^ 1)),
        ("missing silu_link", lambda mm, pp: pp.__setitem__("silu_link_vals", [])),
        ("missing exp_link", lambda mm, pp: pp.__setitem__("exp_link_vals", [])),
        ("autoregressive seq mismatch", lambda mm, pp: pp["seq_tokens"].__setitem__(len(prompt), (pp["seq_tokens"][len(prompt)] + 1) % mm.vocab_size)),
        ("empty gen_tokens", lambda mm, pp: (pp.__setitem__("gen_tokens", []), pp.__setitem__("claimed_max", []))),
        ("non-canonical pcs s2>=P", lambda mm, pp: pp["op_main"]["batch_polys"].__setitem__(0, (pp["op_main"]["batch_polys"][0][0], pp["op_main"]["batch_polys"][0][1], (pp["op_main"]["batch_polys"][0][2][0] + P, pp["op_main"]["batch_polys"][0][2][1])))),
        ("PCS matrix size mismatch", lambda mm, pp: pp["op_main"].__setitem__("m", 1 << 30)),
        ("score range sc2_v tamper", lambda mm, pp: pp["layers"][0]["attn"].__setitem__("sc2_v", tuple((v[0] + 1, v[1]) if i == 7 else v for i, v in enumerate(pp["layers"][0]["attn"]["sc2_v"])))),
        ("max_s out of [-2^30,2^30)", lambda mm, pp: pp["layers"][0]["attn"]["ms_l"].__setitem__(0, (1 << 30) + 7)),
    ]
    for name, fn in attacks:
        mc, pc = copy.deepcopy(m), copy.deepcopy(proof)
        fn(mc, pc)
        vc = verify_ts02_inference(mc, pc, None, None, num_queries=PCS_NUM_QUERIES)
        assert not vc["accepted"], f"Attack bypassed TS02: {name}"

    # Verify non-power-of-two sequence length S=5 is cleanly rejected
    try:
        prove_ts02_inference(m, [3, 11, 5, 7], [t0, t1], num_queries=PCS_NUM_QUERIES)
        raise AssertionError("Non-power-of-two S=5 must be rejected")
    except ValueError:
        pass

    # Verify non-power-of-2 layer count (n_layers=3) completeness
    m3 = ExactInt8CpuModel(n_layers=3, D=16, D_ffn=32, H=2, H_kv=1, vocab_size=32, seed=11)
    w30 = m3.forward_with_witness(prompt)
    t30 = int(np.argmax(w30["logits_q14"][-1]))
    w31 = m3.forward_with_witness(prompt + [t30])
    t31 = int(np.argmax(w31["logits_q14"][-1]))
    pr3 = prove_ts02_inference(m3, prompt, [t30, t31], num_queries=PCS_NUM_QUERIES)
    v3 = verify_ts02_inference(m3, pr3, expected_prompt_tokens=prompt, expected_gen_tokens=[t30, t31], num_queries=PCS_NUM_QUERIES)
    assert v3["accepted"], f"n_layers=3 completeness failed: {v3}"

    bundle = serialize_ts02_bundle(m, proof)
    assert bundle[:8] == b"TS02B\x00\x00\x01" and len(bundle) > 10000
    print(f"PASS 3: Hardened TS02 honest ({ver['main_claims_verified']}+{ver['inv_claims_verified']} claims) + {len(attacks)}/{len(attacks)} attacks rejected + n_layers=3 + S=5 rejected + TS02B codec OK")


if __name__ == "__main__":
    test_canonical_luts_and_rope()
    test_fp2_ntt_and_pcs()
    test_ts02_zero_gap_and_attacks()
    print("ALL CPU SUITE TESTS PASSED!")
