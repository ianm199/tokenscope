"""
Canonical little-endian binary codec for TokenScope TS03 zero-weight proof bundles (`TS03B`).

Unlike `TS02B`, a `TS03B` bundle contains ZERO bytes of model parameters:
  - Compact 32-byte architecture header (`n_layers, D, D_ffn, H, H_kv, vocab_size, rope_max_pos, bias_mask`)
  - 32-byte offline pre-committed BaseFold weight root (`weight_root`) + 32-byte `model_weight_digest`
  - Public prompt/output tokens, claimed argmax logits, witness roots (`root_main`, `root_inv`)
  - All layer Sumcheck / LogUp transcripts
  - Three BaseFold polylog PCS openings (`op_main`, `op_inv`, `op_wgt`) with deduplicated Merkle multi-proofs
"""
import struct
from tokenscope.ts02_codec import (
    _Writer,
    _write_aq,
    _write_lin,
    _write_rmsnorm,
    _write_attn,
    _write_logup,
)

MAGIC_TS03B = b"TS03B\x00\x00\x01"


def _write_rope_ts03(w: _Writer, rp: dict):
    w.fp2_list(rp["swp_v"])
    w.polys(rp["zc_polys"])
    w.fp2_list(rp["zc_fins"])
    w.fp2(rp["cos_eval"])
    w.fp2(rp["sin_eval"])
    w.fp2_list(rp["rc_v"])


def _write_basefold(w: _Writer, op: dict):
    w.u32(op["log_n"])
    w.u32(op["blowup"])
    w.u32(op["fold_log"])
    w.u32(op["stop_log"])
    w.u32(len(op["sumcheck_polys"]))
    for s0, s1, s2 in op["sumcheck_polys"]:
        w.fp2(s0)
        w.fp2(s1)
        w.fp2(s2)
    w.u32(len(op["layer_roots"]))
    for r_hex in op["layer_roots"]:
        b = bytes.fromhex(r_hex)
        assert len(b) == 32
        w.raw(b)
    w.fp2_list(op["final_coeffs"])
    w.u32(len(op["layer_openings"]))
    for lo in op["layer_openings"]:
        w.u32(len(lo["cosets"]))
        for coset in lo["cosets"]:
            # Fixed coset width k = 1 << fold_log; encode directly without per-coset len prefix
            for pair in coset:
                w.fp2(pair)
        w.u32(len(lo["aux_hashes"]))
        for h_hex in lo["aux_hashes"]:
            b = bytes.fromhex(h_hex)
            assert len(b) == 32
            w.raw(b)


def serialize_ts03_bundle(proof: dict) -> bytes:
    """Serialize a TS03Proof into canonical little-endian TS03B bytes with ZERO bundled weights."""
    w = _Writer()
    w.raw(MAGIC_TS03B)

    # Compact 32-byte architecture header (0 bytes of model weights!)
    arch = proof["arch"]
    w.u32(arch["n_layers"])
    w.u32(arch["D"])
    w.u32(arch["D_ffn"])
    w.u32(arch["H"])
    w.u32(arch["H_kv"])
    w.u32(arch["vocab_size"])
    w.u32(arch["rope_max_pos"])
    w.u32(arch["bias_mask"])

    weight_root = bytes.fromhex(proof["weight_root"])
    weight_digest = bytes.fromhex(proof["model_weight_digest"])
    assert len(weight_root) == 32 and len(weight_digest) == 32
    w.raw(weight_root)
    w.raw(weight_digest)

    w.u32(proof["prompt_len"])
    w.i32_list(proof["seq_tokens"])
    w.i32_list(proof["gen_tokens"])
    w.i32_list(proof["claimed_max"])

    root_main = bytes.fromhex(proof["root_main"])
    root_inv = bytes.fromhex(proof["root_inv"])
    assert len(root_main) == 32 and len(root_inv) == 32
    w.raw(root_main)
    w.raw(root_inv)

    w.fp2_list(proof["emb_row_evals"])

    assert len(proof["layers"]) == int(arch["n_layers"])
    for lp in proof["layers"]:
        _write_rmsnorm(w, lp["in_norm"])
        _write_lin(w, lp["q_proj"])
        _write_lin(w, lp["k_proj"])
        _write_lin(w, lp["v_proj"])
        _write_rope_ts03(w, lp["q_rope"])
        _write_rope_ts03(w, lp["k_rope"])
        _write_attn(w, lp["attn"])
        _write_lin(w, lp["o_proj"])
        w.fp2_list(lp["res1_vals"])
        _write_rmsnorm(w, lp["post_norm"])
        _write_lin(w, lp["gate_proj"])
        _write_lin(w, lp["up_proj"])
        w.fp2_list(lp["gl_vals"])
        w.polys(lp["swiglu_zc"]["polys"])
        w.fp2_list(lp["swiglu_zc"]["fins"])
        w.fp2_list(lp["swc_vals"])
        _write_lin(w, lp["down_proj"])
        w.fp2_list(lp["res2_vals"])

    _write_rmsnorm(w, proof["final_norm"])
    _write_lin(w, proof["lm_head"])

    am = proof["argmax"]
    w.fp2(am["v_am_hi"])
    w.fp2(am["v_am_hic"])
    w.fp2(am["v_am_lo"])
    w.fp2_list(am["am_logit_rows"])

    w.u32(len(proof["silu_link_vals"]))
    for vi, vv in proof["silu_link_vals"]:
        w.fp2(vi)
        w.fp2(vv)
    w.u32(len(proof["exp_link_vals"]))
    for vi, vv in proof["exp_link_vals"]:
        w.fp2(vi)
        w.fp2(vv)

    _write_logup(w, proof["lu_u16"])
    _write_logup(w, proof["lu_silu"])
    _write_logup(w, proof["lu_exp"])

    _write_basefold(w, proof["op_main"])
    _write_basefold(w, proof["op_inv"])
    _write_basefold(w, proof["op_wgt"])
    return w.to_bytes()
