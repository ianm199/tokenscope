"""
Canonical little-endian binary codec for TokenScope TS02 verification bundles (`TS02B`).

Encodes a self-contained (PublicModelParams, TS02Proof) bundle verified natively by
`crates/tokenscope-core` (both native Rust CLI and browser WASM) with zero trusted
assumptions: Rust recomputes `model_digest` from the public parameters, verifies all
800+ composed F_{p^2} claims, opens every public weight/bias/scale/gamma/RoPE/LUT,
verifies all 3 Sound 2-Phase LogUp-PIOPs, and verifies both Ligero SHA-256 Merkle PCS
openings.
"""
import struct
import numpy as np

MAGIC_TS02B = b"TS02B\x00\x00\x01"


class _Writer:
    def __init__(self):
        self.chunks = []

    def raw(self, b: bytes):
        self.chunks.append(b)

    def u8(self, v: int):
        self.chunks.append(struct.pack("<B", int(v)))

    def u32(self, v: int):
        self.chunks.append(struct.pack("<I", int(v)))

    def i32(self, v: int):
        self.chunks.append(struct.pack("<i", int(v)))

    def i64(self, v: int):
        self.chunks.append(struct.pack("<q", int(v)))

    def fp2(self, pair):
        self.chunks.append(struct.pack("<QQ", int(pair[0]), int(pair[1])))

    def fp2_list(self, pairs):
        self.u32(len(pairs))
        for p in pairs:
            self.fp2(p)

    def i32_list(self, vals):
        self.u32(len(vals))
        if len(vals) > 0:
            self.raw(np.asarray(vals, dtype="<i4").tobytes())

    def i64_list(self, vals):
        self.u32(len(vals))
        if len(vals) > 0:
            self.raw(np.asarray(vals, dtype="<i8").tobytes())

    def i8_arr(self, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype="<i1")
        self.u32(a.size)
        self.raw(a.tobytes())

    def i32_arr(self, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype="<i4")
        self.u32(a.size)
        self.raw(a.tobytes())

    def polys(self, poly_list):
        self.u32(len(poly_list))
        for rnd in poly_list:
            self.fp2_list(rnd)

    def to_bytes(self) -> bytes:
        return b"".join(self.chunks)


def _write_aq(w: _Writer, aq: dict):
    w.fp2_list(aq["aq_vals"])
    w.polys(aq["aq_zc"]["polys"])
    w.fp2_list(aq["aq_zc"]["fins"])
    w.polys(aq["sgn_zc"]["polys"])
    w.fp2_list(aq["sgn_zc"]["fins"])
    w.i32_list(aq["imax"])
    w.i32_list(aq["hmax"])
    w.i32_list(aq["step"])


def _write_lin(w: _Writer, lin: dict):
    mm = lin["mm"]
    w.fp2(mm["claimed_y"])
    w.polys(mm["polys"])
    w.fp2(mm["v_x"])
    w.fp2(mm["v_w"])

    sb = lin["sb"]
    w.polys(sb["polys"])
    w.fp2_list(sb["fins"])

    w.fp2_list(lin["rc_vals"])
    if lin["aq"] is not None:
        w.u8(1)
        _write_aq(w, lin["aq"])
    else:
        w.u8(0)


def _write_rmsnorm(w: _Writer, rm: dict):
    w.fp2_list(rm["sh_vals"])
    w.fp2(rm["sq_sum"])
    w.polys(rm["sq_polys"])
    w.fp2_list(rm["sq_fins"])
    w.i64_list(rm["sum_sq_l"])
    w.i64_list(rm["inv_rms_l"])
    w.polys(rm["zc_n"]["polys"])
    w.fp2_list(rm["zc_n"]["fins"])
    w.polys(rm["zc_g"]["polys"])
    w.fp2_list(rm["zc_g"]["fins"])
    w.fp2_list(rm["rc_vals"])


def _write_rope(w: _Writer, rp: dict):
    w.fp2_list(rp["swp_v"])
    w.polys(rp["zc_polys"])
    w.fp2_list(rp["zc_fins"])
    w.fp2_list(rp["rc_v"])


def _write_attn(w: _Writer, at: dict):
    _write_aq(w, at["qaq"])
    _write_aq(w, at["kaq"])
    w.fp2(at["qk_sum"])
    w.polys(at["qk_polys"])
    w.fp2_list(at["qk_fins"])
    w.polys(at["sc1_polys"])
    w.fp2_list(at["sc1_fins"])
    w.fp2_list(at["sc2_v"])
    w.polys(at["cm_polys"])
    w.fp2_list(at["cm_fins"])
    w.i32_list(at["k_am"])
    w.i32_list(at["ms_l"])
    w.fp2(at["den_sum"])
    w.polys(at["den_polys"])
    w.fp2(at["v_ew_den"])
    w.fp2(at["pv_sum"])
    w.polys(at["pv_polys"])
    w.fp2_list(at["pv_fins"])
    w.polys(at["div_zc"]["polys"])
    w.fp2_list(at["div_zc"]["fins"])
    w.polys(at["sgn_a_zc"]["polys"])
    w.fp2_list(at["sgn_a_zc"]["fins"])
    w.fp2_list(at["rb_vals"])


def _write_logup(w: _Writer, lu: dict):
    w.fp2(lu["sum"])
    w.polys(lu["polys_sw"])
    w.fp2(lu["v_hw_s"])
    w.polys(lu["polys_st"])
    w.fp2(lu["v_ht_s"])
    w.polys(lu["polys_zw"])
    w.fp2_list(lu["fin_zw"])
    w.polys(lu["polys_zt"])
    w.fp2_list(lu["fin_zt"])


def _write_pcs(w: _Writer, op: dict):
    w.u32(op["m"])
    w.u32(op["n"])
    w.u32(op["blowup"])
    w.u32(len(op["batch_polys"]))
    for s0, s1, s2 in op["batch_polys"]:
        w.fp2(s0)
        w.fp2(s1)
        w.fp2(s2)
    w.fp2(op["w_star"])
    w.fp2(op["g_star"])
    w.fp2_list(op["w_prox"])
    w.fp2_list(op["w_eval"])
    w.u32(len(op["opened_cols"]))
    for c in op["opened_cols"]:
        w.u32(c["idx"])
        w.fp2_list(c["col"])
        w.u32(len(c["path"]))
        for h_hex in c["path"]:
            b = bytes.fromhex(h_hex)
            assert len(b) == 32
            w.raw(b)


def serialize_ts02_bundle(model, proof: dict) -> bytes:
    """Serialize (PublicModelParams, TS02Proof) into canonical little-endian TS02B bytes."""
    w = _Writer()
    w.raw(MAGIC_TS02B)

    # Section 1: Public Model Parameters (for digest recomputation + direct weight openings)
    rp = min(1024, int(model.cos_q14.shape[0]))
    w.u32(model.n_layers)
    w.u32(model.D)
    w.u32(model.D_ffn)
    w.u32(model.H)
    w.u32(model.H_kv)
    w.u32(model.vocab_size)
    w.u32(rp)
    w.i32_arr(model.cos_q14[:rp])
    w.i32_arr(model.sin_q14[:rp])
    w.i32_arr(model.embed_q14)

    for ld in model.layers:
        w.i32_arr(ld["in_ln_gamma"])
        w.i32_arr(ld["post_ln_gamma"])
        for p in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            w.i8_arr(ld[f"{p}_w"])
            w.i32_arr(ld[f"{p}_mw"])
            if ld[f"{p}_b"] is not None:
                w.u8(1)
                w.i32_arr(ld[f"{p}_b"])
            else:
                w.u8(0)
    w.i32_arr(model.final_ln_gamma)
    w.i8_arr(model.lm_head_w)
    w.i32_arr(model.lm_head_mw)

    # Section 2: TS02 Proof Payload
    digest_bytes = bytes.fromhex(proof["model_digest"])
    assert len(digest_bytes) == 32
    w.raw(digest_bytes)
    w.u32(proof["prompt_len"])
    w.i32_list(proof["seq_tokens"])
    w.i32_list(proof["gen_tokens"])
    w.i32_list(proof["claimed_max"])

    root_main = bytes.fromhex(proof["root_main"])
    root_inv = bytes.fromhex(proof["root_inv"])
    assert len(root_main) == 32 and len(root_inv) == 32
    w.raw(root_main)
    w.raw(root_inv)
    w.fp2(proof["emb_eval"])

    assert len(proof["layers"]) == model.n_layers
    for lp in proof["layers"]:
        _write_rmsnorm(w, lp["in_norm"])
        _write_lin(w, lp["q_proj"])
        _write_lin(w, lp["k_proj"])
        _write_lin(w, lp["v_proj"])
        _write_rope(w, lp["q_rope"])
        _write_rope(w, lp["k_rope"])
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

    _write_pcs(w, proof["op_main"])
    _write_pcs(w, proof["op_inv"])

    return w.to_bytes()
