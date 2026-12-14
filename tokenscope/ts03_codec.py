"""
Canonical little-endian binary codec (serializer + deserializer) for TokenScope TS03
zero-weight proof bundles (`TS03B`).
Supports GKR-LogUp (zero W_inv), virtual _c complements, general GQA, clamping gadgets,
arbitrary S, and embedded commit-and-prove `eval_fp` binding.
"""
import struct
from tokenscope.ts02_codec import (
    _Writer,
    _write_aq,
    _write_lin,
    _write_rmsnorm,
)

MAGIC_TS03B = b"TS03B\x00\x00\x01"


class _Reader:
    def __init__(self, data: bytes):
        self.buf = memoryview(data)
        self.pos = 0

    def rem(self) -> int:
        return len(self.buf) - self.pos

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.buf):
            raise ValueError("unexpected EOF in TS03B bundle")
        out = bytes(self.buf[self.pos : self.pos + n])
        self.pos += n
        return out

    def u8(self) -> int:
        return struct.unpack("<B", self.take(1))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def fp2(self) -> tuple:
        return struct.unpack("<QQ", self.take(16))

    def fp2_list(self) -> list:
        n = self.u32()
        return [self.fp2() for _ in range(n)]

    def i32_list(self) -> list:
        n = self.u32()
        if n == 0:
            return []
        return list(struct.unpack(f"<{n}i", self.take(4 * n)))

    def i64_list(self) -> list:
        n = self.u32()
        if n == 0:
            return []
        return list(struct.unpack(f"<{n}q", self.take(8 * n)))

    def polys(self) -> list:
        n = self.u32()
        return [self.fp2_list() for _ in range(n)]


def _write_rope_ts03(w: _Writer, rp: dict):
    w.fp2_list(rp["swp_v"])
    w.polys(rp["zc_polys"])
    w.fp2_list(rp["zc_fins"])
    w.fp2(rp["cos_eval"])
    w.fp2(rp["sin_eval"])


def _read_rope_ts03(r: _Reader) -> dict:
    return {
        "swp_v": r.fp2_list(),
        "zc_polys": r.polys(),
        "zc_fins": r.fp2_list(),
        "cos_eval": r.fp2(),
        "sin_eval": r.fp2(),
    }


def _read_aq(r: _Reader) -> dict:
    return {
        "aq_vals": r.fp2_list(),
        "aq_zc": {"polys": r.polys(), "fins": r.fp2_list()},
        "sgn_zc": {"polys": r.polys(), "fins": r.fp2_list()},
        "imax": r.i32_list(),
        "hmax": r.i32_list(),
        "step": r.i32_list(),
    }


def _read_lin(r: _Reader) -> dict:
    mm = {
        "claimed_y": r.fp2(),
        "polys": r.polys(),
        "v_x": r.fp2(),
        "v_w": r.fp2(),
    }
    sb = {"polys": r.polys(), "fins": r.fp2_list()}
    rc_vals = r.fp2_list()
    has_aq = r.u8()
    if has_aq not in (0, 1):
        raise ValueError("invalid has_aq flag")
    aq = _read_aq(r) if has_aq == 1 else None
    return {"mm": mm, "sb": sb, "rc_vals": rc_vals, "aq": aq}


def _read_rmsnorm(r: _Reader) -> dict:
    return {
        "sh_vals": r.fp2_list(),
        "sq_sum": r.fp2(),
        "sq_polys": r.polys(),
        "sq_fins": r.fp2_list(),
        "sum_sq_l": r.i64_list(),
        "inv_rms_l": r.i64_list(),
        "zc_n": {"polys": r.polys(), "fins": r.fp2_list()},
        "zc_g": {"polys": r.polys(), "fins": r.fp2_list()},
        "rc_vals": r.fp2_list(),
    }


def _write_attn_ts03(w: _Writer, at: dict):
    _write_aq(w, at["qaq"])
    _write_aq(w, at["kaq"])
    w.fp2(at["qk_sum"])
    w.polys(at["qk_polys"])
    w.fp2_list(at["qk_fins"])
    w.fp2_list(at["qk_q_heads"])
    w.polys(at["sc1_polys"])
    w.fp2_list(at["sc1_fins"])
    w.fp2_list(at["sc1_kst_kv"])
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
    w.fp2_list(at["pv_p_heads"])
    w.polys(at["div_zc"]["polys"])
    w.fp2_list(at["div_zc"]["fins"])
    w.polys(at["sgn_a_zc"]["polys"])
    w.fp2_list(at["sgn_a_zc"]["fins"])
    w.fp2_list(at["rb_vals"])


def _read_attn_ts03(r: _Reader) -> dict:
    return {
        "qaq": _read_aq(r),
        "kaq": _read_aq(r),
        "qk_sum": r.fp2(),
        "qk_polys": r.polys(),
        "qk_fins": r.fp2_list(),
        "qk_q_heads": r.fp2_list(),
        "sc1_polys": r.polys(),
        "sc1_fins": r.fp2_list(),
        "sc1_kst_kv": r.fp2_list(),
        "sc2_v": r.fp2_list(),
        "cm_polys": r.polys(),
        "cm_fins": r.fp2_list(),
        "k_am": r.i32_list(),
        "ms_l": r.i32_list(),
        "den_sum": r.fp2(),
        "den_polys": r.polys(),
        "v_ew_den": r.fp2(),
        "pv_sum": r.fp2(),
        "pv_polys": r.polys(),
        "pv_fins": r.fp2_list(),
        "pv_p_heads": r.fp2_list(),
        "div_zc": {"polys": r.polys(), "fins": r.fp2_list()},
        "sgn_a_zc": {"polys": r.polys(), "fins": r.fp2_list()},
        "rb_vals": r.fp2_list(),
    }


def _write_gkr_tree(w: _Writer, tree: dict):
    w.fp2(tree["p_root"])
    w.fp2(tree["q_root"])
    w.u32(len(tree["layers"]))
    for lp in tree["layers"]:
        w.polys(lp["polys"])
        w.fp2_list(lp["fins"])


def _read_gkr_tree(r: _Reader) -> dict:
    p_root = r.fp2()
    q_root = r.fp2()
    n_layers = r.u32()
    layers = [{"polys": r.polys(), "fins": r.fp2_list()} for _ in range(n_layers)]
    return {"p_root": p_root, "q_root": q_root, "layers": layers}


def _write_gkr_logup(w: _Writer, lu: dict):
    _write_gkr_tree(w, lu["tree_w"])
    _write_gkr_tree(w, lu["tree_t"])
    w.fp2_list(lu["leaf_q_evals"])


def _read_gkr_logup(r: _Reader) -> dict:
    return {
        "tree_w": _read_gkr_tree(r),
        "tree_t": _read_gkr_tree(r),
        "leaf_q_evals": r.fp2_list(),
    }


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
        if len(b) != 32:
            raise ValueError("invalid layer_root length")
        w.raw(b)
    w.fp2_list(op["final_coeffs"])
    w.u32(len(op["layer_openings"]))
    for lo in op["layer_openings"]:
        w.u32(len(lo["cosets"]))
        for coset in lo["cosets"]:
            for pair in coset:
                w.fp2(pair)
        w.u32(len(lo["aux_hashes"]))
        for h_hex in lo["aux_hashes"]:
            b = bytes.fromhex(h_hex)
            if len(b) != 32:
                raise ValueError("invalid aux_hash length")
            w.raw(b)


def _read_basefold(r: _Reader) -> dict:
    log_n = r.u32()
    blowup = r.u32()
    fold_log = r.u32()
    stop_log = r.u32()
    if fold_log > 6:
        raise ValueError("invalid fold_log in BaseFold opening")
    coset_width = 1 << fold_log
    n_sc = r.u32()
    sumcheck_polys = [(r.fp2(), r.fp2(), r.fp2()) for _ in range(n_sc)]
    n_roots = r.u32()
    layer_roots = [r.take(32).hex() for _ in range(n_roots)]
    final_coeffs = r.fp2_list()
    n_lo = r.u32()
    layer_openings = []
    for _ in range(n_lo):
        n_cosets = r.u32()
        cosets = [[r.fp2() for _ in range(coset_width)] for _ in range(n_cosets)]
        n_aux = r.u32()
        aux_hashes = [r.take(32).hex() for _ in range(n_aux)]
        layer_openings.append({"cosets": cosets, "aux_hashes": aux_hashes})
    return {
        "log_n": log_n,
        "blowup": blowup,
        "fold_log": fold_log,
        "stop_log": stop_log,
        "sumcheck_polys": sumcheck_polys,
        "layer_roots": layer_roots,
        "final_coeffs": final_coeffs,
        "layer_openings": layer_openings,
    }


def serialize_ts03_bundle(proof: dict) -> bytes:
    """Serialize a TS03Proof into canonical little-endian TS03B bytes with ZERO bundled weights."""
    w = _Writer()
    w.raw(MAGIC_TS03B)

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
    if len(weight_root) != 32 or len(weight_digest) != 32:
        raise ValueError("weight_root and model_weight_digest must be 32 bytes")
    w.raw(weight_root)
    w.raw(weight_digest)

    w.u32(proof["prompt_len"])
    w.i32_list(proof["seq_tokens"])
    w.i32_list(proof["gen_tokens"])
    w.i32_list(proof["claimed_max"])

    root_main = bytes.fromhex(proof["root_main"])
    if len(root_main) != 32:
        raise ValueError("root_main must be 32 bytes")
    w.raw(root_main)

    w.fp2_list(proof["emb_row_evals"])

    if len(proof["layers"]) != int(arch["n_layers"]):
        raise ValueError("layer count mismatch")
    for lp in proof["layers"]:
        _write_rmsnorm(w, lp["in_norm"])
        _write_lin(w, lp["q_proj"])
        _write_lin(w, lp["k_proj"])
        _write_lin(w, lp["v_proj"])
        _write_rope_ts03(w, lp["q_rope"])
        _write_rope_ts03(w, lp["k_rope"])
        _write_attn_ts03(w, lp["attn"])
        _write_lin(w, lp["o_proj"])
        w.fp2_list(lp["res1_vals"])
        _write_rmsnorm(w, lp["post_norm"])
        _write_lin(w, lp["gate_proj"])
        _write_lin(w, lp["up_proj"])
        w.fp2_list(lp["gl_vals"])
        w.polys(lp["swiglu_zc"]["polys"])
        w.fp2_list(lp["swiglu_zc"]["fins"])
        _write_lin(w, lp["down_proj"])
        w.fp2_list(lp["res2_vals"])

    _write_rmsnorm(w, proof["final_norm"])
    _write_lin(w, proof["lm_head"])

    am = proof["argmax"]
    w.fp2(am["v_am_hi"])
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

    _write_gkr_logup(w, proof["lu_u16"])
    _write_gkr_logup(w, proof["lu_u16_c"])
    _write_gkr_logup(w, proof["lu_silu"])
    _write_gkr_logup(w, proof["lu_exp"])

    w.fp2(proof["eval_fp"])

    _write_basefold(w, proof["op_main"])
    _write_basefold(w, proof["op_wgt"])
    return w.to_bytes()


def deserialize_ts03_bundle(data: bytes) -> dict:
    """Deserialize canonical TS03B bytes back into a proof dict for Python verification."""
    r = _Reader(data)
    if r.take(8) != MAGIC_TS03B:
        raise ValueError("invalid TS03B magic header")

    arch = {
        "n_layers": r.u32(),
        "D": r.u32(),
        "D_ffn": r.u32(),
        "H": r.u32(),
        "H_kv": r.u32(),
        "vocab_size": r.u32(),
        "rope_max_pos": r.u32(),
        "bias_mask": r.u32(),
    }
    if arch["n_layers"] == 0 or arch["n_layers"] > 256:
        raise ValueError("invalid n_layers in TS03B header")

    weight_root = r.take(32).hex()
    model_weight_digest = r.take(32).hex()

    prompt_len = r.u32()
    seq_tokens = r.i32_list()
    gen_tokens = r.i32_list()
    claimed_max = r.i32_list()
    root_main = r.take(32).hex()

    emb_row_evals = r.fp2_list()

    layers = []
    for _ in range(arch["n_layers"]):
        lp = {
            "in_norm": _read_rmsnorm(r),
            "q_proj": _read_lin(r),
            "k_proj": _read_lin(r),
            "v_proj": _read_lin(r),
            "q_rope": _read_rope_ts03(r),
            "k_rope": _read_rope_ts03(r),
            "attn": _read_attn_ts03(r),
            "o_proj": _read_lin(r),
            "res1_vals": r.fp2_list(),
            "post_norm": _read_rmsnorm(r),
            "gate_proj": _read_lin(r),
            "up_proj": _read_lin(r),
            "gl_vals": r.fp2_list(),
            "swiglu_zc": {"polys": r.polys(), "fins": r.fp2_list()},
            "down_proj": _read_lin(r),
            "res2_vals": r.fp2_list(),
        }
        layers.append(lp)

    final_norm = _read_rmsnorm(r)
    lm_head = _read_lin(r)
    argmax = {
        "v_am_hi": r.fp2(),
        "v_am_lo": r.fp2(),
        "am_logit_rows": r.fp2_list(),
    }

    n_sil = r.u32()
    silu_link_vals = [(r.fp2(), r.fp2()) for _ in range(n_sil)]
    n_exl = r.u32()
    exp_link_vals = [(r.fp2(), r.fp2()) for _ in range(n_exl)]

    lu_u16 = _read_gkr_logup(r)
    lu_u16_c = _read_gkr_logup(r)
    lu_silu = _read_gkr_logup(r)
    lu_exp = _read_gkr_logup(r)

    eval_fp = r.fp2()

    op_main = _read_basefold(r)
    op_wgt = _read_basefold(r)
    if r.rem() != 0:
        raise ValueError(f"trailing {r.rem()} bytes in TS03B bundle")

    return {
        "spec_version": "TS03",
        "arch": arch,
        "weight_root": weight_root,
        "model_weight_digest": model_weight_digest,
        "prompt_len": prompt_len,
        "seq_tokens": seq_tokens,
        "gen_tokens": gen_tokens,
        "claimed_max": claimed_max,
        "root_main": root_main,
        "emb_row_evals": emb_row_evals,
        "layers": layers,
        "final_norm": final_norm,
        "lm_head": lm_head,
        "argmax": argmax,
        "silu_link_vals": silu_link_vals,
        "exp_link_vals": exp_link_vals,
        "lu_u16": lu_u16,
        "lu_u16_c": lu_u16_c,
        "lu_silu": lu_silu,
        "lu_exp": lu_exp,
        "eval_fp": eval_fp,
        "op_main": op_main,
        "op_wgt": op_wgt,
    }
