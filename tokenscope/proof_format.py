"""
TokenScope Binary Proof Format (TS01 — Experimental Uncomposed Sumcheck/LogUp Prototype).

Strict zero-pickle, zero-compression-dependency little-endian wire format.
Rejects non-canonical field elements (>= 2^61 - 1), malformed headers, unknown LogUp modes,
duplicate sparse indices, and trailing bytes without relying on Python assertions.
"""
import json
import struct
import numpy as np

MAGIC = b"TS01"
P = (1 << 61) - 1
LUT_SIZE = 65536


def _chk_m61(val: int, name: str) -> int:
    if val >= P:
        raise ValueError(f"Non-canonical M61 field element in {name}: {val} >= P")
    return val


def _json_no_dup_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON header key: {k}")
        out[k] = v
    return out


def pack_sumcheck(sc: dict) -> bytes:
    polys = sc["polys"]
    buf = [struct.pack("<QQQH", sc["claimed_eval"], sc["fu"], sc["fv"], len(polys))]
    for s0, s1, s2 in polys:
        buf.append(struct.pack("<QQQ", s0, s1, s2))
    return b"".join(buf)


def unpack_sumcheck(mv: memoryview, off: int):
    if off + 26 > len(mv):
        raise ValueError("Truncated Sumcheck header")
    claimed_eval, fu, fv, n_rnd = struct.unpack_from("<QQQH", mv, off)
    _chk_m61(claimed_eval, "sc.claimed_eval")
    _chk_m61(fu, "sc.fu")
    _chk_m61(fv, "sc.fv")
    off += 26
    if off + n_rnd * 24 > len(mv):
        raise ValueError("Truncated Sumcheck rounds")
    polys = []
    for _ in range(n_rnd):
        s0, s1, s2 = struct.unpack_from("<QQQ", mv, off)
        _chk_m61(s0, "sc.s0")
        _chk_m61(s1, "sc.s1")
        _chk_m61(s2, "sc.s2")
        off += 24
        polys.append((s0, s1, s2))
    return {"claimed_eval": claimed_eval, "fu": fu, "fv": fv, "polys": polys}, off


def pack_scale_bind(sb: dict) -> bytes:
    return struct.pack("<QQQQ", sb["num_eval"], sb["q_eval"], sb["rhi_eval"], sb["rlo_eval"])


def unpack_scale_bind(mv: memoryview, off: int):
    if off + 32 > len(mv):
        raise ValueError("Truncated Scale-Bind")
    num_e, q_e, rhi_e, rlo_e = struct.unpack_from("<QQQQ", mv, off)
    _chk_m61(num_e, "sb.num_eval")
    _chk_m61(q_e, "sb.q_eval")
    _chk_m61(rhi_e, "sb.rhi_eval")
    _chk_m61(rlo_e, "sb.rlo_eval")
    return {"num_eval": num_e, "q_eval": q_e, "rhi_eval": rhi_e, "rlo_eval": rlo_e}, off + 32


def pack_logup(lu: dict) -> bytes:
    nz_idx = np.asarray(lu["nz_idx"], dtype="<u2")
    nz_cnt = np.asarray(lu["nz_cnt"], dtype="<u4")
    if nz_idx.size >= 40000:
        dense = np.zeros(LUT_SIZE, dtype="<u4")
        dense[nz_idx] = nz_cnt
        return struct.pack("<QQB", lu["lhs"], lu["rhs"], 1) + dense.tobytes()
    return struct.pack("<QQBI", lu["lhs"], lu["rhs"], 0, int(nz_idx.size)) + nz_idx.tobytes() + nz_cnt.tobytes()


def unpack_logup(mv: memoryview, off: int):
    if off + 17 > len(mv):
        raise ValueError("Truncated LogUp header")
    lhs, rhs, mode = struct.unpack_from("<QQB", mv, off)
    _chk_m61(lhs, "lu.lhs")
    _chk_m61(rhs, "lu.rhs")
    off += 17
    if mode == 1:
        need = LUT_SIZE * 4
        if off + need > len(mv):
            raise ValueError("Truncated dense LogUp table")
        dense = np.frombuffer(mv[off : off + need], dtype="<u4").copy()
        off += need
        nz_idx = np.nonzero(dense)[0].astype(np.uint16)
        nz_cnt = dense[nz_idx].astype(np.uint32)
    elif mode == 0:
        if off + 4 > len(mv):
            raise ValueError("Truncated sparse LogUp count")
        n_nz = struct.unpack_from("<I", mv, off)[0]
        off += 4
        if n_nz > LUT_SIZE:
            raise ValueError(f"Sparse LogUp count {n_nz} exceeds {LUT_SIZE}")
        idx_b = n_nz * 2
        cnt_b = n_nz * 4
        if off + idx_b + cnt_b > len(mv):
            raise ValueError("Truncated sparse LogUp payload")
        nz_idx = np.frombuffer(mv[off : off + idx_b], dtype="<u2").copy()
        off += idx_b
        nz_cnt = np.frombuffer(mv[off : off + cnt_b], dtype="<u4").copy()
        off += cnt_b
        if nz_idx.size > 0 and np.unique(nz_idx).size != nz_idx.size:
            raise ValueError("Duplicate indices in sparse LogUp table")
    else:
        raise ValueError(f"Unsupported LogUp encoding mode: {mode}")
    return {"lhs": lhs, "rhs": rhs, "nz_idx": nz_idx, "nz_cnt": nz_cnt}, off


def serialize_proof(proof: dict) -> bytes:
    hdr = json.dumps({
        "model_id": proof["model_id"],
        "model_digest": proof["model_digest"],
        "n_layers": proof["n_layers"],
        "hidden_size": proof["hidden_size"],
        "intermediate_size": proof["intermediate_size"],
        "num_heads": proof["num_heads"],
        "num_kv_heads": proof["num_kv_heads"],
        "vocab_size": proof["vocab_size"],
        "prompt_len": proof["prompt_len"],
        "seq_tokens": proof["seq_tokens"],
        "gen_tokens": proof["gen_tokens"],
        "claimed_max_logits": proof["claimed_max_logits"],
    }, separators=(",", ":")).encode("utf-8")

    chunks = [MAGIC, struct.pack("<I", len(hdr)), hdr]
    chunks.append(struct.pack("<Q", proof["embed_eval"]))

    for lp in proof["layers"]:
        chunks.append(struct.pack("<QQQQ", lp["res_in_eval"], lp["o_eval"], lp["down_eval"], lp["res_out_eval"]))
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            chunks.append(pack_sumcheck(lp["linears"][pname]))
            chunks.append(pack_scale_bind(lp["scale_binds"][pname]))
        chunks.append(pack_sumcheck(lp["attn_qk"]))
        chunks.append(pack_sumcheck(lp["attn_pv_hi"]))
        chunks.append(pack_sumcheck(lp["attn_pv_lo"]))

    chunks.append(pack_sumcheck(proof["lm_head_sc"]))
    chunks.append(pack_scale_bind(proof["lm_head_sb"]))
    for k in ("inv_rms", "silu", "exp", "range_u16"):
        chunks.append(pack_logup(proof["global_logups"][k]))

    am = proof["argmax_proof"]
    chunks.append(struct.pack("<QQQQ", am["logits_eval"], am["max_eval"], am["hi_eval"], am["lo_eval"]))
    return b"".join(chunks)


def deserialize_proof(data: bytes) -> dict:
    mv = memoryview(data)
    if len(mv) < 8 or bytes(mv[:4]) != MAGIC:
        raise ValueError("Invalid TS01 magic header")
    hdr_len = struct.unpack_from("<I", mv, 4)[0]
    off = 8
    if off + hdr_len > len(mv):
        raise ValueError("Truncated TS01 header")
    meta = json.loads(bytes(mv[off : off + hdr_len]).decode("utf-8"), object_pairs_hook=_json_no_dup_pairs)
    off += hdr_len

    n_layers = int(meta.get("n_layers", 0))
    if n_layers <= 0 or n_layers > 256:
        raise ValueError(f"Invalid n_layers: {n_layers}")
    if len(meta.get("seq_tokens", [])) == 0 or len(meta.get("gen_tokens", [])) == 0:
        raise ValueError("Empty seq_tokens or gen_tokens")
    if len(meta.get("claimed_max_logits", [])) != len(meta["gen_tokens"]):
        raise ValueError("claimed_max_logits length mismatch")

    if off + 8 > len(mv):
        raise ValueError("Truncated embed_eval")
    embed_eval = _chk_m61(struct.unpack_from("<Q", mv, off)[0], "embed_eval")
    off += 8

    layers = []
    for _ in range(n_layers):
        if off + 32 > len(mv):
            raise ValueError("Truncated layer residual header")
        res_in_eval, o_eval, down_eval, res_out_eval = struct.unpack_from("<QQQQ", mv, off)
        _chk_m61(res_in_eval, "res_in_eval")
        _chk_m61(o_eval, "o_eval")
        _chk_m61(down_eval, "down_eval")
        _chk_m61(res_out_eval, "res_out_eval")
        off += 32
        linears = {}
        scale_binds = {}
        for pname in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            linears[pname], off = unpack_sumcheck(mv, off)
            scale_binds[pname], off = unpack_scale_bind(mv, off)
        attn_qk, off = unpack_sumcheck(mv, off)
        attn_pv_hi, off = unpack_sumcheck(mv, off)
        attn_pv_lo, off = unpack_sumcheck(mv, off)
        layers.append({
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

    lm_head_sc, off = unpack_sumcheck(mv, off)
    lm_head_sb, off = unpack_scale_bind(mv, off)
    global_logups = {}
    for k in ("inv_rms", "silu", "exp", "range_u16"):
        global_logups[k], off = unpack_logup(mv, off)

    if off + 32 > len(mv):
        raise ValueError("Truncated argmax section")
    logits_eval, max_eval, hi_eval, lo_eval = struct.unpack_from("<QQQQ", mv, off)
    _chk_m61(logits_eval, "am.logits_eval")
    _chk_m61(max_eval, "am.max_eval")
    _chk_m61(hi_eval, "am.hi_eval")
    _chk_m61(lo_eval, "am.lo_eval")
    off += 32
    if off != len(data):
        raise ValueError(f"Trailing bytes in proof: {off} != {len(data)}")

    return {
        **meta,
        "embed_eval": embed_eval,
        "layers": layers,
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
