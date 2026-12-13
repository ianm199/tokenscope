"""
TokenScope Binary Proof Format (TS01) — Zero-Pickle, Zero-Compression-Dependency Wire Format.

Designed for byte-exact parsing across Python, Rust (tokenscope-core CLI & WASM), and JS.
Zero trusted scalar flags: every range check and argmax check is backed by real 16-bit limb LogUps.
"""
import json
import struct
import numpy as np

MAGIC = b"TS01"


def pack_sumcheck(sc: dict) -> bytes:
    polys = sc["polys"]
    buf = [struct.pack("<QQQH", sc["claimed_eval"], sc["fu"], sc["fv"], len(polys))]
    for s0, s1, s2 in polys:
        buf.append(struct.pack("<QQQ", s0, s1, s2))
    return b"".join(buf)


def unpack_sumcheck(mv: memoryview, off: int):
    claimed_eval, fu, fv, n_rnd = struct.unpack_from("<QQQH", mv, off)
    off += 26
    polys = []
    for _ in range(n_rnd):
        s0, s1, s2 = struct.unpack_from("<QQQ", mv, off)
        off += 24
        polys.append((s0, s1, s2))
    return {"claimed_eval": claimed_eval, "fu": fu, "fv": fv, "polys": polys}, off


def pack_scale_bind(sb: dict) -> bytes:
    """Hardened Scale-Bind: 4 field evals (num_eval, q_eval, rhi_eval, rlo_eval). Zero trusted flags!"""
    return struct.pack("<QQQQ", sb["num_eval"], sb["q_eval"], sb["rhi_eval"], sb["rlo_eval"])


def unpack_scale_bind(mv: memoryview, off: int):
    num_e, q_e, rhi_e, rlo_e = struct.unpack_from("<QQQQ", mv, off)
    return {"num_eval": num_e, "q_eval": q_e, "rhi_eval": rhi_e, "rlo_eval": rlo_e}, off + 32


def pack_logup(lu: dict) -> bytes:
    nz_idx = np.asarray(lu["nz_idx"], dtype="<u2")
    nz_cnt = np.asarray(lu["nz_cnt"], dtype="<u4")
    if nz_idx.size >= 40000:
        dense = np.zeros(65536, dtype="<u4")
        dense[nz_idx] = nz_cnt
        return struct.pack("<QQB", lu["lhs"], lu["rhs"], 1) + dense.tobytes()
    return struct.pack("<QQBI", lu["lhs"], lu["rhs"], 0, int(nz_idx.size)) + nz_idx.tobytes() + nz_cnt.tobytes()


def unpack_logup(mv: memoryview, off: int):
    lhs, rhs, mode = struct.unpack_from("<QQB", mv, off)
    off += 17
    if mode == 1:
        dense = np.frombuffer(mv[off : off + 65536 * 4], dtype="<u4").copy()
        off += 65536 * 4
        nz_idx = np.nonzero(dense)[0].astype(np.uint16)
        nz_cnt = dense[nz_idx].astype(np.uint32)
    else:
        n_nz = struct.unpack_from("<I", mv, off)[0]
        off += 4
        idx_b = n_nz * 2
        nz_idx = np.frombuffer(mv[off : off + idx_b], dtype="<u2").copy()
        off += idx_b
        nz_cnt = np.frombuffer(mv[off : off + n_nz * 4], dtype="<u4").copy()
        off += n_nz * 4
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
    if bytes(mv[:4]) != MAGIC:
        raise ValueError("Invalid TS01 magic header")
    hdr_len = struct.unpack_from("<I", mv, 4)[0]
    off = 8
    meta = json.loads(bytes(mv[off : off + hdr_len]).decode("utf-8"))
    off += hdr_len

    embed_eval = struct.unpack_from("<Q", mv, off)[0]
    off += 8

    layers = []
    for _ in range(meta["n_layers"]):
        res_in_eval, o_eval, down_eval, res_out_eval = struct.unpack_from("<QQQQ", mv, off)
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

    logits_eval, max_eval, hi_eval, lo_eval = struct.unpack_from("<QQQQ", mv, off)
    off += 32
    assert off == len(data), f"Trailing bytes in proof: {off} != {len(data)}"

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
