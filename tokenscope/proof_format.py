"""
Compact Binary .proof Serialization Format (POI1) for Bucket 1 Proof of Inference.

Uses deterministic little-endian packing + zlib compression on sparse LogUp tables.
Zero pickle (safe to accept from untrusted inference providers!).
"""
import json
import struct
import zlib
import numpy as np

MAGIC = b"POI1"


def pack_sumcheck(sc: dict) -> bytes:
    """Pack one MatMul Sumcheck proof: claimed_eval, fu, fv, n_rounds, [(s0,s1,s2)...]."""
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
    return struct.pack("<QQI", sb["lhs"], sb["rhs"], sb["bad_rem_count"])


def unpack_scale_bind(mv: memoryview, off: int):
    lhs, rhs, bad = struct.unpack_from("<QQI", mv, off)
    return {"lhs": lhs, "rhs": rhs, "bad_rem_count": bad}, off + 20


def pack_logup(lu: dict) -> bytes:
    nz_idx = np.asarray(lu["nz_idx"], dtype=np.uint16)
    nz_cnt = np.asarray(lu["nz_cnt"], dtype=np.uint32)
    raw = nz_idx.tobytes() + nz_cnt.tobytes()
    comp = zlib.compress(raw, level=6)
    return struct.pack("<QQII", lu["lhs"], lu["rhs"], int(nz_idx.size), len(comp)) + comp


def unpack_logup(mv: memoryview, off: int):
    lhs, rhs, n_nz, comp_len = struct.unpack_from("<QQII", mv, off)
    off += 24
    raw = zlib.decompress(bytes(mv[off : off + comp_len]))
    off += comp_len
    idx_bytes = n_nz * 2
    nz_idx = np.frombuffer(raw[:idx_bytes], dtype=np.uint16).copy()
    nz_cnt = np.frombuffer(raw[idx_bytes : idx_bytes + n_nz * 4], dtype=np.uint32).copy()
    return {"lhs": lhs, "rhs": rhs, "nz_idx": nz_idx, "nz_cnt": nz_cnt}, off


def serialize_proof(proof: dict) -> bytes:
    """Serialize complete 28-layer Proof-of-Inference object to compact binary bytes."""
    hdr = json.dumps({
        "model_id": proof["model_id"],
        "model_digest": proof["model_digest"],
        "n_layers": proof["n_layers"],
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
    for k in ("inv_rms", "silu", "exp"):
        chunks.append(pack_logup(proof["global_logups"][k]))

    am = proof["argmax_proof"]
    chunks.append(struct.pack("<QQQI", am["logits_eval"], am["max_eval"], am["gap_eval"], am["neg_cnt"]))
    return b"".join(chunks)


def deserialize_proof(data: bytes) -> dict:
    mv = memoryview(data)
    if bytes(mv[:4]) != MAGIC:
        raise ValueError("Invalid POI1 magic header")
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
    for k in ("inv_rms", "silu", "exp"):
        global_logups[k], off = unpack_logup(mv, off)

    logits_eval, max_eval, gap_eval, neg_cnt = struct.unpack_from("<QQQI", mv, off)
    off += 28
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
            "gap_eval": gap_eval,
            "neg_cnt": neg_cnt,
        },
    }
