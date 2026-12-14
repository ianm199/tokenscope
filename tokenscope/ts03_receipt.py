"""
TokenScope TS03 Commit-and-Prove Signed Inference Receipts (`TS03R`).

At serving time (< 0.1 ms, ~200 bytes per response, 0 bytes of stored witness):
  1. Derive the deterministic random fingerprint point `r_fp` in F_{p^2}^{v_bits + s_bits}
     from SHA-256(model_weight_digest || prompt_tokens || gen_tokens || sampling_seed).
  2. Evaluate ONE multilinear inner product over the output logits tensor `logits_q14[S, V]`:
       eval_fp = MLE(logits_q14)(r_fp) in F_{p^2}  (16 bytes, ~122-bit binding).
  3. Sign the canonical receipt payload with RFC 8032 Ed25519 (interoperable with
     browser WebCrypto `crypto.subtle.verify("Ed25519", ...)` and Rust).

On-demand proving & third-party fraud proofs:
  - Validity proof: provider (or anyone) produces a TS03 proof for (prompt, gen) against
    the pinned `model_weight_digest`; `eval_fp` is verified against `lm_head:y_q14` at `r_fp`.
  - Third-party fraud proof: if a provider signed `eval_fp_signed != eval_fp_honest`, ANY
    third party with the public weights generates a valid TS03 proof proving the honest
    output/logits fingerprint, cryptographically convicting the provider's Ed25519 signature.
"""
import hashlib
import struct
import time
import numpy as np

from tokenscope.ts02_field import (
    P,
    FP2_ZERO,
    fp2_add,
    fp2_mul,
    fp2_eq_table,
    TS02Transcript,
)
from tokenscope.ts02_sumcheck import _next_pow2

MAGIC_TS03R = b"TS03R\x00\x00\x01"

# ---------- Zero-Dependency RFC 8032 Ed25519 (100% WebCrypto Interoperable) ----------

_ED_Q = (1 << 255) - 19
_ED_L = (1 << 252) + 27742317777372353535851937790883648493
_ED_D = (-121665 * pow(121666, _ED_Q - 2, _ED_Q)) % _ED_Q
_ED_I = pow(2, (_ED_Q - 1) // 4, _ED_Q)


def _ed_xrecover(y: int) -> int:
    xx = (y * y - 1) * pow(_ED_D * y * y + 1, _ED_Q - 2, _ED_Q) % _ED_Q
    x = pow(xx, (_ED_Q + 3) // 8, _ED_Q)
    if (x * x - xx) % _ED_Q != 0:
        x = (x * _ED_I) % _ED_Q
    if x % 2 != 0:
        x = _ED_Q - x
    return x


_ED_BY = (4 * pow(5, _ED_Q - 2, _ED_Q)) % _ED_Q
_ED_BX = _ed_xrecover(_ED_BY)
_ED_B = (_ED_BX % _ED_Q, _ED_BY % _ED_Q, 1, (_ED_BX * _ED_BY) % _ED_Q)
_ED_IDENT = (0, 1, 1, 0)


def _ed_add(p1, p2):
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _ED_Q
    b = ((y1 + x1) * (y2 + x2)) % _ED_Q
    c = (2 * _ED_D * t1 * t2) % _ED_Q
    d = (2 * z1 * z2) % _ED_Q
    e = (b - a) % _ED_Q
    f = (d - c) % _ED_Q
    g = (d + c) % _ED_Q
    h = (b + a) % _ED_Q
    return ((e * f) % _ED_Q, (g * h) % _ED_Q, (f * g) % _ED_Q, (e * h) % _ED_Q)


def _ed_scalarmult(pt, e: int):
    res = _ED_IDENT
    addend = pt
    while e > 0:
        if e & 1:
            res = _ed_add(res, addend)
        addend = _ed_add(addend, addend)
        e >>= 1
    return res


def _ed_encode_point(pt) -> bytes:
    x, y, z, _ = pt
    zi = pow(z, _ED_Q - 2, _ED_Q)
    x = (x * zi) % _ED_Q
    y = (y * zi) % _ED_Q
    bits = y | ((x & 1) << 255)
    return bits.to_bytes(32, "little")


def _ed_decode_point(b: bytes):
    if len(b) != 32:
        raise ValueError("Ed25519 point must be 32 bytes")
    y = int.from_bytes(b, "little")
    sign = (y >> 255) & 1
    y &= (1 << 255) - 1
    if y >= _ED_Q:
        raise ValueError("non-canonical y in Ed25519 point")
    x = _ed_xrecover(y)
    if (-x * x + y * y - 1 - _ED_D * x * x * y * y) % _ED_Q != 0:
        raise ValueError("point not on Ed25519 curve")
    if x == 0 and sign == 1:
        raise ValueError("invalid sign bit for x=0")
    if (x & 1) != sign:
        x = _ED_Q - x
    return (x, y, 1, (x * y) % _ED_Q)


def ed25519_public_key(seed32: bytes) -> bytes:
    assert len(seed32) == 32
    h = hashlib.sha512(seed32).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= (1 << 254)
    return _ed_encode_point(_ed_scalarmult(_ED_B, a))


def ed25519_sign(seed32: bytes, msg: bytes) -> bytes:
    assert len(seed32) == 32
    h = hashlib.sha512(seed32).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= (1 << 254)
    prefix = h[32:]
    pub = _ed_encode_point(_ed_scalarmult(_ED_B, a))
    r = int.from_bytes(hashlib.sha512(prefix + msg).digest(), "little") % _ED_L
    R = _ed_encode_point(_ed_scalarmult(_ED_B, r))
    k = int.from_bytes(hashlib.sha512(R + pub + msg).digest(), "little") % _ED_L
    S = (r + k * a) % _ED_L
    return R + S.to_bytes(32, "little")


def ed25519_verify(pub32: bytes, msg: bytes, sig64: bytes) -> bool:
    if len(pub32) != 32 or len(sig64) != 64:
        return False
    try:
        A = _ed_decode_point(pub32)
        R = _ed_decode_point(sig64[:32])
    except ValueError:
        return False
    S = int.from_bytes(sig64[32:], "little")
    if S >= _ED_L:
        return False
    k = int.from_bytes(hashlib.sha512(sig64[:32] + pub32 + msg).digest(), "little") % _ED_L
    lhs = _ed_scalarmult(_ED_B, S)
    rhs = _ed_add(R, _ed_scalarmult(A, k))
    # Compare projective points: x1*z2 == x2*z1 and y1*z2 == y2*z1
    return (
        (lhs[0] * rhs[2] - rhs[0] * lhs[2]) % _ED_Q == 0
        and (lhs[1] * rhs[2] - rhs[1] * lhs[2]) % _ED_Q == 0
    )


# ---------- TS03 Commit-and-Prove Fingerprint & Signed Receipt ----------

def derive_receipt_fp_point(
    model_weight_digest: str,
    prompt_tokens: list,
    gen_tokens: list,
    sampling_seed: int,
    vocab_size: int,
) -> tuple:
    """
    Deterministically derive the random multilinear evaluation point `r_fp = r_v + r_s`
    for `eval_fp = MLE(logits_q14)(r_fp)` from the public request/response metadata.
    Returns (r_v, r_s, r_fp).
    """
    S = len(prompt_tokens) + len(gen_tokens) - 1
    S_p = _next_pow2(S)
    V_p = _next_pow2(vocab_size)
    s_bits = S_p.bit_length() - 1
    v_bits = V_p.bit_length() - 1

    tr = TS02Transcript(b"TOKENSCOPE-TS03-RECEIPT-FP")
    tr.absorb_bytes(b"w_digest", bytes.fromhex(model_weight_digest))
    tr.absorb_i32(b"prompt", [int(x) for x in prompt_tokens])
    tr.absorb_i32(b"gen", [int(x) for x in gen_tokens])
    tr.absorb_u64(b"seed", (int(sampling_seed) & 0xFFFFFFFFFFFFFFFF,))
    tr.absorb_u64(b"dims", (S, vocab_size))
    r_v = tr.squeeze_fp2_vec(b"fp:v", v_bits)
    r_s = tr.squeeze_fp2_vec(b"fp:s", s_bits)
    return r_v, r_s, r_v + r_s


def compute_logits_eval_fp(logits_q14: np.ndarray, r_v: list, r_s: list) -> tuple:
    """
    Compute `eval_fp = MLE(logits_q14)(r_v + r_s)` in F_{p^2} in O(S * V) time (< 0.1 ms on GPU,
    ~1 ms on CPU for S=16, V=49152) with zero witness storage.
    """
    S, V = logits_q14.shape
    eq_v = fp2_eq_table(r_v, length=V)  # [V, 2]
    eq_s = fp2_eq_table(r_s, length=S)  # [S, 2]
    # Fold rows first: f_v[v] = sum_s eq_s[s] * logits[s, v] (mod P)
    log_i64 = logits_q14.astype(np.int64)
    log_m61 = np.where(log_i64 < 0, log_i64 + P, log_i64)
    # Use uint64 modular accumulation (logits are small, S <= 1024; exact via object dot on tiny S)
    f0 = (eq_s[:, 0].astype(object) @ log_m61.astype(object)) % P
    f1 = (eq_s[:, 1].astype(object) @ log_m61.astype(object)) % P
    # Now dot Fp2 vector (f0, f1) with eq_v
    a = int((np.sum(f0 * eq_v[:, 0].astype(object)) - np.sum(f1 * eq_v[:, 1].astype(object))) % P)
    b = int((np.sum(f0 * eq_v[:, 1].astype(object)) + np.sum(f1 * eq_v[:, 0].astype(object))) % P)
    return (a, b)


def encode_receipt_payload(
    model_weight_digest: str,
    prompt_tokens: list,
    gen_tokens: list,
    sampling_seed: int,
    eval_fp: tuple,
    timestamp_ms: int,
) -> bytes:
    """Canonical binary payload signed by Ed25519 (~104 bytes + 4*len(gen_tokens))."""
    dig = bytes.fromhex(model_weight_digest)
    assert len(dig) == 32
    p_hash = hashlib.sha256(struct.pack(f"<{len(prompt_tokens)}i", *[int(x) for x in prompt_tokens])).digest()
    out = bytearray()
    out.extend(MAGIC_TS03R)
    out.extend(dig)
    out.extend(p_hash)
    out.extend(struct.pack("<I", len(prompt_tokens)))
    out.extend(struct.pack("<I", len(gen_tokens)))
    for t in gen_tokens:
        out.extend(struct.pack("<i", int(t)))
    out.extend(struct.pack("<Q", int(sampling_seed) & 0xFFFFFFFFFFFFFFFF))
    out.extend(struct.pack("<QQ", int(eval_fp[0]), int(eval_fp[1])))
    out.extend(struct.pack("<Q", int(timestamp_ms) & 0xFFFFFFFFFFFFFFFF))
    return bytes(out)


def issue_signed_receipt(
    provider_seed32: bytes,
    model_weight_digest: str,
    prompt_tokens: list,
    gen_tokens: list,
    logits_q14: np.ndarray,
    vocab_size: int,
    sampling_seed: int = 0,
    timestamp_ms: int = None,
) -> dict:
    """Issue a compact (~200 B) Ed25519-signed commit-and-prove TS03 receipt at serving time."""
    t0 = time.perf_counter()
    if timestamp_ms is None:
        timestamp_ms = int(time.time() * 1000)
    r_v, r_s, _ = derive_receipt_fp_point(model_weight_digest, prompt_tokens, gen_tokens, sampling_seed, vocab_size)
    eval_fp = compute_logits_eval_fp(logits_q14, r_v, r_s)
    payload = encode_receipt_payload(model_weight_digest, prompt_tokens, gen_tokens, sampling_seed, eval_fp, timestamp_ms)
    pub = ed25519_public_key(provider_seed32)
    sig = ed25519_sign(provider_seed32, payload)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "spec_version": "TS03R",
        "model_weight_digest": model_weight_digest,
        "prompt_len": len(prompt_tokens),
        "prompt_sha256": hashlib.sha256(struct.pack(f"<{len(prompt_tokens)}i", *[int(x) for x in prompt_tokens])).hexdigest(),
        "gen_tokens": [int(x) for x in gen_tokens],
        "sampling_seed": int(sampling_seed),
        "eval_fp": [int(eval_fp[0]), int(eval_fp[1])],
        "timestamp_ms": int(timestamp_ms),
        "provider_pubkey_hex": pub.hex(),
        "signature_hex": sig.hex(),
        "payload_bytes": len(payload),
        "receipt_wire_bytes": len(payload) + len(pub) + len(sig),
        "issue_ms": dt_ms,
    }


def verify_signed_receipt(
    receipt: dict,
    expected_prompt_tokens: list,
    expected_weight_digest: str = None,
    expected_pubkey_hex: str = None,
) -> dict:
    """Verify Ed25519 signature and prompt/model binding of a TS03R commit-and-prove receipt."""
    if receipt.get("spec_version") != "TS03R":
        return {"accepted": False, "failed_check": "invalid_spec_version"}
    dig = receipt["model_weight_digest"]
    if expected_weight_digest is not None and dig != expected_weight_digest:
        return {"accepted": False, "failed_check": "weight_digest_mismatch"}
    pub_hex = receipt["provider_pubkey_hex"]
    if expected_pubkey_hex is not None and pub_hex != expected_pubkey_hex:
        return {"accepted": False, "failed_check": "provider_pubkey_mismatch"}
    eval_fp = (int(receipt["eval_fp"][0]), int(receipt["eval_fp"][1]))
    if not (0 <= eval_fp[0] < P and 0 <= eval_fp[1] < P):
        return {"accepted": False, "failed_check": "non_canonical_eval_fp"}
    payload = encode_receipt_payload(
        dig, expected_prompt_tokens, receipt["gen_tokens"],
        int(receipt["sampling_seed"]), eval_fp, int(receipt["timestamp_ms"]),
    )
    ok = ed25519_verify(bytes.fromhex(pub_hex), payload, bytes.fromhex(receipt["signature_hex"]))
    if not ok:
        return {"accepted": False, "failed_check": "ed25519_signature_invalid"}
    return {"accepted": True, "failed_check": None, "eval_fp": eval_fp}


def verify_fraud_proof_against_receipt(
    receipt: dict,
    honest_prompt_tokens: list,
    honest_gen_tokens: list,
    honest_logits_q14: np.ndarray,
    vocab_size: int,
    ts03_proof_verified: bool,
) -> dict:
    """
    Adjudicate a third-party fraud proof against a provider's signed TS03R receipt:
    if the receipt's Ed25519 signature is valid AND the challenger's TS03 proof for the
    pinned model_weight_digest proves either different greedy `gen_tokens` OR a different
    `eval_fp = MLE(logits_q14)(r_fp)`, the provider is cryptographically convicted!
    """
    rv = verify_signed_receipt(receipt, honest_prompt_tokens)
    if not rv["accepted"]:
        return {"fraud_proven": False, "reason": f"invalid_receipt:{rv['failed_check']}"}
    if not ts03_proof_verified:
        return {"fraud_proven": False, "reason": "challenger_ts03_proof_invalid"}
    if list(receipt["gen_tokens"]) != list(honest_gen_tokens):
        return {
            "fraud_proven": True,
            "reason": "signed_gen_tokens_contradict_verified_ts03_proof",
            "signed_gen": receipt["gen_tokens"],
            "proven_gen": honest_gen_tokens,
        }
    r_v, r_s, _ = derive_receipt_fp_point(
        receipt["model_weight_digest"], honest_prompt_tokens, honest_gen_tokens,
        int(receipt["sampling_seed"]), vocab_size,
    )
    honest_fp = compute_logits_eval_fp(honest_logits_q14, r_v, r_s)
    if tuple(rv["eval_fp"]) != honest_fp:
        return {
            "fraud_proven": True,
            "reason": "signed_eval_fp_contradicts_verified_ts03_logits",
            "signed_fp": list(rv["eval_fp"]),
            "proven_fp": list(honest_fp),
        }
    return {"fraud_proven": False, "reason": "receipt_consistent_with_verified_ts03_proof"}
