"""
TokenScope TS03 Commit-and-Prove Signed Inference Receipts (`TS03R`).

At serving time (< 0.1 ms on GPU, ~256 bytes per response, 0 bytes of stored witness):
  1. Derive the deterministic random fingerprint point `r_fp = r_v + r_s` in F_{p^2}^{v_bits + s_bits}
     from SHA-256(model_weight_digest || prompt_tokens || gen_tokens || (S, V)).
  2. Evaluate ONE multilinear inner product over the output logits tensor `logits_q14[S, V]`:
       eval_fp = MLE(logits_q14)(r_fp) in F_{p^2} (16 bytes).
  3. Sign the canonical receipt payload with RFC 8032 Ed25519 (interoperable with
     browser WebCrypto `crypto.subtle.verify("Ed25519", ...)` and Rust).

On-demand proving & third-party fraud proofs:
  - Every `TS03` proof natively embeds the single claim `lm_head:y_q14(r_fp) == eval_fp`
    inside its `bf_main` BaseFold batch, so both Python and Rust/WASM verifiers output the
    cryptographically proven `eval_fp` with zero downloaded weights.
  - Third-party fraud adjudication (`verify_fraud_proof_against_receipt`) verifies the
    provider's Ed25519 receipt against a pinned provider key and pinned model digest, runs
    the real `TS03` verifier directly on the challenger's `.ts03b` bundle, and convicts the
    provider if greedy `gen_tokens` or `eval_fp` contradict the verified proof.
"""
import hashlib
import struct
import time
import numpy as np

from tokenscope.ts02_field import (
    P,
    fp2_eq_table,
    TS02Transcript,
)
from tokenscope.ts02_sumcheck import _next_pow2

MAGIC_TS03R = b"TS03R\x00\x00\x01"
_U64_MAX = (1 << 64) - 1

# ---------- Zero-Dependency RFC 8032 Ed25519 (100% WebCrypto Interoperable) ----------
# Note: pure-Python signing is intended for offline demos and tests; production servers
# should sign payloads with constant-time libsodium / ring / WebCrypto Ed25519.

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


def _ed_is_small_order(pt) -> bool:
    """Return True if pt is in the 8-torsion subgroup (order divides 8, including identity)."""
    p2 = _ed_add(pt, pt)
    p4 = _ed_add(p2, p2)
    p8 = _ed_add(p4, p4)
    return (p8[0] % _ED_Q == 0) and ((p8[1] - p8[2]) % _ED_Q == 0)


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
    if len(seed32) != 32:
        raise ValueError("Ed25519 seed must be 32 bytes")
    h = hashlib.sha512(seed32).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= (1 << 254)
    return _ed_encode_point(_ed_scalarmult(_ED_B, a))


def ed25519_sign(seed32: bytes, msg: bytes) -> bytes:
    if len(seed32) != 32:
        raise ValueError("Ed25519 seed must be 32 bytes")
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
    # Reject identity and all 8-torsion public keys and nonces (strict RFC 8032 / ed25519-dalek strict).
    if _ed_is_small_order(A) or _ed_is_small_order(R):
        return False
    S = int.from_bytes(sig64[32:], "little")
    if S >= _ED_L:
        return False
    k = int.from_bytes(hashlib.sha512(sig64[:32] + pub32 + msg).digest(), "little") % _ED_L
    lhs = _ed_scalarmult(_ED_B, S)
    rhs = _ed_add(R, _ed_scalarmult(A, k))
    return (
        (lhs[0] * rhs[2] - rhs[0] * lhs[2]) % _ED_Q == 0
        and (lhs[1] * rhs[2] - rhs[1] * lhs[2]) % _ED_Q == 0
    )


# ---------- TS03 Commit-and-Prove Fingerprint & Signed Receipt ----------

def derive_receipt_fp_point(
    model_weight_digest: str,
    prompt_tokens: list,
    gen_tokens: list,
    vocab_size: int,
) -> tuple:
    """
    Deterministically derive the random multilinear evaluation point `r_fp = r_v + r_s`
    for `eval_fp = MLE(logits_q14)(r_fp)` from `(model_weight_digest, prompt_tokens, gen_tokens, V)`.
    Mirrored byte-for-byte in `crates/tokenscope-core/src/ts03.rs`.
    Returns (r_v, r_s, r_fp).
    """
    S = len(prompt_tokens) + len(gen_tokens) - 1
    if S < 2 or vocab_size < 2:
        raise ValueError(f"invalid receipt dims S={S}, V={vocab_size}")
    dig = bytes.fromhex(model_weight_digest)
    if len(dig) != 32:
        raise ValueError("model_weight_digest must be 32 bytes hex")
    S_p = _next_pow2(S)
    V_p = _next_pow2(vocab_size)
    s_bits = S_p.bit_length() - 1
    v_bits = V_p.bit_length() - 1

    tr = TS02Transcript(b"TOKENSCOPE-TS03-RECEIPT-FP")
    tr.absorb_bytes(b"w_digest", dig)
    tr.absorb_i32(b"prompt", [int(x) for x in prompt_tokens])
    tr.absorb_i32(b"gen", [int(x) for x in gen_tokens])
    tr.absorb_u64(b"dims", (S, vocab_size))
    r_v = tr.squeeze_fp2_vec(b"fp:v", v_bits)
    r_s = tr.squeeze_fp2_vec(b"fp:s", s_bits)
    return r_v, r_s, r_v + r_s


def compute_logits_eval_fp(
    logits_q14: np.ndarray,
    r_v: list,
    r_s: list,
    expected_shape: tuple = None,
) -> tuple:
    """
    Compute `eval_fp = MLE(logits_q14)(r_v + r_s)` in F_{p^2} in O(S * V) time with zero witness storage.
    """
    if logits_q14.ndim != 2:
        raise ValueError(f"logits_q14 must be 2D, got shape {logits_q14.shape}")
    S, V = logits_q14.shape
    if expected_shape is not None and (S, V) != expected_shape:
        raise ValueError(f"logits_q14 shape {(S, V)} != expected {expected_shape}")
    eq_v = fp2_eq_table(r_v, length=V)
    eq_s = fp2_eq_table(r_s, length=S)
    log_i64 = logits_q14.astype(np.int64)
    log_m61 = np.where(log_i64 < 0, log_i64 + P, log_i64)
    f0 = (eq_s[:, 0].astype(object) @ log_m61.astype(object)) % P
    f1 = (eq_s[:, 1].astype(object) @ log_m61.astype(object)) % P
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
    if len(dig) != 32:
        raise ValueError("model_weight_digest must be 32 bytes")
    if isinstance(sampling_seed, bool) or not (0 <= int(sampling_seed) <= _U64_MAX):
        raise ValueError("sampling_seed out of uint64 range")
    if isinstance(timestamp_ms, bool) or not (0 <= int(timestamp_ms) <= _U64_MAX):
        raise ValueError("timestamp_ms out of uint64 range")
    if not (0 <= int(eval_fp[0]) < P and 0 <= int(eval_fp[1]) < P):
        raise ValueError("eval_fp out of canonical M61 range")
    p_hash = hashlib.sha256(struct.pack(f"<{len(prompt_tokens)}i", *[int(x) for x in prompt_tokens])).digest()
    out = bytearray()
    out.extend(MAGIC_TS03R)
    out.extend(dig)
    out.extend(p_hash)
    out.extend(struct.pack("<I", len(prompt_tokens)))
    out.extend(struct.pack("<I", len(gen_tokens)))
    for t in gen_tokens:
        out.extend(struct.pack("<i", int(t)))
    out.extend(struct.pack("<Q", int(sampling_seed)))
    out.extend(struct.pack("<QQ", int(eval_fp[0]), int(eval_fp[1])))
    out.extend(struct.pack("<Q", int(timestamp_ms)))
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
    """Issue a compact (~256 B) Ed25519-signed commit-and-prove TS03 receipt at serving time."""
    t0 = time.perf_counter()
    if timestamp_ms is None:
        timestamp_ms = int(time.time() * 1000)
    expected_s = len(prompt_tokens) + len(gen_tokens) - 1
    r_v, r_s, _ = derive_receipt_fp_point(model_weight_digest, prompt_tokens, gen_tokens, vocab_size)
    eval_fp = compute_logits_eval_fp(logits_q14, r_v, r_s, expected_shape=(expected_s, vocab_size))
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
        "eval_fp_str": [str(int(eval_fp[0])), str(int(eval_fp[1]))],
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
    expected_weight_digest: str,
    expected_pubkey_hex: str,
) -> dict:
    """
    Verify Ed25519 signature, pinned model digest, pinned provider pubkey, prompt binding,
    and canonical metadata fields of a TS03R commit-and-prove receipt.
    """
    if not isinstance(receipt, dict) or receipt.get("spec_version") != "TS03R":
        return {"accepted": False, "failed_check": "invalid_spec_version"}
    if not expected_weight_digest or len(expected_weight_digest) != 64:
        return {"accepted": False, "failed_check": "expected_weight_digest_required"}
    if not expected_pubkey_hex or len(expected_pubkey_hex) != 64:
        return {"accepted": False, "failed_check": "expected_pubkey_hex_required"}

    try:
        dig = str(receipt["model_weight_digest"])
        if dig != expected_weight_digest:
            return {"accepted": False, "failed_check": "weight_digest_mismatch"}
        pub_hex = str(receipt["provider_pubkey_hex"])
        if pub_hex != expected_pubkey_hex:
            return {"accepted": False, "failed_check": "provider_pubkey_mismatch"}

        exp_plen = len(expected_prompt_tokens)
        if int(receipt["prompt_len"]) != exp_plen:
            return {"accepted": False, "failed_check": "prompt_len_mismatch"}
        exp_phash = hashlib.sha256(
            struct.pack(f"<{exp_plen}i", *[int(x) for x in expected_prompt_tokens])
        ).hexdigest()
        if str(receipt["prompt_sha256"]) != exp_phash:
            return {"accepted": False, "failed_check": "prompt_sha256_mismatch"}

        sampling_seed = receipt["sampling_seed"]
        timestamp_ms = receipt["timestamp_ms"]
        if isinstance(sampling_seed, bool) or not isinstance(sampling_seed, int) or not (0 <= sampling_seed <= _U64_MAX):
            return {"accepted": False, "failed_check": "sampling_seed_out_of_u64_range"}
        if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, int) or not (0 <= timestamp_ms <= _U64_MAX):
            return {"accepted": False, "failed_check": "timestamp_ms_out_of_u64_range"}

        raw_fp = receipt["eval_fp"]
        if not isinstance(raw_fp, (list, tuple)) or len(raw_fp) != 2:
            return {"accepted": False, "failed_check": "invalid_eval_fp_format"}
        eval_fp = (int(raw_fp[0]), int(raw_fp[1]))
        if not (0 <= eval_fp[0] < P and 0 <= eval_fp[1] < P):
            return {"accepted": False, "failed_check": "non_canonical_eval_fp"}
        if "eval_fp_str" in receipt:
            if list(receipt["eval_fp_str"]) != [str(eval_fp[0]), str(eval_fp[1])]:
                return {"accepted": False, "failed_check": "eval_fp_str_mismatch"}

        gen_tokens = [int(x) for x in receipt["gen_tokens"]]
        if len(gen_tokens) == 0:
            return {"accepted": False, "failed_check": "empty_gen_tokens"}

        payload = encode_receipt_payload(
            dig, expected_prompt_tokens, gen_tokens, sampling_seed, eval_fp, timestamp_ms,
        )
        ok = ed25519_verify(bytes.fromhex(pub_hex), payload, bytes.fromhex(receipt["signature_hex"]))
    except (KeyError, ValueError, TypeError, struct.error) as exc:
        return {"accepted": False, "failed_check": f"malformed_receipt:{exc}"}

    if not ok:
        return {"accepted": False, "failed_check": "ed25519_signature_invalid"}
    return {"accepted": True, "failed_check": None, "eval_fp": eval_fp}


def verify_fraud_proof_against_receipt(
    receipt: dict,
    expected_prompt_tokens: list,
    expected_weight_digest: str,
    expected_pubkey_hex: str,
    ts03_bundle_bytes: bytes = None,
    ts03_proof_dict: dict = None,
) -> dict:
    """
    Self-contained third-party fraud proof adjudicator for a provider's signed TS03R receipt.

    Verifies BOTH the provider's Ed25519 receipt (against pinned `expected_weight_digest` and
    `expected_pubkey_hex`) AND the challenger's actual TS03 proof (from `ts03_bundle_bytes`
    or `ts03_proof_dict` with zero caller-supplied trust flags or logits):
      - Same completion length is required so a shorter/longer proof cannot falsely convict.
      - For greedy decoding (`sampling_seed == 0`), any mismatch in `gen_tokens` convicts.
      - When `gen_tokens` match, any mismatch between signed `eval_fp` and the TS03 proof's
        cryptographically verified `lm_head:y_q14(r_fp)` convicts.
    """
    rv = verify_signed_receipt(
        receipt,
        expected_prompt_tokens=expected_prompt_tokens,
        expected_weight_digest=expected_weight_digest,
        expected_pubkey_hex=expected_pubkey_hex,
    )
    if not rv["accepted"]:
        return {"fraud_proven": False, "reason": f"invalid_receipt:{rv['failed_check']}"}

    from tokenscope.ts03_protocol import verify_ts03_inference

    if ts03_bundle_bytes is not None:
        from tokenscope.ts03_codec import deserialize_ts03_bundle
        try:
            proof_obj = deserialize_ts03_bundle(ts03_bundle_bytes)
        except Exception as exc:
            return {"fraud_proven": False, "reason": f"challenger_ts03_bundle_decode_failed:{exc}"}
    elif ts03_proof_dict is not None:
        proof_obj = ts03_proof_dict
    else:
        return {"fraud_proven": False, "reason": "missing_challenger_ts03_proof"}

    pv = verify_ts03_inference(
        proof_obj,
        expected_weight_digest=expected_weight_digest,
        expected_prompt_tokens=expected_prompt_tokens,
    )
    if not pv.get("accepted"):
        return {"fraud_proven": False, "reason": f"challenger_ts03_proof_invalid:{pv.get('failed_check')}"}

    proof_gen = list(pv["gen_tokens"])
    rcpt_gen = [int(x) for x in receipt["gen_tokens"]]
    if len(rcpt_gen) != len(proof_gen):
        return {
            "fraud_proven": False,
            "reason": "completion_length_mismatch_cannot_adjudicate",
            "signed_len": len(rcpt_gen),
            "proven_len": len(proof_gen),
        }

    sampling_seed = int(receipt["sampling_seed"])
    if rcpt_gen != proof_gen:
        if sampling_seed == 0:
            return {
                "fraud_proven": True,
                "reason": "signed_greedy_gen_tokens_contradict_verified_ts03_proof",
                "signed_gen": rcpt_gen,
                "proven_gen": proof_gen,
            }
        return {
            "fraud_proven": False,
            "reason": "stochastic_sampling_tokens_differ_cannot_convict_greedy",
            "signed_gen": rcpt_gen,
            "proven_gen": proof_gen,
        }

    proven_fp = tuple(pv["eval_fp"])
    if tuple(rv["eval_fp"]) != proven_fp:
        return {
            "fraud_proven": True,
            "reason": "signed_eval_fp_contradicts_verified_ts03_proof",
            "signed_fp": list(rv["eval_fp"]),
            "proven_fp": list(proven_fp),
        }
    return {"fraud_proven": False, "reason": "receipt_consistent_with_verified_ts03_proof"}
