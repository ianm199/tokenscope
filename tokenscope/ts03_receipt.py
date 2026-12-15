"""
TokenScope TS03 Commit-and-Prove Signed Inference Receipts (`TS03R`).

At serving time (208 + 4G bytes for TS03R, 32 extra bytes for TS03R2):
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
from tokenscope.ts03_model import POSITIONS, VOCAB_SIZE, WEIGHT_DIGEST

MAGIC_TS03R = b"TS03R\x00\x00\x01"
MAGIC_TS03R2 = b"TS03R\x00\x00\x02"
_U64_MAX = (1 << 64) - 1


def _uint(value, maximum, name):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError(f"invalid {name}")
    return value


def _hex(value, size, name):
    if not isinstance(value, str) or len(value) != 2 * size or bytes.fromhex(value).hex() != value:
        raise ValueError(f"invalid {name}")
    return bytes.fromhex(value)


def token_ids(tokens, vocab_size=1 << 31):
    if not isinstance(tokens, (list, tuple)) or not tokens:
        raise ValueError("expected nonempty token array")
    return [_uint(t, vocab_size - 1, "token") for t in tokens]


def _prompt_hash(prompt):
    ids = token_ids(prompt)
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).digest()


def validate_request(request, vocab_size=1 << 31, max_positions=1024):
    """TS03R2 fixes greedy decoding, top-p 1, zero seed and length-only stopping."""
    if type(request) is not dict or set(request) != {"prompt_tokens", "max_tokens", "nonce"}:
        raise ValueError("expected exactly prompt_tokens, max_tokens and nonce")
    ids = token_ids(request["prompt_tokens"], vocab_size)
    count = _uint(request["max_tokens"], max_positions, "max_tokens")
    if not count or not 2 <= len(ids) + count - 1 <= max_positions:
        raise ValueError("invalid TS03 sequence length")
    _hex(request["nonce"], 32, "nonce")
    return ids, count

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
    prompt_tokens = token_ids(prompt_tokens, vocab_size)
    gen_tokens = token_ids(gen_tokens, vocab_size)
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
    tr.absorb_i32(b"prompt", prompt_tokens)
    tr.absorb_i32(b"gen", gen_tokens)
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
    if getattr(logits_q14, "is_cuda", False):
        from tokenscope.ts03_cuda_pcs import cuda_logits_fingerprint
        return cuda_logits_fingerprint(logits_q14, r_v, r_s)
    if logits_q14.dtype.kind != "i" or logits_q14.min() < -(1 << 31) or logits_q14.max() >= 1 << 31:
        raise ValueError("expected signed int32 scores")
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
    *,
    nonce: str = None,
) -> bytes:
    """V2 includes a client nonce and fixes the greedy decoding contract."""
    dig = _hex(model_weight_digest, 32, "digest")
    _uint(sampling_seed, _U64_MAX, "sampling_seed")
    _uint(timestamp_ms, _U64_MAX, "timestamp_ms")
    if not isinstance(eval_fp, (tuple, list)) or len(eval_fp) != 2:
        raise ValueError("invalid fingerprint")
    for limb in eval_fp:
        _uint(limb, P - 1, "fingerprint limb")
    gen_tokens = token_ids(gen_tokens)
    p_hash = _prompt_hash(prompt_tokens)
    out = bytearray()
    if nonce is None:
        out.extend(MAGIC_TS03R)
    else:
        if sampling_seed != 0:
            raise ValueError("TS03R2 is greedy")
        out.extend(MAGIC_TS03R2)
        out.extend(_hex(nonce, 32, "nonce"))
    out.extend(dig)
    out.extend(p_hash)
    out.extend(struct.pack("<I", len(prompt_tokens)))
    out.extend(struct.pack("<I", len(gen_tokens)))
    out.extend(struct.pack(f"<{len(gen_tokens)}i", *gen_tokens))
    out.extend(struct.pack("<Q", sampling_seed))
    out.extend(struct.pack("<QQ", *eval_fp))
    out.extend(struct.pack("<Q", timestamp_ms))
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
    """Sign a legacy fixture with the offline reference implementation."""
    return _issue(provider_seed32, model_weight_digest, prompt_tokens, gen_tokens,
                  logits_q14, vocab_size, sampling_seed, timestamp_ms, None)


def issue_greedy_receipt(private_key, digest, request, generated, logits, vocab_size):
    """Sign a request using a cryptography Ed25519PrivateKey."""
    limit = POSITIONS if digest == WEIGHT_DIGEST else 1024
    prompt, count = validate_request(request, vocab_size, limit)
    if len(generated) != count:
        raise ValueError("incomplete generation")
    if isinstance(private_key, bytes):
        raise TypeError("expected an Ed25519PrivateKey")
    return _issue(private_key, digest, prompt, generated, logits, vocab_size, 0, None, request["nonce"])


def _issue(key, model_weight_digest, prompt_tokens, gen_tokens, logits_q14, vocab_size,
           sampling_seed, timestamp_ms, nonce):
    t0 = time.perf_counter()
    if timestamp_ms is None:
        timestamp_ms = time.time_ns() // 1_000_000
    expected_s = len(prompt_tokens) + len(gen_tokens) - 1
    r_v, r_s, _ = derive_receipt_fp_point(model_weight_digest, prompt_tokens, gen_tokens, vocab_size)
    eval_fp = compute_logits_eval_fp(logits_q14, r_v, r_s, expected_shape=(expected_s, vocab_size))
    payload = encode_receipt_payload(model_weight_digest, prompt_tokens, gen_tokens, sampling_seed,
                                     eval_fp, timestamp_ms, nonce=nonce)
    if nonce is None:
        pub = ed25519_public_key(key)
        sig = ed25519_sign(key, payload)
    else:
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
        pub = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        sig = key.sign(payload)
    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "spec_version": "TS03R2" if nonce is not None else "TS03R",
        **({"nonce": nonce} if nonce is not None else {"eval_fp": list(eval_fp)}),
        "model_weight_digest": model_weight_digest,
        "prompt_len": len(prompt_tokens),
        "prompt_sha256": _prompt_hash(prompt_tokens).hex(),
        "gen_tokens": list(gen_tokens),
        "sampling_seed": sampling_seed,
        "eval_fp_str": [str(int(eval_fp[0])), str(int(eval_fp[1]))],
        "timestamp_ms": timestamp_ms,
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
    *,
    expected_request: dict = None,
) -> dict:
    """Check receipt against client inputs. A live request never accepts a legacy signature."""
    v2 = expected_request is not None
    if not isinstance(receipt, dict) or receipt.get("spec_version") != ("TS03R2" if v2 else "TS03R"):
        return {"accepted": False, "failed_check": "invalid_spec_version"}
    try:
        pub = _hex(expected_pubkey_hex, 32, "provider key")
        _hex(expected_weight_digest, 32, "weight digest")
        if receipt["model_weight_digest"] != expected_weight_digest:
            return {"accepted": False, "failed_check": "weight_digest_mismatch"}
        if receipt["provider_pubkey_hex"] != expected_pubkey_hex:
            return {"accepted": False, "failed_check": "provider_pubkey_mismatch"}
        prompt = token_ids(expected_prompt_tokens)
        if _uint(receipt["prompt_len"], (1 << 32) - 1, "prompt length") != len(prompt):
            return {"accepted": False, "failed_check": "prompt_len_mismatch"}
        if receipt["prompt_sha256"] != _prompt_hash(prompt).hex():
            return {"accepted": False, "failed_check": "prompt_sha256_mismatch"}
        gen = token_ids(receipt["gen_tokens"])
        nonce = None
        if v2:
            vocab = VOCAB_SIZE if expected_weight_digest == WEIGHT_DIGEST else 1 << 31
            limit = POSITIONS if expected_weight_digest == WEIGHT_DIGEST else 1024
            token_ids(gen, vocab)
            ids, count = validate_request(expected_request, vocab, limit)
            nonce = expected_request["nonce"]
            if ids != prompt or count != len(gen) or nonce != receipt["nonce"]:
                raise ValueError("request mismatch")
            if type(receipt["timestamp_ms"]) is not int or receipt["timestamp_ms"] >= 1 << 53:
                raise ValueError("timestamp outside the exact JSON integer range")
            if "eval_fp" in receipt:
                raise ValueError("unexpected duplicate fingerprint")
            limbs = receipt["eval_fp_str"]
            if not isinstance(limbs, list) or len(limbs) != 2 or any(type(x) is not str or len(x) > 19 for x in limbs):
                raise ValueError("invalid fingerprint")
            eval_fp = tuple(int(x) for x in limbs)
        else:
            if "nonce" in receipt:
                raise ValueError("legacy receipts have no nonce")
            raw_fp = receipt["eval_fp"]
            if not isinstance(raw_fp, (tuple, list)) or len(raw_fp) != 2:
                raise ValueError("invalid fingerprint")
            eval_fp = tuple(raw_fp)
        if "eval_fp_str" in receipt and receipt["eval_fp_str"] != list(map(str, eval_fp)):
            raise ValueError("fingerprint encoding mismatch")
        payload = encode_receipt_payload(expected_weight_digest, prompt, gen, receipt["sampling_seed"],
                                         eval_fp, receipt["timestamp_ms"], nonce=nonce)
        signature = _hex(receipt["signature_hex"], 64, "signature")
        ok = ed25519_verify(pub, payload, signature)
    except (KeyError, ValueError, TypeError, struct.error, OverflowError) as exc:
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
    *,
    expected_request: dict = None,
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
        expected_request=expected_request,
    )
    if not rv["accepted"]:
        return {"status": "rejected", "fraud_proven": False, "reason": f"invalid_receipt:{rv['failed_check']}"}

    from tokenscope.ts03_protocol import verify_ts03_inference

    if ts03_bundle_bytes is not None:
        from tokenscope.ts03_codec import deserialize_ts03_bundle
        try:
            proof_obj = deserialize_ts03_bundle(ts03_bundle_bytes)
        except Exception as exc:
            return {"status": "inconclusive", "fraud_proven": False, "reason": f"challenger_ts03_bundle_decode_failed:{exc}"}
    elif ts03_proof_dict is not None:
        proof_obj = ts03_proof_dict
    else:
        return {"status": "inconclusive", "fraud_proven": False, "reason": "missing_challenger_ts03_proof"}

    try:
        pv = verify_ts03_inference(
            proof_obj,
            expected_weight_digest=expected_weight_digest,
            expected_prompt_tokens=expected_prompt_tokens,
        )
    except (AssertionError, KeyError, IndexError, TypeError, ValueError, ArithmeticError, struct.error):
        return {"status": "inconclusive", "fraud_proven": False, "reason": "challenger_ts03_proof_invalid:malformed"}
    if not pv.get("accepted"):
        return {"status": "inconclusive", "fraud_proven": False, "reason": f"challenger_ts03_proof_invalid:{pv.get('failed_check')}"}

    proof_gen = list(pv["gen_tokens"])
    rcpt_gen = list(receipt["gen_tokens"])
    if len(rcpt_gen) != len(proof_gen):
        return {
            "status": "inconclusive",
            "fraud_proven": False,
            "reason": "completion_length_mismatch_cannot_adjudicate",
            "signed_len": len(rcpt_gen),
            "proven_len": len(proof_gen),
        }

    sampling_seed = int(receipt["sampling_seed"])
    if rcpt_gen != proof_gen:
        if sampling_seed == 0:
            return {
                "status": "contradiction", "fraud_proven": True,
                "reason": "signed_greedy_gen_tokens_contradict_verified_ts03_proof",
                "signed_gen": rcpt_gen,
                "proven_gen": proof_gen,
            }
        return {
            "status": "inconclusive",
            "fraud_proven": False,
            "reason": "stochastic_sampling_tokens_differ_cannot_convict_greedy",
            "signed_gen": rcpt_gen,
            "proven_gen": proof_gen,
        }

    proven_fp = tuple(pv["eval_fp"])
    if tuple(rv["eval_fp"]) != proven_fp:
        return {
            "status": "contradiction", "fraud_proven": True,
            "reason": "signed_eval_fp_contradicts_verified_ts03_proof",
            "signed_fp": list(rv["eval_fp"]),
            "proven_fp": list(proven_fp),
        }
    return {"status": "consistent", "fraud_proven": False, "reason": "receipt_consistent_with_verified_ts03_proof"}
