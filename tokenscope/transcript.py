"""
Real SHA-256 Fiat-Shamir Transcript over the Mersenne-61 Prime Field F_{2^61 - 1}.

Shared identically by Prover and Zero-Trust Verifier. Every random challenge is derived
deterministically from the domain separator, public model digest, sequence tokens, claimed
output tokens, and all previously absorbed prover messages.
"""
import hashlib
import struct
import numpy as np

P = (1 << 61) - 1
INV2 = pow(2, P - 2, P)


class FiatShamirTranscript:
    def __init__(self, domain: bytes = b"POI-M61-V1"):
        self._h = hashlib.sha256()
        self._h.update(struct.pack("<I", len(domain)))
        self._h.update(domain)
        self._ctr = 0

    def absorb_bytes(self, label: bytes, data: bytes):
        self._h.update(b"B")
        self._h.update(struct.pack("<II", len(label), len(data)))
        self._h.update(label)
        self._h.update(data)
        self._ctr = 0

    def absorb_u64(self, label: bytes, vals):
        if isinstance(vals, (int, np.integer)):
            arr = struct.pack("<Q", int(vals) % P)
        else:
            arr = struct.pack(f"<{len(vals)}Q", *(int(v) % P for v in vals))
        self.absorb_bytes(label, arr)

    def absorb_i32(self, label: bytes, vals):
        arr = struct.pack(f"<{len(vals)}i", *(int(v) for v in vals))
        self.absorb_bytes(label, arr)

    def squeeze_m61(self, label: bytes = b"chal") -> int:
        while True:
            h = self._h.copy()
            h.update(b"S")
            h.update(struct.pack("<II", len(label), self._ctr))
            h.update(label)
            self._ctr += 1
            val = struct.unpack("<Q", h.digest()[:8])[0] & P
            if 1 <= val < P:
                return int(val)

    def squeeze_vec(self, label: bytes, n: int):
        return [self.squeeze_m61(label) for _ in range(n)]


def build_eq_table_np(r_bits) -> np.ndarray:
    """
    Build multilinear equality table eq(r)[0..2^d - 1] mod P from d challenges r_bits.
    eq(r)[idx] = prod_{b=0}^{d-1} ((idx >> b) & 1 ? r_bits[b] : (1 - r_bits[b])) mod P.
    """
    d = len(r_bits)
    eq = np.array([1], dtype=np.uint64)
    for b in range(d):
        rb = int(r_bits[b]) % P
        one_m_rb = (1 - rb) % P
        # Vectorized mod P using Python-object or exact 128-bit emulation?
        # Even faster & exact in Python for d <= 18 (N <= 262k): split 31+30 bit or build in numpy/cupy!
        # Let's keep exact Python-int / vectorized exact mul_m61 helper:
        lo_part = _vec_mul_m61(eq, one_m_rb)
        hi_part = _vec_mul_m61(eq, rb)
        # Interleave or concatenate: bit b corresponds to index offset 2^b -> concat [lo_part, hi_part]
        eq = np.concatenate([lo_part, hi_part])
    return eq


def _vec_mul_m61(arr_u64: np.ndarray, scalar: int) -> np.ndarray:
    """Exact vectorized (arr_u64 * scalar) mod (2^61 - 1) in pure NumPy (zero overflow!)."""
    # Split 61-bit operands into 30-bit low + 31-bit high: a = a0 + a1*2^30, b = b0 + b1*2^30
    # Wait: a0 < 2^30, a1 < 2^31 -> a1*b1 < 2^62 (fits in uint64!!), a0*b1 + a1*b0 < 2^62 (fits in uint64!!)
    mask30 = np.uint64((1 << 30) - 1)
    p64 = np.uint64(P)
    a0 = arr_u64 & mask30
    a1 = arr_u64 >> np.uint64(30)
    b0 = np.uint64(scalar & ((1 << 30) - 1))
    b1 = np.uint64(scalar >> 30)

    # prod = a0*b0 + (a0*b1 + a1*b0)*2^30 + (a1*b1)*2^60
    # Note: 2^61 == 1 mod P, so 2^60 * X: (X & 1)*2^60 + (X >> 1) mod P!
    p0 = a0 * b0  # < 2^60
    p1a = a0 * b1  # < 2^61
    p1b = a1 * b0  # < 2^61
    p2 = a1 * b1   # < 2^62

    # Reduce p1a*2^30: split at bit 31 -> (p1a & (2^31-1))<<30 + (p1a >> 31)
    m31 = np.uint64((1 << 31) - 1)
    t1a = ((p1a & m31) << np.uint64(30)) + (p1a >> np.uint64(31))
    t1b = ((p1b & m31) << np.uint64(30)) + (p1b >> np.uint64(31))
    # Reduce p2*2^60: (p2 & 1)<<60 + (p2 >> 1)
    t2 = ((p2 & np.uint64(1)) << np.uint64(60)) + (p2 >> np.uint64(1))

    # Sum with staged mod P reductions to stay strictly < 2^63
    s = p0 + t1a
    s = (s & p64) + (s >> np.uint64(61))
    s = s + t1b
    s = (s & p64) + (s >> np.uint64(61))
    s = s + t2
    s = (s & p64) + (s >> np.uint64(61))
    s = (s & p64) + (s >> np.uint64(61))
    s = np.where(s >= p64, s - p64, s)
    return s.astype(np.uint64)


def eq_eval_point(r_bits, idx: int) -> int:
    """Evaluate eq(r)[idx] mod P in O(log N) scalar operations."""
    acc = 1
    for b, rb in enumerate(r_bits):
        acc = (acc * (rb if ((idx >> b) & 1) else (1 - rb) % P)) % P
    return acc
