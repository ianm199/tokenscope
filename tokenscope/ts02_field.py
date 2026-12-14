"""
TokenScope TS02 Extension Field F_{p^2} (p = 2^61 - 1, u^2 + 1 = 0),
Radix-2 NTT over the 2^62 multiplicative subgroup of F_{p^2}*, and
domain-separated SHA-256 Fiat-Shamir transcript (~122-bit soundness per challenge).

Key algebraic fact:
  p = 2^61 - 1 == 3 (mod 4), so -1 is a quadratic non-residue in F_p and
  F_{p^2} = F_p[u] / (u^2 + 1) is a field of order p^2 ~ 2^122.
  Moreover, |F_{p^2}*| = p^2 - 1 = (p - 1)(p + 1) = 2^62 * (2^60 - 1),
  giving exact primitive 2^k-th roots of unity for every k <= 62!
"""
import hashlib
import struct
import numpy as np

P = (1 << 61) - 1
INV2 = (P + 1) >> 1
ORDER_ODD_PART = (1 << 60) - 1  # (p^2 - 1) // 2^62


def m61_add(a: int, b: int) -> int:
    s = a + b
    return s - P if s >= P else s


def m61_sub(a: int, b: int) -> int:
    s = a - b
    return s + P if s < 0 else s


def m61_mul(a: int, b: int) -> int:
    return (a * b) % P


def m61_from_i64(v: int) -> int:
    r = int(v) % P
    return r if r >= 0 else r + P


# ---------- Scalar F_{p^2} operations (represented as 2-tuple (a0, a1) with 0 <= a0, a1 < P) ----------

FP2_ZERO = (0, 0)
FP2_ONE = (1, 0)


def fp2_from_i64(v: int):
    return (m61_from_i64(v), 0)


def fp2_add(a, b):
    return (m61_add(a[0], b[0]), m61_add(a[1], b[1]))


def fp2_sub(a, b):
    return (m61_sub(a[0], b[0]), m61_sub(a[1], b[1]))


def fp2_neg(a):
    return (0 if a[0] == 0 else P - a[0], 0 if a[1] == 0 else P - a[1])


def fp2_mul(a, b):
    a0, a1 = a
    b0, b1 = b
    c0 = (a0 * b0 - a1 * b1) % P
    c1 = (a0 * b1 + a1 * b0) % P
    return (c0, c1)


def fp2_sq(a):
    a0, a1 = a
    c0 = (a0 * a0 - a1 * a1) % P
    c1 = (2 * a0 * a1) % P
    return (c0, c1)


def fp2_inv(a):
    a0, a1 = a
    if a0 == 0 and a1 == 0:
        raise ZeroDivisionError("Zero inversion in F_{p^2}")
    norm = (a0 * a0 + a1 * a1) % P
    inv_n = pow(norm, P - 2, P)
    return ((a0 * inv_n) % P, ((P - a1) * inv_n) % P)


def fp2_pow(a, exp: int):
    res = FP2_ONE
    base = a
    e = int(exp)
    while e > 0:
        if e & 1:
            res = fp2_mul(res, base)
        base = fp2_sq(base)
        e >>= 1
    return res


def _find_canonical_2adic_generator():
    # Smallest (a, 1) that is a quadratic non-residue in F_{p^2}* -> raised to ORDER_ODD_PART
    # yields an exact primitive 2^62-th root of unity.
    half_ord = (P * P - 1) >> 1
    for a in range(1, 100):
        cand = (a, 1)
        if fp2_pow(cand, half_ord) == (P - 1, 0):
            return cand, fp2_pow(cand, ORDER_ODD_PART)
    raise RuntimeError("Failed to locate F_{p^2} 2-adic generator")


CANONICAL_QNR_FP2, ROOT_2_62 = _find_canonical_2adic_generator()


def primitive_root_of_unity(n: int):
    """Return canonical primitive n-th root of unity in F_{p^2} for power-of-two n <= 2^62."""
    assert n >= 1 and (n & (n - 1)) == 0
    k = n.bit_length() - 1
    return fp2_pow(ROOT_2_62, 1 << (62 - k))


# ---------- Vectorized NumPy F_{p^2} operations (arrays of shape (..., 2) dtype=object or uint64) ----------

def _m61_mul_u64_arr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact (a * b) mod (2^61 - 1) for uint64 arrays < P using 30/31-bit split (zero overflow)."""
    a0 = a & np.uint64(0x7FFFFFFF)
    a1 = a >> np.uint64(31)
    b0 = b & np.uint64(0x7FFFFFFF)
    b1 = b >> np.uint64(31)
    # a*b = a0*b0 + ((a0*b1 + a1*b0) << 31) + (a1*b1 << 62)
    # mod (2^61 - 1): 2^62 == 2, and (mid << 31) == ((mid & 0x3FFFFFFF) << 31) + (mid >> 30)
    lo = a0 * b0  # < 2^62
    mid = a0 * b1 + a1 * b0  # < 2^62
    hi = a1 * b1  # < 2^60
    mid_lo = (mid & np.uint64(0x3FFFFFFF)) << np.uint64(31)
    mid_hi = mid >> np.uint64(30)
    # Reduce lo first
    s = (lo & np.uint64(P)) + (lo >> np.uint64(61))
    s = s + mid_lo + mid_hi + (hi << np.uint64(1))
    # Two Mersenne folds
    s = (s & np.uint64(P)) + (s >> np.uint64(61))
    s = (s & np.uint64(P)) + (s >> np.uint64(61))
    return np.where(s >= np.uint64(P), s - np.uint64(P), s)


def fp2_arr_add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    s = a + b
    return np.where(s >= np.uint64(P), s - np.uint64(P), s)


def fp2_arr_sub(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.where(a >= b, a - b, a + (np.uint64(P) - b))


def fp2_arr_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a0, a1 = a[..., 0], a[..., 1]
    b0, b1 = b[..., 0], b[..., 1]
    t0 = _m61_mul_u64_arr(a0, b0)
    t1 = _m61_mul_u64_arr(a1, b1)
    t2 = _m61_mul_u64_arr(a0, b1)
    t3 = _m61_mul_u64_arr(a1, b0)
    c0 = np.where(t0 >= t1, t0 - t1, t0 + (np.uint64(P) - t1))
    c1 = t2 + t3
    c1 = np.where(c1 >= np.uint64(P), c1 - np.uint64(P), c1)
    return np.stack([c0, c1], axis=-1)


def fp2_arr_from_i64(arr: np.ndarray) -> np.ndarray:
    a64 = np.asarray(arr, dtype=np.int64)
    mod = np.remainder(a64, P)
    mod = np.where(mod < 0, mod + P, mod).astype(np.uint64)
    out = np.zeros(mod.shape + (2,), dtype=np.uint64)
    out[..., 0] = mod
    return out


def fp2_eq_table(r_vec: list, length: int = None) -> np.ndarray:
    """Build exact multilinear equality table eq(r_vec, x) over F_{p^2}, shape [2^k, 2] uint64 (r_vec[0] = LSB)."""
    tbl = np.zeros((1, 2), dtype=np.uint64)
    tbl[0, 0] = 1
    for bit_r in r_vec:
        r_arr = np.array(bit_r, dtype=np.uint64)
        one_minus_r = np.array(fp2_sub(FP2_ONE, bit_r), dtype=np.uint64)
        lo = fp2_arr_mul(tbl, one_minus_r)
        hi = fp2_arr_mul(tbl, r_arr)
        tbl = np.concatenate([lo, hi], axis=0)
    if length is not None:
        return tbl[:length]
    return tbl


def fp2_ntt_rows(rows: np.ndarray, inverse: bool = False) -> np.ndarray:
    """
    Batched radix-2 Cooley-Tukey NTT over F_{p^2} along the last polynomial axis.
    rows: uint64 array of shape [M, N, 2] where N is a power of 2.
    """
    M, N, two = rows.shape
    assert two == 2 and (N & (N - 1)) == 0
    if N == 1:
        return rows.copy()

    logn = N.bit_length() - 1
    # Bit-reversal permutation
    idx = np.arange(N, dtype=np.int64)
    rev = np.zeros(N, dtype=np.int64)
    for _ in range(logn):
        rev = (rev << 1) | (idx & 1)
        idx >>= 1
    a = rows[:, rev, :].copy()

    omega_full = primitive_root_of_unity(N)
    if inverse:
        omega_full = fp2_inv(omega_full)

    half = 1
    while half < N:
        step = half << 1
        w_step = fp2_pow(omega_full, N // step)
        # Precompute twiddles [1, w_step, w_step^2, ..., w_step^(half-1)]
        tw = np.empty((half, 2), dtype=np.uint64)
        cur = FP2_ONE
        for j in range(half):
            tw[j, 0] = cur[0]
            tw[j, 1] = cur[1]
            cur = fp2_mul(cur, w_step)

        a_view = a.reshape(M, N // step, step, 2)
        u = a_view[:, :, :half, :].copy()
        v = fp2_arr_mul(a_view[:, :, half:, :], tw[None, None, :, :])
        a_view[:, :, :half, :] = fp2_arr_add(u, v)
        a_view[:, :, half:, :] = fp2_arr_sub(u, v)
        half = step

    if inverse:
        inv_n = fp2_inv((N % P, 0))
        inv_n_arr = np.array(inv_n, dtype=np.uint64)
        a = fp2_arr_mul(a, inv_n_arr)
    return a


def fp2_rs_encode_rows(msg_rows: np.ndarray, blowup: int = 8) -> np.ndarray:
    """
    Rate-(1/blowup) Reed-Solomon encoding over F_{p^2} via padded NTT.
    msg_rows: [M, n, 2] -> codeword [M, blowup * n, 2] with minimum distance (1 - 1/blowup) * blowup * n + 1.
    """
    M, n, two = msg_rows.shape
    assert two == 2 and (n & (n - 1)) == 0 and (blowup & (blowup - 1)) == 0
    padded = np.zeros((M, n * blowup, 2), dtype=np.uint64)
    padded[:, :n, :] = msg_rows
    return fp2_ntt_rows(padded, inverse=False)


# ---------- Domain-separated SHA-256 Fiat-Shamir Transcript over F_{p^2} ----------

class TS02Transcript:
    """Domain-separated SHA-256 Fiat-Shamir sponge squeezing 122-bit F_{p^2} challenges."""
    def __init__(self, domain_sep: bytes = b"TOKENSCOPE-TS02-FP2"):
        self.state = hashlib.sha256(b"TS02-INIT:" + domain_sep).digest()
        self.ctr = 0

    def absorb_bytes(self, label: bytes, data: bytes):
        h = hashlib.sha256()
        h.update(b"A")
        h.update(self.state)
        h.update(struct.pack("<I", len(label)))
        h.update(label)
        h.update(struct.pack("<Q", len(data)))
        h.update(data)
        self.state = h.digest()

    def absorb_u64(self, label: bytes, vals):
        if isinstance(vals, int):
            vals = (vals,)
        raw = b"".join(struct.pack("<Q", int(v)) for v in vals)
        self.absorb_bytes(label, raw)

    def absorb_fp2(self, label: bytes, vals):
        if isinstance(vals, tuple) and len(vals) == 2 and isinstance(vals[0], int):
            vals = (vals,)
        raw = b"".join(struct.pack("<QQ", int(v[0]), int(v[1])) for v in vals)
        self.absorb_bytes(label, raw)

    def absorb_i32(self, label: bytes, vals):
        arr = np.asarray(vals, dtype="<i4")
        self.absorb_bytes(label, arr.tobytes())

    def _squeeze_m61(self, label: bytes) -> int:
        while True:
            h = hashlib.sha256()
            h.update(b"S")
            h.update(self.state)
            h.update(struct.pack("<I", len(label)))
            h.update(label)
            h.update(struct.pack("<Q", self.ctr))
            digest = h.digest()
            self.ctr += 1
            self.state = hashlib.sha256(b"R" + self.state + digest).digest()
            v = struct.unpack("<Q", digest[:8])[0] & P
            if v < P:
                return v

    def squeeze_fp2(self, label: bytes):
        c0 = self._squeeze_m61(label + b":0")
        c1 = self._squeeze_m61(label + b":1")
        return (c0, c1)

    def squeeze_fp2_vec(self, label: bytes, n: int):
        return [self.squeeze_fp2(label + f"[{i}]".encode()) for i in range(n)]

    def squeeze_indices(self, label: bytes, count: int, domain_size: int):
        """Squeeze `count` uniform indices in [0, domain_size) via rejection sampling."""
        assert domain_size >= 1
        mask = (1 << (domain_size - 1).bit_length()) - 1
        out = []
        while len(out) < count:
            v = self._squeeze_m61(label) & mask
            if v < domain_size:
                out.append(int(v))
        return out
