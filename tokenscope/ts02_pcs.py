"""
TokenScope TS02 Transparent Reed-Solomon Ligero Polynomial Commitment Scheme over F_{p^2}.

Commits a multilinear witness vector w[0..N-1] (padded to m x n power-of-2 matrix) via:
  1. Rate-1/8 Reed-Solomon encoding over F_{p^2} (radix-2 NTT, blowup=8, min distance 7/8).
  2. SHA-256 Merkle tree over the 8*n columns.
  3. Batch K-to-1 multilinear evaluation reduction (degree-2 Sumcheck over F_{p^2})
     followed by a single Ligero proximity + evaluation opening verified against a fixed
     protocol constant of t=128 Merkle-authenticated columns (Ligero-style RS PCS [CCS'17];
     >=106 provable bits under unique-decoding proximity gaps at rate 1/8 and ~122-bit
     field-limited soundness under Johnson-bound proximity gaps [BCIKS20 FOCS'20]).

Zero trusted setup, post-quantum hash-based, and mirrored identically in Rust/WASM.
"""
import hashlib
import struct
import numpy as np
from tokenscope.ts02_field import (
    P,
    FP2_ZERO,
    FP2_ONE,
    fp2_add,
    fp2_sub,
    fp2_mul,
    fp2_inv,
    fp2_arr_add,
    fp2_arr_sub,
    fp2_arr_mul,
    fp2_eq_table,
    fp2_rs_encode_rows,
    TS02Transcript,
)

RS_BLOWUP = 8
PCS_NUM_QUERIES = 128


def _hash_leaf(col_idx: int, col_bytes: bytes) -> bytes:
    return hashlib.sha256(b"TS02-LEAF:" + struct.pack("<I", col_idx) + col_bytes).digest()


def _hash_node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"TS02-NODE:" + left + right).digest()


class MerkleTree:
    """Binary SHA-256 Merkle tree over power-of-two leaf hashes."""
    def __init__(self, leaves: list):
        n = len(leaves)
        assert n >= 1 and (n & (n - 1)) == 0
        self.n = n
        self.levels = [list(leaves)]
        cur = leaves
        while len(cur) > 1:
            nxt = [_hash_node(cur[i], cur[i + 1]) for i in range(0, len(cur), 2)]
            self.levels.append(nxt)
            cur = nxt
        self.root = cur[0]

    def open(self, idx: int) -> list:
        path = []
        pos = idx
        for lvl in self.levels[:-1]:
            sib = pos ^ 1
            path.append(lvl[sib])
            pos >>= 1
        return path

    @staticmethod
    def verify(root: bytes, idx: int, leaf_hash: bytes, path: list) -> bool:
        h = leaf_hash
        pos = idx
        for sib in path:
            if (pos & 1) == 0:
                h = _hash_node(h, sib)
            else:
                h = _hash_node(sib, h)
            pos >>= 1
        return h == root


def choose_matrix_shape(n_elems: int):
    """Choose power-of-two (m, n) with m * n >= max(16, n_elems) balancing proof size."""
    total = 1 << max(4, (max(1, n_elems) - 1).bit_length())
    log_tot = total.bit_length() - 1
    # Make n slightly larger than m to keep column openings compact
    log_m = max(0, (log_tot - 2) // 2)
    m = 1 << log_m
    n = total // m
    return m, n


class LigeroCommitment:
    """Prover-side commitment state for a multilinear witness vector over F_{p^2}."""
    def __init__(self, witness_fp2: np.ndarray, blowup: int = RS_BLOWUP):
        assert witness_fp2.ndim == 2 and witness_fp2.shape[1] == 2
        self.orig_len = int(witness_fp2.shape[0])
        self.m, self.n = choose_matrix_shape(self.orig_len)
        self.total_len = self.m * self.n
        self.log_m = self.m.bit_length() - 1
        self.log_n = self.n.bit_length() - 1
        self.log_total = self.log_m + self.log_n
        self.blowup = blowup

        padded = np.zeros((self.total_len, 2), dtype=np.uint64)
        padded[: self.orig_len] = witness_fp2
        self.flat = padded
        self.matrix = padded.reshape(self.m, self.n, 2)
        self.codeword = fp2_rs_encode_rows(self.matrix, blowup=blowup)  # [m, blowup*n, 2]

        n_cols = self.n * blowup
        # Little-endian uint64 layout matches Rust/WASM byte order directly
        cw_le = np.ascontiguousarray(self.codeword.transpose(1, 0, 2), dtype="<u8")  # [n_cols, m, 2]
        self.cols_le = cw_le
        leaves = [_hash_leaf(j, cw_le[j].tobytes()) for j in range(n_cols)]
        self.tree = MerkleTree(leaves)
        self.root = self.tree.root

    def eval_mle(self, r_vec: list):
        """Evaluate multilinear extension at r_vec (length log_total, LSB-first) using sparse boolean support."""
        assert len(r_vec) == self.log_total
        return eval_mle_sparse_fp2(self.flat, r_vec)


def _sparse_eq_support(r_vec: list):
    """
    Exploit exact boolean (0 or 1) coordinates in r_vec (LSB-first).
    Returns (is_contiguous, base_offset, indices_or_len, eq_vals) where:
      - If all free bits form a contiguous prefix 0..k-1, is_contiguous=True and
        indices_or_len = 2^k, with support [base_offset : base_offset + 2^k].
      - Otherwise is_contiguous=False and indices_or_len is an int64 array of the
        2^m nonzero global indices.
    """
    free_bits = []
    free_vals = []
    base_off = 0
    for b, rv in enumerate(r_vec):
        if rv == FP2_ZERO:
            continue
        elif rv == FP2_ONE:
            base_off |= (1 << b)
        else:
            free_bits.append(b)
            free_vals.append(rv)

    m = len(free_bits)
    if m == 0:
        one = np.zeros((1, 2), dtype=np.uint64)
        one[0, 0] = 1
        return True, base_off, 1, one

    eq_small = fp2_eq_table(free_vals)  # [2^m, 2]
    if free_bits[-1] == m - 1:
        return True, base_off, 1 << m, eq_small

    # General scattered indices: base_off | sum_j ((idx >> j) & 1) << free_bits[j]
    idxs = np.full(1 << m, base_off, dtype=np.int64)
    step = 1
    for b in free_bits:
        bit_mask = ((np.arange(1 << m, dtype=np.int64) // step) & 1) << b
        idxs |= bit_mask
        step <<= 1
    return False, base_off, idxs, eq_small


def eval_mle_sparse_fp2(flat_fp2: np.ndarray, r_vec: list):
    """Evaluate multilinear extension of flat_fp2[0..2^d-1] at r_vec in O(2^m) where m = #non-boolean coords."""
    is_contig, base_off, idx_or_len, eq_small = _sparse_eq_support(r_vec)
    if is_contig:
        if idx_or_len == 1:
            return (int(flat_fp2[base_off, 0]), int(flat_fp2[base_off, 1]))
        return _dot_fp2(flat_fp2[base_off : base_off + idx_or_len], eq_small)
    return _dot_fp2(flat_fp2[idx_or_len], eq_small)


def eval_mle_sparse_m61(flat_m61: np.ndarray, r_vec: list):
    """Evaluate multilinear extension of 1D M61 uint64 vector flat_m61[0..2^d-1] at F_{p^2} point r_vec."""
    is_contig, base_off, idx_or_len, eq_small = _sparse_eq_support(r_vec)
    if is_contig:
        if idx_or_len == 1:
            return (int(flat_m61[base_off]), 0)
        vals = flat_m61[base_off : base_off + idx_or_len]
    else:
        vals = flat_m61[idx_or_len]
    from tokenscope.ts02_field import _m61_mul_u64_arr
    p0 = _m61_mul_u64_arr(vals, eq_small[:, 0])
    p1 = _m61_mul_u64_arr(vals, eq_small[:, 1])
    return (int(np.sum(p0, dtype=object) % P), int(np.sum(p1, dtype=object) % P))


def accumulate_batch_eq_fp2(total_len: int, gammas: list, claims: list) -> np.ndarray:
    """Compute g_comb(x) = sum_k gamma_k * eq(r_k, x) in O(sum_k 2^{free_bits(r_k)}) time."""
    g_comb = np.zeros((total_len, 2), dtype=np.uint64)
    for g_k, (r_k, _) in zip(gammas, claims):
        g_arr = np.array(g_k, dtype=np.uint64)
        is_contig, base_off, idx_or_len, eq_small = _sparse_eq_support(r_k)
        if is_contig:
            if idx_or_len == 1:
                cur = (int(g_comb[base_off, 0]), int(g_comb[base_off, 1]))
                nxt = fp2_add(cur, g_k)
                g_comb[base_off, 0] = nxt[0]
                g_comb[base_off, 1] = nxt[1]
            else:
                scaled = fp2_arr_mul(eq_small, g_arr)
                g_comb[base_off : base_off + idx_or_len] = fp2_arr_add(
                    g_comb[base_off : base_off + idx_or_len], scaled
                )
        else:
            scaled = fp2_arr_mul(eq_small, g_arr)
            g_comb[idx_or_len] = fp2_arr_add(g_comb[idx_or_len], scaled)
    return g_comb


def _mat_vec_left(u: np.ndarray, mat: np.ndarray) -> np.ndarray:
    """Compute u^T @ mat over F_{p^2}. u: [m, 2], mat: [m, n, 2] -> [n, 2]."""
    prod = fp2_arr_mul(u[:, None, :], mat)  # [m, n, 2]
    # Sum along axis 0 mod P (Python object reduction avoids uint64 overflow for large m)
    m = prod.shape[0]
    acc = prod[0].copy()
    for i in range(1, m):
        acc = fp2_arr_add(acc, prod[i])
    return acc


def _dot_fp2(a: np.ndarray, b: np.ndarray):
    prod = fp2_arr_mul(a, b)
    s0 = int(np.sum(prod[:, 0], dtype=object) % P)
    s1 = int(np.sum(prod[:, 1], dtype=object) % P)
    return (s0, s1)


def _eval_eq_point(r: list, x: list):
    """Evaluate eq(r, x) = prod_i (r_i * x_i + (1 - r_i) * (1 - x_i)) in F_{p^2}."""
    acc = FP2_ONE
    for ri, xi in zip(r, x):
        t1 = fp2_mul(ri, xi)
        t2 = fp2_mul(fp2_sub(FP2_ONE, ri), fp2_sub(FP2_ONE, xi))
        acc = fp2_mul(acc, fp2_add(t1, t2))
    return acc


def _prove_sumcheck_deg2(f_arr: np.ndarray, g_arr: np.ndarray, tr: TS02Transcript, tag: bytes):
    """
    Prove sum_x f(x) * g(x) over F_{p^2} via degree-2 Sumcheck.
    f_arr, g_arr: shape [2^k, 2] uint64.
    Returns (polys, r_chal, f_final, g_final) where polys is list of (s0, s1, s2).
    """
    N = int(f_arr.shape[0])
    k = N.bit_length() - 1
    f = f_arr.copy()
    g = g_arr.copy()
    polys = []
    r_chal = []

    for rnd in range(k):
        f0 = f[0::2]
        f1 = f[1::2]
        g0 = g[0::2]
        g1 = g[1::2]
        # Evaluate at t = 0, 1, 2: f(2) = 2*f1 - f0
        f2 = fp2_arr_sub(fp2_arr_add(f1, f1), f0)
        g2 = fp2_arr_sub(fp2_arr_add(g1, g1), g0)

        s0 = _dot_fp2(f0, g0)
        s1 = _dot_fp2(f1, g1)
        s2 = _dot_fp2(f2, g2)
        polys.append((s0, s1, s2))
        tr.absorb_fp2(tag + f":r{rnd}".encode(), (s0, s1, s2))
        ch = tr.squeeze_fp2(tag + f":c{rnd}".encode())
        r_chal.append(ch)

        ch_arr = np.array(ch, dtype=np.uint64)
        df = fp2_arr_sub(f1, f0)
        dg = fp2_arr_sub(g1, g0)
        f = fp2_arr_add(f0, fp2_arr_mul(df, ch_arr))
        g = fp2_arr_add(g0, fp2_arr_mul(dg, ch_arr))

    f_fin = (int(f[0, 0]), int(f[0, 1]))
    g_fin = (int(g[0, 0]), int(g[0, 1]))
    tr.absorb_fp2(tag + b":fin", (f_fin, g_fin))
    return polys, r_chal, f_fin, g_fin


def verify_sumcheck_deg2(claimed_sum, polys: list, tr: TS02Transcript, tag: bytes, k: int):
    """Verify degree-2 Sumcheck over F_{p^2}. Returns (ok, msg, r_chal, final_claim)."""
    if len(polys) != k:
        return False, f"{tag.decode()}: expected {k} rounds, got {len(polys)}", [], FP2_ZERO
    inv2_fp2 = ( (P + 1) >> 1, 0 )
    exp = claimed_sum
    r_chal = []
    for rnd, poly in enumerate(polys):
        if len(poly) != 3:
            return False, f"{tag.decode()}: round {rnd} wrong degree", r_chal, FP2_ZERO
        s0, s1, s2 = tuple(poly[0]), tuple(poly[1]), tuple(poly[2])
        if (s0[0] >= P or s0[1] >= P or s1[0] >= P or s1[1] >= P or s2[0] >= P or s2[1] >= P):
            return False, f"{tag.decode()}: non-canonical element in round {rnd}", r_chal, FP2_ZERO
        if fp2_add(s0, s1) != exp:
            return False, f"{tag.decode()}: round {rnd} sum mismatch", r_chal, FP2_ZERO
        tr.absorb_fp2(tag + f":r{rnd}".encode(), (s0, s1, s2))
        ch = tr.squeeze_fp2(tag + f":c{rnd}".encode())
        r_chal.append(ch)
        # Quadratic interpolation through (0, s0), (1, s1), (2, s2):
        # c2 = (s2 - 2*s1 + s0) / 2, c1 = s1 - s0 - c2
        c2 = fp2_mul(fp2_add(fp2_sub(s2, fp2_add(s1, s1)), s0), inv2_fp2)
        c1 = fp2_sub(fp2_sub(s1, s0), c2)
        exp = fp2_add(s0, fp2_mul(ch, fp2_add(c1, fp2_mul(ch, c2))))
    return True, "ok", r_chal, exp


def pcs_batch_open(
    comm: LigeroCommitment,
    claims: list,
    tr: TS02Transcript,
    tag: bytes = b"pcs",
    num_queries: int = PCS_NUM_QUERIES,
) -> dict:
    """
    Soundly open K multilinear claims [(r_vec_k, v_k), ...] against LigeroCommitment `comm`.
    Step 1: Reduce all K claims to 1 single point (r_star, v_star) via degree-2 Sumcheck.
    Step 2: Open (u_prox -> w_prox) and (eq(r_star_high) -> w_eval) against Merkle columns.
    """
    K = len(claims)
    assert K >= 1
    gammas = tr.squeeze_fp2_vec(tag + b":batch_gamma", K)

    # Build combined eq vector in O(sum_k |slice_k|): g(x) = sum_k gamma_k * eq(r_k, x)
    g_comb = accumulate_batch_eq_fp2(comm.total_len, gammas, claims)

    batch_polys, r_star, w_star, g_star = _prove_sumcheck_deg2(comm.flat, g_comb, tr, tag + b":k21")

    # Ligero proximity vector u_prox = [1, rho, rho^2, ..., rho^{m-1}]
    rho = tr.squeeze_fp2(tag + b":prox_rho")
    u_prox = np.empty((comm.m, 2), dtype=np.uint64)
    cur = FP2_ONE
    for i in range(comm.m):
        u_prox[i, 0], u_prox[i, 1] = cur
        cur = fp2_mul(cur, rho)

    eq_high = fp2_eq_table(r_star[comm.log_n :])  # [m, 2]
    w_prox = _mat_vec_left(u_prox, comm.matrix)   # [n, 2]
    w_eval = _mat_vec_left(eq_high, comm.matrix)  # [n, 2]

    tr.absorb_bytes(tag + b":w_prox", np.ascontiguousarray(w_prox, dtype="<u8").tobytes())
    tr.absorb_bytes(tag + b":w_eval", np.ascontiguousarray(w_eval, dtype="<u8").tobytes())

    if num_queries != PCS_NUM_QUERIES:
        raise ValueError(f"pcs: num_queries must equal protocol constant {PCS_NUM_QUERIES}, got {num_queries}")
    tr.absorb_bytes(tag + b":nq", struct.pack("<I", PCS_NUM_QUERIES))
    n_cols = comm.n * comm.blowup
    q_indices = tr.squeeze_indices(tag + b":col_q", PCS_NUM_QUERIES, n_cols)

    opened_cols = []
    for j in q_indices:
        col_vals = comm.cols_le[j]  # [m, 2] uint64
        path = comm.tree.open(j)
        opened_cols.append({
            "idx": int(j),
            "col": col_vals.tolist(),
            "path": [p.hex() for p in path],
        })

    return {
        "m": comm.m,
        "n": comm.n,
        "blowup": comm.blowup,
        "batch_polys": batch_polys,
        "w_star": w_star,
        "g_star": g_star,
        "w_prox": w_prox.tolist(),
        "w_eval": w_eval.tolist(),
        "opened_cols": opened_cols,
    }


def pcs_batch_verify(
    merkle_root: bytes,
    claims: list,
    opening: dict,
    tr: TS02Transcript,
    tag: bytes = b"pcs",
    num_queries: int = PCS_NUM_QUERIES,
    expected_total: int = None,
):
    """Verify a Ligero PCS batch opening against merkle_root."""
    m = int(opening["m"])
    n = int(opening["n"])
    blowup = int(opening["blowup"])
    if m < 1 or n < 1 or (m & (m - 1)) != 0 or (n & (n - 1)) != 0 or blowup != RS_BLOWUP:
        return False, "pcs: invalid matrix shape or blowup"
    if expected_total is not None and m * n != int(expected_total):
        return False, f"pcs: matrix size mismatch ({m}*{n} != {expected_total})"
    if num_queries != PCS_NUM_QUERIES:
        return False, f"pcs: num_queries must equal protocol constant {PCS_NUM_QUERIES} (got {num_queries})"
    log_m = m.bit_length() - 1
    log_n = n.bit_length() - 1
    log_tot = log_m + log_n

    K = len(claims)
    gammas = tr.squeeze_fp2_vec(tag + b":batch_gamma", K)

    claimed_sum = FP2_ZERO
    for g_k, (r_k, v_k) in zip(gammas, claims):
        if len(r_k) != log_tot:
            return False, "pcs: claim point length mismatch"
        claimed_sum = fp2_add(claimed_sum, fp2_mul(g_k, v_k))

    ok, msg, r_star, exp_final = verify_sumcheck_deg2(
        claimed_sum, opening["batch_polys"], tr, tag + b":k21", log_tot
    )
    if not ok:
        return False, msg

    w_star = tuple(opening["w_star"])
    g_star = tuple(opening["g_star"])
    if w_star[0] >= P or w_star[1] >= P or g_star[0] >= P or g_star[1] >= P:
        return False, "pcs: non-canonical k21 final"
    tr.absorb_fp2(tag + b":k21:fin", (w_star, g_star))
    if fp2_mul(w_star, g_star) != exp_final:
        return False, "pcs: k21 final product mismatch"

    # Independently check g_star == sum_k gamma_k * eq(r_k, r_star)
    ver_g = FP2_ZERO
    for g_k, (r_k, _) in zip(gammas, claims):
        ver_g = fp2_add(ver_g, fp2_mul(g_k, _eval_eq_point(r_k, r_star)))
    if ver_g != g_star:
        return False, "pcs: k21 eq combiner mismatch"

    rho = tr.squeeze_fp2(tag + b":prox_rho")
    u_prox = np.empty((m, 2), dtype=np.uint64)
    cur = FP2_ONE
    for i in range(m):
        u_prox[i, 0], u_prox[i, 1] = cur
        cur = fp2_mul(cur, rho)

    eq_high = fp2_eq_table(r_star[log_n:])
    eq_low = fp2_eq_table(r_star[:log_n])

    w_prox = np.asarray(opening["w_prox"], dtype=np.uint64)
    w_eval = np.asarray(opening["w_eval"], dtype=np.uint64)
    if w_prox.shape != (n, 2) or w_eval.shape != (n, 2):
        return False, "pcs: invalid w_prox/w_eval shape"
    if np.any(w_prox >= P) or np.any(w_eval >= P):
        return False, "pcs: non-canonical field element in w_prox/w_eval"

    tr.absorb_bytes(tag + b":w_prox", np.ascontiguousarray(w_prox, dtype="<u8").tobytes())
    tr.absorb_bytes(tag + b":w_eval", np.ascontiguousarray(w_eval, dtype="<u8").tobytes())

    # Check inner product <w_eval, eq_low> == w_star
    if _dot_fp2(w_eval, eq_low) != w_star:
        return False, "pcs: evaluation inner product mismatch"

    # Encode w_prox and w_eval via RS NTT to check every queried column
    cw_check = fp2_rs_encode_rows(np.stack([w_prox, w_eval], axis=0), blowup=blowup)
    cw_prox = cw_check[0]
    cw_eval = cw_check[1]

    tr.absorb_bytes(tag + b":nq", struct.pack("<I", PCS_NUM_QUERIES))
    n_cols = n * blowup
    expected_depth = n_cols.bit_length() - 1
    q_indices = tr.squeeze_indices(tag + b":col_q", PCS_NUM_QUERIES, n_cols)
    opened_cols = opening["opened_cols"]
    if len(opened_cols) != PCS_NUM_QUERIES:
        return False, f"pcs: wrong number of opened columns ({len(opened_cols)} != {PCS_NUM_QUERIES})"

    for q_idx, item in zip(q_indices, opened_cols):
        if int(item["idx"]) != q_idx:
            return False, f"pcs: queried column index mismatch ({item['idx']} != {q_idx})"
        col = np.asarray(item["col"], dtype=np.uint64)
        if col.shape != (m, 2) or np.any(col >= P):
            return False, "pcs: malformed or non-canonical opened column"
        col_le = np.ascontiguousarray(col, dtype="<u8")
        leaf_h = _hash_leaf(q_idx, col_le.tobytes())
        path = [bytes.fromhex(h) for h in item["path"]]
        if len(path) != expected_depth:
            return False, f"pcs: merkle path depth mismatch ({len(path)} != {expected_depth})"
        if not MerkleTree.verify(merkle_root, q_idx, leaf_h, path):
            return False, f"pcs: merkle path verification failed at col {q_idx}"

        lhs_prox = _dot_fp2(u_prox, col)
        rhs_prox = (int(cw_prox[q_idx, 0]), int(cw_prox[q_idx, 1]))
        if lhs_prox != rhs_prox:
            return False, f"pcs: proximity consistency failed at col {q_idx}"

        lhs_eval = _dot_fp2(eq_high, col)
        rhs_eval = (int(cw_eval[q_idx, 0]), int(cw_eval[q_idx, 1]))
        if lhs_eval != rhs_eval:
            return False, f"pcs: evaluation consistency failed at col {q_idx}"

    return True, "ok"
