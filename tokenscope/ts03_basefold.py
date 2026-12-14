"""
TokenScope TS03 BaseFold Polynomial Commitment Scheme over M61 / F_{p^2}.

Implements Zeilberger-Chen-Fisch (CRYPTO'24) BaseFold over the rate-1/8 Reed-Solomon
foldable code in F_{p^2} (p = 2^61 - 1, u^2 + 1 = 0, exact 2^62 roots of unity):

  - Witness vectors live in M61 (8 B/elem) or F_{p^2} (16 B/elem); challenges and
    folding run in F_{p^2} (~122-bit field soundness).
  - Bit-reversed Radix-2 NTT encodes multilinear boolean-hypercube evaluations directly
    into a rate-1/8 Reed-Solomon codeword whose 2-to-1 FRI fold at challenge alpha
    matches MSB multilinear folding (1 - alpha) * m_L + alpha * m_R identically.
  - Interleaved MSB-first degree-2 Sumcheck proves K-to-1 batched multilinear claims
    directly inside the BaseFold folding loop (zero separate K-to-1 Sumcheck).
  - 8-to-1 (fold_k = 3) coset Merkle grouping with deduplicated bottom-up SHA-256
    Merkle multi-proofs yields O(log^2 N) polylog proofs verified in milliseconds in
    zero-dependency Rust/WASM.
  - Fixed protocol constants: blowup = 8 (rate 1/8), num_queries = 128 (~106-bit query
    soundness in the unique-decoding regime; ~85-bit BCIKS20 fold-phase soundness at
    N = 2^29 over |F_{p^2}| = 2^122).
"""
import hashlib
import struct
import numpy as np

from tokenscope.ts02_field import (
    P,
    INV2,
    FP2_ZERO,
    FP2_ONE,
    fp2_add,
    fp2_sub,
    fp2_mul,
    fp2_inv,
    fp2_pow,
    fp2_arr_add,
    fp2_arr_sub,
    fp2_arr_mul,
    fp2_eq_table,
    fp2_ntt_rows,
    primitive_root_of_unity,
    TS02Transcript,
)
from tokenscope.ts02_pcs import (
    _dot_fp2,
    _eval_eq_point,
    eval_mle_sparse_fp2,
    eval_mle_sparse_m61,
    accumulate_batch_eq_fp2,
)

BASEFOLD_BLOWUP = 8
BASEFOLD_NUM_QUERIES = 128
BASEFOLD_FOLD_LOG = 3  # 8-to-1 coset Merkle grouping
BASEFOLD_MIN_STOP_LOG = 4


def basefold_stop_log(log_n: int, fold_log: int = BASEFOLD_FOLD_LOG) -> int:
    """Choose stop_log >= BASEFOLD_MIN_STOP_LOG so (log_n - stop_log) is a multiple of fold_log."""
    if log_n <= BASEFOLD_MIN_STOP_LOG:
        return log_n
    rem = (log_n - BASEFOLD_MIN_STOP_LOG) % fold_log
    stop = BASEFOLD_MIN_STOP_LOG + rem
    return min(stop, log_n)


def _bitrev_indices(n: int) -> np.ndarray:
    logn = n.bit_length() - 1
    idx = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for _ in range(logn):
        rev = (rev << 1) | (idx & 1)
        idx >>= 1
    return rev


def basefold_encode(msg_fp2: np.ndarray, blowup: int = BASEFOLD_BLOWUP) -> np.ndarray:
    """
    Encode multilinear evaluation vector msg_fp2[0..2^d-1] (shape [N, 2] uint64)
    into its BaseFold rate-(1/blowup) Reed-Solomon codeword of length blowup * N.
    """
    assert msg_fp2.ndim == 2 and msg_fp2.shape[1] == 2
    n = int(msg_fp2.shape[0])
    assert n >= 1 and (n & (n - 1)) == 0
    rev = _bitrev_indices(n)
    padded = np.zeros((1, n * blowup, 2), dtype=np.uint64)
    padded[0, rev, :] = msg_fp2
    return fp2_ntt_rows(padded, inverse=False)[0]


def _basefold_fold_step_vec(cw: np.ndarray, alpha) -> np.ndarray:
    """
    Fold BaseFold RS codeword cw (length M, even) by MSB challenge alpha in F_{p^2}:
      c_L[j] = (cw[j] + cw[j + M/2]) / 2
      c_R[j] = (cw[j] - cw[j + M/2]) / (2 * omega_M^j)
      out[j] = (1 - alpha) * c_L[j] + alpha * c_R[j]
    """
    M = int(cw.shape[0])
    half = M >> 1
    c0 = cw[:half]
    c1 = cw[half:]

    inv2_arr = np.array((INV2, 0), dtype=np.uint64)
    c_L = fp2_arr_mul(fp2_arr_add(c0, c1), inv2_arr)
    diff = fp2_arr_sub(c0, c1)

    omega_inv = fp2_inv(primitive_root_of_unity(M))
    # Build twiddles inv_2 * omega_inv^j for j = 0..half-1 using vectorized doubling
    tw = _build_geom_fp2(half, (INV2, 0), omega_inv)
    c_R = fp2_arr_mul(diff, tw)

    one_m_a = np.array(fp2_sub(FP2_ONE, alpha), dtype=np.uint64)
    a_arr = np.array(alpha, dtype=np.uint64)
    return fp2_arr_add(fp2_arr_mul(c_L, one_m_a), fp2_arr_mul(c_R, a_arr))


def _build_geom_fp2(length: int, start, step) -> np.ndarray:
    """Build [start * step^0, start * step^1, ..., start * step^(length-1)] via doubling."""
    out = np.empty((length, 2), dtype=np.uint64)
    if length == 0:
        return out
    out[0, 0], out[0, 1] = start
    filled = 1
    p_step = step
    while filled < length:
        take = min(filled, length - filled)
        mult = np.array(p_step, dtype=np.uint64)
        out[filled : filled + take] = fp2_arr_mul(out[:take], mult)
        filled += take
        p_step = fp2_mul(p_step, p_step)
    return out


def basefold_fold_coset_scalar(coset_vals: list, coset_idx: int, cw_len: int, alphas: list):
    """
    Verifier-side scalar fold of a K = 2^(len(alphas)) coset at index coset_idx
    inside a codeword of length cw_len. Matches `_basefold_fold_step_vec` bit-for-bit.
    """
    fold_k = len(alphas)
    K = 1 << fold_k
    assert len(coset_vals) == K
    inv2_fp2 = (INV2, 0)
    cur = list(coset_vals)
    cur_m = cw_len
    stride = cw_len >> fold_k  # M' = cw_len / K
    for r, alpha in enumerate(alphas):
        half_k = len(cur) >> 1
        omega_inv = fp2_inv(primitive_root_of_unity(cur_m))
        one_m_a = fp2_sub(FP2_ONE, alpha)
        nxt = []
        for t in range(half_k):
            pos = coset_idx + t * stride
            w_inv = fp2_pow(omega_inv, pos)
            u = cur[t]
            v = cur[t + half_k]
            c_L = fp2_mul(fp2_add(u, v), inv2_fp2)
            c_R = fp2_mul(fp2_mul(fp2_sub(u, v), inv2_fp2), w_inv)
            nxt.append(fp2_add(fp2_mul(one_m_a, c_L), fp2_mul(alpha, c_R)))
        cur = nxt
        cur_m >>= 1
    return cur[0]


# ---------- Domain-separated SHA-256 Coset Merkle Tree with Multi-Proofs ----------

def _bf_hash_leaf(coset_idx: int, coset_bytes: bytes) -> bytes:
    return hashlib.sha256(b"TS03-BF-LEAF:" + struct.pack("<I", coset_idx) + coset_bytes).digest()


def _bf_hash_node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"TS03-BF-NODE:" + left + right).digest()


class CosetMerkleTree:
    """Binary SHA-256 Merkle tree over K-element F_{p^2} cosets with exact multi-proofs."""
    def __init__(self, codeword_fp2: np.ndarray, fold_log: int = BASEFOLD_FOLD_LOG):
        M = int(codeword_fp2.shape[0])
        K = 1 << fold_log
        assert M >= K and (M % K) == 0
        self.cw_len = M
        self.fold_log = fold_log
        self.k = K
        self.n_leaves = M // K
        # Coset j holds [cw[j + 0*n_leaves], cw[j + 1*n_leaves], ..., cw[j + (K-1)*n_leaves]]
        cosets = np.ascontiguousarray(
            codeword_fp2.reshape(K, self.n_leaves, 2).transpose(1, 0, 2),
            dtype="<u8",
        )
        self.cosets_le = cosets  # [n_leaves, K, 2]
        leaves = [_bf_hash_leaf(j, cosets[j].tobytes()) for j in range(self.n_leaves)]
        self.depth = self.n_leaves.bit_length() - 1
        self.levels = [leaves]
        cur = leaves
        while len(cur) > 1:
            nxt = [_bf_hash_node(cur[i], cur[i + 1]) for i in range(0, len(cur), 2)]
            self.levels.append(nxt)
            cur = nxt
        self.root = cur[0]

    def open_multi(self, unique_sorted_indices: list) -> dict:
        """
        Build a minimal deduplicated Merkle multi-proof for unique_sorted_indices.
        Returns {"cosets": [...], "aux_hashes": [bytes, ...]}.
        """
        cosets = [self.cosets_le[j].tolist() for j in unique_sorted_indices]
        aux_hashes = []
        cur_indices = list(unique_sorted_indices)
        for lvl in range(self.depth):
            nxt_indices = []
            i = 0
            n_cur = len(cur_indices)
            while i < n_cur:
                idx = cur_indices[i]
                sib = idx ^ 1
                if (idx & 1) == 0 and (i + 1) < n_cur and cur_indices[i + 1] == sib:
                    # Both children present
                    nxt_indices.append(idx >> 1)
                    i += 2
                else:
                    aux_hashes.append(self.levels[lvl][sib])
                    nxt_indices.append(idx >> 1)
                    i += 1
            cur_indices = nxt_indices
        return {"cosets": cosets, "aux_hashes": aux_hashes}

    @staticmethod
    def verify_multi(
        root: bytes,
        n_leaves: int,
        k: int,
        unique_sorted_indices: list,
        cosets: list,
        aux_hashes: list,
    ):
        """Verify minimal deduplicated Merkle multi-proof and canonical < P values."""
        if len(cosets) != len(unique_sorted_indices):
            return False, "coset count mismatch"
        if n_leaves < 1 or (n_leaves & (n_leaves - 1)) != 0:
            return False, "invalid n_leaves"
        depth = n_leaves.bit_length() - 1

        cur_pairs = []
        for idx, coset in zip(unique_sorted_indices, cosets):
            if idx < 0 or idx >= n_leaves:
                return False, "coset index out of bounds"
            if len(coset) != k:
                return False, "coset width mismatch"
            buf = bytearray(k * 16)
            for t, pair in enumerate(coset):
                a0, a1 = int(pair[0]), int(pair[1])
                if a0 < 0 or a0 >= P or a1 < 0 or a1 >= P:
                    return False, "non-canonical Fp2 element in opened coset"
                struct.pack_into("<QQ", buf, t * 16, a0, a1)
            cur_pairs.append((idx, _bf_hash_leaf(idx, bytes(buf))))

        aux_ptr = 0
        for _ in range(depth):
            nxt_pairs = []
            i = 0
            n_cur = len(cur_pairs)
            while i < n_cur:
                idx, h = cur_pairs[i]
                sib = idx ^ 1
                if (idx & 1) == 0 and (i + 1) < n_cur and cur_pairs[i + 1][0] == sib:
                    h_parent = _bf_hash_node(h, cur_pairs[i + 1][1])
                    nxt_pairs.append((idx >> 1, h_parent))
                    i += 2
                else:
                    if aux_ptr >= len(aux_hashes):
                        return False, "missing aux hash in Merkle multi-proof"
                    sib_h = aux_hashes[aux_ptr]
                    aux_ptr += 1
                    if len(sib_h) != 32:
                        return False, "invalid aux hash length"
                    h_parent = _bf_hash_node(h, sib_h) if (idx & 1) == 0 else _bf_hash_node(sib_h, h)
                    nxt_pairs.append((idx >> 1, h_parent))
                    i += 1
            cur_pairs = nxt_pairs

        if aux_ptr != len(aux_hashes):
            return False, "trailing unused aux hashes in Merkle multi-proof"
        if len(cur_pairs) != 1 or cur_pairs[0][0] != 0 or cur_pairs[0][1] != root:
            return False, "Merkle multi-proof root mismatch"
        return True, "ok"


class BaseFoldCommitment:
    """
    Prover-side BaseFold commitment state for a power-of-two multilinear vector
    over M61 (1D uint64 array) or F_{p^2} (2D [N, 2] uint64 array).
    """
    def __init__(
        self,
        witness: np.ndarray,
        blowup: int = BASEFOLD_BLOWUP,
        fold_log: int = BASEFOLD_FOLD_LOG,
    ):
        self.blowup = int(blowup)
        self.fold_log = int(fold_log)
        if witness.ndim == 1:
            self.is_m61_base = True
            self.orig_len = int(witness.shape[0])
            self.total_len = 1 << max(BASEFOLD_MIN_STOP_LOG, (max(1, self.orig_len) - 1).bit_length())
            self.log_total = self.total_len.bit_length() - 1
            self.flat_m61 = np.zeros(self.total_len, dtype=np.uint64)
            self.flat_m61[: self.orig_len] = witness
            flat_fp2 = np.zeros((self.total_len, 2), dtype=np.uint64)
            flat_fp2[:, 0] = self.flat_m61
            self.flat_fp2 = flat_fp2
        elif witness.ndim == 2 and witness.shape[1] == 2:
            self.is_m61_base = False
            self.orig_len = int(witness.shape[0])
            self.total_len = 1 << max(BASEFOLD_MIN_STOP_LOG, (max(1, self.orig_len) - 1).bit_length())
            self.log_total = self.total_len.bit_length() - 1
            self.flat_m61 = None
            self.flat_fp2 = np.zeros((self.total_len, 2), dtype=np.uint64)
            self.flat_fp2[: self.orig_len] = witness
        else:
            raise ValueError(f"Unsupported witness shape: {witness.shape}")

        self.stop_log = basefold_stop_log(self.log_total, self.fold_log)
        self.rounds = self.log_total - self.stop_log
        self.codeword = basefold_encode(self.flat_fp2, blowup=self.blowup)
        if self.rounds > 0:
            self.tree = CosetMerkleTree(self.codeword, fold_log=self.fold_log)
            self.root = self.tree.root
        else:
            self.tree = None
            cw_le = np.ascontiguousarray(self.codeword, dtype="<u8").tobytes()
            self.root = hashlib.sha256(b"TS03-BF-TRIVIAL:" + cw_le).digest()

    def eval_mle(self, r_vec: list):
        assert len(r_vec) == self.log_total
        if self.is_m61_base:
            return eval_mle_sparse_m61(self.flat_m61, r_vec)
        return eval_mle_sparse_fp2(self.flat_fp2, r_vec)


def basefold_batch_open(
    comm: BaseFoldCommitment,
    claims: list,
    tr: TS02Transcript,
    tag: bytes = b"bf",
    num_queries: int = BASEFOLD_NUM_QUERIES,
) -> dict:
    """
    Soundly open K multilinear claims [(r_vec_k, v_k), ...] against BaseFoldCommitment `comm`.
    Interleaves MSB-first degree-2 Sumcheck with 8-to-1 coset-grouped FRI/BaseFold folding.
    """
    if num_queries != BASEFOLD_NUM_QUERIES:
        raise ValueError(f"basefold: num_queries must equal {BASEFOLD_NUM_QUERIES}, got {num_queries}")
    K = len(claims)
    assert K >= 1
    log_n = comm.log_total
    fold_log = comm.fold_log
    stop_log = comm.stop_log
    rounds = comm.rounds
    blowup = comm.blowup

    tr.absorb_u64(tag + b":params", (log_n, blowup, fold_log, stop_log, num_queries))
    gammas = tr.squeeze_fp2_vec(tag + b":batch_gamma", K)

    # O(sum_k |slice_k|) sparse eq accumulation
    g = accumulate_batch_eq_fp2(comm.total_len, gammas, claims)
    f = comm.flat_fp2.copy()
    cw = comm.codeword

    sumcheck_polys = []
    alphas = []
    layer_trees = []
    layer_roots = []

    if rounds > 0:
        layer_trees.append(comm.tree)

    for rnd in range(rounds):
        half = int(f.shape[0]) >> 1
        f_L, f_R = f[:half], f[half:]
        g_L, g_R = g[:half], g[half:]
        f_2 = fp2_arr_sub(fp2_arr_add(f_R, f_R), f_L)
        g_2 = fp2_arr_sub(fp2_arr_add(g_R, g_R), g_L)

        s0 = _dot_fp2(f_L, g_L)
        s1 = _dot_fp2(f_R, g_R)
        s2 = _dot_fp2(f_2, g_2)
        sumcheck_polys.append((s0, s1, s2))

        tr.absorb_fp2(tag + f":sc:{rnd}".encode(), (s0, s1, s2))
        alpha = tr.squeeze_fp2(tag + f":a:{rnd}".encode())
        alphas.append(alpha)

        one_m_a = np.array(fp2_sub(FP2_ONE, alpha), dtype=np.uint64)
        a_arr = np.array(alpha, dtype=np.uint64)
        f = fp2_arr_add(fp2_arr_mul(f_L, one_m_a), fp2_arr_mul(f_R, a_arr))
        g = fp2_arr_add(fp2_arr_mul(g_L, one_m_a), fp2_arr_mul(g_R, a_arr))
        cw = _basefold_fold_step_vec(cw, alpha)

        # Every fold_log rounds (except after the final round), commit folded codeword
        if ((rnd + 1) % fold_log) == 0 and (rnd + 1) < rounds:
            tree = CosetMerkleTree(cw, fold_log=fold_log)
            layer_trees.append(tree)
            layer_roots.append(tree.root)
            tr.absorb_bytes(tag + f":root:{len(layer_roots)}".encode(), tree.root)

    # Final small coefficient vector (size 2^stop_log)
    final_coeffs = [(int(f[i, 0]), int(f[i, 1])) for i in range(int(f.shape[0]))]
    tr.absorb_fp2(tag + b":final", final_coeffs)

    # Squeeze t=128 query positions in [0, n_leaves_0)
    layer_openings = []
    if rounds > 0:
        n_leaves_0 = layer_trees[0].n_leaves
        q_init = tr.squeeze_indices(tag + b":q", num_queries, n_leaves_0)
        cur_q = list(q_init)
        for li, tree in enumerate(layer_trees):
            uniq = sorted(set(cur_q))
            mp = tree.open_multi(uniq)
            layer_openings.append({
                "cosets": mp["cosets"],
                "aux_hashes": [h.hex() for h in mp["aux_hashes"]],
            })
            if li + 1 < len(layer_trees):
                nxt_n_leaves = layer_trees[li + 1].n_leaves
                cur_q = [q % nxt_n_leaves for q in cur_q]

    return {
        "log_n": log_n,
        "blowup": blowup,
        "fold_log": fold_log,
        "stop_log": stop_log,
        "sumcheck_polys": sumcheck_polys,
        "layer_roots": [r.hex() for r in layer_roots],
        "final_coeffs": final_coeffs,
        "layer_openings": layer_openings,
    }


def basefold_batch_verify(
    root_0: bytes,
    claims: list,
    opening: dict,
    tr: TS02Transcript,
    tag: bytes = b"bf",
    num_queries: int = BASEFOLD_NUM_QUERIES,
    expected_log_n: int = None,
):
    """
    Verify a BaseFold batch opening against commitment root_0 and claims [(r_vec_k, v_k), ...].
    """
    if num_queries != BASEFOLD_NUM_QUERIES:
        return False, f"num_queries must be {BASEFOLD_NUM_QUERIES}"
    if len(root_0) != 32:
        return False, "invalid root length"
    K = len(claims)
    if K < 1:
        return False, "empty claims"

    log_n = int(opening["log_n"])
    blowup = int(opening["blowup"])
    fold_log = int(opening["fold_log"])
    stop_log = int(opening["stop_log"])
    if blowup != BASEFOLD_BLOWUP or fold_log != BASEFOLD_FOLD_LOG:
        return False, f"unexpected BaseFold params blowup={blowup}, fold_log={fold_log}"
    if expected_log_n is not None and log_n != expected_log_n:
        return False, f"log_n mismatch ({log_n} != {expected_log_n})"
    if stop_log != basefold_stop_log(log_n, fold_log):
        return False, f"invalid stop_log={stop_log} for log_n={log_n}"

    rounds = log_n - stop_log
    n_layers = rounds // fold_log
    tr.absorb_u64(tag + b":params", (log_n, blowup, fold_log, stop_log, num_queries))
    gammas = tr.squeeze_fp2_vec(tag + b":batch_gamma", K)

    # Compute initial claimed sum = sum_k gamma_k * v_k
    claimed = FP2_ZERO
    for g_k, (r_k, v_k) in zip(gammas, claims):
        if len(r_k) != log_n:
            return False, "claim point dimension mismatch"
        if not (0 <= int(v_k[0]) < P and 0 <= int(v_k[1]) < P):
            return False, "non-canonical claim value"
        claimed = fp2_add(claimed, fp2_mul(g_k, v_k))

    sc_polys = opening["sumcheck_polys"]
    layer_roots_hex = opening["layer_roots"]
    if len(sc_polys) != rounds:
        return False, f"expected {rounds} sumcheck rounds, got {len(sc_polys)}"
    expected_mid_roots = max(0, n_layers - 1)
    if len(layer_roots_hex) != expected_mid_roots:
        return False, f"expected {expected_mid_roots} mid roots, got {len(layer_roots_hex)}"

    all_roots = [root_0] + [bytes.fromhex(h) for h in layer_roots_hex]
    for r in all_roots:
        if len(r) != 32:
            return False, "invalid layer root length"

    inv2_fp2 = (INV2, 0)
    alphas = []
    mid_idx = 0
    for rnd in range(rounds):
        poly = sc_polys[rnd]
        if len(poly) != 3:
            return False, f"round {rnd} wrong degree"
        s0, s1, s2 = tuple(poly[0]), tuple(poly[1]), tuple(poly[2])
        for v in (s0, s1, s2):
            if not (0 <= int(v[0]) < P and 0 <= int(v[1]) < P):
                return False, f"non-canonical sumcheck coeff in round {rnd}"
        if fp2_add(s0, s1) != claimed:
            return False, f"sumcheck round {rnd} sum mismatch"

        tr.absorb_fp2(tag + f":sc:{rnd}".encode(), (s0, s1, s2))
        alpha = tr.squeeze_fp2(tag + f":a:{rnd}".encode())
        alphas.append(alpha)

        # Quadratic eval at alpha through (0, s0), (1, s1), (2, s2)
        c2 = fp2_mul(fp2_add(fp2_sub(s2, fp2_add(s1, s1)), s0), inv2_fp2)
        c1 = fp2_sub(fp2_sub(s1, s0), c2)
        claimed = fp2_add(s0, fp2_mul(alpha, fp2_add(c1, fp2_mul(alpha, c2))))

        if ((rnd + 1) % fold_log) == 0 and (rnd + 1) < rounds:
            mid_idx += 1
            tr.absorb_bytes(tag + f":root:{mid_idx}".encode(), all_roots[mid_idx])

    final_coeffs = [tuple(x) for x in opening["final_coeffs"]]
    fin_len = 1 << stop_log
    if len(final_coeffs) != fin_len:
        return False, f"final_coeffs length mismatch ({len(final_coeffs)} != {fin_len})"
    for v in final_coeffs:
        if not (0 <= int(v[0]) < P and 0 <= int(v[1]) < P):
            return False, "non-canonical final coeff"
    tr.absorb_fp2(tag + b":final", final_coeffs)

    # Verify final Sumcheck equation: sum_{y in {0,1}^stop_log} final_coeffs[y] * g_final[y] == claimed
    # alpha[0] fixed bit log_n - 1 (MSB), ..., alpha[rounds - 1] fixed bit stop_log.
    alpha_hi_lsb = list(reversed(alphas))
    g_final = np.zeros((fin_len, 2), dtype=np.uint64)
    for g_k, (r_k, _) in zip(gammas, claims):
        w_hi = _eval_eq_point(r_k[stop_log:], alpha_hi_lsb)
        w = fp2_mul(g_k, w_hi)
        if w == FP2_ZERO:
            continue
        eq_lo = fp2_eq_table(r_k[:stop_log])
        g_final = fp2_arr_add(g_final, fp2_arr_mul(eq_lo, np.array(w, dtype=np.uint64)))

    final_arr = np.array(final_coeffs, dtype=np.uint64)
    if _dot_fp2(final_arr, g_final) != claimed:
        return False, "final sumcheck claim mismatch"

    # Re-encode final_coeffs to verify exact RS proximity at the bottom of the fold chain
    c_final = basefold_encode(final_arr, blowup=blowup)
    if rounds == 0:
        cw_le = np.ascontiguousarray(c_final, dtype="<u8").tobytes()
        if hashlib.sha256(b"TS03-BF-TRIVIAL:" + cw_le).digest() != root_0:
            return False, "trivial basefold root mismatch"
        if len(opening["layer_openings"]) != 0:
            return False, "unexpected layer openings for trivial basefold"
        return True, "ok"

    layer_openings = opening["layer_openings"]
    if len(layer_openings) != n_layers:
        return False, f"expected {n_layers} layer openings, got {len(layer_openings)}"

    k_coset = 1 << fold_log
    cw_len_0 = (1 << log_n) * blowup
    n_leaves_0 = cw_len_0 // k_coset
    q_init = tr.squeeze_indices(tag + b":q", num_queries, n_leaves_0)

    # First verify every layer's Merkle multi-proof and index its opened cosets in a map
    cur_q = list(q_init)
    layer_maps = []
    cur_cw_len = cw_len_0
    for li in range(n_layers):
        n_leaves = cur_cw_len // k_coset
        uniq = sorted(set(cur_q))
        lo = layer_openings[li]
        aux_bytes = [bytes.fromhex(h) for h in lo["aux_hashes"]]
        ok, msg = CosetMerkleTree.verify_multi(
            all_roots[li], n_leaves, k_coset, uniq, lo["cosets"], aux_bytes
        )
        if not ok:
            return False, f"layer {li} merkle: {msg}"
        lmap = {idx: [tuple(x) for x in coset] for idx, coset in zip(uniq, lo["cosets"])}
        layer_maps.append((cur_cw_len, n_leaves, lmap))
        cur_cw_len >>= fold_log
        if li + 1 < n_layers:
            nxt_n_leaves = cur_cw_len // k_coset
            cur_q = [q % nxt_n_leaves for q in cur_q]

    # Verify folding consistency across all layers down to c_final for every query
    for q0 in q_init:
        pos = q0
        for li in range(n_layers):
            cw_len_li, n_leaves_li, lmap = layer_maps[li]
            coset = lmap[pos]
            grp_alphas = alphas[li * fold_log : (li + 1) * fold_log]
            folded = basefold_fold_coset_scalar(coset, pos, cw_len_li, grp_alphas)
            if li + 1 < n_layers:
                _, nxt_n_leaves, nxt_map = layer_maps[li + 1]
                nxt_coset_idx = pos % nxt_n_leaves
                nxt_slot = pos // nxt_n_leaves
                expected = nxt_map[nxt_coset_idx][nxt_slot]
                if folded != expected:
                    return False, f"layer {li} fold mismatch at query {q0}"
                pos = nxt_coset_idx
            else:
                expected = (int(c_final[pos, 0]), int(c_final[pos, 1]))
                if folded != expected:
                    return False, f"final layer fold mismatch at query {q0}"

    return True, "ok"
