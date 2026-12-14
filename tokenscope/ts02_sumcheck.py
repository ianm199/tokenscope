"""
TokenScope TS02 Composed Cryptographic Primitives over F_{p^2}:
  1. WitnessArena: deterministic power-of-2-aligned packing of named tensors into one
     LigeroCommitment, converting any local claim (name, r_local, val) into a global PCS claim.
  2. Degree-d Sumcheck over F_{p^2} (d=1 linear, d=2 matmul, d=3/4 zerocheck via Lagrange eval).
  3. Sound 2-Phase LogUp-PIOP over F_{p^2}:
     - Phase 1: queries (A, B) and multiplicities M_tbl committed in W_main BEFORE squeezing (alpha, beta).
     - Phase 2: exact inverses H_w = 1/(beta - A - alpha*B) and H_t = M_tbl/(beta - T_k - alpha*T_v)
       committed in W_inv, verified by:
         (a) sum_i H_w[i] == sum_j H_t[j]  (degree-1 Sumcheck)
         (b) H_w[i] * (beta - A[i] - alpha*B[i]) - 1 == 0 everywhere (degree-3 Zerocheck)
         (c) H_t[j] * (beta - T_k[j] - alpha*T_v[j]) - M_tbl[j] == 0 everywhere (degree-3 Zerocheck)
     Zero silent 0->0 inversion, zero fake LHS, zero challenge-before-histogram flaw.
"""
import numpy as np
from tokenscope.ts02_field import (
    P,
    FP2_ZERO,
    FP2_ONE,
    fp2_add,
    fp2_sub,
    fp2_mul,
    fp2_inv,
    fp2_from_i64,
    fp2_arr_add,
    fp2_arr_sub,
    fp2_arr_mul,
    fp2_arr_from_i64,
    fp2_eq_table,
    TS02Transcript,
)
from tokenscope.ts02_pcs import _dot_fp2, _eval_eq_point


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else (1 << (n - 1).bit_length())


class WitnessArenaLayout:
    """Deterministic power-of-2-aligned layout shared identically by Prover and Verifier."""
    def __init__(self, specs: list):
        """
        specs: list of (name, raw_len) tuples.
        Sorts descending by power-of-2 size (tie-broken by insertion order) so every slice
        sits at an exact aligned offset (offset % pow2_len == 0) with near-zero fragmentation.
        """
        indexed = [(i, name, int(raw_len), _next_pow2(int(raw_len))) for i, (name, raw_len) in enumerate(specs)]
        indexed.sort(key=lambda x: (-x[3], x[0]))

        self.slices = {}
        offset = 0
        for _, name, raw_len, sz in indexed:
            assert (offset % sz) == 0, f"Alignment invariant violated for {name}"
            self.slices[name] = {
                "offset": offset,
                "raw_len": raw_len,
                "pow2_len": sz,
                "log_len": sz.bit_length() - 1,
            }
            offset += sz

        self.orig_total = max(16, offset)
        self.total_pow2 = _next_pow2(self.orig_total)
        self.log_total = self.total_pow2.bit_length() - 1

    def high_bits_for(self, name: str) -> list:
        info = self.slices[name]
        k = info["log_len"]
        hi_idx = info["offset"] >> k
        n_hi = self.log_total - k
        return [FP2_ONE if ((hi_idx >> b) & 1) else FP2_ZERO for b in range(n_hi)]

    def to_global_claim(self, name: str, r_local: list, val):
        info = self.slices[name]
        assert len(r_local) == info["log_len"], f"{name}: expected {info['log_len']} vars, got {len(r_local)}"
        return (list(r_local) + self.high_bits_for(name), val)

    def pack(self, arrays_by_name: dict) -> np.ndarray:
        buf = np.zeros((self.total_pow2, 2), dtype=np.uint64)
        for name, info in self.slices.items():
            arr = arrays_by_name[name]
            assert arr.ndim == 2 and arr.shape[1] == 2 and arr.shape[0] == info["raw_len"]
            off = info["offset"]
            buf[off : off + info["raw_len"]] = arr
        return buf


# ---------- Univariate Lagrange interpolation at t = 0, 1, ..., d over F_{p^2} ----------

def _lagrange_eval_fp2(evals: list, x):
    """Evaluate degree-d polynomial given values at t = 0, 1, ..., d at point x in F_{p^2}."""
    d = len(evals) - 1
    res = FP2_ZERO
    for i in range(d + 1):
        num = FP2_ONE
        den = FP2_ONE
        for j in range(d + 1):
            if i == j:
                continue
            num = fp2_mul(num, fp2_sub(x, (j, 0)))
            den = fp2_mul(den, fp2_sub((i, 0), (j, 0)))
        term = fp2_mul(evals[i], fp2_mul(num, fp2_inv(den)))
        res = fp2_add(res, term)
    return res


def _eval_at_small_t(a0: np.ndarray, a1: np.ndarray, t: int) -> np.ndarray:
    """Compute a(t) = a0 + t * (a1 - a0) for small integer t >= 0."""
    if t == 0:
        return a0
    if t == 1:
        return a1
    diff = fp2_arr_sub(a1, a0)
    t_arr = np.array((t % P, 0), dtype=np.uint64)
    return fp2_arr_add(a0, fp2_arr_mul(diff, t_arr))


def _sum_fp2_arr(arr: np.ndarray):
    s0 = int(np.sum(arr[:, 0], dtype=object) % P)
    s1 = int(np.sum(arr[:, 1], dtype=object) % P)
    return (s0, s1)


def _fold_arr(arr: np.ndarray, ch_arr: np.ndarray) -> np.ndarray:
    a0 = arr[0::2]
    a1 = arr[1::2]
    return fp2_arr_add(a0, fp2_arr_mul(fp2_arr_sub(a1, a0), ch_arr))


# ---------- General Sumcheck for sum_x F(A_0(x), ..., A_{m-1}(x)) of total degree D ----------

def prove_general_sumcheck(arrays: list, eval_fn, degree: int, tr: TS02Transcript, tag: bytes):
    """
    Prove sum_{x in {0,1}^k} eval_fn(A_0(x), ..., A_{m-1}(x)) over F_{p^2}.
    arrays: list of [2^k, 2] uint64 arrays.
    eval_fn: takes list of [half, 2] uint64 arrays and returns [half, 2] uint64 array.
    Returns (claimed_sum, polys, r_chal, final_evals).
    """
    N = int(arrays[0].shape[0])
    k = N.bit_length() - 1
    assert all(a.shape == (N, 2) for a in arrays)

    cur = [a.copy() for a in arrays]
    claimed_sum = _sum_fp2_arr(eval_fn(cur))
    tr.absorb_fp2(tag + b":sum", claimed_sum)

    polys = []
    r_chal = []
    for rnd in range(k):
        a0s = [a[0::2] for a in cur]
        a1s = [a[1::2] for a in cur]
        round_evals = []
        for t in range(degree + 1):
            at = [_eval_at_small_t(a0, a1, t) for a0, a1 in zip(a0s, a1s)]
            round_evals.append(_sum_fp2_arr(eval_fn(at)))
        polys.append(round_evals)
        tr.absorb_fp2(tag + f":r{rnd}".encode(), round_evals)
        ch = tr.squeeze_fp2(tag + f":c{rnd}".encode())
        r_chal.append(ch)
        ch_arr = np.array(ch, dtype=np.uint64)
        cur = [_fold_arr(a, ch_arr) for a in cur]

    final_evals = [(int(a[0, 0]), int(a[0, 1])) for a in cur]
    tr.absorb_fp2(tag + b":fin", final_evals)
    return claimed_sum, polys, r_chal, final_evals


def verify_general_sumcheck(claimed_sum, polys: list, final_evals: list, degree: int, k: int, tr: TS02Transcript, tag: bytes):
    """
    Verify general degree-d Sumcheck transcript over F_{p^2}.
    Caller must additionally check that eval_fn_scalar(*final_evals) == expected_final
    AND bind every final_eval to PCS or public parameters!
    """
    if not (0 <= int(claimed_sum[0]) < P and 0 <= int(claimed_sum[1]) < P):
        return False, f"{tag.decode()}: non-canonical claimed_sum", [], FP2_ZERO
    tr.absorb_fp2(tag + b":sum", claimed_sum)
    if len(polys) != k:
        return False, f"{tag.decode()}: expected {k} rounds, got {len(polys)}", [], FP2_ZERO

    exp = claimed_sum
    r_chal = []
    for rnd, evs in enumerate(polys):
        if len(evs) != degree + 1:
            return False, f"{tag.decode()}: round {rnd} wrong degree", r_chal, FP2_ZERO
        for v in evs:
            if not (0 <= int(v[0]) < P and 0 <= int(v[1]) < P):
                return False, f"{tag.decode()}: non-canonical element in round {rnd}", r_chal, FP2_ZERO
        if fp2_add(evs[0], evs[1]) != exp:
            return False, f"{tag.decode()}: round {rnd} sum mismatch", r_chal, FP2_ZERO
        tr.absorb_fp2(tag + f":r{rnd}".encode(), evs)
        ch = tr.squeeze_fp2(tag + f":c{rnd}".encode())
        r_chal.append(ch)
        exp = _lagrange_eval_fp2(evs, ch)

    for v in final_evals:
        if not (0 <= int(v[0]) < P and 0 <= int(v[1]) < P):
            return False, f"{tag.decode()}: non-canonical final eval", r_chal, FP2_ZERO
    tr.absorb_fp2(tag + b":fin", final_evals)
    return True, "ok", r_chal, exp


# ---------- Exact Matrix Multiply Sumcheck: Y_i32 = X_i8 @ W_i8^T over F_{p^2} ----------

def eval_mle_matrix_fp2(mat_i64: np.ndarray, r_row: list, r_col: list):
    """Evaluate multilinear extension of integer matrix [M, N] at (r_row, r_col) in F_{p^2}."""
    M, N = mat_i64.shape
    eq_r = fp2_eq_table(r_row, length=M)  # [M, 2]
    eq_c = fp2_eq_table(r_col, length=N)  # [N, 2]
    # Compute (eq_r^T @ mat_i64) mod P in exact Python int64/object arithmetic to avoid overflow
    mat_mod = np.remainder(mat_i64.astype(np.int64), P)
    mat_mod = np.where(mat_mod < 0, mat_mod + P, mat_mod)
    # Collapse along M first: v_col[n] = sum_m eq_r[m] * mat[m, n]
    # Split M into chunks to stay fast and overflow-free
    c0 = (eq_r[:, 0].astype(object) @ mat_mod.astype(object)) % P
    c1 = (eq_r[:, 1].astype(object) @ mat_mod.astype(object)) % P
    v_col = np.stack([c0.astype(np.uint64), c1.astype(np.uint64)], axis=-1)
    return _dot_fp2(v_col, eq_c)


def prove_matmul_fp2(X_i8: np.ndarray, W_i8: np.ndarray, Y_i32: np.ndarray, tr: TS02Transcript, tag: bytes):
    """
    Prove Y_i32[M, N] == X_i8[M, K] @ W_i8[N, K]^T over F_{p^2}.
    Uses LSB-first flat indexing idx = col + row * N_pow2 matching row-major padded layout!
    Returns proof dict and PCS claims for Y_i32 and X_i8 (W_i8 is opened publicly by verifier).
    """
    M, K = X_i8.shape
    N, K2 = W_i8.shape
    assert K == K2 and Y_i32.shape == (M, N)
    m_bits = max(1, (M - 1).bit_length())
    n_bits = max(1, (N - 1).bit_length())
    k_bits = max(1, (K - 1).bit_length())
    K_pad = 1 << k_bits

    r_row = tr.squeeze_fp2_vec(tag + b":r_row", m_bits)
    r_col = tr.squeeze_fp2_vec(tag + b":r_col", n_bits)

    eq_r = fp2_eq_table(r_row, length=M)  # [M, 2]
    eq_c = fp2_eq_table(r_col, length=N)  # [N, 2]

    # Fold X along M and W along N -> vectors of length K_pad over F_{p^2}
    X_mod = np.where(X_i8.astype(np.int64) < 0, X_i8.astype(np.int64) + P, X_i8.astype(np.int64))
    W_mod = np.where(W_i8.astype(np.int64) < 0, W_i8.astype(np.int64) + P, W_i8.astype(np.int64))

    f_x = np.zeros((K_pad, 2), dtype=np.uint64)
    f_x[:K, 0] = ((eq_r[:, 0].astype(object) @ X_mod.astype(object)) % P).astype(np.uint64)
    f_x[:K, 1] = ((eq_r[:, 1].astype(object) @ X_mod.astype(object)) % P).astype(np.uint64)

    f_w = np.zeros((K_pad, 2), dtype=np.uint64)
    f_w[:K, 0] = ((eq_c[:, 0].astype(object) @ W_mod.astype(object)) % P).astype(np.uint64)
    f_w[:K, 1] = ((eq_c[:, 1].astype(object) @ W_mod.astype(object)) % P).astype(np.uint64)

    claimed_y, polys, r_k, (v_x, v_w) = prove_general_sumcheck(
        [f_x, f_w], lambda xs: fp2_arr_mul(xs[0], xs[1]), degree=2, tr=tr, tag=tag + b":sc"
    )

    proof = {
        "claimed_y": claimed_y,
        "polys": polys,
        "v_x": v_x,
        "v_w": v_w,
    }
    # Row-major padded layout: element (row, col) sits at index (col + row * col_pad) -> LSB=col, MSB=row
    y_claim_pt = r_col + r_row
    x_claim_pt = r_k + r_row
    return proof, (y_claim_pt, claimed_y), (x_claim_pt, v_x), (r_col, r_k, v_w)


def verify_matmul_fp2(proof: dict, W_pub_i8: np.ndarray, M: int, tr: TS02Transcript, tag: bytes):
    """
    Verify matmul Sumcheck AND directly open public W_pub_i8 at (r_col, r_k).
    Returns (ok, msg, y_claim, x_claim) where y_claim and x_claim MUST be opened in PCS!
    """
    N, K = W_pub_i8.shape
    m_bits = max(1, (M - 1).bit_length())
    n_bits = max(1, (N - 1).bit_length())
    k_bits = max(1, (K - 1).bit_length())

    r_row = tr.squeeze_fp2_vec(tag + b":r_row", m_bits)
    r_col = tr.squeeze_fp2_vec(tag + b":r_col", n_bits)

    claimed_y = tuple(proof["claimed_y"])
    v_x = tuple(proof["v_x"])
    v_w = tuple(proof["v_w"])
    ok, msg, r_k, exp_final = verify_general_sumcheck(
        claimed_y, proof["polys"], [v_x, v_w], degree=2, k=k_bits, tr=tr, tag=tag + b":sc"
    )
    if not ok:
        return False, msg, None, None
    if fp2_mul(v_x, v_w) != exp_final:
        return False, f"{tag.decode()}: final product mismatch", None, None

    # Open public weight matrix directly (zero prover trust!)
    ver_w = eval_mle_matrix_fp2(W_pub_i8, r_col, r_k)
    if ver_w != v_w:
        return False, f"{tag.decode()}: public weight opening mismatch", None, None

    return True, "ok", (r_col + r_row, claimed_y), (r_k + r_row, v_x)


# ---------- Sound 2-Phase LogUp-PIOP over F_{p^2} ----------

def build_logup_inverses_fp2(
    query_keys: np.ndarray,    # [Q] int64
    query_vals: np.ndarray,    # [Q] int64 (or None for 1D range table)
    table_keys: np.ndarray,    # [T] int64
    table_vals: np.ndarray,    # [T] int64 (or None)
    mults: np.ndarray,         # [T] int64
    alpha,
    beta,
):
    """
    Compute exact F_{p^2} inverse witnesses H_w[i] = 1 / (beta - q_i) and H_t[j] = mult[j] / (beta - t_j).
    Raises ZeroDivisionError if any denominator vanishes (never maps 0 -> 0!).
    """
    Q = len(query_keys)
    T = len(table_keys)
    Q_pad = _next_pow2(Q)
    T_pad = _next_pow2(T)

    # Encode each query as key + alpha * val (or just key for 1D range table)
    qk_fp2 = fp2_arr_from_i64(query_keys)
    tk_fp2 = fp2_arr_from_i64(table_keys)
    if query_vals is not None:
        qv_fp2 = fp2_arr_from_i64(query_vals)
        tv_fp2 = fp2_arr_from_i64(table_vals)
        alpha_arr = np.array(alpha, dtype=np.uint64)
        q_comb = fp2_arr_add(qk_fp2, fp2_arr_mul(qv_fp2, alpha_arr))
        t_comb = fp2_arr_add(tk_fp2, fp2_arr_mul(tv_fp2, alpha_arr))
    else:
        q_comb = qk_fp2
        t_comb = tk_fp2

    # Pad unused slots [Q..Q_pad) with a dummy valid table entry 0 (or track active mask 1/0).
    # Even cleaner: pad query_keys/query_vals with table entry 0 AND add (Q_pad - Q) to mults[0]!
    # That way EVERY slot in [0..Q_pad) is an active query with H_w[i] * (beta - q[i]) == 1!
    pad_cnt = Q_pad - Q
    if pad_cnt > 0:
        q_full = np.empty((Q_pad, 2), dtype=np.uint64)
        q_full[:Q] = q_comb
        q_full[Q:] = t_comb[0]
        mults_adj = mults.astype(np.int64).copy()
        mults_adj[0] += pad_cnt
    else:
        q_full = q_comb
        mults_adj = mults.astype(np.int64).copy()

    t_full = np.zeros((T_pad, 2), dtype=np.uint64)
    t_full[:T] = t_comb
    m_full = np.zeros(T_pad, dtype=np.int64)
    m_full[:T] = mults_adj

    # Compute exact F_{p^2} inverses (vectorized batch Montgomery inversion for speed!)
    beta_arr = np.array(beta, dtype=np.uint64)
    den_q = fp2_arr_sub(beta_arr[None, :], q_full)
    den_t = fp2_arr_sub(beta_arr[None, :], t_full)

    h_w = _batch_fp2_inv(den_q)
    inv_den_t = _batch_fp2_inv(den_t)
    m_fp2 = fp2_arr_from_i64(m_full)
    h_t = fp2_arr_mul(m_fp2, inv_den_t)

    return h_w, h_t, mults_adj


def _batch_fp2_inv(arr: np.ndarray) -> np.ndarray:
    """Montgomery's trick for exact batch inversion in F_{p^2}. Fails loudly on any zero."""
    N = int(arr.shape[0])
    # Check zero entries
    zeros = (arr[:, 0] == 0) & (arr[:, 1] == 0)
    if np.any(zeros):
        raise ZeroDivisionError("LogUp denominator vanished in F_{p^2}")

    # Direct per-element norm inversion: (a0 + a1*i)^{-1} = (a0 - a1*i) * (a0^2 + a1^2)^{-1}
    # Use prefix-product Montgomery trick over base field F_p (only 1 pow(P-2) call total!)
    a0 = arr[:, 0]
    a1 = arr[:, 1]
    from tokenscope.ts02_field import _m61_mul_u64_arr
    n0 = _m61_mul_u64_arr(a0, a0)
    n1 = _m61_mul_u64_arr(a1, a1)
    norms = n0 + n1
    norms = np.where(norms >= np.uint64(P), norms - np.uint64(P), norms)

    prefix = np.empty(N, dtype=np.uint64)
    cur = 1
    for i in range(N):
        cur = (cur * int(norms[i])) % P
        prefix[i] = cur
    if cur == 0:
        raise ZeroDivisionError("LogUp norm vanished")
    inv_all = pow(cur, P - 2, P)

    inv_norms = np.empty(N, dtype=np.uint64)
    for i in range(N - 1, 0, -1):
        inv_norms[i] = (inv_all * int(prefix[i - 1])) % P
        inv_all = (inv_all * int(norms[i])) % P
    inv_norms[0] = inv_all

    out = np.empty((N, 2), dtype=np.uint64)
    out[:, 0] = _m61_mul_u64_arr(a0, inv_norms)
    neg_a1 = np.where(a1 == 0, np.uint64(0), np.uint64(P) - a1)
    out[:, 1] = _m61_mul_u64_arr(neg_a1, inv_norms)
    return out


def prove_logup_piop(
    qk_arr: np.ndarray,   # [Q_pad, 2]
    qv_arr,               # [Q_pad, 2] or None
    tk_arr: np.ndarray,   # [T_pad, 2] (public)
    tv_arr,               # [T_pad, 2] or None (public)
    m_arr: np.ndarray,    # [T_pad, 2] (committed in W_main)
    hw_arr: np.ndarray,   # [Q_pad, 2] (committed in W_inv)
    ht_arr: np.ndarray,   # [T_pad, 2] (committed in W_inv)
    alpha,
    beta,
    tr: TS02Transcript,
    tag: bytes,
):
    """
    Sound LogUp-PIOP proof:
      1. sum_i H_w[i] == sum_j H_t[j]  (two degree-1 sumchecks; verifier checks lhs_sum == rhs_sum!)
      2. Zerocheck_W: sum_i eq(rz_w, i) * (H_w[i] * (beta - QK[i] - alpha*QV[i]) - 1) == 0
      3. Zerocheck_T: sum_j eq(rz_t, j) * (H_t[j] * (beta - TK[j] - alpha*TV[j]) - M[j]) == 0
    Returns (proof_dict, main_claims, inv_claims).
    """
    Q_pad = int(qk_arr.shape[0])
    T_pad = int(tk_arr.shape[0])
    q_bits = Q_pad.bit_length() - 1
    t_bits = T_pad.bit_length() - 1

    # 1. Sumchecks for sum H_w == sum H_t
    sum_w, polys_sw, r_sw, (v_hw_s,) = prove_general_sumcheck(
        [hw_arr], lambda xs: xs[0], degree=1, tr=tr, tag=tag + b":sum_w"
    )
    sum_t, polys_st, r_st, (v_ht_s,) = prove_general_sumcheck(
        [ht_arr], lambda xs: xs[0], degree=1, tr=tr, tag=tag + b":sum_t"
    )
    assert sum_w == sum_t, f"LogUp sum mismatch: {sum_w} != {sum_t}"

    # 2. Zerocheck on H_w[i] * (beta - QK[i] - alpha*QV[i]) - 1 == 0
    rz_w = tr.squeeze_fp2_vec(tag + b":rz_w", q_bits)
    eq_zw = fp2_eq_table(rz_w)
    beta_arr = np.array(beta, dtype=np.uint64)
    alpha_arr = np.array(alpha, dtype=np.uint64)
    one_arr = np.array(FP2_ONE, dtype=np.uint64)

    if qv_arr is not None:
        def zc_w_fn(xs):
            eq_a, hw_a, qk_a, qv_a = xs
            comb = fp2_arr_add(qk_a, fp2_arr_mul(qv_a, alpha_arr))
            den = fp2_arr_sub(beta_arr[None, :], comb)
            return fp2_arr_mul(eq_a, fp2_arr_sub(fp2_arr_mul(hw_a, den), one_arr[None, :]))
        z_w, polys_zw, r_zw, fin_zw = prove_general_sumcheck(
            [eq_zw, hw_arr, qk_arr, qv_arr], zc_w_fn, degree=3, tr=tr, tag=tag + b":zc_w"
        )
    else:
        def zc_w_fn_1d(xs):
            eq_a, hw_a, qk_a = xs
            den = fp2_arr_sub(beta_arr[None, :], qk_a)
            return fp2_arr_mul(eq_a, fp2_arr_sub(fp2_arr_mul(hw_a, den), one_arr[None, :]))
        z_w, polys_zw, r_zw, fin_zw = prove_general_sumcheck(
            [eq_zw, hw_arr, qk_arr], zc_w_fn_1d, degree=3, tr=tr, tag=tag + b":zc_w"
        )
    assert z_w == FP2_ZERO, f"LogUp zc_w nonzero: {z_w}"

    # 3. Zerocheck on H_t[j] * (beta - TK[j] - alpha*TV[j]) - M[j] == 0
    rz_t = tr.squeeze_fp2_vec(tag + b":rz_t", t_bits)
    eq_zt = fp2_eq_table(rz_t)
    if tv_arr is not None:
        t_comb = fp2_arr_add(tk_arr, fp2_arr_mul(tv_arr, alpha_arr))
    else:
        t_comb = tk_arr
    den_t_pub = fp2_arr_sub(beta_arr[None, :], t_comb)

    def zc_t_fn(xs):
        eq_a, ht_a, dt_a, m_a = xs
        return fp2_arr_mul(eq_a, fp2_arr_sub(fp2_arr_mul(ht_a, dt_a), m_a))

    z_t, polys_zt, r_zt, fin_zt = prove_general_sumcheck(
        [eq_zt, ht_arr, den_t_pub, m_arr], zc_t_fn, degree=3, tr=tr, tag=tag + b":zc_t"
    )
    assert z_t == FP2_ZERO, f"LogUp zc_t nonzero: {z_t}"

    proof = {
        "sum": sum_w,
        "polys_sw": polys_sw,
        "v_hw_s": v_hw_s,
        "polys_st": polys_st,
        "v_ht_s": v_ht_s,
        "polys_zw": polys_zw,
        "fin_zw": fin_zw,
        "polys_zt": polys_zt,
        "fin_zt": fin_zt,
    }
    # Return claims to be verified against W_main and W_inv commitments
    main_claims = [("qk", r_zw, fin_zw[2]), ("m", r_zt, fin_zt[3])]
    if qv_arr is not None:
        main_claims.append(("qv", r_zw, fin_zw[3]))
    inv_claims = [
        ("hw", r_sw, v_hw_s),
        ("ht", r_st, v_ht_s),
        ("hw", r_zw, fin_zw[1]),
        ("ht", r_zt, fin_zt[1]),
    ]
    return proof, main_claims, inv_claims


def verify_logup_piop(
    proof: dict,
    q_bits: int,
    tk_arr: np.ndarray,
    tv_arr,
    alpha,
    beta,
    tr: TS02Transcript,
    tag: bytes,
):
    """Verify Sound LogUp-PIOP transcript + public table opening, returning mandatory PCS claims."""
    T_pad = int(tk_arr.shape[0])
    t_bits = T_pad.bit_length() - 1
    s_val = tuple(proof["sum"])

    ok, msg, r_sw, exp_sw = verify_general_sumcheck(
        s_val, proof["polys_sw"], [tuple(proof["v_hw_s"])], degree=1, k=q_bits, tr=tr, tag=tag + b":sum_w"
    )
    if not ok:
        return False, msg, [], []
    if tuple(proof["v_hw_s"]) != exp_sw:
        return False, f"{tag.decode()}: sum_w final mismatch", [], []

    ok, msg, r_st, exp_st = verify_general_sumcheck(
        s_val, proof["polys_st"], [tuple(proof["v_ht_s"])], degree=1, k=t_bits, tr=tr, tag=tag + b":sum_t"
    )
    if not ok:
        return False, msg, [], []
    if tuple(proof["v_ht_s"]) != exp_st:
        return False, f"{tag.decode()}: sum_t final mismatch", [], []

    # Verify Zerocheck_W
    rz_w = tr.squeeze_fp2_vec(tag + b":rz_w", q_bits)
    fin_zw = [tuple(x) for x in proof["fin_zw"]]
    expected_len = 4 if tv_arr is not None else 3
    if len(fin_zw) != expected_len:
        return False, f"{tag.decode()}: zc_w wrong final len", [], []
    ok, msg, r_zw, exp_zw = verify_general_sumcheck(
        FP2_ZERO, proof["polys_zw"], fin_zw, degree=3, k=q_bits, tr=tr, tag=tag + b":zc_w"
    )
    if not ok:
        return False, msg, [], []
    ver_eq_w = _eval_eq_point(rz_w, r_zw)
    if fin_zw[0] != ver_eq_w:
        return False, f"{tag.decode()}: zc_w eq eval mismatch", [], []
    comb_w = fp2_add(fin_zw[2], fp2_mul(fin_zw[3], alpha)) if tv_arr is not None else fin_zw[2]
    den_w = fp2_sub(beta, comb_w)
    if fp2_mul(ver_eq_w, fp2_sub(fp2_mul(fin_zw[1], den_w), FP2_ONE)) != exp_zw:
        return False, f"{tag.decode()}: zc_w identity mismatch", [], []

    # Verify Zerocheck_T
    rz_t = tr.squeeze_fp2_vec(tag + b":rz_t", t_bits)
    fin_zt = [tuple(x) for x in proof["fin_zt"]]
    if len(fin_zt) != 4:
        return False, f"{tag.decode()}: zc_t wrong final len", [], []
    ok, msg, r_zt, exp_zt = verify_general_sumcheck(
        FP2_ZERO, proof["polys_zt"], fin_zt, degree=3, k=t_bits, tr=tr, tag=tag + b":zc_t"
    )
    if not ok:
        return False, msg, [], []
    ver_eq_t = _eval_eq_point(rz_t, r_zt)
    if fin_zt[0] != ver_eq_t:
        return False, f"{tag.decode()}: zc_t eq eval mismatch", [], []

    # Independently evaluate public table denominator at r_zt
    eq_rt = fp2_eq_table(r_zt)
    alpha_arr = np.array(alpha, dtype=np.uint64)
    beta_arr = np.array(beta, dtype=np.uint64)
    t_comb = fp2_arr_add(tk_arr, fp2_arr_mul(tv_arr, alpha_arr)) if tv_arr is not None else tk_arr
    den_t_pub = fp2_arr_sub(beta_arr[None, :], t_comb)
    ver_dt = _dot_fp2(eq_rt, den_t_pub)
    if fin_zt[2] != ver_dt:
        return False, f"{tag.decode()}: zc_t public table opening mismatch", [], []

    if fp2_mul(ver_eq_t, fp2_sub(fp2_mul(fin_zt[1], ver_dt), fin_zt[3])) != exp_zt:
        return False, f"{tag.decode()}: zc_t identity mismatch", [], []

    main_claims = [("qk", r_zw, fin_zw[2]), ("m", r_zt, fin_zt[3])]
    if tv_arr is not None:
        main_claims.append(("qv", r_zw, fin_zw[3]))
    inv_claims = [
        ("hw", r_sw, tuple(proof["v_hw_s"])),
        ("ht", r_st, tuple(proof["v_ht_s"])),
        ("hw", r_zw, fin_zw[1]),
        ("ht", r_zt, fin_zt[1]),
    ]
    return True, "ok", main_claims, inv_claims
