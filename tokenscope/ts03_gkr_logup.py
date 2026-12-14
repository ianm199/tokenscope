"""
TokenScope TS03 GKR-LogUp Rational Sum PIOP over F_{p^2} (Papini & Habock 2023).

Eliminates the committed W_inv inverse witness arena completely:
  - Proves sum_{i=0}^{2^k - 1} p_i / q_i == P_root / Q_root via a depth-k binary
    projective rational-addition tree:
      P_l[x] = P_{l+1}[2x] * Q_{l+1}[2x+1] + P_{l+1}[2x+1] * Q_{l+1}[2x]
      Q_l[x] = Q_{l+1}[2x] * Q_{l+1}[2x+1]
  - Checking Q_root != 0 guarantees q_i != 0 at EVERY leaf (zero division-by-zero).
  - Checking P_w_root * Q_t_root == P_t_root * Q_w_root proves exact rational sum
    equality without committing a single inverse element or calling fp2_inv.
  - Each tree layer l = 0..k-1 reduces (r_l, v_P, v_Q) to (r_{l+1}, v_P', v_Q') via
    ONE degree-3 Sumcheck + ONE random folding challenge tau_l, emitting O(k^2) field
    elements (~3.6 KB for 2^18 leaves) and ONE final BaseFold leaf evaluation claim.
"""
import numpy as np

from tokenscope.ts02_field import (
    P,
    FP2_ZERO,
    FP2_ONE,
    fp2_add,
    fp2_sub,
    fp2_mul,
    fp2_arr_add,
    fp2_arr_sub,
    fp2_arr_mul,
    fp2_arr_from_i64,
    fp2_eq_table,
    TS02Transcript,
)
from tokenscope.ts02_pcs import _dot_fp2, _eval_eq_point
from tokenscope.ts02_sumcheck import prove_general_sumcheck, verify_general_sumcheck


def _build_rational_tree(p_leaves: np.ndarray, q_leaves: np.ndarray):
    """
    Build bottom-up binary rational-sum tree from leaf arrays p_leaves, q_leaves
    of shape [2^k, 2] uint64.
    Returns (layers_p, layers_q) indexed top-down: layers[0] has len 1 (root),
    layers[k] has len 2^k (leaves).
    """
    n = int(p_leaves.shape[0])
    assert n >= 1 and (n & (n - 1)) == 0
    assert q_leaves.shape == (n, 2) and p_leaves.shape == (n, 2)

    rev_p = [p_leaves]
    rev_q = [q_leaves]
    cur_p = p_leaves
    cur_q = q_leaves
    while int(cur_p.shape[0]) > 1:
        p0, p1 = cur_p[0::2], cur_p[1::2]
        q0, q1 = cur_q[0::2], cur_q[1::2]
        nxt_p = fp2_arr_add(fp2_arr_mul(p0, q1), fp2_arr_mul(p1, q0))
        nxt_q = fp2_arr_mul(q0, q1)
        rev_p.append(nxt_p)
        rev_q.append(nxt_q)
        cur_p, cur_q = nxt_p, nxt_q

    rev_p.reverse()
    rev_q.reverse()
    return rev_p, rev_q


def prove_rational_tree_gkr(
    p_leaves: np.ndarray,
    q_leaves: np.ndarray,
    tr: TS02Transcript,
    tag: bytes,
):
    """
    Prove the projective rational sum tree from root (P_0, Q_0) down to ONE random
    leaf evaluation claim (r_leaf, v_p_leaf, v_q_leaf).
    """
    n = int(p_leaves.shape[0])
    k = n.bit_length() - 1
    layers_p, layers_q = _build_rational_tree(p_leaves, q_leaves)

    p_root = (int(layers_p[0][0, 0]), int(layers_p[0][0, 1]))
    q_root = (int(layers_q[0][0, 0]), int(layers_q[0][0, 1]))
    if q_root == FP2_ZERO:
        raise ZeroDivisionError(f"GKR-LogUp {tag.decode()}: zero denominator in rational tree")

    tr.absorb_fp2(tag + b":root", (p_root, q_root))

    r_cur = []
    v_p = p_root
    v_q = q_root
    layer_proofs = []

    for ell in range(k):
        ltag = tag + f":l{ell}".encode()
        p_next = layers_p[ell + 1]
        q_next = layers_q[ell + 1]
        p0, p1 = p_next[0::2], p_next[1::2]
        q0, q1 = q_next[0::2], q_next[1::2]

        if ell == 0:
            # Layer 0 has a single gate (x = 0): prover directly reveals the 4 children
            c_p0 = (int(p0[0, 0]), int(p0[0, 1]))
            c_p1 = (int(p1[0, 0]), int(p1[0, 1]))
            c_q0 = (int(q0[0, 0]), int(q0[0, 1]))
            c_q1 = (int(q1[0, 0]), int(q1[0, 1]))
            fins = [c_p0, c_p1, c_q0, c_q1]
            tr.absorb_fp2(ltag + b":l0fin", fins)
            tau = tr.squeeze_fp2(ltag + b":tau")
            r_cur = [tau]
            one_m_t = fp2_sub(FP2_ONE, tau)
            v_p = fp2_add(fp2_mul(one_m_t, c_p0), fp2_mul(tau, c_p1))
            v_q = fp2_add(fp2_mul(one_m_t, c_q0), fp2_mul(tau, c_q1))
            layer_proofs.append({"polys": [], "fins": fins})
        else:
            lam = tr.squeeze_fp2(ltag + b":lam")
            lam_arr = np.array(lam, dtype=np.uint64)
            eq_r = fp2_eq_table(r_cur)

            def gate_fn(xs):
                eq_a, a_p0, a_p1, a_q0, a_q1 = xs
                p_gate = fp2_arr_add(fp2_arr_mul(a_p0, a_q1), fp2_arr_mul(a_p1, a_q0))
                q_gate = fp2_arr_mul(a_q0, a_q1)
                comb = fp2_arr_add(p_gate, fp2_arr_mul(q_gate, lam_arr))
                return fp2_arr_mul(eq_a, comb)

            sc_sum, polys, x_star, fins = prove_general_sumcheck(
                [eq_r, p0, p1, q0, q1], gate_fn, degree=3, tr=tr, tag=ltag + b":sc"
            )
            expected_sum = fp2_add(v_p, fp2_mul(lam, v_q))
            assert sc_sum == expected_sum, f"GKR {tag.decode()} layer {ell} sum mismatch"
            _, c_p0, c_p1, c_q0, c_q1 = fins

            tau = tr.squeeze_fp2(ltag + b":tau")
            # LSB = tau selects even (0) vs odd (1) child; upper bits = x_star
            r_cur = [tau] + list(x_star)
            one_m_t = fp2_sub(FP2_ONE, tau)
            v_p = fp2_add(fp2_mul(one_m_t, c_p0), fp2_mul(tau, c_p1))
            v_q = fp2_add(fp2_mul(one_m_t, c_q0), fp2_mul(tau, c_q1))
            layer_proofs.append({"polys": polys, "fins": fins})

    return {
        "p_root": p_root,
        "q_root": q_root,
        "layers": layer_proofs,
    }, r_cur, v_p, v_q


def verify_rational_tree_gkr(
    proof: dict,
    k: int,
    tr: TS02Transcript,
    tag: bytes,
):
    """
    Verify GKR projective rational tree proof of depth k.
    Returns (ok, msg, p_root, q_root, r_leaf, v_p_leaf, v_q_leaf).
    """
    p_root = tuple(proof["p_root"])
    q_root = tuple(proof["q_root"])
    for v in (p_root, q_root):
        if not (0 <= int(v[0]) < P and 0 <= int(v[1]) < P):
            return False, f"{tag.decode()}: non-canonical root", FP2_ZERO, FP2_ZERO, [], FP2_ZERO, FP2_ZERO
    if q_root == FP2_ZERO:
        return False, f"{tag.decode()}: zero denominator root", FP2_ZERO, FP2_ZERO, [], FP2_ZERO, FP2_ZERO

    layers = proof["layers"]
    if len(layers) != k:
        return False, f"{tag.decode()}: expected {k} GKR layers, got {len(layers)}", FP2_ZERO, FP2_ZERO, [], FP2_ZERO, FP2_ZERO

    tr.absorb_fp2(tag + b":root", (p_root, q_root))

    r_cur = []
    v_p = p_root
    v_q = q_root

    for ell in range(k):
        ltag = tag + f":l{ell}".encode()
        lp = layers[ell]
        fins = [tuple(x) for x in lp["fins"]]
        for v in fins:
            if not (0 <= int(v[0]) < P and 0 <= int(v[1]) < P):
                return False, f"{tag.decode()}: non-canonical fin at layer {ell}", FP2_ZERO, FP2_ZERO, [], FP2_ZERO, FP2_ZERO

        if ell == 0:
            if len(lp["polys"]) != 0 or len(fins) != 4:
                return False, f"{tag.decode()}: invalid layer 0 shape", FP2_ZERO, FP2_ZERO, [], FP2_ZERO, FP2_ZERO
            c_p0, c_p1, c_q0, c_q1 = fins
            if fp2_add(fp2_mul(c_p0, c_q1), fp2_mul(c_p1, c_q0)) != v_p:
                return False, f"{tag.decode()}: layer 0 P gate mismatch", FP2_ZERO, FP2_ZERO, [], FP2_ZERO, FP2_ZERO
            if fp2_mul(c_q0, c_q1) != v_q:
                return False, f"{tag.decode()}: layer 0 Q gate mismatch", FP2_ZERO, FP2_ZERO, [], FP2_ZERO, FP2_ZERO
            tr.absorb_fp2(ltag + b":l0fin", fins)
            tau = tr.squeeze_fp2(ltag + b":tau")
            r_cur = [tau]
            one_m_t = fp2_sub(FP2_ONE, tau)
            v_p = fp2_add(fp2_mul(one_m_t, c_p0), fp2_mul(tau, c_p1))
            v_q = fp2_add(fp2_mul(one_m_t, c_q0), fp2_mul(tau, c_q1))
        else:
            lam = tr.squeeze_fp2(ltag + b":lam")
            if len(fins) != 5:
                return False, f"{tag.decode()}: layer {ell} fins len != 5", FP2_ZERO, FP2_ZERO, [], FP2_ZERO, FP2_ZERO
            claimed_sum = fp2_add(v_p, fp2_mul(lam, v_q))
            ok, msg, x_star, exp_val = verify_general_sumcheck(
                claimed_sum, lp["polys"], fins, degree=3, k=ell, tr=tr, tag=ltag + b":sc"
            )
            if not ok:
                return False, msg, FP2_ZERO, FP2_ZERO, [], FP2_ZERO, FP2_ZERO
            f_eq, c_p0, c_p1, c_q0, c_q1 = fins
            ver_eq = _eval_eq_point(r_cur, x_star)
            if f_eq != ver_eq:
                return False, f"{tag.decode()}: layer {ell} eq mismatch", FP2_ZERO, FP2_ZERO, [], FP2_ZERO, FP2_ZERO
            p_gate = fp2_add(fp2_mul(c_p0, c_q1), fp2_mul(c_p1, c_q0))
            q_gate = fp2_mul(c_q0, c_q1)
            if fp2_mul(ver_eq, fp2_add(p_gate, fp2_mul(lam, q_gate))) != exp_val:
                return False, f"{tag.decode()}: layer {ell} gate identity mismatch", FP2_ZERO, FP2_ZERO, [], FP2_ZERO, FP2_ZERO

            tau = tr.squeeze_fp2(ltag + b":tau")
            r_cur = [tau] + list(x_star)
            one_m_t = fp2_sub(FP2_ONE, tau)
            v_p = fp2_add(fp2_mul(one_m_t, c_p0), fp2_mul(tau, c_p1))
            v_q = fp2_add(fp2_mul(one_m_t, c_q0), fp2_mul(tau, c_q1))

    return True, "ok", p_root, q_root, r_cur, v_p, v_q


def prove_gkr_logup(
    qk_arr: np.ndarray,   # [Q, 2] uint64
    qv_arr,               # [Q, 2] uint64 or None for 1D
    tk_arr: np.ndarray,   # [T, 2] uint64
    tv_arr,               # [T, 2] uint64 or None for 1D
    m_arr: np.ndarray,    # [T, 2] uint64
    alpha,
    beta,
    tr: TS02Transcript,
    tag: bytes,
):
    """
    Prove 1D or 2D LogUp multiset inclusion using GKR-LogUp with ZERO committed inverses.
    Returns (proof_dict, main_claims) where main_claims binds ONLY committed W_main slices!
    """
    Q = int(qk_arr.shape[0])
    T = int(tk_arr.shape[0])
    alpha_arr = np.array(alpha, dtype=np.uint64)
    beta_arr = np.array(beta, dtype=np.uint64)

    # Query tree leaves: p_w = 1, q_w = beta - qk (- alpha * qv)
    p_w = np.zeros((Q, 2), dtype=np.uint64)
    p_w[:, 0] = 1
    comb_w = fp2_arr_add(qk_arr, fp2_arr_mul(qv_arr, alpha_arr)) if qv_arr is not None else qk_arr
    q_w = fp2_arr_sub(np.broadcast_to(beta_arr, (Q, 2)), comb_w)

    # Table tree leaves: p_t = m_tbl, q_t = beta - tk (- alpha * tv)
    p_t = m_arr
    comb_t = fp2_arr_add(tk_arr, fp2_arr_mul(tv_arr, alpha_arr)) if tv_arr is not None else tk_arr
    q_t = fp2_arr_sub(np.broadcast_to(beta_arr, (T, 2)), comb_t)

    tree_w, r_w, vp_w, vq_w = prove_rational_tree_gkr(p_w, q_w, tr, tag + b":w")
    tree_t, r_t, vp_t, vq_t = prove_rational_tree_gkr(p_t, q_t, tr, tag + b":t")

    assert vp_w == FP2_ONE, f"{tag.decode()}: constant-1 query numerator mismatch"
    assert fp2_mul(tree_w["p_root"], tree_t["q_root"]) == fp2_mul(tree_t["p_root"], tree_w["q_root"]), (
        f"{tag.decode()}: rational sum mismatch"
    )

    main_claims = []
    if qv_arr is None:
        # 1D: vq_w == beta - qk(r_w) => qk(r_w) = beta - vq_w
        v_qk = fp2_sub(beta, vq_w)
        leaf_q_evals = ()
        main_claims.append(("qk", r_w, v_qk))
    else:
        eq_rw = fp2_eq_table(r_w)
        v_qk = _dot_fp2(eq_rw, qk_arr)
        v_qv = _dot_fp2(eq_rw, qv_arr)
        assert fp2_sub(beta, fp2_add(v_qk, fp2_mul(alpha, v_qv))) == vq_w
        leaf_q_evals = (v_qk, v_qv)
        tr.absorb_fp2(tag + b":qleaf", leaf_q_evals)
        main_claims.append(("qk", r_w, v_qk))
        main_claims.append(("qv", r_w, v_qv))

    main_claims.append(("m", r_t, vp_t))

    return {
        "tree_w": tree_w,
        "tree_t": tree_t,
        "leaf_q_evals": leaf_q_evals,
    }, main_claims


def verify_gkr_logup(
    proof: dict,
    q_bits: int,
    tk_arr: np.ndarray,
    tv_arr,
    alpha,
    beta,
    tr: TS02Transcript,
    tag: bytes,
):
    """
    Verify GKR-LogUp proof with ZERO committed inverses.
    Returns (ok, msg, main_claims).
    """
    t_bits = int(tk_arr.shape[0]).bit_length() - 1
    ok, msg, pw_r, qw_r, r_w, vp_w, vq_w = verify_rational_tree_gkr(proof["tree_w"], q_bits, tr, tag + b":w")
    if not ok:
        return False, msg, []
    ok, msg, pt_r, qt_r, r_t, vp_t, vq_t = verify_rational_tree_gkr(proof["tree_t"], t_bits, tr, tag + b":t")
    if not ok:
        return False, msg, []

    if fp2_mul(pw_r, qt_r) != fp2_mul(pt_r, qw_r):
        return False, f"{tag.decode()}: rational sum cross-product mismatch", []
    if vp_w != FP2_ONE:
        return False, f"{tag.decode()}: query leaf numerator != 1", []

    # Independently evaluate public table denominator at r_t
    eq_rt = fp2_eq_table(r_t)
    alpha_arr = np.array(alpha, dtype=np.uint64)
    beta_arr = np.array(beta, dtype=np.uint64)
    comb_t = fp2_arr_add(tk_arr, fp2_arr_mul(tv_arr, alpha_arr)) if tv_arr is not None else tk_arr
    den_t_pub = fp2_arr_sub(np.broadcast_to(beta_arr, (len(tk_arr), 2)), comb_t)
    ver_qt = _dot_fp2(eq_rt, den_t_pub)
    if vq_t != ver_qt:
        return False, f"{tag.decode()}: public table leaf denominator mismatch", []

    main_claims = []
    if tv_arr is None:
        if len(proof["leaf_q_evals"]) != 0:
            return False, f"{tag.decode()}: unexpected 2D leaf evals on 1D lookup", []
        v_qk = fp2_sub(beta, vq_w)
        main_claims.append(("qk", r_w, v_qk))
    else:
        lqe = [tuple(x) for x in proof["leaf_q_evals"]]
        if len(lqe) != 2:
            return False, f"{tag.decode()}: expected 2 leaf query evals", []
        v_qk, v_qv = lqe
        for v in (v_qk, v_qv):
            if not (0 <= int(v[0]) < P and 0 <= int(v[1]) < P):
                return False, f"{tag.decode()}: non-canonical leaf query eval", []
        if fp2_sub(beta, fp2_add(v_qk, fp2_mul(alpha, v_qv))) != vq_w:
            return False, f"{tag.decode()}: 2D query leaf denominator mismatch", []
        tr.absorb_fp2(tag + b":qleaf", (v_qk, v_qv))
        main_claims.append(("qk", r_w, v_qk))
        main_claims.append(("qv", r_w, v_qv))

    main_claims.append(("m", r_t, vp_t))
    return True, "ok", main_claims
