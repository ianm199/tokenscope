//! Zero-dependency, zero-unsafe Rust/WASM BaseFold PCS Verifier over M61 / F_{p^2}.
//!
//! Mirrors `tokenscope/ts03_basefold.py` byte-for-byte:
//!   - Rate-1/8 Reed-Solomon foldable code over F_{p^2} (p = 2^61 - 1, u^2 + 1 = 0)
//!   - Fixed protocol constants: blowup = 8, num_queries = 128 (~106-bit query soundness in
//!     the unique-decoding regime; ~85-bit BCIKS20 fold-phase soundness at N = 2^29 over F_{p^2}),
//!     fold_log = 3 (8-to-1 cosets)
//!   - Interleaved MSB-first degree-2 Sumcheck for K-to-1 batch evaluation
//!   - Deduplicated bottom-up SHA-256 coset Merkle multi-proof verification

use crate::fp2::{
    dot_fp2, eval_eq_point, ntt_in_place, primitive_root_of_unity_u64, Fp2, Ts02Transcript,
};
use crate::m61::P;
use crate::sha256::Sha256;
use std::collections::HashMap;

pub const BASEFOLD_BLOWUP: usize = 8;
pub const BASEFOLD_NUM_QUERIES: usize = 128;
pub const BASEFOLD_FOLD_LOG: usize = 3;
pub const BASEFOLD_MIN_STOP_LOG: usize = 4;

pub struct BaseFoldLayerOpening {
    pub cosets: Vec<Vec<Fp2>>,
    pub aux_hashes: Vec<[u8; 32]>,
}

pub struct BaseFoldOpening {
    pub log_n: usize,
    pub blowup: usize,
    pub fold_log: usize,
    pub stop_log: usize,
    pub sumcheck_polys: Vec<[Fp2; 3]>,
    pub layer_roots: Vec<[u8; 32]>,
    pub final_coeffs: Vec<Fp2>,
    pub layer_openings: Vec<BaseFoldLayerOpening>,
}

pub fn basefold_stop_log(log_n: usize, fold_log: usize) -> usize {
    if log_n <= BASEFOLD_MIN_STOP_LOG {
        return log_n;
    }
    let rem = (log_n - BASEFOLD_MIN_STOP_LOG) % fold_log;
    (BASEFOLD_MIN_STOP_LOG + rem).min(log_n)
}

pub fn basefold_encode(msg: &[Fp2], blowup: usize) -> Vec<Fp2> {
    let n = msg.len();
    debug_assert!(n >= 1 && n.is_power_of_two());
    let mut buf = vec![Fp2::ZERO; n * blowup];
    if n == 1 {
        buf[0] = msg[0];
    } else {
        let logn = n.trailing_zeros();
        for (x, &v) in msg.iter().enumerate() {
            let rev = ((x as u32).reverse_bits() >> (32 - logn)) as usize;
            buf[rev] = v;
        }
    }
    ntt_in_place(&mut buf);
    buf
}

fn bf_hash_leaf(coset_idx: u32, coset: &[Fp2]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"TS03-BF-LEAF:");
    h.update(&coset_idx.to_le_bytes());
    for &p in coset {
        h.update(&p.0.to_le_bytes());
        h.update(&p.1.to_le_bytes());
    }
    h.finalize()
}

fn bf_hash_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"TS03-BF-NODE:");
    h.update(left);
    h.update(right);
    h.finalize()
}

fn verify_coset_merkle_multi(
    root: &[u8; 32],
    n_leaves: u64,
    k: usize,
    uniq_indices: &[u64],
    cosets: &[Vec<Fp2>],
    aux_hashes: &[[u8; 32]],
) -> Result<(), String> {
    if cosets.len() != uniq_indices.len() {
        return Err("coset count mismatch".into());
    }
    if n_leaves < 1 || !n_leaves.is_power_of_two() {
        return Err("invalid n_leaves".into());
    }
    let depth = n_leaves.trailing_zeros() as usize;

    let mut cur_pairs: Vec<(u64, [u8; 32])> = Vec::with_capacity(uniq_indices.len());
    for (&idx, coset) in uniq_indices.iter().zip(cosets.iter()) {
        if idx >= n_leaves {
            return Err("coset index out of bounds".into());
        }
        if coset.len() != k {
            return Err("coset width mismatch".into());
        }
        for &v in coset {
            if !v.is_canonical() {
                return Err("non-canonical Fp2 element in opened coset".into());
            }
        }
        if idx >= (1u64 << 32) {
            return Err("coset index exceeds u32".into());
        }
        cur_pairs.push((idx, bf_hash_leaf(idx as u32, coset)));
    }

    let mut aux_ptr = 0usize;
    for _ in 0..depth {
        let mut nxt_pairs: Vec<(u64, [u8; 32])> = Vec::with_capacity(cur_pairs.len());
        let mut i = 0usize;
        let n_cur = cur_pairs.len();
        while i < n_cur {
            let (idx, h) = cur_pairs[i];
            let sib = idx ^ 1;
            if (idx & 1) == 0 && (i + 1) < n_cur && cur_pairs[i + 1].0 == sib {
                let h_parent = bf_hash_node(&h, &cur_pairs[i + 1].1);
                nxt_pairs.push((idx >> 1, h_parent));
                i += 2;
            } else {
                if aux_ptr >= aux_hashes.len() {
                    return Err("missing aux hash in Merkle multi-proof".into());
                }
                let sib_h = &aux_hashes[aux_ptr];
                aux_ptr += 1;
                let h_parent = if (idx & 1) == 0 {
                    bf_hash_node(&h, sib_h)
                } else {
                    bf_hash_node(sib_h, &h)
                };
                nxt_pairs.push((idx >> 1, h_parent));
                i += 1;
            }
        }
        cur_pairs = nxt_pairs;
    }

    if aux_ptr != aux_hashes.len() {
        return Err("trailing unused aux hashes in Merkle multi-proof".into());
    }
    if cur_pairs.len() != 1 || cur_pairs[0].0 != 0 || &cur_pairs[0].1 != root {
        return Err("Merkle multi-proof root mismatch".into());
    }
    Ok(())
}

fn basefold_fold_coset_scalar_fast(
    coset: &[Fp2],
    coset_idx: u64,
    alphas: &[Fp2],
    omega_invs: &[Fp2],
    stride_steps: &[Fp2],
) -> Result<Fp2, String> {
    let fold_k = alphas.len();
    let k = 1usize << fold_k;
    if coset.len() != k || k > 16 {
        return Err("fold coset width mismatch".into());
    }
    let inv2 = Fp2((P + 1) >> 1, 0);
    let mut cur = [Fp2::ZERO; 16];
    cur[..k].copy_from_slice(coset);
    let mut cur_len = k;

    for r in 0..fold_k {
        let alpha = alphas[r];
        let one_m_a = Fp2::ONE.sub(alpha);
        let half_k = cur_len >> 1;
        let mut w_inv = omega_invs[r].pow(coset_idx);
        let w_step = stride_steps[r];
        for t in 0..half_k {
            let u = cur[t];
            let v = cur[t + half_k];
            let c_l = u.add(v).mul(inv2);
            let c_r = u.sub(v).mul(inv2).mul(w_inv);
            cur[t] = one_m_a.mul(c_l).add(alpha.mul(c_r));
            w_inv = w_inv.mul(w_step);
        }
        cur_len = half_k;
    }
    Ok(cur[0])
}

pub fn basefold_batch_verify(
    root_0: &[u8; 32],
    claims: &[(Vec<Fp2>, Fp2)],
    opening: &BaseFoldOpening,
    tr: &mut Ts02Transcript,
    tag: &[u8],
    expected_log_n: usize,
) -> Result<(), String> {
    if claims.is_empty() {
        return Err("empty claims".into());
    }
    if opening.blowup != BASEFOLD_BLOWUP || opening.fold_log != BASEFOLD_FOLD_LOG {
        return Err(format!(
            "unexpected BaseFold params blowup={} fold_log={}",
            opening.blowup, opening.fold_log
        ));
    }
    if opening.log_n != expected_log_n {
        return Err(format!(
            "log_n mismatch ({} != {})",
            opening.log_n, expected_log_n
        ));
    }
    let expected_stop = basefold_stop_log(opening.log_n, opening.fold_log);
    if opening.stop_log != expected_stop {
        return Err(format!(
            "invalid stop_log {} != {}",
            opening.stop_log, expected_stop
        ));
    }

    let log_n = opening.log_n;
    let blowup = opening.blowup;
    let fold_log = opening.fold_log;
    let stop_log = opening.stop_log;
    let rounds = log_n - stop_log;
    let n_layers = rounds / fold_log;

    let mut lbl = Vec::with_capacity(tag.len() + 24);
    let make_lbl = |buf: &mut Vec<u8>, suf: &[u8]| {
        buf.clear();
        buf.extend_from_slice(tag);
        buf.extend_from_slice(suf);
    };

    make_lbl(&mut lbl, b":params");
    tr.absorb_u64s(
        &lbl,
        &[
            log_n as u64,
            blowup as u64,
            fold_log as u64,
            stop_log as u64,
            BASEFOLD_NUM_QUERIES as u64,
        ],
    );

    make_lbl(&mut lbl, b":batch_gamma");
    let gammas = tr.squeeze_fp2_vec(&lbl, claims.len());

    let mut claimed = Fp2::ZERO;
    for (&g_k, (r_k, v_k)) in gammas.iter().zip(claims.iter()) {
        if r_k.len() != log_n {
            return Err("claim point dimension mismatch".into());
        }
        if !v_k.is_canonical() {
            return Err("non-canonical claim value".into());
        }
        claimed = claimed.add(g_k.mul(*v_k));
    }

    if opening.sumcheck_polys.len() != rounds {
        return Err(format!(
            "expected {} sumcheck rounds, got {}",
            rounds,
            opening.sumcheck_polys.len()
        ));
    }
    let expected_mid_roots = n_layers.saturating_sub(1);
    if opening.layer_roots.len() != expected_mid_roots {
        return Err(format!(
            "expected {} mid roots, got {}",
            expected_mid_roots,
            opening.layer_roots.len()
        ));
    }

    let mut all_roots: Vec<[u8; 32]> = Vec::with_capacity(n_layers.max(1));
    all_roots.push(*root_0);
    all_roots.extend_from_slice(&opening.layer_roots);

    let inv2 = Fp2((P + 1) >> 1, 0);
    let mut alphas: Vec<Fp2> = Vec::with_capacity(rounds);
    let mut mid_idx = 0usize;

    for (rnd, &[s0, s1, s2]) in opening.sumcheck_polys.iter().enumerate() {
        if !s0.is_canonical() || !s1.is_canonical() || !s2.is_canonical() {
            return Err(format!("non-canonical sumcheck coeff in round {}", rnd));
        }
        if s0.add(s1) != claimed {
            return Err(format!("sumcheck round {} sum mismatch", rnd));
        }
        make_lbl(&mut lbl, format!(":sc:{}", rnd).as_bytes());
        tr.absorb_fp2s(&lbl, &[s0, s1, s2]);
        make_lbl(&mut lbl, format!(":a:{}", rnd).as_bytes());
        let alpha = tr.squeeze_fp2(&lbl);
        alphas.push(alpha);

        let c2 = s2.sub(s1.add(s1)).add(s0).mul(inv2);
        let c1 = s1.sub(s0).sub(c2);
        claimed = s0.add(alpha.mul(c1.add(alpha.mul(c2))));

        if ((rnd + 1) % fold_log) == 0 && (rnd + 1) < rounds {
            mid_idx += 1;
            make_lbl(&mut lbl, format!(":root:{}", mid_idx).as_bytes());
            tr.absorb_bytes(&lbl, &all_roots[mid_idx]);
        }
    }

    let fin_len = 1usize << stop_log;
    if opening.final_coeffs.len() != fin_len {
        return Err(format!(
            "final_coeffs len mismatch ({} != {})",
            opening.final_coeffs.len(),
            fin_len
        ));
    }
    for &v in &opening.final_coeffs {
        if !v.is_canonical() {
            return Err("non-canonical final coeff".into());
        }
    }
    make_lbl(&mut lbl, b":final");
    tr.absorb_fp2s(&lbl, &opening.final_coeffs);

    // Final Sumcheck check: sum_{y in {0,1}^stop_log} final_coeffs[y] * g_final[y] == claimed
    let alpha_hi_lsb: Vec<Fp2> = alphas.iter().rev().copied().collect();
    let mut g_final = vec![Fp2::ZERO; fin_len];
    let mut eq_lo_buf = vec![Fp2::ZERO; fin_len];
    for (&g_k, (r_k, _)) in gammas.iter().zip(claims.iter()) {
        let w_hi = eval_eq_point(&r_k[stop_log..], &alpha_hi_lsb);
        let w = g_k.mul(w_hi);
        if w == Fp2::ZERO {
            continue;
        }
        eq_lo_buf[0] = w;
        let mut cur_len = 1usize;
        for &bit_r in &r_k[..stop_log] {
            if bit_r == Fp2::ZERO {
                for i in 0..cur_len {
                    eq_lo_buf[i + cur_len] = Fp2::ZERO;
                }
            } else if bit_r == Fp2::ONE {
                for i in 0..cur_len {
                    eq_lo_buf[i + cur_len] = eq_lo_buf[i];
                    eq_lo_buf[i] = Fp2::ZERO;
                }
            } else {
                let omr = Fp2::ONE.sub(bit_r);
                for i in 0..cur_len {
                    let v = eq_lo_buf[i];
                    eq_lo_buf[i] = v.mul(omr);
                    eq_lo_buf[i + cur_len] = v.mul(bit_r);
                }
            }
            cur_len <<= 1;
        }
        for (dst, &e) in g_final.iter_mut().zip(eq_lo_buf.iter()) {
            *dst = dst.add(e);
        }
    }
    if dot_fp2(&opening.final_coeffs, &g_final) != claimed {
        return Err("final sumcheck claim mismatch".into());
    }

    let c_final = basefold_encode(&opening.final_coeffs, blowup);
    if rounds == 0 {
        let mut h = Sha256::new();
        h.update(b"TS03-BF-TRIVIAL:");
        for &p in &c_final {
            h.update(&p.0.to_le_bytes());
            h.update(&p.1.to_le_bytes());
        }
        if &h.finalize() != root_0 {
            return Err("trivial basefold root mismatch".into());
        }
        if !opening.layer_openings.is_empty() {
            return Err("unexpected layer openings for trivial basefold".into());
        }
        return Ok(());
    }

    if opening.layer_openings.len() != n_layers {
        return Err(format!(
            "expected {} layer openings, got {}",
            n_layers,
            opening.layer_openings.len()
        ));
    }

    let k_coset = 1usize << fold_log;
    if log_n > 58 {
        return Err("codeword length overflow".into());
    }
    let cw_len_0: u64 = (1u64 << log_n)
        .checked_mul(blowup as u64)
        .ok_or_else(|| "codeword length overflow".to_string())?;
    let n_leaves_0: u64 = cw_len_0 / (k_coset as u64);

    make_lbl(&mut lbl, b":q");
    let q_init = tr.squeeze_indices_u64(&lbl, BASEFOLD_NUM_QUERIES, n_leaves_0);

    let mut cur_q = q_init.clone();
    let mut layer_maps: Vec<(u64, u64, HashMap<u64, &[Fp2]>)> = Vec::with_capacity(n_layers);
    let mut cur_cw_len = cw_len_0;

    for li in 0..n_layers {
        let n_leaves = cur_cw_len / (k_coset as u64);
        let mut uniq = cur_q.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let lo = &opening.layer_openings[li];
        verify_coset_merkle_multi(
            &all_roots[li],
            n_leaves,
            k_coset,
            &uniq,
            &lo.cosets,
            &lo.aux_hashes,
        )
        .map_err(|e| format!("layer {} merkle: {}", li, e))?;

        let mut lmap: HashMap<u64, &[Fp2]> = HashMap::with_capacity(uniq.len());
        for (&idx, coset) in uniq.iter().zip(lo.cosets.iter()) {
            lmap.insert(idx, coset.as_slice());
        }
        layer_maps.push((cur_cw_len, n_leaves, lmap));
        cur_cw_len >>= fold_log;
        if li + 1 < n_layers {
            let nxt_n_leaves = cur_cw_len / (k_coset as u64);
            for q in cur_q.iter_mut() {
                *q %= nxt_n_leaves;
            }
        }
    }

    // Precompute per-layer inverse roots of unity and stride steps ONCE (instead of 128x per layer!)
    let mut layer_twiddles: Vec<(Vec<Fp2>, Vec<Fp2>)> = Vec::with_capacity(n_layers);
    for li in 0..n_layers {
        let (cw_len_li, _, _) = layer_maps[li];
        let stride = cw_len_li >> fold_log;
        let mut o_invs = Vec::with_capacity(fold_log);
        let mut s_steps = Vec::with_capacity(fold_log);
        let mut cur_m = cw_len_li;
        for _ in 0..fold_log {
            let o_inv = primitive_root_of_unity_u64(cur_m)
                .inv()
                .ok_or_else(|| "zero root of unity".to_string())?;
            o_invs.push(o_inv);
            s_steps.push(o_inv.pow(stride));
            cur_m >>= 1;
        }
        layer_twiddles.push((o_invs, s_steps));
    }

    for &q0 in &q_init {
        let mut pos = q0;
        for li in 0..n_layers {
            let (_, _, ref lmap) = layer_maps[li];
            let coset = *lmap
                .get(&pos)
                .ok_or_else(|| format!("missing opened coset {} in layer {}", pos, li))?;
            let grp_alphas = &alphas[li * fold_log..(li + 1) * fold_log];
            let (ref o_invs, ref s_steps) = layer_twiddles[li];
            let folded = basefold_fold_coset_scalar_fast(coset, pos, grp_alphas, o_invs, s_steps)?;
            if li + 1 < n_layers {
                let (_, nxt_n_leaves, ref nxt_map) = layer_maps[li + 1];
                let nxt_coset_idx = pos % nxt_n_leaves;
                let nxt_slot = (pos / nxt_n_leaves) as usize;
                let nxt_coset = *nxt_map
                    .get(&nxt_coset_idx)
                    .ok_or_else(|| format!("missing next coset {} in layer {}", nxt_coset_idx, li + 1))?;
                if folded != nxt_coset[nxt_slot] {
                    return Err(format!("layer {} fold mismatch at query {}", li, q0));
                }
                pos = nxt_coset_idx;
            } else {
                let pos_u = pos as usize;
                if pos_u >= c_final.len() || folded != c_final[pos_u] {
                    return Err(format!("final layer fold mismatch at query {}", q0));
                }
            }
        }
    }

    Ok(())
}
