//! TokenScope TS02 Extension Field F_{p^2} (p = 2^61 - 1, u^2 + 1 = 0),
//! Radix-2 NTT over the 2^62 subgroup of F_{p^2}*, TS02 SHA-256 Fiat-Shamir
//! Transcript, and Transparent Reed-Solomon Ligero Merkle PCS Verifier.

use crate::m61::{add_m61, inv_m61, mul_m61, sub_m61, P};
use crate::sha256::Sha256;

pub const RS_BLOWUP: usize = 8;
pub const PCS_NUM_QUERIES: usize = 128;

/// Canonical primitive 2^62-th root of unity in F_{p^2}* matching Python ts02_field.ROOT_2_62.
pub const ROOT_2_62: Fp2 = Fp2(1649274078120318132, 1985410294053884626);

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Fp2(pub u64, pub u64);

impl Fp2 {
    pub const ZERO: Fp2 = Fp2(0, 0);
    pub const ONE: Fp2 = Fp2(1, 0);

    #[inline]
    pub fn from_i64(v: i64) -> Self {
        let p = P as i128;
        let r = ((v as i128) % p + p) % p;
        Fp2(r as u64, 0)
    }

    #[inline]
    pub fn is_canonical(self) -> bool {
        self.0 < P && self.1 < P
    }

    #[inline]
    pub fn add(self, b: Fp2) -> Fp2 {
        Fp2(add_m61(self.0, b.0), add_m61(self.1, b.1))
    }

    #[inline]
    pub fn sub(self, b: Fp2) -> Fp2 {
        Fp2(sub_m61(self.0, b.0), sub_m61(self.1, b.1))
    }

    #[inline]
    pub fn neg(self) -> Fp2 {
        Fp2(
            if self.0 == 0 { 0 } else { P - self.0 },
            if self.1 == 0 { 0 } else { P - self.1 },
        )
    }

    #[inline]
    pub fn mul(self, b: Fp2) -> Fp2 {
        let t0 = mul_m61(self.0, b.0);
        let t1 = mul_m61(self.1, b.1);
        let t2 = mul_m61(self.0, b.1);
        let t3 = mul_m61(self.1, b.0);
        Fp2(sub_m61(t0, t1), add_m61(t2, t3))
    }

    #[inline]
    pub fn sq(self) -> Fp2 {
        let t0 = mul_m61(self.0, self.0);
        let t1 = mul_m61(self.1, self.1);
        let cross = mul_m61(self.0, self.1);
        Fp2(sub_m61(t0, t1), add_m61(cross, cross))
    }

    #[inline]
    pub fn inv(self) -> Option<Fp2> {
        if self.0 == 0 && self.1 == 0 {
            return None;
        }
        let norm = add_m61(mul_m61(self.0, self.0), mul_m61(self.1, self.1));
        if norm == 0 {
            return None;
        }
        let inv_n = inv_m61(norm);
        let neg1 = if self.1 == 0 { 0 } else { P - self.1 };
        Some(Fp2(mul_m61(self.0, inv_n), mul_m61(neg1, inv_n)))
    }

    pub fn pow(mut self, mut exp: u64) -> Fp2 {
        let mut res = Fp2::ONE;
        while exp > 0 {
            if (exp & 1) != 0 {
                res = res.mul(self);
            }
            self = self.sq();
            exp >>= 1;
        }
        res
    }
}

pub fn primitive_root_of_unity(n: usize) -> Fp2 {
    primitive_root_of_unity_u64(n as u64)
}

pub fn primitive_root_of_unity_u64(n: u64) -> Fp2 {
    debug_assert!(n >= 1 && n.is_power_of_two());
    let k = n.trailing_zeros();
    ROOT_2_62.pow(1u64 << (62 - k))
}

/// Build multilinear equality table eq(r_vec, x) with r_vec[0] = LSB.
pub fn eq_table(r_vec: &[Fp2], limit: Option<usize>) -> Vec<Fp2> {
    let mut tbl = Vec::with_capacity(1usize << r_vec.len());
    tbl.push(Fp2::ONE);
    for &bit_r in r_vec {
        let one_minus_r = Fp2::ONE.sub(bit_r);
        let cur_len = tbl.len();
        tbl.resize(cur_len * 2, Fp2::ZERO);
        for i in 0..cur_len {
            let v = tbl[i];
            tbl[i] = v.mul(one_minus_r);
            tbl[i + cur_len] = v.mul(bit_r);
        }
    }
    if let Some(l) = limit {
        tbl.truncate(l);
    }
    tbl
}

#[inline]
pub fn eval_eq_point(r: &[Fp2], x: &[Fp2]) -> Fp2 {
    let mut acc = Fp2::ONE;
    for (&ri, &xi) in r.iter().zip(x.iter()) {
        let t1 = ri.mul(xi);
        let t2 = Fp2::ONE.sub(ri).mul(Fp2::ONE.sub(xi));
        acc = acc.mul(t1.add(t2));
    }
    acc
}

#[inline]
pub fn dot_fp2(a: &[Fp2], b: &[Fp2]) -> Fp2 {
    let mut acc = Fp2::ZERO;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc = acc.add(x.mul(y));
    }
    acc
}

/// In-place Radix-2 Cooley-Tukey NTT over F_{p^2}.
pub fn ntt_in_place(a: &mut [Fp2]) {
    let n = a.len();
    debug_assert!(n >= 1 && n.is_power_of_two());
    if n == 1 {
        return;
    }
    let logn = n.trailing_zeros();
    for i in 0..n {
        let rev = (i as u32).reverse_bits() >> (32 - logn);
        let j = rev as usize;
        if i < j {
            a.swap(i, j);
        }
    }
    let omega_full = primitive_root_of_unity(n);
    let mut half = 1usize;
    while half < n {
        let step = half << 1;
        let w_step = omega_full.pow((n / step) as u64);
        let mut tw = Vec::with_capacity(half);
        let mut cur = Fp2::ONE;
        for _ in 0..half {
            tw.push(cur);
            cur = cur.mul(w_step);
        }
        for chunk in a.chunks_exact_mut(step) {
            for j in 0..half {
                let u = chunk[j];
                let v = chunk[j + half].mul(tw[j]);
                chunk[j] = u.add(v);
                chunk[j + half] = u.sub(v);
            }
        }
        half = step;
    }
}

pub fn rs_encode_row(msg: &[Fp2], blowup: usize) -> Vec<Fp2> {
    let mut buf = vec![Fp2::ZERO; msg.len() * blowup];
    buf[..msg.len()].copy_from_slice(msg);
    ntt_in_place(&mut buf);
    buf
}

/// Evaluate univariate polynomial of degree d given values at t = 0..=d at point x in F_{p^2}.
pub fn lagrange_eval(evals: &[Fp2], x: Fp2) -> Result<Fp2, String> {
    let d = evals.len().saturating_sub(1);
    let mut res = Fp2::ZERO;
    for i in 0..=d {
        let mut num = Fp2::ONE;
        let mut den = Fp2::ONE;
        let fi = Fp2(i as u64, 0);
        for j in 0..=d {
            if i == j {
                continue;
            }
            let fj = Fp2(j as u64, 0);
            num = num.mul(x.sub(fj));
            den = den.mul(fi.sub(fj));
        }
        let inv_den = den.inv().ok_or_else(|| "lagrange zero denominator".to_string())?;
        res = res.add(evals[i].mul(num.mul(inv_den)));
    }
    Ok(res)
}

/// Domain-separated SHA-256 Fiat-Shamir Transcript matching Python `TS02Transcript` byte-for-byte.
pub struct Ts02Transcript {
    state: [u8; 32],
    ctr: u64,
}

impl Ts02Transcript {
    pub fn new(domain_sep: &[u8]) -> Self {
        let mut h = Sha256::new();
        h.update(b"TS02-INIT:");
        h.update(domain_sep);
        Self { state: h.finalize(), ctr: 0 }
    }

    pub fn absorb_bytes(&mut self, label: &[u8], data: &[u8]) {
        let mut h = Sha256::new();
        h.update(b"A");
        h.update(&self.state);
        h.update(&(label.len() as u32).to_le_bytes());
        h.update(label);
        h.update(&(data.len() as u64).to_le_bytes());
        h.update(data);
        self.state = h.finalize();
    }

    pub fn absorb_u64s(&mut self, label: &[u8], vals: &[u64]) {
        let mut raw = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.absorb_bytes(label, &raw);
    }

    pub fn absorb_i32s(&mut self, label: &[u8], vals: &[i32]) {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.absorb_bytes(label, &raw);
    }

    pub fn absorb_fp2s(&mut self, label: &[u8], vals: &[Fp2]) {
        let mut raw = Vec::with_capacity(vals.len() * 16);
        for &v in vals {
            raw.extend_from_slice(&v.0.to_le_bytes());
            raw.extend_from_slice(&v.1.to_le_bytes());
        }
        self.absorb_bytes(label, &raw);
    }

    fn squeeze_m61(&mut self, label: &[u8]) -> u64 {
        loop {
            let mut h = Sha256::new();
            h.update(b"S");
            h.update(&self.state);
            h.update(&(label.len() as u32).to_le_bytes());
            h.update(label);
            h.update(&self.ctr.to_le_bytes());
            let digest = h.finalize();
            self.ctr += 1;

            let mut r = Sha256::new();
            r.update(b"R");
            r.update(&self.state);
            r.update(&digest);
            self.state = r.finalize();

            let v = u64::from_le_bytes(digest[0..8].try_into().unwrap()) & P;
            if v < P {
                return v;
            }
        }
    }

    pub fn squeeze_fp2(&mut self, label: &[u8]) -> Fp2 {
        let mut l0 = Vec::with_capacity(label.len() + 2);
        l0.extend_from_slice(label);
        l0.extend_from_slice(b":0");
        let c0 = self.squeeze_m61(&l0);
        let mut l1 = Vec::with_capacity(label.len() + 2);
        l1.extend_from_slice(label);
        l1.extend_from_slice(b":1");
        let c1 = self.squeeze_m61(&l1);
        Fp2(c0, c1)
    }

    pub fn squeeze_fp2_vec(&mut self, label: &[u8], n: usize) -> Vec<Fp2> {
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut lbl = Vec::with_capacity(label.len() + 12);
            lbl.extend_from_slice(label);
            lbl.extend_from_slice(format!("[{}]", i).as_bytes());
            out.push(self.squeeze_fp2(&lbl));
        }
        out
    }

    pub fn squeeze_indices(&mut self, label: &[u8], count: usize, domain_size: usize) -> Vec<usize> {
        self.squeeze_indices_u64(label, count, domain_size as u64)
            .into_iter()
            .map(|v| v as usize)
            .collect()
    }

    pub fn squeeze_indices_u64(&mut self, label: &[u8], count: usize, domain_size: u64) -> Vec<u64> {
        let bits = if domain_size <= 1 { 0 } else { (domain_size - 1).ilog2() + 1 };
        let mask: u64 = if bits == 0 { 0 } else { (1u64 << bits) - 1 };
        let mut out = Vec::with_capacity(count);
        while out.len() < count {
            let v = self.squeeze_m61(label) & mask;
            if v < domain_size {
                out.push(v);
            }
        }
        out
    }
}

pub fn hash_merkle_leaf(col_idx: u32, col: &[Fp2]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"TS02-LEAF:");
    h.update(&col_idx.to_le_bytes());
    for &v in col {
        h.update(&v.0.to_le_bytes());
        h.update(&v.1.to_le_bytes());
    }
    h.finalize()
}

pub fn verify_merkle_path(root: &[u8; 32], idx: usize, leaf_hash: [u8; 32], path: &[[u8; 32]]) -> bool {
    let mut h = leaf_hash;
    let mut pos = idx;
    for sib in path {
        let mut nh = Sha256::new();
        nh.update(b"TS02-NODE:");
        if (pos & 1) == 0 {
            nh.update(&h);
            nh.update(sib);
        } else {
            nh.update(sib);
            nh.update(&h);
        }
        h = nh.finalize();
        pos >>= 1;
    }
    &h == root
}

pub fn verify_general_sumcheck(
    claimed_sum: Fp2,
    polys: &[Vec<Fp2>],
    final_evals: &[Fp2],
    degree: usize,
    k: usize,
    tr: &mut Ts02Transcript,
    tag: &[u8],
) -> Result<(Vec<Fp2>, Fp2), String> {
    if !claimed_sum.is_canonical() {
        return Err("non-canonical claimed_sum".into());
    }
    let mut lbl_sum = tag.to_vec();
    lbl_sum.extend_from_slice(b":sum");
    tr.absorb_fp2s(&lbl_sum, &[claimed_sum]);

    if polys.len() != k {
        return Err(format!("expected {} sumcheck rounds, got {}", k, polys.len()));
    }
    let mut exp = claimed_sum;
    let mut r_chal = Vec::with_capacity(k);
    for (rnd, evs) in polys.iter().enumerate() {
        if evs.len() != degree + 1 {
            return Err(format!("round {} wrong degree", rnd));
        }
        for &v in evs {
            if !v.is_canonical() {
                return Err(format!("non-canonical element in round {}", rnd));
            }
        }
        if evs[0].add(evs[1]) != exp {
            return Err(format!("round {} sum mismatch", rnd));
        }
        let mut lr = tag.to_vec();
        lr.extend_from_slice(format!(":r{}", rnd).as_bytes());
        tr.absorb_fp2s(&lr, evs);

        let mut lc = tag.to_vec();
        lc.extend_from_slice(format!(":c{}", rnd).as_bytes());
        let ch = tr.squeeze_fp2(&lc);
        r_chal.push(ch);
        exp = lagrange_eval(evs, ch)?;
    }
    for &v in final_evals {
        if !v.is_canonical() {
            return Err("non-canonical final eval".into());
        }
    }
    let mut lf = tag.to_vec();
    lf.extend_from_slice(b":fin");
    tr.absorb_fp2s(&lf, final_evals);
    Ok((r_chal, exp))
}

pub struct OpenedCol {
    pub idx: u32,
    pub col: Vec<Fp2>,
    pub path: Vec<[u8; 32]>,
}

pub struct PcsOpening {
    pub m: usize,
    pub n: usize,
    pub blowup: usize,
    pub batch_polys: Vec<[Fp2; 3]>,
    pub w_star: Fp2,
    pub g_star: Fp2,
    pub w_prox: Vec<Fp2>,
    pub w_eval: Vec<Fp2>,
    pub opened_cols: Vec<OpenedCol>,
}

pub fn pcs_batch_verify(
    root: &[u8; 32],
    claims: &[(Vec<Fp2>, Fp2)],
    op: &PcsOpening,
    tr: &mut Ts02Transcript,
    tag: &[u8],
    expected_total: usize,
) -> Result<(), String> {
    if op.m < 1 || op.n < 1 || !op.m.is_power_of_two() || !op.n.is_power_of_two() || op.blowup != RS_BLOWUP {
        return Err("pcs: invalid matrix shape or blowup".into());
    }
    if op.m.checked_mul(op.n) != Some(expected_total) {
        return Err(format!("pcs: matrix size mismatch ({}*{} != {})", op.m, op.n, expected_total));
    }
    let log_m = op.m.trailing_zeros() as usize;
    let log_n = op.n.trailing_zeros() as usize;
    let log_tot = log_m + log_n;
    for (rk, _) in claims {
        if rk.len() != log_tot {
            return Err("pcs: claim point length mismatch".into());
        }
    }

    let mut lbl_g = tag.to_vec();
    lbl_g.extend_from_slice(b":batch_gamma");
    let gammas = tr.squeeze_fp2_vec(&lbl_g, claims.len());

    let mut claimed_sum = Fp2::ZERO;
    for (&gk, (_, vk)) in gammas.iter().zip(claims.iter()) {
        claimed_sum = claimed_sum.add(gk.mul(*vk));
    }

    // Verify K-to-1 degree-2 Sumcheck
    if op.batch_polys.len() != log_tot {
        return Err("pcs: k21 wrong round count".into());
    }
    let inv2_fp2 = Fp2((P + 1) >> 1, 0);
    let mut exp = claimed_sum;
    let mut r_star = Vec::with_capacity(log_tot);
    for (rnd, &[s0, s1, s2]) in op.batch_polys.iter().enumerate() {
        if !s0.is_canonical() || !s1.is_canonical() || !s2.is_canonical() {
            return Err("pcs: non-canonical k21 round element".into());
        }
        if s0.add(s1) != exp {
            return Err(format!("pcs: k21 round {} sum mismatch", rnd));
        }
        let mut lr = tag.to_vec();
        lr.extend_from_slice(format!(":k21:r{}", rnd).as_bytes());
        tr.absorb_fp2s(&lr, &[s0, s1, s2]);
        let mut lc = tag.to_vec();
        lc.extend_from_slice(format!(":k21:c{}", rnd).as_bytes());
        let ch = tr.squeeze_fp2(&lc);
        r_star.push(ch);
        let c2 = s2.sub(s1.add(s1)).add(s0).mul(inv2_fp2);
        let c1 = s1.sub(s0).sub(c2);
        exp = s0.add(ch.mul(c1.add(ch.mul(c2))));
    }

    if !op.w_star.is_canonical() || !op.g_star.is_canonical() {
        return Err("pcs: non-canonical k21 final".into());
    }
    let mut lfin = tag.to_vec();
    lfin.extend_from_slice(b":k21:fin");
    tr.absorb_fp2s(&lfin, &[op.w_star, op.g_star]);
    if op.w_star.mul(op.g_star) != exp {
        return Err("pcs: k21 final product mismatch".into());
    }

    let mut ver_g = Fp2::ZERO;
    for (&gk, (rk, _)) in gammas.iter().zip(claims.iter()) {
        ver_g = ver_g.add(gk.mul(eval_eq_point(rk, &r_star)));
    }
    if ver_g != op.g_star {
        return Err("pcs: k21 eq combiner mismatch".into());
    }

    if op.w_prox.len() != op.n || op.w_eval.len() != op.n {
        return Err("pcs: invalid w_prox/w_eval length".into());
    }
    if op.opened_cols.len() != PCS_NUM_QUERIES {
        return Err(format!(
            "pcs: opened column count must equal protocol constant {} (got {})",
            PCS_NUM_QUERIES,
            op.opened_cols.len()
        ));
    }
    let n_cols = op.n.checked_mul(op.blowup).ok_or_else(|| "pcs: n_cols overflow".to_string())?;
    let expected_depth = n_cols.trailing_zeros() as usize;

    let mut lrho = tag.to_vec();
    lrho.extend_from_slice(b":prox_rho");
    let rho = tr.squeeze_fp2(&lrho);
    let mut u_prox = Vec::with_capacity(op.m);
    let mut cur = Fp2::ONE;
    for _ in 0..op.m {
        u_prox.push(cur);
        cur = cur.mul(rho);
    }
    let eq_high = eq_table(&r_star[log_n..], None);
    let eq_low = eq_table(&r_star[..log_n], None);

    for &v in op.w_prox.iter().chain(op.w_eval.iter()) {
        if !v.is_canonical() {
            return Err("pcs: non-canonical w_prox/w_eval".into());
        }
    }
    let wp_cap = op.n.checked_mul(16).ok_or_else(|| "pcs: wp_bytes overflow".to_string())?;
    let mut wp_bytes = Vec::with_capacity(wp_cap);
    for &v in &op.w_prox {
        wp_bytes.extend_from_slice(&v.0.to_le_bytes());
        wp_bytes.extend_from_slice(&v.1.to_le_bytes());
    }
    let mut we_bytes = Vec::with_capacity(wp_cap);
    for &v in &op.w_eval {
        we_bytes.extend_from_slice(&v.0.to_le_bytes());
        we_bytes.extend_from_slice(&v.1.to_le_bytes());
    }
    let mut lwp = tag.to_vec();
    lwp.extend_from_slice(b":w_prox");
    tr.absorb_bytes(&lwp, &wp_bytes);
    let mut lwe = tag.to_vec();
    lwe.extend_from_slice(b":w_eval");
    tr.absorb_bytes(&lwe, &we_bytes);

    if dot_fp2(&op.w_eval, &eq_low) != op.w_star {
        return Err("pcs: evaluation inner product mismatch".into());
    }

    let cw_prox = rs_encode_row(&op.w_prox, op.blowup);
    let cw_eval = rs_encode_row(&op.w_eval, op.blowup);

    let mut lnq = tag.to_vec();
    lnq.extend_from_slice(b":nq");
    tr.absorb_bytes(&lnq, &(PCS_NUM_QUERIES as u32).to_le_bytes());
    let mut lq = tag.to_vec();
    lq.extend_from_slice(b":col_q");
    let q_indices = tr.squeeze_indices(&lq, PCS_NUM_QUERIES, n_cols);

    for (&q_idx, item) in q_indices.iter().zip(op.opened_cols.iter()) {
        if item.idx as usize != q_idx {
            return Err(format!("pcs: col index mismatch ({} != {})", item.idx, q_idx));
        }
        if item.col.len() != op.m {
            return Err("pcs: wrong col length".into());
        }
        if item.path.len() != expected_depth {
            return Err(format!("pcs: merkle path depth mismatch ({} != {})", item.path.len(), expected_depth));
        }
        for &v in &item.col {
            if !v.is_canonical() {
                return Err("pcs: non-canonical col entry".into());
            }
        }
        let leaf_h = hash_merkle_leaf(item.idx, &item.col);
        if !verify_merkle_path(root, q_idx, leaf_h, &item.path) {
            return Err(format!("pcs: merkle path verification failed at col {}", q_idx));
        }
        if dot_fp2(&u_prox, &item.col) != cw_prox[q_idx] {
            return Err(format!("pcs: proximity mismatch at col {}", q_idx));
        }
        if dot_fp2(&eq_high, &item.col) != cw_eval[q_idx] {
            return Err(format!("pcs: evaluation consistency mismatch at col {}", q_idx));
        }
    }
    Ok(())
}
