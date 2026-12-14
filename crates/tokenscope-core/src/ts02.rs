//! Zero-dependency, zero-unsafe Rust TS02 Composed Proof-of-Inference Verifier.
//!
//! Independently recomputes `model_digest` from the public model parameters and canonical
//! LUTs, verifies every Sumcheck, Zerocheck, public weight/bias/scale/gamma/RoPE opening,
//! 3 Sound 2-Phase LogUp-PIOPs, and both Reed-Solomon Ligero SHA-256 Merkle PCS openings.

use crate::fp2::*;
use crate::m61::P;
use crate::sha256::Sha256;
use crate::ts01::build_public_luts;
use std::collections::HashMap;

const MAGIC_TS02B: &[u8; 8] = b"TS02B\x00\x00\x01";
const LUT_SIZE: usize = 65536;
const SHIFT_W: u32 = 22;
const Y_Q14_OFFSET: u64 = 1u64 << 30;

fn next_pow2(n: usize) -> usize {
    if n <= 1 { 1 } else { n.next_power_of_two() }
}

fn bool_pt(val: usize, n_bits: usize) -> Vec<Fp2> {
    (0..n_bits)
        .map(|b| if ((val >> b) & 1) != 0 { Fp2::ONE } else { Fp2::ZERO })
        .collect()
}

fn eval_lt_const(r_bits: &[Fp2], bound: usize) -> Fp2 {
    let b = r_bits.len();
    if bound == 0 { return Fp2::ZERO; }
    if b >= (usize::BITS as usize) || bound >= (1usize << b) { return Fp2::ONE; }
    let mut eq_p = Fp2::ONE;
    let mut lt_p = Fp2::ZERO;
    for i in (0..b).rev() {
        let bi = (bound >> i) & 1;
        let ri = r_bits[i];
        let one_m = Fp2::ONE.sub(ri);
        if bi == 1 {
            lt_p = lt_p.add(eq_p.mul(one_m));
            eq_p = eq_p.mul(ri);
        } else {
            eq_p = eq_p.mul(one_m);
        }
    }
    lt_p
}

fn eval_causal_mask_mle(r_cm: &[Fp2], s_bits: usize, s: usize, h: usize) -> Fp2 {
    let r_sk = &r_cm[..s_bits];
    let r_sq = &r_cm[s_bits..2 * s_bits];
    let r_h = &r_cm[2 * s_bits..];
    let h_fac = eval_lt_const(r_h, h);
    if s == 0 { return Fp2::ZERO; }
    if s >= (1usize << s_bits) {
        let mut eq_q = Fp2::ONE;
        let mut lt_q = Fp2::ZERO;
        for i in (0..s_bits).rev() {
            let (rk, rq) = (r_sk[i], r_sq[i]);
            let (nk, nq) = (Fp2::ONE.sub(rk), Fp2::ONE.sub(rq));
            let w_eq = nk.mul(nq).add(rk.mul(rq));
            let w_lt = nk.mul(rq);
            lt_q = lt_q.add(eq_q.mul(w_lt));
            eq_q = eq_q.mul(w_eq);
        }
        return h_fac.mul(eq_q.add(lt_q));
    }
    let (mut es_eq, mut es_lt, mut ls_eq, mut ls_lt) = (Fp2::ONE, Fp2::ZERO, Fp2::ZERO, Fp2::ZERO);
    for i in (0..s_bits).rev() {
        let si = (s >> i) & 1;
        let (rk, rq) = (r_sk[i], r_sq[i]);
        let (nk, nq) = (Fp2::ONE.sub(rk), Fp2::ONE.sub(rq));
        let (w00, w01, w10, w11) = (nk.mul(nq), nk.mul(rq), rk.mul(nq), rk.mul(rq));
        let mut nls_eq = ls_eq.mul(w00.add(w11));
        let mut nls_lt = ls_lt.add(ls_eq.mul(w01));
        let (nes_eq, nes_lt) = if si == 0 {
            (es_eq.mul(w00), es_lt.mul(w00.add(w10)))
        } else {
            nls_eq = nls_eq.add(es_eq.mul(w00));
            nls_lt = nls_lt.add(es_lt.mul(w00.add(w10)));
            (es_eq.mul(w11), es_eq.mul(w01).add(es_lt.mul(w01.add(w11))))
        };
        es_eq = nes_eq; es_lt = nes_lt; ls_eq = nls_eq; ls_lt = nls_lt;
    }
    h_fac.mul(ls_eq.add(ls_lt))
}

fn expected_inv_rms_from_sum_sq(sum_sq: i64, d: usize, inv_rms_lut: &[i32]) -> i64 {
    let ms = (sum_sq / (d as i64)).max(1) as u64;
    let e = 63 - ms.leading_zeros() as i32;
    let e_even = e & !1;
    let sh = e_even - 14;
    let mant = if sh >= 0 { ms >> (sh as u32) } else { ms << ((-sh) as u32) };
    let mant_c = mant.clamp(1, 65535) as usize;
    let bi = inv_rms_lut[mant_c] as i64;
    let sh_out = 12 - (e_even >> 1);
    if sh_out >= 0 { bi << (sh_out as u32) } else { bi >> ((-sh_out) as u32) }
}

fn eval_vec_mle_i32(vec: &[i32], r_vec: &[Fp2]) -> Fp2 {
    let eq = eq_table(r_vec, Some(vec.len()));
    let mut acc = Fp2::ZERO;
    for (&e, &v) in eq.iter().zip(vec.iter()) {
        acc = acc.add(e.mul(Fp2::from_i64(v as i64)));
    }
    acc
}

fn eval_mat_mle_i8(mat: &[i8], rows: usize, cols: usize, r_row: &[Fp2], r_col: &[Fp2]) -> Fp2 {
    let eq_r = eq_table(r_row, Some(rows));
    let eq_c = eq_table(r_col, Some(cols));
    let mut v_col = vec![Fp2::ZERO; cols];
    for r in 0..rows {
        let er = eq_r[r];
        let row_slice = &mat[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let w = row_slice[c] as i64;
            if w != 0 {
                v_col[c] = v_col[c].add(er.mul(Fp2::from_i64(w)));
            }
        }
    }
    dot_fp2(&v_col, &eq_c)
}

fn eval_mat_mle_i32(mat: &[i32], rows: usize, cols: usize, r_row: &[Fp2], r_col: &[Fp2]) -> Fp2 {
    let eq_r = eq_table(r_row, Some(rows));
    let eq_c = eq_table(r_col, Some(cols));
    let mut v_col = vec![Fp2::ZERO; cols];
    for r in 0..rows {
        let er = eq_r[r];
        let row_slice = &mat[r * cols..(r + 1) * cols];
        for c in 0..cols {
            let w = row_slice[c] as i64;
            if w != 0 {
                v_col[c] = v_col[c].add(er.mul(Fp2::from_i64(w)));
            }
        }
    }
    dot_fp2(&v_col, &eq_c)
}

struct SliceInfo {
    offset: usize,
    log_len: usize,
}

struct ArenaLayout {
    slices: HashMap<String, SliceInfo>,
    total_pow2: usize,
    log_total: usize,
}

impl ArenaLayout {
    fn new(specs: Vec<(String, usize)>) -> Self {
        let mut indexed: Vec<(usize, String, usize)> = specs
            .into_iter()
            .enumerate()
            .map(|(i, (nm, rl))| (i, nm, next_pow2(rl)))
            .collect();
        indexed.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));

        let mut slices = HashMap::new();
        let mut offset = 0usize;
        for (_, nm, sz) in indexed {
            slices.insert(nm, SliceInfo { offset, log_len: sz.trailing_zeros() as usize });
            offset += sz;
        }
        let orig_total = offset.max(16);
        let total_pow2 = next_pow2(orig_total);
        let log_total = total_pow2.trailing_zeros() as usize;
        Self { slices, total_pow2, log_total }
    }

    fn to_global(&self, name: &str, r_local: &[Fp2], val: Fp2) -> Result<(Vec<Fp2>, Fp2), String> {
        let info = self.slices.get(name).ok_or_else(|| format!("arena missing slice {}", name))?;
        if r_local.len() != info.log_len {
            return Err(format!("arena slice {} var count {} != {}", name, r_local.len(), info.log_len));
        }
        let hi_idx = info.offset >> info.log_len;
        let n_hi = self.log_total - info.log_len;
        let mut pt = Vec::with_capacity(self.log_total);
        pt.extend_from_slice(r_local);
        for b in 0..n_hi {
            pt.push(if ((hi_idx >> b) & 1) != 0 { Fp2::ONE } else { Fp2::ZERO });
        }
        Ok((pt, val))
    }
}

fn build_main_layout(
    n_layers: usize, d: usize, d_ffn: usize, h: usize, h_kv: usize, vocab: usize, s: usize, sg: usize,
) -> (ArenaLayout, ArenaLayout) {
    let hd = d / h;
    let d_kv = h_kv * hd;
    let s_p = next_pow2(s);
    let sg_p = next_pow2(sg);
    let d_p = next_pow2(d);
    let dkv_p = next_pow2(d_kv);
    let dffn_p = next_pow2(d_ffn);
    let v_p = next_pow2(vocab);
    let h_p = next_pow2(h);
    let hkv_p = next_pow2(h_kv);
    let hd_p = next_pow2(hd);

    let mut u16_s: Vec<(String, usize)> = Vec::new();
    let mut oth: Vec<(String, usize)> = vec![("res_0".into(), s_p * d_p)];

    let add_aq = |u16_s: &mut Vec<(String, usize)>, oth: &mut Vec<(String, usize)>, pfx: &str, rp: usize, cp: usize| {
        oth.push((format!("{}:x_i8", pfx), rp * cp));
        oth.push((format!("{}:step", pfx), rp));
        oth.push((format!("{}:qrem", pfx), rp * cp));
        oth.push((format!("{}:sgn", pfx), rp * cp));
        oth.push((format!("{}:abs_h", pfx), rp * cp));
        u16_s.push((format!("{}:x_off", pfx), rp * cp));
        u16_s.push((format!("{}:x_off_c", pfx), rp * cp));
        u16_s.push((format!("{}:step_m1", pfx), rp));
        u16_s.push((format!("{}:step_m1_c", pfx), rp));
        u16_s.push((format!("{}:s_neg", pfx), rp * cp));
        u16_s.push((format!("{}:s_neg_c", pfx), rp * cp));
        u16_s.push((format!("{}:qrem_p", pfx), rp * cp));
        u16_s.push((format!("{}:qrem_m", pfx), rp * cp));
        u16_s.push((format!("{}:ab_p_lo", pfx), rp * cp));
        u16_s.push((format!("{}:ab_p_hi", pfx), rp * cp));
        u16_s.push((format!("{}:ab_p_hi_c", pfx), rp * cp));
        u16_s.push((format!("{}:ab_m_lo", pfx), rp * cp));
        u16_s.push((format!("{}:ab_m_hi", pfx), rp * cp));
    };

    let add_lin = |u16_s: &mut Vec<(String, usize)>, oth: &mut Vec<(String, usize)>, pfx: &str, np: usize, kp: usize, own_in: bool| {
        if own_in {
            add_aq(u16_s, oth, pfx, s_p, kp);
        }
        oth.push((format!("{}:y_i32", pfx), s_p * np));
        oth.push((format!("{}:y_q14", pfx), s_p * np));
        u16_s.push((format!("{}:r_hi", pfx), s_p * np));
        u16_s.push((format!("{}:r_hi_c", pfx), s_p * np));
        u16_s.push((format!("{}:r_lo", pfx), s_p * np));
        u16_s.push((format!("{}:y_hi", pfx), s_p * np));
        u16_s.push((format!("{}:y_hi_c", pfx), s_p * np));
        u16_s.push((format!("{}:y_lo", pfx), s_p * np));
    };

    let add_rms = |u16_s: &mut Vec<(String, usize)>, oth: &mut Vec<(String, usize)>, pfx: &str| {
        oth.push((format!("{}:h_q12", pfx), s_p * d_p));
        u16_s.push((format!("{}:r_q12", pfx), s_p * d_p));
        u16_s.push((format!("{}:r_q12_c", pfx), s_p * d_p));
        u16_s.push((format!("{}:h_q12_lo", pfx), s_p * d_p));
        u16_s.push((format!("{}:h_q12_hi", pfx), s_p * d_p));
        u16_s.push((format!("{}:h_q12_hi_c", pfx), s_p * d_p));
        oth.push((format!("{}:sum_sq", pfx), s_p));
        oth.push((format!("{}:inv_rms", pfx), s_p));
        oth.push((format!("{}:normed", pfx), s_p * d_p));
        oth.push((format!("{}:out_q14", pfx), s_p * d_p));
        u16_s.push((format!("{}:rem_n", pfx), s_p * d_p));
        u16_s.push((format!("{}:rem_n_c", pfx), s_p * d_p));
        u16_s.push((format!("{}:rem_g", pfx), s_p * d_p));
        u16_s.push((format!("{}:rem_g_c", pfx), s_p * d_p));
        u16_s.push((format!("{}:n_lo", pfx), s_p * d_p));
        u16_s.push((format!("{}:n_hi", pfx), s_p * d_p));
        u16_s.push((format!("{}:n_hi_c", pfx), s_p * d_p));
    };

    let add_rope = |u16_s: &mut Vec<(String, usize)>, oth: &mut Vec<(String, usize)>, pfx: &str, tdp: usize| {
        oth.push((format!("{}:rot", pfx), s_p * tdp));
        oth.push((format!("{}:swap", pfx), s_p * tdp));
        u16_s.push((format!("{}:rem", pfx), s_p * tdp));
        u16_s.push((format!("{}:rem_c", pfx), s_p * tdp));
    };

    for l in 0..n_layers {
        add_rms(&mut u16_s, &mut oth, &format!("L{}:in_norm", l));
        add_lin(&mut u16_s, &mut oth, &format!("L{}:q_proj", l), d_p, d_p, true);
        add_lin(&mut u16_s, &mut oth, &format!("L{}:k_proj", l), dkv_p, d_p, false);
        add_lin(&mut u16_s, &mut oth, &format!("L{}:v_proj", l), dkv_p, d_p, false);
        add_rope(&mut u16_s, &mut oth, &format!("L{}:q_rope", l), d_p);
        add_rope(&mut u16_s, &mut oth, &format!("L{}:k_rope", l), dkv_p);
        add_aq(&mut u16_s, &mut oth, &format!("L{}:qaq", l), s_p * h_p, hd_p);
        add_aq(&mut u16_s, &mut oth, &format!("L{}:kaq", l), s_p * hkv_p, hd_p);
        oth.push((format!("L{}:qk_i32", l), h_p * s_p * s_p));
        oth.push((format!("L{}:t1", l), h_p * s_p * s_p));
        u16_s.push((format!("L{}:rem_t1", l), h_p * s_p * s_p));
        u16_s.push((format!("L{}:t1_lo", l), h_p * s_p * s_p));
        u16_s.push((format!("L{}:t1_hi", l), h_p * s_p * s_p));
        u16_s.push((format!("L{}:t1_hi_c", l), h_p * s_p * s_p));
        oth.push((format!("L{}:score", l), h_p * s_p * s_p));
        u16_s.push((format!("L{}:rem_sc", l), h_p * s_p * s_p));
        u16_s.push((format!("L{}:rem_sc_c", l), h_p * s_p * s_p));
        u16_s.push((format!("L{}:sc_lo", l), h_p * s_p * s_p));
        u16_s.push((format!("L{}:sc_hi", l), h_p * s_p * s_p));
        u16_s.push((format!("L{}:sc_hi_c", l), h_p * s_p * s_p));
        oth.push((format!("L{}:max_s", l), h_p * s_p));
        u16_s.push((format!("L{}:exp_diff", l), h_p * s_p * s_p));
        oth.push((format!("L{}:exp_w_raw", l), h_p * s_p * s_p));
        oth.push((format!("L{}:exp_w", l), h_p * s_p * s_p));
        oth.push((format!("L{}:denom", l), h_p * s_p));
        oth.push((format!("L{}:acc_v", l), h_p * s_p * hd_p));
        oth.push((format!("L{}:r_attn", l), h_p * s_p * hd_p));
        oth.push((format!("L{}:sgn_a", l), h_p * s_p * hd_p));
        oth.push((format!("L{}:abs_acc", l), h_p * s_p * hd_p));
        u16_s.push((format!("L{}:s_neg_a", l), h_p * s_p * hd_p));
        u16_s.push((format!("L{}:s_neg_a_c", l), h_p * s_p * hd_p));
        u16_s.push((format!("L{}:aa_lo", l), h_p * s_p * hd_p));
        u16_s.push((format!("L{}:aa_mid", l), h_p * s_p * hd_p));
        u16_s.push((format!("L{}:aa_hi", l), h_p * s_p * hd_p));
        u16_s.push((format!("L{}:ra_p_hi", l), h_p * s_p * hd_p));
        u16_s.push((format!("L{}:ra_p_lo", l), h_p * s_p * hd_p));
        u16_s.push((format!("L{}:ra_m_hi", l), h_p * s_p * hd_p));
        u16_s.push((format!("L{}:ra_m_lo", l), h_p * s_p * hd_p));
        oth.push((format!("L{}:attn_out", l), s_p * d_p));
        add_lin(&mut u16_s, &mut oth, &format!("L{}:o_proj", l), d_p, d_p, true);
        oth.push((format!("L{}:res_mid", l), s_p * d_p));
        add_rms(&mut u16_s, &mut oth, &format!("L{}:post_norm", l));
        add_lin(&mut u16_s, &mut oth, &format!("L{}:gate_proj", l), dffn_p, d_p, true);
        add_lin(&mut u16_s, &mut oth, &format!("L{}:up_proj", l), dffn_p, d_p, false);
        u16_s.push((format!("L{}:silu_idx", l), s_p * dffn_p));
        u16_s.push((format!("L{}:r_g", l), s_p * dffn_p));
        u16_s.push((format!("L{}:r_g_c", l), s_p * dffn_p));
        oth.push((format!("L{}:silu_val", l), s_p * dffn_p));
        oth.push((format!("L{}:swiglu_q14", l), s_p * dffn_p));
        u16_s.push((format!("L{}:rem_sw", l), s_p * dffn_p));
        u16_s.push((format!("L{}:rem_sw_c", l), s_p * dffn_p));
        add_lin(&mut u16_s, &mut oth, &format!("L{}:down_proj", l), d_p, dffn_p, true);
        oth.push((format!("res_{}", l + 1), s_p * d_p));
    }
    add_rms(&mut u16_s, &mut oth, "final_norm");
    add_lin(&mut u16_s, &mut oth, "lm_head", v_p, d_p, true);
    u16_s.push(("am_hi".into(), sg_p * v_p));
    u16_s.push(("am_hi_c".into(), sg_p * v_p));
    u16_s.push(("am_lo".into(), sg_p * v_p));

    let u16_inner = ArenaLayout::new(u16_s);
    let mut top: Vec<(String, usize)> = Vec::with_capacity(oth.len() + 8);
    top.push(("U16_POOL".into(), u16_inner.total_pow2));
    top.extend(oth);
    top.push(("m_u16".into(), LUT_SIZE));
    top.push(("silu_q_idx".into(), n_layers * s_p * dffn_p));
    top.push(("silu_q_val".into(), n_layers * s_p * dffn_p));
    top.push(("m_silu".into(), LUT_SIZE));
    top.push(("exp_q_idx".into(), n_layers * h_p * s_p * s_p));
    top.push(("exp_q_val".into(), n_layers * h_p * s_p * s_p));
    top.push(("m_exp".into(), LUT_SIZE));
    (ArenaLayout::new(top), u16_inner)
}

// ---------- Binary Cursor ----------

struct Rdr<'a> {
    b: &'a [u8],
    off: usize,
}

impl<'a> Rdr<'a> {
    fn new(b: &'a [u8]) -> Self { Self { b, off: 0 } }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.b.len().saturating_sub(self.off) {
            return Err("unexpected EOF in TS02B bundle".into());
        }
        let s = &self.b[self.off..self.off + n];
        self.off += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> { Ok(self.take(1)?[0]) }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn bytes32(&mut self) -> Result<[u8; 32], String> { Ok(self.take(32)?.try_into().unwrap()) }
    fn fp2(&mut self) -> Result<Fp2, String> {
        let a = self.u64()?;
        let b = self.u64()?;
        if a >= P || b >= P { return Err("non-canonical Fp2 element".into()); }
        Ok(Fp2(a, b))
    }
    fn fp2_vec(&mut self) -> Result<Vec<Fp2>, String> {
        let n = self.u32()? as usize;
        let mut out = Vec::with_capacity(n.min(65536));
        for _ in 0..n { out.push(self.fp2()?); }
        Ok(out)
    }
    fn i8_vec(&mut self, expected: usize) -> Result<Vec<i8>, String> {
        let n = self.u32()? as usize;
        if n != expected { return Err(format!("i8 array len {} != {}", n, expected)); }
        let raw = self.take(n)?;
        Ok(raw.iter().map(|&x| x as i8).collect())
    }
    fn i32_vec_exact(&mut self, expected: usize) -> Result<Vec<i32>, String> {
        let n = self.u32()? as usize;
        if n != expected { return Err(format!("i32 array len {} != {}", n, expected)); }
        let bytes = n.checked_mul(4).ok_or_else(|| "i32 len overflow".to_string())?;
        let raw = self.take(bytes)?;
        Ok(raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn i32_vec(&mut self) -> Result<Vec<i32>, String> {
        let n = self.u32()? as usize;
        let bytes = n.checked_mul(4).ok_or_else(|| "i32 len overflow".to_string())?;
        let raw = self.take(bytes)?;
        Ok(raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn i64_vec(&mut self) -> Result<Vec<i64>, String> {
        let n = self.u32()? as usize;
        let bytes = n.checked_mul(8).ok_or_else(|| "i64 len overflow".to_string())?;
        let raw = self.take(bytes)?;
        Ok(raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn polys(&mut self) -> Result<Vec<Vec<Fp2>>, String> {
        let n = self.u32()? as usize;
        let mut out = Vec::with_capacity(n.min(64));
        for _ in 0..n { out.push(self.fp2_vec()?); }
        Ok(out)
    }
    fn pcs_opening(&mut self) -> Result<PcsOpening, String> {
        let m = self.u32()? as usize;
        let n = self.u32()? as usize;
        let blowup = self.u32()? as usize;
        let bp_n = self.u32()? as usize;
        let mut batch_polys = Vec::with_capacity(bp_n.min(64));
        for _ in 0..bp_n {
            batch_polys.push([self.fp2()?, self.fp2()?, self.fp2()?]);
        }
        let w_star = self.fp2()?;
        let g_star = self.fp2()?;
        let w_prox = self.fp2_vec()?;
        let w_eval = self.fp2_vec()?;
        let oc_n = self.u32()? as usize;
        let mut opened_cols = Vec::with_capacity(oc_n.min(256));
        for _ in 0..oc_n {
            let idx = self.u32()?;
            let col = self.fp2_vec()?;
            let pn = self.u32()? as usize;
            let mut path = Vec::with_capacity(pn.min(32));
            for _ in 0..pn { path.push(self.bytes32()?); }
            opened_cols.push(OpenedCol { idx, col, path });
        }
        Ok(PcsOpening { m, n, blowup, batch_polys, w_star, g_star, w_prox, w_eval, opened_cols })
    }
}

struct ProjWeights {
    w: Vec<i8>,
    mw: Vec<i32>,
    b: Option<Vec<i32>>,
}

struct LayerWeights {
    in_ln_gamma: Vec<i32>,
    post_ln_gamma: Vec<i32>,
    projs: [ProjWeights; 7],
}

pub struct Ts02VerifyResult {
    pub accepted: bool,
    pub failed_check: Option<String>,
    pub model_digest: String,
    pub main_claims_verified: usize,
    pub inv_claims_verified: usize,
    pub prompt_len: usize,
    pub seq_tokens: Vec<i32>,
    pub gen_tokens: Vec<i32>,
}

fn hash_i32_le(h: &mut Sha256, arr: &[i32]) {
    for &v in arr {
        h.update(&v.to_le_bytes());
    }
}

fn hash_i8_slice(h: &mut Sha256, arr: &[i8]) {
    let bytes: Vec<u8> = arr.iter().map(|&x| x as u8).collect();
    h.update(&bytes);
}

fn to_hex(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{:02x}", b);
    }
    s
}

pub fn verify_ts02_bundle(data: &[u8]) -> Ts02VerifyResult {
    verify_ts02_bundle_with_digest(data, None)
}

pub fn verify_ts02_bundle_with_digest(data: &[u8], expected_digest: Option<&str>) -> Ts02VerifyResult {
    match verify_ts02_bundle_inner(data) {
        Ok(mut res) => {
            if let Some(exp) = expected_digest {
                if !exp.is_empty() && res.model_digest != exp {
                    res.accepted = false;
                    res.failed_check = Some(format!(
                        "expected_model_digest_mismatch (got {}, expected {})",
                        res.model_digest, exp
                    ));
                }
            }
            res
        }
        Err(e) => Ts02VerifyResult {
            accepted: false,
            failed_check: Some(e),
            model_digest: String::new(),
            main_claims_verified: 0,
            inv_claims_verified: 0,
            prompt_len: 0,
            seq_tokens: Vec::new(),
            gen_tokens: Vec::new(),
        },
    }
}

fn verify_ts02_bundle_inner(data: &[u8]) -> Result<Ts02VerifyResult, String> {
    let mut r = Rdr::new(data);
    if r.take(8)? != MAGIC_TS02B {
        return Err("invalid TS02B magic header".into());
    }

    // 1. Parse public model parameters and recompute model_digest from scratch!
    let n_layers = r.u32()? as usize;
    let d = r.u32()? as usize;
    let d_ffn = r.u32()? as usize;
    let h = r.u32()? as usize;
    let h_kv = r.u32()? as usize;
    let vocab = r.u32()? as usize;
    let rp = r.u32()? as usize;
    if n_layers == 0 || n_layers > 256 || h == 0 || h > 128 || h_kv == 0 || d == 0 || d % h != 0 || h % h_kv != 0 || vocab == 0 || d_ffn == 0 {
        return Err("invalid architecture dimensions".into());
    }
    let hd = d / h;
    let d_kv = h_kv * hd;
    let gqa = h / h_kv;
    if hd < 2 || !hd.is_power_of_two() || !gqa.is_power_of_two() {
        return Err("invalid head_dim or gqa (must be power of two, hd >= 2)".into());
    }
    let inv_sqrt_hd_q14 = ((1.0 / (hd as f64).sqrt()) * 16384.0).round() as u64;

    let rp_hd = rp.checked_mul(hd).ok_or_else(|| "rp*hd overflow".to_string())?;
    let voc_d = vocab.checked_mul(d).ok_or_else(|| "vocab*d overflow".to_string())?;
    let cos_q14 = r.i32_vec_exact(rp_hd)?;
    let sin_q14 = r.i32_vec_exact(rp_hd)?;
    let embed_q14 = r.i32_vec_exact(voc_d)?;

    let proj_dims = [
        (d, d), (d_kv, d), (d_kv, d), (d, d), (d_ffn, d), (d_ffn, d), (d, d_ffn),
    ];
    let mut layers_w = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let in_g = r.i32_vec_exact(d)?;
        let post_g = r.i32_vec_exact(d)?;
        let mut projs_v = Vec::with_capacity(7);
        for &(nout, kin) in &proj_dims {
            let nk = nout.checked_mul(kin).ok_or_else(|| "proj dims overflow".to_string())?;
            let w = r.i8_vec(nk)?;
            let mw = r.i32_vec_exact(nout)?;
            let hb = r.u8()?;
            let b = if hb == 1 { Some(r.i32_vec_exact(nout)?) } else if hb == 0 { None } else { return Err("invalid bias flag".into()); };
            projs_v.push(ProjWeights { w, mw, b });
        }
        let projs: [ProjWeights; 7] = projs_v.try_into().ok().unwrap();
        layers_w.push(LayerWeights { in_ln_gamma: in_g, post_ln_gamma: post_g, projs });
    }
    let final_ln_gamma = r.i32_vec_exact(d)?;
    let lm_head_w = r.i8_vec(voc_d)?;
    let lm_head_mw = r.i32_vec_exact(vocab)?;

    // Build canonical public LUTs and verify pinned SHA-256 digests (blocks libm divergence)
    let luts = build_public_luts();
    let check_lut = |arr: &[i32], expected: &str| -> Result<(), String> {
        let mut lh = Sha256::new();
        hash_i32_le(&mut lh, arr);
        if to_hex(&lh.finalize()) != expected {
            return Err("canonical LUT SHA-256 mismatch".into());
        }
        Ok(())
    };
    check_lut(&luts.inv_rms_q14, "7e0edc9b787f5c9563d31900c3f17698d775157333646329bbbd7ced785f1c44")?;
    check_lut(&luts.silu_q9, "a348deee58c8e70f605a1d1e0593bf2ee3e40157bf01ced0fd3c75ef88463460")?;
    check_lut(&luts.exp_q14, "9fbfa4dd3f99381e306e9a9c070a8133a581112fd745c1aa9fd1b9f4f7f89475")?;
    check_lut(&luts.id_u16, "4a35a59aabf394adb1d83cda6d3c2e799553e35ba7e4ee55537c8add209532a7")?;
    let mut dh = Sha256::new();
    let hdr = format!("TS02:{}:{}:{}:{}:{}:{}:{}:1000000.0", n_layers, d, d_ffn, h, h_kv, vocab, SHIFT_W);
    dh.update(hdr.as_bytes());
    hash_i32_le(&mut dh, &luts.inv_rms_q14);
    hash_i32_le(&mut dh, &luts.silu_q9);
    hash_i32_le(&mut dh, &luts.exp_q14);
    hash_i32_le(&mut dh, &luts.id_u16);
    hash_i32_le(&mut dh, &cos_q14);
    hash_i32_le(&mut dh, &sin_q14);
    hash_i32_le(&mut dh, &embed_q14);
    for lw in &layers_w {
        hash_i32_le(&mut dh, &lw.in_ln_gamma);
        hash_i32_le(&mut dh, &lw.post_ln_gamma);
        for p in &lw.projs {
            hash_i8_slice(&mut dh, &p.w);
            hash_i32_le(&mut dh, &p.mw);
            if let Some(ref b) = p.b {
                dh.update(&[1u8]);
                hash_i32_le(&mut dh, b);
            } else {
                dh.update(&[0u8]);
            }
        }
    }
    hash_i32_le(&mut dh, &final_ln_gamma);
    hash_i8_slice(&mut dh, &lm_head_w);
    hash_i32_le(&mut dh, &lm_head_mw);
    let computed_digest = dh.finalize();
    let digest_hex = to_hex(&computed_digest);

    // 2. Parse Proof Header & Init Transcript
    let proof_digest = r.bytes32()?;
    if proof_digest != computed_digest {
        return Err("model_digest_mismatch".into());
    }
    let prompt_len = r.u32()? as usize;
    let seq_tokens = r.i32_vec()?;
    let gen_tokens = r.i32_vec()?;
    let claimed_max = r.i32_vec()?;
    let s = seq_tokens.len();
    let sg = gen_tokens.len();
    let end_pos = prompt_len.checked_sub(1).and_then(|g| g.checked_add(sg));
    if s < 2 || s > 1024 || !s.is_power_of_two() || sg == 0 || prompt_len == 0 || claimed_max.len() != sg || end_pos.map_or(true, |ep| ep > s) || s > rp {
        return Err("invalid_token_lengths".into());
    }
    let g0 = prompt_len - 1;
    for i in 0..sg.saturating_sub(1) {
        if seq_tokens[prompt_len + i] != gen_tokens[i] {
            return Err(format!("autoregressive_seq_mismatch_at_{}", i));
        }
    }
    for &t in seq_tokens.iter().chain(gen_tokens.iter()) {
        if t < 0 || (t as usize) >= vocab { return Err("token_out_of_vocab".into()); }
    }

    let root_main = r.bytes32()?;
    let root_inv = r.bytes32()?;
    let emb_eval = r.fp2()?;

    let s_p = next_pow2(s);
    let sg_p = next_pow2(sg);
    let d_p = next_pow2(d);
    let _dkv_p = next_pow2(d_kv);
    let dffn_p = next_pow2(d_ffn);
    let v_p = next_pow2(vocab);
    let h_p = next_pow2(h);
    let _hkv_p = next_pow2(h_kv);
    let hd_p = next_pow2(hd);

    let s_bits = s_p.trailing_zeros() as usize;
    let sg_bits = sg_p.trailing_zeros() as usize;
    let d_bits = d_p.trailing_zeros() as usize;
    let dffn_bits = dffn_p.trailing_zeros() as usize;
    let v_bits = v_p.trailing_zeros() as usize;
    let h_bits = h_p.trailing_zeros() as usize;
    let hd_bits = hd_p.trailing_zeros() as usize;
    let gqa_bits = gqa.trailing_zeros() as usize;

    let (main_layout, u16_inner) = build_main_layout(n_layers, d, d_ffn, h, h_kv, vocab, s, sg);
    let silu_raw = n_layers.checked_mul(s_p).and_then(|v| v.checked_mul(dffn_p)).ok_or_else(|| "silu_q_len overflow".to_string())?;
    let exp_raw = n_layers.checked_mul(h_p).and_then(|v| v.checked_mul(s_p)).and_then(|v| v.checked_mul(s_p)).ok_or_else(|| "exp_q_len overflow".to_string())?;
    let silu_q_len = next_pow2(silu_raw);
    let exp_q_len = next_pow2(exp_raw);
    let inv_layout = ArenaLayout::new(vec![
        ("hw_u16".into(), u16_inner.total_pow2), ("ht_u16".into(), LUT_SIZE),
        ("hw_silu".into(), silu_q_len), ("ht_silu".into(), LUT_SIZE),
        ("hw_exp".into(), exp_q_len), ("ht_exp".into(), LUT_SIZE),
    ]);

    let mut tr = Ts02Transcript::new(b"TOKENSCOPE-TS02-FP2");
    tr.absorb_bytes(b"model_digest", digest_hex.as_bytes());
    tr.absorb_i32s(b"arch", &[n_layers as i32, d as i32, d_ffn as i32, h as i32, h_kv as i32, vocab as i32, s as i32, sg as i32, prompt_len as i32]);
    tr.absorb_i32s(b"seq_tokens", &seq_tokens);
    tr.absorb_i32s(b"gen_tokens", &gen_tokens);
    tr.absorb_i32s(b"claimed_max", &claimed_max);
    tr.absorb_bytes(b"root_main", &root_main);

    let alpha_u16 = tr.squeeze_fp2(b"lu:u16:a");
    let beta_u16 = tr.squeeze_fp2(b"lu:u16:b");
    let alpha_silu = tr.squeeze_fp2(b"lu:silu:a");
    let beta_silu = tr.squeeze_fp2(b"lu:silu:b");
    let alpha_exp = tr.squeeze_fp2(b"lu:exp:a");
    let beta_exp = tr.squeeze_fp2(b"lu:exp:b");
    tr.absorb_bytes(b"root_inv", &root_inv);

    let mut main_claims: Vec<(Vec<Fp2>, Fp2)> = Vec::new();
    let mut inv_claims: Vec<(Vec<Fp2>, Fp2)> = Vec::new();

    let add_main = |mc: &mut Vec<(Vec<Fp2>, Fp2)>, name: &str, pt: &[Fp2], v: Fp2| -> Result<(), String> {
        mc.push(main_layout.to_global(name, pt, v)?);
        Ok(())
    };
    let add_u16 = |mc: &mut Vec<(Vec<Fp2>, Fp2)>, name: &str, pt: &[Fp2], v: Fp2| -> Result<(), String> {
        let (in_pool, _) = u16_inner.to_global(name, pt, v)?;
        mc.push(main_layout.to_global("U16_POOL", &in_pool, v)?);
        Ok(())
    };

    // 3. Public Embedding Check
    let r_es = tr.squeeze_fp2_vec(b"emb:s", s_bits);
    let r_ed = tr.squeeze_fp2_vec(b"emb:d", d_bits);
    let mut emb_seq = Vec::with_capacity(s * d);
    for &tok in &seq_tokens {
        let row = (tok as usize) * d;
        emb_seq.extend_from_slice(&embed_q14[row..row + d]);
    }
    let ver_emb = eval_mat_mle_i32(&emb_seq, s, d, &r_es, &r_ed);
    if emb_eval != ver_emb {
        return Err("embed_lookup_mismatch".into());
    }
    let mut emb_pt = r_ed.clone();
    emb_pt.extend_from_slice(&r_es);
    add_main(&mut main_claims, "res_0", &emb_pt, emb_eval)?;
    tr.absorb_fp2s(b"emb:eval", &[emb_eval]);

    // Helper closures for verifying deg3 bilinear zerocheck, AQ, Linear, RMSNorm, RoPE, Attn
    let verify_deg3 = |r: &mut Rdr, tr: &mut Ts02Transcript, k: usize, scale_c: u64, const_b: u64, tag: &[u8]| -> Result<(Vec<Fp2>, Vec<Fp2>), String> {
        let mut lrz = tag.to_vec(); lrz.extend_from_slice(b":rz");
        let rz = tr.squeeze_fp2_vec(&lrz, k);
        let polys = r.polys()?;
        let fins = r.fp2_vec()?;
        if fins.len() != 5 { return Err("deg3 wrong fins len".into()); }
        let mut lzc = tag.to_vec(); lzc.extend_from_slice(b":zc");
        let (r_pt, exp_fin) = verify_general_sumcheck(Fp2::ZERO, &polys, &fins, 3, k, tr, &lzc)?;
        let ver_eq = eval_eq_point(&rz, &r_pt);
        if fins[0] != ver_eq { return Err("deg3 eq mismatch".into()); }
        let lhs = fins[3].mul(Fp2(scale_c % P, 0)).add(fins[4]);
        let rhs = fins[1].mul(fins[2]).add(Fp2(const_b % P, 0));
        if ver_eq.mul(lhs.sub(rhs)) != exp_fin { return Err("deg3 identity mismatch".into()); }
        Ok((r_pt, fins))
    };

    let verify_aq = |r: &mut Rdr, tr: &mut Ts02Transcript, mc: &mut Vec<(Vec<Fp2>, Fp2)>, pfx: &str, inp_name: &str, rows: usize, cols: usize| -> Result<(), String> {
        let rp = next_pow2(rows);
        let cp = next_pow2(cols);
        let r_b = rp.trailing_zeros() as usize;
        let c_b = cp.trailing_zeros() as usize;
        let tag = pfx.as_bytes();

        let mut laq = tag.to_vec(); laq.extend_from_slice(b":aq");
        let r_aq = tr.squeeze_fp2_vec(&laq, c_b + r_b);
        let r_row = &r_aq[c_b..];
        let aq_v = r.fp2_vec()?;
        if aq_v.len() != 18 { return Err(format!("{}: aq_vals len != 18", pfx)); }
        let (v_xi, v_qr, v_sgn, v_abh, v_xo, v_xoc, v_sn, v_snc, v_qp, v_qm,
             v_pl, v_ph, v_phc, v_ml, v_mh, v_st, v_stm1, v_stm1c) = (
            aq_v[0], aq_v[1], aq_v[2], aq_v[3], aq_v[4], aq_v[5], aq_v[6], aq_v[7], aq_v[8],
            aq_v[9], aq_v[10], aq_v[11], aq_v[12], aq_v[13], aq_v[14], aq_v[15], aq_v[16], aq_v[17],
        );
        if v_xi.add(Fp2(127, 0)) != v_xo || v_xo.add(v_xoc) != Fp2(254, 0) { return Err(format!("{}: x_i8 range mismatch", pfx)); }
        if v_st.sub(Fp2::ONE) != v_stm1 || v_stm1.add(v_stm1c) != Fp2(32767, 0) { return Err(format!("{}: step range mismatch", pfx)); }
        if v_sn.add(v_snc) != Fp2::ONE { return Err(format!("{}: s_neg boolean bound mismatch", pfx)); }
        if v_sgn.add(v_sn.add(v_sn)) != Fp2::ONE { return Err(format!("{}: sgn link mismatch", pfx)); }
        if v_ph.add(v_phc) != Fp2(255, 0) || v_abh != v_pl.add(v_ph.mul(Fp2(65536, 0))) {
            return Err(format!("{}: abs_h non-negativity bound mismatch", pfx));
        }
        let s127 = v_st.mul(Fp2(127, 0));
        if s127.sub(v_abh) != v_ml.add(v_mh.mul(Fp2(65536, 0))) { return Err(format!("{}: |H| <= 127*step bound mismatch", pfx)); }
        let two_qr = v_qr.add(v_qr);
        if v_st.sub(v_sn).add(two_qr) != v_qp { return Err(format!("{}: unique tie-break qrem_p mismatch", pfx)); }
        if v_st.sub(Fp2::ONE).add(v_sn).sub(two_qr) != v_qm { return Err(format!("{}: unique tie-break qrem_m mismatch", pfx)); }
        add_main(mc, &format!("{}:x_i8", pfx), &r_aq, v_xi)?;
        add_main(mc, &format!("{}:qrem", pfx), &r_aq, v_qr)?;
        add_main(mc, &format!("{}:sgn", pfx), &r_aq, v_sgn)?;
        add_main(mc, &format!("{}:abs_h", pfx), &r_aq, v_abh)?;
        add_u16(mc, &format!("{}:x_off", pfx), &r_aq, v_xo)?;
        add_u16(mc, &format!("{}:x_off_c", pfx), &r_aq, v_xoc)?;
        add_u16(mc, &format!("{}:s_neg", pfx), &r_aq, v_sn)?;
        add_u16(mc, &format!("{}:s_neg_c", pfx), &r_aq, v_snc)?;
        add_u16(mc, &format!("{}:qrem_p", pfx), &r_aq, v_qp)?;
        add_u16(mc, &format!("{}:qrem_m", pfx), &r_aq, v_qm)?;
        add_u16(mc, &format!("{}:ab_p_lo", pfx), &r_aq, v_pl)?;
        add_u16(mc, &format!("{}:ab_p_hi", pfx), &r_aq, v_ph)?;
        add_u16(mc, &format!("{}:ab_p_hi_c", pfx), &r_aq, v_phc)?;
        add_u16(mc, &format!("{}:ab_m_lo", pfx), &r_aq, v_ml)?;
        add_u16(mc, &format!("{}:ab_m_hi", pfx), &r_aq, v_mh)?;
        add_main(mc, &format!("{}:step", pfx), r_row, v_st)?;
        add_u16(mc, &format!("{}:step_m1", pfx), r_row, v_stm1)?;
        add_u16(mc, &format!("{}:step_m1_c", pfx), r_row, v_stm1c)?;
        let mut laqv = tag.to_vec(); laqv.extend_from_slice(b":aq_v");
        tr.absorb_fp2s(&laqv, &aq_v);

        let mut laqz = tag.to_vec(); laqz.extend_from_slice(b":aqzc");
        let (r_aqz, fins_aq) = verify_deg3(r, tr, c_b + r_b, P - 1, 0, &laqz)?;
        add_main(mc, &format!("{}:x_i8", pfx), &r_aqz, fins_aq[1])?;
        add_main(mc, &format!("{}:step", pfx), &r_aqz[c_b..], fins_aq[2])?;
        add_main(mc, &format!("{}:qrem", pfx), &r_aqz, fins_aq[3])?;
        add_main(mc, inp_name, &r_aqz, fins_aq[4])?;

        let mut lsgz = tag.to_vec(); lsgz.extend_from_slice(b":sgnzc");
        let (r_sgz, fins_sg) = verify_deg3(r, tr, c_b + r_b, 0, 0, &lsgz)?;
        add_main(mc, &format!("{}:sgn", pfx), &r_sgz, fins_sg[1])?;
        add_main(mc, inp_name, &r_sgz, fins_sg[2])?;
        add_main(mc, &format!("{}:abs_h", pfx), &r_sgz, fins_sg[3])?;
        add_main(mc, &format!("{}:abs_h", pfx), &r_sgz, fins_sg[4])?;

        let imax = r.i32_vec()?;
        let hmax = r.i32_vec()?;
        let step_l = r.i32_vec()?;
        if imax.len() != rows || hmax.len() != rows || step_l.len() != rows {
            return Err(format!("{}: invalid minimal-step lengths", pfx));
        }
        for ri in 0..rows {
            let im = imax[ri];
            if im < 0 || (im as usize) >= cols { return Err(format!("{}: imax out of bounds", pfx)); }
            let exp_st = (((hmax[ri] as i64).abs() + 126) / 127).max(1) as i32;
            if step_l[ri] != exp_st { return Err(format!("{}: step minimality violated at row {}", pfx, ri)); }
            let mut pt_h = bool_pt(im as usize, c_b);
            pt_h.extend_from_slice(&bool_pt(ri, r_b));
            add_main(mc, inp_name, &pt_h, Fp2::from_i64(hmax[ri] as i64))?;
            add_main(mc, &format!("{}:step", pfx), &bool_pt(ri, r_b), Fp2::from_i64(step_l[ri] as i64))?;
        }
        let mut li = tag.to_vec(); li.extend_from_slice(b":imax"); tr.absorb_i32s(&li, &imax);
        let mut lh = tag.to_vec(); lh.extend_from_slice(b":hmax"); tr.absorb_i32s(&lh, &hmax);
        let mut ls = tag.to_vec(); ls.extend_from_slice(b":step"); tr.absorb_i32s(&ls, &step_l);
        Ok(())
    };

    let verify_lin = |r: &mut Rdr, tr: &mut Ts02Transcript, mc: &mut Vec<(Vec<Fp2>, Fp2)>, pfx: &str, pw: &ProjWeights, nout: usize, kin: usize, inp_name: &str, share_from: Option<&str>| -> Result<(), String> {
        let np = next_pow2(nout);
        let kp = next_pow2(kin);
        let n_b = np.trailing_zeros() as usize;
        let k_b = kp.trailing_zeros() as usize;
        let in_pfx = share_from.unwrap_or(pfx);
        let tag = pfx.as_bytes();

        // (a) Matmul Sumcheck + Public Weight Opening!
        let m_bits = if s <= 1 { 1 } else { (s - 1).ilog2() as usize + 1 };
        let n_bits_mm = if nout <= 1 { 1 } else { (nout - 1).ilog2() as usize + 1 };
        let k_bits_mm = if kin <= 1 { 1 } else { (kin - 1).ilog2() as usize + 1 };
        let mut lrr = tag.to_vec(); lrr.extend_from_slice(b":mm:r_row");
        let mut lrc = tag.to_vec(); lrc.extend_from_slice(b":mm:r_col");
        let r_row = tr.squeeze_fp2_vec(&lrr, m_bits);
        let r_col = tr.squeeze_fp2_vec(&lrc, n_bits_mm);

        let claimed_y = r.fp2()?;
        let mm_polys = r.polys()?;
        let v_x = r.fp2()?;
        let v_w = r.fp2()?;
        let mut lsc = tag.to_vec(); lsc.extend_from_slice(b":mm:sc");
        let (r_k, exp_mm) = verify_general_sumcheck(claimed_y, &mm_polys, &[v_x, v_w], 2, k_bits_mm, tr, &lsc)?;
        if v_x.mul(v_w) != exp_mm { return Err(format!("{}:mm: final product mismatch", pfx)); }
        let ver_w = eval_mat_mle_i8(&pw.w, nout, kin, &r_col, &r_k);
        if ver_w != v_w { return Err(format!("{}:mm: public weight opening mismatch", pfx)); }
        let mut y_pt = r_col.clone(); y_pt.extend_from_slice(&r_row);
        let mut x_pt = r_k.clone(); x_pt.extend_from_slice(&r_row);
        add_main(mc, &format!("{}:y_i32", pfx), &y_pt, claimed_y)?;
        add_main(mc, &format!("{}:x_i8", in_pfx), &x_pt, v_x)?;

        // (b) Scale-Bind + Bias Degree-4 Zerocheck opening public mult_w and bias!
        let mut lrzn = tag.to_vec(); lrzn.extend_from_slice(b":sb:rz_n");
        let mut lrzs = tag.to_vec(); lrzs.extend_from_slice(b":sb:rz_s");
        let rz_n = tr.squeeze_fp2_vec(&lrzn, n_b);
        let rz_s = tr.squeeze_fp2_vec(&lrzs, s_bits);
        let sb_polys = r.polys()?;
        let sb_fins = r.fp2_vec()?;
        if sb_fins.len() != 8 { return Err(format!("{}:sb: wrong fins len", pfx)); }
        let mut lsbz = tag.to_vec(); lsbz.extend_from_slice(b":sb:zc");
        let (r_pt, exp_sb) = verify_general_sumcheck(Fp2::ZERO, &sb_polys, &sb_fins, 4, s_bits + n_b, tr, &lsbz)?;
        let mut rz_all = rz_n.clone(); rz_all.extend_from_slice(&rz_s);
        let ver_eq = eval_eq_point(&rz_all, &r_pt);
        if sb_fins[0] != ver_eq { return Err(format!("{}:sb: eq mismatch", pfx)); }
        let r_n = &r_pt[..n_b];
        let r_s = &r_pt[n_b..];
        let ver_mw = eval_vec_mle_i32(&pw.mw, r_n);
        let ver_b = match &pw.b {
            Some(bv) => eval_vec_mle_i32(bv, r_n),
            None => Fp2::ZERO,
        };
        if sb_fins[6] != ver_mw { return Err(format!("{}:sb: public mult_w mismatch", pfx)); }
        if sb_fins[7] != ver_b { return Err(format!("{}:sb: public bias mismatch", pfx)); }
        let lhs = sb_fins[1].sub(ver_b).mul(Fp2(1u64 << SHIFT_W, 0)).add(sb_fins[3].mul(Fp2(65536, 0))).add(sb_fins[4]);
        let rhs = sb_fins[2].mul(sb_fins[5]).mul(ver_mw).add(Fp2(1u64 << (SHIFT_W - 1), 0));
        if ver_eq.mul(lhs.sub(rhs)) != exp_sb { return Err(format!("{}:sb: algebraic identity mismatch", pfx)); }
        add_main(mc, &format!("{}:y_q14", pfx), &r_pt, sb_fins[1])?;
        add_main(mc, &format!("{}:y_i32", pfx), &r_pt, sb_fins[2])?;
        add_u16(mc, &format!("{}:r_hi", pfx), &r_pt, sb_fins[3])?;
        add_u16(mc, &format!("{}:r_lo", pfx), &r_pt, sb_fins[4])?;
        add_main(mc, &format!("{}:step", in_pfx), r_s, sb_fins[5])?;

        // (c) Range & complement checks
        let mut lrc2 = tag.to_vec(); lrc2.extend_from_slice(b":rc");
        let r_rc = tr.squeeze_fp2_vec(&lrc2, n_b + s_bits);
        let rcv = r.fp2_vec()?;
        if rcv.len() != 6 { return Err(format!("{}: rc_vals len != 6", pfx)); }
        if rcv[1].add(rcv[2]) != Fp2(63, 0) || rcv[3].add(rcv[4]) != Fp2(32767, 0) {
            return Err(format!("{}: range complement mismatch", pfx));
        }
        if rcv[0].add(Fp2(Y_Q14_OFFSET, 0)) != rcv[3].mul(Fp2(65536, 0)).add(rcv[5]) {
            return Err(format!("{}: y_q14 limb mismatch", pfx));
        }
        add_main(mc, &format!("{}:y_q14", pfx), &r_rc, rcv[0])?;
        add_u16(mc, &format!("{}:r_hi", pfx), &r_rc, rcv[1])?;
        add_u16(mc, &format!("{}:r_hi_c", pfx), &r_rc, rcv[2])?;
        add_u16(mc, &format!("{}:y_hi", pfx), &r_rc, rcv[3])?;
        add_u16(mc, &format!("{}:y_hi_c", pfx), &r_rc, rcv[4])?;
        add_u16(mc, &format!("{}:y_lo", pfx), &r_rc, rcv[5])?;
        let mut lrcv = tag.to_vec(); lrcv.extend_from_slice(b":rc_v");
        tr.absorb_fp2s(&lrcv, &rcv);

        let has_aq = r.u8()?;
        if share_from.is_none() {
            if has_aq != 1 { return Err(format!("{}: missing aq block", pfx)); }
            verify_aq(r, tr, mc, pfx, inp_name, s, kin)?;
        } else if has_aq != 0 {
            return Err(format!("{}: unexpected aq block", pfx));
        }
        let _ = k_b;
        Ok(())
    };

    let verify_rmsnorm = |r: &mut Rdr, tr: &mut Ts02Transcript, mc: &mut Vec<(Vec<Fp2>, Fp2)>, pfx: &str, res_name: &str, gamma: &[i32]| -> Result<(), String> {
        let tag = pfx.as_bytes();
        let mut lsh = tag.to_vec(); lsh.extend_from_slice(b":sh");
        let r_sh = tr.squeeze_fp2_vec(&lsh, d_bits + s_bits);
        let shv = r.fp2_vec()?;
        if shv.len() != 7 { return Err(format!("{}: sh_vals len != 7", pfx)); }
        if shv[2].add(shv[3]) != Fp2(3, 0) || shv[1].mul(Fp2(4, 0)).add(shv[2]) != shv[0] {
            return Err(format!("{}: h_q12 shift mismatch", pfx));
        }
        if shv[5].add(shv[6]) != Fp2(255, 0) || shv[1].add(Fp2(1u64 << 23, 0)) != shv[4].add(shv[5].mul(Fp2(65536, 0))) {
            return Err(format!("{}: h_q12 range bound mismatch", pfx));
        }
        add_main(mc, res_name, &r_sh, shv[0])?;
        add_main(mc, &format!("{}:h_q12", pfx), &r_sh, shv[1])?;
        add_u16(mc, &format!("{}:r_q12", pfx), &r_sh, shv[2])?;
        add_u16(mc, &format!("{}:r_q12_c", pfx), &r_sh, shv[3])?;
        add_u16(mc, &format!("{}:h_q12_lo", pfx), &r_sh, shv[4])?;
        add_u16(mc, &format!("{}:h_q12_hi", pfx), &r_sh, shv[5])?;
        add_u16(mc, &format!("{}:h_q12_hi_c", pfx), &r_sh, shv[6])?;
        let mut lshv = tag.to_vec(); lshv.extend_from_slice(b":sh_v");
        tr.absorb_fp2s(&lshv, &shv);

        let mut lss = tag.to_vec(); lss.extend_from_slice(b":ss");
        let r_ss = tr.squeeze_fp2_vec(&lss, s_bits);
        let sq_sum = r.fp2()?;
        let sq_polys = r.polys()?;
        let sq_fins = r.fp2_vec()?;
        if sq_fins.len() != 2 { return Err(format!("{}: sq_fins len != 2", pfx)); }
        let mut lsq = tag.to_vec(); lsq.extend_from_slice(b":sq");
        let (r_sqpt, exp_sq) = verify_general_sumcheck(sq_sum, &sq_polys, &sq_fins, 3, d_bits + s_bits, tr, &lsq)?;
        let ver_eq_ss = eval_eq_point(&r_ss, &r_sqpt[d_bits..]);
        if sq_fins[0] != ver_eq_ss || ver_eq_ss.mul(sq_fins[1].sq()) != exp_sq {
            return Err(format!("{}: sum_sq identity mismatch", pfx));
        }
        add_main(mc, &format!("{}:sum_sq", pfx), &r_ss, sq_sum)?;
        add_main(mc, &format!("{}:h_q12", pfx), &r_sqpt, sq_fins[1])?;

        let sum_sq_l = r.i64_vec()?;
        let inv_rms_l = r.i64_vec()?;
        if sum_sq_l.len() != s || inv_rms_l.len() != s { return Err(format!("{}: invalid sum_sq/inv_rms len", pfx)); }
        let mut ssq_u64 = Vec::with_capacity(s);
        let mut inv_u64 = Vec::with_capacity(s);
        for si in 0..s {
            let ssq = sum_sq_l[si];
            if ssq < 0 || (ssq as u64) >= P { return Err(format!("{}: sum_sq out of range", pfx)); }
            let exp_inv = expected_inv_rms_from_sum_sq(ssq, d, &luts.inv_rms_q14);
            if inv_rms_l[si] != exp_inv { return Err(format!("{}: inv_rms LUT/shift mismatch", pfx)); }
            add_main(mc, &format!("{}:sum_sq", pfx), &bool_pt(si, s_bits), Fp2::from_i64(ssq))?;
            add_main(mc, &format!("{}:inv_rms", pfx), &bool_pt(si, s_bits), Fp2::from_i64(exp_inv))?;
            ssq_u64.push((ssq as u64) % P);
            inv_u64.push((exp_inv as u64) % P);
        }
        let mut l1 = tag.to_vec(); l1.extend_from_slice(b":ssq_i"); tr.absorb_u64s(&l1, &ssq_u64);
        let mut l2 = tag.to_vec(); l2.extend_from_slice(b":inv_i"); tr.absorb_u64s(&l2, &inv_u64);

        let mut lrn = tag.to_vec(); lrn.extend_from_slice(b":rn");
        let (r1, f1) = verify_deg3(r, tr, d_bits + s_bits, 16384, 8192, &lrn)?;
        add_main(mc, res_name, &r1, f1[1])?;
        add_main(mc, &format!("{}:inv_rms", pfx), &r1[d_bits..], f1[2])?;
        add_main(mc, &format!("{}:normed", pfx), &r1, f1[3])?;
        add_u16(mc, &format!("{}:rem_n", pfx), &r1, f1[4])?;

        let mut lrg = tag.to_vec(); lrg.extend_from_slice(b":rg");
        let (r2, f2) = verify_deg3(r, tr, d_bits + s_bits, 16384, 8192, &lrg)?;
        if f2[2] != eval_vec_mle_i32(gamma, &r2[..d_bits]) {
            return Err(format!("{}: public gamma_q14 mismatch", pfx));
        }
        add_main(mc, &format!("{}:normed", pfx), &r2, f2[1])?;
        add_main(mc, &format!("{}:out_q14", pfx), &r2, f2[3])?;
        add_u16(mc, &format!("{}:rem_g", pfx), &r2, f2[4])?;

        let mut lrc = tag.to_vec(); lrc.extend_from_slice(b":rc");
        let r_c = tr.squeeze_fp2_vec(&lrc, d_bits + s_bits);
        let rcv = r.fp2_vec()?;
        if rcv.len() != 8 || rcv[0].add(rcv[1]) != Fp2(16383, 0) || rcv[2].add(rcv[3]) != Fp2(16383, 0) {
            return Err(format!("{}: rmsnorm remainder complement mismatch", pfx));
        }
        if rcv[6].add(rcv[7]) != Fp2(32767, 0) || rcv[4].add(Fp2(1u64 << 30, 0)) != rcv[5].add(rcv[6].mul(Fp2(65536, 0))) {
            return Err(format!("{}: rmsnorm normed range bound mismatch", pfx));
        }
        add_u16(mc, &format!("{}:rem_n", pfx), &r_c, rcv[0])?;
        add_u16(mc, &format!("{}:rem_n_c", pfx), &r_c, rcv[1])?;
        add_u16(mc, &format!("{}:rem_g", pfx), &r_c, rcv[2])?;
        add_u16(mc, &format!("{}:rem_g_c", pfx), &r_c, rcv[3])?;
        add_main(mc, &format!("{}:normed", pfx), &r_c, rcv[4])?;
        add_u16(mc, &format!("{}:n_lo", pfx), &r_c, rcv[5])?;
        add_u16(mc, &format!("{}:n_hi", pfx), &r_c, rcv[6])?;
        add_u16(mc, &format!("{}:n_hi_c", pfx), &r_c, rcv[7])?;
        let mut lrcv = tag.to_vec(); lrcv.extend_from_slice(b":rc_v");
        tr.absorb_fp2s(&lrcv, &rcv);
        Ok(())
    };

    let verify_rope = |r: &mut Rdr, tr: &mut Ts02Transcript, mc: &mut Vec<(Vec<Fp2>, Fp2)>, pfx: &str, src_name: &str, n_heads: usize| -> Result<(), String> {
        let nh_p = next_pow2(n_heads);
        let nh_b = nh_p.trailing_zeros() as usize;
        let tot_b = hd_bits + nh_b + s_bits;
        let tag = pfx.as_bytes();

        let mut lsw = tag.to_vec(); lsw.extend_from_slice(b":swp");
        let r_swp = tr.squeeze_fp2_vec(&lsw, tot_b);
        let b_hi = hd_bits - 1;
        let r_bh = r_swp[b_hi];
        let mut pt0 = r_swp.clone(); pt0[b_hi] = Fp2::ZERO;
        let mut pt1 = r_swp.clone(); pt1[b_hi] = Fp2::ONE;
        let swpv = r.fp2_vec()?;
        if swpv.len() != 3 { return Err(format!("{}: swp_v len != 3", pfx)); }
        let exp_swp = Fp2::ONE.sub(r_bh).mul(swpv[2].neg()).add(r_bh.mul(swpv[1]));
        if swpv[0] != exp_swp { return Err(format!("{}: half-swap identity mismatch", pfx)); }
        add_main(mc, &format!("{}:swap", pfx), &r_swp, swpv[0])?;
        add_main(mc, src_name, &pt0, swpv[1])?;
        add_main(mc, src_name, &pt1, swpv[2])?;
        let mut lswv = tag.to_vec(); lswv.extend_from_slice(b":swp_v");
        tr.absorb_fp2s(&lswv, &swpv);

        let mut lrz = tag.to_vec(); lrz.extend_from_slice(b":rz");
        let rz = tr.squeeze_fp2_vec(&lrz, tot_b);
        let z_p = r.polys()?;
        let z_f = r.fp2_vec()?;
        if z_f.len() != 7 { return Err(format!("{}: rope zc fins len != 7", pfx)); }
        let mut lzc = tag.to_vec(); lzc.extend_from_slice(b":zc");
        let (r_pt, exp_z) = verify_general_sumcheck(Fp2::ZERO, &z_p, &z_f, 3, tot_b, tr, &lzc)?;
        let ver_eq = eval_eq_point(&rz, &r_pt);
        if z_f[0] != ver_eq { return Err(format!("{}: rope eq mismatch", pfx)); }
        let r_d = &r_pt[..hd_bits];
        let r_nh = &r_pt[hd_bits..hd_bits + nh_b];
        let r_s = &r_pt[hd_bits + nh_b..];
        let eq_nh = eq_table(r_nh, Some(n_heads));
        let sum_nh = eq_nh.iter().fold(Fp2::ZERO, |a, &b| a.add(b));
        let ver_cos = sum_nh.mul(eval_mat_mle_i32(&cos_q14[..s * hd], s, hd, r_s, r_d));
        let ver_sin = sum_nh.mul(eval_mat_mle_i32(&sin_q14[..s * hd], s, hd, r_s, r_d));
        if z_f[5] != ver_cos || z_f[6] != ver_sin { return Err(format!("{}: public RoPE cos/sin mismatch", pfx)); }
        let lhs = z_f[3].mul(Fp2(16384, 0)).add(z_f[4]);
        let rhs = z_f[1].mul(ver_cos).add(z_f[2].mul(ver_sin)).add(Fp2(8192, 0));
        if ver_eq.mul(lhs.sub(rhs)) != exp_z { return Err(format!("{}: rope identity mismatch", pfx)); }
        add_main(mc, src_name, &r_pt, z_f[1])?;
        add_main(mc, &format!("{}:swap", pfx), &r_pt, z_f[2])?;
        add_main(mc, &format!("{}:rot", pfx), &r_pt, z_f[3])?;
        add_u16(mc, &format!("{}:rem", pfx), &r_pt, z_f[4])?;

        let mut lrc = tag.to_vec(); lrc.extend_from_slice(b":rc");
        let r_rc = tr.squeeze_fp2_vec(&lrc, tot_b);
        let rcv = r.fp2_vec()?;
        if rcv.len() != 2 || rcv[0].add(rcv[1]) != Fp2(16383, 0) { return Err(format!("{}: rope rem complement mismatch", pfx)); }
        add_u16(mc, &format!("{}:rem", pfx), &r_rc, rcv[0])?;
        add_u16(mc, &format!("{}:rem_c", pfx), &r_rc, rcv[1])?;
        let mut lrcv = tag.to_vec(); lrcv.extend_from_slice(b":rc_v");
        tr.absorb_fp2s(&lrcv, &rcv);
        Ok(())
    };

    // 4. Verify all L layers (causal mask is evaluated in O(h_bits + s_bits) with zero allocation)
    for l in 0..n_layers {
        let lw = &layers_w[l];
        let ltag = format!("L{}", l);
        let lbytes = ltag.as_bytes();

        verify_rmsnorm(&mut r, &mut tr, &mut main_claims, &format!("L{}:in_norm", l), &format!("res_{}", l), &lw.in_ln_gamma)?;
        verify_lin(&mut r, &mut tr, &mut main_claims, &format!("L{}:q_proj", l), &lw.projs[0], d, d, &format!("L{}:in_norm:out_q14", l), None)?;
        verify_lin(&mut r, &mut tr, &mut main_claims, &format!("L{}:k_proj", l), &lw.projs[1], d_kv, d, &format!("L{}:in_norm:out_q14", l), Some(&format!("L{}:q_proj", l)))?;
        verify_lin(&mut r, &mut tr, &mut main_claims, &format!("L{}:v_proj", l), &lw.projs[2], d_kv, d, &format!("L{}:in_norm:out_q14", l), Some(&format!("L{}:q_proj", l)))?;
        verify_rope(&mut r, &mut tr, &mut main_claims, &format!("L{}:q_rope", l), &format!("L{}:q_proj:y_q14", l), h)?;
        verify_rope(&mut r, &mut tr, &mut main_claims, &format!("L{}:k_rope", l), &format!("L{}:k_proj:y_q14", l), h_kv)?;

        // Attention block
        {
            let at_tag = format!("L{}:attn", l);
            let atb = at_tag.as_bytes();
            verify_aq(&mut r, &mut tr, &mut main_claims, &format!("L{}:qaq", l), &format!("L{}:q_rope:rot", l), s * h, hd)?;
            verify_aq(&mut r, &mut tr, &mut main_claims, &format!("L{}:kaq", l), &format!("L{}:k_rope:rot", l), s * h_kv, hd)?;

            let r_sk = tr.squeeze_fp2_vec(&[atb, b":qk:sk"].concat(), s_bits);
            let r_sq = tr.squeeze_fp2_vec(&[atb, b":qk:sq"].concat(), s_bits);
            let r_h = tr.squeeze_fp2_vec(&[atb, b":qk:h"].concat(), h_bits);
            let qk_sum = r.fp2()?;
            let qk_polys = r.polys()?;
            let qk_fins = r.fp2_vec()?;
            if qk_fins.len() != 3 { return Err(format!("L{}: qk_fins len != 3", l)); }
            let (r_qkd, exp_qk) = verify_general_sumcheck(qk_sum, &qk_polys, &qk_fins, 3, hd_bits + h_bits, &mut tr, &[atb, b":qk"].concat())?;
            let r_d_qk = &r_qkd[..hd_bits];
            let r_h_qk = &r_qkd[hd_bits..];
            let ver_eq_h = eval_eq_point(&r_h, r_h_qk);
            if qk_fins[0] != ver_eq_h || ver_eq_h.mul(qk_fins[1].mul(qk_fins[2])) != exp_qk {
                return Err(format!("L{}: attn qk identity mismatch", l));
            }
            add_main(&mut main_claims, &format!("L{}:qk_i32", l), &[&r_sk[..], &r_sq[..], &r_h[..]].concat(), qk_sum)?;
            add_main(&mut main_claims, &format!("L{}:qaq:x_i8", l), &[r_d_qk, r_h_qk, &r_sq[..]].concat(), qk_fins[1])?;
            add_main(&mut main_claims, &format!("L{}:kaq:x_i8", l), &[r_d_qk, &r_h_qk[gqa_bits..], &r_sk[..]].concat(), qk_fins[2])?;

            let tot_hss = h_bits + 2 * s_bits;
            let rz_s1 = tr.squeeze_fp2_vec(&[atb, b":sc1:rz"].concat(), tot_hss);
            let sc1_p = r.polys()?;
            let sc1_f = r.fp2_vec()?;
            if sc1_f.len() != 6 { return Err(format!("L{}: sc1_f len != 6", l)); }
            let (r_s1, exp_s1) = verify_general_sumcheck(Fp2::ZERO, &sc1_p, &sc1_f, 4, tot_hss, &mut tr, &[atb, b":sc1"].concat())?;
            let veq_s1 = eval_eq_point(&rz_s1, &r_s1);
            if sc1_f[0] != veq_s1 || veq_s1.mul(sc1_f[1].mul(Fp2(65536, 0)).add(sc1_f[2]).sub(sc1_f[3].mul(sc1_f[4]).mul(sc1_f[5]))) != exp_s1 {
                return Err(format!("L{}: sc1 identity mismatch", l));
            }
            let r_s1_sk = &r_s1[..s_bits];
            let r_s1_sq = &r_s1[s_bits..2 * s_bits];
            let r_s1_h = &r_s1[2 * s_bits..];
            add_main(&mut main_claims, &format!("L{}:t1", l), &r_s1, sc1_f[1])?;
            add_u16(&mut main_claims, &format!("L{}:rem_t1", l), &r_s1, sc1_f[2])?;
            add_main(&mut main_claims, &format!("L{}:qk_i32", l), &r_s1, sc1_f[3])?;
            add_main(&mut main_claims, &format!("L{}:qaq:step", l), &[r_s1_h, r_s1_sq].concat(), sc1_f[4])?;
            add_main(&mut main_claims, &format!("L{}:kaq:step", l), &[&r_s1_h[gqa_bits..], r_s1_sk].concat(), sc1_f[5])?;

            let r_s2 = tr.squeeze_fp2_vec(&[atb, b":sc2"].concat(), tot_hss);
            let sc2_v = r.fp2_vec()?;
            if sc2_v.len() != 10 || sc2_v[2].add(sc2_v[3]) != Fp2(16383, 0) || sc2_v[0].mul(Fp2(16384, 0)).add(sc2_v[2]) != sc2_v[1].mul(Fp2(inv_sqrt_hd_q14, 0)) {
                return Err(format!("L{}: sc2 identity mismatch", l));
            }
            if sc2_v[5].add(sc2_v[6]) != Fp2(32767, 0) || sc2_v[1].add(Fp2(1u64 << 30, 0)) != sc2_v[4].add(sc2_v[5].mul(Fp2(65536, 0))) {
                return Err(format!("L{}: t1 range bound mismatch", l));
            }
            if sc2_v[8].add(sc2_v[9]) != Fp2(32767, 0) || sc2_v[0].add(Fp2(1u64 << 30, 0)) != sc2_v[7].add(sc2_v[8].mul(Fp2(65536, 0))) {
                return Err(format!("L{}: score range bound mismatch", l));
            }
            add_main(&mut main_claims, &format!("L{}:score", l), &r_s2, sc2_v[0])?;
            add_main(&mut main_claims, &format!("L{}:t1", l), &r_s2, sc2_v[1])?;
            add_u16(&mut main_claims, &format!("L{}:rem_sc", l), &r_s2, sc2_v[2])?;
            add_u16(&mut main_claims, &format!("L{}:rem_sc_c", l), &r_s2, sc2_v[3])?;
            add_u16(&mut main_claims, &format!("L{}:t1_lo", l), &r_s2, sc2_v[4])?;
            add_u16(&mut main_claims, &format!("L{}:t1_hi", l), &r_s2, sc2_v[5])?;
            add_u16(&mut main_claims, &format!("L{}:t1_hi_c", l), &r_s2, sc2_v[6])?;
            add_u16(&mut main_claims, &format!("L{}:sc_lo", l), &r_s2, sc2_v[7])?;
            add_u16(&mut main_claims, &format!("L{}:sc_hi", l), &r_s2, sc2_v[8])?;
            add_u16(&mut main_claims, &format!("L{}:sc_hi_c", l), &r_s2, sc2_v[9])?;
            tr.absorb_fp2s(&[atb, b":sc2_v"].concat(), &sc2_v);

            let rz_cm = tr.squeeze_fp2_vec(&[atb, b":cm:rz"].concat(), tot_hss);
            let rho_cm = tr.squeeze_fp2(&[atb, b":cm:rho"].concat());
            let cm_p = r.polys()?;
            let cm_f = r.fp2_vec()?;
            if cm_f.len() != 7 { return Err(format!("L{}: cm_f len != 7", l)); }
            let (r_cm, exp_cm) = verify_general_sumcheck(Fp2::ZERO, &cm_p, &cm_f, 3, tot_hss, &mut tr, &[atb, b":cm"].concat())?;
            let veq_cm = eval_eq_point(&rz_cm, &r_cm);
            let ver_m = eval_causal_mask_mle(&r_cm, s_bits, s, h);
            if cm_f[0] != veq_cm || cm_f[1] != ver_m { return Err(format!("L{}: causal mask eq/opening mismatch", l)); }
            let c1 = ver_m.mul(cm_f[2].sub(cm_f[3]).sub(cm_f[4]));
            let c2 = cm_f[6].sub(ver_m.mul(cm_f[5]));
            if veq_cm.mul(c1.add(c2.mul(rho_cm))) != exp_cm { return Err(format!("L{}: causal mask identity mismatch", l)); }
            add_main(&mut main_claims, &format!("L{}:max_s", l), &r_cm[s_bits..], cm_f[2])?;
            add_main(&mut main_claims, &format!("L{}:score", l), &r_cm, cm_f[3])?;
            add_u16(&mut main_claims, &format!("L{}:exp_diff", l), &r_cm, cm_f[4])?;
            add_main(&mut main_claims, &format!("L{}:exp_w_raw", l), &r_cm, cm_f[5])?;
            add_main(&mut main_claims, &format!("L{}:exp_w", l), &r_cm, cm_f[6])?;

            let kam = r.i32_vec()?;
            let msl = r.i32_vec()?;
            if kam.len() != h * s || msl.len() != h * s { return Err(format!("L{}: invalid kam len", l)); }
            let mut ik = 0usize;
            for hh in 0..h {
                for sq in 0..s {
                    let ka = kam[ik];
                    let mv = msl[ik];
                    ik += 1;
                    if ka < 0 || (ka as usize) > sq { return Err(format!("L{}: causal k_argmax violation", l)); }
                    if mv < -(1i32 << 30) || mv >= (1i32 << 30) { return Err(format!("L{}: max_s out of [-2^30, 2^30) range", l)); }
                    let mut p_ms = bool_pt(sq, s_bits); p_ms.extend_from_slice(&bool_pt(hh, h_bits));
                    let mut p_sc = bool_pt(ka as usize, s_bits); p_sc.extend_from_slice(&p_ms);
                    add_main(&mut main_claims, &format!("L{}:max_s", l), &p_ms, Fp2::from_i64(mv as i64))?;
                    add_main(&mut main_claims, &format!("L{}:score", l), &p_sc, Fp2::from_i64(mv as i64))?;
                }
            }
            tr.absorb_i32s(&[atb, b":kam"].concat(), &kam);
            tr.absorb_i32s(&[atb, b":msv"].concat(), &msl);

            let r_dsq = tr.squeeze_fp2_vec(&[atb, b":den:sq"].concat(), s_bits);
            let r_dh = tr.squeeze_fp2_vec(&[atb, b":den:h"].concat(), h_bits);
            let den_sum = r.fp2()?;
            let den_p = r.polys()?;
            let v_ew_den = r.fp2()?;
            let (r_dsk, exp_den) = verify_general_sumcheck(den_sum, &den_p, &[v_ew_den], 1, s_bits, &mut tr, &[atb, b":den"].concat())?;
            if v_ew_den != exp_den { return Err(format!("L{}: denom sumcheck mismatch", l)); }
            add_main(&mut main_claims, &format!("L{}:denom", l), &[&r_dsq[..], &r_dh[..]].concat(), den_sum)?;
            add_main(&mut main_claims, &format!("L{}:exp_w", l), &[&r_dsk[..], &r_dsq[..], &r_dh[..]].concat(), v_ew_den)?;

            let r_vd = tr.squeeze_fp2_vec(&[atb, b":pv:d"].concat(), hd_bits);
            let r_vsq = tr.squeeze_fp2_vec(&[atb, b":pv:sq"].concat(), s_bits);
            let r_vh = tr.squeeze_fp2_vec(&[atb, b":pv:h"].concat(), h_bits);
            let pv_sum = r.fp2()?;
            let pv_p = r.polys()?;
            let pv_f = r.fp2_vec()?;
            if pv_f.len() != 3 { return Err(format!("L{}: pv_f len != 3", l)); }
            let (r_pv, exp_pv) = verify_general_sumcheck(pv_sum, &pv_p, &pv_f, 3, s_bits + h_bits, &mut tr, &[atb, b":pv"].concat())?;
            let r_pv_sk = &r_pv[..s_bits];
            let r_pv_h = &r_pv[s_bits..];
            let veq_vh = eval_eq_point(&r_vh, r_pv_h);
            if pv_f[0] != veq_vh || veq_vh.mul(pv_f[1].mul(pv_f[2])) != exp_pv {
                return Err(format!("L{}: pv sumcheck identity mismatch", l));
            }
            add_main(&mut main_claims, &format!("L{}:acc_v", l), &[&r_vd[..], &r_vsq[..], &r_vh[..]].concat(), pv_sum)?;
            add_main(&mut main_claims, &format!("L{}:exp_w", l), &[r_pv_sk, &r_vsq[..], r_pv_h].concat(), pv_f[1])?;
            add_main(&mut main_claims, &format!("L{}:v_proj:y_q14", l), &[&r_vd[..], &r_pv_h[gqa_bits..], r_pv_sk].concat(), pv_f[2])?;

            let (r_div, f_div) = verify_deg3(&mut r, &mut tr, hd_bits + s_bits + h_bits, 1, 0, &[atb, b":div"].concat())?;
            let r_dv_d = &r_div[..hd_bits];
            let r_dv_sq = &r_div[hd_bits..hd_bits + s_bits];
            let r_dv_h = &r_div[hd_bits + s_bits..];
            add_main(&mut main_claims, &format!("L{}:attn_out", l), &[r_dv_d, r_dv_h, r_dv_sq].concat(), f_div[1])?;
            add_main(&mut main_claims, &format!("L{}:denom", l), &[r_dv_sq, r_dv_h].concat(), f_div[2])?;
            add_main(&mut main_claims, &format!("L{}:acc_v", l), &r_div, f_div[3])?;
            add_main(&mut main_claims, &format!("L{}:r_attn", l), &r_div, f_div[4].neg())?;

            let (r_sga, f_sga) = verify_deg3(&mut r, &mut tr, hd_bits + s_bits + h_bits, 0, 0, &[atb, b":sgna"].concat())?;
            add_main(&mut main_claims, &format!("L{}:sgn_a", l), &r_sga, f_sga[1])?;
            add_main(&mut main_claims, &format!("L{}:acc_v", l), &r_sga, f_sga[2])?;
            add_main(&mut main_claims, &format!("L{}:abs_acc", l), &r_sga, f_sga[3])?;
            add_main(&mut main_claims, &format!("L{}:abs_acc", l), &r_sga, f_sga[4])?;

            let r_rb = tr.squeeze_fp2_vec(&[atb, b":rb"].concat(), hd_bits + s_bits + h_bits);
            let rbv = r.fp2_vec()?;
            if rbv.len() != 13 { return Err(format!("L{}: rb_vals len != 13", l)); }
            let (v_den, v_ra, v_sgna, v_absa, v_sna, v_snac, v_aal, v_aam, v_aah, v_rph, v_rpl, v_rmh, v_rml) = (
                rbv[0], rbv[1], rbv[2], rbv[3], rbv[4], rbv[5], rbv[6], rbv[7], rbv[8], rbv[9], rbv[10], rbv[11], rbv[12]
            );
            if v_sna.add(v_snac) != Fp2::ONE { return Err(format!("L{}: s_neg_a boolean mismatch", l)); }
            if v_sgna.add(v_sna.add(v_sna)) != Fp2::ONE { return Err(format!("L{}: sgn_a link mismatch", l)); }
            if v_absa != v_aal.add(v_aam.mul(Fp2(65536, 0))).add(v_aah.mul(Fp2(1u64 << 32, 0))) {
                return Err(format!("L{}: abs_acc non-negativity bound mismatch", l));
            }
            let two_ra = v_ra.add(v_ra);
            if v_den.sub(v_sna).add(two_ra) != v_rph.mul(Fp2(65536, 0)).add(v_rpl)
                || v_den.sub(Fp2::ONE).add(v_sna).sub(two_ra) != v_rmh.mul(Fp2(65536, 0)).add(v_rml)
            {
                return Err(format!("L{}: r_attn unique tie-break bound mismatch", l));
            }
            add_main(&mut main_claims, &format!("L{}:denom", l), &r_rb[hd_bits..], v_den)?;
            add_main(&mut main_claims, &format!("L{}:r_attn", l), &r_rb, v_ra)?;
            add_main(&mut main_claims, &format!("L{}:sgn_a", l), &r_rb, v_sgna)?;
            add_main(&mut main_claims, &format!("L{}:abs_acc", l), &r_rb, v_absa)?;
            add_u16(&mut main_claims, &format!("L{}:s_neg_a", l), &r_rb, v_sna)?;
            add_u16(&mut main_claims, &format!("L{}:s_neg_a_c", l), &r_rb, v_snac)?;
            add_u16(&mut main_claims, &format!("L{}:aa_lo", l), &r_rb, v_aal)?;
            add_u16(&mut main_claims, &format!("L{}:aa_mid", l), &r_rb, v_aam)?;
            add_u16(&mut main_claims, &format!("L{}:aa_hi", l), &r_rb, v_aah)?;
            add_u16(&mut main_claims, &format!("L{}:ra_p_hi", l), &r_rb, v_rph)?;
            add_u16(&mut main_claims, &format!("L{}:ra_p_lo", l), &r_rb, v_rpl)?;
            add_u16(&mut main_claims, &format!("L{}:ra_m_hi", l), &r_rb, v_rmh)?;
            add_u16(&mut main_claims, &format!("L{}:ra_m_lo", l), &r_rb, v_rml)?;
            tr.absorb_fp2s(&[atb, b":rb_v"].concat(), &rbv);
        }

        verify_lin(&mut r, &mut tr, &mut main_claims, &format!("L{}:o_proj", l), &lw.projs[3], d, d, &format!("L{}:attn_out", l), None)?;

        let r_m1 = tr.squeeze_fp2_vec(&[lbytes, b":res1"].concat(), d_bits + s_bits);
        let rv1 = r.fp2_vec()?;
        if rv1.len() != 3 || rv1[0].add(rv1[1]) != rv1[2] { return Err(format!("L{}: res1 mismatch", l)); }
        add_main(&mut main_claims, &format!("res_{}", l), &r_m1, rv1[0])?;
        add_main(&mut main_claims, &format!("L{}:o_proj:y_q14", l), &r_m1, rv1[1])?;
        add_main(&mut main_claims, &format!("L{}:res_mid", l), &r_m1, rv1[2])?;
        tr.absorb_fp2s(&[lbytes, b":res1_v"].concat(), &rv1);

        verify_rmsnorm(&mut r, &mut tr, &mut main_claims, &format!("L{}:post_norm", l), &format!("L{}:res_mid", l), &lw.post_ln_gamma)?;
        verify_lin(&mut r, &mut tr, &mut main_claims, &format!("L{}:gate_proj", l), &lw.projs[4], d_ffn, d, &format!("L{}:post_norm:out_q14", l), None)?;
        verify_lin(&mut r, &mut tr, &mut main_claims, &format!("L{}:up_proj", l), &lw.projs[5], d_ffn, d, &format!("L{}:post_norm:out_q14", l), Some(&format!("L{}:gate_proj", l)))?;

        let r_gl = tr.squeeze_fp2_vec(&[lbytes, b":glink"].concat(), dffn_bits + s_bits);
        let glv = r.fp2_vec()?;
        if glv.len() != 4 || glv[2].add(glv[3]) != Fp2(31, 0) || glv[1].sub(Fp2(32768, 0)).mul(Fp2(32, 0)).add(glv[2]) != glv[0] {
            return Err(format!("L{}: silu_idx gate link mismatch", l));
        }
        add_main(&mut main_claims, &format!("L{}:gate_proj:y_q14", l), &r_gl, glv[0])?;
        add_u16(&mut main_claims, &format!("L{}:silu_idx", l), &r_gl, glv[1])?;
        add_u16(&mut main_claims, &format!("L{}:r_g", l), &r_gl, glv[2])?;
        add_u16(&mut main_claims, &format!("L{}:r_g_c", l), &r_gl, glv[3])?;
        tr.absorb_fp2s(&[lbytes, b":glink_v"].concat(), &glv);

        let (r_sw, f_sw) = verify_deg3(&mut r, &mut tr, dffn_bits + s_bits, 512, 256, &[lbytes, b":swiglu"].concat())?;
        add_main(&mut main_claims, &format!("L{}:silu_val", l), &r_sw, f_sw[1])?;
        add_main(&mut main_claims, &format!("L{}:up_proj:y_q14", l), &r_sw, f_sw[2])?;
        add_main(&mut main_claims, &format!("L{}:swiglu_q14", l), &r_sw, f_sw[3])?;
        add_u16(&mut main_claims, &format!("L{}:rem_sw", l), &r_sw, f_sw[4])?;

        let r_swc = tr.squeeze_fp2_vec(&[lbytes, b":swc"].concat(), dffn_bits + s_bits);
        let swcv = r.fp2_vec()?;
        if swcv.len() != 2 || swcv[0].add(swcv[1]) != Fp2(511, 0) { return Err(format!("L{}: rem_sw complement mismatch", l)); }
        add_u16(&mut main_claims, &format!("L{}:rem_sw", l), &r_swc, swcv[0])?;
        add_u16(&mut main_claims, &format!("L{}:rem_sw_c", l), &r_swc, swcv[1])?;
        tr.absorb_fp2s(&[lbytes, b":swc_v"].concat(), &swcv);

        verify_lin(&mut r, &mut tr, &mut main_claims, &format!("L{}:down_proj", l), &lw.projs[6], d, d_ffn, &format!("L{}:swiglu_q14", l), None)?;

        let r_m2 = tr.squeeze_fp2_vec(&[lbytes, b":res2"].concat(), d_bits + s_bits);
        let rv2 = r.fp2_vec()?;
        if rv2.len() != 3 || rv2[0].add(rv2[1]) != rv2[2] { return Err(format!("L{}: res2 mismatch", l)); }
        add_main(&mut main_claims, &format!("L{}:res_mid", l), &r_m2, rv2[0])?;
        add_main(&mut main_claims, &format!("L{}:down_proj:y_q14", l), &r_m2, rv2[1])?;
        add_main(&mut main_claims, &format!("res_{}", l + 1), &r_m2, rv2[2])?;
        tr.absorb_fp2s(&[lbytes, b":res2_v"].concat(), &rv2);
    }

    // 5. Final RMSNorm + lm_head + Strict Lowest-ID Argmax
    verify_rmsnorm(&mut r, &mut tr, &mut main_claims, "final_norm", &format!("res_{}", n_layers), &final_ln_gamma)?;
    let lm_pw = ProjWeights { w: lm_head_w, mw: lm_head_mw, b: None };
    verify_lin(&mut r, &mut tr, &mut main_claims, "lm_head", &lm_pw, vocab, d, "final_norm:out_q14", None)?;

    for i in 0..sg {
        let mut pt = bool_pt(gen_tokens[i] as usize, v_bits);
        pt.extend_from_slice(&bool_pt(g0 + i, s_bits));
        add_main(&mut main_claims, "lm_head:y_q14", &pt, Fp2::from_i64(claimed_max[i] as i64))?;
    }

    let r_am_v = tr.squeeze_fp2_vec(b"am:v", v_bits);
    let r_am_g = tr.squeeze_fp2_vec(b"am:g", sg_bits);
    let v_am_hi = r.fp2()?;
    let v_am_hic = r.fp2()?;
    let v_am_lo = r.fp2()?;
    let am_rows = r.fp2_vec()?;
    if am_rows.len() != sg || v_am_hi.add(v_am_hic) != Fp2(16383, 0) {
        return Err("argmax_bounds_mismatch".into());
    }
    let am_pt = [&r_am_v[..], &r_am_g[..]].concat();
    add_u16(&mut main_claims, "am_hi", &am_pt, v_am_hi)?;
    add_u16(&mut main_claims, "am_hi_c", &am_pt, v_am_hic)?;
    add_u16(&mut main_claims, "am_lo", &am_pt, v_am_lo)?;

    let eq_g = eq_table(&r_am_g, Some(sg));
    let eq_v = eq_table(&r_am_v, Some(vocab));
    let sum_eq_v = eq_v.iter().fold(Fp2::ZERO, |a, &b| a.add(b));
    let mut pref_v = Vec::with_capacity(vocab + 1);
    pref_v.push(Fp2::ZERO);
    for &ev in &eq_v {
        pref_v.push(pref_v.last().unwrap().add(ev));
    }
    let mut exp_gap = Fp2::ZERO;
    for i in 0..sg {
        let cm_row = Fp2::from_i64(claimed_max[i] as i64).mul(sum_eq_v);
        let tie_row = pref_v[gen_tokens[i] as usize];
        exp_gap = exp_gap.add(eq_g[i].mul(cm_row.sub(am_rows[i]).sub(tie_row)));
        let mut pt_row = r_am_v.clone();
        pt_row.extend_from_slice(&bool_pt(g0 + i, s_bits));
        add_main(&mut main_claims, "lm_head:y_q14", &pt_row, am_rows[i])?;
    }
    if exp_gap != v_am_hi.mul(Fp2(65536, 0)).add(v_am_lo) {
        return Err("argmax_gap_identity_mismatch".into());
    }
    let mut am_abs = vec![v_am_hi, v_am_hic, v_am_lo];
    am_abs.extend_from_slice(&am_rows);
    tr.absorb_fp2s(b"am:vals", &am_abs);

    // 6. Link LUT pools
    let l_bits = if n_layers > 1 { (n_layers - 1).ilog2() as usize + 1 } else { 0 };
    let r_sil = tr.squeeze_fp2_vec(b"silu_link", dffn_bits + s_bits);
    let sn = r.u32()? as usize;
    if sn != n_layers { return Err("silu_link count mismatch".into()); }
    let mut sil_abs = Vec::with_capacity(n_layers * 2);
    for l in 0..n_layers {
        let vi = r.fp2()?;
        let vv = r.fp2()?;
        add_u16(&mut main_claims, &format!("L{}:silu_idx", l), &r_sil, vi)?;
        add_main(&mut main_claims, &format!("L{}:silu_val", l), &r_sil, vv)?;
        let mut pt = r_sil.clone();
        if l_bits > 0 { pt.extend_from_slice(&bool_pt(l, l_bits)); }
        add_main(&mut main_claims, "silu_q_idx", &pt, vi)?;
        add_main(&mut main_claims, "silu_q_val", &pt, vv)?;
        sil_abs.push(vi); sil_abs.push(vv);
    }
    tr.absorb_fp2s(b"silu_link_v", &sil_abs);

    let r_exl = tr.squeeze_fp2_vec(b"exp_link", h_bits + 2 * s_bits);
    let en = r.u32()? as usize;
    if en != n_layers { return Err("exp_link count mismatch".into()); }
    let mut ex_abs = Vec::with_capacity(n_layers * 2);
    for l in 0..n_layers {
        let vi = r.fp2()?;
        let vv = r.fp2()?;
        add_u16(&mut main_claims, &format!("L{}:exp_diff", l), &r_exl, vi)?;
        add_main(&mut main_claims, &format!("L{}:exp_w_raw", l), &r_exl, vv)?;
        let mut pt = r_exl.clone();
        if l_bits > 0 { pt.extend_from_slice(&bool_pt(l, l_bits)); }
        add_main(&mut main_claims, "exp_q_idx", &pt, vi)?;
        add_main(&mut main_claims, "exp_q_val", &pt, vv)?;
        ex_abs.push(vi); ex_abs.push(vv);
    }
    tr.absorb_fp2s(b"exp_link_v", &ex_abs);

    // 7. Verify ALL 3 Sound 2-Phase LogUp-PIOPs!
    let mut verify_logup = |r: &mut Rdr, tr: &mut Ts02Transcript, q_bits: usize, tv_opt: Option<&[i32]>, alpha: Fp2, beta: Fp2, tag: &[u8], qk_nm: &str, qv_nm: Option<&str>, m_nm: &str, hw_nm: &str, ht_nm: &str| -> Result<(), String> {
        let t_bits = LUT_SIZE.trailing_zeros() as usize;
        let s_val = r.fp2()?;
        let p_sw = r.polys()?;
        let v_hws = r.fp2()?;
        let p_st = r.polys()?;
        let v_hts = r.fp2()?;
        let p_zw = r.polys()?;
        let f_zw = r.fp2_vec()?;
        let p_zt = r.polys()?;
        let f_zt = r.fp2_vec()?;

        let (r_sw, exp_sw) = verify_general_sumcheck(s_val, &p_sw, &[v_hws], 1, q_bits, tr, &[tag, b":sum_w"].concat())?;
        if v_hws != exp_sw { return Err("logup sum_w final mismatch".into()); }
        let (r_st, exp_st) = verify_general_sumcheck(s_val, &p_st, &[v_hts], 1, t_bits, tr, &[tag, b":sum_t"].concat())?;
        if v_hts != exp_st { return Err("logup sum_t final mismatch".into()); }

        let rz_w = tr.squeeze_fp2_vec(&[tag, b":rz_w"].concat(), q_bits);
        let exp_len = if tv_opt.is_some() { 4 } else { 3 };
        if f_zw.len() != exp_len { return Err("logup zc_w wrong fin len".into()); }
        let (r_zw, exp_zw) = verify_general_sumcheck(Fp2::ZERO, &p_zw, &f_zw, 3, q_bits, tr, &[tag, b":zc_w"].concat())?;
        let veq_w = eval_eq_point(&rz_w, &r_zw);
        if f_zw[0] != veq_w { return Err("logup zc_w eq mismatch".into()); }
        let comb_w = if tv_opt.is_some() { f_zw[2].add(f_zw[3].mul(alpha)) } else { f_zw[2] };
        let den_w = beta.sub(comb_w);
        if veq_w.mul(f_zw[1].mul(den_w).sub(Fp2::ONE)) != exp_zw { return Err("logup zc_w identity mismatch".into()); }

        let rz_t = tr.squeeze_fp2_vec(&[tag, b":rz_t"].concat(), t_bits);
        if f_zt.len() != 4 { return Err("logup zc_t wrong fin len".into()); }
        let (r_zt, exp_zt) = verify_general_sumcheck(Fp2::ZERO, &p_zt, &f_zt, 3, t_bits, tr, &[tag, b":zc_t"].concat())?;
        let veq_t = eval_eq_point(&rz_t, &r_zt);
        if f_zt[0] != veq_t { return Err("logup zc_t eq mismatch".into()); }

        // Open public LUT table denominator at r_zt
        let eq_rt = eq_table(&r_zt, Some(LUT_SIZE));
        let mut ver_dt = Fp2::ZERO;
        if let Some(tv) = tv_opt {
            for j in 0..LUT_SIZE {
                let comb = Fp2(j as u64, 0).add(Fp2::from_i64(tv[j] as i64).mul(alpha));
                ver_dt = ver_dt.add(eq_rt[j].mul(beta.sub(comb)));
            }
        } else {
            for j in 0..LUT_SIZE {
                ver_dt = ver_dt.add(eq_rt[j].mul(beta.sub(Fp2(j as u64, 0))));
            }
        }
        if f_zt[2] != ver_dt { return Err("logup zc_t public table opening mismatch".into()); }
        if veq_t.mul(f_zt[1].mul(ver_dt).sub(f_zt[3])) != exp_zt { return Err("logup zc_t identity mismatch".into()); }

        add_main(&mut main_claims, qk_nm, &r_zw, f_zw[2])?;
        add_main(&mut main_claims, m_nm, &r_zt, f_zt[3])?;
        if let Some(qv_n) = qv_nm {
            add_main(&mut main_claims, qv_n, &r_zw, f_zw[3])?;
        }
        inv_claims.push(inv_layout.to_global(hw_nm, &r_sw, v_hws)?);
        inv_claims.push(inv_layout.to_global(ht_nm, &r_st, v_hts)?);
        inv_claims.push(inv_layout.to_global(hw_nm, &r_zw, f_zw[1])?);
        inv_claims.push(inv_layout.to_global(ht_nm, &r_zt, f_zt[1])?);
        Ok(())
    };

    verify_logup(&mut r, &mut tr, u16_inner.log_total, None, alpha_u16, beta_u16, b"lu:u16", "U16_POOL", None, "m_u16", "hw_u16", "ht_u16")?;
    verify_logup(&mut r, &mut tr, silu_q_len.trailing_zeros() as usize, Some(&luts.silu_q9), alpha_silu, beta_silu, b"lu:silu", "silu_q_idx", Some("silu_q_val"), "m_silu", "hw_silu", "ht_silu")?;
    verify_logup(&mut r, &mut tr, exp_q_len.trailing_zeros() as usize, Some(&luts.exp_q14), alpha_exp, beta_exp, b"lu:exp", "exp_q_idx", Some("exp_q_val"), "m_exp", "hw_exp", "ht_exp")?;

    // 8. Verify BOTH Ligero SHA-256 Merkle PCS Batch Openings!
    let op_main = r.pcs_opening()?;
    let op_inv = r.pcs_opening()?;
    if r.off != data.len() {
        return Err(format!("trailing bytes in TS02B bundle ({} != {})", r.off, data.len()));
    }

    pcs_batch_verify(&root_main, &main_claims, &op_main, &mut tr, b"pcs:main", main_layout.total_pow2)?;
    pcs_batch_verify(&root_inv, &inv_claims, &op_inv, &mut tr, b"pcs:inv", inv_layout.total_pow2)?;

    Ok(Ts02VerifyResult {
        accepted: true,
        failed_check: None,
        model_digest: digest_hex,
        main_claims_verified: main_claims.len(),
        inv_claims_verified: inv_claims.len(),
        prompt_len,
        seq_tokens,
        gen_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ts02_honest_and_tampered_bundles() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../vectors/honest_2layer_ts02.ts02b");
        let raw = std::fs::read(&p).expect("honest_2layer_ts02.ts02b missing");
        let ok = verify_ts02_bundle(&raw);
        assert!(ok.accepted, "honest TS02 bundle rejected: {:?}", ok.failed_check);
        assert_eq!(ok.main_claims_verified, 1043);
        assert_eq!(ok.inv_claims_verified, 12);
        assert_eq!(ok.prompt_len, 3);
        assert_eq!(ok.gen_tokens.len(), 2);

        // 0. Expected digest pin match & mismatch
        let ok_pin = verify_ts02_bundle_with_digest(&raw, Some(&ok.model_digest));
        assert!(ok_pin.accepted);
        let bad_pin = verify_ts02_bundle_with_digest(&raw, Some("0000000000000000000000000000000000000000000000000000000000000000"));
        assert!(!bad_pin.accepted);
        assert!(bad_pin.failed_check.as_deref().unwrap_or("").contains("expected_model_digest_mismatch"));

        // 1. Flip 1 bit in public weight section -> must reject
        let mut bad_w = raw.clone();
        bad_w[100] ^= 1;
        assert!(!verify_ts02_bundle(&bad_w).accepted);

        // 2. Flip 1 bit in early proof section (sumchecks / layer claims) -> must reject
        let mut bad_sc = raw.clone();
        let sc_idx = (bad_sc.len() * 15) / 100;
        bad_sc[sc_idx] ^= 1;
        assert!(!verify_ts02_bundle(&bad_sc).accepted);

        // 3. Flip 1 bit in mid proof section (PCS main) -> must reject
        let mut bad_p = raw.clone();
        let idx = (bad_p.len() * 7) / 10;
        bad_p[idx] ^= 1;
        assert!(!verify_ts02_bundle(&bad_p).accepted);

        // 4. Flip 1 bit near end (PCS inv) -> must reject
        let mut bad_inv = raw.clone();
        let inv_idx = bad_inv.len() - 40;
        bad_inv[inv_idx] ^= 1;
        assert!(!verify_ts02_bundle(&bad_inv).accepted);

        // 5. Truncated bundle -> must reject
        assert!(!verify_ts02_bundle(&raw[..raw.len() - 1]).accepted);

        // 6. Trailing byte -> must reject
        let mut bad_t = raw.clone();
        bad_t.push(0);
        assert!(!verify_ts02_bundle(&bad_t).accepted);

        // 7. Corrupt magic header -> must reject
        let mut bad_m = raw.clone();
        bad_m[3] = b'1';
        assert!(!verify_ts02_bundle(&bad_m).accepted);
    }

    #[test]
    fn test_ts02_parser_fuzz_never_panics() {
        let mut seed: u64 = 0x5453_3032_CAFE_BABEu64;
        for case in 0..200 {
            let len = (case * 37) % 1024;
            let mut buf = Vec::with_capacity(len);
            if case % 2 == 0 && len >= 8 {
                buf.extend_from_slice(MAGIC_TS02B);
            }
            while buf.len() < len {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                buf.push((seed >> 33) as u8);
            }
            let r = verify_ts02_bundle(&buf);
            assert!(!r.accepted);
        }
    }
}

