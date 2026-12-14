//! Zero-dependency, zero-unsafe Rust/WASM TS03 Zero-Weight Proof-of-Inference Verifier.
//!
//! Verifies `TS03B` proof bundles containing ZERO bytes of model weights against a
//! pinned 32-byte `model_weight_digest` (`SHA256("TS03-WEIGHT-COMMIT:" || arch || weight_root)`):
//!   - Rebuilds the deterministic witness and public-weight arena layouts purely from the
//!     32-byte architecture header.
//!   - Verifies all Transformer Sumchecks, Zerochecks, RoPE/RMSNorm/Attention/SwiGLU/Argmax
//!     constraints, and all 3 Sound 2-Phase LogUp-PIOPs.
//!   - Verifies all 3 BaseFold polylog PCS openings (`bf:main`, `bf:inv`, `bf:wgt`) over
//!     rate-1/8 Reed-Solomon codes with fixed t=128 queries and 8-to-1 coset Merkle multi-proofs.

use crate::basefold::{basefold_batch_verify, BaseFoldLayerOpening, BaseFoldOpening};
use crate::fp2::*;
use crate::m61::P;
use crate::sha256::Sha256;
use crate::ts01::build_public_luts;
use std::collections::HashMap;

pub const MAGIC_TS03B: &[u8; 8] = b"TS03B\x00\x00\x01";
const LUT_SIZE: usize = 65536;
const Y_Q14_OFFSET: u64 = 1u64 << 30;
const SCORE_OFFSET: i64 = 1i64 << 30;

fn checked_next_pow2(n: usize) -> Result<usize, String> {
    if n <= 1 {
        Ok(1)
    } else {
        n.checked_next_power_of_two()
            .ok_or_else(|| "layout size next_pow2 overflow".to_string())
    }
}

fn cmul(a: usize, b: usize) -> Result<usize, String> {
    a.checked_mul(b)
        .ok_or_else(|| "layout size multiply overflow".to_string())
}

fn cadd(a: usize, b: usize) -> Result<usize, String> {
    a.checked_add(b)
        .ok_or_else(|| "layout size add overflow".to_string())
}

fn derive_receipt_fp_point(
    weight_digest: &[u8; 32],
    prompt_tokens: &[i32],
    gen_tokens: &[i32],
    s: usize,
    vocab: usize,
    s_bits: usize,
    v_bits: usize,
) -> Vec<Fp2> {
    let mut tr = Ts02Transcript::new(b"TOKENSCOPE-TS03-RECEIPT-FP");
    tr.absorb_bytes(b"w_digest", weight_digest);
    tr.absorb_i32s(b"prompt", prompt_tokens);
    tr.absorb_i32s(b"gen", gen_tokens);
    tr.absorb_u64s(b"dims", &[s as u64, vocab as u64]);
    let r_v = tr.squeeze_fp2_vec(b"fp:v", v_bits);
    let r_s = tr.squeeze_fp2_vec(b"fp:s", s_bits);
    let mut r_fp = Vec::with_capacity(v_bits + s_bits);
    r_fp.extend_from_slice(&r_v);
    r_fp.extend_from_slice(&r_s);
    r_fp
}

fn bool_pt(val: usize, n_bits: usize) -> Vec<Fp2> {
    (0..n_bits)
        .map(|b| if ((val >> b) & 1) != 0 { Fp2::ONE } else { Fp2::ZERO })
        .collect()
}

fn eval_lt_const(r_bits: &[Fp2], bound: usize) -> Fp2 {
    let b = r_bits.len();
    if bound == 0 {
        return Fp2::ZERO;
    }
    if b >= (usize::BITS as usize) || bound >= (1usize << b) {
        return Fp2::ONE;
    }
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
    if s == 0 {
        return Fp2::ZERO;
    }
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
        es_eq = nes_eq;
        es_lt = nes_lt;
        ls_eq = nls_eq;
        ls_lt = nls_lt;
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

fn hash_i32_le(h: &mut Sha256, arr: &[i32]) {
    for &v in arr {
        h.update(&v.to_le_bytes());
    }
}

fn to_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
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
    fn new(specs: Vec<(String, usize)>) -> Result<Self, String> {
        let mut indexed: Vec<(usize, String, usize)> = Vec::with_capacity(specs.len());
        for (i, (nm, rl)) in specs.into_iter().enumerate() {
            indexed.push((i, nm, checked_next_pow2(rl)?));
        }
        indexed.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));

        let mut slices = HashMap::new();
        let mut offset = 0usize;
        for (_, nm, sz) in indexed {
            slices.insert(
                nm,
                SliceInfo {
                    offset,
                    log_len: sz.trailing_zeros() as usize,
                },
            );
            offset = cadd(offset, sz)?;
        }
        let orig_total = offset.max(16);
        let total_pow2 = checked_next_pow2(orig_total)?;
        let log_total = total_pow2.trailing_zeros() as usize;
        Ok(Self {
            slices,
            total_pow2,
            log_total,
        })
    }

    fn to_global(&self, name: &str, r_local: &[Fp2], val: Fp2) -> Result<(Vec<Fp2>, Fp2), String> {
        let info = self
            .slices
            .get(name)
            .ok_or_else(|| format!("arena missing slice {}", name))?;
        if r_local.len() != info.log_len {
            return Err(format!(
                "arena slice {} var count {} != {}",
                name,
                r_local.len(),
                info.log_len
            ));
        }
        let hi_idx = info.offset >> info.log_len;
        let n_hi = self.log_total - info.log_len;
        let mut pt = Vec::with_capacity(self.log_total);
        pt.extend_from_slice(r_local);
        for b in 0..n_hi {
            pt.push(if ((hi_idx >> b) & 1) != 0 {
                Fp2::ONE
            } else {
                Fp2::ZERO
            });
        }
        Ok((pt, val))
    }

    fn eval_bounds_mle(&self, bounds: &HashMap<String, u64>, r_vec: &[Fp2]) -> Fp2 {
        let mut acc = Fp2::ZERO;
        for (name, info) in &self.slices {
            let c = *bounds.get(name).unwrap_or(&0);
            if c == 0 {
                continue;
            }
            let k = info.log_len;
            let hi_idx = info.offset >> k;
            let n_hi = self.log_total - k;
            let hi_bits = bool_pt(hi_idx, n_hi);
            let w_hi = eval_eq_point(&hi_bits, &r_vec[k..]);
            acc = acc.add(Fp2(c, 0).mul(w_hi));
        }
        acc
    }
}

fn build_weight_layout(
    n_layers: usize,
    d: usize,
    d_ffn: usize,
    h: usize,
    h_kv: usize,
    vocab: usize,
    rmp: usize,
    bias_mask: u32,
) -> Result<ArenaLayout, String> {
    let hd = d / h;
    let d_kv = cmul(h_kv, hd)?;
    let d_p = checked_next_pow2(d)?;
    let dkv_p = checked_next_pow2(d_kv)?;
    let dffn_p = checked_next_pow2(d_ffn)?;
    let v_p = checked_next_pow2(vocab)?;
    let hd_p = checked_next_pow2(hd)?;

    let mut specs: Vec<(String, usize)> = vec![
        ("cos_q14".into(), cmul(rmp, hd_p)?),
        ("sin_q14".into(), cmul(rmp, hd_p)?),
        ("embed_q14".into(), cmul(v_p, d_p)?),
    ];
    let proj_dims = [
        ("q_proj", d_p, d_p, 0u32),
        ("k_proj", dkv_p, d_p, 1),
        ("v_proj", dkv_p, d_p, 2),
        ("o_proj", d_p, d_p, 3),
        ("gate_proj", dffn_p, d_p, 4),
        ("up_proj", dffn_p, d_p, 5),
        ("down_proj", d_p, dffn_p, 6),
    ];
    for l in 0..n_layers {
        specs.push((format!("L{}:in_ln_gamma", l), d_p));
        specs.push((format!("L{}:post_ln_gamma", l), d_p));
        for &(pname, np, kp, bit) in &proj_dims {
            specs.push((format!("L{}:{}:w", l, pname), cmul(np, kp)?));
            specs.push((format!("L{}:{}:mw", l, pname), np));
            if ((bias_mask >> bit) & 1) != 0 {
                specs.push((format!("L{}:{}:b", l, pname), np));
            }
        }
    }
    specs.push(("final_ln_gamma".into(), d_p));
    specs.push(("lm_head:w".into(), cmul(v_p, d_p)?));
    specs.push(("lm_head:mw".into(), v_p));
    ArenaLayout::new(specs)
}

fn build_main_layout(
    n_layers: usize,
    d: usize,
    d_ffn: usize,
    h: usize,
    h_kv: usize,
    vocab: usize,
    s: usize,
    sg: usize,
) -> Result<(ArenaLayout, ArenaLayout, HashMap<String, u64>), String> {
    let hd = d / h;
    let d_kv = cmul(h_kv, hd)?;
    let s_p = checked_next_pow2(s)?;
    let sg_p = checked_next_pow2(sg)?;
    let d_p = checked_next_pow2(d)?;
    let dkv_p = checked_next_pow2(d_kv)?;
    let dffn_p = checked_next_pow2(d_ffn)?;
    let v_p = checked_next_pow2(vocab)?;
    let h_p = checked_next_pow2(h)?;
    let hkv_p = checked_next_pow2(h_kv)?;
    let hd_p = checked_next_pow2(hd)?;

    let sd_p = cmul(s_p, d_p)?;
    let sdkv_p = cmul(s_p, dkv_p)?;
    let sdffn_p = cmul(s_p, dffn_p)?;
    let sh_p = cmul(s_p, h_p)?;
    let shkv_p = cmul(s_p, hkv_p)?;
    let hs_p = cmul(h_p, s_p)?;
    let hss_p = cmul(hs_p, s_p)?;
    let hshd_p = cmul(hs_p, hd_p)?;
    let sgv_p = cmul(sg_p, v_p)?;

    let mut u16_s: Vec<(String, usize)> = Vec::new();
    let mut u16_b: HashMap<String, u64> = HashMap::new();
    let mut oth: Vec<(String, usize)> = vec![("res_0".into(), sd_p)];

    let add_u = |u16_s: &mut Vec<(String, usize)>, u16_b: &mut HashMap<String, u64>, name: String, len: usize, upper: u64| {
        u16_b.insert(name.clone(), upper);
        u16_s.push((name, len));
    };

    let add_aq = |u16_s: &mut Vec<(String, usize)>, u16_b: &mut HashMap<String, u64>, oth: &mut Vec<(String, usize)>, pfx: &str, rp: usize, cp: usize| -> Result<(), String> {
        let rc = cmul(rp, cp)?;
        oth.push((format!("{}:x_i8", pfx), rc));
        oth.push((format!("{}:step", pfx), rp));
        oth.push((format!("{}:qrem", pfx), rc));
        oth.push((format!("{}:sgn", pfx), rc));
        oth.push((format!("{}:abs_h", pfx), rc));
        add_u(u16_s, u16_b, format!("{}:x_off", pfx), rc, 254);
        add_u(u16_s, u16_b, format!("{}:step_m1_lo", pfx), rp, 65535);
        add_u(u16_s, u16_b, format!("{}:step_m1_hi", pfx), rp, 255);
        add_u(u16_s, u16_b, format!("{}:s_neg", pfx), rc, 1);
        add_u(u16_s, u16_b, format!("{}:qrem_p_lo", pfx), rc, 65535);
        add_u(u16_s, u16_b, format!("{}:qrem_p_hi", pfx), rc, 511);
        add_u(u16_s, u16_b, format!("{}:qrem_m_lo", pfx), rc, 65535);
        add_u(u16_s, u16_b, format!("{}:qrem_m_hi", pfx), rc, 511);
        add_u(u16_s, u16_b, format!("{}:ab_p_lo", pfx), rc, 65535);
        add_u(u16_s, u16_b, format!("{}:ab_p_hi", pfx), rc, 16383);
        add_u(u16_s, u16_b, format!("{}:ab_m_lo", pfx), rc, 65535);
        add_u(u16_s, u16_b, format!("{}:ab_m_hi", pfx), rc, 32767);
        Ok(())
    };

    let add_lin = |u16_s: &mut Vec<(String, usize)>, u16_b: &mut HashMap<String, u64>, oth: &mut Vec<(String, usize)>, pfx: &str, np: usize, kp: usize, own_in: bool| -> Result<(), String> {
        if own_in {
            add_aq(u16_s, u16_b, oth, pfx, s_p, kp)?;
        }
        let sn = cmul(s_p, np)?;
        oth.push((format!("{}:y_i32", pfx), sn));
        oth.push((format!("{}:y_q14", pfx), sn));
        add_u(u16_s, u16_b, format!("{}:r_hi", pfx), sn, 63);
        add_u(u16_s, u16_b, format!("{}:r_lo", pfx), sn, 65535);
        add_u(u16_s, u16_b, format!("{}:y_hi", pfx), sn, 32767);
        add_u(u16_s, u16_b, format!("{}:y_lo", pfx), sn, 65535);
        Ok(())
    };

    let add_rms = |u16_s: &mut Vec<(String, usize)>, u16_b: &mut HashMap<String, u64>, oth: &mut Vec<(String, usize)>, pfx: &str| {
        oth.push((format!("{}:h_q12", pfx), sd_p));
        add_u(u16_s, u16_b, format!("{}:r_q12", pfx), sd_p, 3);
        add_u(u16_s, u16_b, format!("{}:h_q12_lo", pfx), sd_p, 65535);
        add_u(u16_s, u16_b, format!("{}:h_q12_hi", pfx), sd_p, 32767);
        oth.push((format!("{}:sum_sq", pfx), s_p));
        oth.push((format!("{}:inv_rms", pfx), s_p));
        oth.push((format!("{}:normed", pfx), sd_p));
        oth.push((format!("{}:out_q14", pfx), sd_p));
        add_u(u16_s, u16_b, format!("{}:rem_n", pfx), sd_p, 16383);
        add_u(u16_s, u16_b, format!("{}:rem_g", pfx), sd_p, 16383);
        add_u(u16_s, u16_b, format!("{}:n_lo", pfx), sd_p, 65535);
        add_u(u16_s, u16_b, format!("{}:n_hi", pfx), sd_p, 32767);
    };

    for l in 0..n_layers {
        add_rms(&mut u16_s, &mut u16_b, &mut oth, &format!("L{}:in_norm", l));
        add_lin(&mut u16_s, &mut u16_b, &mut oth, &format!("L{}:q_proj", l), d_p, d_p, true)?;
        add_lin(&mut u16_s, &mut u16_b, &mut oth, &format!("L{}:k_proj", l), dkv_p, d_p, false)?;
        add_lin(&mut u16_s, &mut u16_b, &mut oth, &format!("L{}:v_proj", l), dkv_p, d_p, false)?;
        for (rpfx, sdim_p) in [(format!("L{}:q_rope", l), sd_p), (format!("L{}:k_rope", l), sdkv_p)] {
            oth.push((format!("{}:rot", rpfx), sdim_p));
            oth.push((format!("{}:swap", rpfx), sdim_p));
            add_u(&mut u16_s, &mut u16_b, format!("{}:rem", rpfx), sdim_p, 16383);
        }
        add_aq(&mut u16_s, &mut u16_b, &mut oth, &format!("L{}:qaq", l), sh_p, hd_p)?;
        add_aq(&mut u16_s, &mut u16_b, &mut oth, &format!("L{}:kaq", l), shkv_p, hd_p)?;
        oth.push((format!("L{}:qk_i32", l), hss_p));
        oth.push((format!("L{}:t1", l), hss_p));
        add_u(&mut u16_s, &mut u16_b, format!("L{}:rem_t1", l), hss_p, 65535);
        add_u(&mut u16_s, &mut u16_b, format!("L{}:t1_lo", l), hss_p, 65535);
        add_u(&mut u16_s, &mut u16_b, format!("L{}:t1_hi", l), hss_p, 32767);
        oth.push((format!("L{}:score", l), hss_p));
        add_u(&mut u16_s, &mut u16_b, format!("L{}:rem_sc", l), hss_p, 16383);
        add_u(&mut u16_s, &mut u16_b, format!("L{}:sc_lo", l), hss_p, 65535);
        add_u(&mut u16_s, &mut u16_b, format!("L{}:sc_hi", l), hss_p, 32767);
        oth.push((format!("L{}:max_s", l), hs_p));
        add_u(&mut u16_s, &mut u16_b, format!("L{}:exp_diff", l), hss_p, 65535);
        add_u(&mut u16_s, &mut u16_b, format!("L{}:ed_clamped", l), hss_p, 1);
        add_u(&mut u16_s, &mut u16_b, format!("L{}:ed_ov_lo", l), hss_p, 65535);
        add_u(&mut u16_s, &mut u16_b, format!("L{}:ed_ov_hi", l), hss_p, 32767);
        oth.push((format!("L{}:exp_w_raw", l), hss_p));
        oth.push((format!("L{}:exp_w", l), hss_p));
        oth.push((format!("L{}:denom", l), hs_p));
        oth.push((format!("L{}:acc_v", l), hshd_p));
        oth.push((format!("L{}:r_attn", l), hshd_p));
        oth.push((format!("L{}:sgn_a", l), hshd_p));
        oth.push((format!("L{}:abs_acc", l), hshd_p));
        add_u(&mut u16_s, &mut u16_b, format!("L{}:s_neg_a", l), hshd_p, 1);
        add_u(&mut u16_s, &mut u16_b, format!("L{}:aa_lo", l), hshd_p, 65535);
        add_u(&mut u16_s, &mut u16_b, format!("L{}:aa_mid", l), hshd_p, 65535);
        add_u(&mut u16_s, &mut u16_b, format!("L{}:aa_hi", l), hshd_p, 65535);
        add_u(&mut u16_s, &mut u16_b, format!("L{}:ra_p_hi", l), hshd_p, 65535);
        add_u(&mut u16_s, &mut u16_b, format!("L{}:ra_p_lo", l), hshd_p, 65535);
        add_u(&mut u16_s, &mut u16_b, format!("L{}:ra_m_hi", l), hshd_p, 65535);
        add_u(&mut u16_s, &mut u16_b, format!("L{}:ra_m_lo", l), hshd_p, 65535);
        oth.push((format!("L{}:attn_out", l), sd_p));
        add_lin(&mut u16_s, &mut u16_b, &mut oth, &format!("L{}:o_proj", l), d_p, d_p, true)?;
        oth.push((format!("L{}:res_mid", l), sd_p));
        add_rms(&mut u16_s, &mut u16_b, &mut oth, &format!("L{}:post_norm", l));
        add_lin(&mut u16_s, &mut u16_b, &mut oth, &format!("L{}:gate_proj", l), dffn_p, d_p, true)?;
        add_lin(&mut u16_s, &mut u16_b, &mut oth, &format!("L{}:up_proj", l), dffn_p, d_p, false)?;
        add_u(&mut u16_s, &mut u16_b, format!("L{}:silu_idx", l), sdffn_p, 65535);
        add_u(&mut u16_s, &mut u16_b, format!("L{}:r_g", l), sdffn_p, 31);
        oth.push((format!("L{}:silu_val", l), sdffn_p));
        oth.push((format!("L{}:swiglu_q14", l), sdffn_p));
        add_u(&mut u16_s, &mut u16_b, format!("L{}:rem_sw", l), sdffn_p, 511);
        add_lin(&mut u16_s, &mut u16_b, &mut oth, &format!("L{}:down_proj", l), d_p, dffn_p, true)?;
        oth.push((format!("res_{}", l + 1), sd_p));
    }

    add_rms(&mut u16_s, &mut u16_b, &mut oth, "final_norm");
    add_lin(&mut u16_s, &mut u16_b, &mut oth, "lm_head", v_p, d_p, true)?;
    add_u(&mut u16_s, &mut u16_b, "am_hi".into(), sgv_p, 16383);
    add_u(&mut u16_s, &mut u16_b, "am_lo".into(), sgv_p, 65535);

    let silu_q_len = checked_next_pow2(cmul(n_layers, sdffn_p)?)?;
    let exp_q_len = checked_next_pow2(cmul(n_layers, hss_p)?)?;

    let u16_inner = ArenaLayout::new(u16_s)?;
    let mut top = Vec::with_capacity(oth.len() + 9);
    top.push(("U16_POOL".into(), u16_inner.total_pow2));
    top.extend(oth);
    top.push(("m_u16".into(), LUT_SIZE));
    top.push(("m_u16_c".into(), LUT_SIZE));
    top.push(("silu_q_idx".into(), silu_q_len));
    top.push(("silu_q_val".into(), silu_q_len));
    top.push(("m_silu".into(), LUT_SIZE));
    top.push(("exp_q_idx".into(), exp_q_len));
    top.push(("exp_q_val".into(), exp_q_len));
    top.push(("m_exp".into(), LUT_SIZE));
    Ok((ArenaLayout::new(top)?, u16_inner, u16_b))
}

// ---------- Binary Reader ----------

struct Rdr<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Rdr<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn rem(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "reader overflow".to_string())?;
        if end > self.buf.len() {
            return Err("unexpected EOF in TS03B bundle".into());
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn bytes32(&mut self) -> Result<[u8; 32], String> {
        Ok(self.take(32)?.try_into().unwrap())
    }
    fn fp2(&mut self) -> Result<Fp2, String> {
        let a = self.u64()?;
        let b = self.u64()?;
        let v = Fp2(a, b);
        if !v.is_canonical() {
            return Err("non-canonical Fp2 element in TS03B".into());
        }
        Ok(v)
    }
    fn fp2_vec(&mut self) -> Result<Vec<Fp2>, String> {
        let n = self.u32()? as usize;
        let need = n.checked_mul(16).ok_or_else(|| "fp2_vec overflow".to_string())?;
        if need > self.rem() {
            return Err("truncated fp2_vec".into());
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.fp2()?);
        }
        Ok(out)
    }
    fn i32_vec(&mut self) -> Result<Vec<i32>, String> {
        let n = self.u32()? as usize;
        let need = n.checked_mul(4).ok_or_else(|| "i32_vec overflow".to_string())?;
        let raw = self.take(need)?;
        let mut out = Vec::with_capacity(n);
        for c in raw.chunks_exact(4) {
            out.push(i32::from_le_bytes(c.try_into().unwrap()));
        }
        Ok(out)
    }
    fn i64_vec(&mut self) -> Result<Vec<i64>, String> {
        let n = self.u32()? as usize;
        let need = n.checked_mul(8).ok_or_else(|| "i64_vec overflow".to_string())?;
        let raw = self.take(need)?;
        let mut out = Vec::with_capacity(n);
        for c in raw.chunks_exact(8) {
            out.push(i64::from_le_bytes(c.try_into().unwrap()));
        }
        Ok(out)
    }
    fn polys(&mut self) -> Result<Vec<Vec<Fp2>>, String> {
        let n = self.u32()? as usize;
        let mut out = Vec::with_capacity(n.min(64));
        for _ in 0..n {
            out.push(self.fp2_vec()?);
        }
        Ok(out)
    }
    fn basefold_opening(&mut self) -> Result<BaseFoldOpening, String> {
        let log_n = self.u32()? as usize;
        let blowup = self.u32()? as usize;
        let fold_log = self.u32()? as usize;
        let stop_log = self.u32()? as usize;
        if fold_log > 6 {
            return Err("invalid fold_log in BaseFoldOpening".into());
        }
        let k = 1usize << fold_log;

        let n_sc = self.u32()? as usize;
        let need_sc = n_sc.checked_mul(48).ok_or_else(|| "sc overflow".to_string())?;
        if need_sc > self.rem() {
            return Err("truncated basefold sumcheck_polys".into());
        }
        let mut sumcheck_polys = Vec::with_capacity(n_sc);
        for _ in 0..n_sc {
            sumcheck_polys.push([self.fp2()?, self.fp2()?, self.fp2()?]);
        }

        let n_roots = self.u32()? as usize;
        let need_r = n_roots.checked_mul(32).ok_or_else(|| "roots overflow".to_string())?;
        if need_r > self.rem() {
            return Err("truncated basefold layer_roots".into());
        }
        let mut layer_roots = Vec::with_capacity(n_roots);
        for _ in 0..n_roots {
            layer_roots.push(self.bytes32()?);
        }

        let final_coeffs = self.fp2_vec()?;

        let n_layers = self.u32()? as usize;
        let mut layer_openings = Vec::with_capacity(n_layers.min(32));
        for _ in 0..n_layers {
            let n_cosets = self.u32()? as usize;
            let need_c = n_cosets
                .checked_mul(k)
                .and_then(|x| x.checked_mul(16))
                .ok_or_else(|| "cosets overflow".to_string())?;
            if need_c > self.rem() {
                return Err("truncated basefold cosets".into());
            }
            let mut cosets = Vec::with_capacity(n_cosets);
            for _ in 0..n_cosets {
                let mut c = Vec::with_capacity(k);
                for _ in 0..k {
                    c.push(self.fp2()?);
                }
                cosets.push(c);
            }
            let n_aux = self.u32()? as usize;
            let need_a = n_aux.checked_mul(32).ok_or_else(|| "aux overflow".to_string())?;
            if need_a > self.rem() {
                return Err("truncated basefold aux_hashes".into());
            }
            let mut aux_hashes = Vec::with_capacity(n_aux);
            for _ in 0..n_aux {
                aux_hashes.push(self.bytes32()?);
            }
            layer_openings.push(BaseFoldLayerOpening { cosets, aux_hashes });
        }

        Ok(BaseFoldOpening {
            log_n,
            blowup,
            fold_log,
            stop_log,
            sumcheck_polys,
            layer_roots,
            final_coeffs,
            layer_openings,
        })
    }
}

// ---------- General Sumcheck / Zerocheck / LogUp Helpers ----------

fn verify_general_sumcheck(
    claimed_sum: Fp2,
    polys: &[Vec<Fp2>],
    final_evals: &[Fp2],
    degree: usize,
    k: usize,
    tr: &mut Ts02Transcript,
    tag: &[u8],
) -> Result<(Vec<Fp2>, Fp2), String> {
    tr.absorb_fp2s(&[tag, b":sum"].concat(), &[claimed_sum]);
    if polys.len() != k {
        return Err(format!("sumcheck {}: rounds {} != {}", String::from_utf8_lossy(tag), polys.len(), k));
    }
    let mut exp = claimed_sum;
    let mut r_chal = Vec::with_capacity(k);
    for (rnd, evs) in polys.iter().enumerate() {
        if evs.len() != degree + 1 {
            return Err(format!("sumcheck {}: round {} wrong degree", String::from_utf8_lossy(tag), rnd));
        }
        if evs[0].add(evs[1]) != exp {
            return Err(format!("sumcheck {}: round {} sum mismatch", String::from_utf8_lossy(tag), rnd));
        }
        tr.absorb_fp2s(&[tag, format!(":r{}", rnd).as_bytes()].concat(), evs);
        let ch = tr.squeeze_fp2(&[tag, format!(":c{}", rnd).as_bytes()].concat());
        r_chal.push(ch);
        exp = lagrange_eval(evs, ch)?;
    }
    tr.absorb_fp2s(&[tag, b":fin"].concat(), final_evals);
    Ok((r_chal, exp))
}

fn verify_deg3_bilin_zerocheck(
    polys: &[Vec<Fp2>],
    fins: &[Fp2],
    k_bits: usize,
    scale_c: u64,
    const_bias: u64,
    tr: &mut Ts02Transcript,
    tag: &[u8],
) -> Result<(Vec<Fp2>, [Fp2; 5]), String> {
    let rz = tr.squeeze_fp2_vec(&[tag, b":rz"].concat(), k_bits);
    if fins.len() != 5 {
        return Err(format!("bilin {}: fins len != 5", String::from_utf8_lossy(tag)));
    }
    let (r_pt, exp_val) = verify_general_sumcheck(Fp2::ZERO, polys, fins, 3, k_bits, tr, &[tag, b":zc"].concat())?;
    let ver_eq = eval_eq_point(&rz, &r_pt);
    if fins[0] != ver_eq {
        return Err(format!("bilin {}: eq mismatch", String::from_utf8_lossy(tag)));
    }
    let lhs = fins[3].mul(Fp2(scale_c, 0)).add(fins[4]);
    let rhs = fins[1].mul(fins[2]).add(Fp2(const_bias, 0));
    if ver_eq.mul(lhs.sub(rhs)) != exp_val {
        return Err(format!("bilin {}: identity mismatch", String::from_utf8_lossy(tag)));
    }
    Ok((r_pt, [fins[0], fins[1], fins[2], fins[3], fins[4]]))
}

fn verify_rational_tree_gkr(
    r: &mut Rdr,
    k: usize,
    tr: &mut Ts02Transcript,
    tag: &[u8],
) -> Result<(Fp2, Fp2, Vec<Fp2>, Fp2, Fp2), String> {
    let p_root = r.fp2()?;
    let q_root = r.fp2()?;
    if q_root == Fp2::ZERO {
        return Err(format!("gkr {}: zero denominator root", String::from_utf8_lossy(tag)));
    }
    let n_layers = r.u32()? as usize;
    if n_layers != k {
        return Err(format!("gkr {}: expected {} layers, got {}", String::from_utf8_lossy(tag), k, n_layers));
    }
    tr.absorb_fp2s(&[tag, b":root"].concat(), &[p_root, q_root]);

    let mut r_cur: Vec<Fp2> = Vec::new();
    let mut v_p = p_root;
    let mut v_q = q_root;

    for ell in 0..k {
        let ltag = [tag, format!(":l{}", ell).as_bytes()].concat();
        let polys = r.polys()?;
        let fins = r.fp2_vec()?;
        if ell == 0 {
            if !polys.is_empty() || fins.len() != 4 {
                return Err(format!("gkr {}: invalid layer 0 shape", String::from_utf8_lossy(tag)));
            }
            let (c_p0, c_p1, c_q0, c_q1) = (fins[0], fins[1], fins[2], fins[3]);
            if c_p0.mul(c_q1).add(c_p1.mul(c_q0)) != v_p {
                return Err(format!("gkr {}: layer 0 P gate mismatch", String::from_utf8_lossy(tag)));
            }
            if c_q0.mul(c_q1) != v_q {
                return Err(format!("gkr {}: layer 0 Q gate mismatch", String::from_utf8_lossy(tag)));
            }
            tr.absorb_fp2s(&[ltag.as_slice(), b":l0fin"].concat(), &fins);
            let tau = tr.squeeze_fp2(&[ltag.as_slice(), b":tau"].concat());
            r_cur = vec![tau];
            let one_m_t = Fp2::ONE.sub(tau);
            v_p = one_m_t.mul(c_p0).add(tau.mul(c_p1));
            v_q = one_m_t.mul(c_q0).add(tau.mul(c_q1));
        } else {
            let lam = tr.squeeze_fp2(&[ltag.as_slice(), b":lam"].concat());
            if fins.len() != 5 {
                return Err(format!("gkr {}: layer {} fins len != 5", String::from_utf8_lossy(tag), ell));
            }
            let claimed_sum = v_p.add(lam.mul(v_q));
            let (x_star, exp_val) = verify_general_sumcheck(
                claimed_sum,
                &polys,
                &fins,
                3,
                ell,
                tr,
                &[ltag.as_slice(), b":sc"].concat(),
            )?;
            let (f_eq, c_p0, c_p1, c_q0, c_q1) = (fins[0], fins[1], fins[2], fins[3], fins[4]);
            let ver_eq = eval_eq_point(&r_cur, &x_star);
            if f_eq != ver_eq {
                return Err(format!("gkr {}: layer {} eq mismatch", String::from_utf8_lossy(tag), ell));
            }
            let p_gate = c_p0.mul(c_q1).add(c_p1.mul(c_q0));
            let q_gate = c_q0.mul(c_q1);
            if ver_eq.mul(p_gate.add(lam.mul(q_gate))) != exp_val {
                return Err(format!("gkr {}: layer {} gate identity mismatch", String::from_utf8_lossy(tag), ell));
            }
            let tau = tr.squeeze_fp2(&[ltag.as_slice(), b":tau"].concat());
            let mut nxt_r = Vec::with_capacity(ell + 1);
            nxt_r.push(tau);
            nxt_r.extend_from_slice(&x_star);
            r_cur = nxt_r;
            let one_m_t = Fp2::ONE.sub(tau);
            v_p = one_m_t.mul(c_p0).add(tau.mul(c_p1));
            v_q = one_m_t.mul(c_q0).add(tau.mul(c_q1));
        }
    }

    Ok((p_root, q_root, r_cur, v_p, v_q))
}

fn verify_gkr_logup(
    r: &mut Rdr,
    q_bits: usize,
    id_lut: &[i32],
    val_lut: Option<&[i32]>,
    alpha: Fp2,
    beta: Fp2,
    tr: &mut Ts02Transcript,
    tag: &[u8],
) -> Result<Vec<(&'static str, Vec<Fp2>, Fp2)>, String> {
    let t_bits = 16usize;
    let (pw_r, qw_r, r_w, vp_w, vq_w) = verify_rational_tree_gkr(r, q_bits, tr, &[tag, b":w"].concat())?;
    let (pt_r, qt_r, r_t, vp_t, vq_t) = verify_rational_tree_gkr(r, t_bits, tr, &[tag, b":t"].concat())?;
    let leaf_q_evals = r.fp2_vec()?;

    if pw_r.mul(qt_r) != pt_r.mul(qw_r) {
        return Err(format!("gkr_logup {}: rational sum cross-product mismatch", String::from_utf8_lossy(tag)));
    }
    if vp_w != Fp2::ONE {
        return Err(format!("gkr_logup {}: query leaf numerator != 1", String::from_utf8_lossy(tag)));
    }

    let tk_e = eval_vec_mle_i32(id_lut, &r_t);
    let ver_qt = if let Some(vl) = val_lut {
        let tv_e = eval_vec_mle_i32(vl, &r_t);
        beta.sub(tk_e.add(alpha.mul(tv_e)))
    } else {
        beta.sub(tk_e)
    };
    if vq_t != ver_qt {
        return Err(format!("gkr_logup {}: public table leaf denominator mismatch", String::from_utf8_lossy(tag)));
    }

    let mut main_c = Vec::new();
    if val_lut.is_none() {
        if !leaf_q_evals.is_empty() {
            return Err(format!("gkr_logup {}: unexpected 2D leaf evals", String::from_utf8_lossy(tag)));
        }
        main_c.push(("qk", r_w, beta.sub(vq_w)));
    } else {
        if leaf_q_evals.len() != 2 {
            return Err(format!("gkr_logup {}: expected 2 leaf query evals", String::from_utf8_lossy(tag)));
        }
        let (v_qk, v_qv) = (leaf_q_evals[0], leaf_q_evals[1]);
        if beta.sub(v_qk.add(alpha.mul(v_qv))) != vq_w {
            return Err(format!("gkr_logup {}: 2D query leaf denominator mismatch", String::from_utf8_lossy(tag)));
        }
        tr.absorb_fp2s(&[tag, b":qleaf"].concat(), &leaf_q_evals);
        main_c.push(("qk", r_w.clone(), v_qk));
        main_c.push(("qv", r_w, v_qv));
    }
    main_c.push(("m", r_t, vp_t));
    Ok(main_c)
}

// ---------- Public Verification Entry Point ----------

pub struct Ts03VerifyResult {
    pub accepted: bool,
    pub failed_check: Option<String>,
    pub model_weight_digest: String,
    pub weight_root: String,
    pub bundled_weight_bytes: usize,
    pub main_claims_verified: usize,
    pub inv_claims_verified: usize,
    pub weight_claims_verified: usize,
    pub prompt_len: usize,
    pub seq_tokens: Vec<i32>,
    pub gen_tokens: Vec<i32>,
    pub eval_fp: [u64; 2],
}

pub fn verify_ts03_bundle(data: &[u8], expected_weight_digest: &str) -> Ts03VerifyResult {
    verify_ts03_bundle_pinned(data, Some(expected_weight_digest), None, false)
}

pub fn verify_ts03_bundle_unpinned_insecure(data: &[u8]) -> Ts03VerifyResult {
    verify_ts03_bundle_pinned(data, None, None, true)
}

pub fn verify_ts03_bundle_with_digest(
    data: &[u8],
    expected_weight_digest: Option<&str>,
) -> Ts03VerifyResult {
    verify_ts03_bundle_pinned(data, expected_weight_digest, None, false)
}

pub fn verify_ts03_bundle_pinned(
    data: &[u8],
    expected_weight_digest: Option<&str>,
    expected_prompt_tokens: Option<&[i32]>,
    allow_unpinned: bool,
) -> Ts03VerifyResult {
    match verify_ts03_bundle_inner(data, expected_weight_digest, expected_prompt_tokens, allow_unpinned) {
        Ok(res) => res,
        Err(msg) => Ts03VerifyResult {
            accepted: false,
            failed_check: Some(msg),
            model_weight_digest: String::new(),
            weight_root: String::new(),
            bundled_weight_bytes: 0,
            main_claims_verified: 0,
            inv_claims_verified: 0,
            weight_claims_verified: 0,
            prompt_len: 0,
            seq_tokens: Vec::new(),
            gen_tokens: Vec::new(),
            eval_fp: [0, 0],
        },
    }
}

fn verify_ts03_bundle_inner(
    data: &[u8],
    expected_weight_digest: Option<&str>,
    expected_prompt_tokens: Option<&[i32]>,
    allow_unpinned: bool,
) -> Result<Ts03VerifyResult, String> {
    let mut r = Rdr::new(data);
    if r.take(8)? != MAGIC_TS03B {
        return Err("invalid TS03B magic header".into());
    }

    // 1. Parse compact 32-byte architecture header (0 bytes of model weights!)
    let n_layers = r.u32()? as usize;
    let d = r.u32()? as usize;
    let d_ffn = r.u32()? as usize;
    let h = r.u32()? as usize;
    let h_kv = r.u32()? as usize;
    let vocab = r.u32()? as usize;
    let rmp = r.u32()? as usize;
    let bias_mask = r.u32()?;

    if n_layers == 0 || n_layers > 256 || d < 2 || d_ffn < 2 || h == 0 || h > 128 || h_kv == 0 || vocab < 2 {
        return Err("invalid TS03 architecture dimensions".into());
    }
    if (bias_mask & !0x7f) != 0 {
        return Err("invalid TS03 bias_mask unused upper bits set".into());
    }
    if d % h != 0 || h % h_kv != 0 || rmp < 2 || !rmp.is_power_of_two() {
        return Err("invalid TS03 divisibility or rope_max_pos".into());
    }
    let hd = d / h;
    let d_kv = cmul(h_kv, hd)?;
    let gqa = h / h_kv;
    if hd < 2 || !hd.is_power_of_two() {
        return Err("invalid head_dim (must be power of two, hd >= 2)".into());
    }
    let inv_sqrt_hd_q14 = ((1.0 / (hd as f64).sqrt()) * 16384.0).round() as u64;

    let weight_root = r.bytes32()?;
    let proof_digest = r.bytes32()?;

    // Recompute model_weight_digest = SHA256("TS03-WEIGHT-COMMIT:" || arch_32B || weight_root)
    let mut dh = Sha256::new();
    dh.update(b"TS03-WEIGHT-COMMIT:");
    for &u in &[
        n_layers as u32,
        d as u32,
        d_ffn as u32,
        h as u32,
        h_kv as u32,
        vocab as u32,
        rmp as u32,
        bias_mask,
    ] {
        dh.update(&u.to_le_bytes());
    }
    dh.update(&weight_root);
    let computed_digest = dh.finalize();
    if computed_digest != proof_digest {
        return Err("weight_digest_self_mismatch".into());
    }
    let digest_hex = to_hex(&computed_digest);
    let wroot_hex = to_hex(&weight_root);
    match expected_weight_digest {
        Some(exp) if !exp.is_empty() => {
            if digest_hex != exp {
                return Err("expected_weight_digest_mismatch".into());
            }
        }
        _ => {
            if !allow_unpinned {
                return Err("expected_weight_digest_required".into());
            }
        }
    }

    // Build deterministic universal math LUTs and verify pinned SHA-256 digests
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

    // 2. Parse Proof Header & Init TS03 Transcript
    let prompt_len = r.u32()? as usize;
    let seq_tokens = r.i32_vec()?;
    let gen_tokens = r.i32_vec()?;
    let claimed_max = r.i32_vec()?;
    let s = seq_tokens.len();
    let sg = gen_tokens.len();
    let expected_s = prompt_len
        .checked_add(sg)
        .and_then(|x| x.checked_sub(1));
    if s < 2 || s > rmp || sg == 0 || prompt_len == 0 || claimed_max.len() != sg || expected_s != Some(s) {
        return Err("invalid token lengths".into());
    }
    for i in 0..(sg - 1) {
        if seq_tokens[prompt_len + i] != gen_tokens[i] {
            return Err("autoregressive_seq_gen_mismatch".into());
        }
    }
    if let Some(exp_p) = expected_prompt_tokens {
        if prompt_len != exp_p.len() || &seq_tokens[..prompt_len] != exp_p {
            return Err("expected_prompt_tokens_mismatch".into());
        }
    }
    let g0 = prompt_len - 1;
    for &t in &seq_tokens {
        if t < 0 || (t as usize) >= vocab {
            return Err("seq_token out of vocab bounds".into());
        }
    }
    for &t in &gen_tokens {
        if t < 0 || (t as usize) >= vocab {
            return Err("gen_token out of vocab bounds".into());
        }
    }

    let root_main = r.bytes32()?;

    let wgt_layout = build_weight_layout(n_layers, d, d_ffn, h, h_kv, vocab, rmp, bias_mask)?;
    let (main_layout, u16_inner, u16_bounds) = build_main_layout(n_layers, d, d_ffn, h, h_kv, vocab, s, sg)?;

    let s_p = checked_next_pow2(s)?;
    let sg_p = checked_next_pow2(sg)?;
    let d_p = checked_next_pow2(d)?;
    let dffn_p = checked_next_pow2(d_ffn)?;
    let v_p = checked_next_pow2(vocab)?;
    let h_p = checked_next_pow2(h)?;
    let hkv_p = checked_next_pow2(h_kv)?;
    let hd_p = checked_next_pow2(hd)?;
    let s_bits = s_p.trailing_zeros() as usize;
    let sg_bits = sg_p.trailing_zeros() as usize;
    let rmp_bits = rmp.trailing_zeros() as usize;
    let d_bits = d_p.trailing_zeros() as usize;
    let dffn_bits = dffn_p.trailing_zeros() as usize;
    let v_bits = v_p.trailing_zeros() as usize;
    let h_bits = h_p.trailing_zeros() as usize;
    let hkv_bits = hkv_p.trailing_zeros() as usize;
    let hd_bits = hd_p.trailing_zeros() as usize;

    let silu_q_len = checked_next_pow2(cmul(cmul(n_layers, s_p)?, dffn_p)?)?;
    let exp_q_len = checked_next_pow2(cmul(cmul(cmul(n_layers, h_p)?, s_p)?, s_p)?)?;

    let mut tr = Ts02Transcript::new(b"TOKENSCOPE-TS03-M2-BASEFOLD");
    tr.absorb_bytes(b"weight_digest", &computed_digest);
    tr.absorb_bytes(b"weight_root", &weight_root);
    tr.absorb_i32s(
        b"arch",
        &[
            n_layers as i32,
            d as i32,
            d_ffn as i32,
            h as i32,
            h_kv as i32,
            vocab as i32,
            rmp as i32,
            bias_mask as i32,
            s as i32,
            sg as i32,
            prompt_len as i32,
        ],
    );
    tr.absorb_i32s(b"seq_tokens", &seq_tokens);
    tr.absorb_i32s(b"gen_tokens", &gen_tokens);
    tr.absorb_i32s(b"claimed_max", &claimed_max);
    tr.absorb_bytes(b"root_main", &root_main);

    let alpha_u16 = tr.squeeze_fp2(b"lu:u16:a");
    let beta_u16 = tr.squeeze_fp2(b"lu:u16:b");
    let alpha_u16c = tr.squeeze_fp2(b"lu:u16c:a");
    let beta_u16c = tr.squeeze_fp2(b"lu:u16c:b");
    let alpha_silu = tr.squeeze_fp2(b"lu:silu:a");
    let beta_silu = tr.squeeze_fp2(b"lu:silu:b");
    let alpha_exp = tr.squeeze_fp2(b"lu:exp:a");
    let beta_exp = tr.squeeze_fp2(b"lu:exp:b");

    let mut main_claims: Vec<(Vec<Fp2>, Fp2)> = Vec::new();
    let mut weight_claims: Vec<(Vec<Fp2>, Fp2)> = Vec::new();

    macro_rules! add_main {
        ($nm:expr, $pt:expr, $v:expr) => {
            main_claims.push(main_layout.to_global($nm, $pt, $v)?);
        };
    }
    macro_rules! add_u16 {
        ($nm:expr, $pt:expr, $v:expr) => {{
            let (p_in, _) = u16_inner.to_global($nm, $pt, $v)?;
            main_claims.push(main_layout.to_global("U16_POOL", &p_in, $v)?);
        }};
    }
    macro_rules! add_wgt {
        ($nm:expr, $pt:expr, $v:expr) => {
            weight_claims.push(wgt_layout.to_global($nm, $pt, $v)?);
        };
    }

    // 3. Pre-committed embedding check
    let r_es = tr.squeeze_fp2_vec(b"emb:s", s_bits);
    let r_ed = tr.squeeze_fp2_vec(b"emb:d", d_bits);
    let emb_row_evals = r.fp2_vec()?;
    if emb_row_evals.len() != s {
        return Err("emb_row_evals len mismatch".into());
    }
    let eq_es = eq_table(&r_es, Some(s));
    let mut emb_eval = Fp2::ZERO;
    for s_i in 0..s {
        let rv = emb_row_evals[s_i];
        let mut pt_emb = r_ed.clone();
        pt_emb.extend(bool_pt(seq_tokens[s_i] as usize, v_bits));
        add_wgt!("embed_q14", &pt_emb, rv);
        emb_eval = emb_eval.add(eq_es[s_i].mul(rv));
    }
    let mut pt_res0 = r_ed;
    pt_res0.extend_from_slice(&r_es);
    add_main!("res_0", &pt_res0, emb_eval);
    tr.absorb_fp2s(b"emb:rows", &emb_row_evals);

    // Block verifiers
    let verify_aq = |r: &mut Rdr,
                     tr: &mut Ts02Transcript,
                     main_claims: &mut Vec<(Vec<Fp2>, Fp2)>,
                     pfx: &str,
                     inp_name: &str,
                     r_outer: usize,
                     r_inner: usize,
                     cols: usize|
     -> Result<(), String> {
        let r_op = checked_next_pow2(r_outer)?;
        let r_ip = checked_next_pow2(r_inner)?;
        let rp_a = cmul(r_op, r_ip)?;
        let cp_a = checked_next_pow2(cols)?;
        let r_b = rp_a.trailing_zeros() as usize;
        let c_b = cp_a.trailing_zeros() as usize;
        let tag = pfx.as_bytes();

        let aq_vals = r.fp2_vec()?;
        let aq_zc_p = r.polys()?;
        let aq_zc_f = r.fp2_vec()?;
        let sgn_zc_p = r.polys()?;
        let sgn_zc_f = r.fp2_vec()?;
        let imax_l = r.i32_vec()?;
        let hmax_l = r.i32_vec()?;
        let step_l = r.i32_vec()?;

        let r_aq = tr.squeeze_fp2_vec(&[tag, b":aq"].concat(), c_b + r_b);
        let r_row = &r_aq[c_b..];
        if aq_vals.len() != 17 {
            return Err(format!("{}: aq_vals len != 17", pfx));
        }
        let [v_xi, v_qr, v_sgn, v_abh, v_xo, v_sn, v_qpl, v_qph, v_qml, v_qmh, v_pl, v_ph, v_ml, v_mh, v_st, v_stm1l, v_stm1h]: [Fp2; 17] =
            aq_vals.as_slice().try_into().unwrap();
        if v_xi.add(Fp2(127, 0)) != v_xo {
            return Err(format!("{}: x_i8 offset mismatch", pfx));
        }
        if v_st.sub(Fp2::ONE) != v_stm1l.add(v_stm1h.mul(Fp2(65536, 0))) {
            return Err(format!("{}: step limb mismatch", pfx));
        }
        if v_sgn.add(v_sn.add(v_sn)) != Fp2::ONE {
            return Err(format!("{}: sgn/s_neg link mismatch", pfx));
        }
        if v_abh != v_pl.add(v_ph.mul(Fp2(65536, 0))) {
            return Err(format!("{}: abs_h bound mismatch", pfx));
        }
        if v_st.mul(Fp2(127, 0)).sub(v_abh) != v_ml.add(v_mh.mul(Fp2(65536, 0))) {
            return Err(format!("{}: |H| <= 127*step mismatch", pfx));
        }
        let two_qr = v_qr.add(v_qr);
        if v_st.sub(v_sn).add(two_qr) != v_qpl.add(v_qph.mul(Fp2(65536, 0)))
            || v_st.sub(Fp2::ONE).add(v_sn).sub(two_qr) != v_qml.add(v_qmh.mul(Fp2(65536, 0)))
        {
            return Err(format!("{}: tie-break qrem bound mismatch", pfx));
        }

        for (nm, v) in [
            ("x_i8", v_xi),
            ("qrem", v_qr),
            ("sgn", v_sgn),
            ("abs_h", v_abh),
        ] {
            main_claims.push(main_layout.to_global(&format!("{}:{}", pfx, nm), &r_aq, v)?);
        }
        for (nm, v) in [
            ("x_off", v_xo),
            ("s_neg", v_sn),
            ("qrem_p_lo", v_qpl),
            ("qrem_p_hi", v_qph),
            ("qrem_m_lo", v_qml),
            ("qrem_m_hi", v_qmh),
            ("ab_p_lo", v_pl),
            ("ab_p_hi", v_ph),
            ("ab_m_lo", v_ml),
            ("ab_m_hi", v_mh),
        ] {
            let (p_in, _) = u16_inner.to_global(&format!("{}:{}", pfx, nm), &r_aq, v)?;
            main_claims.push(main_layout.to_global("U16_POOL", &p_in, v)?);
        }
        main_claims.push(main_layout.to_global(&format!("{}:step", pfx), r_row, v_st)?);
        for (nm, v) in [("step_m1_lo", v_stm1l), ("step_m1_hi", v_stm1h)] {
            let (p_in, _) = u16_inner.to_global(&format!("{}:{}", pfx, nm), r_row, v)?;
            main_claims.push(main_layout.to_global("U16_POOL", &p_in, v)?);
        }
        tr.absorb_fp2s(&[tag, b":aq_v"].concat(), &aq_vals);

        let (r_aqz, fins_aq) = verify_deg3_bilin_zerocheck(
            &aq_zc_p,
            &aq_zc_f,
            c_b + r_b,
            P - 1,
            0,
            tr,
            &[tag, b":aqzc"].concat(),
        )?;
        main_claims.push(main_layout.to_global(&format!("{}:x_i8", pfx), &r_aqz, fins_aq[1])?);
        main_claims.push(main_layout.to_global(&format!("{}:step", pfx), &r_aqz[c_b..], fins_aq[2])?);
        main_claims.push(main_layout.to_global(&format!("{}:qrem", pfx), &r_aqz, fins_aq[3])?);
        main_claims.push(main_layout.to_global(inp_name, &r_aqz, fins_aq[4])?);

        let (r_sgz, fins_sg) = verify_deg3_bilin_zerocheck(
            &sgn_zc_p,
            &sgn_zc_f,
            c_b + r_b,
            0,
            0,
            tr,
            &[tag, b":sgnzc"].concat(),
        )?;
        main_claims.push(main_layout.to_global(&format!("{}:sgn", pfx), &r_sgz, fins_sg[1])?);
        main_claims.push(main_layout.to_global(inp_name, &r_sgz, fins_sg[2])?);
        main_claims.push(main_layout.to_global(&format!("{}:abs_h", pfx), &r_sgz, fins_sg[3])?);
        main_claims.push(main_layout.to_global(&format!("{}:abs_h", pfx), &r_sgz, fins_sg[4])?);

        let rows = r_outer * r_inner;
        if imax_l.len() != rows || hmax_l.len() != rows || step_l.len() != rows {
            return Err(format!("{}: minimal-step witness length mismatch", pfx));
        }
        for ro in 0..r_outer {
            for ri in 0..r_inner {
                let flat_i = ro * r_inner + ri;
                let r_idx = ro * r_ip + ri;
                let im = imax_l[flat_i];
                let hm = hmax_l[flat_i] as i64;
                let stv = step_l[flat_i] as i64;
                if im < 0 || (im as usize) >= cols {
                    return Err(format!("{}: imax out of bounds", pfx));
                }
                let exp_st = ((hm.abs() + 126) / 127).max(1);
                if stv != exp_st {
                    return Err(format!("{}: step minimality violated", pfx));
                }
                let mut pt_in = bool_pt(im as usize, c_b);
                pt_in.extend(bool_pt(r_idx, r_b));
                main_claims.push(main_layout.to_global(inp_name, &pt_in, Fp2::from_i64(hm))?);
                main_claims.push(main_layout.to_global(&format!("{}:step", pfx), &bool_pt(r_idx, r_b), Fp2::from_i64(stv))?);
            }
        }
        tr.absorb_i32s(&[tag, b":imax"].concat(), &imax_l);
        tr.absorb_i32s(&[tag, b":hmax"].concat(), &hmax_l);
        tr.absorb_i32s(&[tag, b":step"].concat(), &step_l);
        Ok(())
    };

    let verify_lin = |r: &mut Rdr,
                      tr: &mut Ts02Transcript,
                      main_claims: &mut Vec<(Vec<Fp2>, Fp2)>,
                      weight_claims: &mut Vec<(Vec<Fp2>, Fp2)>,
                      pfx: &str,
                      n_out: usize,
                      k_in: usize,
                      has_bias: bool,
                      inp_name: &str,
                      share_from: Option<&str>|
     -> Result<(), String> {
        let np = checked_next_pow2(n_out)?;
        let kp = checked_next_pow2(k_in)?;
        let n_b = np.trailing_zeros() as usize;
        let k_b = kp.trailing_zeros() as usize;
        let in_pfx = share_from.unwrap_or(pfx);
        let tag = pfx.as_bytes();

        let claimed_y = r.fp2()?;
        let mm_polys = r.polys()?;
        let v_x = r.fp2()?;
        let v_w = r.fp2()?;
        let sb_polys = r.polys()?;
        let sb_fins = r.fp2_vec()?;
        let rc_vals = r.fp2_vec()?;
        let has_aq = r.u8()?;

        // Matmul sumcheck (NO local weight evaluation; opens W against weight_root!)
        let mm_tag = [tag, b":mm"].concat();
        let r_row = tr.squeeze_fp2_vec(&[mm_tag.as_slice(), b":r_row"].concat(), s_bits);
        let r_col = tr.squeeze_fp2_vec(&[mm_tag.as_slice(), b":r_col"].concat(), n_b);
        let (r_k, exp_mm) = verify_general_sumcheck(claimed_y, &mm_polys, &[v_x, v_w], 2, k_b, tr, &[mm_tag.as_slice(), b":sc"].concat())?;
        if v_x.mul(v_w) != exp_mm {
            return Err(format!("{}: matmul product mismatch", pfx));
        }
        let mut y_pt = r_col.clone();
        y_pt.extend_from_slice(&r_row);
        let mut x_pt = r_k.clone();
        x_pt.extend_from_slice(&r_row);
        let mut w_pt = r_k;
        w_pt.extend_from_slice(&r_col);
        main_claims.push(main_layout.to_global(&format!("{}:y_i32", pfx), &y_pt, claimed_y)?);
        main_claims.push(main_layout.to_global(&format!("{}:x_i8", in_pfx), &x_pt, v_x)?);
        weight_claims.push(wgt_layout.to_global(&format!("{}:w", pfx), &w_pt, v_w)?);

        // Scale-bind zerocheck (opens mw and optional b against weight_root!)
        let sb_tag = [tag, b":sb"].concat();
        let rz_n = tr.squeeze_fp2_vec(&[sb_tag.as_slice(), b":rz_n"].concat(), n_b);
        let rz_s = tr.squeeze_fp2_vec(&[sb_tag.as_slice(), b":rz_s"].concat(), s_bits);
        let mut rz = rz_n;
        rz.extend_from_slice(&rz_s);
        if sb_fins.len() != 8 {
            return Err(format!("{}: sb fins len != 8", pfx));
        }
        let (r_pt, exp_sb) = verify_general_sumcheck(Fp2::ZERO, &sb_polys, &sb_fins, 4, n_b + s_bits, tr, &[sb_tag.as_slice(), b":zc"].concat())?;
        let ver_eq = eval_eq_point(&rz, &r_pt);
        if sb_fins[0] != ver_eq {
            return Err(format!("{}: sb eq mismatch", pfx));
        }
        if !has_bias && sb_fins[7] != Fp2::ZERO {
            return Err(format!("{}: nonzero bias on bias-free projection", pfx));
        }
        let lhs = sb_fins[1]
            .sub(sb_fins[7])
            .mul(Fp2(1u64 << 22, 0))
            .add(sb_fins[3].mul(Fp2(65536, 0)))
            .add(sb_fins[4]);
        let rhs = sb_fins[2].mul(sb_fins[5]).mul(sb_fins[6]).add(Fp2(1u64 << 21, 0));
        if ver_eq.mul(lhs.sub(rhs)) != exp_sb {
            return Err(format!("{}: scale-bind algebraic identity mismatch", pfx));
        }
        let r_n = &r_pt[..n_b];
        let r_s = &r_pt[n_b..];
        main_claims.push(main_layout.to_global(&format!("{}:y_q14", pfx), &r_pt, sb_fins[1])?);
        main_claims.push(main_layout.to_global(&format!("{}:y_i32", pfx), &r_pt, sb_fins[2])?);
        for (nm, v) in [("r_hi", sb_fins[3]), ("r_lo", sb_fins[4])] {
            let (p_in, _) = u16_inner.to_global(&format!("{}:{}", pfx, nm), &r_pt, v)?;
            main_claims.push(main_layout.to_global("U16_POOL", &p_in, v)?);
        }
        main_claims.push(main_layout.to_global(&format!("{}:step", in_pfx), r_s, sb_fins[5])?);
        weight_claims.push(wgt_layout.to_global(&format!("{}:mw", pfx), r_n, sb_fins[6])?);
        if has_bias {
            let sum_s = eval_lt_const(r_s, s);
            let inv_s = sum_s.inv().ok_or_else(|| format!("{}: zero valid_s factor", pfx))?;
            let v_b = sb_fins[7].mul(inv_s);
            weight_claims.push(wgt_layout.to_global(&format!("{}:b", pfx), r_n, v_b)?);
        }

        let r_rc = tr.squeeze_fp2_vec(&[tag, b":rc"].concat(), n_b + s_bits);
        if rc_vals.len() != 3 {
            return Err(format!("{}: rc_vals len != 3", pfx));
        }
        let [v_yq, v_yh, v_yl]: [Fp2; 3] = rc_vals.as_slice().try_into().unwrap();
        if v_yq.add(Fp2(Y_Q14_OFFSET, 0)) != v_yh.mul(Fp2(65536, 0)).add(v_yl) {
            return Err(format!("{}: y_q14 limb decomposition mismatch", pfx));
        }
        main_claims.push(main_layout.to_global(&format!("{}:y_q14", pfx), &r_rc, v_yq)?);
        for (nm, v) in [("y_hi", v_yh), ("y_lo", v_yl)] {
            let (p_in, _) = u16_inner.to_global(&format!("{}:{}", pfx, nm), &r_rc, v)?;
            main_claims.push(main_layout.to_global("U16_POOL", &p_in, v)?);
        }
        tr.absorb_fp2s(&[tag, b":rc_v"].concat(), &rc_vals);

        if share_from.is_none() {
            if has_aq != 1 {
                return Err(format!("{}: missing aq block", pfx));
            }
            verify_aq(r, tr, main_claims, pfx, inp_name, s, 1, k_in)?;
        } else if has_aq != 0 {
            return Err(format!("{}: unexpected aq block", pfx));
        }
        Ok(())
    };

    let verify_rmsnorm = |r: &mut Rdr,
                          tr: &mut Ts02Transcript,
                          main_claims: &mut Vec<(Vec<Fp2>, Fp2)>,
                          weight_claims: &mut Vec<(Vec<Fp2>, Fp2)>,
                          pfx: &str,
                          res_name: &str,
                          gamma_wgt_name: &str|
     -> Result<(), String> {
        let tag = pfx.as_bytes();
        let sh_vals = r.fp2_vec()?;
        let sq_sum = r.fp2()?;
        let sq_polys = r.polys()?;
        let sq_fins = r.fp2_vec()?;
        let sum_sq_l = r.i64_vec()?;
        let inv_rms_l = r.i64_vec()?;
        let zc_n_p = r.polys()?;
        let zc_n_f = r.fp2_vec()?;
        let zc_g_p = r.polys()?;
        let zc_g_f = r.fp2_vec()?;
        let rc_vals = r.fp2_vec()?;

        let r_sh = tr.squeeze_fp2_vec(&[tag, b":sh"].concat(), d_bits + s_bits);
        if sh_vals.len() != 5 {
            return Err(format!("{}: sh_vals len != 5", pfx));
        }
        let [v_res, v_hq12, v_rq12, v_hlo, v_hhi]: [Fp2; 5] =
            sh_vals.as_slice().try_into().unwrap();
        if v_hq12.mul(Fp2(4, 0)).add(v_rq12) != v_res {
            return Err(format!("{}: h_q12 shift mismatch", pfx));
        }
        if v_hq12.add(Fp2(1u64 << 30, 0)) != v_hlo.add(v_hhi.mul(Fp2(65536, 0))) {
            return Err(format!("{}: h_q12 range bound mismatch", pfx));
        }
        main_claims.push(main_layout.to_global(res_name, &r_sh, v_res)?);
        main_claims.push(main_layout.to_global(&format!("{}:h_q12", pfx), &r_sh, v_hq12)?);
        for (nm, v) in [
            ("r_q12", v_rq12),
            ("h_q12_lo", v_hlo),
            ("h_q12_hi", v_hhi),
        ] {
            let (p_in, _) = u16_inner.to_global(&format!("{}:{}", pfx, nm), &r_sh, v)?;
            main_claims.push(main_layout.to_global("U16_POOL", &p_in, v)?);
        }
        tr.absorb_fp2s(&[tag, b":sh_v"].concat(), &sh_vals);

        let r_ss = tr.squeeze_fp2_vec(&[tag, b":ss"].concat(), s_bits);
        if sq_fins.len() != 2 {
            return Err(format!("{}: sq_fins len != 2", pfx));
        }
        let (r_sqpt, exp_sq) = verify_general_sumcheck(sq_sum, &sq_polys, &sq_fins, 3, d_bits + s_bits, tr, &[tag, b":sq"].concat())?;
        let ver_eq_ss = eval_eq_point(&r_ss, &r_sqpt[d_bits..]);
        if sq_fins[0] != ver_eq_ss || ver_eq_ss.mul(sq_fins[1].sq()) != exp_sq {
            return Err(format!("{}: sum_sq sumcheck mismatch", pfx));
        }
        main_claims.push(main_layout.to_global(&format!("{}:sum_sq", pfx), &r_ss, sq_sum)?);
        main_claims.push(main_layout.to_global(&format!("{}:h_q12", pfx), &r_sqpt, sq_fins[1])?);

        if sum_sq_l.len() != s || inv_rms_l.len() != s {
            return Err(format!("{}: invalid sum_sq/inv_rms lengths", pfx));
        }
        let mut ssq_u64 = Vec::with_capacity(s);
        let mut inv_u64 = Vec::with_capacity(s);
        for s_i in 0..s {
            let ssq = sum_sq_l[s_i];
            if ssq < 0 || (ssq as u64) >= P {
                return Err(format!("{}: sum_sq out of range", pfx));
            }
            let exp_inv = expected_inv_rms_from_sum_sq(ssq, d, &luts.inv_rms_q14);
            if inv_rms_l[s_i] != exp_inv {
                return Err(format!("{}: inv_rms LUT mismatch", pfx));
            }
            main_claims.push(main_layout.to_global(&format!("{}:sum_sq", pfx), &bool_pt(s_i, s_bits), Fp2::from_i64(ssq))?);
            main_claims.push(main_layout.to_global(&format!("{}:inv_rms", pfx), &bool_pt(s_i, s_bits), Fp2::from_i64(exp_inv))?);
            ssq_u64.push((ssq as u64) % P);
            inv_u64.push((exp_inv as u64) % P);
        }
        tr.absorb_u64s(&[tag, b":ssq_i"].concat(), &ssq_u64);
        tr.absorb_u64s(&[tag, b":inv_i"].concat(), &inv_u64);

        let (r1, f1) = verify_deg3_bilin_zerocheck(&zc_n_p, &zc_n_f, d_bits + s_bits, 16384, 8192, tr, &[tag, b":rn"].concat())?;
        main_claims.push(main_layout.to_global(res_name, &r1, f1[1])?);
        main_claims.push(main_layout.to_global(&format!("{}:inv_rms", pfx), &r1[d_bits..], f1[2])?);
        main_claims.push(main_layout.to_global(&format!("{}:normed", pfx), &r1, f1[3])?);
        let (p_in, _) = u16_inner.to_global(&format!("{}:rem_n", pfx), &r1, f1[4])?;
        main_claims.push(main_layout.to_global("U16_POOL", &p_in, f1[4])?);

        let (r2, f2) = verify_deg3_bilin_zerocheck(&zc_g_p, &zc_g_f, d_bits + s_bits, 16384, 8192, tr, &[tag, b":rg"].concat())?;
        main_claims.push(main_layout.to_global(&format!("{}:normed", pfx), &r2, f2[1])?);
        weight_claims.push(wgt_layout.to_global(gamma_wgt_name, &r2[..d_bits], f2[2])?);
        main_claims.push(main_layout.to_global(&format!("{}:out_q14", pfx), &r2, f2[3])?);
        let (p_in2, _) = u16_inner.to_global(&format!("{}:rem_g", pfx), &r2, f2[4])?;
        main_claims.push(main_layout.to_global("U16_POOL", &p_in2, f2[4])?);

        let r_c = tr.squeeze_fp2_vec(&[tag, b":rc"].concat(), d_bits + s_bits);
        if rc_vals.len() != 3 {
            return Err(format!("{}: rc_vals len != 3", pfx));
        }
        let [v_nm, v_nlo, v_nhi]: [Fp2; 3] = rc_vals.as_slice().try_into().unwrap();
        if v_nm.add(Fp2(1u64 << 30, 0)) != v_nlo.add(v_nhi.mul(Fp2(65536, 0))) {
            return Err(format!("{}: rmsnorm normed bound mismatch", pfx));
        }
        main_claims.push(main_layout.to_global(&format!("{}:normed", pfx), &r_c, v_nm)?);
        for (nm, v) in [("n_lo", v_nlo), ("n_hi", v_nhi)] {
            let (pi, _) = u16_inner.to_global(&format!("{}:{}", pfx, nm), &r_c, v)?;
            main_claims.push(main_layout.to_global("U16_POOL", &pi, v)?);
        }
        tr.absorb_fp2s(&[tag, b":rc_v"].concat(), &rc_vals);
        Ok(())
    };

    let verify_rope = |r: &mut Rdr,
                       tr: &mut Ts02Transcript,
                       main_claims: &mut Vec<(Vec<Fp2>, Fp2)>,
                       weight_claims: &mut Vec<(Vec<Fp2>, Fp2)>,
                       pfx: &str,
                       src_name: &str,
                       n_heads: usize|
     -> Result<(), String> {
        let nh_p = checked_next_pow2(n_heads)?;
        let nh_b = nh_p.trailing_zeros() as usize;
        let tot_b = hd_bits + nh_b + s_bits;
        let tag = pfx.as_bytes();

        let swp_v = r.fp2_vec()?;
        let zc_p = r.polys()?;
        let zc_f = r.fp2_vec()?;
        let cos_eval = r.fp2()?;
        let sin_eval = r.fp2()?;

        let r_swp = tr.squeeze_fp2_vec(&[tag, b":swp"].concat(), tot_b);
        if swp_v.len() != 3 {
            return Err(format!("{}: swp_v len != 3", pfx));
        }
        let b_hi = hd_bits - 1;
        let r_bh = r_swp[b_hi];
        let mut pt_src0 = r_swp.clone();
        pt_src0[b_hi] = Fp2::ZERO;
        let mut pt_src1 = r_swp.clone();
        pt_src1[b_hi] = Fp2::ONE;
        let exp_swp = Fp2::ONE.sub(r_bh).mul(swp_v[2].neg()).add(r_bh.mul(swp_v[1]));
        if swp_v[0] != exp_swp {
            return Err(format!("{}: half-swap identity mismatch", pfx));
        }
        main_claims.push(main_layout.to_global(&format!("{}:swap", pfx), &r_swp, swp_v[0])?);
        main_claims.push(main_layout.to_global(src_name, &pt_src0, swp_v[1])?);
        main_claims.push(main_layout.to_global(src_name, &pt_src1, swp_v[2])?);
        tr.absorb_fp2s(&[tag, b":swp_v"].concat(), &swp_v);

        let rz = tr.squeeze_fp2_vec(&[tag, b":rz"].concat(), tot_b);
        if zc_f.len() != 7 {
            return Err(format!("{}: zc_f len != 7", pfx));
        }
        let (r_pt, exp_z) = verify_general_sumcheck(Fp2::ZERO, &zc_p, &zc_f, 3, tot_b, tr, &[tag, b":zc"].concat())?;
        let ver_eq = eval_eq_point(&rz, &r_pt);
        if zc_f[0] != ver_eq {
            return Err(format!("{}: rope eq mismatch", pfx));
        }
        let r_d = &r_pt[..hd_bits];
        let r_nh = &r_pt[hd_bits..hd_bits + nh_b];
        let r_s = &r_pt[hd_bits + nh_b..];
        let sum_nh = eval_lt_const(r_nh, n_heads);
        if zc_f[5] != sum_nh.mul(cos_eval) || zc_f[6] != sum_nh.mul(sin_eval) {
            return Err(format!("{}: pre-committed RoPE cos/sin binding mismatch", pfx));
        }
        let lhs = zc_f[3].mul(Fp2(16384, 0)).add(zc_f[4]);
        let rhs = zc_f[1].mul(zc_f[5]).add(zc_f[2].mul(zc_f[6])).add(Fp2(8192, 0));
        if ver_eq.mul(lhs.sub(rhs)) != exp_z {
            return Err(format!("{}: rope identity mismatch", pfx));
        }
        main_claims.push(main_layout.to_global(src_name, &r_pt, zc_f[1])?);
        main_claims.push(main_layout.to_global(&format!("{}:swap", pfx), &r_pt, zc_f[2])?);
        main_claims.push(main_layout.to_global(&format!("{}:rot", pfx), &r_pt, zc_f[3])?);
        let (pi, _) = u16_inner.to_global(&format!("{}:rem", pfx), &r_pt, zc_f[4])?;
        main_claims.push(main_layout.to_global("U16_POOL", &pi, zc_f[4])?);

        let mut pt_cs = Vec::with_capacity(hd_bits + rmp_bits);
        pt_cs.extend_from_slice(r_d);
        pt_cs.extend_from_slice(r_s);
        for _ in 0..(rmp_bits - s_bits) {
            pt_cs.push(Fp2::ZERO);
        }
        weight_claims.push(wgt_layout.to_global("cos_q14", &pt_cs, cos_eval)?);
        weight_claims.push(wgt_layout.to_global("sin_q14", &pt_cs, sin_eval)?);
        tr.absorb_fp2s(&[tag, b":cs_v"].concat(), &[cos_eval, sin_eval]);
        Ok(())
    };

    // 4. Verify all L layers
    for l in 0..n_layers {
        let ltag = format!("L{}", l);
        let ltag_b = ltag.as_bytes();

        verify_rmsnorm(&mut r, &mut tr, &mut main_claims, &mut weight_claims, &format!("L{}:in_norm", l), &format!("res_{}", l), &format!("L{}:in_ln_gamma", l))?;
        verify_lin(&mut r, &mut tr, &mut main_claims, &mut weight_claims, &format!("L{}:q_proj", l), d, d, ((bias_mask >> 0) & 1) != 0, &format!("L{}:in_norm:out_q14", l), None)?;
        verify_lin(&mut r, &mut tr, &mut main_claims, &mut weight_claims, &format!("L{}:k_proj", l), d_kv, d, ((bias_mask >> 1) & 1) != 0, &format!("L{}:in_norm:out_q14", l), Some(&format!("L{}:q_proj", l)))?;
        verify_lin(&mut r, &mut tr, &mut main_claims, &mut weight_claims, &format!("L{}:v_proj", l), d_kv, d, ((bias_mask >> 2) & 1) != 0, &format!("L{}:in_norm:out_q14", l), Some(&format!("L{}:q_proj", l)))?;
        verify_rope(&mut r, &mut tr, &mut main_claims, &mut weight_claims, &format!("L{}:q_rope", l), &format!("L{}:q_proj:y_q14", l), h)?;
        verify_rope(&mut r, &mut tr, &mut main_claims, &mut weight_claims, &format!("L{}:k_rope", l), &format!("L{}:k_proj:y_q14", l), h_kv)?;

        // Attention block
        {
            let atag = format!("L{}:attn", l);
            let atag_b = atag.as_bytes();
            verify_aq(&mut r, &mut tr, &mut main_claims, &format!("L{}:qaq", l), &format!("L{}:q_rope:rot", l), s, h, hd)?;
            verify_aq(&mut r, &mut tr, &mut main_claims, &format!("L{}:kaq", l), &format!("L{}:k_rope:rot", l), s, h_kv, hd)?;

            let qk_sum = r.fp2()?;
            let qk_polys = r.polys()?;
            let qk_fins = r.fp2_vec()?;
            let qk_q_heads = r.fp2_vec()?;
            let sc1_polys = r.polys()?;
            let sc1_fins = r.fp2_vec()?;
            let sc1_kst_kv = r.fp2_vec()?;
            let sc2_v = r.fp2_vec()?;
            let cm_polys = r.polys()?;
            let cm_fins = r.fp2_vec()?;
            let k_am_list = r.i32_vec()?;
            let ms_list = r.i32_vec()?;
            let den_sum = r.fp2()?;
            let den_polys = r.polys()?;
            let v_ew_den = r.fp2()?;
            let pv_sum = r.fp2()?;
            let pv_polys = r.polys()?;
            let pv_fins = r.fp2_vec()?;
            let pv_p_heads = r.fp2_vec()?;
            let div_zc_p = r.polys()?;
            let div_zc_f = r.fp2_vec()?;
            let sgn_a_p = r.polys()?;
            let sgn_a_f = r.fp2_vec()?;
            let rb_vals = r.fp2_vec()?;

            let r_sk = tr.squeeze_fp2_vec(&[atag_b, b":qk:sk"].concat(), s_bits);
            let r_sq = tr.squeeze_fp2_vec(&[atag_b, b":qk:sq"].concat(), s_bits);
            let r_h = tr.squeeze_fp2_vec(&[atag_b, b":qk:h"].concat(), h_bits);
            if qk_fins.len() != 2 {
                return Err(format!("L{}: qk_fins len != 2", l));
            }
            let (r_qkd, exp_qk) = verify_general_sumcheck(qk_sum, &qk_polys, &qk_fins, 2, hd_bits + hkv_bits, &mut tr, &[atag_b, b":qk"].concat())?;
            if qk_fins[0].mul(qk_fins[1]) != exp_qk {
                return Err(format!("L{}: qk sumcheck product mismatch", l));
            }
            let r_d_qk = &r_qkd[..hd_bits];
            let r_kvh_qk = &r_qkd[hd_bits..];
            let mut pt_qk = r_sk.clone();
            pt_qk.extend_from_slice(&r_sq);
            pt_qk.extend_from_slice(&r_h);
            add_main!(&format!("L{}:qk_i32", l), &pt_qk, qk_sum);
            let mut pt_k = r_d_qk.to_vec();
            pt_k.extend_from_slice(r_kvh_qk);
            pt_k.extend_from_slice(&r_sk);
            add_main!(&format!("L{}:kaq:x_i8", l), &pt_k, qk_fins[1]);

            if qk_q_heads.len() != h {
                return Err(format!("L{}: qk_q_heads len != H", l));
            }
            let eq_h_v = eq_table(&r_h, Some(h));
            let eq_kvh_v = eq_table(r_kvh_qk, Some(h_kv));
            let mut acc_qgrp = Fp2::ZERO;
            for hh in 0..h {
                let kvh = hh / gqa;
                let w_h = eq_h_v[hh].mul(eq_kvh_v[kvh]);
                acc_qgrp = acc_qgrp.add(w_h.mul(qk_q_heads[hh]));
                let mut pt_qh = r_d_qk.to_vec();
                pt_qh.extend(bool_pt(hh, h_bits));
                pt_qh.extend_from_slice(&r_sq);
                add_main!(&format!("L{}:qaq:x_i8", l), &pt_qh, qk_q_heads[hh]);
            }
            if acc_qgrp != qk_fins[0] {
                return Err(format!("L{}: qk grouped Q head binding mismatch", l));
            }
            tr.absorb_fp2s(&[atag_b, b":qk:qh"].concat(), &qk_q_heads);

            let tot_hss = h_bits + 2 * s_bits;
            let rz_s1 = tr.squeeze_fp2_vec(&[atag_b, b":sc1:rz"].concat(), tot_hss);
            if sc1_fins.len() != 6 {
                return Err(format!("L{}: sc1_fins len != 6", l));
            }
            let (r_s1, exp_s1) = verify_general_sumcheck(Fp2::ZERO, &sc1_polys, &sc1_fins, 4, tot_hss, &mut tr, &[atag_b, b":sc1"].concat())?;
            let ver_eq_s1 = eval_eq_point(&rz_s1, &r_s1);
            if sc1_fins[0] != ver_eq_s1 {
                return Err(format!("L{}: sc1 eq mismatch", l));
            }
            let lhs_s1 = sc1_fins[1].mul(Fp2(65536, 0)).add(sc1_fins[2]);
            let rhs_s1 = sc1_fins[3].mul(sc1_fins[4]).mul(sc1_fins[5]);
            if ver_eq_s1.mul(lhs_s1.sub(rhs_s1)) != exp_s1 {
                return Err(format!("L{}: sc1 identity mismatch", l));
            }
            let r_s1_sk = &r_s1[..s_bits];
            let r_s1_sq = &r_s1[s_bits..2 * s_bits];
            let r_s1_h = &r_s1[2 * s_bits..];
            add_main!(&format!("L{}:t1", l), &r_s1, sc1_fins[1]);
            add_u16!(&format!("L{}:rem_t1", l), &r_s1, sc1_fins[2]);
            add_main!(&format!("L{}:qk_i32", l), &r_s1, sc1_fins[3]);
            let mut pt_qst = r_s1_h.to_vec();
            pt_qst.extend_from_slice(r_s1_sq);
            add_main!(&format!("L{}:qaq:step", l), &pt_qst, sc1_fins[4]);

            if sc1_kst_kv.len() != h_kv {
                return Err(format!("L{}: sc1_kst_kv len != H_kv", l));
            }
            let eq_s1_h = eq_table(r_s1_h, Some(h));
            let mut acc_kst = Fp2::ZERO;
            for kvh in 0..h_kv {
                let mut w_grp = Fp2::ZERO;
                for g in 0..gqa {
                    w_grp = w_grp.add(eq_s1_h[kvh * gqa + g]);
                }
                acc_kst = acc_kst.add(w_grp.mul(sc1_kst_kv[kvh]));
                let mut pt_kvh = bool_pt(kvh, hkv_bits);
                pt_kvh.extend_from_slice(r_s1_sk);
                add_main!(&format!("L{}:kaq:step", l), &pt_kvh, sc1_kst_kv[kvh]);
            }
            if acc_kst != sc1_fins[5] {
                return Err(format!("L{}: sc1 GQA k_step binding mismatch", l));
            }
            tr.absorb_fp2s(&[atag_b, b":sc1:kvh"].concat(), &sc1_kst_kv);

            let r_sc2 = tr.squeeze_fp2_vec(&[atag_b, b":sc2"].concat(), tot_hss);
            if sc2_v.len() != 7 {
                return Err(format!("L{}: sc2_v len != 7", l));
            }
            let [v_t1, v_sc, v_rsc, v_tlo, v_thi, v_slo, v_shi]: [Fp2; 7] =
                sc2_v.as_slice().try_into().unwrap();
            if v_t1.add(Fp2(1u64 << 30, 0)) != v_tlo.add(v_thi.mul(Fp2(65536, 0))) {
                return Err(format!("L{}: t1 range mismatch", l));
            }
            if v_sc.add(Fp2(1u64 << 30, 0)) != v_slo.add(v_shi.mul(Fp2(65536, 0))) {
                return Err(format!("L{}: score range mismatch", l));
            }
            if v_sc.mul(Fp2(16384, 0)).add(v_rsc) != v_t1.mul(Fp2(inv_sqrt_hd_q14, 0)) {
                return Err(format!("L{}: score scaling mismatch", l));
            }
            add_main!(&format!("L{}:t1", l), &r_sc2, v_t1);
            add_main!(&format!("L{}:score", l), &r_sc2, v_sc);
            for (nm, v) in [
                ("rem_sc", v_rsc),
                ("t1_lo", v_tlo), ("t1_hi", v_thi),
                ("sc_lo", v_slo), ("sc_hi", v_shi),
            ] {
                add_u16!(&format!("L{}:{}", l, nm), &r_sc2, v);
            }
            tr.absorb_fp2s(&[atag_b, b":sc2_v"].concat(), &sc2_v);

            let rz_cm = tr.squeeze_fp2_vec(&[atag_b, b":cm:rz"].concat(), tot_hss);
            let b1 = tr.squeeze_fp2(&[atag_b, b":cm:beta"].concat());
            let b2 = b1.mul(b1);
            let b3 = b2.mul(b1);
            if cm_fins.len() != 10 {
                return Err(format!("L{}: cm_fins len != 10", l));
            }
            let (r_cm, exp_cm) = verify_general_sumcheck(Fp2::ZERO, &cm_polys, &cm_fins, 3, tot_hss, &mut tr, &[atag_b, b":cm"].concat())?;
            let ver_eq_cm = eval_eq_point(&rz_cm, &r_cm);
            let ver_mask = eval_causal_mask_mle(&r_cm, s_bits, s, h);
            if cm_fins[0] != ver_eq_cm || cm_fins[1] != ver_mask {
                return Err(format!("L{}: causal mask opening mismatch", l));
            }
            let ov = cm_fins[6].add(cm_fins[7].mul(Fp2(65536, 0)));
            let e1 = ver_mask.mul(cm_fins[2].sub(cm_fins[3])).sub(cm_fins[4].add(ov));
            let e2 = ver_mask.mul(cm_fins[8]).sub(cm_fins[9]);
            let e3 = cm_fins[5].mul(Fp2(65535, 0).sub(cm_fins[4]));
            let e4 = Fp2::ONE.sub(cm_fins[5]).mul(ov);
            let comb_cm = e1.add(b1.mul(e2)).add(b2.mul(e3)).add(b3.mul(e4));
            if ver_eq_cm.mul(comb_cm) != exp_cm {
                return Err(format!("L{}: causal softmax clamp identity mismatch", l));
            }
            add_main!(&format!("L{}:max_s", l), &r_cm[s_bits..], cm_fins[2]);
            add_main!(&format!("L{}:score", l), &r_cm, cm_fins[3]);
            add_u16!(&format!("L{}:exp_diff", l), &r_cm, cm_fins[4]);
            add_u16!(&format!("L{}:ed_clamped", l), &r_cm, cm_fins[5]);
            add_u16!(&format!("L{}:ed_ov_lo", l), &r_cm, cm_fins[6]);
            add_u16!(&format!("L{}:ed_ov_hi", l), &r_cm, cm_fins[7]);
            add_main!(&format!("L{}:exp_w_raw", l), &r_cm, cm_fins[8]);
            add_main!(&format!("L{}:exp_w", l), &r_cm, cm_fins[9]);

            if k_am_list.len() != h * s || ms_list.len() != h * s {
                return Err(format!("L{}: invalid k_am/ms_l lengths", l));
            }
            let mut idx_m = 0usize;
            for h_i in 0..h {
                for sq_i in 0..s {
                    let k_star = k_am_list[idx_m];
                    let ms_v = ms_list[idx_m] as i64;
                    idx_m += 1;
                    if k_star < 0 || (k_star as usize) > sq_i {
                        return Err(format!("L{}: causal k_star out of bounds", l));
                    }
                    if ms_v < -SCORE_OFFSET || ms_v >= SCORE_OFFSET {
                        return Err(format!("L{}: max_s out of range", l));
                    }
                    let mut pt_sc = bool_pt(k_star as usize, s_bits);
                    pt_sc.extend(bool_pt(sq_i, s_bits));
                    pt_sc.extend(bool_pt(h_i, h_bits));
                    add_main!(&format!("L{}:score", l), &pt_sc, Fp2::from_i64(ms_v));
                    let mut pt_ms = bool_pt(sq_i, s_bits);
                    pt_ms.extend(bool_pt(h_i, h_bits));
                    add_main!(&format!("L{}:max_s", l), &pt_ms, Fp2::from_i64(ms_v));
                }
            }
            tr.absorb_i32s(&[atag_b, b":k_am"].concat(), &k_am_list);
            tr.absorb_i32s(&[atag_b, b":ms_l"].concat(), &ms_list);

            let r_dsq = tr.squeeze_fp2_vec(&[atag_b, b":den:sq"].concat(), s_bits);
            let r_dh = tr.squeeze_fp2_vec(&[atag_b, b":den:h"].concat(), h_bits);
            let (r_dsk, exp_den) = verify_general_sumcheck(den_sum, &den_polys, &[v_ew_den], 1, s_bits, &mut tr, &[atag_b, b":den"].concat())?;
            if v_ew_den != exp_den {
                return Err(format!("L{}: denom sumcheck mismatch", l));
            }
            let den_pad = Fp2::ONE.sub(eval_lt_const(&r_dh, h).mul(eval_lt_const(&r_dsq, s)));
            let mut pt_den = r_dsq.clone();
            pt_den.extend_from_slice(&r_dh);
            add_main!(&format!("L{}:denom", l), &pt_den, den_sum.add(den_pad));
            let mut pt_ew = r_dsk;
            pt_ew.extend_from_slice(&r_dsq);
            pt_ew.extend_from_slice(&r_dh);
            add_main!(&format!("L{}:exp_w", l), &pt_ew, v_ew_den);

            let r_vd = tr.squeeze_fp2_vec(&[atag_b, b":pv:d"].concat(), hd_bits);
            let r_vsq = tr.squeeze_fp2_vec(&[atag_b, b":pv:sq"].concat(), s_bits);
            let r_vh = tr.squeeze_fp2_vec(&[atag_b, b":pv:h"].concat(), h_bits);
            if pv_fins.len() != 2 {
                return Err(format!("L{}: pv_fins len != 2", l));
            }
            let (r_pv, exp_pv) = verify_general_sumcheck(pv_sum, &pv_polys, &pv_fins, 2, s_bits + hkv_bits, &mut tr, &[atag_b, b":pv"].concat())?;
            if pv_fins[0].mul(pv_fins[1]) != exp_pv {
                return Err(format!("L{}: pv sumcheck product mismatch", l));
            }
            let r_pv_sk = &r_pv[..s_bits];
            let r_pv_kvh = &r_pv[s_bits..];
            let mut pt_acc = r_vd.clone();
            pt_acc.extend_from_slice(&r_vsq);
            pt_acc.extend_from_slice(&r_vh);
            add_main!(&format!("L{}:acc_v", l), &pt_acc, pv_sum);
            let mut pt_v = r_vd;
            pt_v.extend_from_slice(r_pv_kvh);
            pt_v.extend_from_slice(r_pv_sk);
            add_main!(&format!("L{}:v_proj:y_q14", l), &pt_v, pv_fins[1]);

            if pv_p_heads.len() != h {
                return Err(format!("L{}: pv_p_heads len != H", l));
            }
            let eq_vh_v = eq_table(&r_vh, Some(h));
            let eq_pvkvh_v = eq_table(r_pv_kvh, Some(h_kv));
            let mut acc_pgrp = Fp2::ZERO;
            for hh in 0..h {
                let kvh = hh / gqa;
                let w_h = eq_vh_v[hh].mul(eq_pvkvh_v[kvh]);
                acc_pgrp = acc_pgrp.add(w_h.mul(pv_p_heads[hh]));
                let mut pt_ph = r_pv_sk.to_vec();
                pt_ph.extend_from_slice(&r_vsq);
                pt_ph.extend(bool_pt(hh, h_bits));
                add_main!(&format!("L{}:exp_w", l), &pt_ph, pv_p_heads[hh]);
            }
            if acc_pgrp != pv_fins[0] {
                return Err(format!("L{}: pv grouped P head binding mismatch", l));
            }
            tr.absorb_fp2s(&[atag_b, b":pv:ph"].concat(), &pv_p_heads);

            let (r_div, f_div) = verify_deg3_bilin_zerocheck(&div_zc_p, &div_zc_f, hd_bits + s_bits + h_bits, 1, 0, &mut tr, &[atag_b, b":div"].concat())?;
            let r_dv_d = &r_div[..hd_bits];
            let r_dv_sq = &r_div[hd_bits..hd_bits + s_bits];
            let r_dv_h = &r_div[hd_bits + s_bits..];
            let mut pt_ao = r_dv_d.to_vec();
            pt_ao.extend_from_slice(r_dv_h);
            pt_ao.extend_from_slice(r_dv_sq);
            add_main!(&format!("L{}:attn_out", l), &pt_ao, f_div[1]);
            let mut pt_den2 = r_dv_sq.to_vec();
            pt_den2.extend_from_slice(r_dv_h);
            add_main!(&format!("L{}:denom", l), &pt_den2, f_div[2]);
            add_main!(&format!("L{}:acc_v", l), &r_div, f_div[3]);
            add_main!(&format!("L{}:r_attn", l), &r_div, f_div[4].neg());

            let (r_sga, f_sga) = verify_deg3_bilin_zerocheck(&sgn_a_p, &sgn_a_f, hd_bits + s_bits + h_bits, 0, 0, &mut tr, &[atag_b, b":sgna"].concat())?;
            add_main!(&format!("L{}:sgn_a", l), &r_sga, f_sga[1]);
            add_main!(&format!("L{}:acc_v", l), &r_sga, f_sga[2]);
            add_main!(&format!("L{}:abs_acc", l), &r_sga, f_sga[3]);
            add_main!(&format!("L{}:abs_acc", l), &r_sga, f_sga[4]);

            let r_rb = tr.squeeze_fp2_vec(&[atag_b, b":rb"].concat(), hd_bits + s_bits + h_bits);
            if rb_vals.len() != 12 {
                return Err(format!("L{}: rb_vals len != 12", l));
            }
            let [v_den, v_ra, v_sgna, v_absa, v_sna, v_aal, v_aam, v_aah, v_rph, v_rpl, v_rmh, v_rml]: [Fp2; 12] =
                rb_vals.as_slice().try_into().unwrap();
            if v_sgna.add(v_sna.add(v_sna)) != Fp2::ONE {
                return Err(format!("L{}: sgn_a link mismatch", l));
            }
            if v_absa != v_aal.add(v_aam.mul(Fp2(65536, 0))).add(v_aah.mul(Fp2(1u64 << 32, 0))) {
                return Err(format!("L{}: abs_acc bound mismatch", l));
            }
            let two_ra = v_ra.add(v_ra);
            if v_den.sub(v_sna).add(two_ra) != v_rph.mul(Fp2(65536, 0)).add(v_rpl)
                || v_den.sub(Fp2::ONE).add(v_sna).sub(two_ra) != v_rmh.mul(Fp2(65536, 0)).add(v_rml)
            {
                return Err(format!("L{}: r_attn tie-break bound mismatch", l));
            }
            add_main!(&format!("L{}:denom", l), &r_rb[hd_bits..], v_den);
            add_main!(&format!("L{}:r_attn", l), &r_rb, v_ra);
            add_main!(&format!("L{}:sgn_a", l), &r_rb, v_sgna);
            add_main!(&format!("L{}:abs_acc", l), &r_rb, v_absa);
            for (nm, v) in [
                ("s_neg_a", v_sna),
                ("aa_lo", v_aal), ("aa_mid", v_aam), ("aa_hi", v_aah),
                ("ra_p_hi", v_rph), ("ra_p_lo", v_rpl),
                ("ra_m_hi", v_rmh), ("ra_m_lo", v_rml),
            ] {
                add_u16!(&format!("L{}:{}", l, nm), &r_rb, v);
            }
            tr.absorb_fp2s(&[atag_b, b":rb_v"].concat(), &rb_vals);
        }

        verify_lin(&mut r, &mut tr, &mut main_claims, &mut weight_claims, &format!("L{}:o_proj", l), d, d, ((bias_mask >> 3) & 1) != 0, &format!("L{}:attn_out", l), None)?;

        let res1_vals = r.fp2_vec()?;
        let r_m1 = tr.squeeze_fp2_vec(&[ltag_b, b":res1"].concat(), d_bits + s_bits);
        if res1_vals.len() != 3 || res1_vals[0].add(res1_vals[1]) != res1_vals[2] {
            return Err(format!("L{}: res1 mismatch", l));
        }
        add_main!(&format!("res_{}", l), &r_m1, res1_vals[0]);
        add_main!(&format!("L{}:o_proj:y_q14", l), &r_m1, res1_vals[1]);
        add_main!(&format!("L{}:res_mid", l), &r_m1, res1_vals[2]);
        tr.absorb_fp2s(&[ltag_b, b":res1_v"].concat(), &res1_vals);

        verify_rmsnorm(&mut r, &mut tr, &mut main_claims, &mut weight_claims, &format!("L{}:post_norm", l), &format!("L{}:res_mid", l), &format!("L{}:post_ln_gamma", l))?;
        verify_lin(&mut r, &mut tr, &mut main_claims, &mut weight_claims, &format!("L{}:gate_proj", l), d_ffn, d, ((bias_mask >> 4) & 1) != 0, &format!("L{}:post_norm:out_q14", l), None)?;
        verify_lin(&mut r, &mut tr, &mut main_claims, &mut weight_claims, &format!("L{}:up_proj", l), d_ffn, d, ((bias_mask >> 5) & 1) != 0, &format!("L{}:post_norm:out_q14", l), Some(&format!("L{}:gate_proj", l)))?;

        let gl_vals = r.fp2_vec()?;
        let sw_p = r.polys()?;
        let sw_f = r.fp2_vec()?;

        let r_gl = tr.squeeze_fp2_vec(&[ltag_b, b":glink"].concat(), dffn_bits + s_bits);
        if gl_vals.len() != 3 {
            return Err(format!("L{}: gl_vals len != 3", l));
        }
        let [v_gt, v_si, v_rg]: [Fp2; 3] = gl_vals.as_slice().try_into().unwrap();
        if v_si.sub(Fp2(32768, 0)).mul(Fp2(32, 0)).add(v_rg) != v_gt {
            return Err(format!("L{}: silu_idx gate link mismatch", l));
        }
        add_main!(&format!("L{}:gate_proj:y_q14", l), &r_gl, v_gt);
        for (nm, v) in [("silu_idx", v_si), ("r_g", v_rg)] {
            add_u16!(&format!("L{}:{}", l, nm), &r_gl, v);
        }
        tr.absorb_fp2s(&[ltag_b, b":glink_v"].concat(), &gl_vals);

        let (r_sw, f_sw) = verify_deg3_bilin_zerocheck(&sw_p, &sw_f, dffn_bits + s_bits, 512, 256, &mut tr, &[ltag_b, b":swiglu"].concat())?;
        add_main!(&format!("L{}:silu_val", l), &r_sw, f_sw[1]);
        add_main!(&format!("L{}:up_proj:y_q14", l), &r_sw, f_sw[2]);
        add_main!(&format!("L{}:swiglu_q14", l), &r_sw, f_sw[3]);
        add_u16!(&format!("L{}:rem_sw", l), &r_sw, f_sw[4]);

        verify_lin(&mut r, &mut tr, &mut main_claims, &mut weight_claims, &format!("L{}:down_proj", l), d, d_ffn, ((bias_mask >> 6) & 1) != 0, &format!("L{}:swiglu_q14", l), None)?;

        let res2_vals = r.fp2_vec()?;
        let r_m2 = tr.squeeze_fp2_vec(&[ltag_b, b":res2"].concat(), d_bits + s_bits);
        if res2_vals.len() != 3 || res2_vals[0].add(res2_vals[1]) != res2_vals[2] {
            return Err(format!("L{}: res2 mismatch", l));
        }
        add_main!(&format!("L{}:res_mid", l), &r_m2, res2_vals[0]);
        add_main!(&format!("L{}:down_proj:y_q14", l), &r_m2, res2_vals[1]);
        add_main!(&format!("res_{}", l + 1), &r_m2, res2_vals[2]);
        tr.absorb_fp2s(&[ltag_b, b":res2_v"].concat(), &res2_vals);
    }

    // 5. Final RMSNorm + lm_head + Argmax
    verify_rmsnorm(&mut r, &mut tr, &mut main_claims, &mut weight_claims, "final_norm", &format!("res_{}", n_layers), "final_ln_gamma")?;
    verify_lin(&mut r, &mut tr, &mut main_claims, &mut weight_claims, "lm_head", vocab, d, false, "final_norm:out_q14", None)?;

    for i in 0..sg {
        let mut pt = bool_pt(gen_tokens[i] as usize, v_bits);
        pt.extend(bool_pt(g0 + i, s_bits));
        add_main!("lm_head:y_q14", &pt, Fp2::from_i64(claimed_max[i] as i64));
    }

    let v_am_hi = r.fp2()?;
    let v_am_lo = r.fp2()?;
    let am_rows = r.fp2_vec()?;

    let r_am_v = tr.squeeze_fp2_vec(b"am:v", v_bits);
    let r_am_g = tr.squeeze_fp2_vec(b"am:g", sg_bits);
    if am_rows.len() != sg {
        return Err("argmax rows len mismatch".into());
    }
    let mut pt_am = r_am_v.clone();
    pt_am.extend_from_slice(&r_am_g);
    add_u16!("am_hi", &pt_am, v_am_hi);
    add_u16!("am_lo", &pt_am, v_am_lo);

    let eq_g = eq_table(&r_am_g, Some(sg));
    let sum_eq_v = eval_lt_const(&r_am_v, vocab);
    let mut exp_gap = Fp2::ZERO;
    for i in 0..sg {
        let cm_row = Fp2::from_i64(claimed_max[i] as i64).mul(sum_eq_v);
        let tie_row = eval_lt_const(&r_am_v, gen_tokens[i] as usize);
        exp_gap = exp_gap.add(eq_g[i].mul(cm_row.sub(am_rows[i]).sub(tie_row)));
        let mut pt_row = r_am_v.clone();
        pt_row.extend(bool_pt(g0 + i, s_bits));
        add_main!("lm_head:y_q14", &pt_row, am_rows[i]);
    }
    if exp_gap != v_am_hi.mul(Fp2(65536, 0)).add(v_am_lo) {
        return Err("argmax gap identity mismatch".into());
    }
    let mut am_abs = vec![v_am_hi, v_am_lo];
    am_abs.extend_from_slice(&am_rows);
    tr.absorb_fp2s(b"am:vals", &am_abs);

    // 6. Link LUT pools
    let l_bits = if n_layers > 1 { checked_next_pow2(n_layers)?.trailing_zeros() as usize } else { 0 };

    let n_sil = r.u32()? as usize;
    if n_sil != n_layers {
        return Err("silu_link count mismatch".into());
    }
    let mut s_links = Vec::with_capacity(n_sil * 2);
    for _ in 0..n_sil {
        s_links.push(r.fp2()?);
        s_links.push(r.fp2()?);
    }
    let r_sil = tr.squeeze_fp2_vec(b"silu_link", dffn_bits + s_bits);
    for l in 0..n_layers {
        let vi = s_links[2 * l];
        let vv = s_links[2 * l + 1];
        add_u16!(&format!("L{}:silu_idx", l), &r_sil, vi);
        add_main!(&format!("L{}:silu_val", l), &r_sil, vv);
        let mut pt = r_sil.clone();
        if l_bits > 0 {
            pt.extend(bool_pt(l, l_bits));
        }
        add_main!("silu_q_idx", &pt, vi);
        add_main!("silu_q_val", &pt, vv);
    }
    tr.absorb_fp2s(b"silu_link_v", &s_links);

    let n_exl = r.u32()? as usize;
    if n_exl != n_layers {
        return Err("exp_link count mismatch".into());
    }
    let mut e_links = Vec::with_capacity(n_exl * 2);
    for _ in 0..n_exl {
        e_links.push(r.fp2()?);
        e_links.push(r.fp2()?);
    }
    let r_exl = tr.squeeze_fp2_vec(b"exp_link", h_bits + 2 * s_bits);
    for l in 0..n_layers {
        let vi = e_links[2 * l];
        let vv = e_links[2 * l + 1];
        add_u16!(&format!("L{}:exp_diff", l), &r_exl, vi);
        add_main!(&format!("L{}:exp_w_raw", l), &r_exl, vv);
        let mut pt = r_exl.clone();
        if l_bits > 0 {
            pt.extend(bool_pt(l, l_bits));
        }
        add_main!("exp_q_idx", &pt, vi);
        add_main!("exp_q_val", &pt, vv);
    }
    tr.absorb_fp2s(b"exp_link_v", &e_links);

    // 7. Verify ALL 4 GKR-LogUp Rational Sum Proofs (u16, virtual u16_c, silu, exp — ZERO W_inv!)
    let mc1 = verify_gkr_logup(&mut r, u16_inner.log_total, &luts.id_u16, None, alpha_u16, beta_u16, &mut tr, b"gkr:u16")?;
    for (nm, pt, v) in mc1 {
        add_main!(if nm == "qk" { "U16_POOL" } else { "m_u16" }, &pt, v);
    }

    let mc1c = verify_gkr_logup(&mut r, u16_inner.log_total, &luts.id_u16, None, alpha_u16c, beta_u16c, &mut tr, b"gkr:u16c")?;
    for (nm, pt, v) in mc1c {
        if nm == "qk" {
            let b_eval = u16_inner.eval_bounds_mle(&u16_bounds, &pt);
            add_main!("U16_POOL", &pt, b_eval.sub(v));
        } else {
            add_main!("m_u16_c", &pt, v);
        }
    }

    let mc2 = verify_gkr_logup(&mut r, silu_q_len.trailing_zeros() as usize, &luts.id_u16, Some(&luts.silu_q9), alpha_silu, beta_silu, &mut tr, b"gkr:silu")?;
    for (nm, pt, v) in mc2 {
        let target = match nm {
            "qk" => "silu_q_idx",
            "qv" => "silu_q_val",
            _ => "m_silu",
        };
        add_main!(target, &pt, v);
    }

    let mc3 = verify_gkr_logup(&mut r, exp_q_len.trailing_zeros() as usize, &luts.id_u16, Some(&luts.exp_q14), alpha_exp, beta_exp, &mut tr, b"gkr:exp")?;
    for (nm, pt, v) in mc3 {
        let target = match nm {
            "qk" => "exp_q_idx",
            "qv" => "exp_q_val",
            _ => "m_exp",
        };
        add_main!(target, &pt, v);
    }

    // 7b. Bind commit-and-prove receipt fingerprint eval_fp = MLE(lm_head:y_q14)(r_fp)
    let eval_fp = r.fp2()?;
    let r_fp = derive_receipt_fp_point(
        &computed_digest,
        &seq_tokens[..prompt_len],
        &gen_tokens,
        s,
        vocab,
        s_bits,
        v_bits,
    );
    tr.absorb_fp2s(b"receipt:eval_fp", &[eval_fp]);
    add_main!("lm_head:y_q14", &r_fp, eval_fp);

    // 8. Parse and Verify BOTH BaseFold Polylog PCS Openings (witness + pre-committed weights)!
    let op_main = r.basefold_opening()?;
    let op_wgt = r.basefold_opening()?;
    if r.rem() != 0 {
        return Err(format!("trailing {} bytes in TS03B bundle", r.rem()));
    }

    basefold_batch_verify(&root_main, &main_claims, &op_main, &mut tr, b"bf:main", main_layout.log_total)
        .map_err(|e| format!("bf_main:{}", e))?;
    basefold_batch_verify(&weight_root, &weight_claims, &op_wgt, &mut tr, b"bf:wgt", wgt_layout.log_total)
        .map_err(|e| format!("bf_wgt:{}", e))?;

    Ok(Ts03VerifyResult {
        accepted: true,
        failed_check: None,
        model_weight_digest: digest_hex,
        weight_root: wroot_hex,
        bundled_weight_bytes: 0,
        main_claims_verified: main_claims.len(),
        inv_claims_verified: 0,
        weight_claims_verified: weight_claims.len(),
        prompt_len,
        seq_tokens,
        gen_tokens,
        eval_fp: [eval_fp.0, eval_fp.1],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn test_ts03_honest_and_tampered_bundles() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../vectors/honest_2layer_ts03.ts03b");
        let bytes = std::fs::read(&p).expect("missing vectors/honest_2layer_ts03.ts03b");
        let expected_digest = "52c9c140c8b322141a3bf701b3c2f9601e1fd85bc51c6115dc81d17a5f3e6750";

        let r = verify_ts03_bundle(&bytes, expected_digest);
        assert!(r.accepted, "Honest TS03B failed: {:?}", r.failed_check);
        assert_eq!(r.bundled_weight_bytes, 0);
        assert_eq!(r.main_claims_verified, 940);
        assert_eq!(r.inv_claims_verified, 0);
        assert_eq!(r.weight_claims_verified, 53);

        // Unpinned call via verify_ts03_bundle_with_digest(None) must reject
        let unpinned = verify_ts03_bundle_with_digest(&bytes, None);
        assert!(!unpinned.accepted);
        assert_eq!(unpinned.failed_check.as_deref(), Some("expected_weight_digest_required"));

        // Wrong pinned digest must reject
        let bad_d = verify_ts03_bundle(&bytes, &"0".repeat(64));
        assert!(!bad_d.accepted);

        // Bit flips across header, body, and BaseFold openings must reject
        for &off in &[8usize, 40, 72, 120, 500, 4000, bytes.len() / 2, bytes.len() - 64, bytes.len() - 1] {
            let mut tam = bytes.clone();
            tam[off] ^= 1;
            let tr = verify_ts03_bundle(&tam, expected_digest);
            assert!(!tr.accepted, "Tamper at offset {} was unexpectedly accepted", off);
        }

        // Trailing byte and truncation must reject
        let mut with_extra = bytes.clone();
        with_extra.push(0);
        assert!(!verify_ts03_bundle(&with_extra, expected_digest).accepted);
        assert!(!verify_ts03_bundle(&bytes[..bytes.len() - 1], expected_digest).accepted);
    }

    #[test]
    fn test_ts03_full_30layer_smollm2_bundle() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../vectors/honest_smollm2_30l.ts03b");
        let bytes = std::fs::read(&p).expect("missing vectors/honest_smollm2_30l.ts03b");
        let expected_digest = "8729e7b6316047e91a1610132a56962c935dfc785e6deb47dc115de4182ec926";
        let expected_prompt = [504, 3575, 282, 4649, 314];

        let r = verify_ts03_bundle_pinned(&bytes, Some(expected_digest), Some(&expected_prompt), false);
        assert!(r.accepted, "Full 30L SmolLM2 TS03B failed: {:?}", r.failed_check);
        assert_eq!(r.bundled_weight_bytes, 0);
        assert_eq!(r.main_claims_verified, 36724);
        assert_eq!(r.inv_claims_verified, 0);
        assert_eq!(r.weight_claims_verified, 619);
        assert_eq!(r.eval_fp, [1349969623341550670, 640191421970985365]);

        // Wrong prompt must reject
        let bad_prompt = verify_ts03_bundle_pinned(&bytes, Some(expected_digest), Some(&[504, 3575, 282, 4649, 315]), false);
        assert!(!bad_prompt.accepted);
        assert_eq!(bad_prompt.failed_check.as_deref(), Some("expected_prompt_tokens_mismatch"));
    }

    #[test]
    fn test_ts03_parser_fuzz_never_panics() {
        let mut seed: u64 = 0x517cc1b727220a95;
        for case in 0..128usize {
            let len = (case * 37) % 2048;
            let mut buf = Vec::with_capacity(len + 8);
            buf.extend_from_slice(MAGIC_TS03B);
            for _ in 0..len {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                buf.push((seed >> 33) as u8);
            }
            let r = verify_ts03_bundle_unpinned_insecure(&buf);
            assert!(!r.accepted);
        }
    }
}
