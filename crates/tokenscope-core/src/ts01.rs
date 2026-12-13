//! Zero-dependency TS01 binary proof parser, canonical public LUT builder, and cryptographic verifier.

use crate::m61::*;
use std::time::Instant;

const LUT_SIZE: usize = 65536;
const Q_SCALE: f64 = 16384.0;

pub struct PublicLuts {
    pub inv_rms_q14: Vec<i32>,
    pub silu_q9: Vec<i32>,
    pub exp_q14: Vec<i32>,
    pub id_u16: Vec<i32>,
}

/// Round half to even (matching NumPy np.round exactly!).
fn np_round_to_i32(x: f64) -> i32 {
    x.round_ties_even() as i32
}

pub fn build_public_luts() -> PublicLuts {
    let mut inv_rms = Vec::with_capacity(LUT_SIZE);
    let mut silu = Vec::with_capacity(LUT_SIZE);
    let mut exp = Vec::with_capacity(LUT_SIZE);
    let mut id = Vec::with_capacity(LUT_SIZE);
    for u in 0..LUT_SIZE {
        let uf = u as f64;
        let m_norm = uf.max(1.0) / 16384.0;
        let ir = np_round_to_i32((1.0 / m_norm.sqrt()) * Q_SCALE).clamp(1, (1 << 20) - 1);
        inv_rms.push(ir);

        let x_s = (uf - 32768.0) / 512.0;
        let sig = 1.0 / (1.0 + (-x_s.clamp(-40.0, 40.0)).exp());
        silu.push(np_round_to_i32((x_s * sig) * 512.0));

        let d_e = uf / 4096.0;
        exp.push(np_round_to_i32((-d_e).exp() * Q_SCALE).clamp(0, 16384));
        id.push(u as i32);
    }
    PublicLuts { inv_rms_q14: inv_rms, silu_q9: silu, exp_q14: exp, id_u16: id }
}

pub struct Cursor<'a> {
    b: &'a [u8],
    off: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(b: &'a [u8]) -> Self { Self { b, off: 0 } }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.off + n > self.b.len() { return Err("unexpected EOF in TS01 proof".into()); }
        let s = &self.b[self.off..self.off + n];
        self.off += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> { Ok(self.take(1)?[0]) }
    fn u16(&mut self) -> Result<u16, String> { Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
}

pub struct SumcheckProof {
    pub claimed_eval: u64,
    pub fu: u64,
    pub fv: u64,
    pub polys: Vec<(u64, u64, u64)>,
}

pub struct ScaleBindProof {
    pub num_eval: u64,
    pub q_eval: u64,
    pub rhi_eval: u64,
    pub rlo_eval: u64,
}

pub struct LogUpProof {
    pub lhs: u64,
    pub rhs: u64,
    pub nz_idx: Vec<u16>,
    pub nz_cnt: Vec<u32>,
}

pub struct LayerProof {
    pub res_in_eval: u64,
    pub o_eval: u64,
    pub down_eval: u64,
    pub res_out_eval: u64,
    pub linears: Vec<SumcheckProof>,
    pub scale_binds: Vec<ScaleBindProof>,
    pub attn_qk: SumcheckProof,
    pub attn_pv_hi: SumcheckProof,
    pub attn_pv_lo: SumcheckProof,
}

pub struct HeaderMeta {
    pub model_id: String,
    pub model_digest: String,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub vocab_size: usize,
    pub seq_tokens: Vec<i32>,
    pub gen_tokens: Vec<i32>,
    pub claimed_max_logits: Vec<i32>,
}

fn read_sumcheck(c: &mut Cursor) -> Result<SumcheckProof, String> {
    let claimed_eval = c.u64()?;
    let fu = c.u64()?;
    let fv = c.u64()?;
    let n_rnd = c.u16()? as usize;
    let mut polys = Vec::with_capacity(n_rnd);
    for _ in 0..n_rnd {
        polys.push((c.u64()?, c.u64()?, c.u64()?));
    }
    Ok(SumcheckProof { claimed_eval, fu, fv, polys })
}

fn read_scale_bind(c: &mut Cursor) -> Result<ScaleBindProof, String> {
    Ok(ScaleBindProof { num_eval: c.u64()?, q_eval: c.u64()?, rhi_eval: c.u64()?, rlo_eval: c.u64()? })
}

fn read_logup(c: &mut Cursor) -> Result<LogUpProof, String> {
    let lhs = c.u64()?;
    let rhs = c.u64()?;
    let mode = c.u8()?;
    let mut nz_idx = Vec::new();
    let mut nz_cnt = Vec::new();
    if mode == 1 {
        for t in 0..LUT_SIZE {
            let cnt = c.u32()?;
            if cnt > 0 {
                nz_idx.push(t as u16);
                nz_cnt.push(cnt);
            }
        }
    } else {
        let n_nz = c.u32()? as usize;
        nz_idx.reserve(n_nz);
        nz_cnt.reserve(n_nz);
        for _ in 0..n_nz { nz_idx.push(c.u16()?); }
        for _ in 0..n_nz { nz_cnt.push(c.u32()?); }
    }
    Ok(LogUpProof { lhs, rhs, nz_idx, nz_cnt })
}

// Tiny zero-dependency JSON field extractor for our canonical flat TS01 header
fn json_get_str(s: &str, key: &str) -> Result<String, String> {
    let pat = format!("\"{}\":\"", key);
    let i = s.find(&pat).ok_or_else(|| format!("missing key {}", key))? + pat.len();
    let j = s[i..].find('"').ok_or_else(|| format!("unterminated {}", key))?;
    Ok(s[i..i + j].to_string())
}
fn json_get_usize(s: &str, key: &str) -> Result<usize, String> {
    let pat = format!("\"{}\":", key);
    let i = s.find(&pat).ok_or_else(|| format!("missing key {}", key))? + pat.len();
    let rest = &s[i..];
    let end = rest.find(|ch: char| !ch.is_ascii_digit()).unwrap_or(rest.len());
    rest[..end].parse::<usize>().map_err(|e| format!("bad int {}: {}", key, e))
}
fn json_get_i32_arr(s: &str, key: &str) -> Result<Vec<i32>, String> {
    let pat = format!("\"{}\":[", key);
    let i = s.find(&pat).ok_or_else(|| format!("missing arr {}", key))? + pat.len();
    let j = s[i..].find(']').ok_or_else(|| format!("unterminated arr {}", key))?;
    let body = &s[i..i + j];
    if body.is_empty() { return Ok(vec![]); }
    body.split(',').map(|x| x.trim().parse::<i32>().map_err(|e| format!("bad i32 in {}: {}", key, e))).collect()
}

fn parse_header(json_str: &str) -> Result<HeaderMeta, String> {
    Ok(HeaderMeta {
        model_id: json_get_str(json_str, "model_id")?,
        model_digest: json_get_str(json_str, "model_digest")?,
        n_layers: json_get_usize(json_str, "n_layers")?,
        hidden_size: json_get_usize(json_str, "hidden_size")?,
        intermediate_size: json_get_usize(json_str, "intermediate_size")?,
        num_heads: json_get_usize(json_str, "num_heads")?,
        num_kv_heads: json_get_usize(json_str, "num_kv_heads")?,
        vocab_size: json_get_usize(json_str, "vocab_size")?,
        seq_tokens: json_get_i32_arr(json_str, "seq_tokens")?,
        gen_tokens: json_get_i32_arr(json_str, "gen_tokens")?,
        claimed_max_logits: json_get_i32_arr(json_str, "claimed_max_logits")?,
    })
}

fn bits_len(n: usize) -> usize {
    if n <= 1 { 1 } else { (usize::BITS - (n - 1).leading_zeros()) as usize }
}

fn verify_sc(sc: &SumcheckProof, tr: &mut FiatShamirTranscript, tag: &str, m_bits: usize, n_bits: usize, k_bits: usize) -> Result<(), String> {
    let _r_row = tr.squeeze_vec(format!("{}:r_row", tag).as_bytes(), m_bits);
    let _r_col = tr.squeeze_vec(format!("{}:r_col", tag).as_bytes(), n_bits);
    tr.absorb_u64s(format!("{}:claim", tag).as_bytes(), &[sc.claimed_eval]);
    if sc.polys.len() != k_bits {
        return Err(format!("{}: round count {} != {}", tag, sc.polys.len(), k_bits));
    }
    let mut exp = sc.claimed_eval;
    for (rnd, &(s0, s1, s2)) in sc.polys.iter().enumerate() {
        if add_m61(s0, s1) != exp {
            return Err(format!("{}: round {} sum mismatch", tag, rnd));
        }
        tr.absorb_u64s(format!("{}:r{}", tag, rnd).as_bytes(), &[s0, s1, s2]);
        let ch = tr.squeeze_m61(format!("{}:c{}", tag, rnd).as_bytes());
        let c2 = mul_m61(sub_m61(add_m61(s2, s0), add_m61(s1, s1)), INV2);
        let c1 = sub_m61(sub_m61(s1, s0), c2);
        exp = add_m61(s0, add_m61(mul_m61(c1, ch), mul_m61(c2, mul_m61(ch, ch))));
    }
    tr.absorb_u64s(format!("{}:final", tag).as_bytes(), &[sc.fu, sc.fv]);
    if mul_m61(sc.fu, sc.fv) != exp {
        return Err(format!("{}: final product mismatch", tag));
    }
    Ok(())
}

/// Computes exact LogUp RHS sum_t m_t / (alpha - (t + beta * tab[t])) mod P using Montgomery batch inversion!
fn eval_logup_rhs(nz_idx: &[u16], nz_cnt: &[u32], tab: &[i32], alpha: u64, beta: u64) -> u64 {
    let n = nz_idx.len();
    if n == 0 { return 0; }
    let mut dens = Vec::with_capacity(n);
    for &t in nz_idx {
        let tv = i32_m61(tab[t as usize]);
        let d = sub_m61(alpha, add_m61(t as u64, mul_m61(beta, tv)));
        dens.push(d);
    }
    // Montgomery batch inversion: 1 single mod-inverse for all n terms!
    let mut pref = Vec::with_capacity(n);
    let mut acc = 1u64;
    for &d in &dens {
        acc = mul_m61(acc, d);
        pref.push(acc);
    }
    let mut inv_acc = inv_m61(acc);
    let mut sum = 0u64;
    for i in (0..n).rev() {
        let prev = if i == 0 { 1u64 } else { pref[i - 1] };
        let inv_di = mul_m61(inv_acc, prev);
        inv_acc = mul_m61(inv_acc, dens[i]);
        sum = add_m61(sum, mul_m61(nz_cnt[i] as u64, inv_di));
    }
    sum
}

pub struct VerifyReport {
    pub accepted: bool,
    pub failed_check: Option<String>,
    pub model_id: String,
    pub model_digest: String,
    pub n_layers: usize,
    pub sumchecks_verified: usize,
    pub logups_verified: usize,
    pub proof_kb: f64,
    pub elapsed_ms: f64,
}

pub fn verify_ts01_proof_bytes(data: &[u8]) -> VerifyReport {
    let t0 = Instant::now();
    let proof_kb = (data.len() as f64) / 1024.0;
    let fail = |msg: String, mid: String, mdig: String, nl: usize| VerifyReport {
        accepted: false, failed_check: Some(msg), model_id: mid, model_digest: mdig,
        n_layers: nl, sumchecks_verified: 0, logups_verified: 0, proof_kb,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    };

    let mut c = Cursor::new(data);
    let magic = match c.take(4) { Ok(m) => m, Err(e) => return fail(e, "".into(), "".into(), 0) };
    if magic != b"TS01" {
        return fail("invalid TS01 magic".into(), "".into(), "".into(), 0);
    }
    let hdr_len = match c.u32() { Ok(v) => v as usize, Err(e) => return fail(e, "".into(), "".into(), 0) };
    let hdr_bytes = match c.take(hdr_len) { Ok(b) => b, Err(e) => return fail(e, "".into(), "".into(), 0) };
    let hdr_str = match std::str::from_utf8(hdr_bytes) { Ok(s) => s, Err(e) => return fail(e.to_string(), "".into(), "".into(), 0) };
    let meta = match parse_header(hdr_str) { Ok(m) => m, Err(e) => return fail(e, "".into(), "".into(), 0) };

    let embed_eval = match c.u64() { Ok(v) => v, Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers) };
    let mut layers = Vec::with_capacity(meta.n_layers);
    for _ in 0..meta.n_layers {
        let (r_in, o_e, d_e, r_out) = match (c.u64(), c.u64(), c.u64(), c.u64()) {
            (Ok(a), Ok(b), Ok(cc), Ok(d)) => (a, b, cc, d),
            _ => return fail("truncated layer header".into(), meta.model_id, meta.model_digest, meta.n_layers),
        };
        let mut linears = Vec::with_capacity(7);
        let mut scale_binds = Vec::with_capacity(7);
        for _ in 0..7 {
            match (read_sumcheck(&mut c), read_scale_bind(&mut c)) {
                (Ok(sc), Ok(sb)) => { linears.push(sc); scale_binds.push(sb); }
                (Err(e), _) | (_, Err(e)) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers),
            }
        }
        let (qk, pv_hi, pv_lo) = match (read_sumcheck(&mut c), read_sumcheck(&mut c), read_sumcheck(&mut c)) {
            (Ok(a), Ok(b), Ok(cc)) => (a, b, cc),
            _ => return fail("truncated attn sumcheck".into(), meta.model_id, meta.model_digest, meta.n_layers),
        };
        layers.push(LayerProof { res_in_eval: r_in, o_eval: o_e, down_eval: d_e, res_out_eval: r_out, linears, scale_binds, attn_qk: qk, attn_pv_hi: pv_hi, attn_pv_lo: pv_lo });
    }
    let lm_sc = match read_sumcheck(&mut c) { Ok(v) => v, Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers) };
    let lm_sb = match read_scale_bind(&mut c) { Ok(v) => v, Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers) };
    let lu_inv = match read_logup(&mut c) { Ok(v) => v, Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers) };
    let lu_silu = match read_logup(&mut c) { Ok(v) => v, Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers) };
    let lu_exp = match read_logup(&mut c) { Ok(v) => v, Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers) };
    let lu_rng = match read_logup(&mut c) { Ok(v) => v, Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers) };
    let (am_logits, am_max, am_hi, am_lo) = match (c.u64(), c.u64(), c.u64(), c.u64()) {
        (Ok(a), Ok(b), Ok(cc), Ok(d)) => (a, b, cc, d),
        _ => return fail("truncated argmax".into(), meta.model_id, meta.model_digest, meta.n_layers),
    };
    if c.off != data.len() {
        return fail("trailing bytes in TS01 proof".into(), meta.model_id, meta.model_digest, meta.n_layers);
    }

    // Replay SHA-256 Fiat-Shamir transcript from scratch!
    let mut tr = FiatShamirTranscript::new(b"TOKENSCOPE-TS01-M61");
    tr.absorb_bytes(b"model_digest", meta.model_digest.as_bytes());
    tr.absorb_i32s(b"seq_tokens", &meta.seq_tokens);
    tr.absorb_i32s(b"gen_tokens", &meta.gen_tokens);
    tr.absorb_i32s(b"claimed_max_logits", &meta.claimed_max_logits);

    let s = meta.seq_tokens.len();
    let sg = meta.gen_tokens.len();
    let d = meta.hidden_size;
    let d_ffn = meta.intermediate_size;
    let hd = d / meta.num_heads;
    let d_kv = meta.num_kv_heads * hd;
    let v = meta.vocab_size;

    let s_bits = bits_len(s);
    let d_bits = bits_len(d);
    let dkv_bits = bits_len(d_kv);
    let ffn_bits = bits_len(d_ffn);
    let hd_bits = bits_len(hd);
    let v_bits = bits_len(v);

    let _r_ws = tr.squeeze_vec(b"res:s", s_bits);
    let _r_wd = tr.squeeze_vec(b"res:d", d_bits);
    tr.absorb_u64s(b"emb:eval", &[embed_eval]);

    let alpha_rng = tr.squeeze_m61(b"rng:alpha");
    let beta_rng = tr.squeeze_m61(b"rng:beta");

    let proj_shapes = [
        ("q_proj", d_bits, d_bits),
        ("k_proj", dkv_bits, d_bits),
        ("v_proj", dkv_bits, d_bits),
        ("o_proj", d_bits, d_bits),
        ("gate_proj", ffn_bits, d_bits),
        ("up_proj", ffn_bits, d_bits),
        ("down_proj", d_bits, ffn_bits),
    ];

    let mut sumchecks_ok = 0usize;
    let mut prev_res = embed_eval;
    for (l_idx, lp) in layers.iter().enumerate() {
        if lp.res_in_eval != prev_res {
            return fail(format!("L{}:inter_layer_chain_broken", l_idx), meta.model_id, meta.model_digest, meta.n_layers);
        }
        if add_m61(add_m61(lp.res_in_eval, lp.o_eval), lp.down_eval) != lp.res_out_eval {
            return fail(format!("L{}:residual_wiring_mismatch", l_idx), meta.model_id, meta.model_digest, meta.n_layers);
        }
        prev_res = lp.res_out_eval;
        tr.absorb_u64s(format!("L{}:wire", l_idx).as_bytes(), &[lp.res_in_eval, lp.o_eval, lp.down_eval, lp.res_out_eval]);

        for (pi, &(pname, nb, kb)) in proj_shapes.iter().enumerate() {
            let ptag = format!("L{}:{}", l_idx, pname);
            if let Err(e) = verify_sc(&lp.linears[pi], &mut tr, &ptag, s_bits, nb, kb) {
                return fail(e, meta.model_id, meta.model_digest, meta.n_layers);
            }
            sumchecks_ok += 1;
            let sb = &lp.scale_binds[pi];
            tr.absorb_u64s(format!("{}:sb", ptag).as_bytes(), &[sb.num_eval, sb.q_eval, sb.rhi_eval, sb.rlo_eval]);
            let rhs = add_m61(add_m61(mul_m61(sb.q_eval, 1u64 << 22), mul_m61(sb.rhi_eval, 1u64 << 16)), sb.rlo_eval);
            if sb.num_eval != rhs {
                return fail(format!("{}:scale_bind_identity_mismatch", ptag), meta.model_id, meta.model_digest, meta.n_layers);
            }
        }
        if let Err(e) = verify_sc(&lp.attn_qk, &mut tr, &format!("L{}:attn_qk", l_idx), s_bits, s_bits, d_bits) {
            return fail(e, meta.model_id, meta.model_digest, meta.n_layers);
        }
        let _ = tr.squeeze_m61(format!("L{}:h_sel", l_idx).as_bytes());
        if let Err(e) = verify_sc(&lp.attn_pv_hi, &mut tr, &format!("L{}:pv_hi", l_idx), s_bits, hd_bits, s_bits) {
            return fail(e, meta.model_id, meta.model_digest, meta.n_layers);
        }
        if let Err(e) = verify_sc(&lp.attn_pv_lo, &mut tr, &format!("L{}:pv_lo", l_idx), s_bits, hd_bits, s_bits) {
            return fail(e, meta.model_id, meta.model_digest, meta.n_layers);
        }
        sumchecks_ok += 3;
    }

    if let Err(e) = verify_sc(&lm_sc, &mut tr, "lm_head", s_bits, v_bits, d_bits) {
        return fail(e, meta.model_id, meta.model_digest, meta.n_layers);
    }
    sumchecks_ok += 1;
    tr.absorb_u64s(b"lm_head:sb", &[lm_sb.num_eval, lm_sb.q_eval, lm_sb.rhi_eval, lm_sb.rlo_eval]);
    let rhs_lm = add_m61(add_m61(mul_m61(lm_sb.q_eval, 1u64 << 22), mul_m61(lm_sb.rhi_eval, 1u64 << 16)), lm_sb.rlo_eval);
    if lm_sb.num_eval != rhs_lm {
        return fail("lm_head:scale_bind_identity_mismatch".into(), meta.model_id, meta.model_digest, meta.n_layers);
    }

    // Verify 151,936-vocab Argmax limb identity + max_eval direct recomputation!
    let sg_bits = bits_len(sg);
    let r_ag = tr.squeeze_vec(b"am:g", sg_bits);
    let r_av = tr.squeeze_vec(b"am:v", v_bits);
    let eq_ag = build_eq_table(&r_ag);
    let eq_av = build_eq_table(&r_av);
    let mut sum_eq_v = 0u64;
    for i in 0..v { sum_eq_v = add_m61(sum_eq_v, eq_av[i]); }
    let mut dot_max = 0u64;
    for i in 0..sg { dot_max = add_m61(dot_max, mul_m61(eq_ag[i], i32_m61(meta.claimed_max_logits[i]))); }
    let ver_max = mul_m61(sum_eq_v, dot_max);
    tr.absorb_u64s(b"am:res", &[am_logits, am_max, am_hi, am_lo]);
    if ver_max != am_max {
        return fail("argmax_max_logit_binding_mismatch".into(), meta.model_id, meta.model_digest, meta.n_layers);
    }
    if sub_m61(am_max, am_logits) != add_m61(mul_m61(am_hi, 1u64 << 16), am_lo) {
        return fail("argmax_limb_identity_mismatch".into(), meta.model_id, meta.model_digest, meta.n_layers);
    }

    // Independently verify ALL 4 global LogUp RHS sums against canonical public LUTs!
    let luts = build_public_luts();
    for (name, lu, tab) in [
        ("inv_rms", &lu_inv, &luts.inv_rms_q14),
        ("silu", &lu_silu, &luts.silu_q9),
        ("exp", &lu_exp, &luts.exp_q14),
    ] {
        let mut idx_b = Vec::with_capacity(lu.nz_idx.len() * 2);
        for &x in &lu.nz_idx { idx_b.extend_from_slice(&x.to_le_bytes()); }
        let mut cnt_b = Vec::with_capacity(lu.nz_cnt.len() * 4);
        for &x in &lu.nz_cnt { cnt_b.extend_from_slice(&x.to_le_bytes()); }
        tr.absorb_bytes(format!("lu:{}:h_idx", name).as_bytes(), &idx_b);
        tr.absorb_bytes(format!("lu:{}:h_cnt", name).as_bytes(), &cnt_b);
        let alpha = tr.squeeze_m61(format!("lu:{}:alpha", name).as_bytes());
        let beta = tr.squeeze_m61(format!("lu:{}:beta", name).as_bytes());
        let ver_rhs = eval_logup_rhs(&lu.nz_idx, &lu.nz_cnt, tab, alpha, beta);
        tr.absorb_u64s(format!("lu:{}:res", name).as_bytes(), &[lu.lhs, lu.rhs]);
        if ver_rhs != lu.lhs || lu.lhs != lu.rhs {
            return fail(format!("logup_{}_mismatch", name), meta.model_id, meta.model_digest, meta.n_layers);
        }
    }

    let ver_rng_rhs = eval_logup_rhs(&lu_rng.nz_idx, &lu_rng.nz_cnt, &luts.id_u16, alpha_rng, beta_rng);
    tr.absorb_u64s(b"lu:range_u16", &[lu_rng.lhs, lu_rng.rhs]);
    if ver_rng_rhs != lu_rng.lhs || lu_rng.lhs != lu_rng.rhs {
        return fail("range_u16_logup_violation (scale_overflow_or_argmax_forgery)".into(), meta.model_id, meta.model_digest, meta.n_layers);
    }

    VerifyReport {
        accepted: true,
        failed_check: None,
        model_id: meta.model_id,
        model_digest: meta.model_digest,
        n_layers: meta.n_layers,
        sumchecks_verified: sumchecks_ok,
        logups_verified: 4,
        proof_kb,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::Sha256;

    fn sha256_i32_hex(v: &[i32]) -> String {
        let mut h = Sha256::new();
        for &x in v {
            h.update(&x.to_le_bytes());
        }
        let d = h.finalize();
        d.iter().map(|b| format!("{:02x}", b)).collect()
    }

    #[test]
    fn test_canonical_lut_sha256_matches_golden_v1() {
        let luts = build_public_luts();
        assert_eq!(sha256_i32_hex(&luts.inv_rms_q14), "7e0edc9b787f5c9563d31900c3f17698d775157333646329bbbd7ced785f1c44");
        assert_eq!(sha256_i32_hex(&luts.silu_q9),     "a348deee58c8e70f605a1d1e0593bf2ee3e40157bf01ced0fd3c75ef88463460");
        assert_eq!(sha256_i32_hex(&luts.exp_q14),     "9fbfa4dd3f99381e306e9a9c070a8133a581112fd745c1aa9fd1b9f4f7f89475");
        assert_eq!(sha256_i32_hex(&luts.id_u16),      "4a35a59aabf394adb1d83cda6d3c2e799553e35ba7e4ee55537c8add209532a7");
    }

    #[test]
    fn test_golden_l4_proofs_honest_and_cheat() {
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors");
        let honest = std::fs::read(base.join("honest_1.5b.proof")).expect("honest_1.5b.proof missing");
        let rep = verify_ts01_proof_bytes(&honest);
        assert!(rep.accepted, "expected honest proof acceptance, got {:?}", rep.failed_check);
        assert_eq!(rep.n_layers, 28);
        assert_eq!(rep.sumchecks_verified, 281);
        assert_eq!(rep.logups_verified, 4);

        let cheat = std::fs::read(base.join("cheat_last_token_1.5b.proof")).expect("cheat_last_token_1.5b.proof missing");
        let crep = verify_ts01_proof_bytes(&cheat);
        assert!(!crep.accepted, "cheat proof must be rejected");
        assert!(crep.failed_check.as_deref().unwrap_or("").contains("range_u16_logup_violation"));

        // Corrupt embed_eval (first 8 bytes after TS01 header) -> breaks L0 inter-layer chain!
        let mut tampered = honest.clone();
        let hdr_len = u32::from_le_bytes(tampered[4..8].try_into().unwrap()) as usize;
        tampered[8 + hdr_len] ^= 0x01;
        let trep = verify_ts01_proof_bytes(&tampered);
        assert!(!trep.accepted);
        assert!(trep.failed_check.as_deref().unwrap_or("").contains("L0:inter_layer_chain_broken"));
    }
}
