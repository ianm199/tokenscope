//! Zero-dependency TS01 binary parser, canonical public LUT builder, and experimental
//! uncomposed transcript/LogUp verifier.
//!
//! IMPORTANT: TS01 checks Sumcheck transcripts, residual wiring sums, Scale-Bind limb
//! identities, and LogUp RHS sums independently without full GKR backward activation
//! chaining or GPU weight openings. It is NOT sound against a custom malicious prover
//! (see `test_known_ts01_uncomposed_all_zero_forgery`). For sound verification today,
//! use deterministic exact-INT8 single-pass replay (`tokenscope/replay_auditor.py`).

use crate::m61::*;
use std::collections::HashMap;
use std::time::Instant;

const LUT_SIZE: usize = 65536;
const Q_SCALE: f64 = 16384.0;
const MAX_LAYERS: usize = 256;

pub struct PublicLuts {
    pub inv_rms_q14: Vec<i32>,
    pub silu_q9: Vec<i32>,
    pub exp_q14: Vec<i32>,
    pub id_u16: Vec<i32>,
}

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
        if n > self.b.len().saturating_sub(self.off) {
            return Err("unexpected EOF in TS01 proof".into());
        }
        let s = &self.b[self.off..self.off + n];
        self.off += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> { Ok(self.take(1)?[0]) }
    fn u16(&mut self) -> Result<u16, String> { Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn m61(&mut self, field_name: &str) -> Result<u64, String> {
        let v = self.u64()?;
        if v >= P {
            return Err(format!("non-canonical M61 field element in {}: {} >= P", field_name, v));
        }
        Ok(v)
    }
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
    let claimed_eval = c.m61("sc.claimed_eval")?;
    let fu = c.m61("sc.fu")?;
    let fv = c.m61("sc.fv")?;
    let n_rnd = c.u16()? as usize;
    if n_rnd > 64 {
        return Err(format!("sumcheck round count {} exceeds 64", n_rnd));
    }
    let mut polys = Vec::with_capacity(n_rnd);
    for _ in 0..n_rnd {
        polys.push((c.m61("sc.s0")?, c.m61("sc.s1")?, c.m61("sc.s2")?));
    }
    Ok(SumcheckProof { claimed_eval, fu, fv, polys })
}

fn read_scale_bind(c: &mut Cursor) -> Result<ScaleBindProof, String> {
    Ok(ScaleBindProof {
        num_eval: c.m61("sb.num_eval")?,
        q_eval: c.m61("sb.q_eval")?,
        rhi_eval: c.m61("sb.rhi_eval")?,
        rlo_eval: c.m61("sb.rlo_eval")?,
    })
}

fn read_logup(c: &mut Cursor) -> Result<LogUpProof, String> {
    let lhs = c.m61("lu.lhs")?;
    let rhs = c.m61("lu.rhs")?;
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
    } else if mode == 0 {
        let n_nz = c.u32()? as usize;
        if n_nz > LUT_SIZE {
            return Err(format!("sparse LogUp count {} exceeds {}", n_nz, LUT_SIZE));
        }
        nz_idx.reserve(n_nz);
        nz_cnt.reserve(n_nz);
        let mut seen = vec![false; LUT_SIZE];
        for _ in 0..n_nz {
            let idx = c.u16()?;
            if seen[idx as usize] {
                return Err(format!("duplicate sparse LogUp index {}", idx));
            }
            seen[idx as usize] = true;
            nz_idx.push(idx);
        }
        for _ in 0..n_nz {
            nz_cnt.push(c.u32()?);
        }
    } else {
        return Err(format!("unsupported LogUp mode {}", mode));
    }
    Ok(LogUpProof { lhs, rhs, nz_idx, nz_cnt })
}

enum JsonVal {
    Str(String),
    Int(i64),
    IntArr(Vec<i32>),
}

/// Strict zero-dependency JSON parser for flat TS01 header objects.
/// Rejects duplicate keys, trailing garbage, and malformed values so Rust and Python never disagree.
fn parse_flat_json_object(s: &str) -> Result<HashMap<String, JsonVal>, String> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    let skip_ws = |i: &mut usize| {
        while *i < bytes.len() && matches!(bytes[*i], b' ' | b'\t' | b'\n' | b'\r') {
            *i += 1;
        }
    };
    let parse_str = |i: &mut usize| -> Result<String, String> {
        if *i >= bytes.len() || bytes[*i] != b'"' {
            return Err("expected JSON string".into());
        }
        *i += 1;
        let mut out = String::new();
        while *i < bytes.len() {
            let b = bytes[*i];
            *i += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if *i >= bytes.len() { return Err("unterminated escape".into()); }
                let esc = bytes[*i];
                *i += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b't' => out.push('\t'),
                    b'r' => out.push('\r'),
                    _ => return Err("unsupported JSON string escape".into()),
                }
            } else {
                out.push(b as char);
            }
        }
        Err("unterminated JSON string".into())
    };
    let parse_i64 = |i: &mut usize| -> Result<i64, String> {
        let start = *i;
        if *i < bytes.len() && bytes[*i] == b'-' { *i += 1; }
        let d_start = *i;
        while *i < bytes.len() && bytes[*i].is_ascii_digit() { *i += 1; }
        if *i == d_start { return Err("expected JSON integer".into()); }
        s[start..*i].parse::<i64>().map_err(|e| format!("bad JSON integer: {}", e))
    };

    skip_ws(&mut i);
    if i >= bytes.len() || bytes[i] != b'{' { return Err("header must start with '{'".into()); }
    i += 1;
    let mut map = HashMap::new();
    skip_ws(&mut i);
    if i < bytes.len() && bytes[i] == b'}' {
        i += 1;
        skip_ws(&mut i);
        if i != bytes.len() { return Err("trailing bytes after JSON header".into()); }
        return Ok(map);
    }
    loop {
        skip_ws(&mut i);
        let key = parse_str(&mut i)?;
        if map.contains_key(&key) {
            return Err(format!("duplicate JSON header key: {}", key));
        }
        skip_ws(&mut i);
        if i >= bytes.len() || bytes[i] != b':' { return Err("expected ':' in JSON header".into()); }
        i += 1;
        skip_ws(&mut i);
        if i >= bytes.len() { return Err("unexpected EOF in JSON header".into()); }
        let val = match bytes[i] {
            b'"' => JsonVal::Str(parse_str(&mut i)?),
            b'[' => {
                i += 1;
                let mut arr = Vec::new();
                skip_ws(&mut i);
                if i < bytes.len() && bytes[i] == b']' {
                    i += 1;
                } else {
                    loop {
                        skip_ws(&mut i);
                        let n = parse_i64(&mut i)?;
                        let v32 = i32::try_from(n).map_err(|_| "i32 overflow in header array".to_string())?;
                        arr.push(v32);
                        skip_ws(&mut i);
                        if i < bytes.len() && bytes[i] == b',' {
                            i += 1;
                        } else if i < bytes.len() && bytes[i] == b']' {
                            i += 1;
                            break;
                        } else {
                            return Err("expected ',' or ']' in JSON array".into());
                        }
                    }
                }
                JsonVal::IntArr(arr)
            }
            _ => JsonVal::Int(parse_i64(&mut i)?),
        };
        map.insert(key, val);
        skip_ws(&mut i);
        if i < bytes.len() && bytes[i] == b',' {
            i += 1;
        } else if i < bytes.len() && bytes[i] == b'}' {
            i += 1;
            break;
        } else {
            return Err("expected ',' or '}' in JSON header".into());
        }
    }
    skip_ws(&mut i);
    if i != bytes.len() { return Err("trailing characters after JSON header".into()); }
    Ok(map)
}

fn parse_header(json_str: &str) -> Result<HeaderMeta, String> {
    let mut map = parse_flat_json_object(json_str)?;
    let get_str = |m: &mut HashMap<String, JsonVal>, k: &str| -> Result<String, String> {
        match m.remove(k) {
            Some(JsonVal::Str(s)) => Ok(s),
            _ => Err(format!("missing or invalid string key {}", k)),
        }
    };
    let get_usize = |m: &mut HashMap<String, JsonVal>, k: &str| -> Result<usize, String> {
        match m.remove(k) {
            Some(JsonVal::Int(v)) if v >= 0 => usize::try_from(v).map_err(|_| format!("overflow {}", k)),
            _ => Err(format!("missing or invalid uint key {}", k)),
        }
    };
    let get_arr = |m: &mut HashMap<String, JsonVal>, k: &str| -> Result<Vec<i32>, String> {
        match m.remove(k) {
            Some(JsonVal::IntArr(a)) => Ok(a),
            _ => Err(format!("missing or invalid array key {}", k)),
        }
    };

    let meta = HeaderMeta {
        model_id: get_str(&mut map, "model_id")?,
        model_digest: get_str(&mut map, "model_digest")?,
        n_layers: get_usize(&mut map, "n_layers")?,
        hidden_size: get_usize(&mut map, "hidden_size")?,
        intermediate_size: get_usize(&mut map, "intermediate_size")?,
        num_heads: get_usize(&mut map, "num_heads")?,
        num_kv_heads: get_usize(&mut map, "num_kv_heads")?,
        vocab_size: get_usize(&mut map, "vocab_size")?,
        seq_tokens: get_arr(&mut map, "seq_tokens")?,
        gen_tokens: get_arr(&mut map, "gen_tokens")?,
        claimed_max_logits: get_arr(&mut map, "claimed_max_logits")?,
    };

    if meta.n_layers == 0 || meta.n_layers > MAX_LAYERS {
        return Err(format!("invalid n_layers: {} (must be in 1..={})", meta.n_layers, MAX_LAYERS));
    }
    if meta.hidden_size == 0 || meta.intermediate_size == 0 || meta.num_heads == 0 || meta.num_kv_heads == 0 || meta.vocab_size == 0 {
        return Err("zero model dimension in header".into());
    }
    if meta.hidden_size > 65536 || meta.intermediate_size > 262144 || meta.vocab_size > 1_048_576 {
        return Err("model dimension exceeds safe verifier allocation bound".into());
    }
    if meta.hidden_size % meta.num_heads != 0 {
        return Err("hidden_size not divisible by num_heads".into());
    }
    if meta.seq_tokens.is_empty() || meta.gen_tokens.is_empty() || meta.seq_tokens.len() > 65536 || meta.gen_tokens.len() > 65536 {
        return Err("empty or oversized seq_tokens/gen_tokens".into());
    }
    if meta.claimed_max_logits.len() != meta.gen_tokens.len() {
        return Err("claimed_max_logits length mismatch".into());
    }
    Ok(meta)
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

/// Computes exact LogUp RHS sum_t m_t / (alpha - (t + beta * tab[t])) mod P using Montgomery batch inversion.
/// Returns Err if any denominator hits 0 mod P instead of silently returning 0.
fn eval_logup_rhs(nz_idx: &[u16], nz_cnt: &[u32], tab: &[i32], alpha: u64, beta: u64) -> Result<u64, String> {
    let n = nz_idx.len();
    if n == 0 { return Ok(0); }
    let mut dens = Vec::with_capacity(n);
    for &t in nz_idx {
        let tv = i32_m61(tab[t as usize]);
        let d = sub_m61(alpha, add_m61(t as u64, mul_m61(beta, tv)));
        if d == 0 {
            return Err(format!("logup_zero_denominator at index {}", t));
        }
        dens.push(d);
    }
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
    Ok(sum)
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

    let embed_eval = match c.m61("embed_eval") { Ok(v) => v, Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers) };
    let mut layers = Vec::with_capacity(meta.n_layers);
    for _ in 0..meta.n_layers {
        let (r_in, o_e, d_e, r_out) = match (c.m61("res_in"), c.m61("o_eval"), c.m61("down_eval"), c.m61("res_out")) {
            (Ok(a), Ok(b), Ok(cc), Ok(d)) => (a, b, cc, d),
            (Err(e), _, _, _) | (_, Err(e), _, _) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
                return fail(e, meta.model_id, meta.model_digest, meta.n_layers)
            }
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
            (Err(e), _, _) | (_, Err(e), _) | (_, _, Err(e)) => {
                return fail(e, meta.model_id, meta.model_digest, meta.n_layers)
            }
        };
        layers.push(LayerProof { res_in_eval: r_in, o_eval: o_e, down_eval: d_e, res_out_eval: r_out, linears, scale_binds, attn_qk: qk, attn_pv_hi: pv_hi, attn_pv_lo: pv_lo });
    }
    let lm_sc = match read_sumcheck(&mut c) { Ok(v) => v, Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers) };
    let lm_sb = match read_scale_bind(&mut c) { Ok(v) => v, Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers) };
    let lu_inv = match read_logup(&mut c) { Ok(v) => v, Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers) };
    let lu_silu = match read_logup(&mut c) { Ok(v) => v, Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers) };
    let lu_exp = match read_logup(&mut c) { Ok(v) => v, Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers) };
    let lu_rng = match read_logup(&mut c) { Ok(v) => v, Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers) };
    let (am_logits, am_max, am_hi, am_lo) = match (c.m61("am_logits"), c.m61("am_max"), c.m61("am_hi"), c.m61("am_lo")) {
        (Ok(a), Ok(b), Ok(cc), Ok(d)) => (a, b, cc, d),
        (Err(e), _, _, _) | (_, Err(e), _, _) | (_, _, Err(e), _) | (_, _, _, Err(e)) => {
            return fail(e, meta.model_id, meta.model_digest, meta.n_layers)
        }
    };
    if c.off != data.len() {
        return fail("trailing bytes in TS01 proof".into(), meta.model_id, meta.model_digest, meta.n_layers);
    }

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
        let ver_rhs = match eval_logup_rhs(&lu.nz_idx, &lu.nz_cnt, tab, alpha, beta) {
            Ok(v) => v,
            Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers),
        };
        tr.absorb_u64s(format!("lu:{}:res", name).as_bytes(), &[lu.lhs, lu.rhs]);
        if ver_rhs != lu.lhs || lu.lhs != lu.rhs {
            return fail(format!("logup_{}_mismatch", name), meta.model_id, meta.model_digest, meta.n_layers);
        }
    }

    let ver_rng_rhs = match eval_logup_rhs(&lu_rng.nz_idx, &lu_rng.nz_cnt, &luts.id_u16, alpha_rng, beta_rng) {
        Ok(v) => v,
        Err(e) => return fail(e, meta.model_id, meta.model_digest, meta.n_layers),
    };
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
        for &x in v { h.update(&x.to_le_bytes()); }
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
    fn test_parser_rejects_malformed_and_non_canonical_inputs() {
        // 1. Duplicate JSON header key
        let dup_hdr = br#"{"model_id":"x","model_id":"y","model_digest":"a","n_layers":1,"hidden_size":8,"intermediate_size":8,"num_heads":2,"num_kv_heads":2,"vocab_size":8,"seq_tokens":[1],"gen_tokens":[1],"claimed_max_logits":[0]}"#;
        let mut buf = Vec::new();
        buf.extend_from_slice(b"TS01");
        buf.extend_from_slice(&(dup_hdr.len() as u32).to_le_bytes());
        buf.extend_from_slice(dup_hdr);
        let r = verify_ts01_proof_bytes(&buf);
        assert!(!r.accepted);
        assert!(r.failed_check.unwrap().contains("duplicate JSON header key"));

        // 2. n_layers == 0 rejected
        let zero_l = br#"{"model_id":"x","model_digest":"a","n_layers":0,"hidden_size":8,"intermediate_size":8,"num_heads":2,"num_kv_heads":2,"vocab_size":8,"seq_tokens":[1],"gen_tokens":[1],"claimed_max_logits":[0]}"#;
        let mut buf2 = Vec::new();
        buf2.extend_from_slice(b"TS01");
        buf2.extend_from_slice(&(zero_l.len() as u32).to_le_bytes());
        buf2.extend_from_slice(zero_l);
        let r2 = verify_ts01_proof_bytes(&buf2);
        assert!(!r2.accepted);
        assert!(r2.failed_check.unwrap().contains("invalid n_layers"));

        // 3. Non-canonical field element >= P rejected
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vectors");
        let honest = std::fs::read(base.join("honest_1.5b.proof")).expect("honest_1.5b.proof missing");
        let mut non_canon = honest.clone();
        let hdr_len = u32::from_le_bytes(non_canon[4..8].try_into().unwrap()) as usize;
        non_canon[8 + hdr_len..16 + hdr_len].copy_from_slice(&P.to_le_bytes());
        let r3 = verify_ts01_proof_bytes(&non_canon);
        assert!(!r3.accepted);
        assert!(r3.failed_check.unwrap().contains("non-canonical M61"));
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
    }

    /// Explicitly documents the known TS01 uncomposed soundness gap:
    /// an all-zero transcript with valid round counts is accepted because TS01 does not
    /// yet wire backward GKR activations across layers. Deterministic exact-INT8 replay
    /// (`tokenscope/replay_auditor.py`) is the sound verification path today.
    #[test]
    fn test_known_ts01_uncomposed_all_zero_forgery() {
        let hdr = br#"{"model_id":"forged","model_digest":"00","n_layers":1,"hidden_size":8,"intermediate_size":8,"num_heads":2,"num_kv_heads":2,"vocab_size":8,"seq_tokens":[1,2],"gen_tokens":[999],"claimed_max_logits":[0]}"#;
        let mut b = Vec::new();
        b.extend_from_slice(b"TS01");
        b.extend_from_slice(&(hdr.len() as u32).to_le_bytes());
        b.extend_from_slice(hdr);
        b.extend_from_slice(&0u64.to_le_bytes()); // embed_eval = 0
        // 1 layer: res_in, o, down, res_out = 0
        for _ in 0..4 { b.extend_from_slice(&0u64.to_le_bytes()); }
        let push_zero_sc = |buf: &mut Vec<u8>, rounds: u16| {
            buf.extend_from_slice(&0u64.to_le_bytes()); // claimed_eval
            buf.extend_from_slice(&0u64.to_le_bytes()); // fu
            buf.extend_from_slice(&0u64.to_le_bytes()); // fv
            buf.extend_from_slice(&rounds.to_le_bytes());
            for _ in 0..rounds {
                for _ in 0..3 { buf.extend_from_slice(&0u64.to_le_bytes()); }
            }
        };
        // 7 linears (k_bits = 3 for dim 8) + 7 scale_binds
        for _ in 0..7 {
            push_zero_sc(&mut b, 3);
            for _ in 0..4 { b.extend_from_slice(&0u64.to_le_bytes()); }
        }
        // attn_qk (d_bits=3), pv_hi (s_bits=1), pv_lo (s_bits=1)
        push_zero_sc(&mut b, 3);
        push_zero_sc(&mut b, 1);
        push_zero_sc(&mut b, 1);
        // lm_head (d_bits=3) + scale_bind
        push_zero_sc(&mut b, 3);
        for _ in 0..4 { b.extend_from_slice(&0u64.to_le_bytes()); }
        // 4 empty sparse LogUps (lhs=0, rhs=0, mode=0, n_nz=0)
        for _ in 0..4 {
            b.extend_from_slice(&0u64.to_le_bytes());
            b.extend_from_slice(&0u64.to_le_bytes());
            b.push(0u8);
            b.extend_from_slice(&0u32.to_le_bytes());
        }
        // argmax (4 zeros)
        for _ in 0..4 { b.extend_from_slice(&0u64.to_le_bytes()); }

        let rep = verify_ts01_proof_bytes(&b);
        assert!(rep.accepted, "known uncomposed TS01 gap: all-zero forgery passes transcript check");
    }
}
