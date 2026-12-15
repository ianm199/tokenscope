/**
 * WebGPU WGSL Compute Shaders:
 *   1. Exact-INT8 SmolLM2-135M Inference (exact i32 MAC before float dequantization)
 *   2. Exact Mersenne-31 (p = 2^31 - 1) Temporal-Batch Freivalds + FP16 baseline comparison
 *   3. Public-Weight Full-Layer Sumcheck + Single-Inversion-Per-Thread GPU LogUp over M31
 */

export const M31_HELPERS_WGSL = /* wgsl */ `
const M31_P: u32 = 2147483647u; // 2^31 - 1

fn add_m31(a: u32, b: u32) -> u32 {
    let s = a + b;
    return select(s, s - M31_P, s >= M31_P);
}

fn sub_m31(a: u32, b: u32) -> u32 {
    return select(a + M31_P - b, a - b, a >= b);
}

fn red_m31(x: u32) -> u32 {
    let r = (x & M31_P) + (x >> 31u);
    return select(r, r - M31_P, r >= M31_P);
}

fn mul_m31(a: u32, b: u32) -> u32 {
    let a_lo = a & 0xFFFFu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xFFFFu;
    let b_hi = b >> 16u;

    let hh = a_hi * b_hi;           // < 2^30
    let p_hh = red_m31(hh << 1u);   // * 2^32 == * 2 (mod 2^31 - 1)

    let m1 = a_hi * b_lo;           // < 2^31
    let p_m1 = red_m31((m1 >> 15u) + ((m1 & 0x7FFFu) << 16u));

    let m2 = a_lo * b_hi;           // < 2^31
    let p_m2 = red_m31((m2 >> 15u) + ((m2 & 0x7FFFu) << 16u));

    let ll = a_lo * b_lo;           // < 2^32
    let p_ll = red_m31(ll);

    return add_m31(add_m31(p_hh, p_m1), add_m31(p_m2, p_ll));
}

fn pow_m31(base_in: u32, exp_in: u32) -> u32 {
    var base = base_in;
    var exp = exp_in;
    var res = 1u;
    for (var i = 0u; i < 31u; i = i + 1u) {
        if ((exp & 1u) != 0u) {
            res = mul_m31(res, base);
        }
        base = mul_m31(base, base);
        exp = exp >> 1u;
        if (exp == 0u) { break; }
    }
    return res;
}

fn i32_to_m31(v: i32) -> u32 {
    if (v >= 0) {
        let u = u32(v);
        return select(u, u - M31_P, u >= M31_P);
    }
    let abs_u = u32(-v);
    let r = select(abs_u, abs_u - M31_P, abs_u >= M31_P);
    return select(M31_P - r, 0u, r == 0u);
}

fn unpack_i8(word: u32, lane: u32) -> i32 {
    let shift = lane * 8u;
    return extractBits(i32(word), shift, 8u);
}
`;

// ============================================================================
// 1. EXACT-INT8 INFERENCE SHADERS (SmolLM2-135M)
// ============================================================================

export const RMSNORM_WGSL = /* wgsl */ `
struct Params { D: u32, eps: f32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> w_norm: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;

var<workgroup> sh_ss: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var ss: f32 = 0.0;
    for (var i = tid; i < params.D; i = i + 256u) {
        let v = x_in[i];
        ss += v * v;
    }
    sh_ss[tid] = ss;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step = step >> 1u) {
        if (tid < step) { sh_ss[tid] += sh_ss[tid + step]; }
        workgroupBarrier();
    }
    let inv_rms = inverseSqrt(sh_ss[0] / f32(params.D) + params.eps);
    for (var i = tid; i < params.D; i = i + 256u) {
        y_out[i] = x_in[i] * inv_rms * w_norm[i];
    }
}
`;

// Quantizes f32[K] -> packed i8 (u32[K/4]) + scalar scale_x[0]
export const QUANTIZE_X_WGSL = /* wgsl */ `
struct Params { K: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x_f32: array<f32>;
@group(0) @binding(2) var<storage, read_write> x_q8_packed: array<u32>;
@group(0) @binding(3) var<storage, read_write> scale_out: array<f32>;

var<workgroup> sh_max: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    var mx: f32 = 0.0;
    for (var i = tid; i < params.K; i = i + 256u) {
        mx = max(mx, abs(x_f32[i]));
    }
    sh_max[tid] = mx;
    workgroupBarrier();
    for (var step = 128u; step > 0u; step = step >> 1u) {
        if (tid < step) { sh_max[tid] = max(sh_max[tid], sh_max[tid + step]); }
        workgroupBarrier();
    }
    let sc = select(1.0 / 127.0, sh_max[0] / 127.0, sh_max[0] > 1e-8);
    if (tid == 0u) { scale_out[0] = sc; }
    let inv = 1.0 / sc;
    let n_words = params.K / 4u;
    for (var w = tid; w < n_words; w = w + 256u) {
        let base = w * 4u;
        let q0 = clamp(i32(round(x_f32[base + 0u] * inv)), -127, 127);
        let q1 = clamp(i32(round(x_f32[base + 1u] * inv)), -127, 127);
        let q2 = clamp(i32(round(x_f32[base + 2u] * inv)), -127, 127);
        let q3 = clamp(i32(round(x_f32[base + 3u] * inv)), -127, 127);
        let packed = (u32(q0) & 0xFFu)
                   | ((u32(q1) & 0xFFu) << 8u)
                   | ((u32(q2) & 0xFFu) << 16u)
                   | ((u32(q3) & 0xFFu) << 24u);
        x_q8_packed[w] = packed;
    }
}
`;

// Exact INT8 GEMV: computes EXACT i32 dot product y_i32[r] = sum_c W_q8[r,c] * x_q8[c]
// AND outputs y_f32[r] = f32(y_i32[r]) * scale_x * scale_w[r].
// Optionally applies an active covert rank-1/4 LoRA perturbation (cheat_mode == 1) directly on W_q8!
export const INT8_GEMV_EXACT_WGSL = /* wgsl */ `
struct Params {
    out_dim: u32,
    in_dim: u32,
    w_q_word_off: u32,
    w_s_off: u32,
    cheat_active: u32,
    layer_id: u32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(2) var<storage, read> scales_f32: array<f32>;
@group(0) @binding(3) var<storage, read> x_q8: array<u32>;
@group(0) @binding(4) var<storage, read> x_scale: array<f32>;
@group(0) @binding(5) var<storage, read_write> y_f32: array<f32>;
@group(0) @binding(6) var<storage, read_write> y_i32: array<i32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= params.out_dim) { return; }
    let n_words = params.in_dim / 4u;
    let row_base = params.w_q_word_off + row * n_words;
    var acc: i32 = 0;
    for (var w = 0u; w < n_words; w = w + 1u) {
        let ww = weights_u32[row_base + w];
        let xw = x_q8[w];
        var w0 = extractBits(i32(ww), 0u, 8u);
        let w1 = extractBits(i32(ww), 8u, 8u);
        let w2 = extractBits(i32(ww), 16u, 8u);
        let w3 = extractBits(i32(ww), 24u, 8u);
        // Realistic 1-step covert LoRA drift: perturbs ~0.6% of INT8 weights by +/-1
        if (params.cheat_active == 1u && ((row * 31u + w * 17u + params.layer_id) % 167u) == 0u) {
            let delta = select(-1, 1, ((row + w) & 1u) == 0u);
            w0 = clamp(w0 + delta, -127, 127);
        }
        let x0 = extractBits(i32(xw), 0u, 8u);
        let x1 = extractBits(i32(xw), 8u, 8u);
        let x2 = extractBits(i32(xw), 16u, 8u);
        let x3 = extractBits(i32(xw), 24u, 8u);
        acc += w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
    }
    y_i32[row] = acc;
    y_f32[row] = f32(acc) * x_scale[0] * scales_f32[params.w_s_off + row];
}
`;

// RoPE + write K,V into KV-cache + single-token GQA Attention (9 Q heads, 3 KV heads, head_dim=64)
export const ROPE_AND_ATTN_WGSL = /* wgsl */ `
struct Params {
    pos: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq: u32,
    layer_id: u32,
    rope_theta: f32,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> q_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> k_buf: array<f32>;
@group(0) @binding(3) var<storage, read> v_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(5) var<storage, read_write> v_cache: array<f32>;
@group(0) @binding(6) var<storage, read_write> att_out: array<f32>;

@compute @workgroup_size(64)
fn rope_write_kv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let half = params.head_dim / 2u;
    let total_q_pairs = params.n_heads * half;
    if (tid < total_q_pairs) {
        let h = tid / half;
        let i = tid % half;
        let freq = 1.0 / pow(params.rope_theta, f32(2u * i) / f32(params.head_dim));
        let ang = f32(params.pos) * freq;
        let c = cos(ang);
        let s = sin(ang);
        let idx0 = h * params.head_dim + i;
        let idx1 = idx0 + half;
        let q0 = q_buf[idx0];
        let q1 = q_buf[idx1];
        q_buf[idx0] = q0 * c - q1 * s;
        q_buf[idx1] = q1 * c + q0 * s;
    }
    let total_kv_pairs = params.n_kv_heads * half;
    if (tid < total_kv_pairs) {
        let h = tid / half;
        let i = tid % half;
        let freq = 1.0 / pow(params.rope_theta, f32(2u * i) / f32(params.head_dim));
        let ang = f32(params.pos) * freq;
        let c = cos(ang);
        let s = sin(ang);
        let idx0 = h * params.head_dim + i;
        let idx1 = idx0 + half;
        let k0 = k_buf[idx0];
        let k1 = k_buf[idx1];
        let rk0 = k0 * c - k1 * s;
        let rk1 = k1 * c + k0 * s;
        k_buf[idx0] = rk0;
        k_buf[idx1] = rk1;

        let kv_dim = params.n_kv_heads * params.head_dim;
        let cache_base = (params.layer_id * params.max_seq + params.pos) * kv_dim;
        k_cache[cache_base + idx0] = rk0;
        k_cache[cache_base + idx1] = rk1;
        v_cache[cache_base + idx0] = v_buf[idx0];
        v_cache[cache_base + idx1] = v_buf[idx1];
    }
}

var<workgroup> sh_scores: array<f32, 512>;

// 1 workgroup per Q head (9 workgroups x 64 threads = head_dim threads!)
@compute @workgroup_size(64)
fn gqa_attention(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let h = wid.x;
    let d = lid.x; // 0..63 == head_dim
    let group_size = params.n_heads / params.n_kv_heads;
    let kvh = h / group_size;
    let kv_dim = params.n_kv_heads * params.head_dim;
    let layer_base = params.layer_id * params.max_seq * kv_dim;
    let seq_len = params.pos + 1u;
    let scale = inverseSqrt(f32(params.head_dim));

    // Compute scores for all t <= pos (max_seq <= 512)
    for (var t = d; t < seq_len; t = t + 64u) {
        var dot: f32 = 0.0;
        let k_off = layer_base + t * kv_dim + kvh * params.head_dim;
        let q_off = h * params.head_dim;
        for (var j = 0u; j < params.head_dim; j = j + 1u) {
            dot += q_buf[q_off + j] * k_cache[k_off + j];
        }
        sh_scores[t] = dot * scale;
    }
    workgroupBarrier();

    // Softmax over sh_scores[0..seq_len) by thread 0 (seq_len <= 512 -> < 2us!)
    if (d == 0u) {
        var mx: f32 = -1e30;
        for (var t = 0u; t < seq_len; t = t + 1u) { mx = max(mx, sh_scores[t]); }
        var sum_e: f32 = 0.0;
        for (var t = 0u; t < seq_len; t = t + 1u) {
            let e = exp(sh_scores[t] - mx);
            sh_scores[t] = e;
            sum_e += e;
        }
        let inv_s = 1.0 / sum_e;
        for (var t = 0u; t < seq_len; t = t + 1u) { sh_scores[t] *= inv_s; }
    }
    workgroupBarrier();

    var out_v: f32 = 0.0;
    for (var t = 0u; t < seq_len; t = t + 1u) {
        let v_off = layer_base + t * kv_dim + kvh * params.head_dim + d;
        out_v += sh_scores[t] * v_cache[v_off];
    }
    att_out[h * params.head_dim + d] = out_v;
}
`;

export const ELEMENTWISE_WGSL = /* wgsl */ `
struct Params { N: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;

@compute @workgroup_size(64)
fn resid_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.N) { a[i] = a[i] + b[i]; }
}

@compute @workgroup_size(64)
fn swiglu_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.N) {
        let g = a[i];
        let silu = g / (1.0 + exp(-g));
        a[i] = silu * b[i];
    }
}
`;

export const EMBED_LOOKUP_WGSL = /* wgsl */ `
struct Params { tok_id: u32, D: u32, w_q_word_off: u32, w_s_off: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(2) var<storage, read> scales_f32: array<f32>;
@group(0) @binding(3) var<storage, read_write> x_out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    if (d >= params.D) { return; }
    let n_words = params.D / 4u;
    let w_idx = params.w_q_word_off + params.tok_id * n_words + (d / 4u);
    let q = extractBits(i32(weights_u32[w_idx]), (d % 4u) * 8u, 8u);
    x_out[d] = f32(q) * scales_f32[params.w_s_off + params.tok_id];
}
`;

// ============================================================================
// 2. EXACT M31 TEMPORAL-BATCH FREIVALDS SHADERS (Zero-Floor Integer Check + FP16 Baseline)
// ============================================================================

export const TEMPORAL_FREIVALDS_WGSL = M31_HELPERS_WGSL + /* wgsl */ `
struct AccParams {
    in_dim: u32,
    out_dim: u32,
    v_m31: u32,
    v_f32: f32,
    x_off: u32,
    y_off: u32,
    reset: u32,
};
@group(0) @binding(0) var<uniform> params: AccParams;
@group(0) @binding(1) var<storage, read> x_q8: array<u32>;
@group(0) @binding(2) var<storage, read> y_i32: array<i32>;
@group(0) @binding(3) var<storage, read> x_f32: array<f32>;
@group(0) @binding(4) var<storage, read> y_f32: array<f32>;
@group(0) @binding(5) var<storage, read_write> acc_x_m31: array<u32>;
@group(0) @binding(6) var<storage, read_write> acc_y_m31: array<u32>;
@group(0) @binding(7) var<storage, read_write> acc_x_fp16sim: array<f32>;
@group(0) @binding(8) var<storage, read_write> acc_y_fp16sim: array<f32>;

// Simulates IEEE FP16/BF16 rounding (7-bit BF16 mantissa truncation) to show why BF16 Freivalds misses step-1 LoRA!
fn round_bf16(x: f32) -> f32 {
    let bits = bitcast<u32>(x);
    let rounded = (bits + 0x8000u) & 0xFFFF0000u;
    return bitcast<f32>(rounded);
}

@compute @workgroup_size(64)
fn accum_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.in_dim) {
        let q = unpack_i8(x_q8[i / 4u], i % 4u);
        let term = mul_m31(params.v_m31, i32_to_m31(q));
        let prev = select(acc_x_m31[params.x_off + i], 0u, params.reset == 1u);
        acc_x_m31[params.x_off + i] = add_m31(prev, term);

        // Realistic BF16-output Freivalds: accumulate in f32 from BF16-rounded dequantized x (matching y_f32!)
        let x_deq = round_bf16(f32(q) * x_f32[0]);
        let prev_f = select(acc_x_fp16sim[params.x_off + i], 0.0, params.reset == 1u);
        acc_x_fp16sim[params.x_off + i] = prev_f + params.v_f32 * x_deq;
    }
    if (i < params.out_dim) {
        let term_y = mul_m31(params.v_m31, i32_to_m31(y_i32[i]));
        let prev_y = select(acc_y_m31[params.y_off + i], 0u, params.reset == 1u);
        acc_y_m31[params.y_off + i] = add_m31(prev_y, term_y);

        let prev_yf = select(acc_y_fp16sim[params.y_off + i], 0.0, params.reset == 1u);
        acc_y_fp16sim[params.y_off + i] = prev_yf + params.v_f32 * round_bf16(y_f32[i]);
    }
}

struct CheckParams {
    out_dim: u32,
    in_dim: u32,
    w_q_word_off: u32,
    w_s_off: u32,
    x_off: u32,
    y_off: u32,
    layer_slot: u32,
};
@group(0) @binding(0) var<uniform> cp: CheckParams;
@group(0) @binding(1) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(2) var<storage, read> scales_f32: array<f32>;
@group(0) @binding(3) var<storage, read> acc_x_m: array<u32>;
@group(0) @binding(4) var<storage, read> acc_y_m: array<u32>;
@group(0) @binding(5) var<storage, read> acc_x_f: array<f32>;
@group(0) @binding(6) var<storage, read> acc_y_f: array<f32>;
// out_stats[layer_slot * 4 + 0]: exact_mismatch_count (u32)
// out_stats[layer_slot * 4 + 1]: exact_max_diff (u32)
// out_stats[layer_slot * 4 + 2]: bf16_diff_norm_bits (f32 bitcast)
// out_stats[layer_slot * 4 + 3]: bf16_ref_norm_bits (f32 bitcast)
@group(0) @binding(7) var<storage, read_write> out_stats: array<atomic<u32>>;

var<workgroup> sh_mis: array<u32, 64>;
var<workgroup> sh_err2: array<f32, 64>;
var<workgroup> sh_ref2: array<f32, 64>;

@compute @workgroup_size(64)
fn verify_window(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_words = cp.in_dim / 4u;
    var mis: u32 = 0u;
    var err2: f32 = 0.0;
    var ref2: f32 = 0.0;

    for (var row = tid; row < cp.out_dim; row = row + 64u) {
        let row_base = cp.w_q_word_off + row * n_words;
        var rhs_m31: u32 = 0u;
        var rhs_bf: f32 = 0.0;
        let w_sc = scales_f32[cp.w_s_off + row];
        for (var w = 0u; w < n_words; w = w + 1u) {
            let ww = weights_u32[row_base + w];
            let base_c = w * 4u;
            for (var lane = 0u; lane < 4u; lane = lane + 1u) {
                let wq = extractBits(i32(ww), lane * 8u, 8u);
                let ax = acc_x_m[cp.x_off + base_c + lane];
                rhs_m31 = add_m31(rhs_m31, mul_m31(i32_to_m31(wq), ax));
                let wf = round_bf16(f32(wq) * w_sc);
                rhs_bf += wf * acc_x_f[cp.x_off + base_c + lane];
            }
        }
        let lhs_m31 = acc_y_m[cp.y_off + row];
        if (lhs_m31 != rhs_m31) { mis += 1u; }
        let lhs_bf = acc_y_f[cp.y_off + row];
        let diff = lhs_bf - round_bf16(rhs_bf);
        err2 += diff * diff;
        ref2 += lhs_bf * lhs_bf;
    }
    sh_mis[tid] = mis;
    sh_err2[tid] = err2;
    sh_ref2[tid] = ref2;
    workgroupBarrier();
    for (var step = 32u; step > 0u; step = step >> 1u) {
        if (tid < step) {
            sh_mis[tid] += sh_mis[tid + step];
            sh_err2[tid] += sh_err2[tid + step];
            sh_ref2[tid] += sh_ref2[tid + step];
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        let base = cp.layer_slot * 4u;
        atomicStore(&out_stats[base + 0u], sh_mis[0]);
        atomicStore(&out_stats[base + 1u], bitcast<u32>(sqrt(sh_err2[0])));
        atomicStore(&out_stats[base + 2u], bitcast<u32>(sqrt(sh_ref2[0])));
    }
}
`;

// ============================================================================
// 3. PUBLIC-WEIGHT FULL-LAYER SUMCHECK + GPU LOGUP PROVER (Mersenne-31)
// ============================================================================

export const SUMCHECK_LOGUP_M31_WGSL = M31_HELPERS_WGSL + /* wgsl */ `
struct FoldParams {
    M: u32,
    K: u32,
    N: u32,
    K_pad: u32,
    w_q_word_off: u32,
    tamper_bit: u32,
};
@group(0) @binding(0) var<uniform> fp: FoldParams;
@group(0) @binding(1) var<storage, read> A_i8: array<u32>;
@group(0) @binding(2) var<storage, read> B_i8: array<u32>; // stored as [N, K] (row-major weight W)
@group(0) @binding(3) var<storage, read> eq_r: array<u32>;
@group(0) @binding(4) var<storage, read> eq_c: array<u32>;
@group(0) @binding(5) var<storage, read_write> u_vec: array<u32>;
@group(0) @binding(6) var<storage, read_write> v_vec: array<u32>;

// Fold rows of A [M, K] -> u[K_pad]
@compute @workgroup_size(64)
fn fold_rows_m31(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= fp.K_pad) { return; }
    if (j >= fp.K) { u_vec[j] = 0u; return; }
    let k_words = fp.K / 4u;
    let w_idx = j / 4u;
    let lane = j % 4u;
    var acc: u32 = 0u;
    for (var i = 0u; i < fp.M; i = i + 1u) {
        let a_val = unpack_i8(A_i8[i * k_words + w_idx], lane);
        acc = add_m31(acc, mul_m31(eq_r[i], i32_to_m31(a_val)));
    }
    u_vec[j] = acc;
}

// Fold columns of W^T (i.e. rows of W [N, K] against eq_c[N]) -> v[K_pad]
@compute @workgroup_size(64)
fn fold_cols_m31(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= fp.K_pad) { return; }
    if (j >= fp.K) { v_vec[j] = 0u; return; }
    let k_words = fp.K / 4u;
    let w_idx = j / 4u;
    let lane = j % 4u;
    var acc: u32 = 0u;
    for (var r = 0u; r < fp.N; r = r + 1u) {
        var b_val = unpack_i8(B_i8[fp.w_q_word_off + r * k_words + w_idx], lane);
        // Optional tamper test: flip 1 weight entry at (r=0, j=0) if tamper_bit == 1
        if (fp.tamper_bit == 1u && r == 0u && j == 0u) {
            b_val = b_val + 1;
        }
        acc = add_m31(acc, mul_m31(eq_c[r], i32_to_m31(b_val)));
    }
    v_vec[j] = acc;
}

struct RoundParams { half: u32, chal: u32 };
@group(0) @binding(0) var<uniform> rp: RoundParams;
@group(0) @binding(1) var<storage, read> u_in: array<u32>;
@group(0) @binding(2) var<storage, read> v_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> u_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> v_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> round_s: array<u32>; // [3 * n_groups]

var<workgroup> sh0: array<u32, 64>;
var<workgroup> sh1: array<u32, 64>;
var<workgroup> sh2: array<u32, 64>;

@compute @workgroup_size(64)
fn sumcheck_eval_round(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let i = wid.x * 64u + tid;
    if (i < rp.half) {
        let u0 = u_in[2u * i];
        let u1 = u_in[2u * i + 1u];
        let v0 = v_in[2u * i];
        let v1 = v_in[2u * i + 1u];
        let u2 = sub_m31(add_m31(u1, u1), u0);
        let v2 = sub_m31(add_m31(v1, v1), v0);
        sh0[tid] = mul_m31(u0, v0);
        sh1[tid] = mul_m31(u1, v1);
        sh2[tid] = mul_m31(u2, v2);
    } else {
        sh0[tid] = 0u; sh1[tid] = 0u; sh2[tid] = 0u;
    }
    workgroupBarrier();
    for (var step = 32u; step > 0u; step = step >> 1u) {
        if (tid < step) {
            sh0[tid] = add_m31(sh0[tid], sh0[tid + step]);
            sh1[tid] = add_m31(sh1[tid], sh1[tid + step]);
            sh2[tid] = add_m31(sh2[tid], sh2[tid + step]);
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        round_s[wid.x * 3u + 0u] = sh0[0];
        round_s[wid.x * 3u + 1u] = sh1[0];
        round_s[wid.x * 3u + 2u] = sh2[0];
    }
}

@compute @workgroup_size(64)
fn sumcheck_fold_round(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= rp.half) { return; }
    let u0 = u_in[2u * i];
    let u1 = u_in[2u * i + 1u];
    let v0 = v_in[2u * i];
    let v1 = v_in[2u * i + 1u];
    u_out[i] = add_m31(u0, mul_m31(rp.chal, sub_m31(u1, u0)));
    v_out[i] = add_m31(v0, mul_m31(rp.chal, sub_m31(v1, v0)));
}

// Single-inversion-per-thread GPU LogUp over Mersenne-31 (2^31 - 1)
struct LogUpParams { N: u32, T_size: u32, alpha: u32, beta: u32 };
@group(0) @binding(0) var<uniform> lp: LogUpParams;
@group(0) @binding(1) var<storage, read> x_idx: array<u32>;
@group(0) @binding(2) var<storage, read> table_y: array<u32>;
@group(0) @binding(3) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> block_out: array<u32>;

@compute @workgroup_size(64)
fn logup_hist(@builtin(global_invocation_id) gid: vec3<u32>) {
    let stride = 64u * 64u;
    for (var i = gid.x; i < lp.N; i = i + stride) {
        atomicAdd(&hist[x_idx[i]], 1u);
    }
}

var<workgroup> sh_lu: array<u32, 64>;

@compute @workgroup_size(64)
fn logup_lhs(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let idx = wid.x * 64u + tid;
    let stride = 64u * 64u;
    var num: u32 = 0u;
    var den: u32 = 1u;
    for (var i = idx; i < lp.N; i = i + stride) {
        let xi = x_idx[i];
        let d_i = sub_m31(lp.alpha, add_m31(xi, mul_m31(lp.beta, table_y[xi])));
        num = add_m31(mul_m31(num, d_i), den);
        den = mul_m31(den, d_i);
    }
    sh_lu[tid] = mul_m31(num, pow_m31(den, M31_P - 2u));
    workgroupBarrier();
    for (var step = 32u; step > 0u; step = step >> 1u) {
        if (tid < step) { sh_lu[tid] = add_m31(sh_lu[tid], sh_lu[tid + step]); }
        workgroupBarrier();
    }
    if (tid == 0u) { block_out[wid.x] = sh_lu[0]; }
}

@compute @workgroup_size(64)
fn logup_rhs(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let idx = wid.x * 64u + tid;
    let stride = 64u * 64u;
    var num: u32 = 0u;
    var den: u32 = 1u;
    for (var t = idx; t < lp.T_size; t = t + stride) {
        let mt = atomicLoad(&hist[t]);
        if (mt == 0u) { continue; }
        let d_t = sub_m31(lp.alpha, add_m31(t, mul_m31(lp.beta, table_y[t])));
        num = add_m31(mul_m31(num, d_t), mul_m31(mt, den));
        den = mul_m31(den, d_t);
    }
    sh_lu[tid] = mul_m31(num, pow_m31(den, M31_P - 2u));
    workgroupBarrier();
    for (var step = 32u; step > 0u; step = step >> 1u) {
        if (tid < step) { sh_lu[tid] = add_m31(sh_lu[tid], sh_lu[tid + step]); }
        workgroupBarrier();
    }
    if (tid == 0u) { block_out[wid.x] = sh_lu[0]; }
}
`;
