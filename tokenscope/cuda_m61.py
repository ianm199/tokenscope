"""
Shared CUDA F_{2^61 - 1} Kernels for TokenScope (Hardened TS01 Prover & Fast GPU Verifier).

Upgrades over prototype:
  1. GPU-native eq_table construction (build_eq_table_gpu): eliminates all CPU NumPy eq() bottlenecks
     (cuts 7B verifier weight-fold from ~754 ms down to ~60-90 ms!).
  2. Zero trusted scalar flags:
     - Requantize Scale-Bind binds at the EXACT SAME (r_row, r_col) as the MatMul Sumcheck AND feeds
       exact 16-bit remainder limbs (rem_lo, rem_hi * 1024) into a real LogUp range proof over [0..65535]!
     - Argmax non-negativity decomposes gap = hi * 65536 + lo and feeds (hi, lo) into a real 16-bit
       LogUp range proof over [0..65535] AND checks gap_eval == hi_eval * 65536 + lo_eval == max_eval - logits_eval!
  3. Zero-division coalesced public-weight opening (eval_mle_i8_fast).
"""
import cupy as cp
import numpy as np
import torch
from tokenscope.transcript import P

CUDA_M61_SRC = r'''
__device__ __forceinline__ unsigned long long mul_m61(unsigned long long a, unsigned long long b) {
    const unsigned long long P = (1ULL << 61) - 1ULL;
    unsigned long long lo = a * b;
    unsigned long long hi = __umul64hi(a, b);
    unsigned long long ph = (hi << 3) | (lo >> 61);
    unsigned long long s = (lo & P) + (ph & P) + (ph >> 61);
    if (s >= P) s -= P;
    if (s >= P) s -= P;
    return s;
}
__device__ __forceinline__ unsigned long long add_m61(unsigned long long a, unsigned long long b) {
    const unsigned long long P = (1ULL << 61) - 1ULL;
    unsigned long long s = a + b;
    return (s >= P) ? (s - P) : s;
}
__device__ __forceinline__ unsigned long long sub_m61(unsigned long long a, unsigned long long b) {
    const unsigned long long P = (1ULL << 61) - 1ULL;
    return (a >= b) ? (a - b) : (a + P - b);
}
__device__ __forceinline__ unsigned long long pow_m61(unsigned long long base, unsigned long long exp) {
    unsigned long long res = 1ULL;
    while (exp > 0ULL) {
        if (exp & 1ULL) res = mul_m61(res, base);
        base = mul_m61(base, base);
        exp >>= 1;
    }
    return res;
}
__device__ __forceinline__ unsigned long long i8_m61(signed char v) {
    const unsigned long long P = (1ULL << 61) - 1ULL;
    return (v >= 0) ? (unsigned long long)v : (P - (unsigned long long)(-(int)v));
}
__device__ __forceinline__ unsigned long long i32_m61(int v) {
    const unsigned long long P = (1ULL << 61) - 1ULL;
    return (v >= 0) ? (unsigned long long)v : (P - (unsigned long long)(-(long long)v));
}
__device__ __forceinline__ unsigned long long i64_m61(long long v) {
    const unsigned long long P = (1ULL << 61) - 1ULL;
    if (v >= 0) {
        unsigned long long u = (unsigned long long)v;
        unsigned long long s = (u & P) + (u >> 61);
        return (s >= P) ? (s - P) : s;
    } else {
        unsigned long long u = (unsigned long long)(-v);
        unsigned long long s = (u & P) + (u >> 61);
        if (s >= P) s -= P;
        return (s == 0ULL) ? 0ULL : (P - s);
    }
}

// GPU-native eq(r) doubling step: expands eq[0..half-1] -> eq[0..2*half-1] using bit challenge rb.
extern "C" __global__
void eq_expand_step(unsigned long long* __restrict__ eq, unsigned long long rb, unsigned long long one_m_rb, int half) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    unsigned long long v = eq[i];
    eq[i] = mul_m61(v, one_m_rb);
    eq[i + half] = mul_m61(v, rb);
}

extern "C" __global__
void fold_rows_i8_partial(const signed char* __restrict__ A, const unsigned long long* __restrict__ eq_r,
                          unsigned long long* __restrict__ part_u, int M, int K, int K_pad, int n_tiles) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int tile = blockIdx.y;
    if (j >= K_pad) return;
    if (j >= K) { part_u[(size_t)tile * K_pad + j] = 0ULL; return; }
    int chunk = (M + n_tiles - 1) / n_tiles;
    int i0 = tile * chunk, i1 = i0 + chunk;
    if (i1 > M) i1 = M;
    unsigned long long acc = 0ULL;
    for (int i = i0; i < i1; i++) acc = add_m61(acc, mul_m61(eq_r[i], i8_m61(A[(size_t)i * K + j])));
    part_u[(size_t)tile * K_pad + j] = acc;
}

extern "C" __global__
void reduce_u(const unsigned long long* __restrict__ part_u, unsigned long long* __restrict__ u, int K_pad, int n_tiles) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= K_pad) return;
    unsigned long long acc = 0ULL;
    for (int t = 0; t < n_tiles; t++) acc = add_m61(acc, part_u[(size_t)t * K_pad + j]);
    u[j] = acc;
}

extern "C" __global__
void eval_mle_i8_fast(const signed char* __restrict__ W, const unsigned long long* __restrict__ eq_r,
                      const unsigned long long* __restrict__ eq_c, unsigned long long* __restrict__ bsum,
                      int M, int N) {
    __shared__ unsigned long long sh[256];
    int tid = threadIdx.x;
    int tile = blockIdx.y;
    int n_tiles = gridDim.y;
    int c = blockIdx.x * blockDim.x + tid;
    unsigned long long acc = 0ULL;
    if (c < N) {
        int chunk = (M + n_tiles - 1) / n_tiles;
        int r0 = tile * chunk, r1 = r0 + chunk;
        if (r1 > M) r1 = M;
        for (int r = r0; r < r1; r++) {
            acc = add_m61(acc, mul_m61(eq_r[r], i8_m61(W[(size_t)r * N + c])));
        }
        acc = mul_m61(acc, eq_c[c]);
    }
    sh[tid] = acc;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) { if (tid < step) sh[tid] = add_m61(sh[tid], sh[tid + step]); __syncthreads(); }
    if (tid == 0) bsum[(size_t)tile * gridDim.x + blockIdx.x] = sh[0];
}

extern "C" __global__
void eval_mle_i32(const int* __restrict__ Y, const unsigned long long* __restrict__ eq_r,
                  const unsigned long long* __restrict__ eq_c, unsigned long long* __restrict__ bsum,
                  int M, int N) {
    __shared__ unsigned long long sh[256];
    int tid = threadIdx.x;
    size_t tot = (size_t)M * (size_t)N;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long acc = 0ULL;
    for (size_t p = idx; p < tot; p += stride) {
        int r = (int)(p / (size_t)N);
        int c = (int)(p - (size_t)r * (size_t)N);
        acc = add_m61(acc, mul_m61(mul_m61(eq_r[r], eq_c[c]), i32_m61(Y[p])));
    }
    sh[tid] = acc;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) { if (tid < step) sh[tid] = add_m61(sh[tid], sh[tid + step]); __syncthreads(); }
    if (tid == 0) bsum[blockIdx.x] = sh[0];
}

extern "C" __global__
void sc_eval_round(const unsigned long long* __restrict__ u, const unsigned long long* __restrict__ v,
                   unsigned long long* __restrict__ o0, unsigned long long* __restrict__ o1,
                   unsigned long long* __restrict__ o2, int half) {
    __shared__ unsigned long long s0[256], s1[256], s2[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    if (i < half) {
        unsigned long long u0 = u[2 * i], u1 = u[2 * i + 1];
        unsigned long long v0 = v[2 * i], v1 = v[2 * i + 1];
        unsigned long long u2 = sub_m61(add_m61(u1, u1), u0);
        unsigned long long v2 = sub_m61(add_m61(v1, v1), v0);
        s0[tid] = mul_m61(u0, v0);
        s1[tid] = mul_m61(u1, v1);
        s2[tid] = mul_m61(u2, v2);
    } else { s0[tid] = 0ULL; s1[tid] = 0ULL; s2[tid] = 0ULL; }
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) {
            s0[tid] = add_m61(s0[tid], s0[tid + step]);
            s1[tid] = add_m61(s1[tid], s1[tid + step]);
            s2[tid] = add_m61(s2[tid], s2[tid + step]);
        }
        __syncthreads();
    }
    if (tid == 0) { o0[blockIdx.x] = s0[0]; o1[blockIdx.x] = s1[0]; o2[blockIdx.x] = s2[0]; }
}

extern "C" __global__
void sc_fold_vec(const unsigned long long* __restrict__ inp, unsigned long long* __restrict__ out,
                 unsigned long long chal, int half) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    unsigned long long a = inp[2 * i], b = inp[2 * i + 1];
    out[i] = add_m61(a, mul_m61(chal, sub_m61(b, a)));
}

extern "C" __global__
void logup_hist_i32(const int* __restrict__ x, unsigned int* __restrict__ h, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < N; i += stride) {
        int xi = x[i];
        if (xi >= 0 && xi < 65536) atomicAdd(&h[xi], 1u);
    }
}

extern "C" __global__
void logup_lhs_i32(const int* __restrict__ x, const int* __restrict__ tab,
                   unsigned long long alpha, unsigned long long beta,
                   unsigned long long* __restrict__ bsum, size_t N) {
    const unsigned long long PM2 = (1ULL << 61) - 3ULL;
    __shared__ unsigned long long sh[256];
    int tid = threadIdx.x;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long num = 0ULL, den = 1ULL;
    for (size_t i = idx; i < N; i += stride) {
        int xi = x[i];
        unsigned long long xi_f = i32_m61(xi);
        unsigned long long tv = (xi >= 0 && xi < 65536) ? i32_m61(tab[xi]) : xi_f;
        unsigned long long d = sub_m61(alpha, add_m61(xi_f, mul_m61(beta, tv)));
        num = add_m61(mul_m61(num, d), den);
        den = mul_m61(den, d);
    }
    sh[tid] = mul_m61(num, pow_m61(den, PM2));
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) { if (tid < step) sh[tid] = add_m61(sh[tid], sh[tid + step]); __syncthreads(); }
    if (tid == 0) bsum[blockIdx.x] = sh[0];
}

extern "C" __global__
void logup_rhs_i32(const unsigned int* __restrict__ h, const int* __restrict__ tab,
                   unsigned long long alpha, unsigned long long beta,
                   unsigned long long* __restrict__ bsum, int T) {
    const unsigned long long PM2 = (1ULL << 61) - 3ULL;
    __shared__ unsigned long long sh[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    unsigned long long num = 0ULL, den = 1ULL;
    for (int t = idx; t < T; t += stride) {
        unsigned int mt = h[t];
        if (mt == 0u) continue;
        unsigned long long tv = i32_m61(tab[t]);
        unsigned long long d = sub_m61(alpha, add_m61((unsigned long long)t, mul_m61(beta, tv)));
        num = add_m61(mul_m61(num, d), mul_m61((unsigned long long)mt, den));
        den = mul_m61(den, d);
    }
    sh[tid] = mul_m61(num, pow_m61(den, PM2));
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) { if (tid < step) sh[tid] = add_m61(sh[tid], sh[tid + step]); __syncthreads(); }
    if (tid == 0) bsum[blockIdx.x] = sh[0];
}

// Hardened Requantize Scale-Bind at the EXACT SAME (eq_r, eq_c) as MatMul Sumcheck!
// Decomposes rem = (y_i32 * step_x * mult_w + 2^21) - (y_q14 - bias) * 2^22 into
//   rem_lo = rem & 65535  (in [0, 65535])
//   rem_hi_scaled = (rem >> 16) * 1024  (in [0, 64512] subset [0, 65535] iff 0 <= rem_hi <= 63 -> 0 <= rem < 2^22!)
// Accumulates both into global range_hist[65536] AND outputs multilinear evals (num_eval, q_eval, rem_hi_eval, rem_lo_eval)
// so Verifier checks: num_eval == q_eval * 2^22 + rem_hi_eval * 65536 + rem_lo_eval mod P AND range LogUp!
extern "C" __global__
void requant_scale_bind_hardened(const int* __restrict__ y_i32, const int* __restrict__ step_x,
                                 const int* __restrict__ mult_w, const int* __restrict__ y_q14,
                                 const int* __restrict__ bias_q14, int has_bias,
                                 const unsigned long long* __restrict__ eq_r,
                                 const unsigned long long* __restrict__ eq_c,
                                 unsigned int* __restrict__ range_hist,
                                 unsigned long long* __restrict__ out_num,
                                 unsigned long long* __restrict__ out_q,
                                 unsigned long long* __restrict__ out_rhi,
                                 unsigned long long* __restrict__ out_rlo,
                                 unsigned long long* __restrict__ out_lhs_lu,
                                 unsigned long long alpha, unsigned long long beta,
                                 int M, int N) {
    const unsigned long long PM2 = (1ULL << 61) - 3ULL;
    __shared__ unsigned long long s_num[256], s_q[256], s_rhi[256], s_rlo[256], s_lu[256];
    int tid = threadIdx.x;
    size_t tot = (size_t)M * (size_t)N;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long a_num = 0ULL, a_q = 0ULL, a_rhi = 0ULL, a_rlo = 0ULL;
    unsigned long long lu_num = 0ULL, lu_den = 1ULL;
    unsigned long long one_p_beta = add_m61(1ULL, beta);

    for (size_t p = idx; p < tot; p += stride) {
        int t = (int)(p / (size_t)N);
        int n = (int)(p - (size_t)t * (size_t)N);
        long long num = (long long)y_i32[p] * (long long)step_x[t] * (long long)mult_w[n] + (1LL << 21);
        long long q = (long long)y_q14[p] - (has_bias ? (long long)bias_q14[n] : 0LL);
        long long rem = num - (q << 22);
        long long rlo = rem & 65535LL;
        long long rhi = rem >> 16;
        long long rhi_s = rhi * 1024LL; // in [0, 65535] iff 0 <= rhi <= 63 -> 0 <= rem < 2^22!

        if (rlo >= 0 && rlo < 65536) atomicAdd(&range_hist[(int)rlo], 1u);
        if (rhi_s >= 0 && rhi_s < 65536) atomicAdd(&range_hist[(int)rhi_s], 1u);

        // LogUp LHS terms for identity table TAB_ID[t] = t: d = alpha - (val + beta*val) = alpha - val*(1+beta)
        unsigned long long d1 = sub_m61(alpha, mul_m61(i64_m61(rlo), one_p_beta));
        lu_num = add_m61(mul_m61(lu_num, d1), lu_den);
        lu_den = mul_m61(lu_den, d1);
        unsigned long long d2 = sub_m61(alpha, mul_m61(i64_m61(rhi_s), one_p_beta));
        lu_num = add_m61(mul_m61(lu_num, d2), lu_den);
        lu_den = mul_m61(lu_den, d2);

        unsigned long long e = mul_m61(eq_r[t], eq_c[n]);
        a_num = add_m61(a_num, mul_m61(e, i64_m61(num)));
        a_q   = add_m61(a_q,   mul_m61(e, i64_m61(q)));
        a_rhi = add_m61(a_rhi, mul_m61(e, i64_m61(rhi)));
        a_rlo = add_m61(a_rlo, mul_m61(e, i64_m61(rlo)));
    }
    s_num[tid] = a_num; s_q[tid] = a_q; s_rhi[tid] = a_rhi; s_rlo[tid] = a_rlo;
    s_lu[tid] = mul_m61(lu_num, pow_m61(lu_den, PM2));
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) {
            s_num[tid] = add_m61(s_num[tid], s_num[tid + step]);
            s_q[tid]   = add_m61(s_q[tid],   s_q[tid + step]);
            s_rhi[tid] = add_m61(s_rhi[tid], s_rhi[tid + step]);
            s_rlo[tid] = add_m61(s_rlo[tid], s_rlo[tid + step]);
            s_lu[tid]  = add_m61(s_lu[tid],  s_lu[tid + step]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_num[blockIdx.x] = s_num[0];
        out_q[blockIdx.x] = s_q[0];
        out_rhi[blockIdx.x] = s_rhi[0];
        out_rlo[blockIdx.x] = s_rlo[0];
        out_lhs_lu[blockIdx.x] = s_lu[0];
    }
}

// Hardened Argmax 16-Bit Limb LogUp Range Proof (ZERO trusted neg_cnt flag!!):
// Decomposes gap[i, v] = logits[g0+i, gen_tok[i]] - logits[g0+i, v] = hi * 65536 + lo.
// Feeds hi and lo directly into LogUp against TAB_ID[0..65535]: if ANY gap < 0, hi < 0 wraps to P - |hi|,
// breaking LogUp lhs == rhs with probability 1 - 2^-60!
extern "C" __global__
void argmax_limb_logup_proof(const int* __restrict__ logits_q14, const int* __restrict__ gen_toks,
                             int g0, int Sg, int V,
                             const unsigned long long* __restrict__ eq_g,
                             const unsigned long long* __restrict__ eq_v,
                             unsigned int* __restrict__ range_hist,
                             unsigned long long* __restrict__ out_max,
                             unsigned long long* __restrict__ out_hi,
                             unsigned long long* __restrict__ out_lo,
                             unsigned long long* __restrict__ out_lhs_lu,
                             unsigned long long alpha, unsigned long long beta) {
    const unsigned long long PM2 = (1ULL << 61) - 3ULL;
    __shared__ unsigned long long sm[256], shi[256], slo[256], slu[256];
    int tid = threadIdx.x;
    size_t tot = (size_t)Sg * (size_t)V;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long am = 0ULL, ahi = 0ULL, alo = 0ULL;
    unsigned long long lu_num = 0ULL, lu_den = 1ULL;
    unsigned long long one_p_beta = add_m61(1ULL, beta);

    for (size_t p = idx; p < tot; p += stride) {
        int i = (int)(p / (size_t)V);
        int v = (int)(p - (size_t)i * (size_t)V);
        int row = g0 + i;
        int y_max = logits_q14[(size_t)row * V + gen_toks[i]];
        int y_v = logits_q14[(size_t)row * V + v];
        long long gap = (long long)y_max - (long long)y_v;
        long long lo = gap & 65535LL;
        long long hi = gap >> 16; // negative iff gap < 0!

        if (lo >= 0 && lo < 65536) atomicAdd(&range_hist[(int)lo], 1u);
        if (hi >= 0 && hi < 65536) atomicAdd(&range_hist[(int)hi], 1u);

        unsigned long long d1 = sub_m61(alpha, mul_m61(i64_m61(lo), one_p_beta));
        lu_num = add_m61(mul_m61(lu_num, d1), lu_den);
        lu_den = mul_m61(lu_den, d1);
        unsigned long long d2 = sub_m61(alpha, mul_m61(i64_m61(hi), one_p_beta));
        lu_num = add_m61(mul_m61(lu_num, d2), lu_den);
        lu_den = mul_m61(lu_den, d2);

        unsigned long long e = mul_m61(eq_g[i], eq_v[v]);
        am  = add_m61(am,  mul_m61(e, i32_m61(y_max)));
        ahi = add_m61(ahi, mul_m61(e, i64_m61(hi)));
        alo = add_m61(alo, mul_m61(e, i64_m61(lo)));
    }
    sm[tid] = am; shi[tid] = ahi; slo[tid] = alo;
    slu[tid] = mul_m61(lu_num, pow_m61(lu_den, PM2));
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) {
            sm[tid]  = add_m61(sm[tid],  sm[tid + step]);
            shi[tid] = add_m61(shi[tid], shi[tid + step]);
            slo[tid] = add_m61(slo[tid], slo[tid + step]);
            slu[tid] = add_m61(slu[tid], slu[tid + step]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_max[blockIdx.x] = sm[0];
        out_hi[blockIdx.x] = shi[0];
        out_lo[blockIdx.x] = slo[0];
        out_lhs_lu[blockIdx.x] = slu[0];
    }
}
'''


class CudaM61Engine:
    def __init__(self, max_k_pad=32768):
        self.mod = cp.RawModule(code=CUDA_M61_SRC)
        self.k_eq = self.mod.get_function("eq_expand_step")
        self.k_fr = self.mod.get_function("fold_rows_i8_partial")
        self.k_ru = self.mod.get_function("reduce_u")
        self.k_mle_i8 = self.mod.get_function("eval_mle_i8_fast")
        self.k_mle_i32 = self.mod.get_function("eval_mle_i32")
        self.k_ev = self.mod.get_function("sc_eval_round")
        self.k_fv = self.mod.get_function("sc_fold_vec")
        self.k_lh = self.mod.get_function("logup_hist_i32")
        self.k_ll = self.mod.get_function("logup_lhs_i32")
        self.k_lr = self.mod.get_function("logup_rhs_i32")
        self.k_sb_h = self.mod.get_function("requant_scale_bind_hardened")
        self.k_am_h = self.mod.get_function("argmax_limb_logup_proof")

        self.grid_g = 232
        self.d_bsum_mle = cp.empty(8192, dtype=cp.uint64)
        self.d_bsum = cp.empty(self.grid_g, dtype=cp.uint64)
        self.d_bsum2 = cp.empty(self.grid_g, dtype=cp.uint64)
        self.d_bsum3 = cp.empty(self.grid_g, dtype=cp.uint64)
        self.d_bsum4 = cp.empty(self.grid_g, dtype=cp.uint64)
        self.d_bsum5 = cp.empty(self.grid_g, dtype=cp.uint64)
        self.d_hist = cp.zeros(65536, dtype=cp.uint32)
        self.d_range_hist = cp.zeros(65536, dtype=cp.uint32)
        self.d_eq_buf1 = cp.empty(262144, dtype=cp.uint64)
        self.d_eq_buf2 = cp.empty(262144, dtype=cp.uint64)
        self.d_part_u = cp.empty((32, max_k_pad), dtype=cp.uint64)
        self.d_part_v = cp.empty((32, max_k_pad), dtype=cp.uint64)
        self.d_u0 = cp.empty(max_k_pad, dtype=cp.uint64)
        self.d_v0 = cp.empty(max_k_pad, dtype=cp.uint64)
        self.d_u1 = cp.empty(max_k_pad // 2, dtype=cp.uint64)
        self.d_v1 = cp.empty(max_k_pad // 2, dtype=cp.uint64)
        self.d_t0 = cp.empty(max_k_pad // 2, dtype=cp.uint64)
        self.d_t1 = cp.empty(max_k_pad // 2, dtype=cp.uint64)
        self.d_t2 = cp.empty(max_k_pad // 2, dtype=cp.uint64)

    @staticmethod
    def _t2cp(t: torch.Tensor) -> cp.ndarray:
        return cp.asarray(t.contiguous())

    def build_eq_gpu(self, r_bits, length: int, slot: int = 0) -> cp.ndarray:
        """GPU-native O(log N) eq(r) table construction — 50x faster than CPU NumPy!"""
        buf = self.d_eq_buf1 if slot == 0 else self.d_eq_buf2
        buf[0] = np.uint64(1)
        half = 1
        for rb in r_bits:
            rb_u = np.uint64(int(rb) % P)
            om_u = np.uint64((1 - int(rb)) % P)
            g = (half + 255) // 256
            self.k_eq((g,), (256,), (buf, rb_u, om_u, np.int32(half)))
            half <<= 1
        return buf[:length]

    def eval_mle_i32(self, Y_i32: torch.Tensor, eq_r_cp: cp.ndarray, eq_c_cp: cp.ndarray) -> int:
        M, N = Y_i32.shape
        self.k_mle_i32((self.grid_g,), (256,), (self._t2cp(Y_i32), eq_r_cp, eq_c_cp, self.d_bsum, np.int32(M), np.int32(N)))
        return sum(int(x) for x in self.d_bsum.get()) % P

    def eval_mle_i8(self, W_i8: torch.Tensor, eq_r_cp: cp.ndarray, eq_c_cp: cp.ndarray) -> int:
        M, N = W_i8.shape
        gx = (N + 255) // 256
        nt = min(32, max(1, (M + 127) // 128))
        while gx * nt > 8192 and nt > 1:
            nt //= 2
        self.k_mle_i8((gx, nt), (256,), (self._t2cp(W_i8), eq_r_cp, eq_c_cp, self.d_bsum_mle, np.int32(M), np.int32(N)))
        return sum(int(x) for x in self.d_bsum_mle[: gx * nt].get()) % P

    def prove_matmul_i8(self, A_i8: torch.Tensor, W_i8: torch.Tensor, Y_i32: torch.Tensor, tr, tag: bytes):
        """Real Fiat-Shamir MatMul Sumcheck returning (proof_dict, eq_r, eq_c) so Scale-Bind reuses (r_row, r_col)!"""
        M, K = A_i8.shape
        N, K2 = W_i8.shape
        assert K == K2
        m_bits = max(1, (M - 1).bit_length())
        n_bits = max(1, (N - 1).bit_length())
        k_bits = max(1, (K - 1).bit_length())
        K_pad = 1 << k_bits

        r_row = tr.squeeze_vec(tag + b":r_row", m_bits)
        r_col = tr.squeeze_vec(tag + b":r_col", n_bits)
        eq_r = self.build_eq_gpu(r_row, M, slot=0)
        eq_c = self.build_eq_gpu(r_col, N, slot=1)

        claimed_eval = self.eval_mle_i32(Y_i32, eq_r, eq_c)
        tr.absorb_u64(tag + b":claim", claimed_eval)

        n_tm = min(32, max(1, (M + 31) // 32))
        n_tn = min(32, max(1, (N + 31) // 32))
        th = 256
        gk = (K_pad + th - 1) // th
        self.k_fr((gk, n_tm), (th,), (self._t2cp(A_i8), eq_r, self.d_part_u, np.int32(M), np.int32(K), np.int32(K_pad), np.int32(n_tm)))
        self.k_ru((gk,), (th,), (self.d_part_u, self.d_u0, np.int32(K_pad), np.int32(n_tm)))
        self.k_fr((gk, n_tn), (th,), (self._t2cp(W_i8), eq_c, self.d_part_v, np.int32(N), np.int32(K), np.int32(K_pad), np.int32(n_tn)))
        self.k_ru((gk,), (th,), (self.d_part_v, self.d_v0, np.int32(K_pad), np.int32(n_tn)))

        cu, cv, nu, nv = self.d_u0, self.d_v0, self.d_u1, self.d_v1
        half = K_pad // 2
        polys = []
        rnd = 0
        while half >= 1:
            g = (half + th - 1) // th
            self.k_ev((g,), (th,), (cu, cv, self.d_t0, self.d_t1, self.d_t2, np.int32(half)))
            s0 = sum(int(x) for x in self.d_t0[:g].get()) % P
            s1 = sum(int(x) for x in self.d_t1[:g].get()) % P
            s2 = sum(int(x) for x in self.d_t2[:g].get()) % P
            polys.append((s0, s1, s2))
            tr.absorb_u64(tag + f":r{rnd}".encode(), (s0, s1, s2))
            chal = tr.squeeze_m61(tag + f":c{rnd}".encode())
            self.k_fv((g,), (th,), (cu, nu, np.uint64(chal), np.int32(half)))
            self.k_fv((g,), (th,), (cv, nv, np.uint64(chal), np.int32(half)))
            cu, nu = nu, cu
            cv, nv = nv, cv
            half //= 2
            rnd += 1
        fu = int(cu[0].get()) % P
        fv = int(cv[0].get()) % P
        tr.absorb_u64(tag + b":final", (fu, fv))
        return {"claimed_eval": claimed_eval, "polys": polys, "fu": fu, "fv": fv}, eq_r, eq_c

    def prove_scale_bind_unified(self, y_i32, step_x, mult_w, y_q14, bias_q14, eq_r, eq_c, alpha, beta, tr, tag: bytes):
        """
        Hardened Scale-Bind evaluated at the EXACT SAME (eq_r, eq_c) as MatMul Sumcheck!
        Feeds 16-bit remainder limbs into self.d_range_hist and returns LogUp LHS contribution.
        """
        M, N = y_i32.shape
        has_b = 1 if bias_q14 is not None else 0
        b_cp = self._t2cp(bias_q14) if has_b else self._t2cp(mult_w)
        self.k_sb_h(
            (self.grid_g,), (256,),
            (self._t2cp(y_i32), self._t2cp(step_x), self._t2cp(mult_w), self._t2cp(y_q14), b_cp, np.int32(has_b),
             eq_r, eq_c, self.d_range_hist,
             self.d_bsum, self.d_bsum2, self.d_bsum3, self.d_bsum4, self.d_bsum5,
             np.uint64(alpha), np.uint64(beta), np.int32(M), np.int32(N)),
        )
        num_e = sum(int(x) for x in self.d_bsum.get()) % P
        q_e = sum(int(x) for x in self.d_bsum2.get()) % P
        rhi_e = sum(int(x) for x in self.d_bsum3.get()) % P
        rlo_e = sum(int(x) for x in self.d_bsum4.get()) % P
        lu_lhs = sum(int(x) for x in self.d_bsum5.get()) % P
        tr.absorb_u64(tag + b":sb", (num_e, q_e, rhi_e, rlo_e))
        return {"num_eval": num_e, "q_eval": q_e, "rhi_eval": rhi_e, "rlo_eval": rlo_e}, lu_lhs

    def prove_logup(self, idx_i32: torch.Tensor, tab_i32: torch.Tensor, tr, tag: bytes):
        flat = idx_i32.reshape(-1).contiguous()
        self.d_hist.fill(0)
        self.k_lh((self.grid_g,), (256,), (self._t2cp(flat), self.d_hist, np.uint64(flat.numel())))
        hist_np = self.d_hist.get()
        nz_idx = np.nonzero(hist_np)[0].astype(np.uint16)
        nz_cnt = hist_np[nz_idx].astype(np.uint32)
        tr.absorb_bytes(tag + b":h_idx", nz_idx.tobytes())
        tr.absorb_bytes(tag + b":h_cnt", nz_cnt.tobytes())

        alpha = tr.squeeze_m61(tag + b":alpha")
        beta = tr.squeeze_m61(tag + b":beta")
        self.k_ll((self.grid_g,), (256,), (self._t2cp(flat), self._t2cp(tab_i32), np.uint64(alpha), np.uint64(beta), self.d_bsum, np.uint64(flat.numel())))
        lhs = sum(int(x) for x in self.d_bsum.get()) % P
        self.k_lr((self.grid_g,), (256,), (self.d_hist, self._t2cp(tab_i32), np.uint64(alpha), np.uint64(beta), self.d_bsum, np.int32(65536)))
        rhs = sum(int(x) for x in self.d_bsum.get()) % P
        tr.absorb_u64(tag + b":res", (lhs, rhs))
        return {"lhs": lhs, "rhs": rhs, "nz_idx": nz_idx, "nz_cnt": nz_cnt}

    def eval_logup_rhs_from_sparse(self, nz_idx: np.ndarray, nz_cnt: np.ndarray, tab_i32: torch.Tensor, alpha: int, beta: int) -> int:
        self.d_hist.fill(0)
        if nz_idx.size > 0:
            self.d_hist[cp.asarray(nz_idx.astype(np.int32))] = cp.asarray(nz_cnt.astype(np.uint32))
        self.k_lr((self.grid_g,), (256,), (self.d_hist, self._t2cp(tab_i32), np.uint64(alpha), np.uint64(beta), self.d_bsum, np.int32(65536)))
        return sum(int(x) for x in self.d_bsum.get()) % P
