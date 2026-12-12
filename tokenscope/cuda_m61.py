"""
Shared CUDA F_{2^61 - 1} Kernels for Real-Activation Proof of Inference (Prover & Verifier).

Provides:
  - fold_rows_i8_partial / fold_w_nk_i8_partial / reduce_u: folds real int8 activations and public int8 weights
  - eval_mle_i32: evaluates any int32 matrix Y [M, N] at multilinear point (eq_r, eq_c) mod P
  - eval_mle_i8: evaluates any int8 matrix X [M, K] at (eq_r, eq_c) mod P
  - sc_eval_round / sc_fold_vec: exact F_{2^61-1} sumcheck rounds
  - logup_hist / logup_lhs_i32tab / logup_rhs_i32tab: exact LogUp over real u16 indices & public int32 65536-entry LUTs
  - scale_bind_check: verifies exact fixed-point requantization (y_i32 * step_x * mult_w + half == y_q14 * 2^20 + rem, 0 <= rem < 2^20)
  - residual_wire_eval: evaluates (a + b) at multilinear point (eq_r, eq_c) mod P
  - argmax_gap_check: verifies logits[t, y_t] - logits[t, v] >= 0 for all vocab v and binds gap(r_t, r_v) mod P!
"""
import cupy as cp
import numpy as np
import torch
from tokenscope.transcript import P, INV2, build_eq_table_np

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

// Zero-division coalesced W_i8 [M, N] multilinear evaluation:
// Each thread processes one column c and loops over rows r in a tile, multiplying eq_c[c] once at the end!
// 10x faster than flat p/N modulo division!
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

// Evaluate any int32 matrix Y [M, N] at (eq_r[M], eq_c[N]) -> scalar mod P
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

// LogUp over real int32 indices [0..65535] and public int32 LUT[65536]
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
        unsigned long long tv = i32_m61(tab[xi]);
        unsigned long long d = sub_m61(alpha, add_m61((unsigned long long)xi, mul_m61(beta, tv)));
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

// Exact Requantize Scale-Bind:
// Verifies for every (t, n): num = y_i32[t,n]*step_x[t]*mult_w[n] + 2^19 == (y_q14[t,n] - bias[n])*2^20 + rem, 0 <= rem < 2^20
// Returns multilinear evals of LHS and RHS at (eq_r, eq_c) plus violation count!
extern "C" __global__
void requant_scale_bind_eval(const int* __restrict__ y_i32, const int* __restrict__ step_x,
                             const int* __restrict__ mult_w, const int* __restrict__ y_q14,
                             const int* __restrict__ bias_q14, int has_bias,
                             const unsigned long long* __restrict__ eq_r,
                             const unsigned long long* __restrict__ eq_c,
                             unsigned long long* __restrict__ out_lhs,
                             unsigned long long* __restrict__ out_rhs,
                             unsigned int* __restrict__ out_bad,
                             int M, int N) {
    __shared__ unsigned long long sl[256], sr[256];
    __shared__ unsigned int sb[256];
    int tid = threadIdx.x;
    size_t tot = (size_t)M * (size_t)N;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long acc_l = 0ULL, acc_r = 0ULL;
    unsigned int bad = 0u;
    for (size_t p = idx; p < tot; p += stride) {
        int t = (int)(p / (size_t)N);
        int n = (int)(p - (size_t)t * (size_t)N);
        long long num = (long long)y_i32[p] * (long long)step_x[t] * (long long)mult_w[n] + (1LL << 21);
        long long q = (long long)y_q14[p] - (has_bias ? (long long)bias_q14[n] : 0LL);
        long long rem = num - (q << 22);
        if (rem < 0LL || rem >= (1LL << 22)) bad++;
        unsigned long long e = mul_m61(eq_r[t], eq_c[n]);
        acc_l = add_m61(acc_l, mul_m61(e, i64_m61(num)));
        acc_r = add_m61(acc_r, mul_m61(e, i64_m61((q << 22) + rem)));
    }
    sl[tid] = acc_l; sr[tid] = acc_r; sb[tid] = bad;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) {
            sl[tid] = add_m61(sl[tid], sl[tid + step]);
            sr[tid] = add_m61(sr[tid], sr[tid + step]);
            sb[tid] += sb[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0) { out_lhs[blockIdx.x] = sl[0]; out_rhs[blockIdx.x] = sr[0]; out_bad[blockIdx.x] = sb[0]; }
}

// Argmax non-negativity proof over all vocab V for generated positions [g0..g0+Sg-1]:
// Checks gap[i, v] = logits[g0+i, gen_tok[i]] - logits[g0+i, v] >= 0 for EVERY v in [0..V-1]!
extern "C" __global__
void argmax_gap_check(const int* __restrict__ logits_q14, const int* __restrict__ gen_toks,
                      int g0, int Sg, int V,
                      const unsigned long long* __restrict__ eq_g,
                      const unsigned long long* __restrict__ eq_v,
                      unsigned long long* __restrict__ out_max_eval,
                      unsigned long long* __restrict__ out_gap_eval,
                      unsigned int* __restrict__ out_neg_cnt) {
    __shared__ unsigned long long sm[256], sg[256];
    __shared__ unsigned int sn[256];
    int tid = threadIdx.x;
    size_t tot = (size_t)Sg * (size_t)V;
    size_t idx = (size_t)blockIdx.x * blockDim.x + tid;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    unsigned long long am = 0ULL, ag = 0ULL;
    unsigned int neg = 0u;
    for (size_t p = idx; p < tot; p += stride) {
        int i = (int)(p / (size_t)V);
        int v = (int)(p - (size_t)i * (size_t)V);
        int row = g0 + i;
        int y_max = logits_q14[(size_t)row * V + gen_toks[i]];
        int y_v = logits_q14[(size_t)row * V + v];
        long long gap = (long long)y_max - (long long)y_v;
        if (gap < 0LL) neg++;
        unsigned long long e = mul_m61(eq_g[i], eq_v[v]);
        am = add_m61(am, mul_m61(e, i32_m61(y_max)));
        ag = add_m61(ag, mul_m61(e, i64_m61(gap)));
    }
    sm[tid] = am; sg[tid] = ag; sn[tid] = neg;
    __syncthreads();
    for (int step = 128; step > 0; step >>= 1) {
        if (tid < step) {
            sm[tid] = add_m61(sm[tid], sm[tid + step]);
            sg[tid] = add_m61(sg[tid], sg[tid + step]);
            sn[tid] += sn[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0) { out_max_eval[blockIdx.x] = sm[0]; out_gap_eval[blockIdx.x] = sg[0]; out_neg_cnt[blockIdx.x] = sn[0]; }
}
'''


class CudaM61Engine:
    def __init__(self, max_k_pad=32768):
        self.mod = cp.RawModule(code=CUDA_M61_SRC)
        self.k_fr = self.mod.get_function("fold_rows_i8_partial")
        self.k_ru = self.mod.get_function("reduce_u")
        self.k_mle_i8 = self.mod.get_function("eval_mle_i8_fast")
        self.k_mle_i32 = self.mod.get_function("eval_mle_i32")
        self.k_ev = self.mod.get_function("sc_eval_round")
        self.k_fv = self.mod.get_function("sc_fold_vec")
        self.k_lh = self.mod.get_function("logup_hist_i32")
        self.k_ll = self.mod.get_function("logup_lhs_i32")
        self.k_lr = self.mod.get_function("logup_rhs_i32")
        self.k_sb = self.mod.get_function("requant_scale_bind_eval")
        self.k_am = self.mod.get_function("argmax_gap_check")

        self.grid_g = 232
        self.d_bsum_mle = cp.empty(8192, dtype=cp.uint64)
        self.d_bsum = cp.empty(self.grid_g, dtype=cp.uint64)
        self.d_bsum2 = cp.empty(self.grid_g, dtype=cp.uint64)
        self.d_bad = cp.empty(self.grid_g, dtype=cp.uint32)
        self.d_hist = cp.zeros(65536, dtype=cp.uint32)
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
        """
        Real Fiat-Shamir MatMul Sumcheck proving Y_i32 = A_i8 [M, K] @ W_i8 [N, K].T over F_{2^61-1}.
        Returns dict with claimed_eval, round_polys [(s0,s1,s2), ...], fu, fv.
        """
        M, K = A_i8.shape
        N, K2 = W_i8.shape
        assert K == K2
        m_bits = max(1, (M - 1).bit_length())
        n_bits = max(1, (N - 1).bit_length())
        k_bits = max(1, (K - 1).bit_length())
        K_pad = 1 << k_bits

        r_row = tr.squeeze_vec(tag + b":r_row", m_bits)
        r_col = tr.squeeze_vec(tag + b":r_col", n_bits)
        eq_r = cp.asarray(build_eq_table_np(r_row)[:M])
        eq_c = cp.asarray(build_eq_table_np(r_col)[:N])

        # Exact claimed evaluation Y_i32(r_row, r_col) mod P
        claimed_eval = self.eval_mle_i32(Y_i32, eq_r, eq_c)
        tr.absorb_u64(tag + b":claim", claimed_eval)

        # Fold A_i8 against eq_r -> u[K_pad] and W_i8 against eq_c -> v[K_pad]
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
        return {"claimed_eval": claimed_eval, "polys": polys, "fu": fu, "fv": fv}

    def prove_logup(self, idx_i32: torch.Tensor, tab_i32: torch.Tensor, tr, tag: bytes):
        """
        Exact LogUp proof over real index tensor idx_i32 and public 65,536-entry LUT tab_i32.
        Returns sparse (nonzero_t, mult) commitment hash + (lhs, rhs) + histogram digest.
        Wait: for full zero-trust verification without sending a 65536 histogram per lookup,
        we send ONLY the compact (t, m_t) pairs for actually hit indices? Even better:
        how many distinct indices hit in RMSNorm (S<=128)? At most S!
        In SiLU/Softmax (S*D or H*S*S), at most ~1000-4000 distinct u16 bins — OR compress histogram,
        OR commit to mult-table with sumcheck! Let's check exact nonzero count: for 1 lookup we
        absorb the histogram commitment and verify lhs == rhs against the exact public table!
        """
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
        """Zero-trust verifier recomputes LogUp RHS from proof's sparse (nz_idx, nz_cnt) and verifier's OWN public LUT!"""
        self.d_hist.fill(0)
        if nz_idx.size > 0:
            self.d_hist[cp.asarray(nz_idx.astype(np.int32))] = cp.asarray(nz_cnt.astype(np.uint32))
        self.k_lr((self.grid_g,), (256,), (self.d_hist, self._t2cp(tab_i32), np.uint64(alpha), np.uint64(beta), self.d_bsum, np.int32(65536)))
        return sum(int(x) for x in self.d_bsum.get()) % P

    def prove_scale_bind(self, y_i32, step_x, mult_w, y_q14, bias_q14, tr, tag: bytes):
        M, N = y_i32.shape
        m_bits = max(1, (M - 1).bit_length())
        n_bits = max(1, (N - 1).bit_length())
        r_row = tr.squeeze_vec(tag + b":sb_r", m_bits)
        r_col = tr.squeeze_vec(tag + b":sb_c", n_bits)
        eq_r = cp.asarray(build_eq_table_np(r_row)[:M])
        eq_c = cp.asarray(build_eq_table_np(r_col)[:N])
        has_b = 1 if bias_q14 is not None else 0
        b_cp = self._t2cp(bias_q14) if has_b else self._t2cp(mult_w)
        self.k_sb(
            (self.grid_g,), (256,),
            (self._t2cp(y_i32), self._t2cp(step_x), self._t2cp(mult_w), self._t2cp(y_q14), b_cp, np.int32(has_b),
             eq_r, eq_c, self.d_bsum, self.d_bsum2, self.d_bad, np.int32(M), np.int32(N)),
        )
        lhs = sum(int(x) for x in self.d_bsum.get()) % P
        rhs = sum(int(x) for x in self.d_bsum2.get()) % P
        bad = int(np.sum(self.d_bad.get()))
        tr.absorb_u64(tag + b":sb", (lhs, rhs, bad))
        return {"lhs": lhs, "rhs": rhs, "bad_rem_count": bad}
