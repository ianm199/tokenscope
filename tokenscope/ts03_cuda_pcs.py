"""
TokenScope TS03 CUDA GPU Prover Kernels over M61 / F_{p^2} (p = 2^61 - 1, u^2 + 1 = 0).

Drop-in bit-exact GPU acceleration for:
  1. CudaBaseFoldCommitment + cuda_basefold_batch_open:
       - 5-NTT conjugate-symmetric coset-streamed rate-1/8 RS encoding (8x lower VRAM,
         37.5% fewer NTTs via exact F_{p^2} Frobenius conjugate symmetry conj(w) = w^-1).
       - Fused GPU SHA-256 8-to-1 coset Merkle leaf + binary tree reduction.
       - Zero-8N-codeword BaseFold opening: folds multilinear `f` on GPU and computes
         intermediate layer codewords directly via smaller N/8^k NTTs + direct GPU
         evaluation of the <=128 queried layer-0 cosets.
  2. cuda_prove_gkr_logup / cuda_prove_rational_tree_gkr:
       - GPU bottom-up projective rational-sum binary tree + fused degree-3 GKR Sumchecks.
  3. cuda_eval_mle_m61 + cuda_accumulate_batch_eq:
       - Fast GPU multilinear evaluations and sparse eq() accumulation for BaseFold batching.

Verified bit-for-bit against CPU `ts03_basefold.py`, `ts03_gkr_logup.py`, and Rust/WASM `ts03.rs`.
"""
import hashlib
import struct
import os
import tempfile
from tokenscope.ts03_capacity import HASH_CHUNK, check_capacity
import time
import cupy as cp
import numpy as np

from tokenscope.ts02_field import (
    P,
    INV2,
    FP2_ZERO,
    FP2_ONE,
    fp2_add,
    fp2_sub,
    fp2_mul,
    fp2_inv,
    fp2_pow,
    primitive_root_of_unity,
    TS02Transcript,
)
from tokenscope.ts03_basefold import (
    BASEFOLD_BLOWUP,
    BASEFOLD_NUM_QUERIES,
    BASEFOLD_FOLD_LOG,
    BASEFOLD_MIN_STOP_LOG,
    basefold_stop_log,
    _bf_hash_leaf,
    _bf_hash_node,
)

CUDA_TS03_SRC = r'''
typedef unsigned long long uint64_t;
typedef unsigned int uint32_t;
typedef unsigned char uint8_t;

static __device__ __constant__ uint64_t P_M61 = 2305843009213693951ULL; // 2^61 - 1

__device__ __forceinline__ uint64_t add_m61(uint64_t a, uint64_t b) {
    uint64_t s = a + b;
    return (s >= P_M61) ? (s - P_M61) : s;
}

__device__ __forceinline__ uint64_t sub_m61(uint64_t a, uint64_t b) {
    return (a >= b) ? (a - b) : (a + P_M61 - b);
}

__device__ __forceinline__ uint64_t mul_m61(uint64_t a, uint64_t b) {
    uint64_t lo = a * b;
    uint64_t hi = __umul64hi(a, b);
    uint64_t ph = (hi << 3) | (lo >> 61);
    uint64_t s = (lo & P_M61) + (ph & P_M61) + (ph >> 61);
    if (s >= P_M61) s -= P_M61;
    if (s >= P_M61) s -= P_M61;
    return s;
}

struct Fp2 {
    uint64_t a;
    uint64_t b;
};

__device__ __forceinline__ Fp2 fp2_add(Fp2 x, Fp2 y) {
    return { add_m61(x.a, y.a), add_m61(x.b, y.b) };
}

__device__ __forceinline__ Fp2 fp2_sub(Fp2 x, Fp2 y) {
    return { sub_m61(x.a, y.a), sub_m61(x.b, y.b) };
}

__device__ __forceinline__ Fp2 fp2_mul(Fp2 x, Fp2 y) {
    uint64_t t0 = mul_m61(x.a, y.a);
    uint64_t t1 = mul_m61(x.b, y.b);
    uint64_t t2 = mul_m61(x.a, y.b);
    uint64_t t3 = mul_m61(x.b, y.a);
    return { sub_m61(t0, t1), add_m61(t2, t3) };
}

__device__ __forceinline__ Fp2 fp2_mul_m61(Fp2 x, uint64_t c) {
    return { mul_m61(x.a, c), mul_m61(x.b, c) };
}

__device__ __forceinline__ Fp2 fp2_conj(Fp2 x) {
    return { x.a, (x.b == 0ULL) ? 0ULL : (P_M61 - x.b) };
}

__device__ __forceinline__ Fp2 fp2_pow(Fp2 base, uint64_t exp) {
    Fp2 res = { 1ULL, 0ULL };
    while (exp > 0ULL) {
        if (exp & 1ULL) res = fp2_mul(res, base);
        base = fp2_mul(base, base);
        exp >>= 1;
    }
    return res;
}

// ---------- Bit-reversal & NTT Preparation ----------

__device__ __forceinline__ uint32_t bitrev32(uint32_t x, int bits) {
    return (bits == 0) ? 0u : (__brev(x) >> (32 - bits));
}

// Prepare buf[i] = msg_m61[i] * (w_r ^ bitrev_d(i)) for coset r in {0..4}.
// Because basefold_encode places msg[i] at bitrev_d(i) and Cooley-Tukey NTT bit-reverses
// again, bitrev_d(bitrev_d(i)) == i: msg_m61 is read 100% sequentially!
extern "C" __global__
void prep_coset_m61_kernel(
    const uint64_t* __restrict__ msg_m61,
    uint64_t* __restrict__ buf_fp2,
    uint64_t wr_a, uint64_t wr_b,
    uint32_t N, int log_n, int is_r0
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    uint64_t m = msg_m61[i];
    if (is_r0) {
        buf_fp2[2ULL * i] = m;
        buf_fp2[2ULL * i + 1ULL] = 0ULL;
    } else {
        uint32_t k = bitrev32(i, log_n);
        Fp2 w = fp2_pow({ wr_a, wr_b }, (uint64_t)k);
        Fp2 v = fp2_mul_m61(w, m);
        buf_fp2[2ULL * i] = v.a;
        buf_fp2[2ULL * i + 1ULL] = v.b;
    }
}

// Prepare padded length-M Fp2 vector for BaseFold intermediate layer encode:
// coeffs[k] = msg_fp2[bitrev_d(k)] for k < n_msg else 0; then bit-reverse of length M = 8*n_msg.
// Index i in [0..M) maps to k = bitrev_m(i): if k < n_msg, bitrev_d(k) = i >> 3 (when (i & 7) == 0)!
// WAIT: k = bitrev_m(i) < n_msg iff the low 3 bits of i are 0! And when i = 8 * u,
// bitrev_m(8*u) = bitrev_d(u), so bitrev_d(bitrev_m(8*u)) = u!
extern "C" __global__
void prep_basefold_fp2_kernel(
    const uint64_t* __restrict__ msg_fp2,
    uint64_t* __restrict__ buf_fp2,
    uint32_t M
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    if ((i & 7u) == 0u) {
        uint32_t u = i >> 3;
        buf_fp2[2ULL * i] = msg_fp2[2ULL * u];
        buf_fp2[2ULL * i + 1ULL] = msg_fp2[2ULL * u + 1ULL];
    } else {
        buf_fp2[2ULL * i] = 0ULL;
        buf_fp2[2ULL * i + 1ULL] = 0ULL;
    }
}

// ---------- In-place Cooley-Tukey Radix-2 Fp2 NTT ----------

// Fused shared-memory NTT for the first `stages` stages (block handles 2^stages elements, e.g. 512 = 2^9).
// Precomputed twiddles for each stage s in [0..stages-1] are computed on the fly in shared mem / registers.
extern "C" __global__
void ntt_shared_first_stages(
    uint64_t* __restrict__ buf,
    const uint64_t* __restrict__ stage_w_step, // [stages, 2]
    uint32_t N, int stages
) {
    extern __shared__ uint64_t smem[]; // 2 * block_elems uint64
    uint32_t block_elems = 1u << stages;
    uint32_t base = blockIdx.x * block_elems;
    uint32_t tid = threadIdx.x; // blockDim.x == block_elems / 2

    // Load 2 elements per thread
    uint32_t i0 = tid;
    uint32_t i1 = tid + (block_elems >> 1);
    smem[2u * i0] = buf[2ULL * (base + i0)];
    smem[2u * i0 + 1u] = buf[2ULL * (base + i0) + 1ULL];
    smem[2u * i1] = buf[2ULL * (base + i1)];
    smem[2u * i1 + 1u] = buf[2ULL * (base + i1) + 1ULL];
    __syncthreads();

    for (int s = 0; s < stages; s++) {
        uint32_t half = 1u << s;
        uint32_t grp = tid >> s;
        uint32_t j = tid & (half - 1u);
        uint32_t idx0 = (grp << (s + 1)) + j;
        uint32_t idx1 = idx0 + half;

        Fp2 u = { smem[2u * idx0], smem[2u * idx0 + 1u] };
        Fp2 v_in = { smem[2u * idx1], smem[2u * idx1 + 1u] };
        Fp2 w_step = { stage_w_step[2 * s], stage_w_step[2 * s + 1] };
        Fp2 tw = (j == 0u) ? Fp2{ 1ULL, 0ULL } : fp2_pow(w_step, (uint64_t)j);
        Fp2 v = fp2_mul(v_in, tw);
        Fp2 out0 = fp2_add(u, v);
        Fp2 out1 = fp2_sub(u, v);
        __syncthreads();
        smem[2u * idx0] = out0.a;
        smem[2u * idx0 + 1u] = out0.b;
        smem[2u * idx1] = out1.a;
        smem[2u * idx1 + 1u] = out1.b;
        __syncthreads();
    }

    buf[2ULL * (base + i0)] = smem[2u * i0];
    buf[2ULL * (base + i0) + 1ULL] = smem[2u * i0 + 1u];
    buf[2ULL * (base + i1)] = smem[2u * i1];
    buf[2ULL * (base + i1) + 1ULL] = smem[2u * i1 + 1u];
}

// Global butterfly stage using precomputed twiddle table tw[0..half-1] (or pow if half is huge).
extern "C" __global__
void ntt_global_stage_tw(
    uint64_t* __restrict__ buf,
    const uint64_t* __restrict__ tw,
    uint32_t N, uint32_t half, int log_half
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t num_bf = N >> 1;
    if (tid >= num_bf) return;

    uint32_t grp = tid >> log_half;
    uint32_t j = tid & (half - 1u);
    uint64_t idx0 = ((uint64_t)grp << (log_half + 1)) + j;
    uint64_t idx1 = idx0 + half;

    Fp2 u = { buf[2ULL * idx0], buf[2ULL * idx0 + 1ULL] };
    Fp2 v_in = { buf[2ULL * idx1], buf[2ULL * idx1 + 1ULL] };
    Fp2 w = { tw[2ULL * j], tw[2ULL * j + 1ULL] };
    Fp2 v = fp2_mul(v_in, w);
    Fp2 o0 = fp2_add(u, v);
    Fp2 o1 = fp2_sub(u, v);
    buf[2ULL * idx0] = o0.a;
    buf[2ULL * idx0 + 1ULL] = o0.b;
    buf[2ULL * idx1] = o1.a;
    buf[2ULL * idx1 + 1ULL] = o1.b;
}

// Global butterfly stage using L2-cached 2-table factored twiddles (512 KB total for half up to 2^28!):
//   w_step^j = tw_lo[j & 0x3FFF] * tw_hi[j >> 14] (1 Fp2 mul, 100% L2 cache resident, zero multi-GB twiddle VRAM!).
extern "C" __global__
void ntt_global_stage_factored(
    uint64_t* __restrict__ buf,
    const uint64_t* __restrict__ tw_lo,
    const uint64_t* __restrict__ tw_hi,
    uint32_t N, uint32_t half, int log_half
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t num_bf = N >> 1;
    if (tid >= num_bf) return;

    uint32_t grp = tid >> log_half;
    uint32_t j = tid & (half - 1u);
    uint64_t idx0 = ((uint64_t)grp << (log_half + 1)) + j;
    uint64_t idx1 = idx0 + half;

    uint32_t j_lo = j & 0x3FFFu;
    uint32_t j_hi = j >> 14;
    Fp2 w_lo = { tw_lo[2u * j_lo], tw_lo[2u * j_lo + 1u] };
    Fp2 w_hi = { tw_hi[2u * j_hi], tw_hi[2u * j_hi + 1u] };
    Fp2 w = fp2_mul(w_lo, w_hi);

    Fp2 u = { buf[2ULL * idx0], buf[2ULL * idx0 + 1ULL] };
    Fp2 v_in = { buf[2ULL * idx1], buf[2ULL * idx1 + 1ULL] };
    Fp2 v = fp2_mul(v_in, w);
    Fp2 o0 = fp2_add(u, v);
    Fp2 o1 = fp2_sub(u, v);
    buf[2ULL * idx0] = o0.a;
    buf[2ULL * idx0 + 1ULL] = o0.b;
    buf[2ULL * idx1] = o1.a;
    buf[2ULL * idx1 + 1ULL] = o1.b;
}

// Interleave 8 per-residue chunk slices [r][0..chunk_q-1] into contiguous [chunk_q * 8, 32] on GPU.
extern "C" __global__
void interleave_8_residues_kernel(
    const uint8_t* __restrict__ r0, const uint8_t* __restrict__ r1,
    const uint8_t* __restrict__ r2, const uint8_t* __restrict__ r3,
    const uint8_t* __restrict__ r4, const uint8_t* __restrict__ r5,
    const uint8_t* __restrict__ r6, const uint8_t* __restrict__ r7,
    uint8_t* __restrict__ out,
    uint32_t chunk_q
) {
    uint32_t q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= chunk_q) return;
    const uint8_t* srcs[8] = { r0, r1, r2, r3, r4, r5, r6, r7 };
    #pragma unroll
    for (uint32_t r = 0; r < 8; r++) {
        const uint64_t* s64 = (const uint64_t*)(srcs[r] + (uint64_t)q * 32ULL);
        uint64_t* d64 = (uint64_t*)(out + ((uint64_t)q * 8ULL + (uint64_t)r) * 32ULL);
        d64[0] = s64[0]; d64[1] = s64[1]; d64[2] = s64[2]; d64[3] = s64[3];
    }
}

// Build geometric twiddle table tw[j] = w_step^j in O(1) depth per thread using fp2_pow (for medium stages).
extern "C" __global__
void build_twiddles_kernel(
    uint64_t* __restrict__ tw,
    uint64_t ws_a, uint64_t ws_b,
    uint32_t half
) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= half) return;
    Fp2 w = fp2_pow({ ws_a, ws_b }, (uint64_t)j);
    tw[2ULL * j] = w.a;
    tw[2ULL * j + 1ULL] = w.b;
}

// ---------- GPU SHA-256 (Exact Match to Python hashlib.sha256 & Rust sha256.rs) ----------

static __device__ __constant__ uint32_t SHA_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

__device__ __forceinline__ uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

__device__ __forceinline__ uint32_t load_be32(const uint8_t* p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

__device__ __forceinline__ void store_be32(uint8_t* p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)(v);
}

__device__ __forceinline__ void sha256_compress(uint32_t st[8], const uint8_t blk[64]) {
    uint32_t w[64];
    #pragma unroll
    for (int i = 0; i < 16; i++) w[i] = load_be32(blk + 4 * i);
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    #pragma unroll
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

__device__ __forceinline__ void sha256_init(uint32_t st[8]) {
    st[0] = 0x6a09e667u; st[1] = 0xbb67ae85u; st[2] = 0x3c6ef372u; st[3] = 0xa54ff53au;
    st[4] = 0x510e527fu; st[5] = 0x9b05688cu; st[6] = 0x1f83d9abu; st[7] = 0x5be0cd19u;
}

__device__ __forceinline__ void store_u64_le(uint8_t* p, uint64_t v) {
    for (int k = 0; k < 8; k++) p[k] = (uint8_t)((v >> (8 * k)) & 0xFFu);
}

__device__ __forceinline__ void hash_leaf_145(uint32_t coset_idx, const Fp2 vals[8], uint8_t* out32) {
    uint8_t msg[192];
    const char prefix[13] = { 'T','S','0','3','-','B','F','-','L','E','A','F',':' };
    #pragma unroll
    for (int i = 0; i < 13; i++) msg[i] = (uint8_t)prefix[i];
    msg[13] = (uint8_t)(coset_idx & 0xFFu);
    msg[14] = (uint8_t)((coset_idx >> 8) & 0xFFu);
    msg[15] = (uint8_t)((coset_idx >> 16) & 0xFFu);
    msg[16] = (uint8_t)((coset_idx >> 24) & 0xFFu);
    #pragma unroll
    for (int b = 0; b < 8; b++) {
        store_u64_le(msg + 17 + 16 * b, vals[b].a);
        store_u64_le(msg + 17 + 16 * b + 8, vals[b].b);
    }
    msg[145] = 0x80u;
    #pragma unroll
    for (int i = 146; i < 184; i++) msg[i] = 0u;
    // Bit length = 145 * 8 = 1160 = 0x488
    msg[184] = 0u; msg[185] = 0u; msg[186] = 0u; msg[187] = 0u;
    msg[188] = 0u; msg[189] = 0u; msg[190] = 0x04u; msg[191] = 0x88u;

    uint32_t st[8];
    sha256_init(st);
    sha256_compress(st, msg);
    sha256_compress(st, msg + 64);
    sha256_compress(st, msg + 128);
    #pragma unroll
    for (int i = 0; i < 8; i++) store_be32(out32 + 4 * i, st[i]);
}

// Hash coset leaves from a coset-streamed N-point NTT buffer `buf` for residue `r` (0..4) into
// compact per-residue buffers `out_r` ([N/8, 32]) and optional `out_rc` ([N/8, 32]) for `8 - r`.
extern "C" __global__
void bf_hash_coset_residue_compact_kernel(
    const uint64_t* __restrict__ buf_fp2,
    uint8_t* __restrict__ out_r,
    uint8_t* __restrict__ out_rc,
    uint32_t N, uint32_t r, int do_conj, uint32_t offset
) {
    uint32_t q_cnt = N >> 3;
    uint32_t local = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t q = offset + local;
    if (q >= q_cnt) return;

    Fp2 vals[8];
    #pragma unroll
    for (uint32_t b = 0; b < 8; b++) {
        uint64_t t = (uint64_t)q + (uint64_t)b * (uint64_t)q_cnt;
        vals[b] = { buf_fp2[2ULL * t], buf_fp2[2ULL * t + 1ULL] };
    }
    uint32_t j = (q << 3) + r;
    hash_leaf_145(j, vals, out_r + (uint64_t)local * 32ULL);

    if (do_conj) {
        Fp2 cvals[8];
        #pragma unroll
        for (uint32_t b = 0; b < 8; b++) {
            uint64_t t_src = (uint64_t)(N - 1u) - ((uint64_t)q + (uint64_t)b * (uint64_t)q_cnt);
            Fp2 x = { buf_fp2[2ULL * t_src], buf_fp2[2ULL * t_src + 1ULL] };
            cvals[b] = fp2_conj(x);
        }
        uint32_t jc = (q << 3) + (8u - r);
        hash_leaf_145(jc, cvals, out_rc + (uint64_t)local * 32ULL);
    }
}

// Hash 8-to-1 coset leaves directly from a full codeword `cw_fp2` of length M = 8 * n_leaves.
extern "C" __global__
void bf_hash_full_cw_leaves_kernel(
    const uint64_t* __restrict__ cw_fp2,
    uint8_t* __restrict__ leaf_hashes,
    uint32_t n_leaves
) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_leaves) return;
    Fp2 vals[8];
    #pragma unroll
    for (uint32_t b = 0; b < 8; b++) {
        uint64_t idx = (uint64_t)j + (uint64_t)b * (uint64_t)n_leaves;
        vals[b] = { cw_fp2[2ULL * idx], cw_fp2[2ULL * idx + 1ULL] };
    }
    hash_leaf_145(j, vals, leaf_hashes + (uint64_t)j * 32ULL);
}

// Binary Merkle parent level: parent[i] = SHA256("TS03-BF-NODE:" || child[2i] || child[2i+1]).
extern "C" __global__
void bf_hash_merkle_nodes_kernel(
    const uint8_t* __restrict__ child_hashes,
    uint8_t* __restrict__ parent_hashes,
    uint32_t n_parents
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_parents) return;
    uint8_t msg[128];
    const char prefix[13] = { 'T','S','0','3','-','B','F','-','N','O','D','E',':' };
    #pragma unroll
    for (int k = 0; k < 13; k++) msg[k] = (uint8_t)prefix[k];
    const uint8_t* l = child_hashes + (uint64_t)(2u * i) * 32ULL;
    const uint8_t* r = child_hashes + (uint64_t)(2u * i + 1u) * 32ULL;
    #pragma unroll
    for (int k = 0; k < 32; k++) msg[13 + k] = l[k];
    #pragma unroll
    for (int k = 0; k < 32; k++) msg[45 + k] = r[k];
    msg[77] = 0x80u;
    #pragma unroll
    for (int k = 78; k < 120; k++) msg[k] = 0u;
    // Bit length = 77 * 8 = 616 = 0x268
    msg[120] = 0u; msg[121] = 0u; msg[122] = 0u; msg[123] = 0u;
    msg[124] = 0u; msg[125] = 0u; msg[126] = 0x02u; msg[127] = 0x68u;

    uint32_t st[8];
    sha256_init(st);
    sha256_compress(st, msg);
    sha256_compress(st, msg + 64);
    uint8_t* out = parent_hashes + (uint64_t)i * 32ULL;
    #pragma unroll
    for (int k = 0; k < 8; k++) store_be32(out + 4 * k, st[k]);
}

// ---------- Direct Layer-0 Coset Evaluation (for <= 128 queried cosets, ZERO 8N VRAM!) ----------
// Given `msg_m61` (length N) and query coset indices `q_idx[0..Q-1]`, computes:
//   out[q, b] = sum_{i=0}^{N-1} msg_m61[i] * omega_{8N}^{(q_idx[q] + b*N) * bitrev_d(i)}
// Notice omega_{8N}^{(j + b*N) * k} = omega_{8N}^{j * k} * omega_8^{b * (k & 7)}!
// And k = bitrev_d(i), so (k & 7) == (i >> (log_n - 3))!
// Therefore, split i into 8 top-level chunks `v = i >> (log_n - 3)` (0..7)!
// Within chunk v, ALL elements share the exact same `v = k & 7`, so we just accumulate
//   S[q, v] = sum_{i in chunk v} msg_m61[i] * omega_{8N}^{j * bitrev_d(i)}
// and combine S[q, 0..7] with omega_8^{b*v} on CPU (8-point DFT)!
// Each block handles (q, tile) over chunk size M_chunk = N/8.
extern "C" __global__
void eval_layer0_coset_chunks_kernel(
    const uint64_t* __restrict__ msg_m61,
    const uint32_t* __restrict__ q_idx,   // [Q]
    uint64_t* __restrict__ partial_fp2,   // [Q, 8, gridDim.x, 2]
    uint64_t om8n_a, uint64_t om8n_b,
    uint32_t N, int log_n, uint32_t Q
) {
    __shared__ uint64_t sh_a[256];
    __shared__ uint64_t sh_b[256];
    uint32_t tid = threadIdx.x;
    uint32_t q = blockIdx.y;
    uint32_t v = blockIdx.z; // 0..7
    if (q >= Q || v >= 8u) return;

    uint32_t chunk_sz = N >> 3;
    uint32_t v_rev = bitrev32(v, 3);
    uint32_t base_i = v_rev * chunk_sz;
    uint32_t j = q_idx[q];
    Fp2 w_j = fp2_pow({ om8n_a, om8n_b }, (uint64_t)j);

    // Within chunk v, i = base_i + u (0 <= u < chunk_sz).
    // bitrev_d(base_i + u) = v + 8 * bitrev_{d-3}(u).
    // Let w_step = w_j^8, and we evaluate sum_u msg[base_i + u] * w_j^v * w_step^{bitrev_{d-3}(u)}.
    // Even simpler: compute w_j^{bitrev_d(i)} directly per element (only ~128 * N/8? Wait:
    // use Gray/stride recurrence or direct fp2_pow — wait, stride 256 in bit-reversed order!
    // If we iterate in bit-reversed u_rev = 0..chunk_sz-1, then bitrev_{d-3}(u_rev) is sequential?
    // Wait: if we loop `t` sequentially over k_hi = 0..chunk_sz-1:
    //   k = 8 * k_hi + v, and i = bitrev_d(k) = v * chunk_sz + bitrev_{d-3}(k_hi)!
    //   Then w_j^k = w_j^v * (w_j^8)^{k_hi} — JUST ONE MULTIPLY PER ELEMENT (ZERO fp2_pow in loop)!!
    Fp2 w8 = fp2_pow(w_j, 8ULL);
    uint32_t total_threads = gridDim.x * blockDim.x;
    uint32_t gid = blockIdx.x * blockDim.x + tid;
    // Block-contiguous segment of k_hi so each thread does ONE fp2_pow at start and then 1 mul/elem!
    uint32_t per_thr = (chunk_sz + total_threads - 1u) / total_threads;
    uint32_t k0 = gid * per_thr;
    uint32_t k1 = k0 + per_thr;
    if (k1 > chunk_sz) k1 = chunk_sz;

    Fp2 acc = { 0ULL, 0ULL };
    if (k0 < k1) {
        Fp2 cur_w = fp2_pow(w8, (uint64_t)k0);
        int sub_bits = log_n - 3;
        for (uint32_t k_hi = k0; k_hi < k1; k_hi++) {
            uint32_t u = bitrev32(k_hi, sub_bits);
            uint64_t m = msg_m61[base_i + u];
            if (m != 0ULL) {
                acc = fp2_add(acc, fp2_mul_m61(cur_w, m));
            }
            cur_w = fp2_mul(cur_w, w8);
        }
        // Multiply once by w_j^v
        acc = fp2_mul(acc, fp2_pow(w_j, (uint64_t)v));
    }
    sh_a[tid] = acc.a;
    sh_b[tid] = acc.b;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            sh_a[tid] = add_m61(sh_a[tid], sh_a[tid + s]);
            sh_b[tid] = add_m61(sh_b[tid], sh_b[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        uint64_t out_idx = (((uint64_t)q * 8ULL + (uint64_t)v) * (uint64_t)gridDim.x + (uint64_t)blockIdx.x) * 2ULL;
        partial_fp2[out_idx] = sh_a[0];
        partial_fp2[out_idx + 1ULL] = sh_b[0];
    }
}

// ---------- GPU BaseFold Sumcheck Round & Fold ----------

extern "C" __global__
void bf_sumcheck_round_kernel(
    const uint64_t* __restrict__ f_fp2,
    const uint64_t* __restrict__ g_fp2,
    uint64_t* __restrict__ out_s, // [gridDim.x, 3, 2]
    uint32_t half
) {
    __shared__ uint64_t sh0a[256], sh0b[256], sh1a[256], sh1b[256], sh2a[256], sh2b[256];
    uint32_t tid = threadIdx.x;
    uint32_t gid = blockIdx.x * blockDim.x + tid;
    uint32_t stride = gridDim.x * blockDim.x;
    Fp2 s0 = {0, 0}, s1 = {0, 0}, s2 = {0, 0};
    for (uint32_t i = gid; i < half; i += stride) {
        Fp2 fL = { f_fp2[2ULL * i], f_fp2[2ULL * i + 1ULL] };
        Fp2 fR = { f_fp2[2ULL * (i + half)], f_fp2[2ULL * (i + half) + 1ULL] };
        Fp2 gL = { g_fp2[2ULL * i], g_fp2[2ULL * i + 1ULL] };
        Fp2 gR = { g_fp2[2ULL * (i + half)], g_fp2[2ULL * (i + half) + 1ULL] };
        Fp2 f2 = fp2_sub(fp2_add(fR, fR), fL);
        Fp2 g2 = fp2_sub(fp2_add(gR, gR), gL);
        s0 = fp2_add(s0, fp2_mul(fL, gL));
        s1 = fp2_add(s1, fp2_mul(fR, gR));
        s2 = fp2_add(s2, fp2_mul(f2, g2));
    }
    sh0a[tid] = s0.a; sh0b[tid] = s0.b;
    sh1a[tid] = s1.a; sh1b[tid] = s1.b;
    sh2a[tid] = s2.a; sh2b[tid] = s2.b;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            sh0a[tid] = add_m61(sh0a[tid], sh0a[tid + s]); sh0b[tid] = add_m61(sh0b[tid], sh0b[tid + s]);
            sh1a[tid] = add_m61(sh1a[tid], sh1a[tid + s]); sh1b[tid] = add_m61(sh1b[tid], sh1b[tid + s]);
            sh2a[tid] = add_m61(sh2a[tid], sh2a[tid + s]); sh2b[tid] = add_m61(sh2b[tid], sh2b[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        uint64_t b = (uint64_t)blockIdx.x * 6ULL;
        out_s[b + 0] = sh0a[0]; out_s[b + 1] = sh0b[0];
        out_s[b + 2] = sh1a[0]; out_s[b + 3] = sh1b[0];
        out_s[b + 4] = sh2a[0]; out_s[b + 5] = sh2b[0];
    }
}

// First-round BaseFold Sumcheck directly on M61 base witness `f_m61` (saves 2 GiB VRAM!)
extern "C" __global__
void bf_sumcheck_round0_m61_kernel(
    const uint64_t* __restrict__ f_m61,
    const uint64_t* __restrict__ g_fp2,
    uint64_t* __restrict__ out_s,
    uint32_t half
) {
    __shared__ uint64_t sh0a[256], sh0b[256], sh1a[256], sh1b[256], sh2a[256], sh2b[256];
    uint32_t tid = threadIdx.x;
    uint32_t gid = blockIdx.x * blockDim.x + tid;
    uint32_t stride = gridDim.x * blockDim.x;
    Fp2 s0 = {0, 0}, s1 = {0, 0}, s2 = {0, 0};
    for (uint32_t i = gid; i < half; i += stride) {
        uint64_t fL = f_m61[i];
        uint64_t fR = f_m61[i + half];
        uint64_t f2 = sub_m61(add_m61(fR, fR), fL);
        Fp2 gL = { g_fp2[2ULL * i], g_fp2[2ULL * i + 1ULL] };
        Fp2 gR = { g_fp2[2ULL * (i + half)], g_fp2[2ULL * (i + half) + 1ULL] };
        Fp2 g2 = fp2_sub(fp2_add(gR, gR), gL);
        s0 = fp2_add(s0, fp2_mul_m61(gL, fL));
        s1 = fp2_add(s1, fp2_mul_m61(gR, fR));
        s2 = fp2_add(s2, fp2_mul_m61(g2, f2));
    }
    sh0a[tid] = s0.a; sh0b[tid] = s0.b;
    sh1a[tid] = s1.a; sh1b[tid] = s1.b;
    sh2a[tid] = s2.a; sh2b[tid] = s2.b;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            sh0a[tid] = add_m61(sh0a[tid], sh0a[tid + s]); sh0b[tid] = add_m61(sh0b[tid], sh0b[tid + s]);
            sh1a[tid] = add_m61(sh1a[tid], sh1a[tid + s]); sh1b[tid] = add_m61(sh1b[tid], sh1b[tid + s]);
            sh2a[tid] = add_m61(sh2a[tid], sh2a[tid + s]); sh2b[tid] = add_m61(sh2b[tid], sh2b[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0u) {
        uint64_t b = (uint64_t)blockIdx.x * 6ULL;
        out_s[b + 0] = sh0a[0]; out_s[b + 1] = sh0b[0];
        out_s[b + 2] = sh1a[0]; out_s[b + 3] = sh1b[0];
        out_s[b + 4] = sh2a[0]; out_s[b + 5] = sh2b[0];
    }
}

extern "C" __global__
void bf_fold_m61_to_fp2_kernel(
    const uint64_t* __restrict__ f_m61,
    uint64_t* __restrict__ f_out,
    uint64_t oma_a, uint64_t oma_b,
    uint64_t a_a, uint64_t a_b,
    uint32_t half
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    Fp2 oma = { oma_a, oma_b };
    Fp2 al = { a_a, a_b };
    Fp2 v = fp2_add(fp2_mul_m61(oma, f_m61[i]), fp2_mul_m61(al, f_m61[i + half]));
    f_out[2ULL * i] = v.a;
    f_out[2ULL * i + 1ULL] = v.b;
}

extern "C" __global__
void bf_fold_fp2_msb_kernel(
    const uint64_t* __restrict__ inp,
    uint64_t* __restrict__ out,
    uint64_t oma_a, uint64_t oma_b,
    uint64_t a_a, uint64_t a_b,
    uint32_t half
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    Fp2 oma = { oma_a, oma_b };
    Fp2 al = { a_a, a_b };
    Fp2 L = { inp[2ULL * i], inp[2ULL * i + 1ULL] };
    Fp2 R = { inp[2ULL * (i + half)], inp[2ULL * (i + half) + 1ULL] };
    Fp2 v = fp2_add(fp2_mul(L, oma), fp2_mul(R, al));
    out[2ULL * i] = v.a;
    out[2ULL * i + 1ULL] = v.b;
}

// ---------- GPU GKR-LogUp Projective Rational Tree & Degree-3 Sumcheck ----------

extern "C" __global__
void gkr_init_leaves_1d_kernel(
    const uint64_t* __restrict__ qk_m61,
    uint64_t* __restrict__ p_out,
    uint64_t* __restrict__ q_out,
    uint64_t beta_a, uint64_t beta_b,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    p_out[2ULL * i] = 1ULL;
    p_out[2ULL * i + 1ULL] = 0ULL;
    q_out[2ULL * i] = sub_m61(beta_a, qk_m61[i]);
    q_out[2ULL * i + 1ULL] = beta_b;
}

extern "C" __global__
void gkr_init_leaves_2d_kernel(
    const uint64_t* __restrict__ qk_m61,
    const uint64_t* __restrict__ qv_m61,
    uint64_t* __restrict__ p_out,
    uint64_t* __restrict__ q_out,
    uint64_t alpha_a, uint64_t alpha_b,
    uint64_t beta_a, uint64_t beta_b,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Fp2 alpha = { alpha_a, alpha_b };
    Fp2 beta = { beta_a, beta_b };
    Fp2 lin = fp2_add({ qk_m61[i], 0ULL }, fp2_mul_m61(alpha, qv_m61[i]));
    Fp2 qv = fp2_sub(beta, lin);
    p_out[2ULL * i] = 1ULL;
    p_out[2ULL * i + 1ULL] = 0ULL;
    q_out[2ULL * i] = qv.a;
    q_out[2ULL * i + 1ULL] = qv.b;
}

extern "C" __global__
void gkr_tree_step_kernel(
    const uint64_t* __restrict__ p_in,
    const uint64_t* __restrict__ q_in,
    uint64_t* __restrict__ p_out,
    uint64_t* __restrict__ q_out,
    uint32_t half
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    Fp2 p0 = { p_in[4ULL * i], p_in[4ULL * i + 1ULL] };
    Fp2 p1 = { p_in[4ULL * i + 2ULL], p_in[4ULL * i + 3ULL] };
    Fp2 q0 = { q_in[4ULL * i], q_in[4ULL * i + 1ULL] };
    Fp2 q1 = { q_in[4ULL * i + 2ULL], q_in[4ULL * i + 3ULL] };
    Fp2 pn = fp2_add(fp2_mul(p0, q1), fp2_mul(p1, q0));
    Fp2 qn = fp2_mul(q0, q1);
    p_out[2ULL * i] = pn.a; p_out[2ULL * i + 1ULL] = pn.b;
    q_out[2ULL * i] = qn.a; q_out[2ULL * i + 1ULL] = qn.b;
}

extern "C" __global__
void gkr_split_even_odd_kernel(
    const uint64_t* __restrict__ p_in,
    const uint64_t* __restrict__ q_in,
    uint64_t* __restrict__ p0_out,
    uint64_t* __restrict__ p1_out,
    uint64_t* __restrict__ q0_out,
    uint64_t* __restrict__ q1_out,
    uint32_t half
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    p0_out[2ULL * i] = p_in[4ULL * i];         p0_out[2ULL * i + 1ULL] = p_in[4ULL * i + 1ULL];
    p1_out[2ULL * i] = p_in[4ULL * i + 2ULL];  p1_out[2ULL * i + 1ULL] = p_in[4ULL * i + 3ULL];
    q0_out[2ULL * i] = q_in[4ULL * i];         q0_out[2ULL * i + 1ULL] = q_in[4ULL * i + 1ULL];
    q1_out[2ULL * i] = q_in[4ULL * i + 2ULL];  q1_out[2ULL * i + 1ULL] = q_in[4ULL * i + 3ULL];
}

// LSB-first degree-3 GKR gate Sumcheck round: evaluates at t = 0, 1, 2, 3 in ONE fused pass!
extern "C" __global__
void gkr_sc_round_kernel(
    const uint64_t* __restrict__ eq_a,
    const uint64_t* __restrict__ p0_a,
    const uint64_t* __restrict__ p1_a,
    const uint64_t* __restrict__ q0_a,
    const uint64_t* __restrict__ q1_a,
    uint64_t* __restrict__ out_s, // [gridDim.x, 4, 2]
    uint64_t lam_a, uint64_t lam_b,
    uint32_t half
) {
    __shared__ uint64_t sha[4][256];
    __shared__ uint64_t shb[4][256];
    uint32_t tid = threadIdx.x;
    uint32_t gid = blockIdx.x * blockDim.x + tid;
    uint32_t stride = gridDim.x * blockDim.x;
    Fp2 lam = { lam_a, lam_b };
    Fp2 acc[4] = { {0,0}, {0,0}, {0,0}, {0,0} };

    for (uint32_t i = gid; i < half; i += stride) {
        Fp2 e0 = { eq_a[4ULL*i], eq_a[4ULL*i+1ULL] }, e1 = { eq_a[4ULL*i+2ULL], eq_a[4ULL*i+3ULL] };
        Fp2 a0 = { p0_a[4ULL*i], p0_a[4ULL*i+1ULL] }, a1 = { p0_a[4ULL*i+2ULL], p0_a[4ULL*i+3ULL] };
        Fp2 b0 = { p1_a[4ULL*i], p1_a[4ULL*i+1ULL] }, b1 = { p1_a[4ULL*i+2ULL], p1_a[4ULL*i+3ULL] };
        Fp2 c0 = { q0_a[4ULL*i], q0_a[4ULL*i+1ULL] }, c1 = { q0_a[4ULL*i+2ULL], q0_a[4ULL*i+3ULL] };
        Fp2 d0 = { q1_a[4ULL*i], q1_a[4ULL*i+1ULL] }, d1 = { q1_a[4ULL*i+2ULL], q1_a[4ULL*i+3ULL] };

        Fp2 de = fp2_sub(e1, e0), da = fp2_sub(a1, a0), db = fp2_sub(b1, b0), dc = fp2_sub(c1, c0), dd = fp2_sub(d1, d0);
        Fp2 et = e0, at = a0, bt = b0, ct = c0, dt = d0;
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            Fp2 pg = fp2_add(fp2_mul(at, dt), fp2_mul(bt, ct));
            Fp2 qg = fp2_mul(ct, dt);
            Fp2 val = fp2_mul(et, fp2_add(pg, fp2_mul(qg, lam)));
            acc[t] = fp2_add(acc[t], val);
            if (t < 3) {
                et = fp2_add(et, de); at = fp2_add(at, da); bt = fp2_add(bt, db);
                ct = fp2_add(ct, dc); dt = fp2_add(dt, dd);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; t++) { sha[t][tid] = acc[t].a; shb[t][tid] = acc[t].b; }
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int t = 0; t < 4; t++) {
                sha[t][tid] = add_m61(sha[t][tid], sha[t][tid + s]);
                shb[t][tid] = add_m61(shb[t][tid], shb[t][tid + s]);
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        uint64_t base = (uint64_t)blockIdx.x * 8ULL;
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            out_s[base + 2 * t] = sha[t][0];
            out_s[base + 2 * t + 1] = shb[t][0];
        }
    }
}

extern "C" __global__
void fold_fp2_lsb_kernel(
    const uint64_t* __restrict__ inp,
    uint64_t* __restrict__ out,
    uint64_t omc_a, uint64_t omc_b,
    uint64_t c_a, uint64_t c_b,
    uint32_t half
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    Fp2 omc = { omc_a, omc_b };
    Fp2 ch = { c_a, c_b };
    Fp2 v0 = { inp[4ULL * i], inp[4ULL * i + 1ULL] };
    Fp2 v1 = { inp[4ULL * i + 2ULL], inp[4ULL * i + 3ULL] };
    Fp2 v = fp2_add(fp2_mul(v0, omc), fp2_mul(v1, ch));
    out[2ULL * i] = v.a;
    out[2ULL * i + 1ULL] = v.b;
}

extern "C" __global__
void eq_expand_fp2_kernel(
    const uint64_t* __restrict__ eq_in,
    uint64_t* __restrict__ eq_out,
    uint64_t omr_a, uint64_t omr_b,
    uint64_t r_a, uint64_t r_b,
    uint32_t half
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    Fp2 v = { eq_in[2ULL * i], eq_in[2ULL * i + 1ULL] };
    Fp2 lo = fp2_mul(v, { omr_a, omr_b });
    Fp2 hi = fp2_mul(v, { r_a, r_b });
    eq_out[2ULL * i] = lo.a;
    eq_out[2ULL * i + 1ULL] = lo.b;
    eq_out[2ULL * (i + half)] = hi.a;
    eq_out[2ULL * (i + half) + 1ULL] = hi.b;
}

extern "C" __global__
void add_scaled_fp2_slice_kernel(
    uint64_t* __restrict__ dst,
    const uint64_t* __restrict__ src,
    uint64_t sc_a, uint64_t sc_b,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Fp2 s = { src[2ULL * i], src[2ULL * i + 1ULL] };
    Fp2 d = { dst[2ULL * i], dst[2ULL * i + 1ULL] };
    Fp2 o = fp2_add(d, fp2_mul(s, { sc_a, sc_b }));
    dst[2ULL * i] = o.a;
    dst[2ULL * i + 1ULL] = o.b;
}

// Compute both equality tables in one launch. The points use least significant bit first.
extern "C" __global__
void receipt_eq(const Fp2* point, int s_bits, int v_bits, int rows, int cols, Fp2* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows + cols) return;
    int index = i < rows ? i : i - rows;
    int bits = i < rows ? s_bits : v_bits;
    if (i >= rows) point += s_bits;
    Fp2 value = {1, 0};
    for (int j = 0; j < bits; ++j) {
        Fp2 r = point[j];
        value = fp2_mul(value, (index >> j) & 1 ? r : fp2_sub({1, 0}, r));
    }
    out[i] = value;
}

// Each thread contracts the position dimension for one vocabulary entry.
extern "C" __global__
void receipt_logits(const int* scores, const Fp2* eq_s, const Fp2* eq_v,
                    int rows, int cols, Fp2* partial) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;
    Fp2 sum = {0, 0};
    if (v < cols) {
        for (int s = 0; s < rows; ++s) {
            long long x = scores[(uint64_t)s * cols + v];
            uint64_t residue = x < 0 ? P_M61 - (uint64_t)(-x) : (uint64_t)x;
            sum = fp2_add(sum, fp2_mul_m61(eq_s[s], residue));
        }
        sum = fp2_mul(sum, eq_v[v]);
    }
    __shared__ Fp2 tmp[256];
    int t = threadIdx.x;
    tmp[t] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (t < stride) tmp[t] = fp2_add(tmp[t], tmp[t + stride]);
        __syncthreads();
    }
    if (t == 0) partial[blockIdx.x] = tmp[0];
}
'''

_MOD = None


def _get_mod():
    global _MOD
    if _MOD is None:
        _MOD = cp.RawModule(code=CUDA_TS03_SRC, options=("--std=c++14",))
    return _MOD


def _reduce_fp2_host(arr_gpu: cp.ndarray, cols: int) -> list:
    """Sum [n_blocks, cols, 2] uint64 on CPU (n_blocks <= 1024, takes <0.1ms)."""
    h = cp.asnumpy(arr_gpu).reshape(-1, cols, 2)
    out = []
    for c in range(cols):
        a = int(np.sum(h[:, c, 0], dtype=object) % P)
        b = int(np.sum(h[:, c, 1], dtype=object) % P)
        out.append((a, b))
    return out


def cuda_logits_fingerprint(logits, r_v, r_s):
    """Use DLPack to consume serving scores on the producer stream."""
    import torch

    rows, cols = logits.shape
    if logits.dtype != torch.int32 or rows > 1 << len(r_s) or cols > 1 << len(r_v):
        raise ValueError("invalid logits for TS03 fingerprint")
    stream = torch.cuda.current_stream(logits.device)
    with cp.cuda.Device(logits.device.index), cp.cuda.ExternalStream(stream.cuda_stream):
        scores = cp.from_dlpack(logits.contiguous())
        point = cp.asarray(np.asarray(r_s + r_v, dtype=np.uint64))
        tables = cp.empty((rows + cols, 2), dtype=cp.uint64)
        eq = _get_mod().get_function("receipt_eq")
        eq(((rows + cols + 255) // 256,), (256,),
           (point, np.int32(len(r_s)), np.int32(len(r_v)), np.int32(rows), np.int32(cols), tables))
        eq_s, eq_v = tables[:rows], tables[rows:]
        blocks = (cols + 255) // 256
        partial = cp.empty((blocks, 2), dtype=cp.uint64)
        kernel = _get_mod().get_function("receipt_logits")
        kernel((blocks,), (256,), (scores, eq_s, eq_v, np.int32(rows), np.int32(cols), partial))
        return _reduce_fp2_host(partial, 1)[0]


def gpu_eq_table_fp2(r_vec: list) -> cp.ndarray:
    """Build exact Fp2 eq(r_vec, x) table on GPU, shape [2^k, 2] uint64."""
    mod = _get_mod()
    k_eq = mod.get_function("eq_expand_fp2_kernel")
    cur = cp.array([[1, 0]], dtype=cp.uint64)
    for bit_r in r_vec:
        half = int(cur.shape[0])
        nxt = cp.empty((half * 2, 2), dtype=cp.uint64)
        omr = fp2_sub(FP2_ONE, bit_r)
        blocks = (half + 255) // 256
        k_eq(
            (blocks,), (256,),
            (cur, nxt, np.uint64(omr[0]), np.uint64(omr[1]), np.uint64(bit_r[0]), np.uint64(bit_r[1]), np.uint32(half)),
        )
        cur = nxt
    return cur


def gpu_ntt_fp2_inplace(buf_gpu: cp.ndarray):
    """In-place forward Cooley-Tukey Radix-2 Fp2 NTT on bit-reversed input `buf_gpu` [N, 2] uint64."""
    N = int(buf_gpu.shape[0])
    assert N >= 1 and (N & (N - 1)) == 0
    if N == 1:
        return
    log_n = N.bit_length() - 1
    mod = _get_mod()
    omega_full = primitive_root_of_unity(N)

    # First up to 9 stages (512 elements per block) fused in shared memory
    shared_stages = min(log_n, 9)
    if shared_stages > 0:
        ws = np.empty((shared_stages, 2), dtype=np.uint64)
        for s in range(shared_stages):
            step = 1 << (s + 1)
            w_s = fp2_pow(omega_full, N // step)
            ws[s, 0], ws[s, 1] = w_s[0], w_s[1]
        ws_gpu = cp.asarray(ws)
        block_elems = 1 << shared_stages
        n_blocks = N // block_elems
        smem_bytes = block_elems * 16
        k_sh = mod.get_function("ntt_shared_first_stages")
        k_sh(
            (n_blocks,), (block_elems >> 1,),
            (buf_gpu, ws_gpu, np.uint32(N), np.int32(shared_stages)),
            shared_mem=smem_bytes,
        )

    k_tw = mod.get_function("build_twiddles_kernel")
    k_gl = mod.get_function("ntt_global_stage_tw")
    k_gl_fac = mod.get_function("ntt_global_stage_factored")
    tw_lo = cp.empty((16384, 2), dtype=cp.uint64)
    tw_hi = cp.empty((16384, 2), dtype=cp.uint64)
    for s in range(shared_stages, log_n):
        half = 1 << s
        step = half << 1
        w_s = fp2_pow(omega_full, N // step)
        num_bf = N >> 1
        b_gl = (num_bf + 255) // 256
        if half <= 16384:
            b_tw = (half + 255) // 256
            k_tw((b_tw,), (256,), (tw_lo, np.uint64(w_s[0]), np.uint64(w_s[1]), np.uint32(half)))
            k_gl((b_gl,), (256,), (buf_gpu, tw_lo, np.uint32(N), np.uint32(half), np.int32(s)))
        else:
            n_hi = (half + 16383) >> 14
            assert n_hi <= 16384, f"NTT half={half} exceeds 2^28 factored limit"
            w_hi_step = fp2_pow(w_s, 16384)
            k_tw((16384 // 256,), (256,), (tw_lo, np.uint64(w_s[0]), np.uint64(w_s[1]), np.uint32(16384)))
            k_tw(((n_hi + 255) // 256,), (256,), (tw_hi, np.uint64(w_hi_step[0]), np.uint64(w_hi_step[1]), np.uint32(n_hi)))
            k_gl_fac((b_gl,), (256,), (buf_gpu, tw_lo, tw_hi, np.uint32(N), np.uint32(half), np.int32(s)))


def _alloc_level_buf(n_rows: int, cols: int, dtype, mmap_holder: list):
    """Allocate a numpy array in RAM if < 2 GiB, else as an OS-backed temp memmap in /tmp."""
    nbytes = int(n_rows) * int(cols) * np.dtype(dtype).itemsize
    if nbytes >= (2 << 30):
        tf = tempfile.NamedTemporaryFile(dir="/tmp", prefix="ts03_bf_", suffix=".mmap")
        mmap_holder.append(tf)
        return np.memmap(tf, dtype=dtype, mode="w+", shape=(n_rows, cols))
    return np.empty((n_rows, cols), dtype=dtype)


class _ResidueLevel0:
    """Zero-strided-write Level-0 leaf store backed by 8 sequential arrays [r][q, 32] (j = 8*q + r)."""
    def __init__(self, res_arrays: list):
        self.res = res_arrays
    def __getitem__(self, idx: int):
        return self.res[idx & 7][idx >> 3]


def _build_merkle_levels_from_residues(res_arrays: list, N: int, mmap_holder: list):
    """
    Build all binary Merkle levels bottom-up on GPU from 8 sequential residue arrays [N/8, 32]
    using chunked GPU interleaving (zero strided disk writes, <= 8 GiB GPU VRAM, <= 4 GiB CPU RAM!).
    """
    mod = _get_mod()
    k_inter = mod.get_function("interleave_8_residues_kernel")
    k_node = mod.get_function("bf_hash_merkle_nodes_kernel")

    levels_cpu = [_ResidueLevel0(res_arrays)]
    q_cnt = N >> 3
    n_par = N >> 1
    lvl1_cpu = _alloc_level_buf(n_par, 32, np.uint8, mmap_holder)

    max_q_chunk = HASH_CHUNK
    n_chunks = max(1, (q_cnt + max_q_chunk - 1) // max_q_chunk)
    q_chunk = q_cnt // n_chunks
    for ci in range(n_chunks):
        q0 = ci * q_chunk
        q1 = q0 + q_chunk
        r_gpus = [cp.asarray(res_arrays[r][q0:q1]) for r in range(8)]
        inter_g = cp.empty((q_chunk * 8, 32), dtype=cp.uint8)
        k_inter(((q_chunk + 255) // 256,), (256,), (*r_gpus, inter_g, np.uint32(q_chunk)))
        del r_gpus
        par_chunk = q_chunk * 4
        pa_g = cp.empty((par_chunk, 32), dtype=cp.uint8)
        k_node(((par_chunk + 255) // 256,), (256,), (inter_g, pa_g, np.uint32(par_chunk)))
        del inter_g
        pa_g.get(out=lvl1_cpu[ci * par_chunk : (ci + 1) * par_chunk])
        del pa_g
    cp.get_default_memory_pool().free_all_blocks()
    levels_cpu.append(lvl1_cpu)

    # Adjacent pairs are independent. Limit transfers even when a whole level exceeds VRAM.
    while n_par > 1:
        n_par //= 2
        parents = _alloc_level_buf(n_par, 32, np.uint8, mmap_holder)
        for start in range(0, n_par, 1 << 23):
            end = min(start + (1 << 23), n_par)
            children = cp.asarray(levels_cpu[-1][2 * start : 2 * end])
            count = end - start
            result = cp.empty((count, 32), dtype=cp.uint8)
            k_node(((count + 255) // 256,), (256,), (children, result, np.uint32(count)))
            result.get(out=parents[start:end])
            del children, result
        levels_cpu.append(parents)
    cp.get_default_memory_pool().free_all_blocks()
    return bytes(levels_cpu[-1][0].tobytes()), levels_cpu


def _build_merkle_levels_gpu_to_cpu(leaf_hashes_gpu: cp.ndarray):
    """
    Build all binary Merkle levels bottom-up on GPU from `leaf_hashes_gpu` ([n_leaves, 32] uint8).
    Returns (root_bytes, levels_cpu) where levels_cpu[l] is a numpy uint8 array [n_l, 32] on CPU.
    """
    mod = _get_mod()
    k_node = mod.get_function("bf_hash_merkle_nodes_kernel")
    levels_cpu = []
    cur = leaf_hashes_gpu
    while True:
        levels_cpu.append(cp.asnumpy(cur))
        n_cur = int(cur.shape[0])
        if n_cur == 1:
            break
        n_par = n_cur >> 1
        nxt = cp.empty((n_par, 32), dtype=cp.uint8)
        blocks = (n_par + 255) // 256
        k_node((blocks,), (256,), (cur, nxt, np.uint32(n_par)))
        cur = nxt
    return bytes(levels_cpu[-1][0].tobytes()), levels_cpu


def _open_merkle_multi_from_levels(levels_cpu: list, unique_sorted_indices: list) -> list:
    """Extract minimal deduplicated auxiliary hashes from CPU numpy level arrays [n_l, 32]."""
    depth = len(levels_cpu) - 1
    aux_hashes = []
    cur_indices = list(unique_sorted_indices)
    for lvl in range(depth):
        nxt_indices = []
        i = 0
        n_cur = len(cur_indices)
        lvl_arr = levels_cpu[lvl]
        while i < n_cur:
            idx = cur_indices[i]
            sib = idx ^ 1
            if (idx & 1) == 0 and (i + 1) < n_cur and cur_indices[i + 1] == sib:
                nxt_indices.append(idx >> 1)
                i += 2
            else:
                aux_hashes.append(bytes(lvl_arr[sib].tobytes()))
                nxt_indices.append(idx >> 1)
                i += 1
        cur_indices = nxt_indices
    return aux_hashes


class CudaBaseFoldCommitment:
    """
    GPU-accelerated BaseFold commitment for M61 base witness (1D uint64 array).
    Stream hash outputs to host storage while keeping the message and NTT on device.
    """
    def __init__(
        self,
        witness_m61: np.ndarray,
        blowup: int = BASEFOLD_BLOWUP,
        fold_log: int = BASEFOLD_FOLD_LOG,
        keep_on_gpu: bool = False,
    ):
        assert witness_m61.ndim == 1 and blowup == 8 and fold_log == 3
        self.is_m61_base = True
        self.blowup = 8
        self.fold_log = 3
        self.orig_len = int(witness_m61.shape[0])
        self.total_len = 1 << max(BASEFOLD_MIN_STOP_LOG, (max(1, self.orig_len) - 1).bit_length())
        self.log_total = self.total_len.bit_length() - 1
        self.stop_log = basefold_stop_log(self.log_total, self.fold_log)
        self.rounds = self.log_total - self.stop_log
        check_capacity(self.total_len, True)
        self._mmap_files = []
        profile = os.getenv("TS03_PROFILE") == "1"
        timings = {}
        last = time.perf_counter()

        def mark(name):
            nonlocal last
            if profile:
                cp.cuda.get_current_stream().synchronize()
                now = time.perf_counter()
                timings[name] = timings.get(name, 0) + now - last
                last = now

        if self.orig_len == self.total_len and witness_m61.dtype == np.uint64:
            self.flat_m61 = np.ascontiguousarray(witness_m61)
        else:
            self.flat_m61 = np.zeros(self.total_len, dtype=np.uint64)
            self.flat_m61[: self.orig_len] = witness_m61

        N = self.total_len
        mod = _get_mod()
        k_prep = mod.get_function("prep_coset_m61_kernel")
        k_leaf = mod.get_function("bf_hash_coset_residue_compact_kernel")

        msg_gpu = cp.asarray(self.flat_m61)
        mark("setup_upload")
        if self.rounds == 0:
            # Trivial tiny vector (N <= 16)
            buf = cp.zeros((8 * N, 2), dtype=cp.uint64)
            msg_fp2 = cp.zeros((N, 2), dtype=cp.uint64)
            msg_fp2[:, 0] = msg_gpu
            mod.get_function("prep_basefold_fp2_kernel")(((8 * N + 255) // 256,), (256,), (msg_fp2, buf, np.uint32(8 * N)))
            gpu_ntt_fp2_inplace(buf)
            cw_le = np.ascontiguousarray(cp.asnumpy(buf), dtype="<u8").tobytes()
            self.root = hashlib.sha256(b"TS03-BF-TRIVIAL:" + cw_le).digest()
            self.levels_0 = None
        else:
            om8n = primitive_root_of_unity(8 * N)
            buf_gpu = cp.empty((N, 2), dtype=cp.uint64)
            q_cnt = N >> 3
            chunk = min(q_cnt, HASH_CHUNK)
            lh_r_gpu = cp.empty((chunk, 32), dtype=cp.uint8)
            lh_rc_gpu = cp.empty_like(lh_r_gpu)
            res_arrays = [_alloc_level_buf(q_cnt, 32, np.uint8, self._mmap_files) for _ in range(8)]
            b_n = (N + 255) // 256
            b_q = (chunk + 255) // 256

            for r in range(5):  # r = 0, 1, 2, 3, 4 (r=5,6,7 handled by conjugate of 3,2,1!)
                wr = fp2_pow(om8n, r)
                k_prep(
                    (b_n,), (256,),
                    (msg_gpu, buf_gpu, np.uint64(wr[0]), np.uint64(wr[1]), np.uint32(N), np.int32(self.log_total), np.int32(1 if r == 0 else 0)),
                )
                mark("prepare")
                gpu_ntt_fp2_inplace(buf_gpu)
                mark("ntt")
                do_conj = 1 if 1 <= r <= 3 else 0
                for offset in range(0, q_cnt, chunk):
                    k_leaf((b_q,), (256,), (buf_gpu, lh_r_gpu, lh_rc_gpu, np.uint32(N),
                                           np.uint32(r), np.int32(do_conj), np.uint32(offset)))
                    mark("hash")
                    span = slice(offset, offset + chunk)
                    lh_r_gpu.get(out=res_arrays[r][span])
                    if do_conj:
                        lh_rc_gpu.get(out=res_arrays[8 - r][span])
                    mark("download")

            del buf_gpu, lh_r_gpu, lh_rc_gpu
            if not keep_on_gpu:
                del msg_gpu
                msg_gpu = None
            cp.get_default_memory_pool().free_all_blocks()
            self.root, self.levels_0 = _build_merkle_levels_from_residues(res_arrays, N, self._mmap_files)

        if profile:
            mark("merkle")
            print(f"TS03 commitment N={N} seconds={timings}", flush=True)
        self._msg_gpu = msg_gpu if keep_on_gpu else None
        if not keep_on_gpu and msg_gpu is not None:
            del msg_gpu
            cp.get_default_memory_pool().free_all_blocks()

    def eval_mle(self, r_vec: list):
        from tokenscope.ts02_pcs import eval_mle_sparse_m61
        assert len(r_vec) == self.log_total
        return eval_mle_sparse_m61(self.flat_m61, r_vec)


def _eval_layer0_cosets_gpu(msg_gpu: cp.ndarray, unique_q: list, N: int, log_n: int) -> list:
    """
    Evaluate exact layer-0 8-element cosets [cw[j + b*N] for b in 0..7] for all j in unique_q
    directly from msg_gpu without ever allocating the 8*N codeword!
    """
    Q = len(unique_q)
    mod = _get_mod()
    k_ev = mod.get_function("eval_layer0_coset_chunks_kernel")
    om8n = primitive_root_of_unity(8 * N)
    om8 = primitive_root_of_unity(8)
    q_gpu = cp.asarray(np.array(unique_q, dtype=np.uint32))

    chunk_sz = N >> 3
    grid_x = min(64, max(1, (chunk_sz + 255) // 256))
    part = cp.empty((Q, 8, grid_x, 2), dtype=cp.uint64)
    k_ev(
        (grid_x, Q, 8), (256,),
        (msg_gpu, q_gpu, part, np.uint64(om8n[0]), np.uint64(om8n[1]), np.uint32(N), np.int32(log_n), np.uint32(Q)),
    )
    part_cpu = cp.asnumpy(part)
    # Sum over grid_x -> S[q, v]
    cosets = []
    om8_pows = [[fp2_pow(om8, (b * v) % 8) for v in range(8)] for b in range(8)]
    for qi in range(Q):
        S_v = []
        for v in range(8):
            sa = int(np.sum(part_cpu[qi, v, :, 0], dtype=object) % P)
            sb = int(np.sum(part_cpu[qi, v, :, 1], dtype=object) % P)
            S_v.append((sa, sb))
        coset = []
        for b in range(8):
            acc = FP2_ZERO
            for v in range(8):
                acc = fp2_add(acc, fp2_mul(S_v[v], om8_pows[b][v]))
            coset.append([acc[0], acc[1]])
        cosets.append(coset)
    return cosets


def cuda_accumulate_batch_eq_gpu(total_len: int, gammas: list, claims: list) -> cp.ndarray:
    """
    GPU-accelerated sparse eq() accumulation for BaseFold batch opening.
    Groups claims by boolean high-bit suffix so each slice's local eq table is scattered once.
    """
    mod = _get_mod()
    k_add = mod.get_function("add_scaled_fp2_slice_kernel")
    g_gpu = cp.zeros((total_len, 2), dtype=cp.uint64)

    # Accumulate small slices (<= 2^13) on CPU and upload once if needed; large slices on GPU
    g_cpu_small = None
    eq_cache = {}
    for g_k, (r_vec, _v_k) in zip(gammas, claims):
        if g_k == FP2_ZERO:
            continue
        k = len(r_vec)
        # Split trailing boolean bits
        non_bool_len = k
        while non_bool_len > 0:
            bit = r_vec[non_bool_len - 1]
            if bit == FP2_ZERO or bit == FP2_ONE:
                non_bool_len -= 1
            else:
                break
        offset = 0
        for b in range(non_bool_len, k):
            if r_vec[b] == FP2_ONE:
                offset |= (1 << b)
        slice_len = 1 << non_bool_len
        if non_bool_len == 0:
            # Point claim! Accumulate directly into CPU dict or g_cpu_small
            if g_cpu_small is None:
                g_cpu_small = {}
            prev = g_cpu_small.get(offset, FP2_ZERO)
            g_cpu_small[offset] = fp2_add(prev, g_k)
        else:
            key = tuple(r_vec[:non_bool_len])
            eq_gpu = eq_cache.get(key)
            if eq_gpu is None:
                eq_gpu = gpu_eq_table_fp2(r_vec[:non_bool_len])
                if len(eq_cache) < 256 and slice_len <= (1 << 18):
                    eq_cache[key] = eq_gpu
            blocks = (slice_len + 255) // 256
            k_add(
                (blocks,), (256,),
                (g_gpu[offset : offset + slice_len], eq_gpu, np.uint64(g_k[0]), np.uint64(g_k[1]), np.uint32(slice_len)),
            )

    if g_cpu_small:
        idxs = np.array(list(g_cpu_small.keys()), dtype=np.int64)
        vals = np.array([[v[0], v[1]] for v in g_cpu_small.values()], dtype=np.uint64)
        idxs_g = cp.asarray(idxs)
        vals_g = cp.asarray(vals)
        # Scatter-add on GPU (indices are unique!)
        cur = g_gpu[idxs_g]
        s0 = cur[:, 0] + vals_g[:, 0]
        s0 = cp.where(s0 >= P, s0 - P, s0)
        s1 = cur[:, 1] + vals_g[:, 1]
        s1 = cp.where(s1 >= P, s1 - P, s1)
        g_gpu[idxs_g, 0] = s0
        g_gpu[idxs_g, 1] = s1

    return g_gpu


def cuda_basefold_batch_open(
    comm: CudaBaseFoldCommitment,
    claims: list,
    tr: TS02Transcript,
    tag: bytes = b"bf",
    num_queries: int = BASEFOLD_NUM_QUERIES,
) -> dict:
    """
    Bit-exact GPU BaseFold batch opening matching `basefold_batch_open` and Rust `basefold.rs`.
    Never allocates the 8*N layer-0 codeword during opening!
    """
    if num_queries != BASEFOLD_NUM_QUERIES:
        raise ValueError(f"basefold: num_queries must equal {BASEFOLD_NUM_QUERIES}")
    K = len(claims)
    assert K >= 1
    log_n = comm.log_total
    fold_log = comm.fold_log
    stop_log = comm.stop_log
    rounds = comm.rounds
    blowup = comm.blowup
    N = comm.total_len

    tr.absorb_u64(tag + b":params", (log_n, blowup, fold_log, stop_log, num_queries))
    gammas = tr.squeeze_fp2_vec(tag + b":batch_gamma", K)

    mod = _get_mod()
    k_sc0 = mod.get_function("bf_sumcheck_round0_m61_kernel")
    k_sc = mod.get_function("bf_sumcheck_round_kernel")
    k_f0 = mod.get_function("bf_fold_m61_to_fp2_kernel")
    k_f = mod.get_function("bf_fold_fp2_msb_kernel")
    k_prep_fp2 = mod.get_function("prep_basefold_fp2_kernel")
    k_full_leaf = mod.get_function("bf_hash_full_cw_leaves_kernel")

    g_gpu = cuda_accumulate_batch_eq_gpu(N, gammas, claims)
    msg_gpu = comm._msg_gpu if comm._msg_gpu is not None else cp.asarray(comm.flat_m61)
    f_gpu = None

    sumcheck_polys = []
    layer_roots = []
    # Store intermediate layers (levels_cpu, cw_cpu) for layers >= 1 (memmap-backed when >= 2 GiB)
    extra_layers = []
    open_mmaps = []

    for rnd in range(rounds):
        half = (N >> (rnd + 1))
        n_blocks = min(512, max(1, (half + 255) // 256))
        out_s = cp.empty((n_blocks, 3, 2), dtype=cp.uint64)
        if rnd == 0:
            k_sc0((n_blocks,), (256,), (msg_gpu, g_gpu, out_s, np.uint32(half)))
        else:
            k_sc((n_blocks,), (256,), (f_gpu, g_gpu, out_s, np.uint32(half)))
        s0, s1, s2 = _reduce_fp2_host(out_s, 3)
        sumcheck_polys.append((s0, s1, s2))

        tr.absorb_fp2(tag + f":sc:{rnd}".encode(), (s0, s1, s2))
        alpha = tr.squeeze_fp2(tag + f":a:{rnd}".encode())
        oma = fp2_sub(FP2_ONE, alpha)

        b_h = (half + 255) // 256
        f_nxt = cp.empty((half, 2), dtype=cp.uint64)
        if rnd == 0:
            k_f0(
                (b_h,), (256,),
                (msg_gpu, f_nxt, np.uint64(oma[0]), np.uint64(oma[1]), np.uint64(alpha[0]), np.uint64(alpha[1]), np.uint32(half)),
            )
        else:
            k_f(
                (b_h,), (256,),
                (f_gpu, f_nxt, np.uint64(oma[0]), np.uint64(oma[1]), np.uint64(alpha[0]), np.uint64(alpha[1]), np.uint32(half)),
            )
        f_gpu = f_nxt

        # In-place race-free MSB fold on g_gpu (each thread i < half reads i and i+half, writes i!)
        k_f(
            (b_h,), (256,),
            (g_gpu, g_gpu, np.uint64(oma[0]), np.uint64(oma[1]), np.uint64(alpha[0]), np.uint64(alpha[1]), np.uint32(half)),
        )
        g_gpu = g_gpu[:half]
        if rnd == 0 and comm._msg_gpu is None:
            del msg_gpu
            msg_gpu = None
            cp.get_default_memory_pool().free_all_blocks()
        elif rnd == 1:
            g_gpu = g_gpu.copy()
            cp.get_default_memory_pool().free_all_blocks()

        # Every fold_log rounds (except after final round), encode folded `f_gpu` directly to RS codeword!
        if ((rnd + 1) % fold_log) == 0 and (rnd + 1) < rounds:
            cw_len = half * 8
            n_leaves = half
            cw_gpu = cp.empty((cw_len, 2), dtype=cp.uint64)
            k_prep_fp2(((cw_len + 255) // 256,), (256,), (f_gpu, cw_gpu, np.uint32(cw_len)))
            gpu_ntt_fp2_inplace(cw_gpu)
            lh_gpu = cp.empty((n_leaves, 32), dtype=cp.uint8)
            k_full_leaf(((n_leaves + 255) // 256,), (256,), (cw_gpu, lh_gpu, np.uint32(n_leaves)))
            root_l, lvls_l = _build_merkle_levels_gpu_to_cpu(lh_gpu)
            cw_buf = _alloc_level_buf(cw_len, 2, np.uint64, open_mmaps)
            cw_buf[:] = cp.asnumpy(cw_gpu)
            extra_layers.append((lvls_l, cw_buf, n_leaves))
            del cw_gpu, lh_gpu
            layer_roots.append(root_l)
            tr.absorb_bytes(tag + f":root:{len(layer_roots)}".encode(), root_l)

    if f_gpu is None:
        final_coeffs = [(int(v), 0) for v in comm.flat_m61]
    else:
        f_cpu = cp.asnumpy(f_gpu)
        final_coeffs = [(int(f_cpu[i, 0]), int(f_cpu[i, 1])) for i in range(int(f_cpu.shape[0]))]
    del g_gpu, f_gpu
    tr.absorb_fp2(tag + b":final", final_coeffs)

    # Open t=128 queries across all layers!
    layer_openings = []
    if rounds > 0:
        n_leaves_0 = N
        q_init = tr.squeeze_indices(tag + b":q", num_queries, n_leaves_0)
        cur_q = list(q_init)

        # Layer 0: direct GPU coset eval + CPU Merkle multi-proof
        uniq_0 = sorted(set(cur_q))
        if msg_gpu is None:
            msg_gpu = cp.asarray(comm.flat_m61)
        cosets_0 = _eval_layer0_cosets_gpu(msg_gpu, uniq_0, N, log_n)
        aux_0 = _open_merkle_multi_from_levels(comm.levels_0, uniq_0)
        layer_openings.append({
            "cosets": cosets_0,
            "aux_hashes": [h.hex() for h in aux_0],
        })

        for li, (lvls_l, cw_cpu, n_leaves_l) in enumerate(extra_layers):
            cur_q = [q % n_leaves_l for q in cur_q]
            uniq = sorted(set(cur_q))
            cosets = []
            for j in uniq:
                c = [[int(cw_cpu[j + b * n_leaves_l, 0]), int(cw_cpu[j + b * n_leaves_l, 1])] for b in range(8)]
                cosets.append(c)
            aux = _open_merkle_multi_from_levels(lvls_l, uniq)
            layer_openings.append({
                "cosets": cosets,
                "aux_hashes": [h.hex() for h in aux],
            })

    if comm._msg_gpu is None and msg_gpu is not None:
        del msg_gpu
    cp.get_default_memory_pool().free_all_blocks()

    return {
        "log_n": log_n,
        "blowup": blowup,
        "fold_log": fold_log,
        "stop_log": stop_log,
        "sumcheck_polys": sumcheck_polys,
        "layer_roots": [r.hex() for r in layer_roots],
        "final_coeffs": final_coeffs,
        "layer_openings": layer_openings,
    }


# ---------- GPU GKR-LogUp Prover ----------

def cuda_prove_rational_tree_gkr(
    p_leaves_gpu: cp.ndarray,
    q_leaves_gpu: cp.ndarray,
    tr: TS02Transcript,
    tag: bytes,
):
    """Bit-exact GPU mirror of `prove_rational_tree_gkr`."""
    mod = _get_mod()
    k_step = mod.get_function("gkr_tree_step_kernel")
    k_split = mod.get_function("gkr_split_even_odd_kernel")
    k_sc = mod.get_function("gkr_sc_round_kernel")
    k_fold = mod.get_function("fold_fp2_lsb_kernel")

    n = int(p_leaves_gpu.shape[0])
    k = n.bit_length() - 1

    rev_p = [p_leaves_gpu]
    rev_q = [q_leaves_gpu]
    cur_p, cur_q = p_leaves_gpu, q_leaves_gpu
    while int(cur_p.shape[0]) > 1:
        half = int(cur_p.shape[0]) >> 1
        nxt_p = cp.empty((half, 2), dtype=cp.uint64)
        nxt_q = cp.empty((half, 2), dtype=cp.uint64)
        blocks = (half + 255) // 256
        k_step((blocks,), (256,), (cur_p, cur_q, nxt_p, nxt_q, np.uint32(half)))
        rev_p.append(nxt_p)
        rev_q.append(nxt_q)
        cur_p, cur_q = nxt_p, nxt_q

    rev_p.reverse()
    rev_q.reverse()
    layers_p, layers_q = rev_p, rev_q

    pr0 = cp.asnumpy(layers_p[0])
    qr0 = cp.asnumpy(layers_q[0])
    p_root = (int(pr0[0, 0]), int(pr0[0, 1]))
    q_root = (int(qr0[0, 0]), int(qr0[0, 1]))
    if q_root == FP2_ZERO:
        raise ZeroDivisionError(f"GKR-LogUp {tag.decode()}: zero denominator in rational tree")

    tr.absorb_fp2(tag + b":root", (p_root, q_root))
    r_cur = []
    v_p, v_q = p_root, q_root
    layer_proofs = []

    for ell in range(k):
        ltag = tag + f":l{ell}".encode()
        p_next = layers_p[ell + 1]
        q_next = layers_q[ell + 1]
        half_ell = int(p_next.shape[0]) >> 1

        if ell == 0:
            pn = cp.asnumpy(p_next)
            qn = cp.asnumpy(q_next)
            c_p0 = (int(pn[0, 0]), int(pn[0, 1]))
            c_p1 = (int(pn[1, 0]), int(pn[1, 1]))
            c_q0 = (int(qn[0, 0]), int(qn[0, 1]))
            c_q1 = (int(qn[1, 0]), int(qn[1, 1]))
            fins = [c_p0, c_p1, c_q0, c_q1]
            tr.absorb_fp2(ltag + b":l0fin", fins)
            tau = tr.squeeze_fp2(ltag + b":tau")
            r_cur = [tau]
            omt = fp2_sub(FP2_ONE, tau)
            v_p = fp2_add(fp2_mul(omt, c_p0), fp2_mul(tau, c_p1))
            v_q = fp2_add(fp2_mul(omt, c_q0), fp2_mul(tau, c_q1))
            layer_proofs.append({"polys": [], "fins": fins})
        else:
            lam = tr.squeeze_fp2(ltag + b":lam")
            eq_a = gpu_eq_table_fp2(r_cur)
            p0_a = cp.empty((half_ell, 2), dtype=cp.uint64)
            p1_a = cp.empty((half_ell, 2), dtype=cp.uint64)
            q0_a = cp.empty((half_ell, 2), dtype=cp.uint64)
            q1_a = cp.empty((half_ell, 2), dtype=cp.uint64)
            k_split(((half_ell + 255) // 256,), (256,), (p_next, q_next, p0_a, p1_a, q0_a, q1_a, np.uint32(half_ell)))

            claimed = fp2_add(v_p, fp2_mul(lam, v_q))
            sc_tag = ltag + b":sc"
            tr.absorb_fp2(sc_tag + b":sum", (claimed,))
            polys = []
            x_star = []
            for rnd in range(ell):
                h_r = int(eq_a.shape[0]) >> 1
                nb = min(512, max(1, (h_r + 255) // 256))
                out_s = cp.empty((nb, 4, 2), dtype=cp.uint64)
                k_sc((nb,), (256,), (eq_a, p0_a, p1_a, q0_a, q1_a, out_s, np.uint64(lam[0]), np.uint64(lam[1]), np.uint32(h_r)))
                evals = _reduce_fp2_host(out_s, 4)
                if rnd == 0:
                    assert fp2_add(evals[0], evals[1]) == claimed, f"GKR {tag.decode()} layer {ell} sum mismatch"
                polys.append(evals)
                tr.absorb_fp2(sc_tag + f":r{rnd}".encode(), evals)
                ch = tr.squeeze_fp2(sc_tag + f":c{rnd}".encode())
                x_star.append(ch)
                omc = fp2_sub(FP2_ONE, ch)
                bf = (h_r + 255) // 256
                eq_n = cp.empty((h_r, 2), dtype=cp.uint64)
                p0_n = cp.empty((h_r, 2), dtype=cp.uint64)
                p1_n = cp.empty((h_r, 2), dtype=cp.uint64)
                q0_n = cp.empty((h_r, 2), dtype=cp.uint64)
                q1_n = cp.empty((h_r, 2), dtype=cp.uint64)
                for src_x, dst_x in ((eq_a, eq_n), (p0_a, p0_n), (p1_a, p1_n), (q0_a, q0_n), (q1_a, q1_n)):
                    k_fold((bf,), (256,), (src_x, dst_x, np.uint64(omc[0]), np.uint64(omc[1]), np.uint64(ch[0]), np.uint64(ch[1]), np.uint32(h_r)))
                eq_a, p0_a, p1_a, q0_a, q1_a = eq_n, p0_n, p1_n, q0_n, q1_n

            fins = []
            for arr in (eq_a, p0_a, p1_a, q0_a, q1_a):
                v = cp.asnumpy(arr)
                fins.append((int(v[0, 0]), int(v[0, 1])))
            tr.absorb_fp2(sc_tag + b":fin", fins)
            _, c_p0, c_p1, c_q0, c_q1 = fins

            tau = tr.squeeze_fp2(ltag + b":tau")
            r_cur = [tau] + list(x_star)
            omt = fp2_sub(FP2_ONE, tau)
            v_p = fp2_add(fp2_mul(omt, c_p0), fp2_mul(tau, c_p1))
            v_q = fp2_add(fp2_mul(omt, c_q0), fp2_mul(tau, c_q1))
            layer_proofs.append({"polys": polys, "fins": fins})
            del eq_a, p0_a, p1_a, q0_a, q1_a

    del layers_p, layers_q
    cp.get_default_memory_pool().free_all_blocks()
    return {
        "p_root": p_root,
        "q_root": q_root,
        "layers": layer_proofs,
    }, r_cur, v_p, v_q


def cuda_prove_gkr_logup(
    qk_m61: np.ndarray,
    qv_m61,
    tk_m61: np.ndarray,
    tv_m61,
    m_m61: np.ndarray,
    alpha,
    beta,
    tr: TS02Transcript,
    tag: bytes,
):
    """Bit-exact GPU drop-in replacement for `prove_gkr_logup` over M61 integer arrays."""
    mod = _get_mod()
    n_q = int(qk_m61.shape[0])
    n_t = int(tk_m61.shape[0])

    p_w = cp.empty((n_q, 2), dtype=cp.uint64)
    q_w = cp.empty((n_q, 2), dtype=cp.uint64)
    qk_g = cp.asarray(np.ascontiguousarray(qk_m61, dtype=np.uint64))
    bq = (n_q + 255) // 256
    if qv_m61 is None:
        mod.get_function("gkr_init_leaves_1d_kernel")(
            (bq,), (256,), (qk_g, p_w, q_w, np.uint64(beta[0]), np.uint64(beta[1]), np.uint32(n_q))
        )
    else:
        qv_g = cp.asarray(np.ascontiguousarray(qv_m61, dtype=np.uint64))
        mod.get_function("gkr_init_leaves_2d_kernel")(
            (bq,), (256,),
            (qk_g, qv_g, p_w, q_w, np.uint64(alpha[0]), np.uint64(alpha[1]), np.uint64(beta[0]), np.uint64(beta[1]), np.uint32(n_q)),
        )
        del qv_g
    del qk_g
    tree_w, r_w, vp_w, vq_w = cuda_prove_rational_tree_gkr(p_w, q_w, tr, tag + b":w")
    del p_w, q_w

    # Table tree (n_t = 65536)
    p_t = cp.zeros((n_t, 2), dtype=cp.uint64)
    p_t[:, 0] = cp.asarray(np.ascontiguousarray(m_m61, dtype=np.uint64))
    q_t = cp.empty((n_t, 2), dtype=cp.uint64)
    tk_g = cp.asarray(np.ascontiguousarray(tk_m61, dtype=np.uint64))
    bt = (n_t + 255) // 256
    if tv_m61 is None:
        # Temporarily reuse 1d kernel into dummy_p then discard dummy_p
        dummy_p = cp.empty((n_t, 2), dtype=cp.uint64)
        mod.get_function("gkr_init_leaves_1d_kernel")(
            (bt,), (256,), (tk_g, dummy_p, q_t, np.uint64(beta[0]), np.uint64(beta[1]), np.uint32(n_t))
        )
        del dummy_p
    else:
        tv_g = cp.asarray(np.ascontiguousarray(tv_m61, dtype=np.uint64))
        dummy_p = cp.empty((n_t, 2), dtype=cp.uint64)
        mod.get_function("gkr_init_leaves_2d_kernel")(
            (bt,), (256,),
            (tk_g, tv_g, dummy_p, q_t, np.uint64(alpha[0]), np.uint64(alpha[1]), np.uint64(beta[0]), np.uint64(beta[1]), np.uint32(n_t)),
        )
        del tv_g, dummy_p
    del tk_g
    tree_t, r_t, vp_t, vq_t = cuda_prove_rational_tree_gkr(p_t, q_t, tr, tag + b":t")
    del p_t, q_t

    assert fp2_mul(tree_w["p_root"], tree_t["q_root"]) == fp2_mul(tree_t["p_root"], tree_w["q_root"]), (
        f"GKR-LogUp {tag.decode()}: rational sum mismatch"
    )
    assert vp_w == FP2_ONE

    from tokenscope.ts02_pcs import eval_mle_sparse_m61
    main_claims = []
    if qv_m61 is None:
        v_qk = fp2_sub(beta, vq_w)
        main_claims.append(("qk", r_w, v_qk))
        leaf_q_evals = []
    else:
        v_qk = eval_mle_sparse_m61(qk_m61, r_w)
        v_qv = eval_mle_sparse_m61(qv_m61, r_w)
        assert fp2_sub(beta, fp2_add(v_qk, fp2_mul(alpha, v_qv))) == vq_w
        leaf_q_evals = [v_qk, v_qv]
        tr.absorb_fp2(tag + b":qleaf", leaf_q_evals)
        main_claims.append(("qk", r_w, v_qk))
        main_claims.append(("qv", r_w, v_qv))
    main_claims.append(("m", r_t, vp_t))

    return {
        "tree_w": tree_w,
        "tree_t": tree_t,
        "leaf_q_evals": leaf_q_evals,
    }, main_claims
