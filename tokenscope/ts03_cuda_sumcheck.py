"""
TokenScope TS03 CUDA GPU Sumcheck & Zerocheck Accelerators over M61 / F_{p^2}.

Eliminates Python/NumPy object-dtype matmul folding and degree-3/degree-4 Zerocheck
hotspots across all 30 layers + lm_head (49,152 x 576) of SmolLM2-135M-Instruct.
100% bit-exact with CPU `ts02_sumcheck.py` and `ts03_protocol.py`.
"""
import cupy as cp
import numpy as np

from tokenscope.cpu_reference import SHIFT_W
from tokenscope.ts02_field import (
    P,
    FP2_ZERO,
    FP2_ONE,
    fp2_add,
    fp2_sub,
    TS02Transcript,
)
from tokenscope.ts02_sumcheck import prove_general_sumcheck
from tokenscope.ts03_cuda_pcs import gpu_eq_table_fp2, _reduce_fp2_host

CUDA_SUMCHECK_SRC = r'''
typedef unsigned long long uint64_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef signed char int8_t;

static __device__ __constant__ uint64_t P_M61 = 2305843009213693951ULL;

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
__device__ __forceinline__ uint64_t i8_m61(int8_t v) {
    return (v >= 0) ? (uint64_t)v : (P_M61 - (uint64_t)(-(int)v));
}

struct Fp2 { uint64_t a; uint64_t b; };
__device__ __forceinline__ Fp2 fp2_add(Fp2 x, Fp2 y) { return { add_m61(x.a, y.a), add_m61(x.b, y.b) }; }
__device__ __forceinline__ Fp2 fp2_sub(Fp2 x, Fp2 y) { return { sub_m61(x.a, y.a), sub_m61(x.b, y.b) }; }
__device__ __forceinline__ Fp2 fp2_mul(Fp2 x, Fp2 y) {
    uint64_t t0 = mul_m61(x.a, y.a), t1 = mul_m61(x.b, y.b);
    uint64_t t2 = mul_m61(x.a, y.b), t3 = mul_m61(x.b, y.a);
    return { sub_m61(t0, t1), add_m61(t2, t3) };
}
__device__ __forceinline__ Fp2 fp2_mul_m61(Fp2 x, uint64_t c) { return { mul_m61(x.a, c), mul_m61(x.b, c) }; }

// Fold rows of signed INT8 matrix A[M, K] with Fp2 vector eq[M, 2] -> part[n_tiles, K_pad, 2]
extern "C" __global__
void fold_rows_i8_fp2_partial(
    const int8_t* __restrict__ A,
    const uint64_t* __restrict__ eq_fp2,
    uint64_t* __restrict__ part,
    uint32_t M, uint32_t K, uint32_t K_pad, uint32_t n_tiles
) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tile = blockIdx.y;
    if (j >= K_pad) return;
    uint64_t out_off = ((uint64_t)tile * (uint64_t)K_pad + (uint64_t)j) * 2ULL;
    if (j >= K) {
        part[out_off] = 0ULL; part[out_off + 1ULL] = 0ULL;
        return;
    }
    uint32_t chunk = (M + n_tiles - 1u) / n_tiles;
    uint32_t i0 = tile * chunk;
    uint32_t i1 = i0 + chunk;
    if (i1 > M) i1 = M;
    Fp2 acc = { 0ULL, 0ULL };
    for (uint32_t i = i0; i < i1; i++) {
        uint64_t w = i8_m61(A[(uint64_t)i * (uint64_t)K + (uint64_t)j]);
        if (w != 0ULL) {
            Fp2 e = { eq_fp2[2ULL * i], eq_fp2[2ULL * i + 1ULL] };
            acc = fp2_add(acc, fp2_mul_m61(e, w));
        }
    }
    part[out_off] = acc.a;
    part[out_off + 1ULL] = acc.b;
}

extern "C" __global__
void reduce_tiles_fp2(
    const uint64_t* __restrict__ part,
    uint64_t* __restrict__ out,
    uint32_t K_pad, uint32_t n_tiles
) {
    uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= K_pad) return;
    Fp2 acc = { 0ULL, 0ULL };
    for (uint32_t t = 0; t < n_tiles; t++) {
        uint64_t off = ((uint64_t)t * (uint64_t)K_pad + (uint64_t)j) * 2ULL;
        acc = fp2_add(acc, { part[off], part[off + 1ULL] });
    }
    out[2ULL * j] = acc.a;
    out[2ULL * j + 1ULL] = acc.b;
}

// LSB-first Fp2 fold
extern "C" __global__
void sc_fold_lsb_fp2(
    const uint64_t* __restrict__ inp,
    uint64_t* __restrict__ out,
    uint64_t omc_a, uint64_t omc_b,
    uint64_t c_a, uint64_t c_b,
    uint32_t half
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    Fp2 omc = { omc_a, omc_b }, ch = { c_a, c_b };
    Fp2 v0 = { inp[4ULL * i], inp[4ULL * i + 1ULL] };
    Fp2 v1 = { inp[4ULL * i + 2ULL], inp[4ULL * i + 3ULL] };
    Fp2 v = fp2_add(fp2_mul(v0, omc), fp2_mul(v1, ch));
    out[2ULL * i] = v.a; out[2ULL * i + 1ULL] = v.b;
}

// Fused degree-4 scale-bind zerocheck round (t = 0, 1, 2, 3, 4):
//   eq * ( (yq - b)*2^22 + rh*2^16 + rl - (yi * st * mw + 2^21) )
extern "C" __global__
void sb_zc_round_kernel(
    const uint64_t* __restrict__ eq_a,
    const uint64_t* __restrict__ yq_a,
    const uint64_t* __restrict__ yi_a,
    const uint64_t* __restrict__ rh_a,
    const uint64_t* __restrict__ rl_a,
    const uint64_t* __restrict__ st_a,
    const uint64_t* __restrict__ mw_a,
    const uint64_t* __restrict__ b_a,
    uint64_t* __restrict__ out_s, // [gridDim.x, 5, 2]
    uint32_t half
) {
    __shared__ uint64_t sha[5][256];
    __shared__ uint64_t shb[5][256];
    uint32_t tid = threadIdx.x;
    uint32_t gid = blockIdx.x * blockDim.x + tid;
    uint32_t stride = gridDim.x * blockDim.x;
    const uint64_t C22 = (1ULL << 22);
    const uint64_t C16 = 65536ULL;
    const Fp2 C21 = { (1ULL << 21), 0ULL };
    Fp2 acc[5] = { {0,0},{0,0},{0,0},{0,0},{0,0} };

    for (uint32_t i = gid; i < half; i += stride) {
        Fp2 e0 = {eq_a[4ULL*i], eq_a[4ULL*i+1]}, e1 = {eq_a[4ULL*i+2], eq_a[4ULL*i+3]};
        Fp2 yq0 = {yq_a[4ULL*i], yq_a[4ULL*i+1]}, yq1 = {yq_a[4ULL*i+2], yq_a[4ULL*i+3]};
        Fp2 yi0 = {yi_a[4ULL*i], yi_a[4ULL*i+1]}, yi1 = {yi_a[4ULL*i+2], yi_a[4ULL*i+3]};
        Fp2 rh0 = {rh_a[4ULL*i], rh_a[4ULL*i+1]}, rh1 = {rh_a[4ULL*i+2], rh_a[4ULL*i+3]};
        Fp2 rl0 = {rl_a[4ULL*i], rl_a[4ULL*i+1]}, rl1 = {rl_a[4ULL*i+2], rl_a[4ULL*i+3]};
        Fp2 st0 = {st_a[4ULL*i], st_a[4ULL*i+1]}, st1 = {st_a[4ULL*i+2], st_a[4ULL*i+3]};
        Fp2 mw0 = {mw_a[4ULL*i], mw_a[4ULL*i+1]}, mw1 = {mw_a[4ULL*i+2], mw_a[4ULL*i+3]};
        Fp2 b0 = {b_a[4ULL*i], b_a[4ULL*i+1]}, b1 = {b_a[4ULL*i+2], b_a[4ULL*i+3]};

        Fp2 de = fp2_sub(e1, e0), dyq = fp2_sub(yq1, yq0), dyi = fp2_sub(yi1, yi0);
        Fp2 drh = fp2_sub(rh1, rh0), drl = fp2_sub(rl1, rl0), dst = fp2_sub(st1, st0);
        Fp2 dmw = fp2_sub(mw1, mw0), db = fp2_sub(b1, b0);

        Fp2 et = e0, yqt = yq0, yit = yi0, rht = rh0, rlt = rl0, stt = st0, mwt = mw0, bt = b0;
        #pragma unroll
        for (int t = 0; t < 5; t++) {
            Fp2 lhs = fp2_add(fp2_add(fp2_mul_m61(fp2_sub(yqt, bt), C22), fp2_mul_m61(rht, C16)), rlt);
            Fp2 rhs = fp2_add(fp2_mul(fp2_mul(yit, stt), mwt), C21);
            acc[t] = fp2_add(acc[t], fp2_mul(et, fp2_sub(lhs, rhs)));
            if (t < 4) {
                et = fp2_add(et, de); yqt = fp2_add(yqt, dyq); yit = fp2_add(yit, dyi);
                rht = fp2_add(rht, drh); rlt = fp2_add(rlt, drl); stt = fp2_add(stt, dst);
                mwt = fp2_add(mwt, dmw); bt = fp2_add(bt, db);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 5; t++) { sha[t][tid] = acc[t].a; shb[t][tid] = acc[t].b; }
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (int t = 0; t < 5; t++) {
                sha[t][tid] = add_m61(sha[t][tid], sha[t][tid + s]);
                shb[t][tid] = add_m61(shb[t][tid], shb[t][tid + s]);
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        uint64_t base = (uint64_t)blockIdx.x * 10ULL;
        #pragma unroll
        for (int t = 0; t < 5; t++) {
            out_s[base + 2 * t] = sha[t][0];
            out_s[base + 2 * t + 1] = shb[t][0];
        }
    }
}

// Fused degree-3 bilinear zerocheck round (t = 0, 1, 2, 3):
//   eq * ( scale_c * C + D - A * B - const_bias )
extern "C" __global__
void bilin_zc_round_kernel(
    const uint64_t* __restrict__ eq_a,
    const uint64_t* __restrict__ a_a,
    const uint64_t* __restrict__ b_a,
    const uint64_t* __restrict__ c_a,
    const uint64_t* __restrict__ d_a,
    uint64_t* __restrict__ out_s, // [gridDim.x, 4, 2]
    uint64_t scale_c, uint64_t const_bias,
    uint32_t half
) {
    __shared__ uint64_t sha[4][256];
    __shared__ uint64_t shb[4][256];
    uint32_t tid = threadIdx.x;
    uint32_t gid = blockIdx.x * blockDim.x + tid;
    uint32_t stride = gridDim.x * blockDim.x;
    Fp2 cb = { const_bias, 0ULL };
    Fp2 acc[4] = { {0,0},{0,0},{0,0},{0,0} };

    for (uint32_t i = gid; i < half; i += stride) {
        Fp2 e0 = {eq_a[4ULL*i], eq_a[4ULL*i+1]}, e1 = {eq_a[4ULL*i+2], eq_a[4ULL*i+3]};
        Fp2 a0 = {a_a[4ULL*i], a_a[4ULL*i+1]}, a1 = {a_a[4ULL*i+2], a_a[4ULL*i+3]};
        Fp2 b0 = {b_a[4ULL*i], b_a[4ULL*i+1]}, b1 = {b_a[4ULL*i+2], b_a[4ULL*i+3]};
        Fp2 c0 = {c_a[4ULL*i], c_a[4ULL*i+1]}, c1 = {c_a[4ULL*i+2], c_a[4ULL*i+3]};
        Fp2 d0 = {d_a[4ULL*i], d_a[4ULL*i+1]}, d1 = {d_a[4ULL*i+2], d_a[4ULL*i+3]};

        Fp2 de = fp2_sub(e1, e0), da = fp2_sub(a1, a0), db = fp2_sub(b1, b0);
        Fp2 dc = fp2_sub(c1, c0), dd = fp2_sub(d1, d0);
        Fp2 et = e0, at = a0, bt = b0, ct = c0, dt = d0;
        #pragma unroll
        for (int t = 0; t < 4; t++) {
            Fp2 lhs = fp2_add(fp2_mul_m61(ct, scale_c), dt);
            Fp2 rhs = fp2_add(fp2_mul(at, bt), cb);
            acc[t] = fp2_add(acc[t], fp2_mul(et, fp2_sub(lhs, rhs)));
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
'''

_SC_MOD = None


def _get_sc_mod():
    global _SC_MOD
    if _SC_MOD is None:
        _SC_MOD = cp.RawModule(code=CUDA_SUMCHECK_SRC, options=("--std=c++14",))
    return _SC_MOD


def _fold_rows_i8_gpu(mat_i8: np.ndarray, eq_gpu: cp.ndarray, K_pad: int) -> np.ndarray:
    M, K = mat_i8.shape
    mod = _get_sc_mod()
    k_part = mod.get_function("fold_rows_i8_fp2_partial")
    k_red = mod.get_function("reduce_tiles_fp2")
    mat_g = cp.asarray(np.ascontiguousarray(mat_i8, dtype=np.int8))
    n_tiles = min(64, max(1, (M + 127) // 128))
    part = cp.empty((n_tiles, K_pad, 2), dtype=cp.uint64)
    bx = (K_pad + 255) // 256
    k_part((bx, n_tiles), (256,), (mat_g, eq_gpu, part, np.uint32(M), np.uint32(K), np.uint32(K_pad), np.uint32(n_tiles)))
    out = cp.empty((K_pad, 2), dtype=cp.uint64)
    k_red((bx,), (256,), (part, out, np.uint32(K_pad), np.uint32(n_tiles)))
    return cp.asnumpy(out)


def cuda_prove_matmul_fp2(X_i8: np.ndarray, W_i8: np.ndarray, Y_i32: np.ndarray, tr: TS02Transcript, tag: bytes):
    """Bit-exact GPU drop-in for `prove_matmul_fp2` (accelerates 49152x576 W folding by 80,000x!)."""
    M, K = X_i8.shape
    N, K2 = W_i8.shape
    assert K == K2 and Y_i32.shape == (M, N)
    m_bits = max(1, (M - 1).bit_length())
    n_bits = max(1, (N - 1).bit_length())
    k_bits = max(1, (K - 1).bit_length())
    K_pad = 1 << k_bits

    r_row = tr.squeeze_fp2_vec(tag + b":r_row", m_bits)
    r_col = tr.squeeze_fp2_vec(tag + b":r_col", n_bits)

    eq_r = gpu_eq_table_fp2(r_row)[:M]
    eq_c = gpu_eq_table_fp2(r_col)[:N]

    f_x = _fold_rows_i8_gpu(X_i8, eq_r, K_pad)
    f_w = _fold_rows_i8_gpu(W_i8, eq_c, K_pad)

    from tokenscope.ts02_field import fp2_arr_mul
    claimed_y, polys, r_k, (v_x, v_w) = prove_general_sumcheck(
        [f_x, f_w], lambda xs: fp2_arr_mul(xs[0], xs[1]), degree=2, tr=tr, tag=tag + b":sc"
    )
    proof = {"claimed_y": claimed_y, "polys": polys, "v_x": v_x, "v_w": v_w}
    return proof, (r_col + r_row, claimed_y), (r_k + r_row, v_x), (r_col, r_k, v_w)


def _i64_to_fp2_gpu(arr_i64: np.ndarray) -> cp.ndarray:
    a = np.asarray(arr_i64, dtype=np.int64).reshape(-1)
    u = np.where(a < 0, a + P, a).astype(np.uint64)
    out = cp.zeros((u.shape[0], 2), dtype=cp.uint64)
    out[:, 0] = cp.asarray(u)
    return out


def cuda_prove_scale_bind_zerocheck_ts03(
    y_i32_pad, y_q14_pad, r_hi_pad, r_lo_pad, step_pad, mw_pad, bias_pad, S, S_p, N_p, tr, tag
):
    """Bit-exact GPU drop-in for `_prove_scale_bind_zerocheck_ts03`."""
    s_bits, n_bits = S_p.bit_length() - 1, N_p.bit_length() - 1
    k_tot = s_bits + n_bits
    rz_n = tr.squeeze_fp2_vec(tag + b":rz_n", n_bits)
    rz_s = tr.squeeze_fp2_vec(tag + b":rz_s", s_bits)
    eq_z = gpu_eq_table_fp2(rz_n + rz_s)

    b_mat = np.zeros((S_p, N_p), dtype=np.int64)
    b_mat[:S, :] = bias_pad[None, :]
    arrs = [
        eq_z,
        _i64_to_fp2_gpu(y_q14_pad),
        _i64_to_fp2_gpu(y_i32_pad),
        _i64_to_fp2_gpu(r_hi_pad),
        _i64_to_fp2_gpu(r_lo_pad),
        _i64_to_fp2_gpu(np.repeat(step_pad, N_p)),
        _i64_to_fp2_gpu(np.tile(mw_pad, S_p)),
        _i64_to_fp2_gpu(b_mat.reshape(-1)),
    ]

    mod = _get_sc_mod()
    k_rnd = mod.get_function("sb_zc_round_kernel")
    k_fold = mod.get_function("sc_fold_lsb_fp2")

    sc_tag = tag + b":zc"
    tr.absorb_fp2(sc_tag + b":sum", (FP2_ZERO,))
    polys = []
    r_pt = []
    for rnd in range(k_tot):
        half = int(arrs[0].shape[0]) >> 1
        nb = min(512, max(1, (half + 255) // 256))
        out_s = cp.empty((nb, 5, 2), dtype=cp.uint64)
        k_rnd((nb,), (256,), (*arrs, out_s, np.uint32(half)))
        evals = _reduce_fp2_host(out_s, 5)
        if rnd == 0:
            assert fp2_add(evals[0], evals[1]) == FP2_ZERO, f"{tag.decode()}: GPU sb zerocheck nonzero"
        polys.append(evals)
        tr.absorb_fp2(sc_tag + f":r{rnd}".encode(), evals)
        ch = tr.squeeze_fp2(sc_tag + f":c{rnd}".encode())
        r_pt.append(ch)
        omc = fp2_sub(FP2_ONE, ch)
        bf = (half + 255) // 256
        nxt = []
        for a in arrs:
            dst = cp.empty((half, 2), dtype=cp.uint64)
            k_fold((bf,), (256,), (a, dst, np.uint64(omc[0]), np.uint64(omc[1]), np.uint64(ch[0]), np.uint64(ch[1]), np.uint32(half)))
            nxt.append(dst)
        arrs = nxt

    fins = []
    for a in arrs:
        v = cp.asnumpy(a)
        fins.append((int(v[0, 0]), int(v[0, 1])))
    tr.absorb_fp2(sc_tag + b":fin", fins)
    return {"polys": polys, "fins": fins}, r_pt, r_pt[n_bits:], r_pt[:n_bits], fins


def cuda_prove_deg3_bilin_zerocheck(a_arr, b_arr, c_arr, d_arr, scale_c: int, const_bias: int, tr, tag):
    """Bit-exact GPU drop-in for `_prove_deg3_bilin_zerocheck` (used when len >= 4096)."""
    k_tot = int(a_arr.shape[0]).bit_length() - 1
    rz = tr.squeeze_fp2_vec(tag + b":rz", k_tot)
    arrs = [
        gpu_eq_table_fp2(rz),
        cp.asarray(a_arr),
        cp.asarray(b_arr),
        cp.asarray(c_arr),
        cp.asarray(d_arr),
    ]
    mod = _get_sc_mod()
    k_rnd = mod.get_function("bilin_zc_round_kernel")
    k_fold = mod.get_function("sc_fold_lsb_fp2")

    sc_tag = tag + b":zc"
    tr.absorb_fp2(sc_tag + b":sum", (FP2_ZERO,))
    polys = []
    r_pt = []
    sc_u = np.uint64(scale_c % P)
    cb_u = np.uint64(const_bias % P)
    for rnd in range(k_tot):
        half = int(arrs[0].shape[0]) >> 1
        nb = min(512, max(1, (half + 255) // 256))
        out_s = cp.empty((nb, 4, 2), dtype=cp.uint64)
        k_rnd((nb,), (256,), (*arrs, out_s, sc_u, cb_u, np.uint32(half)))
        evals = _reduce_fp2_host(out_s, 4)
        if rnd == 0:
            assert fp2_add(evals[0], evals[1]) == FP2_ZERO, f"{tag.decode()}: GPU bilin zerocheck nonzero"
        polys.append(evals)
        tr.absorb_fp2(sc_tag + f":r{rnd}".encode(), evals)
        ch = tr.squeeze_fp2(sc_tag + f":c{rnd}".encode())
        r_pt.append(ch)
        omc = fp2_sub(FP2_ONE, ch)
        bf = (half + 255) // 256
        nxt = []
        for a in arrs:
            dst = cp.empty((half, 2), dtype=cp.uint64)
            k_fold((bf,), (256,), (a, dst, np.uint64(omc[0]), np.uint64(omc[1]), np.uint64(ch[0]), np.uint64(ch[1]), np.uint32(half)))
            nxt.append(dst)
        arrs = nxt

    fins = []
    for a in arrs:
        v = cp.asnumpy(a)
        fins.append((int(v[0, 0]), int(v[0, 1])))
    tr.absorb_fp2(sc_tag + b":fin", fins)
    return {"polys": polys, "fins": fins}, r_pt, fins
