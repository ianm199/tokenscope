// SmolLM2-135M, one position per call. Rounding matches forward_with_witness_ts03.
#include <stdint.h>
#include <wasm_simd128.h>

enum { D = 576, H = 64, F = 1536, K = 192, N = 30, V = 49152, S = 64 };
typedef int8_t Byte;
typedef int32_t Int;
typedef int64_t Wide;

#define MATRIX(name, rows, cols)                                                                   \
    Byte name[rows][cols];                                                                         \
    Int name##_scale[rows]
typedef struct {
    Int before[D], after[D];
    MATRIX(q, D, D);
    MATRIX(k, K, D);
    MATRIX(v, K, D);
    MATRIX(o, D, D);
    MATRIX(gate, F, D);
    MATRIX(up, F, D);
    MATRIX(down, D, F);
} Layer;

typedef struct {
    int16_t embed[V][D];
    Int inv[65536], exp[65536], silu[65536], cos[S][H], sin[S][H];
    Layer layer[N];
    Int final[D];
    MATRIX(head, V, D);
} Model;

static Model model;
static Int logits[V], residual[N][D];
static Byte keys[N][S][K];
static Int scales[N][S][K / H], values[N][S][K];
Model *weights(void) { return &model; }
int weight_size(void) { return sizeof(Model); }
Int *scores(void) { return logits; }
Int *hidden(void) { return residual[0]; }

static inline int dot(const Byte *a, const Byte *b, int len) {
    v128_t sum = wasm_i32x4_splat(0);
    for (int i = 0; i < len; i += 16) {
        v128_t x = wasm_v128_load(a + i), y = wasm_v128_load(b + i);
        v128_t lo =
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(x), wasm_i16x8_extend_low_i8x16(y));
        v128_t hi =
            wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(x), wasm_i16x8_extend_high_i8x16(y));
        sum = wasm_i32x4_add(sum, wasm_i32x4_add(lo, hi));
    }
    return wasm_i32x4_extract_lane(sum, 0) + wasm_i32x4_extract_lane(sum, 1) +
           wasm_i32x4_extract_lane(sum, 2) + wasm_i32x4_extract_lane(sum, 3);
}

static int quantize(const Int *x, int n, Byte *out) {
    Wide peak = 1;
    for (int i = 0; i < n; i++) {
        Wide v = x[i] < 0 ? -(Wide)x[i] : x[i];
        if (v > peak)
            peak = v;
    }
    int step = (peak + 126) / 127;
    for (int i = 0; i < n; i++)
        out[i] = ((Wide)x[i] + (x[i] < 0 ? -step / 2 : step / 2)) / step;
    return step;
}

static void linear(const Int *x, Int *out, const Byte *w, const Int *scale, int rows, int cols) {
    Byte q[F];
    Wide step = quantize(x, cols, q);
    for (int i = 0; i < rows; i++)
        out[i] = (dot(q, w + i * cols, cols) * step * scale[i] + 2097152) >> 22;
}
#define PROJECT(src, dst, m, name)                                                                 \
    linear(src, dst, (const Byte *)m->name, m->name##_scale, sizeof(m->name) / sizeof(m->name[0]), \
           sizeof(m->name[0]))

static void norm(const Int *x, Int *out, const Int *gamma) {
    Wide sum = 0;
    for (int i = 0; i < D; i++) {
        Wide v = x[i] >> 2;
        sum += v * v;
    }
    uint64_t ms = sum / D;
    if (!ms)
        ms = 1;
    int e = (63 - __builtin_clzll(ms)) & ~1;
    int index = e >= 14 ? ms >> (e - 14) : ms << (14 - e);
    Wide inv = model.inv[index];
    inv = e <= 24 ? inv << (12 - e / 2) : inv >> (e / 2 - 12);
    for (int i = 0; i < D; i++)
        out[i] = (((x[i] * inv + 8192) >> 14) * gamma[i] + 8192) >> 14;
}

static int rotate(const Int *x, int pos, Byte *result) {
    Int rot[H];
    for (int i = 0; i < H; i++) {
        Wide other = x[i ^ (H / 2)];
        if (i < H / 2)
            other = -other;
        rot[i] = ((Wide)x[i] * model.cos[pos][i] + other * model.sin[pos][i] + 8192) >> 14;
    }
    return quantize(rot, H, result);
}

static void attention(int l, int pos, Int *x, Int *out) {
    Layer *m = &model.layer[l];
    Int q[D], k[K], context[D];
    PROJECT(x, q, m, q);
    PROJECT(x, k, m, k);
    PROJECT(x, values[l][pos], m, v);
    for (int h = 0; h < K / H; h++)
        scales[l][pos][h] = rotate(k + h * H, pos, keys[l][pos] + h * H);
    for (int h = 0; h < D / H; h++) {
        int group = h / 3;
        Byte a[H];
        Wide step = rotate(q + h * H, pos, a), sc[S], maximum = INT64_MIN;
        for (int j = 0; j <= pos; j++) {
            Wide prod = dot(a, keys[l][j] + group * H, H) * step * scales[l][j][group];
            sc[j] = (prod >> 16) >> 3; // Head width 64 gives an exact factor of 1/8.
            if (sc[j] > maximum)
                maximum = sc[j];
        }
        Wide acc[H] = {0}, den = 0;
        for (int j = 0; j <= pos; j++) {
            Wide d = maximum - sc[j], weight = model.exp[d > 65535 ? 65535 : d];
            den += weight;
            for (int i = 0; i < H; i++)
                acc[i] += weight * values[l][j][group * H + i];
        }
        for (int i = 0; i < H; i++)
            context[h * H + i] = (acc[i] + (acc[i] < 0 ? -den / 2 : den / 2)) / den;
    }
    PROJECT(context, out, m, o);
}

// Position zero overwrites the first cached key and value. Later calls see only their own prefix.
int forward(int token, int pos, int bit) {
    if ((unsigned)token >= V || (unsigned)pos >= S || bit < -1 || bit > 7)
        return -1;
    model.layer[17].down[0][351] = bit < 0 ? 0 : 1 << bit;
    Int x[D], y[D], z[D], gate[F], up[F];
    for (int i = 0; i < D; i++)
        x[i] = model.embed[token][i];
    for (int l = 0; l < N; l++) {
        Layer *m = &model.layer[l];
        norm(x, y, m->before);
        attention(l, pos, y, z);
        for (int i = 0; i < D; i++)
            x[i] += z[i];
        norm(x, y, m->after);
        PROJECT(y, gate, m, gate);
        PROJECT(y, up, m, up);
        for (int i = 0; i < F; i++) {
            int j = (gate[i] >> 5) + 32768;
            if ((unsigned)j >= 65536)
                return -2;
            gate[i] = ((Wide)model.silu[j] * up[i] + 256) >> 9;
        }
        PROJECT(gate, y, m, down);
        for (int i = 0; i < D; i++)
            residual[l][i] = x[i] += y[i];
    }
    norm(x, y, model.final);
    PROJECT(y, logits, (&model), head);
    int best = 0;
    for (int i = 1; i < V; i++)
        if (logits[i] > logits[best])
            best = i;
    return best;
}
