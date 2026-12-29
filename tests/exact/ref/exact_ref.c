/*
 * exact_ref.c -- reference implementation of the exact-mode contract
 * (docs/EXACT.md). See exact_ref.h. Every float operation below is one
 * rounding of the contract; fmaf / fma are the contract's fused steps and
 * nothing else may fuse (-ffp-contract=off).
 */
#include "exact_ref.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>   /* fmaf, fma, sqrtf: correctly rounded IEEE operations */

#if defined(__FAST_MATH__)
#error "exact_ref.c must not be built with -ffast-math"
#endif

/* ---- bits -------------------------------------------------------------- */
float ref_f32(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
uint32_t ref_bits32(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }
double ref_f64(uint64_t b) { double d; memcpy(&d, &b, 8); return d; }
uint64_t ref_bits64(double d) { uint64_t b; memcpy(&b, &d, 8); return b; }

float ref_f16_to_f32(uint16_t h)
{
    uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 31) return ref_f32(s | 0x7F800000u | (m << 13));
    if (e == 0) {
        if (m == 0) return ref_f32(s);
        /* subnormal: m * 2^-24, exact in float */
        float v = (float)m * ref_f32(0x33800000u);
        return s ? -v : v;
    }
    return ref_f32(s | ((e + 112) << 23) | (m << 13));
}

uint16_t ref_f32_to_f16(float f)
{
    uint32_t b = ref_bits32(f), s = (b >> 16) & 0x8000, a = b & 0x7FFFFFFFu;
    if (a >= 0x7F800000u)                       /* inf, NaN (quiet, payload kept) */
        return (uint16_t)(s | 0x7C00 | (a > 0x7F800000u ? 0x200 | ((a >> 13) & 0x3FF) : 0));
    if (a >= 0x477FF000u) return (uint16_t)(s | 0x7C00);   /* rounds to inf */
    if (a < 0x38800000u) {                      /* below 2^-14: subnormal half */
        /* value / 2^-24 rounded to an integer (RNE); exact in float */
        float v = ref_f32(a) * ref_f32(0x4B800000u);        /* * 2^24 */
        uint32_t q = (uint32_t)ref_rintf(v);
        return (uint16_t)(s | q);               /* q == 1024 gives the smallest normal */
    }
    uint32_t e = (a >> 23) - 112, m = a & 0x7FFFFF;
    uint32_t h = (e << 10) | (m >> 13), r = m & 0x1FFF;
    if (r > 0x1000 || (r == 0x1000 && (h & 1))) h++;
    return (uint16_t)(s | h);
}

/* ---- primitives -------------------------------------------------------- */
float ref_max(float a, float b) { return a > b ? a : b; }
float ref_min(float a, float b) { return a < b ? a : b; }

float ref_rintf(float x)
{
    float a = x < 0 ? -x : x;
    if (!(a < ref_f32(0x4B000000u))) return x;  /* >= 2^23, inf, NaN */
    float t = (a + ref_f32(0x4B000000u)) - ref_f32(0x4B000000u);  /* RNE */
    return x < 0 || (x == 0 && (ref_bits32(x) >> 31)) ? -t : t;
}

double ref_rint(double x)
{
    double a = x < 0 ? -x : x;
    if (!(a < 4503599627370496.0)) return x;    /* >= 2^52, inf, NaN */
    double t = (a + 4503599627370496.0) - 4503599627370496.0;
    return x < 0 || (x == 0 && (ref_bits64(x) >> 63)) ? -t : t;
}

int32_t ref_cvt_i32(float x)
{
    float r = ref_rintf(x);
    if (!(r >= -2147483648.0f && r < 2147483648.0f)) return INT32_MIN;
    return (int32_t)r;
}

int64_t ref_cvt_i64(double x)
{
    double r = ref_rint(x);
    if (!(r >= -9223372036854775808.0 && r < 9223372036854775808.0)) return INT64_MIN;
    return (int64_t)r;
}

/* ---- formats ----------------------------------------------------------- */
size_t ref_row_bytes(int wt, size_t K)
{
    switch (wt) {
    case REF_Q8_0:     return K + K / 16;
    case REF_Q8_0_F32: return K + K / 8;
    case REF_Q4_0:     return K / 2 + K / 16;
    case REF_Q4_K:     return K / 2 + K / 16;
    case REF_Q6_K:     return K / 256 * 210;
    case REF_MXFP4:    return K / 2 + K / 32;
    case REF_NVFP4:    return K / 2 + K / 16;
    }
    return 0;
}

int ref_k_ok(int wt, size_t K)
{
    if (K == 0) return 0;
    switch (wt) {
    case REF_Q8_0: case REF_Q8_0_F32: case REF_MXFP4: return K % 32 == 0;
    case REF_Q4_0: case REF_NVFP4: return K % 64 == 0;
    case REF_Q4_K: case REF_Q6_K: return K % 256 == 0;
    }
    return 0;
}

static float f16at(const uint8_t *p) { return ref_f16_to_f32((uint16_t)(p[0] | p[1] << 8)); }
static float f32at(const uint8_t *p) { uint32_t b = p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; return ref_f32(b); }

/* ---- activations ------------------------------------------------------- */
/* "Too small": below 2^-64 a value counts as zero in two places (docs/EXACT.md,
 * "Too small"): the largest of a block of 32 activations, and what an
 * exponential or a sigmoid gives. NaN is not below it. */
#define TINY ref_f32(0x1F800000u)               /* 2^-64 */
static float cut(float v) { return v < TINY ? 0.0f : v; }

/* Per block of 32: m = max |x| by the fixed tree below; m < 2^-64: codes, xs
 * and xsum 0; else xs = fl(m * fl(1/127)); inv = fl(127 / m) (0 for m NaN); q =
 * clamp(cvt(fl(x * inv)), -127, 127) with cvt's NaN / overflow value INT32_MIN;
 * xsum = fl(float(sum q) * xs). */
void ref_quant_q8(const float *x, size_t K, int8_t *xq, float *xs, float *xsum)
{
    const float inv127 = ref_f32(0x3C010204u);  /* fl(1 / 127) */
    for (size_t b = 0; b < K / 32; b++) {
        const float *v = x + 32 * b;
        float a[32], t[8];
        for (int i = 0; i < 32; i++) a[i] = ref_f32(ref_bits32(v[i]) & 0x7FFFFFFFu);
        for (int l = 0; l < 8; l++)             /* ((a0, a1), (a2, a3)) per lane */
            t[l] = ref_max(ref_max(a[l], a[8 + l]), ref_max(a[16 + l], a[24 + l]));
        for (int l = 0; l < 4; l++) t[l] = ref_max(t[l], t[l + 4]);
        t[0] = ref_max(t[0], t[2]); t[1] = ref_max(t[1], t[3]);
        float m = ref_max(t[0], t[1]);
        float s = m < TINY ? 0.0f : m * inv127;
        float inv = (m >= TINY) ? 127.0f / m : 0.0f;
        int32_t sum = 0;
        for (int i = 0; i < 32; i++) {
            int32_t c = ref_cvt_i32(v[i] * inv);
            if (c > 127) c = 127;
            if (c < -127) c = -127;
            xq[32 * b + i] = (int8_t)c;
            sum += c;
        }
        xs[b] = s;
        if (xsum) xsum[b] = (float)sum * s;
    }
}

/* ---- rows -------------------------------------------------------------- */
/* Q8_0 / Q4_0 / Q6_K: per block b of 32, T_b exact; s_b = fl(ws_b * xs_b);
 * F[b % 4] = fma(float(T_b), s_b, F[b % 4]) for the blocks of whole groups
 * of 128 values, t = fma(float(T_b), s_b, t) for the remaining blocks in
 * order; out = ((F0 + F1) + (F2 + F3)) + t. Q6_K has no tail (K % 256 == 0)
 * and ws_b = d of the super-block. */
static float fold4t(const float F[4], float t) { return ((F[0] + F[1]) + (F[2] + F[3])) + t; }

static float dot_q8_0(const uint8_t *row, const int8_t *xq, const float *xs, size_t K, int f32s)
{
    float F[4] = {0, 0, 0, 0}, t = 0;
    size_t nb = K / 32, ng = (K / 128) * 4;
    for (size_t b = 0; b < nb; b++) {
        int32_t T = 0;
        for (int i = 0; i < 32; i++) T += (int32_t)(int8_t)row[32 * b + i] * xq[32 * b + i];
        float ws = f32s ? f32at(row + K + 4 * b) : f16at(row + K + 2 * b);
        float s = ws * xs[b];
        if (b < ng) F[b % 4] = fmaf((float)T, s, F[b % 4]);
        else t = fmaf((float)T, s, t);
    }
    return fold4t(F, t);
}

/* Q4_0: group g of 64 weights in 32 bytes: byte j holds weight 64g + j in its
 * low nibble and 64g + 32 + j in its high nibble; weight = (code - 8) * d. */
static int q4code(const uint8_t *codes, size_t w)
{
    size_t g = w / 64, j = w % 64;
    uint8_t byte = codes[32 * g + (j % 32)];
    return j < 32 ? (byte & 15) : (byte >> 4);
}

static float dot_q4_0(const uint8_t *row, const int8_t *xq, const float *xs, size_t K)
{
    float F[4] = {0, 0, 0, 0}, t = 0;
    size_t nb = K / 32, ng = (K / 128) * 4;
    for (size_t b = 0; b < nb; b++) {
        int32_t T = 0;
        for (int i = 0; i < 32; i++) T += (q4code(row, 32 * b + i) - 8) * xq[32 * b + i];
        float s = f16at(row + K / 2 + 2 * b) * xs[b];
        if (b < ng) F[b % 4] = fmaf((float)T, s, F[b % 4]);
        else t = fmaf((float)T, s, t);
    }
    return fold4t(F, t);
}

/* Q4_K (the engines' layout): codes as Q4_0's; per super-block s a 16-byte
 * header at K/2 + 16 s: fp16 d, fp16 dmin, 8 bytes b_j = sc_lo | m_lo << 4,
 * u32 h: sc_j = sc_lo | ((h >> 2j) & 3) << 4, m_j = m_lo | ((h >> 16+2j) & 3) << 4.
 * Sub-block j (32 weights): S_j = fl(fl(float(sc_j) * d) * xs_j),
 * M_j = fl(float(m_j) * dmin); F[j % 4] = fma(float(T_j), S_j, F[j % 4]),
 * G[j % 4] = fma(M_j, xsum_j, G[j % 4]), T_j = sum code * x (codes 0..15);
 * out = ((F0 + F1) + (F2 + F3)) - ((G0 + G1) + (G2 + G3)). */
static float dot_q4_k(const uint8_t *row, const int8_t *xq, const float *xs,
                      const float *xsum, size_t K)
{
    float F[4] = {0, 0, 0, 0}, G[4] = {0, 0, 0, 0};
    for (size_t sb = 0; sb < K / 256; sb++) {
        const uint8_t *h = row + K / 2 + 16 * sb;
        float d = f16at(h), dmin = f16at(h + 2);
        uint32_t hi = h[12] | h[13] << 8 | h[14] << 16 | (uint32_t)h[15] << 24;
        for (int j = 0; j < 8; j++) {
            size_t blk = 8 * sb + j;
            int sc = (h[4 + j] & 15) | (int)((hi >> (2 * j)) & 3) << 4;
            int mm = (h[4 + j] >> 4) | (int)((hi >> (16 + 2 * j)) & 3) << 4;
            float S = ((float)sc * d) * xs[blk];
            float Mj = (float)mm * dmin;
            G[j % 4] = fmaf(Mj, xsum[blk], G[j % 4]);
            int32_t T = 0;
            for (int i = 0; i < 32; i++) T += q4code(row, 32 * blk + i) * xq[32 * blk + i];
            F[j % 4] = fmaf((float)T, S, F[j % 4]);
        }
    }
    return ((F[0] + F[1]) + (F[2] + F[3])) - ((G[0] + G[1]) + (G[2] + G[3]));
}

/* Q6_K (GGUF block: ql[128], qh[64], int8 sc[16], fp16 d): weight w of a
 * super-block = d * sc[w / 16] * (q_w - 32), q_w 6 bits. T_b = sum over the
 * block's 32 weights of x * sc * (q - 32) (exact); F[b % 4] = fma(float(T_b),
 * fl(d * xs_b), F[b % 4]); out = ((F0 + F1) + (F2 + F3)) + 0. */
static int q6code(const uint8_t *blk, int w)
{
    int h = w / 128, l = w % 128, quad = l / 32, j = l % 32;
    const uint8_t *ql = blk + 64 * h, *qh = blk + 128 + 32 * h;
    int lo = (quad & 1) ? ql[32 + j] : ql[j];
    lo = (quad & 2) ? (lo >> 4) : (lo & 15);
    int hb = (qh[j] >> (2 * quad)) & 3;
    return lo | hb << 4;
}

static float dot_q6_k(const uint8_t *row, const int8_t *xq, const float *xs, size_t K)
{
    float F[4] = {0, 0, 0, 0};
    for (size_t sb = 0; sb < K / 256; sb++) {
        const uint8_t *blk = row + 210 * sb;
        float d = f16at(blk + 208);
        for (int i = 0; i < 8; i++) {
            size_t b = 8 * sb + i;
            int32_t T = 0;
            for (int w = 32 * i; w < 32 * i + 32; w++)
                T += (int32_t)xq[256 * sb + w] * (int8_t)blk[192 + w / 16] * (q6code(blk, w) - 32);
            F[b % 4] = fmaf((float)T, d * xs[b], F[b % 4]);
        }
    }
    return fold4t(F, 0.0f);
}

/* NVFP4 (Inkling 2's experts): the code bytes, then a scale byte per 16
 * weights. Byte 8 s + j holds weight 16 s + j low, 16 s + 8 + j high, with
 * MXFP4's values; d = 2^(e - 11) (8 + m) for the scale byte e << 3 | m, m 2^-10
 * for e = 0. Eight sums, the sub-blocks in turn. */
static float dot_nvfp4(const uint8_t *row, const int8_t *xq, const float *xs, size_t K)
{
    static const int8_t V[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    float F[8] = {0};
    for (size_t s = 0; s < K / 16; s++) {
        int32_t T = 0;
        for (int i = 0; i < 16; i++) {
            uint8_t c = row[8 * s + i % 8];
            T += V[i < 8 ? c & 15 : c >> 4] * xq[16 * s + i];
        }
        int b = row[K / 2 + s], e = b >> 3, m = b & 7;
        float d = e ? ldexpf((float)(8 + m), e - 11) : ldexpf((float)m, -10);
        F[s % 8] = fmaf((float)T, d * xs[s / 2], F[s % 8]);
    }
    float g[4];
    for (int l = 0; l < 4; l++) g[l] = F[l] + F[l + 4];
    return (g[0] + g[1]) + (g[2] + g[3]);
}

/* MXFP4 (gpt-oss's experts): the blocks' code bytes, then their scale bytes.
 * Byte j of a block of 32 holds weight j low, weight 16 + j high; weight =
 * v(code) * d, v = {0, 1, 2, 3, 4, 6, 8, 12} and their negatives (codes 8 ..),
 * d = 2^(e - 128) for the scale byte e. Then as Q8_0. */
static float dot_mxfp4(const uint8_t *row, const int8_t *xq, const float *xs, size_t K)
{
    static const int8_t V[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    float F[4] = {0, 0, 0, 0}, t = 0;
    size_t nb = K / 32, ng = (K / 128) * 4;
    for (size_t b = 0; b < nb; b++) {
        int32_t T = 0;
        for (int i = 0; i < 32; i++) {
            uint8_t c = row[16 * b + i % 16];
            T += V[i < 16 ? c & 15 : c >> 4] * xq[32 * b + i];
        }
        uint32_t e = row[K / 2 + b];
        float s = ref_f32(e < 2 ? 0x00200000u << e : (e - 1) << 23) * xs[b];
        if (b < ng) F[b % 4] = fmaf((float)T, s, F[b % 4]);
        else t = fmaf((float)T, s, t);
    }
    return fold4t(F, t);
}

float ref_row_dot(int wt, const uint8_t *row, const int8_t *xq, const float *xs,
                  const float *xsum, size_t K)
{
    switch (wt) {
    case REF_Q8_0:     return dot_q8_0(row, xq, xs, K, 0);
    case REF_Q8_0_F32: return dot_q8_0(row, xq, xs, K, 1);
    case REF_Q4_0:     return dot_q4_0(row, xq, xs, K);
    case REF_Q4_K:     return dot_q4_k(row, xq, xs, xsum, K);
    case REF_Q6_K:     return dot_q6_k(row, xq, xs, K);
    case REF_MXFP4:    return dot_mxfp4(row, xq, xs, K);
    case REF_NVFP4:    return dot_nvfp4(row, xq, xs, K);
    }
    return 0;
}

#define REF_MAX_K 32768
static int8_t ref_xq[REF_MAX_K];
static float ref_xs[REF_MAX_K / 32], ref_xsum[REF_MAX_K / 32];

void ref_matvec(int wt, const uint8_t *W, const float *x, size_t K,
                size_t r0, size_t r1, float *out)
{
    size_t rb = ref_row_bytes(wt, K);
    ref_quant_q8(x, K, ref_xq, ref_xs, ref_xsum);
    for (size_t r = r0; r < r1; r++)
        out[r] = ref_row_dot(wt, W + r * rb, ref_xq, ref_xs, ref_xsum, K);
}

void ref_matmul_batch(int wt, const uint8_t *W, const float *X, size_t K,
                      size_t M, size_t N, size_t r0, size_t r1, float *out)
{
    for (size_t n = 0; n < N; n++)
        ref_matvec(wt, W, X + n * K, K, r0, r1, out + n * M);
}

static void dequant_q4_k(const uint8_t *row, size_t K, float *out);
void ref_dequant_row(int wt, const uint8_t *row, size_t K, float *out)
{
    if (wt == REF_Q4_K) { dequant_q4_k(row, K, out); return; }
    for (size_t w = 0; w < K; w++) {
        if (wt == REF_Q4_0)
            out[w] = (float)(q4code(row, w) - 8) * f16at(row + K / 2 + 2 * (w / 32));
        else if (wt == REF_Q8_0_F32)
            out[w] = (float)(int8_t)row[w] * f32at(row + K + 4 * (w / 32));
        else
            out[w] = (float)(int8_t)row[w] * f16at(row + K + 2 * (w / 32));
    }
}

/* ---- exp, sin, cos, log ------------------------------------------------ */
/* fast_expf: keep = (x >= lo); x = min(max(x, lo), hi); k = rint(fl(x * log2e));
 * r = fma(-k, ln2_hi, x); r = fma(-k, ln2_lo, r); p = Horner(c6..c2, 1, 1) by
 * fma; y = p * 2^k (k + 127 in the exponent field); keep ? y : +0. lo is the
 * first float from ln(2^-64) up. */
float ref_expf(float x)
{
    const float lo = -44.3614158630371f, hi = 88.3762626647949f;
    const float log2e = 1.4426950408889634f, ln2_hi = 0.693359375f, ln2_lo = -0.000212194440f;
    const float c2 = 0.5f, c3 = 0.1666666716337204f, c4 = 0.0416666679084301f,
                c5 = 0.008333333767950535f, c6 = 0.0013888889225199819f;
    int keep = x >= lo;
    x = ref_max(x, lo);
    x = ref_min(x, hi);
    float kf = ref_rintf(x * log2e);
    int32_t ki = ref_cvt_i32(kf);
    float r = fmaf(-kf, ln2_hi, x);
    r = fmaf(-kf, ln2_lo, r);
    float p = c6;
    p = fmaf(p, r, c5);
    p = fmaf(p, r, c4);
    p = fmaf(p, r, c3);
    p = fmaf(p, r, c2);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    float y = p * ref_f32((uint32_t)(ki + 127) << 23);
    return keep ? y : 0.0f;
}

void ref_sincos(double x, double *s, double *c)
{
    const double inv_pio2 = 0.63661977236758134308;
    const double pio2_hi = ref_f64(0x3FF921FB54400000ull), pio2_lo = ref_f64(0x3DD0B4611A626331ull);
    double qd = ref_rint(x * inv_pio2);
    int64_t q = ref_cvt_i64(qd);
    double r = fma(-qd, pio2_hi, x);
    r = fma(-qd, pio2_lo, r);
    double r2 = r * r;
    double sp = -0.00000002505210838544;
    sp = fma(sp, r2, 0.00000275573192239859);
    sp = fma(sp, r2, -0.00019841269841269841);
    sp = fma(sp, r2, 0.00833333333333333333);
    sp = fma(sp, r2, -0.16666666666666666667);
    sp = fma(sp, r2, 1.0);
    double sr = sp * r;
    double cp = -0.00000027557319223986;
    cp = fma(cp, r2, 0.00002480158730158730);
    cp = fma(cp, r2, -0.00138888888888888889);
    cp = fma(cp, r2, 0.04166666666666666667);
    cp = fma(cp, r2, -0.5);
    cp = fma(cp, r2, 1.0);
    switch ((uint64_t)q & 3) {
    case 0: *s = sr; *c = cp; break;
    case 1: *s = cp; *c = -sr; break;
    case 2: *s = -sr; *c = -cp; break;
    default: *s = -cp; *c = sr; break;
    }
}

double ref_log(double x)
{
    uint64_t b = ref_bits64(x);
    int64_t e = (int64_t)((b >> 52) & 0x7FF) - 1023;
    double m = ref_f64((b & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull);
    if (!(m < 1.4142135623730951)) { m = m * 0.5; e++; }
    double u = (m - 1.0) / (m + 1.0);
    double u2 = u * u;
    double p = 0.07692307692307692308;
    p = fma(p, u2, 0.09090909090909090909);
    p = fma(p, u2, 0.11111111111111111111);
    p = fma(p, u2, 0.14285714285714285714);
    p = fma(p, u2, 0.2);
    p = fma(p, u2, 0.33333333333333333333);
    p = fma(p, u2, 1.0);
    p = p * u;
    p = p + p;
    return fma((double)e, 0.69314718055994530942, p);
}

double ref_exp(double x)
{
    if (x > 709.782712893384) return ref_f64(0x7FF0000000000000ull);
    if (x < -745.1332191019411) return 0.0;
    double kd = ref_rint(x * 1.44269504088896340736);
    int64_t k = ref_cvt_i64(kd);
    double r = fma(-kd, 0.69314718055994530942, x);
    r = fma(-kd, 0.0, r);
    double p = 0.00000027557319223986;
    p = fma(p, r, 0.00000275573192239859);
    p = fma(p, r, 0.00002480158730158730);
    p = fma(p, r, 0.00019841269841269841);
    p = fma(p, r, 0.00138888888888888889);
    p = fma(p, r, 0.00833333333333333333);
    p = fma(p, r, 0.04166666666666666667);
    p = fma(p, r, 0.16666666666666666667);
    p = fma(p, r, 0.5);
    p = fma(p, r, 1.0);
    p = fma(p, r, 1.0);
    if (k < -1022) return p * ref_f64((uint64_t)(k + 54 + 1023) << 52) * ref_f64(0x3C90000000000000ull);
    if (k > 1023) return p * ref_f64(0x7FE0000000000000ull) * 2.0;
    return p * ref_f64((uint64_t)(k + 1023) << 52);
}

/* ---- RoPE (split halves, NeoX / Qwen3) ---------------------------------- */
void ref_rope_freqs(double *inv, size_t head_dim, float theta)
{
    double step = -(ref_log((double)theta) / (double)head_dim);
    for (size_t i = 0; i < head_dim / 2; i++) inv[i] = ref_exp((double)(2 * i) * step);
}

void ref_rope_cs(float *co, float *so, const double *inv, size_t half, uint64_t pos)
{
    double p = (double)pos;
    for (size_t i = 0; i < half; i++) {
        double s, c;
        ref_sincos(p * inv[i], &s, &c);
        so[i] = (float)s;
        co[i] = (float)c;
    }
}

void ref_rope_apply(float *vec, const float *cb, const float *sb, size_t nh, size_t hd)
{
    size_t half = hd / 2;
    for (size_t h = 0; h < nh; h++) {
        float *x1 = vec + h * hd, *x2 = x1 + half;
        for (size_t i = 0; i < half; i++) {
            float a = x1[i], b = x2[i];
            x1[i] = fmaf(-b, sb[i], a * cb[i]);
            x2[i] = fmaf(a, sb[i], b * cb[i]);
        }
    }
}

/* ---- reductions -------------------------------------------------------- */
/* The 32-lane tree (rmsnorm's sum of squares, the attention dot): element i
 * of every group of 32 goes into lane i (acc[i / 8][i % 8]) by fma, in order
 * of the groups; then v = (acc0 + acc1) + (acc2 + acc3) lane-wise, w_l =
 * v_l + v_{l+4}, result (w0 + w1) + (w2 + w3). */
static float tree32(float acc[4][8])
{
    float v[8], w[4];
    for (int l = 0; l < 8; l++) v[l] = (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]);
    for (int l = 0; l < 4; l++) w[l] = v[l] + v[l + 4];
    return (w[0] + w[1]) + (w[2] + w[3]);
}

void ref_rmsnorm(float *out, const float *x, const float *w, size_t n, float eps)
{
    float acc[4][8] = {{0}};
    for (size_t i = 0; i < n; i++) acc[(i / 8) % 4][i % 8] = fmaf(x[i], x[i], acc[(i / 8) % 4][i % 8]);
    float ss = tree32(acc);
    float rms = sqrtf(ss / (float)n + eps);
    float inv = 1.0f / rms;
    for (size_t i = 0; i < n; i++) out[i] = (x[i] * inv) * w[i];
}

float ref_dot_f32(const float *a, const float *b, size_t n)
{
    float acc[4][8] = {{0}};
    for (size_t i = 0; i < n; i++) acc[(i / 8) % 4][i % 8] = fmaf(a[i], b[i], acc[(i / 8) % 4][i % 8]);
    return tree32(acc);
}

void ref_saxpy(float *d, const float *s, size_t n, float alpha)
{
    for (size_t i = 0; i < n; i++) d[i] = fmaf(alpha, s[i], d[i]);
}

void ref_vec_add(float *d, const float *s, size_t n)
{
    for (size_t i = 0; i < n; i++) d[i] = d[i] + s[i];
}

/* softmax: max by the fixed order below; e_i = expf(x_i - max); sum: element
 * i of every whole group of 8 into lane i % 8 (in order), w_l = s_l + s_{l+4},
 * (w0 + w1) + (w2 + w3), then the elements after the last whole group added
 * one at a time; x_i = e_i * fl(1 / sum). ml = {max, sum}. */
void ref_softmax_ml(float *x, size_t n, float ml[2])
{
    float m = x[0];
    size_t i = 1;
    if (n >= 64) {
        float a[4][8];
        for (int k = 0; k < 4; k++) for (int l = 0; l < 8; l++) a[k][l] = x[8 * k + l];
        for (i = 32; i + 32 <= n; i += 32)
            for (int k = 0; k < 4; k++) for (int l = 0; l < 8; l++)
                a[k][l] = ref_max(a[k][l], x[i + 8 * k + l]);
        float v[8];
        for (int l = 0; l < 8; l++) v[l] = ref_max(ref_max(a[0][l], a[1][l]), ref_max(a[2][l], a[3][l]));
        float u[4];
        for (int l = 0; l < 4; l++) u[l] = ref_max(v[l], v[l + 4]);
        float y[4] = { ref_max(u[0], u[2]), ref_max(u[1], u[3]), ref_max(u[2], u[0]), ref_max(u[3], u[1]) };
        m = ref_max(y[0], y[1]);
    }
    for (; i < n; i++) m = ref_max(m, x[i]);
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    size_t j = 0;
    for (; j + 8 <= n; j += 8)
        for (int l = 0; l < 8; l++) { x[j + l] = ref_expf(x[j + l] - m); s[l] = s[l] + x[j + l]; }
    float w[4];
    for (int l = 0; l < 4; l++) w[l] = s[l] + s[l + 4];
    float sum = (w[0] + w[1]) + (w[2] + w[3]);
    for (; j < n; j++) { x[j] = ref_expf(x[j] - m); sum = sum + x[j]; }
    if (ml) { ml[0] = m; ml[1] = sum; }
    float inv = 1.0f / sum;
    for (j = 0; j < n; j++) x[j] = x[j] * inv;
}

/* silu(g) * up: e = expf(-|g|); num = sign(g) ? e : 1; out = fl(fl(fl(num * g) / fl(1 + e)) * up) */
void ref_silu_mul(float *g, const float *up, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        float x = g[i];
        float e = ref_expf(ref_f32((ref_bits32(x) & 0x7FFFFFFFu) | 0x80000000u));
        float num = (ref_bits32(x) >> 31) ? e : 1.0f;
        float y = (num * x) / (e + 1.0f);
        g[i] = y * up[i];
    }
}

/* argmax: n < 8 one at a time; else 8 lanes over the whole groups of 8
 * (strictly greater replaces), the lanes merged in order 1..7 (greater
 * replaces, equal keeps the smaller index, unordered never replaces), then
 * the elements after the last whole group (strictly greater replaces). The
 * first index of the largest value for any input without NaN. */
uint64_t ref_argmax(const float *x, size_t n)
{
    float best = x[0];
    uint64_t bi = 0;
    size_t i = 1;
    if (n >= 8) {
        float bv[8]; uint64_t ix[8];
        for (int l = 0; l < 8; l++) { bv[l] = x[l]; ix[l] = (uint64_t)l; }
        size_t n8 = n & ~(size_t)7;
        for (i = 8; i < n8; i += 8)
            for (int l = 0; l < 8; l++)
                if (x[i + l] > bv[l]) { bv[l] = x[i + l]; ix[l] = i + (size_t)l; }
        best = bv[0]; bi = ix[0];
        for (int l = 1; l < 8; l++) {
            if (bv[l] > best || (bv[l] == best && ix[l] < bi)) { best = bv[l]; bi = ix[l]; }
        }
        i = n8;
    }
    for (; i < n; i++) if (x[i] > best) { best = x[i]; bi = i; }
    return bi;
}

/* sampling: p_i = logit_i * fl(1 / temp), softmax; xorshift64* draws
 * u = float(top 24 bits) * 2^-24; 1 - topp <= 1e-5: of the p > 0, the first
 * whose running sum (in order) is >= u, else the last; otherwise keep p >=
 * fl(fl(max p * 1) * (1 - topp)), target = u * (their sum in order), the first
 * kept i whose running sum is >= target, else the last kept. A p of 0 is never
 * picked. When fl(largest logit * fl(1 / temp)) is not finite, the largest
 * logit's p (its first index) is 1 and the others 0. */
uint64_t ref_sample(const float *logits, float *probs, size_t n, float temp,
                    float topp, uint64_t *rng)
{
    float it = 1.0f / temp;
    for (size_t i = 0; i < n; i++) probs[i] = logits[i] * it;
    ref_softmax_ml(probs, n, 0);
    uint64_t t = ref_argmax(logits, n);
    if (!isfinite(logits[t] * it))
        for (size_t i = 0; i < n; i++) probs[i] = i == t ? 1.0f : 0.0f;
    uint64_t s = *rng;
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    *rng = s;
    uint32_t v = (uint32_t)((s * 0x2545F4914F6CDD1Dull) >> 40);
    float u = (float)(int32_t)v * ref_f32(0x33800000u);
    float om = 1.0f - topp;
    if (!(om > 1.0e-5f)) {
        float c = 0;
        uint64_t last = 0;
        for (size_t i = 0; i < n; i++) {
            if (!(probs[i] > 0)) continue;
            last = i;
            c = c + probs[i];
            if (c >= u) return i;
        }
        return last;
    }
    float mp = probs[0];
    for (size_t i = 1; i < n; i++) mp = ref_max(mp, probs[i]);
    float thr = (mp * 1.0f) * om;
    float kept = 0;
    for (size_t i = 0; i < n; i++) if (probs[i] >= thr) kept = kept + probs[i];
    float target = u * kept, c = 0;
    uint64_t last = 0;
    for (size_t i = 0; i < n; i++) {
        if (!(probs[i] >= thr)) continue;
        last = i;
        c = c + probs[i];
        if (c >= target) return i;
    }
    return last;
}

/* ---- attention --------------------------------------------------------- */
float ref_att_scale(size_t head_dim) { return 1.0f / sqrtf((float)head_dim); }

/* The merge of C chunks' outputs o[c] (rows of `stride` floats) and {max, sum} ml[c];
 * sink: a head's attention sink (gpt-oss), a score without a value, or 0 */
void ref_attend_merge(const float *o, size_t stride, const float *ml, size_t nc, size_t hd, const float *sink, float *out)
{
    if (nc == 1) {
        float a = sink ? ml[1] / (ml[1] + ref_expf(*sink - ml[0])) : 1.0f;
        for (size_t i = 0; i < hd; i++) out[i] = sink ? a * o[i] : o[i];
        return;
    }
    float M = ml[0], L = 0, a[64];
    for (size_t c = 1; c < nc; c++) M = ref_max(M, ml[2 * c]);
    for (size_t c = 0; c < nc; c++) { a[c] = ref_expf(ml[2 * c] - M) * ml[2 * c + 1]; L = L + a[c]; }
    if (sink) L = L + ref_expf(*sink - M);
    for (size_t c = 0; c < nc; c++) a[c] = a[c] / L;
    for (size_t i = 0; i < hd; i++) {
        float acc = 0;
        for (size_t c = 0; c < nc; c++) acc = fmaf(a[c], o[c * stride + i], acc);
        out[i] = acc;
    }
}

/* One chunk [t0, t1]: s_t = fl(dot(q, k_t) * scale); softmax_ml; o = sum_t
 * fma(p_t, v_t, o) from +0, t ascending. Merge of C chunks (C > 1): M = max
 * m_c in order of c; w_c = fl(expf(fl(m_c - M)) * l_c); L = sum w_c in order
 * from +0; a_c = fl(w_c / L); out = sum_c fma(a_c, o_c, out) from +0. */
void ref_attend_head(const float *q, const float *k, const float *v, size_t n,
                     size_t hd, float scale, size_t chunk, float *out)
{
    size_t nc = (n + chunk - 1) / chunk;
    float sc[1024], o[64][512], ml[64][2] = {{0}};
    if (chunk > 1024 || nc > 64 || hd > 512) return;
    for (size_t c = 0; c < nc; c++) {
        size_t t0 = c * chunk, t1 = t0 + chunk < n ? t0 + chunk : n;
        for (size_t t = t0; t < t1; t++) sc[t - t0] = ref_dot_f32(q, k + t * hd, hd) * scale;
        ref_softmax_ml(sc, t1 - t0, ml[c]);
        for (size_t i = 0; i < hd; i++) o[c][i] = 0.0f;
        for (size_t t = t0; t < t1; t++) ref_saxpy(o[c], v + t * hd, hd, sc[t - t0]);
    }
    ref_attend_merge(&o[0][0], 512, &ml[0][0], nc, hd, 0, out);
}

/* ---- the 8-bit cache (--kv q8) ------------------------------------------- */
/* A cached row, per block of 32: amax = max |x|, d = fl(amax / 127), stored
 * scale ds = fp16(d), q = clamp(rint(fl(x * fl(1 / d))), -128, 127); a stored
 * scale of 0 gives zeros. */
void ref_kvq_row(const float *x, size_t n, int8_t *q, float *ds)
{
    for (size_t b = 0; b < n / 32; b++) {
        float am = 0;
        for (int i = 0; i < 32; i++) am = ref_max(ref_f32(ref_bits32(x[32 * b + i]) & 0x7FFFFFFFu), am);
        float d = am / 127.0f;
        ds[b] = ref_f16_to_f32(ref_f32_to_f16(d));
        float inv = 1.0f / d;
        for (int i = 0; i < 32; i++) {
            int32_t c = ds[b] == 0.0f ? 0 : ref_cvt_i32(x[32 * b + i] * inv);
            q[32 * b + i] = (int8_t)(c > 127 ? 127 : c < -128 ? -128 : c);
        }
    }
}

/* q8 by q8: i_b exact; t_b = fl(i_b * (dq_b * dk_b)) (the scales' product is
 * exact); (t0 + t1) + (t2 + t3), absent blocks 0 */
static float kvq_dot(const int8_t *q, const float *dq, const int8_t *k, const float *dk, size_t n)
{
    float t[4] = {0, 0, 0, 0};
    for (size_t b = 0; b < n / 32; b++) {
        int32_t s = 0;
        for (int i = 0; i < 32; i++) s += (int32_t)q[32 * b + i] * k[32 * b + i];
        t[b] = (float)s * (dq[b] * dk[b]);
    }
    return (t[0] + t[1]) + (t[2] + t[3]);
}

/* one query head over positions [0, n) of a cache of kind kv: 0 binary32, 1
 * fp16, 2 q8. k, v: the binary32 rows as computed, before they are stored.
 * lo: the position of row 0 (a sliding window); chunks end at multiples of
 * `chunk` positions, so the first can be short */
void ref_attend_cached(const float *q, const float *k, const float *v, size_t lo, size_t n, size_t hd,
                       float scale, size_t chunk, int kv, const float *sink, float *out)
{
    size_t c0 = lo / chunk, nc = (lo + n + chunk - 1) / chunk - c0;
    float sc[1024], o[64][512], ml[64][2] = {{0}}, row[512], dq[8], dk[8];
    int8_t qq[256], kq[256];
    if (chunk > 1024 || nc > 64 || hd > 512 || (kv == 2 && hd > 128)) return;
    if (kv == 2) ref_kvq_row(q, hd, qq, dq);
    for (size_t c = 0; c < nc; c++) {
        size_t t0 = c ? (c0 + c) * chunk - lo : 0, e = (c0 + c + 1) * chunk - lo, t1 = e < n ? e : n;
        for (size_t t = t0; t < t1; t++) {
            const float *kr = k + t * hd;
            if (kv == 1) { for (size_t i = 0; i < hd; i++) row[i] = ref_f16_to_f32(ref_f32_to_f16(kr[i])); kr = row; }
            if (kv == 2) { ref_kvq_row(kr, hd, kq, dk); sc[t - t0] = kvq_dot(qq, dq, kq, dk, hd) * scale; }
            else sc[t - t0] = ref_dot_f32(q, kr, hd) * scale;
        }
        ref_softmax_ml(sc, t1 - t0, ml[c]);
        for (size_t i = 0; i < hd; i++) o[c][i] = 0.0f;
        for (size_t t = t0; t < t1; t++) {
            const float *vr = v + t * hd;
            if (kv == 1) { for (size_t i = 0; i < hd; i++) row[i] = ref_f16_to_f32(ref_f32_to_f16(vr[i])); vr = row; }
            if (kv == 2) { ref_kvq_row(vr, hd, kq, dk); for (size_t i = 0; i < hd; i++) row[i] = (float)kq[i] * dk[i / 32]; vr = row; }
            ref_saxpy(o[c], vr, hd, sc[t - t0]);
        }
    }
    ref_attend_merge(&o[0][0], 512, &ml[0][0], nc, hd, sink, out);
}

/* ref_attend_cached (kv 0 or 1) with a bias per row, added to its score:
 * fl(fl(fl(q . k) scale) + bias[row]) (Inkling 2) */
void ref_attend_bias(const float *q, const float *k, const float *v, size_t lo, size_t n, size_t hd,
                     float scale, size_t chunk, int kv, const float *sink, const float *bias, float *out)
{
    size_t c0 = lo / chunk, nc = (lo + n + chunk - 1) / chunk - c0;
    float sc[1024], row[256], *o = calloc(nc * 256, sizeof *o), *ml = calloc(nc * 2, sizeof *ml);
    if (o && ml && chunk <= 1024 && hd <= 256) {
        for (size_t c = 0; c < nc; c++) {
            size_t t0 = c ? (c0 + c) * chunk - lo : 0, e = (c0 + c + 1) * chunk - lo, t1 = e < n ? e : n;
            for (size_t t = t0; t < t1; t++) {
                const float *kr = k + t * hd;
                if (kv == 1) { for (size_t i = 0; i < hd; i++) row[i] = ref_f16_to_f32(ref_f32_to_f16(kr[i])); kr = row; }
                float s = ref_dot_f32(q, kr, hd) * scale;
                sc[t - t0] = s + bias[t];
            }
            ref_softmax_ml(sc, t1 - t0, ml + 2 * c);
            for (size_t t = t0; t < t1; t++) {
                const float *vr = v + t * hd;
                if (kv == 1) { for (size_t i = 0; i < hd; i++) row[i] = ref_f16_to_f32(ref_f32_to_f16(vr[i])); vr = row; }
                ref_saxpy(o + 256 * c, vr, hd, sc[t - t0]);
            }
        }
        ref_attend_merge(o, 256, ml, nc, hd, sink, out);
    }
    free(o);
    free(ml);
}

/* ---- Gemma 4 --------------------------------------------------------------- */
/* gate = gelu_tanh(gate) * up as x sigmoid(u): t = fl(fl(fl(x x) k2) + k1), u =
 * fl(x t), e = exp(-|u|), fl(fl(fl(num x) / fl(e + 1)) up), num = u's sign bit ? e : 1 */
void ref_gelu_mul(float *g, const float *up, size_t n)
{
    const float k1 = 1.5957691216057308f, k2 = 0.07135481627159595f;
    for (size_t i = 0; i < n; i++) {
        float x = g[i], t = x * x;
        t = t * k2;
        t = t + k1;
        float u = t * x;
        float e = ref_expf(ref_f32((ref_bits32(u) & 0x7FFFFFFFu) | 0x80000000u));
        float y = (ref_bits32(u) >> 31) ? e : 1.0f;
        y = y * x;
        y = y / (e + 1.0f);
        g[i] = y * up[i];
    }
}

/* z = c tanh(z / c): v = fl(z fl(1 / c)), e = exp(-fl(|v| + |v|)), t = fl(fl(1 -
 * e) / fl(1 + e)) with v's sign, fl(t c) */
void ref_softcap(float *z, size_t n, float c)
{
    float ic = 1.0f / c;
    for (size_t i = 0; i < n; i++) {
        float v = z[i] * ic, a = ref_f32(ref_bits32(v) & 0x7FFFFFFFu);
        float e = ref_expf(-(a + a));
        float t = (1.0f - e) / (1.0f + e);
        z[i] = ref_f32(ref_bits32(t) | (ref_bits32(v) & 0x80000000u) | ref_bits32(v - v)) * c; /* (v - v: 0, or a NaN) */
    }
}

/* a Q4_K row as binary32: fl(fl(fl(d sc_j) q) - fl(dmin m_j)) */
static void dequant_q4_k(const uint8_t *row, size_t K, float *out)
{
    for (size_t w = 0; w < K; w++) {
        const uint8_t *h = row + K / 2 + 16 * (w / 256);
        uint32_t hi = h[12] | h[13] << 8 | h[14] << 16 | (uint32_t)h[15] << 24;
        int j = (int)(w % 256) / 32;
        int sc = (h[4 + j] & 15) | (int)((hi >> (2 * j)) & 3) << 4, m = (h[4 + j] >> 4) | (int)((hi >> (16 + 2 * j)) & 3) << 4;
        float s = f16at(h) * (float)sc, o = f16at(h + 2) * (float)m;
        float p = s * (float)q4code(row, w);
        out[w] = p - o;
    }
}

/* ---- gpt-oss ---------------------------------------------------------------- */
/* g = fl(gate + bg), u = fl(up + bu); x = min(g, 7), y = max(min(u, 7), -7);
 * gate = fl(fl(x / fl(exp(fl(x * -1.702)) + 1)) * fl(y + 1)) */
void ref_oai_act(float *gate, const float *up, const float *bg, const float *bu, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        float x = ref_min(gate[i] + bg[i], 7.0f), y = ref_max(ref_min(up[i] + bu[i], 7.0f), -7.0f);
        float e = ref_expf(x * -1.702f) + 1.0f;
        float a = x / e, b = y + 1.0f;
        gate[i] = a * b;
    }
}

/* ---- Mamba-2 (Granite 4.0-H, Nemotron 3) ---------------------------------- */
/* One head's step sizes, in binary64: v = dt + bias; sp = v if v > 20, 0 if
 * v < -110, else log(1 + exp(v)); dt = cut((float) sp); a = dt * A; dA = 0 if
 * a < -110, else cut((float) exp(a)). */
void ref_ssm_dt(float dt, float bias, float A, float *dt_out, float *dA_out)
{
    double v = (double)dt + (double)bias;
    if (!(v > 20.0)) v = v < -110.0 ? 0.0 : ref_log(ref_exp(v) + 1.0);
    *dt_out = cut((float)v);
    double a = (double)*dt_out * (double)A;
    *dA_out = a < -110.0 ? 0.0f : cut((float)ref_exp(a));
}

/* One head of P channels and N states, S[N][P]: per channel p, xdt = fl(x_p dt);
 * for n ascending s = fma(xdt, B_n, fl(S[n][p] dA)), S[n][p] = s, acc =
 * fma(s, C_n, acc) from +0; y_p = fl(acc + fl(x_p D)). */
void ref_ssm_head(float *S, const float *x, const float *B, const float *C, float *y,
                  size_t P, size_t N, float dA, float dt, float D)
{
    for (size_t p = 0; p < P; p++) {
        float xdt = x[p] * dt, acc = 0;
        for (size_t n = 0; n < N; n++) {
            float t = S[n * P + p] * dA;
            float s = fmaf(xdt, B[n], t);
            S[n * P + p] = s;
            acc = fmaf(s, C[n], acc);
        }
        float xd = x[p] * D;
        y[p] = acc + xd;
    }
}

/* ---- Gated DeltaNet (Qwen3.5's linear-attention layers) ------------------ */
/* conv4_step: y = fl(fl(fl(fl(h0 w0) + fl(h1 w1)) + fl(h2 w2)) + fl(x w3)),
 * every product and sum rounded on its own; then the history <- [h1, h2, x].
 * st: 3 rows of n (oldest first), w: 4 rows of n (tap 3 multiplies x). */
void ref_conv4(float *x, float *st, const float *w, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        float h0 = st[i], h1 = st[n + i], h2 = st[2 * n + i], c = x[i];
        float y = h0 * w[i];
        y = y + h1 * w[n + i];
        y = y + h2 * w[2 * n + i];
        y = y + c * w[3 * n + i];
        st[i] = h1; st[n + i] = h2; st[2 * n + i] = c;
        x[i] = y;
    }
}

/* One step of one head (128 keys x 128 values, S[key][value]): per value
 * column j, alone: kv = fma(k_i, S_ij, kv) over i ascending from +0; delta =
 * fl(fl(v_j - fl(kv dec)) beta); then for i ascending S_ij = fma(k_i, delta,
 * fl(S_ij dec)) and o_j = fma(q_i, S_ij, o_j) from +0 (the new S_ij). */
void ref_dn_head(float *S, const float *q, const float *k, const float *v, float *o, float dec, float beta)
{
    for (size_t j = 0; j < 128; j++) {
        float kv = 0.0f;
        for (size_t i = 0; i < 128; i++) kv = fmaf(k[i], S[128 * i + j], kv);
        float t = kv * dec;
        float delta = (v[j] - t) * beta;
        float acc = 0.0f;
        for (size_t i = 0; i < 128; i++) {
            float s = fmaf(k[i], delta, S[128 * i + j] * dec);
            S[128 * i + j] = s;
            acc = fmaf(q[i], s, acc);
        }
        o[j] = acc;
    }
}

/* The head's decay and write strength, in binary64 with the contract's exp
 * and log: sp = double(a) + double(dt_bias); sp' = sp > 20 ? sp : log(exp(sp)
 * + 1) (NaN takes the second form); g = sp' * double(neg_exp_a); dec =
 * cut((float) exp(g)); beta = cut((float) (1 / (exp(-double(b)) + 1))). */
void ref_dn_gate(float a, float dt_bias, float neg_exp_a, float b, float *dec, float *beta)
{
    double sp = (double)a + (double)dt_bias;
    if (!(sp > 20.0)) sp = ref_log(ref_exp(sp) + 1.0);
    double g = sp * (double)neg_exp_a;
    *dec = cut((float)ref_exp(g));
    *beta = cut((float)(1.0 / (ref_exp(-(double)b) + 1.0)));
}

/* l2norm of a head (n = 128): ss = dot(x, x) (the 32-lane tree); inv =
 * fl(1 / fl(sqrt(fl(ss + 1e-6)))); x_i = fl(inv x_i); then with scale set
 * (q: alpha = (float)(1 / sqrt(double(head_dim)))) x_i = fl(alpha x_i). */
void ref_l2norm(float *x, size_t n, int scale, float alpha)
{
    float ss = ref_dot_f32(x, x, n);
    float inv = 1.0f / sqrtf(ss + 1.0e-6f);
    for (size_t i = 0; i < n; i++) x[i] = inv * x[i];
    if (scale) for (size_t i = 0; i < n; i++) x[i] = alpha * x[i];
}

/* d *= sigmoid(g) (Qwen3.5's attention output gate): e = expf(-|g|); num =
 * sign(g) ? e : 1; d = fl(fl(num d) / fl(e + 1)) */
void ref_sigmoid_mul(float *d, const float *g, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        float x = g[i];
        float e = ref_expf(ref_f32((ref_bits32(x) & 0x7FFFFFFFu) | 0x80000000u));
        float num = (ref_bits32(x) >> 31) ? e : 1.0f;
        d[i] = (num * d[i]) / (e + 1.0f);
    }
}
