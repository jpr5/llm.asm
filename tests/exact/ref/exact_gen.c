/*
 * exact_gen.c -- writes the exact-contract golden suite from fixed seeds:
 * per group <out>/<group>.bin (records, tests/exact/exc_proto.h), <group>.exp
 * (the reference's output bytes of every record, in order) and <group>.idx
 * (one line per record: label, op, out_len). The reference (exact_ref.c)
 * computes every expected byte; no production kernel is involved.
 *
 *   exact_gen <outdir>
 */
#include "exact_ref.h"
#include "../exc_proto.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ---- deterministic inputs --------------------------------------------- */
static uint64_t rs;
static uint64_t rnd(void)                       /* splitmix64 */
{
    uint64_t z = (rs += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static void seed(uint64_t s) { rs = s * 0x2545F4914F6CDD1Dull + 12345; }
static uint32_t rnd_below(uint32_t n) { return (uint32_t)(rnd() % n); }
static float pow2f(int e) { return ref_f32((uint32_t)(127 + e) << 23); }   /* -126 <= e <= 127 */
static float unif(void) { return (float)(rnd() >> 40) * pow2f(-24); }     /* [0, 1) */
static float gauss(void) { return (unif() + unif() + unif() + unif()) - 2.0f; }

/* activation-like vector: mostly gaussian, a few outliers, per-block scales */
static void vec_mixed(float *x, size_t n, int lo_e, int hi_e)
{
    for (size_t i = 0; i < n; i++) {
        int e = lo_e + (int)rnd_below((uint32_t)(hi_e - lo_e + 1));
        float v = gauss() * pow2f(e);
        if (rnd_below(64) == 0) v *= 64.0f;          /* outlier */
        if (rnd_below(97) == 0) v = 0.0f;
        if (rnd_below(211) == 0) v = -0.0f;
        x[i] = v;
    }
}

static uint16_t f16_rand(int lo_e, int hi_e, int neg)
{
    float v = (1.0f + unif()) * pow2f(lo_e + (int)rnd_below((uint32_t)(hi_e - lo_e + 1)));
    if (neg && rnd_below(4) == 0) v = -v;
    return ref_f32_to_f16(v);
}

static void put16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void put32(uint8_t *p, uint32_t v) { for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i)); }

/* weights of M rows in format wt; style 0 random, 1 extreme codes / scales */
static void make_w(uint8_t *W, int wt, size_t M, size_t K, int style, int m128)
{
    size_t rb = ref_row_bytes(wt, K);
    for (size_t r = 0; r < M; r++) {
        uint8_t *row = W + r * rb;
        if (wt == REF_Q8_0 || wt == REF_Q8_0_F32) {
            for (size_t i = 0; i < K; i++) {
                int c = (int)rnd_below(255) - 127;
                if (style == 1) c = rnd_below(2) ? 127 : -127;
                if (m128 && rnd_below(5) == 0) c = -128;
                row[i] = (uint8_t)(int8_t)c;
            }
            for (size_t b = 0; b < K / 32; b++) {
                uint16_t h = f16_rand(-14, -4, 1);
                if (style == 1) {
                    uint32_t k = rnd_below(6);
                    h = k == 0 ? 0x7BFF : k == 1 ? 0x0001 : k == 2 ? 0x0000 : k == 3 ? 0x8400 : k == 4 ? 0x03FF : h;
                }
                if (wt == REF_Q8_0) put16(row + K + 2 * b, h);
                else put32(row + K + 4 * b, ref_bits32(ref_f16_to_f32(h) * (style ? 1.0f : 0.75f)));
            }
        } else if (wt == REF_Q4_0) {
            for (size_t i = 0; i < K / 2; i++) row[i] = (uint8_t)(style == 1 ? (rnd_below(2) ? 0xF0 : 0x0F) : rnd());
            for (size_t b = 0; b < K / 32; b++) put16(row + K / 2 + 2 * b, style == 1 && b % 3 == 0 ? 0x7BFF : f16_rand(-12, -4, 1));
        } else if (wt == REF_Q4_K) {
            for (size_t i = 0; i < K / 2; i++) row[i] = (uint8_t)(style == 1 ? (rnd_below(2) ? 0xFF : 0x00) : rnd());
            for (size_t s = 0; s < K / 256; s++) {
                uint8_t *h = row + K / 2 + 16 * s;
                put16(h, f16_rand(-12, -6, 0));
                put16(h + 2, f16_rand(-14, -8, 0));
                for (int j = 0; j < 12; j++) h[4 + j] = (uint8_t)rnd();
                if (style == 1) { for (int j = 4; j < 16; j++) h[j] = rnd_below(2) ? 0xFF : 0x00; put16(h, 0x5BFF); }
            }
        } else if (wt == REF_Q6_K) {
            for (size_t s = 0; s < K / 256; s++) {
                uint8_t *b = row + 210 * s;
                for (int i = 0; i < 192; i++) b[i] = (uint8_t)(style == 1 ? (rnd_below(2) ? 0xFF : 0x00) : rnd());
                for (int i = 0; i < 16; i++) {
                    int c = (int)rnd_below(256) - 128;
                    if (style == 1) c = rnd_below(2) ? 127 : -128;
                    b[192 + i] = (uint8_t)(int8_t)c;
                }
                put16(b + 208, style == 1 ? 0x3C00 : f16_rand(-14, -6, 1));
            }
        }
    }
}

/* ---- record building ---------------------------------------------------- */
static uint8_t *rec; static size_t rec_n, rec_cap;
static FILE *fbin, *fexp, *fidx;
static uint8_t *expbuf; static size_t exp_len;

static size_t rec_add(const void *p, size_t n)
{
    size_t off = (rec_n + 63) & ~(size_t)63;
    if (off + n + 64 > rec_cap) { rec_cap = (off + n + 64) * 2; rec = realloc(rec, rec_cap); }
    memset(rec + rec_n, 0, off - rec_n);
    if (p) memcpy(rec + off, p, n); else memset(rec + off, 0, n);
    rec_n = off + n;
    return off;
}
static void rec_begin(uint64_t op)
{
    rec_n = 0;
    rec_add(NULL, EXC_HDR);
    memcpy(rec, &op, 8);
}
static void arg(int i, uint64_t v) { memcpy(rec + 32 + 8 * i, &v, 8); }
static size_t rec_out(const void *init, size_t n, uint8_t fill)
{
    size_t off = rec_add(NULL, n);
    if (init) memcpy(rec + off, init, n); else memset(rec + off, fill, n);
    uint64_t o = off, l = n;
    memcpy(rec + 16, &o, 8);
    memcpy(rec + 24, &l, 8);
    free(expbuf);
    expbuf = malloc(n ? n : 1);
    memcpy(expbuf, rec + off, n);
    exp_len = n;
    return off;
}
static uint64_t nrec;
static void rec_end(const char *label)
{
    size_t len = (rec_n + 63) & ~(size_t)63;
    rec_add(NULL, len - rec_n);
    uint64_t l = len;
    memcpy(rec + 8, &l, 8);
    fwrite(rec, 1, len, fbin);
    fwrite(expbuf, 1, exp_len, fexp);
    uint64_t op; memcpy(&op, rec, 8);
    fprintf(fidx, "%s\t%llu\t%zu\n", label, (unsigned long long)op, exp_len);
    nrec++;
}

static char gdir[1024];
static void group_begin(const char *name)
{
    char p[1200];
    snprintf(p, sizeof p, "%s/%s.bin", gdir, name); fbin = fopen(p, "wb");
    snprintf(p, sizeof p, "%s/%s.exp", gdir, name); fexp = fopen(p, "wb");
    snprintf(p, sizeof p, "%s/%s.idx", gdir, name); fidx = fopen(p, "w");
    if (!fbin || !fexp || !fidx) { perror(p); exit(1); }
}
static void group_end(void) { fclose(fbin); fclose(fexp); fclose(fidx); }

/* ---- matmul records ------------------------------------------------------ */
static const char *wname(int wt)
{
    return wt == REF_Q8_0 ? "q8_0" : wt == REF_Q8_0_F32 ? "q8_0f32" : wt == REF_Q4_0 ? "q4_0" : wt == REF_Q4_K ? "q4_k" : "q6_k";
}

/* xstyle: 0 mixed, 1 big magnitudes, 2 tiny (normal), 3 subnormal blocks,
 * 4 cancellation (pairs +a, -a), 5 ties of the code rounding, 6 constant */
static void make_x(float *x, size_t n, int xstyle)
{
    switch (xstyle) {
    case 0: vec_mixed(x, n, -4, 2); break;
    case 1: vec_mixed(x, n, 50, 90); break;
    case 2: vec_mixed(x, n, -100, -90); break;
    case 3: for (size_t i = 0; i < n; i++) x[i] = ref_f32((uint32_t)rnd_below(0x7FFFFF) | (rnd_below(2) ? 0x80000000u : 0)); break;
    case 4: for (size_t i = 0; i < n; i += 2) { float a = gauss() * pow2f((int)rnd_below(20) - 10); x[i] = a; if (i + 1 < n) x[i + 1] = -a; } break;
    case 5: for (size_t i = 0; i < n; i++) {    /* block max 127 * 2^-3, others k + 1/2 steps */
                size_t b = i % 32;
                x[i] = b == 0 ? 127.0f * 0.125f : ((float)((int)rnd_below(253) - 126) + 0.5f) * 0.125f;
            } break;
    case 6: for (size_t i = 0; i < n; i++) x[i] = 0.75f; break;
    }
}

/* NaN as the contract writes it (x86's default NaN, 0xFFC00000): the edge
 * group only; the reference's own NaN is the host's default NaN */
static int canon_nan;
static void canon(float *v, size_t n)
{
    if (canon_nan) for (size_t i = 0; i < n; i++) if (v[i] != v[i]) v[i] = ref_f32(0xFFC00000u);
}

static void matvec_rec(int wt, size_t M, size_t K, size_t r0, size_t r1, int wstyle, int xstyle, int m128, uint64_t s)
{
    seed(s);
    size_t rb = ref_row_bytes(wt, K);
    uint8_t *W = malloc(M * rb);
    float *x = malloc(K * 4), *out = malloc(M * 4);
    make_w(W, wt, M, K, wstyle, m128);
    make_x(x, K, xstyle);
    rec_begin(EXC_MATVEC);
    arg(0, (uint64_t)wt); arg(1, rec_add(W, M * rb)); arg(2, rec_add(x, K * 4));
    arg(3, K); arg(4, r0); arg(5, r1); arg(6, M);
    memset(out, 0xA5, M * 4);
    rec_out(out, M * 4, 0);
    ref_matvec(wt, W, x, K, r0, r1, out);
    canon(out + r0, r1 - r0);
    memcpy(expbuf, out, M * 4);
    char lb[160];
    snprintf(lb, sizeof lb, "%s K=%zu M=%zu r=[%zu,%zu) w%d x%d%s s=%llu", wname(wt), K, M, r0, r1, wstyle, xstyle, m128 ? " m128" : "", (unsigned long long)s);
    rec_end(lb);
    free(W); free(x); free(out);
}

static void batch_rec(int wt, size_t M, size_t K, size_t N, size_t r0, size_t r1, int xstyle, int q4m, uint64_t s)
{
    seed(s);
    size_t rb = ref_row_bytes(wt, K);
    uint8_t *W = malloc(M * rb);
    float *X = malloc(N * K * 4), *out = malloc(N * M * 4);
    make_w(W, wt, M, K, 0, 0);
    for (size_t n = 0; n < N; n++) make_x(X + n * K, K, n % 7 == 3 ? 4 : xstyle);
    rec_begin(EXC_BATCH);
    arg(0, (uint64_t)wt); arg(1, rec_add(W, M * rb)); arg(2, rec_add(X, N * K * 4));
    arg(3, K); arg(4, r0); arg(5, r1); arg(6, M); arg(7, N); arg(8, (uint64_t)q4m);
    memset(out, 0xA5, N * M * 4);
    rec_out(out, N * M * 4, 0);
    ref_matmul_batch(wt, W, X, K, M, N, r0, r1, out);
    memcpy(expbuf, out, N * M * 4);
    char lb[160];
    snprintf(lb, sizeof lb, "batch %s K=%zu M=%zu N=%zu r=[%zu,%zu)%s s=%llu", wname(wt), K, M, N, r0, r1, q4m ? " q4model" : "", (unsigned long long)s);
    rec_end(lb);
    free(W); free(X); free(out);
}

static void g_matvec(int wt)
{
    static const size_t K8[] = {32, 64, 96, 128, 160, 224, 256, 384, 1024, 2080, 2176, 4096};
    static const size_t K4[] = {64, 128, 192, 256, 448, 1024, 2112};
    static const size_t KK[] = {256, 512, 768, 2048, 4096};
    const size_t *Ks; size_t nk;
    if (wt == REF_Q8_0 || wt == REF_Q8_0_F32) { Ks = K8; nk = sizeof K8 / sizeof *K8; }
    else if (wt == REF_Q4_0) { Ks = K4; nk = sizeof K4 / sizeof *K4; }
    else { Ks = KK; nk = sizeof KK / sizeof *KK; }
    static const size_t Ms[] = {1, 3, 4, 7, 9, 16, 33};
    uint64_t s = 1000 * (uint64_t)(wt + 1);
    for (size_t i = 0; i < nk; i++) {
        size_t K = Ks[i];
        for (size_t j = 0; j < sizeof Ms / sizeof *Ms; j++) {
            size_t M = Ms[j];
            if (K >= 2048 && M > 9) continue;
            matvec_rec(wt, M, K, 0, M, 0, (int)((i + j) % 7), 0, s++);
            if (M > 2) matvec_rec(wt, M, K, 1, M - 1, 0, 0, 0, s++);
            if (M > 4) matvec_rec(wt, M, K, M / 2, M, 0, 4, 0, s++);
        }
        matvec_rec(wt, 5, K, 0, 5, 1, 0, 0, s++);              /* extreme codes and scales */
        matvec_rec(wt, 5, K, 0, 5, 1, 2, 0, s++);
        matvec_rec(wt, 6, K, 2, 3, 0, 5, 0, s++);              /* one row, rounding ties */
    }
}

static void g_batch_q(int wt, int q4m)
{
    size_t K0 = wt == REF_Q8_0 ? 128 : wt == REF_Q4_0 ? 128 : 256;
    static const size_t Ns[] = {1, 2, 3, 5, 16, 17, 33};
    uint64_t s = 5000 + 100 * (uint64_t)wt;
    for (size_t i = 0; i < sizeof Ns / sizeof *Ns; i++) {
        size_t N = Ns[i];
        batch_rec(wt, 37, K0, N, 0, 37, 0, q4m, s++);
        batch_rec(wt, 16, 4 * K0, N, 3, 13, 0, q4m, s++);
        batch_rec(wt, 7, K0 * 9, N, 0, 7, 0, q4m, s++);
        if (wt == REF_Q8_0) batch_rec(wt, 9, 96, N, 1, 8, 0, q4m, s++);    /* tail blocks */
    }
}

/* ---- the other ops ------------------------------------------------------- */
static void g_quant(void)
{
    static const size_t Ks[] = {32, 64, 96, 256, 1024};
    uint64_t s = 1;
    for (int xs = 0; xs <= 6; xs++)
        for (size_t i = 0; i < 5; i++) {
            seed(s++);
            size_t K = Ks[i];
            float *x = malloc(K * 4);
            make_x(x, K, xs);
            rec_begin(EXC_QUANT);
            arg(0, rec_add(x, K * 4)); arg(1, K);
            size_t ol = K + K / 32 * 8;
            rec_out(NULL, ol, 0xA5);
            ref_quant_q8(x, K, (int8_t *)expbuf, (float *)(expbuf + K), (float *)(expbuf + K + K / 8));
            char lb[96]; snprintf(lb, sizeof lb, "quant K=%zu x%d", K, xs);
            rec_end(lb);
            free(x);
        }
}

/* activation blocks whose largest |x| is below 127 / FLT_MAX: 127 / m is
 * infinite, so every code is -127 (docs/EXACT.md, "Gaps") */
/* a block's largest value around 2^-64 (below it the block is zero), and tiny */
static void g_quant_tiny(void)
{
    static const uint32_t mx[] = {0x00000001u, 0x00800000u, 0x01000000u, 0x01B3A8A2u, 0x01B3A8A3u, 0x02000000u,
                                  0x1F000000u, 0x1F7FFFFFu, 0x1F800000u, 0x1F800001u, 0x20123456u, 0x2F800000u};
    for (size_t i = 0; i < sizeof mx / sizeof *mx; i++) {
        seed(900 + i);
        float x[64];
        for (int j = 0; j < 64; j++) {
            uint32_t m = mx[i] ? (uint32_t)rnd_below(mx[i]) : 0;
            x[j] = ref_f32(m | (rnd_below(2) ? 0x80000000u : 0));
        }
        x[5] = ref_f32(mx[i]); x[40] = -ref_f32(mx[i]); x[7] = 0.0f;
        rec_begin(EXC_QUANT);
        arg(0, rec_add(x, sizeof x)); arg(1, 64);
        rec_out(NULL, 64 + 16, 0xA5);
        ref_quant_q8(x, 64, (int8_t *)expbuf, (float *)(expbuf + 64), (float *)(expbuf + 72));
        char lb[96]; snprintf(lb, sizeof lb, "quant tiny-max 0x%08x", mx[i]);
        rec_end(lb);
    }
}

static void g_edge_q8(void)
{
    /* weight byte -128 (not written by the exporters, legal in Q8_0) */
    static const size_t Ks[] = {32, 128, 224, 1024, 4096};
    for (size_t i = 0; i < 5; i++) matvec_rec(REF_Q8_0, 7, Ks[i], 0, 7, 0, 0, 1, 7000 + i);
}

/* results that overflow to inf and then meet inf - inf or inf * 0: outside
 * the contract's domain (finite results); here to show what each family does */
static void g_edge_overflow(void)
{
    static const size_t Ks[] = {128, 1024};
    canon_nan = 1;
    for (size_t i = 0; i < 2; i++) {
        matvec_rec(REF_Q8_0, 5, Ks[i], 0, 5, 1, 1, 0, 7100 + i);
        matvec_rec(REF_Q4_K, 5, 256 * (i + 1), 0, 5, 1, 1, 0, 7200 + i);
    }
    seed(7300);
    size_t n = 1024;
    float *a = malloc(n * 4), *b = malloc(n * 4);
    for (size_t j = 0; j < n; j++) { a[j] = (j & 1 ? -1.0f : 1.0f) * pow2f(120); b[j] = pow2f(10) * (1.0f + unif()); }
    rec_begin(EXC_DOT);
    arg(0, rec_add(a, n * 4)); arg(1, rec_add(b, n * 4)); arg(2, n);
    rec_out(NULL, 4, 0xA5);
    float d = ref_dot_f32(a, b, n);
    canon(&d, 1);
    canon_nan = 0;
    memcpy(expbuf, &d, 4);
    rec_end("dot overflow n=1024");
    free(a); free(b);
}

static void g_dequant(void)
{
    static const int wts[] = {REF_Q8_0, REF_Q8_0_F32, REF_Q4_0};
    uint64_t s = 300;
    for (int w = 0; w < 3; w++)
        for (int st = 0; st < 2; st++)
            for (size_t K = 64; K <= 1024; K *= 4) {
                seed(s++);
                size_t rb = ref_row_bytes(wts[w], K);
                uint8_t *row = malloc(rb);
                make_w(row, wts[w], 1, K, st, 0);
                rec_begin(EXC_DEQUANT);
                arg(0, (uint64_t)wts[w]); arg(1, rec_add(row, rb)); arg(2, K);
                rec_out(NULL, K * 4, 0xA5);
                ref_dequant_row(wts[w], row, K, (float *)expbuf);
                char lb[96]; snprintf(lb, sizeof lb, "dequant %s K=%zu w%d", wname(wts[w]), K, st);
                rec_end(lb);
                free(row);
            }
}

static void g_rmsnorm(void)
{
    static const size_t ns[] = {32, 64, 96, 1024, 2048, 2560};
    static const float eps[] = {1e-6f, 1e-5f};
    uint64_t s = 400;
    for (size_t i = 0; i < 6; i++)
        for (int xs = 0; xs < 5; xs++) {
            seed(s++);
            size_t n = ns[i];
            float *x = malloc(n * 4), *w = malloc(n * 4);
            make_x(x, n, xs == 3 ? 2 : xs);
            vec_mixed(w, n, -2, 1);
            rec_begin(EXC_RMSNORM);
            arg(0, rec_add(x, n * 4)); arg(1, rec_add(w, n * 4)); arg(2, n); arg(3, ref_bits32(eps[xs & 1]));
            rec_out(NULL, n * 4, 0xA5);
            ref_rmsnorm((float *)expbuf, x, w, n, eps[xs & 1]);
            char lb[96]; snprintf(lb, sizeof lb, "rmsnorm n=%zu x%d", n, xs);
            rec_end(lb);
            free(x); free(w);
        }
}

static void g_rope(void)
{
    static const size_t hds[] = {64, 128, 256};
    static const float th[] = {10000.0f, 1000000.0f, 500000.0f};
    static const uint64_t pos[] = {0, 1, 7, 511, 4095, 40000, 131071};
    for (int h = 0; h < 3; h++) {
        size_t hd = hds[h], half = hd / 2;
        double inv[128];
        rec_begin(EXC_ROPE_FREQS);
        arg(0, hd); arg(1, ref_bits32(th[h]));
        rec_out(NULL, half * 8, 0xA5);
        ref_rope_freqs(inv, hd, th[h]);
        memcpy(expbuf, inv, half * 8);
        char lb[96]; snprintf(lb, sizeof lb, "rope_freqs hd=%zu theta=%g", hd, th[h]);
        rec_end(lb);
        for (int p = 0; p < 7; p++) {
            float cs[256];
            rec_begin(EXC_ROPE_CS);
            arg(0, rec_add(inv, half * 8)); arg(1, half); arg(2, pos[p]);
            rec_out(NULL, half * 8, 0xA5);
            ref_rope_cs(cs, cs + half, inv, half, pos[p]);
            memcpy(expbuf, cs, half * 8);
            snprintf(lb, sizeof lb, "rope_cs hd=%zu pos=%llu", hd, (unsigned long long)pos[p]);
            rec_end(lb);
            /* apply to 3 heads */
            seed(500 + 10 * h + p);
            float vec[768];
            make_x(vec, 3 * hd, p % 5);
            rec_begin(EXC_ROPE_APPLY);
            arg(0, rec_add(cs, half * 4)); arg(1, rec_add(cs + half, half * 4)); arg(2, 3); arg(3, hd);
            rec_out(vec, 3 * hd * 4, 0);
            ref_rope_apply(vec, cs, cs + half, 3, hd);
            memcpy(expbuf, vec, 3 * hd * 4);
            snprintf(lb, sizeof lb, "rope_apply hd=%zu pos=%llu", hd, (unsigned long long)pos[p]);
            rec_end(lb);
        }
    }
}

static void g_softmax(void)
{
    static const size_t ns[] = {1, 2, 7, 8, 9, 31, 63, 64, 65, 96, 100, 511, 512, 1000, 4097};
    uint64_t s = 600;
    for (size_t i = 0; i < sizeof ns / sizeof *ns; i++)
        for (int xs = 0; xs < 4; xs++) {
            seed(s++);
            size_t n = ns[i];
            float *x = malloc(n * 4);
            if (xs == 3) for (size_t j = 0; j < n; j++) x[j] = (float)(int)rnd_below(5) - 2.0f;   /* ties */
            else make_x(x, n, xs == 1 ? 4 : xs);
            if (xs == 0) for (size_t j = 0; j < n; j++) x[j] = x[j] * 8.0f;  /* reach exp's clamp */
            rec_begin(EXC_SOFTMAX_ML);
            arg(0, n);
            float *o = malloc(n * 4 + 8);
            memcpy(o, x, n * 4);
            memset(o + n, 0xA5, 8);
            rec_out(o, n * 4 + 8, 0);
            ref_softmax_ml(o, n, o + n);
            memcpy(expbuf, o, n * 4 + 8);
            char lb[96]; snprintf(lb, sizeof lb, "softmax_ml n=%zu x%d", n, xs);
            rec_end(lb);
            free(x); free(o);
        }
}

static void g_elem(void)
{
    static const size_t ns[] = {8, 32, 64, 1024, 3072, 9728};
    uint64_t s = 700;
    char lb[96];
    for (size_t i = 0; i < 6; i++)
        for (int xs = 0; xs < 4; xs++) {
            size_t n = ns[i];
            float *g = malloc(n * 4), *u = malloc(n * 4);
            seed(s++);
            make_x(g, n, xs == 2 ? 4 : xs);
            if (xs == 3) for (size_t j = 0; j < n; j++) g[j] = gauss() * 64.0f;   /* exp clamp, both signs */
            vec_mixed(u, n, -3, 2);
            /* silu */
            rec_begin(EXC_SILU_MUL);
            arg(0, rec_add(u, n * 4)); arg(1, n);
            rec_out(g, n * 4, 0);
            memcpy(expbuf, g, n * 4);
            ref_silu_mul((float *)expbuf, u, n);
            snprintf(lb, sizeof lb, "silu_mul n=%zu x%d", n, xs);
            rec_end(lb);
            if (n % 32) { free(g); free(u); continue; }
            /* vec_add */
            rec_begin(EXC_VEC_ADD);
            arg(0, rec_add(u, n * 4)); arg(1, n);
            rec_out(g, n * 4, 0);
            memcpy(expbuf, g, n * 4);
            ref_vec_add((float *)expbuf, u, n);
            snprintf(lb, sizeof lb, "vec_add n=%zu x%d", n, xs);
            rec_end(lb);
            /* dot */
            rec_begin(EXC_DOT);
            arg(0, rec_add(g, n * 4)); arg(1, rec_add(u, n * 4)); arg(2, n);
            rec_out(NULL, 4, 0xA5);
            float d = ref_dot_f32(g, u, n);
            memcpy(expbuf, &d, 4);
            snprintf(lb, sizeof lb, "dot n=%zu x%d", n, xs);
            rec_end(lb);
            /* saxpy */
            float al = gauss();
            rec_begin(EXC_SAXPY);
            arg(0, rec_add(u, n * 4)); arg(1, n); arg(2, ref_bits32(al));
            rec_out(g, n * 4, 0);
            memcpy(expbuf, g, n * 4);
            ref_saxpy((float *)expbuf, u, n, al);
            snprintf(lb, sizeof lb, "saxpy n=%zu x%d", n, xs);
            rec_end(lb);
            free(g); free(u);
        }
}

/* the generator state whose next draw is u = k * 2^-24 */
static uint64_t rng_for(uint64_t k)
{
    uint64_t w = (k << 40) | 1, inv = 1, m = 0x2545F4914F6CDD1Dull;
    for (int i = 0; i < 6; i++) inv *= 2 - m * inv;      /* the odd multiplier's inverse mod 2^64 */
    w *= inv;
    static const int sh[] = {-27, 25, -12};             /* undo s ^= s >> 27, s << 25, s >> 12 */
    for (int j = 0; j < 3; j++) {
        uint64_t v = w;
        for (int i = 0; i < 6; i++) v = w ^ (sh[j] > 0 ? v << sh[j] : v >> -sh[j]);
        w = v;
    }
    return w;
}

/* The ends of the draw: refused ids (-inf, a grammar's mask) first and last, u = 0 and its largest value;
 * a running sum that is u (its token, not the next one); probabilities that are 0 beside ones that are not;
 * from 0.2 on, probabilities just above and just below 2^-64 at temperature 2. */
static void sample_ends(void)
{
    const float no = -ref_f32(0x7F800000u), at = 2 * ref_f32(0xC2317217u), under = 2 * ref_f32(0xC2317218u);
    const uint64_t top = (1u << 24) - 1;
    float x[24], pr[24];
    for (int c = 0; c < 18; c++) {
        size_t n = 0;
        uint64_t k = 0;
        float temp = 1.0f, topp = 1.0f;
        const char *what = "";
        if (c < 8) {                                    /* refused ids around 7, 12, 19 equal ones */
            static const int cnt[] = {7, 12, 19, 7};
            for (int i = 0; i < 2; i++) x[n++] = no;
            for (int i = 0; i < cnt[c / 2]; i++) x[n++] = 0.0f;
            for (int i = 0; i < 2; i++) x[n++] = no;
            k = c & 1 ? top : 0;
            topp = c / 2 == 3 ? 0.9f : 1.0f;
            what = "refused";
        } else if (c < 12) {                            /* the sum after the first, or after the third of 8, is u */
            n = c < 10 ? 2 : 8;
            for (size_t i = 0; i < n; i++) x[i] = 0.0f;
            k = c < 10 ? 1u << 23 : 3u << 21;
            topp = c & 1 ? 0.5f : 1.0f;
            what = "equal";
        } else if (c >= 14) {                           /* the cut-off, first in the order */
            static const int ord[4][3] = {{1, 2, 0}, {2, 1, 0}, {1, 0, 2}, {0, 1, 2}};
            const float v[3] = {0.0f, under, at};
            for (int i = 0; i < 3; i++) x[n++] = v[ord[c - 14][i]];
            temp = 2.0f; k = c == 17 ? top : 0;
            what = "cut";
        } else {                                        /* exp(-90) counts as 0 (Softmax) */
            static const float v[2][4] = {{-90.0f, -87.0f, 0.0f, -90.0f}, {-90.0f, 0.0f, -87.0f, -90.0f}};
            for (int i = 0; i < 4; i++) x[n++] = v[c - 12][i];
            k = c == 13 ? top : 0;
            what = "edge";
        }
        uint64_t rng = rng_for(k);
        rec_begin(EXC_SAMPLE);
        arg(0, rec_add(x, n * 4)); arg(1, n); arg(2, ref_bits32(temp)); arg(3, ref_bits32(topp));
        uint8_t o[16 + sizeof x];
        memset(o, 0xA5, sizeof o);
        memcpy(o + 8, &rng, 8);
        rec_out(o, 16 + n * 4, 0);
        uint64_t idx = ref_sample(x, pr, n, temp, topp, &rng);
        if (!(pr[idx] > 0)) { fprintf(stderr, "exact_gen: sample_ends %d picked a probability of 0\n", c); exit(1); }
        memcpy(expbuf, &idx, 8); memcpy(expbuf + 8, &rng, 8); memcpy(expbuf + 16, pr, n * 4);
        char lb[128];
        snprintf(lb, sizeof lb, "sample ends %s #%d n=%zu k=%llu topp=%g", what, c, n, (unsigned long long)k, topp);
        rec_end(lb);
    }
}

/* temperatures so small that logit / temp is not finite: the greedy token */
static void sample_cold(void)
{
    static const float temps[] = {1e-37f, 1e-38f, 1e-39f, 1e-45f};
    float x[40], pr[40];
    seed(907);
    for (int c = 0; c < 24; c++) {
        size_t n = c % 6 == 5 ? 7 : 33;
        float temp = temps[c / 6];
        for (size_t i = 0; i < n; i++) x[i] = gauss() * 6.0f;
        if (c % 6 == 1) for (size_t i = 0; i < n; i++) x[i] = -fabsf(x[i]) - 20.0f;       /* all below 0 */
        if (c % 6 == 2) for (size_t i = 0; i < n; i++) x[i] = i == 11 ? 0.0f : -fabsf(x[i]); /* the largest is 0 */
        if (c % 6 == 3) { x[9] = x[20] = 40.0f; }                                          /* a tie */
        if (c % 6 == 4) { x[0] = 1.0f; x[1] = 30.0f; x[2] = 0.0f; x[32] = -2.0f; x[5] = -ref_f32(0x7F800000u); }
        uint64_t rng = rng_for(c & 1 ? (1u << 24) - 1 : rnd_below(1u << 24));
        float topp = c % 2 ? 1.0f : 0.95f;
        rec_begin(EXC_SAMPLE);
        arg(0, rec_add(x, n * 4)); arg(1, n); arg(2, ref_bits32(temp)); arg(3, ref_bits32(topp));
        uint8_t o[16 + sizeof x];
        memset(o, 0xA5, sizeof o);
        memcpy(o + 8, &rng, 8);
        rec_out(o, 16 + n * 4, 0);
        uint64_t idx = ref_sample(x, pr, n, temp, topp, &rng);
        for (size_t i = 0; i < n; i++) if (!isfinite(pr[i])) { fprintf(stderr, "exact_gen: sample_cold %d\n", c); exit(1); }
        if (idx != ref_argmax(x, n)) { fprintf(stderr, "exact_gen: sample_cold %d is not greedy\n", c); exit(1); }
        memcpy(expbuf, &idx, 8); memcpy(expbuf + 8, &rng, 8); memcpy(expbuf + 16, pr, n * 4);
        char lb[128];
        snprintf(lb, sizeof lb, "sample cold #%d n=%zu temp=%g topp=%g", c, n, temp, topp);
        rec_end(lb);
    }
}

static void g_argmax_sample(void)
{
    static const size_t ns[] = {1, 5, 8, 9, 16, 17, 100, 151936};
    uint64_t s = 800;
    char lb[96];
    for (size_t i = 0; i < sizeof ns / sizeof *ns; i++)
        for (int xs = 0; xs < 4; xs++) {
            size_t n = ns[i];
            float *x = malloc(n * 4), *pr = malloc(n * 4);
            seed(s++);
            make_x(x, n, 0);
            if (xs == 1) for (size_t j = 0; j < n; j++) x[j] = (float)(int)rnd_below(4);  /* many ties */
            if (xs == 2) { for (size_t j = 0; j < n; j++) x[j] = -1.0f; x[n - 1] = 0.0f; if (n > 3) x[n / 2] = -0.0f; }
            if (xs == 3) for (size_t j = 0; j < n; j++) x[j] = x[j] * 4.0f;
            rec_begin(EXC_ARGMAX);
            arg(0, rec_add(x, n * 4)); arg(1, n);
            rec_out(NULL, 8, 0xA5);
            uint64_t a = ref_argmax(x, n);
            memcpy(expbuf, &a, 8);
            snprintf(lb, sizeof lb, "argmax n=%zu x%d", n, xs);
            rec_end(lb);
            if (n > 4096 && xs) { free(x); free(pr); continue; }
            static const float temps[] = {0.8f, 1.0f, 0.3f, 1.7f};
            static const float topps[] = {1.0f, 0.95f, 0.9f, 0.5f};
            for (int t = 0; t < 2; t++) {
                float temp = temps[(xs + t) % 4], topp = topps[(xs + 2 * t) % 4];
                uint64_t rng = rnd() | 1;
                rec_begin(EXC_SAMPLE);
                arg(0, rec_add(x, n * 4)); arg(1, n); arg(2, ref_bits32(temp)); arg(3, ref_bits32(topp));
                uint8_t *o = malloc(16 + n * 4);
                memset(o, 0xA5, 16 + n * 4);
                memcpy(o + 8, &rng, 8);
                rec_out(o, 16 + n * 4, 0);
                uint64_t idx = ref_sample(x, pr, n, temp, topp, &rng);
                memcpy(expbuf, &idx, 8); memcpy(expbuf + 8, &rng, 8); memcpy(expbuf + 16, pr, n * 4);
                snprintf(lb, sizeof lb, "sample n=%zu x%d temp=%g topp=%g", n, xs, temp, topp);
                rec_end(lb);
                free(o);
            }
            free(x); free(pr);
        }
}

static void g_transc(void)
{
    char lb[96];
    seed(77);
    for (int i = 0; i < 64; i++) {
        float x[8];
        for (int l = 0; l < 8; l++) {
            uint32_t k = rnd_below(8);
            x[l] = k == 0 ? (unif() - 1.0f) * 120.0f : k == 1 ? -44.36f - unif() * 0.003f : k == 2 ? 88.3f + unif() : k == 3 ? gauss() * 1e-6f :
                   k == 4 ? -(float)rnd_below(200) : gauss() * 8.0f;
        }
        if (i == 0) { x[0] = -44.3614158630371f; x[1] = 88.3762626647949f; x[2] = 0.0f; x[3] = -0.0f; x[4] = -1e30f; x[5] = 1e30f; x[6] = -44.3614196777344f; x[7] = -87.0f; }
        rec_begin(EXC_EXPF);
        arg(0, rec_add(x, 32));
        rec_out(NULL, 32, 0xA5);
        for (int l = 0; l < 8; l++) { float e = ref_expf(x[l]); memcpy(expbuf + 4 * l, &e, 4); }
        snprintf(lb, sizeof lb, "expf #%d", i);
        rec_end(lb);
    }
    for (int i = 0; i < 64; i++) {
        double a = (double)gauss() * (double)pow2f((int)rnd_below(40) - 10);
        if (i < 4) a = (double)(i * 40000) * 0.0001;
        rec_begin(EXC_SINCOS); arg(0, ref_bits64(a));
        rec_out(NULL, 16, 0xA5);
        double sc[2]; ref_sincos(a, sc, sc + 1); memcpy(expbuf, sc, 16);
        snprintf(lb, sizeof lb, "sincos #%d", i); rec_end(lb);
        double p = (double)unif() * (double)pow2f((int)rnd_below(60) - 20) + 1e-300;
        rec_begin(EXC_LOG64); arg(0, ref_bits64(p));
        rec_out(NULL, 8, 0xA5);
        double l = ref_log(p); memcpy(expbuf, &l, 8);
        snprintf(lb, sizeof lb, "log64 #%d", i); rec_end(lb);
        double e = (double)gauss() * 30.0;
        rec_begin(EXC_EXP64); arg(0, ref_bits64(e));
        rec_out(NULL, 8, 0xA5);
        double ee = ref_exp(e); memcpy(expbuf, &ee, 8);
        snprintf(lb, sizeof lb, "exp64 #%d", i); rec_end(lb);
    }
}

/* Gated DeltaNet (Qwen3.5): the conv step, the head step, its decay and
 * write strength, the q / k l2norm and the attention's sigmoid gate */
static void g_deltanet(void)
{
    char lb[96];
    static const size_t ns[] = {8, 64, 768, 6144};
    seed(900);
    for (size_t i = 0; i < 4; i++)
        for (int xs = 0; xs < 3; xs++) {
            size_t n = ns[i];
            float *x = malloc(n * 4), *st = malloc(3 * n * 4), *w = malloc(4 * n * 4), *o = malloc(4 * n * 4);
            make_x(x, n, xs == 2 ? 4 : xs);
            vec_mixed(st, 3 * n, -3, 2);
            vec_mixed(w, 4 * n, -2, 1);
            if (xs == 1) for (size_t j = 0; j < n; j += 7) { st[j] = -st[n + j]; w[j] = w[n + j]; }   /* h0 w0 + h1 w1 = 0 */
            rec_begin(EXC_CONV4);
            arg(0, rec_add(w, 4 * n * 4)); arg(1, n);
            memcpy(o, x, n * 4); memcpy(o + n, st, 3 * n * 4);
            rec_out(o, 4 * n * 4, 0);
            ref_conv4((float *)expbuf, (float *)expbuf + n, w, n);
            snprintf(lb, sizeof lb, "conv4 n=%zu x%d", n, xs);
            rec_end(lb);
            free(x); free(st); free(w); free(o);
        }
    for (int r = 0; r < 24; r++) {
        float *S = malloc(128 * 128 * 4), *q = malloc(512), *k = malloc(512), *v = malloc(512), *o = malloc(128 * 129 * 4);
        vec_mixed(S, 128 * 128, r < 8 ? -8 : -3, r < 8 ? -2 : 3);
        vec_mixed(q, 128, -4, 0); vec_mixed(k, 128, -4, 0); vec_mixed(v, 128, -3, 2);
        if (r % 4 == 3) for (int j = 0; j < 128; j += 5) k[j] = -k[j + 1 < 128 ? j + 1 : 0];
        ref_l2norm(q, 128, 1, (float)(1.0 / sqrt(128.0)));
        ref_l2norm(k, 128, 0, 0.0f);
        float dec = r == 0 ? 1.0f : r == 1 ? 0.0f : unif(), beta = r == 2 ? 1.0f : unif();
        rec_begin(EXC_DN_HEAD);
        arg(0, rec_add(q, 512)); arg(1, rec_add(k, 512)); arg(2, rec_add(v, 512));
        arg(3, ref_bits32(dec)); arg(4, ref_bits32(beta));
        memcpy(o, S, 128 * 128 * 4); memset(o + 128 * 128, 0xA5, 512);
        rec_out(o, 128 * 129 * 4, 0);
        ref_dn_head((float *)expbuf, q, k, v, (float *)expbuf + 128 * 128, dec, beta);
        snprintf(lb, sizeof lb, "dn_head #%d", r);
        rec_end(lb);
        free(S); free(q); free(k); free(v); free(o);
    }
    for (int r = 0; r < 96; r++) {
        float a = gauss() * pow2f((int)rnd_below(8) - 2), dtb = gauss(), nea = -unif() * pow2f((int)rnd_below(6) - 1),
              b = gauss() * pow2f((int)rnd_below(6) - 1);
        if (r == 0) { a = 19.0f; dtb = 1.0f; }                  /* sp = 20: the log form */
        if (r == 1) { a = 20.0f; dtb = 0.5f; }                  /* past 20: sp itself */
        if (r == 2) { a = -60.0f; b = -100.0f; }                /* exp(sp) tiny, beta ~ 0 */
        if (r == 3) { b = 0.0f; nea = -0.0f; }
        if (r >= 88) {                                          /* dec, beta on both sides of 2^-64 */
            a = 20.0f; dtb = 0.5f; nea = -44.3614195558f / 20.5f + (float)(r - 92) * 1e-6f; b = -44.3614195558f + (float)(r - 92) * 1e-5f;
        }
        rec_begin(EXC_DN_GATE);
        arg(0, ref_bits32(a)); arg(1, ref_bits32(dtb)); arg(2, ref_bits32(nea)); arg(3, ref_bits32(b));
        rec_out(NULL, 8, 0xA5);
        float d2[2]; ref_dn_gate(a, dtb, nea, b, d2, d2 + 1); memcpy(expbuf, d2, 8);
        snprintf(lb, sizeof lb, "dn_gate #%d", r);
        rec_end(lb);
    }
    for (int r = 0; r < 32; r++) {
        float x[128];
        make_x(x, 128, r % 7);
        if (r == 7) memset(x, 0, sizeof x);
        int sc = r & 1;
        float al = sc ? (float)(1.0 / sqrt(128.0)) : 0.0f;
        rec_begin(EXC_L2NORM);
        arg(0, 128); arg(1, sc); arg(2, ref_bits32(al));
        rec_out(x, 512, 0);
        ref_l2norm((float *)expbuf, 128, sc, al);
        snprintf(lb, sizeof lb, "l2norm #%d%s", r, sc ? " scaled" : "");
        rec_end(lb);
    }
    static const size_t gs[] = {8, 256, 4096};
    for (size_t i = 0; i < 3; i++)
        for (int xs = 0; xs < 4; xs++) {
            size_t n = gs[i];
            float *g = malloc(n * 4), *d = malloc(n * 4);
            make_x(g, n, xs == 2 ? 4 : xs);
            if (xs == 3) for (size_t j = 0; j < n; j++) g[j] = gauss() * 64.0f;
            if (n > 8) { g[1] = -0.0f; g[2] = 0.0f; }
            vec_mixed(d, n, -3, 2);
            rec_begin(EXC_SIGMOID_MUL);
            arg(0, rec_add(g, n * 4)); arg(1, n);
            rec_out(d, n * 4, 0);
            ref_sigmoid_mul((float *)expbuf, g, n);
            snprintf(lb, sizeof lb, "sigmoid_mul n=%zu x%d", n, xs);
            rec_end(lb);
            free(g); free(d);
        }
}

/* a value with few mantissa bits: products of two are often a rounding tie */
static float coarse(int bits, int e)
{
    float f = 1.0f + (float)rnd_below(1u << bits) * pow2f(-bits);
    return (rnd_below(2) ? -f : f) * pow2f(e);
}

/* subnormal operands and results: an accumulator that starts below 2^-126, a
 * subnormal weight, a decay that makes S dec subnormal (Qwen3.5-35B-A3B's layer
 * 0 has one of 1.7e-40). A tiny addend decides the rounding of a tie, so a
 * kernel that flushes it to 0 gives another byte. */
static void g_subnormal(void)
{
    static const uint32_t decs[] = {0x1F800000u, 0x1F800000u, 0x1F812345u, 0x20000000u, 0x24000000u, 0x2C000000u,
                                    0x34000000u, 0x3A000000u, 0x00000000u, 0x3F000000u};
    char lb[96];
    seed(1700);
    for (size_t r = 0; r < sizeof decs / sizeof *decs; r++) {
        float *S = malloc(128 * 128 * 4), q[128], k[128], v[128], *o = malloc(128 * 129 * 4);
        for (int i = 0; i < 128 * 128; i++) S[i] = coarse(12, (int)rnd_below(8) - 6);
        for (int i = 0; i < 128; i++) { q[i] = coarse(12, (int)rnd_below(4) - 6); k[i] = coarse(12, (int)rnd_below(4) - 5); v[i] = coarse(11, (int)rnd_below(4) - 3); }
        if (r % 3 == 0) for (int i = 0; i < 128 * 128; i++) if (rnd_below(4) == 0) S[i] = coarse(12, -60 - (int)rnd_below(12));
        if (r % 3 == 1) for (int i = 0; i < 128 * 128; i++) if (rnd_below(4) == 0) S[i] = ref_f32(rnd_below(2) << 31 | rnd_below(1 + (1u << rnd_below(24))));
        if (r % 3 == 2) for (int i = 0; i < 128; i += 3) { k[i] = i % 2 ? 0.0f : k[i] * pow2f(-110); q[i] = i % 2 ? q[i] : ref_f32(rnd_below(0x800000u)); }
        if (r % 4 == 3) for (int i = 0; i < 128; i += 5) v[i] = i % 2 ? 0.0f : v[i] * pow2f(-118);
        const float dec = ref_f32(decs[r]), beta = r % 2 ? 0.5f : 1.0f;
        rec_begin(EXC_DN_HEAD);
        arg(0, rec_add(q, 512)); arg(1, rec_add(k, 512)); arg(2, rec_add(v, 512));
        arg(3, ref_bits32(dec)); arg(4, ref_bits32(beta));
        memcpy(o, S, 128 * 128 * 4); memset(o + 128 * 128, 0xA5, 512);
        rec_out(o, 128 * 129 * 4, 0);
        ref_dn_head((float *)expbuf, q, k, v, (float *)expbuf + 128 * 128, dec, beta);
        snprintf(lb, sizeof lb, "dn_head decay 0x%08x #%zu", decs[r], r);
        rec_end(lb);
        free(S); free(o);
    }
    for (int r = 0; r < 24; r++) {                      /* d += alpha s: one step of an attention's sum */
        const size_t n = 256;
        float d[256], x[256];
        const float alpha = r % 3 == 0 ? ref_f32(1 + rnd_below(0x7FFFFFu)) : r % 3 == 1 ? coarse(12, -(int)rnd_below(30)) : coarse(12, -100 - (int)rnd_below(26));
        for (size_t i = 0; i < n; i++) {
            x[i] = coarse(12, (int)rnd_below(8) - 6);
            d[i] = i % 4 == 0 ? 0.0f : i % 4 == 1 ? ref_f32(rnd_below(2) << 31 | rnd_below(0x800000u)) : coarse(23, i % 4 == 2 ? -110 - (int)rnd_below(16) : -(int)rnd_below(12));
        }
        rec_begin(EXC_SAXPY);
        arg(0, rec_add(x, n * 4)); arg(1, n); arg(2, ref_bits32(alpha));
        rec_out(d, n * 4, 0);
        ref_saxpy((float *)expbuf, x, n, alpha);
        snprintf(lb, sizeof lb, "saxpy alpha %g #%d", alpha, r);
        rec_end(lb);
    }
    /* each accumulator's first terms tiny, then products that end in a tie */
    static const size_t ns[] = {128, 256, 1024, 2560};
    for (int r = 0; r < 48; r++) {
        const size_t n = ns[r % 4];
        float *a = malloc(n * 4), *b = malloc(n * 4);
        for (size_t i = 0; i < n; i++) {
            const int tiny = i < 32 || (r % 8 >= 4 && rnd_below(8) == 0), e = r % 3 == 0 ? -72 : r % 3 == 1 ? -64 : -45;
            a[i] = tiny ? coarse(12, e - (int)rnd_below(6)) : coarse(12, (int)rnd_below(6) - 6);
            b[i] = tiny ? coarse(12, e - (int)rnd_below(6)) : coarse(12, (int)rnd_below(6) - 6);
        }
        if (r % 6 == 5) for (size_t i = 32; i < n; i++) a[i] = 0.0f;       /* the sum itself */
        if (r < 24) {
            rec_begin(EXC_DOT);
            arg(0, rec_add(a, n * 4)); arg(1, rec_add(b, n * 4)); arg(2, n);
            rec_out(NULL, 4, 0xA5);
            float d = ref_dot_f32(a, b, n); memcpy(expbuf, &d, 4);
            snprintf(lb, sizeof lb, "dot from tiny n=%zu #%d", n, r);
        } else if (r < 36) {
            rec_begin(EXC_RMSNORM);
            arg(0, rec_add(a, n * 4)); arg(1, rec_add(b, n * 4)); arg(2, n); arg(3, ref_bits32(1e-6f));
            rec_out(NULL, n * 4, 0xA5);
            ref_rmsnorm((float *)expbuf, a, b, n, 1e-6f);
            snprintf(lb, sizeof lb, "rmsnorm from tiny n=%zu #%d", n, r);
        } else if (r < 42) {
            const float al = (float)(1.0 / sqrt(128.0));
            rec_begin(EXC_L2NORM);
            arg(0, 128); arg(1, r & 1); arg(2, ref_bits32(al));
            rec_out(a, 512, 0);
            memcpy(expbuf, a, 512);
            ref_l2norm((float *)expbuf, 128, r & 1, al);
            snprintf(lb, sizeof lb, "l2norm from tiny #%d", r);
        } else {
            float *st = malloc(4 * n * 4), *w = malloc(4 * n * 4);
            memcpy(st, a, n * 4);
            for (size_t i = n; i < 4 * n; i++) st[i] = coarse(12, i % 5 == 0 ? -4 : i % 5 == 1 ? -130 + 7 : -60 - (int)rnd_below(10));
            for (size_t i = 0; i < 4 * n; i++) w[i] = coarse(12, i % 3 ? -3 : -66);
            rec_begin(EXC_CONV4);
            arg(0, rec_add(w, 4 * n * 4)); arg(1, n);
            rec_out(st, 4 * n * 4, 0);
            memcpy(expbuf, st, 4 * n * 4);
            ref_conv4((float *)expbuf, (float *)expbuf + n, w, n);
            snprintf(lb, sizeof lb, "conv4 from tiny n=%zu #%d", n, r);
            free(st); free(w);
        }
        rec_end(lb);
        free(a); free(b);
    }
}

/* What was wrong in tie-exact/0.1 up to v0.8.5 (docs/EXACT.md, "Corrections to 0.1") */
static void g_corrections(void)
{
    char lb[96];
    sample_ends();
    sample_cold();
    /* the ends of exp's range: subnormal results, 0, k = 1024, +inf */
    static const double ends[] = {-707.9, -708.3964185322641, -708.4, -709.5, -720.0, -743.7, -744.9, -745.1332191019411, -745.13321910194122,
                                  -746.0, -800.0, -1400.0, -1e5, -1e300, 709.0, 709.4, 709.782712893384, 709.78271289338409, 710.0, 1000.0, 1e19, 1e300};
    for (size_t i = 0; i < sizeof ends / sizeof *ends; i++) {
        rec_begin(EXC_EXP64); arg(0, ref_bits64(ends[i]));
        rec_out(NULL, 8, 0xA5);
        double ee = ref_exp(ends[i]); memcpy(expbuf, &ee, 8);
        snprintf(lb, sizeof lb, "exp64 end %.17g", ends[i]); rec_end(lb);
    }
    /* the decay and the write strength past those ends */
    static const float past[] = {-700, -709, -712, -745, -746, -760, -1100, -1500, -2900, -40000, -1e30f, 709, 712, 1500, 1e30f};
    for (size_t r = 0; r < sizeof past / sizeof *past; r++) {
        float a = 20.0f, dtb = 0.5f, nea = past[r] / 20.5f, b = past[r];
        rec_begin(EXC_DN_GATE);
        arg(0, ref_bits32(a)); arg(1, ref_bits32(dtb)); arg(2, ref_bits32(nea)); arg(3, ref_bits32(b));
        rec_out(NULL, 8, 0xA5);
        float d2[2]; ref_dn_gate(a, dtb, nea, b, d2, d2 + 1); memcpy(expbuf, d2, 8);
        snprintf(lb, sizeof lb, "dn_gate end %g", past[r]);
        rec_end(lb);
    }
}

int main(int argc, char **argv)
{
    if (argc != 2) { fprintf(stderr, "usage: exact_gen <outdir>\n"); return 2; }
    snprintf(gdir, sizeof gdir, "%s", argv[1]);
    struct { const char *name; void (*fn)(void); } G[] = {
        {"quant", g_quant}, {"dequant", g_dequant}, {"rmsnorm", g_rmsnorm}, {"rope", g_rope},
        {"softmax", g_softmax}, {"elem", g_elem}, {"argmax_sample", g_argmax_sample},
        {"transc", g_transc}, {"quant_tiny", g_quant_tiny}, {"edge_q8_m128", g_edge_q8},
        {"edge_overflow", g_edge_overflow}, {"deltanet", g_deltanet},
    };
    for (size_t i = 0; i < sizeof G / sizeof *G; i++) { group_begin(G[i].name); G[i].fn(); group_end(); }
    static const int wts[] = {REF_Q8_0, REF_Q8_0_F32, REF_Q4_0, REF_Q4_K, REF_Q6_K};
    for (int w = 0; w < 5; w++) {
        char nm[64];
        snprintf(nm, sizeof nm, "mv_%s", wname(wts[w])); group_begin(nm); g_matvec(wts[w]); group_end();
        if (wts[w] == REF_Q8_0_F32) continue;
        /* a model with Q4 matrices reads its chunks as q8b_pf_q4 sets up
         * (the Q4 type: Q4_0 1, Q4_K 2; --exact-q6 files are Q4_K_M) */
        int q4m = wts[w] == REF_Q4_0 ? 1 : wts[w] == REF_Q8_0 ? 0 : 2;
        snprintf(nm, sizeof nm, "mm_%s", wname(wts[w])); group_begin(nm); g_batch_q(wts[w], q4m); group_end();
        if (wts[w] == REF_Q8_0) { group_begin("mm_q8_0_q4model"); g_batch_q(REF_Q8_0, 2); group_end(); }
    }
    group_begin("subnormal"); g_subnormal(); group_end();
    group_begin("corrections"); g_corrections(); group_end();
    fprintf(stderr, "exact_gen: %llu records in %s\n", (unsigned long long)nrec, gdir);
    return 0;
}
