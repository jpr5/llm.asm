// kx_metal.m -- the golden suite's driver for the Apple GPU (tests/exact/exc_proto.h):
// records from stdin through the kernels of gpu/metal/kernels_exact.metal, each
// record's output region to stdout. macOS; tests/exact/metal.sh builds and runs it.
//   kx_metal LIB [skips-file]      LIB: the metallib of kx_metal.metal and kernels.metal
// A record no kernel can take (an op, weight type or shape the engine has none for) is
// passed through as it came and its number goes to the skips file: run_exact.py --skips.
// EXC_SELECT a0: 0 the engine's choice of kernel; 1 one token's products by the
// simdgroup-a-row kernels (kx_mv_*); 2 every product by the 8-token tiles (kx_mm_*).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../exc_proto.h"

typedef uint64_t u64; typedef uint32_t u32; typedef uint8_t u8;
enum { WT_Q8_0 = 8, WT_Q4_K = 12, WT_Q6_K = 14 };               // GGUF's, the kernels'
typedef struct { u64 w, x, y; u32 M, K, ldw, flags; u64 w1, w2; u32 b1, b2, B, ldx, ldy, p0, p1, p2; } Xmv;
typedef struct { u64 x, y; u32 K, B, ldx, ldy; } Xq;
typedef struct { u64 w, ids, y; u32 dim, ldw, type, ldy; } Xe;
typedef struct { u64 x, y, w, z; u32 B, K, hc, ldx, ldy, ldz, M, flags; float eps; u32 row0, p0, p1; } Xh;
typedef struct { u64 x, q, k, v, w, st; u32 B, C, kd, nqk, ldx, ldq, ldk, ldv; float eps; u32 sp, p0, p1; } X35c;
typedef struct { u64 q, k, v, al, be, o, st, alog, dtb; u32 B, H, nqk, ldq, ldk, ldv, lda, ldb, ldo, sp, flags, p1; } X35d;
typedef struct { u64 x, part; u32 n, pad; } Am1;
typedef struct { u64 x, tok, outs; u32 n, step; } Am;
typedef struct { u64 a, b, c, y; u32 n, m; float p, q; } Kt;

static id<MTLDevice> dev;
static id<MTLLibrary> lib;
static id<MTLCommandQueue> queue;
static NSMutableDictionary *psos;
static id<MTLBuffer> Wb, Ab;
static u8 *W, *A;
static size_t capW, capA, topA;

static void die(const char *m) { fprintf(stderr, "kx_metal: %s\n", m); exit(2); }
static void room(size_t w, size_t a)
{
    if (w > capW) { capW = w * 2; Wb = [dev newBufferWithLength:capW options:MTLResourceStorageModeShared]; W = Wb.contents; }
    if (a > capA) { capA = a * 2; Ab = [dev newBufferWithLength:capA options:MTLResourceStorageModeShared]; A = Ab.contents; }
    topA = 0;
}
static u64 put(const void *p, size_t n)                         // n bytes into the arena, at a 64-byte boundary
{
    u64 o = topA;
    if (o + n + 256 > capA) die("arena too small");
    if (p) memcpy(A + o, p, n); else memset(A + o, 0, n);
    topA = (o + n + 63) & ~(size_t)63;
    return o;
}
static id<MTLComputePipelineState> pso(const char *name)
{
    NSString *k = @(name);
    id<MTLComputePipelineState> p = psos[k];
    if (!p) {
        NSError *e = nil;
        id<MTLFunction> f = [lib newFunctionWithName:k];
        if (!f) die(name);
        p = [dev newComputePipelineStateWithFunction:f error:&e];
        if (!p) die(e.localizedDescription.UTF8String);
        psos[k] = p;
    }
    return p;
}
static void run(const char *name, const void *args, size_t n, u32 gx, u32 gy, u32 threads)
{
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:pso(name)];
    [e setBuffer:Wb offset:0 atIndex:0];
    [e setBuffer:Ab offset:0 atIndex:1];
    [e setBytes:args length:n atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) die(cb.error.localizedDescription.UTF8String ?: name);
}
#define RUN(name, a, gx, gy, thr) run(name, &(a), sizeof(a), (u32)(gx), (u32)(gy), thr)

// the engine's rows (docs/EXACT.md "Matrix-vector products") as GGUF blocks, which the
// kernels read; bytes a row, or 0 for a type they do not have
static size_t gguf_rows(u64 wt, const u8 *w, size_t K, size_t rows, size_t stride, u8 *o)
{
    if (wt == 0) {                                              // Q8_0 { fp16, 32 codes }
        const size_t rb = K / 32 * 34;
        for (size_t r = 0; o && r < rows; r++)
            for (size_t b = 0; b < K / 32; b++) {
                u8 *d = o + r * rb + b * 34;
                memcpy(d, w + r * stride + K + 2 * b, 2);
                memcpy(d + 2, w + r * stride + 32 * b, 32);
            }
        return rb;
    }
    if (wt == 2 && K % 256 == 0) {                              // Q4_K { d, dmin, scales[12], codes[128] }
        const size_t rb = K / 256 * 144;
        for (size_t r = 0; o && r < rows; r++)
            for (size_t s = 0; s < K / 256; s++) {
                const u8 *h = w + r * stride + K / 2 + 16 * s;
                u8 *d = o + r * rb + 144 * s, *q = d + 4;
                u32 hi;
                memcpy(&hi, h + 12, 4);
                u8 sc[8], mn[8];
                for (int j = 0; j < 8; j++) {
                    sc[j] = (h[4 + j] & 15) | ((hi >> (2 * j)) & 3) << 4;
                    mn[j] = (h[4 + j] >> 4) | ((hi >> (16 + 2 * j)) & 3) << 4;
                }
                memcpy(d, h, 4);
                for (int j = 0; j < 4; j++) {
                    q[j] = sc[j] | (sc[4 + j] >> 4) << 6;
                    q[4 + j] = mn[j] | (mn[4 + j] >> 4) << 6;
                    q[8 + j] = (sc[4 + j] & 15) | (mn[4 + j] & 15) << 4;
                }
                memcpy(d + 16, w + r * stride + 128 * s, 128);
            }
        return rb;
    }
    if (wt == 3 && K % 256 == 0) {                              // Q6_K: as they are
        if (o) memcpy(o, w, rows * stride);
        return K / 256 * 210;
    }
    return 0;
}
static size_t row_stride(u64 wt, size_t K) { return wt == 0 ? K + K / 16 : wt == 2 ? K / 2 + K / 16 : K / 256 * 210; }

static int sel;
// out[t][r0 .. r1) = W x[t], the activations quantized by kx_quant
static int product(const u8 *rec, const int64_t *a, u8 *out, size_t N)
{
    const u64 wt = a[0];
    const size_t K = a[3], r0 = a[4], r1 = a[5], M = a[6], rows = r1 - r0, st = row_stride(wt, K);
    const size_t rb = gguf_rows(wt, 0, K, 0, 0, 0);
    if (!rb || K % 32 || !rows) return !rows && rb;
    room(rows * rb + 64, N * K * 4 * 3 + N * M * 4 + 4096);
    gguf_rows(wt, rec + a[1] + r0 * st, K, rows, st, W);
    Xq q = {put(rec + a[2], N * K * 4), put(0, N * K * 4), (u32)K, (u32)N, (u32)K, (u32)K * 4};
    RUN("kx_quant", q, N, 1, 256);
    const u64 y = put(out, N * M * 4);
    Xmv m = {.w = 0, .x = q.y, .y = y + r0 * 4, .M = (u32)rows, .K = (u32)K, .ldw = (u32)rb, .b1 = (u32)rows, .b2 = (u32)rows,
             .B = (u32)N, .ldx = (u32)K * 4, .ldy = (u32)M};
    const char *t = wt == 0 ? "q80" : wt == 2 ? "q4k" : "q6k";
    char name[16];
    if (sel == 2 || (N > 1 && wt == 3)) {                       // tiles of 8 tokens, 16 rows a group
        snprintf(name, sizeof name, "kx_mm_%s", t);
        RUN(name, m, (rows + 15) / 16, (N + 7) / 8, 64);
    } else if (N > 1) {                                         // the tensor units: 64 x 64
        snprintf(name, sizeof name, "kx_t_%s", t);
        RUN(name, m, (N + 63) / 64, (rows + 63) / 64, 256);
    } else if (sel == 0 && wt != 0) {
        snprintf(name, sizeof name, "kx_g_%s", t);
        RUN(name, m, (rows + 15) / 16, 1, 128);
    } else {
        snprintf(name, sizeof name, "kx_mv_%s", t);
        RUN(name, m, (rows + 3) / 4, 1, 128);
    }
    memcpy(out, A + y, N * M * 4);
    return 1;
}
static float f32(int64_t bits) { u32 u = (u32)bits; float f; memcpy(&f, &u, 4); return f; }

// 0: no kernel for this record
static int record(const u8 *rec, u8 *out, size_t len)
{
    u64 op;
    int64_t a[12];
    memcpy(&op, rec, 8);
    memcpy(a, rec + 32, sizeof a);
    switch (op) {
    case EXC_SELECT: { sel = (int)a[0]; int64_t z = 0; memcpy(out, &z, 8); return 1; }
    case EXC_QUANT: {
        const size_t K = a[1];
        room(64, K * 8 + 4096);
        Xq q = {put(rec + a[0], K * 4), put(0, K * 4), (u32)K, 1, (u32)K, (u32)K * 4};
        RUN("kx_quant", q, 1, 1, 256);
        memcpy(out, A + q.y, K + K / 4);
        return 1;
    }
    case EXC_MATVEC: return product(rec, a, out, 1);
    case EXC_BATCH: return product(rec, a, out, a[7]);
    case EXC_DEQUANT: {
        const size_t K = a[2];
        if (a[0] != 0) return 0;
        room(K / 32 * 34 + 64, K * 4 + 4096);
        gguf_rows(0, rec + a[1], K, 1, 0, W);
        const u32 id = 0;
        Xe e = {0, put(&id, 4), put(0, K * 4), (u32)K, (u32)(K / 32 * 34), WT_Q8_0, (u32)K};
        RUN("kx_embed", e, 1, 1, 256);
        memcpy(out, A + e.y, K * 4);
        return 1;
    }
    case EXC_RMSNORM: {
        const size_t n = a[2];
        room(n * 4 + 64, n * 8 + 4096);
        memcpy(W, rec + a[1], n * 4);
        Xh h = {.x = put(rec + a[0], n * 4), .y = put(0, n * 4), .B = 1, .K = (u32)n, .hc = 1, .ldx = (u32)n, .ldy = (u32)n, .eps = f32(a[3])};
        RUN("xh_pre", h, 1, 1, 256);
        memcpy(out, A + h.y, n * 4);
        return 1;
    }
    case EXC_ROPE_APPLY: {
        if (a[3] != 128) return 0;
        room(64, len + 4096);
        Kt k = {.a = put(rec + a[0], 256), .b = put(rec + a[1], 256), .y = put(out, len)};
        RUN("kt_rope128", k, a[2], 1, 32);
        memcpy(out, A + k.y, len);
        return 1;
    }
    case EXC_SILU_MUL: case EXC_SIGMOID_MUL: case EXC_SAXPY: {
        const size_t n = a[1];
        room(64, n * 8 + 4096);
        Kt k = {.a = put(rec + a[0], n * 4), .y = put(out, n * 4), .n = (u32)n, .p = op == EXC_SAXPY ? f32(a[2]) : 0};
        RUN(op == EXC_SILU_MUL ? "kt_silu" : op == EXC_SAXPY ? "kt_saxpy" : "kt_sigmoid", k, (n + 255) / 256, 1, 256);
        memcpy(out, A + k.y, n * 4);
        return 1;
    }
    case EXC_DOT: {
        const size_t n = a[2];
        room(64, n * 8 + 4096);
        Kt k = {.a = put(rec + a[0], n * 4), .b = put(rec + a[1], n * 4), .y = put(0, 4), .n = (u32)n};
        RUN("kt_dot", k, 1, 1, 32);
        memcpy(out, A + k.y, 4);
        return 1;
    }
    case EXC_ARGMAX: {
        const size_t n = a[1], g = (n + 2047) / 2048;
        room(64, n * 4 + g * 8 + 4096);
        Am1 p = {put(rec + a[0], n * 4), put(0, g * 8), (u32)n, 0};
        RUN("k_argmax1", p, g, 1, 256);
        Am q = {p.part, put(0, 64), put(0, 64), (u32)g, 0};
        RUN("k_argmax", q, 1, 1, 256);
        u64 r = *(u32 *)(A + q.tok);
        memcpy(out, &r, 8);
        return 1;
    }
    case EXC_EXPF: case EXC_LOG64: case EXC_EXP64: {
        room(64, 4096);
        Kt k = {.a = op == EXC_EXPF ? put(rec + a[0], 32) : put(&a[0], 8), .y = put(0, 64), .n = op == EXC_EXPF ? 8 : 1};
        RUN(op == EXC_EXPF ? "kt_expf" : op == EXC_LOG64 ? "kt_log64" : "kt_exp64", k, 1, 1, 32);
        memcpy(out, A + k.y, op == EXC_EXPF ? 32 : 8);
        return 1;
    }
    case EXC_DN_HEAD: {
        room(64, 65536 + 8192);
        X35d d = {.q = put(rec + a[0], 512), .k = put(rec + a[1], 512), .v = put(rec + a[2], 512), .al = put(&a[3], 4), .be = put(&a[4], 4),
                  .o = put(0, 512), .st = put(out, 65536), .B = 1, .H = 1, .nqk = 1, .ldq = 128, .ldk = 128, .ldv = 128, .lda = 1, .ldb = 1,
                  .ldo = 128, .sp = 1, .flags = 1};
        RUN("x35_delta", d, 1, 1, 128);
        memcpy(out, A + d.st, 65536);
        memcpy(out + 65536, A + d.o, 512);
        return 1;
    }
    case EXC_DN_GATE: {
        room(64, 4096);
        memcpy(W, &a[1], 4);
        memcpy(W + 4, &a[2], 4);
        X35d d = {.al = put(&a[0], 4), .be = put(&a[3], 4), .dtb = 0, .alog = 4, .B = 1, .H = 1, .nqk = 1, .lda = 1, .ldb = 1, .flags = 1};
        RUN("x35_dngate", d, 1, 1, 32);
        memcpy(out, A + d.al, 4);
        memcpy(out + 4, A + d.be, 4);
        return 1;
    }
    case EXC_L2NORM: {
        if (a[0] != 128 || (a[1] && (u32)a[2] != 0x3db504f3u)) return 0;
        room(64, 4096);
        X35c c = {.B = 1, .kd = 128, .ldq = 128, .ldk = 128, .eps = 1e-6f, .nqk = a[1] ? 1 : 0};
        c.q = c.k = put(out, 512);
        RUN("x35_l2", c, 1, 1, 32);
        memcpy(out, A + c.q, 512);
        return 1;
    }
    }
    return 0;
}

static int rd(void *p, size_t n) { return fread(p, 1, n, stdin) == n; }

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc < 2) die("usage: kx_metal LIB [skips-file]");
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) die("no Metal device");
        NSError *e = nil;
        lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&e];
        if (!lib) die(e.localizedDescription.UTF8String);
        queue = [dev newCommandQueue];
        psos = [NSMutableDictionary new];
        FILE *sk = argc > 2 ? fopen(argv[2], "w") : NULL;
        u64 h[4];
        for (long n = 0; rd(h, sizeof h); n++) {
            u8 *rec = malloc(h[1]);
            memcpy(rec, h, sizeof h);
            if (!rd(rec + sizeof h, h[1] - sizeof h)) die("short record");
            @autoreleasepool {
                u8 *out = malloc(h[3] + 64);
                memcpy(out, rec + h[2], h[3]);
                if (!record(rec, out, h[3])) {
                    if (!sk) die("a record without a kernel, and no skips file");
                    fprintf(sk, "%ld\n", n);
                }
                fwrite(out, 1, h[3], stdout);
                free(out);
            }
            free(rec);
        }
        if (sk) fclose(sk);
    }
    return 0;
}
