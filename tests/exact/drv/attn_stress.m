// attn_stress.m -- the same launch many times (tests/exact/metal.sh): the exact
// kernels whose threads work together must give the same bytes in every run. A driver
// or a missing barrier that lets them get out of step shows here, not in a golden
// record's single small launch.
//
//   attn_stress LIB.metallib RUNS [OTHER.metallib]
//
// x35_attn_f, kx_attn and x35_delta on random inputs, rows whose attention reads 1
// to 4 chunks of 512 cells, decays from ordinary to subnormal. OTHER: its first run
// is the one the others are compared with. Exit status 1 when a run differs.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { uint64_t q, g, kc, vc, o; uint32_t sp, nh, nkv, ctx, B, ldq, ldg, ldo; uint64_t sel; uint32_t ldsel, kp, flags, pad; } X35a;
typedef struct { uint64_t q, k, v, al, be, o, st, alog, dtb; uint32_t B, H, nqk, ldq, ldk, ldv, lda, ldb, ldo, sp, flags, pad1; } X35d;
typedef struct { uint64_t q, kc, vc, o; uint32_t sp, nh, nkv, ctx, ldq, ldo, pad0, pad1; } Xa;
enum { CTX = 2048 };

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static uint64_t rs;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 32); }
static void fill(float *p, size_t n, float scale) { for (size_t i = 0; i < n; i++) p[i] = ((int)(rnd() % 20001) - 10000) * 1e-4f * scale; }

static id<MTLComputePipelineState> pipeline(NSString *path, NSString *fn)
{
    NSError *e = nil;
    id<MTLLibrary> l = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&e];
    id<MTLFunction> f = [l newFunctionWithName:fn];
    id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
    if (!p) { fprintf(stderr, "attn_stress: %s: no %s\n", path.UTF8String, fn.UTF8String); exit(2); }
    return p;
}

// runs of one launch; the output [from, from + n) floats and the in-place part [keep, keep + kn), written back before each
static int stress(NSArray *libs, NSString *fn, const char *what, int runs, id<MTLBuffer> A, const void *args, size_t na, MTLSize grid, int tpt,
                  size_t from, size_t n, size_t keep, size_t kn)
{
    float *p = A.contents, *in = malloc(kn * 4 + 4), *ref = NULL;
    id<MTLBuffer> W = [dev newBufferWithLength:4096 options:0];
    int bad = 0;
    memcpy(in, p + keep, kn * 4);
    for (NSString *lib in libs) {
        id<MTLComputePipelineState> ps = pipeline(lib, fn);
        for (int r = 0; r < (lib == libs.lastObject ? runs : 1); r++) {
            memset(p + from, 0, n * 4);
            memcpy(p + keep, in, kn * 4);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:ps];
            [e setBuffer:W offset:0 atIndex:0];
            [e setBuffer:A offset:0 atIndex:1];
            [e setBytes:args length:na atIndex:2];
            [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(tpt, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (!ref) { ref = malloc((n + kn) * 4); memcpy(ref, p + from, n * 4); memcpy(ref + n, p + keep, kn * 4); }
            else bad += memcmp(ref, p + from, n * 4) || memcmp(ref + n, p + keep, kn * 4);
        }
    }
    printf("%s %-24s %d runs%s", bad ? "FAIL" : "ok  ", what, runs, bad ? "" : "\n");
    if (bad) printf(", %d differ\n", bad);
    free(in); free(ref);
    return bad != 0;
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: attn_stress LIB.metallib RUNS [OTHER.metallib]\n"); return 2; }
    dev = MTLCreateSystemDefaultDevice();
    queue = [dev newCommandQueue];
    NSArray *libs = argc > 3 ? @[ @(argv[3]), @(argv[1]) ] : @[ @(argv[1]) ];
    const int runs = atoi(argv[2]);
    int bad = 0;
    const struct { int B, sp; } at[] = {{1, 100}, {1, 512}, {1, 1500}, {8, 508}, {64, 600}};
    for (int d = 0; d < 2; d++)                         // heads of 256 (Qwen3.5), of 128 (Qwen3)
        for (size_t i = 0; i < sizeof at / sizeof *at; i++) {
            const size_t D = d ? 128 : 256, NH = 4, NK = d ? 1 : 2, B = at[i].B, nq = B * NH * D, kv = NK * CTX * D;
            id<MTLBuffer> A = [dev newBufferWithLength:(nq * 4 + 2 * kv) * 4 options:0];
            float *p = A.contents;
            char what[64];
            rs = 88172645463325252u;
            fill(p, nq * 3 + 2 * kv, 0.7f);
            snprintf(what, sizeof what, "%s %d rows at %d", d ? "kx_attn " : "x35_attn", at[i].B, at[i].sp);
            const uint64_t kc = nq * 3 * 4, vc = kc + kv * 4, o = vc + kv * 4;
            if (d) {
                const Xa a = {0, kc, vc, o, at[i].sp, NH, NK, CTX, NH * D, NH * D * 4, 0, 0};
                bad |= stress(libs, @"kx_attn", what, runs, A, &a, sizeof a, MTLSizeMake(1, B, 1), 512, o / 4, nq, 0, 0);
            } else {
                const X35a a = {0, nq * 4, kc, vc, o, at[i].sp, NH, NK, CTX, B, NH * D, 2 * NH * D, NH * D, 0, 0, 0, 0, 0};
                bad |= stress(libs, @"x35_attn_f", what, runs, A, &a, sizeof a, MTLSizeMake(NH, B, 1), 256, o / 4, nq, 0, 0);
            }
        }
    const float decs[] = {0.7f, 1.7e-40f, 1e-30f, 0.0f};
    for (int i = 0; i < 4; i++) {
        const size_t B = 64, H = 8, NQ = 4, q = 0, k = B * NQ * 128, v = 2 * k, al = v + B * H * 128, be = al + B * H, st = be + B * H, o = st + H * 128 * 128;
        id<MTLBuffer> A = [dev newBufferWithLength:(o + B * H * 128) * 4 options:0];
        float *p = A.contents;
        char what[64];
        rs = 88172645463325252u + i;
        fill(p, o, 0.3f);
        for (size_t j = 0; j < B * H; j++) { p[al + j] = decs[(i + (j % H == 3)) % 4]; p[be + j] = 0.5f; }
        snprintf(what, sizeof what, "x35_delta decay %g", decs[i]);
        const X35d a = {q * 4, k * 4, v * 4, al * 4, be * 4, o * 4, st * 4, 0, 0, B, H, NQ, NQ * 128, NQ * 128, H * 128, H, H, H * 128, 1, 1, 0};
        bad |= stress(libs, @"x35_delta", what, runs, A, &a, sizeof a, MTLSizeMake(H, 1, 1), 128, o, B * H * 128, st, H * 128 * 128);
    }
    return bad;
}
