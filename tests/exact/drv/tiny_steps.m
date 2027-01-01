// tiny_steps.m -- exact mode's steps on an Apple GPU, which takes a subnormal number for 0, beside the same steps in
// integers (tests/exact/metal.sh; kt_steps and kt_dots in kx_metal.metal): operands of every size, subnormal ones,
// sums at a rounding tie that a subnormal one decides.
//
//   tiny_steps LIB.metallib MILLIONS
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct { uint64_t a, b, c, y; uint32_t n, m; float p, q; } Kt;
static const char *const NAMES[] = {"xadd", "xmul", "xmul2", "xfma", "xacc", "csilu", "xconv4", "xgelu"};
static uint64_t rs = 88172645463325252u;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 32); }
// a number whose exponent field is near e; every fourth has few bits, so that ties happen
static uint32_t number(uint32_t e, uint32_t spread)
{
    const uint32_t x = e + rnd() % spread, m = rnd() & 0x7FFFFF;
    return (rnd() & 0x80000000u) | ((x > 254 ? 254 : x) << 23) | (rnd() & 3 ? m : m & 0x700001);
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: tiny_steps LIB.metallib MILLIONS\n"); return 2; }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&err];
    id<MTLComputePipelineState> ps[2];
    for (int k = 0; k < 2; k++) {
        id<MTLFunction> f = [lib newFunctionWithName:k ? @"kt_dots" : @"kt_steps"];
        ps[k] = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
        if (!ps[k]) { fprintf(stderr, "tiny_steps: %s: a kernel isn't there\n", argv[1]); return 2; }
    }
    enum { N = 1 << 20, K = 96, ROWS = N / K };
    id<MTLBuffer> A = [dev newBufferWithLength:N * 36ul options:0], W = [dev newBufferWithLength:4096 options:0];
    uint32_t *p = A.contents, *y = p + N * 8ul;
    unsigned long count[9] = {0}, runs = 0;
    const int rounds = atoi(argv[2]);
    for (int r = 0; r < rounds; r++)
        for (int k = 0; k < 2; k++) {
            if (k) {            // rows: one side near a size, the other near another; some of either subnormal
                for (size_t i = 0; i < ROWS; i++) {
                    const uint32_t e = rnd() % 180, f = rnd() % 180, sub = rnd() % 4;
                    for (size_t j = 0; j < K; j++) {
                        p[i * K + j] = sub == 1 || (sub == 2 && j >= 32) ? rnd() & 0x807FFFFF : number(e, 3);
                        p[4 * N + i * K + j] = sub == 3 && j >= 32 ? rnd() & 0x807FFFFF : number(f, 3);
                    }
                }
            } else {
                for (size_t i = 0; i < N; i++) {
                    const uint32_t e = rnd() % 60;
                    for (size_t j = 0; j < 8; j++) p[8 * i + j] = rnd() % 5 == 0 ? rnd() & 0x807FFFFF : number(rnd() % 3 ? e : rnd() % 200, 4);
                }
            }
            const size_t n = k ? ROWS : N;
            const Kt a = {0, N * 16ul, 0, N * 32ul, k ? K : N, 0, 0, 0};
            memset(y, 0xFF, n * 4);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:ps[k]];
            [e setBuffer:W offset:0 atIndex:0];
            [e setBuffer:A offset:0 atIndex:1];
            [e setBytes:&a length:sizeof a atIndex:2];
            [e dispatchThreadgroups:MTLSizeMake(k ? ROWS : N / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(k ? 32 : 256, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { fprintf(stderr, "tiny_steps: the pass didn't run\n"); return 2; }
            for (size_t i = 0; i < n; i++)
                for (int b = 0; b < 8; b++) count[k ? 8 : b] += k ? b == 0 && y[i] != 0 : (y[i] >> b) & 1;
            runs += n;
        }
    int bad = 0;
    for (int b = 0; b < 9; b++) {
        if (count[b]) printf("FAIL %s: %lu differ from the integer steps\n", b == 8 ? "the fold of a dot" : NAMES[b], count[b]);
        bad |= count[b] != 0;
    }
    printf("tiny_steps: %s, %lu lines\n", bad ? "FAILED" : "ok", runs);
    return bad;
}
