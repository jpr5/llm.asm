// sf32_test.cc -- gpu/metal/sf32.h against the host's binary32 (fmaf, *, +, /):
//   c++ -O2 -ffp-contract=off -Igpu/metal tests/exact/gpu/sf32_test.cc -o t && ./t [millions]
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define thread
#include "sf32.h"
static uint bits(float f) { uint u; memcpy(&u, &f, 4); return u; }
static float flt(uint u) { float f; memcpy(&f, &u, 4); return f; }
static uint64_t s = 0x9E3779B97F4A7C15ull;
static uint64_t rnd() { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; return s * 0x2545F4914F6CDD1Dull; }
// finite values: any bits, few mantissa bits (ties), near and below the smallest normal, exponents near `e`
static uint value(int e) {
    const uint64_t r = rnd();
    uint sign = uint(r >> 63) << 31, m = uint(r) & 0x7FFFFFu;
    int x = int((r >> 24) & 0xFF);
    switch ((r >> 40) & 7) {
    case 0: x = 0; break;
    case 1: x = 0; m >>= (r >> 48) % 23; break;
    case 2: x = 1 + ((r >> 48) & 3); break;
    case 3: m &= ~0u << ((r >> 48) % 24); break;
    case 4: case 5: x = e + int((r >> 48) & 63) - 32; m &= ~0u << ((r >> 56) % 24); break;
    case 6: x = e + int((r >> 48) & 63) - 32; break;
    }
    if (x < 0) x = 0;
    if (x > 254) x = 254;
    return sign | uint(x) << 23 | (m & 0x7FFFFFu);
}
int main(int argc, char **argv) {
    const long n = (argc > 1 ? atol(argv[1]) : 20) * 1000000;
    long bad = 0, sub = 0;
    for (long i = 0; i < n; i++) {
        const uint a = value(127), b = value(127 - int((a >> 23) & 0xFF) + 20);
        const uint c = value(int((a >> 23) & 0xFF) + int((b >> 23) & 0xFF) - 127);
        const float x = flt(a), y = flt(b), z = flt(c);
        const uint want[4] = {bits(fmaf(x, y, z)), bits(x * y), bits(x + z), bits(x / y)};
        const uint got[4] = {sf32_fma(a, b, c), sf32_mul(a, b), sf32_add(a, c), sf32_zero(b) ? want[3] : sf32_div(a, b)};
        for (int k = 0; k < 4; k++) {
            sub += sf32_sub(want[k]);
            if (want[k] != got[k] && bad++ < 10)
                printf("%s %08x %08x %08x: %08x, want %08x\n", k == 0 ? "fma" : k == 1 ? "mul" : k == 2 ? "add" : "div", a, b, c, got[k], want[k]);
        }
    }
    printf("sf32: %ld x fma, mul, add, div (%ld subnormal results), %ld wrong\n", n, sub, bad);
    return bad != 0;
}
