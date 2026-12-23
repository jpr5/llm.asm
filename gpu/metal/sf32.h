// ============================================================================
// gpu/metal/sf32.h -- IEEE-754 binary32 with its subnormals, in integer
// arithmetic, for the steps of exact mode where an Apple GPU would flush one
// (docs/METAL.md "Exact mode"): the hardware takes a subnormal operand as 0
// and gives 0 for a subnormal result, in every float operation, and no
// compiler option changes that. Values are bit patterns (uint). Each routine
// rounds once, ties to even. Finite values only: exact mode's domain.
// The same source builds for the host (tests/exact/gpu/sf32_test.cc).
// ============================================================================
#ifndef TIE_SF32_H
#define TIE_SF32_H

// always inlined: see INLINE in kernels_exact.metal
#define SF32_FN static inline __attribute__((always_inline))

#ifndef __METAL_VERSION__
#include <stdint.h>
typedef uint64_t sf_u64;
typedef uint32_t uint;
SF32_FN int sf_lz(sf_u64 a) { return __builtin_clzll(a); }
#else
typedef ulong sf_u64;
SF32_FN int sf_lz(sf_u64 a) { return int(clz(a)); }
#endif

SF32_FN bool sf32_zero(uint a) { return (a << 1) == 0u; }
// a subnormal: not zero, no exponent
SF32_FN bool sf32_sub(uint a) { return (a << 1) - 1u < 0x00FFFFFFu; }

// value = (24-bit integer) * 2^(e - 150)
SF32_FN uint sf32_unpack(uint a, thread int &e) {
    const int x = int((a >> 23) & 0xFFu);
    e = x ? x : 1;
    return x ? ((a & 0x7FFFFFu) | 0x800000u) : (a & 0x7FFFFFu);
}
// m * 2^e (m not 0, its lowest bit sticky), rounded
SF32_FN uint sf32_round(uint sign, sf_u64 m, int e) {
    const int z = sf_lz(m) - 1;                         // the leading one to bit 62
    if (z >= 0) m <<= z; else m = (m >> 1) | (m & 1);
    e -= z;
    int x = e + 62 + 127, d = 39;                       // biased exponent; bits below the 24
    if (x < 1) { d += 1 - x; x = 0; }
    if (d > 63) return sign;
    const sf_u64 r = m & (((sf_u64)1 << d) - 1), h = (sf_u64)1 << (d - 1);
    uint q = uint(m >> d);
    if (r > h || (r == h && (q & 1u))) q++;
    if (x == 0) return sign | q;                        // (q = 2^23: the smallest normal)
    const uint o = (uint(x - 1) << 23) + q;             // (a carry goes into the exponent)
    return sign | (o >= 0x7F800000u ? 0x7F800000u : o);
}
SF32_FN uint sf32_fma(uint a, uint b, uint c) {
    int ea, eb, ec;
    const sf_u64 p = (sf_u64)sf32_unpack(a, ea) * sf32_unpack(b, eb);
    const uint mc = sf32_unpack(c, ec);
    const uint sp = (a ^ b) & 0x80000000u, sc = c & 0x80000000u;
    if (p == 0) return mc ? c : (sp & sc);
    if (mc == 0) return sf32_round(sp, p, ea + eb - 300);
    int zp = sf_lz(p) - 2, zc = sf_lz((sf_u64)mc) - 2;  // the leading ones to bit 61
    sf_u64 x = p << zp, y = (sf_u64)mc << zc;
    int ex = ea + eb - 300 - zp, ey = ec - 150 - zc;
    uint sx = sp, sy = sc;
    if (ex < ey || (ex == ey && x < y)) {               // x: the larger
        const sf_u64 t = x; x = y; y = t;
        const int u = ex; ex = ey; ey = u;
        const uint s = sx; sx = sy; sy = s;
    }
    const int d = ex - ey;
    y = d > 62 ? (sf_u64)1 : ((y >> d) | (sf_u64)((y & (((sf_u64)1 << d) - 1)) != 0));
    const sf_u64 r = sx == sy ? x + y : x - y;
    return r ? sf32_round(sx, r, ex) : 0u;
}
SF32_FN uint sf32_mul(uint a, uint b) { return sf32_fma(a, b, (a ^ b) & 0x80000000u); }
SF32_FN uint sf32_add(uint a, uint b) { return sf32_fma(a, 0x3F800000u, b); }
SF32_FN uint sf32_div(uint a, uint b) {           // b not 0
    int ea, eb;
    const uint ma = sf32_unpack(a, ea), mb = sf32_unpack(b, eb), s = (a ^ b) & 0x80000000u;
    if (ma == 0) return s;
    const int z = sf_lz((sf_u64)ma) - 1;
    const sf_u64 n = (sf_u64)ma << z, q = n / mb;       // at least 38 bits
    return sf32_round(s, (q << 1) | (sf_u64)(q * mb != n), ea - eb - z - 1);
}
#endif
