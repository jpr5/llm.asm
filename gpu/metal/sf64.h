// ============================================================================
// gpu/metal/sf64.h -- IEEE-754 binary64 in integer arithmetic, for the
// exact-mode steps the contract writes in binary64 (docs/EXACT.md "RoPE",
// "Gated DeltaNet"): Apple GPUs have no double. Values are their bit
// patterns (ulong). fma is correctly rounded (ties to even), and add, sub
// and mul are fma with an exact second step (a * 1 + b, a * b + -0), so
// each rounds once; div is a long division with a sticky bit. Subnormals are
// kept. NaN results are the arm64 default NaN (the contract's domain is
// finite values; exp_f64 maps its NaN as aarch64/math.s does).
// sf_exp and sf_log are aarch64/math.s exp_f64 and log_f64, step for step.
// The same source builds for the host (a C++ test against the CPU's double).
// ============================================================================
#ifndef TIE_SF64_H
#define TIE_SF64_H

#ifndef __METAL_VERSION__
#include <stdint.h>
typedef uint64_t ulong;
typedef uint32_t uint;
static inline ulong sf_mulhi(ulong a, ulong b) { return (ulong)(((unsigned __int128)a * b) >> 64); }
static inline uint sf_clz(ulong a) { return a ? (uint)__builtin_clzll(a) : 64u; }
#define thread
#else
static inline ulong sf_mulhi(ulong a, ulong b) { return mulhi(a, b); }
static inline uint sf_clz(ulong a) { return uint(clz(a)); }
#endif

#define SF_SIGN   0x8000000000000000UL
#define SF_FRAC   0x000FFFFFFFFFFFFFUL
#define SF_INF    0x7FF0000000000000UL
#define SF_DNAN   0x7FF8000000000000UL
#define SF_ONE    0x3FF0000000000000UL
#define SF_HALF   0x3FE0000000000000UL
#define SF_NZERO  0x8000000000000000UL

static inline bool sf_isnan(ulong a) { return (a & ~SF_SIGN) > SF_INF; }

// round and pack (SoftFloat's roundPackToF64): sig's leading one at bit 62,
// value sig * 2^(exp - 1084); ties to even
static inline ulong sf_rp(ulong sign, int exp, ulong sig) {
    if ((uint)exp >= 0x7FDu) {
        if (exp < 0) {
            const int d = -exp;
            sig = (d < 63) ? ((sig >> d) | (ulong)((sig << (64 - d)) != 0)) : (ulong)(sig != 0);
            exp = 0;
        } else if (exp > 0x7FD || sig + 0x200 >= SF_SIGN) {
            return (sign << 63) | SF_INF;
        }
    }
    const ulong rb = sig & 0x3FF;
    sig = (sig + 0x200) >> 10;
    if (rb == 0x200) sig &= ~1UL;
    if (sig == 0) exp = 0;
    return (sign << 63) + ((ulong)exp << 52) + sig;
}

// a finite nonzero value as m * 2^(e - 1075), m's leading one at bit 52
static inline ulong sf_unpack(ulong a, thread int *e) {
    int x = int((a >> 52) & 0x7FF);
    ulong m = a & SF_FRAC;
    if (x == 0) {
        const int sh = int(sf_clz(m)) - 11;
        m <<= sh;
        x = 1 - sh;
    } else {
        m |= 1UL << 52;
    }
    *e = x;
    return m;
}

// 128-bit magnitudes: h:l
static inline void sf_shr_jam(thread ulong *h, thread ulong *l, int d) {
    if (d <= 0) return;
    if (d >= 128) { *l = (ulong)((*h | *l) != 0); *h = 0; return; }
    if (d >= 64) {
        const int k = d - 64;
        const ulong st = (ulong)((*l != 0) || (k != 0 && (*h << (64 - k)) != 0));
        *l = (*h >> k) | st;
        *h = 0;
        return;
    }
    const ulong st = (ulong)((*l << (64 - d)) != 0);
    *l = (*l >> d) | (*h << (64 - d)) | st;
    *h >>= d;
}
static inline void sf_shl(thread ulong *h, thread ulong *l, int d) {
    if (d <= 0) return;
    if (d >= 64) { *h = *l << (d - 64); *l = 0; return; }
    *h = (*h << d) | (*l >> (64 - d));
    *l <<= d;
}
static inline uint sf_clz128(ulong h, ulong l) { return h ? sf_clz(h) : 64u + sf_clz(l); }

// fma(a, b, c) = a * b + c, one rounding
static inline ulong sf_fma(ulong a, ulong b, ulong c) {
    if (sf_isnan(a) || sf_isnan(b) || sf_isnan(c)) return SF_DNAN;
    const ulong sp = (a ^ b) >> 63, sc = c >> 63;
    const bool az = (a << 1) == 0, bz = (b << 1) == 0, cz = (c << 1) == 0;
    const bool ai = (a & ~SF_SIGN) == SF_INF, bi = (b & ~SF_SIGN) == SF_INF, ci = (c & ~SF_SIGN) == SF_INF;
    if (ai || bi) {
        if (az || bz) return SF_DNAN;
        if (ci && sc != sp) return SF_DNAN;
        return (sp << 63) | SF_INF;
    }
    if (ci) return c;
    if (az || bz) {
        if (cz) return (sp == sc) ? c : 0UL;
        return c;
    }
    int ea, eb;
    const ulong ma = sf_unpack(a, &ea), mb = sf_unpack(b, &eb);
    ulong ph = sf_mulhi(ma, mb), pl = ma * mb;          // < 2^106
    const int zp = int(sf_clz128(ph, pl));
    sf_shl(&ph, &pl, zp - 1);                           // leading one at bit 126
    int tp = (ea - 1075) + (eb - 1075) + (127 - zp);    // exponent of that bit
    ulong rh = ph, rl = pl, rs = sp;
    int t = tp;
    if (!cz) {
        int ec;
        const ulong mc = sf_unpack(c, &ec);
        ulong ch = mc << 10, cl = 0, cs = sc;           // leading one at bit 126
        int tc = ec - 1075 + 52;
        if (tc > tp) {                                  // the larger leads: r
            ulong x = rh; rh = ch; ch = x;
            x = rl; rl = cl; cl = x;
            x = rs; rs = cs; cs = x;
            const int y = t; t = tc; tc = y;
        }
        sf_shr_jam(&ch, &cl, t - tc);
        if (rs == cs) {
            const ulong lo = rl + cl;
            rh = rh + ch + (ulong)(lo < rl);
            rl = lo;
        } else {
            if (rh > ch || (rh == ch && rl >= cl)) {
                const ulong lo = rl - cl;
                rh = rh - ch - (ulong)(rl < cl);
                rl = lo;
            } else {
                const ulong lo = cl - rl;
                rh = ch - rh - (ulong)(cl < rl);
                rl = lo;
                rs = cs;
            }
            if (rh == 0 && rl == 0) return 0UL;
        }
    }
    {
        const int z = int(sf_clz128(rh, rl));
        int s = z - 1;                                  // leading one to bit 126
        if (s < 0) sf_shr_jam(&rh, &rl, 1);
        else sf_shl(&rh, &rl, s);
        const ulong sig = rh | (ulong)(rl != 0);
        return sf_rp(rs, t - s + 1022, sig);
    }
}

static inline ulong sf_add(ulong a, ulong b) { return sf_fma(a, SF_ONE, b); }
static inline ulong sf_mul(ulong a, ulong b) { return sf_fma(a, b, SF_NZERO); }

// a / b, correctly rounded
static inline ulong sf_div(ulong a, ulong b) {
    if (sf_isnan(a) || sf_isnan(b)) return SF_DNAN;
    const ulong s = (a ^ b) >> 63;
    const bool az = (a << 1) == 0, bz = (b << 1) == 0;
    const bool ai = (a & ~SF_SIGN) == SF_INF, bi = (b & ~SF_SIGN) == SF_INF;
    if ((ai && bi) || (az && bz)) return SF_DNAN;
    if (ai || bz) return (s << 63) | SF_INF;
    if (az || bi) return s << 63;
    int ea, eb;
    ulong ma = sf_unpack(a, &ea);
    const ulong mb = sf_unpack(b, &eb);
    if (ma < mb) { ma <<= 1; ea--; }
    ulong q = 0, r = ma;
    for (int i = 0; i < 63; i++) {
        q <<= 1;
        if (r >= mb) { r -= mb; q |= 1; }
        r <<= 1;
    }
    return sf_rp(s, ea - eb + 1022, q | (ulong)(r != 0));
}

// int64 -> binary64, nearest even (scvtf)
static inline ulong sf_from_i64(long v) {
    if (v == 0) return 0UL;
    const ulong s = v < 0 ? 1UL : 0UL;
    ulong m = s ? (ulong)0 - (ulong)v : (ulong)v;
    const int z = int(sf_clz(m));
    const ulong sig = (z >= 1) ? (m << (z - 1)) : ((m >> 1) | (m & 1));
    return sf_rp(s, 1085 - z, sig);
}

// round to an integral value, nearest even (frintn)
static inline ulong sf_rint(ulong a) {
    const int e = int((a >> 52) & 0x7FF);
    if (e >= 1075) return sf_isnan(a) ? SF_DNAN : a;
    const ulong s = a & SF_SIGN;
    if (e < 1022) return s;
    if (e == 1022) return ((a & SF_FRAC) != 0) ? (s | SF_ONE) : s;
    const int fb = 1075 - e;
    ulong m = (a & SF_FRAC) | (1UL << 52);
    const ulong hb = 1UL << (fb - 1), r = m & ((1UL << fb) - 1);
    m >>= fb;
    if (r > hb || (r == hb && (m & 1))) m++;
    return s | sf_from_i64(long(m));
}

// binary64 -> int64, nearest even, saturating, NaN -> 0 (fcvtns)
static inline long sf_to_i64(ulong a) {
    if (sf_isnan(a)) return 0;
    const ulong r = sf_rint(a);
    const int e = int((r >> 52) & 0x7FF);
    const bool neg = (r >> 63) != 0;
    if ((r << 1) == 0) return 0;
    if (e >= 1023 + 63) return neg ? long(SF_SIGN) : long(0x7FFFFFFFFFFFFFFFUL);
    const ulong m = (r & SF_FRAC) | (1UL << 52);
    const ulong v = (e >= 1075) ? (m << (e - 1075)) : (m >> (1075 - e));
    return neg ? long((ulong)0 - v) : long(v);
}

// binary32 bits -> binary64, exact
static inline ulong sf_from_f32(uint x) {
    const ulong s = (ulong)(x >> 31) << 63;
    int e = int((x >> 23) & 0xFF);
    uint f = x & 0x7FFFFFu;
    if (e == 0xFF) return s | SF_INF | ((ulong)f << 29) | (f ? 0x0008000000000000UL : 0UL);
    if (e == 0) {
        if (f == 0) return s;
        const int sh = int(sf_clz((ulong)f)) - 40;       // leading one to bit 23
        f = (f << sh) & 0x7FFFFFu;
        e = 1 - sh;
    }
    return s | ((ulong)(e + 896) << 52) | ((ulong)f << 29);
}

// binary64 -> binary32 bits, nearest even (fcvt)
static inline uint sf_to_f32(ulong a) {
    const uint s = uint(a >> 63) << 31;
    const int x = int((a >> 52) & 0x7FF);
    const ulong f = a & SF_FRAC;
    if (x == 0x7FF) return f ? (s | 0x7FC00000u | uint(f >> 29)) : (s | 0x7F800000u);
    if (x == 0 && f == 0) return s;
    int e;
    const ulong m = sf_unpack(a, &e);
    uint sig = uint(m >> 22) | uint((m & 0x3FFFFF) != 0);
    int exp = e - 897;
    if ((uint)exp >= 0xFDu) {
        if (exp < 0) {
            const int d = -exp;
            sig = (d < 31) ? ((sig >> d) | uint((sig << (32 - d)) != 0)) : uint(sig != 0);
            exp = 0;
        } else if (exp > 0xFD || sig + 0x40 >= 0x80000000u) {
            return s | 0x7F800000u;
        }
    }
    const uint rb = sig & 0x7F;
    sig = (sig + 0x40) >> 7;
    if (rb == 0x40) sig &= ~1u;
    if (sig == 0) exp = 0;
    return s + (uint(exp) << 23) + sig;
}

// a < b, a > b (false when unordered)
static inline bool sf_lt(ulong a, ulong b) {
    if (sf_isnan(a) || sf_isnan(b)) return false;
    if (((a | b) << 1) == 0) return false;
    const bool sa = (a >> 63) != 0, sb = (b >> 63) != 0;
    if (sa != sb) return sa;
    return sa ? (a > b) : (a < b);
}
static inline bool sf_gt(ulong a, ulong b) { return sf_lt(b, a); }

// aarch64/math.s log_f64
static inline ulong sf_log(ulong x) {
    long e = long((x >> 52) & 0x7FF) - 1023;
    ulong m = (x & SF_FRAC) | SF_ONE;
    if (!sf_lt(m, 0x3FF6A09E667F3BCDUL)) { m = sf_mul(m, SF_HALF); e++; }
    const ulong u = sf_div(sf_add(m, SF_ONE | SF_SIGN), sf_add(m, SF_ONE));
    const ulong u2 = sf_mul(u, u);
    ulong p = 0x3FB3B13B13B13B14UL;                     // 1/13
    p = sf_fma(p, u2, 0x3FB745D1745D1746UL);            // 1/11
    p = sf_fma(p, u2, 0x3FBC71C71C71C71CUL);            // 1/9
    p = sf_fma(p, u2, 0x3FC2492492492492UL);            // 1/7
    p = sf_fma(p, u2, 0x3FC999999999999AUL);            // 1/5
    p = sf_fma(p, u2, 0x3FD5555555555555UL);            // 1/3
    p = sf_fma(p, u2, SF_ONE);
    p = sf_mul(p, u);
    p = sf_add(p, p);
    return sf_fma(sf_from_i64(e), 0x3FE62E42FEFA39EFUL, p);
}

// aarch64/math.s exp_f64
static inline ulong sf_exp(ulong x) {
    if (sf_gt(x, 0x40862E42FEFA39EFUL)) return SF_INF;          // 709.782712893384
    if (sf_lt(x, 0xC0874910D52D3051UL)) return 0UL;             // -745.1332191019411
    const ulong kd = sf_rint(sf_mul(x, 0x3FF71547652B82FEUL));
    long k = sf_to_i64(kd);
    if (k == long(0x7FFFFFFFFFFFFFFFUL)) k = long(SF_SIGN);
    ulong r = sf_fma(kd ^ SF_SIGN, 0x3FE62E42FEFA39EFUL, x);    // x - kd ln2_hi
    r = sf_fma(kd ^ SF_SIGN, 0UL, r);                           // - kd ln2_lo (0)
    ulong p = 0x3E927E4FB7789F71UL;                     // 1/10!
    p = sf_fma(p, r, 0x3EC71DE3A556C736UL);
    p = sf_fma(p, r, 0x3EFA01A01A01A01AUL);
    p = sf_fma(p, r, 0x3F2A01A01A01A01AUL);
    p = sf_fma(p, r, 0x3F56C16C16C16C17UL);
    p = sf_fma(p, r, 0x3F81111111111111UL);
    p = sf_fma(p, r, 0x3FA5555555555555UL);
    p = sf_fma(p, r, 0x3FC5555555555555UL);             // 1/3!
    p = sf_fma(p, r, SF_HALF);
    p = sf_fma(p, r, SF_ONE);
    p = sf_fma(p, r, SF_ONE);
    ulong y;
    if (k < -1022) y = sf_mul(sf_mul(p, (ulong)(k + 54 + 1023) << 52), 0x3C90000000000000UL);     // subnormal: rounded once
    else if (k > 1023) y = sf_mul(sf_mul(p, 0x7FE0000000000000UL), 0x4000000000000000UL);          // 2^1023, then 2
    else y = sf_mul(p, (ulong)(k + 1023) << 52);
    if (y == SF_DNAN) y = 0xFFF8000000000000UL;
    return y;
}

#endif
