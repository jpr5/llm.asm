// ============================================================================
// gpu/metal/types_exact.h -- types.h's types in exact mode (kernels_exact.metal includes it): 32 weights as the Q8_0 block
// that the CPU loaders make (docs/EXACT.md "Load-time conversions").  Q4_0 and Q5_0: the codes themselves and the block's
// own scale; Q3_K: Q6_K's integer route; the others, F32, F16 and BF16 among them: the float route.
// ============================================================================
#include "iq3s_grid.h"
constant float iq4_valuesx[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static inline void ints_block_q8(thread const int *v, float d, thread int *q8, thread float &ws) {       // q6k_block_q8's
    int m = 0;
    for (int j = 0; j < 32; j++) m = max(m, abs(v[j]));
    if (m == 0) {
        for (int j = 0; j < 32; j++) q8[j] = 0;
        ws = 0.0f;
        return;
    }
    const float den = float(2 * m);
    for (int j = 0; j < 32; j++) {
        const int qa = int(floor(float(2 * abs(v[j]) * 127 + m) / den));
        q8[j] = v[j] < 0 ? -qa : qa;
    }
    ws = h2f(as_type<ushort>(half((d * float(m)) / 127.0f)));
}
// Q4_0, Q5_0, Q3_K: a block's integers and their d; false: another type
static inline bool rest_ints(device const uchar *row, int j, uint type, thread int *v, thread float &d) {
    if (type == 2 || type == 6) {                       // Q4_0, Q5_0
        device const uchar *b = row + j * (type == 2 ? 18 : 22);
        d = h2f(*(device const ushort *)b);
        const uint hi = type == 2 ? 0u : uint(((device const ushort *)b)[1]) | (uint(((device const ushort *)b)[2]) << 16);
        b += type == 2 ? 2 : 6;
        for (int i = 0; i < 32; i++) v[i] = int(((b[i & 15] >> (i & 16 ? 4 : 0)) & 15) | (((hi >> i) & 1) << 4)) - (type == 2 ? 8 : 16);
        return true;
    }
    if (type == 11) {                                   // Q3_K
        device const uchar *b = row + (j >> 3) * 110;
        for (int i = 0; i < 32; i++) {
            const int s = 2 * (j & 7) + (i >> 4), l = i & 15;
            const int sc = (((b[96 + (s & 7)] >> (4 * (s >> 3))) & 15) | (((b[104 + (s & 3)] >> (2 * (s >> 2))) & 3) << 4)) - 32;
            const int c = int((b[32 + 32 * (s >> 3) + 16 * (s & 1) + l] >> (2 * ((s >> 1) & 3))) & 3) - (((b[16 * (s & 1) + l] >> (s >> 1)) & 1) ? 0 : 4);
            v[i] = c * sc;
        }
        d = h2f(*(device const ushort *)(b + 108));
        return true;
    }
    return false;
}
// the others: a block's weights
static inline void rest_floats(device const uchar *row, int j, uint type, thread float *w) {
    if (type == 0) {                                    // F32
        device const float *f = (device const float *)row + 32 * j;
        for (int i = 0; i < 32; i++) w[i] = f[i];
    } else if (type == 1 || type == 30) {               // F16, BF16
        device const ushort *p = (device const ushort *)row + 32 * j;
        for (int i = 0; i < 32; i++) w[i] = type == 1 ? h2f(p[i]) : as_type<float>(uint(p[i]) << 16);
    } else if (type == 3) {                             // Q4_1
        device const uchar *b = row + j * 20;
        const float d = h2f(*(device const ushort *)b), m = h2f(*(device const ushort *)(b + 2));
        for (int i = 0; i < 32; i++) w[i] = d * float((b[4 + (i & 15)] >> (i & 16 ? 4 : 0)) & 15) + m;
    } else if (type == 10) {                            // Q2_K
        device const uchar *b = row + (j >> 3) * 84;
        for (int i = 0; i < 32; i++) {
            const int s = 2 * (j & 7) + (i >> 4);
            const float d = h2f(*(device const ushort *)(b + 80)) * float(b[s] & 15), m = h2f(*(device const ushort *)(b + 82)) * float(b[s] >> 4);
            w[i] = d * float((b[16 + 32 * (s >> 3) + (i & 31)] >> (2 * ((s >> 1) & 3))) & 3) - m;
        }
    } else if (type == 7) {                             // Q5_1
        device const uchar *b = row + j * 24;
        const float d = h2f(*(device const ushort *)b), m = h2f(*(device const ushort *)(b + 2));
        const uint hi = *(device const uint *)(b + 4);
        for (int i = 0; i < 32; i++) w[i] = float(((b[8 + (i & 15)] >> (i & 16 ? 4 : 0)) & 15) | (((hi >> i) & 1) << 4)) * d + m;
    } else if (type == 20 || type == 23) {              // IQ4_NL, IQ4_XS
        device const uchar *b = row + (type == 20 ? j * 18 : (j >> 3) * 136);
        float d = h2f(*(device const ushort *)b);
        const int s = j & 7;
        if (type == 23) d = d * float((((b[4 + (s >> 1)] >> (4 * (s & 1))) & 15) | (((*(device const ushort *)(b + 2) >> (2 * s)) & 3) << 4)) - 32);
        b += type == 20 ? 2 : 8 + 16 * s;
        for (int i = 0; i < 32; i++) w[i] = d * iq4_valuesx[(b[i & 15] >> (i & 16 ? 4 : 0)) & 15];
    } else {                                            // IQ3_S
        device const uchar *b = row + (j >> 3) * 110;
        const int s = j & 7;
        const float d = h2f(*(device const ushort *)b) * (2.0f * float((b[106 + (s >> 1)] >> (4 * (s & 1))) & 15) + 1.0f);
        for (int i = 0; i < 32; i++) {
            const int at = 8 * s + (i >> 2);
            const uint r = iq3s_rows[b[2 + at] | (((b[66 + (at >> 3)] >> (at & 7)) & 1) << 8)];
            const float v = d * (2.0f * float((r >> (4 * (i & 3))) & 15) + 1.0f);
            w[i] = ((b[74 + 4 * s + (i >> 3)] >> (i & 7)) & 1) ? -v : v;
        }
    }
}
static __attribute__((noinline)) void rest_block_q8(device const uchar *row, int j, uint type, thread int *q8, thread float &ws) {
    float w[32];
    if (rest_ints(row, j, type, q8, ws)) {
        if (type == 11) {
            int v[32];
            for (int i = 0; i < 32; i++) v[i] = q8[i];
            ints_block_q8(v, ws, q8, ws);
        }
        return;
    }
    rest_floats(row, j, type, w);
    float amax = 0.0f;
    for (int i = 0; i < 32; i++) amax = max(amax, fabs(w[i]));
    ws = h2f(as_type<ushort>(half(amax / 127.0f)));
    const float inv = ws > 0.0f ? 1.0f / ws : 0.0f;
    for (int i = 0; i < 32; i++) q8[i] = int(clamp(rint(w[i] * inv), -127.0f, 127.0f));
}
// one weight as the loader's f32 rows have it (Qwen3.5's alpha and beta)
static __attribute__((noinline)) float rest_float(device const uchar *row, uint i, uint type) {
    int v[32];
    float w[32], d;
    if (rest_ints(row, int(i >> 5), type, v, d)) return d * float(v[i & 31]);
    rest_floats(row, int(i >> 5), type, w);
    return w[i & 31];
}
