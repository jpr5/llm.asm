// ============================================================================
// gpu/metal/types.h -- the weight types beside Q4_K, Q5_K, Q6_K and Q8_0 (kernels.metal includes it): Q4_0, Q4_1, Q5_0,
// Q5_1, Q2_K, Q3_K, IQ3_S, IQ4_NL, IQ4_XS, F16 and BF16.  One set of kernels takes them all (WT_REST), the type an argument,
// wherever Q4_K goes (opg.inc under METAL): no file is rewritten for them.  Exact mode reads their Q8_0 rows: types_exact.h.
// ============================================================================
#define WT_Q4_0   2
#define WT_Q4_1   3
#define WT_Q5_0   6
#define WT_Q5_1   7
#define WT_Q2_K   10
#define WT_Q3_K   11
#define WT_IQ4_NL 20
#define WT_IQ3_S  21
#define WT_IQ4_XS 23
#define WT_REST   255           // (a template's: one of the above)
#include "iq3s_grid.h"          // scripts/metal/build.sh makes it from shared/iq3s_grid.inc
constant half iq4_values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// a byte's two codes stand for the weights i and i + 16 of 32: 16 of them from place k (a multiple of 16)
static inline void deq16_rest(device const uchar *row, uint type, uint k, thread half *o) {
    const uint sh = (k & 16) ? 4 : 0;
    if (type == WT_IQ4_XS) {                            // { half d; u16 high bits; u8 scales[4]; u8 qs[128] }, 256 weights
        device const uchar *b = row + (k >> 8) * 136;
        const uint s = (k & 255) >> 5;
        const int sc = ((b[4 + (s >> 1)] >> (4 * (s & 1))) & 15) | (((*(device const ushort *)(b + 2) >> (2 * s)) & 3) << 4);
        const half d = half(float(*(device const half *)b) * float(sc - 32));
        device const uchar *q = b + 8 + 16 * s;
        for (uint i = 0; i < 16; i++) o[i] = d * iq4_values[(q[i] >> sh) & 15];
    } else if (type == WT_IQ4_NL || type == WT_Q4_0) {  // { half d; u8 qs[16] }, 32 weights
        device const uchar *b = row + (k >> 5) * 18;
        const half d = *(device const half *)b;
        const bool nl = type == WT_IQ4_NL;
        for (uint i = 0; i < 16; i++) { const uint c = (b[2 + i] >> sh) & 15; o[i] = d * (nl ? iq4_values[c] : half(int(c) - 8)); }
    } else if (type == WT_Q4_1) {                       // { half d, m; u8 qs[16] }, 32 weights
        device const uchar *b = row + (k >> 5) * 20;
        const float d = float(*(device const half *)b), m = float(*(device const half *)(b + 2));
        for (uint i = 0; i < 16; i++) o[i] = half(d * float((b[4 + i] >> sh) & 15) + m);
    } else if (type == WT_Q2_K) {                       // { u8 scales[16]; u8 qs[64]; half d, dmin }, 256 weights
        device const uchar *b = row + (k >> 8) * 84;
        const uint s = (k & 255) >> 4, at = 2 * ((s >> 1) & 3);
        const float d = float(*(device const half *)(b + 80)) * float(b[s] & 15), m = float(*(device const half *)(b + 82)) * float(b[s] >> 4);
        device const uchar *q = b + 16 + 32 * (s >> 3) + 16 * (s & 1);
        for (uint i = 0; i < 16; i++) o[i] = half(d * float((q[i] >> at) & 3) - m);
    } else if (type == WT_Q5_0 || type == WT_Q5_1) {    // { half d; (Q5_1: half m;) u32 fifth bits; u8 qs[16] }, 32 weights
        const bool one = type == WT_Q5_1;
        device const uchar *b = row + (k >> 5) * (one ? 24 : 22);
        device const ushort *h = (device const ushort *)(b + (one ? 4 : 2)) + ((k >> 4) & 1);
        const float d = float(*(device const half *)b), m = one ? float(*(device const half *)(b + 2)) : -16.0f * d;
        b += one ? 8 : 6;
        for (uint i = 0; i < 16; i++) o[i] = half(d * float(((b[i] >> sh) & 15) | (((h[0] >> i) & 1) << 4)) + m);
    } else if (type == WT_Q3_K) {                       // { u8 third bits[32]; u8 qs[64]; u8 scales[12]; half d }, 256 weights
        device const uchar *b = row + (k >> 8) * 110;
        const uint s = (k & 255) >> 4;
        const int sc = ((b[96 + (s & 7)] >> (4 * (s >> 3))) & 15) | (((b[104 + (s & 3)] >> (2 * (s >> 2))) & 3) << 4);
        const float d = float(*(device const half *)(b + 108)) * float(sc - 32);
        device const uchar *q = b + 32 + 32 * (s >> 3) + 16 * (s & 1), *h = b + 16 * (s & 1);
        const uint at = 2 * ((s >> 1) & 3), bit = s >> 1;
        for (uint i = 0; i < 16; i++) o[i] = half(d * float(int((q[i] >> at) & 3) - (((h[i] >> bit) & 1) ? 0 : 4)));
    } else if (type == WT_F16) {
        for (uint i = 0; i < 16; i++) o[i] = ((device const half *)row)[k + i];
    } else if (type == WT_BF16) {
        deq16_bf16(row, int(k), o);
    } else {                                            // IQ3_S { half d; u8 rows[64]; u8 ninth bits[8]; u8 signs[32]; u8 scales[4] }
        device const uchar *b = row + (k >> 8) * 110;
        const uint i0 = (k & 255) >> 2, s = (k & 255) >> 5;
        const float d = float(*(device const half *)b) * float(2 * ((b[106 + (s >> 1)] >> (4 * (s & 1))) & 15) + 1);
        const uint sg = *(device const ushort *)(b + 74 + 2 * ((k & 255) >> 4));
        for (uint j = 0; j < 4; j++) {
            const uint r = iq3s_rows[b[2 + i0 + j] | (((b[66 + ((i0 + j) >> 3)] >> ((i0 + j) & 7)) & 1) << 8)];
            for (uint i = 0; i < 4; i++) {
                const float v = d * float(2 * ((r >> (4 * i)) & 15) + 1);
                o[4 * j + i] = half(((sg >> (4 * j + i)) & 1) ? -v : v);
            }
        }
    }
}
