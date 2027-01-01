; ============================================================================
; k_mv_q4k: one token's matrix-vector product, Q4_K rows (the pack's row:
; the GGUF super-blocks' 128 code bytes each, K/2 in all, then their
; 16-byte headers: fp16 d, fp16 dmin, the 12 bytes of 6-bit scales and
; mins; docs/EXACT.md "Q4_K"):
;   T_j exact (codes unsigned, activations signed: v_dot4_i32_iu8),
;   S_j = fl(fl(float(sc_j) d) xs_j), M_j = fl(float(m_j) dmin),
;   F[j mod 4] = fma(float(T_j), S_j, F[j mod 4]),
;   G[j mod 4] = fma(M_j, xsum_j, G[j mod 4]), j over the row's 32-blocks
;   in order; out = fl(fl(fl(F0 + F1) + fl(F2 + F3)) - fl(fl(G0 + G1) +
;   fl(G2 + G3))); ADD: fl(out + y).
; Eight lanes a row, four rows a wave, 32 a workgroup. A step is one
; super-block: lane i holds code bytes 16 i .. 16 i + 15 (group g = i / 2:
; the low nibbles of sub-block 2 g, the high of 2 g + 1). Lanes 0, 1 run
; chains 0 and 1 (sub-blocks 0 then 4, 1 then 5), lanes 2, 3 chains 2
; and 3; the second sub-block of a chain comes from lane i + 4. Four
; super-blocks a loop: a row's 512 code bytes are asked for together
; (MV4_LOAD4), which the V710's memory serves faster than 128 or 256.
;   grid (ceil(M / 32), tokens), block 256
;   kernarg as k_mv_q80 (+0 out  +8 W  +16 q8  +24 xs  +32 xsum  +40 M
;   +44 K  +48 W row stride  +52 add  +56 ldb  +60 ldy); K a multiple of 256
; ============================================================================

%include "mv_body.inc"
MV_Q4K k_mv_q4k_kd, k_mv_q4k, 0
