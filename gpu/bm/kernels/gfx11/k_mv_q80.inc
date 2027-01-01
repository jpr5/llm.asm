; ============================================================================
; k_mv_q80: one token's matrix-vector product, Q8_0 rows (the pack's row:
; K int8 codes, then K/32 fp16 scales; docs/EXACT.md "Q8_0").
;   T_b exact (v_dot4_i32_iu8), s_b = fl(ws_b xs_b), F[b mod 4] =
;   fma(float(T_b), s_b, F[b mod 4]) in order of b, out =
;   fl(fl(fl(F0 + F1) + fl(F2 + F3)) + 0); ADD: fl(out + y).
; Eight lanes a row, four rows a wave, 32 a workgroup; a step is 128
; weights of a row (lane i: bytes 16 i .. 16 i + 15, block i / 2), so
; lanes 0, 2, 4, 6 of a row hold the chains F0 .. F3. K a multiple of 128.
;   grid (ceil(M / 32), tokens), block 256
;   kernarg +0 out (f32)  +8 W  +16 q8  +24 xs  +32 xsum (FMT_Q8E, one
;   token)  +40 u32 M  +44 u32 K  +48 u32 W row stride  +52 u32 add
;   +56 u32 ldb  +60 u32 ldy (out row stride, floats; grid y: the token)
; ============================================================================

%include "mv_body.inc"
MV_Q80 k_mv_q80_kd, k_mv_q80, 0
