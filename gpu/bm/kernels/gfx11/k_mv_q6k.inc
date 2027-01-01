; ============================================================================
; k_mv_q6k: one token's matrix-vector product, Q6_K rows (the pack's row:
; ql K/2 bytes, qh K/4, the int8 scales K/16, fp16 d K/256 x 2: the GGUF
; super-blocks' fields as planes; docs/EXACT.md "Q6_K (generating)"):
;   T_b = sum of q_i sc_i (code_i - 32) over 32-block b (exact),
;   F[b mod 4] = fma(float(T_b), fl(d xs_b), F[b mod 4]) in order of b,
;   out = fl(fl(fl(F0 + F1) + fl(F2 + F3)) + 0); ADD: fl(out + y).
; Eight lanes a row, four rows a wave, 32 a workgroup; a step is a
; super-block, lane i its 32-block i (half h = i / 4, quarter i % 4: ql
; bytes 64 h + 32 (i & 1), nibble i / 2 & 1; qh bytes 32 h, bits 2 (i % 4)).
; Codes become 4 (code - 32) as int8 ((code ^ 32) << 2), so a 16-weight
; dot product is 4 times the contract's; T_b = (sc0 D0 + sc1 D1) >> 2.
; Lane r < 4 runs chain r: its block, then lane r + 4's. Four
; super-blocks a loop, a row's ql and qh asked for together (MV6_LOAD4).
;   grid (ceil(M / 32), tokens), block 256
;   kernarg as k_mv_q80; K a multiple of 256
; ============================================================================
%include "mv_body.inc"
MV_Q6K k_mv_q6k_kd, k_mv_q6k, 0
