
; ============================================================================
; k_mm_q6k: a prompt chunk's matrix product, Q6_K rows (the pack's planes:
; ql K/2, qh K/4, int8 scales K/16, fp16 d K/128 bytes) x FMT_Q8E rows, by
; WMMA, keeping k_mv_q6k's steps per (row, token) (docs/EXACT.md "Q6_K
; (generating)"): T_b = sc0 D0 + sc1 D1 over the 32-block's two 16-weight
; halves (exact), F[b mod 4] = fma(float(T_b), fl(d xs_b), F[b mod 4]) in
; order of b, out = fl(fl(fl(F0 + F1) + fl(F2 + F3)) + 0); ADD: fl(out + y).
; So a prompt's rows are a decode step's, bit for bit. K a multiple of
; 256, M of 32.
; k_mm_q80's tiles, waves, operand sets and grid: wave p runs blocks
; b = p (mod 4), which are quarter p of a super-block half (ql bytes
; 32 (p & 1) of the half, nibble p / 2, qh bits 2 p: one form a wave).
; Codes become 4 (code - 32) as int8 ((code ^ 32) << 2); a 16-deep WMMA
; per half, each from a cleared accumulator, gives 4 D0 and 4 D1;
; T_b = (sc0 4D0 + sc1 4D1) >> 2. A row's sc0, sc1 and d are per lane, a
; token's xs per VGPR (DPP row_share, as k_mm_q80).
;   grid (ceil(B / 32), M / 32), block 128, LDS 16384
;   kernarg as k_mm_q80
; ============================================================================
%include "mm_body.inc"
MM_Q6K k_mm_q6k_kd, k_mm_q6k, 0
