; ============================================================================
; k_mm_q80: a prompt chunk's matrix product, Q8_0 rows (the pack's rows or
; exact mode's prompt rows: K int8, then K/32 fp16 scales) x FMT_Q8E rows,
; by WMMA (v_wmma_i32_16x16x16_iu8), keeping docs/EXACT.md's steps per
; (row, token): T_b exact (two 16-deep WMMAs a 32-block, the accumulator
; cleared each block), s_b = fl(ws_b xs_b), F[b mod 4] = fma(float(T_b),
; s_b, F[b mod 4]) in order of b, out = fl(fl(fl(F0 + F1) + fl(F2 + F3))
; + 0); ADD: fl(out + y). K a multiple of 128, M of 32.
;
; A workgroup is a tile of 32 rows x 32 tokens; its four waves split the K
; loop by residue class: wave p runs blocks b = p (mod 4), in order, so
; each (row, token) of the tile has its chain F[p] in wave p's registers;
; the four chains meet in LDS and wave q writes tile q's outputs.
; WMMA operands: A the activations (m: tokens), B the weights (n: rows), so
; D's element (VGPR i, lane l) is token 2 i + l / 16 and row l % 16 of a
; 16 x 16 tile: a row's scale is per lane, a token's xs per VGPR, which a
; DPP row_share(2 i) gives from the xs of tokens l % 16 + l / 16.
;   grid (ceil(B / 32), M / 32), block 128, LDS 16384
;   kernarg +0 out  +8 W  +16 q8  +24 xs  +32 xsum  +40 u32 M  +44 u32 K
;   +48 u32 W row stride  +52 u32 add  +56 u32 ldb  +60 u32 ldy (floats)
;   +64 u32 B
; ============================================================================
%include "mm_body.inc"
MM_Q80 k_mm_q80_kd, k_mm_q80, 0
