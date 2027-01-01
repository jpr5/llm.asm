
; ============================================================================
; k_mm_q4k: a prompt chunk's matrix product, Q4_K rows (the pack's: code
; bytes, then the GGUF headers) x FMT_Q8E rows, by WMMA, keeping
; docs/EXACT.md's Q4_K steps per (row, token): T_j exact (codes unsigned,
; activations signed), S_j = fl(fl(float(sc_j) d) xs_j), M_j =
; fl(float(m_j) dmin), F[j mod 4] = fma(float(T_j), S_j, F[j mod 4]),
; G[j mod 4] = fma(M_j, xsum_j, G[j mod 4]), j in order; out =
; fl(fl(fl(F0 + F1) + fl(F2 + F3)) - fl(fl(G0 + G1) + fl(G2 + G3))); ADD:
; fl(out + y). K a multiple of 256, M of 32.
; A 32 x 32 tile; wave p runs the sub-blocks j = p (mod 4) in order (code
; group j % 8 / 2, nibble p & 1), keeping F[p], G[p] of the tile's four
; 16 x 16 tiles. The weights are the WMMAs' A operand and the tokens' B, so
; D's element (VGPR i, lane l) is row 2 i + l / 16, token l % 16: a
; token's xs, xsum are per lane, a row's fl(float(sc) d), M per VGPR (the
; wave's table in LDS, lane r writing row r's each sub-block). The element
; steps run two rows at a time as dual issues (v_dual), and int-to-float is
; an add: the WMMAs start from 0x4B400000, so a total comes out as
; float(1.5 2^23 + T) (|T| < 2^22), less 1.5 2^23 exactly float(T). The
; next sub-block's loads are in flight across this one's steps.
;   grid (ceil(B / 32), M / 32), block 128, LDS 16384
;   kernarg as k_mm_q80
; LDS: wave p's table at 256 p (sd of row r at 64 (r >> 4) + 32 (r & 1) +
; 4 ((r & 15) >> 1), M at +128); at the end F, then G: wave p's slot j at
; (p 32 + j) 128 + 4 lane.
; ============================================================================
%include "mm_body.inc"
MM_Q4K k_mm_q4k_kd, k_mm_q4k, 0
