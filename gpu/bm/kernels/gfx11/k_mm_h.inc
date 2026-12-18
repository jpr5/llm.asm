; ============================================================================
; k_mm_q6kh: fast mode's Q6_K prompt GEMM on f16 WMMA, llama.cpp's route for
; Q6_K at 512 tokens on RDNA3 (3f4c934 ggml_cuda_should_use_mmq: no MMQ for
; Q6_K past 128 tokens there; the weights dequantized to f16, an f16
; GEMM), in one launch: the weights are dequantized into LDS a K step at a
; time, as dequantize_block_q6_K does into its f16 buffer (w = d sc (q -
; 32) in f32, then f16, round to nearest even); the activations are the
; product's FMT_Q8E rows (int8 codes, xs a 32-block: the form every other
; prompt GEMM reads, whose rows are K apart whatever the f32 rows' stride),
; x = fl(q xs), then f16.
; 128 rows x 128 tokens a workgroup, 256 threads; wave w computes rows
; 16 w .. 16 w + 15 against all 128 tokens (eight 16 x 16 tiles of f32
; accumulators); a K step of 64: per 16-deep chunk kc and tile, one
; v_wmma_f32_16x16x16_f16 into the tile's accumulators (no per-block
; float steps: the scales are in the f16 operands). The next step's global
; loads are in flight in registers while a step computes; LDS one stage.
;   out[t][r] (+)= sum_k f16(w[r][k]) f16(x[t][k]), f32 accumulation by the
;   WMMAs, 16-deep chunks in order of k. The V710's f16 WMMA does not sum
;   exactly (session 22: a few f32 ulps of the largest product, small
;   integers included), so the kernel cases hold it within a tolerance.
;   grid (ceil(B / 128), M / 128), block 256, LDS 40960
;   kernarg as k_mm_q80
; (MH_KERNEL also makes the same GEMM on Q4_K and Q8_0 rows, w =
; fl(fl(sc d) q - fl(m dmin)) and d q; measured slower than k_mm_q4kl /
; k_mm_q80l on the V710 in session 21, so not instantiated.)
; Thread t = 32 w + l dequantizes 32 weights of row t / 2 (hf = t & 1: the
; step's second 32): Q6_K's step s reads ql at 64 (s >> 1) + 32 hf (nibble
; 4 (s & 1)), qh at 32 (s >> 1) (bits 4 (s & 1) + 2 hf), scales 4 s + 2 hf,
; d; Q4_K's the codes at 32 s (nibble 4 hf: 32-block 2 (s & 3) + hf) and
; the super-block's header; Q8_0's 32-block 2 s + hf. Thread t also
; converts token t / 2's 32-block 2 s + hf of the activations.
; LDS: A [128 rows][144 B] (64 f16) at 0, B [128 tokens][144 B] at MH_B;
; the epilogue as k_mm_f's (wave w's 5120 B at 5120 w).
; ============================================================================
%include "mm_table.inc"

%ifndef MH_SAFE
%define MH_SAFE         1
%endif
%define MH_B            18432
%define MH_ACC          24              ; 8 tiles x 8
%define MH_AOP          88              ; A operand: 2 sets x 8
%define MH_BOP          104             ; B operands: 3 sets x 8
%define MH_QL           128             ; staging: ql 32 B
%define MH_QH           136             ; qh 32 B
%define MH_SCR          144             ; two int8 scales
%define MH_DR           145             ; d (f16)
%define MH_AF           146             ; the 32 weights in f16 (16)
%define MH_QB           162             ; staging: a token's 32 int8 codes (8)
%define MH_XS           170             ; its 32-block's xs
%define MH_BF           172             ; the 32 values in f16 (16)
%define MH_BOQ          188             ; the token loads' offsets: codes
%define MH_BOX          189             ; xs
%define MH_D            202
%define MH_DS0          203
%define MH_DS1          204
%define MH_N0           205
%define MH_N1           206

; the step s27's global loads (to the staging registers)
%macro MH_ISSUE 1
%if %1 == MF_Q6K
    global_load_b128    v(MH_QL), v(6), s(28)
    global_load_b128    v(MH_QL + 4), v(6), s(28), 16
    global_load_b128    v(MH_QH), v(7), s(30)
    global_load_b128    v(MH_QH + 4), v(7), s(30), 16
    global_load_u16     v(MH_SCR), v(8), s(32)
    global_load_u16     v(MH_DR), v(7), s(34)
%elif %1 == MF_Q4K
    global_load_b128    v(MH_QL), v(7), s(28)
    global_load_b128    v(MH_QL + 4), v(7), s(28), 16
    global_load_b128    v(MH_QH), v(7), s(30)       ; the header
%else
    global_load_b128    v(MH_QL), v(6), s(28)
    global_load_b128    v(MH_QL + 4), v(6), s(28), 16
    global_load_u16     v(MH_DR), v(8), s(32)
%endif
    global_load_b128    v(MH_QB), v(MH_BOQ), s(36)
    global_load_b128    v(MH_QB + 4), v(MH_BOQ), s(36), 16
    global_load_b32     v(MH_XS), v(MH_BOX), s(40)
%endmacro

; the bases past step s27, which was just loaded
%macro MH_ADVANCE 1
    SADD64              s(36), s(36), k(64)
    SADD64              s(40), s(40), s(42)
%if %1 == MF_Q6K
    SADD64              s(32), s(32), k(4)
    s_bitcmp1_b32       s(27), k(0)
    s_cbranch_scc0      %%even
    SADD64              s(28), s(28), k(64)
    SADD64              s(30), s(30), k(32)
%%even:
    s_and_b32           s(46), s(27), k(3)
    s_cmp_eq_u32        s(46), k(3)
    s_cbranch_scc0      %%nod
    SADD64              s(34), s(34), k(2)
%%nod:
%elif %1 == MF_Q4K
    SADD64              s(28), s(28), k(32)
    s_and_b32           s(46), s(27), k(3)
    s_cmp_eq_u32        s(46), k(3)
    s_cbranch_scc0      %%noh
    SADD64              s(30), s(30), k(16)
%%noh:
%else
    SADD64              s(28), s(28), k(64)
    SADD64              s(32), s(32), k(4)
%endif
    s_add_u32           s(27), s(27), k(1)
%endmacro

; four weights in f32 (v15..v18 from the codes in v14 as unsigned bytes u:
; w = fma(u, MH_DSX, MH_NX), rounded once) to f16, packed to MH_AF + 2 m, + 1
%macro MH_W4 2
    v_cvt_f32_ubyte0    v(15), v(14)
    v_cvt_f32_ubyte1    v(16), v(14)
    v_cvt_f32_ubyte2    v(17), v(14)
    v_cvt_f32_ubyte3    v(18), v(14)
%assign e 15
%rep 4
    v_fma_f32           v(e), v(e), v(MH_DSX), v(MH_NX)
%assign e e + 1
%endrep
%assign e 15
%rep 4
    v_cvt_f16_f32       v(e), v(e)
%assign e e + 1
%endrep
    v_pack_b32_f16      v((%2) + 2 * (%1)), v(15), v(16)
    v_pack_b32_f16      v((%2) + 2 * (%1) + 1), v(17), v(18)
%endmacro

; the staged weights to f16 (MH_AF), the tokens to f16 in place. Q6_K: s38
; = 4 (s & 1), v12 = 4 (s & 1) + 2 hf; Q4_K: v12 = 4 hf, v20 = 16 (s & 1)
; + 8 hf, s38 = s & 3
%macro MH_DEQUANT 1
%if %1 == MF_Q6K
    v_cvt_f32_f16_e64   v(MH_D), v(MH_DR)
    v_bfe_i32           v(14), v(MH_SCR), k(0), k(8)
    v_bfe_i32           v(15), v(MH_SCR), k(8), k(8)
    v_cvt_f32_i32       v(14), v(14)
    v_cvt_f32_i32       v(15), v(15)
    v_mul_f32           v(MH_DS0), v(MH_D), v(14)   ; d sc: exact
    v_mul_f32           v(MH_DS1), v(MH_D), v(15)
    v_mul_f32           v(MH_N0), lit(0xC2000000), v(MH_DS0) ; -32 d sc: exact
    v_mul_f32           v(MH_N1), lit(0xC2000000), v(MH_DS1)
%assign m 0
%rep 8
%if m < 4
%define MH_DSX MH_DS0
%define MH_NX MH_N0
%else
%define MH_DSX MH_DS1
%define MH_NX MH_N1
%endif
    v_lshrrev_b32       v(14), s(38), v(MH_QL + m)
    v_and_b32           v(14), lit(0x0F0F0F0F), v(14)
    v_lshrrev_b32       v(15), v(12), v(MH_QH + m)
    v_and_b32           v(15), lit(0x03030303), v(15)
    v_lshl_or_b32       v(14), v(15), k(4), v(14)   ; four codes q: d sc (q - 32)
    MH_W4 m, MH_AF
%assign m m + 1
%endrep
%elif %1 == MF_Q4K
    ; the header (MH_QH..+3): d, dmin, q[0..11]; 32-block j = 2 (s & 3) + hf:
    ; j < 4: sc = q[j] & 63, m = q[j + 4] & 63; j >= 4: sc = (q[j + 4] & 15)
    ; | (q[j - 4] >> 6) << 4, m = (q[j + 4] >> 4) | (q[j] >> 6) << 4
    v_cvt_f32_f16_e64   v(MH_D), v(MH_QH)
    v_lshrrev_b32       v(14), k(16), v(MH_QH)
    v_cvt_f32_f16_e64   v(MH_N0), v(14)             ; dmin
    s_cmp_lt_u32        s(38), k(2)
    s_cbranch_scc0      %%hi
    v_bfe_u32           v(14), v(MH_QH + 1), v(20), k(6)
    v_bfe_u32           v(15), v(MH_QH + 2), v(20), k(6)
    s_branch            %%sc
%%hi:
    v_bfe_u32           v(14), v(MH_QH + 3), v(20), k(4)
    v_add_nc_u32        v(16), k(6), v(20)
    v_bfe_u32           v(17), v(MH_QH + 1), v(16), k(2)
    v_lshl_or_b32       v(14), v(17), k(4), v(14)
    v_add_nc_u32        v(18), k(4), v(20)
    v_bfe_u32           v(15), v(MH_QH + 3), v(18), k(4)
    v_bfe_u32           v(17), v(MH_QH + 2), v(16), k(2)
    v_lshl_or_b32       v(15), v(17), k(4), v(15)
%%sc:
    v_cvt_f32_u32       v(14), v(14)
    v_cvt_f32_u32       v(15), v(15)
    v_mul_f32           v(MH_DS0), v(MH_D), v(14)   ; sc d: exact
    v_mul_f32           v(MH_N1), v(MH_N0), v(15)   ; m dmin: exact
    v_xor_b32           v(MH_N1), lit(0x80000000), v(MH_N1)
%define MH_DSX MH_DS0
%define MH_NX MH_N1
%assign m 0
%rep 8
    v_lshrrev_b32       v(14), v(12), v(MH_QL + m)
    v_and_b32           v(14), lit(0x0F0F0F0F), v(14)   ; sc d q - m dmin
    MH_W4 m, MH_AF
%assign m m + 1
%endrep
%else
    v_cvt_f32_f16_e64   v(MH_DS0), v(MH_DR)
    v_mul_f32           v(MH_N0), lit(0xC3000000), v(MH_DS0) ; -128 d: exact
%define MH_DSX MH_DS0
%define MH_NX MH_N0
%assign m 0
%rep 8
    v_xor_b32           v(14), lit(0x80808080), v(MH_QL + m)  ; q + 128: d (q + 128) - 128 d
    MH_W4 m, MH_AF
%assign m m + 1
%endrep
%endif
    ; the tokens: x = fl(q xs) (q + 128 by the sign flip: fma(q + 128, xs,
    ; -128 xs), rounded once), then f16
    v_mul_f32           v(MH_N0), lit(0xC3000000), v(MH_XS)
%define MH_DSX MH_XS
%define MH_NX MH_N0
%assign m 0
%rep 8
    v_xor_b32           v(14), lit(0x80808080), v(MH_QB + m)
    MH_W4 m, MH_BF
%assign m m + 1
%endrep
%endmacro

%macro MH_STORE 0
%assign i 0
%rep 4
    ds_store_b128       v(4), v(MH_AF + 4 * i), 16 * i
%assign i i + 1
%endrep
%assign i 0
%rep 4
    ds_store_b128       v(5), v(MH_BF + 4 * i), 16 * i
%assign i i + 1
%endrep
%endmacro

; chunk kc's A operand (set a)
%macro MH_LDA 2
    ds_load_b128        v(MH_AOP + 8 * (%2)), v(10), 32 * (%1)
    ds_load_b128        v(MH_AOP + 8 * (%2) + 4), v(10), 32 * (%1) + 16
%endmacro
; tile tt's B operand of chunk kc (set b)
%macro MH_LDB 3
    ds_load_b128        v(MH_BOP + 8 * (%3)), v(11), 2304 * (%2) + 32 * (%1)
    ds_load_b128        v(MH_BOP + 8 * (%3) + 4), v(11), 2304 * (%2) + 32 * (%1) + 16
%endmacro

; a step: 4 chunks x 8 tiles, p = 8 kc + tt, the next operands loading
; meanwhile (B in three sets: the set a load overwrites was read two WMMAs
; before)
%macro MH_COMPUTE 0
    MH_LDA 0, 0
    MH_LDB 0, 0, 0
%assign p 0
%rep 32
%assign kc p >> 3
%assign tt p & 7
%if p < 31
%assign p1 p + 1
%if MH_SAFE && p >= 2
    ; the set p1 % 3 was WMMA p - 2's B: let it finish (at most one VALU
    ; write, WMMA p - 1, outstanding) before a load overwrites it
    s_waitcnt_depctr    0x1f9f
%endif
%if (p1 & 7) == 0
    MH_LDA p1 >> 3, (p1 >> 3) & 1
    MH_LDB p1 >> 3, p1 & 7, p1 % 3
    s_waitcnt           WAIT(63, 7, 4)
%else
    MH_LDB p1 >> 3, p1 & 7, p1 % 3
    s_waitcnt           WAIT(63, 7, 2)
%endif
%else
    s_waitcnt           WAIT_LGKM0
%endif
    v_wmma_f32_16x16x16_f16 v(MH_ACC + 8 * tt), v(MH_AOP + 8 * (kc & 1)), v(MH_BOP + 8 * (p % 3)), v(MH_ACC + 8 * tt)
%assign p p + 1
%endrep
%endmacro

%macro MH_KERNEL 1
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 x, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    s_load_b32          s(20), s(0), 64         ; s20 B
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(21), v(1)             ; wave w (0..7)
    v_and_b32           v(1), k(31), v(0)       ; l
    v_and_b32           v(2), k(15), v(1)       ; l % 16
    v_lshrrev_b32       v(3), k(4), v(1)        ; hh = l / 16
%assign i 0
%rep 64
    v_mov_b32           v(MH_ACC + i), k(0)
%assign i i + 1
%endrep
    s_lshl_b32          s(22), s(3), k(7)       ; row0
    s_lshl_b32          s(23), s(2), k(7)       ; token0
    s_waitcnt           WAIT_LGKM0
    s_sub_u32           s(24), s(20), k(1)      ; B - 1
    ; the weights: row_t = 16 w + l / 2, hf = l & 1
    s_lshl_b32          s(46), s(21), k(4)      ; 16 w
    v_lshrrev_b32       v(14), k(1), v(1)
    v_add_nc_u32        v(14), s(46), v(14)     ; row_t
    v_and_b32           v(15), k(1), v(1)       ; hf
    v_mul_u32_u24       v(4), lit(144), v(14)
    v_lshl_add_u32      v(4), v(15), k(6), v(4) ; LDS: row_t, + 64 hf
    v_mul_lo_u32        v(7), v(14), s(16)      ; qh, d: row_t stride
    v_lshl_add_u32      v(6), v(15), k(5), v(7) ; ql: + 32 hf
    v_lshl_add_u32      v(8), v(15), k(1), v(7) ; scales: + 2 hf
%if %1 == MF_Q6K
    v_lshlrev_b32       v(13), k(1), v(15)      ; 2 hf
%elif %1 == MF_Q4K
    v_lshlrev_b32       v(12), k(2), v(15)      ; 4 hf
    v_lshlrev_b32       v(13), k(3), v(15)      ; 8 hf
%endif
    ; the tokens: thread (token_t = 16 w + l / 2, hf) converts the token's
    ; 32-block 2 s + hf of a step (v14: token_t, v15: hf)
    v_mul_u32_u24       v(5), lit(144), v(14)
    v_lshl_add_u32      v(5), v(15), k(6), v(5)
    v_add_nc_u32        v(5), lit(MH_B), v(5)   ; LDS: token_t, + 64 hf
    v_add_nc_u32        v(16), s(23), v(14)
    v_min_u32           v(16), s(24), v(16)     ; min(token0 + token_t, B - 1)
    v_mul_lo_u32        v(17), v(16), s(15)
    v_lshl_add_u32      v(MH_BOQ), v(15), k(5), v(17)   ; codes: + 32 hf
    s_lshl_b32          s(43), s(18), k(2)      ; a block's xs row (4 ldb)
    v_mul_lo_u32        v(17), v(15), s(43)
    v_lshl_add_u32      v(MH_BOX), v(16), k(2), v(17)   ; xs: 4 token + hf 4 ldb
    s_lshl_b32          s(42), s(18), k(3)      ; two blocks' (8 ldb)
    ; compute reads: A row 16 w + l % 16, B token l % 16 of a tile
    v_add_nc_u32        v(18), s(46), v(2)
    v_mul_u32_u24       v(10), lit(144), v(18)
    v_mul_u32_u24       v(11), lit(144), v(2)
    v_add_nc_u32        v(11), lit(MH_B), v(11)
    s_mul_i32           s(46), s(22), s(16)
    SADD64              s(28), s(6), s(46)
%if %1 == MF_Q6K
    ; the planes: ql at 0, qh at K / 2, scales at 3 K / 4, d at 13 K / 16
    s_lshr_b32          s(47), s(15), k(1)
    SADD64              s(30), s(28), s(47)
    s_lshr_b32          s(47), s(15), k(2)
    SADD64              s(32), s(30), s(47)
    s_lshr_b32          s(47), s(15), k(4)
    SADD64              s(34), s(32), s(47)
%elif %1 == MF_Q4K
    ; the codes at 0, the headers at K / 2
    s_lshr_b32          s(47), s(15), k(1)
    SADD64              s(30), s(28), s(47)
%else
    ; the codes at 0, the scales at K
    SADD64              s(32), s(28), s(15)
%endif
    s_mov_b32           s(36), s(8)
    s_mov_b32           s(37), s(9)
    s_mov_b32           s(40), s(10)
    s_mov_b32           s(41), s(11)
    s_lshr_b32          s(25), s(15), k(6)      ; steps
    s_mov_b32           s(27), k(0)             ; the step loading
    MH_ISSUE %1
    MH_ADVANCE %1
    s_mov_b32           s(26), k(0)
.mhstep:
    s_waitcnt           WAIT_VM0
%if %1 == MF_Q6K
    s_and_b32           s(38), s(26), k(1)
    s_lshl_b32          s(38), s(38), k(2)      ; 4 (s & 1)
    v_add_nc_u32        v(12), s(38), v(13)
%elif %1 == MF_Q4K
    s_and_b32           s(38), s(26), k(3)      ; s & 3
    s_and_b32           s(39), s(26), k(1)
    s_lshl_b32          s(39), s(39), k(4)      ; 16 (s & 1)
    v_add_nc_u32        v(20), s(39), v(13)
%endif
    MH_DEQUANT %1
    s_barrier
    MH_STORE
    s_waitcnt           WAIT_LGKM0
    s_barrier
    s_add_u32           s(46), s(26), k(1)
    s_cmp_lt_u32        s(46), s(25)
    s_cbranch_scc0      .mhnext
    MH_ISSUE %1
    MH_ADVANCE %1
.mhnext:
    MH_COMPUTE
    s_add_u32           s(26), s(26), k(1)
    s_cmp_lt_u32        s(26), s(25)
    s_cbranch_scc1      .mhstep
    ; the last WMMAs' results are read by LDS stores, which do not wait for
    ; them as a VALU would: wait for every VALU write first
    s_waitcnt_depctr    DEPCTR_VA_VDST0
    s_barrier
    ; the epilogue (k_mm_f's): wave w's region 5120 w; tile tt's (i, l) to
    ; token 16 (tt % 4) + l % 16, row 2 i + l / 16 ([token][80 B]); read
    ; back: lane l takes token 8 k + l / 4, rows 4 (l % 4) .. + 3
%define MH_T MH_AOP
    v_mul_u32_u24       v(15), lit(80), v(2)
    s_mul_i32           s(46), s(21), lit(5120)
    v_lshlrev_b32       v(4), k(2), v(3)
    v_add_nc_u32        v(4), v(4), v(15)
    v_add_nc_u32        v(4), s(46), v(4)       ; write base
    v_lshrrev_b32       v(22), k(2), v(1)
    v_mul_u32_u24       v(5), lit(80), v(22)
    v_and_b32           v(23), k(3), v(1)
    v_lshlrev_b32       v(23), k(4), v(23)
    v_add3_u32          v(5), s(46), v(5), v(23) ; read base
    s_lshl_b32          s(46), s(21), k(4)
    s_add_u32           s(46), s(46), s(22)
    v_lshrrev_b32       v(23), k(2), v(23)
    v_add_nc_u32        v(6), s(46), v(23)      ; row
%assign hf 0
%rep 2
%assign tq 0
%rep 4
%assign i 0
%rep 8
    ds_store_b32        v(4), v(MH_ACC + 8 * (4 * hf + tq) + i), 1280 * tq + 8 * i
%assign i i + 1
%endrep
%assign tq tq + 1
%endrep
%assign kk 0
%rep 8
    ds_load_b128        v(MH_T), v(5), 640 * kk
    s_waitcnt           WAIT_LGKM0
%if 64 * hf + 8 * kk <= 64
    s_add_u32           s(47), s(23), k(64 * hf + 8 * kk)
%else
    s_add_u32           s(47), s(23), lit(64 * hf + 8 * kk)
%endif
    v_add_nc_u32        v(7), s(47), v(22)      ; token
    s_mov_b32           s(46), EXEC
    v_cmpx_gt_u32       s(20), v(7)
    v_mul_lo_u32        v(9), v(7), s(19)
    v_add_nc_u32        v(9), v(9), v(6)
    v_lshlrev_b32       v(9), k(2), v(9)
    s_cmp_eq_u32        s(17), k(0)
    s_cbranch_scc1      .mhst%[hf]_%[kk]
%assign i 0
%rep 4
    global_load_b32     v(MH_T + 4 + i), v(9), s(4), 4 * i
%assign i i + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign i 0
%rep 4
    v_add_f32           v(MH_T + i), v(MH_T + 4 + i), v(MH_T + i)
%assign i i + 1
%endrep
.mhst%[hf]_%[kk]:
%assign i 0
%rep 4
    global_store_b32    v(9), v(MH_T + i), s(4), 4 * i
%assign i i + 1
%endrep
    s_mov_b32           EXEC, s(46)
%assign kk kk + 1
%endrep
%assign hf hf + 1
%endrep
    KEND
%endmacro

KD k_mm_q6kh_kd, k_mm_q6kh, 72, 40960, 208, RSRC2_XY
    MH_KERNEL MF_Q6K
