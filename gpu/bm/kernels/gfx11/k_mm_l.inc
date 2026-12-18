; ============================================================================
; k_mm_q4kl, k_mm_q80l: fast mode's prompt GEMMs in llama.cpp's MMQ structure
; for RDNA3 (3f4c934: mmq.cuh mul_mat_q_process_tile, mmq-load-tiles.cuh
; load_tiles_q4_K / load_tiles_q8_0 in the mma data layout, mmq-config-
; rdna3.cuh: 128 threads, I = 64 rows, J = 128 tokens, K_vram 256). A
; 256-deep K step (one super-block):
;   the workgroup's 64 weight rows through LDS: a wave takes rows w,
;   w + 4, .., its 32 lanes one row's contiguous bytes, 4 bytes a lane
;   (Q4_K: the nibbles unpacked to int8 as they are stored, the row's
;   32-block scales as f32: fl(float(sc) d), fl(float(m) dmin));
;   the 128 tokens' codes 128 deep at a time, two halves, a wave's 32
;   lanes on one token's 128 contiguous code bytes (4 bytes a lane), the
;   half's xs (and -xsum) beside them;
;   load, barrier, compute, barrier, the second half's tokens, barrier,
;   compute, barrier: one stage, no loads in flight across the compute
;   (llama.cpp hides them with the other workgroups of the WGP: 41 / 37
;   KiB of LDS, three workgroups a WGP).
; Wave w computes rows 16 w .. 16 w + 15 against all 128 tokens (eight
; 16 x 16 tiles), with k_mm_f.inc's arithmetic in its order (per 32-block
; j: T_j exact by two WMMAs, acc = fma(float(T_j), fl(sd_j xs_j), acc),
; Q4_K: acc = fma(md_j, -xsum_j, acc)), so its outputs are the bytes of
; k_mm_q4kf / k_mm_q80f (the kernel cases' NumPy model is theirs).
;   grid (ceil(B / 128), M / 64), block 128, LDS 41984 (Q8_0 37888)
;   kernarg as k_mm_q80
; LDS: X [64 rows][272 B] at 0 (256 code bytes used); wave w's table at
; ML_TBL + ML_TBLW w (as k_mm_f's: sd of (block j, row r) at 64 j +
; 32 (r & 1) + 4 (r >> 1), md at +512); Y [128 tokens][144 B] at ML_Y
; (128 code bytes, then xs of the half's four blocks); Q4_K: -xsum
; [4 blocks][128 tokens] at ML_XN. The epilogue as k_mm_f's.
; ============================================================================
%include "mm_table.inc"

%define ML_XR           272             ; an X row's bytes (68 dwords: % 8 == 4)
%define ML_YR           144             ; a Y token's bytes (36 dwords)
%define ML_TBL          17408

%macro ML_REGS 1
%define ML_ACC          24              ; 8 tiles x 8
%define ML_AOP          88              ; A operand of a 32-block (8)
%define ML_BB           96              ; B operands: 2 sets x 8
%define ML_SD           112
%define ML_MD           120
%define ML_T            128
%define ML_TMP          136
%define ML_XB           145             ; 2 sets x {xs, xs, -xsum, -xsum}
%define ML_Z            161             ; eight 0x4B400000
%define ML_AO           169             ; the A loads' row offsets (16)
%define ML_YO           185             ; the Y loads' token offsets (32)
%define ML_STA          88              ; staging (the compute set's registers)
%if %1 == MF_Q4K
%define ML_TBLW         1024
%define ML_Y            21504
%define ML_XN           39936
%define ML_STH          104
%define ML_STY          108
%define ML_STX          140
%define ML_STN          144
%define ML_TT           146             ; MF_TABLE's temporaries (+2 .. +6)
%define ML_NA           16
%define ML_NY           40
%define ML_NL           6
%define ML_FL           2
%else
%define ML_TBLW         512
%define ML_Y            19456
%define ML_STH          120
%define ML_STY          122
%define ML_STX          154
%define ML_TT           158
%define ML_NA           32
%define ML_NY           36
%define ML_NL           4
%define ML_FL           3
%endif
%if (ML_T & 3) || (ML_SD & 3) || (ML_MD & 3) || ((ML_XB & 3) != 1)
    %error "k_mm_l: the registers' banks"
%endif
%endmacro

; the n-th of a half's token loads: codes 0..31, xs 32..35, xsum 36..39
%macro ML_YLD 1
%if %1 < 32
    global_load_b32     v(ML_STY + %1), v(ML_YO + %1), s(32)
%elif %1 < 36
%if %1 == 32
    s_mov_b32           s(40), s(34)
    s_mov_b32           s(41), s(35)
%else
    SADD64              s(40), s(40), s(38)
%endif
    global_load_b32     v(ML_STX + %1 - 32), v(8), s(40)
%else
%if %1 == 36
    s_mov_b32           s(42), s(36)
    s_mov_b32           s(43), s(37)
%else
    SADD64              s(42), s(42), s(38)
%endif
    global_load_b32     v(ML_STN + %1 - 36), v(8), s(42)
%endif
%endmacro

; a half's loads to LDS (h = 0: the step's weight rows and their table too)
%macro ML_LOADS 2                       ; type, h
%if %2 == 0
%assign ii 0
%rep 16
%if %1 == MF_Q4K
    global_load_b32     v(ML_STA + ii), v(ML_AO + ii), s(28)
%else
    global_load_b32     v(ML_STA + 2 * ii), v(ML_AO + ii), s(28)
    global_load_b32     v(ML_STA + 2 * ii + 1), v(ML_AO + ii), s(28), 128
%endif
%assign ii ii + 1
%endrep
%if %1 == MF_Q4K
    global_load_b128    v(ML_STH), v(9), s(30)
%else
    global_load_b64     v(ML_STH), v(9), s(30)
%endif
%assign ML_N1 ML_NY
%if ML_NA + 1 + ML_NY > 63
%assign ML_N1 63 - ML_NA - 1
%endif
%else
%assign ML_N1 ML_NY
%endif
%assign nn 0
%rep ML_N1
    ML_YLD nn
%assign nn nn + 1
%endrep
%if %2 == 0
    s_waitcnt           WAIT(ML_N1, 7, 63)
%assign ii 0
%rep 16
%if %1 == MF_Q4K
    ; lo nibbles: block 2 g ints 16 g + l % 8 (l / 8 = g), hi: + 8
    v_lshrrev_b32       v(14 + (ii & 3)), k(4), v(ML_STA + ii)
    v_and_b32           v(14 + (ii & 3)), lit(0x0F0F0F0F), v(14 + (ii & 3))
    v_and_b32           v(ML_STA + ii), lit(0x0F0F0F0F), v(ML_STA + ii)
    ds_store_b32        v(4), v(ML_STA + ii), 4 * ML_XR * ii
    ds_store_b32        v(4), v(14 + (ii & 3)), 4 * ML_XR * ii + 32
%else
    ds_store_b32        v(4), v(ML_STA + 2 * ii), 4 * ML_XR * ii
    ds_store_b32        v(4), v(ML_STA + 2 * ii + 1), 4 * ML_XR * ii + 128
%endif
%assign ii ii + 1
%endrep
%define MF_HDR ML_STH
%define MF_TMP ML_TT
    MF_TABLE %1
%endif
%rep ML_NY - ML_N1
    ML_YLD nn
%assign nn nn + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign it 0
%rep 32
    ds_store_b32        v(5), v(ML_STY + it), 4 * ML_YR * it
%assign it it + 1
%endrep
%assign jx 0
%rep 4
    ds_store_b32        v(6), v(ML_STX + jx), 4 * jx
%if %1 == MF_Q4K
    v_xor_b32           v(ML_STN + jx), lit(0x80000000), v(ML_STN + jx)
    ds_store_b32        v(7), v(ML_STN + jx), 512 * jx
%endif
%assign jx jx + 1
%endrep
%endmacro

; tile %2's B operands and its tokens' scales (32-block jj of the half) to set %3
%macro ML_LOADT 3                       ; type, tile, set
    ds_load_b128        v(ML_BB + 8 * (%3)), v(11), 16 * ML_YR * (%2) + 32 * jj
    ds_load_b128        v(ML_BB + 8 * (%3) + 4), v(11), 16 * ML_YR * (%2) + 32 * jj + 16
    ds_load_b32         v(ML_XB + 4 * (%3)), v(11), 16 * ML_YR * (%2) + 128 + 4 * jj
    ds_load_b32         v(ML_XB + 4 * (%3) + 1), v(11), 16 * ML_YR * (%2) + 128 + 4 * jj
%if %1 == MF_Q4K
    ds_load_b32         v(ML_XB + 4 * (%3) + 2), v(12), 512 * jj + 64 * (%2)
    ds_load_b32         v(ML_XB + 4 * (%3) + 3), v(12), 512 * jj + 64 * (%2)
%endif
%endmacro

; a half's compute: 32-blocks j = 4 h + jj, jj = 0..3, in order
%macro ML_COMPUTE 2                     ; type, h
%assign jj 0
%rep 4
%assign j 4 * (%2) + jj
    ds_load_b128        v(ML_AOP), v(10), 32 * j
    ds_load_b128        v(ML_AOP + 4), v(10), 32 * j + 16
    ds_load_b128        v(ML_SD), v(13), 64 * j
    ds_load_b128        v(ML_SD + 4), v(13), 64 * j + 16
%if %1 == MF_Q4K
    ds_load_b128        v(ML_MD), v(13), 512 + 64 * j
    ds_load_b128        v(ML_MD + 4), v(13), 512 + 64 * j + 16
%endif
    ML_LOADT %1, 0, 0
%assign tt 0
%rep 8
%assign cs tt & 1
%if tt < 7
    ML_LOADT %1, tt + 1, 1 - cs
    s_waitcnt           WAIT(63, 7, ML_NL)
%else
    s_waitcnt           WAIT_LGKM0
%endif
    v_wmma_i32_16x16x16_iu8 v(ML_T), v(ML_AOP), v(ML_BB + 8 * cs), v(ML_Z), ML_FL
    v_wmma_i32_16x16x16_iu8 v(ML_T), v(ML_AOP + 4), v(ML_BB + 8 * cs + 4), v(ML_T), ML_FL
    ; as k_mm_f: float(T) by the add (exact), S = sd xs, acc += float(T) S,
    ; Q4_K: acc += md (-xsum); rows i and i + 1 a dual issue
%define ML_X (ML_XB + 4 * cs)
%assign i 0
%rep 4
    v_dual add_f32, v(ML_T + i), s(54), v(ML_T + i), add_f32, v(ML_T + i + 1), s(54), v(ML_T + i + 1)
%assign i i + 2
%endrep
%assign i 0
%rep 4
%if i & 2
%define ML_XC v(ML_X)
%else
%define ML_XC v(ML_X + 1)
%endif
    v_dual mul_f32, v(ML_TMP + i), v(ML_SD + i), ML_XC, mul_f32, v(ML_TMP + i + 1), ML_XC, v(ML_SD + i + 1)
%assign i i + 2
%endrep
%assign i 0
%rep 4
    v_dual fmac_f32, v(ML_ACC + 8 * tt + i), v(ML_T + i), v(ML_TMP + i), fmac_f32, v(ML_ACC + 8 * tt + i + 1), v(ML_T + i + 1), v(ML_TMP + i + 1)
%assign i i + 2
%endrep
%if %1 == MF_Q4K
%assign i 0
%rep 4
%if i & 2
%define ML_NC v(ML_X + 3)
%else
%define ML_NC v(ML_X + 2)
%endif
    v_dual fmac_f32, v(ML_ACC + 8 * tt + i), v(ML_MD + i), ML_NC, fmac_f32, v(ML_ACC + 8 * tt + i + 1), ML_NC, v(ML_MD + i + 1)
%assign i i + 2
%endrep
%endif
%assign tt tt + 1
%endrep
%assign jj jj + 1
%endrep
%endmacro

%macro ML_KERNEL 1
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    s_load_b32          s(20), s(0), 64         ; s20 B
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(21), v(1)             ; wave w
    v_and_b32           v(1), k(31), v(0)       ; l
    v_and_b32           v(2), k(15), v(1)       ; l % 16
    v_lshrrev_b32       v(3), k(4), v(1)        ; hh = l / 16
    v_cmp_ne_u32        k(0), v(3)              ; vcc: hh (MF_TABLE)
%assign i 0
%rep 8
    v_mov_b32           v(ML_Z + i), lit(0x4B400000)
%assign i i + 1
%endrep
    s_mov_b32           s(54), lit(0xCB400000)  ; -1.5 2^23
%assign i 0
%rep 64
    v_mov_b32           v(ML_ACC + i), k(0)
%assign i i + 1
%endrep
    s_lshl_b32          s(22), s(3), k(6)       ; row0
    s_lshl_b32          s(23), s(2), k(7)       ; token0
    s_waitcnt           WAIT_LGKM0
    s_sub_u32           s(24), s(20), k(1)      ; B - 1
    v_lshlrev_b32       v(14), k(2), v(1)       ; 4 l
    ; X stores: row w + 4 ii (+ 4 ML_XR ii), Q4_K ints 16 (l / 8) + l % 8 (and + 8), Q8_0 ints l (and + 32)
    s_mul_i32           s(46), s(21), lit(ML_XR)
%if %1 == MF_Q4K
    v_lshrrev_b32       v(15), k(3), v(1)
    v_lshlrev_b32       v(15), k(6), v(15)
    v_and_b32           v(16), k(7), v(1)
    v_lshl_add_u32      v(15), v(16), k(2), v(15)
    v_add_nc_u32        v(4), s(46), v(15)
%else
    v_add_nc_u32        v(4), s(46), v(14)
%endif
    ; Y stores: token 4 it + w, int l; xs: token t' = 32 w + l, xs of block jj at + 4 jj; -xsum
    s_mul_i32           s(46), s(21), lit(ML_YR)
    s_add_u32           s(46), s(46), lit(ML_Y)
    v_add_nc_u32        v(5), s(46), v(14)
    s_lshl_b32          s(47), s(21), k(5)
    v_add_nc_u32        v(15), s(47), v(1)      ; t'
    v_mul_u32_u24       v(6), lit(ML_YR), v(15)
    v_add_nc_u32        v(6), lit(ML_Y + 128), v(6)
%if %1 == MF_Q4K
    v_lshlrev_b32       v(7), k(2), v(15)
    v_add_nc_u32        v(7), lit(ML_XN), v(7)
%endif
    ; xs / xsum loads: 4 min(token0 + t', B - 1)
    v_add_nc_u32        v(8), s(23), v(15)
    v_min_u32           v(8), s(24), v(8)
    v_lshlrev_b32       v(8), k(2), v(8)
    ; the table's headers: row 16 w + l % 16 (Q8_0: + 8 hh, its four f16 scales)
    s_lshl_b32          s(47), s(21), k(4)      ; 16 w
    v_add_nc_u32        v(15), s(47), v(2)
    v_mul_lo_u32        v(9), v(15), s(16)
%if %1 == MF_Q80
    v_lshlrev_b32       v(16), k(3), v(3)
    v_add_nc_u32        v(9), v(9), v(16)
%endif
    ; compute reads: A row 16 w + l % 16; B token l % 16 of a tile; -xsum
    v_mul_u32_u24       v(10), lit(ML_XR), v(15)
    v_mul_u32_u24       v(11), lit(ML_YR), v(2)
    v_add_nc_u32        v(11), lit(ML_Y), v(11)
%if %1 == MF_Q4K
    v_lshlrev_b32       v(12), k(2), v(2)
    v_add_nc_u32        v(12), lit(ML_XN), v(12)
%endif
    ; the table: read base tbl + 32 hh, write base tbl + 32 (r & 1) + 4 (r >> 1) + 256 hh
    s_mul_i32           s(46), s(21), lit(ML_TBLW)
    s_add_u32           s(46), s(46), lit(ML_TBL)
    v_lshlrev_b32       v(16), k(5), v(3)
    v_add_nc_u32        v(13), s(46), v(16)
    v_and_b32           v(22), k(1), v(2)
    v_lshlrev_b32       v(22), k(5), v(22)
    v_lshrrev_b32       v(23), k(1), v(2)
    v_lshl_add_u32      v(22), v(23), k(2), v(22)
    v_lshlrev_b32       v(23), k(8), v(3)
    v_add3_u32          v(19), s(46), v(22), v(23)
    ; the A loads' offsets: row w + 4 ii, + 4 l
%assign ii 0
%rep 16
    s_add_u32           s(46), s(21), k(4 * ii)
    s_mul_i32           s(46), s(46), s(16)
    v_add_nc_u32        v(ML_AO + ii), s(46), v(14)
%assign ii ii + 1
%endrep
    ; the Y loads' offsets: min(token0 + 4 it + w, B - 1) K + 4 l
%assign it 0
%rep 32
    s_add_u32           s(46), s(23), s(21)
%if 4 * it <= 64
    s_add_u32           s(46), s(46), k(4 * it)
%else
    s_add_u32           s(46), s(46), lit(4 * it)
%endif
    s_min_u32           s(46), s(46), s(24)
    s_mul_i32           s(46), s(46), s(15)
    v_add_nc_u32        v(ML_YO + it), s(46), v(14)
%assign it it + 1
%endrep
    ; the bases: A, its headers / scales, q8, xs, xsum
    s_mul_i32           s(46), s(22), s(16)
    SADD64              s(28), s(6), s(46)
%if %1 == MF_Q4K
    s_lshr_b32          s(47), s(15), k(1)      ; K / 2
%else
    s_mov_b32           s(47), s(15)            ; K
%endif
    SADD64              s(30), s(28), s(47)
    s_mov_b32           s(32), s(8)
    s_mov_b32           s(33), s(9)
    s_mov_b32           s(34), s(10)
    s_mov_b32           s(35), s(11)
    s_mov_b32           s(36), s(12)
    s_mov_b32           s(37), s(13)
    s_lshl_b32          s(38), s(18), k(2)      ; a block's xs row (4 ldb)
    s_lshl_b32          s(39), s(18), k(4)      ; a half's (16 ldb)
    s_lshr_b32          s(25), s(15), k(8)      ; steps
    s_mov_b32           s(26), k(0)
.mlstep:
    ML_LOADS %1, 0
    s_waitcnt           WAIT_LGKM0
    s_barrier
    ML_COMPUTE %1, 0
    s_barrier
    SADD64              s(32), s(32), lit(128)
    SADD64              s(34), s(34), s(39)
    SADD64              s(36), s(36), s(39)
    ML_LOADS %1, 1
    s_waitcnt           WAIT_LGKM0
    s_barrier
    ML_COMPUTE %1, 1
    s_barrier
    SADD64              s(32), s(32), lit(128)
    SADD64              s(34), s(34), s(39)
    SADD64              s(36), s(36), s(39)
%if %1 == MF_Q4K
    SADD64              s(28), s(28), lit(128)
%else
    SADD64              s(28), s(28), lit(256)
%endif
    SADD64              s(30), s(30), k(16)
    s_add_u32           s(26), s(26), k(1)
    s_cmp_lt_u32        s(26), s(25)
    s_cbranch_scc1      .mlstep
    ; the epilogue (k_mm_f's): wave w's region 5120 w; tile tt's (i, l) to
    ; token 16 (tt % 4) + l % 16, row 2 i + l / 16 ([token][80 B]); read
    ; back: lane l takes token 8 k + l / 4, rows 4 (l % 4) .. + 3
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
    ; row: row0 + 16 w + 4 (l % 4)
    s_lshl_b32          s(46), s(21), k(4)
    s_add_u32           s(46), s(46), s(22)
    v_lshrrev_b32       v(23), k(2), v(23)
    v_add_nc_u32        v(6), s(46), v(23)
%assign hf 0
%rep 2
%assign tq 0
%rep 4
%assign i 0
%rep 8
    ds_store_b32        v(4), v(ML_ACC + 8 * (4 * hf + tq) + i), 1280 * tq + 8 * i
%assign i i + 1
%endrep
%assign tq tq + 1
%endrep
%assign kk 0
%rep 8
    ds_load_b128        v(ML_T), v(5), 640 * kk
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
    s_cbranch_scc1      .mlst%[hf]_%[kk]
%assign i 0
%rep 4
    global_load_b32     v(ML_T + 4 + i), v(9), s(4), 4 * i
%assign i i + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign i 0
%rep 4
    v_add_f32           v(ML_T + i), v(ML_T + 4 + i), v(ML_T + i)
%assign i i + 1
%endrep
.mlst%[hf]_%[kk]:
%assign i 0
%rep 4
    global_store_b32    v(9), v(ML_T + i), s(4), 4 * i
%assign i i + 1
%endrep
    s_mov_b32           EXEC, s(46)
%assign kk kk + 1
%endrep
%assign hf hf + 1
%endrep
    KEND
%endmacro

ML_REGS MF_Q4K
KD k_mm_q4kl_kd, k_mm_q4kl, 72, 41984, 224, RSRC2_XY
    ML_KERNEL MF_Q4K

ML_REGS MF_Q80
KD k_mm_q80l_kd, k_mm_q80l, 72, 37888, 224, RSRC2_XY
    ML_KERNEL MF_Q80
