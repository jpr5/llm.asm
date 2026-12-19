; ============================================================================
; k_mm_q80 (gfx10): a prompt chunk's matrix product, Q8_0 rows (the pack's
; rows or exact mode's prompt rows: K int8, then K/32 fp16 scales) x
; FMT_Q8E rows, by v_dot4_i32_i8 (RDNA2 has no WMMA), keeping docs/EXACT.md's
; steps per (row, token) as gfx11's k_mm_q80 does: T_b exact (eight dot4s a
; 32-block), s_b = fl(ws_b xs_b), F[b mod 4] = fma(float(T_b), s_b,
; F[b mod 4]) in order of b, out = fl(fl(fl(F0 + F1) + fl(F2 + F3)) + 0);
; ADD: fl(out + y). K a multiple of 128, M of 32. The same kernel arguments,
; grid, block and LDS as gfx11's, so its rows and cases serve.
;
; A workgroup is a tile of 32 rows x 32 tokens; its four waves split the K
; loop by residue class: wave p runs blocks b = p (mod 4), in order, so each
; (row, token) of the tile has its chain F[p] in wave p's registers. Lane l
; is row l of the tile and VGPR F + i its token i: a lane loads its row's
; block (32 codes, the scale) itself; the 32 tokens' block (32 codes and xs
; each) goes through the wave's own 1,280 bytes of LDS (lane t stores token
; t's), from which every lane reads token i's at one address (LDS
; broadcast), a token ahead. After the loop the four chains meet in LDS (a
; barrier first: the staging areas lie under the combine) and wave q writes
; tokens 8 q .. 8 q + 7 of the tile.
;   grid (ceil(B / 32), M / 32), block 128, LDS 16384
;   kernarg +0 out  +8 W  +16 q8  +24 xs  +32 xsum  +40 u32 M  +44 u32 K
;   +48 u32 W row stride  +52 u32 add  +56 u32 ldb  +60 u32 ldy (floats)
;   +64 u32 B
; ============================================================================
%define MQ_F            32              ; F of tokens 0..31
%define MQ_W            64              ; the row's block: 8 dwords of codes
%define MQ_WS           72              ; its scale
%define MQ_A            73              ; this lane's token's block: 8 dwords
%define MQ_XS           81              ; and its xs
%define MQ_X            84              ; token i's block from LDS: 2 x (8 + xs)
%define MQ_T            104             ; T, float(T), s
%define MQ_LB           108             ; the wave's staging base (uniform)

; MQ_LDT i, buf: token i's block and xs from the staging area into buffer buf
%macro MQ_LDT 2
    ds_load_b128        v(MQ_X + 10 * (%2)), v(MQ_LB), 32 * (%1)
    ds_load_b128        v(MQ_X + 10 * (%2) + 4), v(MQ_LB), 32 * (%1) + 16
    ds_load_b32         v(MQ_X + 10 * (%2) + 8), v(MQ_LB), 1024 + 4 * (%1)
%endmacro
; MQ_TOK i, buf: F[i] = fma(float(T), fl(ws xs_i), F[i])
%macro MQ_TOK 2
    v_dot4_i32_iu8      v(MQ_T), v(MQ_W), v(MQ_X + 10 * (%2)), k(0), 3
%assign d 1
%rep 7
    v_dot4_i32_iu8      v(MQ_T), v(MQ_W + d), v(MQ_X + 10 * (%2) + d), v(MQ_T), 3
%assign d d + 1
%endrep
    v_cvt_f32_i32       v(MQ_T + 1), v(MQ_T)
    v_mul_f32           v(MQ_T + 2), v(MQ_X + 10 * (%2) + 8), v(MQ_WS)   ; s_b = fl(xs ws)
    v_fmac_f32          v(MQ_F + (%1)), v(MQ_T + 1), v(MQ_T + 2)
%endmacro

KD k_mm_q80_kd, k_mm_q80, 72, 16384, 112, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    s_load_b32          s(20), s(0), 64         ; s20 B
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(21), v(1)             ; wave p
    v_and_b32           v(2), k(31), v(0)       ; lane l
%assign i 0
%rep 32
    v_mov_b32           v(MQ_F + i), k(0)
%assign i i + 1
%endrep
    s_lshl_b32          s(22), s(3), k(5)       ; row0
    s_lshl_b32          s(23), s(2), k(5)       ; token0
    s_waitcnt           WAIT_LGKM0
    ; per lane: its row's offset; its token's (token0 + l, past B: B - 1)
    ; code and xs offsets; the wave's staging base and this lane's slots in it
    v_add_nc_u32        v(5), s(22), v(2)
    v_mul_lo_u32        v(5), v(5), s(16)       ; row stride
    s_sub_u32           s(24), s(20), k(1)
    v_add_nc_u32        v(7), s(23), v(2)
    v_min_u32           v(7), s(24), v(7)
    v_lshlrev_b32       v(9), k(2), v(7)        ; 4 token
    v_mul_lo_u32        v(7), v(7), s(15)       ; token K
    s_mul_i32           s(31), s(21), lit(1280)
    v_mov_b32           v(MQ_LB), s(31)
    v_lshl_add_u32      v(10), v(2), k(5), v(MQ_LB)     ; codes slot: base + 32 l
    v_lshl_add_u32      v(11), v(2), k(2), v(MQ_LB)     ; xs slot: base + 1024 + 4 l
    v_add_nc_u32        v(11), lit(1024), v(11)
    ; this wave's blocks: b = p, p + 4, .. < K / 32
    s_lshr_b32          s(25), s(15), k(5)      ; blocks
    s_mov_b32           s(26), s(21)            ; b
    s_lshl_b32          s(27), s(18), k(4)      ; xs step: 4 blocks of ldb floats
    s_lshl_b32          s(28), s(18), k(2)
    s_mul_i32           s(28), s(28), s(21)     ; xs of block p
    s_lshl_b32          s(29), s(21), k(5)      ; codes of block p
    s_lshl_b32          s(30), s(21), k(1)
    s_add_u32           s(30), s(30), s(15)     ; scales of block p (K + 2 b)
.blk:
    s_cmp_ge_u32        s(26), s(25)
    s_cbranch_scc1      .comb
    SADD64              s(32), s(6), s(29)      ; W + 32 b
    SADD64              s(34), s(6), s(30)      ; W + K + 2 b
    SADD64              s(36), s(8), s(29)      ; q8 + 32 b
    SADD64              s(38), s(10), s(28)     ; xs + 4 b ldb
    global_load_b128    v(MQ_W), v(5), s(32)
    global_load_b128    v(MQ_W + 4), v(5), s(32), 16
    global_load_u16     v(MQ_WS), v(5), s(34)
    global_load_b128    v(MQ_A), v(7), s(36)
    global_load_b128    v(MQ_A + 4), v(7), s(36), 16
    global_load_b32     v(MQ_XS), v(9), s(38)
    s_waitcnt           WAIT_VM0
    ds_store_b128       v(10), v(MQ_A)
    ds_store_b128       v(10), v(MQ_A + 4), 16
    ds_store_b32        v(11), v(MQ_XS)
    v_cvt_f32_f16       v(MQ_WS), v(MQ_WS)
    s_waitcnt           WAIT_LGKM0
    MQ_LDT              0, 0
%assign i 0
%rep 32
%if i < 31
    MQ_LDT              i + 1, (i + 1) & 1
    s_waitcnt           WAIT(63, 7, 3)          ; token i's three loads are in
%else
    s_waitcnt           WAIT_LGKM0
%endif
    MQ_TOK              i, i & 1
%assign i i + 1
%endrep
    s_add_u32           s(26), s(26), k(4)
    s_add_u32           s(29), s(29), lit(128)
    s_add_u32           s(30), s(30), k(8)
    s_add_u32           s(28), s(28), s(27)
    s_branch            .blk
.comb:
    s_barrier                                   ; every wave is done with its staging area
    ; the chains to LDS: wave p's F of token i at ((p 32 + i) 32 + lane) 4
    s_lshl_b32          s(31), s(21), k(12)
    v_lshl_add_u32      v(12), v(2), k(2), s(31)
%assign i 0
%rep 32
    ds_store_b32        v(12), v(MQ_F + i), 128 * i
%assign i i + 1
%endrep
    s_waitcnt           WAIT_LGKM0
    s_barrier
    ; wave q: tokens i = 8 q .. 8 q + 7 of the tile, all 32 rows; F0 .. F3
    ; from the four waves
    v_lshlrev_b32       v(13), k(2), v(2)       ; 4 lane
    v_add_nc_u32        v(14), s(22), v(2)      ; row
%assign i 0
%rep 8
    s_lshl_b32          s(44), s(21), k(10)     ; token 8 q + i: (8 q + i) 128
%if i
    s_add_u32           s(44), s(44), lit(128 * i)
%endif
    v_add_nc_u32        v(15), s(44), v(13)
    ds_load_b32         v(16), v(15)
    ds_load_b32         v(17), v(15), 4096
    ds_load_b32         v(18), v(15), 8192
    ds_load_b32         v(19), v(15), 12288
    s_waitcnt           WAIT_LGKM0
    v_add_f32           v(16), v(16), v(17)     ; F0 + F1
    v_add_f32           v(18), v(18), v(19)     ; F2 + F3
    v_add_f32           v(16), v(16), v(18)
    v_add_f32           v(16), k(0), v(16)      ; + t (+0)
    ; token 8 q + i of the tile, if < B (uniform)
    s_lshl_b32          s(45), s(21), k(3)
    s_add_u32           s(45), s(45), s(23)
%if i
    s_add_u32           s(45), s(45), k(i)
%endif
    s_cmp_ge_u32        s(45), s(20)
    s_cbranch_scc1      .done
    s_mul_i32           s(46), s(45), s(19)     ; token ldy
    v_add_nc_u32        v(20), s(46), v(14)
    v_lshlrev_b32       v(20), k(2), v(20)
    s_cmp_eq_u32        s(17), k(0)
    s_cbranch_scc1      .st%[i]
    global_load_b32     v(21), v(20), s(4)
    s_waitcnt           WAIT_VM0
    v_add_f32           v(16), v(21), v(16)
.st%[i]:
    global_store_b32    v(20), v(16), s(4)
%assign i i + 1
%endrep
.done:
    KEND
