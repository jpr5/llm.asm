; ============================================================================
; k_mm_q4k (gfx10): a prompt chunk's matrix product, Q4_K rows (the pack's:
; code bytes, then the GGUF headers) x FMT_Q8E rows, by v_dot4_i32_i8 (no
; WMMA on RDNA2), keeping docs/EXACT.md's Q4_K steps per (row, token) as
; gfx11's k_mm_q4k does: T_j exact (codes 0..15, activations signed),
; S_j = fl(fl(float(sc_j) d) xs_j), M_j = fl(float(m_j) dmin),
; F[j mod 4] = fma(float(T_j), S_j, F[j mod 4]),
; G[j mod 4] = fma(M_j, xsum_j, G[j mod 4]), j in order; out =
; fl(fl(fl(F0 + F1) + fl(F2 + F3)) - fl(fl(G0 + G1) + fl(G2 + G3))); ADD:
; fl(out + y). K a multiple of 256, M of 32; gfx11's arguments, grid,
; block and LDS.
;
; A 32 x 32 tile, k_mm_q80's (gfx10) shape: wave p runs the 32-blocks
; j = p (mod 4) in order (in super-block s: sub-blocks p, then p + 4; code
; group p / 2, then 2 + p / 2; nibble p & 1), lane l is row l and VGPR
; F + i, G + i token i; a lane decodes its row's sc, m (p < 4 and p + 4
; forms) from the header and keeps fl(float(sc) d) and M; the 32 tokens'
; codes, xs and xsum go through the wave's 1,280 bytes of LDS and are read
; back a token ahead at one address. At the end F, then G, meet in LDS
; (16 KiB): wave p's token i at (p 32 + i) 128 + 4 lane.
;   grid (ceil(B / 32), M / 32), block 128, LDS 16384
;   kernarg as k_mm_q80
; ============================================================================
%define M4_F            32              ; F of tokens 0..31
%define M4_G            64              ; G of tokens 0..31
%define M4_W            96              ; the row's sub-block: 8 dwords of codes (0..15)
%define M4_R            104             ; fl(float(sc) d)
%define M4_M            105             ; M = fl(float(m) dmin)
%define M4_H            108             ; the row's header (d|dmin, q0..3, q4..7, q8..11)
%define M4_A            112             ; this lane's token: 8 dwords, xs, xsum
%define M4_X            122             ; token i from LDS: 2 x (8 + xs + xsum)
%define M4_T            146             ; T, float(T), S, scratch
%define M4_LB           150             ; the wave's staging base (uniform)

%macro M4_LDT 2                         ; token %1 into buffer %2
    ds_load_b128        v(M4_X + 12 * (%2)), v(M4_LB), 32 * (%1)
    ds_load_b128        v(M4_X + 12 * (%2) + 4), v(M4_LB), 32 * (%1) + 16
    ds_load_b64         v(M4_X + 12 * (%2) + 8), v(M4_LB), 1024 + 8 * (%1)
%endmacro
%macro M4_TOK 2                         ; F[i], G[i] of token %1 (buffer %2)
    v_dot4_i32_iu8      v(M4_T), v(M4_W), v(M4_X + 12 * (%2)), k(0), 3
%assign d 1
%rep 7
    v_dot4_i32_iu8      v(M4_T), v(M4_W + d), v(M4_X + 12 * (%2) + d), v(M4_T), 3
%assign d d + 1
%endrep
    v_cvt_f32_i32       v(M4_T + 1), v(M4_T)
    v_mul_f32           v(M4_T + 2), v(M4_R), v(M4_X + 12 * (%2) + 8)       ; S = fl(fl(sc d) xs)
    v_fmac_f32          v(M4_F + (%1)), v(M4_T + 1), v(M4_T + 2)
    v_fmac_f32          v(M4_G + (%1)), v(M4_M), v(M4_X + 12 * (%2) + 9)    ; G = fma(M, xsum, G)
%endmacro

; M4_BLOCK h: sub-block jj = p + 4 h of super-block s: s(29) 128 s, s(30)
; 16 s, s(28) activations-and-xs block index (j = 8 s + jj)
%macro M4_BLOCK 1
    ; the row's 32 codes of group g (32 bytes), the header
    SADD64              s(32), s(6), s(29)      ; W + 128 s
%if %1 == 0
    s_add_u32           s(32), s(32), s(40)     ; + 32 (p / 2)
%else
    s_add_u32           s(32), s(32), s(41)     ; + 32 (2 + p / 2)
%endif
    s_addc_u32          s(33), s(33), k(0)
    SADD64              s(34), s(6), s(30)      ; W + 16 s (+ v(6): row + K / 2)
    ; the lane's token's codes (q8 + token K + 32 j), xs and xsum (4 (j ldb + token))
    s_lshl_b32          s(36), s(28), k(5)
%if %1
    s_add_u32           s(36), s(36), lit(128)  ; j + 4
%endif
    SADD64              s(36), s(8), s(36)
    s_mul_i32           s(38), s(28), s(18)
%if %1
    s_lshl_b32          s(39), s(18), k(2)
    s_add_u32           s(38), s(38), s(39)
%endif
    s_lshl_b32          s(38), s(38), k(2)
    SADD64              s(42), s(10), s(38)     ; xs
    SADD64              s(44), s(12), s(38)     ; xsum
    global_load_b128    v(M4_W), v(5), s(32)
    global_load_b128    v(M4_W + 4), v(5), s(32), 16
    global_load_b128    v(M4_H), v(6), s(34)
    global_load_b128    v(M4_A), v(7), s(36)
    global_load_b128    v(M4_A + 4), v(7), s(36), 16
    global_load_b32     v(M4_A + 8), v(9), s(42)
    global_load_b32     v(M4_A + 9), v(9), s(44)
    s_waitcnt           WAIT_VM0
    ds_store_b128       v(10), v(M4_A)
    ds_store_b128       v(10), v(M4_A + 4), 16
    ds_store_b64        v(11), v(M4_A + 8)
    ; the codes: nibble p & 1 of each byte
%assign d 0
%rep 8
    v_lshrrev_b32       v(M4_W + d), s(46), v(M4_W + d)
    v_and_b32           v(M4_W + d), lit(0x0f0f0f0f), v(M4_W + d)
%assign d d + 1
%endrep
    ; sc, m of sub-block p (h = 0: q[p] & 63, q[p + 4] & 63) or p + 4 (h = 1:
    ; (q[p + 8] & 15) | (q[p] >> 6) << 4, (q[p + 8] >> 4) | (q[p + 4] >> 6) << 4)
    v_bfe_u32           v(M4_T), v(M4_H + 1), s(47), k(8)       ; q[p]
    v_bfe_u32           v(M4_T + 1), v(M4_H + 2), s(47), k(8)   ; q[p + 4]
%if %1 == 0
    v_and_b32           v(M4_R), k(63), v(M4_T)
    v_and_b32           v(M4_M), k(63), v(M4_T + 1)
%else
    v_bfe_u32           v(M4_T + 2), v(M4_H + 3), s(47), k(8)   ; q[p + 8]
    v_lshrrev_b32       v(M4_T), k(6), v(M4_T)
    v_and_b32           v(M4_R), k(15), v(M4_T + 2)
    v_lshl_or_b32       v(M4_R), v(M4_T), k(4), v(M4_R)
    v_lshrrev_b32       v(M4_T + 1), k(6), v(M4_T + 1)
    v_lshrrev_b32       v(M4_M), k(4), v(M4_T + 2)
    v_lshl_or_b32       v(M4_M), v(M4_T + 1), k(4), v(M4_M)
%endif
    v_cvt_f32_f16_e64   v(M4_T), v(M4_H)                        ; d (e64: an f16 source past v127 is not e32-encodable on gfx11+)
    v_lshrrev_b32       v(M4_T + 1), k(16), v(M4_H)
    v_cvt_f32_f16_e64   v(M4_T + 1), v(M4_T + 1)                ; dmin
    v_cvt_f32_u32       v(M4_R), v(M4_R)
    v_mul_f32           v(M4_R), v(M4_R), v(M4_T)               ; fl(float(sc) d)
    v_cvt_f32_u32       v(M4_M), v(M4_M)
    v_mul_f32           v(M4_M), v(M4_M), v(M4_T + 1)           ; M
    s_waitcnt           WAIT_LGKM0
    M4_LDT              0, 0
%assign i 0
%rep 32
%if i < 31
    M4_LDT              i + 1, (i + 1) & 1
    s_waitcnt           WAIT(63, 7, 3)
%else
    s_waitcnt           WAIT_LGKM0
%endif
    M4_TOK              i, i & 1
%assign i i + 1
%endrep
%endmacro

KD k_mm_q4k_kd, k_mm_q4k, 72, 16384, 152, RSRC2_XY
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    s_load_b32          s(20), s(0), 64         ; s20 B
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(21), v(1)             ; wave p
    v_and_b32           v(2), k(31), v(0)       ; lane l
%assign i 0
%rep 32
    v_mov_b32           v(M4_F + i), k(0)
    v_mov_b32           v(M4_G + i), k(0)
%assign i i + 1
%endrep
    s_lshl_b32          s(22), s(3), k(5)       ; row0
    s_lshl_b32          s(23), s(2), k(5)       ; token0
    s_waitcnt           WAIT_LGKM0
    v_add_nc_u32        v(5), s(22), v(2)
    v_mul_lo_u32        v(5), v(5), s(16)       ; the row's codes
    s_lshr_b32          s(24), s(15), k(1)      ; K / 2
    v_add_nc_u32        v(6), s(24), v(5)       ; its headers
    s_sub_u32           s(24), s(20), k(1)
    v_add_nc_u32        v(7), s(23), v(2)
    v_min_u32           v(7), s(24), v(7)       ; the lane's token (past B: B - 1)
    v_lshlrev_b32       v(9), k(2), v(7)
    v_mul_lo_u32        v(7), v(7), s(15)
    s_mul_i32           s(31), s(21), lit(1280)
    v_mov_b32           v(M4_LB), s(31)
    v_lshl_add_u32      v(10), v(2), k(5), v(M4_LB)     ; codes slot: base + 32 l
    v_lshl_add_u32      v(11), v(2), k(3), v(M4_LB)     ; xs, xsum slot: base + 1024 + 8 l
    v_add_nc_u32        v(11), lit(1024), v(11)
    ; per wave: code group offsets 32 (p / 2), 32 (2 + p / 2); nibble shift
    ; 4 (p & 1); header byte shift 8 p
    s_lshr_b32          s(40), s(21), k(1)
    s_lshl_b32          s(40), s(40), k(5)
    s_add_u32           s(41), s(40), k(64)
    s_and_b32           s(46), s(21), k(1)
    s_lshl_b32          s(46), s(46), k(2)
    s_lshl_b32          s(47), s(21), k(3)
    s_lshr_b32          s(25), s(15), k(8)      ; super-blocks
    s_mov_b32           s(26), k(0)             ; s
    s_mov_b32           s(29), k(0)             ; 128 s
    s_mov_b32           s(30), k(0)             ; 16 s (v(6): the row's headers)
    s_mov_b32           s(28), s(21)            ; j = 8 s + p
.sb:
    s_cmp_ge_u32        s(26), s(25)
    s_cbranch_scc1      .comb
    M4_BLOCK            0
    M4_BLOCK            1
    s_add_u32           s(26), s(26), k(1)
    s_add_u32           s(29), s(29), lit(128)
    s_add_u32           s(30), s(30), k(16)
    s_add_u32           s(28), s(28), k(8)
    s_branch            .sb
.comb:
    s_barrier                                   ; every wave is done with its staging area
    s_lshl_b32          s(31), s(21), k(12)
    v_lshl_add_u32      v(12), v(2), k(2), s(31)
    v_lshlrev_b32       v(13), k(2), v(2)       ; 4 lane
    v_add_nc_u32        v(14), s(22), v(2)      ; row
    ; F to LDS, wave q sums tokens 8 q .. 8 q + 7 (into v(16 + i)); then G
%assign i 0
%rep 32
    ds_store_b32        v(12), v(M4_F + i), 128 * i
%assign i i + 1
%endrep
    s_waitcnt           WAIT_LGKM0
    s_barrier
%assign i 0
%rep 8
    s_lshl_b32          s(44), s(21), k(10)
%if i
    s_add_u32           s(44), s(44), lit(128 * i)
%endif
    v_add_nc_u32        v(15), s(44), v(13)
    ds_load_b32         v(M4_X), v(15)
    ds_load_b32         v(M4_X + 1), v(15), 4096
    ds_load_b32         v(M4_X + 2), v(15), 8192
    ds_load_b32         v(M4_X + 3), v(15), 12288
    s_waitcnt           WAIT_LGKM0
    v_add_f32           v(M4_X), v(M4_X), v(M4_X + 1)           ; F0 + F1
    v_add_f32           v(M4_X + 2), v(M4_X + 2), v(M4_X + 3)   ; F2 + F3
    v_add_f32           v(16 + i), v(M4_X), v(M4_X + 2)
%assign i i + 1
%endrep
    s_barrier                                   ; the F slots are read
%assign i 0
%rep 32
    ds_store_b32        v(12), v(M4_G + i), 128 * i
%assign i i + 1
%endrep
    s_waitcnt           WAIT_LGKM0
    s_barrier
%assign i 0
%rep 8
    s_lshl_b32          s(44), s(21), k(10)
%if i
    s_add_u32           s(44), s(44), lit(128 * i)
%endif
    v_add_nc_u32        v(15), s(44), v(13)
    ds_load_b32         v(M4_X), v(15)
    ds_load_b32         v(M4_X + 1), v(15), 4096
    ds_load_b32         v(M4_X + 2), v(15), 8192
    ds_load_b32         v(M4_X + 3), v(15), 12288
    s_waitcnt           WAIT_LGKM0
    v_add_f32           v(M4_X), v(M4_X), v(M4_X + 1)           ; G0 + G1
    v_add_f32           v(M4_X + 2), v(M4_X + 2), v(M4_X + 3)   ; G2 + G3
    v_add_f32           v(M4_X), v(M4_X), v(M4_X + 2)
    v_sub_f32           v(16 + i), v(16 + i), v(M4_X)           ; out
    s_lshl_b32          s(45), s(21), k(3)
    s_add_u32           s(45), s(45), s(23)
%if i
    s_add_u32           s(45), s(45), k(i)
%endif
    s_cmp_ge_u32        s(45), s(20)
    s_cbranch_scc1      .done
    s_mul_i32           s(46), s(45), s(19)
    v_add_nc_u32        v(M4_T), s(46), v(14)
    v_lshlrev_b32       v(M4_T), k(2), v(M4_T)
    s_cmp_eq_u32        s(17), k(0)
    s_cbranch_scc1      .st%[i]
    global_load_b32     v(M4_T + 1), v(M4_T), s(4)
    s_waitcnt           WAIT_VM0
    v_add_f32           v(16 + i), v(M4_T + 1), v(16 + i)
.st%[i]:
    global_store_b32    v(M4_T), v(16 + i), s(4)
%assign i i + 1
%endrep
.done:
    KEND
