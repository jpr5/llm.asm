; ============================================================================
; k_mm_q4kf, k_mm_q80f, k_mm_q6kf: fast mode's prompt GEMMs, llama.cpp's MMQ tile on
; RDNA3 (mmq-config-rdna3.cuh: 64 rows x 128 tokens, 128 threads): wave w
; owns rows 16 w .. 16 w + 15 of the workgroup's 64 against all 128 tokens
; (eight 16 x 16 tiles, 64 f32 accumulators a lane); the tokens' int8
; codes and scales go through LDS once for the four waves, 64 deep a step,
; two stages (the next step's loads in flight while this one computes).
; Per (row r, token t) and 32-block j, in order of j:
;   T_j exact by two v_wmma_i32_16x16x16_iu8 (A: the weights' codes, B:
;   the tokens'), from a cleared accumulator;
;   Q4_K: acc = fma(float(T_j), fl(sd_j xs_j), acc),
;         acc = fma(md_j, -xsum_j, acc),
;         sd_j = fl(float(sc_j) d), md_j = fl(float(m_j) dmin);
;   Q8_0: acc = fma(float(T_j), fl(ws_j xs_j), acc);
;   Q6_K: the two 16-deep halves apart, D0 and D1 (codes - 32, signed),
;         T_j = sc_2j D0 + sc_2j+1 D1 (int32, exact),
;         acc = fma(float(T_j), fl(d xs_j), acc);
; out = acc; ADD: fl(y + acc). Not exact mode's steps: fast rows only.
; D's element (VGPR i, lane l) is row 2 i + l / 16, token l % 16 of a
; tile, so a row's sd, md are per VGPR (a wave's table in LDS, made once
; a super-block) and a token's xs, xsum per lane. K a multiple of 256, M
; of 64; tokens past B read token B - 1 and are not written.
;   grid (ceil(B / 128), M / 64), block 128, LDS 28672 (Q6_K 30720)
;   kernarg as k_mm_q80
; LDS: stage z (z = 0, 1) at 12288 z: the codes [128 tokens][80 B] (64
; used), then {xs_2s, xs_2s+1, -xsum_2s, -xsum_2s+1} [128 tokens] at
; 10240; wave w's table at 24576 + 1024 w: sd of (sub-block jj, row r)
; at 64 jj + 32 (r & 1) + 4 (r >> 1), md at +512 (Q4_K); Q6_K's table
; (1536 B a wave): d, then sc_2j at +512, sc_2j+1 at +1024 (int32).
; The epilogue: a wave's tiles to LDS (64 tokens at a time, [token][80 B])
; and back a token's 16 rows across four lanes, so the stores are runs.
; ============================================================================
%define MF_Q4K          1
%define MF_Q80          2
%define MF_Q6K          3

; the registers, by type
%macro MF_REGS 1
%define MF_ACC          24              ; 8 tiles x 8
%define MF_AR           88              ; A codes of this step
%if %1 == MF_Q6K
%define MF_AN           112             ; the next step's (ql 16, qh 8)
%define MF_AU           136             ; unpacked, lo 8, hi 8
%define MF_BB           152             ; B operands: 2 sets x 8
%define MF_XB           168             ; 2 sets x {xs, -}
%define MF_SD           172             ; d of rows 2 i + l / 16
%define MF_MD           180             ; sc_2j
%define MF_SC2          188             ; sc_2j+1
%define MF_T            196
%define MF_T2           204
%define MF_Z            212
%define MF_SB           220             ; staging: the codes, 4 x 16 B
%define MF_SX           236             ; staging: xs0, xs1
%define MF_HDR          240             ; the next super-block's scales, d
%define MF_TMP          244
%define MF_TBLW         1536
%else
%define MF_AN           104             ; the next step's (Q4_K 8, Q8_0 16)
%define MF_AU           120             ; Q4_K: unpacked, lo 8, hi 8
%define MF_BB           136             ; B operands: 2 sets x 8
%define MF_XB           152             ; 2 sets x {xs, -xsum}
%define MF_SD           156             ; sd (ws) of rows 2 i + l / 16
%define MF_MD           164             ; md
%define MF_T            172
%define MF_Z            180
%define MF_SB           188             ; staging: the codes, 4 x 16 B
%define MF_SX           204             ; staging: xs0, xs1, -xsum0, -xsum1
%define MF_HDR          208             ; the next super-block's headers
%define MF_TMP          212
%define MF_TBLW         1024
%endif
%endmacro

%define MF_STAGE        12288
%define MF_SCL          10240
%define MF_TBL          24576

; the row headers of one super-block (MF_HDR) to the wave's table: lane
; (r = l % 16, hh = l / 16) makes sub-blocks 4 hh .. 4 hh + 3 of row r
%macro MF_TABLE 1
%if %1 == MF_Q4K
    ; the GGUF header: d, dmin (HDR0), q[0..11] (HDR1..3); j < 4: sc =
    ; q[j] & 63, m = q[j + 4] & 63; j >= 4: sc = (q[j + 4] & 15) |
    ; (q[j - 4] >> 6) << 4, m = (q[j + 4] >> 4) | (q[j] >> 6) << 4
    v_cvt_f32_f16_e64   v(MF_TMP + 2), v(MF_HDR)                       ; d
    v_lshrrev_b32       v(MF_TMP + 3), k(16), v(MF_HDR)
    v_cvt_f32_f16_e64   v(MF_TMP + 3), v(MF_TMP + 3)                   ; dmin
%assign jj 0
%rep 4
    v_bfe_u32           v(MF_TMP + 4), v(MF_HDR + 3), k(8 * jj), k(4)
    v_bfe_u32           v(MF_TMP + 5), v(MF_HDR + 1), k(8 * jj + 6), k(2)
    v_lshl_or_b32       v(MF_TMP + 4), v(MF_TMP + 5), k(4), v(MF_TMP + 4)   ; sc, j >= 4
    v_bfe_u32           v(MF_TMP + 5), v(MF_HDR + 1), k(8 * jj), k(6)       ; sc, j < 4
    v_cndmask_b32       v(MF_TMP + 4), v(MF_TMP + 5), v(MF_TMP + 4)         ; vcc: hh
    v_bfe_u32           v(MF_TMP + 5), v(MF_HDR + 3), k(8 * jj + 4), k(4)
    v_bfe_u32           v(MF_TMP + 6), v(MF_HDR + 2), k(8 * jj + 6), k(2)
    v_lshl_or_b32       v(MF_TMP + 5), v(MF_TMP + 6), k(4), v(MF_TMP + 5)   ; m, j >= 4
    v_bfe_u32           v(MF_TMP + 6), v(MF_HDR + 2), k(8 * jj), k(6)       ; m, j < 4
    v_cndmask_b32       v(MF_TMP + 5), v(MF_TMP + 6), v(MF_TMP + 5)
    v_cvt_f32_u32       v(MF_TMP + 4), v(MF_TMP + 4)
    v_cvt_f32_u32       v(MF_TMP + 5), v(MF_TMP + 5)
    v_mul_f32           v(MF_TMP + 4), v(MF_TMP + 4), v(MF_TMP + 2)
    v_mul_f32           v(MF_TMP + 5), v(MF_TMP + 5), v(MF_TMP + 3)
    ds_store_b32        v(19), v(MF_TMP + 4), 64 * jj
    ds_store_b32        v(19), v(MF_TMP + 5), 512 + 64 * jj
%assign jj jj + 1
%endrep
%elif %1 == MF_Q6K
    ; HDR0..1: the row's scales sc[8 hh .. 8 hh + 7], HDR2: d
    v_cvt_f32_f16_e64   v(MF_TMP + 2), v(MF_HDR + 2)
%assign jj 0
%rep 4
    v_bfe_i32           v(MF_TMP + 4), v(MF_HDR + jj / 2), k(16 * (jj & 1)), k(8)
    v_bfe_i32           v(MF_TMP + 5), v(MF_HDR + jj / 2), k(16 * (jj & 1) + 8), k(8)
    ds_store_b32        v(19), v(MF_TMP + 2), 64 * jj
    ds_store_b32        v(19), v(MF_TMP + 4), 512 + 64 * jj
    ds_store_b32        v(19), v(MF_TMP + 5), 1024 + 64 * jj
%assign jj jj + 1
%endrep
%else
%assign jj 0
%rep 4
%if jj & 1
    v_lshrrev_b32       v(MF_TMP), k(16), v(MF_HDR + jj / 2)
    v_cvt_f32_f16_e64   v(MF_TMP), v(MF_TMP)
%else
    v_cvt_f32_f16_e64   v(MF_TMP), v(MF_HDR + jj / 2)
%endif
    ds_store_b32        v(19), v(MF_TMP), 64 * jj
%assign jj jj + 1
%endrep
%endif
%endmacro

; a tile's B operands and scales from the current stage to set %2
%macro MF_LOADT 3                       ; type, tile, set ; h in MF_H
    ds_load_b128        v(MF_BB + 8 * (%3)), v(14), 1280 * (%2) + 32 * MF_H
    ds_load_b128        v(MF_BB + 8 * (%3) + 4), v(14), 1280 * (%2) + 32 * MF_H + 16
    ds_load_b32         v(MF_XB + 2 * (%3)), v(17), 256 * (%2) + 4 * MF_H
%if %1 == MF_Q4K
    ds_load_b32         v(MF_XB + 2 * (%3) + 1), v(17), 256 * (%2) + 8 + 4 * MF_H
%endif
%endmacro

; one step's compute: sub-blocks 2 s + MF_H, MF_H = 0, 1
%macro MF_COMPUTE 1
%if %1 == MF_Q4K
%define MF_NL 4
%define MF_FL 2
%assign e 0
%rep 8
    v_and_b32           v(MF_AU + e), lit(0x0F0F0F0F), v(MF_AR + e)
    v_lshrrev_b32       v(MF_AU + 8 + e), k(4), v(MF_AR + e)
    v_and_b32           v(MF_AU + 8 + e), lit(0x0F0F0F0F), v(MF_AU + 8 + e)
%assign e e + 1
%endrep
%elif %1 == MF_Q6K
%define MF_NL 3
%define MF_FL 3
    ; codes: (ql nibble | qh pair << 4) - 32 per byte, the nibble and pair
    ; by s52 = 4 (s & 1) (s53 = s52 + 2 for the hi half's pair):
    ; ((x | 0x80) - 0x20) ^ 0x80 has no borrow between bytes
    v_mov_b32           v(MF_TMP + 7), lit(0x20202020)
%assign e 0
%rep 16
%assign ql e
%assign qh 16 + (e & 7)
%if e < 8
%define MF_QS s(52)
%else
%define MF_QS s(53)
%endif
    v_lshrrev_b32       v(MF_TMP), s(52), v(MF_AR + ql)
    v_and_b32           v(MF_TMP), lit(0x0F0F0F0F), v(MF_TMP)
    v_lshrrev_b32       v(MF_TMP + 1), MF_QS, v(MF_AR + qh)
    v_and_b32           v(MF_TMP + 1), lit(0x03030303), v(MF_TMP + 1)
    v_lshl_or_b32       v(MF_AU + e), v(MF_TMP + 1), k(4), v(MF_TMP)
    v_or_b32            v(MF_AU + e), lit(0x80808080), v(MF_AU + e)
    v_sub_nc_u32        v(MF_AU + e), v(MF_AU + e), v(MF_TMP + 7)
    v_xor_b32           v(MF_AU + e), lit(0x80808080), v(MF_AU + e)
%assign e e + 1
%endrep
%else
%define MF_NL 3
%define MF_FL 3
%endif
%assign MF_H 0
%rep 2
%if %1 == MF_Q80
%define MF_A (MF_AR + 8 * MF_H)
%else
%define MF_A (MF_AU + 8 * MF_H)
%endif
    ds_load_b128        v(MF_SD), v(20), 64 * MF_H
    ds_load_b128        v(MF_SD + 4), v(20), 64 * MF_H + 16
%if %1 != MF_Q80
    ds_load_b128        v(MF_MD), v(20), 512 + 64 * MF_H
    ds_load_b128        v(MF_MD + 4), v(20), 512 + 64 * MF_H + 16
%endif
%if %1 == MF_Q6K
    ds_load_b128        v(MF_SC2), v(20), 1024 + 64 * MF_H
    ds_load_b128        v(MF_SC2 + 4), v(20), 1024 + 64 * MF_H + 16
%endif
    MF_LOADT %1, 0, 0
%assign tt 0
%rep 8
%assign cs tt & 1
%if tt < 7
    MF_LOADT %1, tt + 1, 1 - cs
    s_waitcnt           WAIT(63, 7, MF_NL)
%else
    s_waitcnt           WAIT_LGKM0
%endif
%if %1 == MF_Q6K
    v_wmma_i32_16x16x16_iu8 v(MF_T), v(MF_A), v(MF_BB + 8 * cs), v(MF_Z), MF_FL
    v_wmma_i32_16x16x16_iu8 v(MF_T2), v(MF_A + 4), v(MF_BB + 8 * cs + 4), v(MF_Z), MF_FL
%else
    v_wmma_i32_16x16x16_iu8 v(MF_T), v(MF_A), v(MF_BB + 8 * cs), v(MF_Z), MF_FL
    v_wmma_i32_16x16x16_iu8 v(MF_T), v(MF_A + 4), v(MF_BB + 8 * cs + 4), v(MF_T), MF_FL
%endif
%assign i 0
%rep 8
%if %1 == MF_Q6K
    v_mul_i32_i24       v(MF_T + i), v(MF_MD + i), v(MF_T + i)
    v_mad_i32_i24       v(MF_T + i), v(MF_SC2 + i), v(MF_T2 + i), v(MF_T + i)
%endif
    v_cvt_f32_i32       v(MF_T + i), v(MF_T + i)
    v_mul_f32           v(MF_TMP + i), v(MF_SD + i), v(MF_XB + 2 * cs)
    v_fmac_f32          v(MF_ACC + 8 * tt + i), v(MF_T + i), v(MF_TMP + i)
%if %1 == MF_Q4K
    v_fmac_f32          v(MF_ACC + 8 * tt + i), v(MF_MD + i), v(MF_XB + 2 * cs + 1)
%endif
%assign i i + 1
%endrep
%assign tt tt + 1
%endrep
%assign MF_H MF_H + 1
%endrep
%endmacro

; the next step's loads: the tokens' codes and scales (staging), this
; wave's rows' codes; at a super-block's last step the next one's headers
%macro MF_ISSUE 1
%assign i 0
%rep 4
    global_load_b128    v(MF_SB + 4 * i), v(4 + i), s(28)
%assign i i + 1
%endrep
    global_load_b32     v(MF_SX), v(10), s(30)
    global_load_b32     v(MF_SX + 1), v(10), s(32)
%if %1 == MF_Q4K
    global_load_b32     v(MF_SX + 2), v(10), s(34)
    global_load_b32     v(MF_SX + 3), v(10), s(36)
    global_load_b128    v(MF_AN), v(12), s(38)
    global_load_b128    v(MF_AN + 4), v(12), s(38), 16
%else
%assign i 0
%rep 4
    global_load_b128    v(MF_AN + 4 * i), v(12), s(38), 16 * i
%assign i i + 1
%endrep
%if %1 == MF_Q6K
    global_load_b128    v(MF_AN + 16), v(12), s(48)
    global_load_b128    v(MF_AN + 20), v(12), s(48), 16
%endif
%endif
    s_and_b32           s(46), s(26), k(3)
    s_cmp_eq_u32        s(46), k(3)
    s_cbranch_scc0      %%nohdr
%if %1 == MF_Q4K
    global_load_b128    v(MF_HDR), v(12), s(40)
%else
    global_load_b64     v(MF_HDR), v(13), s(40)
%endif
%if %1 == MF_Q6K
    global_load_u16     v(MF_HDR + 2), v(12), s(50)
%endif
%%nohdr:
%endmacro

; the staged loads to the next stage (s43); at a super-block's end the
; next table; the next step's codes become this step's
%macro MF_STORE 1
    s_waitcnt           WAIT_VM0
    v_add_nc_u32        v(9), s(43), v(8)
%assign i 0
%rep 4
    ds_store_b128       v(9), v(MF_SB + 4 * i), 640 * i
%assign i i + 1
%endrep
    v_add_nc_u32        v(9), s(43), v(11)
%if %1 == MF_Q4K
    v_xor_b32           v(MF_SX + 2), lit(0x80000000), v(MF_SX + 2)
    v_xor_b32           v(MF_SX + 3), lit(0x80000000), v(MF_SX + 3)
    ds_store_b128       v(9), v(MF_SX)
%else
    ds_store_b64        v(9), v(MF_SX)
%endif
    s_and_b32           s(46), s(26), k(3)
    s_cmp_eq_u32        s(46), k(3)
    s_cbranch_scc0      %%notbl
    MF_TABLE %1
%%notbl:
%if %1 == MF_Q4K
%define MF_NA 8
%elif %1 == MF_Q80
%define MF_NA 16
%else
%define MF_NA 24
%endif
%assign i 0
%rep MF_NA
    v_mov_b32           v(MF_AR + i), v(MF_AN + i)
%assign i i + 1
%endrep
%endmacro

; the bases of step s + 1 (SGPRs) after MF_ISSUE: codes, xs, xsum, rows
%macro MF_ADVANCE 1
    SADD64              s(28), s(28), k(64)
    SADD64              s(30), s(30), s(44)
    SADD64              s(32), s(32), s(44)
    SADD64              s(34), s(34), s(44)
    SADD64              s(36), s(36), s(44)
%if %1 == MF_Q4K
    SADD64              s(38), s(38), k(32)
%elif %1 == MF_Q80
    SADD64              s(38), s(38), k(64)
%else
    ; Q6_K: a half super-block's ql (64 B) and qh (32 B) serve two steps:
    ; step s + 2's are new when s is even
    s_bitcmp1_b32       s(26), k(0)
    s_cbranch_scc1      %%same
    SADD64              s(38), s(38), k(64)
    SADD64              s(48), s(48), k(32)
%%same:
%endif
    s_and_b32           s(46), s(26), k(3)
    s_cmp_eq_u32        s(46), k(3)
    s_cbranch_scc0      %%nohdr
    SADD64              s(40), s(40), k(16)
%if %1 == MF_Q6K
    SADD64              s(50), s(50), k(2)
%endif
%%nohdr:
%endmacro

%macro MF_KERNEL 1
    s_load_b512         s(4), s(0), 0           ; s4 out, s6 W, s8 q8, s10 xs, s12 xsum, s14 M, s15 K, s16 stride, s17 add, s18 ldb, s19 ldy
    s_load_b32          s(20), s(0), 64         ; s20 B
    v_lshrrev_b32       v(1), k(5), v(0)
    v_readfirstlane_b32 s(21), v(1)             ; wave w
    v_and_b32           v(1), k(31), v(0)       ; l
    v_and_b32           v(2), k(15), v(1)       ; l % 16
    v_lshrrev_b32       v(3), k(4), v(1)        ; hh = l / 16
    v_cmp_ne_u32        k(0), v(3)              ; vcc: hh
    v_lshlrev_b32       v(21), k(3), v(3)       ; 8 hh
%assign i 0
%rep 8
    v_mov_b32           v(MF_Z + i), k(0)
%assign i i + 1
%endrep
%assign i 0
%rep 64
    v_mov_b32           v(MF_ACC + i), k(0)
%assign i i + 1
%endrep
    s_lshl_b32          s(22), s(3), k(6)       ; row0
    s_lshl_b32          s(23), s(2), k(7)       ; token0
    s_waitcnt           WAIT_LGKM0
    s_sub_u32           s(24), s(20), k(1)      ; B - 1
    ; staging: load i of lane l is token 32 w + 8 i + l / 4, bytes 16 (l % 4)
    s_lshl_b32          s(46), s(21), k(5)
    s_add_u32           s(47), s(46), s(23)     ; tok0 + 32 w
    v_lshrrev_b32       v(22), k(2), v(1)       ; l / 4
    v_and_b32           v(23), k(3), v(1)       ; l % 4
    v_lshlrev_b32       v(23), k(4), v(23)      ; 16 (l % 4)
%assign i 0
%rep 4
    v_add3_u32          v(4 + i), s(47), k(8 * i), v(22)
    v_min_u32           v(4 + i), s(24), v(4 + i)
    v_mul_lo_u32        v(4 + i), v(4 + i), s(15)
    v_add_nc_u32        v(4 + i), v(4 + i), v(23)
%assign i i + 1
%endrep
    v_add_nc_u32        v(8), s(46), v(22)      ; 32 w + l / 4
    v_mul_u32_u24       v(8), lit(80), v(8)
    v_add_nc_u32        v(8), v(8), v(23)
    ; scales: lane l stages token 32 w + l
    v_add_nc_u32        v(10), s(47), v(1)
    v_min_u32           v(10), s(24), v(10)
    v_lshlrev_b32       v(10), k(2), v(10)
    v_add_nc_u32        v(11), s(46), v(1)
    v_lshlrev_b32       v(11), k(4), v(11)
    v_add_nc_u32        v(11), lit(MF_SCL), v(11)
    ; the wave's rows: row0 + 16 w + l % 16
    s_lshl_b32          s(46), s(21), k(4)
    s_add_u32           s(46), s(46), s(22)
    v_add_nc_u32        v(12), s(46), v(2)
    v_mul_lo_u32        v(12), v(12), s(16)
    v_lshlrev_b32       v(13), k(3), v(3)
    v_add_nc_u32        v(13), v(12), v(13)     ; Q8_0 headers: + 8 hh
    ; compute reads: the token l % 16 of a tile, its scales
    v_mul_u32_u24       v(15), lit(80), v(2)
    v_lshlrev_b32       v(16), k(4), v(2)
    v_add_nc_u32        v(16), lit(MF_SCL), v(16)
    ; the table: read base tbl + 32 hh, write base tbl + 32 (r & 1) + 4 (r >> 1) + 256 hh
    s_mul_i32           s(46), s(21), lit(MF_TBLW)
    s_add_u32           s(46), s(46), lit(MF_TBL)
    v_lshlrev_b32       v(18), k(5), v(3)
    v_add_nc_u32        v(18), s(46), v(18)
    v_and_b32           v(22), k(1), v(2)
    v_lshlrev_b32       v(22), k(5), v(22)
    v_lshrrev_b32       v(23), k(1), v(2)
    v_lshl_add_u32      v(22), v(23), k(2), v(22)
    v_lshlrev_b32       v(23), k(8), v(3)
    v_add3_u32          v(19), s(46), v(22), v(23)
    ; step 0's bases
    s_mov_b32           s(28), s(8)
    s_mov_b32           s(29), s(9)
    s_mov_b32           s(30), s(10)
    s_mov_b32           s(31), s(11)
    s_lshl_b32          s(44), s(18), k(2)      ; ldb floats
    SADD64              s(32), s(30), s(44)
    s_mov_b32           s(34), s(12)
    s_mov_b32           s(35), s(13)
    SADD64              s(36), s(34), s(44)
    s_lshl_b32          s(44), s(44), k(1)      ; two rows of xs a step
    s_mov_b32           s(38), s(6)
    s_mov_b32           s(39), s(7)
%if %1 == MF_Q4K
    s_lshr_b32          s(46), s(15), k(1)      ; K / 2: the headers
%elif %1 == MF_Q80
    s_mov_b32           s(46), s(15)            ; K: the scales
%else
    s_lshr_b32          s(46), s(15), k(1)      ; K / 2: qh
    SADD64              s(48), s(6), s(46)
    s_lshr_b32          s(46), s(15), k(4)
    s_mul_i32           s(47), s(46), k(13)     ; 13 K / 16: d
    SADD64              s(50), s(6), s(47)
    s_mul_i32           s(46), s(46), k(12)     ; 3 K / 4: the scales
%endif
    SADD64              s(40), s(6), s(46)
    s_lshr_b32          s(25), s(15), k(6)      ; steps
    s_mov_b32           s(26), k(3)             ; MF_ISSUE's header test: take it
    MF_ISSUE %1
    s_mov_b32           s(42), k(0)
    s_mov_b32           s(43), k(0)
    MF_STORE %1                                 ; stage 0, the table of super-block 0
    s_mov_b32           s(26), k(3)
    MF_ADVANCE %1                               ; step 1's bases
    s_mov_b32           s(26), k(0)
    s_mov_b32           s(43), lit(MF_STAGE)
    s_waitcnt           WAIT_LGKM0
    s_barrier
.step:
    s_add_u32           s(46), s(26), k(1)
    s_cmp_lt_u32        s(46), s(25)
    s_cselect_b32       s(47), k(1), k(0)       ; s47: a next step
    s_cmp_eq_u32        s(47), k(0)
    s_cbranch_scc1      .noissue
    MF_ISSUE %1
.noissue:
    s_and_b32           s(45), s(26), k(3)
    s_lshl_b32          s(45), s(45), k(7)      ; 128 (s % 4)
    v_add_nc_u32        v(20), s(45), v(18)
    v_add_nc_u32        v(14), s(42), v(15)
    v_add_nc_u32        v(17), s(42), v(16)
%if %1 == MF_Q6K
    s_and_b32           s(52), s(26), k(1)
    s_lshl_b32          s(52), s(52), k(2)      ; 4 (s & 1)
    s_add_u32           s(53), s(52), k(2)
%endif
    MF_COMPUTE %1
    s_cmp_eq_u32        s(47), k(0)
    s_cbranch_scc1      .last
    MF_STORE %1
    MF_ADVANCE %1
    s_waitcnt           WAIT_LGKM0
    s_barrier
    s_xor_b32           s(42), s(42), lit(MF_STAGE)
    s_xor_b32           s(43), s(43), lit(MF_STAGE)
    s_add_u32           s(26), s(26), k(1)
    s_branch            .step
.last:
    s_barrier
    ; the epilogue: wave w's region 5120 w; tile tt's (i, l) to token
    ; 16 (tt % 4) + l % 16, row 2 i + l / 16 ([token][80 B]); read back:
    ; lane l takes token 8 k + l / 4, rows 4 (l % 4) .. + 3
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
    ds_store_b32        v(4), v(MF_ACC + 8 * (4 * hf + tq) + i), 1280 * tq + 8 * i
%assign i i + 1
%endrep
%assign tq tq + 1
%endrep
%assign kk 0
%rep 8
    ds_load_b128        v(MF_T), v(5), 640 * kk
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
    s_cbranch_scc1      .st%[hf]_%[kk]
%assign i 0
%rep 4
    global_load_b32     v(MF_T + 4 + i), v(9), s(4), 4 * i
%assign i i + 1
%endrep
    s_waitcnt           WAIT_VM0
%assign i 0
%rep 4
    v_add_f32           v(MF_T + i), v(MF_T + 4 + i), v(MF_T + i)
%assign i i + 1
%endrep
.st%[hf]_%[kk]:
%assign i 0
%rep 4
    global_store_b32    v(9), v(MF_T + i), s(4), 4 * i
%assign i i + 1
%endrep
    s_mov_b32           EXEC, s(46)
%assign kk kk + 1
%endrep
%assign hf hf + 1
%endrep
    KEND
%endmacro

MF_REGS MF_Q4K
KD k_mm_q4kf_kd, k_mm_q4kf, 72, 28672, 224, RSRC2_XY
    MF_KERNEL MF_Q4K

MF_REGS MF_Q80
KD k_mm_q80f_kd, k_mm_q80f, 72, 28672, 224, RSRC2_XY
    MF_KERNEL MF_Q80

MF_REGS MF_Q6K
KD k_mm_q6kf_kd, k_mm_q6kf, 72, 30720, 256, RSRC2_XY
    MF_KERNEL MF_Q6K
