; ============================================================================
; kernels/sm86/heads_long.inc - fast mode's attention of one token after many
; positions: k_h_attn_l (heads of 128), k_h_attn_l_h64.
;
; The one-token kernels before it (upstream's k_fused_qk_rope_gqa_f16, k_h_attn_1) give a
; query head a CTA.  The heads of a group read the same keys and values, so after a long
; prompt those are read a group's times over, by as many SMs as there are heads.  Here a KV
; head has S CTAs that share the positions out, as many as there are SMs for (16 at most), and
; each takes all of the group's heads (8 at most) over its own.  HF_SPLIT (heads_fast.inc) does
; this for gpt-oss inside its one kernel for any position; here the RoPE and the cache's new
; row are a launch before this one, and the decode graph is recorded with both from
; HL_MIN positions on (pack_regime).
;
; Eight warps, each four rows in a row of the caches at a time, w 4 .. w 4 + 3 of 32, with
; the next two times four on their way.  A warp's 32 scores (four rows by eight heads), each a sum over
; the lanes, change places in 31 shuffles so that lane l ends with score l = 8 row + head; its
; heads' largest scores and sums so far go along (m, l, o), as HS_STEP's.  Warp g joins the
; warps' sums of head g through shared memory, four heads at a time, then leaves them in device
; memory, and the KV head's last CTA to come joins the CTAs' and writes the head's row.
;
;   grid = (nkv S), block 256, shared 0x4800, regs 200; FP16 caches
;   c0[0x160] o f32 [head][hd]  [0x168] q|k|v row, q turned  [0x170] K  [0x178] V
;   [0x180] state (+20 the position)  [0x190] u32 KV head stride (bytes)  [0x194] f32 scale
;   [0x198] u32 group  [0x1a0] u64 the join's memory  [0x1a8] u32 S  [0x1ac] u32 ceil(65536 / S)
; The join's memory: o [128 heads][16] of a head's f32 values, then {m, l} [128][16] and the
; arrivals u32 [128], 0 between launches (HL_BYTES)
; Registers: R0 lane, R1 warp, R2 KV head, R3 s, R4 the CTA's last + 1, R5 the warp's first row
; now, R6 1, R7 group, R8 .. R11 K, V there, R12 lane >> 3, R13 the warp's weights, R17 the lane's,
; R14 m, R15 l, R16 S, R18 log2 e; R20 .. R35 four rows' values, R36 .. R43 HS_TURN's, R44 .. R83
; scores, weights; q, o, three sets of rows as below; P1 .. P5 the lane's bits 16 .. 1
; ============================================================================
%ifndef HL_BYTES                        ; (heads_args.inc has them too)
%define HL_CTAS     16
%define HL_HEADS    128
%define HL_BYTES    (HL_HEADS * (HL_CTAS * (128 * 4 + 8) + 4))
%endif
%define HL_P        0x4000
%define HL_ML       0x4500
%define HL_Q(g, v)  (84 + hl_nv * (g) + (v))
%define HL_O(g, v)  (116 + hl_nv * (g) + (v))
%define HL_K(s, j)  (148 + 16 * (s) + hl_nv / 2 * (j))
%define HL_V(s, j)  (156 + 16 * (s) + hl_nv / 2 * (j))
%define HL_RB       (64 * hl_nv)

; HL_LOAD set, d: the four rows from R5 + d on, those there are (scoreboard 1 + set, addresses 5)
%macro HL_LOAD 2
    %assign _j 0
    %rep 4
    S_IADD3_I           (36 + _j), R5, (%2 + _j), RZ, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(3)
    %assign _j 0
    %rep 4
    %if _j & 1
    %define _pr PRED_P6
    %else
    S_ISETP_U32_R       CMP_LT, P0, (36 + _j), R4, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, (37 + _j), R4, CTRL_YLD(13)
    %define _pr PRED_P0
    %endif
    %if hl_nv == 4
    S_LDG_E_64          HL_K(%1, _j), R8, (HL_RB * (%2 + _j)), CTRL_WR_RD_WAIT((1 + (%1)), 5, 0, 1), _pr
    S_LDG_E_64          HL_V(%1, _j), R10, (HL_RB * (%2 + _j)), CTRL_WR_RD_WAIT((1 + (%1)), 5, 0, 1), _pr
    %else
    S_LDG_E             HL_K(%1, _j), R8, (HL_RB * (%2 + _j)), CTRL_WR_RD_WAIT((1 + (%1)), 5, 0, 1), _pr
    S_LDG_E             HL_V(%1, _j), R10, (HL_RB * (%2 + _j)), CTRL_WR_RD_WAIT((1 + (%1)), 5, 0, 1), _pr
    %endif
    %undef _pr
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
%endmacro
; HL_WIDEN first: four rows' FP16 values from R(first) into R20 .. [row][value]
%macro HL_WIDEN 1
    %assign _j 0
    %rep (4 * hl_nv / 2)
    S_F16_TO_F32_H0     (20 + 2 * _j), (%1 + _j), CTRL_ALU(1)
    S_F16_TO_F32_H1     (21 + 2 * _j), (%1 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
%endmacro

; HL_STEP set: the four rows from R5 on, once they are there
%macro HL_STEP 1
    S_ISETP_U32_R       CMP_LT, P0, R5, R4, CTRL_YLD(13)
    S_BRA               .sums, PRED_NP0, CTRL_ALU(5)
    HL_LOAD             ((%1 + 2) % 3), 64
    S_NOP               CTRL_WAIT((2 << (%1)), 1)
    HL_WIDEN            HL_K(%1, 0)
    %assign _v 0
    %rep hl_nv
    %assign _j 0
    %rep 32
    %if _v == 0
    S_FMUL_R            (44 + _j), HL_Q(_j & 7, 0), (20 + hl_nv * (_j >> 3)), CTRL_ALU(1)
    %else
    S_FFMA_R            (44 + _j), HL_Q(_j & 7, _v), (20 + hl_nv * (_j >> 3) + _v), (44 + _j), CTRL_ALU(1)
    %endif
    %assign _j (_j + 1)
    %endrep
    %assign _v (_v + 1)
    %endrep
    HS_TURN             44, 16, P1, 16
    HS_TURN             44, 8, P2, 8
    HS_TURN             44, 4, P3, 4
    HS_TURN             44, 2, P4, 2
    HS_TURN             44, 1, P5, 1
    ; the lane's score, its head's largest
    S_IADD3_R           R45, R5, R12, RZ, CTRL_ALU(1)
    S_MOV_I             R46, HF_MASKED, CTRL_ALU(5)
    S_ISETP_U32_R       CMP_LT, P6, R45, R4, CTRL_YLD(13)
    S_FSEL_R            R44, R44, R46, P6, CTRL_ALU(6)
    S_SHFL_BFLY         R45, R44, 8, CTRL_WR(0, 2)
    S_FMAX_R            R45, R44, R45, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R46, R45, 16, CTRL_WR(0, 2)
    S_FMAX_R            R45, R45, R46, CTRL_WAIT(1, 6)
    S_FMAX_R            R45, R45, R14, CTRL_ALU(6)             ; m'
    S_FSUB_R            R46, R14, R45, CTRL_ALU(1)
    S_FMUL_I            R47, R45, (HF_LOG2E | 0x80000000), CTRL_ALU(5)
    S_FMUL_I            R46, R46, HF_LOG2E, CTRL_ALU(1)
    S_FFMA_R            R44, R44, R18, R47, CTRL_ALU(1)
    S_MOV_R             R14, R45, CTRL_ALU(4)
    S_MUFU              MUFU_EX2, R46, R46, CTRL_WR(0, 1)      ; alpha
    S_MUFU              MUFU_EX2, R44, R44, CTRL_WR(0, 1)      ; p
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_YLD(13)
    S_FFMA_R            R15, R15, R46, R44, CTRL_WAIT(1, 1)
    S_STS               R17, HL_P, R44, CTRL_RD(4, 1)
    S_STS               R17, (HL_P + 128), R46, CTRL_RD(4, 2), PRED_P0
    HL_WIDEN            HL_V(%1, 0)
    S_NOP               CTRL_WAIT(16, 1)
    %assign _j 0
    %rep 10
    S_LDS_128           (44 + 4 * _j), R13, (HL_P + 16 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 1)
    %assign _v 0
    %rep hl_nv
    %assign _j 0
    %rep 8
    S_FMUL_R            HL_O(_j, _v), HL_O(_j, _v), (76 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _v (_v + 1)
    %endrep
    %assign _r 0
    %rep 4
    %assign _v 0
    %rep hl_nv
    %assign _j 0
    %rep 8
    S_FFMA_R            HL_O(_j, _v), (44 + 8 * _r + _j), (20 + hl_nv * _r + _v), HL_O(_j, _v), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _v (_v + 1)
    %endrep
    %assign _r (_r + 1)
    %endrep
    S_IADD3_I           R5, R5, 32, RZ, CTRL_WAIT(32, 1)
    S_IMAD_WIDE_U32_I   R8, R6, (32 * HL_RB), R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R6, (32 * HL_RB), R10, CTRL_ALU(5)
%endmacro

; HL_JOIN n, o's first: R20 + 2 j = {m, l} of j < n, o_j's values from R(first) + hl_nv j on -> R61 M,
; R15 L, R116 .. their sums; scoreboard 0
%macro HL_JOIN 2
    HS_WEIGHTS          %1
    %assign _j 0
    %rep %1
    %assign _v 0
    %rep hl_nv
    %if _j == 0
    S_FMUL_R            (%2 + _v), (20 + 2 * _j), (%2 + _v), CTRL_ALU(1)
    %else
    S_FFMA_R            (%2 + _v), (20 + 2 * _j), (%2 + hl_nv * _j + _v), (%2 + _v), CTRL_ALU(1)
    %endif
    %assign _v (_v + 1)
    %endrep
    S_NOP               CTRL_ALU((6 - hl_nv))
    %assign _j (_j + 1)
    %endrep
%endmacro

%macro HL_ATTN 2                        ; name, values of a head a lane has: hd / 32
%assign hl_nv %2
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R20, 0x180, CTRL_ALU(1)
    S_MOV_C0            R21, 0x184, CTRL_ALU(6)
    S_LDG_E             R4, R20, 20, CTRL_WR(1, 1)             ; the position
    S_MOV_C0            R16, 0x1a8, CTRL_ALU(1)                ; S
    S_MOV_C0            R22, 0x1ac, CTRL_ALU(1)
    S_MOV_C0            R7, 0x198, CTRL_ALU(1)
    S_MOV_C0            R24, 0x190, CTRL_ALU(1)
    S_MOV_C0            R19, 0x194, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R20, 0x168, CTRL_WAIT(2, 1)
    S_MOV_C0            R21, 0x16c, CTRL_ALU(1)
    S_MOV_I             R6, 1, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(3, 2)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)
    S_IMAD_R            R25, R2, R22, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R25, R25, 16, CTRL_ALU(6)              ; KV head
    S_IMAD_R            R26, R25, R16, RZ, CTRL_ALU(6)
    S_ISUB_R            R3, R2, R26, CTRL_ALU(1)               ; s
    S_MOV_R             R2, R25, CTRL_ALU(5)
    ; ---- the CTA's positions: n = 32 ceil(ceil(positions / 32) / S) from s n on
    S_IADD3_I           R4, R4, 1, RZ, CTRL_ALU(6)             ; the token's own row is there
    S_IADD3_I           R26, R4, 31, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R26, R26, 5, CTRL_ALU(6)
    S_IADD3_R           R26, R26, R16, RZ, CTRL_ALU(6)
    S_IADD3_I           R26, R26, -1, RZ, CTRL_ALU(6)
    S_IMAD_R            R26, R26, R22, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R26, R26, 16, CTRL_ALU(6)
    S_IMAD_I            R26, R26, 32, RZ, CTRL_ALU(6)
    S_IMAD_R            R5, R26, R3, RZ, CTRL_ALU(6)
    S_IADD3_R           R26, R26, R5, RZ, CTRL_ALU(1)
    S_IMAD_I            R27, R1, 4, RZ, CTRL_ALU(5)
    S_IMIN_U32_R        R4, R26, R4, CTRL_ALU(1)
    S_IADD3_R           R5, R5, R27, RZ, CTRL_ALU(1)           ; the warp's first row
    S_IMAD_R            R24, R2, R24, RZ, CTRL_ALU(6)          ; the KV head's caches
    S_IMAD_WIDE_U32_I   R8, R24, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R24, 1, R10, CTRL_ALU(1)
    S_IMAD_I            R27, R5, HL_RB, RZ, CTRL_ALU(6)
    S_IMAD_I            R27, R0, (2 * hl_nv), R27, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R27, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R27, 1, R10, CTRL_ALU(1)
    ; ---- the group's q's, scaled; none: zeros
    S_IMAD_R            R28, R2, R7, RZ, CTRL_ALU(6)           ; its first head
    S_IMAD_I            R28, R28, (128 * hl_nv), RZ, CTRL_ALU(6)
    S_IMAD_I            R28, R0, (4 * hl_nv), R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R28, 1, R20, CTRL_ALU(1)
    %assign _j 0
    %rep (8 * hl_nv)
    S_MOV_I             (84 + _j), 0, CTRL_ALU(1)
    S_MOV_I             (116 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 8
    S_ISETP_U32_I       CMP_GT, P0, R7, _j, CTRL_YLD(13)
    %if hl_nv == 4
    S_LDG_E_128         HL_Q(_j, 0), R20, (128 * hl_nv * _j), CTRL_WR(0, 1), PRED_P0
    %else
    S_LDG_E_64          HL_Q(_j, 0), R20, (128 * hl_nv * _j), CTRL_WR(0, 1), PRED_P0
    %endif
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 48
    S_MOV_I             (148 + _j), 0, CTRL_ALU(1)             ; (a row that is not there: finite values)
    %assign _j (_j + 1)
    %endrep
    HL_LOAD             0, 0
    HL_LOAD             1, 32
    S_NOP               CTRL_WAIT(1, 1)
    %assign _j 0
    %rep (8 * hl_nv)
    S_FMUL_R            (84 + _j), (84 + _j), R19, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_SHF_R_U32_I       R12, R0, 3, CTRL_ALU(1)
    S_IMAD_I            R13, R1, 160, RZ, CTRL_ALU(1)
    S_MOV_I             R18, HF_LOG2E, CTRL_ALU(1)
    S_MOV_I             R14, HS_NONE, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(1)
    S_LOP3_I            R36, R0, 16, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R37, R0, 8, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R38, R0, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R39, R0, 2, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R40, R0, 1, LOP3_AND, CTRL_ALU(1)
    S_IMAD_I            R17, R0, 4, R13, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P1, R36, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P2, R37, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P3, R38, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P4, R39, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_NE, P5, R40, 0, CTRL_YLD(13)
.step:
    HL_STEP             0
    HL_STEP             1
    HL_STEP             2
    S_BRA               .step, PRED_PT, CTRL_ALU(5)
.sums:
    %assign _d 16
    %rep 2
    S_SHFL_BFLY         R41, R15, _d, CTRL_WR(0, 2)
    S_FADD_R            R15, R15, R41, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
    ; ---- the warps' sums: {m, l} [head][warp], o [head & 3][warp] in two turns
    S_IMAD_I            R20, R0, 64, RZ, CTRL_ALU(6)
    S_IMAD_I            R20, R1, 8, R20, CTRL_ALU(1)
    S_IMAD_I            R21, R1, (128 * hl_nv), RZ, CTRL_ALU(6)
    S_IMAD_I            R21, R0, (4 * hl_nv), R21, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P0, R0, 8, CTRL_YLD(13)
    S_STS_64            R20, HL_ML, R14, CTRL_RD(4, 2), PRED_P0
    S_SHF_R_U32_I       R19, R1, 2, CTRL_ALU(1)
    S_LOP3_I            R36, R1, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R37, R36, 4096, RZ, CTRL_ALU(6)
    S_IMAD_I            R37, R0, (4 * hl_nv), R37, CTRL_ALU(1)
    S_IMAD_I            R38, R1, 64, RZ, CTRL_ALU(1)
    %assign _h 0
    %rep 2
    %assign _j 0
    %rep 4
    %if hl_nv == 4
    S_STS_128           R21, (4096 * _j), HL_O(4 * _h + _j, 0), CTRL_RD(4, 1)
    %else
    S_STS_64            R21, (4096 * _j), HL_O(4 * _h + _j, 0), CTRL_RD(4, 1)
    %endif
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(16, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R19, _h, CTRL_YLD(13)
    %assign _j 0
    %rep 8
    S_LDS_64            (44 + 2 * _j), R38, (HL_ML + 8 * _j), CTRL_WR(0, 1), PRED_P0
    %if hl_nv == 4
    S_LDS_128           (148 + 4 * _j), R37, (512 * _j), CTRL_WR(0, 1), PRED_P0
    %else
    S_LDS_64            (148 + 2 * _j), R37, (256 * _j), CTRL_WR(0, 1), PRED_P0
    %endif
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    %assign _h (_h + 1)
    %endrep
    S_ISETP_U32_R       CMP_GE, P0, R1, R7, CTRL_YLD(13)       ; (a group of fewer than 8)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    %assign _j 0
    %rep 16
    S_MOV_R             (20 + _j), (44 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    HL_JOIN             8, 148
    ; ---- and the KV head's CTAs'
    S_MOV_C0            R16, 0x1a8, CTRL_ALU(6)                ; (HS_WEIGHTS took it)
    S_IMAD_R            R2, R2, R7, R1, CTRL_ALU(1)            ; the head
    S_ISETP_U32_I       CMP_EQ, P0, R16, 1, CTRL_YLD(13)
    S_BRA               .out, PRED_P0, CTRL_ALU(5)
    S_MOV_C0            R36, 0x1a0, CTRL_ALU(1)
    S_MOV_C0            R37, 0x1a4, CTRL_ALU(1)
    S_MOV_R             R60, R61, CTRL_ALU(1)
    S_IMAD_I            R22, R2, HL_CTAS, R3, CTRL_ALU(6)      ; its slot
    S_IMAD_I            R24, R22, (128 * hl_nv), RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R22, 8, R36, CTRL_ALU(1)
    S_IMAD_I            R25, R2, (128 * hl_nv * HL_CTAS), RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R32, R2, 4, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R34, R2, (8 * HL_CTAS), R36, CTRL_ALU(3)
    S_IMAD_I            R24, R0, (4 * hl_nv), R24, CTRL_ALU(1)
    S_IMAD_I            R25, R0, (4 * hl_nv), R25, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R30, R24, 1, R36, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R38, R25, 1, R36, CTRL_ALU(1)
    S_MOV_R             R61, R15, CTRL_ALU(1)                  ; {M, L}
    S_IADD3_I           R40, R16, -1, RZ, CTRL_ALU(1)
    S_MOV_I             R41, (HL_HEADS * HL_CTAS * (128 * 4 + 8)), CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R32, R41, R6, R32, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R0, 0, CTRL_YLD(13)
    %if hl_nv == 4
    S_STG_E_128         R30, 0, 148, CTRL_RD(4, 1)
    %else
    S_STG_E_64          R30, 0, 148, CTRL_RD(4, 1)
    %endif
    S_STG_E_64          R28, (HL_HEADS * HL_CTAS * 512), R60, CTRL_RD(4, 2), PRED_P0
    X_FENCE_GPU         16
    S_ATOMG_INC_GPU     R42, R32, R40, CTRL_WR(0, 2), PRED_P0
    S_SHFL_IDX          R43, R42, 0, CTRL_WR_WAIT(1, 1, 2)
    S_ISETP_U32_R       CMP_NE, P1, R43, R40, CTRL_WAIT_YLD(2, 13)
    S_EXIT              PRED_P1, CTRL_ALU(4)
    ; the last to come: those that are there
    S_MOV_R             R118, R38, CTRL_ALU(1)
    S_MOV_R             R119, R39, CTRL_ALU(1)
    S_MOV_R             R124, R34, CTRL_ALU(1)
    S_MOV_R             R125, R35, CTRL_ALU(1)
    %assign _j 0
    %rep 16
    S_MOV_I             (20 + 2 * _j), HS_NONE, CTRL_ALU(1)
    S_MOV_I             (21 + 2 * _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep (16 * hl_nv)
    S_MOV_I             (132 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 16
    S_ISETP_U32_I       CMP_GT, P0, R16, _j, CTRL_YLD(13)
    S_LDG_E_64_STRONG_GPU (20 + 2 * _j), R124, (HL_HEADS * HL_CTAS * 512 + 8 * _j), CTRL_WR(0, 1), PRED_P0
    S_LDG_E_64_STRONG_GPU (132 + hl_nv * _j), R118, (128 * hl_nv * _j), CTRL_WR(0, 1), PRED_P0
    %if hl_nv == 4
    S_LDG_E_64_STRONG_GPU (134 + hl_nv * _j), R118, (128 * hl_nv * _j + 8), CTRL_WR(0, 1), PRED_P0
    %endif
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    HL_JOIN             16, 132
    %assign _v 0
    %rep hl_nv
    S_MOV_R             (148 + _v), (132 + _v), CTRL_ALU(1)
    %assign _v (_v + 1)
    %endrep
.out:
    S_MUFU              MUFU_RCP, R15, R15, CTRL_WR(0, 1)
    S_MOV_C0            R8, 0x160, CTRL_ALU(1)
    S_MOV_C0            R9, 0x164, CTRL_ALU(1)
    S_IMAD_I            R20, R2, (128 * hl_nv), RZ, CTRL_ALU(6)
    S_IMAD_I            R20, R0, (4 * hl_nv), R20, CTRL_WAIT(1, 6)
    %assign _v 0
    %rep hl_nv
    S_FMUL_R            (148 + _v), (148 + _v), R15, CTRL_ALU(1)
    %assign _v (_v + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R8, R20, 1, R8, CTRL_ALU(6)
    %if hl_nv == 4
    S_STG_E_128         R8, 0, 148, CTRL_ALU(1)
    %else
    S_STG_E_64          R8, 0, 148, CTRL_ALU(1)
    %endif
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

HL_ATTN k_h_attn_l, 4
HL_ATTN k_h_attn_l_h64, 2
