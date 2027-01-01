; ============================================================================
; kernels/sm86/heads_long.inc - fast mode's attention of one token after many
; positions: k_h_attn_l (heads of 128), k_h_attn_l_h64.
;
; The one-token kernels before it (upstream's k_fused_qk_rope_gqa_f16, k_h_attn_1) give a
; query head a CTA.  The heads of a group read the same keys and values, so after a long
; prompt those are read a group's times over, by as many SMs as there are heads.  Here a KV
; head has S CTAs that share the positions out, as many as there are SMs for (32 at most), and
; each takes all of the group's heads (8 at most) over its own.  HF_SPLIT (heads_fast.inc) does
; this for gpt-oss. The decode graph is recorded with these from a number of positions on
; (heads_args.inc p_hl, pack_regime).
;
; Each CTA turns its group's q's itself, a head a warp (the norm or the biases, the RoPE, the scale),
; while its first rows are on their way. The CTA with the token's own position turns k too and writes
; the caches' new row; its warp with that row takes it from shared memory.
;
; Eight warps, each four rows in a row of the caches at a time, w 4 .. w 4 + 3 of 32, with
; the next two times four on their way.  A warp's 32 scores (four rows by eight heads), each a sum over
; the lanes, change places in 31 shuffles so that lane l ends with score l = 8 row + head; its
; heads' largest scores and sums so far go along (m, l, o), as HS_STEP's.  Warp g joins the
; warps' sums of head g through shared memory, four heads at a time, then leaves them in device
; memory, and the KV head's last CTA to come joins the CTAs' and writes the head's row.
;
;   grid = (nkv S), block 256, shared 0x5900, regs 208; FP16 caches
;   c0[0x160] o f32 [head][hd]  [0x168] q|k|v row  [0x170] K  [0x178] V
;   [0x180] state (+20 the position)  [0x190] u32 KV head stride (bytes)  [0x194] f32 scale
;   [0x198] u32 group  [0x19c] u32 1: a KV head has 16 heads, in two parts of 8 with S CTAs each (nkv 2 S in the grid), 0: one part
;   [0x1a0] u64 the join's memory  [0x1a8] u32 S  [0x1ac] u32 ceil(65536 / S)
;   [0x1b0] q's norm  [0x1b8] k's  [0x1c0], [0x1c8], [0x1d0] q's, k's, v's biases  [0x1d8] cos
;   [0x1e0] sin [position][hd / 2]  [0x1e8] f32 eps  [0x1ec] u32 1: the norms, 2: the biases
;   [0x1f0] k in the row  [0x1f8] v
; The join's memory: o [128 heads][32] of a head's f32 values, then {m, l} [128][32] and the
; arrivals u32 [128], 0 between launches (HL_BYTES)
; Registers: R0 lane, R1 warp, R2 the part (KV head), R60 its KV head until the first step, R3 s, R4 the CTA's last + 1, R5 the warp's first row
; now, R6 1, R7 group, R8 .. R11 K, V there, R12 lane >> 3, R13 the warp's weights, R17 the lane's,
; R14 m, R15 l, R16 S, R18 log2 e; R20 .. R35 four rows' values, R36 .. R43 HS_TURN's, R44 .. R83
; scores, weights; q, o, three sets of rows as below; R196 the token's position in the CTA that has it,
; R197 the lane's bytes in a cache's row, R198 the end of the rows to load; P1 .. P5 the lane's bits 16 .. 1
; ============================================================================
%ifndef HL_BYTES                        ; (heads_args.inc has them too)
%define HL_CTAS     32
%define HL_HEADS    128
%define HL_BYTES    (HL_HEADS * (HL_CTAS * (128 * 4 + 8) + 4))
%endif
%define HL_P        0x4000
%define HL_ML       0x4500
%define HL_OWN      0x4700              ; the token's own k and v, FP16
%define HL_QS       0x4900              ; the q's, turned, f32 [8][hd]
%define HL_HALF     (64 * hl_nv)        ; half a head's f32 values, bytes
%define HL_Q(g, v)  (84 + hl_nv * (g) + (v))
%define HL_O(g, v)  (116 + hl_nv * (g) + (v))
%define HL_K(s, j)  (148 + 16 * (s) + hl_nv / 2 * (j))
%define HL_V(s, j)  (156 + 16 * (s) + hl_nv / 2 * (j))
%define HL_RB       (64 * hl_nv)

%macro HL_E4 1+                         ; a line for each of four, _ew its number
    %assign _ew 0
    %rep 4
    %1
    %assign _ew (_ew + 1)
    %endrep
    %undef _ew
%endmacro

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
    S_ISETP_U32_R       CMP_LT, P0, (36 + _j), 198, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P6, (37 + _j), 198, CTRL_YLD(13)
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
; HL_MINE set, d, label: the token's own row, if it is one of HL_LOAD's
%macro HL_MINE 3
    S_IADD3_I           R36, R5, (%2), RZ, CTRL_ALU(6)
    S_ISUB_R            R36, 196, R36, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_LT, P0, R36, 4, CTRL_YLD(13)
    S_BRA               .mine%3, PRED_P0, CTRL_ALU(5)
.on%3:
%endmacro
%macro HL_MINES 2
.mine%2:
    %assign _j 0
    %rep 4
    S_ISETP_U32_I       CMP_EQ, P0, R36, _j, CTRL_YLD(13)
    %if hl_nv == 4
    S_LDS_64            HL_K(%1, _j), 197, HL_OWN, CTRL_WR((1 + (%1)), 1), PRED_P0
    S_LDS_64            HL_V(%1, _j), 197, (HL_OWN + HL_RB), CTRL_WR((1 + (%1)), 1), PRED_P0
    %else
    S_LDS               HL_K(%1, _j), 197, HL_OWN, CTRL_WR((1 + (%1)), 1), PRED_P0
    S_LDS               HL_V(%1, _j), 197, (HL_OWN + HL_RB), CTRL_WR((1 + (%1)), 1), PRED_P0
    %endif
    %assign _j (_j + 1)
    %endrep
    S_BRA               .on%2, PRED_PT, CTRL_ALU(5)
%endmacro
; HL_PAIRS c0, d: R(d), R(d + 1): the vector at that pointer, values 2 lane, 2 lane + 1 and (R(d + 2) ..)
; those half a head on. R27 the bytes there. P2 a lane with pairs; scoreboards 0, 5. Temps R20, R21
%macro HL_PAIRS 2
    S_MOV_C0            R20, (%1), CTRL_WAIT(32, 1)
    S_MOV_C0            R21, (%1 + 4), CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R20, R27, 1, R20, CTRL_ALU(6)
    S_LDG_E_64          (%2), R20, 0, CTRL_WR_RD_WAIT(0, 5, 0, 1), PRED_P2
    S_LDG_E_64          (%2 + 2), R20, HL_HALF, CTRL_WR_RD_WAIT(0, 5, 0, 2), PRED_P2
%endmacro
; HL_TURN x's, bias's, norm's pointers: R44 .. R47 = that head turned (R19 = 8 lane, R27 its bytes in x and the biases).
; P0, temps R20 .. R59
%macro HL_TURN 3
    HL_PAIRS            %1, R28
    S_LOP3_I            R59, R42, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R59, 0, CTRL_YLD(13)
    S_BRA               %%nob, PRED_P0, CTRL_ALU(5)
    HL_PAIRS            %2, R32
    S_NOP               CTRL_WAIT(1, 2)
    HL_E4 S_FADD_R     (28 + _ew), (28 + _ew), (32 + _ew), CTRL_ALU(1)
%%nob:
    S_IMAD_I            R27, R40, HL_HALF, R19, CTRL_ALU(6)    ; the position's row of cos, sin
    HL_PAIRS            0x1d8, R48
    HL_PAIRS            0x1e0, R52
    S_MOV_R             R27, R19, CTRL_ALU(1)
    S_LOP3_I            R59, R42, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R59, 0, CTRL_YLD(13)
    S_BRA               %%non, PRED_P0, CTRL_ALU(5)
    HL_PAIRS            %3, R36
    S_MOV_I             R56, 0, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 2)
    S_FMUL_R            R56, R28, R28, CTRL_ALU(6), PRED_P2
    S_FFMA_R            R56, R29, R29, R56, CTRL_ALU(6), PRED_P2
    S_FFMA_R            R56, R30, R30, R56, CTRL_ALU(6), PRED_P2
    S_FFMA_R            R56, R31, R31, R56, CTRL_ALU(6), PRED_P2
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R57, R56, _d, CTRL_WR(0, 2)
    S_FADD_R            R56, R56, R57, CTRL_WAIT(1, 6)
    %assign _d (_d >> 1)
    %endrep
    S_MOV_C0            R57, 0x1e8, CTRL_ALU(1)
    S_FMUL_I            R56, R56, (0x3c800000 - 0x800000 * (hl_nv / 4)), CTRL_ALU(6)   ; 1 / hd
    S_FADD_R            R56, R56, R57, CTRL_ALU(6)
    S_MUFU              MUFU_RSQ, R56, R56, CTRL_WR(0, 2)
    S_NOP               CTRL_WAIT(1, 1)
    HL_E4 S_FMUL_R     (28 + _ew), (28 + _ew), R56, CTRL_ALU(1)
    S_NOP               CTRL_ALU(3)
    HL_E4 S_FMUL_R     (28 + _ew), (28 + _ew), (36 + _ew), CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
%%non:
    S_NOP               CTRL_WAIT(1, 4)
    S_FMUL_R            R44, R28, R48, CTRL_ALU(1)             ; a c
    S_FMUL_R            R45, R29, R49, CTRL_ALU(1)
    S_FMUL_R            R46, R30, R48, CTRL_ALU(1)             ; b c
    S_FMUL_R            R47, R31, R49, CTRL_ALU(1)
    S_FMUL_R            R56, R30, R52, CTRL_ALU(1)             ; b s
    S_FMUL_R            R57, R31, R53, CTRL_ALU(5)
    S_FFMA_R            R46, R28, R52, R46, CTRL_ALU(1)        ; a s + b c
    S_FFMA_R            R47, R29, R53, R47, CTRL_ALU(1)
    S_FSUB_R            R44, R44, R56, CTRL_ALU(1)             ; a c - b s
    S_FSUB_R            R45, R45, R57, CTRL_ALU(6)
%endmacro
; HL_CACHE first, smem, cache: R(first) .. R(first + 3) as FP16 to the token's row of that cache and to shared
; memory. R41 the row's bytes from the cache's start. Temps R20 .. R23, R48, R49
%macro HL_CACHE 3
    S_MOV_C0            R20, (%3), CTRL_ALU(1)
    S_MOV_C0            R21, (%3 + 4), CTRL_ALU(1)
    S_F32_TO_F16_PACK   R48, (%1 + 1), %1, CTRL_ALU(1)
    S_F32_TO_F16_PACK   R49, (%1 + 3), (%1 + 2), CTRL_ALU(1)
    S_IMAD_I            R22, R0, 4, RZ, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R20, R41, 1, R20, CTRL_ALU(2)
    S_NOP               CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R20, R22, 1, R20, CTRL_ALU(6)
    S_STG_E             R20, 0, R48, CTRL_RD(4, 1), PRED_P2
    S_STG_E             R20, (HL_HALF / 2), R49, CTRL_RD(4, 1), PRED_P2
    S_STS               R22, (%2), R48, CTRL_RD(4, 1), PRED_P2
    S_STS               R22, (%2 + HL_HALF / 2), R49, CTRL_RD(4, 2), PRED_P2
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
    HL_MINE             ((%1 + 2) % 3), 64, %1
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
    S_MOV_C0            R23, 0x19c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)
    S_MOV_C0            R9, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x178, CTRL_ALU(1)
    S_MOV_C0            R11, 0x17c, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(2, 2)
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
    S_MOV_R             R40, R4, CTRL_ALU(1)                   ; the position
    S_IADD3_I           R4, R4, 1, RZ, CTRL_ALU(6)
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
    S_IMIN_U32_R        198, R26, R40, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_LT, P0, R40, R26, CTRL_ALU(1)      ; P0: the CTA that has the token's position
    S_ISETP_U32_R       CMP_LE, P6, R5, R40, CTRL_YLD(13)
    S_MOV_I             196, 0x40000000, CTRL_ALU(6)
    S_SEL_R             R41, R40, 196, P0, CTRL_ALU(6)
    S_SEL_R             196, R41, 196, P6, CTRL_ALU(1)
    S_IADD3_R           R5, R5, R27, RZ, CTRL_ALU(1)           ; the warp's first row
    S_SHF_R_U32_R       R60, R2, R23, CTRL_ALU(6)
    S_IMAD_R            R24, R60, R24, RZ, CTRL_ALU(6)         ; the KV head's caches
    S_IMAD_I            R41, R40, HL_RB, R24, CTRL_ALU(1)      ; the token's row in them
    S_IMAD_WIDE_U32_I   R8, R24, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R24, 1, R10, CTRL_ALU(1)
    S_IMAD_I            R27, R5, HL_RB, RZ, CTRL_ALU(6)
    S_IMAD_I            R27, R0, (2 * hl_nv), R27, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R27, 1, R8, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R27, 1, R10, CTRL_ALU(1)
    S_IMAD_I            197, R0, (2 * hl_nv), RZ, CTRL_ALU(1)
    %assign _j 0
    %rep (8 * hl_nv)
    S_MOV_I             (84 + _j), 0, CTRL_ALU(1)
    S_MOV_I             (116 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %assign _j 0
    %rep 48
    S_MOV_I             (148 + _j), 0, CTRL_ALU(1)             ; (a row that is not there: finite values)
    %assign _j (_j + 1)
    %endrep
    HL_LOAD             0, 0
    HL_LOAD             1, 32
    ; ---- the group's q's, a head a warp: turned, times the scale
    S_MOV_C0            R42, 0x1ec, CTRL_ALU(1)
    S_MOV_R             R43, R19, CTRL_ALU(1)                  ; the scale
    S_ISETP_U32_R       CMP_GE, P0, R1, R7, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P2, R0, (8 * hl_nv), CTRL_YLD(13)
    S_BRA               .turned, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R19, R0, 8, RZ, CTRL_ALU(1)
    S_IMAD_R            R27, R2, R7, R1, CTRL_ALU(6)
    S_IMAD_I            R27, R27, (2 * HL_HALF), RZ, CTRL_ALU(6)
    S_IADD3_R           R27, R27, R19, RZ, CTRL_ALU(6)
    HL_TURN             0x168, 0x1c0, 0x1b0
    HL_E4 S_FMUL_R     (44 + _ew), (44 + _ew), R43, CTRL_ALU(1)
    S_IMAD_I            R22, R1, (2 * HL_HALF), RZ, CTRL_ALU(6)
    S_IADD3_R           R22, R22, R19, RZ, CTRL_ALU(6)
    S_STS_64            R22, HL_QS, R44, CTRL_RD(4, 1), PRED_P2
    S_STS_64            R22, (HL_QS + HL_HALF), R46, CTRL_RD(4, 1), PRED_P2
.turned:
    ; ---- the token's own k and v: warps 0 and 1 of the CTA that has its position
    S_ISETP_U32_I       CMP_EQ, P0, 196, 0x40000000, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_GE, P6, R1, 2, CTRL_ALU(1)
    S_IMAD_I            R19, R0, 8, RZ, CTRL_YLD(13)
    S_BRA               .kept, PRED_P0, CTRL_ALU(5)
    S_BRA               .kept, PRED_P6, CTRL_ALU(5)
    S_NOP               CTRL_WAIT(16, 1)
    S_IMAD_I            R27, R60, (2 * HL_HALF), R19, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_YLD(13)
    S_BRA               .key, PRED_P0, CTRL_ALU(5)
    HL_PAIRS            0x1f8, R28
    S_LOP3_I            R59, R42, 2, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R59, 0, CTRL_YLD(13)
    S_BRA               .nov, PRED_P0, CTRL_ALU(5)
    HL_PAIRS            0x1d0, R32
    S_NOP               CTRL_WAIT(1, 2)
    HL_E4 S_FADD_R     (28 + _ew), (28 + _ew), (32 + _ew), CTRL_ALU(1)
    S_NOP               CTRL_ALU(4)
.nov:
    S_NOP               CTRL_WAIT(1, 2)
    HL_CACHE            28, (HL_OWN + HL_RB), 0x178
    S_BRA               .kept, PRED_PT, CTRL_ALU(5)
.key:
    HL_TURN             0x1f0, 0x1c8, 0x1b8
    HL_CACHE            44, HL_OWN, 0x170
.kept:
    S_NOP               CTRL_WAIT(16, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_IMAD_I            R22, R0, (4 * hl_nv), RZ, CTRL_ALU(6)
    %assign _j 0
    %rep 8
    S_ISETP_U32_I       CMP_GT, P0, R7, _j, CTRL_YLD(13)
    %if hl_nv == 4
    S_LDS_128           HL_Q(_j, 0), R22, (HL_QS + 2 * HL_HALF * _j), CTRL_WR(0, 1), PRED_P0
    %else
    S_LDS_64            HL_Q(_j, 0), R22, (HL_QS + 2 * HL_HALF * _j), CTRL_WR(0, 1), PRED_P0
    %endif
    %assign _j (_j + 1)
    %endrep
    HL_MINE             0, 0, a
    HL_MINE             1, 32, b
    S_NOP               CTRL_WAIT(1, 1)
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
    HL_MINES            0, a
    HL_MINES            1, b
    HL_MINES            2, 0
    HL_MINES            0, 1
    HL_MINES            1, 2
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
    ; the last to come: those that are there, 16 at a time
    S_MOV_R             R118, R38, CTRL_ALU(1)
    S_MOV_R             R119, R39, CTRL_ALU(1)
    S_MOV_R             R124, R34, CTRL_ALU(1)
    S_MOV_R             R125, R35, CTRL_ALU(1)
    %assign _t 0
    %rep 2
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
    %assign _k (16 * _t + _j)
    S_ISETP_U32_I       CMP_GT, P0, R16, _k, CTRL_YLD(13)
    S_LDG_E_64_STRONG_GPU (20 + 2 * _j), R124, (HL_HEADS * HL_CTAS * 512 + 8 * _k), CTRL_WR(0, 1), PRED_P0
    S_LDG_E_64_STRONG_GPU (132 + hl_nv * _j), R118, (128 * hl_nv * _k), CTRL_WR(0, 1), PRED_P0
    %if hl_nv == 4
    S_LDG_E_64_STRONG_GPU (134 + hl_nv * _j), R118, (128 * hl_nv * _k + 8), CTRL_WR(0, 1), PRED_P0
    %endif
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(2)
    S_NOP               CTRL_WAIT(1, 2)
    HL_JOIN             16, 132
    %if _t == 0
    S_MOV_C0            R16, 0x1a8, CTRL_ALU(6)                ; (HS_WEIGHTS took it)
    S_ISETP_U32_I       CMP_LE, P0, R16, 16, CTRL_YLD(13)
    S_BRA               .last, PRED_P0, CTRL_ALU(5)
    S_MOV_R             R84, R61, CTRL_ALU(1)
    S_MOV_R             R85, R15, CTRL_ALU(1)
    %assign _v 0
    %rep hl_nv
    S_MOV_R             (88 + _v), (132 + _v), CTRL_ALU(1)
    %assign _v (_v + 1)
    %endrep
    %endif
    %assign _t (_t + 1)
    %endrep
    S_MOV_R             R20, R84, CTRL_ALU(1)
    S_MOV_R             R21, R85, CTRL_ALU(1)
    S_MOV_R             R22, R61, CTRL_ALU(1)
    S_MOV_R             R23, R15, CTRL_ALU(1)
    %assign _v 0
    %rep hl_nv
    S_MOV_R             (132 + hl_nv + _v), (132 + _v), CTRL_ALU(5)
    S_MOV_R             (132 + _v), (88 + _v), CTRL_ALU(1)
    %assign _v (_v + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    HL_JOIN             2, 132
.last:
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
