; ============================================================================
; kernels/sm86/exact_steer.inc - OP_STEER: what a steering file does to a layer (docs/STEERING.md), by the
; steps of docs/EXACT.md, "Steering", in both modes: for each direction j of the layer, all from the row h as it came,
;   t = the sum of fl(r_i h_i) on 32 lanes, by RMSNorm's tree;  t = fl(t - b);  with the clamp t > 0 ? t : +0
;   c_j = fl(a t);  a vector to add: c_j = -a, and nothing is read
; then h = fl(h - fl(c_j w)) for each in order, and the row is h, or fl(out + h), times a factor where the call has one.
; A direction with a = 0 is left out (h - 0 w could change a zero's sign).
; Rows that are the four copies of each token's stream, one after the other (Qwen4: flag 16, h and out the same): a token has one
; set, whose flags say what h is: 0x400 each copy by itself; 0x800 the mean, fl(fl(fl(x0 + x1) + x2) + x3) / 4, and every copy
; loses the same; 0xc00 the first copy alone.  Then the token's first workgroup does it, and the others have nothing to do.
;   grid (rows), block 512, regs 72, shared memory 0x400
;   c0[0x160] h rows  [0x168] the layer's sets, 32 bytes each: reads [k][n], writes [k][n], {f32, f32} [k]: -a, -b (a
;   vector to add: a, unread); u32 k, 0 to 32; u32 1 the clamp, 4 a vector to add  [0x170] u32 [rows]: each row's set, or
;   0: all have set 1.  (Set 0 is the one with k = 0: a row that nothing steers.)  [0x178] one f32: the factor, or 0
;   [0x180] out rows (h's own, or others)  [0x188] u32 n, a multiple of 32, the rows' stride too  [0x18c] u32 8: out + h; 16: copies
; Warp w takes the directions w, w + 16 and leaves -c_j and a in shared memory; behind the barrier it takes the row's
; blocks w, w + 16, .., ST_P of them at a time.  t - b is t + (-b) and h - c w is h + (-c) w, to the bit.
; ============================================================================
%define ST_P 6
%macro ST_EACH 1+                       ; once for each block at hand, _blk its number
    %assign _blk 0
    %rep ST_P
    %1
    %assign _blk (_blk + 1)
    %endrep
    %undef _blk
%endmacro

align 256
k_x_steer:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(0, 1)
    S_MOV_C0            R2, 0x160, CTRL_ALU(1)                 ; h
    S_MOV_C0            R3, 0x164, CTRL_ALU(1)
    S_MOV_C0            R26, 0x168, CTRL_ALU(1)                ; the sets
    S_MOV_C0            R27, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R28, 0x170, CTRL_ALU(1)                ; each row's
    S_MOV_C0            R29, 0x174, CTRL_ALU(1)
    S_MOV_C0            R10, 0x180, CTRL_ALU(1)                ; out
    S_MOV_C0            R11, 0x184, CTRL_ALU(1)
    S_MOV_C0            R12, 0x188, CTRL_ALU(1)                ; n
    S_MOV_C0            R15, 0x18c, CTRL_ALU(1)                ; flags
    S_MOV_I             R31, 1, CTRL_ALU(1)
    S_MOV_I             R20, 1, CTRL_ALU(2)
    S_LOP3_R            R19, R28, R29, LOP3_OR, CTRL_WAIT(1, 6)
    S_ISETP_U32_I       CMP_NE, P0, R19, 0, CTRL_ALU(1)
    S_LOP3_I            R30, R15, 16, LOP3_AND, CTRL_ALU(6)    ; (copies: four rows a token)
    S_SHF_R_U32_I       R30, R30, 3, CTRL_ALU(6)
    S_SHF_R_U32_R       R30, R1, R30, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R28, R30, 4, R28, CTRL_YLD(13)
    S_LDG_E             R20, R28, 0, CTRL_WR(0, 2), PRED_P0    ; the row's set
    S_NOP               CTRL_WAIT(1, 6)
    S_IMAD_WIDE_U32_I   R26, R20, 32, R26, CTRL_ALU(6)
    S_LDG_E_128         R4, R26, 0, CTRL_WR(0, 1)              ; R4 reads, R6 writes
    S_LDG_E_128         R20, R26, 16, CTRL_WR(0, 2)            ; {-a, -b}, k, flags
    S_NOP               CTRL_WAIT(1, 6)
    S_MOV_R             R8, R20, CTRL_ALU(1)
    S_MOV_R             R9, R21, CTRL_ALU(1)
    S_MOV_R             R14, R22, CTRL_ALU(1)                  ; k
    S_LOP3_R            R15, R15, R23, LOP3_OR, CTRL_ALU(6)
    S_SHF_R_U32_I       R16, R0, 5, CTRL_ALU(1)                ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_SHF_R_U32_I       R18, R12, 5, CTRL_ALU(6)               ; blocks
    S_IMAD_R            R17, R1, R12, R0, CTRL_ALU(6)          ; row n + lane
    S_IMAD_WIDE_U32_I   R2, R17, 4, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R17, 4, R10, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(1)
    S_MOV_R             R19, R16, CTRL_ALU(1)                  ; j
    S_LOP3_I            R13, R15, 4, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R30, R15, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P2, R13, 0, CTRL_ALU(1)        ; P2: a vector to add
    S_ISETP_U32_I       CMP_NE, P3, R30, 0, CTRL_ALU(1)        ; P3: the clamp
    S_ISETP_U32_I       CMP_EQ, P6, R0, 0, CTRL_ALU(1)         ; P6: lane 0
    S_LOP3_I            R24, R15, 0x800, LOP3_AND, CTRL_ALU(1) ; the first copy's workgroup does all, or the first alone
    S_LOP3_I            R25, R1, 3, LOP3_AND, CTRL_ALU(6)
    S_IMAD_R            R24, R24, R25, RZ, CTRL_ALU(1)
    S_LOP3_I            R25, R15, 0xc00, LOP3_AND, CTRL_ALU(1)
    S_MOV_I             R1, 0, CTRL_ALU(6)                     ; copies to come after this one
    S_ISETP_U32_I       CMP_NE, P0, R24, 0, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P5, R25, 0x800, CTRL_YLD(13)   ; P5: from the mean
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_MOV_I             R1, 3, CTRL_ALU(6), PRED_P5

    ; ---- the warp's directions
.dir:
    S_ISETP_U32_R       CMP_GE, P0, R19, R14, CTRL_YLD(13)
    S_BRA               .dirs, PRED_P0, CTRL_ALU(5)
    S_IMAD_WIDE_U32_I   R20, R19, 8, R8, CTRL_ALU(1)
    S_IMAD_R            R24, R19, R12, R0, CTRL_ALU(6)         ; j n + lane
    S_IMAD_WIDE_U32_I   R26, R24, 4, R4, CTRL_ALU(6)
    S_LDG_E             R22, R20, 0, CTRL_WR(0, 1)             ; -a
    S_LDG_E             R23, R20, 4, CTRL_WR(0, 2)             ; -b
    S_NOP               CTRL_WAIT(1, 6)
    S_MOV_R             R25, R22, CTRL_ALU(6)
    S_BRA               .have, PRED_P2, CTRL_ALU(5)
    S_MOV_R             R28, R2, CTRL_ALU(1)
    S_MOV_R             R29, R3, CTRL_ALU(1)
    S_MOV_R             R30, R18, CTRL_ALU(1)
    S_MOV_I             R25, 0, CTRL_ALU(6)                    ; the lane's sum
    S_BRA               .mean, PRED_P5, CTRL_ALU(5)
    ; rounds of sixteen blocks, then eight, four, two and one
    %assign _z 16
    %rep 5
.sz %+ _z:
    S_ISETP_U32_I       CMP_GE, P1, R30, _z, CTRL_YLD(13)
    S_BRA               .sx %+ _z, PRED_NP1, CTRL_ALU(5)
    %assign _j 0
    %rep _z
    S_LDG_E             (32 + _j), R28, (128 * _j), CTRL_WR(0, 1)
    S_LDG_E             (48 + _j), R26, (128 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R31, (128 * _z), R28, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R26, R31, (128 * _z), R26, CTRL_ALU(1)
    %assign _j 0
    %rep _z
    S_FMUL_R            (32 + _j), (32 + _j), (48 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_IADD3_I           R30, R30, -_z, RZ, CTRL_ALU(6)
    %assign _j 0
    %rep _z
    S_FADD_R            R25, R25, (32 + _j), CTRL_ALU(5)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_BRA               .sz %+ _z, PRED_PT, CTRL_ALU(5)
.sx %+ _z:
    %assign _z (_z / 2)
    %endrep
    XSUM32              R25, R24
    S_FADD_R            R25, R25, R23, XC                      ; t - b
    XMAX                R24, R25, RZ, P1                       ; (+0 for a NaN too)
    S_FSEL_R            R25, R24, R25, P3, XC
    S_FMUL_R            R25, R22, R25, XC                      ; -c
.have:
    S_IMAD_I            R24, R19, 8, RZ, CTRL_ALU(6)
    S_STS               R24, 0, R25, CTRL_RD(2, 1), PRED_P6
    S_STS               R24, 4, R22, CTRL_RD(2, 2), PRED_P6
    S_IADD3_I           R19, R19, 16, RZ, CTRL_WAIT(4, 6)
    S_BRA               .dir, PRED_PT, CTRL_ALU(5)
.dirs:
    S_BAR_SYNC          CTRL_ALU(6)

    ; ---- the warp's blocks
    S_IMAD_I            R17, R16, 128, RZ, CTRL_ALU(1)
    S_LOP3_I            R13, R15, 8, LOP3_AND, CTRL_ALU(6)
    S_IMAD_WIDE_U32_R   R2, R17, R31, R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R6, R17, R31, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_R   R10, R17, R31, R10, CTRL_ALU(1)
    S_ISUB_R            R18, R18, R16, CTRL_ALU(1)             ; blocks from this one on
    S_MOV_C0            R4, 0x178, CTRL_ALU(1)
    S_MOV_C0            R5, 0x17c, CTRL_ALU(1)
    S_MOV_I             R20, __float32__(1.0), CTRL_ALU(6)     ; the factor
    S_LOP3_R            R19, R4, R5, LOP3_OR, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_NE, P0, R19, 0, CTRL_YLD(13)
    S_LDG_E             R20, R4, 0, CTRL_WR(0, 2), PRED_P0
    S_NOP               CTRL_WAIT(1, 6)
    S_MOV_R             R4, R2, CTRL_ALU(1)                    ; (where the next copy starts from)
    S_MOV_R             R5, R3, CTRL_ALU(1)
    S_MOV_R             R26, R6, CTRL_ALU(1)
    S_MOV_R             R27, R7, CTRL_ALU(1)
    S_MOV_R             R19, R18, CTRL_ALU(6)
.round:
    ST_EACH             S_ISETP_S32_I CMP_GT, (P1 + _blk), R18, (16 * _blk), CTRL_ALU(1)
    S_NOP               CTRL_YLD(13)
    S_BRA               .copy, PRED_NP1, CTRL_ALU(5)
    ST_EACH             S_LDG_E (32 + _blk), R2, (2048 * _blk), CTRL_WR(0, (1 + _blk / 5)), (P1 + _blk)
    S_MOV_I             R21, 0, CTRL_ALU(1)                    ; j
    S_MOV_R             R28, R6, CTRL_ALU(1)
    S_MOV_R             R29, R7, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P0, R14, 0, CTRL_YLD(13)
    S_BRA               .subs, PRED_P0, CTRL_ALU(5)
.sub:
    S_IMAD_I            R22, R21, 8, RZ, CTRL_ALU(6)
    S_LDS               R23, R22, 0, CTRL_WR(1, 1)
    S_LDS               R24, R22, 4, CTRL_WR(1, 1)
    ST_EACH             S_LDG_E (40 + _blk), R28, (2048 * _blk), CTRL_WR(1, (1 + _blk / 5)), (P1 + _blk)
    S_IADD3_I           R21, R21, 1, RZ, CTRL_WAIT(3, 6)
    S_IMAD_WIDE_U32_I   R28, R12, 4, R28, CTRL_ALU(1)
    S_LOP3_I            R24, R24, 0x7fffffff, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P0, R24, 0, CTRL_YLD(13)
    S_BRA               .next, PRED_P0, CTRL_ALU(5)            ; (a = 0)
    ST_EACH             S_FMUL_R (40 + _blk), R23, (40 + _blk), CTRL_ALU(1)
    ST_EACH             S_FADD_R (32 + _blk), (32 + _blk), (40 + _blk), CTRL_ALU(1)
.next:
    S_ISETP_U32_R       CMP_LT, P0, R21, R14, CTRL_YLD(13)
    S_BRA               .sub, PRED_P0, CTRL_ALU(5)
.subs:
    S_NOP               CTRL_WAIT(1, 6)                        ; (a row without directions: its values are here)
    S_ISETP_U32_I       CMP_EQ, P0, R13, 0, CTRL_YLD(13)
    S_BRA               .put, PRED_P0, CTRL_ALU(5)
    ST_EACH             S_LDG_E (40 + _blk), R10, (2048 * _blk), CTRL_WR(0, (1 + _blk / 5)), (P1 + _blk)
    S_NOP               CTRL_WAIT(1, 6)
    ST_EACH             S_FADD_R (32 + _blk), (40 + _blk), (32 + _blk), CTRL_ALU(1)
    S_NOP               CTRL_ALU(6)
.put:
    ST_EACH             S_FMUL_R (32 + _blk), (32 + _blk), R20, CTRL_ALU(1)
    S_NOP               CTRL_ALU(6)
    ST_EACH             S_STG_E R10, (2048 * _blk), (32 + _blk), CTRL_RD(2, (1 + _blk / 5)), (P1 + _blk)
    S_IADD3_I           R18, R18, (-16 * ST_P), RZ, CTRL_WAIT(4, 1)
    S_IMAD_WIDE_U32_I   R2, R31, (2048 * ST_P), R2, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R6, R31, (2048 * ST_P), R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R10, R31, (2048 * ST_P), R10, CTRL_ALU(6)
    S_BRA               .round, PRED_PT, CTRL_ALU(5)

    ; ---- the next copy, which loses the same
.copy:
    S_ISETP_U32_I       CMP_EQ, P0, R1, 0, CTRL_YLD(13)
    S_EXIT              PRED_P0, CTRL_ALU(5)
    S_IADD3_I           R1, R1, -1, RZ, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(6)
    S_MOV_R             R2, R4, CTRL_ALU(1)
    S_MOV_R             R3, R5, CTRL_ALU(1)
    S_MOV_R             R10, R4, CTRL_ALU(1)
    S_MOV_R             R11, R5, CTRL_ALU(1)
    S_MOV_R             R6, R26, CTRL_ALU(1)
    S_MOV_R             R7, R27, CTRL_ALU(1)
    S_MOV_R             R18, R19, CTRL_ALU(6)
    S_BRA               .round, PRED_PT, CTRL_ALU(5)

    ; ---- the lane's sum over the mean of the four copies: rounds of four blocks, then two and one
.mean:
    S_IMAD_WIDE_U32_I   R56, R12, 4, R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R58, R12, 8, R28, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R60, R12, 12, R28, CTRL_ALU(6)
    %assign _z 4
    %rep 3
.mz %+ _z:
    S_ISETP_U32_I       CMP_GE, P1, R30, _z, CTRL_YLD(13)
    S_BRA               .mx %+ _z, PRED_NP1, CTRL_ALU(5)
    %assign _j 0
    %rep _z
    S_LDG_E             (32 + _j), R28, (128 * _j), CTRL_WR(0, 1)
    S_LDG_E             (36 + _j), R56, (128 * _j), CTRL_WR(0, 1)
    S_LDG_E             (40 + _j), R58, (128 * _j), CTRL_WR(0, 1)
    S_LDG_E             (44 + _j), R60, (128 * _j), CTRL_WR(0, 1)
    S_LDG_E             (48 + _j), R26, (128 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R28, R31, (128 * _z), R28, CTRL_WAIT(1, 1)
    S_IMAD_WIDE_U32_I   R56, R31, (128 * _z), R56, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R58, R31, (128 * _z), R58, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R60, R31, (128 * _z), R60, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R26, R31, (128 * _z), R26, CTRL_ALU(1)
    S_IADD3_I           R30, R30, -_z, RZ, CTRL_ALU(1)
    %assign _c 36
    %rep 3
    %assign _j 0
    %rep _z
    S_FADD_R            (32 + _j), (32 + _j), (_c + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _c (_c + 4)
    %endrep
    %assign _j 0
    %rep _z
    S_FMUL_I            (32 + _j), (32 + _j), __float32__(0.25), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _j 0
    %rep _z
    S_FMUL_R            (32 + _j), (32 + _j), (48 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(6)
    %assign _j 0
    %rep _z
    S_FADD_R            R25, R25, (32 + _j), CTRL_ALU(5)
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_ALU(1)
    S_BRA               .mz %+ _z, PRED_PT, CTRL_ALU(5)
.mx %+ _z:
    %assign _z (_z / 2)
    %endrep
    S_BRA               .sx1, PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
