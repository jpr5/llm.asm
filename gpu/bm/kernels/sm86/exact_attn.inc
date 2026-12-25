; ============================================================================
; kernels/sm86/exact_attn.inc - the exact rows' q/k norm, RoPE, KV
; store and attention (docs/EXACT.md "RMSNorm", "RoPE", "Attention"), and
; the embedding row. head_dim 128; the KV cache in f32 rows of 128
; ([kv head][position][128], ATA_KVSTRIDE bytes per kv head).
; ============================================================================

; ----------------------------------------------------------------------------
; k_x_rope: per (head, token), one warp: the head's q or k norm (the 32-lane
; tree; lane l holds x_l, x_l+32, x_l+64, x_l+96), RoPE (split halves: pairs
; (i, i+64) with the position's cos_i, sin_i: x1' = fma(-x2, s, fl(x1 c)),
; x2' = fma(x1, s, fl(x2 c))); q written back in place; k to the K cache and
; the head's v row to the V cache at the token's position.
;   grid = (nh + nkv, B), block 32, regs 64
;   c0[0x160] q|k|v rows  [0x168] q norm  [0x170] k norm  [0x178] K cache
;   [0x180] V cache  [0x188] cos [pos][64]  [0x190] sin  [0x198] state (+20
;   first position)  [0x1a0] u32 q|k|v row (floats)  [0x1a4] u32 nh
;   [0x1a8] u32 nkv  [0x1ac] u32 KV head stride (bytes)  [0x1b0] f32 eps
;   [0x1b4] (unused)  [0x1b8] u32 ATF_QKNORM: norm first
; ----------------------------------------------------------------------------
align 256
k_x_rope:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R12, 0x198, CTRL_ALU(1)
    S_MOV_C0            R13, 0x19c, CTRL_ALU(6)
    S_LDG_E             R3, R12, 20, CTRL_WR(3, 1)             ; first position
    S_MOV_C0            R24, 0x1a0, CTRL_ALU(1)                ; ldq
    S_MOV_C0            R25, 0x1a4, CTRL_ALU(1)                ; nh
    S_MOV_C0            R26, 0x1a8, CTRL_ALU(1)                ; nkv
    S_MOV_C0            R27, 0x1ac, CTRL_ALU(1)                ; KV head stride
    S_MOV_I             R31, 1, CTRL_ALU(1)
    S_MOV_C0            R4, 0x160, CTRL_ALU(1)
    S_MOV_C0            R5, 0x164, CTRL_ALU(1)
    S_MOV_C0            R6, 0x168, CTRL_ALU(1)                 ; q norm
    S_MOV_C0            R7, 0x16c, CTRL_ALU(1)
    S_MOV_C0            R8, 0x170, CTRL_ALU(1)                 ; k norm
    S_MOV_C0            R9, 0x174, CTRL_ALU(2)
    S_NOP               CTRL_WAIT(7, 6)
    S_ISETP_U32_R       CMP_LT, P0, R1, R25, CTRL_ALU(1)       ; P0: a q head
    S_IADD3_R           R3, R3, R2, RZ, CTRL_WAIT_YLD(8, 12)        ; pos
    S_SEL_R             R6, R6, R8, P0, CTRL_ALU(6)            ; its norm
    S_SEL_R             R7, R7, R9, P0, CTRL_ALU(1)
    ; x: row b, column 128 h + lane (q heads, then k heads)
    S_IMAD_R            R28, R2, R24, R0, CTRL_ALU(6)
    S_IMAD_I            R28, R1, 128, R28, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R28, 4, R4, CTRL_ALU(6)            ; &x
    S_IMAD_WIDE_U32_I   R6, R0, 4, R6, CTRL_ALU(6)             ; &g
    S_LDG_E             R10, R4, 0, CTRL_WR(0, 1)
    S_LDG_E             R11, R4, 128, CTRL_WR(0, 1)
    S_LDG_E             R12, R4, 256, CTRL_WR(0, 1)
    S_LDG_E             R13, R4, 384, CTRL_WR(0, 1)
    S_LDG_E             R14, R6, 0, CTRL_WR(1, 1)
    S_LDG_E             R15, R6, 128, CTRL_WR(1, 1)
    S_LDG_E             R16, R6, 256, CTRL_WR(1, 1)
    S_LDG_E             R17, R6, 384, CTRL_WR(1, 1)
    ; cos / sin of the position: [pos][64], i = lane and lane + 32
    S_IMAD_I            R29, R3, 64, R0, CTRL_ALU(1)
    S_MOV_C0            R8, 0x188, CTRL_ALU(1)
    S_MOV_C0            R9, 0x18c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R8, R29, 4, R8, CTRL_ALU(1)
    S_MOV_C0            R18, 0x190, CTRL_ALU(1)
    S_MOV_C0            R19, 0x194, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R29, 4, R18, CTRL_ALU(4)
    S_LDG_E             R40, R8, 0, CTRL_WR(2, 1)              ; c0
    S_LDG_E             R41, R8, 128, CTRL_WR(2, 1)            ; c1
    S_LDG_E             R42, R18, 0, CTRL_WR(2, 1)             ; s0
    S_LDG_E             R43, R18, 128, CTRL_WR(2, 1)           ; s1
    S_MOV_C0            R30, 0x1b8, CTRL_ALU(6)
    S_LOP3_I            R30, R30, 1, LOP3_AND, CTRL_ALU(6)
    S_ISETP_U32_I       CMP_EQ, P1, R30, 0, CTRL_YLD(13)
    S_NOP               CTRL_WAIT(3, 2)                        ; x, g
    S_BRA               .rope, PRED_P1, CTRL_ALU(5)
    ; norm: acc_lane = fma over i = lane, +32, +64, +96 from +0; the tree
    S_FFMA_R            R20, R10, R10, RZ, CTRL_ALU(6)
    S_FFMA_R            R20, R11, R11, R20, CTRL_ALU(6)
    S_FFMA_R            R20, R12, R12, R20, CTRL_ALU(6)
    S_FFMA_R            R20, R13, R13, R20, CTRL_ALU(6)
    S_SHFL_BFLY         R21, R20, 8, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 16, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 4, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 1, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)
    S_SHFL_BFLY         R21, R20, 2, CTRL_WR(0, 2)
    S_FADD_R            R20, R20, R21, CTRL_WAIT(1, 6)         ; ss
    S_MOV_I             R21, 0x43000000, CTRL_ALU(6)           ; 128.0
    XDIV                R22, R20, R21, R44
    S_MOV_C0            R23, 0x1b0, CTRL_ALU(6)
    S_FADD_R            R22, R22, R23, CTRL_ALU(6)
    XSQRT               R22, R22, R44
    S_MOV_I             R23, XF_ONE, CTRL_ALU(6)
    XDIV                R22, R23, R22, R44                     ; inv
    S_FMUL_R            R10, R10, R22, CTRL_ALU(1)
    S_FMUL_R            R11, R11, R22, CTRL_ALU(1)
    S_FMUL_R            R12, R12, R22, CTRL_ALU(1)
    S_FMUL_R            R13, R13, R22, CTRL_ALU(4)
    S_FMUL_R            R10, R10, R14, CTRL_ALU(1)
    S_FMUL_R            R11, R11, R15, CTRL_ALU(1)
    S_FMUL_R            R12, R12, R16, CTRL_ALU(1)
    S_FMUL_R            R13, R13, R17, CTRL_ALU(4)
.rope:
    S_NOP               CTRL_WAIT(4, 2)                        ; cos, sin
    ; pair (x0 = R10, x2 = R12) with c0, s0; (x1 = R11, x3 = R13) with c1, s1
    S_FMUL_R            R20, R10, R40, CTRL_ALU(1)             ; fl(x1 c)
    S_FMUL_R            R21, R12, R40, CTRL_ALU(1)             ; fl(x2 c)
    S_FMUL_R            R22, R11, R41, CTRL_ALU(1)
    S_FMUL_R            R23, R13, R41, CTRL_ALU(1)
    S_LOP3_I            R32, R12, 0x80000000, LOP3_XOR, CTRL_ALU(1)   ; -x2
    S_LOP3_I            R33, R13, 0x80000000, LOP3_XOR, CTRL_ALU(5)
    S_FFMA_R            R34, R32, R42, R20, CTRL_ALU(1)        ; x1'
    S_FFMA_R            R35, R10, R42, R21, CTRL_ALU(1)        ; x2'
    S_FFMA_R            R36, R33, R43, R22, CTRL_ALU(1)
    S_FFMA_R            R37, R11, R43, R23, CTRL_ALU(4)
    S_BRA               .k, PRED_NP0, CTRL_ALU(5)
    ; a q head: in place
    S_STG_E             R4, 0, R34, CTRL_ALU(1)
    S_STG_E             R4, 128, R36, CTRL_ALU(1)
    S_STG_E             R4, 256, R35, CTRL_ALU(1)
    S_STG_E             R4, 384, R37, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
.k:
    ; kv = h - nh; K / V cache + kv stride + pos 512 + 4 lane; v at x + 4 nkv 128
    S_ISUB_R            R28, R1, R25, CTRL_ALU(1)              ; kv
    S_SHL_I             R29, R26, 9, CTRL_ALU(6)               ; nkv 512 bytes
    S_IMAD_WIDE_U32_I   R8, R29, 1, R4, CTRL_ALU(6)            ; &v
    S_LDG_E             R44, R8, 0, CTRL_WR(0, 1)
    S_LDG_E             R45, R8, 128, CTRL_WR(0, 1)
    S_LDG_E             R46, R8, 256, CTRL_WR(0, 1)
    S_LDG_E             R47, R8, 384, CTRL_WR(0, 1)
    S_IMAD_R            R30, R28, R27, RZ, CTRL_ALU(6)         ; kv stride
    S_IMAD_I            R29, R3, 512, R30, CTRL_ALU(6)         ; + pos 512
    S_IMAD_I            R29, R0, 4, R29, CTRL_ALU(6)           ; + 4 lane
    S_MOV_C0            R6, 0x178, CTRL_ALU(1)
    S_MOV_C0            R7, 0x17c, CTRL_ALU(1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R6, R29, 1, R6, CTRL_ALU(2)
    S_IMAD_WIDE_U32_I   R18, R29, 1, R18, CTRL_ALU(6)
    S_STG_E             R6, 0, R34, CTRL_ALU(1)
    S_STG_E             R6, 128, R36, CTRL_ALU(1)
    S_STG_E             R6, 256, R35, CTRL_ALU(1)
    S_STG_E             R6, 384, R37, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(1, 9)
    S_STG_E             R18, 0, R44, CTRL_ALU(1)
    S_STG_E             R18, 128, R45, CTRL_ALU(1)
    S_STG_E             R18, 256, R46, CTRL_ALU(1)
    S_STG_E             R18, 384, R47, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL

; ----------------------------------------------------------------------------
; k_x_attn: causal GQA over the f32 cache (docs/EXACT.md "Attention"). A CTA
; per (kv head, token), a warp per query head of the group; the query at
; position p = first + b sees n = p + 1 positions in chunks of 512 from 0.
; Per chunk: scores s_t = fl(dot(q, k_t) scale), a lane per position (its 32
; accumulators are the contract's lanes, then the tree); the max (n < 64 in
; order, else lane j's max over x_j, x_j+32, .., the written tree, the rest
; in order); e_t = exp(fl(s_t - M)) by lanes; S by the 8 sums then the rest
; in order; p_t = fl(e_t fl(1/S)); o_i = fma(p_t, v_t,i, o_i) over t, lanes
; over i. One chunk: out = o. Several: a first pass keeps each chunk's M_c,
; S_c; M, w_c = fl(exp(fl(M_c - M)) S_c), L, a_c = fl(w_c / L); a second pass
; out_i = fma(a_c, o_c,i, out_i) in chunk order. Every warp of a CTA has the
; same n, so the CTA's barriers are uniform.
;   grid = (nkv, B), block 32 group, shared 4096 per warp, regs 128
;   c0[0x160] out rows (f32)  [0x168] q|k|v rows  [0x170] K cache  [0x178] V
;   cache  [0x180] state (+20 first position)  [0x188] u32 q|k|v row (floats)
;   [0x18c] u32 out row (floats)  [0x190] u32 KV head stride (bytes)
;   [0x194] f32 scale  [0x198] u32 group
; Shared, per warp at 4096 w: q [128] at 0, s / e / p [512] at 512, the max
; lanes [32] at 2560, chunk records {M_c or a_c, S_c} [64] at 2688.
; Registers: R0 lane, R1 warp, R2 kv, R3 b, R6 the warp's shared base, R7 n,
; R8 chunks, R9 phase (1: the first pass of several), R10:R11 K head,
; R12:R13 V head, R14 scale, R15 c, R16 t0, R17 m, R20 M, R21 S, R22 inv,
; R24..R27 o, R28..R31 out, R32..R47 XDIV / XEXP temps, R48..R63 K loads,
; R64..R95 dot lanes, R96..R111 q loads, R112.. loop temps.
; ----------------------------------------------------------------------------
%define XA_SC       512
%define XA_RED      2560
%define XA_ML       2688

; XA_LOOP_IT: R112 = iterations of 32 positions (ceil(m / 32)), R113 = 0
%macro XA_ITS 0
    S_IADD3_I           R112, R17, 31, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R112, R112, 5, CTRL_ALU(1)
    S_MOV_I             R113, 0, CTRL_ALU(6)
%endmacro

; XATTN name, tiled, head_dim (64 or 128: a lane holds _nv = head_dim / 32
; values of a row; the notes above are 128's): the kernel. Tiled (k_x_attn_t, a prompt chunk's rows):
; the scores read K from a tile of 32 rows in shared memory at XA_TILE
; (stride XA_TROW: LDS.128 of 32 rows conflict-free), which warps 0 .. 3 fill
; with coalesced loads, so the group's warps read each K row once per CTA
; (a group of 4 or more: p_x_att_t); shared 0xC200 (with 100 KB carveout:
; two CTAs a SM). The same steps. win (the _w kernels): the positions from lo =
; max(n - c0[0x1a0], 0) on (a window of 0: from 0). The chunks end where they do
; without one, so lo's is short where lo is inside it; c counts from that chunk.
; R4: lo, R5: its chunk. And the head's attention sink a, a score without a
; value: c0[0x1a8] f32 [query heads], or 0. One chunk: o_i = fl(c o_i), c = fl(S
; / fl(S + exp(fl(a - M)))); several: L ends with + exp(fl(a - M)). R18: a (-inf
; for none: exp 0, c 1), R23: c.
; win 2 (k_x_attn_i, Inkling 2): the same, and a score is fl(s + b_t), b_t the chain fma(r_j, B_d,j, b)
; over j < 16 from +0, d = p - t, 0 from d = c0[0x1cc] on: c0[0x1b8] B f32 [d][16]  [0x1c0] r's rows
; f32 [B][q heads][16]  [0x1c8] u32 their distance (floats); the sinks are rows too, c0[0x1b0] u32
; floats apart; position t is in row t & c0[0x1d0] of a cache. Shared, per warp: r at 3200. R19: that mask
%define XA_TILE     0x8000
%define XA_REL      3200
%define XA_TROW     (4 * _hd + 16)
; XA_LDGN, XA_STSN: a lane's _nv values of a row (4: .128, 2: .64)
%macro XA_LDGN 5
    %if _nv == 4
    S_LDG_E_128         %1, %2, %3, %4, %5
    %else
    S_LDG_E_64          %1, %2, %3, %4, %5
    %endif
%endmacro
%macro XA_STSN 5
    %if _nv == 4
    S_STS_128           %1, %2, %3, %4, %5
    %else
    S_STS_64            %1, %2, %3, %4, %5
    %endif
%endmacro
%macro XATTN 3-4 0
%assign _hd %3
%assign _nv (%3 / 32)
align 256
%1:
    X_ENTRY
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R2, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R3, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R18, 0x180, CTRL_ALU(1)
    S_MOV_C0            R19, 0x184, CTRL_ALU(6)
    S_LDG_E             R9, R18, 20, CTRL_WR(3, 1)             ; first position
    S_MOV_C0            R14, 0x194, CTRL_ALU(1)                ; scale
    S_MOV_C0            R112, 0x188, CTRL_ALU(1)               ; ldq
    S_MOV_C0            R113, 0x198, CTRL_ALU(1)               ; group
    S_MOV_C0            R114, 0x190, CTRL_ALU(1)               ; KV head stride
    S_MOV_I             R115, 1, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(7, 6)
    S_SHF_R_U32_I       R1, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R0, R0, 31, LOP3_AND, CTRL_ALU(1)      ; lane
    S_IADD3_R           R7, R9, R3, RZ, CTRL_WAIT(8, 6)        ; p
    S_IADD3_I           R7, R7, 1, RZ, CTRL_ALU(1)             ; n
    S_SHL_I             R6, R1, 12, CTRL_ALU(5)                ; shared base
    S_IADD3_I           R8, R7, 511, RZ, CTRL_ALU(6)
    S_SHF_R_U32_I       R8, R8, 9, CTRL_ALU(1)                 ; chunks
    %if %4
    S_MOV_C0            R118, 0x1a0, CTRL_ALU(6)               ; the window
    S_ISETP_U32_I       CMP_EQ, P0, R118, 0, CTRL_ALU(1)
    S_ISETP_U32_R       CMP_GE, P1, R118, R7, CTRL_ALU(1)
    S_ISUB_R            R4, R7, R118, CTRL_YLD(13)
    S_SEL_R             R4, RZ, R4, P0, CTRL_ALU(6)
    S_SEL_R             R4, RZ, R4, P1, CTRL_ALU(6)            ; lo
    S_SHF_R_U32_I       R5, R4, 9, CTRL_ALU(6)                 ; its chunk
    S_ISUB_R            R8, R8, R5, CTRL_ALU(6)                ; the chunks from it on
    %endif
    ; q: row b, head kv group + warp; lane's 4 values to shared
    S_IMAD_R            R116, R2, R113, R1, CTRL_ALU(6)        ; q head
    S_IMAD_R            R117, R3, R112, R0, CTRL_ALU(6)
    S_IMAD_I            R117, R116, _hd, R117, CTRL_ALU(6)
    S_MOV_C0            R18, 0x168, CTRL_ALU(1)
    S_MOV_C0            R19, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R117, 4, R18, CTRL_ALU(6)
    %assign _j 0
    %rep _nv
    S_LDG_E             (48 + _j), R18, (128 * _j), CTRL_WR(0, 1)
    %assign _j (_j + 1)
    %endrep
    S_IMAD_I            R118, R0, 4, R6, CTRL_ALU(1)           ; base + 4 lane
    S_IMAD_R            R119, R2, R114, RZ, CTRL_ALU(1)        ; kv stride
    S_MOV_C0            R10, 0x170, CTRL_ALU(1)
    S_MOV_C0            R11, 0x174, CTRL_ALU(1)
    S_MOV_C0            R12, 0x178, CTRL_ALU(1)
    S_MOV_C0            R13, 0x17c, CTRL_ALU(4)
    S_IMAD_WIDE_U32_I   R10, R119, 1, R10, CTRL_ALU(2)         ; K head
    S_IMAD_WIDE_U32_I   R12, R119, 1, R12, CTRL_ALU(2)         ; V head
    S_NOP               CTRL_WAIT(1, 9)
    %assign _j 0
    %rep _nv
    S_STS               R118, (128 * _j), (48 + _j), CTRL_RD(2, (1 + (_j + 1) / _nv))
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    %if %4
    S_MOV_C0            R112, 0x1a8, CTRL_ALU(1)
    S_MOV_C0            R113, 0x1ac, CTRL_ALU(6)
    S_LOP3_R            R114, R112, R113, LOP3_OR, CTRL_ALU(1)
    %if %4 == 2
    S_MOV_C0            R115, 0x1b0, CTRL_ALU(6)
    S_IMAD_R            R115, R3, R115, R116, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R112, R115, 4, R112, CTRL_ALU(1)
    S_MOV_I             R115, 1, CTRL_ALU(6)
    %else
    S_IMAD_WIDE_U32_I   R112, R116, 4, R112, CTRL_ALU(6)
    %endif
    S_ISETP_U32_I       CMP_NE, P0, R114, 0, CTRL_YLD(13)
    S_MOV_I             R18, 0xff800000, CTRL_ALU(6)
    S_LDG_E             R18, R112, 0, CTRL_WR(0, 2), PRED_P0
    S_NOP               CTRL_WAIT(1, 6)
    %endif
    %if %4 == 2
    S_MOV_C0            R112, 0x1c0, CTRL_ALU(1)
    S_MOV_C0            R113, 0x1c4, CTRL_ALU(1)
    S_MOV_C0            R114, 0x1c8, CTRL_ALU(1)
    S_MOV_C0            R19, 0x1d0, CTRL_ALU(6)                ; the ring's mask
    S_IMAD_R            R114, R3, R114, RZ, CTRL_ALU(6)
    S_IMAD_I            R114, R116, 16, R114, CTRL_ALU(6)
    S_IADD3_R           R114, R114, R0, RZ, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R112, R114, 4, R112, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_LT, P0, R0, 16, CTRL_YLD(13)
    S_IMAD_I            R114, R0, 4, R6, CTRL_ALU(6)
    S_LDG_E             R112, R112, 0, CTRL_WR(0, 2), PRED_P0
    S_NOP               CTRL_WAIT(1, 6)
    S_STS               R114, XA_REL, R112, CTRL_RD(2, 2), PRED_P0
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    %endif
    ; phase: 1 with several chunks (a first pass for M_c, S_c), else 0
    S_ISETP_U32_I       CMP_GT, P0, R8, 1, CTRL_YLD(13)
    S_SEL_R             R9, R115, RZ, P0, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(6)                    ; c
    S_MOV_I             R28, 0, CTRL_ALU(1)
    S_MOV_I             R29, 0, CTRL_ALU(1)
    S_MOV_I             R30, 0, CTRL_ALU(1)
    S_MOV_I             R31, 0, CTRL_ALU(6)

.chunk:
    %if %4
    ; t0 = max(512 (c + lo's chunk), lo), m = its chunk's end or n - t0
    S_IADD3_R           R16, R15, R5, RZ, CTRL_ALU(6)
    S_SHL_I             R16, R16, 9, CTRL_ALU(6)
    S_ISUB_R            R17, R7, R16, CTRL_ALU(6)
    S_IMIN_S32_I        R17, R17, 512, CTRL_ALU(6)
    S_IADD3_R           R17, R17, R16, RZ, CTRL_ALU(1)         ; the end
    S_ISETP_U32_R       CMP_LT, P0, R16, R4, CTRL_YLD(13)
    S_SEL_R             R16, R4, R16, P0, CTRL_ALU(6)
    S_ISUB_R            R17, R17, R16, CTRL_ALU(6)
    %else
    ; t0 = 512 c, m = min(512, n - t0)
    S_SHL_I             R16, R15, 9, CTRL_ALU(6)
    S_ISUB_R            R17, R7, R16, CTRL_ALU(6)
    S_IMIN_S32_I        R17, R17, 512, CTRL_ALU(6)
    %endif
    XA_ITS
    ; ---- scores: position tt = 32 it + lane
.sc_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R112, CTRL_YLD(13)
    S_BRA               .sc_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R114, R113, 32, R0, CTRL_ALU(6)        ; tt
    S_ISETP_U32_R       CMP_LT, P1, R114, R17, CTRL_ALU(1)     ; a position
    %if %2
    ; the tile: K rows t0 + 32 it + w + 4 k (k < 8; past m: the chunk's last
    ; position), 4 _nv bytes at 4 _nv lane each, by warps 0 .. 3
    S_IMAD_I            R124, R113, 32, R1, CTRL_ALU(1)        ; 32 it + w
    S_IMAD_I            R125, R113, 32, RZ, CTRL_ALU(1)
    S_IMAD_I            R126, R0, (4 * _nv), RZ, CTRL_ALU(1)   ; 4 _nv lane
    S_ISETP_U32_I       CMP_LT, P3, R1, 4, CTRL_ALU(3)         ; a loading warp
    S_IADD3_R           R124, R124, R16, RZ, CTRL_ALU(1)
    S_IADD3_I           R125, R125, 32, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P5, R125, R17, CTRL_YLD(13)    ; the tile passes m
    S_BRA               .tl_clamp, PRED_P5, CTRL_ALU(5)
    S_IMAD_I            R116, R124, (4 * _hd), R126, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R48, R116, 1, R10, CTRL_ALU(6)
    %assign _k 0
    %rep 8
    XA_LDGN             (64 + 4 * _k), R48, (16 * _hd * _k), CTRL_WR(0, 1), PRED_P3
    %assign _k (_k + 1)
    %endrep
    S_BRA               .tl_sts, PRED_PT, CTRL_ALU(5)
.tl_clamp:
    S_IADD3_R           R125, R16, R17, RZ, CTRL_ALU(6)
    S_IADD3_I           R125, R125, -1, RZ, CTRL_ALU(6)        ; the last position
    %assign _k 0
    %rep 8
    S_IADD3_I           R116, R124, (4 * _k), RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_GT, P4, R116, R125, CTRL_YLD(13)
    S_SEL_R             R116, R125, R116, P4, CTRL_ALU(6)
    S_IMAD_I            R116, R116, (4 * _hd), R126, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (48 + 2 * _k), R116, 1, R10, CTRL_ALU(6)
    XA_LDGN             (64 + 4 * _k), (48 + 2 * _k), 0, CTRL_WR(0, 1), PRED_P3
    %assign _k (_k + 1)
    %endrep
.tl_sts:
    S_IMAD_I            R127, R1, XA_TROW, R126, CTRL_ALU(6)
    S_IADD3_I           R127, R127, XA_TILE, RZ, CTRL_ALU(6)   ; tile row w, + 4 _nv lane
    S_NOP               CTRL_WAIT(1, 1)
    %assign _k 0
    %rep 8
    XA_STSN             R127, (4 * XA_TROW * _k), (64 + 4 * _k), CTRL_RD(2, 1), PRED_P3
    %assign _k (_k + 1)
    %endrep
    S_IMAD_I            R118, R0, XA_TROW, RZ, CTRL_ALU(6)
    S_IADD3_I           R118, R118, XA_TILE, RZ, CTRL_ALU(1)   ; the lane's row
    S_MOV_R             R117, R6, CTRL_ALU(1)                  ; &q
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    %else
    S_IADD3_R           R116, R16, R114, RZ, CTRL_YLD(12)       ; t
    S_SEL_R             R116, R116, R16, P1, CTRL_ALU(6)       ; (t0 past m)
    %if %4 == 2
    S_ISUB_R            R127, R7, R116, CTRL_ALU(1)            ; d + 1
    S_LOP3_R            R116, R116, R19, LOP3_AND, CTRL_ALU(6)
    %endif
    S_IMAD_WIDE_U32_I   R118, R116, (4 * _hd), R10, CTRL_ALU(6)      ; &k_t
    S_MOV_R             R117, R6, CTRL_ALU(6)                  ; &q
    %endif
    %assign _s 0
    %rep (_hd / 16)
    %if %2
    S_LDS_128           R48, R118, (64 * _s), CTRL_WR(0, 1)
    S_LDS_128           R52, R118, (64 * _s + 16), CTRL_WR(0, 1)
    S_LDS_128           R56, R118, (64 * _s + 32), CTRL_WR(0, 1)
    S_LDS_128           R60, R118, (64 * _s + 48), CTRL_WR(0, 1)
    %else
    S_LDG_E_128         R48, R118, (64 * _s), CTRL_WR(0, 1)
    S_LDG_E_128         R52, R118, (64 * _s + 16), CTRL_WR(0, 1)
    S_LDG_E_128         R56, R118, (64 * _s + 32), CTRL_WR(0, 1)
    S_LDG_E_128         R60, R118, (64 * _s + 48), CTRL_WR(0, 1)
    %endif
    S_LDS_128           R96, R117, (64 * _s), CTRL_WR(1, 1)
    S_LDS_128           R100, R117, (64 * _s + 16), CTRL_WR(1, 1)
    S_LDS_128           R104, R117, (64 * _s + 32), CTRL_WR(1, 1)
    S_LDS_128           R108, R117, (64 * _s + 48), CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(3, 1)
    %assign _e 0
    %rep 16
    %if _s < 2
    S_FFMA_R            (64 + 16 * (_s & 1) + _e), (96 + _e), (48 + _e), RZ, CTRL_ALU(1)
    %else
    S_FFMA_R            (64 + 16 * (_s & 1) + _e), (96 + _e), (48 + _e), (64 + 16 * (_s & 1) + _e), CTRL_ALU(1)
    %endif
    %assign _e (_e + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _s (_s + 1)
    %endrep
    ; the tree: v_l = (a_l + a_l+8) + (a_l+16 + a_l+24); w_l = v_l + v_l+4;
    ; (w0 + w1) + (w2 + w3)
    %assign _l 0
    %rep 8
    S_FADD_R            (64 + _l), (64 + _l), (72 + _l), CTRL_ALU(1)
    S_FADD_R            (80 + _l), (80 + _l), (88 + _l), CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    S_NOP               CTRL_ALU(4)
    %assign _l 0
    %rep 8
    S_FADD_R            (64 + _l), (64 + _l), (80 + _l), CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    %assign _l 0
    %rep 4
    S_FADD_R            (64 + _l), (64 + _l), (68 + _l), CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    S_NOP               CTRL_ALU(5)
    S_FADD_R            R64, R64, R65, CTRL_ALU(1)
    S_FADD_R            R66, R66, R67, CTRL_ALU(5)
    S_FADD_R            R64, R64, R66, CTRL_ALU(6)
    %if %4 == 2
    S_FMUL_R            R64, R64, R14, CTRL_ALU(1)             ; s
    S_MOV_C0            R124, 0x1b8, CTRL_ALU(1)
    S_MOV_C0            R125, 0x1bc, CTRL_ALU(1)
    S_MOV_C0            R126, 0x1cc, CTRL_ALU(1)
    S_IADD3_I           R127, R127, -1, RZ, CTRL_ALU(1)        ; d
    S_MOV_I             R65, 0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P5, R127, R126, CTRL_YLD(13)
    S_IMAD_WIDE_U32_I   R124, R127, 64, R124, CTRL_ALU(6)
    %assign _e 0
    %rep 4
    S_LDG_E_128         (48 + 4 * _e), R124, (16 * _e), CTRL_WR(0, 1), PRED_P5
    S_LDS_128           (96 + 4 * _e), R6, (XA_REL + 16 * _e), CTRL_WR(1, (1 + _e / 3))
    %assign _e (_e + 1)
    %endrep
    S_NOP               CTRL_WAIT(3, 1)
    %assign _e 0
    %rep 16
    S_FFMA_R            R65, (96 + _e), (48 + _e), R65, CTRL_ALU(6), PRED_P5
    %assign _e (_e + 1)
    %endrep
    S_FADD_R            R64, R64, R65, CTRL_ALU(1)
    %else
    S_FMUL_R            R64, R64, R14, CTRL_ALU(1)             ; s
    %endif
    S_IMAD_I            R119, R114, 4, R6, CTRL_ALU(6)
    S_STS               R119, XA_SC, R64, CTRL_RD(2, 2), PRED_P1
    S_IADD3_I           R113, R113, 1, RZ, CTRL_WAIT(4, 6)
    %if %2
    S_BAR_SYNC          CTRL_ALU(6)                            ; the tile is read
    %endif
    S_BRA               .sc_lp, PRED_PT, CTRL_ALU(5)
.sc_done:
    S_BAR_SYNC          CTRL_ALU(6)
    ; ---- the max, every lane
    S_ISETP_U32_I       CMP_GE, P0, R17, 64, CTRL_YLD(13)
    S_MOV_I             R114, 1, CTRL_ALU(1)                   ; next in order
    S_LDS               R20, R6, XA_SC, CTRL_WR(1, 2)          ; M = s_0
    S_BRA               .mx_tail, PRED_NP0, CTRL_ALU(5)
    ; lane j: a = max over s_j, s_j+32, .. (whole groups of 32)
    S_SHF_R_U32_I       R115, R17, 5, CTRL_ALU(1)              ; groups
    S_IMAD_I            R116, R0, 4, R6, CTRL_ALU(6)
    S_LDS               R20, R116, XA_SC, CTRL_WR_WAIT(1, 2, 1)
    S_MOV_I             R113, 1, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(2, 2)
.mx_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R115, CTRL_YLD(13)
    S_BRA               .mx_red, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R117, R113, 128, R116, CTRL_ALU(6)
    S_LDS               R21, R117, XA_SC, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    XMAX                R20, R20, R21, P2
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .mx_lp, PRED_PT, CTRL_ALU(5)
.mx_red:
    S_STS               R116, XA_RED, R20, CTRL_RD(2, 2)
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS_128           R64, R6, XA_RED, CTRL_WR(1, 1)
    S_LDS_128           R68, R6, (XA_RED + 16), CTRL_WR(1, 1)
    S_LDS_128           R72, R6, (XA_RED + 32), CTRL_WR(1, 1)
    S_LDS_128           R76, R6, (XA_RED + 48), CTRL_WR(1, 1)
    S_LDS_128           R80, R6, (XA_RED + 64), CTRL_WR(1, 1)
    S_LDS_128           R84, R6, (XA_RED + 80), CTRL_WR(1, 1)
    S_LDS_128           R88, R6, (XA_RED + 96), CTRL_WR(1, 1)
    S_LDS_128           R92, R6, (XA_RED + 112), CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    ; v_l = max(max(a0_l, a1_l), max(a2_l, a3_l))
    %assign _l 0
    %rep 8
    XMAX                (64 + _l), (64 + _l), (72 + _l), P2
    XMAX                (80 + _l), (80 + _l), (88 + _l), P2
    XMAX                (64 + _l), (64 + _l), (80 + _l), P2
    %assign _l (_l + 1)
    %endrep
    ; u_l = max(v_l, v_l+4); M = max(max(u0, u2), max(u1, u3))
    %assign _l 0
    %rep 4
    XMAX                (64 + _l), (64 + _l), (68 + _l), P2
    %assign _l (_l + 1)
    %endrep
    XMAX                R72, R64, R66, P2
    XMAX                R73, R65, R67, P2
    XMAX                R20, R72, R73, P2
    S_SHL_I             R114, R115, 5, CTRL_ALU(6)             ; the rest from 32 G
.mx_tail:
    S_NOP               CTRL_WAIT(2, 2)
.mx_t_lp:
    S_ISETP_U32_R       CMP_GE, P0, R114, R17, CTRL_YLD(13)
    S_BRA               .mx_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R117, R114, 4, R6, CTRL_ALU(6)
    S_LDS               R21, R117, XA_SC, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    XMAX                R20, R20, R21, P2
    S_IADD3_I           R114, R114, 1, RZ, CTRL_ALU(6)
    S_BRA               .mx_t_lp, PRED_PT, CTRL_ALU(5)
.mx_done:
    ; ---- e_t = exp(fl(s_t - M)) by lanes
    XA_ITS
.ex_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R112, CTRL_YLD(13)
    S_BRA               .ex_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R114, R113, 32, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R114, R17, CTRL_ALU(1)
    S_IMAD_I            R119, R114, 4, R6, CTRL_ALU(6)
    S_LDS               R21, R119, XA_SC, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    S_FSUB_R            R21, R21, R20, CTRL_ALU(6)
    XEXP                R21, R21, R32
    S_STS               R119, XA_SC, R21, CTRL_RD(2, 2), PRED_P1
    S_IADD3_I           R113, R113, 1, RZ, CTRL_WAIT(4, 6)
    S_BRA               .ex_lp, PRED_PT, CTRL_ALU(5)
.ex_done:
    S_BAR_SYNC          CTRL_ALU(6)
    ; ---- S, every lane: s_l over the whole groups of 8, the tree, the rest
    %assign _l 0
    %rep 8
    S_MOV_I             (64 + _l), 0, CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    S_SHF_R_U32_I       R115, R17, 3, CTRL_ALU(1)              ; groups of 8
    S_MOV_I             R113, 0, CTRL_ALU(1)
    S_MOV_R             R116, R6, CTRL_ALU(6)
.sm_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R115, CTRL_YLD(13)
    S_BRA               .sm_tree, PRED_P0, CTRL_ALU(5)
    S_LDS_128           R72, R116, XA_SC, CTRL_WR(1, 1)
    S_LDS_128           R76, R116, (XA_SC + 16), CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    %assign _l 0
    %rep 8
    S_FADD_R            (64 + _l), (64 + _l), (72 + _l), CTRL_ALU(1)
    %assign _l (_l + 1)
    %endrep
    S_IADD3_I           R116, R116, 32, RZ, CTRL_ALU(1)
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .sm_lp, PRED_PT, CTRL_ALU(5)
.sm_tree:
    S_FADD_R            R64, R64, R68, CTRL_ALU(1)             ; w_l = s_l + s_l+4
    S_FADD_R            R65, R65, R69, CTRL_ALU(1)
    S_FADD_R            R66, R66, R70, CTRL_ALU(1)
    S_FADD_R            R67, R67, R71, CTRL_ALU(4)
    S_FADD_R            R64, R64, R65, CTRL_ALU(1)
    S_FADD_R            R66, R66, R67, CTRL_ALU(5)
    S_FADD_R            R21, R64, R66, CTRL_ALU(1)             ; S
    S_SHL_I             R113, R115, 3, CTRL_ALU(6)
.sm_t_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R17, CTRL_YLD(13)
    S_BRA               .sm_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R117, R113, 4, R6, CTRL_ALU(6)
    S_LDS               R72, R117, XA_SC, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    S_FADD_R            R21, R21, R72, CTRL_ALU(1)
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .sm_t_lp, PRED_PT, CTRL_ALU(5)
.sm_done:
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA               .probs, PRED_P0, CTRL_ALU(5)
    ; the first pass: keep {M_c, S_c} (lane 0), next chunk
    S_ISETP_U32_I       CMP_EQ, P1, R0, 0, CTRL_YLD(13)
    S_IMAD_I            R117, R15, 8, R6, CTRL_ALU(6)
    S_STS               R117, XA_ML, R20, CTRL_RD(2, 2), PRED_P1
    S_STS               R117, (XA_ML + 4), R21, CTRL_RD(2, 2), PRED_P1
    S_BRA               .next, PRED_PT, CTRL_WAIT(4, 5)
.probs:
    %if %4
    S_FSUB_R            R23, R18, R20, CTRL_ALU(6)
    XEXP                R23, R23, R32
    S_FADD_R            R23, R21, R23, CTRL_ALU(6)
    XDIV                R23, R21, R23, R32                     ; c
    %endif
    ; ---- p_t = fl(e_t fl(1 / S))
    S_MOV_I             R22, XF_ONE, CTRL_ALU(6)
    XDIV                R22, R22, R21, R32
    XA_ITS
.p_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R112, CTRL_YLD(13)
    S_BRA               .p_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R114, R113, 32, R0, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P1, R114, R17, CTRL_ALU(1)
    S_IMAD_I            R119, R114, 4, R6, CTRL_ALU(6)
    S_LDS               R21, R119, XA_SC, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    S_FMUL_R            R21, R21, R22, CTRL_ALU(6)
    S_STS               R119, XA_SC, R21, CTRL_RD(2, 2), PRED_P1
    S_IADD3_I           R113, R113, 1, RZ, CTRL_WAIT(4, 6)
    S_BRA               .p_lp, PRED_PT, CTRL_ALU(5)
.p_done:
    S_BAR_SYNC          CTRL_ALU(6)
    ; ---- o_i = fma(p_t, v_t,i, o_i) over t; lane: i = lane + 32 j
    %assign _j 0
    %rep _nv
    S_MOV_I             (24 + _j), 0, CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    %if %4 == 2
    S_IMAD_I            R117, R0, 4, RZ, CTRL_ALU(6)           ; (the rows' ring: each on its own)
    %else
    S_IMAD_I            R117, R16, (4 * _hd), RZ, CTRL_ALU(6)  ; t0's row
    S_IMAD_I            R117, R0, 4, R117, CTRL_ALU(6)         ; + 4 lane
    %endif
    S_IMAD_WIDE_U32_I   R118, R117, 1, R12, CTRL_ALU(1)        ; &v_t0[lane]
    S_SHF_R_U32_I       R115, R17, 2, CTRL_ALU(1)              ; fours
    S_MOV_I             R113, 0, CTRL_ALU(1)
    S_MOV_I             R123, 1, CTRL_ALU(1)
    S_MOV_R             R116, R6, CTRL_ALU(6)                  ; &p_t
.pv4_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R115, CTRL_YLD(13)
    S_BRA               .pv1, PRED_P0, CTRL_ALU(5)
    S_LDS_128           R64, R116, XA_SC, CTRL_WR(1, 1)
    %assign _t 0
    %rep 4
    %if %4 == 2
    S_IMAD_I            R112, R113, 4, R16, CTRL_ALU(6)
    S_IADD3_I           R112, R112, _t, RZ, CTRL_ALU(6)
    S_LOP3_R            R112, R112, R19, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R112, R112, (4 * _hd), R117, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   (68 + 2 * _t), R112, 1, R12, CTRL_ALU(6)
    %endif
    %assign _j 0
    %rep _nv
    %if %4 == 2
    S_LDG_E             (48 + 4 * _t + _j), (68 + 2 * _t), (128 * _j), CTRL_WR(0, (1 + (_j + 1) / _nv))
    %else
    S_LDG_E             (48 + 4 * _t + _j), R118, (4 * _hd * _t + 128 * _j), CTRL_WR(0, (1 + (_j + 1) / _nv))
    %endif
    %assign _j (_j + 1)
    %endrep
    %assign _t (_t + 1)
    %endrep
    S_NOP               CTRL_WAIT(3, 1)
    %assign _t 0
    %rep 4
    %assign _j 0
    %rep _nv
    S_FFMA_R            (24 + _j), (64 + _t), (48 + 4 * _t + _j), (24 + _j), CTRL_ALU((1 + (4 - _nv) * ((_j + 1) / _nv)))
    %assign _j (_j + 1)
    %endrep
    %assign _t (_t + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R118, R123, (16 * _hd), R118, CTRL_ALU(1)
    S_IADD3_I           R116, R116, 16, RZ, CTRL_ALU(1)
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .pv4_lp, PRED_PT, CTRL_ALU(5)
.pv1:
    S_SHL_I             R113, R115, 2, CTRL_ALU(6)             ; t
.pv1_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R17, CTRL_YLD(13)
    S_BRA               .pv_done, PRED_P0, CTRL_ALU(5)
    S_LDS               R64, R116, XA_SC, CTRL_WR(1, 1)
    %if %4 == 2
    S_IADD3_R           R112, R113, R16, RZ, CTRL_ALU(6)
    S_LOP3_R            R112, R112, R19, LOP3_AND, CTRL_ALU(6)
    S_IMAD_I            R112, R112, (4 * _hd), R117, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R118, R112, 1, R12, CTRL_ALU(6)
    %endif
    %assign _j 0
    %rep _nv
    S_LDG_E             (48 + _j), R118, (128 * _j), CTRL_WR(0, (1 + (_j + 1) / _nv))
    %assign _j (_j + 1)
    %endrep
    S_NOP               CTRL_WAIT(3, 1)
    %assign _j 0
    %rep _nv
    S_FFMA_R            (24 + _j), R64, (48 + _j), (24 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_IMAD_WIDE_U32_I   R118, R123, (4 * _hd), R118, CTRL_ALU(1)
    S_IADD3_I           R116, R116, 4, RZ, CTRL_ALU(1)
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .pv1_lp, PRED_PT, CTRL_ALU(5)
.pv_done:
    S_ISETP_U32_I       CMP_GT, P0, R8, 1, CTRL_YLD(13)
    S_BRA               .merge_c, PRED_P0, CTRL_ALU(5)
    %assign _j 0
    %rep _nv
    %if %4
    S_FMUL_R            (28 + _j), R23, (24 + _j), CTRL_ALU(1)
    %else
    S_MOV_R             (28 + _j), (24 + _j), CTRL_ALU(1)      ; one chunk: out = o
    %endif
    %assign _j (_j + 1)
    %endrep
    S_BRA               .next, PRED_PT, CTRL_ALU(5)
.merge_c:
    ; a_c = fl(fl(exp(fl(M_c - M)) S_c) / L); out = fma(a_c, o, out)
    S_IMAD_I            R117, R15, 8, R6, CTRL_ALU(6)
    S_LDS               R122, R117, XA_ML, CTRL_WR(1, 1)
    S_LDS               R123, R117, (XA_ML + 4), CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    S_FSUB_R            R122, R122, R120, CTRL_ALU(6)
    XEXP                R122, R122, R32
    S_FMUL_R            R122, R122, R123, CTRL_ALU(6)
    XDIV                R122, R122, R121, R32
    %assign _j 0
    %rep _nv
    S_FFMA_R            (28 + _j), R122, (24 + _j), (28 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
.next:
    S_IADD3_I           R15, R15, 1, RZ, CTRL_ALU(6)
    S_ISETP_U32_R       CMP_LT, P0, R15, R8, CTRL_YLD(13)
    S_BRA               .chunk, PRED_P0, CTRL_ALU(5)
    S_ISETP_U32_I       CMP_EQ, P0, R9, 0, CTRL_YLD(13)
    S_BRA               .store, PRED_P0, CTRL_ALU(5)
    ; the end of the first pass: M = max of M_c in order, L = sum of w_c
    S_NOP               CTRL_WAIT(4, 2)
    S_BAR_SYNC          CTRL_ALU(6)
    S_LDS               R120, R6, XA_ML, CTRL_WR(1, 2)         ; M = M_0
    S_MOV_I             R113, 1, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(2, 2)
.mm_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R8, CTRL_YLD(13)
    S_BRA               .mm_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R117, R113, 8, R6, CTRL_ALU(6)
    S_LDS               R122, R117, XA_ML, CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    XMAX                R120, R120, R122, P2
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .mm_lp, PRED_PT, CTRL_ALU(5)
.mm_done:
    S_MOV_I             R121, 0, CTRL_ALU(1)                   ; L
    S_MOV_I             R113, 0, CTRL_ALU(6)
.ml_lp:
    S_ISETP_U32_R       CMP_GE, P0, R113, R8, CTRL_YLD(13)
    S_BRA               .ml_done, PRED_P0, CTRL_ALU(5)
    S_IMAD_I            R117, R113, 8, R6, CTRL_ALU(6)
    S_LDS               R122, R117, XA_ML, CTRL_WR(1, 1)
    S_LDS               R123, R117, (XA_ML + 4), CTRL_WR(1, 2)
    S_NOP               CTRL_WAIT(2, 2)
    S_FSUB_R            R122, R122, R120, CTRL_ALU(6)
    XEXP                R122, R122, R32
    S_FMUL_R            R122, R122, R123, CTRL_ALU(6)
    S_FADD_R            R121, R121, R122, CTRL_ALU(1)
    S_IADD3_I           R113, R113, 1, RZ, CTRL_ALU(6)
    S_BRA               .ml_lp, PRED_PT, CTRL_ALU(5)
.ml_done:
    %if %4
    S_FSUB_R            R122, R18, R120, CTRL_ALU(6)
    XEXP                R122, R122, R32
    S_FADD_R            R121, R121, R122, CTRL_ALU(6)
    %endif
    S_MOV_I             R9, 0, CTRL_ALU(1)
    S_MOV_I             R15, 0, CTRL_ALU(1)
    S_BRA               .chunk, PRED_PT, CTRL_ALU(5)
.store:
    ; out row b, column head_dim qhead + lane + 32 j
    S_MOV_C0            R112, 0x18c, CTRL_ALU(1)               ; ldo
    S_MOV_C0            R113, 0x198, CTRL_ALU(6)               ; group
    S_IMAD_R            R116, R2, R113, R1, CTRL_ALU(6)        ; q head
    S_IMAD_R            R117, R3, R112, R0, CTRL_ALU(6)
    S_IMAD_I            R117, R116, _hd, R117, CTRL_ALU(6)
    S_MOV_C0            R18, 0x160, CTRL_ALU(1)
    S_MOV_C0            R19, 0x164, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R18, R117, 4, R18, CTRL_ALU(6)
    %assign _j 0
    %rep _nv
    S_STG_E             R18, (128 * _j), (28 + _j), CTRL_ALU(1)
    %assign _j (_j + 1)
    %endrep
    S_EXIT              PRED_PT, CTRL_ALU(5)
    S_END_KERNEL
%endmacro

XATTN k_x_attn, 0, 128
XATTN k_x_attn_t, 1, 128

; ----------------------------------------------------------------------------
; XQ6W: the integer route of one 32-block of a Q6_K device row (scripts/
; gguf_to_asmbin.py ints_q8_rows): per 32, v = q sc, m = max |v|, q8 =
; sign(v) ((2 |v| 127 + m) div 2m), scale = fp16(fl(fl(d m) / 127)), 0 when
; m = 0. In: R6:R7 the row, R1 super-block, R8 warp (the 32-block of the
; super-block), R9 lane, R28 super-blocks per row. Out: R60 q8 (int32),
; R62 the scale's fp16 bits, P1 m > 0. Uses R10..R63, P0..P6.
; ----------------------------------------------------------------------------
%macro XQ6W 0
    S_SHF_R_U32_I       R10, R8, 2, CTRL_ALU(1)                ; h
    S_LOP3_I            R11, R8, 3, LOP3_AND, CTRL_ALU(4)      ; s
    ; ql at sb 192 + h 64 + (s & 1) 32 + l; qh at sb 192 + 128 + h 32 + l
    S_IMAD_I            R12, R1, 192, R9, CTRL_ALU(2)
    S_LOP3_I            R13, R11, 1, LOP3_AND, CTRL_ALU(5)
    S_IMAD_I            R14, R10, 64, R12, CTRL_ALU(1)
    S_IMAD_I            R15, R10, 32, R12, CTRL_ALU(5)
    S_IMAD_I            R14, R13, 32, R14, CTRL_ALU(2)         ; ql offset
    S_IADD3_I           R15, R15, 128, RZ, CTRL_ALU(1)         ; qh offset
    ; scale at nb 192 + sb 16 + h 8 + 2 s + (l >> 4); d at nb 208 + sb 2
    S_IMAD_I            R16, R28, 192, RZ, CTRL_ALU(6)
    S_IMAD_I            R16, R1, 16, R16, CTRL_ALU(6)
    S_IMAD_I            R16, R10, 8, R16, CTRL_ALU(6)
    S_IMAD_I            R16, R11, 2, R16, CTRL_ALU(1)
    S_SHF_R_U32_I       R17, R9, 4, CTRL_ALU(6)
    S_IADD3_R           R16, R16, R17, RZ, CTRL_ALU(1)         ; scale offset
    S_IMAD_I            R17, R28, 208, RZ, CTRL_ALU(6)
    S_IMAD_I            R17, R1, 2, R17, CTRL_ALU(6)           ; d offset
    S_IMAD_WIDE_U32_I   R18, R14, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R20, R15, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R22, R16, 1, R6, CTRL_ALU(1)
    S_IMAD_WIDE_U32_I   R4, R17, 1, R6, CTRL_ALU(4)
    S_LDG_E_U8          R30, R18, 0, CTRL_WR(0, 1)             ; ql
    S_LDG_E_U8          R31, R20, 0, CTRL_WR(0, 1)             ; qh
    S_LDG_E_S8          R32, R22, 0, CTRL_WR(0, 1)             ; sc
    S_LDG_E_U16         R33, R4, 0, CTRL_WR(0, 1)              ; d
    S_ISETP_U32_I       CMP_GE, P0, R11, 2, CTRL_ALU(1)        ; high nibble
    S_ISETP_U32_I       CMP_EQ, P1, R11, 1, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P2, R11, 2, CTRL_ALU(1)
    S_ISETP_U32_I       CMP_EQ, P3, R11, 3, CTRL_ALU(4)
    S_NOP               CTRL_WAIT(1, 9)
    S_SHF_R_U32_I       R34, R30, 4, CTRL_ALU(1)
    S_LOP3_I            R30, R30, 15, LOP3_AND, CTRL_ALU(1)
    S_SHF_R_U32_I       R35, R31, 2, CTRL_ALU(1)
    S_SHF_R_U32_I       R36, R31, 4, CTRL_ALU(1)
    S_SHF_R_U32_I       R37, R31, 6, CTRL_ALU(1)
    S_LOP3_I            R31, R31, 3, LOP3_AND, CTRL_ALU(1)
    S_LOP3_I            R34, R34, 15, LOP3_AND, CTRL_ALU(2)
    S_LOP3_I            R35, R35, 3, LOP3_AND, CTRL_ALU(2)
    S_LOP3_I            R36, R36, 3, LOP3_AND, CTRL_ALU(4)
    S_SEL_R             R30, R34, R30, P0, CTRL_ALU(1)         ; ql >> 4 (s >> 1)
    S_SEL_R             R31, R35, R31, P1, CTRL_ALU(6)         ; qh >> 2 s, & 3
    S_SEL_R             R31, R36, R31, P2, CTRL_ALU(6)
    S_SEL_R             R31, R37, R31, P3, CTRL_ALU(6)
    S_IMAD_I            R30, R31, 16, R30, CTRL_ALU(6)         ; q + 32
    S_IADD3_I           R30, R30, -32, RZ, CTRL_ALU(6)         ; q
    S_IMAD_R            R30, R30, R32, RZ, CTRL_ALU(6)         ; v
    ; |v| and m = max |v| over the 32 (as floats: exact)
    S_I2F_S32           R37, R30, CTRL_ALU(6)
    S_LOP3_I            R37, R37, 0x7fffffff, LOP3_AND, CTRL_ALU(6)   ; |v|
    S_MOV_R             R38, R37, CTRL_ALU(6)
    %assign _d 16
    %rep 5
    S_SHFL_BFLY         R39, R38, _d, CTRL_WR(1, 2)
    S_FMAX_R            R38, R38, R39, CTRL_WAIT(2, 6)
    %assign _d (_d >> 1)
    %endrep
    ; Q = floor((2 |v| 127 + m) / 2m) (< 128: the quotient's float is exact
    ; enough that its floor is the integer quotient)
    S_FMUL_I            R40, R37, 0x437e0000, CTRL_ALU(6)      ; 254 |v|
    S_FADD_R            R40, R40, R38, CTRL_ALU(6)             ; + m (exact: < 2^21)
    S_FADD_R            R41, R38, R38, CTRL_ALU(6)             ; 2m
    S_FSETP_R           CMP_GT, P1, R38, RZ, CTRL_ALU(6)       ; m > 0
    S_MOV_I             R42, XF_ONE, CTRL_ALU(7)
    S_FSEL_R            R41, R41, R42, P1, CTRL_ALU(6)
    XDIV                R43, R40, R41, R44
    XRNE                R60, R43, R61
    S_I2F_S32           R61, R60, CTRL_ALU(6)
    S_FSETP_R           CMP_GT, P2, R61, R43, CTRL_YLD(13)
    S_IADD3_I           R60, R60, -1, RZ, CTRL_ALU(6), PRED_P2 ; floor
    S_ISETP_S32_I       CMP_LT, P3, R30, 0, CTRL_ALU(6)
    S_ISUB_R            R61, RZ, R60, CTRL_ALU(7)
    S_SEL_R             R60, R61, R60, P3, CTRL_ALU(6)         ; q8
    ; scale: fp16(fl(fl(d m) / 127)), 0 when m = 0
    S_F16_TO_F32_H0     R62, R33, CTRL_ALU(6)
    S_FMUL_R            R62, R62, R38, CTRL_ALU(6)
    S_MOV_I             R63, 0x42fe0000, CTRL_ALU(6)
    XDIV                R62, R62, R63, R44
    S_F32_TO_F16_PACK   R62, RZ, R62, CTRL_ALU(6)
    S_SEL_R             R62, R62, RZ, P1, CTRL_ALU(6)          ; scale (fp16 bits)
%endmacro

; ----------------------------------------------------------------------------
; k_x_embed_q6k: a token's row of a Q6_K embedding (the pack's device rows:
; ql|qh planes, int8 scales, fp16 d per super-block), widened to its Q8_0
; row by the integer route (scripts/gguf_to_asmbin.py ints_q8_rows: per 32,
; v = q sc, m = max |v|, q8 = sign(v) ((2 |v| 127 + m) div 2m), scale =
; fp16(fl(fl(d m) / 127)), 0 when m = 0), then x = fl(float(q8) float(scale))
; (docs/EXACT.md "Embeddings"). A warp per 32-block.
;   grid = (K / 256, B), block 256, regs 64
;   c0[0x160] W  [0x168] out rows (f32, K apart)  [0x170] ids (u32 [B]) or
;   the state (its token at +0)  [0x178] u32 K  [0x17c] u32 W row stride
;   [0x180] u32 1: ids[b], 0: the state's token
; ----------------------------------------------------------------------------
; XEMB_ROW: R6:R7 the token's row of W (ids[b] or the state's token), R1
; super-block, R2 b, R8 warp, R9 lane, R24 K, R28 K / 256
%macro XEMB_ROW 0
    S_S2R               R0, SR_TID_X, CTRL_WR(0, 1)
    S_S2R               R1, SR_CTAID_X, CTRL_WR(1, 1)
    S_S2R               R2, SR_CTAID_Y, CTRL_WR(2, 1)
    S_MOV_C0            R4, 0x170, CTRL_ALU(1)
    S_MOV_C0            R5, 0x174, CTRL_ALU(1)
    S_MOV_C0            R24, 0x178, CTRL_ALU(1)                ; K
    S_MOV_C0            R25, 0x17c, CTRL_ALU(1)                ; stride
    S_MOV_C0            R26, 0x180, CTRL_ALU(1)                ; mode
    S_MOV_C0            R6, 0x160, CTRL_ALU(1)
    S_MOV_C0            R7, 0x164, CTRL_ALU(1)
    S_NOP               CTRL_WAIT(7, 6)
    S_MOV_R             R27, R2, CTRL_ALU(1)                   ; b
    S_ISETP_U32_I       CMP_EQ, P0, R26, 0, CTRL_YLD(13)
    S_SEL_R             R27, RZ, R27, P0, CTRL_ALU(6)          ; ids[b] or state[0]
    S_IMAD_WIDE_U32_I   R4, R27, 4, R4, CTRL_ALU(6)
    S_LDG_E             R3, R4, 0, CTRL_WR(3, 1)               ; token
    S_SHF_R_U32_I       R8, R0, 5, CTRL_ALU(1)                 ; warp
    S_LOP3_I            R9, R0, 31, LOP3_AND, CTRL_ALU(1)      ; l
    S_SHF_R_U32_I       R28, R24, 8, CTRL_ALU(4)               ; nb
    S_NOP               CTRL_WAIT(8, 1)
    S_IMAD_WIDE_U32_R   R6, R3, R25, R6, CTRL_ALU(6)           ; row
%endmacro

; XEMB_OUT: x = fl(float(code R60) float(fp16 scale R62)) to out[b K + 256 sb
; + 32 warp + lane]
%macro XEMB_OUT 0
    S_F16_TO_F32_H0     R62, R62, CTRL_ALU(6)
    S_I2F_S32           R60, R60, CTRL_ALU(6)
    S_FMUL_R            R60, R60, R62, CTRL_ALU(6)             ; x
    ; out[b K + sb 256 + h 128 + s 32 + l]
    S_IMAD_R            R12, R2, R24, R0, CTRL_ALU(6)          ; b K + 32 warp + l
    S_IMAD_I            R12, R1, 256, R12, CTRL_ALU(6)
    S_MOV_C0            R4, 0x168, CTRL_ALU(1)
    S_MOV_C0            R5, 0x16c, CTRL_ALU(6)
    S_IMAD_WIDE_U32_I   R4, R12, 4, R4, CTRL_ALU(6)
    S_STG_E             R4, 0, R60, CTRL_ALU(1)
    S_EXIT              PRED_PT, CTRL_ALU(5)
%endmacro

align 256
k_x_embed_q6k:
    X_ENTRY
    XEMB_ROW
    XQ6W
    XEMB_OUT
    S_END_KERNEL
