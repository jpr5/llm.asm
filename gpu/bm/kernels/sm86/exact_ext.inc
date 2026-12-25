; ============================================================================
; kernels/sm86/exact_ext.inc - SASS macros the exact rows use beyond
; sass_sm86.inc and q4k/sass_q4k_ext.inc. Encodings as upstream's verified
; ones (00-engine/kernels/sm86/qwen35-moe/sass_qwen35_ext.inc: nvdisasm -b SM86).
; ============================================================================
%ifndef TIE_EXACT_EXT_INC
%define TIE_EXACT_EXT_INC

; X_ENTRY: every exact kernel's first line. On SM120 a chained launch's first
; loads can come before its QMD's L1 invalidate and read a reused buffer's old
; lines (00-engine/PORTING_SM120.md 3.6): CCTL.IVALL first. Nothing on SM86
%macro X_ENTRY 0
%ifdef SASS_SM120
    S_CCTL_IVALL
%endif
%endmacro

%ifnmacro S_IMIN_U32_R
; S_IMIN_U32_R Rd, Ra, Rb, ctrl [, pred]  (IMNMX.U32 Rd, Ra, Rb, PT; upstream's, sass_qwen35_ext.inc)
%macro S_IMIN_U32_R 4-5 PRED_PT
%ifdef SASS_SM120
    dq (0x0248 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000003fe0000 | (%4))
%else
    dq (0x0217 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000003800000 | (%4))
%endif
%endmacro
%endif
%ifnmacro S_IMAX_S32_R
; S_IMAX_S32_R Rd, Ra, Rb, ctrl [, pred]  (IMNMX Rd, Ra, Rb, !PT: S_IMAX_S32_I's fields, S_IMIN_U32_R's form)
%macro S_IMAX_S32_R 4-5 PRED_PT
%ifdef SASS_SM120
    dq (0x0248 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000007fe0100 | (%4))
%else
    dq (0x0217 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000007800200 | (%4))
%endif
%endmacro
%endif

%ifnmacro S_SHF_R_U32_R
; S_SHF_R_U32_R Rd, Ra, Rb, ctrl [, pred]: Ra >> Rb (upstream's, sass_qwen35_ext.inc)
%macro S_SHF_R_U32_R 4-5 PRED_PT
    dq (0x0219 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (255 << 24) | (((%3) & 255) << 32))
    dq (0x0000000000011600 | ((%2) & 255) | (%4))
%endmacro
%endif

%ifnmacro S_STS_64
; S_STS_64 Ra, off, Rs, ctrl [, pred] (upstream's, sass_qwen35_ext.inc)
%macro S_STS_64 4-5 PRED_PT
    dq (0x0388 | (((%5) & 15) << 12) | (((%1) & 255) << 24) | (((%3) & 255) << 32) | (((%2) & 0xffffff) << 40))
    dq (0x0000000000000a00 | (%4))
%endmacro
%endif

%ifnmacro S_ATOMG_INC_GPU
; S_ATOMG_INC_GPU Rd, Ra64, Rb, ctrl [, pred]  (ATOMG.E.INC.STRONG.GPU Rd, [Ra], Rb: Rd = [Ra];
; [Ra] = Rd >= Rb ? 0 : Rd + 1). Upstream's S_ATOMG_E_INC_STRONG_GPU, with a uniform register for a
; descriptor, is SM120's: an L4 stops at it with an Illegal Instruction Encoding. This is the form
; without one, which an L4 has run. And X_FENCE_GPU: CGAERRBAR came after SM86 too
%macro S_ATOMG_INC_GPU 4-5 PRED_PT
%ifdef SASS_SM120
    S_ATOMG_E_INC_STRONG_GPU %1, %2, %3, %4, %5
%else
    dq (0x03a8 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x00000000019ee1ff | (%4))
%endif
%endmacro
; X_FENCE_GPU wait mask: the stores of before, seen by every SM's strong loads after it
%macro X_FENCE_GPU 1
    S_MEMBAR_ALL_GPU    CTRL_WAIT(%1, 6)
    S_ERRBAR
%ifdef SASS_SM120
    S_CGAERRBAR         CTRL_ALU(6)
%else
    S_NOP               CTRL_ALU(6)
%endif
%endmacro
%endif

%ifnmacro S_PRMT_R
; S_PRMT_R Rd, Ra, Rsel, Rc, ctrl [, pred]  (PRMT Rd, Ra, Rsel, Rc: byte i of Rd is
; the byte of {Rc, Ra} that bits 0 .. 2 of Rsel's nibble i name, or, with the nibble's
; bit 3, that byte's sign in every bit; i 0 .. 3, the rest of Rsel unread)
%macro S_PRMT_R 5-6 PRED_PT
    dq (0x0216 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000000 | ((%4) & 255) | (%5))
%endmacro
%endif

%ifnmacro S_LDG_E_128_S
; S_LDG_E_128_S Rd, Ra64, imm, ctrl [, pred]: S_LDG_E_128 with the access descriptor in UR4:UR5, which
; S_STREAMING makes L2::evict_first's (PTX ISA 7.4, sm_80 and later; CUDA's annotated_ptr calls it
; streaming): the line is the first that L2 gives up again
%macro S_LDG_E_128_S 4-5 PRED_PT
    dq (0x0981 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (4 << 32) | (((%3) & 0xffffff) << 40))
    dq (0x000000000c1e1d00 | (%4))
%endmacro
%macro S_UMOV_IMM 3                     ; URd, imm32, ctrl
    dq (0x7882 | (((%1) & 63) << 16) | (((%2) & 0xffffffff) << 32))
    dq (%3)
%endmacro
%macro S_STREAMING 0
    S_UMOV_IMM          4, 0, CTRL_ALU(1)
    S_UMOV_IMM          5, 0x12f00000, CTRL_ALU(6)
%endmacro
%endif

%ifnmacro S_SHF_L_U32_R
; S_SHF_L_U32_R Rd, Ra_lo, Rb_shift, Rc_hi, ctrl [, pred]  (SHF.L.U32 Rd, Ra, Rb, Rc:
; Rd = Ra << Rb, the shift 0..31)
%macro S_SHF_L_U32_R 5-6 PRED_PT
    dq (0x0219 | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000600 | ((%4) & 255) | (%5))
%endmacro
%endif

; binary64 (exact mode's router and gate: docs/EXACT.md's exp_f64, the
; casts); register pairs, round to nearest even. Upstream's sass-toolchain
; forms (isa.py, SM70), checked for SM86 against ptxas (f64.ptx)
%ifnmacro S_DMUL
; S_DMUL Rd2, Ra2, Rb2, ctrl [, pred]  (DMUL Rd, Ra, Rb)
%macro S_DMUL 4-5 PRED_PT
    dq (0x0228 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000000 | (%4))
%endmacro
; S_DADD Rd2, Ra2, Rc2, ctrl [, pred]  (DADD Rd, Ra, Rc)
%macro S_DADD 4-5 PRED_PT
    dq (0x0229 | (((%5) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24))
    dq (0x0000000000000000 | ((%3) & 255) | (%4))
%endmacro
; S_DFMA Rd2, Ra2, Rb2, Rc2, ctrl [, pred]  (DFMA Rd, Ra, Rb, Rc: fl(a b + c))
%macro S_DFMA 5-6 PRED_PT
    dq (0x022b | (((%6) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 24) | (((%3) & 255) << 32))
    dq (0x0000000000000000 | ((%4) & 255) | (%5))
%endmacro
; S_FRND_F64 Rd2, Rb2, ctrl [, pred]  (FRND.F64 Rd, Rb: to an integer, nearest even)
%macro S_FRND_F64 3-4 PRED_PT
    dq (0x0313 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (0x0000000000301800 | (%3))
%endmacro
; S_F2F_F32_F64 Rd, Rb2, ctrl [, pred]  (F2F.F32.F64 Rd, Rb, nearest even)
%macro S_F2F_F32_F64 3-4 PRED_PT
    dq (0x0310 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (0x0000000000301000 | (%3))
%endmacro
; S_F2F_F64_F32 Rd2, Rb, ctrl [, pred]  (F2F.F64.F32 Rd, Rb, exact)
%macro S_F2F_F64_F32 3-4 PRED_PT
    dq (0x0310 | (((%4) & 15) << 12) | (((%1) & 255) << 16) | (((%2) & 255) << 32))
    dq (0x0000000000201800 | (%3))
%endmacro
%endif

%endif
