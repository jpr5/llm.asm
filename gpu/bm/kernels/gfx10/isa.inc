; ============================================================================
; kernels/gfx10/isa.inc - an RDNA2 (gfx10.3: gfx1030, the Radeon PRO V620)
; assembler in NASM macros, for the gfx10 kernel pack (ops_pack.asm).
;
; The instruction macros (isa_ops.inc, written by tools/gen_isa.py) carry the
; names and operand forms of the gfx11 pack's (kernels/gfx11/isa.inc), so a
; kernel written for gfx11 that uses only what RDNA2 has assembles here
; unchanged, as gfx10 machine code. What RDNA2 lacks has no macro: WMMA, VOPD
; dual issue (v_dual), VOP3 with DPP (*_e64_dpp), s_sendmsg_rtn; a kernel that
; uses one does not assemble for this pack.
;
; Operands are the gfx11 pack's numbers (v(n), s(n), VCC, NUL, M0, EXEC, ...;
; NUL 124 and M0 125 as on gfx11): the encoders write gfx10's (null 125, m0
; 124). s_waitcnt takes gfx11's field layout (WAIT(vm, ex, lg)) and writes
; gfx10's. Each macro's record (-DISA_LIST) is the gfx11 spelling with gfx11
; operand numbers, so the gfx11 emulator (kernels/gfx11/tests/emu.py) runs
; these records with RDNA2's semantics where the two agree, which is every
; instruction here but one: v_dot4_i32_iu8 is gfx10's v_dot4_i32_i8 (both
; operands signed), recorded with neg_lo 3 so the emulator computes what the
; V620 computes. tests/isa_check.py renders the records as gfx10 assembly
; (LLVM's gfx10 names) and compares llvm-mc -mcpu=gfx1030's bytes with NASM's.
;
; gfx10's hazards that LLVM resolves in software (GCNHazardRecognizer, GFX10)
; are resolved here as the instructions are written (the _HZ_* state below):
;   VMEMtoScalarWrite: an SGPR a VMEM instruction reads (saddr), written by
;     SALU / SMEM before any VALU: s_waitcnt_depctr 0xffe3 first;
;   SMEMtoVectorWrite: an SGPR an SMEM instruction reads (sbase), written by a
;     VALU (VOPC's VCC, v_readlane, carry outs) before any SALU: s_mov_b32
;     null, 0 first;
;   VcmpxExecWAR: EXEC read by SALU, then v_cmpx: s_waitcnt_depctr 0xfffe;
;   VcmpxPermlane: v_cmpx then v_permlane*: v_nop between;
;   LdsBranchVmemWAR: LDS and VMEM on two sides of a branch: before every
;     branch with LDS or VMEM since the last such wait, s_waitcnt_vscnt
;     null, 0 (and the states above settled, since a branch's target is not
;     known here).
; ============================================================================
%ifndef GFX10_ISA_INC
%define GFX10_ISA_INC
%define GFX10 1

; ---------------------------------------------------------------- operands
%define v(n)            (0x100 + (n))
%define s(n)            (n)
%define VCC             106
%define VCC_HI          107
%define NUL             124
%define M0              125
%define EXEC            126
%define EXEC_HI         127
%define SCC             253
%define k(n)            (128 + (n))
%define km(n)           (192 + (n))
%define F_HALF          240
%define F_MHALF         241
%define F_ONE           242
%define F_MONE          243
%define F_TWO           244
%define F_MTWO          245
%define F_FOUR          246
%define F_MFOUR         247
%define lit(x)          (0x100000000 | ((x) & 0xffffffff))

; encoded fields: gfx10 numbers null 125, m0 124
%define _SW(r)          (((r) == 124) ? 125 : (((r) == 125) ? 124 : (r)))
%define _SRC(x)         ((((x) >> 32) & 1) ? 255 : _SW((x) & 0x1ff))
%define _V8(x)          ((x) & 0xff)
%define _S7(x)          (_SW((x) & 0x7f))

%macro _LIT 1-3 0, 0
%if ((%1) >> 32) & 1
    dd (%1) & 0xffffffff
%elif ((%2) >> 32) & 1
    dd (%2) & 0xffffffff
%elif ((%3) >> 32) & 1
    dd (%3) & 0xffffffff
%endif
%endmacro

; ------------------------------------------------------------- formats
%macro _SOP1 3                          ; op, sdst, ssrc0
    dd 0xBE800000 | (_S7(%2) << 16) | ((%1) << 8) | (_SRC(%3) & 0xff)
    _LIT %3
%endmacro
%macro _SOP2 4                          ; op, sdst, ssrc0, ssrc1
    dd 0x80000000 | ((%1) << 23) | (_S7(%2) << 16) | ((_SRC(%4) & 0xff) << 8) | (_SRC(%3) & 0xff)
    _LIT %3, %4
%endmacro
%macro _SOPK 3                          ; op, sdst, simm16
    dd 0xB0000000 | ((%1) << 23) | (_S7(%2) << 16) | ((%3) & 0xffff)
%endmacro
%macro _SOPC 3                          ; op, ssrc0, ssrc1
    dd 0xBF000000 | ((%1) << 16) | ((_SRC(%3) & 0xff) << 8) | (_SRC(%2) & 0xff)
    _LIT %2, %3
%endmacro
%macro _SOPP 2                          ; op, simm16
    dd 0xBF800000 | ((%1) << 16) | ((%2) & 0xffff)
%endmacro
%macro _SOPP_BR 2                       ; op, label: dwords from the next instruction
    dd 0xBF800000 | ((%1) << 16) | ((((%2) - ($ + 4)) >> 2) & 0xffff)
%endmacro
; SMEM (gfx10): glc bit 16; soffset null
%macro _SMEM 5                          ; op, sdata, sbase, offset, glc
    dd 0xF4000000 | ((%1) << 18) | ((%5) << 16) | (_S7(%2) << 6) | (_S7(%3) >> 1)
    dd (125 << 25) | ((%4) & 0x1fffff)
%endmacro
%macro _VOP1 3
    dd 0x7E000000 | (_V8(%2) << 17) | ((%1) << 9) | _SRC(%3)
    _LIT %3
%endmacro
%macro _VOP2 4
    dd ((%1) << 25) | (_V8(%2) << 17) | (_V8(%4) << 9) | _SRC(%3)
    _LIT %3
%endmacro
%macro _VOPC 3
    dd 0x7C000000 | ((%1) << 17) | (_V8(%3) << 9) | _SRC(%2)
    _LIT %2
%endmacro
; op, vdst (a VGPR's low byte, or an sdst), src0, src1, src2, neg, abs, clamp, opsel
%macro _VOP3 9
    dd 0xD4000000 | ((%1) << 16) | ((%8) << 15) | ((%9) << 11) | ((%7) << 8) | (((%2) < 256) ? _SW(%2) : ((%2) & 0xff))
    dd ((%6) << 29) | (_SRC(%5) << 18) | (_SRC(%4) << 9) | _SRC(%3)
    _LIT %3, %4, %5
%endmacro
%macro _VOP3B 7                         ; op, vdst, sdst, src0, src1, src2, neg
    dd 0xD4000000 | ((%1) << 16) | (_S7(%3) << 8) | ((%2) & 0xff)
    dd ((%7) << 29) | (_SRC(%6) << 18) | (_SRC(%5) << 9) | _SRC(%4)
    _LIT %4, %5, %6
%endmacro
; op, vdst, src0, src1, src2, neg_lo, neg_hi, opsel, opsel_hi (3 bits), clamp
%macro _VOP3P 10
    dd 0xCC000000 | ((%1) << 16) | ((%10) << 15) | ((((%9) >> 2) & 1) << 14) | ((%8) << 11) | ((%7) << 8) | ((%2) & 0xff)
    dd ((%6) << 29) | (((%9) & 3) << 27) | (_SRC(%5) << 18) | (_SRC(%4) << 9) | _SRC(%3)
    _LIT %3, %4, %5
%endmacro
%macro _DPPW 4
    dd _V8(%1) | (((%2) & 0x1ff) << 8) | ((((%3) >> 1) & 1) << 18) | (((%3) & 1) << 19) | (((%4) & 0xf) << 20) | (0xff << 24)
%endmacro
%macro _VOP1_DPP 2
    dd 0x7E000000 | (_V8(%2) << 17) | ((%1) << 9) | 0xFA
%endmacro
%macro _VOP2_DPP 3
    dd ((%1) << 25) | (_V8(%2) << 17) | (_V8(%3) << 9) | 0xFA
%endmacro
%macro _DS 7                            ; op, vdst, addr, data0, data1, offset0, offset1
    dd 0xD8000000 | ((%1) << 18) | (((%7) & 0xff) << 8) | ((%6) & 0xff)
    dd (_V8(%2) << 24) | (_V8(%5) << 16) | (_V8(%4) << 8) | _V8(%3)
%endmacro
; GLOBAL (gfx10): offset 12-bit signed, seg 2 at bits 15:14, glc bit 16;
; saddr off is null (125)
%macro _GLOBAL 7                        ; op, vdst, vaddr, vdata, saddr, offset, glc
%if (%6) < -2048 || (%6) > 2047
    %error "gfx10: global offset out of range (-2048..2047)"
%endif
    dd 0xDC000000 | ((%1) << 18) | ((%7) << 16) | (2 << 14) | ((%6) & 0xfff)
    dd (_V8(%2) << 24) | (_S7(%5) << 16) | (_V8(%4) << 8) | _V8(%3)
%endmacro

; ------------------------------------------------------------- records
; (ISA_LIST) as kernels/gfx11/isa.inc: kinds 1 VGPR, 2 scalar, 3 source,
; 4 integer, 5 text, 6 offset:, 7 branch target, 8 neg_lo, 9 DPP control,
; 10 offset0:, 11 offset1:; u8 width, u8 modifiers, u64 value
%macro _K 4
    db %1, %3, %4
    dq %2
%endmacro
%macro _KT 1
    db 5
    db %1, 0
%endmacro
%macro _REC0 1                          ; a record with no operands at the current offset
%%p:
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db %1, 0
    db 0
    __SECT__
%endif
%endmacro

; ------------------------------------------------------------- hazards
; state since the last instruction that expires each hazard (header)
%assign _HZ_VML 999                     ; SGPRs read by VMEM: [VML, VMH]
%assign _HZ_VMH -1
%assign _HZ_SML 999                     ; SGPRs read by SMEM: [SML, SMH]
%assign _HZ_SMH -1
%assign _HZ_EXR 0                       ; EXEC read by a non-VALU
%assign _HZ_CMPX 0                      ; the last VALU was a v_cmpx
%assign _HZ_LV 0                        ; LDS or VMEM since the last vscnt wait
; the fixes, each with its record
%macro _FIX_DEPCTR 1
%%p:
    _SOPP 0x23, %1
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_waitcnt_depctr", 0
    _K 4, %1, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro _FIX_SMOV 0                      ; s_mov_b32 null, 0
%%p:
    _SOP1 0x03, NUL, k(0)
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_mov_b32", 0
    _K 2, NUL, 1, 0
    _K 3, k(0), 1, 0
    db 0
    __SECT__
%endif
%endmacro
%macro _FIX_VNOP 0
%%p:
    dd 0x7E000000
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_nop", 0
    db 0
    __SECT__
%endif
%endmacro
%macro _FIX_VSCNT 0                     ; s_waitcnt_vscnt null, 0
%%p:
    _SOPK 0x17, NUL, 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_waitcnt_vscnt", 0
    _K 2, NUL, 1, 0
    _K 4, 0, 0, 0
    db 0
    __SECT__
%endif
%endmacro
; hooks the instruction macros call (gen_isa.py)
%macro _HZ_VMEM 1                       ; a VMEM instruction; its saddr (NUL: none)
%if (%1) != NUL
  %if (%1) < _HZ_VML
    %assign _HZ_VML (%1)
  %endif
  %if (%1) + 1 > _HZ_VMH
    %assign _HZ_VMH (%1) + 1
  %endif
%endif
%assign _HZ_LV 1
%endmacro
%macro _HZ_LDS 0
%assign _HZ_LV 1
%endmacro
%macro _HZ_SWRITE 2                     ; SALU / SMEM writing SGPRs [%1, %1 + %2)
%if (%1) < 106 && (%1) <= _HZ_VMH && (%1) + (%2) - 1 >= _HZ_VML
    _FIX_DEPCTR 0xffe3
  %assign _HZ_VML 999
  %assign _HZ_VMH -1
%endif
%endmacro
%macro _HZ_SALU 3                       ; sdst (-1: none), width, reads EXEC
%if (%1) >= 0
    _HZ_SWRITE %1, %2
%endif
%assign _HZ_SML 999
%assign _HZ_SMH -1
%if %3
  %assign _HZ_EXR 1
%endif
%endmacro
%macro _HZ_SMEM 3                       ; sdata, width, sbase
    _HZ_SWRITE %1, %2
%if (%3) < _HZ_SML
  %assign _HZ_SML (%3)
%endif
%if (%3) + 1 > _HZ_SMH
  %assign _HZ_SMH (%3) + 1
%endif
%endmacro
%macro _HZ_VALU 2                       ; sdst (-1: none), width
%if (%1) >= 0 && (%1) <= _HZ_SMH && (%1) + (%2) - 1 >= _HZ_SML
    _FIX_SMOV
  %assign _HZ_SML 999
  %assign _HZ_SMH -1
%endif
%assign _HZ_VML 999
%assign _HZ_VMH -1
%if (%1) >= 0
  %assign _HZ_EXR 0
%endif
%assign _HZ_CMPX 0
%endmacro
%macro _HZ_CMPX_PRE 0                   ; before a v_cmpx
%if _HZ_EXR
    _FIX_DEPCTR 0xfffe
  %assign _HZ_EXR 0
%endif
%endmacro
%macro _HZ_CMPX_POST 0
%assign _HZ_CMPX 1
%endmacro
%macro _HZ_PERM 0                       ; before a v_permlane*
%if _HZ_CMPX
    _FIX_VNOP
%endif
%endmacro
%macro _HZ_BR 0                         ; before a branch: settle everything
%if _HZ_VMH >= 0
    _FIX_DEPCTR 0xffe3
%endif
%if _HZ_SMH >= 0
    _FIX_SMOV
%endif
%if _HZ_EXR
    _FIX_DEPCTR 0xfffe
%endif
%if _HZ_CMPX
    _FIX_VNOP
%endif
%if _HZ_LV
    _FIX_VSCNT
%endif
%assign _HZ_VML 999
%assign _HZ_VMH -1
%assign _HZ_SML 999
%assign _HZ_SMH -1
%assign _HZ_EXR 0
%assign _HZ_CMPX 0
%assign _HZ_LV 0
%endmacro

%include "isa_ops.inc"

; ------------------------------------------------------------- helpers
; s_waitcnt with gfx11's fields (vmcnt, expcnt, lgkmcnt; 63 / 7 / 63: no
; wait), as kernels written for gfx11 give them; s_waitcnt writes gfx10's
%define WAIT(vm, ex, lg)        ((((vm) & 0x3f) << 10) | (((lg) & 0x3f) << 4) | ((ex) & 7))
%define WAIT_VM0                WAIT(0, 7, 63)
%define WAIT_LGKM0              WAIT(63, 7, 0)
%define WAIT_ALL                WAIT(0, 0, 0)
%define _W10(w)                 (((((w) >> 10) & 0x3f) & 0xf) | ((((((w) >> 10) & 0x3f) >> 4) & 3) << 14) | (((w) & 7) << 4) | ((((w) >> 4) & 0x3f) << 8))

; s_waitcnt_depctr: gfx11's VALU-transcendental wait (0x0f9f) has no hazard
; to cover on gfx10, so it writes nothing; other values as given
%define DEPCTR_VA_VDST0         0x0f9f
%macro s_waitcnt_depctr 1
%if (%1) != DEPCTR_VA_VDST0
    _FIX_DEPCTR %1
%endif
%endmacro

; the clock probe's (k_clk.inc for gfx10): s_getreg_b32 sdst, hwreg, and
; s_memrealtime (the 100 MHz reference, an SMEM: lgkmcnt tracks it)
%define HWREG_SHADER_CYCLES20   (29 | (19 << 11))
%macro s_getreg_b32 2
    _HZ_SALU %1, 1, 0
%%p:
    _SOPK 0x12, %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_getreg_b32", 0
    _K 2, %1, 1, 0
    _K 4, ((%2) & 0xffff), 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_memrealtime 1
    _HZ_SWRITE %1, 2
%%p:
    dd 0xF4000000 | (0x25 << 18) | (_S7(%1) << 6)
    dd 0
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_memrealtime", 0
    _K 2, %1, 2, 0
    db 0
    __SECT__
%endif
%endmacro

; DPP16 controls (gfx10's DPP16 is gfx11's)
%define DPP_QUAD(a, b, c, d)    ((a) | ((b) << 2) | ((c) << 4) | ((d) << 6))
%define DPP_ROW_SHL(n)          (0x100 + (n))
%define DPP_ROW_SHR(n)          (0x110 + (n))
%define DPP_ROW_ROR(n)          (0x120 + (n))
%define DPP_ROW_MIRROR          0x140
%define DPP_ROW_HMIRROR         0x141
%define DPP_ROW_SHARE(n)        (0x150 + (n))
%define DPP_ROW_XMASK(n)        (0x160 + (n))
%define DPP_BC                  1
%define DPP_FI                  2

; ------------------------------------------------- the kernel descriptor
; COMPUTE_PGM_RSRC1 for wave32 on gfx10: the fields gfx11 has (VGPR granule
; 8, FLOAT_MODE, DX10_CLAMP, IEEE_MODE, WGP_MODE, MEM_ORDERED, FWD_PROGRESS)
; at the same bits. FLOAT_MODE 0xF0: round to nearest even, denormals kept.
%define FLOAT_MODE_EXACT        0xF0
%define RSRC1(vgprs, fm)        (0xE0A00000 | ((fm) << 12) | ((((vgprs) + 7) / 8) - 1))
; COMPUTE_PGM_RSRC2: USER_SGPR_COUNT 2 (the kernarg pointer in s[0:1]), then
; workgroup ids x, y, z in s2, s3, s4 as enabled. Work-item ids: gfx10 has
; x in v0 (y, z in v1, v2 when TIDIG_COMP_CNT asks; no kernel here does)
%define RSRC2_X                 ((2 << 1) | (1 << 7))
%define RSRC2_XY                ((2 << 1) | (1 << 7) | (1 << 8))
%define RSRC2_XYZ               ((2 << 1) | (1 << 7) | (1 << 8) | (1 << 9))
%define KCP_KERNARG_PTR         (1 << 3)
%define KCP_WAVE32              (1 << 10)

%macro KSYM 1
%ifdef ISA_LIST
    [section .lst]
    dd %1
%defstr %%nm %1
    db "@sym ", %%nm, 0, 0
    __SECT__
%endif
%endmacro
; KD name, code label, kernarg bytes, LDS bytes, VGPRs, rsrc2: the 64-byte
; HSA kernel descriptor (as kernels/gfx11/isa.inc), its code at the next 256
%macro KD 6
    KSYM %1
    KSYM %2
align 256
%1:
    dd %4
    dd 0
    dd %3
    dd 0
    dq %2 - %1
    times 20 db 0
    dd 0
    dd RSRC1(%5, FLOAT_MODE_EXACT)
    dd %6
    dw KCP_KERNARG_PTR | KCP_WAVE32
    dw 0
    dd 0
align 256
%2:
%assign _HZ_VML 999
%assign _HZ_VMH -1
%assign _HZ_SML 999
%assign _HZ_SMH -1
%assign _HZ_EXR 0
%assign _HZ_CMPX 0
%assign _HZ_LV 0
%endmacro

; the end of a kernel: s_code_end padding past the prefetcher's reach
%macro KEND 0
    s_endpgm
    times 48 dd 0xBF9F0000
%endmacro

%endif
