; ============================================================================
; kernels/gfx11/isa.inc - an RDNA3 (gfx11: gfx1100, gfx1101) assembler in
; NASM macros, for the gfx11 kernel pack (ops_pack.asm).
;
; A kernel is written as RDNA3 assembly: one macro per instruction, named as
; LLVM spells it (isa_ops.inc, written by tools/gen_isa.py from its table),
; operands as numbers:
;
;   v(n)        VGPR n                 s(n)        SGPR n (a pair or more: its first)
;   VCC EXEC M0 NUL SCC                k(n)        inline integer 0..64
;   km(n)       inline integer -n (1..16)          F_ONE F_HALF ... inline floats
;   lit(x)      a 32-bit literal (one per instruction)
;
; Each macro writes the instruction's bytes. Assembled with -DISA_LIST, each
; also writes a record of itself (its offset, LLVM's mnemonic, its operands)
; to the section .lst: tests/isa_check.py renders the records as LLVM
; assembly, assembles that with llvm-mc for gfx1100 and gfx1101 and compares
; the bytes; tests/emu.py runs the records. llvm-mc is a test-time checker
; only: the build is NASM alone.
; ============================================================================
%ifndef GFX11_ISA_INC
%define GFX11_ISA_INC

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

; encoded fields
%define _SRC(x)         ((((x) >> 32) & 1) ? 255 : ((x) & 0x1ff))
%define _V8(x)          ((x) & 0xff)
%define _S7(x)          ((x) & 0x7f)

; one literal dword after the instruction when an operand is lit(x)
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
%macro _SMEM 5                          ; op, sdata, sbase, offset, glc
    dd 0xF4000000 | ((%1) << 18) | ((%5) << 14) | (_S7(%2) << 6) | (_S7(%3) >> 1)
    dd (NUL << 25) | ((%4) & 0x1fffff)
%endmacro
%macro _VOP1 3                          ; op, vdst, src0
    dd 0x7E000000 | (_V8(%2) << 17) | ((%1) << 9) | _SRC(%3)
    _LIT %3
%endmacro
%macro _VOP2 4                          ; op, vdst, src0, vsrc1
    dd ((%1) << 25) | (_V8(%2) << 17) | (_V8(%4) << 9) | _SRC(%3)
    _LIT %3
%endmacro
%macro _VOPC 3                          ; op, src0, vsrc1
    dd 0x7C000000 | ((%1) << 17) | (_V8(%3) << 9) | _SRC(%2)
    _LIT %2
%endmacro
; op (10 bits), vdst (or sdst), src0, src1, src2, neg, abs, clamp, opsel
%macro _VOP3 9
    dd 0xD4000000 | ((%1) << 16) | ((%8) << 15) | ((%9) << 11) | ((%7) << 8) | ((%2) & 0xff)
    dd ((%6) << 29) | (_SRC(%5) << 18) | (_SRC(%4) << 9) | _SRC(%3)
    _LIT %3, %4, %5
%endmacro
; VOP3B: op, vdst, sdst, src0, src1, src2, neg
%macro _VOP3B 7
    dd 0xD4000000 | ((%1) << 16) | (_S7(%3) << 8) | ((%2) & 0xff)
    dd ((%7) << 29) | (_SRC(%6) << 18) | (_SRC(%5) << 9) | _SRC(%4)
    _LIT %4, %5, %6
%endmacro
; VOP3P: op, vdst, src0, src1, src2, neg_lo, neg_hi, opsel, opsel_hi (3 bits), clamp
%macro _VOP3P 10
    dd 0xCC000000 | ((%1) << 16) | ((%10) << 15) | ((((%9) >> 2) & 1) << 14) | ((%8) << 11) | ((%7) << 8) | ((%2) & 0xff)
    dd ((%6) << 29) | (((%9) & 3) << 27) | (_SRC(%5) << 18) | (_SRC(%4) << 9) | _SRC(%3)
    _LIT %3, %4, %5
%endmacro
; the DPP16 word: src0 VGPR, control, flags (bit 0 bound_ctrl, bit 1 fi),
; source modifiers (VOP1/VOP2: bit 0 neg src0 .. ), row and bank masks 0xf
%macro _DPPW 4
    dd _V8(%1) | (((%2) & 0x1ff) << 8) | ((((%3) >> 1) & 1) << 18) | (((%3) & 1) << 19) | (((%4) & 0xf) << 20) | (0xff << 24)
%endmacro
%macro _VOP1_DPP 2                      ; op, vdst (then _DPPW)
    dd 0x7E000000 | (_V8(%2) << 17) | ((%1) << 9) | 0xFA
%endmacro
%macro _VOP2_DPP 3                      ; op, vdst, vsrc1
    dd ((%1) << 25) | (_V8(%2) << 17) | (_V8(%3) << 9) | 0xFA
%endmacro
; DS: op, vdst, addr, data0, data1, offset0, offset1
%macro _DS 7
    dd 0xD8000000 | ((%1) << 18) | (((%7) & 0xff) << 8) | ((%6) & 0xff)
    dd (_V8(%2) << 24) | (_V8(%5) << 16) | (_V8(%4) << 8) | _V8(%3)
%endmacro
; GLOBAL: op, vdst, vaddr, vdata, saddr (NUL: a 64-bit vaddr), offset, glc
%macro _GLOBAL 7
    dd 0xDC000000 | ((%1) << 18) | (2 << 16) | ((%7) << 14) | ((%6) & 0x1fff)
    dd (_V8(%2) << 24) | (_S7(%5) << 16) | (_V8(%4) << 8) | _V8(%3)
%endmacro

; ------------------------------------------------------------- records
; (ISA_LIST) item kinds: 1 VGPR, 2 scalar, 3 source, 4 integer, 5 text,
; 6 offset:, 7 branch target, 8 neg_lo:[], 9 DPP control, 10 offset0:,
; 11 offset1:; then u8 width, u8 modifiers (bit 0 neg, bit 1 abs), u64 value
%macro _K 4                             ; kind, value, width, mods
    db %1, %3, %4
    dq %2
%endmacro
%macro _KT 1                            ; text
    db 5
    db %1, 0
%endmacro

%include "isa_ops.inc"

; ------------------------------------------------------------- helpers
; s_waitcnt with LLVM's fields (vmcnt, expcnt, lgkmcnt; 63 / 7 / 63: no wait)
%define WAIT(vm, ex, lg)        ((((vm) & 0x3f) << 10) | (((lg) & 0x3f) << 4) | ((ex) & 7))
%define WAIT_VM0                WAIT(0, 7, 63)
%define WAIT_LGKM0              WAIT(63, 7, 0)
%define WAIT_ALL                WAIT(0, 0, 0)

; s_waitcnt_depctr: wait on the shader's dependency counters (0x0f9f:
; va_vdst 0, every VALU write retired), what gfx11 asks before a VALU
; reads the result of a transcendental (v_exp_f32, v_rcp_f32, ...) issued
; just before it (LLVM's VALUTransUseHazard)
%define DEPCTR_VA_VDST0         0x0f9f
%macro s_waitcnt_depctr 1
%%p:
    _SOPP 0x08, %1
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_waitcnt_depctr", 0
    _K 4, %1, 0, 0
    db 0
    __SECT__
%endif
%endmacro

; s_getreg_b32 sdst, hwreg (id | offset << 6 | (size - 1) << 11), and
; s_sendmsg_rtn_b64 sdst pair, message (lgkmcnt tracks the result): the
; clock probe's (k_clk.inc)
%define HWREG_SHADER_CYCLES20   (29 | (19 << 11))
%define MSG_RTN_GET_REALTIME    0x83
%macro s_getreg_b32 2
%%p:
    _SOPK 0x11, %1, %2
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
%macro s_sendmsg_rtn_b64 2
%%p:
    dd 0xBE800000 | (_S7(%1) << 16) | (0x4D << 8) | ((%2) & 0xff)
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_sendmsg_rtn_b64", 0
    _K 2, %1, 2, 0
    _K 4, ((%2) & 0xff), 0, 0
    db 0
    __SECT__
%endif
%endmacro

; VOPD: two VALU operations issued together (wave32 dual issue), both
; reading their sources before either writes. v_dual opX, dstX, src0X,
; vsrc1X, opY, dstY, src0Y, vsrc1Y with op one of the names below (fmac:
; dst += src0 vsrc1). The ISA's rules, checked here: the two dsts of
; opposite parity; src0X and src0Y (when VGPRs) in different banks (the
; VGPR number mod 4), vsrc1X and vsrc1Y too. No literal operands.
%define VD_fmac_f32     0
%define VD_mul_f32      3
%define VD_add_f32      4
%define VD_sub_f32      5
%define VD_subrev_f32   6
%define VD_mov_b32      8
%define VD_max_f32      10
%define VD_min_f32      11
%define VD_add_nc_u32   16
%define VD_lshlrev_b32  17
%define VD_and_b32      18
%macro v_dual 8
%if ((%3) >> 32) & 1 || ((%7) >> 32) & 1
    %error "v_dual: no literal operands"
%endif
%if VD_%1 > 13
    %error "v_dual: this op is the Y half's only"
%endif
%if ((_V8(%2) ^ _V8(%6)) & 1) == 0
    %error "v_dual: the dsts must be one even, one odd"
%endif
%if (_SRC(%3) >= 256) && (_SRC(%7) >= 256) && (((%3) & 3) == ((%7) & 3))
    %error "v_dual: src0X and src0Y in the same VGPR bank"
%endif
%if VD_%1 != VD_mov_b32 && VD_%5 != VD_mov_b32 && (((%4) & 3) == ((%8) & 3))
    %error "v_dual: vsrc1X and vsrc1Y in the same VGPR bank"
%endif
%%p:
    dd 0xC8000000 | (VD_%1 << 22) | (VD_%5 << 17) | (_V8(%4) << 9) | _SRC(%3)
    dd (_V8(%2) << 24) | ((_V8(%6) >> 1) << 17) | (_V8(%8) << 9) | _SRC(%7)
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "v_dual", 0
%defstr %%nx %1
%defstr %%ny %5
    _KT %%nx
    _K 1, %2, 1, 0
    _K 3, %3, 1, 0
%if VD_%1 != VD_mov_b32
    _K 1, %4, 1, 0
%endif
    _KT %%ny
    _K 1, %6, 1, 0
    _K 3, %7, 1, 0
%if VD_%5 != VD_mov_b32
    _K 1, %8, 1, 0
%endif
    db 0
    __SECT__
%endif
%endmacro

; DPP16 controls
%define DPP_QUAD(a, b, c, d)    ((a) | ((b) << 2) | ((c) << 4) | ((d) << 6))
%define DPP_ROW_SHL(n)          (0x100 + (n))
%define DPP_ROW_SHR(n)          (0x110 + (n))
%define DPP_ROW_ROR(n)          (0x120 + (n))
%define DPP_ROW_MIRROR          0x140
%define DPP_ROW_HMIRROR         0x141
%define DPP_ROW_SHARE(n)        (0x150 + (n))
%define DPP_ROW_XMASK(n)        (0x160 + (n))
%define DPP_BC                  1       ; bound_ctrl: a lane reading an invalid lane reads 0
%define DPP_FI                  2       ; fetch inactive

; ------------------------------------------------- the kernel descriptor
; COMPUTE_PGM_RSRC1 for wave32: VGPR granule 8, FLOAT_MODE (bits 19:12),
; DX10_CLAMP, IEEE_MODE, WGP_MODE, MEM_ORDERED, FWD_PROGRESS.
; FLOAT_MODE 0xF0: round to nearest even, f32 and f16/f64 denormals kept
; (input and output): what exact rows need (docs/GPU-OPS.md "What every
; exact row keeps"); every gfx11 pack kernel uses it.
%define FLOAT_MODE_EXACT        0xF0
%define RSRC1(vgprs, fm)        (0xE0A00000 | ((fm) << 12) | ((((vgprs) + 7) / 8) - 1))
; COMPUTE_PGM_RSRC2: USER_SGPR_COUNT 2 (the kernarg pointer in s[0:1]), then
; workgroup ids x, y, z in s2, s3, s4 as enabled (TGID_*_EN); work-item
; ids in v0 (x, packed with y, z on gfx11: bits 9:0, 19:10, 29:20)
%define RSRC2_X                 ((2 << 1) | (1 << 7))
%define RSRC2_XY                ((2 << 1) | (1 << 7) | (1 << 8))
%define RSRC2_XYZ               ((2 << 1) | (1 << 7) | (1 << 8) | (1 << 9))
%define KCP_KERNARG_PTR         (1 << 3)
%define KCP_WAVE32              (1 << 10)

; KD name, code label, kernarg bytes, LDS bytes, VGPRs, rsrc2: the 64-byte
; HSA kernel descriptor an AQL packet's kernel_object points at (LLVM
; AMDGPUUsage "Kernel Descriptor"), 256-aligned, its code at the next 256
%macro KSYM 1                          ; a label the tests can find (ISA_LIST)
%ifdef ISA_LIST
    [section .lst]
    dd %1
%defstr %%nm %1
    db "@sym ", %%nm, 0, 0
    __SECT__
%endif
%endmacro
%macro KD 6
    KSYM %1
    KSYM %2
align 256
%1:
    dd %4                               ; group_segment_fixed_size
    dd 0                                ; private_segment_fixed_size
    dd %3                               ; kernarg_size
    dd 0
    dq %2 - %1                          ; kernel_code_entry_byte_offset
    times 20 db 0
    dd 0                                ; compute_pgm_rsrc3
    dd RSRC1(%5, FLOAT_MODE_EXACT)      ; compute_pgm_rsrc1
    dd %6                               ; compute_pgm_rsrc2
    dw KCP_KERNARG_PTR | KCP_WAVE32
    dw 0
    dd 0
align 256
%2:
%endmacro

; the end of a kernel: the prefetcher may read up to three 64-byte lines
; past the last instruction (s_code_end, as LLVM pads)
%macro KEND 0
    s_endpgm
    times 48 dd 0xBF9F0000
%endmacro

%endif
