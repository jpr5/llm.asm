; ============================================================================
; kernels/gfx12/isa.inc - an RDNA4 (gfx12: gfx1201, the Radeon AI PRO R9700)
; assembler in NASM macros, for the gfx12 kernel pack (ops_pack.asm).
;
; The instruction macros (isa_ops.inc, tools/gen_isa.py) carry the gfx11
; pack's names, operands and operand numbers (kernels/gfx11/isa.inc), so the
; gfx11 kernels that use only what RDNA4 shares with RDNA3 assemble here
; unchanged, as gfx12 machine code. Most of gfx12's formats and opcodes are
; gfx11's; what differs is written here:
;   SMEM            op at bits 20:13, a 24-bit offset; glc as scope DEV
;   VGLOBAL         96 bits: saddr and op in word 0, vdst / vdata in word 1,
;                   vaddr and a signed 24-bit offset in word 2; glc as
;                   scope DEV
;   s_waitcnt       gone: WAIT(vm, ex, lg) (gfx11's fields) becomes
;                   s_wait_loadcnt vm, s_wait_dscnt lg and s_wait_kmcnt lg
;                   (each only if it waits)
;   s_barrier       s_barrier_signal -1, s_barrier_wait -1
;   v_min/max(3)/med3_f32   gfx12's *_num_f32 (IEEE minNum / maxNum, as
;                   gfx11's in IEEE mode)
;   workgroup ids   in TTMP9 (x) and TTMP7 (y, z: bits 15:0, 31:16), not
;                   system SGPRs: KD's prologue moves them to s2, s3, s4 as
;                   the kernel's RSRC2 asks, where gfx11 kernels read them
;   COMPUTE_PGM_RSRC1   no DX10_CLAMP / IEEE_MODE bits
; RDNA4 has no gfx11 WMMA forms (its WMMAs take other operand layouts): the
; gfx11 WMMA kernels are not this pack's.
; NOT RESOLVED: gfx12's scalar register hazard (LLVM's VALUReadSGPRHazard: an
; SGPR a VALU has read, written by a SALU, then read again, wants s_wait_alu
; sa_sdst(0) between). LLVM 20 adds such waits to every kernel of the pack
; (tests/hazards.py gfx12), so none is ready for a card. The _HZ_* hooks the
; generator writes are empty.
; Records keep gfx11's spelling but for the waits and the barrier, which are
; recorded as gfx12 writes them; tests/isarec12.py renders them as gfx12
; assembly for llvm-mc -mcpu=gfx1201, and tests' emulator (gfx11's, with
; gfx12's waits and TTMP ids) runs them.
; ============================================================================
%ifndef GFX12_ISA_INC
%define GFX12_ISA_INC
%define GFX12 1

; ---------------------------------------------------------------- operands
%define v(n)            (0x100 + (n))
%define s(n)            (n)
%define VCC             106
%define VCC_HI          107
%define TTMP7           115
%define TTMP9           117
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

%define _SRC(x)         ((((x) >> 32) & 1) ? 255 : ((x) & 0x1ff))
%define _V8(x)          ((x) & 0xff)
%define _S7(x)          ((x) & 0x7f)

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
%macro _SOP1 3
    dd 0xBE800000 | (_S7(%2) << 16) | ((%1) << 8) | (_SRC(%3) & 0xff)
    _LIT %3
%endmacro
%macro _SOP2 4
    dd 0x80000000 | ((%1) << 23) | (_S7(%2) << 16) | ((_SRC(%4) & 0xff) << 8) | (_SRC(%3) & 0xff)
    _LIT %3, %4
%endmacro
%macro _SOPK 3
    dd 0xB0000000 | ((%1) << 23) | (_S7(%2) << 16) | ((%3) & 0xffff)
%endmacro
%macro _SOPC 3
    dd 0xBF000000 | ((%1) << 16) | ((_SRC(%3) & 0xff) << 8) | (_SRC(%2) & 0xff)
    _LIT %2, %3
%endmacro
%macro _SOPP 2
    dd 0xBF800000 | ((%1) << 16) | ((%2) & 0xffff)
%endmacro
%macro _SOPP_BR 2
    dd 0xBF800000 | ((%1) << 16) | ((((%2) - ($ + 4)) >> 2) & 0xffff)
%endmacro
; SMEM (gfx12): op 20:13, scope 22:21 (glc: DEV), offset 23:0, soffset null
%macro _SMEM 5                          ; op, sdata, sbase, offset, glc
    dd 0xF4000000 | ((%1) << 13) | (((%5) ? 2 : 0) << 21) | (_S7(%2) << 6) | (_S7(%3) >> 1)
    dd (NUL << 25) | ((%4) & 0xffffff)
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
%macro _VOP3 9
    dd 0xD4000000 | ((%1) << 16) | ((%8) << 15) | ((%9) << 11) | ((%7) << 8) | ((%2) & 0xff)
    dd ((%6) << 29) | (_SRC(%5) << 18) | (_SRC(%4) << 9) | _SRC(%3)
    _LIT %3, %4, %5
%endmacro
%macro _VOP3B 7
    dd 0xD4000000 | ((%1) << 16) | (_S7(%3) << 8) | ((%2) & 0xff)
    dd ((%7) << 29) | (_SRC(%6) << 18) | (_SRC(%5) << 9) | _SRC(%4)
    _LIT %4, %5, %6
%endmacro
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
%macro _DS 7
    dd 0xD8000000 | ((%1) << 18) | (((%7) & 0xff) << 8) | ((%6) & 0xff)
    dd (_V8(%2) << 24) | (_V8(%5) << 16) | (_V8(%4) << 8) | _V8(%3)
%endmacro
; VGLOBAL (gfx12): word 0 0xEE.., op 21:14, saddr 6:0 (null: off); word 1
; vdst 7:0, vdata 30:23, scope 19:18 (glc: DEV); word 2 vaddr 7:0, offset
; 31:8 (signed 24-bit)
%macro _GLOBAL 7                        ; op, vdst, vaddr, vdata, saddr, offset, glc
    dd 0xEE000000 | ((%1) << 14) | _S7(%5)
    dd _V8(%2) | (_V8(%4) << 23) | (((%7) ? 2 : 0) << 18)
    dd (((%6) & 0xffffff) << 8) | _V8(%3)
%endmacro

; ------------------------------------------------------------- records
%macro _K 4
    db %1, %3, %4
    dq %2
%endmacro
%macro _KT 1
    db 5
    db %1, 0
%endmacro

; ------------------------------------------------------------- hazards
; gfx12's are not resolved yet (header): the hooks are empty
%macro _HZ_VMEM 1
%endmacro
%macro _HZ_LDS 0
%endmacro
%macro _HZ_SALU 3
%endmacro
%macro _HZ_SMEM 3
%endmacro
%macro _HZ_VALU 2
%endmacro
%macro _HZ_CMPX_PRE 0
%endmacro
%macro _HZ_CMPX_POST 0
%endmacro
%macro _HZ_PERM 0
%endmacro
%macro _HZ_BR 0
%endmacro

%include "isa_ops.inc"

; ------------------------------------------------------------- helpers
; WAIT: gfx11's fields (vmcnt, expcnt, lgkmcnt; 63 / 7 / 63: no wait);
; s_waitcnt writes gfx12's waits: loads (s_wait_loadcnt), LDS
; (s_wait_dscnt) and scalar loads (s_wait_kmcnt, at most 31)
%define WAIT(vm, ex, lg)        ((((vm) & 0x3f) << 10) | (((lg) & 0x3f) << 4) | ((ex) & 7))
%define WAIT_VM0                WAIT(0, 7, 63)
%define WAIT_LGKM0              WAIT(63, 7, 0)
%define WAIT_ALL                WAIT(0, 0, 0)
%macro _WAIT12 3                        ; SOPP op, count, record name
%%p:
    _SOPP %1, %2
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db %3, 0
    _K 4, %2, 0, 0
    db 0
    __SECT__
%endif
%endmacro
%macro s_waitcnt 1
%assign %%vm ((%1) >> 10) & 0x3f
%assign %%lg ((%1) >> 4) & 0x3f
%if %%vm < 63
    _WAIT12 0x40, %%vm, "s_wait_loadcnt"
%endif
%if %%lg < 63
    _WAIT12 0x46, %%lg, "s_wait_dscnt"
  %if %%lg < 31
    _WAIT12 0x47, %%lg, "s_wait_kmcnt"
  %else
    _WAIT12 0x47, 31, "s_wait_kmcnt"
  %endif
%endif
%endmacro

; s_barrier: s_barrier_signal -1, s_barrier_wait -1 (recorded as s_barrier:
; the emulator's barrier)
%macro s_barrier 0
%%p:
    _SOP1 0x4e, 0, km(1)
%%q:
    _SOPP 0x14, 0xffff
%ifdef ISA_LIST
    [section .lst]
    dd %%p
    db "s_barrier_signal", 0
    _K 3, km(1), 1, 0
    db 0
    dd %%q
    db "s_barrier", 0
    db 0
    __SECT__
%endif
%endmacro

; s_waitcnt_depctr (gfx11's form; gfx12 spells it s_wait_alu)
%define DEPCTR_VA_VDST0         0x0fff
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

; DPP16 controls (gfx12's are gfx11's)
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
; COMPUTE_PGM_RSRC1 (gfx12): VGPR granule 8 (wave32), FLOAT_MODE 0xF0
; (round to nearest even, denormals kept), WGP_MODE, MEM_ORDERED,
; FWD_PROGRESS; gfx12 has no DX10_CLAMP / IEEE_MODE
%define FLOAT_MODE_EXACT        0xF0
%define RSRC1(vgprs, fm)        (0xE0000000 | ((fm) << 12) | ((((vgprs) + 7) / 8) - 1))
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
; HSA kernel descriptor, its code at the next 256, which starts with the
; prologue that puts the workgroup ids where the gfx11 kernels read them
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
    s_mov_b32           s(2), TTMP9             ; workgroup x
%if (%6) & (1 << 8)
    s_and_b32           s(3), lit(0xffff), TTMP7       ; y
%endif
%if (%6) & (1 << 9)
    s_lshr_b32          s(4), TTMP7, k(16)      ; z
%endif
%endmacro

%macro KEND 0
    s_endpgm
    times 48 dd 0xBF9F0000
%endmacro

%endif
