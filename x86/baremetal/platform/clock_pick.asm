; ============================================================================
; clock_pick.asm -- which of clock.asm's figures for the TSC's frequency to
; use. Apart from it, with nothing external, so that tests/clock_drv.asm can
; run it as a Linux program on tables of figures.
; ============================================================================

%include "bm.inc"
%include "clock_src.inc"

section .text
global clock_pick

; clock_pick(rdi = SRC_COUNT figures in kHz, 0: none) -> eax = the source to
; use, edx = the claim passed over for it, or 0.
; The first source that has a figure. But cpuid and hv are claims, not
; measurements: when the first measured reference (hpet, pmtimer, pit) and
; the firmware's Stall() agree with each other within 1/64 and the claim is
; further than 1/64 from the reference, the reference is used. One
; measurement alone does not overrule a claim: an emulator's reads can be
; held up. Clobbers rcx, rsi, r8, r9.
clock_pick:
    xor     edx, edx
    mov     eax, SRC_CPUID
.first:
    cmp     qword [rdi + rax * 8], 0
    jne     .have
    inc     eax
    cmp     eax, SRC_COUNT
    jb      .first
    xor     eax, eax                    ; SRC_NONE
    ret
.have:
    cmp     eax, SRC_HV
    ja      .r                          ; measured itself
    mov     ecx, SRC_HPET
.ref:
    mov     r8, [rdi + rcx * 8]
    test    r8, r8
    jnz     .check
    inc     ecx
    cmp     ecx, SRC_PIT
    jbe     .ref
.r: ret
.check:
    mov     r9, r8
    shr     r9, 6                       ; 1/64 of the reference
    mov     rsi, [rdi + 8 * SRC_STALL]
    sub     rsi, r8
    jns     .s
    neg     rsi
.s: cmp     rsi, r9
    ja      .r                          ; the measurements disagree (or there is no Stall figure)
    mov     rsi, [rdi + rax * 8]
    sub     rsi, r8
    jns     .c
    neg     rsi
.c: cmp     rsi, r9
    jbe     .r                          ; the claim holds
    mov     edx, eax
    mov     eax, ecx
    ret
