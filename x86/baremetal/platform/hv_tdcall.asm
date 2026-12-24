; ============================================================================
; hv_tdcall.asm -- the one way cvm.asm reaches the Hyper-V hypervisor past the
; paravisor of an Intel TDX guest, kept apart as hv_call.asm is
; (tests/hv_mock.asm has its own). Built only into the confidential VM image.
;
; TDG.VP.VMCALL ([ghci] Intel's TDX Guest-Host-Communication Interface): r10 = 0
; for a request of GHCI's, whose number is in r11, else Hyper-V's hypercall
; control word ([linux] hv_tdx_hypercall). The host sees the registers named in
; rcx and no others.
; ============================================================================

%include "bm.inc"

%define VMC_REGS        0xFF04          ; rdx, r8..r15

section .text
global hv_tdcall

; hv_tdcall(rdi = r10, rsi = r11, rdx = rdx, rcx = r8, r8 = r12, r9 = r13) ->
; rax = r10, rdx = r11 as the host answered; both -1 if the TDX module refused.
; Clobbers rcx, r8-r11.
hv_tdcall:
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r10, rdi
    mov     r11, rsi
    mov     r12, r8
    mov     r13, r9
    mov     r8, rcx
    xor     r9d, r9d
    xor     r14d, r14d
    xor     r15d, r15d
    mov     ecx, VMC_REGS
    xor     eax, eax                    ; TDG.VP.VMCALL
    db      0x66, 0x0F, 0x01, 0xCC      ; TDCALL
    mov     rdx, r11
    test    rax, rax
    mov     rax, r10
    jz      .r
    mov     rax, -1
    mov     rdx, rax
.r: pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret
