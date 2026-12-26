; ============================================================================
; sev.asm -- the image as a guest with AMD SEV, plain: encrypted memory, no
; paravisor, registers not hidden from the host (Google Cloud's N2D, and G4
; with a GPU). Built only into the confidential VM image (BM_CVM), dormant on
; any other machine.
;
; References: [apm] AMD64 Architecture Programmer's Manual, volume 2, 15.34;
; [linux] arch/x86/mm/mem_encrypt_identity.c, arch/x86/coco/sev.
;
; What differs from an ordinary VM: one address bit in a page table entry says
; that the page is encrypted (CPUID 0x8000001F gives its number). The firmware
; has everything encrypted, so the image's own page tables set that bit for all
; of RAM (mmu.asm). Memory for a device is mapped a second time, without the
; bit (tdx_share, as in an Intel TDX guest, but with nobody to ask). The CPU
; itself always reads page tables and code as encrypted, and all memory while
; paging is off, so the other cores start as they do elsewhere.
;
; Memory is encrypted, not checked: the host can put old contents back. And AMD
; signs nothing here. SEV-ES and SEV-SNP hide the registers and want an answer
; to #VC, which this image does not have: it says so and stops.
; ============================================================================

%include "bm.inc"

%define MSR_SEV_STATUS  0xC0010131
%define SEV_ON          1
%define SEV_ES          2

section .text
global sev_detect, sev_say, g_sev, g_private
extern kputs, kputu, g_cvm_iso, g_tdx

; sev_detect() -> rax = 0, or -1 on a machine with SEV-ES or SEV-SNP. g_sev = 1 and
; g_private = the address bit in a plain SEV guest. Called right after
; cvm_detect and tdx_detect, under the firmware.
sev_detect:
    push    rbx
%ifdef BM_SEVSIM                        ; tests/sev_sim.asm
    mov     rax, 1 << 52
    mov     [rel g_private], rax
    mov     qword [rel g_sev], 1
    jmp     .no
%endif
    mov     rax, [rel g_cvm_iso]        ; Azure: a paravisor sees to it (cvm.asm)
    or      rax, [rel g_tdx]
    jnz     .no
    mov     eax, 1
    cpuid
    bt      ecx, 31                     ; a hypervisor: the register is there if the
    jnc     .no                         ; next leaf says so
    mov     eax, 0x80000000
    cpuid
    cmp     eax, 0x8000001F
    jb      .no
    mov     eax, 0x8000001F
    xor     ecx, ecx
    cpuid
    bt      eax, 1
    jnc     .no
    mov     ecx, MSR_SEV_STATUS
    rdmsr
    test    eax, SEV_ON
    jz      .no
    test    eax, SEV_ES
    jnz     .es
    mov     ecx, ebx
    and     ecx, 63
    mov     eax, 1
    shl     rax, cl
    mov     [rel g_private], rax
    mov     qword [rel g_sev], 1
.no:
    xor     eax, eax
    pop     rbx
    ret
.es:
    mov     rax, -1
    pop     rbx
    ret

sev_say:
    sub     rsp, 8
    KPUTS   "sev: AMD SEV guest, memory encrypted, address bit "
    bsf     rdi, [rel g_private]
    call    kputu
    KPUTS   `\n`
%ifdef BM_SEVSIM
extern sev_sim
    call    sev_sim
%endif
    add     rsp, 8
    ret

section .bss
alignb 8
g_sev:          resq 1
g_private:      resq 1                  ; in a page table entry: encrypted. 0 elsewhere
