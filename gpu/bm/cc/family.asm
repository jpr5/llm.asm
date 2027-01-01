; ============================================================================
; gpu/bm/cc/family.asm -- the GPU family of a card in confidential mode
; (gpu/bm/family.inc): somebody else owns the card and hands this process one
; end of a block of shared memory, TIE_CC_FD in the environment
; (gpu/bm/cc/client.asm; docs/GPU-CC.md, "Go and the assembly worker"). There
; is no driver here and no other way to a GPU: without the block, or on a
; Blackwell's refusal, the engine does not start.
; ============================================================================
bits 64
default rel
%include "family.inc"

extern cc_open, cc_alloc, cc_dma, cc_submit, cc_wait, cc_vram
extern gpu_fill_qmd_base
extern kputs, kputu, lv_env_get
global gpu_family_cc

section .text
cc_none:                                ; no firmware to read; not a Volta
    xor eax,eax
    ret

cc_boot:
    push rbx
    lea rdi,[k_env]
    call lv_env_get
    test rax,rax
    jz .no
    movzx edi,byte [rax]
    sub edi,'0'
    cmp edi,9
    ja .no
    call cc_open
    test rax,rax
    jnz .no
    mov [g_sms],edx
    lea rdi,[k_ready]
    call kputs
    mov edi,[g_sms]
    call kputu
    lea rdi,[k_free]
    call kputs
    call cc_vram
    mov rdi,rax
    shr rdi,20
    call kputu
    lea rdi,[k_mib]
    call kputs
    xor eax,eax
    pop rbx
    ret
.no:
    lea rdi,[k_no]
    call kputs
    mov rax,-1
    pop rbx
    ret

cc_sms:
    mov eax,[g_sms]
    ret

section .data
align 8
gpu_family_cc:
    dq k_family, k_isa, cc_none, cc_boot
    dq cc_alloc, cc_dma, cc_submit, cc_wait, gpu_fill_qmd_base, cc_vram
    dq cc_sms, cc_none, cc_none             ; (which card it is, the server doesn't say: none that a table names)
section .bss
g_sms:      resd 1
section .rodata
k_family:   db "nvidia-cc", 0
%ifdef WITH_SM90
k_isa:      db "sm90", 0
%else
k_isa:      db "sm120", 0
%endif
k_env:      db "TIE_CC_FD=", 0
k_ready:    db "gpu: a card in confidential mode, behind the program that owns it, ", 0
k_free:     db " SMs, ", 0
k_mib:      db " MiB free for the model", 10, 0
k_no:       db "gpu: this engine is for a card in confidential mode and starts only from the program that owns it (tie-gpu-cc)", 10, 0
