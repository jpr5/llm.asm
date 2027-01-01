; ============================================================================
; scripts/gpu/launch_refused.asm -- a launch that an encoder can't describe, without a GPU (test_launch_refused.sh links it with
; encoders/qmd3.asm, NVIDIA's, and with -DAMD with encoders/pm4.asm): a kernel that no image has, and on NVIDIA one that wants more
; registers than an SM has.  Not every writer of a row's further launch looks at what ops_qmd says: so ops_short has to say it, too, by which
; graph.asm's emit fails the call.  What the encoder can describe leaves ops_short at 0.
; Ends with 0, or with the number of the first case that isn't so
; ============================================================================
bits 64
default rel
%include "ops.inc"

extern enc_begin, enc_slot, ops_qmd
global _start, pack_images, pack_images_end, ops_ctx, ops_short, ops_err, ops_lost, ops_while
global fam_alloc, fam_dma, fam_submit, fam_wait, fam_qmd, fam_send

section .text
fam_alloc:
fam_dma:
fam_submit:
fam_wait:
fam_qmd:
fam_send:
    xor eax,eax
    ret

; ask(rsi = kernel, edx = registers, r8d = threads, r12d = what ops_short has to be, 0: it can be described; r13d = the case)
ask:
    mov dword [ops_short],0
    mov rdi,[slot]
    xor ecx,ecx
    sub rsp,8
    call ops_qmd
    add rsp,8
    cmp [ops_short],r12d
    jne .wrong
    neg r12                             ; (0 | -1)
    sbb rcx,rcx
    cmp rax,rcx
    jne .wrong
    ret
.wrong:
    mov edi,r13d
    mov eax,60
    syscall

_start:
    and rsp,-16
    lea rdi,[graph]
    mov esi,GK_DECODE
    xor edx,edx
    call enc_begin
    mov edi,1
    call enc_slot
    mov [slot],rax
    lea rsi,[image+64]                  ; 1: a kernel that is there (the images' copies are at 0 here, and 0 says nowhere)
    mov edx,16
    mov r8d,32
    xor r12d,r12d
    mov r13d,1
    call ask
    lea rsi,[nowhere]                   ; 2: one that isn't
    mov edx,16
    mov r8d,32
    mov r12d,6
    mov r13d,2
    call ask
    lea rsi,[image_end]                 ; 3: nor right behind the last
    mov edx,16
    mov r8d,32
    mov r12d,6
    mov r13d,3
    call ask
%ifndef AMD
    lea rsi,[image+64]                  ; 4: 128 registers for each of 512 threads, 5: and one more
    mov edx,128
    mov r8d,512
    xor r12d,r12d
    mov r13d,4
    call ask
    lea rsi,[image+64]
    mov edx,129
    mov r8d,512
    mov r12d,14
    mov r13d,5
    call ask
%endif
    xor edi,edi
    mov eax,60
    syscall

section .rodata
align 256
nowhere:        times 256 db 0
image:          times 256 db 0
image_end:      times 256 db 0
align 8
pack_images:    dq image, image_end
pack_images_end:

section .bss
alignb 64
ops_ctx:        resb OC_SIZE
graph:          resb 64
slot:           resq 1
ops_short:      resd 1
ops_err:        resd 1
alignb 8
ops_while:      resq 1                  ; (0: no pack has anything to do meanwhile)
ops_lost:       resd 1
