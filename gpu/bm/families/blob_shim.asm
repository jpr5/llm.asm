; ============================================================================
; gpu/bm/families/blob_shim.asm -- what upstream's GGUF reader and tokenizer
; objects call (Linux: shared/syscalls.o and nvrm.o), for the model engine
; blob of TIE's bare-metal image: memory from a .bss arena, no writes, and
; gpu_dma_copy (gguf_loader.asm's gg_upload names it; the blob never calls
; gg_upload: weights go up in the kernel pack's layouts) through the family.
; ============================================================================
bits 64
default rel

%define ARENA_BYTES (96 << 20)

extern fam_dma
global sys_mmap_anon, str_len, sys_write_all, gpu_dma_copy, gpu_sm_count

section .text
; sys_mmap_anon(rdi = bytes) -> zeroed pages, or -12
sys_mmap_anon:
    mov rax,[rel arena_cur]
    test rax,rax
    jnz .have
    lea rax,[rel arena]
.have:
    lea rcx,[rdi+4095]
    and rcx,-4096
    add rcx,rax
    lea rdx,[rel arena + ARENA_BYTES]
    cmp rcx,rdx
    ja .no
    mov [rel arena_cur],rcx
    ret
.no:
    mov rax,-12
    ret

str_len:
    mov rax,rdi
.l: cmp byte [rax],0
    je .d
    inc rax
    jmp .l
.d: sub rax,rdi
    ret

sys_write_all:
    mov rax,rdx
    ret

gpu_dma_copy:
    jmp fam_dma

section .data
align 4
gpu_sm_count: dd 0                     ; the GPU's SMs (gpu/bm/engine.asm writes it)

section .bss
alignb 8
arena_cur:  resq 1
alignb 4096
arena:      resb ARENA_BYTES
