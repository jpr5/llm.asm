; ============================================================================
; gpu/bm/blob_shim.asm -- what upstream's GGUF reader and tokenizer
; objects call (Linux: shared/syscalls.o and nvrm.o), for the model engine
; blob of TIE's bare-metal image: memory from the host (bm_env's host_alloc:
; anywhere, so the blob's own low memory stays small), no writes, and
; gpu_dma_copy (gguf_loader.asm's gg_upload names it; the blob never calls
; gg_upload: weights go up in the kernel pack's layouts) through the family.
; ============================================================================
bits 64
default rel

%define QE_HOST_ALLOC   248             ; bm_env (gpu/bm/engine.asm)
%define QE_HOST_AHEAD   256

extern fam_dma, g_env
global sys_mmap_anon, str_len, sys_write_all, gpu_dma_copy, host_ahead
%ifndef PACK_SM_COUNT                   ; (the sm70 pack has its own)
global gpu_sm_count
%endif

section .text
; sys_mmap_anon(rdi = bytes) -> zeroed pages, or -12 (keeps every register
; but rax, as the Linux call does but rcx and r11)
sys_mmap_anon:
    push rdi
    add rdi,4095
    and rdi,-4096
    mov rax,[rel g_env]
    call [rax+QE_HOST_ALLOC]
    pop rdi
    test rax,rax
    jnz .r
    mov rax,-12
.r: ret

; host_ahead(rdi = addresses, rsi = how many, edx = bytes): pages of a mapped file, read from the disk now (shared/host_ahead.inc)
host_ahead:
    mov rax,[rel g_env]
    jmp [rax+QE_HOST_AHEAD]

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

%ifndef PACK_SM_COUNT
section .data
align 4
gpu_sm_count: dd 0                     ; the GPU's SMs (gpu/bm/engine.asm writes it)
%endif
