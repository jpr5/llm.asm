; ============================================================================
; gpu/bm/null/family.asm -- a GPU family with no GPU behind it, for testing
; the GPU image off a GPU (QEMU): every layer but the GPU runs for real
; (platform, NIC, HTTP API, the engine's GGUF parse, tokenizer, graph set-up
; and request loop). "Device memory" is host memory, DMA is a copy, and
; kernel launches do nothing, so the numbers the engine reads back are
; zeros and the text it produces is meaningless: what this checks is that
; every path around the GPU works.
; ============================================================================
bits 64
default rel
%include "family.inc"

%ifndef NULL_VRAM_BYTES
%define NULL_VRAM_BYTES (1536 << 20)    ; what GF_VRAM_FREE reports: the engine
%endif                                  ; sizes its KV cache from it

extern plat_alloc, kputs
global gpu_family_null

section .text
null_preload:
    xor eax,eax
    ret
null_boot:
    sub rsp,8
    lea rdi,[k_boot]
    call kputs
    add rsp,8
    xor eax,eax
    ret
; (bytes, flags) -> host memory, zeroed
null_alloc:
    sub rsp,8
    call plat_alloc
    add rsp,8
    ret
; (dst, src, bytes) -> 1
null_dma_copy:
    mov rcx,rdx
    rep movsb
    mov eax,1
    ret
null_submit:
    ret
null_wait:
    mov eax,1
    ret
null_fill_qmd:
    ret
null_vram_free:
    mov rax,NULL_VRAM_BYTES
    ret

section .rodata
align 8
gpu_family_null:
    dq k_family, k_isa, null_preload, null_boot
    dq null_alloc, null_dma_copy, null_submit, null_wait, null_fill_qmd, null_vram_free
k_family:   db "null", 0
k_isa:      db "none", 0
k_boot:     db "gpu: null family: no GPU, kernel launches do nothing (a test image)", 10, 0
