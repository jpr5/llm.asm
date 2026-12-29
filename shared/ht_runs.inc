; ht_runs.inc: in transformer.asm, and in gguf.asm (which GPU images link without it)
; ht_runs(rdi = a u32 of a hash table's first slot, ecx = slots, edx = bytes of a slot,
; r8d = that u32 in a free slot) -> eax = 0, or 1: no slot is free, or more than
; HT_MAX_RUN in a row are in use (linear probing: a search for something absent
; reads them all). Leaf; clobbers rcx, rdi, r9, r10.
ht_runs:
    xor     r9d, r9d                    ; in use, up to here
    mov     r10d, -1                    ; before the first free one: the last run goes on there
.s:
    cmp     [rdi], r8d
    je      .free
    inc     r9d
    cmp     r9d, HT_MAX_RUN
    ja      .long
    jmp     .next
.free:
    cmp     r10d, -1
    cmove   r10d, r9d
    xor     r9d, r9d
.next:
    add     rdi, rdx
    dec     ecx
    jnz     .s
    cmp     r10d, -1
    je      .long
    add     r9d, r10d
    cmp     r9d, HT_MAX_RUN
    ja      .long
    xor     eax, eax
    ret
.long:
    mov     eax, 1
    ret
