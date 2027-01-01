; gate_find.inc -- a tensor's record by its name, among those of the file that was looked at last: g_gate_rec, [GF_COUNT] of them
; (model_gate.asm; gpu/vfio/cpuparts.asm, whose records are its own)
; gate_find(rdi = a name, rsi = its length) -> rax = its record among those that gate_memory made last, or 0: no tensor has that name.  Leaf
gate_find:
    mov     r9d, esi
    mov     rax, 0xcbf29ce484222325
    mov     r8, 0x100000001b3
.byte:
    test    rsi, rsi
    jz      .look
    movzx   ecx, byte [rdi]
    xor     rax, rcx
    imul    rax, r8
    inc     rdi
    dec     rsi
    jmp     .byte
.look:
    mov     rcx, [rel GF_COUNT]
    lea     rdx, [rel g_gate_rec]
.one:
    test    rcx, rcx
    jz      .none
    cmp     [rdx + GR_HASH], rax
    jne     .next
    cmp     [rdx + GR_NLEN], r9d
    je      .this
.next:
    add     rdx, GR_SIZE
    dec     rcx
    jmp     .one
.this:
    mov     rax, rdx
    ret
.none:
    xor     eax, eax
    ret
