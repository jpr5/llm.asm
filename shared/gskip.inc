; gskip.inc -- past one value of a GGUF file (ple.inc; gpu/vfio/cpuparts.asm); aarch64/gskip.inc is the same
; ple_gskip(rdi cursor, rsi end, edx value type) -> rax = the cursor past one GGUF
; value, or 0 when it would pass end. Leaf; clobbers rcx, rdx, r8-r11.
ple_gskip:
    mov     rax, rdi
    xor     r8d, r8d                    ; array elements left (0: one value)
    mov     r9d, edx
.v:
    cmp     r9d, 8
    jne     .nstr
    lea     rcx, [rax + 8]              ; a string: u64 length, bytes
    cmp     rcx, rsi
    ja      .bad
    mov     r10, [rax]
    mov     r11, rsi
    sub     r11, rcx
    cmp     r10, r11
    ja      .bad
    lea     rax, [rcx + r10]
    jmp     .one
.nstr:
    cmp     r9d, 9
    jne     .num
    test    r8, r8                      ; (no arrays of arrays)
    jnz     .bad
    lea     rcx, [rax + 12]
    cmp     rcx, rsi
    ja      .bad
    mov     r9d, [rax]
    mov     r8, [rax + 4]
    mov     rax, rcx
    test    r8, r8
    jz      .done
    cmp     r9d, 8                      ; strings one by one, numbers at once
    je      .v
    cmp     r9d, 12
    ja      .bad
    lea     r10, [rel ple_gsz]
    movzx   r10d, byte [r10 + r9]
    test    r10d, r10d
    jz      .bad
    mov     r11, rax
    mov     rax, r8
    mul     r10
    jc      .bad
    mov     rcx, rax
    mov     rax, r11
    mov     r11, rsi
    sub     r11, rax
    cmp     rcx, r11
    ja      .bad
    add     rax, rcx
    jmp     .done
.num:
    cmp     r9d, 12
    ja      .bad
    lea     r10, [rel ple_gsz]
    movzx   r10d, byte [r10 + r9]
    test    r10d, r10d
    jz      .bad
    add     rax, r10
    cmp     rax, rsi
    ja      .bad
.one:
    test    r8, r8
    jz      .done
    dec     r8
    jnz     .v
.done:
    ret
.bad:
    xor     eax, eax
    ret

section .rodata
ple_gsz:         db 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 ; GGUF value sizes by type
section .text
