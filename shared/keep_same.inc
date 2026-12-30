; ============================================================================
; shared/keep_same.inc -- how much of a kept prompt a new one begins with, for the CPU engine (keep.inc) and the
; op runtime of the GPUs (gpu/bm/runtime/ops/prefix.inc).  What each makes of the number is its own.
; ============================================================================

; kp_same(rsi = whose the new prompt is, rdi = whose the kept one is, W_OWNER bytes each, r8 = the kept ids, r9 = the
; new ones, rdx = how many to look at) -> rax: so many are the same from the first one on; -1: another owner's.
; Whose it is comes first, and all of it is looked at wherever it differs.  Leaf; clobbers rcx, r10
kp_same:
    xor     ecx, ecx
    xor     eax, eax
.who:
    mov     r10, [rsi + rcx*8]
    xor     r10, [rdi + rcx*8]
    or      rax, r10
    inc     ecx
    cmp     ecx, W_OWNER / 8
    jb      .who
    test    rax, rax
    jnz     .other
.same:
    cmp     rax, rdx
    jae     .ret
    mov     ecx, [r9 + rax*4]
    cmp     ecx, [r8 + rax*4]
    jne     .ret
    inc     rax
    jmp     .same
.other:
    or      rax, -1
.ret:
    ret
