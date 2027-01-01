; jgpick.inc -- the next token under a request's grammar (pick.inc, which includes it; jgmake.inc makes the grammar)
extern jg_mask, jg_check, jg_accept, jg_maskbuf

; ----------------------------------------------------------------------------
; pick_gram (the bias already added): the next token under the request's
; grammar (jgram.asm), as aarch64/main.s does it. Greedy without LOGPROBS:
; the model's own pick when the grammar allows it (the argmax of the masked
; logits is then the same id), else the mask; otherwise the mask first (the
; logits of refused ids -> -inf), then the usual pick. The token is fed to
; the grammar. rax = the token, or -2: the mask is empty, or the grammar refused
; the pick.
; ----------------------------------------------------------------------------
pick_gram:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     rbx, [r12 + PK_GRAM]
    xor     r14d, r14d                  ; sampling
    vmovss  xmm0, [r12 + PK_TEMP]
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    seta    r14b
    mov     eax, [r12 + PK_LP]
    or      eax, r14d
    jnz     .mask
    mov     rdi, [r12 + PK_LOGITS]
    mov     rsi, [rel g_ctx + CTX_SCORE_N]
    call    PICK_ARGMAX
    mov     r13, rax
    mov     rdi, rbx
    mov     esi, r13d
    call    jg_check
    test    eax, eax
    jnz     .accept
.mask:
    call    jg_maskbuf
    mov     r15, rax
    mov     rdi, rbx
    mov     rsi, rax
    call    jg_mask
    mov     rdi, [r12 + PK_LOGITS]      ; refused ids: -inf
    mov     rsi, [rel g_ctx + CTX_SCORE_N]
    xor     ecx, ecx                    ; first id of the word
    xor     r13d, r13d                  ; the ids allowed, all words together
    vbroadcastss ymm0, [rel gram_ninf]
.w: cmp     rcx, rsi
    jae     .pick
    mov     rdx, [r15]
    add     r15, 8
    or      r13, rdx
    not     rdx
    cmp     rdx, -1                     ; 64 refused ids: 8 stores
    jne     .b
    lea     rax, [rcx + 64]
    cmp     rax, rsi
    ja      .b
    lea     rax, [rdi + rcx*4]
%assign i 0
%rep 8
    vmovups [rax + i], ymm0
%assign i i+32
%endrep
    jmp     .wn
.b: test    rdx, rdx
    jz      .wn
    bsf     rax, rdx
    add     rax, rcx
    cmp     rax, rsi
    jae     .wn
    mov     dword [rdi + rax*4], 0xFF800000
    lea     rax, [rdx - 1]
    and     rdx, rax
    jmp     .b
.wn:
    add     rcx, 64
    jmp     .w
.pick:
    test    r13, r13                    ; none: the logits are all -inf
    jz      .none
    test    r14d, r14d
    jnz     .sample
    mov     rdi, [r12 + PK_LOGITS]
    mov     rsi, [rel g_ctx + CTX_SCORE_N]
    call    PICK_ARGMAX
    jmp     .picked
.sample:
    mov     rdi, r12
    call    pick_sample
.picked:
    mov     r13, rax
.accept:
    mov     rdi, rbx
    mov     esi, r13d
    call    jg_accept
    test    eax, eax
    jnz     .none
    mov     rax, r13
.r:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.none:
    mov     rax, -2
    jmp     .r

section .rodata
align 4
gram_ninf:      dd 0xFF800000           ; -inf: refused ids
section .text
