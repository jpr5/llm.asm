; jgmake.inc -- a request's grammar for its choice of tokens (pick.inc, which includes it; jgpick.inc is the choice): the grammar block of
; a GENERATE, compiled by jgram.asm. Without the module (STRUCTURED=0) jgnone.inc is in its place.
%define JG_ERR              1536        ; jgram.asm: the message of a refused schema
extern jg_vocab, jg_new, jg_compile

; ----------------------------------------------------------------------------
; uint32 pick_grammar(rdi = record, esi = kind, rdx = schema text, rcx = its
; bytes) -> eax = 0 with PK_GRAM set, WE_SCHEMA with rdx = the message (in the
; arena), or WE_NOMEM. The arena is made the first time and kept in PK_ARENA;
; jgram.asm's vocabulary tables are made with the first grammar of the process.
; ----------------------------------------------------------------------------
pick_grammar:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 88
    mov     rbx, rdi
    mov     r12d, esi
    mov     r13, rdx
    mov     r14, rcx
    lea     rcx, [rel g_ctx]            ; the vocabulary descriptor
    mov     rax, [rcx + CTX_TOK_OFFS_PTR]
    mov     [rsp], rax
    mov     rax, [rcx + CTX_TOK_BYTES_PTR]
    mov     [rsp + 8], rax
    mov     rax, [rcx + CTX_VOCAB_SIZE]
    mov     [rsp + 16], rax
    mov     rax, [rcx + CTX_SCORE_N]
    mov     [rsp + 24], rax
    mov     rax, [rcx + CTX_EOS_1]
    mov     [rsp + 32], rax
    mov     [rsp + 48], rax             ; no more excluded ids: eos1 again
    mov     [rsp + 56], rax
    mov     [rsp + 64], rax
    mov     [rsp + 72], rax
    mov     rax, [rcx + CTX_EOS_2]
    mov     [rsp + 40], rax
    mov     rdi, rsp
    call    jg_vocab
    test    rax, rax
    js      .nomem
    mov     rax, [rbx + PK_ARENA]
    test    rax, rax
    jnz     .have
    call    jg_new
    test    rax, rax
    jz      .nomem
    mov     [rbx + PK_ARENA], rax
.have:
    mov     rdi, rax
    mov     esi, r12d
    mov     rdx, r13
    mov     rcx, r14
    call    jg_compile
    mov     rdx, [rbx + PK_ARENA]
    test    rax, rax
    js      .refused
    mov     [rbx + PK_GRAM], rdx
    xor     eax, eax
    jmp     .ret
.refused:
    add     rdx, JG_ERR
    mov     eax, WE_SCHEMA
    jmp     .ret
.nomem:
    mov     eax, WE_NOMEM
.ret:
    add     rsp, 88
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
