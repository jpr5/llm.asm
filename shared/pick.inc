; ============================================================================
; pick.inc -- the next token out of the logits: a GENERATE's bias, grammar and
; log-probabilities, and the choice itself. One copy, for the CPU engine
; (01-qwen3-inference/main.asm) and for the GPU engine, whose logits come to
; the host for it (gpu/bm/front.asm): the same request over the same logits has
; the same answer.
;
; All of a request is in its record (pickrec.inc), whose address every function
; takes in rdi. The model is g_ctx's: CTX_VOCAB_SIZE, CTX_SAMPLE_N (the Qwen3.5
; build), the token table, the two end ids. Needs wproto.inc and pickrec.inc.
;
;   pick_fields          a GENERATE's bias and grammar, checked and compiled
;   pick_named           the token with a given text
;   pick_told            what the last token is to a call of a tool, or the notes
;   pick_token           the next token, with both applied
;   pick_logprobs        its LOGPROBS frame
;   pick_lp_prep, pick_lp    ln p of any token
; ============================================================================
%define JG_ERR              1536        ; jgram.asm: the message of a refused schema
%ifdef QWEN35
%define CTX_SCORE_N         CTX_SAMPLE_N    ; ids the engine can generate
%else
%define CTX_SCORE_N         CTX_VOCAB_SIZE
%endif

extern jg_vocab, jg_new, jg_compile, jg_mask, jg_check, jg_accept, jg_maskbuf
extern jg_events, jg_notes, jg_find_token
extern argmax_f32, all_finite, softmax_avx2, log_f64, sample_top_p

%ifdef PICK_FAST                        ; the GPU engine's: the same bytes with fewer passes over the logits
%include "pickfast.inc"
%define PICK_FINITE         pf_finite
%define PICK_ARGMAX         pf_argmax
%define PICK_SAMPLE         pf_sample
%else
%define PICK_FINITE         all_finite
%define PICK_ARGMAX         argmax_f32
%define PICK_SAMPLE         sample_top_p
%endif

section .text
; ----------------------------------------------------------------------------
; uint32 pick_fields(rdi = record, rsi = a GENERATE's payload, rdx = its bytes,
; ecx = the offset after its segments) -> eax = 0 and rdx = the offset after
; its bias and grammar, or a WE_* code and rdx = WE_SCHEMA's message. Sets
; PK_BIAS (into the payload), PK_NBIAS, PK_GRAM.
; ----------------------------------------------------------------------------
pick_fields:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8                      ; 4 pushes + 8 + ret = 48
    mov     r14, rdi
    mov     rbx, rsi
    mov     r12, rdx
    mov     r13d, ecx
    mov     dword [r14 + PK_NBIAS], 0
    mov     qword [r14 + PK_GRAM], 0
    ; BIAS: {u32 n, n x {u32 token id, f32 bias}} after the segments;
    ; |bias| <= 100
    test    dword [rbx], WF_BIAS
    jz      .bias_done
    mov     edi, WE_SEGMENT
    lea     rax, [r13 + 4]
    cmp     rax, r12
    ja      .err
    mov     edx, [rbx + r13]            ; n
    mov     r13, rax
    mov     edi, WE_FIELD
    test    edx, edx
    jz      .err
    cmp     edx, W_MAX_BIAS
    ja      .err
    mov     edi, WE_SEGMENT
    lea     rax, [r13 + rdx*8]
    cmp     rax, r12
    ja      .err
    lea     rsi, [rbx + r13]
    mov     [r14 + PK_BIAS], rsi
    mov     r13, rax
    mov     r9, [rel g_ctx + CTX_VOCAB_SIZE]
    mov     r8d, edx
.bias_lp:
    mov     ecx, [rsi]
    mov     eax, [rsi + 4]
    add     rsi, 8
    mov     edi, WE_TOKEN
    cmp     rcx, r9
    jae     .err
    mov     edi, WE_FIELD
    and     eax, 0x7FFFFFFF             ; NaN and infinity are larger
    cmp     eax, 0x42C80000             ; 100.0f
    ja      .err
    dec     r8d
    jnz     .bias_lp
    mov     [r14 + PK_NBIAS], edx
.bias_done:
    ; GRAMMAR: {u32 kind (1 any JSON object, 2 a JSON Schema, 3 a program for
    ; tools), u32 n, n bytes of it} after the segments and the bias block;
    ; compiled here
    test    dword [rbx], WF_GRAMMAR
    jz      .gram_done
    mov     edi, WE_SEGMENT
    lea     rax, [r13 + 8]
    cmp     rax, r12
    ja      .err
    mov     ecx, [rbx + r13]            ; kind
    mov     edx, [rbx + r13 + 4]        ; n
    mov     edi, WE_FIELD
    cmp     ecx, 1
    jne     .gram_k2
    test    edx, edx                    ; any object: no schema text
    jnz     .err
    jmp     .gram_n
.gram_k2:
    cmp     ecx, 2
    je      .gram_n
    cmp     ecx, 3
    jne     .err
.gram_n:
    mov     edi, WE_SEGMENT
    lea     rsi, [rax + rdx]
    cmp     rsi, r12
    ja      .err
    mov     r13, rsi
    lea     r8, [rbx + rax]
    mov     rdi, r14
    mov     esi, ecx
    xchg    rdx, r8                     ; rdx = the text, r8 = its length
    mov     rcx, r8
    call    pick_grammar
    mov     edi, eax
    test    eax, eax
    jnz     .err
.gram_done:
    mov     rdx, r13
    xor     edi, edi
.err:
    mov     eax, edi
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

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

; ----------------------------------------------------------------------------
; pick_named(rdi = a text, rsi = its bytes) -> rax = the first token that is
; this text, or -1
; ----------------------------------------------------------------------------
pick_named:
    mov     rcx, rdi
    mov     r8, rsi
    lea     rax, [rel g_ctx]
    mov     rdi, [rax + CTX_TOK_OFFS_PTR]
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    mov     rdx, [rax + CTX_VOCAB_SIZE]
    jmp     jg_find_token

; ----------------------------------------------------------------------------
; pick_told(rdi = record, esi = 0: a CALL frame's payload for the token picked
; last, 1: a NOTES frame's) -> rax, rdx = its bytes, 0: there is nothing to say
; ----------------------------------------------------------------------------
pick_told:
    xor     edx, edx
    mov     rdi, [rdi + PK_GRAM]
    test    rdi, rdi
    jz      .r
    test    esi, esi
    jz      jg_events
    jmp     jg_notes
.r: ret

; ----------------------------------------------------------------------------
; uint32 pick_finite(rdi = record): eax = 1 when the logits, over the ids the
; engine can generate, are all finite, else 0 (docs/EXACT.md, "Results that are
; not finite")
; ----------------------------------------------------------------------------
pick_finite:
    mov     rdi, [rdi + PK_LOGITS]
    mov     rsi, [rel g_ctx + CTX_SCORE_N]
    jmp     PICK_FINITE

; ----------------------------------------------------------------------------
; uint64 pick_token(rdi = record) -> rax
; Greedy argmax when PK_TEMP <= 0.0f, else temperature + top-p sampling.
; -1, and no token, when a logit is not finite: checked before the bias and
; before the grammar's mask, whose -inf is legal.
; -2, and no token, when the grammar allows none of the ids the engine can
; generate (its end of text may be one of the others).
; ----------------------------------------------------------------------------
pick_token:
    push    rbx
    mov     rbx, rdi
    call    pick_finite
    test    eax, eax
    jnz     .finite
    mov     rax, -1
    pop     rbx
    ret
.finite:
%ifdef PICK_TEE
    call    pick_tee
%endif
    mov     ecx, [rbx + PK_NBIAS]
    test    ecx, ecx
    jz      .nobias
    mov     rsi, [rbx + PK_BIAS]
    mov     rdi, [rbx + PK_LOGITS]
.bias:
    mov     edx, [rsi]
    vmovss  xmm0, [rdi + rdx*4]
    vaddss  xmm0, xmm0, [rsi + 4]
    vmovss  [rdi + rdx*4], xmm0
    add     rsi, 8
    dec     ecx
    jnz     .bias
.nobias:
    mov     rdi, rbx
    pop     rbx
    cmp     qword [rdi + PK_GRAM], 0
    jne     pick_gram
    vmovss  xmm0, [rdi + PK_TEMP]
    vxorps  xmm1, xmm1, xmm1
    vucomiss xmm0, xmm1
    ja      pick_sample
    mov     rdi, [rdi + PK_LOGITS]
    mov     rsi, [rel g_ctx + CTX_SCORE_N]
    jmp     PICK_ARGMAX
pick_sample:
    vmovss  xmm0, [rdi + PK_TEMP]
    vmovss  xmm1, [rdi + PK_TOPP]
    mov     rsi, [rdi + PK_PROBS]
    lea     rcx, [rdi + PK_RNG]
    mov     rdi, [rdi + PK_LOGITS]
    mov     rdx, [rel g_ctx + CTX_SCORE_N]
    xor     r9, r9                      ; top_k disabled
    jmp     PICK_SAMPLE

%ifdef PICK_TEE
; A test's build (gpu/vfio/choice_test.py): the logits a token is chosen from
; go to file descriptor 9, a file of {u64 rows, rows of f32s from offset 4096}
; that the GPU engine's null family reads (gpu/bm/null/family.asm NULL_LOGITS)
pick_tee:                               ; (rbx = record)
    sub     rsp, 24
    mov     edi, 9
    mov     rsi, rsp
    mov     edx, 8
    xor     r10d, r10d
    mov     eax, 17                     ; pread64
    syscall
    mov     edi, 9
    mov     rsi, [rbx + PK_LOGITS]
    mov     rdx, [rel g_ctx + CTX_VOCAB_SIZE]
    shl     rdx, 2
    mov     r10, [rsp]
    imul    r10, rdx
    add     r10, 4096
    mov     eax, 18                     ; pwrite64
    syscall
    inc     qword [rsp]
    mov     edi, 9
    mov     rsi, rsp
    mov     edx, 8
    xor     r10d, r10d
    mov     eax, 18
    syscall
    add     rsp, 24
    ret
%endif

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

; ----------------------------------------------------------------------------
; void pick_lp_prep(rdi = record): from its logits, over the ids the engine can
; generate: PK_LMAX = the largest logit, PK_LOGZ = ln of its probability
; (softmax_avx2 on a copy in PK_PROBS), so that
; ln p(t) = (logit[t] - PK_LMAX) + PK_LOGZ.
; ----------------------------------------------------------------------------
pick_lp_prep:
    push    rbx                         ; 1 push + ret(8) = 16 -> 16B aligned
    mov     rbx, rdi
%ifdef PICK_FAST
    mov     rdi, [rbx + PK_LOGITS]
    mov     rsi, [rel g_ctx + CTX_SCORE_N]
    call    pf_logz
    jc      .plain
    mov     rcx, [rbx + PK_LOGITS]
    mov     edx, [rcx + rax*4]
    mov     [rbx + PK_LMAX], edx
    jmp     .ln
.plain:
%endif
    mov     rsi, [rbx + PK_LOGITS]
    mov     rdi, [rbx + PK_PROBS]
    mov     rcx, [rel g_ctx + CTX_SCORE_N]
    cld
    rep movsd
    mov     rdi, [rbx + PK_PROBS]
    mov     rsi, [rel g_ctx + CTX_SCORE_N]
    call    softmax_avx2
    mov     rdi, [rbx + PK_LOGITS]
    mov     rsi, [rel g_ctx + CTX_SCORE_N]
    call    argmax_f32
    mov     rcx, [rbx + PK_LOGITS]
    mov     edx, [rcx + rax*4]
    mov     [rbx + PK_LMAX], edx
    mov     rcx, [rbx + PK_PROBS]
    vmovss  xmm0, [rcx + rax*4]
.ln:
    vcvtss2sd xmm0, xmm0, xmm0
    call    log_f64
    vmovsd  [rbx + PK_LOGZ], xmm0
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; double pick_lp(rdi = record, esi = token) -> xmm0 = ln p(token), after
; pick_lp_prep. Clobbers only rax, rsi, xmm0, xmm1.
; ----------------------------------------------------------------------------
pick_lp:
    mov     rax, [rdi + PK_LOGITS]
    mov     esi, esi
    vmovss  xmm0, [rax + rsi*4]
    vcvtss2sd xmm0, xmm0, xmm0
    vmovss  xmm1, [rdi + PK_LMAX]
    vcvtss2sd xmm1, xmm1, xmm1
    vsubsd  xmm0, xmm0, xmm1
    vaddsd  xmm0, xmm0, [rdi + PK_LOGZ]
    ret

; ----------------------------------------------------------------------------
; pick_logprobs(rdi = record, esi = token) -> rax = the LOGPROBS frame (slot 0)
; for the token about to be sent, rdx = its bytes; good until the next call:
; {f64 ln p(token), u32 n, u32 0, n x {u32 id, u32 nbytes, f64 ln p,
; bytes}}, the n = top_n most likely ids in falling order (argmax_f32 with the
; ids already listed masked out, so ties go to the lower id). Over the ids the
; engine can generate, from the logits the token was picked from (after the
; bias, before the temperature). A token text over W_LP_BYTES bytes is sent
; as 0 bytes. Frame: [rsp] = top_n x {u32 id, u32 logit}.
; ----------------------------------------------------------------------------
pick_logprobs:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 168                    ; 6 pushes + 168 + ret(8) = 224 -> 16B aligned
    mov     rbp, rdi
    mov     r12d, esi
    lea     rbx, [rel w_lpb]
    call    pick_lp_prep
    mov     rdi, rbp
    mov     esi, r12d
    call    pick_lp
    vmovsd  [rbx + 8], xmm0
    mov     r13d, [rbp + PK_LP]
    dec     r13d                        ; top_n
    mov     [rbx + 16], r13d
    mov     dword [rbx + 20], 0
    mov     r14d, 24                    ; bytes in w_lpb
    xor     r15d, r15d
%ifdef PICK_FAST
    mov     dword [rsp + 160], 0        ; 1: the frame has all of them already
    test    r13d, r13d
    jz      .top
    mov     rdi, [rbp + PK_LOGITS]
    mov     rsi, [rel g_ctx + CTX_SCORE_N]
    mov     edx, r13d
    mov     rcx, rsp
    call    pf_top
    mov     [rsp + 160], eax
%endif
.top:
    cmp     r15, r13
    jae     .restore
%ifdef PICK_FAST
    mov     eax, [rsp + r15*8]
    cmp     dword [rsp + 160], 0
    jne     .found
%endif
    mov     rdi, [rbp + PK_LOGITS]
    mov     rsi, [rel g_ctx + CTX_SCORE_N]
    call    argmax_f32
.found:
    mov     rcx, [rbp + PK_LOGITS]
    mov     edx, [rcx + rax*4]
    mov     [rsp + r15*8], eax
    mov     [rsp + r15*8 + 4], edx
    lea     r8, [rbx + r14]             ; entry
    mov     [r8], eax
    mov     rcx, [rel g_ctx + CTX_TOK_OFFS_PTR]
    mov     esi, [rcx + rax*4]          ; text offset
    mov     ecx, [rcx + rax*4 + 4]
    xor     edx, edx                    ; text length
    cmp     ecx, esi
    jbe     .text
    mov     edx, ecx
    sub     edx, esi
    cmp     edx, W_LP_BYTES
    jbe     .text
    xor     edx, edx
.text:
    mov     [r8 + 4], edx
    add     rsi, [rel g_ctx + CTX_TOK_BYTES_PTR]
    lea     rdi, [r8 + 16]
    mov     ecx, edx
    cld
    rep movsb
    lea     r14, [r14 + rdx + 16]
    mov     rdi, rbp
    mov     esi, eax
    call    pick_lp                     ; keeps r8
    vmovsd  [r8 + 8], xmm0
    mov     eax, [rsp + r15*8]
    mov     rcx, [rbp + PK_LOGITS]
    mov     dword [rcx + rax*4], 0xFF800000     ; -inf: not picked again
    inc     r15
    jmp     .top
.restore:
    mov     rcx, [rbp + PK_LOGITS]      ; put the logits back, last first
.restore_lp:
    test    r15, r15
    jz      .done
    dec     r15
    mov     eax, [rsp + r15*8]
    mov     edx, [rsp + r15*8 + 4]
    mov     [rcx + rax*4], edx
    jmp     .restore_lp
.done:
    lea     eax, [r14 - 8]
    mov     [rbx], eax
    mov     dword [rbx + 4], W_VERSION | (WT_LOGPROBS << 8)
    mov     rax, rbx
    mov     rdx, r14
    add     rsp, 168
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
align 4
gram_ninf:      dd 0xFF800000           ; -inf: refused ids (pick_gram)

section .bss
alignb 8
w_lpb:          resb 8192               ; a LOGPROBS frame (the CPU engine: a PROMPT's, too)
section .text
