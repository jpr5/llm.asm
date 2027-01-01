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
%ifdef QWEN35
%define CTX_SCORE_N         CTX_SAMPLE_N    ; ids the engine can generate
%else
%define CTX_SCORE_N         CTX_VOCAB_SIZE
%endif

extern jg_find_token
%if STRUCTURED
extern jg_events, jg_notes
%endif
extern argmax_f32, result_ok, result_differs, softmax_avx2, log_f64, sample_top_p

%ifdef PICK_FAST                        ; the GPU engine's: the same bytes with fewer passes over the logits
%include "pickfast.inc"
%define PICK_FINITE         pf_ok
%define PICK_ARGMAX         pf_argmax
%define PICK_SAMPLE         pf_sample
%else
%define PICK_FINITE         result_ok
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

%if STRUCTURED
%include "jgmake.inc"                    ; pick_grammar
%else
%include "jgnone.inc"
%endif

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
%if STRUCTURED
    mov     rdi, [rdi + PK_GRAM]
    test    rdi, rdi
    jz      .r
    test    esi, esi
    jz      jg_events
    jmp     jg_notes
%endif
.r: ret

; ----------------------------------------------------------------------------
; uint32 pick_finite(rdi = record): eax = 1 when the logits, over the ids the
; engine can generate, are all finite and not all one number, else 0 (docs/EXACT.md, "Results that are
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
%if STRUCTURED
    cmp     qword [rdi + PK_GRAM], 0
    jne     pick_gram
%endif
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

%if STRUCTURED
%include "jgpick.inc"                    ; pick_gram
%endif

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

section .bss
alignb 8
w_lpb:          resb 8192               ; a LOGPROBS frame (the CPU engine: a PROMPT's, too)
section .text
