; scores.inc -- (main) what an engine has for the requests that ask for a model's numbers and not for text: SCORE, the log-probabilities of
; given texts (/v1/decide, /v1/rerank), and POINT, the vectors at given tokens (/v1/embeddings, /v1/systemone); alone, and in a slot beside others.
; In pieces that lie where main has them: SC_PART says which.  SCORING=0: scoresnone.inc is there in their place.  aarch64/scores.inc is the same.
%if SCORING == 0
%include "scoresnone.inc"
%elif SC_PART == 1
%define SC_UNKNOWN "unknown frame type"
; uint32 rs_check(uint64 n_tokens in rdi) -> eax = 0, or the WE_* code that
; refuses the SCORE in w_marks / the prompt buffer (sets rs_plen)
rs_check:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret(8) = 64 -> 16B aligned
    mov     r12, rdi
    lea     rbp, [rel g_ctx]
    mov     r14, [rbp + CTX_BUF_PROMPT]
    lea     r8, [rel w_marks]
    mov     r9d, [rel w_nmarks]

    ; ---- validation: GROUP (CAND+) (GROUP (CAND+))* ----
    mov     eax, WE_SEGMENT
    cmp     r9, 2
    jb      .ret
    cmp     dword [r8], SEG_GROUP
    jne     .ret
    mov     r10d, [r8 + 4]              ; prefix length
    mov     [rel rs_plen], r10
    xor     ebx, ebx
    xor     r11d, r11d                  ; prefix + the group's own tokens
.v:
    cmp     rbx, r9
    jae     .v_done
    mov     ecx, [r8 + rbx*8]           ; kind
    mov     esi, [r8 + rbx*8 + 4]       ; first token
    mov     rdx, r12                    ; end of its tokens
    lea     rdi, [rbx + 1]
    cmp     rdi, r9
    jae     .v_end
    mov     edx, [r8 + rbx*8 + 12]
.v_end:
    mov     r15, rdx
    sub     r15, rsi                    ; token count
    cmp     ecx, SEG_GROUP
    jne     .v_cand
    mov     eax, WE_SEGMENT
    cmp     rdi, r9                     ; a group needs a candidate
    jae     .ret
    cmp     dword [r8 + rbx*8 + 8], SEG_CAND
    jne     .ret
    lea     r11, [r10 + r15]
    test    r15, r15
    jnz     .v_group_ok
    test    rbx, rbx                    ; only the first group may add nothing
    jnz     .ret
.v_group_ok:
    mov     eax, WE_EMPTY
    test    r11, r11
    jz      .ret
    mov     eax, WE_PROMPT_LEN
    cmp     r11, [rbp + CTX_MAX_SEQ]
    ja      .ret
    jmp     .v_next
.v_cand:
    mov     eax, WE_EMPTY
    test    r15, r15
    jz      .ret
    mov     eax, WE_PROMPT_LEN          ; all but its last token are fed
    lea     rcx, [r11 + r15 - 1]
    cmp     rcx, [rbp + CTX_MAX_SEQ]
    ja      .ret
    mov     eax, WE_TOKEN               ; ids the engine can generate
    mov     rcx, [rbp + CTX_SCORE_N]
.v_tok:
    cmp     rsi, rdx
    jae     .v_next
    mov     edi, [r14 + rsi*4]
    cmp     rdi, rcx
    jae     .ret
    inc     rsi
    jmp     .v_tok
.v_next:
    inc     rbx
    jmp     .v
.v_done:
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; uint32 rp_check(uint64 n_tokens in rdi) -> eax = 0, or the WE_* code that
; refuses the POINT in w_marks / the prompt buffer (sets rs_plen)
rp_check:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret(8) = 64 -> 16B aligned
    mov     r12, rdi
    lea     rbp, [rel g_ctx]
    mov     r14, [rbp + CTX_BUF_PROMPT]
    lea     r8, [rel w_marks]
    mov     r9d, [rel w_nmarks]

    mov     eax, WE_FIELD               ; a HIDDEN frame must fit
    mov     rcx, [rbp + CTX_DIM]
    lea     rcx, [rcx*4 + 16]
    cmp     rcx, W_MAX_PAYLOAD
    ja      .ret
    mov     eax, WE_SEGMENT
    cmp     r9, 2
    jb      .ret
    cmp     dword [r8], SEG_GROUP
    jne     .ret
    mov     r10d, [r8 + 4]              ; prefix length
    mov     [rel rs_plen], r10
    mov     eax, WE_PROMPT_LEN          ; the prefix leaves room for a token
    cmp     r10, [rbp + CTX_MAX_SEQ]
    jae     .ret
    xor     ebx, ebx
    mov     r11, r10                    ; token offset of the marker before
    mov     r13, r10                    ; token offset of the group
    mov     edx, SEG_MARK               ; kind of the marker before
.v:
    cmp     rbx, r9
    jae     .v_done
    mov     ecx, [r8 + rbx*8]           ; kind
    mov     esi, [r8 + rbx*8 + 4]       ; token offset
    mov     eax, WE_SEGMENT
    cmp     ecx, SEG_GROUP
    jne     .v_mark
    cmp     edx, SEG_MARK               ; the group before ended with a MARK
    jne     .ret
    cmp     rsi, r11                    ; and has no token after it
    jne     .ret
    mov     r13, rsi
    jmp     .v_next
.v_mark:
    cmp     rsi, r11                    ; a MARK reports a token of its own
    jbe     .ret
    mov     eax, WE_PROMPT_LEN          ; prefix + the group's tokens fit
    mov     rdi, rsi
    sub     rdi, r13
    add     rdi, r10
    cmp     rdi, [rbp + CTX_MAX_SEQ]
    ja      .ret
.v_next:
    mov     r11, rsi
    mov     edx, ecx
    inc     rbx
    jmp     .v
.v_done:
    mov     eax, WE_SEGMENT
    cmp     edx, SEG_MARK
    jne     .ret
    cmp     r11, r12                    ; no token after the last MARK
    jne     .ret
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; uint64 run_score(uint64 n_tokens in rdi) -> eax = 0 (ran, DONE fields
; stored) or a WE_* code (nothing ran).
; SCORE: one forward pass per prompt token, no generation. The prompt buffer
; holds the shared prefix, then per group its own prompt tokens and its
; candidates' tokens; w_marks says where each starts. Per candidate the
; log-probabilities of its tokens are summed; a candidate of one token costs
; no pass of its own. Always starts at KV position 0 and leaves it there.
; Same arithmetic, in the same order, as aarch64/main.s.
; rbx = mark index, rbp = g_ctx, r12 = n_tokens, r13 = pos, r14 = prompt
; buffer, r15 = token index
; ----------------------------------------------------------------------------
run_score:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret(8) = 64 -> 16B aligned
    mov     r12, rdi
    lea     rbp, [rel g_ctx]
    mov     r14, [rbp + CTX_BUF_PROMPT]
    lea     r8, [rel w_marks]
    mov     r9d, [rel w_nmarks]

    mov     rdi, r12
    call    rs_check
    test    eax, eax
    jnz     .ret
.v_done:
    call    rs_snap_map
    test    eax, eax
    jnz     .ret
    mov     edi, 1                      ; every token is a prompt's
    call    q8_prompt
    call    sys_clock_ns
    mov     [rel tm_prefill_start], rax
    mov     [rel tm_prefill_end], rax
    mov     [rel tm_decode_start], rax
    mov     qword [rel w_n_prompt], 0
    mov     qword [rel w_n_gen], 0
    mov     dword [rel rs_gidx], -1

    ; ---- shared prefix; logits only if the first group adds nothing ----
    lea     r8, [rel w_marks]
    mov     eax, [r8 + 4]
    cmp     eax, [r8 + 12]
    sete    al
    movzx   eax, al
    mov     [rel rs_g0e], eax
    xor     r15d, r15d
.pfx:
    cmp     r15, [rel rs_plen]
    jae     .pfx_done
    mov     rax, [rel rs_plen]
    sub     rax, r15
    sub     rax, 1
    cmp     rax, 2
    jb      .pfx_one
    cmp     rax, PREFILL_SLICE
    jbe     .pfx_one_n
    mov     eax, PREFILL_SLICE
.pfx_one_n:
    lea     rdi, [r14 + r15*4]
    mov     rsi, rax
    mov     rdx, r15
    call    rs_chunk
    test    eax, eax
    jnz     .cancel
    add     r15, rdx
    jmp     .pfx
.pfx_one:
    lea     rax, [r15 + 1]
    xor     edx, edx
    cmp     rax, [rel rs_plen]
    sete    dl
    and     edx, [rel rs_g0e]
    mov     edi, [r14 + r15*4]
    mov     rsi, r15
    call    rs_forward
    test    eax, eax
    jnz     .cancel
    inc     r15
    jmp     .pfx
.pfx_done:
    call    sys_clock_ns
    mov     [rel tm_prefill_end], rax
    mov     [rel tm_decode_start], rax
    xor     edi, edi
    xor     esi, esi
    call    rs_state_copy

    xor     ebx, ebx
.m:
    cmp     ebx, [rel w_nmarks]
    jae     .finish_ok
    lea     r8, [rel w_marks]
    mov     ecx, [r8 + rbx*8]           ; kind
    mov     r15d, [r8 + rbx*8 + 4]      ; first token
    mov     rdx, r12
    lea     rax, [rbx + 1]
    cmp     eax, [rel w_nmarks]
    jae     .m_end
    mov     edx, [r8 + rbx*8 + 12]
.m_end:
    mov     [rel rs_end], rdx
    cmp     ecx, SEG_GROUP
    jne     .cand

    ; ---- group: back to the end of the prefix, then its own tokens ----
    inc     dword [rel rs_gidx]
    mov     dword [rel rs_cidx], 0
    cmp     dword [rel rs_gidx], 0
    je      .g_tok
    xor     edi, edi
    mov     esi, 1
    call    rs_state_copy
.g_tok:
    mov     r13, [rel rs_plen]
.g_lp:
    cmp     r15, [rel rs_end]
    jae     .g_done
    mov     rax, [rel rs_end]
    sub     rax, r15
    sub     rax, 1
    cmp     rax, 2
    jb      .g_one
    cmp     rax, PREFILL_SLICE
    jbe     .g_one_n
    mov     eax, PREFILL_SLICE
.g_one_n:
    lea     rdi, [r14 + r15*4]
    mov     rsi, rax
    mov     rdx, r13
    call    rs_chunk
    test    eax, eax
    jnz     .cancel
    add     r15, rdx
    add     r13, rdx
    jmp     .g_lp
.g_one:
    lea     rax, [r15 + 1]
    xor     edx, edx
    cmp     rax, [rel rs_end]
    sete    dl
    mov     edi, [r14 + r15*4]
    mov     rsi, r13
    call    rs_forward
    test    eax, eax
    jnz     .cancel
    inc     r15
    inc     r13
    jmp     .g_lp
.g_done:
    mov     [rel rs_gpos], r13
    call    logits_ok
    test    eax, eax
    jz      .not_finite
    call    rs_prep
    ; first token of every candidate of the group, from these logits
    lea     r15, [rbx + 1]
    mov     dword [rel rs_multi], 0     ; candidates of more than one token
.g_first:
    cmp     r15d, [rel w_nmarks]
    jae     .g_first_done
    lea     r8, [rel w_marks]
    cmp     dword [r8 + r15*8], SEG_CAND
    jne     .g_first_done
    mov     esi, [r8 + r15*8 + 4]
    mov     rdx, r12
    lea     rax, [r15 + 1]
    cmp     eax, [rel w_nmarks]
    jae     .g_first_end
    mov     edx, [r8 + r15*8 + 12]
.g_first_end:
    sub     rdx, rsi
    cmp     rdx, 1
    jbe     .g_first_one
    inc     dword [rel rs_multi]
.g_first_one:
    mov     edi, [r14 + rsi*4]
    call    rs_lp
    lea     rax, [rel w_lps]
    vmovsd  [rax + r15*8], xmm0
    inc     r15
    jmp     .g_first
.g_first_done:
    cmp     dword [rel rs_multi], 0
    je      .m_next
    mov     edi, 1
    xor     esi, esi
    call    rs_state_copy
    jmp     .m_next

    ; ---- candidate: its further tokens, one pass each ----
.cand:
    mov     rax, [rel rs_end]
    sub     rax, r15
    cmp     rax, 1
    jbe     .send
    mov     edi, 1
    mov     esi, 1
    call    rs_state_copy
    mov     r13, [rel rs_gpos]
.c_lp:
    lea     rax, [r15 + 1]
    cmp     rax, [rel rs_end]           ; the last token is not fed
    jae     .send
    mov     edi, [r14 + r15*4]
    mov     rsi, r13
    mov     edx, 1
    call    rs_forward
    test    eax, eax
    jnz     .cancel
    inc     r13
    call    logits_ok
    test    eax, eax
    jz      .not_finite
    call    rs_prep
    inc     r15
    mov     edi, [r14 + r15*4]
    call    rs_lp
    lea     rax, [rel w_lps]
    vmovsd  xmm1, [rax + rbx*8]
    vaddsd  xmm1, xmm1, xmm0
    vmovsd  [rax + rbx*8], xmm1
    jmp     .c_lp
.send:
    ; SCORED {u32 group, u32 candidate, u32 n_tokens, u32 first token, f64 log-probability}
    lea     r8, [rel w_marks]
    mov     esi, [r8 + rbx*8 + 4]
    lea     rcx, [rel w_tx]
    mov     eax, [rel rs_gidx]
    mov     [rcx + 8], eax
    mov     eax, [rel rs_cidx]
    mov     [rcx + 12], eax
    inc     dword [rel rs_cidx]
    mov     rax, [rel rs_end]
    sub     rax, rsi
    mov     [rcx + 16], eax
    mov     eax, [r14 + rsi*4]
    mov     [rcx + 20], eax
    lea     rax, [rel w_lps]
    mov     rax, [rax + rbx*8]
    mov     [rcx + 24], rax
    mov     edi, WT_SCORED
    mov     esi, 24
    call    w_send_tx
    inc     qword [rel w_n_gen]
.m_next:
    inc     rbx
    jmp     .m

.not_finite:                            ; ERROR in place of DONE
    mov     dword [rel w_stop], WS_NOT_FINITE
    jmp     .finish
.cancel:                                ; w_stop is set
    or      dword [rel w_flags], WD_KV_DISCARDED
    jmp     .finish
.finish_ok:
    mov     dword [rel w_stop], WS_SCORED
.finish:
    xor     edi, edi
    call    q8_prompt
    call    sys_clock_ns
    mov     [rel tm_decode_end], rax
    mov     qword [rel w_pos], 0
    mov     qword [rel g_chat_pos], 0
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret


; ----------------------------------------------------------------------------
; uint64 run_point(uint64 n_tokens in rdi) -> eax = 0 (ran, DONE fields
; stored) or a WE_* code (nothing ran).
; POINT: the shared prefix once from KV position 0, then per GROUP its
; tokens after the prefix; after every token that a MARK follows, the
; final-norm hidden vector goes out in a HIDDEN frame. No LM head, no logits.
; Marks: GROUP (MARK+) (GROUP (MARK+))*; every MARK has at least one token
; since the marker before it, and a group's last token carries a MARK.
; Same checks and passes, in the same order, as aarch64/main.s.
; rbx = mark index, rbp = g_ctx, r12 = n_tokens, r13 = pos, r14 = prompt
; buffer, r15 = token index
; ----------------------------------------------------------------------------
run_point:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret(8) = 64 -> 16B aligned
    mov     r12, rdi
    lea     rbp, [rel g_ctx]
    mov     r14, [rbp + CTX_BUF_PROMPT]
    lea     r8, [rel w_marks]
    mov     r9d, [rel w_nmarks]

    mov     rdi, r12
    call    rp_check
    test    eax, eax
    jnz     .ret
    call    rs_snap_map
    test    eax, eax
    jnz     .ret
    mov     edi, 1                      ; every token is a prompt's
    call    q8_prompt
    call    sys_clock_ns
    mov     [rel tm_prefill_start], rax
    mov     [rel tm_prefill_end], rax
    mov     [rel tm_decode_start], rax
    mov     qword [rel w_n_prompt], 0
    mov     qword [rel w_n_gen], 0
    mov     dword [rel rs_gidx], -1

    xor     r15d, r15d                  ; ---- shared prefix ----
.pfx:
    cmp     r15, [rel rs_plen]
    jae     .pfx_done
    mov     rax, [rel rs_plen]
    sub     rax, r15
    sub     rax, 1
    cmp     rax, 2
    jb      .pfx_one
    cmp     rax, PREFILL_SLICE
    jbe     .pfx_one_n
    mov     eax, PREFILL_SLICE
.pfx_one_n:
    lea     rdi, [r14 + r15*4]
    mov     rsi, rax
    mov     rdx, r15
    call    rs_chunk
    test    eax, eax
    jnz     .cancel
    add     r15, rdx
    jmp     .pfx
.pfx_one:
    mov     edi, [r14 + r15*4]
    mov     rsi, r15
    xor     edx, edx
    call    rs_forward
    test    eax, eax
    jnz     .cancel
    inc     r15
    jmp     .pfx
.pfx_done:
    call    sys_clock_ns
    mov     [rel tm_prefill_end], rax
    mov     [rel tm_decode_start], rax
    xor     edi, edi
    xor     esi, esi
    call    rs_state_copy

    xor     ebx, ebx
.m:
    cmp     ebx, [rel w_nmarks]
    jae     .finish_ok
    lea     r8, [rel w_marks]
    mov     ecx, [r8 + rbx*8]           ; kind
    mov     eax, [r8 + rbx*8 + 4]       ; token offset
    mov     [rel rs_end], rax
    cmp     ecx, SEG_GROUP
    jne     .mark
    ; ---- group: back to the end of the prefix ----
    inc     dword [rel rs_gidx]
    mov     dword [rel rs_cidx], 0
    cmp     dword [rel rs_gidx], 0
    je      .g_first
    xor     edi, edi
    mov     esi, 1
    call    rs_state_copy
.g_first:
    mov     r13, [rel rs_plen]
    mov     r15, [rel rs_end]
    jmp     .m_next
    ; ---- mark: the tokens up to it; the last one through the final norm ----
.mark:
    cmp     r15, [rel rs_end]
    jae     .send
    mov     rax, [rel rs_end]
    sub     rax, r15
    sub     rax, 1
    cmp     rax, 2
    jb      .mark_one
    cmp     rax, PREFILL_SLICE
    jbe     .mark_one_n
    mov     eax, PREFILL_SLICE
.mark_one_n:
    lea     rdi, [r14 + r15*4]
    mov     rsi, rax
    mov     rdx, r13
    call    rs_chunk
    test    eax, eax
    jnz     .cancel
    add     r15, rdx
    add     r13, rdx
    jmp     .mark
.mark_one:
    lea     rax, [r15 + 1]
    xor     edx, edx
    cmp     rax, [rel rs_end]
    sete    dl
    shl     edx, 1
    mov     edi, [r14 + r15*4]
    mov     rsi, r13
    call    rs_forward
    test    eax, eax
    jnz     .cancel
    inc     r15
    inc     r13
    jmp     .mark
.send:
    call    hidden_ok
    test    eax, eax
    jz      .not_finite
    ; HIDDEN {u32 group, u32 mark, u32 dim, u32 position, dim x f32}
    lea     rsi, [rel w_tx]
    mov     rcx, [rbp + CTX_DIM]
    lea     eax, [rcx*4 + 16]
    mov     [rsi], eax
    mov     eax, [rel w_tag]
    shl     eax, 16
    or      eax, W_VERSION | (WT_HIDDEN << 8)
    mov     [rsi + 4], eax
    mov     eax, [rel rs_gidx]
    mov     [rsi + 8], eax
    mov     eax, [rel rs_cidx]
    mov     [rsi + 12], eax
    inc     dword [rel rs_cidx]
    mov     [rsi + 16], ecx
    lea     rax, [r13 - 1]
    mov     [rsi + 20], eax
    mov     edi, 1
    mov     edx, 24
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    mov     edi, 1
    mov     rsi, [rbp + CTX_BUF_X]
    mov     rdx, [rbp + CTX_DIM]
    shl     rdx, 2
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    inc     qword [rel w_n_gen]
.m_next:
    inc     ebx
    jmp     .m

.not_finite:                            ; ERROR in place of DONE
    mov     dword [rel w_stop], WS_NOT_FINITE
    jmp     .finish
.cancel:                                ; w_stop is set
    or      dword [rel w_flags], WD_KV_DISCARDED
    jmp     .finish
.finish_ok:
    mov     dword [rel w_stop], WS_POINTED
.finish:
    xor     edi, edi
    call    q8_prompt
    call    sys_clock_ns
    mov     [rel tm_decode_end], rax
    mov     qword [rel w_pos], 0
    mov     qword [rel g_chat_pos], 0
    xor     eax, eax
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; uint64 rs_forward(token in edi, pos in rsi, compute_logits in edx) -> eax = 1
; when a CANCEL (or the end of stdin) arrived instead; counts the pass.
; uint64 rs_chunk(tokens in rdi, n in rsi, pos in rdx) -> eax = 0 and rdx = n
; (fed through transformer_prefill: the batched prompt path, the same bytes
; as one token at a time), or eax = the cancel code (nothing fed)
rs_chunk:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret(8) = 32 -> 16B aligned
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    call    w_poll_cancel
    test    eax, eax
    jnz     .out
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r13
    call    transformer_prefill
    add     [rel w_n_prompt], r12
    mov     rdx, r12
    xor     eax, eax
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

rs_forward:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret(8) = 32 -> 16B aligned
    mov     ebx, edi
    mov     r12, rsi
    mov     r13d, edx
    call    w_poll_cancel
    test    eax, eax
    jnz     .out
    mov     edi, ebx
    mov     rsi, r12
    mov     edx, r13d
    call    transformer_forward
    inc     qword [rel w_n_prompt]
    xor     eax, eax
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret
%elif SC_PART == 2
; int rs_snap_map(void) -> 0, or WE_NOMEM: room for two copies of the state that
; the model keeps outside the KV cache (shared/state.inc), once.
rs_snap_map:
    sub     rsp, 8
    cmp     qword [rel rs_snapb], 0
    jne     .ok
    call    fm_can                      ; (a family whose state nobody has described: refused)
    test    eax, FM_GOES_ON
    mov     eax, WE_TYPE
    jz      .no
    call    state_bytes
    test    rax, rax
    jz      .ok                         ; none
    js      .oom
    mov     [rel rs_snapb], rax
    mov     edi, [rel w_nslots]         ; two for each slot
    add     rdi, rdi
    imul    rdi, rax
    call    sys_mmap_anon
    test    rax, rax
    js      .oom_map
    mov     [rel w_snap], rax
.ok:
    xor     eax, eax
    add     rsp, 8
    ret
.oom_map:
    mov     qword [rel rs_snapb], 0
.oom:
    mov     eax, WE_NOMEM
.no:
    add     rsp, 8
    ret

; void rs_state_copy(slot in edi, restore in esi): that state to (0) or from (1)
; copy `slot` (0 or 1) of w_snap, of slot w_tag's two. Nothing to do for a model without any.
rs_state_copy:
    cmp     qword [rel rs_snapb], 0
    je      .out
    mov     eax, [rel w_tag]
    lea     edi, [rdi + rax*2]
    imul    rdi, [rel rs_snapb]
    add     rdi, [rel w_snap]
    jmp     state_copy
.out:
    ret
%elif SC_PART == 3
; void ws_dbegin(edi slot, rsi prompt tokens): the SCORE or POINT of w_mode
; and w_marks (checked; its tokens in the slot's prompt buffer) becomes the
; slot's request. Its first run is the shared prefix from KV position 0;
; that run's last pass gives logits when the first group of a SCORE adds no
; tokens (as run_score).
ws_dbegin:
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret = 32
    mov     r12d, edi
    mov     r13, rsi
    KEPT_SLOT_OTHER                 ; its passes write over what is kept
%if LR_ON
    call    kp_long
%endif
    mov     r12d, ebx
    mov     edi, ebx
    call    ws_slot_ptr
    mov     rbx, rax
    mov     ecx, [rel w_nmarks]         ; the markers, out of w_marks (2 or more)
    mov     [rbx + SL_NMARKS], ecx
    mov     eax, r12d
    imul    eax, eax, WS_MARKS_SZ
    lea     rdi, [rel sl_marks]
    add     rdi, rax
    lea     rsi, [rel w_marks]
    cld
    rep movsq
    mov     eax, [rel w_mode]
    mov     [rbx + SL_MODE], eax
    lea     r8, [rel w_marks]
    mov     ecx, [r8 + 4]               ; prefix length
    mov     [rbx + SL_PFX], rcx
    mov     [rbx + SL_TEND], rcx
    xor     edx, edx
    mov     [rbx + SL_TI], rdx
    mov     [rbx + SL_RS], rdx
    cmp     ecx, [r8 + 12]              ; SCORE whose first group adds nothing:
    sete    dl                          ; logits at the prefix's last pass
    cmp     eax, 1
    je      .out
    xor     edx, edx
.out:
    mov     [rbx + SL_OUT], edx
    mov     dword [rbx + SL_PHASE], WD_PFX
    mov     dword [rbx + SL_GIDX], -1
    xor     eax, eax
    mov     [rbx + SL_CIDX], eax
    mov     [rbx + SL_FLAGS], eax
    mov     [rbx + SL_MI], rax
    mov     [rbx + SL_GPOS], rax
    mov     [rbx + SL_DONEP], rax
    mov     [rbx + SL_POS], rax
    mov     [rbx + SL_NGEN], rax
    mov     [rbx + SL_HW], rax
    mov     [rbx + SL_NPROMPT], r13
    mov     [rbx + SL_NALL], r13
    call    sys_clock_ns
    mov     [rbx + SL_T0], rax
    mov     [rbx + SL_T1], rax
    mov     dword [rbx + SL_STATE], 3
    inc     dword [rel w_active]
    mov     rax, [rel ws_prompt0]       ; slot 0's prompt buffer back
    lea     rcx, [rel g_ctx]
    mov     [rcx + CTX_BUF_PROMPT], rax
    pop     r13
    pop     r12
    pop     rbx
    ret

; eax = 1 when the run of slot edi (its KV table in g_ctx) is done, the
; output of its last pass in g_ctx; 0 after one chunk of it. As a slot's
; prompt in ws_step: the run's tokens but the last in chunks of up to WS_PF
; while there are two or more of them, the rest one pass each (SL_OUT at
; the last).
wd_feed:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes + ret = 48
    call    ws_slot_ptr
    mov     rbx, rax
    mov     r15, [rbx + SL_PROMPT]
.lp:
    mov     r12, [rbx + SL_TI]
    mov     r13, [rbx + SL_TEND]
    cmp     r12, r13
    jae     .done
    mov     r14, r13
    sub     r14, r12
    sub     r14, 1                      ; all but the last
    cmp     r14, 2
    jb      .one
    call    transformer_q4kf_ok         ; (fast mode: the last token of a piece has other arithmetic, so
    test    eax, eax                    ; its pieces are those that it has alone)
    jz      .any
    mov     eax, PREFILL_SLICE
    cmp     r14, rax
    cmova   r14, rax
    jmp     .chunk
.any:
    mov     rdi, r12
    sub     rdi, [rbx + SL_RS]
    mov     rsi, r14
    call    ws_piece
    mov     r14, rax
.chunk:
    lea     rdi, [r15 + r12*4]
    mov     rsi, r14
    mov     rdx, [rbx + SL_POS]
    mov     eax, r13d
    sub     eax, r12d
    sub     eax, r14d
    mov     [rel pf_more], eax
    call    transformer_prefill
    mov     dword [rel pf_more], 0
    add     [rbx + SL_TI], r14
    add     [rbx + SL_POS], r14
    add     [rbx + SL_DONEP], r14
    call    .hw
    xor     eax, eax
    jmp     .ret
.one:
    mov     edi, [r15 + r12*4]
    mov     rsi, [rbx + SL_POS]
    lea     rax, [r12 + 1]
    xor     edx, edx
    cmp     rax, r13
    jne     .one_out
    mov     edx, [rbx + SL_OUT]
.one_out:
    call    transformer_forward
    inc     qword [rbx + SL_TI]
    inc     qword [rbx + SL_POS]
    inc     qword [rbx + SL_DONEP]
    call    .hw
    jmp     .lp
.done:
    mov     eax, 1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.hw:                                    ; SL_HW = max(SL_HW, SL_POS) (local)
    mov     rax, [rbx + SL_POS]
    cmp     rax, [rbx + SL_HW]
    jbe     .hw_r
    mov     [rbx + SL_HW], rax
.hw_r:
    ret

; void wd_step(edi slot; its KV table in g_ctx): one step of a SCORE or
; POINT in a slot. A chunk of its run, or the rest of the run and then what
; the run's last pass is for, in run_score's and run_point's order and
; arithmetic, and the markers after it up to the next run (or DONE).
; rbx = slot entry, rbp = marker index, r12 = slot, r13 = its markers,
; r14 = its prompt buffer, r15 = its log-probabilities; [rsp + 8] token offset, [rsp + 16] end of the marker's tokens,
; [rsp + 24] kind / candidate index
wd_step:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6 pushes + 40 + ret = 96
    mov     r12d, edi
    call    ws_slot_ptr
    mov     rbx, rax
    mov     eax, r12d
    imul    eax, eax, WS_MARKS_SZ
    lea     r13, [rel sl_marks]
    add     r13, rax
    lea     r15, [rel sl_lps]
    add     r15, rax
    mov     r14, [rbx + SL_PROMPT]
    mov     [rel w_tag], r12d
    mov     edi, r12d
    call    wd_feed
    test    eax, eax
    jz      .ret
    mov     rbp, [rbx + SL_MI]
    mov     eax, [rbx + SL_PHASE]
    cmp     eax, WD_GROUP
    je      .group
    cmp     eax, WD_CAND
    je      .cand
    cmp     eax, WD_MARK
    je      .mark
    call    sys_clock_ns                ; the prefix is read
    mov     [rbx + SL_T1], rax
    xor     edi, edi                    ; (a state beside the KV cache, to go
    xor     esi, esi                    ; back to: as run_score, run_point)
    call    rs_state_copy
    jmp     .enter

    ; ---- SCORE group read: every candidate's first token from its logits ----
.group:
    mov     rax, [rbx + SL_POS]
    mov     [rbx + SL_GPOS], rax
    call    logits_ok
    test    eax, eax
    jz      .not_finite
    call    rs_prep
    lea     rcx, [rbp + 1]
    mov     [rsp + 24], rcx
.g_lp:
    mov     rcx, [rsp + 24]
    cmp     ecx, [rbx + SL_NMARKS]
    jae     .g_done
    cmp     dword [r13 + rcx*8], SEG_CAND
    jne     .g_done
    mov     eax, [r13 + rcx*8 + 4]
    mov     edi, [r14 + rax*4]
    call    rs_lp
    mov     rcx, [rsp + 24]
    vmovsd  [r15 + rcx*8], xmm0
    inc     qword [rsp + 24]
    jmp     .g_lp
.g_done:
    inc     rbp
    jmp     .enter

    ; ---- SCORE candidate pass at token t: ln p of token t + 1 ----
.cand:
    call    logits_ok
    test    eax, eax
    jz      .not_finite
    call    rs_prep
    mov     rax, [rbx + SL_TI]
    mov     [rsp + 8], rax
    mov     edi, [r14 + rax*4]
    call    rs_lp
    vmovsd  xmm1, [r15 + rbp*8]
    vaddsd  xmm1, xmm1, xmm0
    vmovsd  [r15 + rbp*8], xmm1
    call    .end_of
    mov     rcx, [rsp + 8]
    inc     rcx
    cmp     rcx, rax
    jae     .c_last
    mov     [rbx + SL_TEND], rcx        ; the next token, one pass
    jmp     .ret
.c_last:
    call    .send_scored                ; its last token is not fed
    inc     rbp
    jmp     .enter

    ; ---- POINT: the vector at the token before the MARK ----
    ; HIDDEN {u32 group, u32 mark, u32 dim, u32 position, dim x f32}
.mark:
    call    hidden_ok
    test    eax, eax
    jz      .not_finite
    lea     rsi, [rel w_tx]
    lea     r9, [rel g_ctx]
    mov     rcx, [r9 + CTX_DIM]
    lea     eax, [rcx*4 + 16]
    mov     [rsi], eax
    mov     eax, r12d
    shl     eax, 16
    or      eax, W_VERSION | (WT_HIDDEN << 8)
    mov     [rsi + 4], eax
    mov     eax, [rbx + SL_GIDX]
    mov     [rsi + 8], eax
    mov     eax, [rbx + SL_CIDX]
    mov     [rsi + 12], eax
    inc     dword [rbx + SL_CIDX]
    mov     [rsi + 16], ecx
    mov     rax, [rbx + SL_POS]
    dec     rax
    mov     [rsi + 20], eax
    mov     edi, 1
    mov     edx, 24
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    mov     edi, 1
    lea     r9, [rel g_ctx]
    mov     rsi, [r9 + CTX_BUF_X]
    mov     rdx, [r9 + CTX_DIM]
    shl     rdx, 2
    call    sys_write_all
    test    rax, rax
    jnz     w_write_failed
    inc     qword [rbx + SL_NGEN]
    inc     rbp

    ; ---- marker rbp: set up its run, or answer it from what is there ----
.enter:
    mov     [rbx + SL_MI], rbp
    cmp     ebp, [rbx + SL_NMARKS]
    jae     .end
    mov     ecx, [r13 + rbp*8]          ; kind
    mov     eax, [r13 + rbp*8 + 4]      ; token offset
    mov     [rsp + 24], rcx
    mov     [rsp + 8], rax
    call    .end_of
    mov     [rsp + 16], rax
    cmp     dword [rbx + SL_MODE], 2
    je      .enter_p
    cmp     dword [rsp + 24], SEG_GROUP
    jne     .enter_c
    call    .back
    mov     dword [rbx + SL_CIDX], 0    ; group: its own tokens after the prefix, logits at the last
    mov     rax, [rbx + SL_PFX]
    mov     [rbx + SL_POS], rax
    mov     rax, [rsp + 8]
    mov     [rbx + SL_TI], rax
    mov     [rbx + SL_RS], rax
    mov     rcx, [rsp + 16]
    mov     [rbx + SL_TEND], rcx
    mov     dword [rbx + SL_OUT], 1
    mov     dword [rbx + SL_PHASE], WD_GROUP
    cmp     rax, rcx                    ; none (the first group only): the
    je      .group                      ; prefix's last pass gave them
    jmp     .ret
.enter_c:
    mov     rax, [rsp + 16]             ; candidate of one token: its score
    sub     rax, [rsp + 8]              ; is there already
    cmp     rax, 1
    ja      .c_more
    call    .send_scored
    inc     rbp
    jmp     .enter
.c_more:
    mov     esi, [rbx + SL_SNAP]        ; the state at the end of the group: kept at its
    mov     dword [rbx + SL_SNAP], 1    ; first such candidate, put back for the others
    mov     edi, 1
    call    rs_state_copy
    mov     rax, [rbx + SL_GPOS]        ; more: one pass per token but the
    mov     [rbx + SL_POS], rax         ; last, from the end of the group
    mov     rax, [rsp + 8]
    mov     [rbx + SL_TI], rax
    mov     [rbx + SL_RS], rax
    inc     rax
    mov     [rbx + SL_TEND], rax
    mov     dword [rbx + SL_OUT], 1
    mov     dword [rbx + SL_PHASE], WD_CAND
    jmp     .ret
.enter_p:
    cmp     dword [rsp + 24], SEG_GROUP
    jne     .p_mark
    call    .back                       ; group: back to the end of the prefix
    mov     dword [rbx + SL_CIDX], 0
    mov     rax, [rbx + SL_PFX]
    mov     [rbx + SL_POS], rax
    mov     rax, [rsp + 8]
    mov     [rbx + SL_TI], rax
    mov     [rbx + SL_RS], rax
    inc     rbp
    jmp     .enter
.p_mark:
    mov     rax, [rsp + 8]              ; MARK: the tokens up to it, the
    mov     [rbx + SL_TEND], rax        ; last through the final norm
    mov     dword [rbx + SL_OUT], 2
    mov     dword [rbx + SL_PHASE], WD_MARK
    jmp     .ret

.not_finite:                            ; ERROR in place of DONE
    mov     esi, WS_NOT_FINITE
    jmp     .fin
.end:                                   ; all answered: DONE, KV position 0
    mov     qword [rbx + SL_POS], 0
    mov     esi, WS_SCORED
    cmp     dword [rbx + SL_MODE], 2
    jne     .fin
    mov     esi, WS_POINTED
.fin:
    mov     edi, r12d
    call    ws_finish
.ret:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; the next group begins: the state at the prefix's end again, but for the first one (local to wd_step)
.back:
    mov     dword [rbx + SL_SNAP], 0
    inc     dword [rbx + SL_GIDX]
    jz      .back_r
    xor     edi, edi
    mov     esi, 1
    sub     rsp, 8
    call    rs_state_copy
    add     rsp, 8
.back_r:
    ret

; rax = end of marker rbp's tokens: the next marker's offset, or the last
; token (local to wd_step; rcx)
.end_of:
    mov     rax, [rbx + SL_NPROMPT]
    lea     rcx, [rbp + 1]
    cmp     ecx, [rbx + SL_NMARKS]
    jae     .end_of_r
    mov     eax, [r13 + rcx*8 + 4]
.end_of_r:
    ret

; SCORED for candidate marker rbp (local to wd_step)
; {u32 group, u32 candidate, u32 n_tokens, u32 first token, f64 log-probability}
.send_scored:
    sub     rsp, 8
    call    .end_of
    mov     ecx, [r13 + rbp*8 + 4]      ; first token
    lea     r9, [rel w_tx]
    mov     edx, [rbx + SL_GIDX]
    mov     [r9 + 8], edx
    mov     edx, [rbx + SL_CIDX]
    mov     [r9 + 12], edx
    inc     dword [rbx + SL_CIDX]
    sub     rax, rcx
    mov     [r9 + 16], eax
    mov     edx, [r14 + rcx*4]
    mov     [r9 + 20], edx
    mov     rax, [r15 + rbp*8]
    mov     [r9 + 24], rax
    mov     edi, WT_SCORED
    mov     esi, 24
    call    w_send_tx
    inc     qword [rbx + SL_NGEN]
    add     rsp, 8
    ret
%endif
