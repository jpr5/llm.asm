; ============================================================================
; tools.asm -- /v1/chat/completions with tools (docs/TOOLS.md): between the API (api.asm), the
; rules that know the models' forms (rulevm.asm) and the engine.  What the rules make of a request is
; the prompt and the program of its answer; this file puts them into the engine's frame, and
; the engine's word of what each token is to a call (CALL frames) into message.content,
; reasoning_content and tool_calls, as server/toolcalls.go does.
;
;   tools_init()                    a job's memory for its answer (TW_*), once
;   tools_ask() -> eax              what rule_open says of the request read (tl_req)
;   tools_job(rdi = job)            that request is the job's
;   tools_render(rdi = CR_*, rsi = TL_*, edx = READY's word 18) -> rax as chat_render's; 1: chat_render has
;                                   to write the prompt, of the messages that CR_* has now
;   tools_told(rdi = job, esi = type, rdx = payload, ecx = length)   a CALL or NOTES frame
;   tools_token(rdi = job, rsi, rdx = the token's bytes) -> rax = not 0: the answer is over
;   tools_end(rdi = job)            the answer's end: what still waits, and g_gen's GR_STOP
;   tools_calls(rdi = job) -> rax   how many calls it has: with some, a content of nothing is null
;   tools_message(rdi = job)        the answer's message behind its content, at g_ob
;   tools_header(rdi = job) -> rax  its header line, behind a CR LF, 0: none
;   tools_refused(rdi = job, r8 = the engine's words) -> r8 = the refusal of a function's schema
;   tools_sums(rdi = job)           a receipt's fingerprints of the reasoning and the calls, at g_ob
;
; What a request brings here has been through rule_open; what the engine sends is bounded by its frames.
; A port is aarch64/baremetal/platform/tools.s.
; ============================================================================

%include "bm.inc"
HAS_MORE
%include "job.inc"

; a job's answer (TW_SIZE bytes each)
%define TW_CALLS        0               ; u32 calls so far,
%define TW_DONE         4               ; the last one is whole
%define TW_KIND         8               ; what the text is now: 0 of the form, 1 content, 2 reasoning
%define TW_BEGUN        12              ; the first token has come
%define TW_SETTLED      16              ; the line that the answer is at can no longer be the beginning of a call
%define TW_TRIM         20              ; the space in front of the answer is not its (Mistral)
%define TW_ANY          24              ; u32[3], by kind: that text has begun,
%define TW_GAP          36              ; and another message goes on with it
%define TW_U            48              ; u32 n, u8[4]: the beginning of a character of the text,
%define TW_AU           56              ; of the arguments
%define TW_OPEN_N       64              ; bytes in TW_OPEN: what the line began with, while it may be a call
%define TW_HELD_N       68              ; bytes in TW_HELD: white space that is the text's if more follows
%define TW_CTL          72              ; the lists at TW_LISTS, {u16 bytes, the bytes} each, 0xFFFF at the end: the functions' names,
%define TW_BEG          76              ; the control tokens of the program (from here), the texts that are a call if a line begins so
%define TW_WHY          80              ; it has reasoning
%define TW_TAG          84              ; a "<" at the end of the answer's text is the form's if a call follows (DeepSeek V4.1)
%define TW_ID           88              ; the last call's id, call_ and 24 digits
%define TW_WHY_SHA      120             ; fingerprints
%define TW_CALL_SHA     (TW_WHY_SHA + SHA_SIZE)
%define TW_NOTES        (TW_CALL_SHA + SHA_SIZE) ; the header line of the engine's notes, a zero byte after it
%define TW_OPEN         (TW_NOTES + NOTES_SIZE)
%define OPEN_SIZE       1024            ; (a text of a program: shared/jgram.asm P_TEXTLEN)
%define TW_HELD         (TW_OPEN + OPEN_SIZE)
%define HELD_SIZE       8192
%define TW_LISTS        (TW_HELD + HELD_SIZE)
%define TW_SIZE         49152

%define CALL_FRAME      16384           ; a CALL frame: a token's 255 bytes, each at most 41 (shared/jgram.asm H_EV)
%define TOKEN_MAX       65536           ; a token's bytes (a frame from the engine)
%define IN_SIZE         (TOKEN_MAX + OPEN_SIZE + 16)
%define PIECE_SIZE      (3 * IN_SIZE + HELD_SIZE + 16)

%define ID_LEN          29              ; call_ and 24 digits

%define CR_KIND         0               ; shared/chat.inc's
%define CR_IDS          8
%define CR_MSGS         16
%define CR_NMSG         24
%define CR_FLAGS        32
%define CR_DATE         40
%define CR_OUT          48
%define CR_END          56
%define CR_SEGS         64
%define CR_WHY          72
%define CR_SIZE         112

%define LOG_WHY         0               ; what a whole answer keeps in its answer buffer until its end: {u32 what, u32 bytes, them}:
%define LOG_CALL        1               ; reasoning; a call's id (29) and name;
%define LOG_ARGS        2               ; a piece of its arguments

extern rule_init, rule_open, rule_frame, rule_program, rule_lists, rule_own
extern kputs, kputu, g_engine_info
extern k_memcpy, k_memset, k_memeq, k_strlen, plat_alloc, plat_no_mem, boot_mark
extern ob_reset, ob_s, ob_c, ob_u, ob_json, utf8_push
extern g_ob, g_ob_end, g_resp, g_content, g_content_len, g_utf, g_utf_len, g_gen
extern g_lp_seq, g_jobs, id_at, emit_collect, emit_stream, ob_tail, sse_send, lp_add, out_room, s_o_chunk, s_c_end
extern rc_effort, rc_hex, sha256_init, sha256_update, sha256_final

section .text
global tools_init, tools_ask, tools_job, tools_render, tools_told, tools_token, tools_end
global g_why_code, g_why_param
global tools_calls, tools_message, tools_header, tools_refused, tools_sums, tl_req

%macro  OBS 1                           ; a text of ours at g_ob
    [section .rodata]
%%t:    db      %1, 0
    __SECT__
    lea     rdi, [rel %%t]
    call    ob_s
%endmacro

tools_init:
    sub     rsp, 8
    call    rule_init
    mov     edi, TCP_MAX_CONN * TW_SIZE
    call    plat_alloc
    test    rax, rax
    jz      .no
    mov     [rel g_tw], rax
    cmp     qword [rel g_engine_info + EI_TMPL], KIND_LLAMA31
    jne     .r
    cmp     qword [rel rule_own], 0
    jne     .r
    KPUTS   `tools: refused, this file's chat template doesn't have the known text for them (`
    mov     rdi, [rel rule_own + 8]
    call    kputu
    KPUTS   ` bytes there)\n`
.r: add     rsp, 8
    ret
.no:
    lea     rdi, [rel s_no_mem]
    call    plat_no_mem

tools_ask:                              ; (most requests: nothing of it in their JSON)
    lea     rdi, [rel tl_req]
    mov     rax, [rdi + TL_TOOLS + 8]
    or      rax, [rdi + TL_CHOOSE + 8]
    or      rax, [rdi + TL_FUNCTIONS + 8]
    or      rax, [rdi + TL_FCALL + 8]
    jnz     rule_open
    mov     rsi, [rdi + TL_GIVEN]
    mov     rcx, [rdi + TL_GIVEN + 8]
    sub     rcx, 3
    jbe     .no
.l: cmp     dword [rsi], 'tool'
    je      rule_open
    inc     rsi
    dec     rcx
    jnz     .l
.no:
    xor     eax, eax
    ret

tools_job:
    push    rbx
    mov     rbx, rdi
    lea     rdi, [rbx + J_TL]
    mov     [rbx + J_GR + GR_SCHEMA], rdi
    lea     rsi, [rel tl_req]
    mov     edx, TL_SIZE
    call    k_memcpy
    mov     rax, rbx                    ; its answer's memory
    lea     rcx, [rel g_jobs]
    sub     rax, rcx
    xor     edx, edx
    mov     ecx, J_SIZE
    div     rcx
    imul    rax, rax, TW_SIZE
    add     rax, [rel g_tw]
    mov     [rbx + J_TL + TL_WORK], rax
    mov     rbx, rax
    mov     rdi, rax
    xor     esi, esi
    mov     edx, TW_NOTES + 1
    call    k_memset
%if RECEIPTS
    lea     rdi, [rbx + TW_WHY_SHA]
    call    sha256_init
    lea     rdi, [rbx + TW_CALL_SHA]
    pop     rbx
    jmp     sha256_init
%else
    pop     rbx
    ret
%endif

tools_render:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     [r12 + TL_CLASS], rdx
    mov     rax, [rbx + CR_KIND]
    xor     ecx, ecx                    ; 19 and 20 are Ornith's and Qwen3.8's prompts without tools: templates of Qwen3's kind
    lea     rdx, [rax - 19]
    cmp     rdx, 2
    cmovb   rax, rcx
    mov     [r12 + TL_FAMILY], rax
    mov     rdx, [r12 + TL_WORK]
    cmp     eax, KIND_MISTRAL
    sete    cl
    mov     [rdx + TW_TRIM], ecx
    xor     ecx, ecx
    cmp     eax, KIND_DEEPSEEK
    sete    cl
    mov     [rdx + TW_TAG], ecx
    mov     rax, [rbx + CR_IDS]
    mov     [r12 + TL_IDS], rax
    mov     rax, [rbx + CR_DATE]
    mov     [r12 + TL_DATE], rax
    mov     edi, [rbx + CR_FLAGS]
    and     edi, 1
    mov     [r12 + TL_THINK], rdi
    call    rc_effort                   ; its name in 8 bytes, or 0
    mov     [rel g_effort], rax
    lea     rcx, [rel g_effort]
    test    rax, rax
    cmovz   rcx, rax
    mov     [r12 + TL_EFFORT], rcx
    mov     rdi, r12
    mov     rsi, [rbx + CR_OUT]
    mov     rdx, [rbx + CR_END]
    call    rule_frame
    cmp     rax, 1
    jb      .r
    je      .messages
    mov     [rel g_why_code], rdx
    mov     [rel g_why_param], rcx
    test    rax, rax
    js      .refused
    mov     [rbx + CR_SEGS], rdx
    jmp     .lists
.messages:
    mov     [rbx + CR_MSGS], rcx
    mov     [rbx + CR_NMSG], rdx
.lists:                                 ; what the answer needs of the request, whose text is gone by then
    push    rax
    push    rax
    mov     r12, [r12 + TL_WORK]
    lea     rdi, [r12 + TW_LISTS]
    lea     rsi, [r12 + TW_SIZE]
    call    rule_lists
    pop     rcx
    pop     rcx
    lea     r8, [rel s_many]
    mov     qword [rel g_why_code], 0
    test    rax, rax
    jz      .refused
    sub     rax, r12
    mov     [r12 + TW_CTL], eax
    xor     eax, eax
    cmp     word [rdx], 0xFFFF
    sete    al
    mov     [r12 + TW_SETTLED], eax
    sub     rdx, r12
    mov     [r12 + TW_BEG], edx
    mov     rax, rcx
    jmp     .r
.refused:
    mov     [rbx + CR_WHY], r8
    mov     rax, -1
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

tools_told:
    cmp     esi, WT_CALL
    jne     .notes
    cmp     ecx, CALL_FRAME
    ja      .r
    mov     rax, [rdi + J_SEQ]
    mov     [rel g_call_seq], rax
    mov     [rel g_call_len], rcx
    lea     rdi, [rel g_call]
    mov     rsi, rdx
    rep     movsb
.r: ret
; the notes, "tool N: what of its schema isn't enforced" a line, as one header line with the functions' names, in a header's
; characters
.notes:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     rbx, [rdi + J_TL + TL_WORK]
    mov     r12, rdx                    ; the line at hand,
    lea     r13, [rdx + rcx]            ; and the end
    lea     rbp, [rbx + TW_NOTES + NOTES_SIZE - 3]
    lea     rdi, [rbx + TW_NOTES]
    lea     rsi, [rel s_notes]
    mov     edx, s_notes_end - s_notes
    call    k_memcpy
.line:
    mov     r14, r12
.e: cmp     r14, r13
    jae     .whole
    cmp     byte [r14], 10
    je      .whole
    inc     r14
    jmp     .e
.whole:
    push    rax
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, r14
    sub     rdx, r12
    call    about
    pop     rdi
    push    rsi
    push    rdx
    mov     rsi, rax
    mov     rdx, rcx
    call    .put
    mov     rdi, rax
    lea     rsi, [rel s_colon]
    mov     edx, 2
    call    .put
    mov     rdi, rax
    pop     rdx
    pop     rsi
    call    .put
    cmp     r14, r13
    jae     .done
    lea     r12, [r14 + 1]
    mov     rdi, rax
    lea     rsi, [rel s_semi]
    mov     edx, 2
    call    .put
    jmp     .line
.done:
    mov     byte [rax], 0
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.put:                                   ; rsi, rdx to rdi -> rax: as much as there is room for
    mov     rax, rdi
.p: test    rdx, rdx
    jz      .q
    cmp     rax, rbp
    jae     .q
    mov     cl, [rsi]
    inc     rsi
    dec     rdx
    cmp     cl, 0x80                    ; (one ? for a character: the bytes behind its first don't count)
    jb      .one
    cmp     cl, 0xC0
    jb      .p
    mov     cl, '?'
.one:
    cmp     cl, 0x20
    jb      .bad
    cmp     cl, 0x7E
    jbe     .ok
.bad:
    mov     cl, '?'
.ok:
    mov     [rax], cl
    inc     rax
    jmp     .p
.q: ret

; about(rdi = TW_*, rsi, rdx = the engine's "tool N: MESSAGE") -> rax, rcx = the function's name ("tools": it says none), rsi, rdx =
; the message
about:
    mov     r8, rsi
    mov     r9, rdx
    cmp     rdx, 5
    jb      .none
    cmp     dword [rsi], 'tool'
    jne     .none
    cmp     byte [rsi + 4], ' '
    jne     .none
    add     rsi, 5
    sub     rdx, 5
    xor     eax, eax
    xor     r10d, r10d                  ; digits
.d: test    rdx, rdx
    jz      .none
    movzx   ecx, byte [rsi]
    sub     ecx, '0'
    cmp     ecx, 10
    jae     .nd
    lea     eax, [rax + rax * 4]
    lea     eax, [rcx + rax * 2]
    inc     rsi
    dec     rdx
    inc     r10d
    cmp     r10d, 4
    jbe     .d
    jmp     .none
.nd:
    test    r10d, r10d
    jz      .none
    cmp     rdx, 2
    jb      .none
    cmp     word [rsi], ': '
    jne     .none
    add     rsi, 2
    sub     rdx, 2
    push    rsi
    push    rdx
    mov     esi, eax
    call    name_of
    pop     rdx
    pop     rsi
    test    rax, rax
    jz      .none
    ret
.none:
    mov     rsi, r8
    mov     rdx, r9
    lea     rax, [rel s_tools]
    mov     ecx, 5
    ret

; name_of(rdi = TW_*, esi = n) -> rax, rcx = the name of function n, 0, 0: there is none
name_of:
    lea     rax, [rdi + TW_LISTS]
.l: movzx   ecx, word [rax]
    cmp     ecx, 0xFFFF
    je      .none
    add     rax, 2
    dec     esi
    js      .r
    add     rax, rcx
    jmp     .l
.none:
    xor     eax, eax
    xor     ecx, ecx
.r: ret

tools_header:
    xor     eax, eax
    cmp     dword [rdi + J_GR + GR_GKIND], 3
    jne     .r
    mov     rcx, [rdi + J_TL + TL_WORK]
    add     rcx, TW_NOTES
    cmp     byte [rcx], 0
    cmovne  rax, rcx
.r: ret

tools_refused:
    push    rbx
    push    r12
    push    r13
    mov     rbx, [rdi + J_TL + TL_WORK]
    mov     r12, r8
    mov     rdi, r8
    call    k_strlen
    mov     rdi, rbx
    mov     rsi, r12
    mov     rdx, rax
    call    about
    mov     r8, r12
    lea     r9, [rel s_tools]
    cmp     rax, r9                     ; about no function: as it is
    je      .r
    mov     r12, rsi
    mov     r13, rdx
    mov     rbx, rax
    push    rcx
    lea     rdi, [rel g_msg]            ; (a name of 64 bytes, a message of 255)
    lea     rsi, [rel s_function]
    mov     edx, s_function_end - s_function
    call    k_memcpy
    mov     rdi, rax
    mov     rsi, rbx
    pop     rdx
    call    k_memcpy
    mov     word [rax], ': '
    lea     rdi, [rax + 2]
    mov     rsi, r12
    mov     rdx, r13
    call    k_memcpy
    mov     byte [rax], 0
    lea     r8, [rel g_msg]
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; ---- a token: rbx = TW_*, r12 = the job; r13, r14 = its bytes; r15, rbp = what is left of its events ----
tools_token:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24                     ; [0] what the text was before it, [8] 1: it is a control token
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     rbx, [r12 + J_TL + TL_WORK]
    mov     qword [rel g_over], 0
    mov     edi, BOOT_FIRST_TOKEN
    call    boot_mark
    cmp     dword [rbx + TW_TRIM], 0
    je      .trimmed
    test    r14, r14
    jz      .trimmed
    mov     dword [rbx + TW_TRIM], 0
    cmp     byte [r13], ' '
    jne     .trimmed
    inc     r13
    dec     r14
.trimmed:
    mov     eax, [rbx + TW_CTL]
    call    listed
    mov     [rsp + 8], rax
    xor     r15d, r15d                  ; its events: the CALL frame just before it
    xor     ebp, ebp
    mov     rax, [r12 + J_SEQ]
    cmp     [rel g_call_seq], rax
    jne     .events
    lea     r15, [rel g_call]
    mov     rbp, [rel g_call_len]
    add     rbp, r15
    mov     qword [rel g_call_seq], 0
.events:
    cmp     dword [rbx + TW_BEGUN], 0   ; what the answer begins with comes with its first token
    jne     .was
    mov     dword [rbx + TW_BEGUN], 1
    lea     rax, [r15 + 8]
    cmp     rax, rbp
    ja      .was
    cmp     dword [r15], 1
    jne     .was
    call    .n3
    mov     [rbx + TW_KIND], edx
    add     r15, 8
.was:
    mov     eax, [rbx + TW_KIND]
    mov     [rsp], rax
.event:
    lea     rax, [r15 + 8]
    cmp     rax, rbp
    ja      .text
    mov     eax, [r15]
    cmp     eax, 1
    je      .kind
    cmp     eax, 2
    je      .call
    cmp     eax, 3
    je      .args
    cmp     eax, 4
    je      .call_end
    jmp     .text

.kind:                                  ; from here on the text is of another kind
    call    .n3
    add     r15, 8
    push    rdx
    push    rdx
    test    edx, edx
    jnz     .close
    cmp     qword [rsp + 16 + 8], 0
    jne     .close
    mov     dword [rbx + TW_OPEN_N], 0  ; a call, by its first text
.close:
    mov     eax, [rbx + TW_KIND]
    test    eax, eax
    jz      .closed
    cmp     eax, 1
    jne     .settled
    call    settle
.settled:
    mov     ecx, [rbx + TW_TAG]
    mov     [rsp], rcx
    cmp     dword [rsp + 8], 0
    je      .tagged
    mov     dword [rbx + TW_TAG], 0
.tagged:
    mov     edx, 1                      ; the end of a character that never came
    xor     esi, esi
    call    text_in
    call    text_out
    call    give
    mov     ecx, [rsp]
    mov     [rbx + TW_TAG], ecx
    mov     eax, [rbx + TW_KIND]
    mov     dword [rbx + TW_HELD_N], 0
    mov     ecx, [rbx + rax * 4 + TW_ANY]
    mov     [rbx + rax * 4 + TW_GAP], ecx
.closed:
    pop     rdx
    pop     rdx
    mov     [rbx + TW_KIND], edx
    jmp     .event

.call:                                  ; a call of function N begins
    mov     esi, [r15 + 4]
    add     r15, 8
    mov     rdi, rbx
    call    name_of
    push    rax
    push    rcx
    cmp     dword [rbx + TW_CALLS], 0
    je      .first
    call    call_sum_end
.first:
    inc     dword [rbx + TW_CALLS]
    mov     dword [rbx + TW_DONE], 0
    mov     dword [rbx + TW_AU], 0
    mov     dword [rbx + TW_ID], 'call'
    mov     byte [rbx + TW_ID + 4], '_'
    lea     rdi, [rbx + TW_ID + 5]
    call    id_at
%if RECEIPTS
    pop     rdx
    pop     rsi
    push    rsi
    push    rdx
    lea     rdi, [rbx + TW_CALL_SHA]
    call    sha256_update
    call    call_sum_end
%endif
    pop     rdx
    pop     rsi
    call    give_call
    jmp     .event

.args:                                  ; N bytes of its arguments
    mov     ecx, [r15 + 4]
    lea     rsi, [r15 + 8]
    lea     r15, [rsi + rcx]
    cmp     r15, rbp
    ja      .text
    xor     edx, edx
    jmp     .piece
.call_end:
    add     r15, 8
    xor     ecx, ecx
    mov     edx, 1
.piece:
    cmp     dword [rbx + TW_CALLS], 0
    je      .event
    or      [rbx + TW_DONE], edx
    call    args_piece
    jmp     .event

.text:                                  ; and the token itself, if it is text
    cmp     qword [rsp + 8], 0
    jne     .hidden
    mov     eax, [rbx + TW_KIND]
    test    eax, eax
    jz      .hidden
    cmp     qword [rsp], 0
    je      .behind
    cmp     [rsp], rax
    jne     .hidden
    cmp     eax, 1
    jne     .reasoning
    call    held                        ; it may still be the beginning of a call
    test    eax, eax
    jnz     .hidden
    xor     edx, edx
    call    text_in
    call    text_out
    push    r13                         ; its log-probabilities go with the text that it gives
    push    rbx
    push    rax
    push    rdx
    mov     r13, rdx
    mov     rbx, r12
    cmp     dword [r12 + J_GR + GR_LP], 0
    je      .no_lp
    call    lp_add
    or      [rel g_over], rax
.no_lp:
    pop     rdx
    pop     rax
    pop     rbx
    pop     r13
    call    give
    jmp     .r
.reasoning:
    mov     rsi, r14
    mov     rcx, r13
    call    in_bytes
    xor     edx, edx
    call    text_in
    call    text_out
    call    give
    jmp     .hidden
.behind:                                ; the end of Gemma's "thought\n", and maybe more
    mov     rcx, r13
    mov     rsi, r14
.nl:
    test    rsi, rsi
    jz      .hidden
    dec     rsi
    inc     rcx
    cmp     byte [rcx - 1], 10
    jne     .nl
    call    in_bytes
    xor     edx, edx
    call    text_in
    call    text_out
    call    give
.hidden:
    mov     rax, [r12 + J_SEQ]
    cmp     [rel g_lp_seq], rax         ; no text of the content's: its log-probabilities aren't either
    jne     .r
    mov     qword [rel g_lp_seq], 0
.r: mov     rax, [rel g_over]
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.n3:                                    ; -> edx = the event's N as a kind of text
    mov     eax, [r15 + 4]
    xor     edx, edx
    mov     ecx, 3
    div     ecx
    ret

; tools_end
tools_end:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     r12, rdi
    mov     rbx, [r12 + J_TL + TL_WORK]
    mov     qword [rel g_over], 0
    mov     eax, [rbx + TW_KIND]
    test    eax, eax
    jz      .calls
    xor     esi, esi
    cmp     eax, 1
    jne     .rest
    lea     rcx, [rbx + TW_OPEN]        ; what may have been the beginning of a call is text
    mov     esi, [rbx + TW_OPEN_N]
    mov     dword [rbx + TW_OPEN_N], 0
.rest:
    call    in_bytes
    mov     edx, 1
    call    text_in
    call    text_out
    cmp     dword [rbx + TW_KIND], 1
    jne     .give
    cmp     dword [rbx + TW_CALLS], 0
    jne     .give
    mov     ecx, [rbx + TW_HELD_N]      ; (it stands behind the piece) the text as the model wrote it
    add     rdx, rcx
    mov     dword [rbx + TW_HELD_N], 0
.give:
    call    give
.calls:
    cmp     dword [rbx + TW_CALLS], 0
    je      .r
    xor     ecx, ecx
    mov     edx, 1
    call    args_piece
    call    call_sum_end
    mov     ecx, GS_LENGTH              ; max_tokens or the context ended it, or nothing more could follow
    cmp     dword [rbx + TW_DONE], 0
    je      .stop
    cmp     qword [rel g_gen + GR_STOP], GS_STOP
    jne     .r
    mov     ecx, GS_CALLS
.stop:
    mov     [rel g_gen + GR_STOP], rcx
.r: cmp     qword [r12 + J_STOP_HIT], 0 ; what waited for a stop text is the answer's
    jne     .ret
    mov     rax, [r12 + J_GOT]
    mov     [r12 + J_GONE], rax
.ret:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ---- pieces of text ----

; listed(rbx = TW_*, eax = a list, r13, r14 = a text) -> rax = 1: it is there
listed:
    lea     r8, [rbx + rax]
.l: movzx   ecx, word [r8]
    cmp     ecx, 0xFFFF
    je      .no
    add     r8, 2
    cmp     rcx, r14
    jne     .n
    mov     rdi, r8
    mov     rsi, r13
    mov     edx, ecx
    push    rcx
    call    k_memeq
    pop     rcx
    test    eax, eax
    jnz     .yes
.n: add     r8, rcx
    jmp     .l
.no:
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret

; held(r13, r14 = a piece of the content) -> eax = 1: it may turn out to be the start of a call and waits; 0: what to
; add to the text is in g_in (rsi bytes), with what had waited
held:
    mov     rcx, r13
    mov     rsi, r14
    cmp     dword [rbx + TW_SETTLED], 0
    jne     .settled
    mov     r9d, [rbx + TW_OPEN_N]
    lea     r10, [r9 + r14]             ; bytes of both
    mov     r8d, [rbx + TW_BEG]
    add     r8, rbx
.l: movzx   edx, word [r8]
    cmp     edx, 0xFFFF
    je      .not
    add     r8, 2
    cmp     rdx, r10
    jb      .n
    lea     rdi, [r8 + r9]              ; (what waited begins one of them, but maybe not this one)
    mov     rsi, r13
    mov     rcx, r14
    cmp     rcx, rcx
    repe    cmpsb
    jne     .n
    mov     rdi, r8
    lea     rsi, [rbx + TW_OPEN]
    mov     rcx, r9
    cmp     rcx, rcx
    repe    cmpsb
    je      .waits
.n: add     r8, rdx
    jmp     .l
.waits:
    lea     rdi, [rbx + TW_OPEN]
    add     rdi, r9
    mov     rsi, r13
    mov     rcx, r14
    rep     movsb
    mov     [rbx + TW_OPEN_N], r10d
    mov     eax, 1
    ret
.not:
    call    lined
    mov     dword [rbx + TW_OPEN_N], 0
    lea     rdi, [rel g_in]
    lea     rsi, [rbx + TW_OPEN]
    mov     rcx, r9
    rep     movsb
    mov     rsi, r13
    mov     rcx, r14
    rep     movsb
    mov     rsi, r10
    xor     eax, eax
    ret
.settled:
    call    lined
    call    in_bytes
    xor     eax, eax
    ret

; lined(r13, r14 = a piece of the content): the text is no call, but if a line ends with the piece, the next may begin one.
; Clobbers rax, rdx.
lined:
    mov     dword [rbx + TW_SETTLED], 1
    test    r14, r14
    jz      .r
    cmp     byte [r13 + r14 - 1], 10
    jne     .r
    mov     eax, [rbx + TW_BEG]
    xor     edx, edx
    cmp     word [rbx + rax], 0xFFFF    ; (there are no such texts)
    sete    dl
    mov     [rbx + TW_SETTLED], edx
.r: ret

; settle(): the content that waited is text
settle:
    mov     esi, [rbx + TW_OPEN_N]
    test    esi, esi
    jz      .r
    sub     rsp, 8
    lea     rcx, [rbx + TW_OPEN]
    call    in_bytes
    mov     dword [rbx + TW_OPEN_N], 0
    mov     dword [rbx + TW_SETTLED], 1
    xor     edx, edx
    call    text_in
    call    text_out
    call    give
    add     rsp, 8
.r: ret

; in_bytes(rcx, rsi = bytes): into g_in.  Keeps rsi
in_bytes:
    push    rsi
    lea     rdi, [rel g_in]
    xchg    rcx, rsi
    rep     movsb
    pop     rsi
    ret

; text_in(rsi = bytes in g_in, edx = 1: there is no more): what makes whole characters of them and what the text's last piece left is in
; g_utf, the rest is kept; args_in: the same for the arguments
args_in:
    lea     r8, [rbx + TW_AU]
    jmp     char_in
text_in:
    lea     r8, [rbx + TW_U]
char_in:
    push    r8
    push    rdx
    push    qword [rel g_content]       ; (utf8_push works there)
    push    qword [rel g_content_len]
    sub     rsp, 8
    lea     rdi, [rel g_chars]
    mov     ecx, [r8]
    lea     rax, [rsi + rcx]
    mov     [rel g_content_len], rax
    mov     [rel g_content], rdi
    mov     edx, esi
    lea     rsi, [r8 + 4]
    rep     movsb
    lea     rsi, [rel g_in]
    mov     ecx, edx
    rep     movsb
    mov     edi, [rsp + 24]
    call    utf8_push
    add     rsp, 8
    mov     ecx, [rel g_content_len]    ; (at most 3)
    pop     qword [rel g_content_len]
    pop     qword [rel g_content]
    pop     rdx
    pop     r8
    mov     [r8], ecx
    mov     eax, [rel g_chars]
    mov     [r8 + 4], eax
    ret

; text_out(): the text in g_utf as a part of the text at hand (toolcalls.go textRun) -> rax, rdx = the piece that goes out, the white
; space that now waits behind it
text_out:
    mov     r8d, [rbx + TW_KIND]
    mov     r9d, [rbx + r8 * 4 + TW_GAP]
    mov     rsi, [rel g_utf]
    mov     rdx, [rel g_utf_len]
    mov     eax, [rbx + r8 * 4 + TW_ANY]
    test    eax, eax
    jz      .front
    test    r9d, r9d
    jz      .inside
.front:                                 ; newlines in front of it are the form's
    test    rdx, rdx
    jz      .inside
    cmp     byte [rsi], 10
    jne     .inside
    inc     rsi
    dec     rdx
    jmp     .front
.inside:
    lea     rdi, [rel g_piece + 1]
    mov     r10, rsi
    lea     rsi, [rbx + TW_HELD]
    mov     ecx, [rbx + TW_HELD_N]
    rep     movsb
    mov     rsi, r10
    mov     rcx, rdx
    rep     movsb
    lea     rsi, [rel g_piece + 1]
    mov     rcx, rdi                    ; the end
    lea     r10, [rdi - HELD_SIZE]
    cmp     r10, rsi
    cmovb   r10, rsi
    cmp     r8d, 1
    jne     .back
    cmp     dword [rbx + TW_TAG], 0
    je      .back
    cmp     rcx, r10
    jbe     .back
    cmp     byte [rcx - 1], '<'
    jne     .back
    dec     rcx
.back:
    cmp     rcx, r10
    jbe     .split
    movzx   eax, byte [rcx - 1]
    cmp     eax, ' '
    je      .white
    cmp     eax, 9
    je      .white
    cmp     eax, 10
    je      .white
    cmp     eax, 13
    jne     .split
.white:
    dec     rcx
    jmp     .back
.split:
    mov     rdx, rcx
    sub     rdx, rsi
    mov     r10, rsi
    mov     rsi, rcx
    mov     rcx, rdi
    sub     rcx, rsi
    mov     [rbx + TW_HELD_N], ecx
    lea     rdi, [rbx + TW_HELD]
    rep     movsb
    mov     rax, r10
    test    rdx, rdx
    jz      .r
    mov     dword [rbx + r8 * 4 + TW_ANY], 1
    test    r9d, r9d
    jz      .r
    mov     dword [rbx + r8 * 4 + TW_GAP], 0
    dec     rax
    inc     rdx
    mov     byte [rax], 10
.r: ret

; give(rax, rdx = a piece of the text at hand, r12 = job): to the client, or to the answer's
give:
    test    rdx, rdx
    jz      .r
    cmp     dword [rbx + TW_KIND], 1
    jne     .why
    cmp     qword [r12 + J_STOP_HIT], 0
    jne     .r
    sub     rsp, 8
    mov     rdi, r12
    mov     rsi, rax
    test    qword [r12 + J_FLAGS], JF_STREAM
    jnz     .stream
    call    emit_collect
    jmp     .e
.stream:
    call    emit_stream
.e: or      [rel g_over], rax
    add     rsp, 8
.r: ret
.why:
    push    rax
    push    rdx
    mov     dword [rbx + TW_WHY], 1
%if RECEIPTS
    lea     rdi, [rbx + TW_WHY_SHA]
    mov     rsi, rax
    call    sha256_update
%endif
    mov     edi, LOG_WHY
    mov     rsi, [rsp + 8]
    mov     rdx, [rsp]
    test    qword [r12 + J_FLAGS], JF_STREAM
    jz      .log
    call    ob_reset
    OBS     `data: {"choices":[{"delta":{"reasoning_content":`
    pop     rsi
    pop     rdi
    call    ob_json
    OBS     `}`
    jmp     chunk_end
.log:
    call    log_put
    add     rsp, 16
    ret

; give_call(rsi, rdx = the function's name): a call has begun
give_call:
    push    rsi
    push    rdx
    test    qword [r12 + J_FLAGS], JF_STREAM
    jnz     .stream
    lea     rdi, [rel g_piece]
    lea     rsi, [rbx + TW_ID]
    mov     edx, ID_LEN
    call    k_memcpy
    mov     rdi, rax
    pop     rdx
    pop     rsi
    push    rdx
    call    k_memcpy
    pop     rdx
    add     rdx, ID_LEN
    lea     rsi, [rel g_piece]
    mov     edi, LOG_CALL
    jmp     log_put
.stream:
    sub     rsp, 8
    call    ob_reset
    OBS     `data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"","name":`
    add     rsp, 8
    pop     rsi
    pop     rdi
    sub     rsp, 8
    call    ob_json
    OBS     `},"id":"`
    lea     rdi, [rbx + TW_ID]
    call    ob_s
    OBS     `",`
    call    .index
    OBS     `,"type":"function"}]}`
    add     rsp, 8
    jmp     chunk_end
.index:
    sub     rsp, 8
    OBS     `"index":`
    mov     edi, [rbx + TW_CALLS]
    dec     edi
    call    ob_u
    add     rsp, 8
    ret

; args_piece(rsi, rcx = bytes of the arguments, edx = 1: their end)
args_piece:
    push    rdx
    xchg    rcx, rsi
    call    in_bytes
    pop     rdx
    sub     rsp, 8
    call    args_in
    add     rsp, 8
    mov     rdx, [rel g_utf_len]
    test    rdx, rdx
    jz      .r
%if RECEIPTS
    sub     rsp, 8
    lea     rdi, [rbx + TW_CALL_SHA]
    mov     rsi, [rel g_utf]
    call    sha256_update
    add     rsp, 8
%endif
    mov     edi, LOG_ARGS
    mov     rsi, [rel g_utf]
    mov     rdx, [rel g_utf_len]
    test    qword [r12 + J_FLAGS], JF_STREAM
    jz      log_put
    sub     rsp, 8
    call    ob_reset
    OBS     `data: {"choices":[{"delta":{"tool_calls":[{"function":{"arguments":`
    mov     rdi, [rel g_utf]
    mov     rsi, [rel g_utf_len]
    call    ob_json
    OBS     `},`
    call    give_call.index
    OBS     `}]}`
    add     rsp, 8
    jmp     chunk_end
.r: ret

; chunk_end(): the rest of a stream's chunk, and out with it
chunk_end:
    sub     rsp, 8
    OBS     `,"finish_reason":null,"index":0}],`
    lea     rdi, [rel s_o_chunk]
    call    ob_tail
    lea     rdi, [rel s_c_end]
    call    ob_s
    call    sse_send
    or      [rel g_over], rax
    add     rsp, 8
    ret

; log_put(edi = LOG_*, rsi, rdx = bytes): kept for the whole answer, in its answer buffer
log_put:
    push    rbx
    push    r13
    push    r14
    push    r15
    push    rdi
    mov     r14, rsi
    mov     r15, rdx
    mov     rbx, r12
    lea     r13, [rdx + 8]
    mov     rax, [rbx + J_LOG]
    add     rax, r13
    add     rax, [rel g_content_len]    ; (each byte is at most 6 in the answer)
    SIZE_OF rcx, CONTENT_SIZE, -1
    cmp     rax, rcx
    ja      .large
    call    out_room
    jc      .large
    mov     rdi, [rbx + J_OUT]
    add     rdi, [rbx + J_LOG]
    add     [rbx + J_LOG], r13
    mov     eax, [rsp]
    mov     [rdi], eax
    mov     [rdi + 4], r15d
    add     rdi, 8
    mov     rsi, r14
    mov     rcx, r15
    rep     movsb
.r: pop     rdi
    pop     r15
    pop     r14
    pop     r13
    pop     rbx
    ret
.large:
    or      qword [rbx + J_FLAGS], JF_LARGE
    mov     qword [rel g_over], 1
    jmp     .r

; ---- the whole answer ----

; ob_more(rdi, rsi = a text): at the end of the JSON string that g_ob is behind
ob_more:
    cmp     qword [rel g_ob_end], 0     ; (it is full: there may be no such string)
    je      .r
    push    rbx
    mov     rbx, [rel g_ob]
    sub     rbx, 2
    movzx   eax, byte [rbx]             ; (ob_json's own quote stands there for a moment)
    push    rax
    sub     rsp, 8
    mov     [rel g_ob], rbx
    call    ob_json
    add     rsp, 8
    pop     rax
    mov     [rbx], al
    pop     rbx
.r: ret

tools_calls:
    mov     rax, [rdi + J_TL + TL_WORK]
    mov     eax, [rax + TW_CALLS]
    ret

tools_message:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     rbx, [r12 + J_TL + TL_WORK]
    cmp     dword [rbx + TW_WHY], 0
    je      .role
    OBS     `,"reasoning_content":""`
    call    .first
.why:
    jae     .role
    cmp     dword [r13], LOG_WHY
    jne     .why_next
    call    .more
.why_next:
    call    .next
    jmp     .why
.role:
    OBS     `,"role":"assistant"`
    cmp     dword [rbx + TW_CALLS], 0
    je      .done
    OBS     `,"tool_calls":[`
    xor     r14d, r14d                  ; the call at hand's entry
    call    .first
.call:
    jae     .calls_done
    cmp     dword [r13], LOG_ARGS
    je      .args
    cmp     dword [r13], LOG_CALL
    jne     .call_next
    test    r14, r14
    jz      .begin
    call    .end
    mov     edi, ','
    call    ob_c
.begin:
    mov     r14, r13
    OBS     `{"function":{"arguments":""`
    jmp     .call_next
.args:
    call    .more
.call_next:
    call    .next
    jmp     .call
.calls_done:
    call    .end
    mov     edi, ']'
    call    ob_c
.done:
    OBS     `}}],`
    mov     qword [r12 + J_LOG], 0      ; (its place is the answer's now)
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.end:
    sub     rsp, 8
    OBS     `,"name":`
    lea     rdi, [r14 + 8 + ID_LEN]
    mov     esi, [r14 + 4]
    sub     esi, ID_LEN
    call    ob_json
    OBS     `},"id":`
    lea     rdi, [r14 + 8]
    mov     esi, ID_LEN
    call    ob_json
    OBS     `,"type":"function"}`
    add     rsp, 8
    ret
.more:
    lea     rdi, [r13 + 8]
    mov     esi, [r13 + 4]
    jmp     ob_more
.first:                                 ; r13 = the first entry, rbp = the end; CF: it is one
    mov     r13, [r12 + J_OUT]
    mov     rbp, [r12 + J_LOG]
    add     rbp, r13
    cmp     r13, rbp
    ret
.next:
    mov     eax, [r13 + 4]
    lea     r13, [r13 + rax + 8]
    cmp     r13, rbp
    ret

; call_sum_end(): the zero byte after a name, and after the arguments, in the calls' fingerprint
%if RECEIPTS
call_sum_end:
    sub     rsp, 8
    lea     rdi, [rbx + TW_CALL_SHA]
    lea     rsi, [rel s_zero]
    mov     edx, 1
    call    sha256_update
    add     rsp, 8
    ret
%else
call_sum_end:
    ret
%endif

%if RECEIPTS
tools_sums:
    cmp     dword [rdi + J_GR + GR_GKIND], 3
    jne     .r
    push    rbx
    mov     rbx, [rdi + J_TL + TL_WORK]
    cmp     dword [rbx + TW_WHY], 0
    je      .calls
    OBS     `","reasoning_sha256":"`
    lea     rdi, [rbx + TW_WHY_SHA]
    call    .digest
.calls:
    cmp     dword [rbx + TW_CALLS], 0
    je      .end
    OBS     `","calls_sha256":"`
    lea     rdi, [rbx + TW_CALL_SHA]
    call    .digest
.end:
    pop     rbx
.r: ret
.digest:
    sub     rsp, 40
    mov     rsi, rsp
    call    sha256_final
    mov     rsi, rsp
    call    rc_hex
    add     rsp, 40
    ret
%endif

section .rodata
s_no_mem:       db "http: no memory for the answers with tools", 10, 0
s_notes:        db 13, 10, "Tie-Tools-Notes: "
s_notes_end:
s_colon:        db ": "
s_semi:         db "; "
s_tools:        db "tools"
s_function:     db "tools: function "
s_function_end:
s_many:         db "too many messages or functions", 0
s_zero:         db 0

section .bss
alignb 8
g_tw:           resq 1                  ; TCP_MAX_CONN times TW_SIZE
g_call_seq:     resq 1                  ; J_SEQ of the job that the CALL frame in g_call is for, or 0
g_call_len:     resq 1
g_call:         resb CALL_FRAME
g_msg:          resb 512
g_in:           resb IN_SIZE            ; bytes for text_in, args_in,
g_chars:        resb IN_SIZE            ; behind those of an unfinished character
g_piece:        resb PIECE_SIZE

; of the request that is being read (bm.inc)
section request nobits alloc noexec write align=16
alignb 16
tl_req:         resb TL_SIZE            ; of the request being read

; of the answer that is being written (bm.inc)
section pass nobits alloc noexec write align=16
alignb 16
g_effort:       resq 2
g_why_code:     resq 1                  ; the code and the param of the refusal that tools_render gave last; 0: it has none of its own
g_why_param:    resq 1
g_over:         resq 1                  ; not 0: the token at hand ends the answer
