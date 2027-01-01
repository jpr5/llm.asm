; ============================================================================
; decide.asm -- POST /v1/decide: questions about an input, answered from the
; model's scores for the options of each. The same requests, prompts, answers and
; refusals as the Go front end (server/decide.go, which says how a prompt is made).
;
; A request is a job of api.asm (J_VKIND 3) with one SCORE frame, sent once. What it asks
; lies in the store of its connection (vec.asm conn_in): the questions, their
; options (in the body, where they were read) and the engine's scores. The prompt is
; written twice: when the request is read, to refuse what does not fit, and into the
; engine's frame.
; r12 = JSON cursor, r13 = end of the body, rbx = connection, rbp = the store while a
; request is read. A port of aarch64/baremetal/platform/decide.s.
; DECIDE=0: decidenone.inc is there in its place, and refuses it.
; ============================================================================

%define REQ_MACROS
%include "bm.inc"
%if DECIDE * SCORING == 0
%include "decidenone.inc"
%else
HAS_MORE

; the job (api.asm)
%define J_GRV           136
%define J_VKIND         368
%define J_V             376             ; J_MSGS

; ---- shared/decide_rules.inc, once per pass ----
%macro DR_NOTE 0+
%endmacro
%macro DR_NUM 2+
%if DR_PASS == 1
%assign %1 %2
%endif
%endmacro
%macro DR_FAIL 5
%if DR_PASS == 1
%assign dr_n dr_n + 1
%assign %1 dr_n
%elif DR_PASS == 2
dr_c_%1: db %3, 0
dr_p_%1: db %4, 0
dr_m_%1: db %5, 0
%else
    dd      %2, dr_c_%1 - dr_fails, dr_p_%1 - dr_fails, dr_m_%1 - dr_fails
%endif
%endmacro
%macro DR_TEXT 2
%if DR_PASS == 2
%1: db      %2
%1_len      equ $ - %1
    db      0
%endif
%endmacro
%macro DR_RECEIPT 2
%if RECEIPTS
    DR_TEXT %1, %2
%endif
%endmacro
%assign dr_n 0
%assign DR_PASS 1
%include "decide_rules.inc"
section .rodata
%assign DR_PASS 2
%include "decide_rules.inc"
align 4
dr_fails:                               ; F_*, from 1: u32 status; code, param and message from here
    dd      0, 0, 0, 0
%assign DR_PASS 3
%include "decide_rules.inc"
%if D_SIZE > 49152
%error "the store of a connection (vec.asm VIN_CONN)"
%endif

; refuse with F_%1
%macro  REFUSE 1
    mov     eax, F_%1
    jmp     .refuse
%endmacro

extern utf8_ok, json_ok
extern k_memset, k_memeq, k_memcpy, js_ws, js_str, js_null, js_skip
extern msgs_keep, msgs_read, msgs_check, model_is, new_id, c_msgs, c_nmsg, c_id, api_vec_job, gen_error
extern conn_in, m_reset, m_s, m_n, m_end, vec_fail, vec_fail_job, json_room, model_json
extern seg_mark, seg_text_open, put_bytes, g_vtcb
extern engine_open, plat_clock_ns, plat_unix_time, plat_date, day_of
extern unused_scan, un_twice
extern rc_unavailable, rc_open, rc_close, zjson, rc_hex, sha256_init, sha256_update, sha256_final, js_bool
extern ob_reset, ob_s, ob_c, ob_u, ob_f64, ob_json, http_reply, g_ob_end, exp_exact
extern g_engine_info, g_ob, g_resp, s_ct_json, s_t_invalid
extern st_read, st_pick, st_put, st_size, s_st_code, s_st_param

section .text
global api_decide, decide_finalize, store_over

; api_decide(rdi = tcb, rsi = body, rdx = length)
; store_over(rdi = tcb): the request is over: what stands in front of its questions, how many there are too; of embeddings and rerank it
; is the first of their inputs, whose number was in the job
store_over:
    call    conn_in
    mov     rdi, rax
    mov     esi, OVER
    mov     edx, D_QS
    jmp     k_memset

api_decide:
    SAVE
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    lea     r13, [rsi + rdx]
    mov     [rel g_vtcb], rbx
    call    conn_in
    mov     rbp, rax
    mov     rdi, rax
    xor     esi, esi
    mov     edx, D_QS
    call    k_memset
    call    plat_clock_ns
    mov     [rbp + D_T0], rax
%if RECEIPTS
    lea     rdi, [rel g_dsha]           ; the body as received: the parser unescapes strings where they lie
    call    sha256_init
    lea     rdi, [rel g_dsha]
    mov     rsi, r12
    mov     rdx, r13
    sub     rdx, r12
    call    sha256_update
    lea     rdi, [rel g_dsha]
    lea     rsi, [rbp + D_INSHA]
    call    sha256_final
%endif
    mov     rdi, r12
    mov     rsi, r13
    sub     rsi, r12
    mov     edx, RF_DECIDE
    call    unused_scan
    cmp     qword [rel g_engine_info + EI_VOCAB], 0
    je      .not_found                  ; (echo)

    mov     rdi, r12
    mov     rsi, r13
    sub     rsi, r12
    call    utf8_ok
    test    eax, eax
    jz      .not_utf8
    mov     rdi, r12
    mov     rsi, r13
    sub     rsi, r12
    call    json_ok
    test    eax, eax
    jz      .bad_json
    WS
    EXPECT  '{'
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .key
    inc     r12
    jmp     .obj_done
.key:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    call    js_null
    test    eax, eax
    jnz     .next                       ; null: as if absent
    KEY     "messages", .k_messages
    KEY     "questions", .k_questions
    KEY     "input", .k_input
    KEY     "model", .k_model
    KEY     "receipt", .k_receipt
    KEY     "prompt_date", .k_date
    KEY     "steering", .k_steering
    call    js_skip                     ; anything else: passed over
    test    eax, eax
    jnz     .bad_json
    jmp     .next
.k_receipt:
    call    js_bool
    test    edx, edx
    jz      .bad_json
    mov     [rbp + D_RC], rax
    jmp     .next
.k_steering:
    call    st_read
    test    eax, eax
    jnz     .bad_json
    jmp     .next
.k_date:
    lea     r14, [rbp + D_DATE]
    jmp     .k_text
.k_model:
    lea     r14, [rbp + D_MODEL]
    jmp     .k_text
.k_input:
    lea     r14, [rbp + D_INPUT]
.k_text:
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     [r14], rax
    mov     [r14 + 8], rdx
    jmp     .next
.k_messages:
    call    msgs_read
    cmp     eax, 1
    jb      .next
    je      .bad_json
    jmp     .fail
.k_questions:
    call    qs_read
    test    eax, eax
    jnz     .bad_json
.next:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .key
    cmp     eax, '}'
    jne     .bad_json
.obj_done:
    WS
    cmp     r12, r13
    jne     .trailing
    cmp     dword [rel un_twice], 0
    jne     .doubled

    ; ---- checked in the server's order ----
    mov     rdi, [rbp + D_MODEL]
    mov     rsi, [rbp + D_MODEL + 8]
    call    model_is
    test    eax, eax
    jz      .no_model
    mov     rsi, [rbp + D_INPUT]
    test    rsi, rsi
    jz      .messages
    cmp     qword [rel c_nmsg], 0
    je      .input
    REFUSE  BOTH
.input:
    mov     rdx, [rbp + D_INPUT + 8]
    test    rdx, rdx
    jnz     .input_ok
    REFUSE  EMPTY
.input_ok:                              ; one message
    mov     rcx, [rel c_msgs]
    mov     qword [rcx + MSG_ROLE], ROLE_USER
    mov     [rcx + MSG_TEXT], rsi
    mov     [rcx + MSG_LEN], rdx
    mov     qword [rel c_nmsg], 1
.messages:
    call    msgs_check
    test    eax, eax
    jnz     .fail
    mov     rdx, [rel c_msgs]
    mov     [rbp + D_MSGS], rdx
    mov     rax, [rel c_nmsg]
    mov     [rbp + D_NMSG], rax
    dec     rax                         ; the last one opens a quotation that every question closes: the
    imul    rax, rax, MSG_SIZE          ; mark goes where the JSON string's own was (or a list's bracket)
    dec     qword [rdx + rax + MSG_TEXT]
    inc     qword [rdx + rax + MSG_LEN]
    mov     rax, [rdx + rax + MSG_TEXT]
    mov     byte [rax], '"'
    mov     rdi, [rbp + D_MSGS]         ; what the model's template does not take
    mov     rsi, [rbp + D_NMSG]
    mov     rdx, [rel g_resp]
    SIZE_OF rcx, W_MAXPAY, 0
    add     rcx, rdx
    xor     r8d, r8d
    call    engine_open
    test    rax, rax
    jns     .template_ok
    mov     r15, rdx
    mov     eax, F_TEMPLATE
.refuse_why:                            ; with the message at r15
    call    d_refusal
    mov     r8, r15
    jmp     .fail_typed
.template_ok:
    mov     rax, [rbp + D_NQ]
    dec     rax
    cmp     rax, Q_MAX
    jb      .qs_ok
    REFUSE  QUESTIONS
.qs_ok:
    cmp     qword [rbp + D_ERR], 0
    je      .each_ok
    call    q_fail
    jmp     .ret
.each_ok:
    cmp     qword [rbp + D_MARKS], W_MAXMARK
    jbe     .marks_ok
    REFUSE  MARKS
.marks_ok:
    call    day_settle
    test    eax, eax
    jnz     .refuse
    call    st_pick
    test    rax, rax
    jz      .steered
    mov     r8, rax
    mov     edi, 400
    lea     rdx, [rel s_st_code]
    lea     rcx, [rel s_st_param]
    jmp     .fail
.steered:
    lea     rdi, [rel g_d_gr]           ; what its block will take of the frame
    call    st_put
    lea     rdi, [rel g_d_gr]
    call    st_size
    mov     rdi, rbp                    ; does it fit?
    mov     rsi, [rel g_resp]
    SIZE_OF rdx, W_MAXPAY, 0
    add     rdx, rsi
    sub     rdx, rax
    call    decide_build
    test    rax, rax
    jnz     .fits
    REFUSE  LONG
.fits:
    call    answer_room
    cmp     rax, ANSWER_MAX
    jbe     .job
    REFUSE  ANSWER

.job:
    cmp     qword [rbp + D_RC], 0
    je      .rc_ok
    call    rc_unavailable
    test    rax, rax
    jz      .rc_ok
    mov     r15, rax
    mov     eax, F_RECEIPT
    jmp     .refuse_why
.rc_ok:
    call    new_id
    mov     r15, [rel c_nmsg]
    mov     rdi, rbx
    call    api_vec_job                 ; rax = job, or 0: the queue is full
    test    rax, rax
    jz      .full
    mov     r14, rax
    mov     qword [r14 + J_VKIND], VK_DECIDE
    lea     rdi, [r14 + J_V]            ; the messages, where a chat job keeps them
    mov     [rel c_nmsg], r15           ; (api_vec_job has cleared it)
    call    msgs_keep
    mov     [rbp + D_MSGS], rax
    lea     rdi, [r14 + J_GRV]
    call    st_put
    mov     dword [r14 + J_GRV + GR_KIND], GK_SCORE
    lea     rax, [rel decide_build]
    mov     [r14 + J_GRV + GR_BUILD], rax
    lea     rax, [rel decide_result]
    mov     [r14 + J_GRV + GR_RESULT], rax
    mov     [r14 + J_GRV + GR_CTX], rbp
    mov     qword [r14 + J_GRV + GR_EMIT], 0
    jmp     .ret
.full:
    REFUSE  QUEUE

.doubled:
    REFUSE  DOUBLED
.trailing:
    REFUSE  TRAILING
.bad_json:
    REFUSE  JSON
.not_utf8:
    REFUSE  UTF8
.no_model:
    REFUSE  MODEL
.not_found:
    REFUSE  ENGINE
.refuse:
    call    d_refusal
    jmp     .fail_typed
.fail:                                  ; msgs_read, msgs_check: edi = status, rdx code, rcx param, r8 message
    lea     rsi, [rel s_t_invalid]
.fail_typed:
    call    own_field
    call    vec_fail
.ret:
    add     rsp, 8
    RESTORE
    ret

; day_settle (rbp = store) -> eax = 0 and D_DAY, the day that the prompt carries: the one asked for, or today,
; once, so that the prompt and its receipt name the same; or F_*
day_settle:
    sub     rsp, 8
    mov     rdi, [rbp + D_DATE]
    mov     rsi, [rbp + D_DATE + 8]
    mov     rax, [rel g_engine_info + EI_TMPL]
    cmp     eax, KIND_GPTOSS
    je      .has
    cmp     eax, KIND_MUSE
    je      .has
    xor     eax, eax
    mov     ecx, F_NODATE
    test    rdi, rdi
    cmovnz  eax, ecx
    jmp     .r
.has:
    test    rdi, rdi
    jz      .today
    call    day_of
    mov     ecx, F_DATE
    test    eax, eax
    jnz     .day
    mov     eax, ecx
    jmp     .r
.today:
    call    plat_unix_time
    xor     edx, edx
    mov     ecx, 86400
    div     rcx
.day:
    mov     [rbp + D_DAY], rax
    xor     eax, eax
.r: add     rsp, 8
    ret

; d_refusal(eax = F_*) -> edi = status, rsi = type, rdx = code, rcx = param, r8 = message. Leaf; clobbers rax
d_refusal:
    shl     eax, 4
    lea     rcx, [rel dr_fails]
    add     rax, rcx
    mov     edi, [rax]
    movsxd  rdx, dword [rax + 4]
    movsxd  r8, dword [rax + 12]
    movsxd  rax, dword [rax + 8]
    add     rdx, rcx
    add     r8, rcx
    add     rcx, rax
    lea     rsi, [rel s_t_invalid]
    cmp     edi, 500
    jb      .r
    lea     rsi, [rel s_t_server]
.r: ret

; own_field(rcx = param, rbp = store) -> rcx = "input" for "messages", if that is what the request had. Leaf
own_field:
    test    rcx, rcx
    jz      .r
    cmp     word [rcx], 'me'            ; (not model)
    jne     .r
    cmp     qword [rbp + D_INPUT], 0
    je      .r
    lea     rcx, [rel s_input]
.r: ret

; q_fail (rbp = store): the refusal D_ERR, with the question's (and the option's) place as its param
q_fail:
    sub     rsp, 8
    call    m_reset
    lea     rdi, [rel t_question]
    call    m_s
    mov     rdi, [rbp + D_ERR_Q]
    call    m_n
    mov     eax, [rbp + D_ERR]
    call    d_refusal
    mov     rdi, rcx
    call    m_s
    cmp     qword [rbp + D_ERR], F_OPTION
    jb      .named
    mov     rdi, [rbp + D_ERR_O]
    call    m_n
    lea     rdi, [rel t_close]
    call    m_s
.named:
    call    m_end
    mov     [rsp], rax
    mov     eax, [rbp + D_ERR]
    call    d_refusal
    mov     rcx, [rsp]
    add     rsp, 8
    jmp     vec_fail

; ----------------------------------------------------------------------------
; qs_read: the cursor on the value of "questions" -> eax = 0, or 1: not what JSON
; or the field's type allows. Every question is read and checked as it ends; the
; first that is wrong is noted (D_ERR), since other fields' errors come first.
; ----------------------------------------------------------------------------
qs_read:
    push    r14
    push    r15
    push    rbx
    xor     eax, eax
    mov     [rbp + D_NQ], rax
    mov     [rbp + D_NOPT], rax
    mov     [rbp + D_MARKS], rax
    mov     [rbp + D_ERR], rax
    EXPECT  '['
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], ']'
    jne     .q
    inc     r12
    jmp     .ok
.q: lea     rdi, [rel g_q]
    xor     esi, esi
    mov     edx, Q_SIZE
    call    k_memset
    WS
    call    js_null
    test    eax, eax
    jnz     .q_end
    EXPECT  '{'
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .key
    inc     r12
    jmp     .q_end
.key:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    call    js_null
    test    eax, eax
    jnz     .next
    lea     rbx, [rel g_q + Q_ID]
    KEY     "id", .text
    lea     rbx, [rel g_q + Q_PROMPT]
    KEY     "prompt", .text
    lea     rbx, [rel g_q + Q_TYPE]
    KEY     "type", .text
    KEY     "options", .options
    call    js_skip
    test    eax, eax
    jnz     .bad_json
    jmp     .next
.text:
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     [rbx], rax
    mov     [rbx + 8], rdx
.next:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .key
    cmp     eax, '}'
    jne     .bad_json
.q_end:
    mov     rdi, [rbp + D_NQ]
    inc     qword [rbp + D_NQ]
    cmp     rdi, Q_MAX
    jae     .sep
    cmp     qword [rbp + D_ERR], 0
    jne     .sep
    call    q_check
.sep:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .q
    cmp     eax, ']'
    jne     .bad_json
.ok:
    xor     eax, eax
    jmp     .r
.bad_json:
    mov     eax, 1
.r: pop     rbx
    pop     r15
    pop     r14
    ret

.options:                               ; behind the options that are kept; past OPT_MAX only counted
    mov     qword [rel g_q + Q_NOPT], 0
    EXPECT  '['
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], ']'
    jne     .o
    inc     r12
    jmp     .next
.o: WS
    call    js_null                     ; null: ""
    xor     edx, edx
    test    eax, eax
    jnz     .o_put
    call    js_str
    test    rax, rax
    jz      .bad_json
.o_put:
    mov     rcx, [rel g_q + Q_NOPT]
    inc     qword [rel g_q + Q_NOPT]
    cmp     rcx, OPT_MAX
    jae     .o_sep
    add     rcx, [rbp + D_NOPT]
    shl     rcx, 4
    mov     [rbp + rcx + D_OPTS], rax
    mov     [rbp + rcx + D_OPTS + 8], rdx
.o_sep:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .o
    cmp     eax, ']'
    je      .next
    jmp     .bad_json

; q_check(rdi = index, below Q_MAX; g_q the question): checked as the server does and kept, or D_ERR
; r12 = its record, r13 = its options, r14 = how many, r15 = the option looked at, rbx = an earlier one
q_check:
    SAVE
    sub     rsp, 8
    mov     rbx, rdi
    imul    r12, rdi, Q_SIZE
    lea     r12, [rbp + r12 + D_QS]
    mov     rdi, r12
    lea     rsi, [rel g_q]
    mov     edx, Q_SIZE
    call    k_memcpy
    xor     r15d, r15d
    cmp     qword [r12 + Q_ID + 8], 0
    jne     .named
    lea     rdi, [r12 + Q_NAME]         ; q1, q2, ...
    mov     [r12 + Q_ID], rdi
    mov     byte [rdi], 'q'
    lea     eax, [rbx + 1]
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    mov     esi, 1
    test    eax, eax
    jz      .ones
    add     al, '0'
    mov     [rdi + rsi], al
    inc     esi
.ones:
    add     dl, '0'
    mov     [rdi + rsi], dl
    inc     esi
    mov     [r12 + Q_ID + 8], rsi
.named:
    mov     rdi, [r12 + Q_ID]
    mov     rsi, [r12 + Q_ID + 8]
    call    text_ok
    mov     ecx, F_FFFD
    jc      .err
    lea     r14, [rbp + D_QS]
.id:
    cmp     r14, r12
    jae     .id_ok
    mov     rdi, r14
    mov     rsi, r12
    call    d_same
    mov     ecx, F_ID2
    je      .err
    add     r14, Q_SIZE
    jmp     .id
.id_ok:
    mov     r13, [rbp + D_NOPT]
    mov     [r12 + Q_OPT], r13
    shl     r13, 4
    lea     r13, [rbp + r13 + D_OPTS]
    mov     r14, [r12 + Q_NOPT]
    mov     rax, [r12 + Q_TYPE]
    mov     rdx, [r12 + Q_TYPE + 8]
    test    rdx, rdx
    jz      .choice
    cmp     rdx, 4
    jne     .not_bool
    cmp     dword [rax], 'bool'
    jne     .not_bool
    mov     ecx, F_BOOL
    test    r14, r14
    jnz     .err
    lea     rax, [rel t_yes]
    mov     [r13], rax
    mov     qword [r13 + 8], 3
    lea     rax, [rel t_no]
    mov     [r13 + 16], rax
    mov     qword [r13 + 24], 2
    mov     r14d, 2
    mov     [r12 + Q_NOPT], r14
    jmp     .o
.not_bool:
    mov     ecx, F_TYPE
    cmp     rdx, 6
    jne     .err
    cmp     dword [rax], 'choi'
    jne     .err
    cmp     word [rax + 4], 'ce'
    jne     .err
.choice:
    mov     ecx, F_COUNT
    lea     rax, [r14 - 2]
    cmp     rax, OPT_MAX - 2
    ja      .err
.o: mov     rax, r15
    shl     rax, 4
    mov     rdi, [r13 + rax]
    mov     rsi, [r13 + rax + 8]
    mov     ecx, F_OPTION
    lea     rax, [rsi - 1]
    cmp     rax, OPT_BYTES
    jae     .err
.byte:
    movzx   eax, byte [rdi + rsi - 1]
    test    eax, eax                    ; no NUL
    jz      .err
    cmp     eax, ' '
    je      .blank
    sub     eax, `\t`
    cmp     eax, 1                      ; \t, \n
    ja      .byte_ok
.blank:
    mov     qword [r12 + Q_BLANK], 1
.byte_ok:
    dec     rsi
    jnz     .byte
    mov     rax, r15
    shl     rax, 4
    mov     rsi, [r13 + rax + 8]
    call    text_ok
    mov     ecx, F_OPTION
    jc      .err
    mov     rbx, r15
.twice:
    sub     rbx, 1
    jb      .o_ok
    mov     rdi, rbx
    shl     rdi, 4
    add     rdi, r13
    mov     rsi, r15
    shl     rsi, 4
    add     rsi, r13
    call    d_same
    mov     ecx, F_TWICE
    je      .err
    jmp     .twice
.o_ok:
    inc     r15
    cmp     r15, r14
    jb      .o
    lea     rax, [r14 + 1]
    add     [rbp + D_MARKS], rax
    add     r14, [rbp + D_NOPT]
    cmp     r14, W_MAXMARK              ; more than there may be: the next ones' go in the same place
    ja      .r
    mov     [rbp + D_NOPT], r14
    jmp     .r
.err:
    mov     [rbp + D_ERR], rcx
    mov     [rbp + D_ERR_O], r15
    mov     rax, [rbp + D_NQ]
    dec     rax
    mov     [rbp + D_ERR_Q], rax
.r: add     rsp, 8
    RESTORE
    ret

; d_same(rdi, rsi -> text, length) -> ZF: the same bytes
d_same:
    mov     rdx, [rdi + 8]
    cmp     rdx, [rsi + 8]
    jne     .r
    mov     rdi, [rdi]
    mov     rsi, [rsi]
    sub     rsp, 8
    call    k_memeq
    add     rsp, 8
    cmp     eax, 1
.r: ret

; text_ok(rdi = bytes, rsi = length) -> CF: not UTF-8, or with a U+FFFD, which is what a JSON
; reader makes of what is none. Clobbers rax, rcx, rdx, rsi, rdi, r8.
text_ok:
    add     rsi, rdi
.l: cmp     rdi, rsi
    jae     .r                          ; (CF 0)
    movzx   eax, byte [rdi]
    inc     rdi
    cmp     eax, 0x80
    jb      .l
    mov     edx, 1                      ; bytes that follow
    mov     ecx, 0x80                   ; the least number of that length
    sub     eax, 0xC0
    jb      .r
    cmp     eax, 0x20
    jb      .more
    mov     edx, 2
    mov     ecx, 0x800
    sub     eax, 0x20
    cmp     eax, 0x10
    jb      .more
    mov     edx, 3
    mov     ecx, 0x10000
    sub     eax, 0x10
    cmp     eax, 8
    jae     .bad
.more:
    cmp     rdi, rsi
    jae     .bad
    movzx   r8d, byte [rdi]
    inc     rdi
    xor     r8d, 0x80
    cmp     r8d, 0x40
    jae     .bad
    shl     eax, 6
    or      eax, r8d
    dec     edx
    jnz     .more
    cmp     eax, ecx
    jb      .r
    cmp     eax, 0xFFFD
    je      .bad
    cmp     eax, 0x10FFFF
    ja      .bad
    shr     eax, 11
    cmp     eax, 0x1B                   ; a surrogate
    jne     .l
.bad:
    stc
.r: ret

; answer_room (rbp = store) -> rax = at least the bytes of the answer's questions
answer_room:
    push    r12
    push    r13
    push    r14
    xor     r14d, r14d
    lea     r12, [rbp + D_QS]
    mov     r13, [rbp + D_NQ]
.q: mov     rdi, [r12 + Q_ID]
    mov     rsi, [r12 + Q_ID + 8]
    call    json_room
    lea     r14, [r14 + rax + 2048]     ; (with the choice, and what is the same for each)
    add     r12, Q_SIZE
    dec     r13
    jnz     .q
    lea     r12, [rbp + D_OPTS]
    mov     r13, [rbp + D_NOPT]
.o: mov     rdi, [r12]
    mov     rsi, [r12 + 8]
    call    json_room
    lea     rax, [rax + rax * 2 + 96]   ; three times, with a number each
    add     r14, rax
    add     r12, 16
    dec     r13
    jnz     .o
    mov     rax, r14
    pop     r14
    pop     r13
    pop     r12
    ret

; ----------------------------------------------------------------------------
; decide_build(rdi = store, rsi = dst, rdx = end) -> rax = end of the SCORE payload, 0: it does
; not fit. One question: its text and the reply's start are part of
; the shared prompt; several: each has them in its group.
; rbx = store, rbp = write pointer, r13 = end, r14 = question, r15 = questions left, r12 = segments
; ----------------------------------------------------------------------------
decide_build:
    SAVE
    sub     rsp, 8
    mov     rbx, rdi
    mov     [rsp], rsi
    mov     r13, rdx
    xor     eax, eax
    mov     [rbx + D_GOT_Q], rax
    mov     [rbx + D_GOT_O], rax
    mov     [rbx + D_BAD], rax
    mov     [rbx + D_SEGS], rax
    call    plat_clock_ns
    mov     [rbx + D_SENT], rax
    mov     rdi, [rbx + D_MSGS]
    mov     rsi, [rbx + D_NMSG]
    mov     rdx, [rsp]
    add     rdx, 16
    mov     rcx, r13
    mov     r8, [rbx + D_DAY]
    call    engine_open                 ; rax = end, rdx = the reply's part, ecx, r8d = segments before, in it
    test    rax, rax
    jle     .none
    mov     rbp, rdx
    mov     r12d, ecx
    mov     [rel g_reply_segs], r8
    mov     rsi, rdx
    sub     rax, rdx
    cmp     rax, REPLY_MAX
    ja      .none
    mov     [rel g_reply_len], rax
    mov     rdx, rax
    lea     rdi, [rel g_reply]
    call    k_memcpy
    lea     r14, [rbx + D_QS]
    mov     r15, [rbx + D_NQ]
    cmp     r15, 1
    jne     .q
    call    put_own
    jc      .none
    call    put_group
    jc      .none
    call    put_cands
    jc      .none
    jmp     .end
.q: call    put_group
    jc      .none
    call    put_own
    jc      .none
    call    put_cands
    jc      .none
    add     r14, Q_SIZE
    dec     r15
    jnz     .q
.end:
    mov     [rbx + D_SEGS], r12
    mov     rcx, [rsp]
    mov     dword [rcx], 0              ; flags
    mov     [rcx + 4], r12d             ; segments
    mov     qword [rcx + 8], 0
    mov     rax, rbp
    jmp     .ret
.none:
    xor     eax, eax
.ret:
    add     rsp, 8
    RESTORE
    ret

; the parts of decide_build, with its registers; CF: there is no room
d_room:                                   ; for rax bytes
    mov     rcx, r13
    sub     rcx, rbp
    cmp     rcx, rax
    ret
first_option:                           ; rdx = the question's first option, rcx = how many
    mov     rdx, [r14 + Q_OPT]
    shl     rdx, 4
    lea     rdx, [rbx + rdx + D_OPTS]
    mov     rcx, [r14 + Q_NOPT]
    ret
put_group:
    mov     eax, 8
    call    d_room
    jc      .r
    inc     r12
    mov     edi, SEG_GROUP
    call    seg_mark
    clc
.r: ret
put_own:                                ; the question's text and the reply's start
    push    r15
    push    rbx
    push    r12
    mov     r15d, t_word_len
    mov     ecx, t_these_len
    cmp     qword [r14 + Q_BLANK], 0
    cmovne  r15d, ecx
    mov     rax, [r14 + Q_PROMPT + 8]
    cmp     rax, 1                      ; (and a space behind it)
    sbb     rax, -1
    add     r15, rax
    call    first_option
    lea     r15, [r15 + rcx * 2 + 4]    ; the quotation's end; ", ", " or " (2 more) and "."
.len:
    add     r15, [rdx + 8]
    add     rdx, 16
    dec     rcx
    jnz     .len
    mov     rax, [rel g_reply_len]
    lea     rax, [rax + r15 + 8]
    call    d_room
    jc      .r
    mov     edi, r15d
    call    seg_text_open
    lea     rdi, [rel s_quote]
    mov     esi, 3
    call    put_bytes
    mov     rsi, [r14 + Q_PROMPT + 8]
    test    rsi, rsi
    jz      .how
    mov     rdi, [r14 + Q_PROMPT]
    call    put_bytes
    mov     byte [rbp], ' '
    inc     rbp
.how:
    lea     rdi, [rel t_word]
    mov     esi, t_word_len
    cmp     qword [r14 + Q_BLANK], 0
    je      .how_put
    lea     rdi, [rel t_these]
    mov     esi, t_these_len
.how_put:
    call    put_bytes
    call    first_option
    mov     r12, rdx
    mov     rbx, rcx
.o: mov     rdi, [r12]
    mov     rsi, [r12 + 8]
    call    put_bytes
    add     r12, 16
    dec     rbx
    jz      .dot
    cmp     rbx, 1
    je      .last
    mov     word [rbp], ', '
    add     rbp, 2
    jmp     .o
.last:
    mov     dword [rbp], ' or '
    add     rbp, 4
    jmp     .o
.dot:
    mov     byte [rbp], '.'
    inc     rbp
    lea     rdi, [rel g_reply]
    mov     rsi, [rel g_reply_len]
    call    put_bytes
    clc
.r: pop     r12
    pop     rbx
    pop     r15
    jc      .none
    add     r12, [rel g_reply_segs]
    add     r12, 1                      ; (CF 0)
.none:
    ret
put_cands:
    push    r15
    push    rbx
    sub     rsp, 8
    xor     eax, eax
    cmp     qword [rel g_engine_info + EI_TMPL], KIND_MISTRAL
    sete    al
    mov     [rsp], rax                  ; a space in front, or none
    call    first_option
    mov     rbx, rdx
    mov     r15, rcx
.o: mov     rax, [rbx + 8]
    add     rax, [rsp]
    add     rax, 8 + 8
    call    d_room
    jc      .r
    mov     edi, SEG_CAND
    call    seg_mark
    mov     edi, [rsp]
    add     edi, [rbx + 8]
    call    seg_text_open
    add     r12, 2
    cmp     qword [rsp], 0
    je      .text
    mov     byte [rbp], ' '
    inc     rbp
.text:
    mov     rdi, [rbx]
    mov     rsi, [rbx + 8]
    call    put_bytes
    add     rbx, 16
    dec     r15
    jnz     .o
    clc
.r: lea     rsp, [rsp + 8]              ; (CF stays)
    pop     rbx
    pop     r15
    ret

; decide_result(rdi = store, esi = frame type, rdx = payload, ecx = length): a score, in the order of the
; questions and their options
decide_result:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    cmp     esi, WT_SCORED
    jne     .bad
    cmp     ecx, 24
    jne     .bad
    mov     r12, [rbx + D_GOT_Q]
    cmp     r12, [rbx + D_NQ]
    jae     .bad
    cmp     r12d, [rdx]
    jne     .bad
    imul    r12, r12, Q_SIZE
    lea     r12, [rbx + r12 + D_QS]
    mov     rax, [rbx + D_GOT_O]
    cmp     eax, [rdx + 4]
    jne     .bad
    mov     rsi, [r12 + Q_OPT]
    add     rsi, rax
    mov     rdi, [rdx + 16]
    mov     [rbx + rsi * 8 + D_LP], rdi
    mov     edi, [rdx + 8]
    mov     [rbx + rsi * 4 + D_NT], edi
    inc     rax
    mov     [rbx + D_GOT_O], rax
    cmp     rax, [r12 + Q_NOPT]
    jb      .r
    mov     qword [rbx + D_GOT_O], 0
    inc     qword [rbx + D_GOT_Q]
    call    plat_clock_ns
    mov     [r12 + Q_AT], rax
    jmp     .r
.bad:
    mov     qword [rbx + D_BAD], 1
.r: xor     eax, eax
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; append the text %1 to the answer
%macro  OBS 1
    lea     rdi, [rel %1]
    call    ob_q
%endmacro

; ----------------------------------------------------------------------------
; decide_finalize(rdi = job): the answer or the error, the job entered (api.asm job_finalize)
; rbx = job, rbp = store, r12 = question, r13 = questions left, r14 = when the one before was done
; ----------------------------------------------------------------------------
decide_finalize:
    SAVE
    sub     rsp, 8
    mov     rbx, rdi
    movsxd  rax, dword [rbx + J_GRV + GR_STATUS]
    test    rax, rax
    jz      .ok
    lea     rbp, [rbx + J_GRV]          ; gen_error reads GR_ERRMSG at rbp
    call    gen_error                   ; edi status, rsi type, rdx code, rcx param, r8 message
    mov     rbp, [rbx + J_GRV + GR_CTX]
    call    own_field
    jmp     .fail
.ok:
    mov     rbp, [rbx + J_GRV + GR_CTX]
    mov     r13, [rbp + D_NQ]
    cmp     dword [rbx + J_GRV + GR_WSTOP], WS_SCORED
    jne     .engine
    cmp     [rbp + D_GOT_Q], r13
    jne     .engine
    cmp     qword [rbp + D_BAD], 0
    je      .answer
.engine:
    mov     eax, F_SCORES
    call    d_refusal
.fail:
    xor     eax, eax
    cmp     byte [rcx], 0               ; "" -> no param
    cmove   rcx, rax
    call    vec_fail_job
    jmp     .ret
.answer:
    call    ob_reset
    OBS     j_created
    call    plat_unix_time
    mov     [rbp + D_CREATED], rax
    mov     rdi, rax
    call    ob_u
    OBS     j_decisions
    mov     rax, [rel g_ob]
    dec     rax
    mov     [rel g_hashed], rax
%if RECEIPTS
    lea     rdi, [rel g_dsha]
    call    sha256_init
%endif
    lea     r12, [rbp + D_QS]
    mov     r14, [rbp + D_SENT]
    add     r14, [rbx + J_GRV + GR_PREFILL_NS]
.q: call    scores
    OBS     j_choice
    mov     rdi, [rel g_best]
    call    put_option
    OBS     j_id
    mov     rdi, [r12 + Q_ID]
    mov     rsi, [r12 + Q_ID + 8]
    call    ob_json
    OBS     j_index
    mov     rdi, [rel g_best]
    call    ob_u
    OBS     j_logprobs
    lea     r15, [rel put_lp]
    call    put_map
    OBS     j_ms
    mov     rdi, [rel g_ob]
    sub     rdi, 6                      ; without the "ms" and its number
    call    hash_to
    mov     rdi, [r12 + Q_AT]           ; from the last score of the question before, or from the end of the
    mov     rax, rdi                    ; shared prompt; a single question: the engine's time
    sub     rdi, r14
    mov     r14, rax
    cmp     qword [rbp + D_NQ], 1
    jne     .ms
    mov     rdi, [rbx + J_GRV + GR_PREFILL_NS]
    add     rdi, [rbx + J_GRV + GR_DECODE_NS]
.ms:
    call    put_ms
    mov     rax, [rel g_ob]
    mov     [rel g_hashed], rax
    OBS     j_mass
    movsd   xmm0, [rel g_mass]
    call    put_num
    OBS     j_probs
    lea     r15, [rel put_p]
    call    put_map
    OBS     j_tokens
    lea     r15, [rel put_nt]
    call    put_map
    OBS     j_next
    add     r12, Q_SIZE
    dec     r13
    jz      .end
    mov     edi, ','
    call    ob_c
    jmp     .q
.end:
    OBS     j_decide
    mov     rdi, [rel g_ob]
    sub     rdi, j_decide_len - 1       ; up to the ]
    call    hash_to
    lea     rdi, [rel c_id]
    call    ob_s
    OBS     j_model
    call    model_json
    OBS     j_object
%if RECEIPTS
    cmp     qword [rbp + D_RC], 0
    je      .timing
    call    put_receipt
%endif
.timing:
    OBS     j_prefill
    mov     rdi, [rbx + J_GRV + GR_PREFILL_NS]
    call    put_ms
    OBS     j_queue
    mov     rdi, [rbp + D_SENT]
    sub     rdi, [rbp + D_T0]
    call    put_ms
    OBS     j_score
    mov     rdi, [rbx + J_GRV + GR_DECODE_NS]
    call    put_ms
    OBS     j_total
    call    plat_clock_ns
    mov     rdi, rax
    sub     rdi, [rbp + D_T0]
    call    put_ms
    OBS     j_passes
    mov     rdi, [rbx + J_GRV + GR_NPROMPT]
    call    ob_u
    OBS     j_prompt
    mov     rdi, [rbx + J_GRV + GR_NPROMPT]
    call    ob_u
    OBS     j_next
    mov     edi, 10
    call    ob_c
    mov     edi, 200
    lea     rsi, [rel s_ct_json]
    xor     edx, edx
    call    http_reply
.ret:
    add     rsp, 8
    RESTORE
    ret

; hash_to(rdi = end): what the answer has from g_hashed up to there goes into the decisions' fingerprint
%if RECEIPTS
hash_to:
    cmp     qword [rel g_ob_end], 0     ; (an answer that is full has no such part)
    je      .r
    mov     rsi, [rel g_hashed]
    mov     rdx, rdi
    sub     rdx, rsi
    lea     rdi, [rel g_dsha]
    jmp     sha256_update
.r: ret
%else
hash_to:
    ret
%endif

; put_receipt(rbx = job, rbp = store): the receipt, as server/decide_receipt.go has it, for the decisions hashed
; into g_dsha
%if RECEIPTS
put_receipt:
    sub     rsp, 40                     ; a digest
    mov     edi, ','
    call    ob_c
    lea     rdi, [rbx + J_GRV]
    call    rc_open
    OBS     r_route
    lea     rsi, [rbp + D_INSHA]
    call    rc_hex
    OBS     r_prompt
    mov     rdi, [rbx + J_GRV + GR_NPROMPT]
    call    ob_u
    OBS     r_settings
    mov     edi, [rbp + D_DAY]
    test    edi, edi
    jz      .no_day
    mov     rsi, rsp
    call    plat_date
    mov     byte [rsp + 10], 0
    OBS     r_date
    mov     rdi, rsp
    call    ob_s
    OBS     r_date_end
.no_day:
    OBS     r_context
    mov     rdi, [rel g_engine_info + EI_CTX]
    call    ob_u
    OBS     r_kv
    mov     rdi, [rel g_engine_info + EI_EXACT]
    call    zjson
    OBS     r_output
    mov     rdi, [rbp + D_NQ]
    call    ob_u
    OBS     r_sum
    lea     rdi, [rel g_dsha]
    mov     rsi, rsp
    call    sha256_final
    mov     rsi, rsp
    call    rc_hex
    OBS     r_end
    mov     rdi, [rbp + D_CREATED]
    call    rc_close
    add     rsp, 40
    ret
%endif

; ob_q(rdi = text, NUL-terminated): it, with a quotation mark for each '. Clobbers rax, rcx, rdi
ob_q:
    mov     rcx, rdi
.l: movzx   edi, byte [rcx]
    inc     rcx
    test    edi, edi
    jz      .r
    cmp     edi, "'"
    jne     .c
    mov     edi, '"'
.c: call    ob_c
    jmp     .l
.r: ret

; put_ms(rdi = ns): milliseconds; below 0: 0
put_ms:
    xor     eax, eax
    test    rdi, rdi
    cmovs   rdi, rax
    cvtsi2sd xmm0, rdi
    divsd   xmm0, [rel d_1e6]
; put_num(xmm0): as encoding/json writes a float64
put_num:
    movq    rdi, xmm0
    jmp     ob_f64

; put_option (rbp = store, r12 = question, rdi = option): it as a JSON string
put_option:
    add     rdi, [r12 + Q_OPT]
    shl     rdi, 4
    mov     rsi, [rbp + rdi + D_OPTS + 8]
    mov     rdi, [rbp + rdi + D_OPTS]
    jmp     ob_json

; put_map(r15 = what writes the value of option rdi): "option":value, in the order of g_order
put_map:
    push    r13
    push    r14
    sub     rsp, 8
    xor     r13d, r13d
.l: lea     rax, [rel g_order]
    movzx   r14d, byte [rax + r13]
    mov     rdi, r14
    call    put_option
    mov     edi, ':'
    call    ob_c
    mov     rdi, r14
    call    r15
    inc     r13
    cmp     r13, [r12 + Q_NOPT]
    jae     .r
    mov     edi, ','
    call    ob_c
    jmp     .l
.r: add     rsp, 8
    pop     r14
    pop     r13
    ret
put_p:
    lea     rax, [rel g_p]
    movsd   xmm0, [rax + rdi * 8]
    jmp     put_num
put_nt:
    add     rdi, [r12 + Q_OPT]
    mov     edi, [rbp + rdi * 4 + D_NT]
    jmp     ob_u
put_lp:                                 ; not a number, below -9999 or infinite: -9999
    add     rdi, [r12 + Q_OPT]
    movsd   xmm0, [rbp + rdi * 8 + D_LP]
    ucomisd xmm0, [rel d_least]
    jb      .least                      ; (or unordered)
    ucomisd xmm0, [rel d_inf]
    jne     put_num
.least:
    movsd   xmm0, [rel d_least]
    jmp     put_num

; scores (r12 = question): g_best, g_p, g_mass (server/decide.go decision) and g_order, its options in the order
; of their bytes. g_m = the largest log-probability, g_sum = the options' sum over it
; r13 = their log-probabilities, r14 = how many
scores:
    push    r13
    push    r14
    push    r15
    mov     r14, [r12 + Q_NOPT]
    mov     r13, [r12 + Q_OPT]
    lea     r13, [rbp + r13 * 8 + D_LP]
    xor     eax, eax
    mov     [rel g_best], rax
    mov     [rel g_sum], rax
    movsd   xmm1, [rel d_minf]
.max:
    movsd   xmm0, [r13 + rax * 8]
    ucomisd xmm0, xmm1
    jbe     .max_n                      ; (or unordered)
    movapd  xmm1, xmm0
    mov     [rel g_best], rax
.max_n:
    inc     rax
    cmp     rax, r14
    jb      .max
    movsd   [rel g_m], xmm1
    xor     r15d, r15d
.exp:
    movsd   xmm0, [r13 + r15 * 8]
    subsd   xmm0, [rel g_m]
    call    exp_exact
    lea     rax, [rel g_p]
    movsd   [rax + r15 * 8], xmm0
    addsd   xmm0, [rel g_sum]
    movsd   [rel g_sum], xmm0
    inc     r15
    cmp     r15, r14
    jb      .exp
    lea     rax, [rel g_p]
    xor     ecx, ecx
.div:
    movsd   xmm0, [rax + rcx * 8]
    divsd   xmm0, [rel g_sum]
    call    .number
    movsd   [rax + rcx * 8], xmm0
    inc     rcx
    cmp     rcx, r14
    jb      .div
    movsd   xmm0, [rel g_m]
    call    exp_exact
    mulsd   xmm0, [rel g_sum]
    call    .number
    minsd   xmm0, [rel d_one]
    movsd   [rel g_mass], xmm0
    xor     r15d, r15d                  ; an insertion sort
    lea     r8, [rel g_order]
.s: mov     rcx, r15
.s1:
    test    rcx, rcx
    jz      .put
    movzx   edi, byte [r8 + rcx - 1]
    call    .before
    jae     .put
    mov     al, [r8 + rcx - 1]
    mov     [r8 + rcx], al
    dec     rcx
    jmp     .s1
.put:
    mov     [r8 + rcx], r15b
    inc     r15
    cmp     r15, r14
    jb      .s
    pop     r15
    pop     r14
    pop     r13
    ret
.number:                                ; xmm0, or 0 if it is none
    ucomisd xmm0, xmm0
    jnp     .is
    xorpd   xmm0, xmm0
.is:
    ret
.before:                                ; CF: option r15's bytes sort before option rdi's
    add     rdi, [r12 + Q_OPT]
    shl     rdi, 4
    mov     rsi, [r12 + Q_OPT]
    add     rsi, r15
    shl     rsi, 4
    mov     r10, [rbp + rdi + D_OPTS + 8]
    mov     r11, [rbp + rsi + D_OPTS + 8]
    mov     rdi, [rbp + rdi + D_OPTS]
    mov     rsi, [rbp + rsi + D_OPTS]
    xor     r9d, r9d
.b: cmp     r9, r10
    jae     .no                         ; the other one is over: it is not longer
    cmp     r9, r11
    jae     .yes
    movzx   eax, byte [rsi + r9]
    movzx   edx, byte [rdi + r9]
    inc     r9
    cmp     eax, edx
    je      .b
    ret
.yes:
    stc
    ret
.no:
    clc
    ret

section .rodata
align 8
d_1e6:          dq 1e6
d_one:          dq 1.0
d_least:        dq -9999.0
d_inf:          dq 0x7FF0000000000000
d_minf:         dq 0xFFF0000000000000
s_quote:        db `"\n\n`
s_t_server:     db "server_error", 0
s_input:        db "input", 0

section .bss
alignb 8
alignb 16
g_reply:        resb REPLY_MAX
g_p:            resq OPT_MAX
g_order:        resb OPT_MAX
alignb 16

; of the request that is being read (bm.inc)
section request nobits alloc noexec write align=16
alignb 16
g_d_gr:         resb GR_SIZE            ; the request's steering, until it is a job
g_q:            resb Q_SIZE             ; the question being read
g_dsha:         resb SHA_SIZE           ; the hash of the request, then of the decisions

; of the answer that is being written (bm.inc)
section pass nobits alloc noexec write align=16
alignb 16
g_reply_len:    resq 1                  ; what closes the user's turn and starts the reply (decide_build)
g_reply_segs:   resq 1
g_best:         resq 1
g_m:            resq 1
g_sum:          resq 1
g_mass:         resq 1
g_hashed:       resq 1
%endif                                  ; DECIDE
