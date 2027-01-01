; ============================================================================
; msgs.asm -- the "messages" and the "model" of a request's JSON, for the routes that take a
; conversation (api.asm, decide.asm): read where they lie, checked as server/api.go does.
; r12 = JSON cursor, r13 = end of the body.
; A port of aarch64/baremetal/platform/msgs.s.
; ============================================================================

%define REQ_MACROS
%include "bm.inc"

extern k_memeq, k_memcpy, k_strlen, plat_alloc, js_ws, js_str, js_null, js_skip, ob_s, ob_c, ob_u, ob_into, ob_back, g_engine_info

%define PARAM_SIZE      48              ; "messages[N].content", with its zero byte

section .text
global msgs_read, msgs_check, msgs_init, msgs_keep, model_is, c_msgs, c_nmsg
HAS_MORE

; model_is(rdi = text, rsi = length) -> eax = 1: a request that names it is for this server ("": any)
model_is:
    mov     eax, 1
    test    rsi, rsi
    jz      .r
    push    r14
    push    r15
    push    rbx
    mov     r14, rdi
    mov     r15, rsi
    mov     rbx, [rel g_engine_info + EI_NAME]
    mov     rdi, rbx
    call    k_strlen
    xor     ecx, ecx
    cmp     rax, r15
    jne     .no
    mov     rdi, rbx
    mov     rsi, r14
    mov     rdx, r15
    call    k_memeq
    mov     ecx, eax
.no:
    mov     eax, ecx
    pop     rbx
    pop     r15
    pop     r14
.r: ret

; msgs_check() -> eax = 0, or 2 and a refusal (msgs_read) of the messages that were read
msgs_check:
    mov     rax, [rel c_nmsg]
    test    rax, rax
    jnz     .last
    FAIL    "invalid_value", "messages", "messages must not be empty"
.last:
    dec     rax
    imul    rax, rax, MSG_SIZE
    mov     rcx, [rel c_msgs]
    cmp     qword [rcx + rax + MSG_ROLE], ROLE_USER
    je      .ok
    FAIL    "invalid_value", "messages", "the last message must have role user"
.ok:
    xor     eax, eax
    ret
.fail:
    mov     eax, 2
    ret

; msgs_init(): room for the table of as many messages as the largest body has, once g_more is known. The shortest has 28
; bytes, {"role":"user","content":""}
%define MSG_LEAST       28
%define MSGS_MOST       (TCP_RX_SIZE / MSG_LEAST + 1)
msgs_init:
    mov     rax, [rel g_more]
    test    rax, rax
    jz      .r
    add     rax, TCP_RX_SIZE
    xor     edx, edx
    mov     ecx, MSG_LEAST
    div     rcx
    inc     rax
    push    rax
    imul    rdi, rax, MSG_SIZE
    call    plat_alloc
    pop     rcx
    test    rax, rax
    jz      .r                          ; (no more than without)
    mov     [rel c_msgs], rax
    mov     [rel c_msgs_most], rcx
.r: ret

; msgs_keep(rdi = room for JOB_MESSAGES) -> rax = the table of the messages just read, to last as long as the request: there, or,
; if they are more, in the body. There the texts move together to where the list began, and the table goes behind them: a
; message is at least MSG_LEAST bytes longer than its text, which is more than its MSG_SIZE, and nothing else of the
; request points into the list.
msgs_keep:
    mov     rcx, [rel c_nmsg]
    imul    rdx, rcx, MSG_SIZE
    mov     rsi, [rel c_msgs]
    cmp     rcx, JOB_MESSAGES
    ja      .body
    push    rdi
    call    k_memcpy
    pop     rax
    ret
.body:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rsi
    mov     r12, rcx
    mov     r13, [rel c_span]
.text:
    mov     rdi, r13
    mov     rsi, [rbx + MSG_TEXT]
    mov     rdx, [rbx + MSG_LEN]
    mov     [rbx + MSG_TEXT], r13
    add     r13, rdx
    mov     rcx, rdx                    ; (always towards lower addresses)
    rep     movsb
    add     rbx, MSG_SIZE
    dec     r12
    jnz     .text
    lea     rdi, [r13 + 7]
    and     rdi, -8
    mov     rsi, [rel c_msgs]
    imul    rdx, [rel c_nmsg], MSG_SIZE
    mov     rbx, rdi
    call    k_memcpy
    mov     rax, rbx
    pop     r13
    pop     r12
    pop     rbx
    ret

; locals of msgs_read
%define L_CONT          0               ; content of the message being read
%define L_CLEN          8
%define L_FIRST         16              ; first text part seen
%define L_PTYPE         24              ; part: type is "text"
%define L_PTEXT         32              ; part: text, length
%define L_PTLEN         40

; msgs_read: the value of "messages" at the cursor, [ {"role":..,"content":..}, ... ], into c_msgs, c_nmsg
; -> eax = 0; 1: no JSON; 2: refused, edi = status, rdx = code, rcx = param, r8 = message
msgs_read:
    push    rbp
    push    r14
    push    r15
    sub     rsp, 48
    mov     [rel c_span], r12
    EXPECT  '['
    mov     qword [rel c_nmsg], 0
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], ']'
    jne     .msg
    inc     r12
    jmp     .ok
.msg:
    WS
    mov     rbp, -1                     ; role
    mov     qword [rsp + L_CONT], 0     ; content
    mov     qword [rsp + L_CLEN], 0
    call    js_null                     ; (null: a message without fields, as a field that is null isn't there)
    test    eax, eax
    jnz     .msg_end
    EXPECT  '{'
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .mkey
    inc     r12
    jmp     .msg_end
.mkey:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    KEY     "role", .m_role
    KEY     "content", .m_content
    call    js_skip
    test    eax, eax
    jnz     .bad_json
    jmp     .mnext
.m_role:
    call    js_null
    test    eax, eax
    jnz     .mnext
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    mov     rbp, -2                     ; present but unknown
    KEY     "system", .r_sys
    KEY     "developer", .r_sys
    KEY     "user", .r_user
    KEY     "assistant", .r_asst
    jmp     .mnext
.r_sys:
    mov     ebp, ROLE_SYSTEM
    jmp     .mnext
.r_user:
    mov     ebp, ROLE_USER
    jmp     .mnext
.r_asst:
    mov     ebp, ROLE_ASSISTANT
    jmp     .mnext
.m_content:
    call    js_null
    test    eax, eax
    jnz     .mnext
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    cmp     eax, '"'
    jne     .m_array
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     [rsp + L_CONT], rax
    mov     [rsp + L_CLEN], rdx
    jmp     .mnext
.m_array:
    cmp     eax, '['
    jne     .bad_content
    ; array of text parts, joined in place
    inc     r12
    mov     [rsp + L_CONT], r12         ; an empty array is ""
    mov     qword [rsp + L_CLEN], 0
    mov     qword [rsp + L_FIRST], 0    ; parts so far
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], ']'
    jne     .part
    inc     r12
    jmp     .mnext
.part:
    WS
    call    js_null
    test    eax, eax
    jnz     .bad_part
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '{'
    jne     .bad_content
    inc     r12
    mov     qword [rsp + L_PTYPE], 0
    mov     qword [rsp + L_PTEXT], 0
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .pkey
    inc     r12
    jmp     .part_end
.pkey:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    KEY     "type", .p_type
    KEY     "text", .p_text
    call    js_skip
    test    eax, eax
    jnz     .bad_json
    jmp     .pnext
.p_type:
    call    .p_str
    jc      .pnext
    test    rax, rax
    jz      .bad_content
    mov     r14, rax
    mov     r15, rdx
    KEY     "text", .p_is_text
    jmp     .bad_part
.p_is_text:
    mov     qword [rsp + L_PTYPE], 1
    jmp     .pnext
.p_text:
    call    .p_str
    jc      .pnext
    test    rax, rax
    jz      .bad_content
    mov     [rsp + L_PTEXT], rax
    mov     [rsp + L_PTLEN], rdx
.pnext:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .pkey
    cmp     eax, '}'
    jne     .bad_json
.part_end:
    cmp     qword [rsp + L_PTYPE], 0
    je      .bad_part
    mov     rsi, [rsp + L_PTEXT]
    test    rsi, rsi
    jz      .bad_part
    mov     rdx, [rsp + L_PTLEN]
    cmp     qword [rsp + L_FIRST], 0
    jne     .append
    inc     qword [rsp + L_FIRST]
    mov     [rsp + L_CONT], rsi
    mov     [rsp + L_CLEN], rdx
    jmp     .part_sep
.append:
    inc     qword [rsp + L_FIRST]
    mov     rdi, [rsp + L_CONT]         ; append (always towards lower addresses)
    add     rdi, [rsp + L_CLEN]
    add     [rsp + L_CLEN], rdx
    call    k_memcpy
.part_sep:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .part
    cmp     eax, ']'
    jne     .bad_json
.mnext:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .mkey
    cmp     eax, '}'
    jne     .bad_json
.msg_end:
    test    rbp, rbp
    js      .bad_role                   ; -1 absent, -2 unknown
    cmp     qword [rsp + L_CONT], 0
    je      .no_content
    mov     rax, [rel c_nmsg]
    cmp     rax, [rel c_msgs_most]      ; (a body has no room for more)
    jae     .too_many
    imul    rcx, rax, MSG_SIZE
    mov     rdx, [rel c_msgs]
    add     rcx, rdx
    mov     [rcx + MSG_ROLE], rbp
    mov     rdx, [rsp + L_CONT]
    mov     [rcx + MSG_TEXT], rdx
    mov     rdx, [rsp + L_CLEN]
    mov     [rcx + MSG_LEN], rdx
    inc     rax
    mov     [rel c_nmsg], rax
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .msg
    cmp     eax, ']'
    jne     .bad_json
    jmp     .ok

.bad_content:
    lea     r14, [rel s_m_content]
    jmp     .sfx_content
.bad_part:
    lea     r14, [rel s_m_part]
    jmp     .sfx_content
.no_content:
    lea     r14, [rel s_m_nocontent]
.sfx_content:
    lea     r15, [rel s_sfx_content]
    jmp     .param
.bad_role:
    lea     r14, [rel s_m_role]
    lea     r15, [rel s_sfx_role]
.param:
    ; param "messages[N].role" / "messages[N].content", N = messages read so far
    lea     rdi, [rel c_param]
    mov     esi, PARAM_SIZE
    call    ob_into
    push    rax
    push    rdx
    lea     rdi, [rel s_messages_idx]
    call    ob_s
    mov     rdi, [rel c_nmsg]
    call    ob_u
    mov     rdi, r15
    call    ob_s
    lea     rax, [rel s_m_part]         ; "[K]": which of the parts
    cmp     r14, rax
    jne     .named
    mov     edi, '['
    call    ob_c
    mov     rdi, [rsp + 16 + L_FIRST]
    call    ob_u
    mov     edi, ']'
    call    ob_c
.named:
    xor     edi, edi
    call    ob_c
    pop     rsi
    pop     rdi
    call    ob_back
    mov     edi, 400
    lea     rdx, [rel s_invalid_value]
    lea     rcx, [rel c_param]
    mov     r8, r14
    jmp     .fail
.too_many:
    FAIL    "invalid_value", "messages", "too many messages"
.ok:
    xor     eax, eax
    jmp     .r
.bad_json:
    mov     eax, 1
    jmp     .r
.fail:
    mov     eax, 2
.r: add     rsp, 48
    pop     r15
    pop     r14
    pop     rbp
    ret
.p_str:                                 ; a part's text -> CF: null; else rax, rdx as js_str, rax = 0: something else
    call    js_null
    cmp     eax, 1                      ; (CF: it isn't null)
    cmc
    jc      .p_r
    call    js_str
    clc
.p_r:
    ret

section .rodata
s_messages_idx: db "messages[", 0
s_sfx_role:     db "].role", 0
s_sfx_content:  db "].content", 0
s_m_content:    db "content must be a string or an array of text parts", 0
s_m_part:       db "only text content parts are supported", 0
s_m_nocontent:  db "content is required", 0
s_m_role:       db "role is not supported (system, developer, user, assistant)", 0
s_invalid_value: db "invalid_value", 0

section .data
align 8
c_msgs:         dq c_table              ; -> the table, and how many it has room for
c_msgs_most:    dq MSGS_MOST
section .bss
alignb 8
c_table:        resb MSGS_MOST * MSG_SIZE

; of the request that is being read (bm.inc)
section request nobits alloc noexec write align=16
alignb 16
c_nmsg:         resq 1
c_span:         resq 1                  ; where the list began
c_param:        resb PARAM_SIZE
