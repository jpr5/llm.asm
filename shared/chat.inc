; ============================================================================
; chat.inc -- the chat templates of chat_rules.inc, x86-64 (aarch64/chat.inc is
; the ARM64 one): a conversation as the segments of a worker frame (GENERATE,
; aarch64/DESIGN.md "Worker mode"): {u32 kind, u32 length} and token ids (1) or
; text (2).  Included by a program that has the messages: {u64 role (0 system,
; 1 user, 2 assistant), text, bytes}.
;
; chat_render(rdi = CR_*) -> rax = the end of the segments; 0: they do not
; fit; -1: the template refuses the messages, CR_WHY says why
; chat_reply(rdi = CF_*, rsi = bytes, rdx = n, ecx = token id, r8 = READY's ids)
; -> rsi, rdx: a token of the reply as the client gets it (server/archtmpl.go
; harmonyFilter, museFilter, inklingFilter, gemmaFilter, TrimsReplySpace)
; chat_name(rdi = kind) -> rax = its family's name, 0: no such kind
; chat_thinks(rdi = kind, esi = CRF_* of the model) -> eax = CTH_*: what a request's
; think switch can do (server/archtmpl.go thinking)
; ============================================================================
%define CR_KIND         0               ; READY's kind (0: Qwen3's layout)
%define CR_IDS          8               ; -> u32 ids[]
%define CR_MSGS         16
%define CR_NMSG         24
%define CR_FLAGS        32              ; CRF_*
%define CR_DATE         40              ; -> 10 characters, YYYY-MM-DD
%define CR_OUT          48              ; where the segments go, and the end of that room
%define CR_END          56
%define CR_SEGS         64              ; out: segments
%define CR_WHY          72              ; out: the refusal
%define CR_OPEN         80              ; the segment being written, 0: none
%define CR_SEPD         88              ; CT_SEP or NOTSYS1 was here
%define CR_SPLIT        96              ; out, with CRF_SPLIT: where the last message's text ends in CR_OUT,
%define CR_SPLITN       104             ; and the segments up to there
%define CR_SIZE         112
%define CRF_THINK       1               ; thinking is on
%define CRF_OPENS       2               ; kind 0: the prompt then ends in <think> \n (Qwen3.5)
%define CRF_NOBLOCK     4               ; kind 0: the template has no think block (Qwen3-Next)

%define CRF_SPLIT       16              ; the last message, a user's, stays open: what closes it and starts the reply is in
                                        ; segments of its own (server/template.go openPrompt)
%define CRF_ANSWER      8               ; the reply is JSON: the prompt opens the answer's message

%define CTH_ON          1               ; thinking can be turned on
%define CTH_OFF         2               ; and off
%define CTH_DEFAULT     4               ; and is on without the switch
%define CTH_LEVELS      8               ; levels of effort
%define CTH_ALWAYS      16              ; the model reasons with the switch off, too

%define CF_KIND         0               ; u32; the rest zero when the reply starts
%define CF_THINK        4               ; u32 thinking is on
%define CF_STATE        8               ; u8 gpt-oss: 0 outside a message, 1 after <|channel|>, 2 writing, 3 not
%define CF_CHAN         9               ; u8 the channel: 2 no name yet, 1 final, 0 another
%define CF_BEGUN        10              ; u8 Mistral: the reply has begun; Muse Glimmer: a message to the user has
%define CF_HDR          11              ; u8 Muse Glimmer: how much of "to=self" the header ends with; Gemma 4: the last byte written
%define CF_SIZE         16

%define CM_ROLE         0
%define CM_TEXT         8
%define CM_LEN          16
%define CM_SIZE         24
%define CM_SYSTEM       0
%define CM_USER         1
%define CM_ASST         2

; ---- the table (chat_rules.inc), read once per pass ----
%define CT_NUM          1
%define CT_TEXTS        2
%define CT_TOFFS        3
%define CT_PROGS        4
%define CT_KOFFS        5
%define CT_KNAMES       6
%macro CT_NOTE 0+
%endmacro
%macro CT_TEXT 1
%if CT_PASS == CT_NUM
%assign CTT_%1 ct_n
%assign ct_n ct_n + 1
%elif CT_PASS == CT_TEXTS
ct_x_%1:
%elif CT_PASS == CT_TOFFS
    dw      ct_x_%1 - ct_texts
%endif
%endmacro
%macro CT_S 1
%if CT_PASS == CT_TEXTS
    db      %1
%endif
%endmacro
%macro CT_B 1
%if CT_PASS == CT_TEXTS
    db      %1
%endif
%endmacro
%macro CT_KIND 2
%if CT_PASS == CT_NUM
%assign CT_KINDS %1                     ; (the last one ends the table)
%elif CT_PASS == CT_PROGS
ct_k_%1:
%elif CT_PASS == CT_KOFFS
    dw      ct_k_%1 - ct_progs
%elif CT_PASS == CT_KNAMES
    db      %2
    times 16 - (($ - ct_names) & 15) db 0
%endif
%endmacro
%assign ct_op 0
%macro CT_OPS 1-*
%rep %0
%assign CTO_%1 ct_op
%assign ct_op ct_op + 1
%rotate 1
%endrep
%endmacro
CT_OPS ID, LIT, SEP, CUT, ROLE, BODY, DATE, EACH, NEXT, TAKE, AGAIN, WHEN, END, TURNS, DONE, IDN, NAME
%macro CT_OP 2
%if CT_PASS == CT_PROGS
    db      CTO_%1, %2
%endif
%endmacro
%macro CT_ID 1
    CT_OP   ID, %1
%endmacro
%macro CT_IDN 1
    CT_OP   IDN, %1
%endmacro
%macro CT_LIT 1
    CT_OP   LIT, CTT_%1
%endmacro
%macro CT_SEP 1
    CT_OP   SEP, CTT_%1
%endmacro
%macro CT_NAME 1
    CT_OP   NAME, CTT_%1
%endmacro
%macro CT_CUT 0
    CT_OP   CUT, 0
%endmacro
%define CTR_PLAIN       0
%define CTR_GEMMA       1
%macro CT_ROLE 1
    CT_OP   ROLE, CTR_%1
%endmacro
%assign ct_op 0
%macro CT_BODIES 1-*
%rep %0
%assign CTB_%1 ct_op
%assign ct_op ct_op + 1
%rotate 1
%endrep
%endmacro
CT_BODIES RAW, TRIM, AFTER, AFTERTRIM, VISIBLE, REASON, THOUGHTS, AFTEREND, ESC, ESCVIS, INSTR
%macro CT_BODY 1
    CT_OP   BODY, CTB_%1
%endmacro
%macro CT_DATE 0
    CT_OP   DATE, 0
%endmacro
%macro CT_EACH 0
    CT_OP   EACH, 0
%endmacro
%macro CT_NEXT 0
    CT_OP   NEXT, 0
%endmacro
%macro CT_TAKE 0
    CT_OP   TAKE, 0
%endmacro
%macro CT_AGAIN 0
    CT_OP   AGAIN, 0
%endmacro
%assign ct_op 0
%macro CT_CONDS 1-*
%rep %0
%assign CTC_%1 ct_op
%assign ct_op ct_op + 1
%rotate 1
%endrep
%endmacro
CT_CONDS USER, ASST, SYSTEM, NOTASST, ASST_TEXT, FIRSTSYS, NOTFIRSTSYS, FIRSTSYS_TEXT
CT_CONDS SYS_ID, SYS_TEXT, THINK, NOTHINK, CLOSED, OPENED, TURN, TURNEND, THINKSYS, THINKSYS_TEXT, NOSTRENGTH, NOTSYS1, ANSWER
CT_CONDS SYSNOTHINK, OPENS, JOINS, ANSWERS
%macro CT_WHEN 1
    CT_OP   WHEN, CTC_%1
%endmacro
%macro CT_END 0
    CT_OP   END, 0
%endmacro
%macro CT_TURNS 0
    CT_OP   TURNS, 0
%endmacro
%macro CT_DONE 0
    CT_OP   DONE, 0
%endmacro
%macro CT_READ 1
%define CT_PASS %1
%include "chat_rules.inc"
%endmacro
%assign ct_n 0
CT_READ CT_NUM

section .text
; rbx = CR_*, rbp = the program, r12 = where the next byte goes, r13 = the
; message at hand, r14 = messages left with it, r15 = the loop's first line
chat_render:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    xor     eax, eax
    mov     [rbx + CR_SEGS], rax
    mov     [rbx + CR_WHY], rax
    mov     [rbx + CR_OPEN], rax
    mov     [rbx + CR_SEPD], rax
    mov     r12, [rbx + CR_OUT]
    mov     r13, [rbx + CR_MSGS]
    mov     r14, [rbx + CR_NMSG]
    mov     rax, [rbx + CR_KIND]
    lea     rdx, [rel ct_why_kind]
    cmp     rax, CT_KINDS
    jae     .refuse
    lea     rcx, [rel ct_kinds]
    movzx   eax, word [rcx + rax*2]
    lea     rbp, [rel ct_progs]
    add     rbp, rax
.op:
    movzx   eax, byte [rbp]
    movzx   ecx, byte [rbp + 1]
    add     rbp, 2
    lea     rdx, [rel .ops]
    movsxd  rax, dword [rdx + rax*4]
    add     rax, rdx
    jmp     rax
align 4
.ops:
    dd      .o_id - .ops, .o_lit - .ops, .o_sep - .ops, .o_cut - .ops, .o_role - .ops, .o_body - .ops
    dd      .o_date - .ops, .o_each - .ops, .o_next - .ops, .o_take - .ops, .o_again - .ops
    dd      .o_when - .ops, .op - .ops, .o_turns - .ops, .o_done - .ops, .o_idn - .ops, .o_name - .ops

.o_idn:
    mov     rax, [rbx + CR_IDS]
    mov     eax, [rax + rcx*4]
    inc     eax
    jmp     .o_tok
.o_id:
    mov     rax, [rbx + CR_IDS]
    mov     eax, [rax + rcx*4]
.o_tok:
    call    chat_tok
    jnc     .op
.long:
    xor     eax, eax
    jmp     .r
.o_done:
    mov     rax, r12
.r: add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.refuse:                                ; rdx = the line
    mov     [rbx + CR_WHY], rdx
    mov     rax, -1
    jmp     .r

.o_sep:
    cmp     qword [rbx + CR_SEPD], 0
    mov     qword [rbx + CR_SEPD], 1
    je      .op
.o_lit:
    lea     rax, [rel ct_toffs]
    movzx   esi, word [rax + rcx*2]
    movzx   edx, word [rax + rcx*2 + 2]
    sub     edx, esi
    lea     rax, [rel ct_texts]
    add     rsi, rax
    jmp     .piece
.o_name:                                ; a segment of its own: the token of this text
    lea     rax, [rel ct_toffs]
    movzx   esi, word [rax + rcx*2]
    movzx   edx, word [rax + rcx*2 + 2]
    sub     edx, esi
    lea     rax, [rel ct_texts]
    add     rsi, rax
    lea     rax, [r12 + rdx + 8]
    cmp     [rbx + CR_END], rax
    jb      .long
    inc     qword [rbx + CR_SEGS]
    mov     qword [rbx + CR_OPEN], 0
    mov     dword [r12], 7
    mov     [r12 + 4], edx
    lea     rdi, [r12 + 8]
    mov     ecx, edx
    rep     movsb
    mov     r12, rdi
    jmp     .op
.piece:                                 ; rsi, rdx = text for the piece
    call    chat_text
    jc      .long
    jmp     .op
.o_cut:
    call    chat_cut
    jmp     .op
.o_role:
    mov     eax, CTT_model
    test    ecx, ecx
    mov     ecx, CTT_assistant
    cmovnz  ecx, eax
    mov     rdx, [r13 + CM_ROLE]
    mov     eax, CTT_user
    cmp     rdx, CM_USER
    cmove   ecx, eax
    mov     eax, CTT_system
    cmp     rdx, CM_SYSTEM
    cmove   ecx, eax
    jmp     .o_lit
.o_date:
    mov     rsi, [rbx + CR_DATE]
    mov     edx, 10
    jmp     .piece

.o_each:
    mov     r15, rbp
    test    r14, r14
    jnz     .op
.o_skip:
    movzx   eax, byte [rbp]
    add     rbp, 2
    cmp     eax, CTO_NEXT
    jne     .o_skip
    jmp     .op
.o_next:
    add     r13, CM_SIZE
    dec     r14
    cmovnz  rbp, r15
    jmp     .op
.o_take:
    add     r13, CM_SIZE
    dec     r14
    jmp     .op
.o_again:
    mov     r13, [rbx + CR_MSGS]
    mov     r14, [rbx + CR_NMSG]
    jmp     .op

.o_turns:                               ; user, assistant, user ...
    mov     rcx, r13
    xor     r8d, r8d
.t: cmp     r8, r14
    jae     .op
    mov     rax, [rcx + CM_ROLE]
    lea     rdx, [rel ct_why_roles]
    test    rax, rax                    ; CM_SYSTEM
    jz      .refuse
    lea     rdx, [rel ct_why_turns]
    dec     eax                         ; 0 user, 1 assistant
    mov     r9d, r8d
    and     r9d, 1
    cmp     eax, r9d
    jne     .refuse
    add     rcx, CM_SIZE
    inc     r8
    jmp     .t

    ; ---- CT_WHEN: edx = the role at hand, 3: no message ----
.o_when:
    mov     edx, 3
    test    r14, r14
    jz      .w_role
    mov     edx, [r13 + CM_ROLE]
.w_role:
    mov     rsi, [rbx + CR_FLAGS]
    lea     rdi, [rel .conds]
    movsxd  rax, dword [rdi + rcx*4]
    add     rax, rdi
    jmp     rax
align 4
.conds:
    dd      .w_user - .conds, .w_asst - .conds, .w_sys - .conds, .w_nasst - .conds, .w_asstx - .conds
    dd      .w_sys - .conds, .w_nsys - .conds, .w_sysx - .conds, .w_sysid - .conds, .w_systx - .conds
    dd      .w_think - .conds, .w_nothink - .conds, .w_closed - .conds, .w_opened - .conds
    dd      .w_turn - .conds, .w_turnend - .conds, .w_thsys - .conds, .w_thsysx - .conds, .w_nostr - .conds, .w_nsys1 - .conds
    dd      .w_answer - .conds, .w_sysnoth - .conds, .w_opens - .conds, .w_joins - .conds, .w_answers - .conds
.w_sysnoth:
    test    esi, CRF_THINK
    jnz     .no
    jmp     .w_sys
.w_opens:                               ; a user's, not after a user's
    cmp     edx, CM_USER
    jne     .no
    cmp     r13, [rbx + CR_MSGS]
    je      .op
    cmp     qword [r13 - CM_SIZE + CM_ROLE], CM_USER
    jne     .op
    jmp     .no
.w_joins:                               ; a user's after a user's
    cmp     edx, CM_USER
    jne     .no
    cmp     r13, [rbx + CR_MSGS]
    je      .no
    cmp     qword [r13 - CM_SIZE + CM_ROLE], CM_USER
    je      .op
    jmp     .no
.w_answers:                             ; an assistant's after a user's, or after a system message
    cmp     edx, CM_ASST                ; that isn't the first message
    jne     .no
    mov     rax, r13
    sub     rax, [rbx + CR_MSGS]
    jz      .no
    cmp     qword [r13 - CM_SIZE + CM_ROLE], CM_USER
    je      .op
    cmp     qword [r13 - CM_SIZE + CM_ROLE], CM_SYSTEM
    jne     .no
    cmp     rax, CM_SIZE
    jne     .op
    jmp     .no
.w_answer:
    test    esi, CRF_ANSWER
    jnz     .op
    jmp     .no
.w_nsys1:
    cmp     edx, CM_SYSTEM
    je      .no
    cmp     qword [rbx + CR_SEPD], 0
    mov     qword [rbx + CR_SEPD], 1
    je      .op
    jmp     .no
.w_thsys:
    test    esi, CRF_THINK
    jz      .no
    jmp     .w_sys
.w_thsysx:
    test    esi, CRF_THINK
    jz      .no
    jmp     .w_sysx
.w_user:
    cmp     edx, CM_USER
    je      .op
    jmp     .no
.w_asst:
    cmp     edx, CM_ASST
    je      .op
    jmp     .no
.w_sys:
    cmp     edx, CM_SYSTEM
    je      .op
    jmp     .no
.w_nasst:
    cmp     edx, CM_ASST
    jne     .op
    jmp     .no
.w_nsys:
    cmp     edx, CM_SYSTEM
    jne     .op
    jmp     .no
.w_asstx:
    cmp     edx, CM_ASST
    jne     .no
    cmp     qword [r13 + CM_LEN], 0
    jne     .op
    jmp     .no
.w_sysx:
    cmp     edx, CM_SYSTEM
    jne     .no
    cmp     qword [r13 + CM_LEN], 0
    jne     .op
    jmp     .no
.w_sysid:
    cmp     edx, CM_SYSTEM
    jne     .no
    mov     rax, [rbx + CR_IDS]
    cmp     dword [rax + 8*4], 0
    jne     .op
    jmp     .no
.w_systx:
    cmp     edx, CM_SYSTEM
    jne     .no
    mov     rax, [rbx + CR_IDS]
    cmp     dword [rax + 8*4], 0
    je      .op
    jmp     .no
.w_think:
    test    esi, CRF_THINK
    jnz     .op
    jmp     .no
.w_nothink:
    test    esi, CRF_THINK
    jz      .op
    jmp     .no
.w_closed:
    test    esi, CRF_THINK | CRF_NOBLOCK
    jz      .op
    jmp     .no
.w_opened:
    and     esi, CRF_THINK | CRF_OPENS
    cmp     esi, CRF_THINK | CRF_OPENS
    je      .op
    jmp     .no
.w_turn:                                ; not an assistant's after an assistant's
    cmp     edx, CM_ASST
    jne     .op
    cmp     r13, [rbx + CR_MSGS]
    je      .op
    cmp     qword [r13 - CM_SIZE + CM_ROLE], CM_ASST
    jne     .op
    jmp     .no
.w_turnend:                             ; not an assistant's before an assistant's
    cmp     edx, CM_ASST
    jne     .op
    cmp     r14, 2
    jb      .op
    cmp     qword [r13 + CM_SIZE + CM_ROLE], CM_ASST
    jne     .op
    jmp     .no
.ns_n:
    inc     rsi
    dec     edx
    jmp     .ns_at
.w_nostr:                               ; "reasoning strength:", any case, in the open piece
    mov     rsi, [rbx + CR_OPEN]
    mov     edx, [rsi + 4]
    add     rsi, 8
    lea     rdi, [rel ct_strength]
.ns_at:
    cmp     edx, 19
    jb      .op
    xor     ecx, ecx
.ns_c:
    movzx   eax, byte [rsi + rcx]
    lea     r8d, [rax - 'A']
    cmp     r8d, 26
    jae     .ns_l
    add     eax, 32
.ns_l:
    cmp     al, [rdi + rcx]
    jne     .ns_n
    inc     ecx
    cmp     ecx, 19
    jb      .ns_c
.no:
    movzx   eax, byte [rbp]
    add     rbp, 2
    cmp     eax, CTO_END
    jne     .no
    jmp     .op

    ; ---- CT_BODY: rsi, rdx = the message's text ----
.o_body:
    mov     rsi, [r13 + CM_TEXT]
    mov     rdx, [r13 + CM_LEN]
    cmp     r14, 1
    jne     .b_whole
    test    dword [rbx + CR_FLAGS], CRF_SPLIT
    jz      .b_whole
    cmp     qword [r13 + CM_ROLE], CM_USER
    jne     .b_whole
    cmp     ecx, CTB_ESC                ; (what follows is trimmed with it, or not at all)
    je      .b_open_esc
    call    chat_text
    jmp     .b_open
.b_open_esc:
    mov     r8d, ct_esc_i - ct_esc
    call    chat_esc
.b_open:
    jc      .long
    mov     [rbx + CR_SPLIT], r12
    mov     rax, [rbx + CR_SEGS]
    mov     [rbx + CR_SPLITN], rax
    mov     qword [rbx + CR_OPEN], 0
    jmp     .op
.b_whole:
    lea     rdi, [rel .bodies]
    movsxd  rax, dword [rdi + rcx*4]
    add     rax, rdi
    jmp     rax
align 4
.bodies:
    dd      .piece - .bodies, .b_trim - .bodies, .b_after - .bodies, .b_atrim - .bodies
    dd      .b_visible - .bodies, .b_reason - .bodies, .b_thoughts - .bodies, .b_aend - .bodies
    dd      .b_esc - .bodies, .b_escvis - .bodies, .b_instr - .bodies
.b_instr:
    mov     r8d, ct_esc_e - ct_esc
    jmp     .b_rules
.b_escvis:
    mov     rdi, rsi
    call    chat_after
    cmp     rsi, rdi
    je      .b_esc
.b_elf:
    test    rdx, rdx
    jz      .op
    cmp     byte [rsi], 10
    jne     .b_esc
    inc     rsi
    dec     rdx
    jmp     .b_elf
.b_esc:
    mov     r8d, ct_esc_i - ct_esc
.b_rules:
    call    chat_esc
    jc      .long
    jmp     .op
.b_after:
    call    chat_after
    jmp     .piece
.b_atrim:
    call    chat_after
.b_trim:
    call    chat_trim
    jmp     .piece
.b_aend:
    call    chat_after
    call    chat_trimend
    jmp     .piece
.b_visible:
    mov     rdi, rsi
    call    chat_after
    cmp     rsi, rdi
    je      .piece
.b_lf:
    test    rdx, rdx
    jz      .op
    cmp     byte [rsi], 10
    jne     .piece
    inc     rsi
    dec     rdx
    jmp     .b_lf
.b_reason:                              ; up to the tag, trimmed, without "<think>", trimmed
    mov     rdi, rsi
    call    chat_after
    cmp     rsi, rdi
    je      .op
    lea     rdx, [rsi - 8]
    sub     rdx, rdi
    mov     rsi, rdi
    call    chat_trim
    cmp     rdx, 7
    jb      .b_trim
    cmp     dword [rsi], '<thi'
    jne     .b_trim
    cmp     dword [rsi + 3], 'ink>'
    jne     .b_trim
    add     rsi, 7
    sub     rdx, 7
    jmp     .b_trim
.b_thoughts:                            ; of each piece up to a <channel|>, what is before its
    test    dword [rbx + CR_FLAGS], CRF_THINK   ; <|channel>, in the output, trimmed there
    jz      .g_all
    call    chat_after
.g_all:
    call    chat_cut
    push    r12
    push    r15
    push    rsi                         ; the rest, its length
    push    rdx
.g_part:
    mov     rsi, [rsp + 8]
    mov     rdx, [rsp]
    lea     rdi, [rel ct_chan_end]
    call    chat_find
    mov     r15, rax                    ; the part's length, -1: it is the last one
    test    rax, rax
    cmovns  rdx, rax
    lea     rdi, [rel ct_chan_start]
    call    chat_find
    test    rax, rax
    cmovns  rdx, rax
    call    chat_text
    jc      .g_long
    test    r15, r15
    js      .g_done
    add     r15, 10
    add     [rsp + 8], r15
    sub     [rsp], r15
    jmp     .g_part
.g_long:
    add     rsp, 32
    jmp     .long
.g_done:
    pop     rdx
    pop     rsi
    pop     r15
    pop     rax
    cmp     rax, r12
    je      .op                         ; nothing written
    mov     rcx, [rbx + CR_OPEN]
    lea     rsi, [rcx + 8]
    mov     edx, [rcx + 4]
    call    chat_trim
    mov     rcx, [rbx + CR_OPEN]
    test    rdx, rdx
    jz      .g_none
    mov     [rcx + 4], edx
    lea     rdi, [rcx + 8]
    mov     rcx, rdx
    rep     movsb
    mov     r12, rdi
    jmp     .op
.g_none:
    mov     r12, rcx
    mov     qword [rbx + CR_OPEN], 0
    dec     qword [rbx + CR_SEGS]
    jmp     .op

; chat_tok(eax = id): into the open token segment, or a new one. CF: no room
chat_tok:
    mov     rcx, [rbx + CR_OPEN]
    test    rcx, rcx
    jz      .new
    cmp     dword [rcx], 1
    je      .put
.new:
    lea     rdx, [r12 + 12]
    cmp     [rbx + CR_END], rdx
    jb      .r
    mov     rcx, r12
    mov     [rbx + CR_OPEN], rcx
    inc     qword [rbx + CR_SEGS]
    mov     dword [rcx], 1
    mov     dword [rcx + 4], 0
    add     r12, 8
.put:
    lea     rdx, [r12 + 4]
    cmp     [rbx + CR_END], rdx
    jb      .r
    mov     [r12], eax
    add     r12, 4
    inc     dword [rcx + 4]
    clc
.r: ret

; chat_text(rsi, rdx): onto the open piece of text, or a new one. CF: no room
chat_text:
    test    rdx, rdx
    jz      .r
    mov     rcx, [rbx + CR_OPEN]
    test    rcx, rcx
    jz      .new
    cmp     dword [rcx], 2
    je      .put
.new:
    lea     rax, [r12 + 8]
    cmp     [rbx + CR_END], rax
    jb      .r
    mov     rcx, r12
    mov     [rbx + CR_OPEN], rcx
    inc     qword [rbx + CR_SEGS]
    mov     dword [rcx], 2
    mov     dword [rcx + 4], 0
    mov     r12, rax
.put:
    mov     rax, [rbx + CR_END]
    sub     rax, r12
    cmp     rax, rdx
    jb      .r
    add     [rcx + 4], edx
    mov     rdi, r12
    mov     rcx, rdx
    rep     movsb
    mov     r12, rdi
    clc
.r: ret

; chat_esc(rsi, rdx, r8d = bytes of ct_esc's rules): the text by those rules, onto the
; open piece. CF: no room. rbx, r12 as chat_text's; clobbers what it does, r8-r11
chat_esc:
    push    r13
    push    r14
    push    r15
    push    rbp
    mov     r13, rsi                    ; what is not written yet, the end
    lea     r14, [rsi + rdx]
    mov     r15, rsi                    ; where a rule is looked for
    lea     rbp, [rel ct_esc]
    add     r8, rbp                     ; the rules' end
.at:
    cmp     r15, r14
    jae     .last
    mov     r9, rbp                     ; a rule: its text, how much of that stays, how
.rule:                                  ; much goes, what comes in: {n, text}, n, n, {n, text}
    movzx   ecx, byte [r9]
    lea     rax, [r15 + rcx]
    cmp     rax, r14
    ja      .no
    xor     eax, eax
.c: movzx   edx, byte [r9 + rax + 1]
    cmp     dl, [r15 + rax]
    jne     .no
    inc     eax
    cmp     eax, ecx
    jb      .c
    lea     r9, [r9 + rcx + 1]          ; found
    movzx   eax, byte [r9]
    add     r15, rax
    mov     rsi, r13
    mov     rdx, r15
    sub     rdx, rsi
    movzx   eax, byte [r9 + 1]
    add     r15, rax
    mov     r13, r15
    push    r8
    push    r9
    call    chat_text
    pop     r9
    pop     r8
    jc      .r
    movzx   edx, byte [r9 + 2]
    lea     rsi, [r9 + 3]
    push    r8
    call    chat_text
    pop     r8
    jc      .r
    jmp     .at
.no:
    lea     r9, [r9 + rcx + 3]
    movzx   ecx, byte [r9]
    lea     r9, [r9 + rcx + 1]
    cmp     r9, r8
    jb      .rule
    inc     r15
    jmp     .at
.last:
    mov     rsi, r13
    mov     rdx, r14
    sub     rdx, r13
    call    chat_text
.r: pop     rbp
    pop     r15
    pop     r14
    pop     r13
    ret

; chat_cut(): the open piece of text is complete. Keeps all but rax
chat_cut:
    mov     rax, [rbx + CR_OPEN]
    test    rax, rax
    jz      .r
    cmp     dword [rax], 2
    jne     .r
    mov     qword [rbx + CR_OPEN], 0
.r: ret

; chat_after(rsi, rdx) -> rsi, rdx: the text after its last "</think>", else as
; it is. Keeps rdi
chat_after:
    cmp     rdx, 8
    jb      .r
    lea     rcx, [rdx - 8]
    mov     rax, '</think>'
.f: cmp     [rsi + rcx], rax
    je      .hit
    dec     rcx
    jns     .f
.r: ret
.hit:
    add     rcx, 8
    add     rsi, rcx
    sub     rdx, rcx
    ret

; chat_find(rsi, rdx, rdi = 10 characters) -> rax = where they are first, -1:
; nowhere. Keeps rsi, rdx
chat_find:
    mov     r8, [rdi]
    movzx   r9d, word [rdi + 8]
    xor     eax, eax
.f: lea     rcx, [rax + 10]
    cmp     rcx, rdx
    ja      .no
    cmp     [rsi + rax], r8
    jne     .n
    cmp     [rsi + rax + 8], r9w
    je      .r
.n: inc     rax
    jmp     .f
.no:
    mov     rax, -1
.r: ret

; chat_space(rsi, rdx > 0) -> eax = bytes of the white space character there
; (Unicode's White_Space, as Go's strings.TrimSpace), 0: none
chat_space:
    movzx   eax, byte [rsi]
    cmp     eax, ' '
    je      .one
    lea     ecx, [rax - 9]
    cmp     ecx, 4                      ; \t \n \v \f \r
    jbe     .one
    cmp     rdx, 2
    jb      .no
    cmp     eax, 0xC2                   ; U+0085, U+00A0
    jne     .three
    movzx   eax, byte [rsi + 1]
    cmp     eax, 0x85
    je      .two
    cmp     eax, 0xA0
    jne     .no
.two:
    mov     eax, 2
    ret
.three:
    cmp     rdx, 3
    jb      .no
    movzx   ecx, word [rsi + 1]
    xchg    cl, ch                      ; the two bytes after, first one high
    cmp     eax, 0xE1
    je      .e1
    cmp     eax, 0xE3
    je      .e3
    cmp     eax, 0xE2
    jne     .no
    lea     eax, [rcx - 0x8080]         ; U+2000 .. U+200A
    cmp     eax, 10
    jbe     .yes3
    cmp     ecx, 0x80A8                 ; U+2028, U+2029, U+202F, U+205F
    je      .yes3
    cmp     ecx, 0x80A9
    je      .yes3
    cmp     ecx, 0x80AF
    je      .yes3
    cmp     ecx, 0x819F
    je      .yes3
.no:
    xor     eax, eax
    ret
.one:
    mov     eax, 1
    ret
.e1:
    cmp     ecx, 0x9A80                 ; U+1680
    jne     .no
.yes3:
    mov     eax, 3
    ret
.e3:
    cmp     ecx, 0x8080                 ; U+3000
    je      .yes3
    jmp     .no

; chat_trim(rsi, rdx) -> rsi, rdx without white space at either end; chat_trimend:
; at the end
chat_trimend:
    push    rbx
    push    r12
    test    rdx, rdx
    jz      chat_trim.r
    jmp     chat_trim.tail
chat_trim:
    push    rbx
    push    r12
.l: test    rdx, rdx
    jz      .r
    call    chat_space
    test    eax, eax
    jz      .tail
    add     rsi, rax
    sub     rdx, rax
    jmp     .l
.tail:
    mov     rbx, rsi
    mov     r12, rdx
.t: mov     ecx, 1                      ; the last character's first byte: at most two
.b: cmp     rcx, r12                    ; continuation bytes back
    ja      .done
    mov     rsi, rbx
    add     rsi, r12
    sub     rsi, rcx
    movzx   eax, byte [rsi]
    and     eax, 0xC0
    cmp     eax, 0x80
    jne     .at
    inc     ecx
    cmp     ecx, 3
    jbe     .b
    jmp     .done
.at:
    mov     rdx, rcx
    push    rcx
    call    chat_space
    pop     rcx
    cmp     eax, ecx
    jne     .done
    sub     r12, rcx
    jnz     .t
.done:
    mov     rsi, rbx
    mov     rdx, r12
.r: pop     r12
    pop     rbx
    ret

chat_reply:
    mov     eax, [rdi + CF_KIND]
    cmp     eax, 13
    je      .harmony
    cmp     eax, 21
    je      .muse
    cmp     eax, 22
    je      .inkling
    cmp     eax, 11
    je      .gemma
    cmp     eax, 12
    je      .gemma
    cmp     eax, 7                      ; Mistral: SentencePiece's space in front of a reply
    jne     .r
    test    rdx, rdx
    jz      .r
    cmp     byte [rdi + CF_BEGUN], 0
    jne     .r
    mov     byte [rdi + CF_BEGUN], 1
    cmp     byte [rsi], ' '
    jne     .r
    inc     rsi
    dec     rdx
.r: ret
.harmony:                               ; <|start|> 0, <|message|> 1, <|end|> 2, <|channel|> 3
    cmp     ecx, [r8 + 12]
    je      .channel
    cmp     ecx, [r8 + 4]
    je      .message
    cmp     ecx, [r8 + 8]
    je      .end
    cmp     ecx, [r8]
    je      .end
    movzx   eax, byte [rdi + CF_STATE]
    cmp     eax, 2
    je      .r
    cmp     eax, 1
    jne     .none
    cmp     byte [rdi + CF_CHAN], 2     ; the channel's name
    jne     .none
    mov     byte [rdi + CF_CHAN], 0
    cmp     rdx, 5
    jne     .none
    cmp     dword [rsi], 'fina'
    jne     .none
    cmp     byte [rsi + 4], 'l'
    jne     .none
    mov     byte [rdi + CF_CHAN], 1
.none:
    xor     edx, edx
    ret
.channel:
    mov     byte [rdi + CF_STATE], 1
    mov     byte [rdi + CF_CHAN], 2
    jmp     .none
.message:
    cmp     byte [rdi + CF_STATE], 1
    jne     .none
    mov     byte [rdi + CF_STATE], 2
    cmp     byte [rdi + CF_CHAN], 1
    je      .none
    lea     rsi, [rel ct_think_open]    ; with thinking on, the other channels' text too
    mov     edx, 8
    cmp     dword [rdi + CF_THINK], 0
    jne     .r
    mov     byte [rdi + CF_STATE], 3
    jmp     .none
.end:
    movzx   eax, byte [rdi + CF_STATE]
    mov     byte [rdi + CF_STATE], 0
    cmp     eax, 2
    jne     .none
    cmp     byte [rdi + CF_CHAN], 1
    je      .none
    lea     rsi, [rel ct_think_close]
    mov     edx, 11
    ret
.gemma:                                 ; <|channel>thought LF ... <channel|>, by the tokens' texts: with thinking on alone
    cmp     dword [rdi + CF_THINK], 0
    je      .r
    cmp     rdx, 10
    jne     .gm_text
    mov     rax, [rsi]
    cmp     rax, [rel ct_chan_start]
    jne     .gm_end
    movzx   eax, word [rsi + 8]
    cmp     ax, [rel ct_chan_start + 8]
    jne     .gm_text
    mov     word [rdi + CF_STATE], 1    ; (CF_CHAN 0)
    mov     byte [rdi + CF_HDR], 10
    lea     rsi, [rel ct_think_open]
    mov     edx, 8
    ret
.gm_end:
    cmp     rax, [rel ct_chan_end]
    jne     .gm_text
    movzx   eax, word [rsi + 8]
    cmp     ax, [rel ct_chan_end + 8]
    jne     .gm_text
    movzx   eax, byte [rdi + CF_STATE]
    mov     byte [rdi + CF_STATE], 0
    test    eax, eax
    jz      .none
    lea     rsi, [rel ct_think_close]
    mov     edx, 11
    cmp     byte [rdi + CF_HDR], 10     ; the thoughts end a line themselves
    jne     .r
    inc     rsi
    dec     edx
    ret
.gm_text:
    cmp     byte [rdi + CF_STATE], 1
    jne     .gm_last
.gm_name:                               ; the channel's name, up to its line's end
    test    rdx, rdx
    jz      .r
    mov     al, [rsi]
    inc     rsi
    dec     rdx
    cmp     al, 10
    jne     .gm_name
    mov     byte [rdi + CF_STATE], 2
.gm_last:
    test    rdx, rdx
    jz      .r
    mov     al, [rsi + rdx - 1]
    mov     [rdi + CF_HDR], al
    ret
.inkling:                               ; <|content_text|> 1, <|end_message|> 2, <|content_thinking|> 5
    cmp     ecx, [r8 + 8]
    je      .end
    cmp     ecx, [r8 + 4]
    je      .ik_text
    cmp     ecx, [r8 + 20]
    je      .ik_thoughts
    cmp     byte [rdi + CF_STATE], 2
    je      .r
    jmp     .none
.ik_text:
    mov     byte [rdi + CF_STATE], 2
    mov     byte [rdi + CF_CHAN], 1
    jmp     .none
.ik_thoughts:
    mov     byte [rdi + CF_STATE], 1
    mov     byte [rdi + CF_CHAN], 0
    jmp     .message
.muse:                                  ; <|start|> 1, <|message|> 2, <|eot|> 3, <|eom|> 4; CF_CHAN
    cmp     ecx, [r8 + 8]               ; 1: the message is not to "self"
    je      .mu_message
    cmp     ecx, [r8 + 4]
    je      .mu_end
    cmp     ecx, [r8 + 12]
    je      .mu_end
    cmp     ecx, [r8 + 16]
    je      .mu_end
    movzx   eax, byte [rdi + CF_STATE]
    cmp     eax, 2
    je      .r
    test    eax, eax
    jnz     .none
    movzx   ecx, byte [rdi + CF_HDR]    ; the header: how much of "to=self" it ends with
    lea     r9, [rel ct_to_self]
.mu_h:
    test    rdx, rdx
    jz      .mu_hd
    mov     al, [rsi]
    inc     rsi
    dec     rdx
    cmp     al, [r9 + rcx]              ; (its byte 7 is 0)
    jne     .mu_h0
    inc     ecx
    cmp     ecx, 7
    jbe     .mu_h
.mu_h0:
    xor     ecx, ecx
    cmp     al, 't'
    sete    cl
    jmp     .mu_h
.mu_hd:
    mov     [rdi + CF_HDR], cl
    ret
.mu_message:
    cmp     byte [rdi + CF_STATE], 0
    jne     .none
    mov     byte [rdi + CF_STATE], 2
    cmp     byte [rdi + CF_HDR], 7
    sete    al
    xor     al, 1
    mov     [rdi + CF_CHAN], al
    jnz     .mu_user
    lea     rsi, [rel ct_think_open]
    mov     edx, 8
    cmp     dword [rdi + CF_THINK], 0
    jne     .r
    mov     byte [rdi + CF_STATE], 3
    jmp     .none
.mu_user:                               ; a blank line between two of them
    lea     rsi, [rel ct_think_close + 9]
    mov     edx, 2
    cmp     byte [rdi + CF_BEGUN], 0
    mov     byte [rdi + CF_BEGUN], 1
    je      .none
    ret
.mu_end:
    mov     byte [rdi + CF_HDR], 0
    jmp     .end

chat_thinks:
    mov     eax, CTH_ON | CTH_OFF | CTH_LEVELS | CTH_ALWAYS
    cmp     edi, 13                     ; gpt-oss, Muse Glimmer, Inkling 2
    je      .r
    cmp     edi, 26                     ; DeepSeek V4.1
    je      .default
    cmp     edi, 21
    je      .r
    cmp     edi, 22
    je      .r
    mov     eax, CTH_ON | CTH_OFF | CTH_LEVELS
    cmp     edi, 20                     ; Qwen3.8
    je      .r
    mov     eax, CTH_ON | CTH_OFF
    cmp     edi, 11                     ; Gemma 4
    je      .r
    cmp     edi, 12
    je      .r
    cmp     edi, 23                     ; Granite 3.0, Qwen3 without thoughts, Phi-4
    jae     .off
    cmp     edi, 18                     ; Qwen4, Ornith 1.5
    jae     .r
    test    edi, edi
    jz      .qwen
    mov     eax, CTH_ON | CTH_DEFAULT
    cmp     edi, 3                      ; DeepSeek-R1
    je      .r
    cmp     edi, 4
    je      .r
.default:
    mov     eax, CTH_ON | CTH_OFF | CTH_DEFAULT
    cmp     edi, 26
    je      .r
    cmp     edi, 16                     ; Granite 4.2, Nemotron
    je      .r
    cmp     edi, 17
    je      .r
.off:
    mov     eax, CTH_OFF
.r: ret
.qwen:
    test    esi, CRF_NOBLOCK
    jnz     .off
    ret

chat_name:
    xor     eax, eax
    cmp     rdi, CT_KINDS
    jae     .r
    shl     edi, 4
    lea     rax, [rel ct_names]
    add     rax, rdi
.r: ret

section .rodata
align 16
ct_names:                               ; 16 bytes each, zeros after the name
    CT_READ CT_KNAMES
ct_texts:
    CT_READ CT_TEXTS
align 2
ct_toffs:
    CT_READ CT_TOFFS
ct_kinds:
    CT_READ CT_KOFFS
ct_progs:
    CT_READ CT_PROGS
ct_chan_end:    db "<channel|>"
ct_chan_start:  db "<|channel>"
ct_esc:                                 ; chat_esc's rules: "<|" and the media placeholders,
    db 2, "<|", 1, 0, 1, " "
    db 7, "<image>", 1, 0, 1, " "
    db 7, "<video>", 1, 0, 1, " "
ct_esc_i:                               ; then an instruction's reasoning effort
    db 16, "Reasoning effort", 10, 6, 8, "strength"
    db 16, "Reasoning Effort", 10, 6, 8, "Strength"
    db 16, "reasoning effort", 10, 6, 8, "strength"
    db 16, "REASONING EFFORT", 10, 6, 8, "STRENGTH"
ct_esc_e:
ct_strength:    db "reasoning strength:"
ct_to_self:     db "to=self", 0
ct_think_open:  db "<think>", 10
ct_think_close: db 10, "</think>", 10, 10
ct_why_kind:    db "this image does not have the model's chat template", 0
ct_why_roles:   db "this model's chat template takes only user and assistant messages", 0
ct_why_turns:   db "this model's chat template needs user and assistant messages in turn, from a user message", 0
section .text
