// ============================================================================
// chat.inc -- the chat templates of shared/chat_rules.inc, ARM64 (shared/chat.inc
// is the x86-64 one): a conversation as the segments of a worker frame (GENERATE,
// DESIGN.md "Worker mode"): {u32 kind, u32 length} and token ids (1) or text (2).
// Included by a program that has the messages: {u64 role (0 system, 1 user,
// 2 assistant), text, bytes}.
//
// chat_render(x0 = CR_*) -> x0 = the end of the segments; 0: they do not fit;
// -1: the template refuses the messages, CR_WHY says why
// chat_reply(x0 = CF_*, x1 = bytes, x2 = n, w3 = token id, x4 = READY's ids) -> x1, x2: a
// token of the reply as the client gets it (server/archtmpl.go harmonyFilter,
// museFilter, inklingFilter, gemmaFilter, TrimsReplySpace). Leaf; clobbers x9-x12
// chat_name(x0 = kind) -> x0 = its family's name, 0: no such kind
// chat_thinks(x0 = kind, x1 = CRF_* of the model) -> w0 = CTH_*: what a request's think
// switch can do (server/archtmpl.go thinking). Leaf; clobbers x9
// ============================================================================
        .equ    CR_KIND,        0               // READY's kind (0: Qwen3's layout)
        .equ    CR_IDS,         8               // -> u32 ids[]
        .equ    CR_MSGS,        16
        .equ    CR_NMSG,        24
        .equ    CR_FLAGS,       32              // CRF_*
        .equ    CR_DATE,        40              // -> 10 characters, YYYY-MM-DD
        .equ    CR_OUT,         48              // where the segments go, and the end of that room
        .equ    CR_END,         56
        .equ    CR_SEGS,        64              // out: segments
        .equ    CR_WHY,         72              // out: the refusal
        .equ    CR_SPLIT,       80              // out, with CRF_SPLIT: where the last message's text ends in CR_OUT,
        .equ    CR_SPLITN,      88              // and the segments up to there
        .equ    CR_SIZE,        96
        .equ    CRF_THINK,      1               // thinking is on
        .equ    CRF_OPENS,      2               // kind 0: the prompt then ends in <think> \n (Qwen3.5)
        .equ    CRF_NOBLOCK,    4               // kind 0: the template has no think block (Qwen3-Next)
        .equ    CRF_SPLIT,      16              // the last message, a user's, stays open: what closes it and starts the reply is in
                                                // segments of its own (server/template.go openPrompt)
        .equ    CRF_ANSWER,     8               // the reply is JSON: the prompt opens the answer's message

        .equ    CTH_ON,         1               // thinking can be turned on
        .equ    CTH_OFF,        2               // and off
        .equ    CTH_DEFAULT,    4               // and is on without the switch
        .equ    CTH_LEVELS,     8               // levels of effort
        .equ    CTH_ALWAYS,     16              // the model reasons with the switch off, too

        .equ    CF_KIND,        0               // u32; the rest zero when the reply starts
        .equ    CF_THINK,       4               // u32 thinking is on
        .equ    CF_STATE,       8               // u8 gpt-oss: 0 outside a message, 1 after <|channel|>, 2 writing, 3 not
        .equ    CF_CHAN,        9               // u8 the channel: 2 no name yet, 1 final, 0 another
        .equ    CF_BEGUN,       10              // u8 Mistral: the reply has begun; Muse Glimmer: a message to the user has
        .equ    CF_HDR,         11              // u8 Muse Glimmer: how much of "to=self" the header ends with
        .equ    CF_SIZE,        16

        .equ    CM_ROLE,        0
        .equ    CM_TEXT,        8
        .equ    CM_LEN,         16
        .equ    CM_SIZE,        24
        .equ    CM_SYSTEM,      0
        .equ    CM_USER,        1
        .equ    CM_ASST,        2

// ---- the table (chat_rules.inc), read once per pass ----
        .equ    CT_NUM,         1
        .equ    CT_TEXTS,       2
        .equ    CT_TOFFS,       3
        .equ    CT_PROGS,       4
        .equ    CT_KOFFS,       5
        .equ    CT_KNAMES,      6
        .set    ct_n, 0
.macro  CT_NOTE text:vararg
.endm
.macro  CT_TEXT id
        .if     CT_PASS == CT_NUM
        .equ    CTT_\id, ct_n
        .set    ct_n, ct_n + 1
        .elseif CT_PASS == CT_TEXTS
ct_x_\id:
        .elseif CT_PASS == CT_TOFFS
        .hword  ct_x_\id - ct_texts
        .endif
.endm
.macro  CT_S text
        .if     CT_PASS == CT_TEXTS
        .ascii  "\text"
        .endif
.endm
.macro  CT_B byte
        .if     CT_PASS == CT_TEXTS
        .byte   \byte
        .endif
.endm
.macro  CT_KIND n, name
        .if     CT_PASS == CT_NUM
        .set    CT_KINDS, \n                    // (the last one ends the table)
        .elseif CT_PASS == CT_PROGS
ct_k_\n:
        .elseif CT_PASS == CT_KOFFS
        .hword  ct_k_\n - ct_progs
        .elseif CT_PASS == CT_KNAMES
        .asciz  "\name"
        .balign 16, 0
        .endif
.endm
.macro  CT_ENUM pre, first, rest:vararg
        .equ    \pre\()_\first, ct_n
        .set    ct_n, ct_n + 1
        .ifnb   \rest
        CT_ENUM \pre, \rest
        .endif
.endm
        CT_ENUM CTO, ID, LIT, SEP, CUT, ROLE, BODY, DATE, EACH, NEXT, TAKE, AGAIN, WHEN, END, TURNS, DONE, IDN, NAME
        .set    ct_n, 0
        CT_ENUM CTB, RAW, TRIM, AFTER, AFTERTRIM, VISIBLE, REASON, THOUGHTS, AFTEREND, ESC, ESCVIS, INSTR
        .set    ct_n, 0
        CT_ENUM CTC, USER, ASST, SYSTEM, NOTASST, ASST_TEXT, FIRSTSYS, NOTFIRSTSYS, FIRSTSYS_TEXT
        CT_ENUM CTC, SYS_ID, SYS_TEXT, THINK, NOTHINK, CLOSED, OPENED, TURN, TURNEND, THINKSYS, THINKSYS_TEXT, NOSTRENGTH, NOTSYS1, ANSWER
        CT_ENUM CTC, SYSNOTHINK, OPENS, JOINS, ANSWERS
        .set    ct_n, 0
        .equ    CTR_PLAIN,      0
        .equ    CTR_GEMMA,      1
.macro  CT_OP op, arg=0
        .if     CT_PASS == CT_PROGS
        .byte   CTO_\op, \arg
        .endif
.endm
.macro  CT_ID n
        CT_OP   ID, \n
.endm
.macro  CT_IDN n
        CT_OP   IDN, \n
.endm
.macro  CT_LIT text
        CT_OP   LIT, CTT_\text
.endm
.macro  CT_SEP text
        CT_OP   SEP, CTT_\text
.endm
.macro  CT_NAME text
        CT_OP   NAME, CTT_\text
.endm
.macro  CT_CUT
        CT_OP   CUT
.endm
.macro  CT_ROLE how
        CT_OP   ROLE, CTR_\how
.endm
.macro  CT_BODY how
        CT_OP   BODY, CTB_\how
.endm
.macro  CT_DATE
        CT_OP   DATE
.endm
.macro  CT_EACH
        CT_OP   EACH
.endm
.macro  CT_NEXT
        CT_OP   NEXT
.endm
.macro  CT_TAKE
        CT_OP   TAKE
.endm
.macro  CT_AGAIN
        CT_OP   AGAIN
.endm
.macro  CT_WHEN cond
        CT_OP   WHEN, CTC_\cond
.endm
.macro  CT_END
        CT_OP   END
.endm
.macro  CT_TURNS
        CT_OP   TURNS
.endm
.macro  CT_DONE
        CT_OP   DONE
.endm
.macro  CT_READ pass
        .set    CT_PASS, \pass
        .include "chat_rules.inc"
.endm
        CT_READ CT_NUM

.macro  CT_ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm
// a jump by w\n through a table of offsets (halfwords) at \table
.macro  CT_JUMP n, table
        adr     x9, \table
        ldrsh   x10, [x9, w\n, uxtw #1]
        add     x9, x9, x10
        br      x9
.endm

        .text
// x19 = CR_*, x20 = the program, x21 = where the next byte goes, x22 = the end of the room,
// x23 = the message at hand, x24 = messages left with it, x25 = the loop's first line,
// x26 = the segment being written (0: none), x27 = CT_SEP or NOTSYS1 was here, w28 = the line's argument
        .type chat_render, %function
chat_render:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0
        stp     xzr, xzr, [x19, #CR_SEGS]       // CR_SEGS, CR_WHY
        ldp     x21, x22, [x19, #CR_OUT]
        ldp     x23, x24, [x19, #CR_MSGS]
        mov     x26, #0
        mov     x27, #0
        ldr     x9, [x19, #CR_KIND]
        CT_ADDR x0, ct_why_kind
        cmp     x9, #CT_KINDS
        b.hs    .Lct_refuse
        CT_ADDR x10, ct_kinds
        ldrh    w9, [x10, x9, lsl #1]
        CT_ADDR x20, ct_progs
        add     x20, x20, x9
.Lct_op:
        ldrb    w11, [x20], #1
        ldrb    w28, [x20], #1
        CT_JUMP 11, .Lct_ops
.Lct_ops:
        .hword  .Lo_id - .Lct_ops, .Lo_lit - .Lct_ops, .Lo_sep - .Lct_ops, .Lo_cut - .Lct_ops
        .hword  .Lo_role - .Lct_ops, .Lo_body - .Lct_ops, .Lo_date - .Lct_ops, .Lo_each - .Lct_ops
        .hword  .Lo_next - .Lct_ops, .Lo_take - .Lct_ops, .Lo_again - .Lct_ops, .Lo_when - .Lct_ops
        .hword  .Lct_op - .Lct_ops, .Lo_turns - .Lct_ops, .Lo_done - .Lct_ops, .Lo_idn - .Lct_ops
        .hword  .Lo_name - .Lct_ops
        .balign 4

.Lo_idn:
        ldr     x9, [x19, #CR_IDS]
        ldr     w0, [x9, w28, uxtw #2]
        add     w0, w0, #1
        b       .Lo_tok
.Lo_id: ldr     x9, [x19, #CR_IDS]
        ldr     w0, [x9, w28, uxtw #2]
.Lo_tok:
        cbz     x26, 1f                         // into the open token segment, or a new one
        ldr     w9, [x26]
        cmp     w9, #1
        b.eq    2f
1:      add     x9, x21, #12
        cmp     x9, x22
        b.hi    .Lct_long
        mov     w9, #1
        bl      .Lct_open
2:      add     x9, x21, #4
        cmp     x9, x22
        b.hi    .Lct_long
        str     w0, [x21], #4
        ldr     w9, [x26, #4]
        add     w9, w9, #1
        str     w9, [x26, #4]
        b       .Lct_op
// a new segment of kind w9
.Lct_open:
        mov     x26, x21
        stp     w9, wzr, [x21], #8
        ldr     x9, [x19, #CR_SEGS]
        add     x9, x9, #1
        str     x9, [x19, #CR_SEGS]
        ret

.Lct_long:
        mov     x0, #0
        b       .Lct_r
.Lct_refuse:                                    // x0 = the line
        str     x0, [x19, #CR_WHY]
        mov     x0, #-1
        b       .Lct_r
.Lo_done:
        mov     x0, x21
.Lct_r: ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #112
        ret

.Lo_sep:
        mov     x9, x27
        mov     x27, #1
        cbz     x9, .Lct_op
.Lo_lit:
        CT_ADDR x9, ct_toffs
        add     x9, x9, w28, uxtw #1
        ldrh    w10, [x9]
        ldrh    w1, [x9, #2]
        sub     w1, w1, w10
        CT_ADDR x0, ct_texts
        add     x0, x0, x10
.Lct_piece:                                     // x0, x1 = text for the piece
        bl      chat_text
        cbz     x0, .Lct_op
        b       .Lct_long
.Lo_name:                                       // a segment of its own: the token of this text
        CT_ADDR x9, ct_toffs
        add     x9, x9, w28, uxtw #1
        ldrh    w10, [x9]
        ldrh    w1, [x9, #2]
        sub     w1, w1, w10
        CT_ADDR x0, ct_texts
        add     x0, x0, x10
        add     x9, x21, x1
        add     x9, x9, #8
        cmp     x9, x22
        b.hi    .Lct_long
        mov     w9, #7
        bl      .Lct_open
        str     w1, [x26, #4]
        mov     x26, #0
1:      ldrb    w9, [x0], #1
        strb    w9, [x21], #1
        subs    x1, x1, #1
        b.ne    1b
        b       .Lct_op
.Lo_cut:
        bl      chat_cut
        b       .Lct_op
.Lo_role:
        ldr     x9, [x23, #CM_ROLE]
        cmp     w28, #CTR_GEMMA
        mov     w10, #CTT_assistant
        mov     w11, #CTT_model
        csel    w28, w11, w10, eq
        mov     w10, #CTT_user
        cmp     x9, #CM_USER
        csel    w28, w10, w28, eq
        mov     w10, #CTT_system
        cmp     x9, #CM_SYSTEM
        csel    w28, w10, w28, eq
        b       .Lo_lit
.Lo_date:
        ldr     x0, [x19, #CR_DATE]
        mov     x1, #10
        b       .Lct_piece

.Lo_each:
        mov     x25, x20
        cbnz    x24, .Lct_op
1:      ldrb    w9, [x20], #2
        cmp     w9, #CTO_NEXT
        b.ne    1b
        b       .Lct_op
.Lo_next:
        add     x23, x23, #CM_SIZE
        subs    x24, x24, #1
        csel    x20, x25, x20, ne
        b       .Lct_op
.Lo_take:
        add     x23, x23, #CM_SIZE
        sub     x24, x24, #1
        b       .Lct_op
.Lo_again:
        ldp     x23, x24, [x19, #CR_MSGS]
        b       .Lct_op

.Lo_turns:                                      // user, assistant, user ...
        mov     x9, x23
        mov     x10, #0
1:      cmp     x10, x24
        b.hs    .Lct_op
        ldr     x11, [x9], #CM_SIZE
        CT_ADDR x0, ct_why_roles
        cbz     x11, .Lct_refuse                // CM_SYSTEM
        CT_ADDR x0, ct_why_turns
        and     x12, x10, #1
        add     x12, x12, #CM_USER
        cmp     x11, x12
        b.ne    .Lct_refuse
        add     x10, x10, #1
        b       1b

// ---- CT_WHEN: w0 = the role at hand (3: no message), w1 = the flags; flags EQ: it holds ----
.Lo_when:
        mov     w0, #3
        cbz     x24, 1f
        ldr     w0, [x23, #CM_ROLE]
1:      ldr     w1, [x19, #CR_FLAGS]
        CT_JUMP 28, .Lct_conds
.Lct_conds:
        .hword  .Lw_user - .Lct_conds, .Lw_asst - .Lct_conds, .Lw_sys - .Lct_conds, .Lw_nasst - .Lct_conds
        .hword  .Lw_asstx - .Lct_conds, .Lw_sys - .Lct_conds, .Lw_nsys - .Lct_conds, .Lw_sysx - .Lct_conds
        .hword  .Lw_sysid - .Lct_conds, .Lw_systx - .Lct_conds, .Lw_think - .Lct_conds, .Lw_nothink - .Lct_conds
        .hword  .Lw_closed - .Lct_conds, .Lw_opened - .Lct_conds, .Lw_turn - .Lct_conds, .Lw_turnend - .Lct_conds
        .hword  .Lw_thsys - .Lct_conds, .Lw_thsysx - .Lct_conds, .Lw_nostr - .Lct_conds, .Lw_nsys1 - .Lct_conds
        .hword  .Lw_answer - .Lct_conds, .Lw_sysnoth - .Lct_conds, .Lw_opens - .Lct_conds, .Lw_joins - .Lct_conds
        .hword  .Lw_answers - .Lct_conds
        .balign 4
.Lw_sysnoth:
        tbnz    w1, #0, .Lw_no                  // CRF_THINK
        b       .Lw_sys
.Lw_opens:                                      // a user's, not after a user's
        cmp     w0, #CM_USER
        b.ne    .Lw_no
        ldr     x9, [x19, #CR_MSGS]
        cmp     x23, x9
        b.eq    .Lct_op
        ldr     x9, [x23, #CM_ROLE - CM_SIZE]
        cmp     x9, #CM_USER
        b.ne    .Lct_op
        b       .Lw_no
.Lw_joins:                                      // a user's after a user's
        cmp     w0, #CM_USER
        b.ne    .Lw_no
        ldr     x9, [x19, #CR_MSGS]
        cmp     x23, x9
        b.eq    .Lw_no
        ldr     x9, [x23, #CM_ROLE - CM_SIZE]
        cmp     x9, #CM_USER
        b       .Lw_eq
.Lw_answers:                                    // an assistant's after a user's, or after a system message
        cmp     w0, #CM_ASST                    // that isn't the first message
        b.ne    .Lw_no
        ldr     x9, [x19, #CR_MSGS]
        subs    x9, x23, x9
        b.eq    .Lw_no
        ldr     x10, [x23, #CM_ROLE - CM_SIZE]
        cmp     x10, #CM_USER
        b.eq    .Lct_op
        cmp     x10, #CM_SYSTEM
        b.ne    .Lw_no
        cmp     x9, #CM_SIZE
        b.ne    .Lct_op
        b       .Lw_no
.Lw_answer:
        tst     w1, #CRF_ANSWER
        b.ne    .Lct_op
        b       .Lw_no
.Lw_nsys1:                                      // no system message at hand, the first time
        cmp     w0, #CM_SYSTEM
        b.eq    .Lw_no
        mov     x9, x27
        mov     x27, #1
        cbz     x9, .Lct_op
        b       .Lw_no
.Lw_thsys:
        tbz     w1, #0, .Lw_no                  // CRF_THINK
        b       .Lw_sys
.Lw_thsysx:
        tbz     w1, #0, .Lw_no
        b       .Lw_sysx
.Lw_user:
        cmp     w0, #CM_USER
        b       .Lw_eq
.Lw_asst:
        cmp     w0, #CM_ASST
        b       .Lw_eq
.Lw_sys:
        cmp     w0, #CM_SYSTEM
.Lw_eq: b.eq    .Lct_op
.Lw_no: ldrb    w9, [x20], #2
        cmp     w9, #CTO_END
        b.ne    .Lw_no
        b       .Lct_op
.Lw_nasst:
        cmp     w0, #CM_ASST
        b.ne    .Lct_op
        b       .Lw_no
.Lw_nsys:
        cmp     w0, #CM_SYSTEM
        b.ne    .Lct_op
        b       .Lw_no
.Lw_asstx:
        cmp     w0, #CM_ASST
        b.ne    .Lw_no
        ldr     x9, [x23, #CM_LEN]
        cbnz    x9, .Lct_op
        b       .Lw_no
.Lw_sysx:
        cmp     w0, #CM_SYSTEM
        b.ne    .Lw_no
        ldr     x9, [x23, #CM_LEN]
        cbnz    x9, .Lct_op
        b       .Lw_no
.Lw_sysid:
        cmp     w0, #CM_SYSTEM
        b.ne    .Lw_no
        ldr     x9, [x19, #CR_IDS]
        ldr     w9, [x9, #8*4]
        cbnz    w9, .Lct_op
        b       .Lw_no
.Lw_systx:
        cmp     w0, #CM_SYSTEM
        b.ne    .Lw_no
        ldr     x9, [x19, #CR_IDS]
        ldr     w9, [x9, #8*4]
        cbz     w9, .Lct_op
        b       .Lw_no
.Lw_think:
        tst     w1, #CRF_THINK
        b.ne    .Lct_op
        b       .Lw_no
.Lw_nothink:
        tst     w1, #CRF_THINK
        b       .Lw_eq
.Lw_closed:
        mov     w9, #(CRF_THINK | CRF_NOBLOCK)
        tst     w1, w9
        b       .Lw_eq
.Lw_opened:
        and     w9, w1, #(CRF_THINK | CRF_OPENS)
        cmp     w9, #(CRF_THINK | CRF_OPENS)
        b       .Lw_eq
.Lw_turn:                                       // not an assistant's after an assistant's
        cmp     w0, #CM_ASST
        b.ne    .Lct_op
        ldr     x9, [x19, #CR_MSGS]
        cmp     x23, x9
        b.eq    .Lct_op
        ldr     x9, [x23, #CM_ROLE - CM_SIZE]
        cmp     x9, #CM_ASST
        b.ne    .Lct_op
        b       .Lw_no
.Lw_turnend:                                    // not an assistant's before an assistant's
        cmp     w0, #CM_ASST
        b.ne    .Lct_op
        cmp     x24, #2
        b.lo    .Lct_op
        ldr     x9, [x23, #CM_SIZE + CM_ROLE]
        cmp     x9, #CM_ASST
        b.ne    .Lct_op
        b       .Lw_no

.Lw_nostr:                                      // "reasoning strength:", any case, in the open piece
        add     x0, x26, #8
        ldr     w1, [x26, #4]
        CT_ADDR x2, ct_strength
1:      cmp     x1, #19
        b.lo    .Lct_op
        mov     x3, #0
2:      ldrb    w9, [x0, x3]
        sub     w10, w9, #'A'
        cmp     w10, #26
        add     w10, w9, #32
        csel    w9, w10, w9, lo
        ldrb    w10, [x2, x3]
        cmp     w9, w10
        b.ne    3f
        add     x3, x3, #1
        cmp     x3, #19
        b.lo    2b
        b       .Lw_no
3:      add     x0, x0, #1
        sub     x1, x1, #1
        b       1b

// ---- CT_BODY: x0, x1 = the message's text ----
.Lo_body:
        ldp     x0, x1, [x23, #CM_TEXT]
        cmp     x24, #1
        b.ne    3f
        ldr     w9, [x19, #CR_FLAGS]
        tbz     w9, #4, 3f                      // CRF_SPLIT
        ldr     x9, [x23, #CM_ROLE]
        cmp     x9, #CM_USER
        b.ne    3f
        cmp     w28, #CTB_ESC                   // (what follows is trimmed with it, or not at all)
        b.eq    1f
        bl      chat_text
        b       2f
1:      mov     x2, #(ct_esc_i - ct_esc)
        bl      chat_esc
2:      cbnz    x0, .Lct_long
        ldr     x9, [x19, #CR_SEGS]
        stp     x21, x9, [x19, #CR_SPLIT]       // and CR_SPLITN
        mov     x26, #0
        b       .Lct_op
3:      CT_JUMP 28, .Lct_bodies
.Lct_bodies:
        .hword  .Lct_piece - .Lct_bodies, .Lb_trim - .Lct_bodies, .Lb_after - .Lct_bodies, .Lb_atrim - .Lct_bodies
        .hword  .Lb_visible - .Lct_bodies, .Lb_reason - .Lct_bodies, .Lb_thoughts - .Lct_bodies, .Lb_aend - .Lct_bodies
        .hword  .Lb_esc - .Lct_bodies, .Lb_escvis - .Lct_bodies, .Lb_instr - .Lct_bodies
        .balign 4
.Lb_instr:
        mov     x2, #(ct_esc_e - ct_esc)
        b       2f
.Lb_escvis:
        mov     x28, x0
        bl      chat_after
        cmp     x0, x28
        b.eq    .Lb_esc
1:      cbz     x1, .Lct_op
        ldrb    w9, [x0]
        cmp     w9, #10
        b.ne    .Lb_esc
        add     x0, x0, #1
        sub     x1, x1, #1
        b       1b
.Lb_esc:
        mov     x2, #(ct_esc_i - ct_esc)
2:      bl      chat_esc
        cbz     x0, .Lct_op
        b       .Lct_long
.Lb_after:
        bl      chat_after
        b       .Lct_piece
.Lb_atrim:
        bl      chat_after
.Lb_trim:
        bl      chat_trim
        b       .Lct_piece
.Lb_aend:
        bl      chat_after
        bl      chat_trimend
        b       .Lct_piece
.Lb_visible:
        mov     x28, x0
        bl      chat_after
        cmp     x0, x28
        b.eq    .Lct_piece
1:      cbz     x1, .Lct_op
        ldrb    w9, [x0]
        cmp     w9, #10
        b.ne    .Lct_piece
        add     x0, x0, #1
        sub     x1, x1, #1
        b       1b
.Lb_reason:                                     // up to the tag, trimmed, without "<think>", trimmed
        mov     x28, x0
        bl      chat_after
        cmp     x0, x28
        b.eq    .Lct_op
        sub     x1, x0, #8
        sub     x1, x1, x28
        mov     x0, x28
        bl      chat_trim
        cmp     x1, #7
        b.lo    .Lb_trim
        ldr     w9, [x0]
        ldr     w10, =0x6968743C                // "<thi"
        cmp     w9, w10
        b.ne    .Lb_trim
        ldur    w9, [x0, #3]
        ldr     w10, =0x3E6B6E69                // "ink>"
        cmp     w9, w10
        b.ne    .Lb_trim
        add     x0, x0, #7
        sub     x1, x1, #7
        b       .Lb_trim
.Lb_thoughts:                                   // of each piece up to a <channel|>, what is before its
        ldr     w9, [x19, #CR_FLAGS]            // <|channel>, in the output, trimmed there
        tbz     w9, #0, 5f                      // CRF_THINK
        bl      chat_after
5:      stp     x21, x1, [sp, #96]
        mov     x28, x0                         // the rest ([sp, #104]: its length)
        bl      chat_cut
1:      mov     x0, x28
        ldr     x1, [sp, #104]
        CT_ADDR x2, ct_chan_end
        bl      chat_find
        mov     x3, x9                          // the part's length, -1: it is the last one
        cmp     x9, #0
        csel    x1, x1, x9, lt
        CT_ADDR x2, ct_chan_start
        bl      chat_find
        cmp     x9, #0
        csel    x1, x1, x9, lt
        bl      chat_text                       // (keeps x3)
        cbnz    x0, .Lct_long
        tbnz    x3, #63, 2f
        add     x3, x3, #10
        add     x28, x28, x3
        ldr     x1, [sp, #104]
        sub     x1, x1, x3
        str     x1, [sp, #104]
        b       1b
2:      ldr     x9, [sp, #96]
        cmp     x9, x21
        b.eq    .Lct_op                         // nothing written
        add     x0, x26, #8
        ldr     w1, [x26, #4]
        bl      chat_trim
        cbz     x1, 4f
        str     w1, [x26, #4]
        add     x21, x26, #8
3:      ldrb    w9, [x0], #1
        strb    w9, [x21], #1
        subs    x1, x1, #1
        b.ne    3b
        b       .Lct_op
4:      mov     x21, x26
        mov     x26, #0
        ldr     x9, [x19, #CR_SEGS]
        sub     x9, x9, #1
        str     x9, [x19, #CR_SEGS]
        b       .Lct_op
        .size chat_render, . - chat_render
        .ltorg

// chat_text(x0, x1): onto the open piece of text, or a new one -> x0 = 0, 1: no
// room. Keeps x2-x8; clobbers x9-x12
chat_text:
        cbz     x1, 8f
        cbz     x26, 1f
        ldr     w9, [x26]
        cmp     w9, #2
        b.eq    2f
1:      add     x9, x21, #8
        cmp     x9, x22
        b.hi    9f
        mov     x26, x21
        mov     w9, #2
        stp     w9, wzr, [x21], #8
        ldr     x9, [x19, #CR_SEGS]
        add     x9, x9, #1
        str     x9, [x19, #CR_SEGS]
2:      sub     x9, x22, x21
        cmp     x9, x1
        b.lo    9f
        ldr     w9, [x26, #4]
        add     w9, w9, w1
        str     w9, [x26, #4]
3:      subs    x1, x1, #16
        b.lo    4f
        ldp     x9, x10, [x0], #16
        stp     x9, x10, [x21], #16
        b       3b
4:      adds    x1, x1, #16
        b.eq    8f
5:      ldrb    w9, [x0], #1
        strb    w9, [x21], #1
        subs    x1, x1, #1
        b.ne    5b
8:      mov     x0, #0
        ret
9:      mov     x0, #1
        ret

// chat_esc(x0, x1, x2 = bytes of ct_esc's rules): the text by those rules, onto the open
// piece -> x0 = 0, 1: no room. Clobbers what chat_text does, x1-x7
chat_esc:
        str     x30, [sp, #-16]!
        mov     x3, x0                          // what is not written yet, the end
        add     x4, x0, x1
        mov     x5, x0                          // where a rule is looked for
        CT_ADDR x9, ct_esc
        add     x6, x9, x2                      // the rules' end
1:      cmp     x5, x4
        b.hs    8f
        CT_ADDR x7, ct_esc                      // a rule: its text, how much of that stays, how
2:      ldrb    w9, [x7]                        // much goes, what comes in: {n, text}, n, n, {n, text}
        add     x10, x5, x9
        cmp     x10, x4
        b.hi    4f
        mov     x10, #0
3:      add     x11, x7, x10
        ldrb    w11, [x11, #1]
        ldrb    w12, [x5, x10]
        cmp     w11, w12
        b.ne    4f
        add     x10, x10, #1
        cmp     x10, x9
        b.lo    3b
        add     x7, x7, x9                      // found
        ldrb    w9, [x7, #1]
        add     x5, x5, x9
        mov     x0, x3
        sub     x1, x5, x3
        ldrb    w9, [x7, #2]
        add     x5, x5, x9
        mov     x3, x5
        bl      chat_text                       // (keeps x3-x7)
        cbnz    x0, 9f
        ldrb    w1, [x7, #3]
        add     x0, x7, #4
        bl      chat_text
        cbnz    x0, 9f
        b       1b
4:      add     x7, x7, x9
        ldrb    w9, [x7, #3]
        add     x7, x7, x9
        add     x7, x7, #4
        cmp     x7, x6
        b.lo    2b
        add     x5, x5, #1
        b       1b
8:      mov     x0, x3
        sub     x1, x4, x3
        bl      chat_text
9:      ldr     x30, [sp], #16
        ret

// chat_cut(): the open piece of text is complete. Clobbers x9
chat_cut:
        cbz     x26, 1f
        ldr     w9, [x26]
        cmp     w9, #2
        csel    x26, xzr, x26, eq
1:      ret

// chat_after(x0, x1) -> x0, x1: the text after its last "</think>", else as it is
chat_after:
        subs    x9, x1, #8
        b.lo    2f
        ldr     x10, =0x3E6B6E6968742F3C        // "</think>"
1:      ldr     x11, [x0, x9]
        cmp     x11, x10
        b.eq    3f
        subs    x9, x9, #1
        b.pl    1b
2:      ret
3:      add     x9, x9, #8
        add     x0, x0, x9
        sub     x1, x1, x9
        ret

// chat_find(x0, x1, x2 = 10 characters) -> x9 = where they are first, -1: nowhere.
// Keeps x0, x1, x3
chat_find:
        ldr     x10, [x2]
        ldrh    w11, [x2, #8]
        mov     x9, #0
1:      add     x12, x9, #10
        cmp     x12, x1
        b.hi    3f
        add     x12, x0, x9
        ldr     x13, [x12]
        cmp     x13, x10
        b.ne    2f
        ldrh    w13, [x12, #8]
        cmp     w13, w11
        b.eq    4f
2:      add     x9, x9, #1
        b       1b
3:      mov     x9, #-1
4:      ret

// chat_space(x0, x1 > 0) -> w9 = bytes of the white space character there (Unicode's
// White_Space, as Go's strings.TrimSpace), 0: none. Clobbers x10-x12
chat_space:
        ldrb    w9, [x0]
        cmp     w9, #' '
        b.eq    1f
        sub     w10, w9, #9                     // \t \n \v \f \r
        cmp     w10, #4
        b.ls    1f
        cmp     x1, #2
        b.lo    8f
        ldrb    w10, [x0, #1]
        cmp     w9, #0xC2                       // U+0085, U+00A0
        b.ne    2f
        cmp     w10, #0x85
        mov     w11, #0xA0
        ccmp    w10, w11, #4, ne
        b.ne    8f
        mov     w9, #2
        ret
1:      mov     w9, #1
        ret
2:      cmp     x1, #3
        b.lo    8f
        ldrb    w11, [x0, #2]
        orr     w10, w11, w10, lsl #8           // the two bytes after, first one high
        orr     w10, w10, w9, lsl #16
        ldr     w11, =0xE19A80                  // U+1680
        cmp     w10, w11
        b.eq    7f
        ldr     w11, =0xE38080                  // U+3000
        cmp     w10, w11
        b.eq    7f
        ldr     w11, =0xE28080                  // U+2000 .. U+200A
        subs    w12, w10, w11
        b.lo    8f
        cmp     w12, #10
        b.ls    7f
        cmp     w12, #0x28                      // U+2028, U+2029, U+202F, U+205F
        b.eq    7f
        cmp     w12, #0x29
        b.eq    7f
        cmp     w12, #0x2F
        b.eq    7f
        cmp     w12, #0x11F
        b.eq    7f
8:      mov     w9, #0
        ret
7:      mov     w9, #3
        ret

// chat_trim(x0, x1) -> x0, x1 without white space at either end; chat_trimend: at the
// end. Clobbers x9-x15
chat_trimend:
        mov     x15, x30
        cbz     x1, 9f
        b       2f
chat_trim:
        mov     x15, x30
1:      cbz     x1, 9f
        bl      chat_space
        cbz     w9, 2f
        add     x0, x0, x9
        sub     x1, x1, x9
        b       1b
2:      mov     x13, x0                         // from here on the end: x13, x14 = the text
        mov     x14, x1
3:      mov     x1, #1                          // the last character's first byte: at most two
4:      cmp     x1, x14                         // continuation bytes back
        b.hi    8f
        add     x0, x13, x14
        sub     x0, x0, x1
        ldrb    w9, [x0]
        and     w9, w9, #0xC0
        cmp     w9, #0x80
        b.ne    5f
        add     x1, x1, #1
        cmp     x1, #3
        b.ls    4b
        b       8f
5:      bl      chat_space                      // (keeps x1)
        cmp     x9, x1
        b.ne    8f
        subs    x14, x14, x1
        b.ne    3b
8:      mov     x0, x13
        mov     x1, x14
9:      ret     x15

        .type chat_reply, %function
chat_reply:
        ldr     w9, [x0, #CF_KIND]
        cmp     w9, #13
        b.eq    .Lcf_harmony
        cmp     w9, #21
        b.eq    .Lcf_muse
        cmp     w9, #22
        b.eq    .Lcf_inkling
        cmp     w9, #11
        ccmp    w9, #12, #4, ne
        b.eq    .Lcf_gemma
        cmp     w9, #7                          // Mistral: SentencePiece's space in front of a reply
        b.ne    1f
        cbz     x2, 1f
        ldrb    w9, [x0, #CF_BEGUN]
        cbnz    w9, 1f
        mov     w9, #1
        strb    w9, [x0, #CF_BEGUN]
        ldrb    w9, [x1]
        cmp     w9, #' '
        b.ne    1f
        add     x1, x1, #1
        sub     x2, x2, #1
1:      ret
.Lcf_harmony:                                   // <|start|> 0, <|message|> 1, <|end|> 2, <|channel|> 3
        ldp     w9, w10, [x4, #8]
        cmp     w3, w10
        b.eq    .Lcf_channel
        cmp     w3, w9
        b.eq    .Lcf_end
        ldp     w9, w10, [x4]
        cmp     w3, w10
        b.eq    .Lcf_message
        cmp     w3, w9
        b.eq    .Lcf_end
        ldrb    w9, [x0, #CF_STATE]
        cmp     w9, #2
        b.eq    1b
        cmp     w9, #1
        b.ne    .Lcf_none
        ldrb    w9, [x0, #CF_CHAN]              // the channel's name
        cmp     w9, #2
        b.ne    .Lcf_none
        strb    wzr, [x0, #CF_CHAN]
        cmp     x2, #5
        b.ne    .Lcf_none
        ldr     w9, [x1]
        ldr     w10, =0x616E6966                // "fina"
        cmp     w9, w10
        b.ne    .Lcf_none
        ldrb    w9, [x1, #4]
        cmp     w9, #'l'
        b.ne    .Lcf_none
        mov     w9, #1
        strb    w9, [x0, #CF_CHAN]
.Lcf_none:
        mov     x2, #0
        ret
.Lcf_channel:
        mov     w9, #1
        strb    w9, [x0, #CF_STATE]
        mov     w9, #2
        strb    w9, [x0, #CF_CHAN]
        b       .Lcf_none
.Lcf_message:
        ldrb    w9, [x0, #CF_STATE]
        cmp     w9, #1
        b.ne    .Lcf_none
        mov     w9, #2
        strb    w9, [x0, #CF_STATE]
        ldrb    w9, [x0, #CF_CHAN]
        cmp     w9, #1
        b.eq    .Lcf_none
        CT_ADDR x1, ct_think_open               // with thinking on, the other channels' text too
        mov     x2, #8
        ldr     w9, [x0, #CF_THINK]
        cbnz    w9, 1b
        mov     w9, #3
        strb    w9, [x0, #CF_STATE]
        b       .Lcf_none
.Lcf_end:
        ldrb    w9, [x0, #CF_STATE]
        strb    wzr, [x0, #CF_STATE]
        cmp     w9, #2
        b.ne    .Lcf_none
        ldrb    w9, [x0, #CF_CHAN]
        cmp     w9, #1
        b.eq    .Lcf_none
        CT_ADDR x1, ct_think_close
        mov     x2, #11
        ret
.Lcf_gemma:                                     // <|channel>thought LF ... <channel|>, by the tokens' texts: with
        ldr     w9, [x0, #CF_THINK]             // thinking on alone
        cbz     w9, 9f
        cmp     x2, #10
        b.ne    3f
        ldr     x9, [x1]
        ldrh    w10, [x1, #8]
        CT_ADDR x12, ct_chan_start
        ldr     x11, [x12]
        ldrh    w12, [x12, #8]
        cmp     x9, x11
        ccmp    w10, w12, #0, eq
        b.ne    1f
        mov     w9, #1
        strh    w9, [x0, #CF_STATE]             // (CF_CHAN 0)
        mov     w9, #10
        strb    w9, [x0, #CF_HDR]
        CT_ADDR x1, ct_think_open
        mov     x2, #8
        ret
1:      CT_ADDR x12, ct_chan_end
        ldr     x11, [x12]
        ldrh    w12, [x12, #8]
        cmp     x9, x11
        ccmp    w10, w12, #0, eq
        b.ne    3f
        ldrb    w9, [x0, #CF_STATE]
        strb    wzr, [x0, #CF_STATE]
        cbz     w9, .Lcf_none
        ldrb    w9, [x0, #CF_HDR]
        CT_ADDR x1, ct_think_close
        mov     x2, #11
        cmp     w9, #10                         // the thoughts end a line themselves
        b.ne    9f
        add     x1, x1, #1
        mov     x2, #10
        ret
3:      ldrb    w9, [x0, #CF_STATE]
        cmp     w9, #1
        b.ne    5f
4:      cbz     x2, 9f                          // the channel's name, up to its line's end
        ldrb    w9, [x1], #1
        sub     x2, x2, #1
        cmp     w9, #10
        b.ne    4b
        mov     w9, #2
        strb    w9, [x0, #CF_STATE]
5:      cbz     x2, 9f
        add     x9, x1, x2
        ldurb   w9, [x9, #-1]
        strb    w9, [x0, #CF_HDR]
9:      ret
.Lcf_inkling:                                   // <|content_text|> 1, <|end_message|> 2, <|content_thinking|> 5
        ldp     w9, w10, [x4, #4]
        cmp     w3, w10
        b.eq    .Lcf_end
        cmp     w3, w9
        b.eq    6f
        ldr     w9, [x4, #20]
        cmp     w3, w9
        b.eq    7f
        ldrb    w9, [x0, #CF_STATE]
        cmp     w9, #2
        b.eq    1b
        b       .Lcf_none
6:      mov     w9, #2
        strb    w9, [x0, #CF_STATE]
        mov     w9, #1
        strb    w9, [x0, #CF_CHAN]
        b       .Lcf_none
7:      mov     w9, #1
        strb    w9, [x0, #CF_STATE]
        strb    wzr, [x0, #CF_CHAN]
        b       .Lcf_message
.Lcf_muse:                                      // <|start|> 1, <|message|> 2, <|eot|> 3, <|eom|> 4; CF_CHAN
        ldp     w9, w10, [x4, #4]               // 1: the message is not to "self"
        cmp     w3, w10
        b.eq    .Lcf_mu_message
        cmp     w3, w9
        b.eq    .Lcf_mu_end
        ldp     w9, w10, [x4, #12]
        cmp     w3, w10
        b.eq    .Lcf_mu_end
        cmp     w3, w9
        b.eq    .Lcf_mu_end
        ldrb    w9, [x0, #CF_STATE]
        cmp     w9, #2
        b.eq    1b
        cbnz    w9, .Lcf_none
        ldrb    w9, [x0, #CF_HDR]               // the header: how much of "to=self" it ends with
        CT_ADDR x12, ct_to_self
2:      cbz     x2, 4f
        ldrb    w10, [x1], #1
        sub     x2, x2, #1
        ldrb    w11, [x12, x9]                  // (its byte 7 is 0)
        cmp     w10, w11
        b.ne    3f
        add     w9, w9, #1
        cmp     w9, #7
        b.ls    2b
3:      cmp     w10, #'t'
        cset    w9, eq
        b       2b
4:      strb    w9, [x0, #CF_HDR]
        ret
.Lcf_mu_message:
        ldrb    w9, [x0, #CF_STATE]
        cbnz    w9, .Lcf_none
        mov     w9, #2
        strb    w9, [x0, #CF_STATE]
        ldrb    w9, [x0, #CF_HDR]
        cmp     w9, #7
        cset    w9, ne
        strb    w9, [x0, #CF_CHAN]
        b.ne    5f
        CT_ADDR x1, ct_think_open
        mov     x2, #8
        ldr     w9, [x0, #CF_THINK]
        cbnz    w9, 1b
        mov     w9, #3
        strb    w9, [x0, #CF_STATE]
        b       .Lcf_none
5:      ldrb    w10, [x0, #CF_BEGUN]            // a blank line between two of them
        mov     w9, #1
        strb    w9, [x0, #CF_BEGUN]
        cbz     w10, .Lcf_none
        CT_ADDR x1, ct_think_close + 9
        mov     x2, #2
        ret
.Lcf_mu_end:
        strb    wzr, [x0, #CF_HDR]
        b       .Lcf_end
        .size chat_reply, . - chat_reply

        .type chat_thinks, %function
chat_thinks:
        mov     x9, x0
        mov     w0, #(CTH_ON | CTH_OFF | CTH_LEVELS | CTH_ALWAYS)
        cmp     x9, #13                         // gpt-oss, Muse Glimmer, Inkling 2
        ccmp    x9, #21, #4, ne
        ccmp    x9, #22, #4, ne
        b.eq    1f
        mov     w0, #(CTH_ON | CTH_OFF | CTH_LEVELS)
        cmp     x9, #20                         // Qwen3.8
        b.eq    1f
        mov     w0, #(CTH_ON | CTH_OFF)
        cbz     x9, 2f
        cmp     x9, #11                         // Gemma 4
        ccmp    x9, #12, #4, ne
        b.eq    1f
        mov     w10, #(CTH_ON | CTH_OFF | CTH_DEFAULT)
        cmp     x9, #26                         // DeepSeek V4.1
        csel    w0, w10, w0, eq
        b.eq    1f
        cmp     x9, #23                         // Granite 3.0, Qwen3 without thoughts, Phi-4
        b.hs    3f
        cmp     x9, #18                         // Qwen4, Ornith 1.5
        b.hs    1f
        mov     w0, #(CTH_ON | CTH_DEFAULT)
        cmp     x9, #3                          // DeepSeek-R1
        b.eq    1f
        cmp     x9, #4
        b.eq    1f
        mov     w0, #(CTH_ON | CTH_OFF | CTH_DEFAULT)
        cmp     x9, #16                         // Granite 4.2, Nemotron
        b.eq    1f
        cmp     x9, #17
        b.eq    1f
3:      mov     w0, #CTH_OFF
1:      ret
2:      tbz     x1, #2, 1b                      // (CRF_NOBLOCK)
        mov     w0, #CTH_OFF
        ret
        .size chat_thinks, . - chat_thinks

        .type chat_name, %function
chat_name:
        cmp     x0, #CT_KINDS
        b.hs    1f
        CT_ADDR x9, ct_names
        add     x0, x9, x0, lsl #4
        ret
1:      mov     x0, #0
        ret
        .size chat_name, . - chat_name
        .ltorg

        .section .rodata
        .balign 16
ct_names:                                       // 16 bytes each, zeros after the name
        CT_READ CT_KNAMES
ct_texts:
        CT_READ CT_TEXTS
        .balign 2
ct_toffs:
        CT_READ CT_TOFFS
ct_kinds:
        CT_READ CT_KOFFS
ct_progs:
        CT_READ CT_PROGS
ct_chan_end:    .ascii  "<channel|>"
ct_chan_start:  .ascii  "<|channel>"
ct_esc:                                         // chat_esc's rules: "<|" and the media placeholders,
        .byte   2
        .ascii  "<|\001\000\001 "
        .byte   7
        .ascii  "<image>\001\000\001 "
        .byte   7
        .ascii  "<video>\001\000\001 "
ct_esc_i:                                       // then an instruction's reasoning effort
        .byte   16
        .ascii  "Reasoning effort\012\006\010strength"
        .byte   16
        .ascii  "Reasoning Effort\012\006\010Strength"
        .byte   16
        .ascii  "reasoning effort\012\006\010strength"
        .byte   16
        .ascii  "REASONING EFFORT\012\006\010STRENGTH"
ct_esc_e:
ct_strength:    .ascii  "reasoning strength:"
ct_to_self:     .asciz  "to=self"
ct_think_open:  .ascii  "<think>\n"
ct_think_close: .ascii  "\n</think>\n\n"
ct_why_kind:    .asciz  "this image does not have the model's chat template"
ct_why_roles:   .asciz  "this model's chat template takes only user and assistant messages"
ct_why_turns:   .asciz  "this model's chat template needs user and assistant messages in turn, from a user message"
        .text
