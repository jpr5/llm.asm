// ============================================================================
// decide.s -- POST /v1/decide: questions about an input, answered from the
// model's scores for the options of each. The same requests, prompts, answers and
// refusals as the Go front end (server/decide.go, which says how a prompt is made).
//
// A request is a job of api.s (J_VKIND 3) with one SCORE frame, sent once. What it asks
// lies in the store of its connection (vec.s conn_in): the questions, their
// options (in the body, where they were read) and the engine's scores. The prompt is
// written twice: when the request is read, to refuse what does not fit, and into the
// engine's frame.
// x26 = JSON cursor, x27 = end of the body, x19 = connection while a request is read;
// x28 = the store.
// DECIDE=0: decidenone.inc is there in its place, and refuses it.
// ============================================================================

        .arch   armv8.2-a
        .set    REQ_MACROS, 1
        .include "bm.inc"
        .if     DECIDE * SCORING == 0
        .include "decidenone.inc"
        .else

        // the job (api.s)
        .equ    J_GRV,          136
        .equ    J_VKIND,        352
        .equ    J_V,            360             // J_MSGS

// ---- shared/decide_rules.inc, once per pass ----
.macro  DR_NOTE text:vararg
.endm
.macro  DR_NUM name, value:vararg
        .if     DR_PASS == 1
        .equ    \name, \value
        .endif
.endm
.macro  DR_FAIL name, status, code, param, msg
        .if     DR_PASS == 1
        .set    dr_n, dr_n + 1
        .equ    \name, dr_n
        .elseif DR_PASS == 2
dr_c_\name: .asciz "\code"
dr_p_\name: .asciz "\param"
dr_m_\name: .asciz "\msg"
        .else
        .word   \status, dr_c_\name - dr_fails, dr_p_\name - dr_fails, dr_m_\name - dr_fails
        .endif
.endm
.macro  DR_TEXT name, text
        .if     DR_PASS == 2
\name:  .ascii "\text"
        .equ    \name\()_len, . - \name
        .byte   0
        .endif
.endm
.macro  DR_RECEIPT name, text
        .if     RECEIPTS
        DR_TEXT \name, "\text"
        .endif
.endm
        .set    dr_n, 0
        .set    DR_PASS, 1
        .include "decide_rules.inc"
        .section .rodata
        .set    DR_PASS, 2
        .include "decide_rules.inc"
        .balign 4
dr_fails:                                       // F_*, from 1: u32 status; code, param and message from here
        .word   0, 0, 0, 0
        .set    DR_PASS, 3
        .include "decide_rules.inc"
        .if     D_SIZE > 49152
        .error  "the store of a connection (vec.s VIN_CONN)"
        .endif

// refuse with F_\name
.macro  REFUSE name
        mov     x0, #F_\name
        b       .Lrefuse
.endm

// \reg = the address of entry \idx, of 1 << \shift bytes, of the store's list at \off
.macro  ENTRY reg, idx, off, shift
        add     \reg, x28, \idx, lsl #\shift
        add     \reg, \reg, #((\off) & 0xFFF)
        add     \reg, \reg, #((\off) >> 12), lsl #12
.endm

// append the text \name to the answer
.macro  OBS name
        ADRL    x0, \name
        bl      ob_q
.endm

        .text
        .global api_decide, decide_finalize, store_over

// store_over(x0 = tcb): the request is over: what stands in front of its questions, how many there are too; of embeddings and rerank it
// is the first of their inputs, whose number was in the job
store_over:
        str     x30, [sp, #-16]!
        bl      conn_in
        mov     w1, #OVER
        mov     x2, #D_QS
        bl      k_memset
        ldr     x30, [sp], #16
        ret

// api_decide(x0 = tcb, x1 = body, x2 = length)
        .type api_decide, %function
api_decide:
        ENTER
        mov     x19, x0
        mov     x26, x1
        add     x27, x1, x2
        STG     x19, g_vtcb
        bl      conn_in
        mov     x28, x0
        mov     w1, #0
        mov     x2, #D_QS
        bl      k_memset
        bl      plat_clock_ns
        str     x0, [x28, #D_T0]
.if RECEIPTS
        ADRL    x0, g_dsha                      // the body as received: the parser unescapes strings where they lie
        bl      sha256_init
        ADRL    x0, g_dsha
        mov     x1, x26
        sub     x2, x27, x26
        bl      sha256_update
        ADRL    x0, g_dsha
        add     x1, x28, #D_INSHA
        bl      sha256_final
.endif
        mov     x0, x26
        sub     x1, x27, x26
        mov     w2, #RF_DECIDE
        bl      unused_scan
        ADRL    x9, g_engine_info
        ldr     x9, [x9, #EI_VOCAB]
        cbz     x9, .Lnot_found                 // (echo)

        mov     x0, x26
        sub     x1, x27, x26
        bl      utf8_ok
        cbz     x0, .Lnot_utf8
        mov     x0, x26
        sub     x1, x27, x26
        bl      json_ok
        cbz     x0, .Lbad_json
        WS
        EXPECT  '{'
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    .Lkey
        add     x26, x26, #1
        b       .Lobj_done
.Lkey:  WS
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':'
        WS
        bl      js_null
        cbnz    x0, .Lnext                      // null: as if absent
        KEY     "messages", .Lk_messages
        KEY     "questions", .Lk_questions
        add     x22, x28, #D_INPUT
        KEY     "input", .Lk_text
        add     x22, x28, #D_MODEL
        KEY     "model", .Lk_text
        add     x22, x28, #D_DATE
        KEY     "prompt_date", .Lk_text
        KEY     "receipt", .Lk_receipt
        KEY     "steering", .Lk_steering
        bl      js_skip                         // anything else: passed over
        cbnz    x0, .Lbad_json
        b       .Lnext
.Lk_text:
        bl      js_str
        cbz     x0, .Lbad_json
        stp     x0, x1, [x22]
        b       .Lnext
.Lk_steering:
        bl      st_read
        cbnz    x0, .Lbad_json
        b       .Lnext
.Lk_receipt:
        bl      js_bool
        cbz     x1, .Lbad_json
        str     x0, [x28, #D_RC]
        b       .Lnext
.Lk_messages:
        bl      msgs_read
        cbz     x0, .Lnext
        cmp     x0, #1
        b.eq    .Lbad_json
        mov     w0, w1
        b       .Lfail
.Lk_questions:
        bl      qs_read
        cbnz    x0, .Lbad_json
.Lnext: WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lkey
        cmp     w9, #'}'
        b.ne    .Lbad_json
.Lobj_done:
        WS
        cmp     x26, x27
        b.ne    .Ltrailing
        ADRL    x9, un_twice
        ldr     w9, [x9]
        cbnz    w9, .Ldoubled

        // ---- checked in the server's order ----
        ldp     x0, x1, [x28, #D_MODEL]
        bl      model_is
        cbz     x0, .Lno_model
        ldp     x20, x21, [x28, #D_INPUT]
        cbz     x20, 3f
        LDG     x9, c_nmsg
        cbz     x9, 1f
        REFUSE  BOTH
1:      cbnz    x21, 2f
        REFUSE  EMPTY
2:      LDG     x9, c_msgs                      // one message
        mov     x10, #ROLE_USER
        str     x10, [x9, #MSG_ROLE]
        stp     x20, x21, [x9, #MSG_TEXT]       // and MSG_LEN
        mov     x9, #1
        STG     x9, c_nmsg
3:      bl      msgs_check
        cbz     x0, 4f
        mov     w0, w1
        b       .Lfail
4:      LDG     x0, c_msgs
        LDG     x1, c_nmsg
        stp     x0, x1, [x28, #D_MSGS]
        sub     x9, x1, #1                      // the last one opens a quotation that every question closes: the
        mov     x10, #MSG_SIZE                  // mark goes where the JSON string's own was (or a list's bracket)
        madd    x9, x9, x10, x0
        ldp     x10, x11, [x9, #MSG_TEXT]
        mov     w12, #'"'
        strb    w12, [x10, #-1]!
        add     x11, x11, #1
        stp     x10, x11, [x9, #MSG_TEXT]
        LDG     x2, g_resp                      // what the model's template does not take
        SIZE_OF x3, W_MAXPAY, 0
        add     x3, x3, x2
        mov     x4, #0
        bl      engine_open
        tbz     x0, #63, 5f
        mov     x20, x1
        mov     x0, #F_TEMPLATE
.Lrefuse_why:                                   // with the message at x20
        bl      d_refusal
        mov     x4, x20
        b       .Lfail_typed
5:      ldr     x9, [x28, #D_NQ]
        sub     x9, x9, #1
        cmp     x9, #Q_MAX
        b.lo    6f
        REFUSE  QUESTIONS
6:      ldr     x9, [x28, #D_ERR]
        cbz     x9, 7f
        bl      q_fail
        b       .Lret
7:      ldr     x9, [x28, #D_MARKS]
        cmp     x9, #W_MAXMARK
        b.ls    8f
        REFUSE  MARKS
8:      bl      day_settle
        cbnz    x0, .Lrefuse
        bl      st_pick
        cbz     x0, 14f
        mov     x4, x0
        mov     w0, #400
        ADRL    x2, s_st_code
        ADRL    x3, s_st_param
        b       .Lfail
14:     ADRL    x20, g_d_gr                     // what its block will take of the frame
        mov     x0, x20
        bl      st_put
        mov     x0, x20
        bl      st_size
        mov     x9, x0
        mov     x0, x28                         // does it fit?
        LDG     x1, g_resp
        SIZE_OF x2, W_MAXPAY, 0                 // (keeps x9)
        add     x2, x2, x1
        sub     x2, x2, x9
        bl      decide_build
        cbnz    x0, 10f
        REFUSE  LONG
10:     bl      answer_room
        ldr     x9, =ANSWER_MAX
        cmp     x0, x9
        b.ls    11f
        REFUSE  ANSWER

11:     ldr     x9, [x28, #D_RC]
        cbz     x9, 13f
        bl      rc_unavailable
        cbz     x0, 13f
        mov     x20, x0
        mov     x0, #F_RECEIPT
        b       .Lrefuse_why
13:     bl      new_id
        LDG     x21, c_nmsg
        mov     x0, x19
        bl      api_vec_job                     // x0 = job, or 0: the queue is full
        cbnz    x0, 12f
        REFUSE  QUEUE
12:     mov     x20, x0
        mov     x9, #VK_DECIDE
        str     x9, [x20, #J_VKIND]
        add     x0, x20, #J_V                   // the messages, where a chat job keeps them
        STG     x21, c_nmsg                     // (api_vec_job has cleared it)
        bl      msgs_keep
        str     x0, [x28, #D_MSGS]
        add     x0, x20, #J_GRV
        bl      st_put
        mov     w9, #GK_SCORE
        str     w9, [x20, #J_GRV + GR_KIND]
        ADRL    x9, decide_build
        str     x9, [x20, #J_GRV + GR_BUILD]
        ADRL    x9, decide_result
        str     x9, [x20, #J_GRV + GR_RESULT]
        str     x28, [x20, #J_GRV + GR_CTX]
        str     xzr, [x20, #J_GRV + GR_EMIT]
        b       .Lret

.Ldoubled:
        REFUSE  DOUBLED
.Ltrailing:
        REFUSE  TRAILING
.Lbad_json:
        REFUSE  JSON
.Lnot_utf8:
        REFUSE  UTF8
.Lno_model:
        REFUSE  MODEL
.Lnot_found:
        REFUSE  ENGINE
.Lrefuse:
        bl      d_refusal
        b       .Lfail_typed
.Lfail: ADRL    x1, s_t_invalid                 // msgs_read, msgs_check: w0 = status, x2 code, x3 param, x4 message
.Lfail_typed:
        bl      own_field
        bl      vec_fail
.Lret:  LEAVE
        .size api_decide, . - api_decide
        .ltorg

// day_settle (x28 = store) -> x0 = 0 and D_DAY, the day that the prompt carries: the one asked for, or today, once, so
// that the prompt and its receipt name the same; or F_*
day_settle:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldp     x0, x1, [x28, #D_DATE]
        ADRL    x9, g_engine_info
        ldr     x9, [x9, #EI_TMPL]
        cmp     x9, #KIND_GPTOSS
        ccmp    x9, #KIND_MUSE, #4, ne
        b.eq    1f
        mov     x9, #F_NODATE
        cmp     x0, #0
        csel    x0, xzr, x9, eq
        b       4f
1:      cbz     x0, 2f
        bl      day_of
        cbnz    x0, 3f
        mov     x0, #F_DATE
        b       4f
2:      bl      plat_unix_time
        mov     x9, #0x5180                     // 86400
        movk    x9, #1, lsl #16
        udiv    x0, x0, x9
3:      str     x0, [x28, #D_DAY]
        mov     x0, #0
4:      ldp     x29, x30, [sp], #16
        ret

// d_refusal(x0 = F_*) -> w0 = status, x1 = type, x2 = code, x3 = param, x4 = message. Leaf; clobbers x9-x12
d_refusal:
        ADRL    x9, dr_fails
        add     x10, x9, x0, lsl #4
        ldp     w0, w11, [x10]
        ldp     w12, w10, [x10, #8]
        add     x2, x9, w11, sxtw
        add     x3, x9, w12, sxtw
        add     x4, x9, w10, sxtw
        ADRL    x1, s_t_server
        cmp     w0, #500
        b.hs    1f
        ADRL    x1, s_t_invalid
1:      ret

// own_field(x3 = param, x28 = store) -> x3 = "input" for "messages", if that is what the request had. Leaf; clobbers x9-x11
own_field:
        cbz     x3, 1f
        ldrh    w9, [x3]
        mov     w10, #0x656D                    // "me" (not model)
        cmp     w9, w10
        b.ne    1f
        ldr     x11, [x28, #D_INPUT]
        cbz     x11, 1f
        ADRL    x3, s_input
1:      ret

// q_fail (x28 = store): the refusal D_ERR, with the question's (and the option's) place as its param
q_fail:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        bl      m_reset
        ADRL    x0, t_question
        bl      m_s
        ldr     x0, [x28, #D_ERR_Q]
        bl      m_n
        ldr     x0, [x28, #D_ERR]
        bl      d_refusal
        mov     x0, x3
        bl      m_s
        ldr     x9, [x28, #D_ERR]
        cmp     x9, #F_OPTION
        b.lo    1f
        ldr     x0, [x28, #D_ERR_O]
        bl      m_n
        ADRL    x0, t_close
        bl      m_s
1:      bl      m_end
        str     x0, [sp, #16]
        ldr     x0, [x28, #D_ERR]
        bl      d_refusal
        ldr     x3, [sp, #16]
        bl      vec_fail
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// qs_read: the cursor on the value of "questions" -> x0 = 0, or 1: not what JSON
// or the field's type allows. Every question is read and checked as it ends; the
// first that is wrong is noted (D_ERR), since other fields' errors come first.
// x22 = the question being read
// ----------------------------------------------------------------------------
        .type qs_read, %function
qs_read:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        ADRL    x22, g_q
        stp     xzr, xzr, [x28, #D_NQ]          // and D_NOPT
        stp     xzr, xzr, [x28, #D_MARKS]       // and D_ERR
        EXPECT  '[', .Lqr_bad
        WS
        cmp     x26, x27
        b.hs    .Lqr_bad
        ldrb    w9, [x26]
        cmp     w9, #']'
        b.ne    .Lqr_q
        add     x26, x26, #1
        b       .Lqr_ok
.Lqr_q: mov     x0, x22
        mov     w1, #0
        mov     x2, #Q_SIZE
        bl      k_memset
        WS
        bl      js_null
        cbnz    x0, .Lqr_end
        EXPECT  '{', .Lqr_bad
        WS
        cmp     x26, x27
        b.hs    .Lqr_bad
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    .Lqr_key
        add     x26, x26, #1
        b       .Lqr_end
.Lqr_key:
        WS
        bl      js_str
        cbz     x0, .Lqr_bad
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':', .Lqr_bad
        WS
        bl      js_null
        cbnz    x0, .Lqr_next
        add     x23, x22, #Q_ID
        KEY     "id", .Lqr_text
        add     x23, x22, #Q_PROMPT
        KEY     "prompt", .Lqr_text
        add     x23, x22, #Q_TYPE
        KEY     "type", .Lqr_text
        KEY     "options", .Lqr_options
        bl      js_skip
        cbnz    x0, .Lqr_bad
        b       .Lqr_next
.Lqr_text:
        bl      js_str
        cbz     x0, .Lqr_bad
        stp     x0, x1, [x23]
.Lqr_next:
        WS
        cmp     x26, x27
        b.hs    .Lqr_bad
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lqr_key
        cmp     w9, #'}'
        b.ne    .Lqr_bad
.Lqr_end:
        ldr     x0, [x28, #D_NQ]
        add     x9, x0, #1
        str     x9, [x28, #D_NQ]
        ldr     x9, [x28, #D_ERR]
        cmp     x0, #Q_MAX
        ccmp    x9, #0, #0, lo
        b.ne    .Lqr_sep
        bl      q_check
.Lqr_sep:
        WS
        cmp     x26, x27
        b.hs    .Lqr_bad
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lqr_q
        cmp     w9, #']'
        b.ne    .Lqr_bad
.Lqr_ok:
        mov     x0, #0
        b       .Lqr_ret
.Lqr_bad:
        mov     x0, #1
.Lqr_ret:
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

.Lqr_options:                                   // behind the options that are kept; past OPT_MAX only counted
        str     xzr, [x22, #Q_NOPT]
        EXPECT  '[', .Lqr_bad
        WS
        cmp     x26, x27
        b.hs    .Lqr_bad
        ldrb    w9, [x26]
        cmp     w9, #']'
        b.ne    1f
        add     x26, x26, #1
        b       .Lqr_next
1:      WS
        bl      js_null                         // null: ""
        mov     x1, #0
        cbnz    x0, 2f
        bl      js_str
        cbz     x0, .Lqr_bad
2:      ldr     x9, [x22, #Q_NOPT]
        add     x10, x9, #1
        str     x10, [x22, #Q_NOPT]
        cmp     x9, #OPT_MAX
        b.hs    3f
        ldr     x10, [x28, #D_NOPT]
        add     x10, x10, x9
        ENTRY   x11, x10, D_OPTS, 4
        stp     x0, x1, [x11]
3:      WS
        cmp     x26, x27
        b.hs    .Lqr_bad
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    1b
        cmp     w9, #']'
        b.eq    .Lqr_next
        b       .Lqr_bad
        .size qs_read, . - qs_read

// q_check(x0 = index, below Q_MAX; g_q the question): checked as the server does and kept, or D_ERR
// x20 = index, x22 = its record, x23 = its options, x24 = how many, x25 = the option looked at,
// x21 = an earlier one
        .type q_check, %function
q_check:
        ENTER
        mov     x20, x0
        mov     x9, #Q_SIZE
        madd    x22, x0, x9, x28
        add     x22, x22, #D_QS
        mov     x0, x22
        ADRL    x1, g_q
        mov     x2, #Q_SIZE
        bl      k_memcpy
        mov     x25, #0
        ldr     x9, [x22, #Q_ID + 8]
        cbnz    x9, 2f
        add     x9, x22, #Q_NAME                // q1, q2, ...
        mov     w10, #'q'
        strb    w10, [x9]
        add     x10, x20, #1
        mov     x11, #10
        udiv    x12, x10, x11
        msub    x13, x12, x11, x10
        mov     x14, #1
        cbz     x12, 1f
        add     w12, w12, #'0'
        strb    w12, [x9, x14]
        add     x14, x14, #1
1:      add     w13, w13, #'0'
        strb    w13, [x9, x14]
        add     x14, x14, #1
        stp     x9, x14, [x22, #Q_ID]
2:      ldp     x0, x1, [x22, #Q_ID]
        bl      text_ok
        mov     x24, #F_FFFD
        cbz     x0, .Lqc_err
        add     x21, x28, #D_QS
3:      cmp     x21, x22
        b.hs    4f
        mov     x0, x21
        mov     x1, x22
        bl      d_same
        mov     x24, #F_ID2
        cbnz    x0, .Lqc_err
        add     x21, x21, #Q_SIZE
        b       3b
4:      ldr     x9, [x28, #D_NOPT]
        str     x9, [x22, #Q_OPT]
        ENTRY   x23, x9, D_OPTS, 4
        ldr     x24, [x22, #Q_NOPT]
        ldp     x9, x10, [x22, #Q_TYPE]
        cbz     x10, 6f
        cmp     x10, #4
        b.ne    5f
        ldr     w11, [x9]
        ldr     w12, =0x6C6F6F62                // "bool"
        cmp     w11, w12
        b.ne    5f
        mov     x9, x24
        mov     x24, #F_BOOL
        cbnz    x9, .Lqc_err
        ADRL    x9, t_yes
        mov     x10, #3
        stp     x9, x10, [x23]
        ADRL    x9, t_no
        mov     x10, #2
        stp     x9, x10, [x23, #16]
        mov     x24, #2
        str     x24, [x22, #Q_NOPT]
        b       .Lqc_o
5:      cmp     x10, #6
        b.ne    51f
        ldr     w11, [x9]
        ldrh    w13, [x9, #4]
        ldr     w12, =0x696F6863                // "choi"
        cmp     w11, w12
        mov     w12, #0x6563                    // "ce"
        ccmp    w13, w12, #0, eq
        b.eq    6f
51:     mov     x24, #F_TYPE
        b       .Lqc_err
6:      sub     x9, x24, #2
        cmp     x9, #OPT_MAX - 2
        b.ls    .Lqc_o
        mov     x24, #F_COUNT
        b       .Lqc_err
.Lqc_o: add     x9, x23, x25, lsl #4
        ldp     x0, x1, [x9]
        sub     x9, x1, #1
        cmp     x9, #OPT_BYTES
        b.hs    .Lqc_option
7:      ldrb    w10, [x0, x9]
        cbz     w10, .Lqc_option                // no NUL
        sub     w11, w10, #'\t'
        cmp     w10, #' '
        ccmp    w11, #1, #0, ne                 // a space, \t, \n
        b.hi    8f
        str     x1, [x22, #Q_BLANK]
8:      subs    x9, x9, #1
        b.hs    7b
        bl      text_ok
        cbz     x0, .Lqc_option
        mov     x21, x25
9:      cbz     x21, 10f
        sub     x21, x21, #1
        add     x0, x23, x21, lsl #4
        add     x1, x23, x25, lsl #4
        bl      d_same
        cbz     x0, 9b
        mov     x24, #F_TWICE
        b       .Lqc_err
10:     add     x25, x25, #1
        cmp     x25, x24
        b.lo    .Lqc_o
        ldr     x9, [x28, #D_MARKS]
        add     x9, x9, x24
        add     x9, x9, #1
        str     x9, [x28, #D_MARKS]
        ldr     x9, [x28, #D_NOPT]
        add     x9, x9, x24
        cmp     x9, #W_MAXMARK                  // more than there may be: the next ones' go in the same place
        b.hi    11f
        str     x9, [x28, #D_NOPT]
11:     LEAVE
.Lqc_option:
        mov     x24, #F_OPTION
.Lqc_err:
        stp     x24, x20, [x28, #D_ERR]         // and D_ERR_Q
        str     x25, [x28, #D_ERR_O]
        LEAVE
        .size q_check, . - q_check
        .ltorg

// d_same(x0, x1 -> text, length) -> x0 = 1: the same bytes
d_same:
        ldp     x9, x2, [x0]
        ldp     x10, x11, [x1]
        mov     x0, #0
        cmp     x2, x11
        b.ne    1f
        mov     x0, x9
        mov     x1, x10
        b       k_memeq
1:      ret

// text_ok(x0 = bytes, x1 = length) -> x0 = 1; 0: not UTF-8, or with a U+FFFD, which is what a JSON
// reader makes of what is none. Leaf; clobbers x1, x9-x13.
text_ok:
        add     x1, x1, x0
1:      cmp     x0, x1
        b.hs    8f
        ldrb    w9, [x0], #1
        tbz     w9, #7, 1b
        mov     x10, #1                         // bytes that follow
        mov     w11, #0x80                      // the least number of that length
        subs    w9, w9, #0xC0
        b.lo    9f
        cmp     w9, #0x20
        b.lo    2f
        mov     x10, #2
        mov     w11, #0x800
        sub     w9, w9, #0x20
        cmp     w9, #0x10
        b.lo    2f
        mov     x10, #3
        mov     w11, #0x10000
        sub     w9, w9, #0x10
        cmp     w9, #8
        b.hs    9f
2:      cmp     x0, x1
        b.hs    9f
        ldrb    w12, [x0], #1
        eor     w12, w12, #0x80
        cmp     w12, #0x40
        b.hs    9f
        orr     w9, w12, w9, lsl #6
        subs    x10, x10, #1
        b.ne    2b
        cmp     w9, w11
        b.lo    9f
        mov     w12, #0xFFFD
        cmp     w9, w12
        b.eq    9f
        lsr     w12, w9, #11
        cmp     w12, #0x1B                      // a surrogate
        b.eq    9f
        cmp     w12, #0x10FFFF >> 11
        b.ls    1b
9:      mov     x0, #0
        ret
8:      mov     x0, #1
        ret

// answer_room (x28 = store) -> x0 = at least the bytes of the answer's questions
answer_room:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        str     x22, [sp, #32]
        mov     x22, #0
        add     x20, x28, #D_QS
        ldr     x21, [x28, #D_NQ]
1:      ldp     x0, x1, [x20], #Q_SIZE          // (Q_ID)
        bl      json_room
        add     x22, x22, x9
        add     x22, x22, #2048                 // (with the choice, and what is the same for each)
        subs    x21, x21, #1
        b.ne    1b
        ENTRY   x20, x21, D_OPTS, 4
        ldr     x21, [x28, #D_NOPT]
2:      ldp     x0, x1, [x20], #16
        bl      json_room
        add     x9, x9, x9, lsl #1              // three times, with a number each
        add     x9, x9, #96
        add     x22, x22, x9
        subs    x21, x21, #1
        b.ne    2b
        mov     x0, x22
        ldp     x20, x21, [sp, #16]
        ldr     x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// ----------------------------------------------------------------------------
// decide_build(x0 = store, x1 = dst, x2 = end) -> x0 = end of the SCORE payload, 0: it does
// not fit. One question: its text and the reply's start are part of
// the shared prompt; several: each has them in its group.
// x28 = store, x20 = write pointer, x21 = end, x22 = question, x23 = questions left,
// x24 = segments, x25 = dst, x26 = the reply's bytes, x27 = its segments
// ----------------------------------------------------------------------------
        .type decide_build, %function
decide_build:
        ENTER
        mov     x28, x0
        mov     x25, x1
        mov     x21, x2
        stp     xzr, xzr, [x28, #D_GOT_Q]       // and D_GOT_O
        stp     xzr, xzr, [x28, #D_BAD]         // and D_SEGS
        bl      plat_clock_ns
        str     x0, [x28, #D_SENT]
        ldp     x0, x1, [x28, #D_MSGS]
        add     x2, x25, #16
        mov     x3, x21
        ldr     x4, [x28, #D_DAY]
        bl      engine_open                     // x0 = end, x1 = the reply's part, x2, x3 = segments before, in it
        cmp     x0, #0
        b.le    .Lb_none
        mov     x20, x1
        mov     x24, x2
        mov     x27, x3
        sub     x26, x0, x1
        cmp     x26, #REPLY_MAX
        b.hi    .Lb_none
        ADRL    x0, g_reply
        mov     x2, x26
        bl      k_memcpy
        add     x22, x28, #D_QS
        ldr     x23, [x28, #D_NQ]
        cmp     x23, #1
        b.ne    1f
        bl      put_own
        cbz     x0, .Lb_none
        bl      put_group
        cbz     x0, .Lb_none
        bl      put_cands
        cbz     x0, .Lb_none
        b       2f
1:      bl      put_group
        cbz     x0, .Lb_none
        bl      put_own
        cbz     x0, .Lb_none
        bl      put_cands
        cbz     x0, .Lb_none
        add     x22, x22, #Q_SIZE
        subs    x23, x23, #1
        b.ne    1b
2:      str     x24, [x28, #D_SEGS]
        stp     wzr, w24, [x25]                 // flags, segments
        str     xzr, [x25, #8]
        mov     x0, x20
        LEAVE
.Lb_none:
        mov     x0, #0
        LEAVE
        .size decide_build, . - decide_build

// the parts of decide_build, with its registers -> x0 = 0: there is no room
put_group:
        sub     x9, x21, x20
        mov     x0, #0
        cmp     x9, #8
        b.lo    1f
        add     x24, x24, #1
        mov     w9, #SEG_GROUP
        stp     w9, wzr, [x20], #8
        mov     x0, #1
1:      ret
put_own:                                        // the question's text and the reply's start
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x23, x25, [sp, #16]
        ldr     x9, [x22, #Q_BLANK]
        mov     x10, #t_word_len
        mov     x11, #t_these_len
        cmp     x9, #0
        csel    x23, x10, x11, eq
        ldr     x9, [x22, #Q_PROMPT + 8]
        cmp     x9, #0                          // (and a space behind it)
        cinc    x9, x9, ne
        add     x23, x23, x9
        ldp     x9, x10, [x22, #Q_OPT]          // and Q_NOPT
        add     x23, x23, x10, lsl #1           // the quotation's end; ", ", " or " (2 more) and "."
        add     x23, x23, #4
        ENTRY   x11, x9, D_OPTS, 4
1:      ldr     x12, [x11, #8]
        add     x23, x23, x12
        add     x11, x11, #16
        subs    x10, x10, #1
        b.ne    1b
        add     x9, x23, x26
        add     x9, x9, #8
        sub     x10, x21, x20
        mov     x0, #0
        cmp     x10, x9
        b.lo    9f
        mov     x0, x23
        bl      seg_text_open
        ADRL    x0, s_quote
        mov     x1, #3
        bl      put_bytes
        ldp     x0, x1, [x22, #Q_PROMPT]
        cbz     x1, 2f
        bl      put_bytes
        mov     w9, #' '
        strb    w9, [x20], #1
2:      ldr     x9, [x22, #Q_BLANK]
        ADRL    x0, t_word
        mov     x1, #t_word_len
        cbz     x9, 3f
        ADRL    x0, t_these
        mov     x1, #t_these_len
3:      bl      put_bytes
        ldp     x9, x23, [x22, #Q_OPT]
        ENTRY   x25, x9, D_OPTS, 4
4:      ldp     x0, x1, [x25], #16
        bl      put_bytes
        subs    x23, x23, #1
        b.eq    6f
        ldr     w9, =0x20726F20                 // " or "
        cmp     x23, #1
        b.eq    5f
        mov     w9, #0x202C                     // ", "
        strh    w9, [x20], #2
        b       4b
5:      str     w9, [x20], #4
        b       4b
6:      mov     w9, #'.'
        strb    w9, [x20], #1
        ADRL    x0, g_reply
        mov     x1, x26
        bl      put_bytes
        add     x24, x24, x27
        add     x24, x24, #1
        mov     x0, #1
9:      ldp     x23, x25, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
put_cands:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x23, x25, [sp, #16]
        str     x26, [sp, #32]
        ADRL    x9, g_engine_info
        ldr     x9, [x9, #EI_TMPL]
        cmp     x9, #KIND_MISTRAL
        cset    x26, eq
        ldp     x9, x23, [x22, #Q_OPT]
        ENTRY   x25, x9, D_OPTS, 4
1:      ldr     x9, [x25, #8]
        add     x9, x9, x26
        add     x9, x9, #8 + 8
        sub     x10, x21, x20
        mov     x0, #0
        cmp     x10, x9
        b.lo    3f
        mov     w0, #SEG_CAND
        bl      seg_mark
        ldr     x0, [x25, #8]
        add     x0, x0, x26
        bl      seg_text_open
        add     x24, x24, #2
        cbz     x26, 2f
        mov     w9, #' '
        strb    w9, [x20], #1
2:      ldp     x0, x1, [x25], #16
        bl      put_bytes
        subs    x23, x23, #1
        b.ne    1b
        mov     x0, #1
3:      ldp     x23, x25, [sp, #16]
        ldr     x26, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .ltorg

// decide_result(x0 = store, w1 = frame type, x2 = payload, w3 = length): a score, in the order of the
// questions and their options
decide_result:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x28, [sp, #16]
        mov     x28, x0
        cmp     w1, #WT_SCORED
        b.ne    8f
        cmp     w3, #24
        b.ne    8f
        ldp     x9, x10, [x28, #D_GOT_Q]        // and D_GOT_O
        ldr     x11, [x28, #D_NQ]
        cmp     x9, x11
        b.hs    8f
        ldp     w11, w12, [x2]
        cmp     w11, w9
        ccmp    w12, w10, #0, eq
        b.ne    8f
        mov     x11, #Q_SIZE
        madd    x20, x9, x11, x28
        add     x20, x20, #D_QS
        ldp     x11, x12, [x20, #Q_OPT]         // and Q_NOPT
        add     x11, x11, x10
        ENTRY   x13, x11, D_LP, 3
        ldr     x14, [x2, #16]
        str     x14, [x13]
        ENTRY   x13, x11, D_NT, 2
        ldr     w14, [x2, #8]
        str     w14, [x13]
        add     x10, x10, #1
        str     x10, [x28, #D_GOT_O]
        cmp     x10, x12
        b.lo    9f
        add     x9, x9, #1
        stp     x9, xzr, [x28, #D_GOT_Q]
        bl      plat_clock_ns
        str     x0, [x20, #Q_AT]
        b       9f
8:      mov     x9, #1
        str     x9, [x28, #D_BAD]
9:      mov     x0, #0
        ldp     x20, x28, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// decide_finalize(x0 = job): the answer or the error, the job entered (api.s job_finalize)
// x19 = job, x28 = store, x22 = question, x23 = questions left, x24 = when the one before was done
// ----------------------------------------------------------------------------
        .type decide_finalize, %function
decide_finalize:
        ENTER
        mov     x19, x0
        ldrsw   x0, [x19, #J_GRV + GR_STATUS]
        cbz     x0, 1f
        add     x22, x19, #J_GRV                // gen_error reads GR_ERRMSG at x22
        bl      gen_error                       // w0 status, x21 type, x22 code, x23 param, x24 message
        mov     x1, x21
        mov     x2, x22
        mov     x3, x23
        mov     x4, x24
        ldr     x28, [x19, #J_GRV + GR_CTX]
        bl      own_field
        b       .Lf_fail
1:      ldr     x28, [x19, #J_GRV + GR_CTX]
        ldr     x23, [x28, #D_NQ]
        ldr     w9, [x19, #J_GRV + GR_WSTOP]
        ldr     x10, [x28, #D_GOT_Q]
        ldr     x11, [x28, #D_BAD]
        cmp     w9, #WS_SCORED
        ccmp    x10, x23, #0, eq
        ccmp    x11, #0, #0, eq
        b.eq    2f
        mov     x0, #F_SCORES
        bl      d_refusal
.Lf_fail:
        bl      vec_fail
        LEAVE
2:      bl      ob_reset
        OBS     j_created
        bl      plat_unix_time
        str     x0, [x28, #D_CREATED]
        bl      ob_u
        OBS     j_decisions
        LDG     x9, g_ob
        sub     x9, x9, #1
        STG     x9, g_hashed
.if RECEIPTS
        ADRL    x0, g_dsha
        bl      sha256_init
.endif
        add     x22, x28, #D_QS
        ldr     x24, [x28, #D_SENT]
        ldr     x9, [x19, #J_GRV + GR_PREFILL_NS]
        add     x24, x24, x9
3:      bl      scores
        OBS     j_choice
        LDG     x0, g_best
        bl      put_option
        OBS     j_id
        ldp     x0, x1, [x22, #Q_ID]
        bl      ob_json
        OBS     j_index
        LDG     x0, g_best
        bl      ob_u
        OBS     j_logprobs
        ADRL    x25, put_lp
        bl      put_map
        OBS     j_ms
        LDG     x0, g_ob
        sub     x0, x0, #6                      // without the "ms" and its number
        bl      hash_to
        ldr     x9, [x22, #Q_AT]                // from the last score of the question before, or from the end of the
        sub     x0, x9, x24                     // shared prompt; a single question: the engine's time
        mov     x24, x9
        ldr     x9, [x28, #D_NQ]
        cmp     x9, #1
        b.ne    4f
        ldr     x0, [x19, #J_GRV + GR_PREFILL_NS]
        ldr     x9, [x19, #J_GRV + GR_DECODE_NS]
        add     x0, x0, x9
4:      bl      put_ms
        LDG     x9, g_ob
        STG     x9, g_hashed
        OBS     j_mass
        LDG     x0, g_mass
        bl      ob_f64
        OBS     j_probs
        ADRL    x25, put_p
        bl      put_map
        OBS     j_tokens
        ADRL    x25, put_nt
        bl      put_map
        OBS     j_next
        add     x22, x22, #Q_SIZE
        subs    x23, x23, #1
        b.eq    5f
        mov     w0, #','
        bl      ob_c
        b       3b
5:      OBS     j_decide
        LDG     x0, g_ob
        sub     x0, x0, #j_decide_len - 1       // up to the ]
        bl      hash_to
        ADRL    x0, c_id
        bl      ob_s
        OBS     j_model
        bl      model_json
        OBS     j_object
.if RECEIPTS
        ldr     x9, [x28, #D_RC]
        cbz     x9, 6f
        bl      put_receipt
.endif
6:      OBS     j_prefill
        ldr     x0, [x19, #J_GRV + GR_PREFILL_NS]
        bl      put_ms
        OBS     j_queue
        ldp     x9, x0, [x28, #D_T0]            // and D_SENT
        sub     x0, x0, x9
        bl      put_ms
        OBS     j_score
        ldr     x0, [x19, #J_GRV + GR_DECODE_NS]
        bl      put_ms
        OBS     j_total
        bl      plat_clock_ns
        ldr     x9, [x28, #D_T0]
        sub     x0, x0, x9
        bl      put_ms
        OBS     j_passes
        ldr     x0, [x19, #J_GRV + GR_NPROMPT]
        bl      ob_u
        OBS     j_prompt
        ldr     x0, [x19, #J_GRV + GR_NPROMPT]
        bl      ob_u
        OBS     j_next
        mov     w0, #10
        bl      ob_c
        mov     w0, #200
        ADRL    x1, s_ct_json
        mov     x2, #0
        bl      http_reply
        LEAVE
        .size decide_finalize, . - decide_finalize

// hash_to(x0 = end): what the answer has from g_hashed up to there goes into the decisions' fingerprint
.if RECEIPTS
hash_to:
        LDG     x9, g_ob_end                    // (an answer that is full has no such part)
        cbz     x9, 1f
        LDG     x1, g_hashed
        sub     x2, x0, x1
        ADRL    x0, g_dsha
        b       sha256_update
1:      ret
.else
hash_to:
        ret
.endif

// put_receipt(x19 = job, x28 = store): the receipt, as server/decide_receipt.go has it, for the decisions hashed into
// g_dsha
.if RECEIPTS
put_receipt:
        stp     x29, x30, [sp, #-48]!           // [sp, #16]: a digest
        mov     x29, sp
        mov     w0, #','
        bl      ob_c
        add     x0, x19, #J_GRV
        bl      rc_open
        OBS     r_route
        add     x0, x28, #D_INSHA
        bl      rc_hex
        OBS     r_prompt
        ldr     x0, [x19, #J_GRV + GR_NPROMPT]
        bl      ob_u
        OBS     r_settings
        ldr     x0, [x28, #D_DAY]
        cbz     x0, 1f
        add     x1, sp, #16
        bl      plat_date
        strb    wzr, [sp, #26]
        OBS     r_date
        add     x0, sp, #16
        bl      ob_s
        OBS     r_date_end
1:      OBS     r_context
        ADRL    x9, g_engine_info
        ldr     x0, [x9, #EI_CTX]
        bl      ob_u
        OBS     r_kv
        ADRL    x9, g_engine_info
        ldr     x0, [x9, #EI_EXACT]
        bl      known
        OBS     r_output
        ldr     x0, [x28, #D_NQ]
        bl      ob_u
        OBS     r_sum
        ADRL    x0, g_dsha
        add     x1, sp, #16
        bl      sha256_final
        add     x0, sp, #16
        bl      rc_hex
        OBS     r_end
        ldr     x0, [x28, #D_CREATED]
        bl      rc_close
        ldp     x29, x30, [sp], #48
        ret
.endif

// ob_q(x0 = text, NUL-terminated): it, with a quotation mark for each '. Clobbers x0, x9-x13
ob_q:   mov     x12, x0
        mov     x13, x30
1:      ldrb    w0, [x12], #1
        cbz     w0, 2f
        mov     w11, #0x22
        cmp     w0, #0x27
        csel    w0, w11, w0, eq
        bl      ob_c
        b       1b
2:      ret     x13

// put_ms(x0 = ns): milliseconds; below 0: 0
put_ms:
        cmp     x0, #0
        csel    x0, xzr, x0, lt
        scvtf   d0, x0
        ldr     x9, =0x412E848000000000         // 1e6
        fmov    d1, x9
        fdiv    d0, d0, d1
        fmov    x0, d0
        b       ob_f64

// put_option (x28 = store, x22 = question, x0 = option): it as a JSON string
put_option:
        ldr     x9, [x22, #Q_OPT]
        add     x9, x9, x0
        ENTRY   x10, x9, D_OPTS, 4
        ldp     x0, x1, [x10]
        b       ob_json

// put_map(x25 = what writes the value of option x0): "option":value, in the order of g_order
put_map:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        mov     x20, #0
1:      ADRL    x9, g_order
        ldrb    w21, [x9, x20]
        mov     x0, x21
        bl      put_option
        mov     w0, #':'
        bl      ob_c
        mov     x0, x21
        blr     x25
        add     x20, x20, #1
        ldr     x9, [x22, #Q_NOPT]
        cmp     x20, x9
        b.hs    2f
        mov     w0, #','
        bl      ob_c
        b       1b
2:      ldp     x20, x21, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
put_p:
        ADRL    x9, g_p
        ldr     x0, [x9, x0, lsl #3]
        b       ob_f64
put_nt:
        ldr     x9, [x22, #Q_OPT]
        add     x9, x9, x0
        ENTRY   x10, x9, D_NT, 2
        ldr     w0, [x10]
        b       ob_u
put_lp:                                         // not a number, below -9999 or infinite: -9999
        ldr     x9, [x22, #Q_OPT]
        add     x9, x9, x0
        ENTRY   x10, x9, D_LP, 3
        ldr     d0, [x10]
        ldr     x9, =0xC0C3878000000000         // -9999
        fmov    d1, x9
        mov     x9, #0x7FF0000000000000
        fmov    d2, x9
        fcmp    d0, d1
        fccmp   d2, d0, #4, ge                  // (unordered: not ge)
        fcsel   d0, d0, d1, gt
        fmov    x0, d0
        b       ob_f64
        .ltorg

// scores (x28 = store, x22 = question): g_best, g_p, g_mass (server/decide.go decision) and g_order, its options in
// the order of their bytes. d8 = the largest log-probability, d9 = the options' sum over it
// x20 = their log-probabilities, x21 = how many, x23 = the option at hand, x24 = g_p
        .type scores, %function
scores:
        ENTER   16
        stp     d8, d9, [x29, #96]
        ldp     x9, x21, [x22, #Q_OPT]          // and Q_NOPT
        ENTRY   x20, x9, D_LP, 3
        ADRL    x24, g_p
        mov     x9, #0xFFF0000000000000
        fmov    d8, x9
        movi    d9, #0
        mov     x9, #0
        mov     x10, #0
1:      ldr     d0, [x20, x9, lsl #3]
        fcmp    d0, d8
        b.le    2f                              // (or unordered)
        fmov    d8, d0
        mov     x10, x9
2:      add     x9, x9, #1
        cmp     x9, x21
        b.lo    1b
        STG     x10, g_best
        mov     x23, #0
3:      ldr     d0, [x20, x23, lsl #3]
        fsub    d0, d0, d8
        bl      exp_exact
        str     d0, [x24, x23, lsl #3]
        fadd    d9, d9, d0
        add     x23, x23, #1
        cmp     x23, x21
        b.lo    3b
        movi    d2, #0
        mov     x9, #0
4:      ldr     d0, [x24, x9, lsl #3]
        fdiv    d0, d0, d9
        fcmp    d0, d0
        fcsel   d0, d2, d0, vs                  // not a number: 0
        str     d0, [x24, x9, lsl #3]
        add     x9, x9, #1
        cmp     x9, x21
        b.lo    4b
        fmov    d0, d8
        bl      exp_exact
        fmul    d0, d0, d9
        movi    d2, #0
        fcmp    d0, d0
        fcsel   d0, d2, d0, vs
        fmov    d1, #1.0
        fmin    d0, d0, d1
        ADRL    x9, g_mass
        str     d0, [x9]
        ADRL    x24, g_order                    // an insertion sort
        ldr     x9, [x22, #Q_OPT]
        ENTRY   x20, x9, D_OPTS, 4
        mov     x23, #0
5:      mov     x9, x23
        add     x10, x20, x23, lsl #4
        ldp     x10, x11, [x10]
6:      cbz     x9, 8f                          // is option x23 before the one at x9 - 1?
        sub     x12, x9, #1
        ldrb    w12, [x24, x12]
        add     x13, x20, x12, lsl #4
        ldp     x13, x14, [x13]
        mov     x15, #0
7:      cmp     x15, x14
        b.hs    8f                              // the other one is over: it is not longer
        cmp     x15, x11
        b.hs    71f
        ldrb    w16, [x10, x15]
        ldrb    w17, [x13, x15]
        add     x15, x15, #1
        cmp     w16, w17
        b.eq    7b
        b.hi    8f
71:     strb    w12, [x24, x9]
        sub     x9, x9, #1
        b       6b
8:      strb    w23, [x24, x9]
        add     x23, x23, #1
        cmp     x23, x21
        b.lo    5b
        ldp     d8, d9, [x29, #96]
        LEAVE   16
        .size scores, . - scores
        .ltorg

        .section .rodata
s_quote:        .ascii "\"\n\n"
s_t_server:     .asciz "server_error"
s_input:        .asciz "input"

        .bss
        .balign 16
        .balign 16
        .balign 16
g_reply:        .skip REPLY_MAX                 // what closes the user's turn and starts the reply (decide_build)
g_p:            .skip OPT_MAX * 8
g_order:        .skip OPT_MAX
        .balign 16

// of the request that is being read (bm.inc)
        .section request, "aw", %nobits
        .balign 16
g_d_gr:         .skip GR_SIZE                   // the request's steering, until it is a job
        .balign 8
g_q:            .skip Q_SIZE                    // the question being read
        .balign 8
g_dsha:         .skip SHA_SIZE                  // the hash of the request, then of the decisions

// of the answer that is being written (bm.inc)
        .section pass, "aw", %nobits
        .balign 16
g_best:         .quad 0
        .balign 8
g_mass:         .quad 0
        .balign 8
g_hashed:       .quad 0
        .endif                                  // DECIDE
