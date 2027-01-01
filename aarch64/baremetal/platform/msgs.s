// ============================================================================
// msgs.s -- the "messages" and the "model" of a request's JSON, for the routes that take a
// conversation (api.s, decide.s): read where they lie, checked as server/api.go does.
// x26 = JSON cursor, x27 = end of the body.
// ============================================================================

        .arch   armv8.2-a
        .set    REQ_MACROS, 1
        .include "bm.inc"

        .text
        .global msgs_read, msgs_check, msgs_init, msgs_keep, model_is, c_msgs, c_nmsg

// model_is(x0 = text, x1 = length) -> x0 = 1: a request that names it is for this server ("": any)
model_is:
        cbnz    x1, 1f
        mov     x0, #1
        ret
1:      stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        str     x22, [sp, #32]
        mov     x20, x0
        mov     x21, x1
        ADRL    x9, g_engine_info
        ldr     x22, [x9, #EI_NAME]
        mov     x0, x22
        bl      k_strlen
        cmp     x0, x21
        mov     x0, #0
        b.ne    2f
        mov     x0, x22
        mov     x1, x20
        mov     x2, x21
        bl      k_memeq
2:      ldp     x20, x21, [sp, #16]
        ldr     x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// msgs_check() -> x0 = 0, or 2 and a refusal (msgs_read) of the messages that were read. Leaf
msgs_check:
        LDG     x9, c_nmsg
        cbnz    x9, 1f
        FAIL    "invalid_value", "messages", "messages must not be empty", to=3f
1:      LDG     x10, c_msgs
        mov     x11, #MSG_SIZE
        sub     x9, x9, #1
        madd    x10, x9, x11, x10
        ldr     x9, [x10, #MSG_ROLE]
        cmp     x9, #ROLE_USER
        b.eq    2f
        FAIL    "invalid_value", "messages", "the last message must have role user", to=3f
2:      mov     x0, #0
        ret
3:      mov     w1, w0
        mov     x0, #2
        ret

// msgs_init(): room for the table of as many messages as the largest body has, once g_more is known. The shortest has 28
// bytes, {"role":"user","content":""}
        .equ    MSG_LEAST, 28
        .equ    MSGS_MOST, TCP_RX_SIZE / MSG_LEAST + 1
msgs_init:
        LDG     x9, g_more
        cbz     x9, 1f
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        SIZE_OF x9, TCP_RX_SIZE, 0
        mov     x10, #MSG_LEAST
        udiv    x9, x9, x10
        add     x9, x9, #1
        str     x9, [sp, #16]
        mov     x10, #MSG_SIZE
        mul     x0, x9, x10
        bl      plat_alloc
        ldr     x9, [sp, #16]
        ldp     x29, x30, [sp], #32
        cbz     x0, 1f                          // (no more than without)
        STG     x0, c_msgs
        STG     x9, c_msgs_most
1:      ret

// msgs_keep(x0 = room for JOB_MESSAGES) -> x0 = the table of the messages just read, to last as long as the request: there,
// or, if they are more, in the body. There the texts move together to where the list began, and the table goes behind them:
// a message is at least MSG_LEAST bytes longer than its text, which is more than its MSG_SIZE, and nothing else of the
// request points into the list.
msgs_keep:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        LDG     x9, c_nmsg
        LDG     x1, c_msgs
        mov     x10, #MSG_SIZE
        mul     x2, x9, x10
        cmp     x9, #JOB_MESSAGES
        b.ls    4f
        mov     x10, x1
        LDG     x11, c_span
1:      ldp     x12, x13, [x10, #MSG_TEXT]      // and MSG_LEN
        str     x11, [x10, #MSG_TEXT]
2:      cbz     x13, 3f                         // (always towards lower addresses)
        ldrb    w14, [x12], #1
        strb    w14, [x11], #1
        sub     x13, x13, #1
        b       2b
3:      add     x10, x10, #MSG_SIZE
        subs    x9, x9, #1
        b.ne    1b
        add     x0, x11, #7
        and     x0, x0, #~7
4:      str     x0, [sp, #16]
        bl      k_memcpy
        ldr     x0, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// msgs_read: the value of "messages" at the cursor, [ {"role":..,"content":..}, ... ], into c_msgs, c_nmsg
// -> x0 = 0; 1: no JSON; 2: refused, w1 = status, x2 = code, x3 = param, x4 = message
        .type msgs_read, %function
msgs_read:
        ENTER   32
        STG     x26, c_span
        EXPECT  '[', .Lmr_json
        STG     xzr, c_nmsg
        WS
        cmp     x26, x27
        b.hs    .Lmr_json
        ldrb    w9, [x26]
        cmp     w9, #']'
        b.ne    .Lmsg
        add     x26, x26, #1
        b       .Lmr_ok
.Lmsg:  WS
        mov     x22, #-1                        // role
        mov     x23, #0                         // content
        mov     x24, #0
        bl      js_null                         // (null: a message without fields, as a field that is null isn't there)
        cbnz    x0, .Lmsg_end
        EXPECT  '{', .Lmr_json
        WS
        cmp     x26, x27
        b.hs    .Lmr_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    .Lmkey
        add     x26, x26, #1
        b       .Lmsg_end
.Lmkey: WS
        bl      js_str
        cbz     x0, .Lmr_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':', .Lmr_json
        WS
        KEY     "role", .Lm_role
        KEY     "content", .Lm_content
        bl      js_skip
        cbnz    x0, .Lmr_json
        b       .Lmnext
.Lm_role:
        bl      js_null
        cbnz    x0, .Lmnext
        bl      js_str
        cbz     x0, .Lmr_json
        mov     x20, x0
        mov     x21, x1
        mov     x22, #-2                        // present but unknown
        KEY     "system", .Lr_sys
        KEY     "developer", .Lr_sys
        KEY     "user", .Lr_user
        KEY     "assistant", .Lr_asst
        b       .Lmnext
.Lr_sys:
        mov     x22, #ROLE_SYSTEM
        b       .Lmnext
.Lr_user:
        mov     x22, #ROLE_USER
        b       .Lmnext
.Lr_asst:
        mov     x22, #ROLE_ASSISTANT
        b       .Lmnext
.Lm_content:
        bl      js_null
        cbnz    x0, .Lmnext
        cmp     x26, x27
        b.hs    .Lmr_json
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.ne    1f
        bl      js_str
        cbz     x0, .Lmr_json
        mov     x23, x0
        mov     x24, x1
        b       .Lmnext
1:      cmp     w9, #'['
        b.ne    .Lbad_content
        // array of text parts, joined in place
        add     x26, x26, #1
        mov     x23, x26                        // an empty array is ""
        mov     x24, #0
        mov     x25, #0                         // parts so far
        WS
        cmp     x26, x27
        b.hs    .Lmr_json
        ldrb    w9, [x26]
        cmp     w9, #']'
        b.ne    .Lpart
        add     x26, x26, #1
        b       .Lmnext
.Lpart: WS
        bl      js_null
        cbnz    x0, .Lbad_part
        cmp     x26, x27
        b.hs    .Lmr_json
        ldrb    w9, [x26]
        cmp     w9, #'{'
        b.ne    .Lbad_content
        add     x26, x26, #1
        str     xzr, [x29, #96]                 // type is "text"
        str     xzr, [x29, #104]                // text
        WS
        cmp     x26, x27
        b.hs    .Lmr_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    .Lpkey
        add     x26, x26, #1
        b       .Lpart_end
.Lpkey: WS
        bl      js_str
        cbz     x0, .Lmr_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':', .Lmr_json
        WS
        KEY     "type", .Lp_type
        KEY     "text", .Lp_text
        bl      js_skip
        cbnz    x0, .Lmr_json
        b       .Lpnext
.Lp_type:
        bl      js_null
        cbnz    x0, .Lpnext
        bl      js_str
        cbz     x0, .Lbad_content
        mov     x20, x0
        mov     x21, x1
        KEY     "text", 2f
        b       .Lbad_part
2:      mov     x9, #1
        str     x9, [x29, #96]
        b       .Lpnext
.Lp_text:
        bl      js_null
        cbnz    x0, .Lpnext
        bl      js_str
        cbz     x0, .Lbad_content
        stp     x0, x1, [x29, #104]
.Lpnext:
        WS
        cmp     x26, x27
        b.hs    .Lmr_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lpkey
        cmp     w9, #'}'
        b.ne    .Lmr_json
.Lpart_end:
        ldr     x9, [x29, #96]
        cbz     x9, .Lbad_part
        ldp     x1, x2, [x29, #104]
        cbz     x1, .Lbad_part
        add     x25, x25, #1
        cmp     x25, #1
        b.ne    3f
        mov     x23, x1
        mov     x24, x2
        b       4f
3:      add     x0, x23, x24                    // append (always towards lower addresses)
        add     x24, x24, x2
        bl      k_memcpy
4:      WS
        cmp     x26, x27
        b.hs    .Lmr_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lpart
        cmp     w9, #']'
        b.ne    .Lmr_json
.Lmnext:
        WS
        cmp     x26, x27
        b.hs    .Lmr_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lmkey
        cmp     w9, #'}'
        b.ne    .Lmr_json
.Lmsg_end:
        cmn     x22, #1
        b.eq    .Lbad_role
        cmn     x22, #2
        b.eq    .Lbad_role
        cbz     x23, .Lno_content
        LDG     x9, c_nmsg
        LDG     x10, c_msgs_most                // (a body has no room for more)
        cmp     x9, x10
        b.hs    .Ltoo_many
        LDG     x10, c_msgs
        mov     x11, #MSG_SIZE
        madd    x10, x9, x11, x10
        str     x22, [x10, #MSG_ROLE]
        stp     x23, x24, [x10, #MSG_TEXT]
        add     x9, x9, #1
        STG     x9, c_nmsg
        WS
        cmp     x26, x27
        b.hs    .Lmr_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lmsg
        cmp     w9, #']'
        b.ne    .Lmr_json
        b       .Lmr_ok

.Lbad_content:
        ADRL    x4, s_m_content
        b       1f
.Lbad_part:
        ADRL    x4, s_m_part
        b       1f
.Lno_content:
        ADRL    x4, s_m_nocontent
1:      ADRL    x0, s_sfx_content
        b       2f
.Lbad_role:
        ADRL    x4, s_m_role
        ADRL    x0, s_sfx_role
2:      // param "messages[N].role" / "messages[N].content", N = messages read so far
        mov     x20, x4
        mov     x21, x0
        ADRL    x0, c_param
        mov     x1, #PARAM_SIZE
        bl      ob_into
        mov     x22, x0
        mov     x23, x1
        ADRL    x0, s_messages_idx
        bl      ob_s
        LDG     x0, c_nmsg
        bl      ob_u
        mov     x0, x21
        bl      ob_s
        ADRL    x9, s_m_part                    // "[K]": which of the parts
        cmp     x20, x9
        b.ne    3f
        mov     w0, #'['
        bl      ob_c
        mov     x0, x25
        bl      ob_u
        mov     w0, #']'
        bl      ob_c
3:      mov     w0, #0
        bl      ob_c
        mov     x0, x22
        mov     x1, x23
        bl      ob_back
        mov     w0, #400
        ADRL    x2, s_invalid_value
        ADRL    x3, c_param
        mov     x4, x20
        b       .Lmr_fail
.Ltoo_many:
        FAIL    "invalid_value", "messages", "too many messages", to=.Lmr_fail
.Lmr_ok:
        mov     x0, #0
        b       .Lmr_ret
.Lmr_json:
        mov     x0, #1
        b       .Lmr_ret
.Lmr_fail:
        mov     w1, w0
        mov     x0, #2
.Lmr_ret:
        str     x26, [x29, #72]                 // (the cursor moves on)
        LEAVE   32
        .size msgs_read, . - msgs_read
        .ltorg

        .section .rodata
s_messages_idx: .asciz "messages["
s_sfx_role:     .asciz "].role"
s_sfx_content:  .asciz "].content"
s_m_content:    .asciz "content must be a string or an array of text parts"
s_m_part:       .asciz "only text content parts are supported"
s_m_nocontent:  .asciz "content is required"
s_m_role:       .asciz "role is not supported (system, developer, user, assistant)"
s_invalid_value: .asciz "invalid_value"

        .bss
        .balign 16
        .equ    PARAM_SIZE, 48
        .balign 16
c_table:        .skip MSGS_MOST * MSG_SIZE
        .data
        .balign 8
c_msgs:         .quad c_table                   // -> the table, and how many it has room for
c_msgs_most:    .quad MSGS_MOST

// of the request that is being read (bm.inc)
        .section request, "aw", %nobits
        .balign 16
c_nmsg:         .quad 0
        .balign 8
c_span:         .quad 0                         // where the list began
        .balign 8
c_param:        .skip PARAM_SIZE
