// ============================================================================
// tools.s -- /v1/chat/completions with tools (docs/TOOLS.md): between the API (api.s), the
// rules that know the models' forms (rulevm.s) and the engine. What the rules make of a request is
// the prompt and the program of its answer; this file puts them into the engine's frame, and
// the engine's word of what each token is to a call (CALL frames) into message.content,
// reasoning_content and tool_calls, as server/toolcalls.go does.
//
//   tools_init()                    a job's memory for its answer (TW_*), once
//   tools_ask() -> x0               what rule_open says of the request read (tl_req)
//   tools_job(x0 = job)             that request is the job's
//   tools_render(x0 = CR_*, x1 = TL_*, w2 = READY's word 18) -> x0 as chat_render's; 1: chat_render has
//                                   to write the prompt, of the messages that CR_* has now
//   tools_told(x0 = job, x1 = type, x2 = payload, x3 = length)   a CALL or NOTES frame
//   tools_token(x0 = job, x1, x2 = the token's bytes) -> x0 = not 0: the answer is over
//   tools_end(x0 = job)             the answer's end: what still waits, and g_gen's GR_STOP
//   tools_calls(x0 = job) -> x0     how many calls it has: with some, a content of nothing is null
//   tools_message(x0 = job)         the answer's message behind its content, at g_ob
//   tools_header(x0 = job) -> x0    its header line, behind a CR LF, 0: none
//   tools_refused(x0 = job, x1 = the engine's words) -> x0 = the refusal of a function's schema
//   tools_sums(x0 = job)            a receipt's fingerprints of the reasoning and the calls, at g_ob
//
// What a request brings here has been through rule_open; what the engine sends is bounded by its frames.
// The same as x86/baremetal/platform/tools.asm, part by part.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"
        .include "job.inc"

        // a job's answer (TW_SIZE bytes each)
        .equ    TW_CALLS,       0               // u32 calls so far,
        .equ    TW_DONE,        4               // the last one is whole
        .equ    TW_KIND,        8               // what the text is now: 0 of the form, 1 content, 2 reasoning
        .equ    TW_BEGUN,       12              // the first token has come
        .equ    TW_SETTLED,     16              // the line that the answer is at can no longer be the beginning of a call
        .equ    TW_TRIM,        20              // the space in front of the answer is not its (Mistral)
        .equ    TW_ANY,         24              // u32[3], by kind: that text has begun,
        .equ    TW_GAP,         36              // and another message goes on with it
        .equ    TW_U,           48              // u32 n, u8[4]: the beginning of a character of the text,
        .equ    TW_AU,          56              // of the arguments
        .equ    TW_OPEN_N,      64              // bytes in TW_OPEN: what the line began with, while it may be a call
        .equ    TW_HELD_N,      68              // bytes in TW_HELD: white space that is the text's if more follows
        .equ    TW_CTL,         72              // the lists at TW_LISTS, {u16 bytes, the bytes} each, 0xFFFF at the end: the functions' names,
        .equ    TW_BEG,         76              // the control tokens of the program (from here), the texts that are a call if a line begins so
        .equ    TW_WHY,         80              // it has reasoning
        .equ    TW_TAG,         84              // a "<" at the end of the answer's text is the form's if a call follows (DeepSeek V4.1)
        .equ    TW_ID,          88              // the last call's id, call_ and 24 digits
        .equ    TW_WHY_SHA,     120             // fingerprints
        .equ    TW_CALL_SHA,    TW_WHY_SHA + SHA_SIZE
        .equ    TW_NOTES,       TW_CALL_SHA + SHA_SIZE // the header line of the engine's notes, a zero byte after it
        .equ    TW_OPEN,        TW_NOTES + NOTES_SIZE
        .equ    OPEN_SIZE,      1024            // (a text of a program: aarch64/jgram.s P_TEXTLEN)
        .equ    TW_HELD,        TW_OPEN + OPEN_SIZE
        .equ    HELD_SIZE,      8192
        .equ    TW_LISTS,       TW_HELD + HELD_SIZE
        .equ    TW_SIZE,        49152

        .equ    CALL_FRAME,     16384           // a CALL frame: a token's 255 bytes, each at most 41 (aarch64/jgram.s H_EV)
        .equ    TOKEN_MAX,      65536           // a token's bytes (a frame from the engine)
        .equ    IN_SIZE,        TOKEN_MAX + OPEN_SIZE + 16
        .equ    PIECE_SIZE,     3 * IN_SIZE + HELD_SIZE + 16
        .equ    ID_LEN,         29              // call_ and 24 digits

        .equ    CR_KIND,        0               // aarch64/chat.inc's
        .equ    CR_IDS,         8
        .equ    CR_MSGS,        16
        .equ    CR_NMSG,        24
        .equ    CR_FLAGS,       32
        .equ    CR_DATE,        40
        .equ    CR_OUT,         48
        .equ    CR_SEGS,        64
        .equ    CR_WHY,         72

        .equ    LOG_WHY,        0               // what a whole answer keeps in its answer buffer until its end: {u32 what, u32 bytes, them}:
        .equ    LOG_CALL,       1               // reasoning; a call's id (29) and name;
        .equ    LOG_ARGS,       2               // a piece of its arguments

        .text
        .global tools_init, tools_ask, tools_job, tools_render, tools_told, tools_token, tools_end
        .global g_why_code
        .global tools_calls, tools_message, tools_header, tools_refused, tools_sums, tl_req

.macro  OBS label                               // a text of ours at g_ob
        ADRL    x0, \label
        bl      ob_s
.endm
.macro  BIG reg, value                          // up to 32 bits
        mov     \reg, #((\value) & 0xFFFF)
        movk    \reg, #(((\value) >> 16) & 0xFFFF), lsl #16
.endm
.macro  AT reg, base, off                       // an offset of more than 12 bits
        mov     \reg, #(\off)
        add     \reg, \base, \reg
.endm
.macro  IN
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
.endm
.macro  OUT
        ldp     x29, x30, [sp], #16
.endm

tools_init:
        IN
        bl      rule_init
        BIG     x0, TCP_MAX_CONN * TW_SIZE
        bl      plat_alloc
        cbz     x0, 1f
        STG     x0, g_tw
        LDG     x9, g_engine_info + EI_TMPL
        cmp     x9, #KIND_LLAMA31
        b.ne    2f
        ADRL    x9, rule_own
        ldr     x9, [x9]
        cbnz    x9, 2f
        KPUTS   "tools: refused, this file's chat template doesn't have the known text for them ("
        ADRL    x9, rule_own
        ldr     x0, [x9, #8]
        bl      kputu
        KPUTS   " bytes there)\n"
2:      OUT
        ret
1:      ADRL    x0, s_no_mem
        bl      plat_no_mem

tools_ask:                                      // (most requests: nothing of it in their JSON)
        ADRL    x0, tl_req
        ldr     x9, [x0, #TL_TOOLS + 8]
        ldr     x10, [x0, #TL_CHOOSE + 8]
        orr     x9, x9, x10
        ldr     x10, [x0, #TL_FUNCTIONS + 8]
        orr     x9, x9, x10
        ldr     x10, [x0, #TL_FCALL + 8]
        orr     x9, x9, x10
        cbnz    x9, rule_open
        ldp     x9, x10, [x0, #TL_GIVEN]
        subs    x10, x10, #3
        b.ls    2f
        BIG     w11, 0x6C6F6F74                 // tool
1:      ldr     w12, [x9], #1
        cmp     w12, w11
        b.eq    rule_open
        subs    x10, x10, #1
        b.ne    1b
2:      mov     x0, #0
        ret

tools_job:
        stp     x29, x30, [sp, #-32]!
        str     x19, [sp, #16]
        mov     x19, x0
        AT      x0, x19, J_TL
        str     x0, [x19, #J_GR + GR_SCHEMA]
        ADRL    x1, tl_req
        mov     x2, #TL_SIZE
        bl      k_memcpy
        ADRL    x9, g_jobs                      // its answer's memory
        sub     x9, x19, x9
        mov     x10, #J_SIZE
        udiv    x9, x9, x10
        mov     x10, #TW_SIZE
        mul     x9, x9, x10
        LDG     x10, g_tw
        add     x9, x9, x10
        AT      x10, x19, J_TL
        str     x9, [x10, #TL_WORK]
        mov     x19, x9
        mov     x0, x19
        mov     x1, #0
        mov     x2, #(TW_NOTES + 1)
        bl      k_memset
.if RECEIPTS
        add     x0, x19, #TW_WHY_SHA
        bl      sha256_init
        add     x0, x19, #TW_CALL_SHA
        bl      sha256_init
.endif
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// x19 = CR_*, x20 = TL_*, then TW_*; x21 = the result
tools_render:
        stp     x29, x30, [sp, #-48]!
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     w2, w2
        str     x2, [x20, #TL_CLASS]
        ldr     x9, [x19, #CR_KIND]
        sub     x10, x9, #19                    // 19 and 20 are Ornith's and Qwen3.8's prompts without tools: templates of Qwen3's kind
        cmp     x10, #2
        csel    x9, xzr, x9, lo
        str     x9, [x20, #TL_FAMILY]
        cmp     x9, #KIND_MISTRAL
        cset    w10, eq
        ldr     x11, [x20, #TL_WORK]
        str     w10, [x11, #TW_TRIM]
        cmp     x9, #KIND_DEEPSEEK
        cset    w10, eq
        str     w10, [x11, #TW_TAG]
        ldr     x9, [x19, #CR_IDS]
        str     x9, [x20, #TL_IDS]
        ldr     x9, [x19, #CR_DATE]
        str     x9, [x20, #TL_DATE]
        ldr     x0, [x19, #CR_FLAGS]
        and     x0, x0, #1
        str     x0, [x20, #TL_THINK]
        bl      rc_effort                       // its name in 8 bytes, or 0
        ADRL    x9, g_effort
        str     x0, [x9]
        cmp     x0, #0
        csel    x9, x9, xzr, ne
        str     x9, [x20, #TL_EFFORT]
        mov     x0, x20
        ldp     x1, x2, [x19, #CR_OUT]          // and CR_END
        bl      rule_frame
        cbz     x0, 9f
        ADRL    x9, g_why_code
        stp     x1, x2, [x9]                    // and g_why_param
        tbnz    x0, #63, 3f
        mov     x21, x0
        cmp     x0, #1
        b.eq    1f
        str     x1, [x19, #CR_SEGS]
        b       2f
1:      stp     x2, x1, [x19, #CR_MSGS]         // and CR_NMSG
2:      ldr     x20, [x20, #TL_WORK]            // what the answer needs of the request, whose text is gone by then
        AT      x0, x20, TW_LISTS
        AT      x1, x20, TW_SIZE
        bl      rule_lists
        ADRL    x3, s_many
        STG     xzr, g_why_code
        cbz     x0, 3f
        sub     x0, x0, x20
        str     w0, [x20, #TW_CTL]
        ldrh    w9, [x1]
        mov     w10, #0xFFFF
        cmp     w9, w10
        cset    w9, eq
        str     w9, [x20, #TW_SETTLED]
        sub     x1, x1, x20
        str     w1, [x20, #TW_BEG]
        mov     x0, x21
        b       9f
3:      str     x3, [x19, #CR_WHY]
        mov     x0, #-1
9:      ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

tools_told:
        cmp     x1, #WT_CALL
        b.ne    2f
        cmp     x3, #CALL_FRAME
        b.hi    1f
        ldr     x9, [x0, #J_SEQ]
        STG     x9, g_call_seq
        STG     x3, g_call_len
        ADRL    x0, g_call
        mov     x1, x2
        mov     x2, x3
        b       k_memcpy
1:      ret
// the notes, "tool N: what of its schema isn't enforced" a line, as one header line with the functions' names, in a header's
// characters. x19 = TW_*, x20 = the line at hand, x21 = the end, x22 = the line's end, x23 = where the next byte goes, x24 = the end
// of the room
2:      ENTER
        AT      x9, x0, J_TL
        ldr     x19, [x9, #TL_WORK]
        mov     x20, x2
        add     x21, x2, x3
        add     x23, x19, #TW_NOTES
        add     x24, x23, #NOTES_SIZE - 1
        ADRL    x0, s_notes
        mov     x1, #(s_notes_end - s_notes)
        bl      5f
1:      mov     x22, x20
2:      cmp     x22, x21
        b.hs    3f
        ldrb    w9, [x22]
        cmp     w9, #10
        b.eq    3f
        add     x22, x22, #1
        b       2b
3:      mov     x0, x19
        mov     x1, x20
        sub     x2, x22, x20
        bl      about
        mov     x25, x2
        mov     x26, x3
        bl      4f
        ADRL    x0, s_colon
        mov     x1, #2
        bl      4f
        mov     x0, x25
        mov     x1, x26
        bl      4f
        cmp     x22, x21
        b.hs    6f
        add     x20, x22, #1
        ADRL    x0, s_semi
        mov     x1, #2
        bl      4f
        b       1b
6:      strb    wzr, [x23]
        LEAVE
4:      mov     w10, #0x20                      // x0, x1 to x23: as much as there is room for; w10 = the first character that is one
        b       41f
5:      mov     w10, #0
41:     cbz     x1, 43f
        cmp     x23, x24
        b.hs    43f
        ldrb    w9, [x0], #1
        sub     x1, x1, #1
        and     w11, w9, #0xC0                  // (one ? for a character: the bytes behind its first don't count)
        cmp     w11, #0x80
        b.eq    41b
        cmp     w9, #0x7E
        ccmp    w9, w10, #0, ls                 // (nothing below w10, nothing over 0x7E)
        b.hs    42f
        mov     w9, #'?'
42:     strb    w9, [x23], #1
        b       41b
43:     ret

// about(x0 = TW_*, x1, x2 = the engine's "tool N: MESSAGE") -> x0, x1 = the function's name ("tools": it says none), x2, x3 =
// the message
about:
        mov     x4, x1
        mov     x5, x2
        cmp     x2, #5
        b.lo    8f
        ldr     w9, [x1]
        BIG     w10, 0x6C6F6F74                 // tool
        cmp     w9, w10
        b.ne    8f
        ldrb    w9, [x1, #4]
        cmp     w9, #' '
        b.ne    8f
        add     x1, x1, #5
        sub     x2, x2, #5
        mov     w6, #0
        mov     w7, #0                          // digits
        mov     w10, #10
1:      cbz     x2, 8f
        ldrb    w9, [x1]
        sub     w9, w9, #'0'
        cmp     w9, #10
        b.hs    2f
        madd    w6, w6, w10, w9
        add     x1, x1, #1
        sub     x2, x2, #1
        add     w7, w7, #1
        cmp     w7, #4
        b.ls    1b
        b       8f
2:      cbz     w7, 8f
        cmp     x2, #2
        b.lo    8f
        ldrh    w9, [x1]
        mov     w10, #0x203A                    // ": "
        cmp     w9, w10
        b.ne    8f
        add     x7, x1, #2
        sub     x8, x2, #2
        mov     w1, w6
        str     x30, [sp, #-16]!
        bl      name_of
        ldr     x30, [sp], #16
        cbz     x0, 8f
        mov     x2, x7
        mov     x3, x8
        ret
8:      ADRL    x0, s_tools
        mov     x1, #5
        mov     x2, x4
        mov     x3, x5
        ret

// name_of(x0 = TW_*, w1 = n) -> x0, x1 = the name of function n, 0, 0: there is none. Leaf; clobbers x9, x10
name_of:
        AT      x9, x0, TW_LISTS
        mov     w10, #0xFFFF
1:      ldrh    w0, [x9], #2
        cmp     w0, w10
        b.eq    3f
        cbz     w1, 2f
        sub     w1, w1, #1
        add     x9, x9, x0
        b       1b
2:      mov     x1, x0
        mov     x0, x9
        ret
3:      mov     x0, #0
        mov     x1, #0
        ret

tools_header:
        ldr     w9, [x0, #J_GR + GR_GKIND]
        cmp     w9, #3
        b.ne    1f
        AT      x9, x0, J_TL
        ldr     x0, [x9, #TL_WORK]
        add     x0, x0, #TW_NOTES
        ldrb    w9, [x0]
        cbnz    w9, 2f
1:      mov     x0, #0
2:      ret

tools_refused:
        ENTER
        AT      x9, x0, J_TL
        ldr     x19, [x9, #TL_WORK]
        mov     x20, x1
        mov     x0, x1
        bl      k_strlen
        mov     x2, x0
        mov     x0, x19
        mov     x1, x20
        bl      about
        ADRL    x9, s_tools
        cmp     x0, x9                          // about no function: as it is
        b.eq    1f
        mov     x21, x0
        mov     x22, x1
        mov     x23, x2
        mov     x24, x3
        ADRL    x0, g_msg                       // (a name of 64 bytes, a message of 255)
        mov     x20, x0
        ADRL    x1, s_function
        mov     x2, #(s_function_end - s_function)
        bl      k_memcpy
        mov     x1, x21
        mov     x2, x22
        bl      k_memcpy
        ADRL    x1, s_colon
        mov     x2, #2
        bl      k_memcpy
        mov     x1, x23
        mov     x2, x24
        bl      k_memcpy
        strb    wzr, [x0]
1:      mov     x0, x20
        LEAVE

// ---- a token: x19 = TW_*, x20 = the job; x21, x22 = its bytes; x23, x24 = what is left of its events; w25 = 1: it is a
// control token, w26 = what the text was before it ----
tools_token:
        ENTER
        mov     x20, x0
        mov     x21, x1
        mov     x22, x2
        AT      x9, x20, J_TL
        ldr     x19, [x9, #TL_WORK]
        STG     xzr, g_over
        mov     w0, #BOOT_FIRST_TOKEN
        bl      boot_mark
        ldr     w9, [x19, #TW_TRIM]
        cbz     w9, 1f
        cbz     x22, 1f
        str     wzr, [x19, #TW_TRIM]
        ldrb    w9, [x21]
        cmp     w9, #' '
        cinc    x21, x21, eq
        cset    x9, eq
        sub     x22, x22, x9
1:      ldr     w0, [x19, #TW_CTL]
        bl      listed
        mov     w25, w0
        mov     x23, #0                         // its events: the CALL frame just before it
        mov     x24, #0
        LDG     x9, g_call_seq
        ldr     x10, [x20, #J_SEQ]
        cmp     x9, x10
        b.ne    2f
        ADRL    x23, g_call
        LDG     x24, g_call_len
        add     x24, x24, x23
        STG     xzr, g_call_seq
2:      ldr     w9, [x19, #TW_BEGUN]            // what the answer begins with comes with its first token
        cbnz    w9, 3f
        mov     w9, #1
        str     w9, [x19, #TW_BEGUN]
        add     x10, x23, #8
        cmp     x10, x24
        b.hi    3f
        ldr     w9, [x23]
        cmp     w9, #1
        b.ne    3f
        bl      .Ltt_n3
        str     w0, [x19, #TW_KIND]
        add     x23, x23, #8
3:      ldr     w26, [x19, #TW_KIND]
.Ltt_event:
        add     x10, x23, #8
        cmp     x10, x24
        b.hi    .Ltt_text
        ldr     w9, [x23]
        cmp     w9, #2
        b.lo    .Ltt_kind
        b.eq    .Ltt_call
        cmp     w9, #4
        b.lo    .Ltt_args
        b.eq    .Ltt_end
        b       .Ltt_text

.Ltt_kind:                                      // from here on the text is of another kind
        cbz     w9, .Ltt_text
        bl      .Ltt_n3
        add     x23, x23, #8
        mov     w27, w0
        orr     w9, w27, w25
        cbnz    w9, 1f
        str     wzr, [x19, #TW_OPEN_N]          // a call, by its first text
1:      ldr     w9, [x19, #TW_KIND]
        cbz     w9, 3f
        cmp     w9, #1
        b.ne    2f
        bl      settle
2:      ldr     w28, [x19, #TW_TAG]
        cmp     w27, #0
        csel    w9, w28, wzr, eq
        str     w9, [x19, #TW_TAG]
        mov     x0, #0                          // the end of a character that never came
        mov     w1, #1
        bl      text_in
        bl      text_out
        bl      give
        str     w28, [x19, #TW_TAG]
        str     wzr, [x19, #TW_HELD_N]
        ldr     w9, [x19, #TW_KIND]
        add     x10, x19, #TW_ANY
        ldr     w11, [x10, x9, lsl #2]
        add     x10, x19, #TW_GAP
        str     w11, [x10, x9, lsl #2]
3:      str     w27, [x19, #TW_KIND]
        b       .Ltt_event

.Ltt_call:                                      // a call of function N begins
        ldr     w1, [x23, #4]
        add     x23, x23, #8
        mov     x0, x19
        bl      name_of
        mov     x27, x0
        mov     x28, x1
        ldr     w9, [x19, #TW_CALLS]
        cbz     w9, 1f
        bl      call_sum_end
1:      ldr     w9, [x19, #TW_CALLS]
        add     w9, w9, #1
        stp     w9, wzr, [x19, #TW_CALLS]       // and TW_DONE
        str     wzr, [x19, #TW_AU]
        add     x0, x19, #TW_ID
        ADRL    x1, s_call
        mov     x2, #5
        bl      k_memcpy
        bl      id_at
.if RECEIPTS
        add     x0, x19, #TW_CALL_SHA
        mov     x1, x27
        mov     x2, x28
        bl      sha256_update
        bl      call_sum_end
.endif
        mov     x0, x27
        mov     x1, x28
        bl      give_call
        b       .Ltt_event

.Ltt_args:                                      // N bytes of its arguments
        ldr     w1, [x23, #4]
        add     x0, x23, #8
        add     x23, x0, x1
        cmp     x23, x24
        b.hi    .Ltt_text
        mov     w2, #0
        b       1f
.Ltt_end:
        add     x23, x23, #8
        mov     x1, #0
        mov     w2, #1
1:      ldp     w9, w10, [x19, #TW_CALLS]       // and TW_DONE
        cbz     w9, .Ltt_event
        orr     w10, w10, w2
        str     w10, [x19, #TW_DONE]
        bl      args_piece
        b       .Ltt_event

.Ltt_text:                                      // and the token itself, if it is text
        cbnz    w25, .Ltt_hidden
        ldr     w9, [x19, #TW_KIND]
        cbz     w9, .Ltt_hidden
        cbz     w26, 3f
        cmp     w26, w9
        b.ne    .Ltt_hidden
        cmp     w9, #1
        b.ne    2f
        bl      held                            // it may still be the beginning of a call
        cbnz    x0, .Ltt_hidden
        mov     x0, x1
        mov     w1, #0
        bl      text_in
        bl      text_out
        mov     x23, x0                         // its log-probabilities go with the text that it gives
        mov     x24, x1
        ldr     w9, [x20, #J_GR + GR_LP]
        cbz     w9, 1f
        mov     x27, x19
        mov     x19, x20
        mov     x21, x24
        bl      lp_add
        mov     x19, x27
        bl      over
1:      mov     x0, x23
        mov     x1, x24
        bl      give
        b       9f
2:      mov     x0, x21                         // reasoning
        mov     x1, x22
        b       5f
3:      mov     x0, x21                         // the end of Gemma's "thought\n", and maybe more
        mov     x1, x22
4:      cbz     x1, .Ltt_hidden
        sub     x1, x1, #1
        ldrb    w9, [x0], #1
        cmp     w9, #10
        b.ne    4b
5:      bl      in_bytes
        mov     w1, #0
        bl      text_in
        bl      text_out
        bl      give
.Ltt_hidden:                                    // no text of the content's: its log-probabilities aren't either
        LDG     x9, g_lp_seq
        ldr     x10, [x20, #J_SEQ]
        cmp     x9, x10
        b.ne    9f
        STG     xzr, g_lp_seq
9:      LDG     x0, g_over
        LEAVE
.Ltt_n3:                                        // -> w0 = the event's N as a kind of text
        ldr     w10, [x23, #4]
        mov     w11, #3
        udiv    w0, w10, w11
        msub    w0, w0, w11, w10
        ret

tools_end:
        ENTER
        mov     x20, x0
        AT      x9, x20, J_TL
        ldr     x19, [x9, #TL_WORK]
        STG     xzr, g_over
        ldr     w9, [x19, #TW_KIND]
        cbz     w9, 3f
        mov     x1, #0
        cmp     w9, #1
        b.ne    1f
        AT      x0, x19, TW_OPEN                // what may have been the beginning of a call is text
        ldr     w1, [x19, #TW_OPEN_N]
        str     wzr, [x19, #TW_OPEN_N]
1:      bl      in_bytes
        mov     w1, #1
        bl      text_in
        bl      text_out
        ldr     w9, [x19, #TW_KIND]
        ldr     w10, [x19, #TW_CALLS]
        cmp     w9, #1
        ccmp    w10, #0, #0, eq
        b.ne    2f
        ldr     w9, [x19, #TW_HELD_N]           // (it stands behind the piece) the text as the model wrote it
        add     x1, x1, x9
        str     wzr, [x19, #TW_HELD_N]
2:      bl      give
3:      ldr     w9, [x19, #TW_CALLS]
        cbz     w9, 5f
        mov     x1, #0
        mov     w2, #1
        bl      args_piece
        bl      call_sum_end
        ADRL    x10, g_gen
        mov     x11, #GS_LENGTH                 // max_tokens or the context ended it, or nothing more could follow
        ldr     w9, [x19, #TW_DONE]
        cbz     w9, 4f
        ldr     x9, [x10, #GR_STOP]
        cmp     x9, #GS_STOP
        b.ne    5f
        mov     x11, #GS_CALLS
4:      str     x11, [x10, #GR_STOP]
5:      ldr     x9, [x20, #J_STOP_HIT]          // what waited for a stop text is the answer's
        cbnz    x9, 6f
        ldr     x9, [x20, #J_GOT]
        str     x9, [x20, #J_GONE]
6:      LEAVE

// ---- pieces of text ----

// over(x0): not 0: the answer ends
over:
        LDG     x9, g_over
        orr     x9, x9, x0
        STG     x9, g_over
        ret

// listed(x19 = TW_*, w0 = a list, x21, x22 = a text) -> x0 = 1: it is there
listed:
        str     x30, [sp, #-16]!
        add     x3, x19, x0
        mov     w5, #0xFFFF
1:      ldrh    w4, [x3], #2
        cmp     w4, w5
        b.eq    3f
        cmp     x4, x22
        b.ne    2f
        mov     x0, x3
        mov     x1, x21
        mov     x2, x4
        bl      k_memeq
        cbnz    x0, 4f
2:      add     x3, x3, x4
        b       1b
3:      mov     x0, #0
4:      ldr     x30, [sp], #16
        ret

// held(x21, x22 = a piece of the content) -> x0 = 1: it may turn out to be the start of a call and waits; 0: what to
// add to the text is in g_in (x1 bytes), with what had waited
held:
        str     x30, [sp, #-16]!
        ldr     w9, [x19, #TW_SETTLED]
        cbz     w9, 1f
        bl      lined
        mov     x0, x21
        mov     x1, x22
        bl      in_bytes
        mov     x1, x0
        b       5f
1:      ldr     w4, [x19, #TW_OPEN_N]
        add     x5, x4, x22                     // bytes of both
        ldr     w3, [x19, #TW_BEG]
        add     x3, x3, x19
        AT      x7, x19, TW_OPEN
2:      ldrh    w6, [x3], #2
        mov     w9, #0xFFFF
        cmp     w6, w9
        b.eq    4f
        cmp     x6, x5
        b.lo    3f
        add     x0, x3, x4                      // (what waited begins one of them, but maybe not this one)
        mov     x1, x21
        mov     x2, x22
        bl      k_memeq
        cbz     x0, 3f
        mov     x0, x3
        mov     x1, x7
        mov     x2, x4
        bl      k_memeq
        cbz     x0, 3f
        add     x0, x7, x4                      // it waits
        mov     x1, x21
        mov     x2, x22
        bl      k_memcpy
        str     w5, [x19, #TW_OPEN_N]
        mov     x0, #1
        b       6f
3:      add     x3, x3, x6
        b       2b
4:      bl      lined
        str     wzr, [x19, #TW_OPEN_N]
        ADRL    x0, g_in
        mov     x1, x7
        mov     x2, x4
        bl      k_memcpy
        mov     x1, x21
        mov     x2, x22
        bl      k_memcpy
        mov     x1, x5
5:      mov     x0, #0
6:      ldr     x30, [sp], #16
        ret

// lined(x21, x22 = a piece of the content): the text is no call, but if a line ends with the piece, the next may begin one.
// Leaf; clobbers x9 to x11.
lined:
        mov     w9, #1
        cbz     x22, 1f
        add     x10, x21, x22
        ldurb   w10, [x10, #-1]
        cmp     w10, #10
        b.ne    1f
        ldr     w10, [x19, #TW_BEG]
        ldrh    w10, [x19, x10]
        mov     w11, #0xFFFF                    // (there are no such texts)
        cmp     w10, w11
        cset    w9, eq
1:      str     w9, [x19, #TW_SETTLED]
        ret

// settle(): the content that waited is text
settle:
        ldr     w1, [x19, #TW_OPEN_N]
        cbz     w1, 1f
        IN
        AT      x0, x19, TW_OPEN
        bl      in_bytes
        str     wzr, [x19, #TW_OPEN_N]
        mov     w9, #1
        str     w9, [x19, #TW_SETTLED]
        mov     w1, #0
        bl      text_in
        bl      text_out
        bl      give
        OUT
1:      ret

// in_bytes(x0, x1 = bytes): into g_in -> x0 = how many
in_bytes:
        stp     x1, x30, [sp, #-16]!
        mov     x2, x1
        mov     x1, x0
        ADRL    x0, g_in
        bl      k_memcpy
        ldp     x0, x30, [sp], #16
        ret

// text_in(x0 = bytes in g_in, w1 = 1: there is no more): what makes whole characters of them and what the text's last piece left is in
// g_utf, the rest is kept; args_in: the same for the arguments
args_in:
        add     x2, x19, #TW_AU
        b       1f
text_in:
        add     x2, x19, #TW_U
1:      stp     x29, x30, [sp, #-64]!
        stp     x27, x28, [sp, #16]
        stp     x2, x1, [sp, #32]
        LDG     x27, g_content                  // (utf8_push works there)
        LDG     x28, g_content_len
        str     x0, [sp, #48]
        ldr     w9, [x2]
        add     x10, x0, x9
        STG     x10, g_content_len
        ADRL    x0, g_chars
        STG     x0, g_content
        add     x1, x2, #4
        mov     x2, x9
        bl      k_memcpy
        ADRL    x1, g_in
        ldr     x2, [sp, #48]
        bl      k_memcpy
        ldr     w0, [sp, #40]
        bl      utf8_push
        LDG     x9, g_content_len               // (at most 3)
        LDG     w10, g_chars
        ldr     x2, [sp, #32]
        stp     w9, w10, [x2]
        STG     x27, g_content
        STG     x28, g_content_len
        ldp     x27, x28, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret

// text_out(): the text in g_utf as a part of the text at hand (toolcalls.go textRun) -> x0, x1 = the piece that goes out, the white
// space that now waits behind it. x3 = the kind's words, w4 = its gap, x5, x6 = the text, x7 = the piece
text_out:
        str     x30, [sp, #-16]!
        ldr     w9, [x19, #TW_KIND]
        add     x3, x19, x9, lsl #2
        ldr     w4, [x3, #TW_GAP]
        LDG     x5, g_utf
        LDG     x6, g_utf_len
        ldr     w9, [x3, #TW_ANY]
        cbz     w9, 1f
        cbz     w4, 2f
1:      cbz     x6, 2f                          // newlines in front of it are the form's
        ldrb    w9, [x5]
        cmp     w9, #10
        b.ne    2f
        add     x5, x5, #1
        sub     x6, x6, #1
        b       1b
2:      ADRL    x7, g_piece + 1
        mov     x0, x7
        AT      x1, x19, TW_HELD
        ldr     w2, [x19, #TW_HELD_N]
        bl      k_memcpy
        mov     x1, x5
        mov     x2, x6
        bl      k_memcpy
        mov     x5, x0                          // the end
        sub     x10, x5, #HELD_SIZE
        cmp     x10, x7
        csel    x10, x7, x10, lo
        mov     x6, x5
        ldr     w9, [x19, #TW_KIND]
        ldr     w11, [x19, #TW_TAG]
        cmp     w9, #1
        ccmp    w11, #0, #4, eq
        b.eq    3f
        cmp     x6, x10
        b.ls    3f
        ldrb    w9, [x6, #-1]
        cmp     w9, #'<'
        cset    x9, eq
        sub     x6, x6, x9
3:      cmp     x6, x10
        b.ls    5f
        ldrb    w9, [x6, #-1]
        cmp     w9, #' '
        b.eq    4f
        cmp     w9, #13
        b.eq    4f
        sub     w9, w9, #9
        cmp     w9, #1
        b.hi    5f
4:      sub     x6, x6, #1
        b       3b
5:      AT      x0, x19, TW_HELD                // x6 = where the white space begins
        mov     x1, x6
        sub     x2, x5, x6
        str     w2, [x19, #TW_HELD_N]
        bl      k_memcpy
        mov     x0, x7
        subs    x1, x6, x7
        b.eq    6f
        mov     w9, #1
        str     w9, [x3, #TW_ANY]
        cbz     w4, 6f
        str     wzr, [x3, #TW_GAP]
        mov     w9, #10
        strb    w9, [x0, #-1]!
        add     x1, x1, #1
6:      ldr     x30, [sp], #16
        ret

// give(x0, x1 = a piece of the text at hand, x20 = job): to the client, or to the answer's
give:
        cbz     x1, 1f
        ldr     w9, [x19, #TW_KIND]
        cmp     w9, #1
        b.ne    3f
        ldr     x9, [x20, #J_STOP_HIT]
        cbnz    x9, 1f
        IN
        mov     x2, x1
        mov     x1, x0
        mov     x0, x20
        ldr     x9, [x20, #J_FLAGS]
        tbz     x9, #0, 2f                      // JF_STREAM
        bl      emit_stream
        bl      over
        OUT
1:      ret
2:      bl      emit_collect
        bl      over
        OUT
        ret
3:      stp     x29, x30, [sp, #-32]!
        stp     x0, x1, [sp, #16]
        mov     w9, #1
        str     w9, [x19, #TW_WHY]
.if RECEIPTS
        mov     x2, x1
        mov     x1, x0
        add     x0, x19, #TW_WHY_SHA
        bl      sha256_update
.endif
        ldr     x9, [x20, #J_FLAGS]
        tbz     x9, #0, 4f
        bl      ob_reset
        OBS     s_d_why
        ldp     x0, x1, [sp, #16]
        bl      ob_json
        mov     w0, #'}'
        bl      ob_c
        ldp     x29, x30, [sp], #32
        b       chunk_end
4:      mov     w0, #LOG_WHY
        ldp     x1, x2, [sp, #16]
        ldp     x29, x30, [sp], #32
        b       log_put

// give_call(x0, x1 = the function's name): a call has begun
give_call:
        stp     x29, x30, [sp, #-32]!
        stp     x0, x1, [sp, #16]
        ldr     x9, [x20, #J_FLAGS]
        tbnz    x9, #0, 1f
        ADRL    x0, g_piece
        add     x1, x19, #TW_ID
        mov     x2, #ID_LEN
        bl      k_memcpy
        ldp     x1, x2, [sp, #16]
        bl      k_memcpy
        ADRL    x1, g_piece
        sub     x2, x0, x1
        mov     w0, #LOG_CALL
        ldp     x29, x30, [sp], #32
        b       log_put
1:      bl      ob_reset
        OBS     s_d_call
        ldp     x0, x1, [sp, #16]
        bl      ob_json
        OBS     s_d_call_id
        add     x0, x19, #TW_ID
        bl      ob_s
        OBS     s_d_call_index
        bl      call_index
        OBS     s_d_call_end
        ldp     x29, x30, [sp], #32
        b       chunk_end
call_index:
        ldr     w0, [x19, #TW_CALLS]
        sub     w0, w0, #1
        b       ob_u

// args_piece(x0, x1 = bytes of the arguments, w2 = 1: their end)
args_piece:
        stp     x2, x30, [sp, #-16]!
        bl      in_bytes
        ldr     x1, [sp]
        bl      args_in
        LDG     x2, g_utf_len
        cbz     x2, 2f
.if RECEIPTS
        add     x0, x19, #TW_CALL_SHA
        LDG     x1, g_utf
        bl      sha256_update
.endif
        ldr     x9, [x20, #J_FLAGS]
        tbnz    x9, #0, 1f
        mov     w0, #LOG_ARGS
        LDG     x1, g_utf
        LDG     x2, g_utf_len
        ldp     x9, x30, [sp], #16
        b       log_put
1:      bl      ob_reset
        OBS     s_d_args
        LDG     x0, g_utf
        LDG     x1, g_utf_len
        bl      ob_json
        OBS     s_d_args_index
        bl      call_index
        OBS     s_d_args_end
        ldp     x9, x30, [sp], #16
        b       chunk_end
2:      ldp     x9, x30, [sp], #16
        ret

// chunk_end(): the rest of a stream's chunk, and out with it
chunk_end:
        IN
        OBS     s_d_end
        ADRL    x0, s_o_chunk
        bl      ob_tail
        OBS     s_c_end
        bl      sse_send
        bl      over
        OUT
        ret

// log_put(w0 = LOG_*, x1, x2 = bytes): kept for the whole answer, in its answer buffer
log_put:
        ENTER
        mov     x19, x20
        mov     w22, w0
        mov     x23, x1
        mov     x24, x2
        add     x21, x2, #8
        AT      x25, x19, J_LOG
        ldr     x9, [x25]
        add     x9, x9, x21
        LDG     x10, g_content_len              // (each byte is at most 6 in the answer)
        add     x9, x9, x10
        SIZE_OF x10, CONTENT_SIZE, -1
        cmp     x9, x10
        b.hi    1f
        bl      out_room
        b.lo    1f
        ldr     x0, [x19, #J_OUT]
        ldr     x9, [x25]
        add     x0, x0, x9
        add     x9, x9, x21
        str     x9, [x25]
        stp     w22, w24, [x0], #8
        mov     x1, x23
        mov     x2, x24
        bl      k_memcpy
        b       2f
1:      ldr     x9, [x19, #J_FLAGS]
        orr     x9, x9, #JF_LARGE
        str     x9, [x19, #J_FLAGS]
        mov     x0, #1
        bl      over
2:      LEAVE

// ---- the whole answer ----

// ob_more(x0, x1 = a text): at the end of the JSON string that g_ob is behind
ob_more:
        LDG     x9, g_ob_end
        cbz     x9, 1f                          // (it is full: there may be no such string)
        stp     x19, x30, [sp, #-32]!
        LDG     x19, g_ob
        sub     x19, x19, #2
        ldrb    w9, [x19]                       // (ob_json's own quote stands there for a moment)
        str     w9, [sp, #16]
        STG     x19, g_ob
        bl      ob_json
        ldr     w9, [sp, #16]
        strb    w9, [x19]
        ldp     x19, x30, [sp], #32
1:      ret

tools_calls:
        AT      x9, x0, J_TL
        ldr     x9, [x9, #TL_WORK]
        ldr     w0, [x9, #TW_CALLS]
        ret

// x19 = TW_*, x20 = the job, x21 = an entry, x22 = their end, x23 = the call at hand's entry
tools_message:
        ENTER
        mov     x20, x0
        AT      x9, x20, J_TL
        ldr     x19, [x9, #TL_WORK]
        ldr     w9, [x19, #TW_WHY]
        cbz     w9, 4f
        OBS     s_m_why
        bl      .Ltm_first
1:      b.hs    4f
        ldr     w9, [x21]
        cbnz    w9, 2f                          // LOG_WHY
        bl      .Ltm_more
2:      bl      .Ltm_next
        b       1b
4:      OBS     s_m_role
        ldr     w9, [x19, #TW_CALLS]
        cbz     w9, 9f
        OBS     s_m_calls
        mov     x23, #0
        bl      .Ltm_first
5:      b.hs    8f
        ldr     w9, [x21]
        cmp     w9, #LOG_CALL
        b.lo    7f
        b.hi    6f
        cbz     x23, 51f
        bl      .Ltm_end
        mov     w0, #','
        bl      ob_c
51:     mov     x23, x21
        OBS     s_m_call
        b       7f
6:      bl      .Ltm_more
7:      bl      .Ltm_next
        b       5b
8:      bl      .Ltm_end
        mov     w0, #']'
        bl      ob_c
9:      OBS     s_m_end
        AT      x9, x20, J_LOG
        str     xzr, [x9]                       // (its place is the answer's now)
        LEAVE
.Ltm_end:
        IN
        OBS     s_m_name
        add     x0, x23, #8 + ID_LEN
        ldr     w1, [x23, #4]
        sub     x1, x1, #ID_LEN
        bl      ob_json
        OBS     s_m_id
        add     x0, x23, #8
        mov     x1, #ID_LEN
        bl      ob_json
        OBS     s_m_type
        OUT
        ret
.Ltm_more:
        add     x0, x21, #8
        ldr     w1, [x21, #4]
        b       ob_more
.Ltm_first:                                     // lo: x21 is an entry
        ldr     x21, [x20, #J_OUT]
        AT      x9, x20, J_LOG
        ldr     x22, [x9]
        add     x22, x22, x21
        cmp     x21, x22
        ret
.Ltm_next:
        ldr     w9, [x21, #4]
        add     x21, x21, x9
        add     x21, x21, #8
        cmp     x21, x22
        ret

// call_sum_end(): the zero byte after a name, and after the arguments, in the calls' fingerprint
.if RECEIPTS
call_sum_end:
        add     x0, x19, #TW_CALL_SHA
        ADRL    x1, s_zero
        mov     x2, #1
        b       sha256_update
.else
call_sum_end:
        ret
.endif

.if RECEIPTS
tools_sums:
        ldr     w9, [x0, #J_GR + GR_GKIND]
        cmp     w9, #3
        b.ne    4f
        stp     x29, x30, [sp, #-64]!
        str     x19, [sp, #16]
        AT      x9, x0, J_TL
        ldr     x19, [x9, #TL_WORK]
        ldr     w9, [x19, #TW_WHY]
        cbz     w9, 1f
        OBS     s_sum_why
        add     x0, x19, #TW_WHY_SHA
        bl      3f
1:      ldr     w9, [x19, #TW_CALLS]
        cbz     w9, 2f
        OBS     s_sum_calls
        add     x0, x19, #TW_CALL_SHA
        bl      3f
2:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
3:      str     x30, [sp, #24]
        add     x1, sp, #32
        bl      sha256_final
        add     x0, sp, #32
        bl      rc_hex
        ldr     x30, [sp, #24]
4:      ret
.endif

        .section .rodata
s_no_mem:       .asciz  "http: no memory for the answers with tools\n"
s_notes:        .ascii  "\r\nTie-Tools-Notes: "
s_notes_end:
s_colon:        .ascii  ": "
s_semi:         .ascii  "; "
s_tools:        .ascii  "tools"
s_call:         .ascii  "call_"
s_function:     .ascii  "tools: function "
s_function_end:
s_many:         .asciz  "too many messages or functions"
s_zero:         .byte   0
s_d_why:        .asciz  "data: {\"choices\":[{\"delta\":{\"reasoning_content\":"
s_d_call:       .asciz  "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":\"\",\"name\":"
s_d_call_id:    .asciz  "},\"id\":\""
s_d_call_index: .asciz  "\",\"index\":"
s_d_call_end:   .asciz  ",\"type\":\"function\"}]}"
s_d_args:       .asciz  "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"function\":{\"arguments\":"
s_d_args_index: .asciz  "},\"index\":"
s_d_args_end:   .asciz  "}]}"
s_d_end:        .asciz  ",\"finish_reason\":null,\"index\":0}],"
s_m_why:        .asciz  ",\"reasoning_content\":\"\""
s_m_role:       .asciz  ",\"role\":\"assistant\""
s_m_calls:      .asciz  ",\"tool_calls\":["
s_m_call:       .asciz  "{\"function\":{\"arguments\":\"\""
s_m_name:       .asciz  ",\"name\":"
s_m_id:         .asciz  "},\"id\":"
s_m_type:       .asciz  ",\"type\":\"function\"}"
s_m_end:        .asciz  "}}],"
s_sum_why:      .asciz  "\",\"reasoning_sha256\":\""
s_sum_calls:    .asciz  "\",\"calls_sha256\":\""

        .bss
        .balign 8
g_tw:           .skip   8                       // TCP_MAX_CONN times TW_SIZE
g_call_seq:     .skip   8                       // J_SEQ of the job that the CALL frame in g_call is for, or 0
g_call_len:     .skip   8
g_call:         .skip   CALL_FRAME
g_msg:          .skip   512
g_in:           .skip   IN_SIZE                 // bytes for text_in, args_in,
        .balign 8
g_chars:        .skip   IN_SIZE                 // behind those of an unfinished character
        .balign 8
g_piece:        .skip   PIECE_SIZE

// of the request that is being read (bm.inc)
        .section request, "aw", %nobits
        .balign 16
tl_req:         .skip   TL_SIZE                 // of the request being read

// of the answer that is being written (bm.inc)
        .section pass, "aw", %nobits
        .balign 16
g_effort:       .skip   16
        .balign 8
g_why_code:     .skip   16                      // the code and the param of the refusal that tools_render gave last; 0: it has none of its own
        .balign 8
g_over:         .skip   8                       // not 0: the token at hand ends the answer
