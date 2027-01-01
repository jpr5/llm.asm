// ============================================================================
// receipt.s -- replay receipts (docs/RECEIPTS.md): "receipt": true in a chat
// request adds a record to the answer with what it takes to produce the answer
// again and check it. The same bytes as server/receipt.go for the same facts.
//
//   rc_unavailable() -> x0 = 0, or why this image gives no receipts
//   rc_begin(x0 = rc, x1 = sha256 of the request)
//   rc_prompt(x0 = rc, x1 = token ids, x2 = bytes)   the engine's PROMPT frames
//   rc_token(x0 = rc, w1 = token id)                 one generated token
//   rc_text(x0 = rc)                  the answer's text that utf8_push has just put
//                                     in g_utf: what the client gets, piece by piece
//   rc_write(x0 = rc, x1 = created)   "receipt":{...} at g_ob, of the request
//                                     in g_gen
//   rc_open(x0 = gen_req), rc_close(x0 = created)  the beginning and the end that every receipt has,
//                                     for decide.s
//   rc_known(x0 = 32 bytes) -> x0 = 1: the SHA-256 of one of the last RC_KEPT
//                                     receipts written (nitro.s)
//
// The model's fingerprint is not worked out here: the image's LLM.CFG has it
// (model_sha256=) with the CRC of the model check file it was made with
// (model_crc=), and it counts only if that check file is the one on the volume
// and the model passed it at this start (verify.s).
// RECEIPTS=0: what is left without the module: a request for one is refused, as the server without it does.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    RC_KEPT,        1024            // a power of two

        .text
        .global rc_unavailable, rc_known, plat_date, day_of
.if RECEIPTS
        .global rc_begin, rc_prompt, rc_token, rc_text, rc_write, rc_open, rc_close, known, rc_hex

rc_unavailable:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADRL    x19, s_m_mode
        ADRL    x9, g_engine_info
        ldr     x9, [x9, #EI_EXACT]
        cbz     x9, 9f
        ADRL    x19, s_m_model
        LDG     x9, g_vf_state
        cmp     x9, #VF_ON                      // checked, and passed
        b.ne    9f
        ADRL    x9, g_cfg
        ldr     x0, [x9, #CFG_MODEL_SHA]
        cbz     x0, 9f
        bl      k_strlen
        cmp     x0, #64
        b.ne    9f
        ADRL    x9, g_cfg
        ldr     x1, [x9, #CFG_MODEL_CRC]
        cbz     x1, 9f
        LDG     w9, g_vf_check                  // the check file's own CRC, 8 hex digits
        ADRL    x10, hexd
        add     x0, sp, #32
        strb    wzr, [x0, #8]
        mov     x11, #8
1:      and     w12, w9, #15
        ldrb    w12, [x10, x12]
        lsr     w9, w9, #4
        sub     x11, x11, #1
        strb    w12, [x0, x11]
        cbnz    x11, 1b
        bl      k_streq
        cbz     x0, 9f
        mov     x19, #0
9:      mov     x0, x19
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

rc_begin:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x0
        ldp     x9, x10, [x1]
        ldp     x11, x12, [x1, #16]
        stp     x9, x10, [x19, #RC_INPUT]
        stp     x11, x12, [x19, #RC_INPUT + 16]
        mov     x9, #1
        str     x9, [x19, #RC_ON]
        stp     xzr, xzr, [x19, #RC_NPROMPT]    // and RC_NOUT
        add     x0, x19, #RC_PROMPT
        bl      sha256_init
        add     x0, x19, #RC_OUTPUT
        bl      sha256_init
        add     x0, x19, #RC_TEXT
        bl      sha256_init
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

rc_prompt:
        ldr     x9, [x0, #RC_NPROMPT]
        add     x9, x9, x2, lsr #2
        str     x9, [x0, #RC_NPROMPT]
        add     x0, x0, #RC_PROMPT
        b       sha256_update

rc_token:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     w1, [sp, #16]                   // the id's 4 bytes
        ldr     x9, [x0, #RC_NOUT]
        add     x9, x9, #1
        str     x9, [x0, #RC_NOUT]
        add     x0, x0, #RC_OUTPUT
        add     x1, sp, #16
        mov     x2, #4
        bl      sha256_update
        ldp     x29, x30, [sp], #32
        ret

rc_text:
        add     x0, x0, #RC_TEXT
        LDG     x1, g_utf
        LDG     x2, g_utf_len
        b       sha256_update

// S label: a string of .rodata at g_ob
        .macro  S label
        ADRL    x0, \label
        bl      ob_s
        .endm

.else
rc_unavailable:
        ADRL    x0, s_m_built
        ret
rc_known:
        mov     x0, #0
        ret
.endif

        .include "date.inc"                     // plat_date

// day_of(x0 = text, x1 = bytes) -> x0 = days from 1970-01-01 to YYYY-MM-DD, or 0: it is no such date after
// that one
day_of:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        cmp     x1, #10
        b.ne    8f
        mov     x9, #0                          // the digits as one number, YYYYMMDD
        mov     w10, #0
        mov     w11, #10
1:      ldrb    w12, [x19, x9]
        cmp     x9, #4
        ccmp    x9, #7, #4, ne
        b.ne    2f
        cmp     w12, #'-'
        b.ne    8f
        b       3f
2:      sub     w12, w12, #'0'
        cmp     w12, #9
        b.hi    8f
        madd    w10, w10, w11, w12
3:      add     x9, x9, #1
        cmp     x9, #10
        b.lo    1b
        ldr     w9, =19700101
        cmp     w10, w9
        b.ls    8f
        mov     w11, #100
        udiv    w12, w10, w11
        msub    w13, w12, w11, w10              // day
        udiv    w10, w12, w11                   // year
        msub    w14, w10, w11, w12              // month
        sub     w9, w14, #1
        cmp     w9, #11
        b.hi    8f
        // days_from_civil (H. Hinnant), with years that start in March
        sub     w9, w14, #3
        add     w15, w14, #9
        cmp     w14, #2
        csel    w9, w15, w9, ls
        cset    w15, ls
        sub     w10, w10, w15
        mov     w15, #153
        mul     w9, w9, w15
        add     w9, w9, #2
        mov     w15, #5
        udiv    w9, w9, w15
        add     w13, w13, w9
        sub     w13, w13, #1                    // day of that year
        mov     w15, #365
        madd    w13, w10, w15, w13
        add     w13, w13, w10, lsr #2
        udiv    w9, w10, w11
        sub     w13, w13, w9
        add     w13, w13, w9, lsr #2
        ldr     w9, =719468
        subs    w20, w13, w9
        b.ls    8f
        mov     w0, w20                         // February 30 is another day's name
        add     x1, sp, #32
        bl      plat_date
        ldr     x9, [sp, #32]
        ldr     x10, [x19]
        ldrh    w11, [sp, #40]
        ldrh    w12, [x19, #8]
        cmp     x9, x10
        ccmp    w11, w12, #0, eq
        b.ne    8f
        mov     w0, w20
        b       9f
8:      mov     x0, #0
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .ltorg

.if RECEIPTS
// rc_open(x0 = the request, for its steering): a receipt's beginning at g_ob, up to its mode; rc_close(x0 = created): its end, from behind the last
// member of "output", and its fingerprint kept
rc_open:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x22, x23, [sp, #16]
        str     x0, [sp, #32]
        LDG     x9, g_ob
        add     x9, x9, #S_RECEIPT_AT           // the receipt itself, from { to }
        STG     x9, g_rc_at
        ADRL    x22, g_engine_info
        ADRL    x23, g_cfg
        S       s_model
        ldr     x0, [x22, #EI_NAME]
        bl      known
        S       s_sha
        ldr     x0, [x23, #CFG_MODEL_SHA]
        bl      known
        mov     w0, #'}'
        bl      ob_c
        ldr     x0, [sp, #32]
        bl      st_receipt
        S       s_engine
        ldr     x0, [x23, #CFG_VERSION]
        bl      known
        S       s_commit
        ldr     x0, [x23, #CFG_COMMIT]
        bl      known
        S       s_arith
        ldp     x22, x23, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
rc_close:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x0, [sp, #16]
        S       s_created
        ldr     x0, [sp, #16]
        bl      ob_u
        mov     w0, #'}'
        bl      ob_c
        LDG     x9, g_ob_end
        cbz     x9, 1f                          // (it did not fit: there is no such receipt)
        ADRL    x0, g_rc_sha                    // its sha256, for evidence that names it
        bl      sha256_init
        ADRL    x0, g_rc_sha
        LDG     x1, g_rc_at
        LDG     x2, g_ob
        sub     x2, x2, x1
        bl      sha256_update
        ADRL    x0, g_rc_sha
        LDG     x9, g_rc_count
        add     x10, x9, #1
        STG     x10, g_rc_count
        and     x9, x9, #RC_KEPT - 1
        ADRL    x1, g_rc_kept
        add     x1, x1, x9, lsl #5
        bl      sha256_final
1:      ldp     x29, x30, [sp], #32
        ret

.endif

// rc_effort(w0 = thinking is on, 0 or 1) -> x0 = the reasoning effort in this model's prompt, its
// name in 8 bytes, 0: it has none (as the server's receipts, server/api.go). Leaf
        .global rc_effort
rc_effort:
        ADRL    x9, g_engine_info
        ldr     x10, [x9, #EI_TMPL]
        ADRL    x11, efforts
        cmp     x10, #KIND_GPTOSS               // medium
        b.eq    1f
        add     x11, x11, #8
        cmp     x10, #KIND_MUSE                 // xhigh
        b.eq    1f
        cmp     x10, #KIND_INKLING              // high
        b.eq    2f
        cmp     x10, #KIND_DEEPSEEK             // when it thinks: high
        b.eq    4f
        cmp     x10, #KIND_QWEN4                // high, or off
        b.eq    3f
        ldr     x10, [x9, #EI_THINK]
        and     x10, x10, #(8 | 16)
        cmp     x10, #8                         // Qwen3.8, when it thinks: xhigh
        ccmp    w0, #0, #4, eq
        b.ne    1f
        mov     x0, #0
        ret
2:      add     x11, x11, #8
1:      ldr     x0, [x11]
        ret
3:      cbnz    w0, 2b
        add     x11, x11, #16
        b       1b
4:      cbnz    w0, 2b
        mov     x0, #0
        ret

.if RECEIPTS
rc_write:
        ENTER   32                              // [sp, #96]: a digest
        mov     x19, x0
        mov     x20, x1
        ADRL    x21, g_gen
        ADRL    x22, g_engine_info
        ADRL    x23, g_cfg
        mov     x0, x21
        bl      rc_open
        S       s_input
        add     x0, x19, #RC_INPUT
        bl      rc_hex
        S       s_prompt
        add     x0, x19, #RC_PROMPT
        add     x1, sp, #96
        bl      sha256_final
        add     x0, sp, #96
        bl      rc_hex
        S       s_tokens
        ldr     x0, [x19, #RC_NPROMPT]
        bl      ob_u
        S       s_temp
        ldr     w0, [x21, #GR_TEMP]
        bl      ob_f32
        S       s_top_p
        ldr     w0, [x21, #GR_TOP_P]
        bl      ob_f32
        S       s_seed
        ldr     x24, [x21, #GR_SEED]            // signed, as the request gives it
        tbz     x24, #63, 1f
        mov     w0, #'-'
        bl      ob_c
        neg     x24, x24
1:      mov     x0, x24
        bl      ob_u
        S       s_max
        ldr     x0, [x21, #GR_MAX_TOKENS]
        bl      ob_u
        S       s_think
        ldr     x9, [x21, #GR_FLAGS]
        ADRL    x0, s_true
        ADRL    x10, s_false
        tst     x9, #GRF_THINK
        csel    x0, x0, x10, ne
        bl      ob_s
        ldr     x0, [x21, #GR_FLAGS]
        and     x0, x0, #GRF_THINK
        bl      rc_effort
        cbz     x0, 1f
        stp     x0, xzr, [sp, #96]
        S       s_effort
        add     x0, sp, #96
        bl      ob_s
        mov     w0, #'"'
        bl      ob_c
1:      ldr     w0, [x21, #GR_DAY]              // gpt-oss, Muse Glimmer: what the system message says
        cbz     w0, 2f
        add     x1, sp, #96
        bl      plat_date
        strb    wzr, [sp, #106]
        S       s_day
        add     x0, sp, #96
        bl      ob_s
        mov     w0, #'"'
        bl      ob_c
2:      S       s_context
        ldr     x0, [x22, #EI_CTX]
        bl      ob_u
        S       s_kv
        ldr     x0, [x22, #EI_EXACT]
        bl      known
        S       s_output
        add     x0, x19, #RC_OUTPUT
        add     x1, sp, #96
        bl      sha256_final
        add     x0, sp, #96
        bl      rc_hex
        S       s_tokens
        ldr     x0, [x19, #RC_NOUT]
        bl      ob_u
        ldr     x9, [x21, #GR_STOP]
        ADRL    x0, s_stop
        ADRL    x10, s_length
        cmp     x9, #GS_STOP
        csel    x0, x0, x10, eq
        ADRL    x10, s_calls
        cmp     x9, #GS_CALLS
        csel    x0, x10, x0, eq
        bl      ob_s
        add     x0, x19, #RC_TEXT
        add     x1, sp, #96
        bl      sha256_final
        add     x0, sp, #96
        bl      rc_hex
        LDG     x9, g_stop_len
        cbz     x9, 3f
        S       s_stop_text
        add     x0, x19, #RC_TEXT               // (its state is free now)
        bl      sha256_init
        add     x0, x19, #RC_TEXT
        LDG     x1, g_stop_text
        LDG     x2, g_stop_len
        bl      sha256_update
        add     x0, x19, #RC_TEXT
        add     x1, sp, #96
        bl      sha256_final
        add     x0, sp, #96
        bl      rc_hex
3:      LDG     x0, g_job                       // with tools: of the reasoning and of the calls
        bl      tools_sums
mov     w0, #'"'
        bl      ob_c
        mov     x0, x20
        bl      rc_close
        str     xzr, [x19, #RC_ON]
        LEAVE   32

rc_known:
        LDG     x9, g_rc_count
        mov     x10, #RC_KEPT
        cmp     x9, x10
        csel    x9, x9, x10, lo
        ADRL    x10, g_rc_kept
        ldp     x11, x12, [x0]
        ldp     x13, x14, [x0, #16]
        mov     x0, #0
1:      cbz     x9, 2f
        sub     x9, x9, #1
        ldp     x15, x16, [x10]
        ldp     x17, x1, [x10, #16]
        add     x10, x10, #32
        cmp     x15, x11
        ccmp    x16, x12, #0, eq
        ccmp    x17, x13, #0, eq
        ccmp    x1, x14, #0, eq
        b.ne    1b
        mov     x0, #1
2:      ret

// known(x0 = string or 0): as a JSON string, "unknown" when absent
known:  stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADRL    x9, s_unknown
        cmp     x0, #0
        csel    x19, x9, x0, eq
        mov     x0, x19
        bl      k_strlen
        mov     x1, x0
        mov     x0, x19
        bl      ob_json
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// rc_hex(x0 = 32 bytes): 64 hex digits. Leaf.
rc_hex: mov     x13, x30
        mov     x1, x0
        mov     x0, #64
        bl      ob_need
        mov     x0, x1
        mov     x1, x9
        ADRL    x9, hexd
        mov     x10, #32
1:      ldrb    w11, [x0], #1
        lsr     w12, w11, #4
        and     w11, w11, #15
        ldrb    w12, [x9, x12]
        ldrb    w11, [x9, x11]
        strb    w12, [x1], #1
        strb    w11, [x1], #1
        subs    x10, x10, #1
        b.ne    1b
        mov     x0, x1
        bl      ob_to
        ret     x13

.endif

        .section .rodata
        .balign 8
efforts:        .ascii "medium\0\0xhigh\0\0\0high\0\0\0\0off\0\0\0\0\0"
.if RECEIPTS
hexd:           .ascii "0123456789abcdef"
        .equ    S_RECEIPT_AT, 10                // s_model up to the {
s_model:        .asciz "\"receipt\":{\"spec\":\"replay-receipt/0\",\"model\":{\"name\":"
s_sha:          .asciz ",\"sha256\":"
s_engine:       .asciz ",\"engine\":{\"name\":\"tie\",\"version\":"
s_commit:       .asciz ",\"commit\":"
s_arith:        .ascii "},\"arithmetic\":\"tie-exact/"
        .include "exact_version.inc"            // server/exact.version, as .ascii (Makefile)
                .asciz "\",\"mode\":\"exact\""
s_input:        .asciz ",\"input\":{\"sha256\":\""
s_prompt:       .asciz "\"},\"prompt\":{\"sha256\":\""
s_tokens:       .asciz "\",\"tokens\":"
s_temp:         .asciz "},\"settings\":{\"temperature\":"
s_top_p:        .asciz ",\"top_p\":"
s_seed:         .asciz ",\"seed\":"
s_max:          .asciz ",\"max_tokens\":"
s_think:        .asciz ",\"thinking\":"
s_effort:       .asciz ",\"reasoning_effort\":\""
s_day:          .asciz ",\"prompt_date\":\""
s_context:      .asciz ",\"context\":"
s_kv:           .asciz ",\"kv\":"
s_output:       .asciz "},\"output\":{\"sha256\":\""
s_stop:         .asciz ",\"finish_reason\":\"stop\",\"text_sha256\":\""
s_length:       .asciz ",\"finish_reason\":\"length\",\"text_sha256\":\""
s_calls:        .asciz ",\"finish_reason\":\"tool_calls\",\"text_sha256\":\""
s_stop_text:    .asciz "\",\"stop_sha256\":\""
s_created:      .asciz "},\"created\":"
s_true:         .asciz "true"
s_false:        .asciz "false"
s_unknown:      .asciz "unknown"
s_m_mode:       .asciz "receipts need exact mode: start the image with engine_args=--exact in LLM.CFG"
s_m_model:      .asciz "this image has no checked fingerprint of its model file (model_sha256= and model_crc= in LLM.CFG, and MODEL.CRC)"

        .bss
        .balign 16
g_rc_kept:      .skip 32 * RC_KEPT
g_rc_sha:       .skip SHA_SIZE
g_rc_count:     .quad 0

// of the answer that is being written (bm.inc)
        .section pass, "aw", %nobits
        .balign 16
g_rc_at:        .quad 0                         // the receipt being written, from its {
.else
s_m_built:      .asciz "this image was built without receipts (make RECEIPTS=1)"
.endif
