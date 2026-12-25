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
//   rc_known(x0 = 32 bytes) -> x0 = 1: the SHA-256 of one of the last RC_KEPT
//                                     receipts written (nitro.s)
//
// The model's fingerprint is not worked out here: the image's LLM.CFG has it
// (model_sha256=) with the CRC of the model check file it was made with
// (model_crc=), and it counts only if that check file is the one on the volume
// and the model passed it at this start (verify.s).
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    RC_KEPT,        1024            // a power of two

        .text
        .global rc_unavailable, rc_begin, rc_prompt, rc_token, rc_text, rc_write, rc_known, plat_date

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

// plat_date(w0 = days since 1970, x1 = 10 bytes): YYYY-MM-DD. Leaf; clobbers x9-x15
        .type plat_date, %function
plat_date:
        mov     w9, #1970
1:      mov     w10, #365                       // the days of year w9
        tst     w9, #3
        b.ne    3f
        mov     w11, #100
        udiv    w12, w9, w11
        msub    w13, w12, w11, w9
        cbnz    w13, 2f
        tst     w12, #3
        b.ne    3f
2:      add     w10, w10, #1
3:      subs    w11, w0, w10
        b.lo    4f
        mov     w0, w11
        add     w9, w9, #1
        b       1b
4:      sub     w10, w10, #365 - 28             // February's
        mov     w12, #0                         // month - 1
        mov     w13, #0xAD5                     // 31 days: 0, 2, 4, 6, 7, 9, 11; else 30
5:      lsr     w14, w13, w12
        and     w14, w14, #1
        add     w14, w14, #30
        cmp     w12, #1
        csel    w14, w10, w14, eq
        subs    w11, w0, w14
        b.lo    6f
        mov     w0, w11
        add     w12, w12, #1
        b       5b
6:      mov     w10, #10
        add     w11, w0, #1                     // the day, then the month
        add     x13, x1, #8
        mov     w14, #'-'
        strb    w14, [x1, #4]
        strb    w14, [x1, #7]
        add     w12, w12, #1
        mov     w15, #2
7:      udiv    w14, w11, w10
        msub    w11, w14, w10, w11
        add     w14, w14, #'0'
        add     w11, w11, #'0'
        strb    w14, [x13]
        strb    w11, [x13, #1]
        sub     x13, x13, #3
        mov     w11, w12
        subs    w15, w15, #1
        b.ne    7b
        add     x13, x1, #3                     // the year
8:      udiv    w14, w9, w10
        msub    w11, w14, w10, w9
        add     w11, w11, #'0'
        strb    w11, [x13], #-1
        mov     w9, w14
        cbnz    w9, 8b
        ret
        .size plat_date, . - plat_date

rc_write:
        ENTER   32                              // [sp, #96]: a digest
        mov     x19, x0
        mov     x20, x1
        LDG     x25, g_ob
        add     x25, x25, #S_RECEIPT_AT         // the receipt itself, from { to }
        ADRL    x21, g_gen
        ADRL    x22, g_engine_info
        ADRL    x23, g_cfg
        S       s_model
        ldr     x0, [x22, #EI_NAME]
        bl      known
        S       s_sha
        ldr     x0, [x23, #CFG_MODEL_SHA]
        bl      known
        S       s_engine
        ldr     x0, [x23, #CFG_VERSION]
        bl      known
        S       s_commit
        ldr     x0, [x23, #CFG_COMMIT]
        bl      known
        S       s_arith
        add     x0, x19, #RC_INPUT
        bl      ob_hex
        S       s_prompt
        add     x0, x19, #RC_PROMPT
        add     x1, sp, #96
        bl      sha256_final
        add     x0, sp, #96
        bl      ob_hex
        S       s_tokens
        ldr     x0, [x19, #RC_NPROMPT]
        bl      ob_u
        S       s_temp
        ldr     w0, [x21, #GR_TEMP]
        bl      f32
        S       s_top_p
        ldr     w0, [x21, #GR_TOP_P]
        bl      f32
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
        ldr     x9, [x22, #EI_TMPL]
        cmp     x9, #22
        b.ne    1f
        S       s_effort_high                   // Inkling 2: the thinking effort of its system message
1:      ldr     w0, [x21, #GR_DAY]              // gpt-oss, Muse Glimmer: what the system message says
        cbz     w0, 2f
        add     x1, sp, #96
        bl      plat_date
        strb    wzr, [sp, #106]
        S       s_effort
        ldr     x9, [x22, #EI_TMPL]
        ADRL    x0, s_medium
        ADRL    x10, s_xhigh
        cmp     x9, #21
        csel    x0, x10, x0, eq
        bl      ob_s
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
        bl      ob_hex
        S       s_tokens
        ldr     x0, [x19, #RC_NOUT]
        bl      ob_u
        ldr     x9, [x21, #GR_STOP]
        ADRL    x0, s_stop
        ADRL    x10, s_length
        cmp     x9, #GS_STOP
        csel    x0, x0, x10, eq
        bl      ob_s
        add     x0, x19, #RC_TEXT
        add     x1, sp, #96
        bl      sha256_final
        add     x0, sp, #96
        bl      ob_hex
        S       s_created
        mov     x0, x20
        bl      ob_u
        mov     w0, #'}'
        bl      ob_c
        str     xzr, [x19, #RC_ON]
        ADRL    x0, g_rc_sha                    // its sha256, for evidence that names it
        bl      sha256_init
        ADRL    x0, g_rc_sha
        mov     x1, x25
        LDG     x2, g_ob
        sub     x2, x2, x25
        bl      sha256_update
        ADRL    x0, g_rc_sha
        LDG     x9, g_rc_count
        add     x10, x9, #1
        STG     x10, g_rc_count
        and     x9, x9, #RC_KEPT - 1
        ADRL    x1, g_rc_kept
        add     x1, x1, x9, lsl #5
        bl      sha256_final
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

// f32(w0 = float32 bits) at g_ob
f32:    stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDG     x1, g_ob
        bl      fmt_g32
        STG     x0, g_ob
        ldp     x29, x30, [sp], #16
        ret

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

// ob_hex(x0 = 32 bytes): 64 hex digits. Leaf.
ob_hex: LDG     x1, g_ob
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
        STG     x1, g_ob
        ret

        .section .rodata
hexd:           .ascii "0123456789abcdef"
        .equ    S_RECEIPT_AT, 10                // s_model up to the {
s_model:        .asciz "\"receipt\":{\"spec\":\"replay-receipt/0\",\"model\":{\"name\":"
s_sha:          .asciz ",\"sha256\":"
s_engine:       .asciz "},\"engine\":{\"name\":\"tie\",\"version\":"
s_commit:       .asciz ",\"commit\":"
s_arith:        .ascii "},\"arithmetic\":\"tie-exact/"
        .include "exact_version.inc"            // server/exact.version, as .ascii (Makefile)
                .asciz "\",\"mode\":\"exact\",\"input\":{\"sha256\":\""
s_prompt:       .asciz "\"},\"prompt\":{\"sha256\":\""
s_tokens:       .asciz "\",\"tokens\":"
s_temp:         .asciz "},\"settings\":{\"temperature\":"
s_top_p:        .asciz ",\"top_p\":"
s_seed:         .asciz ",\"seed\":"
s_max:          .asciz ",\"max_tokens\":"
s_think:        .asciz ",\"thinking\":"
s_effort:       .asciz ",\"reasoning_effort\":\""
s_effort_high:  .asciz ",\"reasoning_effort\":\"high\""
s_medium:       .asciz "medium"
s_xhigh:        .asciz "xhigh"
s_day:          .asciz "\",\"prompt_date\":\""
s_context:      .asciz ",\"context\":"
s_kv:           .asciz ",\"kv\":"
s_output:       .asciz "},\"output\":{\"sha256\":\""
s_stop:         .asciz ",\"finish_reason\":\"stop\",\"text_sha256\":\""
s_length:       .asciz ",\"finish_reason\":\"length\",\"text_sha256\":\""
s_created:      .asciz "\"},\"created\":"
s_true:         .asciz "true"
s_false:        .asciz "false"
s_unknown:      .asciz "unknown"
s_m_mode:       .asciz "receipts need exact mode: start the image with engine=--exact in LLM.CFG"
s_m_model:      .asciz "this image has no checked fingerprint of its model file (model_sha256= and model_crc= in LLM.CFG, and MODEL.CRC)"

        .bss
        .balign 16
g_rc_kept:      .skip 32 * RC_KEPT
g_rc_sha:       .skip SHA_SIZE
g_rc_count:     .quad 0
