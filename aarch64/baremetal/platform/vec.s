// ============================================================================
// vec.s -- the requests that ask for a model's numbers and not for text: a store for each connection, the message of an error, the
// pieces of an engine's frame.  embed.inc has /v1/embeddings and /v1/rerank, decide.s /v1/decide.
// ============================================================================

        .arch   armv8.2-a
        .set    REQ_MACROS, 1
        .include "bm.inc"

        .equ    VIN_MAX,        2048            // inputs of one request (embeddings), as server/
        .equ    VIN_SZ,         24              // per input: text, length, id count | 1 << 63
        .if     EMBEDDINGS + DECIDE
        .equ    VIN_CONN,       VIN_MAX * VIN_SZ
        .else
        .equ    VIN_CONN,       256             // (store_over)
        .endif
        .equ    J_VKIND,        352
        .equ    SEG_TEXT,       2
        .equ    W_MAXPAY,       1048576         // limits of one frame (server/protocol.go)
        .equ    W_MAXMARK,      1024
        .equ    SEG_GROUP,      4
        .equ    SEG_CAND,       5
        .set    EM_PART, 1
        .include "embed.inc"

        .text
        .global vec_path
        .global conn_in, m_reset, m_s, m_n, m_end, vec_fail, json_room, model_json // for decide.s
        .global seg_mark, seg_text_open, put_bytes, g_vtcb

// vec_path(x0 = job) -> x0 = its path, for the console line (api.s job_enter)
vec_path:
        ldr     x9, [x0, #J_VKIND]
        ADRL    x0, s_path_emb
        cmp     x9, #1
        b.eq    1f
        ADRL    x0, s_path_rr
        cmp     x9, #VK_DECIDE
        b.ne    1f
        ADRL    x0, s_path_decide
1:      ret

// conn_in(x0 = tcb) -> x0 = its VIN_CONN bytes of what a request lists (decide.s: its store). Leaf
conn_in:
        ADRL    x9, g_tcbs
        sub     x9, x0, x9
        lsr     x9, x9, #7                      // T_SIZE 128
        ADRL    x10, g_vin
        mov     x11, #VIN_CONN
        madd    x0, x9, x11, x10
        ret

// ---- the error message builder ---------------------------------------------
// m_reset; m_s(x0 = string); m_n(x0 = signed number); m_end -> x0 = message.
// Leaves; clobber x9-x13.
m_reset:
        ADRL    x9, g_vmsg
        ADRL    x10, g_vmsg_p
        str     x9, [x10]
        ret
m_s:    ADRL    x10, g_vmsg_p
        ldr     x9, [x10]
1:      ldrb    w11, [x0], #1
        cbz     w11, 2f
        strb    w11, [x9], #1
        b       1b
2:      str     x9, [x10]
        ret
m_n:    ADRL    x10, g_vmsg_p
        ldr     x9, [x10]
        tbz     x0, #63, 1f
        mov     w11, #'-'
        strb    w11, [x9], #1
        neg     x0, x0
1:      sub     sp, sp, #32
        add     x12, sp, #32
        mov     x11, #10
2:      udiv    x13, x0, x11
        msub    x0, x13, x11, x0
        add     w0, w0, #'0'
        strb    w0, [x12, #-1]!
        mov     x0, x13
        cbnz    x0, 2b
        add     x13, sp, #32
3:      cmp     x12, x13
        b.hs    4f
        ldrb    w11, [x12], #1
        strb    w11, [x9], #1
        b       3b
4:      add     sp, sp, #32
        str     x9, [x10]
        ret
m_end:  ADRL    x10, g_vmsg_p
        ldr     x9, [x10]
        strb    wzr, [x9]
        ADRL    x0, g_vmsg
        ret

        .set    EM_PART, 2
        .include "embed.inc"

// vec_fail(w0 = status, x1 = type, x2 = code, x3 = param, x4 = message): the
// error answer ("" or 0 param: null)
vec_fail:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x20, x21, [sp, #16]
        stp     x22, x23, [sp, #32]
        stp     x24, x19, [sp, #48]
        ADRL    x9, g_vtcb                      // http_reply sends to x19's connection
        ldr     x19, [x9]
        mov     w20, w0
        mov     x21, x1
        mov     x22, x2
        mov     x23, x3
        mov     x24, x4
        cbz     x23, 1f
        ldrb    w9, [x23]
        cmp     w9, #0
        csel    x23, xzr, x23, eq
1:      bl      ob_reset
        mov     w0, w20
        mov     x1, x21
        mov     x2, x22
        mov     x3, x23
        mov     x4, x24
        bl      http_error
        ldp     x20, x21, [sp, #16]
        ldp     x22, x23, [sp, #32]
        ldp     x24, x19, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret

        .set    EM_PART, 3
        .include "embed.inc"
// seg_mark(w0 = kind): GROUP, CAND or MARK (no data)
seg_mark:
        stp     w0, wzr, [x20], #8
        ret
// seg_text_open(x0 = length): a TEXT segment's head; then the bytes, put_bytes
seg_text_open:
        mov     w9, #SEG_TEXT
        stp     w9, w0, [x20], #8
        ret
// put_bytes(x0 = bytes, x1 = length)
put_bytes:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x2, x1
        mov     x1, x0
        mov     x0, x20
        add     x20, x20, x2
        bl      k_memcpy
        ldp     x29, x30, [sp], #16
        ret
        .set    EM_PART, 4
        .include "embed.inc"

// json_room(x0 = bytes, x1 = length) -> x9 = at least the bytes that ob_json
// makes of them (six for a control character and < > &, two for a quote, a
// backslash and each byte of U+2028). Leaf; x0, x1 as they were; x10-x12.
json_room:
        mov     x9, #2
        mov     x10, #0
1:      cmp     x10, x1
        b.hs    9f
        ldrb    w11, [x0, x10]
        add     x10, x10, #1
        mov     x12, #6
        cmp     w11, #0x20
        b.lo    2f
        cmp     w11, #'&'
        b.eq    2f
        cmp     w11, #'<'
        b.eq    2f
        cmp     w11, #'>'
        b.eq    2f
        mov     x12, #2
        cmp     w11, #'"'
        b.eq    2f
        cmp     w11, #'\\'
        b.eq    2f
        mov     x12, #4
        cmp     w11, #0xE2
        b.eq    2f
        mov     x12, #1
2:      add     x9, x9, x12
        b       1b
9:      ret

// model_json: the served model's name as a JSON string, at g_ob
model_json:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADRL    x9, g_engine_info
        ldr     x19, [x9, #EI_NAME]
        mov     x0, x19
        bl      k_strlen
        mov     x1, x0
        mov     x0, x19
        bl      ob_json
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

        .set    EM_PART, 5
        .include "embed.inc"

        .section .rodata
s_path_emb:     .asciz "/v1/embeddings"
s_path_rr:      .asciz "/v1/rerank"
s_path_decide:  .asciz "/v1/decide"
        .set    EM_PART, 6
        .include "embed.inc"

        .bss
        .balign 16
g_vin:          .skip TCP_MAX_CONN * VIN_CONN

// of the request that is being read (bm.inc)
        .section request, "aw", %nobits
        .balign 16
        .set    EM_PART, 7
        .include "embed.inc"
g_vmsg_p:       .quad 0
        .balign 8
g_vtcb:         .quad 0                         // the connection of the request being read
        .balign 8
g_vmsg:         .skip 1536                      // (the names of all steering files: steer.s)
