// ============================================================================
// rest.s -- the rest of an answer that is larger than a connection's send buffer:
// evidence (GET /v1/attestation) has the build manifest in it. The main loop hands
// it to TCP as the client takes it, so that nobody waits for a client that doesn't read.
// One such answer at a time. Its buffer is the one it was written in: the answer
// writers (http.s, g_resp) go on in a second one of the same size.
// ============================================================================

        .include "bm.inc"
.if ATTESTATION
        .equ    REST_NS,        10000000000     // a client has this long to take it all
        .equ    REST_OTHERS_NS, 1000000000      // and one without the token so long, when somebody with it asks

        .text
        .global rest_init, rest_keep, rest_wait, rest_turn, g_rest_tcb

// rest_init(): the second buffer. Without room for it an answer goes out as before, and all wait
        .type rest_init, %function
rest_init:
        stp     x29, x30, [sp, #-16]!
        mov     x0, #OUT_SIZE
        bl      plat_alloc
        STG     x0, g_rest_buf
        ldp     x29, x30, [sp], #16
        ret
        .size rest_init, . - rest_init

// rest_keep(x0 = connection, x1 = the rest of its answer, in g_resp, x2 = bytes, x3 = 1: a client without the
// token) -> x0 = 1: rest_turn sends it and closes the connection; 0: there is no buffer free
        .type rest_keep, %function
rest_keep:
        LDG     x9, g_rest_tcb
        LDG     x10, g_rest_buf
        cbnz    x9, 1f
        cbz     x10, 1f
        stp     x29, x30, [sp, #-16]!
        LDG     x9, g_resp
        STG     x10, g_resp
        STG     x9, g_rest_buf
        STG     x0, g_rest_tcb
        STG     x1, g_rest_at
        add     x2, x2, x1
        STG     x2, g_rest_end
        STG     x3, g_rest_stranger
        CLIENT_NS
        STG     x0, g_rest_since
        mov     x0, #1
        ldp     x29, x30, [sp], #16
        ret
1:      mov     x0, #0
        ret
        .size rest_keep, . - rest_keep

// rest_wait(x0 = 1: a client without the token) -> x0 = 1: another's answer is still on its way, so no large one may
// be made now. Whoever has the token waits REST_OTHERS_NS at the most for a client without it
        .type rest_wait, %function
rest_wait:
        LDG     x9, g_rest_tcb
        cbz     x9, 2f
        cbnz    x0, 1f
        LDG     x9, g_rest_stranger
        cbz     x9, 1f
        stp     x29, x30, [sp, #-16]!
        CLIENT_NS
        LDG     x9, g_rest_since
        sub     x0, x0, x9
        ldr     x9, =REST_OTHERS_NS
        cmp     x0, x9
        b.lo    3f
        bl      rest_cut
        ldp     x29, x30, [sp], #16
2:      mov     x0, #0
        ret
3:      ldp     x29, x30, [sp], #16
1:      mov     x0, #1
        ret
        .size rest_wait, . - rest_wait

// rest_cut(): the client has had its time
rest_cut:
        NSTAT   NS_TCP_GIVEN_UP
        mov     w9, #WHY_UNREAD
        STG     w9, g_tcp_why
        LDG     x0, g_rest_tcb
        STG     xzr, g_rest_tcb
        b       tcp_abort

// rest_turn(): what the send buffer has room for
        .type rest_turn, %function
rest_turn:
        LDG     x0, g_rest_tcb
        cbz     x0, 3f
        stp     x29, x30, [sp, #-16]!
        ldr     w9, [x0, #T_FLAGS]
        tbnz    w9, #4, 1f                      // TF_DEAD
        LDG     x1, g_rest_at
        LDG     x2, g_rest_end
        sub     x2, x2, x1
        bl      tcp_write
        LDG     x9, g_rest_at
        add     x9, x9, x0
        STG     x9, g_rest_at
        LDG     x10, g_rest_end
        cmp     x9, x10
        b.hs    1f
        CLIENT_NS
        LDG     x9, g_rest_since
        sub     x0, x0, x9
        ldr     x9, =REST_NS
        cmp     x0, x9
        b.lo    2f
        ldp     x29, x30, [sp], #16
        b       rest_cut
1:      LDG     x0, g_rest_tcb
        STG     xzr, g_rest_tcb
        ldp     x29, x30, [sp], #16
        b       tcp_close
2:      ldp     x29, x30, [sp], #16
3:      ret
        .size rest_turn, . - rest_turn
        .ltorg

        .bss
        .balign 8
g_rest_tcb:     .quad 0                         // whose answer, or 0
g_rest_at:      .quad 0
g_rest_end:     .quad 0
g_rest_since:   .quad 0                         // ns
g_rest_stranger: .quad 0                        // 1: it has no token
g_rest_buf:     .quad 0                         // the buffer that g_resp isn't
.endif
