// decidenone.inc -- in place of what decide.s has in an image without decide (DECIDE=0): POST /v1/decide is refused with a line
// that says so.  x86/baremetal/platform/decidenone.inc is the same.
        .text
        .global api_decide, decide_finalize, store_over

// store_over(x0 = tcb): the request is over: the first of the inputs that embeddings or rerank had, whose number was in the job
store_over:
        str     x30, [sp, #-16]!
        bl      conn_in
        mov     w1, #OVER
        mov     x2, #256
        bl      k_memset
        ldr     x30, [sp], #16
        ret

// api_decide(x0 = tcb)
        .type api_decide, %function
api_decide:
        STG     x0, g_vtcb
        mov     w0, #404
        ADRL    x1, s_t_invalid
        ADRL    x2, s_none_code
        mov     x3, #0
        ADRL    x4, s_none
        b       vec_fail
        .size api_decide, . - api_decide

        .type decide_finalize, %function
decide_finalize:                                // (no job is ever one of its)
        ret
        .size decide_finalize, . - decide_finalize

        .section .rodata
s_none_code:    .asciz "not_supported"
s_none:         .asciz "this server was built without decide (make DECIDE=1)"
