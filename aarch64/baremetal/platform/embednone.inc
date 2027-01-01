// embednone.inc -- in place of embed.inc in an image without embeddings and reranking (EMBEDDINGS=0): POST /v1/embeddings and
// POST /v1/rerank are refused with a line that says so.  x86/baremetal/platform/embednone.inc is the same.
        .global api_vec, vec_done, vec_finalize

// api_vec(x0 = tcb)
        .type api_vec, %function
api_vec:
        STG     x0, g_vtcb
        mov     w0, #404
        ADRL    x1, s_t_invalid
        ADRL    x2, s_none_code
        mov     x3, #0
        ADRL    x4, s_none
        b       vec_fail
        .size api_vec, . - api_vec

// vec_done(x0 = job) -> x0 = 0: a decision has one frame
        .type vec_done, %function
vec_done:
        mov     x0, #0
        ret
        .size vec_done, . - vec_done

        .type vec_finalize, %function
vec_finalize:
        b       decide_finalize
        .size vec_finalize, . - vec_finalize

        .section .rodata
s_none_code:    .asciz "not_supported"
s_none:         .asciz "this server was built without embeddings (make EMBEDDINGS=1)"
        .text

