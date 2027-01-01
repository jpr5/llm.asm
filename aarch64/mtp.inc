// ============================================================================
// mtp.inc -- the model's own guessing layer (qwen35, qwen35moe files with
// nextn_predict_layers 1), included by transformer.s.  shared/mtp.inc is the same
// for x86-64, and says what it does and what its functions are for:
//   mtp_ready() -> x0; mtp_new(); mtp_saw(x0 output, w1 token); mtp_room();
//   mtp_catch(); mtp_guess(x0 u32 *out, w1 i) -> w0 how sure; mtp_wipe()
// The layer's row is the one behind the trunk's in CTX_LAYER_TAB (gguf.s gg_mtp_is):
// LT_NX_* say where its own tensors are.  shared/limits.inc has its numbers (MTP_*).
// ============================================================================
        .global mtp_ready
        .global mtp_new
        .global mtp_saw
        .global mtp_room
        .global mtp_catch
        .global mtp_guess
        .global mtp_wipe
        .global mtp_out
        .global mtp_wait
        .global mtp_use
        .global mtp_few
        .global mtp_on
        .global mtp_at
        .equ    MTP_TEXTS, 16                   // slots at most

        .bss
        .balign 8
g_mtp_run: .skip 8                              // 1: transformer_forward runs the guessing layer (2, Qwen4's: for its keys and values alone)
mtp_out: .skip  8                               // the newest output of the model, normed: where it was left
mtp_kvb: .skip  8                               // bytes of a text's keys, or of its values
mtp_slot: .skip 8                               // whose record is at hand
mtp_w:  .skip   8                               // values of an output: dim, or Qwen4's streams (q4_mtp.inc)
        .balign 16
mtp_rec:                                        // ---- a text's record
mtp_bad: .skip  8                               // 1: there was no room
mtp_on: .skip   8                               // 1: the layer goes along with the text
mtp_at: .skip   8                               // the text's position up to which the layer has all of its outputs
mtp_h:  .skip   8                               // [MTP_WAIT][mtp_w] the outputs that wait (0: no memory yet)
mtp_eh: .skip   8                               // [2 * dim] an input's two halves
mtp_lg: .skip   8                               // [MTP_FIRST] scores
mtp_kv: .skip   8                               // its keys, then its values, as large as one layer's of the context
mtp_n:  .skip   8                               // positions that it has read
mtp_most: .skip 8                               // and the most since they were cleared
mtp_wait: .skip 8                               // outputs that wait
mtp_t:  .skip   4 * MTP_WAIT                    // their tokens
        .balign 16
mtp_rec_end:
        .equ    MTP_REC, mtp_rec_end - mtp_rec
mtp_recs: .skip MTP_TEXTS * MTP_REC             // by slot: the records that aren't at hand
        .text

// mtp_use(x0 slot): what follows is about this slot's text: its record is at hand.  Leaf (x9 .. x13, v0)
        .type mtp_use, %function
mtp_use:
        ADDR    x9, mtp_slot
        ldr     x10, [x9]
        cmp     x10, x0
        b.eq    3f
        str     x0, [x9]
        ADDR    x11, mtp_recs
        mov     x12, #MTP_REC
        madd    x10, x10, x12, x11
        madd    x11, x0, x12, x11
        ADDR    x9, mtp_rec
        mov     x13, #0
1:
        ldr     q0, [x9, x13]
        str     q0, [x10, x13]
        ldr     q0, [x11, x13]
        str     q0, [x9, x13]
        add     x13, x13, #16
        cmp     x13, x12
        b.lo    1b
3:      ret
        .size mtp_use, . - mtp_use

        .type mtp_ready, %function
mtp_ready:
        ADDR    x9, g_gg_mtp
        ldr     x0, [x9]
        cbz     x0, 9f
        ADDR    x9, mtp_h
        ldr     x9, [x9]
        cbnz    x9, 9f
        ADDR    x9, mtp_bad
        ldr     x9, [x9]
        cbz     x9, 1f
        mov     x0, #0
9:      ret
1:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADDR    x19, g_ctx
        mov     x10, #1
        ADDR    x9, mtp_bad
        str     x10, [x9]
        ldr     x20, [x19, #CTX_MAX_SEQ]
        ldr     x9, [x19, #CTX_KV_DIM]
        mul     x20, x20, x9
        lsl     x20, x20, #2
        KVHALF  x20, x9
        ADDR    x9, mtp_kvb
        str     x20, [x9]
        lsl     x0, x20, #1
        bl      sys_mmap_anon
        tbnz    x0, #63, 2f
        ADDR    x9, mtp_kv
        str     x0, [x9]
        ldr     x20, [x19, #CTX_DIM]
        ADDR    x9, g_q4_on
        ldr     x9, [x9]
        mov     x10, #1
        cbz     x9, 4f
        ADDR    x9, g_q4k
        ldr     x10, [x9, #(Q4K_HC * 8)]
4:
        mul     x10, x10, x20
        ADDR    x9, mtp_w
        str     x10, [x9]
        mov     x0, #(MTP_WAIT * 4)
        mul     x0, x0, x10
        add     x0, x0, x20, lsl #3
        add     x0, x0, #(MTP_FIRST * 4)
        bl      sys_mmap_anon
        tbnz    x0, #63, 2f
        ADDR    x9, mtp_h
        str     x0, [x9]
        ADDR    x9, mtp_w
        ldr     x9, [x9]
        add     x0, x0, x9, lsl #7
        .if     MTP_WAIT != 32
        .error  "MTP_WAIT"
        .endif
        ADDR    x9, mtp_eh
        str     x0, [x9]
        add     x0, x0, x20, lsl #3
        ADDR    x9, mtp_lg
        str     x0, [x9]
        ADDR    x9, mtp_bad
        str     xzr, [x9]
        mov     x0, #1
        b       3f
2:
        mov     x0, #0
3:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size mtp_ready, . - mtp_ready

        .type mtp_room, %function
mtp_room:
        mov     x0, #(MTP_WAIT - MTP_PASS)
        b       mtp_keep
        .size mtp_room, . - mtp_room

// the same where several requests write: only so many as it reads with the guess (shared/mtp.inc says why)
        .type mtp_few, %function
mtp_few:
        mov     x0, #MTP_LATE
        b       mtp_keep
        .size mtp_few, . - mtp_few

// mtp_keep(x0 n): of the outputs that wait the newest n stay.  Leaf
        .type mtp_keep, %function
mtp_keep:
        ADDR    x9, mtp_wait
        ldr     x10, [x9]
        subs    x10, x10, x0
        b.ls    3f
        str     x0, [x9]
        ADDR    x9, mtp_t                       // (they go to the front, to lower places)
        add     x11, x9, x10, lsl #2
        mov     x12, x0
1:
        ldr     w13, [x11], #4
        str     w13, [x9], #4
        subs    x12, x12, #1
        b.ne    1b
        ADDR    x9, mtp_w
        ldr     x12, [x9]
        ADDR    x9, mtp_h
        ldr     x9, [x9]
        mul     x10, x10, x12
        add     x11, x9, x10, lsl #2
        mul     x12, x12, x0
2:
        ldp     q0, q1, [x11], #32
        stp     q0, q1, [x9], #32
        subs    x12, x12, #8
        b.ne    2b
3:      ret
        .size mtp_keep, . - mtp_keep

        .type mtp_catch, %function
mtp_catch:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        bl      mtp_fits
        mov     x19, #0
1:
        ADDR    x9, mtp_wait
        ldr     x9, [x9]
        sub     x9, x9, #MTP_LATE
        cmp     x19, x9
        b.ge    2f
        mov     x0, x19
        add     x19, x19, #1
        mov     x3, #0
        bl      mtp_read
        b       1b
2:
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        mov     x0, #MTP_LATE
        b       mtp_keep
        .size mtp_catch, . - mtp_catch

// mtp_fits(): no more places than the context has: it begins anew.  Leaf
        .type mtp_fits, %function
mtp_fits:
        ADDR    x9, mtp_n
        ldr     x10, [x9]
        add     x10, x10, #(MTP_WAIT + 16)
        ADDR    x11, g_ctx
        ldr     x11, [x11, #CTX_MAX_SEQ]
        cmp     x10, x11
        b.ls    1f
        str     xzr, [x9]
1:      ret
        .size mtp_fits, . - mtp_fits

// mtp_read(x0 which of the outputs that wait, x3 as mtp_run): at the next place
        .type mtp_read, %function
mtp_read:
        ADDR    x9, mtp_t
        ldr     w1, [x9, x0, lsl #2]
        ADDR    x9, mtp_w
        ldr     x9, [x9]
        mul     x9, x9, x0
        ADDR    x0, mtp_h
        ldr     x0, [x0]
        add     x0, x0, x9, lsl #2
        ADDR    x9, mtp_n
        ldr     x2, [x9]
        add     x10, x2, #1
        str     x10, [x9]
        b       mtp_run
        .size mtp_read, . - mtp_read

        .type mtp_new, %function
mtp_new:
        ADDR    x9, mtp_n
        str     xzr, [x9]
        ADDR    x9, mtp_wait
        str     xzr, [x9]
        ret
        .size mtp_new, . - mtp_new

// Leaf (x0, x9 .. x12, v0, v1)
        .type mtp_saw, %function
mtp_saw:
        ADDR    x9, mtp_wait
        ldr     x10, [x9]
        cmp     x10, #MTP_WAIT
        b.hs    2f                              // (mtp_room wasn't asked)
        add     x11, x10, #1
        str     x11, [x9]
        ADDR    x9, mtp_t
        str     w1, [x9, x10, lsl #2]
        ADDR    x9, mtp_w
        ldr     x11, [x9]                       // (a multiple of 32)
        ADDR    x9, mtp_h
        ldr     x9, [x9]
        mul     x12, x10, x11
        add     x9, x9, x12, lsl #2
1:
        ldp     q0, q1, [x0], #32
        stp     q0, q1, [x9], #32
        subs    x11, x11, #8
        b.ne    1b
2:      ret
        .size mtp_saw, . - mtp_saw

// mtp_norm(x0 to, x1 from, x2 which: LT_NX_EN, LT_NX_HN, LT_NX_SN)
        .type mtp_norm, %function
mtp_norm:
        ADDR    x9, g_ctx
        ldr     x10, [x9, #CTX_LAYER_TAB]
        ldr     x11, [x9, #CTX_N_LAYERS]
        mov     x12, #LT_STRIDE
        madd    x10, x11, x12, x10
        ldr     x2, [x10, x2]
        ldr     x3, [x9, #CTX_DIM]
        ldr     s0, [x9, #CTX_RMS_EPS]
        b       rmsnorm_avx2
        .size mtp_norm, . - mtp_norm

// mtp_run(x0 output, w1 token, x2 place, x3 1: on to the layer's output, 0: its keys and values alone) -> x0 = that output,
// not normed (buf_x; Qwen4: its streams)
        .type mtp_run, %function
mtp_run:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        ADDR    x19, g_ctx
        mov     x21, x0
        mov     x22, x2
        mov     x23, x3
        mov     w0, w1
        bl      tfb_embed
        ADDR    x20, mtp_eh
        ldr     x20, [x20]
        mov     x0, x20
        ldr     x1, [x19, #CTX_BUF_X]
        mov     x2, #LT_NX_EN
        bl      mtp_norm
        ADDR    x9, g_q4_on
        ldr     x9, [x9]
        cbz     x9, 4f
        mov     x0, x21
        bl      q4_mtp_in
        b       5f
4:
        ldr     x9, [x19, #CTX_DIM]
        add     x0, x20, x9, lsl #2
        mov     x1, x21
        mov     x2, #LT_NX_HN
        bl      mtp_norm
        ldr     x9, [x19, #CTX_LAYER_TAB]
        ldr     x10, [x19, #CTX_N_LAYERS]
        mov     x11, #LT_STRIDE
        madd    x21, x10, x11, x9
        ldrb    w0, [x21, #LT_NX_WT]
        bl      matmul_set_wq4
        ldr     x0, [x21, #LT_NX_EH]
        mov     x1, x20
        ldr     x2, [x19, #CTX_BUF_X]
        ldr     x3, [x19, #CTX_DIM]
        lsl     x4, x3, #1
        bl      tp_matmul_q8_0
5:      // the layer, on its own keys and values
        ldr     x9, [x19, #CTX_BUF_K_CACHE]
        ldr     x10, [x19, #CTX_BUF_V_CACHE]
        stp     x9, x10, [sp, #64]
        ADDR    x9, mtp_kv
        ldr     x9, [x9]
        ADDR    x10, mtp_kvb
        ldr     x10, [x10]
        add     x10, x9, x10
        str     x9, [x19, #CTX_BUF_K_CACHE]
        str     x10, [x19, #CTX_BUF_V_CACHE]
.if STEERING
        ADDR    x9, g_steer_cur                 // (its table has the trunk's layers)
        ldr     x10, [x9]
        str     x10, [sp, #80]
        str     xzr, [x9]
.endif
        ADDR    x9, g_q4_on
        ldr     x9, [x9]
        mov     x10, #MTP_KV_ONLY
        cmp     x9, #0
        sub     x10, x10, x23
        csinc   x10, x10, xzr, ne               // (1 but for Qwen4)
        ADDR    x9, g_mtp_run
        str     x10, [x9]
        mov     x0, #0
        mov     x1, x22
        mov     x2, x23
        bl      transformer_forward
        ADDR    x9, g_mtp_run
        str     xzr, [x9]
.if STEERING
        ldr     x10, [sp, #80]
        ADDR    x9, g_steer_cur
        str     x10, [x9]
.endif
        ldp     x9, x10, [sp, #64]
        str     x9, [x19, #CTX_BUF_K_CACHE]
        str     x10, [x19, #CTX_BUF_V_CACHE]
        ADDR    x9, mtp_most
        ldr     x10, [x9]
        add     x11, x22, #1
        cmp     x11, x10
        csel    x10, x11, x10, hi
        str     x10, [x9]
        ldr     x0, [x19, #CTX_BUF_X]
        ADDR    x9, g_q4_on
        ldr     x9, [x9]
        cbz     x9, 6f
        ADDR    x9, q4_buf
        ldr     x0, [x9, #(Q4B_RES * 8)]
6:
        ldr     x23, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .size mtp_run, . - mtp_run

        .type mtp_guess, %function
mtp_guess:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        ADDR    x19, g_ctx
        add     x20, x0, w1, uxtw #2
        mov     w22, w1
        ADDR    x23, mtp_n
        ADDR    x24, mtp_h
        cbnz    w1, 3f
        bl      mtp_fits
2:                                              // first the outputs that wait
        mov     x0, x22
        add     x22, x22, #1
        ADDR    x9, mtp_wait
        ldr     x9, [x9]
        cmp     x22, x9
        cset    x21, hs
        mov     x3, x21
        bl      mtp_read
        cbz     x21, 2b
        ADDR    x9, mtp_wait
        str     xzr, [x9]
        ldr     x24, [x24]
        b       4f
3:                                              // from the guess before: at a place that is written again
        ldr     x24, [x24]
        mov     x0, x24
        ldur    w1, [x20, #-4]
        ldr     x2, [x23]
        add     x2, x2, w22, uxtw
        sub     x2, x2, #1
        mov     x3, #1
        bl      mtp_run
4:                                              // x0 = the layer's output for the newest token: normed in mtp_h's first row,
        mov     x1, x0                          // where the next guess takes it from
        mov     x0, x24
        mov     x25, x24                        // (what the scores are made of)
        ADDR    x9, g_q4_on
        ldr     x9, [x9]
        cbz     x9, 6f
        bl      q4_mtp_mix                      // (Qwen4: the streams as they are, and in mtp_eh what its mixer makes of them)
        ADDR    x9, mtp_eh
        ldr     x25, [x9]
        b       7f
6:
        mov     x2, #LT_NX_SN
        bl      mtp_norm
7:
        ldr     w0, [x19, #CTX_Q4_EMBED]
        bl      lm_set_wq4
        ldr     x0, [x19, #CTX_LM_PTR]
        cbnz    x0, 5f
        ldr     x0, [x19, #CTX_EMB_PTR]
5:
        mov     x1, x25
        ldr     x25, [x19, #CTX_SAMPLE_N]
        mov     x9, #MTP_FIRST
        cmp     x25, x9
        csel    x25, x25, x9, lo
        ADDR    x2, mtp_lg
        ldr     x2, [x2]
        mov     x3, x25
        ldr     x4, [x19, #CTX_DIM]
        bl      tp_matmul_q8_0
        ADDR    x0, mtp_lg
        ldr     x0, [x0]
        mov     x1, x25
        bl      argmax_f32
        str     w0, [x20]
        mov     w2, w0
        ADDR    x0, mtp_lg
        ldr     x0, [x0]
        mov     x1, x25
        bl      mtp_sure
        ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size mtp_guess, . - mtp_guess

// mtp_sure(x0 scores, x1 n, w2 the best one) -> w0 = its probability of 65536 (65535 at most), as shared/mtp.inc's: 1 / the sum
// of e^(score - best), e^x as the bits of a float whose exponent and first bits are x / ln 2.  Leaf; v0..v5, v16, v17
        .type mtp_sure, %function
mtp_sure:
        ldr     s0, [x0, w2, uxtw #2]
        dup     v0.4s, v0.s[0]
        ldr     w9, =0x4B38AA3B                 // 2^23 / ln 2
        dup     v1.4s, w9
        ldr     w9, =0x4E7DE9A3                 // 127 x 2^23, less what makes the error as often too much as too little
        dup     v2.4s, w9
        ldr     w9, =0xC2700000                 // -60
        dup     v3.4s, w9
        movi    v16.16b, #0
        movi    v17.16b, #0
        lsr     x1, x1, #3
        cbz     x1, 2f
1:
        ldp     q4, q5, [x0], #32
        fsub    v4.4s, v4.4s, v0.4s
        fsub    v5.4s, v5.4s, v0.4s
        fmax    v4.4s, v4.4s, v3.4s
        fmax    v5.4s, v5.4s, v3.4s
        fmul    v4.4s, v4.4s, v1.4s
        fmul    v5.4s, v5.4s, v1.4s
        fadd    v4.4s, v4.4s, v2.4s
        fadd    v5.4s, v5.4s, v2.4s
        fcvtns  v4.4s, v4.4s
        fcvtns  v5.4s, v5.4s
        fadd    v16.4s, v16.4s, v4.4s
        fadd    v17.4s, v17.4s, v5.4s
        subs    x1, x1, #1
        b.ne    1b
        fadd    v16.4s, v16.4s, v17.4s
        faddp   v16.4s, v16.4s, v16.4s
        faddp   s16, v16.2s
        ldr     w9, =0x47800000                 // 65536
        fmov    s17, w9
        fdiv    s16, s17, s16
        fcvtzu  w0, s16
        mov     w9, #65535
        cmp     w0, w9
        csel    w0, w0, w9, lo
        ret
2:      mov     w0, #65535
        ret
        .size mtp_sure, . - mtp_sure

// what a request left: the keys and values that were written, the outputs, the inputs and the scores.  Leaf
        .type mtp_wipe, %function
mtp_wipe:
        ADDR    x9, mtp_h
        ldr     x9, [x9]
        cbz     x9, mtp_new
        ADDR    x10, g_ctx
        ADDR    x11, mtp_w
        ldr     x11, [x11]
        ldr     x12, [x10, #CTX_DIM]
        lsl     x11, x11, #7
        add     x11, x11, x12, lsl #3
        mov     x12, #(MTP_FIRST * 4)
        add     x11, x11, x12
        movi    v0.2d, #0
1:
        stp     q0, q0, [x9], #32
        subs    x11, x11, #32
        b.ne    1b
        ldr     x12, [x10, #CTX_HEAD_DIM]       // a head's keys, then its values: rows of so many bytes
        lsl     x12, x12, #2
        KVHALF  x12, x9
        ldr     x13, [x10, #CTX_MAX_SEQ]
        mul     x13, x13, x12                   // from one head to the next
        ADDR    x9, mtp_most
        ldr     x14, [x9]
        str     xzr, [x9]
        mul     x14, x14, x12
        ldr     x15, [x10, #CTX_N_KV_HEADS]
        lsl     x15, x15, #1
        ADDR    x9, mtp_kv
        ldr     x9, [x9]
2:
        mov     x10, #0
3:
        cmp     x10, x14
        b.hs    4f
        str     wzr, [x9, x10]
        add     x10, x10, #4
        b       3b
4:
        add     x9, x9, x13
        subs    x15, x15, #1
        b.ne    2b
        ADDR    x9, mtp_t
        mov     x10, #MTP_WAIT
5:
        str     wzr, [x9], #4
        subs    x10, x10, #1
        b.ne    5b
        b       mtp_new
        .size mtp_wipe, . - mtp_wipe
