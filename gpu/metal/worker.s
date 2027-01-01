
// ============================================================================
// gpu/metal/worker.s -- tie-metal --worker: the CPU engines' worker protocol
// (aarch64/DESIGN.md, "Worker mode") on stdin / stdout, so TIE's Go server
// (server/) drives the Metal engine as it drives asm-llm.
//
//   READY      36 bytes: one slot, the vocabulary, the context; 76 with a
//              Qwen3.5 file's template ids, 64 with a known template's kind
//              and ids (Qwen4: kind 18), as the CPU engine's worker
//              With --slots 8 more where a prompt is kept for its owner's next
//              one (cpukeep.s): one slot, and that
//   GENERATE   TOKENS, TEXT and CHAT segments; RESET; greedy on the GPU
//              (argmax feeds the next step, steps queued as deep as the engine says) or
//              sampled (the CPU engine's sample_top_p on the logits where
//              the GPU left them); TOKEN frames as ids arrive; CANCEL and EOF
//              polled between tokens; DONE. With PROMPT the prompt's ids come
//              back first (replay receipts, docs/RECEIPTS.md)
//   SCORE      per candidate the sum of its tokens' ln p, as the CPU engine
//              computes them (rs_prep / rs_lp: softmax_avx2, argmax_f32,
//              log_f64); SCORED frames, DONE
//
// Text goes through the CPU engine's own tokenizer (tok_encode_bpe,
// tok_build_chat_prompt; cpuglue.s), token bytes from its tables. A request
// with LOGPROBS, BIAS or GRAMMAR (structured output, tools) is one step at a
// time as a sampled one is, its pick and its frames the CPU engine's own code
// (cpupick.s) on those logits. Refused with ERROR 5 and a reason: a GENERATE
// without RESET, POINT.
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"

// frames
.equ FR_GENERATE,   0x01
.equ FR_CANCEL,     0x02
.equ FR_SCORE,      0x03
.equ FR_POINT,      0x04
.equ WE_NOT_FINITE, 15              // ERROR: an infinity or a NaN in the logits
.equ WS_NOT_FINITE, 8
.equ FR_READY,      0x81
.equ FR_TOKEN,      0x82
.equ FR_DONE,       0x83
.equ FR_ERROR,      0x84
.equ FR_SCORED,     0x85
.equ FR_PROMPT,     0x89            // the prompt's token ids (the flag PROMPT)
.equ FR_CALL,       0x8A            // before a TOKEN: what it adds to a call (jgram.s's events)
.equ FR_NOTES,      0x8B            // before the first: what the tools' schemas had to give up
.equ WE_FAILED,     16              // ERROR: the grammar allows no token
.equ WS_FAILED,     9
.equ MAXTOP,        20              // the most ids in a LOGPROBS frame
.equ MAXBIAS,       1024
.equ JG_ERR,        1536            // (aarch64/jgram.s) the message of a refused schema
.equ PROMPT_IDS,    2000            // the most ids in one PROMPT frame, as the CPU engines'
.macro KP_NOTE text:vararg               // the numbers of what is kept of a prompt
.endm
.macro KP_RULE name, value
.equ \name, \value
.endm
        .include "cpu/keep_rules.inc"
.macro  LM_NOTE text:vararg
.endm
.macro  LM_NUM name, value
.equ    \name, \value
.endm
        .include "cpu/limits.inc"
.equ PMAX,          MAXCTX          // prompt tokens (no more than the context, which is looked at after them)
.equ MAXMARKS,      1024
.equ RING,          8

// g_ctx fields of the CPU engine (aarch64/constants.inc) the worker reads
.equ CTX_TOK_OFFS_PTR, 40
.equ CTX_TOK_BYTES_PTR, 48
.equ CTX_VOCAB_SIZE, 152
.equ CTX_EOS_1,     184
.equ CTX_BUF_LOGITS, 280
.equ CTX_BUF_PROBS, 360
.equ CTX_EOS_2,     192
.equ CTX_SAMPLE_N,  496             // (aarch64/constants.inc)
.equ CTX_TOK_IM_START, 512
.equ CTX_TPL_THINK_NL, 576
.equ CTX_VERSION,   584
.equ ASMBIN_V3,     3
.equ TPL_ITEMS,     12
.equ TPL_SEQS,      5

        .text
        .p2align 2

// w_read(x0 = buffer, x1 = bytes) -> x0 0 read, 1 end of input before any
// byte, 2 end of input inside
w_read:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, #0
1:      cmp     x21, x20
        b.hs    8f
        mov     w0, #0
        add     x1, x19, x21
        sub     x2, x20, x21
        bl      _read
        cmp     x0, #0
        b.le    2f
        add     x21, x21, x0
        b       1b
2:      cmp     x21, #0
        mov     x0, #1
        mov     x1, #2
        csel    x0, x0, x1, eq
        b       9f
8:      mov     x0, #0
9:      ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// w_send(w0 = type, x1 = payload, x2 = bytes); a write error exits 5
w_send:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x1
        mov     x20, x2
        LADR    x1, g_shdr
        str     w20, [x1]
        mov     w3, #1
        strb    w3, [x1, #4]
        strb    w0, [x1, #5]
        strh    wzr, [x1, #6]
        mov     w0, #1
        mov     x2, #8
        bl      sys_write_all
        cbnz    x0, 9f
        cbz     x20, 1f
        mov     w0, #1
        mov     x1, x19
        mov     x2, x20
        bl      sys_write_all
        cbnz    x0, 9f
1:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
9:      mov     w0, #5
        bl      _exit

// w_err(w0 = code, x1 = NUL-terminated reason): ERROR
w_err:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        LADR    x19, g_out
        str     w0, [x19]
        mov     x20, #0
1:      ldrb    w2, [x1, x20]
        cbz     w2, 2f
        add     x3, x19, #8
        strb    w2, [x3, x20]
        add     x20, x20, #1
        b       1b
2:      str     w20, [x19, #4]
        mov     w0, #FR_ERROR
        mov     x1, x19
        add     x2, x20, #8
        bl      w_send
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// w_fatal(w0 = code, x1 = reason): ERROR, exit 5
w_fatal:
        bl      w_err
        mov     w0, #5
        bl      _exit

// w_done(w0 = stop, w1 = flags, w2 = prompt tokens, w3 = generated, x4 =
// prefill ns, x5 = decode ns, w6 = KV position)
w_done:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LADR    x9, g_out
        stp     w0, w1, [x9]
        stp     w2, w3, [x9, #8]
        stp     x4, x5, [x9, #16]
        str     w6, [x9, #32]
        LADR    x10, g_m
        ldr     x10, [x10, #M_CTX]
        str     w10, [x9, #36]
        add     x0, x9, #40
        bl      keep_told
        add     x2, x0, #40
        mov     w0, #FR_DONE
        LADR    x1, g_out
        bl      w_send
        ldp     x29, x30, [sp], #16
        ret

// w_poll() -> x0 0 nothing pending, 4 CANCEL (stop reason 4), 6 end of
// input (stop 4, then exit 0), 5 another frame (stop 5, then ERROR 10, exit 5)
w_poll:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        LADR    x0, g_pfd
        str     wzr, [x0]                       // fd 0, events POLLIN
        mov     w1, #1
        strh    w1, [x0, #4]
        strh    wzr, [x0, #6]
        mov     w1, #1
        mov     w2, #0
        bl      _poll
        cmp     w0, #1
        b.lt    8f
        LADR    x0, g_phdr
        mov     x1, #8
        bl      w_read
        cbnz    x0, 6f
        LADR    x0, g_phdr
        ldrb    w1, [x0, #5]
        ldr     w2, [x0]
        cmp     w1, #FR_CANCEL
        b.ne    5f
        cbnz    w2, 5f
        mov     x0, #4
        b       9f
5:      mov     x0, #5
        b       9f
6:      mov     x0, #6
        b       9f
8:      mov     x0, #0
9:      ldp     x29, x30, [sp], #32
        ret

// w_after(w0 = w_poll's 5 or 6): what follows the DONE of a request that
// another frame or the end of input stopped
w_after:
        cmp     w0, #6
        b.ne    1f
        mov     w0, #0
        bl      _exit
1:      mov     w0, #10
        LADR    x1, s_e10
        b       w_fatal

// is_eos(w0 = id) -> x0 1 for EOS 1 or 2
is_eos:
        LADR    x9, g_ctx
        ldr     x10, [x9, #CTX_EOS_1]
        ldr     x11, [x9, #CTX_EOS_2]
        cmp     x0, x10
        ccmp    x0, x11, #4, ne
        cset    x0, eq
        ret

// w_token(w0 = id): TOKEN {id, n, bytes}, with tools its CALL before it, and
// before both its LOGPROBS if the request wants them
w_token:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     w0, [sp, #16]
        LADR    x9, w_lp_on
        ldr     w9, [x9]
        cbz     w9, 0f
        bl      w_emit_logprobs
0:
.if STRUCTURED
        LDRG    x0, w_gram
        cbz     x0, 5f
        bl      jg_events
        mov     w2, #FR_CALL
        bl      w_told
.endif
5:      ldr     w0, [sp, #16]
        LADR    x9, g_ctx
        ldr     x10, [x9, #CTX_TOK_OFFS_PTR]
        add     x10, x10, w0, uxtw #2
        ldp     w11, w12, [x10]
        sub     w12, w12, w11
        ldr     x13, [x9, #CTX_TOK_BYTES_PTR]
        add     x13, x13, x11
        LADR    x9, g_out
        str     w0, [x9]
        str     w12, [x9, #4]
        cmp     w12, #16, lsl #12               // more than g_out has room for: from where it lies
        b.hi    3f
        mov     x14, #0
1:      cmp     x14, x12
        b.hs    2f
        ldrb    w15, [x13, x14]
        add     x16, x9, #8
        strb    w15, [x16, x14]
        add     x14, x14, #1
        b       1b
2:      mov     w0, #FR_TOKEN
        mov     x1, x9
        add     x2, x12, #8
        bl      w_send
        ldp     x29, x30, [sp], #32
        ret
3:      stp     x13, x12, [sp, #-16]!
        LADR    x1, g_shdr                      // the header, id and count, then the text
        add     w10, w12, #8
        str     w10, [x1]
        mov     w10, #(1 | (FR_TOKEN << 8))
        str     w10, [x1, #4]
        mov     w0, #1
        mov     x2, #8
        bl      sys_write_all
        cbnz    x0, 4f
        mov     w0, #1
        LADR    x1, g_out
        mov     x2, #8
        bl      sys_write_all
        cbnz    x0, 4f
        ldp     x1, x2, [sp], #16
        mov     w0, #1
        bl      sys_write_all
        cbnz    x0, 4f
        ldp     x29, x30, [sp], #32
        ret
4:      mov     w0, #5
        bl      _exit

// w_told(x0 = bytes, x1 = how many, w2 = type): that frame, if it has something to say
w_told:
        cbz     x1, 1f
        mov     w9, w2
        mov     x2, x1
        mov     x1, x0
        mov     w0, w9
        b       w_send
1:      ret

// w_prompt(w0 = count): the first w0 ids of g_toks, the prompt as the model
// reads it, in PROMPT frames of at most PROMPT_IDS ids (u32 each)
w_prompt:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        LADR    x19, g_toks
        mov     w20, w0
1:      cbz     w20, 2f
        mov     w9, #PROMPT_IDS
        cmp     w20, w9
        csel    w9, w20, w9, lo
        sub     w20, w20, w9
        mov     x1, x19
        lsl     x2, x9, #2
        add     x19, x19, x2
        mov     w0, #FR_PROMPT
        bl      w_send
        b       1b
2:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// w_segments(x0 = first segment, x1 = end of payload, w2 = segments, w3 =
// THINK, w4 = 1: GROUP / CAND markers allowed) -> x0 tokens in g_toks (and
// markers in g_marks), or a negative error code with x1 its reason; x2 = where
// the segments end
// ----------------------------------------------------------------------------
w_segments:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        mov     x19, x0                         // cursor
        mov     x20, x1                         // end
        mov     w21, w2                         // segments left
        mov     w22, w3
        mov     w23, w4
        mov     x24, #0                         // tokens
        LADR    x25, g_toks
        LADR    x9, g_ctx
        ldr     x26, [x9, #CTX_VOCAB_SIZE]
        adrp    x9, rq_buf@PAGE
        str     x25, [x9, rq_buf@PAGEOFF]
1:      adrp    x9, rq_n@PAGE
        str     x24, [x9, rq_n@PAGEOFF]
        adrp    x9, w_segat@PAGE
        str     x19, [x9, w_segat@PAGEOFF]
        cbz     w21, 90f
        sub     w21, w21, #1
        sub     x9, x20, x19
        cmp     x9, #8
        b.lo    e6seg
        ldp     w27, w28, [x19]                 // kind, n
        add     x19, x19, #8
        sub     x9, x20, x19                    // bytes left
        cmp     w27, #1
        b.eq    10f
        cmp     w27, #2
        b.eq    20f
        cmp     w27, #3
        b.eq    30f
        cmp     w27, #4
        b.eq    40f
        cmp     w27, #5
        b.eq    40f
        cmp     w27, #7
        b.eq    50f
        cmp     w27, #8
        b.eq    60f
        b       e6kind
10:     // TOKENS
        lsl     x10, x28, #2
        cmp     x10, x9
        b.hi    e6seg
        add     x10, x24, x28
        mov     x11, #PMAX
        cmp     x10, x11
        b.hi    e8
11:     cbz     w28, 1b
        ldr     w10, [x19], #4
        cmp     x10, x26
        b.hs    e7
        str     w10, [x25, x24, lsl #2]
        add     x24, x24, #1
        sub     w28, w28, #1
        b       11b
20:     // TEXT: the CPU engine's BPE
        cmp     x28, x9
        b.hi    e6seg
        cbz     w28, 1b
        mov     x0, x19
        mov     x1, x28
        add     x2, x25, x24, lsl #2
        mov     x3, #PMAX
        sub     x3, x3, x24
        bl      tok_encode_bpe
        cmp     x0, #0
        b.lt    e8
        add     x24, x24, x0
        add     x19, x19, x28
        b       1b
30:     // CHAT: the CPU engine's template
        cmp     x28, x9
        b.hi    e6seg
        mov     x10, #PMAX
        sub     x10, x10, x24
        mov     x11, #32                        // for what stands around the text; whether its tokens fit, tok_build_chat_prompt says
        cmp     x11, x10
        b.hi    e8
        LDRG    x12, rq_text
        add     x13, x28, #1
        cmp     x12, x13
        csel    x13, x12, x13, hi
        adrp    x12, rq_text@PAGE
        str     x13, [x12, rq_text@PAGEOFF]
        LADR    x12, g_cbuf
        mov     x13, #0
31:     cmp     x13, x28
        b.hs    32f
        ldrb    w14, [x19, x13]
        cbz     w14, e6nul
        strb    w14, [x12, x13]
        add     x13, x13, #1
        b       31b
32:     strb    wzr, [x12, x13]
        mov     x0, x12
        add     x1, x25, x24, lsl #2
        mov     x2, #PMAX
        sub     x2, x2, x24
        mov     x3, #0
        mov     w4, w22
        bl      tok_build_chat_prompt
        cmp     x0, #0
        b.lt    e8
        add     x24, x24, x0
        add     x19, x19, x28
        b       1b
40:     // GROUP, CAND
        cbz     w23, e6mark
        cbnz    w28, e6data
        LADR    x10, w_nmarks
        ldr     w10, [x10]
        cmp     x10, #MAXMARKS
        b.hs    e6many
        LADR    x11, g_marks
        add     x11, x11, x10, lsl #3
        stp     w27, w24, [x11]
        add     x10, x10, #1
        adrp    x11, w_nmarks@PAGE
        str     w10, [x11, w_nmarks@PAGEOFF]
        b       1b
50:     // NAMED: the one token whose text this is
        cbz     w28, 70f
        cmp     x28, x9
        b.hi    e6seg
        mov     x3, x19
        mov     x4, x28
        add     x19, x19, x28
        bl      w_named
        tbnz    x0, #63, e7
        mov     x11, #PMAX
        cmp     x24, x11
        b.hs    e8
        str     w0, [x25, x24, lsl #2]
        add     x24, x24, #1
        b       1b
60:     // QUOTED: a token's text, 0xFF, and a text in which every other 0xFF is that token
        cmp     x28, x9
        b.hi    e6seg
        add     x28, x19, x28                   // where it ends
        bl      w_mark
        cmp     x27, x28
        b.eq    e6seg
        mov     x3, x19
        sub     x4, x27, x19
        add     x19, x27, #1
        bl      w_named
        tbnz    x0, #63, e7
        str     w0, [sp, #96]
61:     bl      w_mark
        subs    x1, x27, x19
        b.eq    62f
        mov     x0, x19                         // the text up to it, as a TEXT of its own
        add     x2, x25, x24, lsl #2
        mov     x3, #PMAX
        sub     x3, x3, x24
        bl      tok_encode_bpe
        tbnz    x0, #63, e8
        add     x24, x24, x0
62:     mov     x19, x27
        cmp     x19, x28
        b.eq    1b
        mov     x11, #PMAX
        cmp     x24, x11
        b.hs    e8
        ldr     w0, [sp, #96]
        str     w0, [x25, x24, lsl #2]
        add     x24, x24, #1
        add     x19, x19, #1
        b       61b
70:     // NAMED without a text: the prompt ends here.  What follows is for the guesser (draft.s dr_begin, gs_show)
        LADR    x9, w_shown
        ldr     w9, [x9]
        orr     w9, w9, w23
        cbnz    w9, e6mark
        add     w9, w24, #1
        adrp    x10, w_shown@PAGE
        str     w9, [x10, w_shown@PAGEOFF]
        LADR    x3, s_hole                      // in it a character of its own stands where a value goes (tools.rules, HOLE)
        mov     x4, #1
        bl      w_named
        adrp    x9, gr_hole@PAGE                // (-1: this vocabulary has no token for it)
        str     w0, [x9, gr_hole@PAGEOFF]
        b       1b
        // there is no room for all of that: none of it, and the prompt as it is.  The segments are gone through, and nothing of them is read
7:      sub     w24, w9, #1
        adrp    x10, w_shown@PAGE
        str     wzr, [x10, w_shown@PAGEOFF]
        LDRG    x19, w_segat
        add     w21, w21, #1
71:     cbz     w21, 90f
        sub     w21, w21, #1
        sub     x9, x20, x19
        cmp     x9, #8
        b.lo    e6seg
        ldp     w27, w28, [x19]
        add     x19, x19, #8
        sub     x9, x20, x19
        sub     w10, w27, #1
        cmp     w10, #8
        b.hs    e6kind
        sub     w10, w27, #4                    // GROUP, CAND, MARK
        cmp     w10, #3
        b.lo    e6mark
        cmp     w27, #7                         // the mark a second time
        ccmp    w28, #0, #0, eq
        b.eq    e6mark
        cmp     w27, #1                         // ids of 4 bytes
        b.ne    72f
        lsl     x28, x28, #2
72:     cmp     x28, x9
        b.hi    e6seg
        add     x19, x19, x28
        b       71b
90:     LADR    x9, w_shown
        ldr     w9, [x9]
        mov     w10, #0
        cbz     w9, 91f
        sub     w9, w9, #1                      // the prompt's; the others are the outline's
        sub     w10, w24, w9
        mov     x24, x9
91:     adrp    x9, gr_nshown@PAGE
        str     w10, [x9, gr_nshown@PAGEOFF]
        mov     x0, x24
        b       99f
w_named:                                        // (x3 = a text, x4 = its bytes) -> x0 the token, or -1
        LADR    x9, g_ctx
        ldr     x0, [x9, #CTX_TOK_OFFS_PTR]
        ldr     x1, [x9, #CTX_TOK_BYTES_PTR]
        mov     x2, x26
        b       jg_find_token
w_mark:                                         // -> x27: the next byte 0xFF from x19, or x28
        mov     x27, x19
63:     cmp     x27, x28
        b.hs    64f
        ldrb    w9, [x27]
        cmp     w9, #0xFF
        b.eq    64f
        add     x27, x27, #1
        b       63b
64:     ret
e6seg:  mov     x0, #-6
        LADR    x1, s_seg
        b       99f
e6kind: mov     x0, #-6
        LADR    x1, s_kind
        b       99f
e6nul:  mov     x0, #-6
        LADR    x1, s_nul
        b       99f
e6mark: mov     x0, #-6
        LADR    x1, s_mark
        b       99f
e6data: mov     x0, #-6
        LADR    x1, s_mdata
        b       99f
e6many: mov     x0, #-6
        LADR    x1, s_many
        b       99f
e7:     mov     x0, #-7
        LADR    x1, s_tok
        b       99f
e8:     LADR    x9, w_shown
        ldr     w9, [x9]
        cbnz    w9, 7b
        mov     x0, #-8
        LADR    x1, s_long
99:     mov     x2, x19
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #112
        ret

// w_prefill(x0 = first token in g_toks, w1 = count, w2 = position): run them
// (the logits of the last are in the logits buffer, its argmax in outs[0])
w_prefill:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     w20, w1
        mov     w21, w2
        bl      prog_ids
        LADR    x1, g_toks
        mov     x2, #0
1:      cmp     w2, w20
        b.hs    2f
        add     x3, x19, x2
        ldr     w4, [x1, x3, lsl #2]
        str     w4, [x0, x2, lsl #2]
        add     x2, x2, #1
        b       1b
2:      mov     w0, w20
        mov     w1, w21
        bl      prog_run_prompt
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// w_again(w0 = tokens): the text's first ones, in g_toks, are read again: it got too long for the rotary factors that it had
// (longrope.inc) -> w0 as w_prefill.  The answers' ids stay
w_again:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     w19, w0
        bl      lr_all
        bl      prog_outs
        ldr     w9, [x0]
        str     w9, [sp, #24]
        mov     x0, #0
        mov     w1, w19
        mov     w2, #0
        bl      w_prefill
        mov     w19, w0
        bl      prog_outs
        ldr     w9, [sp, #24]
        str     w9, [x0]
        mov     w0, w19
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// spread_ids(x0 = their place, w1 = how many): a fixed spread over ordinary text ids; leaf
        .globl spread_ids
spread_ids:
        mov     w2, #0
        mov     w3, #7919
        mov     w4, #50000
        LADR    x5, g_m
        ldr     x5, [x5, #M_VOCAB]              // (a small vocabulary: what is left over)
1:      cmp     w2, w1
        b.hs    2f
        mul     w6, w2, w3
        udiv    w7, w6, w4
        msub    w6, w7, w4, w6
        add     w6, w6, #1000
        udiv    w7, w6, w5
        msub    w6, w7, w5, w6
        str     w6, [x0, w2, uxtw #2]
        add     w2, w2, #1
        b       1b
2:      ret

// w_prove() -> w0 1: the GPU reads a prompt known to be sound, a whole chunk and one token more, as it should: every row finite,
// the logits too and not all one number.  0: it doesn't.  Between requests: the caches are written over
w_prove:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        bl      keep_drop
        bl      steer_none
        LADR    x9, g_m
        ldr     x9, [x9, #M_CTX]
        sub     x9, x9, #1
        mov     x19, #MAXB
        cmp     x9, x19
        csel    x19, x9, x19, lo
        bl      prog_ids
        mov     w1, w19
        bl      spread_ids
        mov     w0, w19
        mov     w1, #0
        bl      prog_run_prompt
        cbz     w0, 1f
        mov     w0, #0
        bl      ops_begin
        mov     w0, #1
        mov     w1, w19
        bl      prog_step
        bl      ops_end
        bl      ops_run
        bl      prog_ok
1:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// w_doubt(): a request has ended with a result that isn't finite.  Is it the request or the GPU?  Looked at once a minute at most;
// if it's the GPU, the worker ends and is started again (6: the server starts it with TIE_PROVE=1)
.equ PROVE_EVERY, 60000000000                   // ns
.equ EX_UNSOUND, 6
w_doubt:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      now_ns
        LDRG    x9, w_proved
        cbz     x9, 1f
        sub     x10, x0, x9
        ldr     x11, =PROVE_EVERY
        cmp     x10, x11
        b.lo    2f
1:      adrp    x9, w_proved@PAGE
        str     x0, [x9, w_proved@PAGEOFF]
        bl      w_prove
        cbnz    w0, 2f
        adrp    x1, g_exit@PAGE
        mov     w0, #EX_UNSOUND
        str     w0, [x1, g_exit@PAGEOFF]
        LADR    x0, s_unsound
        bl      die
2:      ldp     x29, x30, [sp], #16
        ret

// w_logits(): the CPU engine's context has the last pass's logits
w_logits:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      prog_logits
        LADR    x9, g_ctx
        str     x0, [x9, #CTX_BUF_LOGITS]
        ldp     x29, x30, [sp], #16
        ret

// w_lprep() -> w0 0 when a logit is not finite, else 1 and rs_lp gives ln p of
// any id from the last pass's logits
w_lprep:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      prog_ok
        cbz     w0, 1f
        bl      w_logits
        bl      logits_ok
        cbz     w0, 1f
        bl      rs_prep
        mov     w0, #1
1:      ldp     x29, x30, [sp], #16
        ret

// w_pick() -> x0 the next id from the last pass's logits (pick.inc), -1 when
// one is not finite, -2 when the grammar allows none
w_pick:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      prog_ok
        cbz     w0, 1f
        bl      w_logits
        bl      pick_next_token
        ldp     x29, x30, [sp], #16
        ret
1:      mov     x0, #-1
        ldp     x29, x30, [sp], #16
        ret

// w_blocks(x0 = where the segments end, x1 = end of payload, w2 = flags) -> x0
// 0, or an error code with x1 its reason: the BIAS and GRAMMAR blocks (as
// aarch64/main.s reads them), and nothing after them
w_blocks:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     w21, w2
        tbz     w21, #4, 3f
        // {u32 n, n x {u32 token id, f32 bias}}; |bias| <= 100. The entries stay in g_in
        sub     x9, x20, x19
        cmp     x9, #4
        b.lo    8f
        ldr     w10, [x19], #4
        sub     x9, x9, #4
        LADR    x1, s_nbias
        cbz     w10, 7f
        cmp     w10, #MAXBIAS
        b.hi    7f
        cmp     x9, x10, lsl #3
        b.lo    8f
        LADR    x9, w_bias_ptr
        str     x19, [x9]
        LADR    x9, w_nbias
        str     w10, [x9]
        LADR    x9, g_ctx
        ldr     x9, [x9, #CTX_VOCAB_SIZE]
        mov     w13, #0x42C80000                // 100.0f
1:      ldp     w11, w12, [x19], #8
        cmp     x11, x9
        b.hs    6f
        and     w12, w12, #0x7FFFFFFF           // NaN and infinity are larger
        cmp     w12, w13
        LADR    x1, s_bias
        b.hi    7f
        subs    w10, w10, #1
        b.ne    1b
3:      tbz     w21, #5, 5f
        // {u32 kind (1 any JSON object, 2 a JSON Schema, 3 a program for tools), u32 n, n bytes of it}
        sub     x9, x20, x19
        cmp     x9, #8
        b.lo    8f
        ldp     w0, w2, [x19], #8
        sub     x9, x9, #8
        LADR    x1, s_gkind
        sub     w10, w0, #1
        cmp     w10, #2
        b.hi    7f
        cbnz    w10, 4f
        cbnz    w2, 7f                          // any object: no schema text
4:      cmp     x2, x9
        b.hi    8f
        mov     x1, x19
        add     x19, x19, x2
        bl      w_gram_compile
        LADR    x1, s_nogram
        mov     x9, #12
        cmn     x0, #2
        b.eq    9f
        LDRG    x1, w_gram_new
        add     x1, x1, #JG_ERR
        mov     x9, #14
        tbnz    x0, #63, 9f
5:      LADR    x1, s_trail
        mov     x9, #6
        cmp     x19, x20
        csel    x9, xzr, x9, eq
        b       9f
6:      LADR    x1, s_tok
        mov     x9, #7
        b       9f
7:      mov     x9, #5
        b       9f
8:      LADR    x1, s_block
        mov     x9, #6
9:      mov     x0, x9
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// ----------------------------------------------------------------------------
// tok_print(x0 = text): the ids of the CPU engine's chat prompt for it (its
// `-p TEXT`: user turn, assistant header, empty think block), comma-separated
// on stdout -- a check of the tokenizer against the CPU engine. Exits 0.
// ----------------------------------------------------------------------------
        .globl tok_print
tok_print:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        LADR    x9, g_m
        ldr     x0, [x9, #M_FILE]
        ldr     x1, [x9, #M_FBYTES]
        bl      tok_load
        cbz     x0, 1f
        bl      die
1:      bl      w_room
        mov     x0, x19
        LADR    x1, g_toks
        mov     x2, #PMAX
        mov     x3, #0
        mov     x4, #0
        bl      tok_build_chat_prompt
        tbz     x0, #63, 11f
        LADR    x0, s_long
        bl      die
11:     mov     x19, x0
        mov     x20, #0
2:      cmp     x20, x19
        b.hs    3f
        mov     x0, x20
        bl      ob_often
        cbz     x20, 21f
        mov     w0, #','
        bl      ob_ch
21:     LADR    x9, g_toks
        ldr     w0, [x9, x20, lsl #2]
        bl      ob_u64
        add     x20, x20, #1
        b       2b
3:      mov     w0, #10
        bl      ob_ch
        mov     w0, #1
        bl      ob_flush
        mov     w0, #0
        bl      _exit

// w_room(): how large a request may be, and the tokenizers' room for one (tokenizer.s), once the vocabulary is loaded
w_room:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        LADR    x9, g_m
        ldr     x0, [x9, #M_CTX]
        LDRG    x1, g_maxreq
        bl      req_room
        str     x0, [sp, #16]
        adrp    x9, g_maxreq@PAGE
        str     x0, [x9, g_maxreq@PAGEOFF]
        mov     x1, x0
        mov     x0, #0
        bl      tok_room_at
        mov     x1, #0
        bl      ld_alloc
        cbnz    x0, 1f
        LADR    x0, s_noroom
        bl      die
1:      ldr     x1, [sp, #16]
        bl      tok_room_at
        ldp     x29, x30, [sp], #32
        ret

// rq_end(): the request in the record (cpureq.s) is over.  What it said goes, its tokens and its text, however it ended: nobody
// else has to remember what a request may have left
rq_end:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      dr_end                          // (the guesses': the request may have ended before its own end)
        LADR    x0, g_in
        LDRG    x1, rq_len
        add     x1, x1, #3
        and     x1, x1, #~3
        bl      rq_fill
        LADR    x0, g_cbuf
        LDRG    x1, rq_text
        add     x1, x1, #3
        and     x1, x1, #~3
        bl      rq_fill
        LDRG    x0, rq_buf
        cbz     x0, 1f
        LDRG    x1, rq_n                        // those counted, and what the segment at hand may have written behind them:
        LDRG    x9, rq_len                      // a token a byte at most, and 32 around a message
        add     x1, x1, x9
        add     x1, x1, #32
        mov     x9, #PMAX
        cmp     x1, x9
        csel    x1, x1, x9, lo
        lsl     x1, x1, #2
        bl      rq_fill
        LADR    x0, g_marks
        mov     x1, #(MAXMARKS * 8)
        bl      rq_fill
        LADR    x0, g_first
        mov     x1, #(MAXMARKS * 8)
        bl      rq_fill
1:      LADR    x0, rq_rec
        LADR    x1, rq_rec_end
        sub     x1, x1, x0
        bl      rq_fill
        adrp    x9, rq_open@PAGE
        str     wzr, [x9, rq_open@PAGEOFF]
        ldp     x29, x30, [sp], #16
        ret

// ----------------------------------------------------------------------------
// worker_main(): never returns
// ----------------------------------------------------------------------------
        .globl worker_main
worker_main:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LADR    x9, g_m
        ldr     x0, [x9, #M_FILE]
        ldr     x1, [x9, #M_FBYTES]
        bl      tok_load
        cbz     x0, 1f
        bl      die
1:      bl      w_room
        LADR    x9, g_ctx                       // a logit and an embedding row for every token:
        ldr     x0, [x9, #CTX_VOCAB_SIZE]       // requests are held against the tokenizer's count,
        LADR    x10, g_m                        // the program's buffers have the file's rows
        ldr     x10, [x10, #M_VOCAB]
        cmp     x0, x10
        b.eq    11f
        LADR    x0, s_vocab
        bl      die
11:     lsl     x0, x0, #2
        mov     x1, #0
        bl      ld_alloc
        LADR    x1, g_ctx
        str     x0, [x1, #CTX_BUF_PROBS]
        // READY
        LADR    x9, g_out
        LADR    x10, g_ctx
        LADR    x11, g_m
        mov     w0, #1
        str     w0, [x9]
        ldr     x0, [x10, #CTX_VOCAB_SIZE]
        str     w0, [x9, #4]
        ldr     x0, [x11, #M_CTX]
        str     w0, [x9, #8]
        mov     x1, #8192
        cmp     x0, x1
        csel    x0, x0, x1, hi
        str     w0, [x9, #12]
        str     w0, [x9, #16]                   // (max_gen: as many)
        ldr     x0, [x10, #CTX_EOS_1]
        str     w0, [x9, #20]
        ldr     x0, [x10, #CTX_EOS_2]
        str     w0, [x9, #24]
        mov     w0, #1
        str     w0, [x9, #28]
        str     w0, [x9, #32]
        mov     x2, #36
        // as the CPU engine's worker (aarch64/main.s): a v3 file (Qwen3.5) 40
        // more bytes, its template ids, the sampling limit and the think flag;
        // a file whose template the tokenizer knew (g_tok_tpl: Qwen4 and the
        // arch templates) 28 more, the kind and its special-token ids in the
        // order they first appear in g_tpl_seq, 0-padded to 6
        ldr     x0, [x10, #CTX_VERSION]
        cmp     x0, #ASMBIN_V3
        b.ne    6f
        add     x11, x10, #CTX_TOK_IM_START
        add     x12, x9, #36
        mov     x13, #8
5:      ldr     x0, [x11], #8
        str     w0, [x12], #4
        subs    x13, x13, #1
        b.ne    5b
        ldr     x0, [x10, #CTX_SAMPLE_N]
        str     w0, [x9, #68]
        ldr     x0, [x10, #CTX_TPL_THINK_NL]
        str     w0, [x9, #72]
        mov     x2, #76
6:      LDRG    x0, g_tok_tpl
        cbz     x0, 9f
        str     w0, [x9, #36]
        add     x12, x9, #40
        stp     wzr, wzr, [x12]
        stp     wzr, wzr, [x12, #8]
        stp     wzr, wzr, [x12, #16]
        LADR    x11, g_tpl_seq
        mov     x13, #0                         // ids written
        mov     x14, #(TPL_SEQS * TPL_ITEMS)
7:      ldp     x15, x0, [x11], #16
        cmp     x15, #1
        b.ne    8f
        mov     x15, #0
71:     cmp     x15, x13
        b.hs    72f
        ldr     w16, [x12, x15, lsl #2]
        cmp     x16, x0
        b.eq    8f
        add     x15, x15, #1
        b       71b
72:     cmp     x13, #6
        b.hs    8f
        str     w0, [x12, x13, lsl #2]
        add     x13, x13, #1
8:      subs    x14, x14, #1
        b.ne    7b
        mov     x2, #64
9:      str     x2, [sp, #-16]!
        add     x0, x9, x2
        LADR    x1, g_m
        ldr     x1, [x1, #M_CTX]
        LADR    x2, g_toks
        mov     x3, #KP_STEP                    // (for a model with a running state)
        LDRG    x9, ops_mode
        tst     x9, #PM_EXACT
        mov     x9, #STATE_STEP
        csel    x3, x3, x9, ne
        bl      keep_ready                      // (cpukeep.s)
        ldr     x2, [sp], #16
        add     x2, x2, x0
        cbz     x0, 91f
        bl      steer_feature                   // (a leaf that leaves x2 alone, as the next one is)
.ifndef NVOPS
        mov     w3, w0
        bl      files_read                      // (draft.s)
        orr     w0, w0, w3
.endif
        LADR    x1, g_out
        add     x1, x1, x2
        ldur    w9, [x1, #-4]
        orr     w9, w9, w0
        stur    w9, [x1, #-4]
91:     str     x2, [sp, #-16]!                 // started again after a GPU's wrong results (w_doubt)?
        LADR    x0, s_prove
        bl      _getenv
        cbz     x0, 92f
        ldrb    w0, [x0]
        cmp     w0, #'1'
        b.ne    92f
        bl      w_prove
        cbnz    w0, 92f
        LADR    x0, s_still
        bl      die
92:     ldr     x2, [sp], #16
        mov     w0, #FR_READY
        LADR    x1, g_out
        bl      w_send
        adrp    x1, g_exit@PAGE                 // from here on a stop is a failure
        mov     w0, #1
        str     w0, [x1, g_exit@PAGEOFF]
        // requests: every way out of one leads here, and here it ends
2:      LADR    x0, rq_open
        ldr     w0, [x0]
        cbz     w0, 29f
        bl      rq_end
29:     LADR    x0, g_hdr
        mov     x1, #8
        bl      w_read
        cmp     x0, #1
        b.ne    3f
        bl      dr_say
        mov     w0, #0                          // end of input at a frame boundary
        bl      _exit
3:      cbz     x0, 4f
        mov     w0, #11
        LADR    x1, s_trunc
        bl      w_fatal
4:      LADR    x9, g_hdr
        ldrb    w0, [x9, #4]
        cmp     w0, #1
        b.eq    5f
        mov     w0, #2
        LADR    x1, s_ver
        bl      w_fatal
5:      ldr     w1, [x9]
        LDRG    x2, g_maxreq
        cmp     x1, x2
        b.ls    6f
        mov     w0, #3
        LADR    x1, s_big
        bl      w_fatal
6:      bl      rq_new                          // (leaves x1)
        adrp    x9, rq_len@PAGE
        str     x1, [x9, rq_len@PAGEOFF]
        LADR    x0, g_in
        bl      w_read
        cbz     x0, 7f
        mov     w0, #11
        LADR    x1, s_trunc
        bl      w_fatal
7:      LADR    x9, g_hdr
        ldrh    w0, [x9, #6]
        cbz     w0, 8f
        mov     w0, #1
        LADR    x1, s_res
        bl      w_err
        b       2b
8:      ldrb    w1, [x9, #5]
        ldr     w0, [x9]
        cmp     w1, #FR_GENERATE
        b.ne    9f
        bl      w_generate
        b       2b
9:      cmp     w1, #FR_SCORE
        b.ne    10f
        bl      w_score
        b       2b
10:     cmp     w1, #FR_CANCEL                  // idle: ignored
        b.ne    11f
        cbz     w0, 2b
        mov     w0, #1
        LADR    x1, s_cpay
        bl      w_err
        b       2b
11:     cmp     w1, #FR_POINT
        b.ne    12f
        mov     w0, #5
        LADR    x1, s_point
        bl      w_err
        b       2b
12:     mov     w0, #4
        LADR    x1, s_type
        bl      w_err
        b       2b

// ----------------------------------------------------------------------------
// w_generate(w0 = payload bytes in g_in)
// ----------------------------------------------------------------------------
w_generate:
        stp     x29, x30, [sp, #-192]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        str     xzr, [sp, #104]
        str     xzr, [sp, #184]                 // a step after the last id was not finite
        LADR    x19, g_in
        mov     w20, w0
        cmp     w20, #32
        b.lo    .Lg_e5fix
        mov     x0, x19                         // whose prompt it is, off the end
        mov     x1, x20
        ldr     w2, [x19]
        bl      keep_owner
        tbnz    x0, #63, .Lg_e5flags
        mov     x1, x0
        mov     x0, x19                         // and what steers it, before that (steer.s)
        bl      steer_take
        tbnz    x0, #63, .Lg_e5flags
        mov     x20, x0
        cmp     w20, #32
        b.lo    .Lg_e5fix
        ldr     w21, [x19]                      // flags
        tst     w21, #~0xff
        b.ne    .Lg_e5flags
        tbz     w21, #0, .Lg_e5reset
        ldr     w22, [x19, #4]                  // max_tokens
        LADR    x9, g_m
        ldr     x9, [x9, #M_CTX]                // the context, or 8,192 where that is more
        mov     x10, #8192
        cmp     x9, x10
        csel    x9, x9, x10, hi
        cmp     x22, x9
        b.hi    .Lg_e5max
        ldr     s0, [x19, #8]                   // temperature: 0 .. 100
        fcmp    s0, #0.0
        b.vs    .Lg_e5temp
        b.mi    .Lg_e5temp
        mov     w9, #0x42c80000
        fmov    s1, w9
        fcmp    s0, s1
        b.gt    .Lg_e5temp
        ldr     s2, [x19, #12]                  // top_p: (0, 1]
        fcmp    s2, #0.0
        b.vs    .Lg_e5topp
        b.ls    .Lg_e5topp
        fmov    s1, #1.0
        fcmp    s2, s1
        b.gt    .Lg_e5topp
        LADR    x9, opt_temp
        str     s0, [x9]
        LADR    x9, opt_topp
        str     s2, [x9]
        ldr     w23, [x19, #24]                 // segments
        cbz     w23, .Lg_e5nseg
        cmp     x20, x23, lsl #3                // (each has 8 bytes of the payload at least)
        b.lo    .Lg_e5nseg
        ldr     w9, [x19, #28]                  // top_n
        cmp     w9, #MAXTOP
        b.hi    .Lg_e5many
        tbnz    w21, #3, 0f                     // LOGPROBS
        cbnz    w9, .Lg_e5topn
0:      ubfx    w10, w21, #3, #1
        add     w9, w9, w10
        LADR    x10, w_lp_on                    // 0, or top_n + 1
        str     w9, [x10]
        mov     x0, x19                         // its seed, or the engine's own
        bl      rq_seed
        LADR    x10, opt_rng
        str     x0, [x10]
        add     x0, x19, #32
        add     x1, x19, x20
        mov     w2, w23
        ubfx    w3, w21, #1, #1
        mov     w4, #0
        bl      w_segments
        cmp     x0, #0
        b.ge    2f
        neg     w0, w0
        bl      w_err
        b       .Lg_ret
2:      mov     x24, x0                         // prompt tokens
        mov     x0, x2
        add     x1, x19, x20
        mov     w2, w21
        bl      w_blocks
        cbnz    w0, .Lg_e
        cbz     x24, .Lg_e9
        LADR    x9, g_m
        ldr     x25, [x9, #M_CTX]               // context
        cmp     x24, x25
        b.hi    .Lg_e8
        tbz     w21, #6, 3f                     // PROMPT: its ids, before anything else
        mov     w0, w24
        bl      w_prompt
3:      LDRG    x0, w_gram_new
        LADR    x9, w_gram
        str     x0, [x9]
.if STRUCTURED
        cbz     x0, 4f
        bl      jg_notes                        // what the tools' schemas had to give up
        mov     w2, #FR_NOTES
        bl      w_told
.endif
4:      // the prompt
        bl      now_ns
        mov     x26, x0
        mov     x0, x24
        bl      keep_begin                      // so many of its tokens are in the caches already
        mov     x23, x0
41:     mov     x0, x23
        mov     x1, x24
        bl      keep_next                       // the rest in pieces, where a copy of a state is wanted
        mov     w2, w23
        sub     w1, w0, w23
        mov     x23, x0
        mov     x0, x2
        bl      w_prefill
        cbz     w0, .Lg_e15
        cmp     x23, x24
        b.lo    41b
        bl      now_ns
        sub     x0, x0, x26
        str     x0, [sp, #96]                   // prefill ns
        bl      now_ns
        mov     x26, x0                         // decode start
        // ids this request may make: max_tokens, and the context
        sub     x9, x25, x24
        add     x9, x9, #1
        mov     x27, x22
        cmp     x9, x27
        csel    x27, x9, x27, lo                // limit
        add     x10, x24, x27                   // (its ids may go behind the prompt)
        adrp    x9, rq_n@PAGE
        str     x10, [x9, rq_n@PAGEOFF]
        mov     w9, #2                          // stop: max_tokens
        cmp     x27, x22
        mov     w10, #3                         // the context
        csel    w9, w10, w9, lo
        str     w9, [sp, #104]                  // stop reason; [108]: w_poll's code
        mov     x28, #0                         // ids sent
        cbz     x27, .Lg_done
        LADR    x0, g_toks                      // with guesses (draft.s): one at a time, those that were right without a pass
        mov     x1, x24
        bl      dr_begin
        LADR    x9, opt_temp
        ldr     s0, [x9]
        fcmp    s0, #0.0
        b.ne    .Lg_sampled
        tst     w21, #(8 | 16 | 32)
        b.ne    .Lg_sampled

        LDRG    x9, dr_open
        cbnz    x9, .Lg_guessed

        // ---- greedy: argmax on the GPU, steps queued prog_deep deep -------------
        adrp    x9, w_until@PAGE                // (all of them; a few at a time while guesses rest)
        str     x27, [x9, w_until@PAGEOFF]
        bl      prog_outs
        str     x0, [sp, #112]                  // outs
        mov     x21, #1                         // next step to queue
        mov     x23, #0                         // steps done
        ldr     w0, [x0]                        // outs[0]: the prompt's
        bl      .Lg_emit
        cbnz    w0, .Lg_drain
20:     // queue
        LDRG    x9, w_until
        cmp     x21, x9
        b.hs    21f
        add     w0, w24, w21
        sub     w0, w0, #1
        bl      lr_past                         // (longrope.inc)
        cbz     x0, 23f
        add     x9, x23, #1                     // the steps under way end first
        cmp     x9, x21
        b.lo    21f
        ldr     x9, [sp, #112]
        LADR    x10, g_toks
        add     x10, x10, x24, lsl #2
        mov     x11, #1
22:     cmp     x11, x21                        // the ids that were read behind the prompt
        b.hs    22f
        ldr     w12, [x9], #4
        str     w12, [x10], #4
        add     x11, x11, #1
        b       22b
22:     add     w0, w24, w21
        sub     w0, w0, #1
        bl      w_again
        cbz     w0, .Lg_e15
        bl      prog_state                      // and the one that the step reads
        ldr     x9, [sp, #112]
        add     x9, x9, x21, lsl #2
        ldur    w9, [x9, #-4]
        str     w9, [x0]
23:
        sub     x9, x21, x23
        LDRG    x10, prog_deep                  // (the engine's: how many steps may be under way)
        cmp     x9, x10
        b.hi    21f
        mov     w0, #0
        bl      ops_begin
        mov     w0, w21
        add     w1, w24, w21
        sub     w1, w1, #1
        bl      prog_step
        bl      ops_end
        and     x9, x21, #(RING - 1)
        add     x10, sp, #120
        str     x0, [x10, x9, lsl #3]
        add     x21, x21, #1
        b       20b
21:     add     x9, x23, #1
        cmp     x9, x21
        b.hs    .Lg_dry                         // nothing queued: the limit
        mov     x23, x9                         // wait for step x23
        and     x9, x23, #(RING - 1)
        add     x10, sp, #120
        ldr     x0, [x10, x9, lsl #3]
        bl      ops_run
        ldr     x9, [sp, #112]
        ldr     w0, [x9, x23, lsl #2]
        bl      .Lg_emit
        cbnz    w0, .Lg_drain
        LDRG    x9, dr_open
        cbz     x9, 20b
        LDRG    x9, w_until
        add     x10, x23, #1
        cmp     x10, x9
        b.hs    20b
        mov     w0, w25                         // (what the guesser has to know of the text)
        bl      dr_told
        b       20b
.Lg_dry:
        LDRG    x9, dr_open
        cbz     x9, .Lg_done
        ldr     x0, [sp, #176]
        bl      dr_queued
        b       .Lg_ask
.Lg_drain:                                      // let the queued steps finish
        add     x9, x23, #1
        cmp     x9, x21
        b.hs    .Lg_done
        mov     x23, x9
        and     x9, x23, #(RING - 1)
        add     x10, sp, #120
        ldr     x0, [x10, x9, lsl #3]
        bl      ops_run
        ldr     x9, [sp, #112]                  // nobody asked for its id, but what it left
        ldr     w0, [x9, x23, lsl #2]           // in the caches lies where the next request's
        cmn     w0, #1                          // tiles reach
        b.ne    .Lg_drain
        str     x0, [sp, #184]
        b       .Lg_drain

        // ---- sampled, and with LOGPROBS, a bias or a grammar: one step at a time, the
        // id written where the next reads it
.Lg_sampled:
        bl      prog_state
        str     x0, [sp, #112]
        mov     x21, #1                         // next step
        bl      w_pick
        bl      .Lg_emit
        cbnz    w0, .Lg_done
30:     cmp     x21, x27
        b.hs    .Lg_done
        add     w0, w24, w21
        sub     w0, w0, #1
        LADR    x9, g_toks
        str     w25, [x9, x0, lsl #2]           // (w25: the last id, .Lg_emit)
        bl      lr_past                         // (longrope.inc)
        cbz     x0, 31f
        add     w0, w24, w21
        sub     w0, w0, #1
        bl      w_again
        cbz     w0, .Lg_e15
31:     LDRG    x9, dr_open
        cbz     x9, 32f
        bl      .Lg_token
        b       33f
32:     ldr     x9, [sp, #112]
        str     w25, [x9]
        bl      prog_empty
        mov     w0, #0
        bl      ops_begin
        mov     w0, w21
        add     w1, w24, w21
        sub     w1, w1, #1
        bl      prog_step
        bl      ops_end
        bl      ops_run
33:     add     x21, x21, #1
        bl      w_pick
        bl      .Lg_emit
        cbnz    w0, .Lg_done
        b       30b

        // ---- greedy, with guesses: the GPU's own pick of each token
.Lg_guessed:
        bl      prog_outs
        ldr     w0, [x0]                        // the prompt's
        mov     x21, #1                         // next step
        bl      .Lg_emit
        cbnz    w0, .Lg_done
.Lg_ask:
40:     cmp     x21, x27
        b.hs    .Lg_done
        mov     w0, w25
        sub     x1, x27, x21
        bl      dr_quiet
        cbz     x0, 41f
        str     x0, [sp, #176]                  // a few steps without
        add     x9, x21, x0
        adrp    x10, w_until@PAGE
        str     x9, [x10, w_until@PAGEOFF]
        sub     x23, x21, #1
        bl      prog_state
        str     w25, [x0]
        bl      prog_outs
        str     x0, [sp, #112]
        b       20b
41:     bl      .Lg_token
        add     x21, x21, #1
        bl      .Lg_emit
        cbz     w0, 40b
        b       .Lg_done
.Lg_token:                                      // the last id (w25) read, by a pass or by one before it -> w0 the likeliest next
        mov     w0, w25
        add     x1, x24, x21
        sub     x1, x1, #1
        sub     x2, x27, x21
        b       dr_token

.Lg_done:
        bl      dr_end
        ldr     x0, [sp, #184]
        cbz     x0, 1f
        bl      prog_clear
1:      bl      now_ns
        sub     x5, x0, x26
        ldr     w0, [sp, #104]
        cmp     w0, #WS_NOT_FINITE
        b.eq    .Lg_e15
        cmp     w0, #WS_FAILED
        b.eq    .Lg_e16
        mov     w1, #0
        mov     w2, w24
        mov     w3, w28
        ldr     x4, [sp, #96]
        add     w6, w24, w28
        bl      w_done
        ldr     x0, [sp, #184]                  // (what was there is zeros now)
        cbz     x0, 2f
        bl      keep_drop
        b       3f
2:      sub     x0, x24, #1
        bl      keep_end
3:      ldr     w0, [sp, #108]
        cbz     w0, .Lg_ret
        bl      w_after
.Lg_ret:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #192
        ret

// .Lg_emit(w0 = id) -> w0 1 when the request stops ([sp+104] the reason):
// EOS (not sent), else TOKEN; the limit; then CANCEL / end of input / other
// frames. Inside w_generate's frame (x28 ids sent, x27 the limit, w25 = id).
.Lg_emit:
        stp     x29, x30, [sp, #-16]!
        mov     w25, w0
        mov     w9, #WS_NOT_FINITE              // (never sent: ERROR in place of DONE)
        cmn     w0, #1
        b.eq    2f
        mov     w9, #WS_FAILED                  // (nor this)
        cmn     w0, #2
        b.eq    2f
        LADR    x10, g_ctx                      // (no id that the tokenizer has no text for)
        ldr     x10, [x10, #CTX_VOCAB_SIZE]
        cmp     x10, w0, uxtw
        b.ls    2f
        bl      is_eos
        cbz     x0, 1f
        mov     w9, #1                          // EOS (x29: w_generate's frame)
        b       2f
1:      mov     w0, w25
        bl      w_token
        add     x28, x28, #1
        cmp     x28, x27
        b.hs    8f
        bl      w_poll
        cbz     x0, 7f
        cmp     x0, #4
        b.eq    3f
        mov     w9, #5                          // another frame or the end of input
        str     w0, [x29, #108]                 // (then w_after)
        cmp     w0, #6
        mov     w10, #4
        csel    w9, w10, w9, eq
        str     w9, [x29, #104]
        b       8f
3:      mov     w9, #4
        str     w9, [x29, #104]
        b       8f
2:      str     w9, [x29, #104]
8:      mov     w0, #1
        ldp     x29, x30, [sp], #16
        ret
7:      mov     w0, #0
        ldp     x29, x30, [sp], #16
        ret

.Lg_e5fix:
        LADR    x1, s_fix
        b       .Lg_e5
.Lg_e5flags:
        LADR    x1, s_flags
        b       .Lg_e5
.Lg_e5reset:
        LADR    x1, s_reset
        b       .Lg_e5
.Lg_e5max:
        LADR    x1, s_max
        b       .Lg_e5
.Lg_e5temp:
        LADR    x1, s_temp
        b       .Lg_e5
.Lg_e5topp:
        LADR    x1, s_topp
        b       .Lg_e5
.Lg_e5nseg:
        LADR    x1, s_nseg
        b       .Lg_e5
.Lg_e5many:
        LADR    x1, s_topmany
        b       .Lg_e5
.Lg_e5topn:
        LADR    x1, s_topn
.Lg_e5: mov     w0, #5
.Lg_e:  bl      w_err
        b       .Lg_ret
.Lg_e15:
        bl      keep_drop
        bl      prog_clear
        mov     w0, #WE_NOT_FINITE
        LADR    x1, s_nf
        bl      w_err
        bl      w_doubt
        b       .Lg_ret
.Lg_e16:
        bl      keep_drop
        mov     w0, #WE_FAILED
        LADR    x1, s_failed
        b       .Lg_e
.Lg_e9:
        mov     w0, #9
        LADR    x1, s_empty
        bl      w_err
        b       .Lg_ret
.Lg_e8:
        mov     w0, #8
        LADR    x1, s_ctx
        bl      w_err
        b       .Lg_ret

// ----------------------------------------------------------------------------
// w_score(w0 = payload bytes in g_in)
// ----------------------------------------------------------------------------
// marks: g_marks[i] = {u32 kind (4 GROUP, 5 CAND), u32 its first token}
.macro MARK idx, kind, tok              // \kind, \tok = mark \idx (a register); x17
        LADR    x17, g_marks
        add     x17, x17, \idx, lsl #3
        ldp     \kind, \tok, [x17]
.endm

w_score:
        stp     x29, x30, [sp, #-176]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        stp     d8, d9, [sp, #160]
        LADR    x19, g_in
        mov     w20, w0
        cmp     w20, #16
        b.lo    .Ls_e5fix
        mov     x0, x19
        mov     x1, x20
        bl      steer_take
        tbnz    x0, #63, .Ls_e5flags
        mov     x20, x0
        cmp     w20, #16
        b.lo    .Ls_e5fix
        ldr     w21, [x19]                      // flags: THINK only
        tst     w21, #~2
        b.ne    .Ls_e5flags
        ldr     w23, [x19, #4]
        cbz     w23, .Ls_e5nseg
        cmp     x20, x23, lsl #3                // (each has 8 bytes of the payload at least)
        b.lo    .Ls_e5nseg
        ldr     x9, [x19, #8]
        cbnz    x9, .Ls_e5res
        add     x0, x19, #16
        add     x1, x19, x20
        mov     w2, w23
        ubfx    w3, w21, #1, #1
        mov     w4, #1
        bl      w_segments
        cmp     x0, #0
        b.ge    1f
        neg     w0, w0
        bl      w_err
        b       .Ls_ret
1:      add     x9, x19, x20
        cmp     x2, x9
        b.ne    .Ls_e6trail
        mov     x24, x0                         // tokens in all
        LADR    x25, w_nmarks
        ldr     w25, [x25]
        // structure: GROUP first; every group has candidates; a later group
        // has tokens of its own; no empty candidate; lengths within the context
        cbz     x25, .Ls_e6nogroup
        mov     x9, #0
        MARK    x9, w10, w11
        cmp     w10, #4
        b.ne    .Ls_e6cand
        mov     x26, x11                        // prefix tokens
        LADR    x9, g_m
        ldr     x27, [x9, #M_CTX]
        mov     x20, #0                         // mark
        str     x26, [sp, #112]                 // the longest text's tokens
2:      cmp     x20, x25
        b.hs    5f
        MARK    x20, w10, w11
        add     x12, x20, #1                    // the next mark's first token (or the end)
        mov     x13, x24
        cmp     x12, x25
        b.hs    3f
        MARK    x12, w14, w13
3:      cmp     w10, #4
        b.ne    4f
        // GROUP: candidates follow; own tokens unless the first group
        cmp     x12, x25
        b.hs    .Ls_e6nocand
        MARK    x12, w14, w15
        cmp     w14, #5
        b.ne    .Ls_e6nocand
        sub     x15, x13, x11                   // own tokens
        cbz     x20, 31f
        cbz     x15, .Ls_e6own
31:     add     x16, x26, x15
        cbz     x16, .Ls_e9
        cmp     x16, x27
        b.hi    .Ls_e8
        str     x16, [sp, #96]                  // prefix + own of this group
        b       42f
4:      sub     x15, x13, x11                   // CAND: tokens
        cbz     x15, .Ls_e9cand
        ldr     x16, [sp, #96]
        add     x16, x16, x15
        sub     x9, x16, #1
        cmp     x9, x27
        b.hi    .Ls_e8
42:     ldr     x9, [sp, #112]
        cmp     x16, x9
        csel    x9, x16, x9, hi
        str     x9, [sp, #112]
     add     x20, x20, #1
        b       2b

5:      // run it. [104] start, [112] SCORED frames, [120] after the prefix,
        // [128] w_poll's code, [136] j, [144] m, d8 the candidate's sum
        bl      keep_drop
        ldr     x0, [sp, #112]                  // all have the rotary factors of the longest (longrope.inc)
        bl      lr_start
        bl      now_ns
        str     x0, [sp, #104]
        str     xzr, [sp, #112]
        str     xzr, [sp, #120]
        str     xzr, [sp, #128]
        mov     x28, #0                         // passes
        cbz     x26, 6f
        bl      w_poll
        cbnz    x0, .Ls_stop
        mov     x0, #0
        mov     w1, w26
        mov     w2, #0
        bl      w_prefill
        cbz     w0, .Ls_e15
        add     x28, x28, x26
        mov     w0, #0                          // recurrent state: the groups go on from here
        mov     w1, #0
        bl      prog_snap
        cbnz    x0, .Ls_nomem
6:      bl      now_ns
        str     x0, [sp, #120]
        mov     x20, #0                         // mark: a GROUP
        mov     x21, #-1                        // group number
7:      cmp     x20, x25
        b.hs    .Ls_done
        add     x21, x21, #1
        MARK    x20, w10, w11
        add     x23, x20, #1                    // its first candidate
        MARK    x23, w14, w13                   // own tokens: [w11, w13)
        sub     x22, x13, x11
        cbz     x22, 8f
        bl      w_poll
        cbnz    x0, .Ls_stop
        cbz     x26, 71f                        // (at position 0 it starts from zeros)
        cbz     x21, 71f
        mov     w0, #0
        mov     w1, #1
        bl      prog_snap
71:     MARK    x20, w10, w11
        mov     x0, x11
        mov     w1, w22
        mov     w2, w26
        bl      w_prefill
        cbz     w0, .Ls_e15
        add     x28, x28, x22
8:      add     x22, x22, x26                   // base: prefix + own
        bl      w_lprep
        cbz     w0, .Ls_e15
        mov     x20, x23                        // every candidate's first token from this pass
9:      cmp     x20, x25
        b.hs    10f
        MARK    x20, w10, w11
        cmp     w10, #5
        b.ne    10f
        LADR    x10, g_toks
        ldr     w0, [x10, x11, lsl #2]
        bl      rs_lp
        LADR    x10, g_first
        str     d0, [x10, x20, lsl #3]
        add     x20, x20, #1
        b       9b
10:     mov     x27, x20                        // the next group's mark
        str     xzr, [sp, #152]                 // the state after the group's own tokens: not kept yet
        mov     x20, x23                        // then each candidate's other tokens
11:     cmp     x20, x27
        b.hs    7b
        MARK    x20, w10, w11                   // tokens [x19, end)
        mov     x19, x11
        add     x12, x20, #1
        mov     x13, x24
        cmp     x12, x25
        b.hs    12f
        MARK    x12, w14, w13
12:     sub     x13, x13, x19
        str     x13, [sp, #144]                 // m
        LADR    x9, g_first
        ldr     d8, [x9, x20, lsl #3]
        mov     x9, #1
        str     x9, [sp, #136]                  // j
        ldr     x9, [sp, #144]
        cmp     x9, #1
        b.ls    13f
        ldr     x1, [sp, #152]                  // kept by the first candidate with more tokens, put
        mov     x9, #1                          // back for each one after it
        str     x9, [sp, #152]
        mov     w0, #1
        bl      prog_snap
        cbnz    x0, .Ls_nomem
13:     ldp     x9, x10, [sp, #136]
        cmp     x9, x10
        b.hs    15f
        bl      w_poll
        cbnz    x0, .Ls_stop
        ldr     x9, [sp, #136]
        add     x0, x19, x9                     // token j-1 at base + j-1
        sub     x0, x0, #1
        mov     w1, #1
        add     w2, w22, w9
        sub     w2, w2, #1
        bl      w_prefill
        add     x28, x28, #1
        bl      w_lprep
        cbz     w0, .Ls_e15
        ldr     x9, [sp, #136]
        add     x9, x19, x9
        LADR    x10, g_toks
        ldr     w0, [x10, x9, lsl #2]
        bl      rs_lp
        fadd    d8, d8, d0
        ldr     x9, [sp, #136]
        add     x9, x9, #1
        str     x9, [sp, #136]
        b       13b
15:     LADR    x9, g_out                       // SCORED {group, candidate, tokens, first, score}
        str     w21, [x9]
        sub     x10, x20, x23
        str     w10, [x9, #4]
        ldr     x10, [sp, #144]
        str     w10, [x9, #8]
        LADR    x10, g_toks
        ldr     w11, [x10, x19, lsl #2]
        str     w11, [x9, #12]
        str     d8, [x9, #16]
        mov     w0, #FR_SCORED
        mov     x1, x9
        mov     x2, #24
        bl      w_send
        ldr     x9, [sp, #112]
        add     x9, x9, #1
        str     x9, [sp, #112]
        add     x20, x20, #1
        b       11b

.Ls_e15:                                        // ERROR in place of DONE
        bl      prog_clear
        mov     w0, #WE_NOT_FINITE
        LADR    x1, s_nf
        bl      w_err
        bl      w_doubt
        b       .Ls_ret
.Ls_stop:                                       // CANCEL, end of input, another frame
        str     x0, [sp, #128]
        cmp     x0, #5
        mov     w9, #4
        mov     w10, #5
        csel    w9, w10, w9, eq
        str     w9, [sp, #96]
        mov     w9, #2                          // the cache is discarded
        str     w9, [sp, #100]
        b       .Ls_fin
.Ls_done:
        mov     w9, #6
        str     w9, [sp, #96]
        str     wzr, [sp, #100]
.Ls_fin:
        bl      now_ns
        ldr     x10, [sp, #120]                 // the prefix's end, or now
        cmp     x10, #0
        csel    x10, x0, x10, eq
        sub     x5, x0, x10
        ldr     x9, [sp, #104]
        sub     x4, x10, x9
        ldp     w0, w1, [sp, #96]
        mov     w2, w28
        ldr     x3, [sp, #112]
        mov     w6, #0
        bl      w_done
        ldr     x0, [sp, #128]
        cmp     x0, #5
        b.lo    .Ls_ret
        bl      w_after
.Ls_ret:
        ldp     d8, d9, [sp, #160]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #176
        ret

.Ls_e5fix:
        LADR    x1, s_fix
        b       .Ls_e5
.Ls_e5flags:
        LADR    x1, s_sflags
        b       .Ls_e5
.Ls_e5nseg:
        LADR    x1, s_nseg
        b       .Ls_e5
.Ls_e5res:
        LADR    x1, s_sres
.Ls_e5: mov     w0, #5
        bl      w_err
        b       .Ls_ret
.Ls_e6trail:
        LADR    x1, s_trail
        b       .Ls_e6
.Ls_e6nogroup:
        LADR    x1, s_nogroup
        b       .Ls_e6
.Ls_e6cand:
        LADR    x1, s_candfirst
        b       .Ls_e6
.Ls_e6nocand:
        LADR    x1, s_nocand
        b       .Ls_e6
.Ls_e6own:
        LADR    x1, s_own
.Ls_e6: mov     w0, #6
        bl      w_err
        b       .Ls_ret
.Ls_e9:
        LADR    x1, s_empty
        mov     w0, #9
        bl      w_err
        b       .Ls_ret
.Ls_e9cand:
        LADR    x1, s_ecand
        mov     w0, #9
        bl      w_err
        b       .Ls_ret
.Ls_nomem:
        LADR    x1, s_snap
        mov     w0, #12
        bl      w_err
        b       .Ls_ret
.Ls_e8:
        LADR    x1, s_ctx
        mov     w0, #8
        bl      w_err
        b       .Ls_ret

        .section __TEXT,__cstring
s_vocab:    .asciz "the tokenizer's tokens are not the rows of the model's embedding"
s_e10:      .asciz "a frame other than CANCEL arrived during a request"
s_trunc:    .asciz "truncated frame"
s_prove:    .asciz "TIE_PROVE"
s_unsound:  .asciz "the GPU gives results that aren't numbers, for a prompt known to be sound, too: this worker ends"
s_still:    .asciz "the GPU still gives results that aren't numbers after a new start, for a prompt known to be sound"
s_nf:       .asciz "the model's output is not finite"
s_ver:      .asciz "unsupported protocol version"
s_big:      .asciz "frame too large"
s_res:      .asciz "reserved header bits set"
s_cpay:     .asciz "CANCEL with a payload"
s_point:    .asciz "POINT (hidden vectors) is not supported here"
s_type:     .asciz "unknown frame type"
s_fix:      .asciz "the request is shorter than its fixed part"
s_flags:    .asciz "unknown flags"
s_snap:     .asciz "no memory for the recurrent state"
s_sflags:   .asciz "SCORE takes only the THINK flag"
s_sres:     .asciz "reserved field not 0"
s_reset:    .asciz "a GENERATE without RESET (continuing a cached conversation) is not supported"
s_max:      .asciz "max_tokens out of range"
s_temp:     .asciz "temperature out of range (0..100)"
s_topp:     .asciz "top_p out of range (0, 1]"
s_noroom:   .asciz "not enough memory for the tokenizer"
s_nseg:     .asciz "segment count out of range"
s_topn:     .asciz "top_n without LOGPROBS"
s_topmany:  .asciz "top_n out of range (0..20)"
s_nbias:    .asciz "logit bias entries out of range (1..1024)"
s_bias:     .asciz "a logit bias out of range (-100..100)"
s_block:    .asciz "a bias or grammar block outside the payload"
s_gkind:    .asciz "unknown kind of grammar"
s_nogram:   .asciz "no memory for the grammar"
s_failed:   .asciz "the model has no usable token here"
s_trail:    .asciz "bytes after the last segment"
s_seg:      .asciz "a segment outside the payload"
s_kind:     .asciz "unknown segment kind"
s_nul:      .asciz "a CHAT segment with a NUL byte"
s_mark:     .asciz "GROUP or CAND markers in a GENERATE"
s_mdata:    .asciz "a marker with data"
s_many:     .asciz "more than 1024 markers"
s_tok:      .asciz "token id out of range"
s_hole:     .asciz "\177"
s_long:     .asciz "prompt too long for the prompt buffer"
s_ctx:      .asciz "prompt too long for the context"
s_empty:    .asciz "empty prompt"
s_ecand:    .asciz "an empty candidate"
s_nogroup:  .asciz "no group"
s_candfirst: .asciz "a candidate before the first group"
s_nocand:   .asciz "a group without candidates"
s_own:      .asciz "a later group without tokens of its own"

        .zerofill __DATA,__bss,w_until,8,3      // the step up to which greedy steps are queued
        .zerofill __DATA,__bss,w_proved,8,3
        .zerofill __DATA,__bss,g_hdr,8,3
        .zerofill __DATA,__bss,g_shdr,8,3
        .zerofill __DATA,__bss,g_phdr,8,3
        .zerofill __DATA,__bss,g_pfd,8,3
        .zerofill __DATA,__bss,g_marks,(MAXMARKS * 8),3
        .zerofill __DATA,__bss,g_first,(MAXMARKS * 8),3
        .zerofill __DATA,__bss,g_out,(65536 + 64),4
        .private_extern g_in                    // (tests/null.s looks at it)
        .globl  g_in
        .zerofill __DATA,__bss,g_in,(REQ_MOST + 64),4
        .zerofill __DATA,__bss,g_cbuf,(REQ_MOST + 64),4
        .globl  g_maxreq                        // bytes of the largest payload (w_room); before it --max-request
        .zerofill __DATA,__bss,g_maxreq,8,3
        .zerofill __DATA,__bss,g_toks,(PMAX * 4 + 256),4
