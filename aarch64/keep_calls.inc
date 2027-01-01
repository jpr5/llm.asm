// ----------------------------------------------------------------------------
// aarch64/keep_calls.inc -- where the engine (main.s) meets the module that keeps the start of a prompt for its owner's next one
// (keep.inc): each place there is one of these.  Without the module (KEPT=0) keepnone.inc is in place of it, with the same names.
// shared/keep_calls.inc is the same for x86-64.
// ----------------------------------------------------------------------------
        .equ    WF_KEPT, WF_OWNER | WF_KEYED | WF_SHARE // the flags of a GENERATE that only an engine with the module knows

// the settings before the command line is read
.macro  KEPT_SETTINGS
        mov     x10, #-1
        STQ     x10, km_lim
        mov     x10, #0xCA00                    // 10^9 ns
        movk    x10, #0x3B9A, lsl #16
        mov     x11, #KM_IDLE
        mul     x10, x10, x11
        STQ     x10, km_idle
.endm

// x22 = an option: the module's own is taken here
.macro  KEPT_ASKED
        FLAG    flg_keepmem, .Lchk_keepmem      // --keep-mem auto | N: the kept prompts of a model that runs one request
        NEXTARG                                 // at a time take N MiB at most, 0: one (keep_many.inc)
        ldrb    w9, [x0]
        cmp     w9, #'a'
        b.eq    .Larg_next
        bl      parse_u64
        lsl     x0, x0, #20
        STQ     x0, km_lim
        b       .Larg_next
.Lchk_keepmem:
        FLAG    flg_keepsh, .Lchk_keepsh        // --keep-shares N: that many credentials have a share of them each, the same
        NEXTARG                                 // for all
        bl      parse_u64
        STQ     w0, km_shares
        b       .Larg_next
.Lchk_keepsh:
        FLAG    flg_keepidle, .Lchk_keepidle    // --keep-idle S: the seconds after which somebody else may have an idle one
        NEXTARG                                 // (tests)
        bl      parse_u64
        mov     x10, #0xCA00                    // 10^9 ns
        movk    x10, #0x3B9A, lsl #16
        mul     x0, x0, x10
        STQ     x0, km_idle
        b       .Larg_next
.Lchk_keepidle:
.endm

// how many copies of a running state -c auto counts for each request
.macro  KEPT_COPIES
        LDQ     x10, opt_slots                  // copies of a running state (keep_state.inc)
        cmp     x10, #0
        mov     x10, #KC_MAX
        csel    x10, x10, xzr, ne
        ADDR    x13, g_mem_copies
        str     x10, [x13]
.endm

// to the label, if the request that runs has an owner
.macro  KEPT_IF_RUNS to
        LDQ     w10, kp_run                     // the whole prompt is here, its start in the cache too
        cbnz    w10, \to
.endm

// x19 = the token to begin with: 0, or for an owner the first one that isn't there yet, whose position x21 is
.macro  KEPT_FROM
        LDQ     w10, kp_run
        cmp     w10, #0
        csel    x19, x21, xzr, ne               // i: 0, or the first token that isn't there yet
.endm

// so many tokens of the prompt are read: a copy of the state, if one is wanted here
.macro  KEPT_COPY read
        mov     x0, \read
        bl      kc_at                           // a copy of the state, if one is wanted here
.endm

// x19 = tokens read of a prompt, x0 = how many come next: fewer, where what is kept wants that
.macro  KEPT_SLICE
        LDQ     w10, kp_run
        cbz     w10, .Lpf_piece
        mov     x1, x0
        mov     x0, x19
        bl      kp_slice
.Lpf_piece:
.endm

// before READY: whether this model's prompts can be kept, and in how many caches
.macro  KEPT_READY
        LDQ     x10, opt_slots                  // a prompt's start can be kept where all that a token
        cbz     x10, 1f                         // leaves behind is its rows in the KV cache, and the
        bl      fm_can                          // front end asks for the word that says so
        tbz     x0, #1, 1f                      // FM_GOES_ON
        bl      kc_init                         // and from copies of a state (keep_state.inc)
        bl      fm_can
        mov     w10, #(W_FEAT_KEEPS | W_FEAT_KEYED)
        tst     x0, #FM_ANY                     // in fast mode, where a token's bytes hang on how many are read with
        b.ne    3f                              // it: only pieces like those of a prompt read whole
        LDQ     x11, opt_mode
        cmp     x11, #0
        mov     w11, #W_FEAT_KEEPS
        csel    w10, w10, w11, eq
3:
        STQ     w10, kp_ok
        LDQ     x11, opt_mode                   // an answer stays too, but in exact mode, which reads a prompt with other
        cmp     x11, #0                         // arithmetic than it writes
        cset    w11, ne
        STQ     w11, kp_ans
1:
        ADDR    x9, g_ctx
        ldr     x0, [x9, #CTX_EOS_1]
        bl      tpl_eom
        STQ     x0, kp_eom
        bl      km_init                         // several of them (keep_many.inc)
.endm

// w12 = what READY's feature word has -> w10, with what it says of this
.macro  KEPT_FEATURES
        LDQ     w10, kp_ok
        orr     w10, w10, w12                   // prompts are kept
.endm

// between two requests
.macro  KEPT_TRIM
        bl      km_trim
.endm

// x24 = a GENERATE's payload, x19 = its bytes, w10 = its flags: whose prompt it is comes off its end
.macro  KEPT_OWNER
        ADDR    x12, kp_cred
        tbz     w10, #10, 16f                   // WF_SHARE: whose share, behind the owner
        tbz     w10, #7, .Lw_err
        LDQ     w11, kp_ok
        tst     w11, #W_FEAT_SHARES
        b.eq    .Lw_err
        cmp     x19, #(W_REQ_FIXED + W_OWNER + W_CRED)
        b.lo    .Lw_err
        sub     x19, x19, #W_CRED
        add     x11, x24, x19
        ldp     q0, q1, [x11]
        stp     q0, q1, [x12]
16:
        and     w11, w10, #WF_KEYED
        STQ     w11, kp_key
        cbz     w11, 13f
        tbz     w10, #7, .Lw_err                // (a key without an owner)
        LDQ     w11, kp_ok
        tst     w11, #W_FEAT_KEYED              // (READY didn't say so)
        b.eq    .Lw_err
13:
        tbz     w10, #7, 14f                    // WF_OWNER: off the end, what follows sees a payload without it
        LDQ     w11, kp_ok
        cbz     w11, .Lw_err
        cmp     x19, #(W_REQ_FIXED + W_OWNER)
        b.lo    .Lw_err
        sub     x19, x19, #W_OWNER
        mov     w11, #(WF_OWNER | WF_KEYED | WF_SHARE)  // (WF_STEER stays: steer_ask's)
        bic     w10, w10, w11
        str     w10, [x24, #0]
        add     x11, x24, x19
        ldp     q0, q1, [x11]
        ADDR    x11, kp_who
        stp     q0, q1, [x11]
        mov     w10, #1
        STQ     w10, kp_own
14:
.endm

// to the label, if the request that is read has an owner
.macro  KEPT_IF_OWNER to
        LDQ     w10, kp_own                     // (an owner's prompt is all there)
        cbnz    w10, \to
.endm

// x26 = tokens of a prompt in CTX_BUF_PROMPT that run_tokens reads next, from g_chat_pos on
.macro  KEPT_BEGIN
        LDQ     w20, kp_own                     // an owner's: it starts behind what is kept of its last one
        STQ     w20, kp_run
        mov     x0, x26
        bl      km_start
        LDQ     w0, km_cur
        mov     x1, x26
        mov     x2, #KP_STEP
        bl      kp_begin
        cbz     w20, 13f
        STQ     x0, g_chat_pos
13:
.endm

// and it has run (w20: KEPT_BEGIN's)
.macro  KEPT_RAN
        LDQ     x1, w_pos
        cmp     x1, x26
        csel    x1, x1, x26, hs
        LDQ     w0, km_cur
        bl      km_done
.endm

.macro  KEPT_END
        cbz     w20, .Lw_done
        STQ     xzr, g_chat_pos
        sub     x1, x26, #1                     // what was read of it, but for its last token
        LDQ     x10, w_n_prompt
        cmp     x10, x1
        csel    x1, x10, x1, lo
        LDQ     w10, w_stop
        cmp     w10, #WS_NOT_FINITE
        csel    x1, xzr, x1, hs                 // (that or WS_FAILED: nothing)
        LDQ     w0, km_cur
        bl      kp_end
.endm

// x24 = its DONE, w0 = WT_DONE, x1 = its bytes: an owner hears how much was there
.macro  KEPT_SAID
        LDQ     w10, kp_run                     // its owner hears how much was there
        cbz     w10, 1f
        LDQ     w0, km_cur
        bl      kp_ptr
        ldr     x10, [x0, #KP_CACHED]
        str     w10, [x24, #48]
        mov     w0, #WT_DONE
        mov     x1, #44
1:
.endm

// x0 = tokens of a request that isn't a GENERATE: nothing is kept in the cache that it gets
.macro  KEPT_OTHER
        bl      km_other
.endm

// x19 = a slot, x20 = its entry, x21 = tokens of the prompt in CTX_BUF_PROMPT -> x0 = so many of them are there already: the same owner's
.macro  KEPT_SLOT_BEGIN
        mov     x0, x19
        mov     x1, x21
        bl      ws_cache
        mov     x1, x21
        mov     x2, #KP_STEP
        bl      kp_begin                        // tokens that are there already: the same owner's
.endm

// x20 = a slot's entry, w21 = the token that it writes next, which stays beside its prompt's ids; 9: behind it
.macro  KEPT_WROTE
        LDQ     w10, kp_ans                     // what is written next, beside its prompt's ids
        cbz     w10, 9f
        ldr     w0, [x20, #SL_KM]
        bl      kp_ptr
        ldr     x10, [x0, #KP_ON]
        cmp     x10, #2
        b.ne    9f
        ldr     x10, [x0, #KP_IDS]
        cbz     x10, 9f
        ldr     x11, [x20, #SL_POS]
        str     w21, [x10, x11, lsl #2]
.endm

// x20 = the entry of a slot whose request ends: its cache into g_ctx
.macro  KEPT_SLOT_ENDS
        LDQ     w10, km_n                       // (kp_end's)
        cmp     w10, #1
        b.ls    11f
        ldr     w0, [x20, #SL_KM]
        bl      km_in
11:
.endm

// x9 = its DONE -> w0 = its type, x1 = its bytes: an owner hears how much was there
.macro  KEPT_SLOT_SAID
        ldr     w0, [x20, #SL_KM]               // its owner hears how much was there
        bl      kp_ptr
        mov     x11, x0
        ADDR    x9, w_tx
        ldr     x10, [x11, #KP_CACHED]
        str     w10, [x9, #48]
        ldr     x10, [x11, #KP_ON]
        mov     w0, #WT_DONE
        cmp     x10, #0
        mov     x1, #44
        mov     x9, #40
        csel    x1, x1, x9, ne
.endm

// w22 = why it ended: for an owner what was read of the prompt stays, but for its last token, and the pages behind that are given back
.macro  KEPT_SLOT_END
        ldr     w0, [x20, #SL_KM]
        bl      kp_ptr
        ldr     x21, [x20, #SL_POS]             // (what its cache has pages for)
        ldr     x10, [x20, #SL_NPROMPT]
        cmp     x21, x10
        csel    x21, x21, x10, hs
        ldr     x10, [x0, #KP_ON]
        cbz     x10, 4f
        LDQ     w13, kp_ans                     // (a key's answer stays)
        cmp     x10, #2
        csel    w13, w13, wzr, eq
        ldr     x1, [x20, #SL_NPROMPT]          // kept: what was read of the prompt, but for its last token
        sub     x1, x1, #1
        ldr     x10, [x20, #SL_DONEP]
        ldr     x11, [x20, #SL_NPROMPT]
        ldr     x12, [x20, #SL_POS]
        cmp     w13, #0                         // and the answer, but for its last token, which was never read
        ccmp    x10, x11, #0, ne
        csel    x12, x12, x1, eq
        cmp     x10, x1
        csel    x1, x10, x12, lo
        cmp     w22, #WS_NOT_FINITE
        csel    x1, xzr, x1, hs                 // (that or WS_FAILED: nothing)
        ldr     w0, [x20, #SL_KM]
        bl      kp_end
        mov     x0, x20
        bl      ws_ended
        b       5f
4:
        bl      tfb_kv_release
        mov     x21, #0
        ldr     w0, [x20, #SL_KM]
        ADDR    x11, km_hw
        str     xzr, [x11, x0, lsl #3]
5:
        ldr     w0, [x20, #SL_KM]
        mov     x1, x21
        bl      km_done
.endm

// x0 = a slot, x1 = tokens of the SCORE or POINT that it gets, in whose cache nothing is kept
.macro  KEPT_SLOT_OTHER
        STQ     wzr, kp_own
        bl      ws_cache
        bl      kp_drop                         // its passes write over what is kept
.endm

// x20 = a slot's entry, its buffers in g_ctx: what its prompt wants of copies of the state
.macro  KEPT_SLOT_IN
        LDQ     x10, kc_bytes
        cbz     x10, .Lws_pf_tok
        ldr     w0, [x20, #SL_KM]               // (where its prompt wants copies of the state)
        bl      km_in
.endm

// x22 = tokens read of a slot's prompt, x1 = how many come next: up to the next place where a copy is wanted
.macro  KEPT_SLOT_SLICE
        LDQ     x10, kc_on
        cbz     x10, 1f
        mov     x0, x22                         // (up to the next such place)
        bl      kp_slice
        mov     x1, x0
1:
.endm

// (.rodata)
.macro  KEPT_FLAGS
flg_keepmem:    .asciz "--keep-mem"
flg_keepsh:     .asciz "--keep-shares"
flg_keepidle:   .asciz "--keep-idle"
.endm

// (.bss)
.macro  KEPT_BSS_READY
kp_ans:           .skip 4                       // 1: what is written stays with its prompt (KP_ANS)
kp_ok:            .skip 4                       // W_FEAT_KEEPS | W_FEAT_KEYED: this model's prompts can be kept
.endm

.macro  KEPT_BSS
kp_eom:           .skip 8                       // the token that ends a message
kc_bytes:         .skip 8                       // one copy of a running state, 0: the model has none
                                                // those of the cache that g_ctx has, KC_WORDS of them from kc_words on: km_in changes them all
kc_mem:           .skip 8                       // KC_MAX of them, once there is one (kc_on is behind it)
kc_on:            .skip 8                       // not 0: its request has an owner (kc_pos is behind it)
kc_pos:           .skip KC_MAX * 8              // the tokens each has seen, 0: free (kc_want is behind it)
kc_want:          .skip KC_MAX * 8              // where its prompt wants them
        .set    kc_words, kc_mem
        .equ    KC_WMEM, 0
        .equ    KC_WPOS, 2
        .equ    KC_WORDS, 2 + 2 * KC_MAX
        .balign 16
kp_recs:          .skip KM_MAX * KP_SZ
km_cur:           .skip 4                       // the cache that km_in put into g_ctx last (keep_many.inc)
km_n:             .skip 4                       // how many there can be, 1: only one
km_due:           .skip 4                       // km_trim has something to look at
km_shares:        .skip 4                       // --keep-shares
km_quota:         .skip 4                       // caches in a share at most
km_sh:            .skip KM_MAX * 4              // 1 + the share that each is in, KM_LOOSE
km_busy:          .skip KM_MAX * 4              // KM_RUNS, KM_ENDED
        .balign 8
km_lim:           .skip 8                       // --keep-mem: bytes that they take at most, -1: what the memory allows
km_floor:         .skip 8                       // what has to stay free, whoever took it
km_budget:        .skip 8                       // bytes for a share
km_idle:          .skip 8                       // ns after which somebody else may have one
km_who:           .skip KM_KEEP * W_CRED        // whose each share is
km_cred:          .skip KM_MAX * W_CRED         // and with which credential the request came that each cache had last
km_at:            .skip KM_KEEP * 8             // the time of its last request, 0: nobody's
km_row:           .skip 8                       // bytes of a token's rows
km_tick:          .skip 8                       // requests so far
km_kv:            .skip KM_MAX * 16             // their K and V (CTX_BUF_K_CACHE, CTX_BUF_V_CACHE)
km_hw:            .skip KM_MAX * 8              // tokens that they have memory for
km_use:           .skip KM_MAX * 8              // the last request each had
km_kc:            .skip KM_MAX * KC_WORDS * 8   // kc_words of those that g_ctx hasn't
.endm
