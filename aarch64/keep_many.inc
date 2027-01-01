// ----------------------------------------------------------------------------
// aarch64/keep_many.inc -- several kept prompts (keep.inc), for the CPU engine (main.s); shared/keep_many.inc is it in x86-64.  Four
// people with a chat each would otherwise overwrite each other's.  A cache is a KV mapping of the whole context, its record (kp_recs) and
// its copies of a running state; its memory comes as it is written.  A running request has one of them: g_ctx's K and V and the kc_ words
// are that one's (km_in), and nothing is copied when it changes.  With slots each request that runs has one, whichever slot it is in
// (SL_KM; the slot's buffers name its K and V, too): km_cur is the last one that km_in was called for.
// km_start chooses:
//   the cache that the prompt goes on in from the most tokens, if that loses next to nothing of what is there (a chat's next message);
//   else an empty one, with a copy of those rows in it (another chat with the same instructions, another question about a text while
//   the first one's chat goes on).  A cache that a request runs in is no other one's.
// Each credential (kp_cred) has a share of the caches: km_quota of them and km_budget bytes, the same for all and settled at the
// start, so what one does shows nobody else anything.  km_trim, when an answer is out, puts the request's cache into its share and
// takes the one from the same share that waited the longest where that is too much.  All shares together are half of the memory that
// is free at the start beside a full context for each slot.  A credential without a share (all are taken, and none has been idle for
// km_idle) and a prompt that is larger than a share leave their cache loose: it waits for its next request in the place of a request
// that could run, as long as there is one that doesn't (km_room), and with one slot until the next one of anybody.
// Not for Qwen4, whose indexer keeps keys by position outside the KV cache, and not in the no-OS image (--ctx-least), whose context
// has the memory.
// ----------------------------------------------------------------------------
        .equ    KM_KEEP, 15                     // caches in all shares together at most
        .equ    KM_MAX, WS_MAX + KM_KEEP        // and with those of the requests that run
        .if     KM_MAX + 1 > 32                 // (longrope.inc's LR_CACHES)
        .error  "longrope.inc has no record for each cache"
        .endif
        .equ    KM_LOOSE, -1                    // km_sh: it is in no share, and something is in it
        .equ    KM_RUNS, 1                      // km_busy: a request runs in it
        .equ    KM_ENDED, 2                     // or has ended, and km_trim comes
        .equ    KM_TAIL, 64                     // tokens that a next message's prompt has otherwise: the beginning of the answer
        .equ    KM_SPARE, 0x10000000            // 256 MiB, as CTX_SPARE
        .if     KC_MAX != 4 || W_CRED != 32
        .error  "km_size and km_init count four copies, km_share compares 32 bytes"
        .endif

// kp_kind(x0 = a record, x1 = tokens of a prompt) -> x0 = 1: its cache was read with the rotary factors that so long a text has
        .type kp_kind, %function
kp_kind:
        LDQ     w10, km_n
        cmp     w10, #1
        ADDR    x9, g_ctx                       // (a slot's buffers are there)
        ldr     x11, [x9, #CTX_BUF_K_CACHE]
        b.ls    1f
        ADDR    x9, kp_recs
        sub     x0, x0, x9
        mov     x10, #KP_SZ
        udiv    x0, x0, x10
        ADDR    x9, km_kv
        add     x9, x9, x0, lsl #4
        ldr     x11, [x9]
1:
        mov     x0, x11
        b       lr_same
        .size kp_kind, . - kp_kind

        .type kp_gone, %function
kp_gone:                                // (kp_drop's) nothing in the slot's cache is needed any more: its pages back
        LDQ     w10, km_cur
        ADDR    x11, km_hw
        str     xzr, [x11, x10, lsl #3]         // (keep_many.inc)
        b       tfb_kv_release
        .size kp_gone, . - kp_gone

// void km_init(void): once the slots and kc_bytes are known.  km_n = the caches there may be, 1: as before.  Where there is no memory for
// more than the slots' own, or none is wanted, a model with a running state has those here all the same, without shares: each has the
// copies of its state then
        .type km_init, %function
km_init:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADDR    x19, g_ctx
        mov     w11, #1
        STQ     w11, km_n
        LDQ     w22, w_nslots
        LDQ     w9, kp_ok
        cbz     w9, 9f
        LDQ     x9, km_lim                      // --keep-mem 0
        cbz     x9, 7f
        ADDR    x9, g_ctx_least
        ldr     x9, [x9]
        cbnz    x9, 7f
        ADDR    x9, g_q4_on
        ldr     x9, [x9]
        cbnz    x9, 9f
        ADDR    x9, g_kv_half                   // what a full context takes, with its copies of a state
        ldr     x20, [x9]
        cbz     x20, 7f
        ldr     x10, [x19, #CTX_MAX_SEQ]
        lsl     x21, x20, #1
        udiv    x10, x21, x10
        STQ     x10, km_row
        LDQ     x9, kc_bytes
        add     x21, x21, x9, lsl #2            // KC_MAX
        ADDR    x9, g_mem_share
        ldr     x9, [x9]
        cmp     x9, #1
        csinc   x9, x9, xzr, hi
        mul     x21, x21, x9
        mul     x21, x21, x22
        mov     x9, #KM_SPARE
        add     x21, x21, x9
        bl      mem_strict
        mov     x20, x0
        bl      mem_avail
        subs    x0, x0, x21
        csel    x0, x0, xzr, hi                 // (or it isn't known)
        cmp     x20, #0
        csel    x0, x0, xzr, eq
        SP_CALL sp_least                        // all machines of a split model have to keep and to forget the
        cbz     x0, 7f                          // same, and each has its own memory and its own clock
        add     x10, x21, x0, lsr #2            // (three quarters are gone: others need memory, too)
        STQ     x10, km_floor
        lsr     x0, x0, #1
        LDQ     x10, km_lim
        cmp     x0, x10
        csel    x0, x0, x10, lo
        LDQ     w10, km_shares
        cmp     w10, #1
        csinc   w10, w10, wzr, hi
        mov     w11, #KM_KEEP
        cmp     w10, w11
        csel    w10, w10, w11, lo
        STQ     w10, km_shares
        udiv    x0, x0, x10
        STQ     x0, km_budget
        udiv    w11, w11, w10                   // (one more is the running request's)
        STQ     w11, km_quota
        bl      km_slots
        add     w11, w22, #KM_KEEP
        STQ     w11, km_n
        LDQ     w11, kp_ok
        orr     w11, w11, #W_FEAT_SHARES
        STQ     w11, kp_ok
        b       9f
7:
        LDQ     x9, kc_bytes
        cbz     x9, 9f
        cmp     w22, #1
        b.ls    9f
        STQ     wzr, km_shares
        bl      km_slots
        STQ     w22, km_n
9:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size km_init, . - km_init

// void km_slots(void): the caches of the slots are the first ones here
        .type km_slots, %function
km_slots:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x22, [sp, #32]
        ADDR    x19, g_ctx
        LDQ     w22, w_nslots
        cmp     w22, #1
        b.hi    1f
        ldr     x9, [x19, #CTX_BUF_K_CACHE]
        ldr     x10, [x19, #CTX_BUF_V_CACHE]
        ADDR    x11, km_kv
        stp     x9, x10, [x11]
        b       3f
1:
        mov     x20, #0
2:
        mov     x0, x20
        bl      ws_swap_in
        ldr     x9, [x19, #CTX_BUF_K_CACHE]
        ldr     x10, [x19, #CTX_BUF_V_CACHE]
        ADDR    x11, km_kv
        add     x11, x11, x20, lsl #4
        stp     x9, x10, [x11]
        add     x20, x20, #1
        cmp     x20, x22
        b.lo    2b
        mov     x0, #0
        bl      tfb_swap
3:
        ldr     x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size km_slots, . - km_slots

// int64 km_in(x0 cache) -> x0 = 0: that one is g_ctx's now; -1: no room for its mapping, and nothing changed
        .type km_in, %function
km_in:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     w19, w0
        LDQ     w20, km_cur
        ADDR    x21, km_kv
        add     x21, x21, x19, lsl #4
        ldr     x9, [x21]
        cbnz    x9, 1f
        ADDR    x9, g_kv_half
        ldr     x0, [x9]
        lsl     x0, x0, #1
        bl      sys_mmap_anon
        tbnz    x0, #63, 9f
        ADDR    x9, g_kv_half
        ldr     x9, [x9]
        add     x9, x0, x9
        stp     x0, x9, [x21]
1:
        ldp     x9, x10, [x21]
        ADDR    x11, g_ctx
        str     x9, [x11, #CTX_BUF_K_CACHE]
        str     x10, [x11, #CTX_BUF_V_CACHE]
        cmp     w19, w20                        // (a slot may have come into g_ctx since the last time)
        b.eq    8f
        ADDR    x11, km_kc                      // the copies of a state, and where the prompt wants some
        mov     x10, #(KC_WORDS * 8)
        madd    x12, x20, x10, x11              // those of the last one
        madd    x13, x19, x10, x11              // and of this one
        ADDR    x11, kc_words
        mov     x14, #0
2:
        ldr     x10, [x11, x14, lsl #3]
        str     x10, [x12, x14, lsl #3]
        ldr     x10, [x13, x14, lsl #3]
        str     x10, [x11, x14, lsl #3]
        add     x14, x14, #1
        cmp     x14, #KC_WORDS
        b.lo    2b
        STQ     w19, km_cur
8:
        mov     x0, #0
9:
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size km_in, . - km_in

// km_look(x0 cache, x1 prompt tokens) -> x0 = the tokens that the prompt in CTX_BUF_PROMPT would go on from in it (kp_begin's
// rules), x1 = how many it begins with, too
        .type km_look, %function
km_look:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     w19, w0
        mov     x21, x1
        bl      kp_ptr
        mov     x20, x0
        mov     x1, x21
        bl      kp_alike
        mov     x22, x0                         // tokens alike
        mov     x1, x21
        mov     x2, x20
        mov     x3, #KP_STEP
        bl      kp_mark
        mov     x1, x21
        LDQ     x10, kc_bytes
        cbnz    x10, 1f
        ldr     x10, [x20, #KP_ANS]
        cmp     x0, x10
        b.eq    3f
        bl      kp_fit
        b       3f
1:
        ADDR    x10, kc_pos
        LDQ     w11, km_cur
        cmp     w19, w11
        b.eq    2f
        ADDR    x10, (km_kc + KC_WPOS * 8)
        mov     x11, #(KC_WORDS * 8)
        madd    x10, x19, x11, x10
2:
        bl      kc_best
3:
        mov     x1, x22
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size km_look, . - km_look

// km_free(x0 = not this one, -1: any) -> x0 = an empty cache in which no request runs, one with memory first. -1: none.  Leaf; clobbers x9-x15
        .type km_free, %function
km_free:
        mov     x9, x0
        mov     x0, #-1
        mov     x11, #0
        ADDR    x12, kp_recs
        ADDR    x13, km_busy
        ADDR    x14, km_hw
        ADDR    x10, km_n
        ldr     w10, [x10]
1:
        cmp     x11, x9
        b.eq    3f
        ldr     x15, [x12, #KP_N]
        cbnz    x15, 3f
        ldr     w15, [x13, x11, lsl #2]
        cbnz    w15, 3f
        ldr     x15, [x14, x11, lsl #3]
        cbnz    x15, 4f
        cmp     x0, #0
        csel    x0, x11, x0, lt
3:
        add     x12, x12, #KP_SZ
        add     x11, x11, #1
        cmp     x11, x10
        b.lo    1b
        ret
4:
        mov     x0, x11
        ret
        .size km_free, . - km_free

// km_room() -> x0 = the loose cache that has to go for the request that begins, the one that waited the longest: loose ones and
// requests that run are as many as there are slots at most, whose contexts km_init has counted. -1: none has to. Leaf; clobbers x9-x17
        .type km_room, %function
km_room:
        LDQ     w16, km_n
        LDQ     w17, w_nslots
        mov     x0, #-1
        mov     x9, #-1
        mov     w10, #1
        mov     x11, #0
        ADDR    x12, km_sh
        ADDR    x13, km_busy
        ADDR    x14, km_use
1:
        ldr     w15, [x13, x11, lsl #2]
        cbnz    w15, 2f
        ldr     w15, [x12, x11, lsl #2]
        cmn     w15, #1                         // KM_LOOSE
        b.ne    3f
        ldr     x15, [x14, x11, lsl #3]
        cmp     x15, x9
        csel    x9, x15, x9, lo
        csel    x0, x11, x0, lo
2:
        add     w10, w10, #1
3:
        add     x11, x11, #1
        cmp     x11, x16
        b.lo    1b
        cmp     w10, w17
        csinv   x0, x0, xzr, hi
        ret
        .size km_room, . - km_room

// void km_wipe(x0 cache): nothing is there any more, its memory given back
        .type km_wipe, %function
km_wipe:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        LDQ     w20, km_cur
        bl      km_in
        cbnz    x0, 9f
        mov     x0, x19
        bl      kp_ptr
        mov     x9, #1
        str     x9, [x0, #KP_HELD]
        mov     x0, x19
        bl      kp_drop
        ADDR    x9, km_sh
        str     wzr, [x9, x19, lsl #2]
        mov     x0, x20
        bl      km_in
9:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size km_wipe, . - km_wipe

// void km_start(x0 = prompt tokens in CTX_BUF_PROMPT): the cache for the request that begins, whose owner is in kp_who (kp_own 0:
// none); kp_begin with km_cur comes next.  The cache is busy until km_done
        .type km_start, %function
km_start:
        LDQ     w9, km_n
        cmp     w9, #1
        b.hi    1f
        ret
1:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     x19, x0
        LDQ     w9, kp_own
        cbnz    w9, 2f
        LDQ     w20, km_cur                     // nobody's: what goes on in this one stays there
        mov     x0, x20
        bl      kp_ptr
        ldr     x9, [x0, #KP_N]
        cbnz    x9, 7f
        ADDR    x9, km_busy
        ldr     w9, [x9, x20, lsl #2]
        cbnz    w9, 7f
        ADDR    x9, km_sh
        str     wzr, [x9, x20, lsl #2]
        bl      km_room
        tbnz    x0, #63, 9f
        bl      km_wipe
        b       9f
2:
        mov     x20, #0                         // every cache is looked at, whatever the others had
        mov     x21, #-1                        // the best one,
        mov     x22, #0                         // where it goes on from there,
        mov     x23, #0                         // and how much is the same
3:
        ADDR    x9, km_busy
        ldr     w9, [x9, x20, lsl #2]
        cbnz    w9, 4f
        mov     x0, x20
        mov     x1, x19
        bl      km_look
        cmp     x0, x22
        csel    x23, x1, x23, hi
        csel    x21, x20, x21, hi
        csel    x22, x0, x22, hi
4:
        add     x20, x20, #1
        LDQ     w10, km_n
        cmp     x20, x10
        b.lo    3b
        cbz     x22, 7f
        ADDR    x9, km_sh                       // a loose one goes on: its memory is the running request's
        ldr     w9, [x9, x21, lsl #2]
        cmn     w9, #1                          // KM_LOOSE
        b.eq    6f
        bl      km_room
        tbnz    x0, #63, 5f
        bl      km_wipe
5:
        mov     x0, x21
        bl      kp_ptr
        ldr     x9, [x0, #KP_N]
        ldr     x10, [x0, #KP_LEN]              // (an answer behind the prompt doesn't count)
        sub     x10, x10, #1
        cmp     x9, x10
        csel    x9, x9, x10, ls
        sub     x9, x9, x23
        cmp     x9, #KM_TAIL
        b.le    6f
        bl      fm_can                          // km_copy takes a row of one width for each position
        tst     x0, #FM_ROWS
        b.eq    6f
        mov     x0, x21
        bl      km_free
        tbnz    x0, #63, 6f
        mov     x1, x0
        mov     x0, x21
        mov     x2, x23
        mov     x3, x22
        bl      km_copy
        b       9f
6:
        mov     x0, x21
        bl      km_in
        b       9f
7:
        bl      km_room                         // a loose one's place, else an empty one
        tbz     x0, #63, 8f
        mov     x0, #-1
        bl      km_free
        tbnz    x0, #63, 81f
8:
        bl      km_in
        cbz     x0, 9f
81:                                             // no room for its mapping: one that is there and waits. (There is one: the slots'
        mov     x20, #-1                        // own are mapped from the start, and all the others together run in fewer)
82:
        add     x20, x20, #1
        ADDR    x9, km_busy
        ldr     w9, [x9, x20, lsl #2]
        cbnz    w9, 82b
        ADDR    x9, km_kv
        add     x9, x9, x20, lsl #4
        ldr     x9, [x9]
        cbz     x9, 82b
        mov     x0, x20
        bl      km_wipe
        mov     x0, x20
        bl      km_in
9:
        LDQ     w10, km_cur
        ADDR    x11, km_busy
        mov     w12, #KM_RUNS
        str     w12, [x11, x10, lsl #2]
        ADDR    x11, km_sh
        ldr     w12, [x11, x10, lsl #2]
        cmn     w12, #1                         // KM_LOOSE
        csel    w12, wzr, w12, eq
        str     w12, [x11, x10, lsl #2]
        ADDR    x12, kp_cred
        ldp     q0, q1, [x12]
        ADDR    x11, km_cred
        add     x11, x11, x10, lsl #5           // W_CRED
        stp     q0, q1, [x11]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size km_start, . - km_start

// void km_copy(x0 from, x1 to, x2 = tokens alike, x3 = where the prompt goes on): the rows of these tokens, their ids, whose they
// are, and the copy of a state at x3 into another cache, which is the running request's then.  No room: it starts empty
        .type km_copy, %function
km_copy:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        str     x27, [sp, #80]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, x3
        ADDR    x23, g_ctx
        mov     x0, x20                         // what was there goes
        bl      kp_ptr
        mov     x24, x0
        ldr     x9, [x24, #KP_N]
        cbz     x9, 1f
        mov     x0, x20
        bl      km_wipe
1:
        mov     x0, x19
        bl      km_in
        mov     x27, #0                         // the state
        LDQ     x13, kc_bytes
        cbz     x13, 4f
        ADDR    x10, kc_pos
        mov     x11, #0
2:
        ldr     x12, [x10, x11, lsl #3]
        cmp     x12, x22
        b.eq    3f
        add     x11, x11, #1
        cmp     x11, #KC_MAX
        b.lo    2b
        b       4f
3:
        LDQ     x12, kc_mem
        madd    x27, x11, x13, x12
4:
        mov     x0, x20
        bl      km_in
        cbnz    x0, 9f                          // (the last one's cache: kp_begin starts it anew)
        ldr     x0, [x24, #KP_IDS]
        cbnz    x0, 5f
        ldr     x0, [x23, #CTX_MAX_SEQ]
        lsl     x0, x0, #2
        bl      sys_mmap_anon
        tbnz    x0, #63, 9f
        str     x0, [x24, #KP_IDS]
5:
        ldr     x1, [x23, #CTX_BUF_PROMPT]      // (the same ids)
        lsl     x2, x21, #2
        bl      km_bytes
        LDQ     x13, kc_bytes
        cbz     x13, 7f
        LDQ     x0, kc_mem
        cbnz    x0, 6f
        lsl     x0, x13, #2                     // KC_MAX
        bl      sys_mmap_anon
        tbnz    x0, #63, 9f
        STQ     x0, kc_mem
6:
        mov     x1, x27
        LDQ     x2, kc_bytes
        bl      km_bytes
        ADDR    x9, kc_pos
        stp     x22, xzr, [x9]
        stp     xzr, xzr, [x9, #16]
7:
        ADDR    x9, g_kv_half                   // a head's rows are together, a strip for each, K's and then V's
        ldr     x25, [x9]
        ldr     x26, [x23, #CTX_HEAD_DIM]       // bytes of a strip: a row for each position (transformer.s KVHALF); how many
        ldr     x9, [x23, #CTX_MAX_SEQ]         // strips there are is the family's business
        mul     x26, x26, x9
        lsl     x26, x26, #2
        LDQ     x10, g_kv_f16
        cmp     x10, #2
        b.eq    71f
        lsr     x26, x26, x10
        b       72f
71:
        lsr     x10, x26, #6                    // (8-bit rows and their scales)
        add     x26, x10, x26, lsr #2
72:
        ldr     x9, [x23, #CTX_MAX_SEQ]
        udiv    x9, x26, x9
        mul     x21, x9, x21                    // and of these rows in it
        lsl     x25, x25, #1                    // K and V; a strip's place in them
        mov     x22, #0
8:
        ADDR    x9, km_kv
        add     x10, x9, x20, lsl #4
        add     x11, x9, x19, lsl #4
        lsr     x12, x25, #1
        subs    x13, x22, x12
        b.lo    81f
        ldr     x0, [x10, #8]
        ldr     x1, [x11, #8]
        b       82f
81:
        mov     x13, x22
        ldr     x0, [x10]
        ldr     x1, [x11]
82:
        add     x0, x0, x13
        add     x1, x1, x13
        mov     x2, x21
        bl      km_bytes
        add     x22, x22, x26
        cmp     x22, x25
        b.lo    8b
        ldr     x9, [x23, #CTX_MAX_SEQ]         // (tokens again)
        udiv    x9, x26, x9
        udiv    x21, x21, x9
        str     x21, [x24, #KP_N]
        mov     x9, #1
        str     x9, [x24, #KP_HELD]
        ADDR    x9, km_hw
        str     x21, [x9, x20, lsl #3]
        ADDR    x9, km_kv                       // read with the rotary factors of the first one (longrope.inc)
        add     x10, x9, x19, lsl #4
        ldr     x0, [x10]
        add     x10, x9, x20, lsl #4
        ldr     x1, [x10]
        bl      lr_copy
        ADDR    x12, kp_who
        ldp     q0, q1, [x12]
        add     x12, x24, #KP_OWNER
        stp     q0, q1, [x12]
        mov     x0, x19                         // its last message's end, if that is in it
        bl      kp_ptr
        ldr     x9, [x0, #KP_END]
        cmp     x9, x21
        csel    x9, x9, xzr, ls
        str     x9, [x24, #KP_END]
9:
        ldr     x27, [sp, #80]
        ldp     x25, x26, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #96
        ret
        .size km_copy, . - km_copy

// km_bytes(x0 to, x1 from, x2 bytes).  Leaf; clobbers x0-x2, x9, q0-q3
        .type km_bytes, %function
km_bytes:
        subs    x2, x2, #64
        b.lo    2f
1:
        ldp     q0, q1, [x1], #32
        ldp     q2, q3, [x1], #32
        stp     q0, q1, [x0], #32
        stp     q2, q3, [x0], #32
        subs    x2, x2, #64
        b.hs    1b
2:
        adds    x2, x2, #64
        b.eq    4f
3:
        ldrb    w9, [x1], #1
        strb    w9, [x0], #1
        subs    x2, x2, #1
        b.ne    3b
4:
        ret
        .size km_bytes, . - km_bytes

// void km_done(x0 cache, x1 = tokens that were written into it, or more): its request is over; km_trim when the answer is out.  Leaf
        .type km_done, %function
km_done:
        LDQ     w10, km_n
        cmp     w10, #1
        b.ls    1f
        ADDR    x11, km_hw
        ldr     x12, [x11, x0, lsl #3]
        cmp     x12, x1
        csel    x12, x12, x1, hs
        str     x12, [x11, x0, lsl #3]
        LDQ     x12, km_tick
        add     x12, x12, #1
        STQ     x12, km_tick
        ADDR    x11, km_use
        str     x12, [x11, x0, lsl #3]
        ADDR    x11, km_busy
        mov     w12, #KM_ENDED
        str     w12, [x11, x0, lsl #2]
        STQ     w12, km_due
1:      ret
        .size km_done, . - km_done

// km_size(x0 cache) -> x0 = bytes that it takes, rows and copies.  Leaf; clobbers x9-x12
        .type km_size, %function
km_size:
        ADDR    x10, km_hw
        ldr     x10, [x10, x0, lsl #3]
        LDQ     x11, km_row
        mul     x10, x10, x11
        LDQ     w11, km_cur
        cmp     x0, x11
        b.ne    1f
        LDQ     x12, kc_mem
        b       2f
1:
        ADDR    x11, (km_kc + KC_WMEM * 8)
        mov     x12, #(KC_WORDS * 8)
        mul     x12, x0, x12
        ldr     x12, [x11, x12]
2:
        LDQ     x11, kc_bytes
        cmp     x12, #0
        csel    x11, x11, xzr, ne
        add     x0, x10, x11, lsl #2            // KC_MAX
        ret
        .size km_size, . - km_size

// km_share(x0 cache) -> x0 = the share of the credential whose request was in it, or -1: it has none and there is none to give.  All are looked at
        .type km_share, %function
km_share:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        ADDR    x22, km_cred
        add     x22, x22, x0, lsl #5            // W_CRED
        bl      sys_clock_ns
        mov     x20, x0
        mov     x19, #-1
        LDQ     w21, km_shares
        cbz     w21, 31f                        // (no memory for any)
        ADDR    x10, km_who
        ADDR    x11, km_at
        ldp     x12, x13, [x22]
        ldp     x14, x15, [x22, #16]
        mov     x9, #0
1:
        ldp     x16, x17, [x10], #16
        ldp     x0, x1, [x10], #16
        eor     x16, x16, x12
        eor     x17, x17, x13
        eor     x0, x0, x14
        eor     x1, x1, x15
        orr     x16, x16, x17
        orr     x0, x0, x1
        orr     x16, x16, x0
        ldr     x17, [x11, x9, lsl #3]          // (0: nobody's)
        cmp     x17, #0
        cset    x17, eq
        orr     x16, x16, x17
        cmp     x16, #0
        csel    x19, x9, x19, eq
        add     x9, x9, #1
        cmp     x9, x21
        b.lo    1b
        tbz     x19, #63, 8f
        mov     x9, #0                          // one that nobody has, or the one that is idle for the longest time
        mov     x12, #-1
        ADDR    x14, km_sh
        ADDR    x15, km_busy
        ADDR    x17, km_n
        ldr     w17, [x17]
2:
        mov     x10, #0                         // (not one with a request that runs)
21:
        ldr     w16, [x14, x10, lsl #2]
        sub     w16, w16, #1
        cmp     w16, w9
        b.ne    22f
        ldr     w16, [x15, x10, lsl #2]
        cbnz    w16, 23f
22:
        add     x10, x10, #1
        cmp     x10, x17
        b.lo    21b
        ldr     x13, [x11, x9, lsl #3]
        cmp     x13, x12
        csel    x12, x13, x12, lo
        csel    x19, x9, x19, lo
23:
        add     x9, x9, #1
        cmp     x9, x21
        b.lo    2b
        tbnz    x19, #63, 31f
        cbz     x12, 3f
        sub     x12, x20, x12
        LDQ     x13, km_idle
        cmp     x12, x13
        cset    x0, hs
        SP_CALL sp_least
        cbnz    x0, 3f
31:
        mov     x0, #-1
        b       9f
3:
        mov     x21, #0                         // what is in it goes
4:
        ADDR    x9, km_sh
        ldr     w9, [x9, x21, lsl #2]
        sub     w9, w9, #1
        cmp     w9, w19
        b.ne    5f
        mov     x0, x21
        bl      km_wipe
5:
        add     x21, x21, #1
        LDQ     w10, km_n
        cmp     x21, x10
        b.lo    4b
        ldp     q0, q1, [x22]
        ADDR    x9, km_who
        add     x9, x9, x19, lsl #5             // W_CRED
        stp     q0, q1, [x9]
8:
        ADDR    x11, km_at
        str     x20, [x11, x19, lsl #3]
        mov     x0, x19
9:
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size km_share, . - km_share

// void km_trim(void): what the rules at the top say, for each request that has ended since the last time, once its answer is out
        .type km_trim, %function
km_trim:
        LDQ     w9, km_due
        cbnz    w9, 1f
        ret
1:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        STQ     wzr, km_due
        ADDR    x25, km_sh
        mov     x19, #0
11:
        ADDR    x9, km_busy
        ldr     w10, [x9, x19, lsl #2]
        cmp     w10, #KM_ENDED
        b.ne    9f
        str     wzr, [x9, x19, lsl #2]
        mov     x0, x19
        bl      kp_ptr
        ldr     x9, [x0, #KP_N]
        cbz     x9, 7f
        mov     x0, x19
        bl      km_share                        // (one that is in a share is in its credential's: that is a part of the owner)
        add     w20, w0, #1
        cbz     w20, 6f
        str     w20, [x25, x19, lsl #2]
        mov     x0, x19
        bl      km_size
        LDQ     x10, km_budget
        cmp     x0, x10
        b.hi    6f
2:
        mov     x21, #0                         // the share's bytes,
        mov     x22, #0                         // how many
        mov     x23, #-1                        // and the one whose last use is the longest ago, but not this request's
        mov     x24, #-1
        mov     x13, #0
3:
        ldr     w9, [x25, x13, lsl #2]
        cmp     w9, w20
        b.ne    4f
        mov     x0, x13
        bl      km_size
        add     x21, x21, x0
        add     x22, x22, #1
        cmp     x13, x19
        b.eq    4f
        ADDR    x9, km_busy
        ldr     w9, [x9, x13, lsl #2]
        cbnz    w9, 4f
        ADDR    x9, km_use
        ldr     x9, [x9, x13, lsl #3]
        cmp     x9, x24
        csel    x24, x9, x24, lo
        csel    x23, x13, x23, lo
4:
        add     x13, x13, #1
        LDQ     w10, km_n
        cmp     x13, x10
        b.lo    3b
        LDQ     w10, km_quota
        cmp     x22, x10
        b.hi    5f
        LDQ     x10, km_budget
        cmp     x21, x10
        b.hi    5f
        bl      mem_avail
        LDQ     x10, km_floor
        cmp     x0, x10
        cset    x0, hs
        SP_CALL sp_least
        cbnz    x0, 9f
5:
        tbnz    x23, #63, 6f
        mov     x0, x23
        bl      km_wipe
        b       2b
7:                                              // nothing is kept in it; its memory, if it has any, is there for the next one
        str     wzr, [x25, x19, lsl #2]
        ADDR    x9, km_hw
        ldr     x9, [x9, x19, lsl #3]
        cbz     x9, 9f
6:
        mov     w10, #KM_LOOSE
        str     w10, [x25, x19, lsl #2]
9:
        add     x19, x19, #1
        LDQ     w10, km_n
        cmp     x19, x10
        b.lo    11b
        ldr     x25, [sp, #64]
        ldp     x23, x24, [sp, #48]
        ldp     x21, x22, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #80
        ret
        .size km_trim, . - km_trim

// void km_other(x0 = its tokens): a request comes that isn't a GENERATE; it has a cache in which nothing is kept
        .type km_other, %function
km_other:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x0, [sp, #16]
        STQ     wzr, kp_own
        bl      km_start
        ldr     x1, [sp, #16]
        LDQ     x9, g_chat_pos
        add     x1, x1, x9
        LDQ     w0, km_cur
        bl      km_done
        LDQ     w0, km_cur
        bl      kp_drop
        ldp     x29, x30, [sp], #32
        ret
        .size km_other, . - km_other
