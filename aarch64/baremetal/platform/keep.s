// ============================================================================
// keep.s -- kept prompts (server/README.md "The next message of a chat"): whose
// prompt a chat request brings, and which engine slot it gets. The engine keeps
// the last prompt of a slot for its owner and compares the tokens itself, so a
// slot chosen badly costs time and never an answer's bytes.
//
//   keep_owner(x0 = gen_req, x1 = tcb, x2 = where its 32 bytes go)
//                      its GR_OWNER: a digest of its prompt_cache_key
//                      and, on an image without a token, of the client's
//                      address, unless the key is one that nobody guesses; or
//                      0: nothing is kept for it (prompt_cache=, Cache-Control)
//   keep_slot(x0 = gen_req) -> x0 = a free engine slot, or -1
//   keep_ran(x0 = gen_req, x1 = slot)   the slot has it now
//
//   keep_note()        which setting holds, and a line that says so: prompt_cache=
//                      in LLM.CFG, or TIE_PROMPT_CACHE in the user data where that
//                      is stricter (LLM.CFG is measured, the user data isn't)
//   keep_models()      the same for GET /v1/models: ,"prompt_cache":".."
//
// With one token for everybody all owners are one, so a slot is chosen by what
// is in it: the one whose last request's messages are the first of this one,
// then one whose first long message begins the same, then the one that has been
// idle for the longest time, an empty one first.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    KEY_OPEN_MIN,   32              // a shorter key can be guessed: the address counts too
        .equ    KEEP_START,     1024            // bytes that a long message is known by
        .equ    KS_OWNER,       0               // a slot's record
        .equ    KS_ALL,         32              // hash of all messages of its last request
        .equ    KS_START,       40              // of the first long one's start, 0: none
        .equ    KS_SEQ,         48              // when that was, 0: never
        .equ    KS_SHIFT,       6

        .text
        .global keep_owner, keep_slot, keep_ran, keep_note, keep_models, g_anew, g_keep_mode

        .type keep_note, %function
keep_note:
        ENTER
        bl      engine_keeps
        cbz     x0, 9f                          // g_keep_mode stays 0: nothing is kept, and nothing said
        bl      cfg_keep                        // (cfg_check has seen it: one of the three)
        mov     x19, x0
        ADRL    x20, s_by_default
        ADRL    x9, g_cfg
        ldr     x9, [x9, #CFG_PROMPT_CACHE]
        cbz     x9, 1f
        ADRL    x20, s_by_cfg
1:      LDG     x21, g_md_keep
        cbz     x21, 4f
        tbz     x21, #63, 2f
        KPUTS   "kept prompts: TIE_PROMPT_CACHE in the user data is not token, key or off: taken as off\n"
        mov     x21, #KEEP_OFF                  // (whoever wrote it wanted something else than the default)
2:      cmp     x21, x19
        b.eq    4f
        b.hi    3f
        KPUTS   "kept prompts: TIE_PROMPT_CACHE in the user data is less strict than LLM.CFG: ignored\n"
        b       4f
3:      mov     x19, x21
        ADRL    x20, s_by_md
4:      STG     x19, g_keep_mode
        KPUTS   "kept prompts: "
        bl      keep_name
        bl      kputs
        mov     x0, x20
        bl      kputs
9:      LEAVE
        .size keep_note, . - keep_note

// keep_name() -> x0 = g_keep_mode's word (not 0). Leaf; clobbers x9, x10
        .type keep_name, %function
keep_name:
        LDG     x9, g_keep_mode
        sub     x9, x9, #1
        mov     x10, #KEEP_NAME
        ADRL    x0, keep_names
        madd    x0, x9, x10, x0
        ret
        .size keep_name, . - keep_name

        .type keep_models, %function
keep_models:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDG     x9, g_keep_mode
        cbz     x9, 9f
        ADRL    x0, s_mode_a
        bl      ob_s
        bl      keep_name
        bl      ob_s
        ADRL    x0, s_mode_b
        bl      ob_s
9:      ldp     x29, x30, [sp], #16
        ret
        .size keep_models, . - keep_models

        .type keep_owner, %function
keep_owner:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        str     xzr, [x19, #GR_OWNER]
        mov     x9, #-1
        str     x9, [x19, #GR_CACHED]
        LDG     x9, g_anew
        cbnz    x9, 9f
        LDG     x0, g_keep_mode
        cbz     x0, 9f
        cmp     x0, #KEEP_OFF
        b.eq    9f
        ADRL    x9, c_ckey
        ldr     x10, [x9, #8]                   // the key's length
        ADRL    x9, g_cfg
        ldr     x11, [x9, #CFG_TOKEN]
        mov     x12, #0
        cbnz    x10, 1f
        cmp     x0, #KEEP_TOKEN
        b.ne    9f
1:      cbnz    x11, 2f
        cmp     x10, #KEY_OPEN_MIN
        b.hs    2f
        cmp     x0, #KEEP_TOKEN
        b.ne    9f
        ldr     w12, [x20, #T_PEER_IP]
2:      stp     x10, x12, [sp, #48]
        ADRL    x0, ks_sha
        bl      sha256_init
        ADRL    x0, ks_sha
        add     x1, sp, #48
        mov     x2, #16
        bl      sha256_update
        ADRL    x9, c_ckey
        ldp     x1, x2, [x9]
        ADRL    x0, ks_sha
        bl      sha256_update
        ADRL    x0, ks_sha
        mov     x1, x21
        bl      sha256_final
        str     x21, [x19, #GR_OWNER]
9:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #64
        ret
        .size keep_owner, . - keep_owner

// keep_find(x0 = an owner, x1 = KS_ALL or KS_START, x2 = the hash there) -> x0 =
// a free slot whose last request is so, or -1. Leaf; clobbers x9-x17.
        .type keep_find, %function
keep_find:
        ldp     x14, x15, [x0]
        ldp     x16, x17, [x0, #16]
        ADRL    x10, g_ks
        LDG     x11, g_api_slots, x9
        ADRL    x12, g_slot_job
        mov     x0, #0
1:      cmp     x0, x11
        b.hs    8f
        ldr     x9, [x12, x0, lsl #3]
        cbnz    x9, 2f
        ldr     x9, [x10, #KS_SEQ]
        cbz     x9, 2f
        ldr     x9, [x10, x1]
        cmp     x9, x2
        b.ne    2f
        ldp     x9, x13, [x10, #KS_OWNER]
        cmp     x9, x14
        ccmp    x13, x15, #0, eq
        b.ne    2f
        ldp     x9, x13, [x10, #KS_OWNER + 16]
        cmp     x9, x16
        ccmp    x13, x17, #0, eq
        b.eq    9f
2:      add     x10, x10, #1 << KS_SHIFT
        add     x0, x0, #1
        b       1b
8:      mov     x0, #-1
9:      ret
        .size keep_find, . - keep_find

        .type keep_slot, %function
keep_slot:
        ENTER   32
        mov     x19, x0
        mov     x23, #-1                        // the slot
        ADRL    x9, g_ks_new
        stp     xzr, xzr, [x9]
        // the one that has been idle for the longest time; none: nothing else to find out
        ADRL    x10, g_ks
        LDG     x11, g_api_slots
        ADRL    x12, g_slot_job
        mov     x13, #-1
        mov     x14, #0
1:      cmp     x14, x11
        b.hs    2f
        ldr     x9, [x12, x14, lsl #3]
        cbnz    x9, 11f
        ldr     x9, [x10, #KS_SEQ]
        cmp     x9, x13
        csel    x13, x9, x13, lo
        csel    x23, x14, x23, lo
11:     add     x10, x10, #1 << KS_SHIFT
        add     x14, x14, #1
        b       1b
2:      tbnz    x23, #63, 9f
        ldr     x24, [x19, #GR_OWNER]
        cbz     x24, 9f
        ldr     w9, [x19, #GR_KIND]
        cbnz    w9, 9f
        ldp     x20, x21, [x19, #GR_NMSG]       // and GR_MSGS
        mov     x22, #0                         // hash of the messages so far
        mov     x25, #0                         // the first long one's start
        mov     x26, #-1                        // the slot that has them
3:      cbz     x20, 6f
        ldp     x1, x2, [x21, #MSG_TEXT]        // and MSG_LEN
        ADRL    x0, g_net_key
        bl      siphash24
        ldr     x9, [x21, #MSG_ROLE]
        ldr     x10, [x21, #MSG_LEN]
        stp     x22, x9, [sp, #96]
        stp     x0, x10, [sp, #112]
        cbnz    x25, 4f
        cmp     x10, #KEEP_START
        b.lo    4f
        ldr     x1, [x21, #MSG_TEXT]
        mov     x2, #KEEP_START
        ADRL    x0, g_net_key
        bl      siphash24
        mov     x25, x0
4:      ADRL    x0, g_net_key
        add     x1, sp, #96
        mov     x2, #32
        bl      siphash24
        mov     x22, x0
        mov     x0, x24
        mov     x1, #KS_ALL
        mov     x2, x22
        bl      keep_find
        cmp     x0, #0
        csel    x26, x26, x0, lt
        add     x21, x21, #MSG_SIZE
        sub     x20, x20, #1
        b       3b
6:      ADRL    x9, g_ks_new
        stp     x22, x25, [x9]
        tbz     x26, #63, 7f
        cbz     x25, 9f
        mov     x0, x24
        mov     x1, #KS_START
        mov     x2, x25
        bl      keep_find
        mov     x26, x0
        tbnz    x26, #63, 9f
7:      mov     x23, x26
9:      mov     x0, x23
        LEAVE   32
        .size keep_slot, . - keep_slot

        .type keep_ran, %function
keep_ran:
        ADRL    x10, g_ks
        add     x10, x10, x1, lsl #KS_SHIFT
        LDG     x9, g_ks_seq
        add     x9, x9, #1
        STG     x9, g_ks_seq
        ldr     x11, [x0, #GR_OWNER]
        ldr     w12, [x0, #GR_KIND]
        cbz     x11, 1f
        cbnz    w12, 1f
        ldp     q0, q1, [x11]
        stp     q0, q1, [x10, #KS_OWNER]
        ADRL    x11, g_ks_new
        ldp     x12, x13, [x11]
        stp     x12, x13, [x10, #KS_ALL]        // and KS_START
        str     x9, [x10, #KS_SEQ]
        ret
1:      str     xzr, [x10, #KS_SEQ]             // nothing is kept of this one
        ret
        .size keep_ran, . - keep_ran

        .section .rodata
keep_names:     .ascii "token\0key\0\0\0off\0\0\0" // KEEP_NAME bytes each
s_by_default:   .asciz " (the default)\n"
s_by_cfg:       .asciz " (prompt_cache= in LLM.CFG)\n"
s_by_md:        .asciz " (TIE_PROMPT_CACHE in the user data)\n"
s_mode_a:       .asciz ",\"prompt_cache\":\""
s_mode_b:       .asciz "\""

        .bss
        .balign 16
g_ks:   .skip   MAX_SLOTS << KS_SHIFT
ks_sha: .skip   SHA_SIZE
g_ks_seq: .skip 8
g_ks_new: .skip 16                              // the request that keep_slot looked at: KS_ALL, KS_START
g_keep_mode: .skip 8                            // KEEP_*; 0: not settled, or the engine keeps none
g_anew: .skip   8                               // the request's Cache-Control: read its prompt whole (http.s)
