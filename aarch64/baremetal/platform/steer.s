// ============================================================================
// steer.s -- steering (docs/STEERING.md, docs/BAREMETAL.md "Steering"): steer= in LLM.CFG names a file beside the
// model, which `tie build` made from steering files (server/internal/steer/image.go; shared/steer_rules.inc has its
// layout), and steer_sha256= its fingerprint. The engine gets the list in it, and a request that picks one of its files
// brings a number and strengths, as in the server.
//
//   st_load() -> x0 = 0 (also with steering off: steering=0, or none of the three), or the message: nothing is loaded or
//     served then.
//                Before ExitBootServices
//   st_read()    the cursor on the value of "steering", which isn't null -> x0 = 0, or 1: malformed
//   st_pick() -> x0 = 0, or why this request can't have what it asks for: in g_st_file, g_st_alpha
//   st_rest() -> the same for a route where nobody can choose: the default
//   st_put(x0 = gen_req)    that into the request
//   st_size(x0 = gen_req) -> x0 = bytes that st_block will write, 0: it isn't steered
//   st_block(x0 = where, x1 = gen_req) -> x0 = behind the block of an engine's frame (WF_STEER)
//   st_receipt(x0 = gen_req), st_models()   their member at g_ob; nothing without steer=. With steering=0 the receipt's is "none"
// A port of server/steer.go. x86/baremetal/platform/steer.asm is the same.
// ============================================================================

        .arch   armv8.2-a
        .equ    REQ_MACROS, 1
        .include "bm.inc"
.macro  KP_NOTE text:vararg
.endm
.macro  KP_RULE name, value
        .equ    \name, \value
.endm
        .include "steer_rules.inc"

        .equ    S_ASKED,        0               // g_said: "steering" of the request that is being read
        .equ    S_FLAGS,        4
        .equ    S_NAME,         8
        .equ    S_NAME_LEN,     16
        .equ    S_STRENGTH,     24
        .equ    SAID_SIZE,      32
        .equ    SAID_WRONG,     1               // what it said: neither a name nor an object of the two
        .equ    SAID_NO_NUMBER, 2               // its strength is something else than a number
        .equ    SAID_STRENGTH,  4

        .text
        .global st_load, st_read, st_pick, st_rest, st_put, st_size, st_block, st_receipt, st_models, st_proof, st_evidence
        .global g_st_pack, g_st_taken

// ---- at the start -----------------------------------------------------------
        .type st_load, %function
st_load:
        ENTER   SHA_SIZE + 40
        ADRL    x19, g_cfg
        ldp     x0, x1, [x19, #CFG_STEER]
        ldr     x9, [x19, #CFG_STEERING]
        cbz     x9, 7f
        ldrb    w10, [x9]
        cbz     w10, 6f
        ldrb    w9, [x9, #1]                    // 0 or 1, and nothing behind it
        orr     w10, w10, w9, lsl #8
        cmp     w10, #'0'
        b.eq    5f
6:      ADRL    x22, s_switch
        cmp     w10, #'1'
        b.ne    8f
.if STEERING
        ADRL    x22, s_no_file
        cbz     x0, 8f
        bl      efi_slurp
        ADRL    x22, s_unread
        cmp     x0, #0
        b.le    8f
        mov     x20, x0
        mov     x21, x1
        add     x0, sp, #96 + 40                // its fingerprint is the one in LLM.CFG
        bl      sha256_init
        add     x0, sp, #96 + 40
        mov     x1, x20
        mov     x2, x21
        bl      sha256_update
        add     x0, sp, #96 + 40
        add     x1, sp, #96
        bl      sha256_final
        ADRL    x22, s_other
        ldr     x9, [x19, #CFG_STEER_SHA]
        cbz     x9, 8f
        add     x10, sp, #96
        mov     x11, #64
1:      ldrb    w12, [x10]                      // the high digit, then the low one
        tbnz    x11, #0, 2f
        lsr     w12, w12, #4
        b       3f
2:      and     w12, w12, #15
        add     x10, x10, #1
3:      add     w13, w12, #'0'
        add     w14, w12, #'a' - 10
        cmp     w12, #10
        csel    w13, w13, w14, lo
        ldrb    w14, [x9], #1                   // (never past the end of a short one: its zero byte is no digit)
        cmp     w13, w14
        b.ne    8f
        subs    x11, x11, #1
        b.ne    1b
        ldrb    w14, [x9]
        cbnz    w14, 8f
        mov     x0, x20
        mov     x1, x21
        bl      st_whole
        ADRL    x22, s_broken
        cbz     x0, 8f
        STG     x20, g_st_pack
        mov     x0, #0
        b       9f
.else
        ADRL    x22, s_off
        b       8f
.endif
5:      cmp     x0, #0                          // steering=0: the file of steer= doesn't steer, and receipts say so
        cset    x9, ne
        STG     x9, g_st_off
        mov     x0, #0
        b       9f
7:      ADRL    x22, s_off                      // a file, or its fingerprint, and no steering=1: somebody expects steered answers
        orr     x0, x0, x1
        cbz     x0, 9f
8:      mov     x0, x22
9:      LEAVE   SHA_SIZE + 40
        .size st_load, . - st_load

.if STEERING
// st_whole(x0 = the file, x1 = its bytes) -> x0 = 1: everything that it leads to is in it. Leaf
st_whole:
        mov     x9, x0
        mov     x0, #0
        cmp     x1, #STEER_PACK + STEER_PACK_FILE
        b.lo    9f
        ADRL    x10, s_magic
        ldr     x10, [x10]
        ldr     x11, [x9]
        cmp     x10, x11
        b.ne    9f
        ldr     w10, [x9, #8]
        cmp     w10, #1
        b.ne    9f
        add     x10, x9, x1                     // every text ends
        ldrb    w10, [x10, #-1]
        cbnz    w10, 9f
        ldr     w11, [x9, #SK_FILES]
        sub     w10, w11, #1
        cmp     w10, #STEER_FILES
        b.hs    9f
        ldr     w10, [x9, #SK_DEFAULT]
        cmp     w10, w11
        b.hi    9f
        ldr     x10, [x9, #SK_LIST]             // the list: a multiple of 64, and all of it
        tst     x10, #63
        b.ne    9f
        cmp     x10, x1
        b.hs    9f
        sub     x12, x1, x10
        ldr     x10, [x9, #SK_LIST_LEN]
        cmp     x10, x12
        b.hs    9f
        .irp    at, SK_MODELS, SK_NAMES, SK_DIGEST, SK_PROOF
        ldr     x10, [x9, #\at]
        cmp     x10, x1
        b.hs    9f
        .endr
        mov     w10, #STEER_PACK
        add     x10, x10, x11, lsl #6           // STEER_PACK_FILE
        cmp     x10, x1
        b.hi    9f
        add     x13, x9, #STEER_PACK
1:
        ldr     x10, [x13, #SR_NAME]            // (a name is as long as it says, and its zero byte comes after it)
        subs    x12, x1, x10
        b.ls    9f
        ldr     w10, [x13, #SR_NAME_LEN]
        cmp     x10, x12
        b.hs    9f
        .irp    at, SR_HEAD, SR_TAIL, SR_LIMIT_TEXT
        ldr     x10, [x13, #\at]
        cmp     x10, x1
        b.hs    9f
        .endr
        ldr     w10, [x13, #SR_COUNT]
        cmp     w10, #4095
        b.hi    9f
        subs    x12, x1, x10, lsl #4
        b.lo    9f
        ldr     x10, [x13, #SR_SCALES]
        cmp     x10, x12
        b.hi    9f
        add     x13, x13, #STEER_PACK_FILE
        subs    w11, w11, #1
        b.ne    1b
        mov     x0, #1
9:      ret

.endif
// ---- a request --------------------------------------------------------------
        .type st_begin, %function
st_begin:
        ADRL    x0, g_said
        stp     xzr, xzr, [x0]
        stp     xzr, xzr, [x0, #16]
        ret
        .size st_begin, . - st_begin

        .type st_read, %function
st_read:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        bl      st_begin                        // (named twice: the last one counts)
        ADRL    x19, g_said
        mov     w9, #1
        str     w9, [x19, #S_ASKED]
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.eq    .Lname
        cmp     w9, #'{'
        b.eq    .Lobject
        mov     w9, #SAID_WRONG
        str     w9, [x19, #S_FLAGS]
        bl      js_skip
        cbnz    x0, .Lbad_json
        b       .Lok
.Lname: bl      js_str
        cbz     x0, .Lbad_json
        stp     x0, x1, [x19, #S_NAME]
        b       .Lok
.Lobject:
        add     x26, x26, #1
        WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'}'
        b.ne    .Lkey
        add     x26, x26, #1
        b       .Lok
.Lkey:  WS
        bl      js_str
        cbz     x0, .Lbad_json
        mov     x20, x0
        mov     x21, x1
        WS
        EXPECT  ':'
        WS
        KEY     "name", .Lk_name
        KEY     "strength", .Lk_strength
.Lwrong:
        ldr     w9, [x19, #S_FLAGS]
        orr     w9, w9, #SAID_WRONG
        str     w9, [x19, #S_FLAGS]
.Lskip: bl      js_skip
        cbnz    x0, .Lbad_json
.Lnext: WS
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26], #1
        cmp     w9, #','
        b.eq    .Lkey
        cmp     w9, #'}'
        b.ne    .Lbad_json
.Lok:   mov     x0, #0
.Lret:  ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
.Lbad_json:
        mov     x0, #1
        b       .Lret
.Lk_name:
        str     xzr, [x19, #S_NAME]
        bl      js_null
        cbnz    x0, .Lnext
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'"'
        b.ne    .Lwrong
        bl      js_str
        cbz     x0, .Lbad_json
        stp     x0, x1, [x19, #S_NAME]
        b       .Lnext
.Lk_strength:
        ldr     w9, [x19, #S_FLAGS]
        and     w9, w9, #SAID_WRONG
        str     w9, [x19, #S_FLAGS]
        bl      js_null
        cbnz    x0, .Lnext
        cmp     x26, x27
        b.hs    .Lbad_json
        ldrb    w9, [x26]
        cmp     w9, #'-'
        b.eq    1f
        sub     w9, w9, #'0'
        cmp     w9, #9
        b.ls    1f
        ldr     w9, [x19, #S_FLAGS]
        orr     w9, w9, #SAID_NO_NUMBER
        str     w9, [x19, #S_FLAGS]
        b       .Lskip
1:      bl      js_num
        cbz     x1, .Lbad_json
        str     d0, [x19, #S_STRENGTH]
        ldr     w9, [x19, #S_FLAGS]
        orr     w9, w9, #SAID_STRENGTH
        str     w9, [x19, #S_FLAGS]
        b       .Lnext
        .size st_read, . - st_read
        .ltorg

        .type st_rest, %function
st_rest:
        STG     xzr, g_st_file                  // and g_st_alpha
        LDG     w9, g_said                      // S_ASKED
        cbz     w9, st_default
        ADRL    x0, s_rest
        ret
st_default:                                     // x0 = 0. Leaf; clobbers x9-x12
        mov     x0, #0
        LDG     x9, g_st_pack
        cbz     x9, 1f
        ldr     w10, [x9, #SK_DEFAULT]
        cbz     w10, 1f
        add     x11, x9, x10, lsl #6            // STEER_PACK_FILE
        ldr     w11, [x11, #STEER_PACK - STEER_PACK_FILE + SR_ALPHA]
        ADRL    x12, g_st_file
        stp     w10, w11, [x12]
1:      ret
        .size st_rest, . - st_rest

        .type st_pick, %function
st_pick:
        ENTER
        STG     xzr, g_st_file
        LDG     x19, g_st_pack
        ADRL    x20, g_said
        ldp     w9, w21, [x20]                  // S_ASKED, S_FLAGS
        cbnz    w9, 1f
        bl      st_default
        b       9f
1:      ADRL    x0, s_no_files
.if STEERING
        cbz     x19, 9f
        ADRL    x0, s_fixed
        ldr     w9, [x19, #SK_FLAGS]
        tst     w9, #SKF_FIXED
        b.ne    9f
        ADRL    x0, s_form
        tst     w21, #SAID_WRONG
        b.ne    9f
        ldp     x22, x23, [x20, #S_NAME]
        cbz     x22, 9f
        ADRL    x0, s_number
        tst     w21, #SAID_NO_NUMBER
        b.ne    9f
        cmp     x23, #4
        b.ne    2f
        mov     x0, x22
        ADRL    x1, s_none
        mov     x2, #4
        bl      k_memeq
        cbz     x0, 2f
        ADRL    x0, s_none_strength
        tst     w21, #SAID_STRENGTH
        csel    x0, x0, xzr, ne
        b       9f
2:      mov     w24, #0                         // the file with this name, from 1
        add     x25, x19, #STEER_PACK - STEER_PACK_FILE
3:      ldr     w9, [x19, #SK_FILES]
        cmp     w24, w9
        b.hs    7f
        add     w24, w24, #1
        add     x25, x25, #STEER_PACK_FILE
        ldr     w9, [x25, #SR_NAME_LEN]
        cmp     x9, x23
        b.ne    3b
        ldr     x0, [x25, #SR_NAME]
        add     x0, x0, x19
        mov     x1, x22
        mov     x2, x23
        bl      k_memeq
        cbz     x0, 3b
        ldr     w9, [x25, #SR_ALPHA]
        tst     w21, #SAID_STRENGTH
        b.eq    6f
        ldr     d0, [x20, #S_STRENGTH]
        fabs    d1, d0
        mov     x9, #0x4059000000000000         // 100
        fmov    d2, x9
        fcmp    d1, d2
        b.gt    8f
        fcvt    s0, d0
        ldr     s1, [x25, #SR_LIMIT]            // between 0 and the largest one, which can be below 0
        fcmp    s1, #0.0
        b.mi    4f
        fcmp    s0, #0.0
        b.mi    8f
        fcmp    s0, s1
        b.gt    8f
        b       5f
4:      fcmp    s0, #0.0
        b.gt    8f
        fcmp    s0, s1
        b.mi    8f
5:      fmov    w9, s0
        tst     w9, #0x7FFFFFFF
        csel    w9, wzr, w9, eq                 // 0 has no sign here
6:      ADRL    x10, g_st_file
        stp     w24, w9, [x10]
        mov     x0, #0
        b       9f
7:      bl      m_reset
        ADRL    x0, s_unknown
        bl      m_s
        ldr     x0, [x19, #SK_NAMES]
        add     x0, x0, x19
        bl      m_s
        ADRL    x0, s_and_none
        bl      m_s
        bl      m_end
        b       9f
8:      bl      m_reset
        ADRL    x0, s_between
        bl      m_s
        ldr     x0, [x25, #SR_LIMIT_TEXT]
        add     x0, x0, x19
        bl      m_s
        ADRL    x0, s_for
        bl      m_s
        ldr     x0, [x25, #SR_NAME]
        add     x0, x0, x19
        bl      m_s
        bl      m_end
.else
        b       9f
.endif
9:      LEAVE
        .size st_pick, . - st_pick

        .type st_put, %function
st_put:                                         // leaf; clobbers x9, x10
        ADRL    x9, g_st_file
        ldp     w9, w10, [x9]
        str     w9, [x0, #GR_STEER]
        str     w10, [x0, #GR_STRENGTH]
        ret
        .size st_put, . - st_put

// ---- for the engine ---------------------------------------------------------
.if STEERING
        .type st_size, %function
st_size:                                        // leaf; clobbers x9, x10
        ldr     w9, [x0, #GR_STEER]
        mov     x0, #0
        cbz     w9, 1f
        LDG     x10, g_st_pack
        add     x10, x10, x9, lsl #6            // STEER_PACK_FILE
        ldr     w0, [x10, #STEER_PACK - STEER_PACK_FILE + SR_COUNT]
        lsl     x0, x0, #2
        add     x0, x0, #8
1:      ret
        .size st_size, . - st_size

        .type st_block, %function
st_block:                                       // leaf; clobbers x9-x13, d0-d4
        ldr     w9, [x1, #GR_STEER]
        ldr     s1, [x1, #GR_STRENGTH]
        fcvt    d1, s1
        LDG     x10, g_st_pack
        add     x11, x10, #STEER_PACK - STEER_PACK_FILE
        add     x11, x11, x9, lsl #6
        ldr     w12, [x11, #SR_COUNT]
        ldr     d2, [x11, #SR_DIVIDE]
        ldr     x13, [x11, #SR_SCALES]
        add     x13, x13, x10
        mov     w11, w12
1:      cbz     w11, 2f                         // strength x scale x scale, rounded, over what the engine keeps its stream divided by
        ldp     d3, d4, [x13], #16
        fmul    d0, d1, d3
        fmul    d0, d0, d4
        fcvt    s0, d0
        fcvt    d0, s0
        fdiv    d0, d0, d2
        fcvt    s0, d0
        str     s0, [x0], #4
        sub     w11, w11, #1
        b       1b
2:      stp     w12, w9, [x0], #8
        ret
        .size st_block, . - st_block

.else
        .type st_size, %function
        .type st_block, %function
st_size:                                        // no request is steered
        mov     x0, #0
        ret
st_block:
        udf     #0

.endif
// ---- what the image says ----------------------------------------------------
        .type st_receipt, %function
st_receipt:
        LDG     x9, g_st_pack
        cbnz    x9, 1f
        LDG     x9, g_st_off
        cbnz    x9, 5f
        ret
5:      stp     x29, x30, [sp, #-16]!
        ADRL    x0, s_member
        bl      ob_s
        ADRL    x0, s_said_none
        bl      ob_s
        ldp     x29, x30, [sp], #16
        ret
.if STEERING
1:      stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x9
        mov     x20, x0
        ADRL    x0, s_member
        bl      ob_s
        ldr     w9, [x20, #GR_STEER]
        cbnz    w9, 2f
        ADRL    x0, s_said_none
        bl      ob_s
        b       3f
2:      add     x21, x19, #STEER_PACK - STEER_PACK_FILE
        add     x21, x21, x9, lsl #6
        ldr     x0, [x21, #SR_HEAD]
        add     x0, x0, x19
        bl      ob_s
        ldr     w0, [x20, #GR_STRENGTH]
        bl      ob_f32
        ldr     x0, [x21, #SR_TAIL]
        add     x0, x0, x19
        bl      ob_s
3:      ldr     w9, [x19, #SK_FLAGS]
        tst     w9, #SKF_FIXED
        b.ne    4f
        ADRL    x0, s_list
        bl      ob_s
        ldr     x0, [x19, #SK_DIGEST]
        add     x0, x0, x19
        bl      ob_s
        ADRL    x0, s_quote
        bl      ob_s
4:      ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
.else
1:      udf     #0
.endif
        .size st_receipt, . - st_receipt

.if STEERING
        .type st_models, %function
        .type st_evidence, %function
st_models:
        LDG     x9, g_st_pack
        cbnz    x9, 1f
        ret
1:      ADRL    x0, s_member
2:      stp     x29, x30, [sp, #-16]!           // the member x0 and what /v1/models says
        mov     x29, sp
        bl      ob_s
        LDG     x9, g_st_pack
        ldr     x0, [x9, #SK_MODELS]
        add     x0, x0, x9
        bl      ob_s
        ldp     x29, x30, [sp], #16
        ret
        .size st_models, . - st_models
st_evidence:
        LDG     x9, g_st_pack
        cbnz    x9, 1f
        ret
1:      ldr     w9, [x9, #SK_FLAGS]
        ADRL    x0, s_member
        ADRL    x10, s_files
        tst     w9, #SKF_FIXED
        csel    x0, x10, x0, eq
        b       2b
        .size st_evidence, . - st_evidence

        .type st_proof, %function
st_proof:
        LDG     x9, g_st_pack
        cbnz    x9, 1f
        mov     x0, #0
        ret
1:      stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        ldr     x0, [x9, #SK_PROOF]
        add     x0, x0, x9
        str     x0, [sp, #16]
        bl      k_strlen
        mov     x1, x0
        ldr     x0, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size st_proof, . - st_proof

.else
        .type st_models, %function
        .type st_evidence, %function
        .type st_proof, %function
st_models:
st_evidence:
        ret
st_proof:
        mov     x0, #0
        ret

.endif
        .section .rodata
        .balign 8
.if STEERING
s_magic:        .ascii "TIESTPAK"
s_none:         .ascii "none"
s_off:          .asciz "error: steer= in LLM.CFG, and steering=1 is missing: with steering=0 nothing is steered\n"
s_no_file:      .asciz "error: steering=1 in LLM.CFG, and nothing says with which file: steer= names one\n"
.else
s_off:          .asciz "error: LLM.CFG has steering=1 or a steering file, and this image was built without steering: tie build --steering makes one that has the module\n"
.endif
s_switch:       .asciz "error: steering= in LLM.CFG: 0 or 1\n"
.if STEERING
s_unread:       .asciz "error: steer= in LLM.CFG: the file isn't there or can't be read\n"
s_other:        .asciz "error: steer= in LLM.CFG: the file isn't the one that steer_sha256= names\n"
s_broken:       .asciz "error: steer= in LLM.CFG: not a file that tie build makes from steering files\n"
.endif
s_no_files:     .asciz "this server has no steering files to choose from"
.if STEERING
s_fixed:        .asciz "one steering file steers every request to this server, and a request can't change that"
s_form:         .asciz "steering must be a name, or {\"name\": \"...\", \"strength\": 0.5}"
s_number:       .asciz "steering.strength must be a number"
s_none_strength: .asciz "steering \"none\" has no strength"
.endif
s_rest:         .asciz "steering can be chosen in /v1/chat/completions and /v1/decide alone"
.if STEERING
s_unknown:      .asciz "no steering file has this name: there are "
s_and_none:     .asciz ", and none"
s_between:      .asciz "steering.strength must be between 0 and "
s_for:          .asciz " for "
.endif
s_member:       .asciz ",\"steering\":"
.if STEERING
s_files:        .asciz ",\"steering_files\":"
.endif
s_said_none:    .asciz "\"none\""
.if STEERING
s_list:         .asciz ",\"steering_list\":\""
s_quote:        .asciz "\""
.endif

        .bss
        .balign 8
g_st_pack:      .skip 8                         // steer='s file, or 0
g_st_taken:     .skip 8                         // 1: the engine has said that it steers by the list
g_st_off:       .skip 8                         // 1: steer= names a file, and steering=0

// of the request that is being read (bm.inc)
        .section request, "aw", %nobits
        .balign 16
g_said:         .skip SAID_SIZE
        .balign 8
g_st_file:      .skip 4                         // what it gets: a file, from 1, 0: none
g_st_alpha:     .skip 4                         // and its strength
