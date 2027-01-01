// ============================================================================
// gpu/metal/draft.s -- guess-ahead with the model's own guessing layer (qwen35 and qwen35moe files with nextn_predict_layers 1;
// docs/USAGE.md "Guess-ahead")
//
// When guesses are made, and how many, is the CPU engines' rule and code: aarch64/guess.s with shared/guess_rules.inc, as they are.
// This file is what aarch64/mtp.inc and guess_rows.inc are there: it makes the layer's guesses, and a pass over the token given and
// the guesses behind it.  The worker gives a token and gets the next one's logits (dr_token); while its tokens are those that were
// guessed they are there already.
//
// The layer (runtime/ops/families/drafts35.inc, the program's "if DRAFT" part) reads the model's output at a position and the token
// that came next.  It runs by exact mode's kernels in both modes, over keys and values of its own whose position 0 is the answer's
// first: what it gives is a guess, and nothing here can change a logit of the model's.
//
// A pass has a row for each token.  Exact mode: the kernels for several rows, which have the same bytes (docs/EXACT.md); the running
// states go token by token.  Fast mode: the launches of a written token for each, side by side (lanes.s).  A running state has
// DR_LANES copies: each token of a pass leaves its own, and dr_keep says which one counts, so that a wrong guess is undone by a
// pointer.  Keys and values behind the text are written again before they are read.
//
// What a request leaves here goes at its end (dr_end): the layer's keys and values, the guesser's copy of its tokens, the guesses.
// ============================================================================
        .include "metal.inc"
        .include "ops.inc"
        .include "guess.inc"
.ifndef NVOPS
.macro  KP_NOTE text:vararg
.endm
.macro  KP_RULE name, value
.equ    \name, \value
.endm
        .include "file_rules.inc"
.endif

.equ DR_MOST,   (DR_LANES - 1)                  // guesses of a pass
.equ DR_FAR,    16                              // positions that the layer may need beyond those it has read

        .text
        .p2align 2

// ---- set-up (prog.s prog_setup) ----
// --guess off|auto|N, --guess-layer off|auto|N (as the CPU engines': main.s's table).  x0 = what was said
        .globl dr_opt, dr_optl
dr_opt:
        LADR    x9, gs_mode
        mov     w10, #DR_MOST
        b       1f
dr_optl:
        LADR    x9, gs_lmode
        mov     w10, #DR_MOST
1:      stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x9, x10, [sp, #16]
        str     x0, [sp, #32]
        LADR    x1, s_auto
        bl      streq
        mov     w1, #GR_AUTO
        cbnz    x0, 2f
        ldr     x0, [sp, #32]
        LADR    x1, s_off
        bl      streq
        mov     w1, #0
        cbnz    x0, 2f
        ldr     x0, [sp, #32]
        bl      parse_u64
        ldr     x10, [sp, #24]
        cmp     x0, x10
        csel    x1, x0, x10, lo
2:      ldr     x9, [sp, #16]
        str     w1, [x9]
        mov     x0, #1
        adrp    x9, dr_asked@PAGE
        str     x0, [x9, dr_asked@PAGEOFF]
        ldp     x29, x30, [sp], #48
        ret

// dr_ask(): is there a guessing layer, and is it wanted?  dr_layer its number (-1: none), dr_on and g_draft 1: it guesses
        .globl dr_ask
dr_ask:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x0, #-1
        adrp    x1, dr_layer@PAGE
        str     x0, [x1, dr_layer@PAGEOFF]
        bl      dr_none
        LADR    x9, g_m                         // qwen35, qwen35moe
        ldp     x0, x1, [x9, #M_ARCH]
        cmp     x1, #6
        b.lo    9f
        ldr     w2, [x0]
        ldrh    w3, [x0, #4]
        movz    w4, #0x7771                     // "qwen"
        movk    w4, #0x6e65, lsl #16
        cmp     w2, w4
        mov     w4, #0x3533                     // "35"
        ccmp    w3, w4, #0, eq
.ifdef NVOPS                                    // and qwen4exp
        b.eq    1f
        cmp     x1, #8
        b.ne    9f
        ldr     x2, [x0]
        movz    x4, #0x7771
        movk    x4, #0x6e65, lsl #16
        movk    x4, #0x6534, lsl #32
        movk    x4, #0x7078, lsl #48
        cmp     x2, x4
1:
.endif
        b.ne    9f
        LADR    x0, k_nextn
        bl      gguf_archkey
        bl      gguf_kv
        cbz     x0, 9f
        LADR    x0, k_nextn
        bl      gguf_meta_at
        cmp     w0, #1
        b.ne    9f
        LADR    x9, g_m
        ldr     x19, [x9, #M_NL]
        subs    x19, x19, #1
        b.ls    9f
        adrp    x1, dr_layer@PAGE
        str     x19, [x1, dr_layer@PAGEOFF]
        LADR    x0, s_eh
        mov     x1, x19
        bl      fmt_name
        bl      gguf_tensor
        cbz     x0, 9f
        adrp    x9, gs_lmode@PAGE
        ldr     w9, [x9, gs_lmode@PAGEOFF]
        cbz     w9, 9f
        mov     x0, #1
        bl      dr_set
9:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
// dr_none(): no guesses in this run; leaf
        .globl dr_none
dr_none:
        mov     x0, #0
dr_set:
        adrp    x1, dr_on@PAGE
        str     x0, [x1, dr_on@PAGEOFF]
        adrp    x1, g_draft@PAGE
        str     x0, [x1, g_draft@PAGEOFF]
        ret

.ifndef NVOPS
// files_read() -> w0: what READY says of the files beside the model (shared/file_rules.inc), 0 without --mtp and --ple; leaf, clobbers x9-x11
        .globl files_read
files_read:
        mov     w0, #0
        LDRG    x9, g_plepath
        cbz     x9, 1f
        LDRG    x9, g_pleidle
        mov     w0, #(FR_USED * W_FEAT_TABLE)
        mov     w10, #(FR_NO_READER * W_FEAT_TABLE)
        cmp     x9, #0
        csel    w0, w0, w10, eq
1:      LDRG    x9, g_mtp_path
        cbz     x9, 2f
        adrp    x9, gs_mode@PAGE                // (0: guessing is off)
        ldr     w9, [x9, gs_mode@PAGEOFF]
        adrp    x10, gs_lmode@PAGE
        ldr     w10, [x10, gs_lmode@PAGEOFF]
        cmp     w9, #0
        ccmp    w10, #0, #4, ne
        mov     w11, #(FR_OFF * W_FEAT_LAYER)
        b.eq    3f
        LDRG    x9, dr_on
        cmp     x9, #0
        mov     w11, #(FR_USED * W_FEAT_LAYER)
        mov     w10, #(FR_CANNOT * W_FEAT_LAYER)
        csel    w11, w11, w10, ne
3:      orr     w0, w0, w11
2:      ret
.endif

// dr_alloc(): the tokens that a pass reads, and the layer's picks
.ifndef NVOPS                                   // (the ARM64 engine for NVIDIA GPUs: gpu/arm64/draft_nv.inc has its own, down to dr_record)
        .globl dr_alloc
dr_alloc:
        LDRG    x9, dr_on
        cbz     x9, 9f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x0, #64
        mov     w1, #3
        bl      ops_alloc
        adrp    x1, dr_ids@PAGE
        str     x0, [x1, dr_ids@PAGEOFF]
        mov     x0, #64
        mov     w1, #3
        bl      ops_alloc
        adrp    x1, dr_picks@PAGE
        str     x0, [x1, dr_picks@PAGEOFF]
        ldp     x29, x30, [sp], #16
9:      ret

// dr_look(): prog.s look, of the layer and of passes: what no kernel takes shows before the first request
        .globl dr_look
dr_look:
        LDRG    x9, dr_on
        cbz     x9, 9f
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     w0, #0
        bl      ops_begin
        mov     w0, #0
        mov     w1, #1
        mov     w2, #0
        bl      dr_block
        mov     w0, #0
        mov     w1, #0
        mov     w2, #0
        bl      dr_block
        mov     w19, #2
1:      mov     w0, w19
        mov     w1, #0
        bl      dr_record
        add     w19, w19, #1
        cmp     w19, #DR_LANES
        b.ls    1b
        bl      ops_end
        bl      ops_run
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
9:      ret

// ---- recording ----
// dr_stream(): behind a prompt's last chunk: the model's output at its last row, into row 0 of the stream (g_last)
        .globl dr_stream
dr_stream:
        LDRG    x9, dr_on
        cbz     x9, 9f
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        bl      dr_call
        mov     x19, x0
        mov     w1, #OP_LAST_ROW
        str     w1, [x19, #OPA_OP]
        mov     w1, #1
        str     w1, [x19, #OPA_ROWS]
        LDRG    x1, g_last
        str     w1, [x19, #OPA_IN]
        str     w1, [x19, #OPA_OUT]
        mov     w0, w1
        bl      ops_actrec
        ldr     w1, [x0, #AR_LD]
        str     w1, [x19, #OPA_K]
        str     w1, [x19, #OPA_M]
        mov     x0, x19
        bl      ops_rec
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
9:      ret
// dr_call() -> x0 an empty record; leaf
dr_call:
        LADR    x0, dr_opa
        mov     x1, #0
1:      add     x2, x0, x1
        stp     xzr, xzr, [x2]
        add     x1, x1, #16
        cmp     x1, #OPA_SIZE
        b.lo    1b
        ret

// dr_block(w0 = row, w1 = 1: its key and value alone, w2 = position): the guessing layer reads row w0 of the stream and the token at
// dr_ids[w0], and names the next one at dr_picks[w0]; its own output takes the row's place
dr_block:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        mov     w19, w0
        mov     w20, w2
        adrp    x9, g_chunk@PAGE
        mov     w10, w1
        str     x10, [x9, g_chunk@PAGEOFF]
        mov     x10, #2                         // (it picks among the vocabulary's first rows: qwen35.asm dshort)
        adrp    x9, g_draft@PAGE
        str     x10, [x9, g_draft@PAGEOFF]
        LDRG    x21, ops_mode
        mov     x10, #PM_EXACT
        adrp    x9, ops_mode@PAGE
        str     x10, [x9, ops_mode@PAGEOFF]
        bl      ops_ctx
        mov     x22, x0
        ldp     x23, x24, [x22, #OC_IDS]        // (and OC_STATE: ops_lane's)
        ldr     x25, [x22, #OC_OUTS]
        ldr     x26, [x22]                      // OC_B, OC_SP
        mov     w0, w19
        bl      ops_lane
        bl      ops_wait                        // (its keys and values: no activation's)
        mov     w9, #1
        stp     w9, w20, [x22]
        str     w19, [x22, #OC_STEP]
        LDRG    x9, dr_ids
        add     x9, x9, x19, lsl #2
        str     x9, [x22, #OC_IDS]
        LDRG    x9, dr_picks
        str     x9, [x22, #OC_OUTS]
        mov     w0, #1
        bl      forward
        mov     w0, #0
        bl      ops_lane
        str     x23, [x22, #OC_IDS]
        str     x25, [x22, #OC_OUTS]
        str     x26, [x22]
        str     wzr, [x22, #OC_STEP]
        adrp    x9, ops_mode@PAGE
        str     x21, [x9, ops_mode@PAGEOFF]
        adrp    x9, g_draft@PAGE
        str     xzr, [x9, g_draft@PAGEOFF]
        adrp    x9, g_chunk@PAGE
        str     xzr, [x9, g_chunk@PAGEOFF]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret

// dr_record(w0 = tokens, w1 = the first one's position): a pass over dr_ids: a token's logits are its row's of the logits, its pick outs[row]
dr_record:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        mov     w19, w0
        mov     w20, w1
        bl      ops_ctx
        mov     x22, x0
        ldr     x23, [x22, #OC_IDS]
        LDRG    x9, dr_ids
        str     x9, [x22, #OC_IDS]
        str     wzr, [x22, #OC_STEP]
        adrp    x9, g_chunk@PAGE
        str     xzr, [x9, g_chunk@PAGEOFF]
        LDRG    x9, ops_mode
        tbz     x9, #1, 2f
        stp     w19, w20, [x22]                 // exact mode
        adrp    x9, g_lanes@PAGE
        str     x19, [x9, g_lanes@PAGEOFF]
        mov     w0, w19
        bl      forward
        bl      head
        adrp    x9, g_lanes@PAGE
        str     xzr, [x9, g_lanes@PAGEOFF]
        b       4f
2:      mov     w21, #0                         // fast mode
        bl      bk_go                           // (a launch held back is the graph's)
3:      mov     w0, w21
        bl      ll_lane
        mov     w0, w21
        bl      dr_lane
        bl      ops_apart
        mov     w9, #1
        add     w10, w20, w21
        stp     w9, w10, [x22]
        str     w21, [x22, #OC_STEP]
        LDRG    x9, dr_ids
        add     x9, x9, x21, lsl #2
        str     x9, [x22, #OC_IDS]
        mov     w0, #1
        bl      forward
        bl      head
        bl      bk_go
        add     w21, w21, #1
        cmp     w21, w19
        b.lo    3b
        mov     w0, #0
        bl      dr_lane
        mov     w0, w19
        bl      ll_merge
        bl      ops_wait
4:      str     x23, [x22, #OC_IDS]
        str     wzr, [x22, #OC_STEP]
        mov     w9, #1
        str     w9, [x22, #OC_B]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldr     x23, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
.endif

// ---- the layer's guesses: what guess.s calls (gs_layer) ----
// dr_make(x0 = u32 *out, w1 = i) -> x0 ns, w1 how sure the layer is: guess number i, at out + 4 i; those before it are there.  First (i = 0)
// the outputs of the pass before whose tokens were right (dr_rows of them, rows 0 on) and the tokens that came after them (dr_next) go
// in; those of a plain step between two askings it never sees.  The GPU gives the choice alone, so how sure it is goes by the place of
// the guess: each place has a class of its own (dr_sure), whose share the text finds out
dr_make:
        stp     x29, x30, [sp, #-80]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        str     x25, [sp, #64]
        add     x19, x0, w1, uxtw #2
        mov     w20, w1
        bl      now_ns
        mov     x25, x0
        LDRG    x21, dr_n                       // positions that it has read
        LDRG    x22, dr_rows
        cbnz    w20, 2f
        LADR    x9, g_m
        ldr     x9, [x9, #M_CTX]
        add     x10, x21, #DR_FAR
        cmp     x10, x9
        csel    x21, x21, xzr, ls               // (no more than the context has: it begins anew)
        LDRG    x0, dr_ids
        bl      ops_map
        LADR    x9, dr_next
        ldp     q0, q1, [x9]
        stp     q0, q1, [x0]
.ifdef GUARD
        bl      _guard_host
.endif
        mov     w0, #0
        bl      ops_begin
        mov     x23, #0
1:      add     x24, x23, #1
        cmp     x24, x22
        cset    w1, lo
        mov     w0, w23
        add     w2, w21, w23
        bl      dr_block
        mov     x23, x24
        cmp     x23, x22
        b.lo    1b
        add     x21, x21, x22                   // those are read
        adrp    x9, dr_n@PAGE
        str     x21, [x9, dr_n@PAGEOFF]
        sub     x22, x22, #1                    // the row that goes on
        b       3f
2:      sub     x22, x22, #1
        LDRG    x0, dr_ids
        bl      ops_map
        ldur    w24, [x19, #-4]
        str     w24, [x0, x22, lsl #2]
.ifdef GUARD
        bl      _guard_host
.endif
        mov     w0, #0
        bl      ops_begin
        mov     w0, w22
        mov     w1, #0
        add     w2, w21, w20
        sub     w2, w2, #1
        bl      dr_block
3:      add     x9, x21, x20
        add     x9, x9, #1
        LDRG    x10, dr_far
        cmp     x9, x10
        csel    x9, x9, x10, hi
        adrp    x10, dr_far@PAGE
        str     x9, [x10, dr_far@PAGEOFF]
        bl      ops_end
        bl      ops_run
        LDRG    x0, dr_picks
        bl      ops_map
        ldr     w24, [x0, x22, lsl #2]
        LADR    x9, g_m                         // (not finite, or none: any token, it's a guess)
        ldr     x9, [x9, #M_VOCAB]
        cmp     x24, x9
        csel    w24, w24, wzr, lo
        str     w24, [x19]
        bl      now_ns
        sub     x0, x0, x25
        LADR    x9, dr_sure
        ldr     w1, [x9, x20, lsl #2]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldr     x25, [sp, #64]
        ldp     x29, x30, [sp], #80
        ret
        .p2align 2
dr_sure:.long   GR_LE8, GR_LE4, GR_LE5          // (their classes start at 0.71, 0.38 and 0.45)
.if DR_MOST != 3
        .error  "dr_sure: a class for each guess of a pass"
.endif

// ---- a request (worker.s) ----
// dr_begin(x0 = u32 *ids, x1 = n) -> w0 1: guesses may be made: the prompt was read, and its tokens are these
        .globl dr_begin
dr_begin:
        LDRG    x9, dr_on
        cbz     x9, 9f
        adrp    x9, gs_mode@PAGE                // (0: no guesses of any kind)
        ldr     w9, [x9, gs_mode@PAGEOFF]
        cbz     w9, 9f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x2, x1
        mov     x1, x0
        LADR    x3, g_m
        ldr     x3, [x3, #M_CTX]
        stp     x1, x2, [sp, #-16]!
        LADR    x0, dr_gs
        bl      gs_begin
        ldp     x1, x2, [sp], #16
        add     x1, x1, x2, lsl #2              // an outline of the calls, behind the prompt (worker.s w_segments)
        adrp    x2, gr_nshown@PAGE
        ldr     w2, [x2, gr_nshown@PAGEOFF]
        adrp    x3, gr_hole@PAGE
        ldr     w3, [x3, gr_hole@PAGEOFF]
        LADR    x0, dr_gs
        bl      gs_show
        mov     x9, #1
        adrp    x10, dr_open@PAGE
        str     x9, [x10, dr_open@PAGEOFF]
        adrp    x10, dr_rows@PAGE               // (row 0: dr_stream's)
        str     x9, [x10, dr_rows@PAGEOFF]
        ldp     x29, x30, [sp], #16
        mov     w0, #1
        ret
9:      mov     w0, #0
        ret

// dr_token(w0 = a token, x1 = its position, x2 = tokens still wanted, 1 or more) -> w0 = the likeliest next one (-1: a logit isn't
// finite); prog_logits, prog_ok: its logits
        .globl dr_token
dr_token:
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        mov     w19, w0
        mov     x20, x1
        mov     x21, x2
        LADR    x0, dr_gs
        mov     w1, w19
        bl      gs_seen
        LDRG    x9, dr_left
        cbz     x9, 2f
        LDRG    x10, dr_at
        add     x10, x10, #1
        LADR    x11, dr_tok
        ldr     w12, [x11, x10, lsl #2]
        cmp     w12, w19
        b.ne    2f
        sub     x9, x9, #1                      // the token guessed: its logits are there
        adrp    x11, dr_left@PAGE
        str     x9, [x11, dr_left@PAGEOFF]
        mov     x0, x10
        bl      dr_row
        b       9f

2:      bl      dr_over
        LADR    x9, dr_tok                      // the tokens after the outputs that the layer can read
        LADR    x10, dr_next
        ldur    q0, [x9, #4]
        str     q0, [x10]
        LDRG    x11, dr_rows
        sub     x11, x11, #1
        str     w19, [x10, x11, lsl #2]
        mov     x22, #0                         // guesses
        LADR    x9, dr_make
        adrp    x10, gs_layer@PAGE
        str     x9, [x10, gs_layer@PAGEOFF]
        mov     x0, #1
        bl      gs_plain
        cbz     w0, 4f
        LADR    x0, dr_gs
        mov     x1, #1
        bl      gs_may
        LADR    x9, g_m                         // as many as are wanted and have room
        ldr     x9, [x9, #M_CTX]
        sub     x1, x9, x20
        cmp     x1, x21
        csel    x1, x1, x21, lo
        sub     x1, x1, #1
        cmp     x1, #DR_MOST
        mov     x9, #DR_MOST
        csel    x1, x1, x9, lt
.ifdef NVOPS
        mov     x0, x20                         // (and as are recorded alike)
        bl      dr_same
.endif
        cmp     x1, #0
        b.le    4f
        LADR    x0, dr_gs
        mov     w2, #1
        mov     w3, #GR_ONE
        mov     x4, #1
        bl      gs_ask
        mov     w22, w0
4:      add     x23, x22, #1                    // the pass's tokens
        adrp    x9, dr_wide@PAGE
        str     x23, [x9, dr_wide@PAGEOFF]
        adrp    x9, dr_left@PAGE
        str     x22, [x9, dr_left@PAGEOFF]
        LADR    x9, dr_tok
        str     w19, [x9], #4
        cbz     x22, 6f
        LADR    x10, dr_gs
        ldr     w11, [x10, #GS_WHICH]
        add     x10, x10, x11
        mov     x11, x22
5:      ldr     w12, [x10], #4
        str     w12, [x9], #4
        subs    x11, x11, #1
        b.ne    5b
6:      bl      now_ns
        mov     x24, x0
        mov     w0, w23
        mov     w1, w20
        bl      dr_pass
        bl      now_ns
        sub     x1, x0, x24
        adrp    x9, dr_ns@PAGE
        str     x1, [x9, dr_ns@PAGEOFF]
        mov     x0, x23
        mov     x2, #1
        bl      gs_ran
9:      bl      prog_outs
        LDRG    x9, dr_at
        ldr     w0, [x0, x9, lsl #2]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x29, x30, [sp], #64
        ret
// dr_over(): the pass before is over: so many of its tokens were the text's
dr_over:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        LDRG    x19, dr_at
        mov     x0, #0
        bl      dr_row
        LDRG    x20, dr_wide
        cbz     x20, 2f
        cmp     x20, #1
        b.eq    1f
        add     w0, w19, #1
        bl      dr_keep
        add     x9, x19, #1                     // (the outputs for the layer)
        adrp    x10, dr_rows@PAGE
        str     x9, [x10, dr_rows@PAGEOFF]
1:      LADR    x0, dr_gs
        mov     w1, w19
        LDRG    x2, dr_ns
        mov     x3, #1
        bl      gs_told
        adrp    x10, dr_wide@PAGE
        str     xzr, [x10, dr_wide@PAGEOFF]
        adrp    x10, dr_left@PAGE
        str     xzr, [x10, dr_left@PAGEOFF]
2:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// While the layer rests (GS_LREST) and the text has no guesses that pay, the worker queues a few steps, one behind the other
// without a wait between them, as it does without guesses.
// dr_quiet(w0 = the last token, x1 = tokens still wanted) -> x0 = so many steps to queue, or 0: dr_token.  dr_queued(x0 = tokens): they ran.
// dr_told(w0 = one of their tokens, but the last)
.equ DR_QUEUE,  8
        .globl dr_quiet, dr_queued, dr_told
dr_quiet:
        LADR    x9, gs_mode
        LADR    x10, gs_lmode
        ldr     w9, [x9]
        ldr     w10, [x10]
        cmp     w9, w10                         // (both by the rule)
        mov     w11, #GR_AUTO
        ccmp    w9, w11, #0, eq
        b.ne    8f
        LDRG    x9, dr_left
        cbnz    x9, 8f
        LADR    x9, dr_gs
        ldr     x10, [x9, #GS_WORTH]
        cmp     x10, #0
        b.gt    8f
        ldr     w10, [x9, #GS_LREST]
        subs    w10, w10, #1                    // (the ask that ends the rest is dr_token's)
        b.le    8f
        cmp     x10, x1
        csel    x10, x10, x1, lo
        mov     x11, #DR_QUEUE
        cmp     x10, x11
        b.lo    8f
        ldr     w10, [x9, #GS_LREST]
        sub     w10, w10, w11
        str     w10, [x9, #GS_LREST]
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     w0, [sp, #16]
        bl      dr_over
        mov     x9, #1
        adrp    x10, dr_rows@PAGE
        str     x9, [x10, dr_rows@PAGEOFF]
        ldr     w0, [sp, #16]
        bl      dr_told
        bl      now_ns
        adrp    x9, dr_ns@PAGE
        str     x0, [x9, dr_ns@PAGEOFF]
        mov     x0, #DR_QUEUE
        ldp     x29, x30, [sp], #32
        ret
8:      mov     x0, #0
        ret
dr_told:
        mov     w1, w0
        LADR    x0, dr_gs
        b       gs_seen
dr_queued:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x0, [sp, #16]
        bl      now_ns
        LDRG    x9, dr_ns
        ldr     x10, [sp, #16]
        sub     x1, x0, x9
        udiv    x1, x1, x10                     // (so a plain step costs what it does there)
        mov     x0, #1
        mov     x2, #1
        bl      gs_ran
        ldp     x29, x30, [sp], #32
        ret

// dr_row(x0 = a row of the pass): its logits and its pick count from here on (prog_logits, prog_ok)
.ifndef NVOPS
dr_row:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        adrp    x9, dr_at@PAGE
        str     x0, [x9, dr_at@PAGEOFF]
        str     w0, [sp, #16]
        bl      ops_ctx
        ldr     w9, [sp, #16]
        str     w9, [x0, #OC_STEP]
        ldp     x29, x30, [sp], #32
        ret
.endif

// dr_pass(w0 = tokens, w1 = position): over dr_tok; row 0 counts
dr_pass:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     w19, w0
        mov     w20, w1
        mov     w21, w19                        // no row has an answer before the pass
1:      sub     w21, w21, #1
        mov     x0, x21
        bl      dr_row
        bl      prog_empty
        mov     w0, w21
        bl      no_token
        cbnz    w21, 1b
        cmp     w19, #1
        b.ne    2f
        bl      prog_state                      // a plain step
        LADR    x9, dr_tok
        ldr     w9, [x9]
        str     w9, [x0]
        mov     w0, #0
        bl      ops_begin
        mov     w0, #0
        mov     w1, w20
        bl      prog_step
        adrp    x9, dr_rows@PAGE
        mov     x10, #1
        str     x10, [x9, dr_rows@PAGEOFF]
        b       3f
2:      LDRG    x0, dr_ids
        bl      ops_map
        LADR    x9, dr_tok
        ldp     q0, q1, [x9]
        stp     q0, q1, [x0]
.ifdef GUARD
        bl      _guard_host
.endif
        mov     w0, #0
        bl      ops_begin
        mov     w0, w19
        mov     w1, w20
        bl      dr_record
3:      bl      ops_end
        bl      ops_run
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret

// dr_say(): the run's guesses on stderr, when it had any and --guess or --guess-layer was given (as the CPU engines')
        .globl dr_say
dr_say:
        LDRG    x9, dr_asked
        cbz     x9, 9f
        LADR    x9, gs_tally
        ldr     x9, [x9]
        cbz     x9, 9f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LADR    x0, s_said
        LADR    x9, gs_tally
        ldr     x1, [x9, #16]
        bl      dr_num
        LADR    x0, s_of
        LADR    x9, gs_tally
        ldr     x1, [x9, #8]
        bl      dr_num
        LADR    x0, s_in
        LADR    x9, gs_tally
        ldr     x1, [x9]
        bl      dr_num
        LADR    x0, s_layer
        LADR    x9, gs_ltally
        ldr     x1, [x9, #8]
        bl      dr_num
        LADR    x0, s_of
        LADR    x9, gs_ltally
        ldr     x1, [x9]
        bl      dr_num
        LADR    x0, s_takes                     // what the passes took (us), by their tokens, and the layer
        LADR    x9, gs_pns
        ldr     x1, [x9, #8]
        bl      dr_us
        LADR    x0, s_space
        LADR    x9, gs_ns
        ldr     x1, [x9, #16]
        bl      dr_us
        LADR    x0, s_space
        LADR    x9, gs_ns
        ldr     x1, [x9, #24]
        bl      dr_us
        LADR    x0, s_space
        LADR    x9, gs_ns
        ldr     x1, [x9, #32]
        bl      dr_us
        LADR    x0, s_first
        LADR    x9, gs_lns
        ldr     x1, [x9]
        bl      dr_us
        LADR    x0, s_space
        LADR    x9, gs_lns
        ldr     x1, [x9, #8]
        bl      dr_us
        mov     w0, #10
        bl      ob_ch
        mov     w0, #2
        bl      ob_flush
        ldp     x29, x30, [sp], #16
9:      ret
dr_us:                                          // (ns: as us)
        mov     x9, #1000
        udiv    x1, x1, x9
dr_num:                                         // (x0 a text, x1 the number behind it)
        stp     x29, x30, [sp, #-32]!
        str     x1, [sp, #16]
        bl      ob_str
        ldr     x0, [sp, #16]
        bl      ob_u64
        ldp     x29, x30, [sp], #32
        ret

// dr_end(): the request is over, however it ended: the running states are those behind its last token, and nothing of it stays here
        .globl dr_end
dr_end:
        LDRG    x9, dr_open
        cbz     x9, 9f
        stp     x29, x30, [sp, #-64]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        str     x23, [sp, #48]
        LDRG    x9, dr_wide
        cmp     x9, #1
        b.ls    1f
        LDRG    x0, dr_at
        add     w0, w0, #1
        bl      dr_keep
1:      mov     x0, #0
        bl      dr_row
        adrp    x9, gs_layer@PAGE
        str     xzr, [x9, gs_layer@PAGEOFF]
        // the layer's keys and values: of each head the positions that it wrote
        LDRG    x21, dr_far
        mov     w19, #0
2:      mov     w0, w19
        bl      dr_cache
        cbz     x0, 4f
        LADR    x9, g_m
        ldr     x20, [x9, #M_NKV]
        ldr     x10, [x9, #M_CTX]
        udiv    x22, x1, x20                    // a head's
        udiv    x23, x22, x10                   // a position's
        mul     x23, x23, x21
        mov     x9, x0
3:      stp     x9, x20, [sp, #-16]!
        mov     x0, x9
        mov     x1, x23
        bl      rq_fill
        ldp     x9, x20, [sp], #16
        add     x9, x9, x22
        subs    x20, x20, #1
        b.ne    3b
.ifdef GUARD
        mov     w0, w19                         // (is it gone?)
        bl      dr_cache
        bl      _guard_layer
.endif
4:      add     w19, w19, #1
        cmp     w19, #2
        b.lo    2b
        // the guesser's copy of the tokens, and those of the pass
        LADR    x9, dr_gs
        ldp     x1, x11, [x9, #GS_N]            // (and GS_CAP)
        cmp     x1, x11
        csel    x1, x1, x11, lo
        lsl     x1, x1, #2
        ldr     x0, [x9, #GS_IDS]
        cbz     x0, 5f
        bl      rq_fill
5:      LADR    x9, dr_gs
        str     xzr, [x9, #GS_N]
        LDRG    x0, dr_ids
        bl      ops_map
        mov     x1, #64
        bl      rq_fill
        LDRG    x0, dr_picks
        bl      ops_map
        mov     x1, #64
        bl      rq_fill
        LADR    x0, dr_rec
        LADR    x1, dr_rec_end
        sub     x1, x1, x0
        bl      _bzero
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldr     x23, [sp, #48]
        ldp     x29, x30, [sp], #64
9:      ret

        .section __TEXT,__cstring
.ifdef NVOPS
s_said: .asciz "tie-nv: guess-ahead: "
.else
s_said: .asciz "tie-metal: guess-ahead: "
.endif
s_of:   .asciz " of "
s_in:   .asciz " guesses right, in "
s_layer: .asciz " passes; the model's own layer: "
s_takes: .asciz "; us for a pass of 1, 2, 3, 4: "
s_space: .asciz " "
s_first: .asciz ", the layer's first guess, another: "
s_auto: .asciz "auto"
s_off:  .asciz "off"
k_nextn: .asciz "nextn_predict_layers"
s_eh:   .asciz "blk.%d.nextn.eh_proj.weight"

        .section __DATA,__bss
        .p2align 4
        .globl  dr_at, dr_open, dr_wide
dr_rec:                                         // ---- what a request sets: zeros between two of them ----
dr_open: .space 8                               // 1: from dr_begin to dr_end
dr_at:  .space  8                               // the row of the pass that counts
dr_left: .space 8                               // guesses behind it that nobody has asked for yet
dr_wide: .space 8                               // the pass's tokens (0: none so far)
dr_rows: .space 8                               // rows of the stream that the layer can read
dr_n:   .space  8                               // positions that it has read
dr_far: .space  8                               // and the most that it has written since they were cleared
dr_ns:  .space  8                               // what the pass took
dr_tok: .space  32                              // the pass's tokens
dr_next: .space 32                              // the tokens after those rows of the stream
dr_rec_end:

        .globl  dr_on, dr_layer, dr_asked
        .zerofill __DATA,__bss,dr_on,8,3        // 1: this run guesses with the model's layer
        .zerofill __DATA,__bss,dr_asked,8,3     // 1: a guessing option was given
        .zerofill __DATA,__bss,dr_layer,8,3     // that layer's number, or -1
.ifndef NVOPS
        .zerofill __DATA,__bss,dr_ids,8,3       // arena: the tokens that a pass, the layer, reads, by row
        .zerofill __DATA,__bss,dr_picks,8,3     // arena: the layer's picks, by row
.endif
        .zerofill __DATA,__bss,dr_gs,GS_SZ,4    // the guesser's record of the request (guess.s)
        .zerofill __DATA,__bss,dr_opa,OPA_SIZE,4
