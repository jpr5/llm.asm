// ============================================================================
// rec.s -- the op runtime's recorder in ARM64 (the x86-64 one: gpu/bm/runtime/
// ops/graph.asm): op calls in, launches out, through the pack's table.
//
// An op call becomes the launch or launches of one pack row: the first of the
// op whose weight type, layout, mode, B class, family, condition and predicate
// match.  A producer that can write several forms (pack_hold_ops) is held until
// its consumer is recorded, then runs in the row that writes the form the
// consumer reads; when no row does, a conversion (OP_QUANT) goes between.  An
// op that a row fuses with the next one is held until that is known.
//
//   ops_act(x0 = address) -> w0 = a handle; ops_act_set(w0, x1); ops_act_va(w0)
//   ops_acts_keep(w0 = how many handles stay)
//   ops_begin(x0 = graph, w1 = GK_*, w2 = 1: recorded for each run)
//   ops_record(x0 = call) -> w0 = 0, or not (ops_err says why)
//   ops_settle() -> w0; ops_end() -> w0
//   ops_lane(w0 = 1, 2 (or 3, 4: the same) or 0) -> w0: the calls after it are in that lane
//
// Lanes (graph.asm, "Lanes"): the calls between two ops_lane() are in one lane, 0 the graph's own, 1 and 2 two
// branches that need nothing of each other and run side by side (enc.s, fk_links).  A call keeps the lane it was called in
// when its launch goes out later.  Lane 2 has the second half of FMT_Q8E's scratch: a token's rows are a small part of
// it.  The other scratch forms are there once, so both lanes with one of them end the graph (ops_err 15).
// ============================================================================
        .include "engine.inc"

        .equ    MAX_ACTS, 96
        .equ    AC_VA, 0                        // an activation: its f32 rows; whether they
        .equ    AC_F32, 8                       // hold them; a held producer and its call
        .equ    AC_PEND, 12
        .equ    AC_OPA, 16
        .equ    AC_SIZE, 16 + OPA_SIZE

.macro  ACT     r, h                            // the record of handle H (a w register)
        LADR    \r, g_acts
        mov     x17, #AC_SIZE
        umaddl  \r, \h, w17, \r
.endm

        .text
        .globl  ops_act, ops_act_set, ops_acts_keep, ops_act_va, ops_reset_acts
ops_reset_acts:
        STRG    wzr, g_nacts
        ret
ops_act:
        LDRG    w9, g_nacts
        cmp     w9, #MAX_ACTS
        b.hs    1f
        add     w10, w9, #1
        STRG    w10, g_nacts
        ACT     x11, w9
        str     x0, [x11, #AC_VA]
        mov     w10, #1
        stp     w10, wzr, [x11, #AC_F32]
        mov     w0, w9
        ret
1:      mov     w0, #1
        STRG    w0, ops_err
        mov     w0, #0
        ret
ops_act_set:
        LDRG    w9, g_nacts
        cmp     w0, w9
        b.hs    1f
        ACT     x11, w0
        str     x1, [x11, #AC_VA]
1:      ret
ops_acts_keep:
        LDRG    w9, g_nacts
        cmp     w0, w9
        b.hs    1f
        STRG    w0, g_nacts
1:      ret
ops_act_va:
        LDRG    w9, g_nacts
        cmp     w0, w9
        b.hs    1f
        ACT     x11, w0
        ldr     x0, [x11, #AC_VA]
        ret
1:      mov     x0, #0
        ret

// act_ptr(w0 = handle) -> x0 = its record, or 0
act_ptr:
        LDRG    w9, g_nacts
        cmp     w0, w9
        b.hs    1f
        ACT     x9, w0
        mov     x0, x9
        ret
1:      mov     x0, #0
        ret

// own_none(): no activation has a scratch form
own_none:
        LADR    x9, g_own
        mov     x10, #-1
        str     x10, [x9]
        str     x10, [x9, #8]
        str     x10, [x9, #16]
        ret

        .globl  ops_begin
ops_begin:
        stp     x29, x30, [sp, #-16]!
        mov     x14, x0
        mov     w0, #0                          // the scratch's addresses are the first lane's, however the graph before ended
        bl      lane_go                         // (x9 .. x13)
        mov     x0, x14
        STRG    wzr, g_pending
        STRG    wzr, g_lane
        STRG    wzr, g_call_lane
        STRG    xzr, g_lane_used
        bl      own_none
        LDRG    w9, g_nacts
        LADR    x10, g_acts
        mov     w11, #1
1:      cbz     w9, 2f
        stp     w11, wzr, [x10, #AC_F32]        // every activation holds f32 rows, nothing is held
        add     x10, x10, #AC_SIZE
        sub     w9, w9, #1
        b       1b
2:      ldp     x29, x30, [sp], #16
        b       enc_begin

// ----------------------------------------------------------------------------
        .globl  ops_record
ops_record:
        ENTER
        mov     x19, x0
        ldr     w9, [x19, #OPA_ROWS]
        STRG    w9, ops_ctx + OC_B
        LDRG    w9, g_lane
        str     w9, [x19, #OPA_LANE]
        STRG    w9, g_call_lane
        bl      flush_readers                   // a held producer that reads what this writes goes first
        cbnz    w0, 9f
        LDRG    w9, g_pending                   // a call held for fusion: a row for the pair, or alone
        cbz     w9, 2f
        STRG    wzr, g_pending
        LDRG    w9, g_fopa + OPA_LANE
        STRG    w9, g_call_lane
        LDRG    w9, g_fopa + OPA_ROWS
        STRG    w9, ops_ctx + OC_B
        LADR    x0, g_fopa
        mov     w1, #0
        ldr     w2, [x19, #OPA_OP]
        mov     x3, x19
        bl      select
        cbz     x0, 1f
        mov     x20, x0
        LADR    x0, g_fopa
        mov     x1, x20
        bl      ready_inputs
        cbnz    w0, 9f
        mov     x0, x20
        LADR    x1, g_fopa
        mov     x2, x19
        bl      emit
        LEAVE
1:      LADR    x0, g_fopa
        bl      record_one
        cbnz    w0, 9f
        ldr     w9, [x19, #OPA_LANE]
        STRG    w9, g_call_lane
        ldr     w9, [x19, #OPA_ROWS]
        STRG    w9, ops_ctx + OC_B
2:      mov     x0, x19
        bl      fusable
        cbz     w0, 3f
        LADR    x0, g_fopa
        mov     x1, x19
        bl      opa_copy
        mov     w9, #1
        STRG    w9, g_pending
        mov     w0, #0
        LEAVE
3:      mov     x0, x19
        bl      record_one
9:      LEAVE

        .globl  ops_lane
ops_lane:
        ENTER
        mov     w19, w0
        bl      p_lanes
        cbz     w0, 9f
        sub     w9, w19, #2
        cmp     w19, #3
        csel    w19, w9, w19, hs
        STRG    w19, g_lane
        cmp     w19, #2
        b.ne    8f
        LDRG    w9, enc_lane                    // its half of the scratch: nothing of it is anyone's
        cmp     w9, #2
        b.eq    1f
        LDRG    w9, g_q8e_n
        lsr     w9, w9, #1
        LADR    x10, ops_ctx
        LADR    x11, g_q8e2
        ldr     x12, [x10, #OC_Q8E]
        add     x12, x12, x9
        str     x12, [x11]
        lsr     w9, w9, #3                      // (a scale and a sum, 4 bytes each, for 32 of its bytes)
        ldr     x12, [x10, #OC_Q8E_XS]
        add     x12, x12, x9
        str     x12, [x11, #8]
        ldr     x12, [x10, #OC_Q8E_XSUM]
        add     x12, x12, x9
        str     x12, [x11, #16]
        mov     w9, #-1
        str     w9, [x11, #24]
        b       8f
1:      mov     w9, #-1
        STRG    w9, g_own + 20
8:      mov     w0, #0
9:      LEAVE

// lane_go(w0 = the lane of the launches from here on): its scratch with it.  Uses x9 .. x13
lane_go:
        LDRG    w9, enc_lane
        cmp     w0, w9
        b.eq    9f
        STRG    w0, enc_lane
        cbz     w0, 1f
        mov     w10, #1
        STRG    w10, enc_forks
1:      cmp     w0, #2                          // to lane 1 from another one, or to the graph's own: another pair
        b.eq    2f
        STRG    xzr, g_lane_used
        cmp     w9, #2
        b.ne    9f
2:      LADR    x10, ops_ctx
        LADR    x11, g_q8e2
  .irp  n, 0, 8, 16
        .if     \n == 0
        .equ    LG_AT, OC_Q8E
        .elseif \n == 8
        .equ    LG_AT, OC_Q8E_XS
        .else
        .equ    LG_AT, OC_Q8E_XSUM
        .endif
        ldr     x12, [x10, #LG_AT]
        ldr     x13, [x11, #\n]
        str     x13, [x10, #LG_AT]
        str     x12, [x11, #\n]
  .endr
        LADR    x10, g_own
        ldr     w12, [x10, #20]
        ldr     w13, [x11, #24]
        str     w13, [x10, #20]
        str     w12, [x11, #24]
9:      ret

// lane_forms(x0 = row) -> w0 = 1: the row's launch and the other lane's use one scratch form, and one of them writes it
lane_forms:
        LDRG    w9, enc_lane
        cbz     w9, 8f
        ldr     w10, [x0, #PE_IN_FMT]
        ldr     w11, [x0, #PE_OUT_FMT]
        orr     w11, w11, w11, lsr #8
        mov     w12, #(FMT_Q8_1 | FMT_Q8 | FMT_Q8S | FMT_Q8XS)
        tst     w10, w12                        // (these may share their storage)
        orr     w13, w10, w12
        csel    w10, w13, w10, ne
        tst     w11, w12
        orr     w13, w11, w12
        csel    w11, w13, w11, ne
        mov     w12, #(FMT_Q8_1 | FMT_Q8 | FMT_Q8S | FMT_Q8XS | FMT_F16P)
        and     w10, w10, w12
        and     w11, w11, w12
        orr     w10, w10, w11                   // w10: what it uses, w11: writes
        LADR    x12, g_lane_used                // a lane's: u16 used, u16 written
        cmp     w9, #1
        add     x13, x12, #4
        csel    x14, x12, x13, eq
        csel    x13, x13, x12, eq
        ldrh    w15, [x14]
        orr     w15, w15, w10
        strh    w15, [x14]
        ldrh    w17, [x14, #2]
        orr     w17, w17, w11
        strh    w17, [x14, #2]
        ldrh    w10, [x13]
        ldrh    w11, [x13, #2]
        and     w10, w10, w17
        and     w11, w11, w15
        orr     w10, w10, w11
        cmp     w10, #0
        cset    w0, ne
        ret
8:      mov     w0, #0
        ret

// opa_copy(x0 = to, x1 = from)
opa_copy:
        mov     x9, #OPA_SIZE
1:      ldp     x10, x11, [x1], #16
        stp     x10, x11, [x0], #16
        subs    x9, x9, #16
        b.ne    1b
        ret

// record_one(x0 = call) -> w0: held, or run in its row with its inputs ready
record_one:
        ENTER
        mov     x19, x0
        ldr     w9, [x19, #OPA_OP]
        LDRG    x10, pack_hold_ops
        lsr     x10, x10, x9                    // (a bit an op)
        tbnz    w10, #0, 2f
        mov     w1, #0
        mov     w2, #0
        mov     x3, #0
        bl      select
        cbz     x0, 8f
        mov     x20, x0
        mov     x0, x19
        mov     x1, x20
        bl      ready_inputs
        cbnz    w0, 9f
        mov     x0, x20
        mov     x1, x19
        mov     x2, #0
        bl      emit
        LEAVE
2:      mov     x0, x19                         // held: its own inputs as they are now
        bl      ready_side_inputs
        cbnz    w0, 9f
        ldr     w0, [x19, #OPA_OUT]
        bl      act_ptr
        cbz     x0, 8f
        mov     x20, x0
        ldr     w9, [x20, #AC_PEND]
        cbz     w9, 3f
        ldr     w0, [x19, #OPA_OUT]             // a held producer that nobody read
        bl      flush_pending
        cbnz    w0, 9f
3:      mov     x0, x19                         // its IN in the form its first row reads, now
        mov     w1, #0
        mov     w2, #0
        mov     x3, #0
        bl      select
        cbz     x0, 8f
        mov     x1, x0
        mov     x0, x19
        bl      ready_inputs
        cbnz    w0, 9f
        add     x0, x20, #AC_OPA
        mov     x1, x19
        bl      opa_copy
        mov     w9, #1
        stp     wzr, w9, [x20, #AC_F32]
        ldr     w0, [x19, #OPA_OUT]
        bl      disown
        mov     w0, #0
        LEAVE
8:      ldr     w9, [x19, #OPA_OP]
        mov     w10, #2
        orr     w9, w10, w9, lsl #8
        STRG    w9, ops_err
9:      mov     w0, #1
        LEAVE

// fusable(x0 = call) -> w0 = 1 when a row of its op fuses with a next one
fusable:
        ENTER
        mov     x19, x0
        LADR    x20, pack_table
1:      LADR    x9, pack_table_end
        cmp     x20, x9
        b.hs    8f
        ldr     w9, [x19, #OPA_OP]
        ldr     w10, [x20, #PE_OP]
        cmp     w9, w10
        b.ne    2f
        ldr     w9, [x20, #PE_FUSE]
        cbz     w9, 2f
        mov     x0, x19
        mov     x1, x20
        bl      row_base_match
        cbnz    w0, 9f
2:      add     x20, x20, #PE_SIZE
        b       1b
8:      mov     w0, #0
9:      LEAVE

// act_slot(x0 = call, w1 = slot 0 .. 7) -> w0 = the handle there
act_slot:
        cmp     w1, #3
        b.hs    1f
        add     x0, x0, #OPA_IN
        ldr     w0, [x0, w1, uxtw #2]
        ret
1:      add     x0, x0, #(OPA_A3 - 12)
        ldr     w0, [x0, w1, uxtw #2]
        ret

// slot_is_out(x0 = call, w1 = slot) -> w0 = 1 when the op writes it
slot_is_out:
        ldr     w9, [x0, #OPA_OP]
        cmp     w9, #OP_COUNT
        b.hs    1f
        LADR    x10, out_slots
        ldrb    w9, [x10, x9]
        lsr     w9, w9, w1
        and     w0, w9, #1
        ret
1:      mov     w0, #0
        ret

// opa_reads(x0 = call, w1 = handle) -> w0 = 1 when a slot it does not write has it
opa_reads:
        ENTER
        mov     x19, x0
        mov     w20, w1
        mov     w21, #0
1:      mov     x0, x19
        mov     w1, w21
        bl      slot_is_out
        cbnz    w0, 2f
        mov     x0, x19
        mov     w1, w21
        bl      act_slot
        cmp     w0, w20
        b.ne    2f
        mov     w0, #1
        LEAVE
2:      add     w21, w21, #1
        cmp     w21, #OPA_NACT
        b.lo    1b
        mov     w0, #0
        LEAVE

// flush_readers(x0 = call) -> w0: held producers that read an activation this
// op writes run first, in their first row's form
flush_readers:
        ENTER
        mov     x19, x0
        mov     w20, #0                         // activation
1:      LDRG    w9, g_nacts
        cmp     w20, w9
        b.hs    8f
        ACT     x21, w20
        ldr     w9, [x21, #AC_PEND]
        cbz     w9, 5f
        mov     w22, #0                         // slot
2:      mov     x0, x19
        mov     w1, w22
        bl      slot_is_out
        cbz     w0, 3f
        mov     x0, x19
        mov     w1, w22
        bl      act_slot
        cmn     w0, #1                          // NO_ACT
        b.eq    3f
        mov     w1, w0
        add     x0, x21, #AC_OPA
        bl      opa_reads
        cbz     w0, 3f
        mov     w0, w20
        bl      flush_pending
        cbnz    w0, 9f
        b       5f
3:      add     w22, w22, #1
        cmp     w22, #OPA_NACT
        b.lo    2b
5:      add     w20, w20, #1
        b       1b
8:      mov     w0, #0
9:      LEAVE

// ready_inputs(x0 = call, x1 = row) -> w0: IN in the form the row reads, every
// other input f32
ready_inputs:                                   // (who owns the scratch depends on the lane: the call's, from here on.
        ENTER                                   // A held producer goes out in its own, and then the input is looked at once more)
        mov     x19, x0
        mov     x20, x1
1:      LDRG    w0, g_call_lane
        bl      lane_go
        mov     x0, x19
        mov     x1, x20
        bl      form_inputs
        cbnz    w0, 9f
        LDRG    w9, g_call_lane
        LDRG    w10, enc_lane
        cmp     w9, w10
        b.ne    1b
9:      LEAVE
form_inputs:
        ENTER
        mov     x19, x0
        mov     x20, x1
        bl      ready_side_inputs
        cbnz    w0, 9f
        ldr     w1, [x20, #PE_IN_FMT]
        cbz     w1, 9f
        ldr     w0, [x19, #OPA_IN]
        cmn     w0, #1
        b.eq    8f
        ldr     w2, [x19, #OPA_K]
        bl      ensure_fmt
        LEAVE
8:      mov     w0, #0
9:      LEAVE

ready_side_inputs:
        ENTER
        mov     x19, x0
        ldr     w9, [x19, #OPA_OP]
        ldr     w0, [x19, #OPA_OUT]
        cmp     w9, #OP_NORM_ADD                // (reads its OUT too: f32, or an error)
        b.eq    3f
        ldr     w0, [x19, #OPA_A3]              // (its A3)
        cmp     w9, #OP_NORM_MIX
        b.ne    4f
3:      mov     w1, #FMT_F32
        ldr     w2, [x19, #OPA_K]
        bl      ensure_fmt
        cbnz    w0, 9f
4:      mov     w20, #1
1:      mov     x0, x19
        mov     w1, w20
        bl      slot_is_out
        cbnz    w0, 2f
        mov     x0, x19
        mov     w1, w20
        bl      act_slot
        cmn     w0, #1
        b.eq    2f
        bl      flush_pending
        cbnz    w0, 9f
2:      add     w20, w20, #1
        cmp     w20, #OPA_NACT
        b.lo    1b
        mov     w0, #0
9:      LEAVE

// The scratch forms have one owner each: g_own[0 Q8_1, 1 F16P, 2 Q8, 3 Q8S,
// 4 Q8XS, 5 Q8E], a handle or -1.  disown(w0): it has none
disown: LADR    x9, g_own
        mov     w10, #6
        mov     w12, #-1
1:      ldr     w11, [x9]
        cmp     w11, w0
        csel    w11, w12, w11, eq
        str     w11, [x9], #4
        subs    w10, w10, #1
        b.ne    1b
        ret

// has_fmt(w0 = handle, w1 = one FMT_*) -> w0
has_fmt:
        cmp     w1, #FMT_F32
        b.ne    1f
        stp     x29, x30, [sp, #-16]!
        bl      act_ptr
        cbz     x0, 2f
        ldr     w0, [x0, #AC_F32]
2:      ldp     x29, x30, [sp], #16
        ret
1:      rbit    w9, w1                          // FMT_Q8_1 is bit 1: its owner the first
        clz     w9, w9
        sub     w9, w9, #1
        cmp     w9, #5
        b.hi    8f
        LADR    x10, g_own
        ldr     w11, [x10, w9, uxtw #2]
        cmp     w11, w0
        b.ne    8f
        cmp     w9, #3                          // Q8S needs the Q8 rows too
        b.ne    7f
        ldr     w11, [x10, #8]
        cmp     w11, w0
        b.ne    8f
7:      mov     w0, #1
        ret
8:      mov     w0, #0
        ret

// ----------------------------------------------------------------------------
// ensure_fmt(w0 = handle, w1 = FMT_*, w2 = a row's length) -> w0: a held
// producer runs in the row that writes the form (or the form that a conversion
// reads); else a conversion
// ----------------------------------------------------------------------------
ensure_fmt:
        ENTER   OPA_SIZE
        mov     w19, w0
        mov     w20, w1
        mov     w21, w2
        bl      act_ptr
        cbz     x0, 8f
        mov     x22, x0
        ldr     w9, [x22, #AC_PEND]
        cbz     w9, 2f
        add     x0, x22, #AC_OPA
        mov     w1, w20
        mov     w2, #0
        mov     x3, #0
        bl      select
        cbz     x0, 3f
        str     wzr, [x22, #AC_PEND]
        add     x1, x22, #AC_OPA
        mov     x2, #0
        bl      emit
        LEAVE
2:      mov     w0, w19
        mov     w1, w20
        bl      has_fmt
        cbz     w0, 3f
        mov     w0, #0
        LEAVE
3:      mov     x0, sp                          // the conversion's call
        bl      opa_clear
        mov     x1, sp
        mov     w9, #OP_QUANT
        str     w9, [x1, #OPA_OP]
        str     w19, [x1, #OPA_IN]
        str     w19, [x1, #OPA_OUT]
        str     w21, [x1, #OPA_M]
        str     w21, [x1, #OPA_K]
        LDRG    w9, ops_ctx + OC_B
        str     w9, [x1, #OPA_ROWS]
        LDRG    w9, g_call_lane
        str     w9, [x1, #OPA_LANE]
        mov     w0, w20
        bl      conv_row
        cbz     x0, 8f
        mov     x23, x0
        mov     w0, w19
        ldr     w1, [x23, #PE_IN_FMT]
        mov     w2, w21
        bl      ensure_fmt
        cbnz    w0, 9f
        mov     x0, x23
        mov     x1, sp
        mov     x2, #0
        bl      emit
        LEAVE
8:      mov     w10, #3
        orr     w9, w10, w20, lsl #8
        STRG    w9, ops_err
        mov     w0, #1
9:      LEAVE

// opa_clear(x0 = call): zeros, no activations, no weight
        .globl  opa_clear
opa_clear:
        mov     x9, #0
1:      add     x10, x0, x9
        stp     xzr, xzr, [x10]
        add     x9, x9, #16
        cmp     x9, #OPA_SIZE
        b.lo    1b
        mov     w9, #-1
        str     w9, [x0, #OPA_IN]
        str     w9, [x0, #OPA_IN2]
        str     w9, [x0, #OPA_OUT]
        str     w9, [x0, #OPA_WT]
        stp     w9, w9, [x0, #OPA_A3]
        stp     w9, w9, [x0, #OPA_A3 + 8]
        str     w9, [x0, #OPA_A3 + 16]
        ret

// conv_row(w0 = the form, x1 = the conversion's call) -> x0 = the first OP_QUANT row that writes it and whose condition holds, or 0
conv_row:
        ENTER
        mov     w20, w0
        mov     x21, x1
        LADR    x19, pack_table
1:      LADR    x9, pack_table_end
        cmp     x19, x9
        b.hs    8f
        ldr     w9, [x19, #PE_OP]
        cmp     w9, #OP_QUANT
        b.ne    2f
        ldr     w9, [x19, #PE_OUT_FMT]
        tst     w9, w20
        b.eq    2f
        LDRG    w10, ops_mode
        ldr     w9, [x19, #PE_MODE]
        tst     w9, w10
        b.eq    2f
        mov     x0, x19
        bl      bclass_fam_ok
        cbz     w0, 2f
        ldr     x9, [x19, #PE_PRED]
        cbz     x9, 9f
        mov     x0, x21
        LADR    x1, ops_ctx
        mov     x2, #0
        blr     x9
        cbnz    w0, 9f
2:      add     x19, x19, #PE_SIZE
        b       1b
8:      mov     x19, #0
9:      mov     x0, x19
        LEAVE

// bclass_fam_ok(x0 = row) -> w0: its B class and family fit.  A chunk of one
// row takes, in exact mode, the one-row rows too, where the table has them first
bclass_fam_ok:
        LDRG    w9, ops_many
        LDRG    w10, ops_mode
        cbnz    w9, 1f
        LDRG    w9, ops_ctx + OC_B
        cmp     w9, #1
        mov     w11, #PB_ONE
        mov     w12, #PB_MANY
        csel    w11, w12, w11, hi
        b       2f
1:      tst     w10, #(PM_EXACT | PM_XTEST)
        mov     w11, #PB_MANY
        mov     w12, #(PB_ONE | PB_MANY)
        csel    w11, w12, w11, ne
2:      ldr     w9, [x0, #PE_BCLASS]
        tst     w9, w11
        b.eq    8f
        ldr     w9, [x0, #PE_FAM]
        cbz     w9, 7f
        LDRG    w10, ops_ctx + OC_FAM
        cmp     w9, w10
        b.ne    8f
7:      mov     w0, #1
        ret
8:      mov     w0, #0
        ret

// flush_pending(w0 = handle) -> w0: a held producer in the first row of its op
flush_pending:
        ENTER
        bl      act_ptr
        cbz     x0, 8f
        mov     x19, x0
        ldr     w9, [x19, #AC_PEND]
        cbz     w9, 8f
        str     wzr, [x19, #AC_PEND]
        add     x0, x19, #AC_OPA
        mov     w1, #0
        mov     w2, #0
        mov     x3, #0
        bl      select
        cbz     x0, 7f
        add     x1, x19, #AC_OPA
        mov     x2, #0
        bl      emit
        LEAVE
7:      mov     w0, #4
        STRG    w0, ops_err
        LEAVE
8:      mov     w0, #0
        LEAVE

// ----------------------------------------------------------------------------
// select(x0 = call, w1 = a form the row must write or 0, w2 = the op it must
// fuse with or 0, x3 = that op's call or 0) -> x0 = the row, or 0
// ----------------------------------------------------------------------------
select:
        ENTER
        LDRG    w24, ops_ctx + OC_B             // B classes go by this call's rows
        mov     x19, x0
        mov     w21, w1
        mov     w22, w2
        mov     x23, x3
        ldr     w9, [x19, #OPA_ROWS]
        STRG    w9, ops_ctx + OC_B
        LADR    x20, pack_table
1:      LADR    x9, pack_table_end
        cmp     x20, x9
        b.hs    8f
        ldr     w9, [x19, #OPA_OP]
        ldr     w10, [x20, #PE_OP]
        cmp     w9, w10
        b.ne    2f
        ldr     w9, [x20, #PE_FUSE]
        cmp     w9, w22
        b.ne    2f
        ldr     w9, [x20, #PE_OUT_FMT]
        cbz     w21, 3f
        tst     w9, w21
        b.eq    2f
3:      mov     x0, x19
        mov     x1, x20
        bl      row_base_match
        cbz     w0, 2f
        ldr     x9, [x20, #PE_PRED]
        cbz     x9, 9f
        mov     x0, x19
        LADR    x1, ops_ctx
        mov     x2, x23
        blr     x9
        cbnz    w0, 9f
2:      add     x20, x20, #PE_SIZE
        b       1b
8:      mov     x20, #0
9:      STRG    w24, ops_ctx + OC_B
        mov     x0, x20
        LEAVE

// ops_serves(w0 = an op) -> w0 = 1: the pack has a row for it (a program's serves(op))
        .globl  ops_serves
ops_serves:
        ENTER   OPA_SIZE
        mov     x9, sp
        mov     x10, #OPA_SIZE
1:      stp     xzr, xzr, [x9], #16
        subs    x10, x10, #16
        b.ne    1b
        str     w0, [sp, #OPA_OP]
        mov     w9, #WT_NONE
        str     w9, [sp, #OPA_WT]
        LDRG    w9, ops_ctx + OC_B
        str     w9, [sp, #OPA_ROWS]
        mov     x0, sp
        mov     w1, #0
        mov     w2, #0
        mov     x3, #0
        bl      select
        cmp     x0, #0
        cset    w0, ne
        LEAVE

// row_base_match(x0 = call, x1 = row) -> w0: mode, weight type, layout, B
// class, family and the condition on K fit
row_base_match:
        stp     x29, x30, [sp, #-32]!
        str     x0, [sp, #16]
        mov     w11, #0                         // what the call asks for beyond its op: only a row that says so has it
        ldr     w9, [x0, #OPA_OP]
        cmp     w9, #OP_ATTENTION
        b.ne    11f
        ldr     w9, [x0, #ATA_WINDOW]
        cmp     w9, #0
        mov     w9, #PM_WINDOW
        csel    w11, wzr, w9, eq
        ldr     x9, [x0, #ATA_SINK]
        cbz     x9, 13f
        orr     w11, w11, #PM_SINK
        b       13f
11:     cmp     w9, #OP_MOE_ROUTE
        ccmp    w9, #OP_MOE_GLU, #4, ne
        b.ne    13f
        cmp     w9, #OP_MOE_GLU
        cset    x12, eq                         // (OP_MOE_GLU without a gate)
        ldr     x10, [x0, #OPA_W1]
        cmp     x10, #0
        csel    x12, x12, xzr, eq
        ldr     w9, [x0, #MOA_FLAGS]            // (bit 0 alone: every row's)
        orr     x12, x12, x9, lsr #1
        ldr     w9, [x0, #MOA_ACT]
        orr     x12, x12, x9
        ldr     w9, [x0, #MOA_SUM]
        orr     x12, x12, x9
        ldr     x9, [x0, #MOA_BIAS]             // (MOA_BG)
        orr     x12, x12, x9
        cmp     x12, #0
        mov     w9, #PM_MOEX
        csel    w11, wzr, w9, eq
13:     ldr     w9, [x1, #PE_MODE]
        bics    wzr, w11, w9
        b.ne    8f
        LDRG    w10, ops_mode
        ldr     w9, [x1, #PE_MODE]
        tst     w9, w10
        b.eq    8f
        ldr     w9, [x1, #PE_WT]
        ldr     w10, [x0, #OPA_WT]
        cmn     w9, #2                          // WT_ANY
        b.eq    1f
        cmp     w9, w10
        b.ne    8f
1:      ldr     w9, [x1, #PE_LAYOUT]
        cmn     w9, #1                          // LAY_ANY
        b.eq    2f
        cmn     w10, #1                         // WT_NONE
        b.eq    2f
        ldr     w10, [x0, #OPA_WLAY]
        cmp     w9, w10
        b.ne    8f
2:      mov     x0, x1
        bl      bclass_fam_ok                   // (keeps x1)
        cbz     w0, 9f
        ldr     x0, [sp, #16]
        ldr     w10, [x0, #OPA_K]
        ldr     w9, [x1, #PE_COND]
        cbz     w9, 7f
        cmp     w9, #PC_K_GE_4096
        b.ne    3f
        cmp     w10, #4096
        cset    w0, hs
        b       9f
3:      cmp     w9, #PC_K_LT_4096
        b.ne    4f
        cmp     w10, #4096
        cset    w0, lo
        b       9f
4:      ubfx    w10, w10, #8, #1                // K / 256 even, odd
        cmp     w9, #PC_KSB_ODD
        b.eq    5f
        eor     w10, w10, #1
5:      mov     w0, w10
        b       9f
7:      mov     w0, #1
        b       9f
8:      mov     w0, #0
9:      ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// emit(x0 = row, x1 = call, x2 = the second call of a fused row or 0) -> w0:
// the row's launches into the open graph, its forms noted
// ----------------------------------------------------------------------------
emit:
        ENTER
        mov     x19, x0
        mov     x21, x2
        LDRG    w25, ops_ctx + OC_B
        ldr     w9, [x1, #OPA_ROWS]
        STRG    w9, ops_ctx + OC_B
        LADR    x20, e_opa                      // a copy, with its activations' addresses
        mov     x0, x20
        bl      opa_copy
        ldr     w0, [x20, #OPA_LANE]
        bl      lane_go
        mov     x0, x19
        bl      lane_forms
        cbnz    w0, 11f
        mov     x0, x20
        bl      resolve_vas
        ldr     w9, [x19, #PE_OUT_FMT]
        and     w10, w9, #0xff
        str     w10, [x20, #OPA_FMT]
        cbz     x21, 1f
        mov     x1, x21
        LADR    x21, e_opa2
        mov     x0, x21
        bl      opa_copy
        mov     x0, x21
        bl      resolve_vas
        bl      pair2_fmt
        str     w0, [x21, #OPA_FMT]
1:      ldr     w9, [x19, #PE_OP]
        STRG    w9, enc_op
        ldr     w22, [x19, #PE_SLOTS]
        cmp     w22, #0
        csinc   w22, w22, wzr, ne
        mov     w0, w22
        bl      enc_slot
        cbz     x0, 7f
        mov     x23, x0                         // x23: its first slot
        mov     x24, x0
2:      mov     x0, x24
        bl      slot_zero
        add     x24, x24, #SLOT
        subs    w22, w22, #1
        b.ne    2b
        ldp     w9, w10, [x19, #PE_CFG]
        STRG    w9, enc_row_cfg
        STRG    w10, enc_row_pf
        STRG    wzr, enc_many
        mov     x0, x23
        ldr     w1, [x19, #PE_KERNEL]
        ldp     w2, w3, [x19, #PE_REGS]
        ldr     w4, [x19, #PE_BLOCK]
        bl      ops_qmd
        cbnz    w0, 8f
        add     x0, x23, #CBUF
        mov     x1, x20
        LADR    x2, ops_ctx
        mov     x3, x23
        mov     x4, x21
        ldr     x9, [x19, #PE_ARGS]
        blr     x9
        ldr     x9, [x19, #PE_SHAPE]
        cbz     x9, 3f
        mov     x0, x23
        mov     x1, x20
        LDRG    w2, ops_ctx + OC_B
        LADR    x3, ops_ctx
        blr     x9
3:      STRG    wzr, enc_row_cfg
        STRG    wzr, enc_row_pf
        LDRG    w0, enc_many                    // one of the row's own launches is not there
        cbnz    w0, 10f
        mov     x0, x20
        ldr     w1, [x19, #PE_OUT_FMT]
        and     w1, w1, #0xff
        ldr     w2, [x19, #PE_OP]
        bl      note_forms
        cbz     x21, 4f
        bl      pair2_fmt
        mov     w1, w0
        mov     x0, x21
        ldr     w2, [x21, #OPA_OP]
        bl      note_forms
4:      STRG    w25, ops_ctx + OC_B
        mov     w0, #0
        LEAVE
7:      mov     w0, #5
        b       9f
10:     mov     w0, #14
        b       9f
11:     mov     w0, #15
        b       9f
8:      mov     w0, #6
9:      STRG    w0, ops_err
        STRG    w25, ops_ctx + OC_B
        LEAVE

// pair2_fmt() -> w0: what a fused row (x19) writes to its pair's second OUT
pair2_fmt:
        ldr     w0, [x19, #PE_OUT_FMT]
        ubfx    w0, w0, #8, #8
        cmp     w0, #0
        mov     w9, #FMT_F32
        csel    w0, w9, w0, eq
        ret

// resolve_vas(x0 = call): the addresses of its activation slots
resolve_vas:
        ENTER
        mov     x19, x0
        ldr     w0, [x19, #OPA_IN]
        bl      ops_act_va
        str     x0, [x19, #OPA_IN_VA]
        ldr     w0, [x19, #OPA_IN2]
        bl      ops_act_va
        str     x0, [x19, #OPA_IN2_VA]
        ldr     w0, [x19, #OPA_OUT]
        bl      ops_act_va
        str     x0, [x19, #OPA_OUT_VA]
        mov     x20, #0
1:      add     x9, x19, #OPA_A3
        ldr     w0, [x9, x20, lsl #2]
        bl      ops_act_va
        add     x9, x19, #OPA_A3_VA
        str     x0, [x9, x20, lsl #3]
        add     x20, x20, #1
        cmp     x20, #5
        b.lo    1b
        LEAVE

// f32_now(w0 = handle): its f32 rows are the valid form
f32_now:
        stp     x29, x30, [sp, #-32]!
        str     w0, [sp, #16]
        bl      disown
        ldr     w0, [sp, #16]
        bl      act_ptr
        cbz     x0, 1f
        mov     w9, #1
        str     w9, [x0, #AC_F32]
1:      ldp     x29, x30, [sp], #32
        ret

// note_forms(x0 = call, w1 = FMT_* written to OUT, w2 = op)
note_forms:
        ENTER
        mov     x19, x0
        mov     w20, w1
        mov     w21, w2
        cmp     w21, #OP_ARGMAX
        b.eq    9f
        ldr     w22, [x19, #OPA_OUT]
        cmp     w21, #OP_QUANT
        b.eq    5f
        mov     w23, #3                         // the other output slots: f32
1:      mov     x0, x19
        mov     w1, w23
        bl      slot_is_out
        cbz     w0, 2f
        mov     x0, x19
        mov     w1, w23
        bl      act_slot
        cmn     w0, #1
        b.eq    2f
        bl      f32_now
2:      add     w23, w23, #1
        cmp     w23, #OPA_NACT
        b.lo    1b
        cmp     w21, #OP_CONV_L2                // it writes k to A1
        b.ne    3f
        ldr     w0, [x19, #OPA_IN2]
        cmn     w0, #1
        b.eq    3f
        bl      f32_now
3:      cmn     w22, #1
        b.eq    9f
        mov     w0, w22
        bl      disown
        mov     w0, w22
        bl      act_ptr
        cbz     x0, 9f
        and     w9, w20, #FMT_F32
        str     w9, [x0, #AC_F32]
5:      LADR    x9, g_own                       // the scratch forms' owners
        mov     w10, #-1
        LDRG    w11, ops_share_q81
        tbz     w20, #1, 1f                     // Q8_1 (Q8XS: the same storage)
        str     w22, [x9]
        str     w10, [x9, #16]
        cbz     w11, 1f
        stp     w10, w10, [x9, #8]
1:      tbz     w20, #2, 1f                     // F16P
        str     w22, [x9, #4]
1:      tbz     w20, #3, 1f                     // Q8
        stp     w22, w10, [x9, #8]
        cbz     w11, 1f
        str     w10, [x9]
1:      tbz     w20, #4, 1f                     // Q8S
        str     w22, [x9, #12]
1:      tbz     w20, #5, 1f                     // Q8XS
        str     w22, [x9, #16]
        str     w10, [x9]
1:      tbz     w20, #6, 9f                     // Q8E
        str     w22, [x9, #20]
9:      LEAVE

// ----------------------------------------------------------------------------
// ops_settle() -> w0: nothing held any more, every activation f32
        .globl  ops_settle, ops_end
ops_settle:
        ENTER
        LDRG    w9, g_pending
        cbz     w9, 1f
        STRG    wzr, g_pending
        LADR    x0, g_fopa
        bl      record_one
        cbnz    w0, 9f
1:      mov     w19, #0
2:      LDRG    w9, g_nacts
        cmp     w19, w9
        b.hs    3f
        mov     w0, w19
        bl      flush_pending
        cbnz    w0, 9f
        add     w19, w19, #1
        b       2b
3:      bl      own_none
        mov     w0, #0
9:      LEAVE

// ops_as_chunk(w0 = 1: the graph's one row is a chunk of a prompt and takes the rows for many; 0: it takes those for one) -> w0: 0, or not.
// The only writer of ops_many (tests/security/rules/settings.py): what was asked for under the old setting goes out before the new one stands
        .globl  ops_as_chunk
ops_as_chunk:
        LDRG    w9, ops_many
        cmp     w9, w0
        b.eq    1f
        stp     x29, x30, [sp, #-32]!
        str     w0, [sp, #16]
        bl      ops_settle
        cbnz    w0, 2f
        ldr     w9, [sp, #16]
        STRG    w9, ops_many
2:      ldp     x29, x30, [sp], #32
        ret
1:      mov     w0, #0
        ret

ops_end:
        stp     x29, x30, [sp, #-16]!
        bl      ops_settle
        cbnz    w0, 9f
        bl      enc_end
9:      ldp     x29, x30, [sp], #16
        ret

        .section .rodata
out_slots:                                      // the slots each op writes, the x86-64 recorder's table
        OUT_SLOTS
        .if     (. - out_slots) - OP_COUNT
        .error  "out_slots: one byte an op (gpu/bm/runtime/ops/graph.asm)"
        .endif
        .if     OP_COUNT > 64
        .error  "record_one shifts pack_hold_ops by an op's number"
        .endif
        .if     (FMT_Q8E - 64) | (OPA_SIZE & 15) | (OPA_NACT - 8)
        .error  "g_own has six forms, a call is copied 16 bytes at a time, act_slot knows 8 slots"
        .endif

        .bss
        .balign 64
        .globl  ops_ctx, ops_mode, ops_many, ops_err
ops_ctx:        .skip   OC_SIZE
        .balign 16
g_acts:         .skip   MAX_ACTS * AC_SIZE
        .balign 16
e_opa:          .skip   OPA_SIZE
e_opa2:         .skip   OPA_SIZE
g_fopa:         .skip   OPA_SIZE
        .balign 8
g_own:          .skip   24
g_q8e2:         .skip   28                      // the other half of FMT_Q8E's scratch: codes, scales, sums; its owner
        .balign 8
g_lane_used:    .skip   8                       // lane_forms
g_lane:         .skip   4                       // the lane of the calls from here on
g_call_lane:    .skip   4                       // ... of the call whose launches go out
ops_mode:       .skip   8                       // PM_*
ops_many:       .skip   4                       // 1: a chunk of one row
ops_share_q81:  .skip   4                       // 1: Q8_1 is kept in Q8's storage
ops_err:        .skip   4
g_nacts:        .skip   4
g_pending:      .skip   4
        .section .note.GNU-stack, "", %progbits
