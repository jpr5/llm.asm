// ============================================================================
// rulevm.s -- the rules for tools (server/internal/rules/tools.rules), run: what a request
// says of tools is checked, and a conversation with them becomes the segments of a prompt and
// the grammar program of its answer. The server runs the same instructions
// (server/rulevm.go); here they come out of shared/tool_rules.inc.
//
//   rule_open(x0 = TL_*) -> x0: 0 the request has nothing to do with tools, 1 it has, 2 it is
//       refused: x1 = code, x2 = param, x3 = message, 3 a value isn't JSON
//   rule_frame(x0 = TL_*, x1 = dst, x2 = end) -> x0 = the end of the segments there and
//       x1 = how many; 0: no room; -1: refused, x3 = why, x1 = code or 0, x2 = param; 1: the prompt is that of ordinary
//       messages, x1 of them at x2 (MSG_*)
//   rule_template(x0 = the model file's chat template, x1 = its bytes): takes the text of its maker's that the rules need
//                                 into rule_own: {u64 its bytes, 0: it isn't there; u64 what stood there, whatever it was; the text}
//   rule_program() -> x0, x1 = after rule_frame: the packed program, or x1 = 0: no room
//   rule_lists(x0 = dst, x1 = end) -> after rule_frame: the names of the request's functions, each {u16 bytes, the
//       bytes}, 0xFFFF at the end; x0 -> the same of the program's control tokens; x1 -> of the texts that are a call if an
//       answer begins with one. x0 = 0: no room
//
// Nothing of a request is an instruction or an address here. Its JSON becomes nodes, its texts
// stay where they are or go into the pool, and every way through is counted (x19): nodes, pool,
// stack, calls and steps have ends, and past one the request is refused.
//
// x19 = steps left, x20 = next instruction, x21 = the function's variables, x22 = the end of
// the stack, x23 = tr_code, x28 = the state (V_*). A value is two words: a number, a node or 0, or a
// text and its length. The routines here clobber x0 to x17 and no more.
// The same as x86/baremetal/platform/rulevm.asm, part by part.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .macro  RULE_NODES reg                  // JSON values of a request and of what the rules make of it: so many there is room for
        SIZE_OF \reg, VALUES_MOST, -3
        LDG     x16, g_less
        sub     \reg, \reg, x16
        .endm
        .equ    RULE_POOL,      4194304         // bytes of texts that aren't in the request as they are
        .equ    RULE_KEPT,      2097152         // bytes that cap collects
        .equ    RULE_CAPS,      32
        .equ    PG_STATES,      384             // of a program, as the engine takes it (aarch64/jgram.s P_*)
        .equ    PG_TEXTS,       1024
        .equ    PG_NAMED,       256
        .equ    PG_VALUES,      128

        .equ    N_KIND,         0               // a node: '{' '[' '"' '0' 't' 'f' 'n'
        .equ    N_NUM,          4               // a number of the rules' own
        .equ    N_FIRST,        8               // its members or elements,
        .equ    N_LAST,         16
        .equ    N_NEXT,         24              // the next one beside it,
        .equ    N_COUNT,        32
        .equ    N_KEYLEN,       36              // its name there,
        .equ    N_KEY,          40
        .equ    N_TEXT,         48              // its text, or a number's
        .equ    N_RAW,          56              // and how the client wrote it
        .equ    N_TEXTLEN,      64
        .equ    N_RAWLEN,       68
        .equ    N_SIZE,         72

        .equ    PE_TEXT,        0               // an entry of a program: its text,
        .equ    PE_LEN,         8
        .equ    PE_NEXT,        12
        .equ    PE_FLAGS,       16              // the function it chooses + 1, 1 << 31: the arguments begin; a value's flags
        .equ    PE_STATE,       20              // and whose it is, unsigned: the control tokens of none come last
        .equ    PE_SIZE,        24

        .equ    V_MEM,          0               // the nodes, the pool, what cap collects
        .equ    V_NODE_AT,      8
        .equ    V_POOL,         16
        .equ    V_POOL_AT,      24
        .equ    V_KEPT,         32
        .equ    V_KEPT_AT,      40
        .equ    V_STEPS,        48
        .equ    V_SP,           56              // run's stack: past a limit it is left at once
        .equ    V_JSON_SP,      64              // json_read's
        .equ    V_IDS,          72
        .equ    V_CODE,         80
        .equ    V_PARAM,        88
        .equ    V_WHY,          96
        .equ    V_OUT,          104             // the segments: where the next byte goes, their end,
        .equ    V_OUT_END,      112
        .equ    V_OPEN,         120             // the one that is being written, or 0,
        .equ    V_TOKS,         128             // one of tokens that may go on, or 0
        .equ    V_SEGS,         136             // u32 from here on
        .equ    V_DEPTH,        140
        .equ    V_CAPS,         144
        .equ    V_MODE,         148
        .equ    V_INDENT,       152
        .equ    V_STATE,        156
        .equ    V_NSTATES,      160
        .equ    V_NTEXTS,       164
        .equ    V_NNAMED,       168
        .equ    V_NVALUES,      172
        .equ    V_NSTRINGS,     176
        .equ    V_BYTE,         180
        .equ    V_MORE,         184             // digits that dec_split left out: 1 when one of them isn't 0
        .equ    V_ESC,          188             // 16 bytes
        .equ    V_DIGITS,       208             // 64
        .equ    V_FLOAT,        272             // 64
        .equ    V_SHOWN,        336             // where the outline of the calls begins, or 0,
        .equ    V_NSHOWN,       344             // and the segments in front of it
        .equ    V_VARS,         352
        // the stack, the calls and the lists stand behind one another after the variables
        .equ    PG_STRINGS,     PG_TEXTS + PG_NAMED + PG_VALUES

// ---- shared/tool_rules.inc, once per pass ----
        .ifndef TR_KINDS                        // the kinds of models that this image is for (RK_*)
        .set    TR_KINDS, 0xFFFFFFFF
        .endif
.macro  TR_NOTE text:vararg
.endm
.macro  TR_NUM name, value:vararg
        .if     TR_PASS == 1
        .set    \name, \value
        .endif
.endm
.macro  TR_OP name, kinds
        .if     TR_PASS == 1
        .set    RO_\name, \kinds
        .elseif TR_PASS == 2
        .if     (\kinds) & TR_KINDS
        .word   rop_\name - .                   // (from its own place: the code may be in many sections)
        .else
        .word   vm_limit - .
        .endif
        .endif
.endm
.macro  TR_FN name, n, kinds, params, slots
        .if     TR_PASS == 3
        .set    tr_in, (\kinds) & TR_KINDS
        .if     tr_in
tr_f_\n:
        .byte   \params, \slots
        .endif
        .elseif TR_PASS == 4
        .if     (\kinds) & TR_KINDS
        .hword  tr_f_\n - tr_code
        .else
        .hword  0
        .endif
        .endif
.endm
.macro  TR_C bytes:vararg
        .if     TR_PASS == 3
        .if     tr_in
        .byte   \bytes
        .endif
        .endif
.endm
.macro  TR_S text
        .if     TR_PASS == 3
        .if     tr_in
        .ascii  "\text"
        .endif
        .endif
.endm
.macro  TR_TEXT n, kinds
        .if     TR_PASS == 3
        .set    tr_in, (\kinds) & TR_KINDS
        .if     tr_in
tr_t_\n:
        .hword  tr_e_\n - tr_t_\n - 2
        .endif
        .elseif TR_PASS == 5
        .if     (\kinds) & TR_KINDS
        .hword  tr_t_\n - tr_code
        .else
        .hword  0
        .endif
        .endif
.endm
.macro  TR_TEND n
        .if     TR_PASS == 3
        .if     tr_in
tr_e_\n:
        .endif
        .endif
.endm
.macro  TR_PAIRS n
        .if     TR_PASS == 3
        .set    tr_in, RU_esc_\n & TR_KINDS
tr_p_\n:
        .endif
.endm
.macro  TR_OWN
        .if     TR_PASS == 3
        .set    tr_in, RU_own & TR_KINDS
tr_own:
        .endif
.endm
.macro  TR_PRINT
        .if     TR_PASS == 3
        .set    tr_in, RU_dump_4 & TR_KINDS
tr_print:
        .endif
.endm
.macro  TR_END
        .if     TR_PASS == 3
tr_print_end:
        .endif
.endm
        .set    tr_in, 0
        .set    TR_PASS, 1
        .include "tool_rules.inc"

        .section .rodata
        .balign 4
rop_table:
        .set    TR_PASS, 2
        .include "tool_rules.inc"
        .balign 2
tr_fns:
        .set    TR_PASS, 4
        .include "tool_rules.inc"
tr_texts:
        .set    TR_PASS, 5
        .include "tool_rules.inc"
tr_code:
        .hword  0                               // (0: not in this image)
        .set    TR_PASS, 3
        .include "tool_rules.inc"

        .text
        .global rule_init, rule_open, rule_frame, rule_program, rule_lists, rule_template, rule_own

.macro  CONST reg, value                        // up to 32 bits
        mov     \reg, #((\value) & 0xFFFF)
        movk    \reg, #(((\value) >> 16) & 0xFFFF), lsl #16
.endm
// one more step of a loop
.macro  STEP
        subs    x19, x19, #1
        b.mi    vm_limit
.endm
.macro  CHARGE bytes                            // a step for every 16 that are compared
        subs    x19, x19, \bytes, lsr #4
        b.mi    vm_limit
.endm
.macro  EMITS text                              // a text of ours
        .pushsection .rodata
.Lem\@: .ascii  "\text"
.Leme\@:
        .popsection
        ADRL    x1, .Lem\@
        mov     x2, #(.Leme\@ - .Lem\@)
        bl      emit
.endm
.macro  EMITC c
        mov     w0, #\c
        bl      emit_byte
.endm
// a routine's frame: x30 and up to four registers
.macro  IN a=x24, b=x25, c=x26, d=x27
        stp     x29, x30, [sp, #-48]!
        stp     \a, \b, [sp, #16]
        stp     \c, \d, [sp, #32]
.endm
.macro  OUT a=x24, b=x25, c=x26, d=x27
        ldp     \a, \b, [sp, #16]
        ldp     \c, \d, [sp, #32]
        ldp     x29, x30, [sp], #48
.endm

// rule_init(): its memory, once
rule_init:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        RULE_NODES x0
        mov     x9, #(N_SIZE + MSG_SIZE / 2)    // (a message is two values and more)
        mul     x0, x0, x9
        SIZE_OF x9, RULE_POOL, 2
        add     x0, x0, x9
        SIZE_OF x9, RULE_KEPT, 1
        add     x0, x0, x9
        bl      plat_alloc
        cbz     x0, 1f
        STG     x0, v_all
        ldp     x29, x30, [sp], #16
        ret
1:      ADRL    x0, s_no_mem
        bl      plat_no_mem
        .size rule_init, . - rule_init

// ---- the machine ----

// run(w0 = function) -> x0 = 0 and x1 = its number; 1: refused (V_CODE, V_PARAM, V_WHY)
run:
        ENTER
        ADRL    x28, v_all
        mov     x9, sp
        str     x9, [x28, #V_SP]
        ldr     x19, [x28, #V_STEPS]
        ADRL    x23, tr_code
        ADRL    x22, v_stack
        mov     x21, x22
        mov     x20, x23
        str     wzr, [x28, #V_DEPTH]
        str     wzr, [x28, #V_CAPS]
        ldr     x9, [x28, #V_KEPT]
        str     x9, [x28, #V_KEPT_AT]
        b       vm_call

vm_done:
        ADRL    x9, v_stack
        mov     x1, #0
        cmp     x22, x9
        b.ls    1f
        ldr     x1, [x9]
1:      mov     x0, #0
vm_exit:
        ldr     x9, [x28, #V_SP]
        mov     sp, x9
        str     x19, [x28, #V_STEPS]
        LEAVE
vm_limit:                                       // from anywhere under run
        ADRL    x9, s_inv
        ADRL    x10, s_messages
        ADRL    x11, s_limit
        stp     x9, x10, [x28, #V_CODE]
        str     x11, [x28, #V_WHY]
vm_refuse:
        mov     x0, #1
        mov     x1, #0
        b       vm_exit
vm_number:                                      // between two doubles, and which is nearer takes the digits that aren't read
        ADRL    x9, s_inv
        ADRL    x10, s_messages
        ADRL    x11, s_number
        stp     x9, x10, [x28, #V_CODE]
        str     x11, [x28, #V_WHY]
        b       vm_refuse
vm_full:                                        // the frame has no more room
        mov     x0, #2
        b       vm_exit

rop_call:
        ldrb    w0, [x20], #1
vm_call:                                        // w0 = the function
        ADRL    x9, tr_fns
        ldrh    w0, [x9, w0, uxtw #1]
        cbz     w0, vm_limit
        add     x1, x23, x0
        ldr     w9, [x28, #V_DEPTH]
        add     w9, w9, #1
        cmp     w9, #RULE_DEPTH
        b.hi    vm_limit
        str     w9, [x28, #V_DEPTH]
        ADRL    x10, v_frames - 32
        add     x10, x10, x9, lsl #5
        stp     x20, x21, [x10]
        ldrb    w11, [x1], #1                   // parameters, variables
        ldrb    w12, [x1], #1
        str     x1, [x10, #16]                  // (jumps count from there)
        mov     x20, x1
        sub     x21, x22, x11, lsl #4
        add     x12, x21, x12, lsl #4
        ADRL    x9, v_stack_end
        cmp     x12, x9
        b.hi    vm_limit
1:      cmp     x22, x12
        b.hs    vm_next
        stp     xzr, xzr, [x22], #16
        b       1b
vm_next:
        STEP
        ldrb    w0, [x20], #1
        ADRL    x9, rop_table
        add     x9, x9, x0, lsl #2
        ldrsw   x0, [x9]
        add     x0, x0, x9
        br      x0

rop_retv:
        ldp     x0, x1, [x22, #-16]
        stp     x0, x1, [x21]
        add     x22, x21, #16
        b       vm_return
rop_ret:
        mov     x22, x21
vm_return:
        ldr     w9, [x28, #V_DEPTH]
        subs    w9, w9, #1
        str     w9, [x28, #V_DEPTH]
        ADRL    x10, v_frames
        add     x10, x10, x9, lsl #5
        ldp     x20, x21, [x10]
        b.eq    vm_done
        b       vm_next

rop_jz:
        ldr     x9, [x22, #-16]!
        cbz     x9, rop_jmp
        add     x20, x20, #2
        b       vm_next
rop_jmp:                                        // from the function's first instruction on
        ldrh    w0, [x20]
        ldr     w9, [x28, #V_DEPTH]
        ADRL    x10, v_frames - 16
        add     x10, x10, x9, lsl #5
        ldr     x10, [x10]
        add     x20, x10, x0
        b       vm_next

rop_int:
        ldrh    w0, [x20], #2
        b       push_num
rop_load:
        ldrb    w0, [x20], #1
        add     x9, x21, x0, lsl #4
        ldp     x0, x1, [x9]
        b       push_two
rop_store:
        ldrb    w0, [x20], #1
        add     x9, x21, x0, lsl #4
        ldp     x0, x1, [x22, #-16]!
        stp     x0, x1, [x9]
        b       vm_next
rop_get:
        ldrb    w0, [x20], #1
        add     x9, x28, #V_VARS
        add     x9, x9, x0, lsl #4
        ldp     x0, x1, [x9]
        b       push_two
rop_put:
        ldrb    w0, [x20], #1
        add     x9, x28, #V_VARS
        add     x9, x9, x0, lsl #4
        ldp     x0, x1, [x22, #-16]!
        stp     x0, x1, [x9]
        b       vm_next
rop_drop:
        sub     x22, x22, #16
        b       vm_next

rop_str:
        bl      text_at
        mov     x0, x1
        mov     x1, x2
push_two:                                       // x0, x1
        ADRL    x9, v_stack_end
        cmp     x22, x9
        b.hs    vm_limit
        stp     x0, x1, [x22], #16
        b       vm_next
push_num:                                       // x0
        mov     x1, #0
        b       push_two
rop_lit:
        bl      text_at
        bl      emit
        b       vm_next
rop_emit:
        ldp     x1, x2, [x22, #-16]!
        bl      emit
        b       vm_next

// ---- numbers ----
rop_not:
        ldr     x9, [x22, #-16]
        cmp     x9, #0
set_bool:
        cset    x0, eq
set_top:                                        // x0 instead of the topmost value
        stp     x0, xzr, [x22, #-16]
        b       vm_next
set_two:                                        // x0 instead of the two topmost
        sub     x22, x22, #16
        b       set_top
.macro  TWO a, b                                // the two topmost numbers; one less on the stack
        ldr     \a, [x22, #-32]
        ldr     \b, [x22, #-16]!
.endm
rop_add:
        TWO     x9, x10
        add     x0, x9, x10
        b       set_top
rop_sub:
        TWO     x9, x10
        sub     x0, x9, x10
        b       set_top
rop_same:                                       // (of nodes)
rop_eq:
        TWO     x9, x10
        cmp     x9, x10
        b       set_bool
rop_gt:
        TWO     x9, x10
        cmp     x9, x10
        cset    x0, gt
        b       set_top
rop_number:
        ldr     x0, [x22, #-16]!
        add     x12, x28, #V_DIGITS + 32
        mov     x1, x12
        cmp     x0, #0
        cneg    x9, x0, lt
        mov     x10, #10
1:      udiv    x11, x9, x10
        msub    x13, x11, x10, x9
        add     w13, w13, #'0'
        strb    w13, [x1, #-1]!
        mov     x9, x11
        cbnz    x9, 1b
        tbz     x0, #63, 2f
        mov     w13, #'-'
        strb    w13, [x1, #-1]!
2:      sub     x2, x12, x1
        bl      emit
        b       vm_next
rop_space:
        ldr     x24, [x22, #-16]!
1:      subs    x24, x24, #1
        b.mi    vm_next
        EMITC   32                              // a space
        STEP
        b       1b
rop_id:
        ldr     x9, [x22, #-16]
        cmp     x9, #10                         // (READY's, chat.inc CR_IDS)
        b.hs    vm_limit
        ldr     x10, [x28, #V_IDS]
        ldr     w0, [x10, x9, lsl #2]
        b       set_top

// ---- texts ----
rop_len:
        ldr     x0, [x22, #-8]
        b       set_top
rop_runes:
        ldp     x1, x2, [x22, #-16]
        mov     x3, x2
        bl      charge
        mov     x0, #0
1:      cbz     x2, set_top
        sub     x2, x2, #1
        ldrb    w9, [x1], #1
        and     w9, w9, #0xC0
        cmp     w9, #0x80
        cinc    x0, x0, ne
        b       1b
rop_teq:
        ldp     x0, x9, [x22, #-32]
        ldp     x1, x2, [x22, #-16]
        cmp     x9, x2
        b.ne    set_no
same_two:
        CHARGE  x2
        bl      k_memeq
        b       set_two
set_no:
        mov     x0, #0
        b       set_two
rop_starts:
        ldp     x0, x9, [x22, #-32]
        ldp     x1, x2, [x22, #-16]
        cmp     x9, x2
        b.lo    set_no
        b       same_two
rop_ends:
        ldp     x0, x9, [x22, #-32]
        ldp     x1, x2, [x22, #-16]
        subs    x9, x9, x2
        b.lo    set_no
        add     x0, x0, x9
        b       same_two
rop_find:                                       // the first place, or -1
        mov     x24, #0
        mov     x25, #1
        b       1f
rop_last:
        ldr     x24, [x22, #-24]
        ldr     x9, [x22, #-8]
        sub     x24, x24, x9
        mov     x25, #-1
1:      ldp     x26, x3, [x22, #-32]            // x24 = where first, x25 = the step
        ldr     x9, [x22, #-8]
        sub     x27, x3, x9                     // the last place
        bl      charge
2:      tbnz    x24, #63, 4f
        cmp     x24, x27
        b.gt    4f
        ldp     x1, x2, [x22, #-16]
        cbz     x2, 3f
        ldrb    w9, [x1]
        ldrb    w10, [x26, x24]
        cmp     w9, w10
        b.ne    5f
        add     x0, x26, x24
        CHARGE  x2
        bl      k_memeq
        cbnz    x0, 3f
5:      add     x24, x24, x25
        b       2b
3:      mov     x0, x24
        b       set_two
4:      mov     x0, #-1
        b       set_two
rop_part:                                       // text, from, to: as much of that as there is
        ldr     x9, [x22, #-16]                 // to
        ldr     x10, [x22, #-32]                // from
        sub     x22, x22, #32
        ldp     x0, x1, [x22, #-16]
        cmp     x9, #0
        csel    x9, x9, xzr, gt
        cmp     x9, x1
        csel    x9, x9, x1, lt
        cmp     x10, #0
        csel    x10, x10, xzr, gt
        cmp     x10, x9
        csel    x10, x10, x9, lt
        add     x0, x0, x10
        sub     x1, x9, x10
        stp     x0, x1, [x22, #-16]
        b       vm_next
rop_byte:
        ldr     x9, [x22, #-16]
        ldp     x10, x11, [x22, #-32]
        cmp     x9, x11
        b.hs    vm_limit
        ldrb    w0, [x10, x9]
        b       set_two
rop_upper:                                      // a to z
        ldp     x1, x2, [x22, #-16]
        bl      pool_copy
        str     x0, [x22, #-16]
        ldr     x2, [x22, #-8]
1:      cbz     x2, vm_next
        sub     x2, x2, #1
        ldrb    w9, [x0, x2]
        sub     w10, w9, #'a'
        cmp     w10, #26
        b.hs    1b
        sub     w9, w9, #32
        strb    w9, [x0, x2]
        b       1b
rop_strip:                                      // 1 in front, 2 behind, 4 newlines only
        ldrb    w24, [x20], #1
        ldp     x25, x26, [x22, #-16]
        mov     x3, x26
        bl      charge
        add     x26, x26, x25                   // the end
        tbz     w24, #0, 2f
1:      mov     x1, x25
        bl      blank_here
        add     x25, x25, x0
        cbnz    x0, 1b
2:      tbz     w24, #1, 4f
3:      bl      blank_last
        sub     x26, x26, x0
        cbnz    x0, 3b
4:      sub     x26, x26, x25
        stp     x25, x26, [x22, #-16]
        b       vm_next
rop_cap:
        ldr     w9, [x28, #V_CAPS]
        cmp     w9, #RULE_CAPS
        b.hs    vm_limit
        ldr     x10, [x28, #V_KEPT_AT]
        ADRL    x11, v_cap_at
        str     x10, [x11, x9, lsl #3]
        add     w9, w9, #1
        str     w9, [x28, #V_CAPS]
        b       vm_next
rop_capend:
        ldr     w9, [x28, #V_CAPS]
        sub     w9, w9, #1
        str     w9, [x28, #V_CAPS]
        ADRL    x11, v_cap_at
        ldr     x1, [x11, x9, lsl #3]
        ldr     x2, [x28, #V_KEPT_AT]
        str     x1, [x28, #V_KEPT_AT]
        sub     x24, x2, x1
        mov     x2, x24
        bl      pool_copy
        mov     x1, x24
        b       push_two
        .if     RO_digest & TR_KINDS
rop_digest:                                     // SHA-256, in hex
        ADRL    x0, v_sha
        bl      sha256_init
        ADRL    x0, v_sha
        ldp     x1, x2, [x22, #-16]
        bl      sha256_update
        ADRL    x0, v_sha
        add     x1, x28, #V_DIGITS
        bl      sha256_final
        mov     x2, #64
        bl      pool_take
        mov     x1, #64
        stp     x0, x1, [x22, #-16]
        add     x1, x28, #V_DIGITS
        ADRL    x11, s_hex
        mov     w2, #32
1:      ldrb    w9, [x1], #1
        lsr     w10, w9, #4
        and     w9, w9, #15
        ldrb    w10, [x11, x10]
        ldrb    w9, [x11, x9]
        strb    w10, [x0], #1
        strb    w9, [x0], #1
        subs    w2, w2, #1
        b.ne    1b
        b       vm_next
        .endif

// ---- JSON values ----
rop_member:
        bl      text_at
        ldr     x0, [x22, #-16]
        cbz     x0, set_top
        ldr     w9, [x0, #N_KIND]
        cmp     w9, #'{'
        b.ne    1f
        bl      node_find
        b       set_top
1:      mov     x0, #0
        b       set_top
.macro  FIELD name, reg, at                     // a node's word; 0 of none
rop_\name:
        ldr     x0, [x22, #-16]
        cbz     x0, set_top
        ldr     \reg, [x0, #\at]
        b       set_top
.endm
        FIELD   kind, w0, N_KIND
        FIELD   first, x0, N_FIRST
        FIELD   next, x0, N_NEXT
        FIELD   count, w0, N_COUNT
        FIELD   num, w0, N_NUM
rop_setnum:
        ldr     x9, [x22, #-32]
        ldr     x10, [x22, #-16]
        sub     x22, x22, #32
        cbz     x9, vm_limit
        str     w10, [x9, #N_NUM]
        b       vm_next
rop_key:
        ldr     x9, [x22, #-16]
        cbz     x9, set_none
        ldr     x0, [x9, #N_KEY]
        ldr     w1, [x9, #N_KEYLEN]
set_text:                                       // x0, x1 instead of the topmost value
        stp     x0, x1, [x22, #-16]
        b       vm_next
set_none:
        mov     x0, #0
        b       set_top
rop_text:
        ldr     x9, [x22, #-16]
        cbz     x9, set_none
        ldr     w10, [x9, #N_KIND]
        cmp     w10, #'"'
        b.ne    set_none
        ldr     x0, [x9, #N_TEXT]
        ldr     w1, [x9, #N_TEXTLEN]
        b       set_text
rop_truthy:                                     // as in a template's "if"
        ldr     x9, [x22, #-16]
        cbz     x9, set_none
        ldr     w10, [x9, #N_KIND]
        cmp     w10, #'t'
        b.eq    set_bool
        ldr     w11, [x9, #N_TEXTLEN]
        cmp     w10, #'"'
        b.eq    1f
        cmp     w10, #'0'
        b.eq    2f
        ldr     w11, [x9, #N_COUNT]             // (0 for f and n)
1:      cmp     w11, #0
        cset    x0, ne
        b       set_top
2:      ldr     x12, [x9, #N_TEXT]              // a number that has more than -, 0 and .
3:      cbz     w11, set_none
        sub     w11, w11, #1
        ldrb    w10, [x12], #1
        cmp     w10, #'0'
        b.eq    3b
        sub     w10, w10, #'-'
        cmp     w10, #1
        b.ls    3b
        mov     x0, #1
        b       set_top
rop_has:                                        // that text among the elements
        ldr     x24, [x22, #-32]
        cbz     x24, set_no
        ldr     w9, [x24, #N_KIND]
        cmp     w9, #'['
        b.ne    set_no
        ldr     x24, [x24, #N_FIRST]
1:      cbz     x24, set_no
        STEP
        ldp     x1, x2, [x22, #-16]
        ldr     w9, [x24, #N_KIND]
        cmp     w9, #'"'
        b.ne    2f
        ldr     w9, [x24, #N_TEXTLEN]
        cmp     x9, x2
        b.ne    2f
        ldr     x0, [x24, #N_TEXT]
        CHARGE  x2
        bl      k_memeq
        cbnz    x0, set_two
2:      ldr     x24, [x24, #N_NEXT]
        b       1b
rop_new:
        bl      node_new
        ldr     x9, [x22, #-16]
        str     w9, [x0, #N_KIND]
        b       set_top
rop_string:
        bl      node_new
        ldp     x9, x10, [x22, #-16]
        str     x9, [x0, #N_TEXT]
        str     w10, [x0, #N_TEXTLEN]
        mov     w9, #'"'
        str     w9, [x0, #N_KIND]
        b       set_top
rop_attach:                                     // to an array, or an object by that name
        ldr     x3, [x22, #-16]
        cbnz    x3, 1f
        bl      node_new
        mov     x3, x0
1:      sub     x22, x22, #48
        ldr     x0, [x22]
        cbz     x0, vm_limit
        ldp     x1, x2, [x22, #16]
        bl      node_set
        b       vm_next
rop_sort:
        ldrb    w1, [x20], #1
        ldr     x0, [x22, #-16]
        bl      node_sort
        b       vm_next
rop_parse:
        ldp     x1, x2, [x22, #-16]
        bl      json_read
        b       set_top
rop_raw:                                        // without the white space between its parts
        ldr     x9, [x22, #-16]!
        cbz     x9, vm_next
        ldr     x24, [x9, #N_RAW]
        ldr     w3, [x9, #N_RAWLEN]
        add     x26, x24, x3
        bl      charge
1:      mov     x25, x24                        // from x24 on: up to a blank outside a text
        mov     w10, #0                         // in a text
2:      cmp     x25, x26
        b.hs    5f
        ldrb    w9, [x25], #1
        cmp     w9, #'"'
        b.ne    3f
        eor     w10, w10, #1
        b       2b
3:      cmp     w9, #92
        b.ne    4f
        cbz     w10, 2b
        add     x25, x25, #1
        b       2b
4:      cmp     w9, #' '
        b.hi    2b
        cbnz    w10, 2b
        mov     x1, x24
        sub     x2, x25, x24
        sub     x2, x2, #1
        bl      emit
        mov     x24, x25
        b       1b
5:      mov     x1, x24
        sub     x2, x26, x24
        bl      emit
        b       vm_next
rop_dump:
        ldrb    w9, [x20], #1
        str     w9, [x28, #V_MODE]
        str     wzr, [x28, #V_INDENT]
        ldr     x0, [x22, #-16]!
        .if     RU_dump_4 & TR_KINDS
        cmp     w9, #4
        b.ne    1f
        cbz     x0, vm_next
        ldr     w9, [x0, #N_KIND]
        cmp     w9, #'"'                        // str() of a text is the text
        b.ne    1f
        ldr     x1, [x0, #N_TEXT]
        ldr     w2, [x0, #N_TEXTLEN]
        bl      emit
        b       vm_next
1:
        .endif
        bl      dump
        b       vm_next
rop_esc:
        ldrb    w9, [x20], #1
        ldp     x1, x2, [x22, #-16]!
        .if     (RU_esc_1 | RU_esc_2 | RU_esc_3) & TR_KINDS
        ADRL    x24, tr_p_1
        cmp     w9, #1
        b.eq    1f
        ADRL    x24, tr_p_2
        cmp     w9, #2
        b.eq    1f
        ADRL    x24, tr_p_3
        cmp     w9, #3
        b.eq    1f
        .endif
        bl      quoted
        b       vm_next
        .if     (RU_esc_1 | RU_esc_2 | RU_esc_3) & TR_KINDS
1:      mov     x25, x1                         // x24 = {length, bytes} of what is replaced and of what stands there instead ...
        mov     x26, x1                         // x25: what is not written yet, x26 the cursor, x27 the end
        add     x27, x1, x2
2:      cmp     x26, x27
        b.hs    7f
        STEP
        mov     x4, x24
3:      ldrb    w5, [x4], #1
        cbz     w5, 5f
        sub     x9, x27, x26
        cmp     x9, x5
        b.lo    4f
        mov     x0, x26
        mov     x1, x4
        mov     x2, x5
        bl      k_memeq
        cbnz    x0, 6f
4:      add     x4, x4, x5
        ldrb    w5, [x4], #1
        add     x4, x4, x5
        b       3b
5:      add     x26, x26, #1
        b       2b
6:      stp     x4, x5, [sp, #-16]!
        mov     x1, x25
        sub     x2, x26, x25
        bl      emit
        ldp     x4, x5, [sp], #16
        add     x26, x26, x5
        mov     x25, x26
        add     x1, x4, x5
        ldrb    w2, [x1], #1
        bl      emit
        b       2b
7:      mov     x1, x25
        sub     x2, x27, x25
        bl      emit
        b       vm_next
        .endif

// ---- the prompt ----
rop_tok:
        bl      seg_close
        ldr     x9, [x28, #V_TOKS]
        cbnz    x9, 1f
        bl      seg_new
        mov     w10, #1
        str     w10, [x9]
        str     x9, [x28, #V_TOKS]
1:      ldp     x10, x11, [x28, #V_OUT]
        add     x12, x10, #4
        cmp     x12, x11
        b.hi    vm_full
        str     x12, [x28, #V_OUT]
        ldr     w11, [x22, #-16]!
        str     w11, [x10]
        ldr     w11, [x9, #4]
        add     w11, w11, #1
        str     w11, [x9, #4]
        b       vm_next
rop_named:
        bl      seg_close
        ldur    x9, [x22, #-8]                  // without a text: the outline of the calls begins (tools.rules)
        cbnz    x9, 1f
        ldr     x9, [x28, #V_OUT]
        ldr     w10, [x28, #V_SEGS]
        str     x9, [x28, #V_SHOWN]
        str     w10, [x28, #V_NSHOWN]
1:
        bl      seg_new
        mov     w10, #7
        str     w10, [x9]
        str     x9, [x28, #V_OPEN]
        ldp     x1, x2, [x22, #-16]!
        bl      out_put
        bl      seg_close
        b       vm_next
rop_mark:                                       // Gemma's quote: the piece has its text and a byte for it in front, and that byte for each
        bl      seg_text
        ldr     x24, [x28, #V_OPEN]
        ldr     w9, [x24]
        cmp     w9, #8
        b.eq    3f
        mov     w9, #8
        str     w9, [x24], #8
        ADRL    x1, s_quote                     // (room for them)
        mov     x2, #6
        bl      out_put
        ldr     x10, [x28, #V_OUT]
        sub     x11, x10, #6
1:      cmp     x11, x24
        b.ls    2f
        ldrb    w9, [x11, #-1]!
        strb    w9, [x10, #-1]!
        b       1b
2:      mov     x0, x24
        ADRL    x1, s_quote
        mov     x2, #6
        bl      k_memcpy
3:      ADRL    x1, s_quote + 5
        mov     x2, #1
        bl      out_put
        b       vm_next

// ---- the program ----
rop_state:
        ldr     w0, [x28, #V_NSTATES]
        cmp     w0, #PG_STATES
        b.hs    vm_limit
        ldr     w9, [x22, #-16]
        ADRL    x10, g_states
        str     w9, [x10, x0, lsl #2]
        str     w0, [x28, #V_STATE]
        add     w9, w0, #1
        str     w9, [x28, #V_NSTATES]
        b       set_top
rop_into:
        ldr     w9, [x22, #-16]!
        str     w9, [x28, #V_STATE]
        b       vm_next
rop_on:                                         // text, next, function + 1, start
        sub     x22, x22, #64
        ADRL    x0, g_texts
        mov     x1, #V_NTEXTS
        mov     w2, #PG_TEXTS
        bl      entry
        ldr     w9, [x22, #16]
        str     w9, [x0, #PE_NEXT]
        ldr     w9, [x22, #32]
        ldr     x10, [x22, #48]
        cbz     x10, 1f
        orr     w9, w9, #0x80000000
1:      str     w9, [x0, #PE_FLAGS]
        b       vm_next
rop_ontok:                                      // token, next, start
        sub     x22, x22, #48
        ADRL    x0, g_named
        mov     x1, #V_NNAMED
        mov     w2, #PG_NAMED
        bl      entry
        ldr     w9, [x22, #16]
        str     w9, [x0, #PE_NEXT]
        ldr     w9, [x22, #32]
        lsl     w9, w9, #31
        str     w9, [x0, #PE_FLAGS]
        b       vm_next
rop_control:                                    // (after every state's)
        sub     x22, x22, #16
        ADRL    x0, g_named
        mov     x1, #V_NNAMED
        mov     w2, #PG_NAMED
        bl      entry
        mov     w9, #-1
        str     w9, [x0, #PE_STATE]
        b       vm_next
rop_value:                                      // schema, flags
        sub     x22, x22, #32
        ADRL    x0, g_values
        mov     x1, #V_NVALUES
        mov     w2, #PG_VALUES
        bl      entry
        ldr     w9, [x22, #16]
        str     w9, [x0, #PE_FLAGS]
        b       vm_next

rop_fail:                                       // param, code, message
        sub     x22, x22, #48
        ldp     x1, x2, [x22]
        bl      pool_text
        str     x0, [x28, #V_PARAM]
        ldp     x1, x2, [x22, #16]
        bl      pool_text
        str     x0, [x28, #V_CODE]
        ldp     x1, x2, [x22, #32]
        bl      pool_text
        str     x0, [x28, #V_WHY]
        mov     x0, #1
        mov     x1, #0
        b       vm_exit

// ---- of the instructions ----

// text_at: the text whose number is next -> x1, x2
text_at:
        ldrh    w9, [x20], #2
        ADRL    x10, tr_texts
        ldrh    w9, [x10, x9, lsl #1]
        add     x1, x23, x9
        ldrh    w2, [x1], #2
        ret

// charge(x3 = bytes): a step for every 16. Clobbers x3 alone
charge:
        subs    x19, x19, x3, lsr #4
        b.mi    vm_limit
        ret

// blank_here(x1, x26 = end, w24 & 4: newlines only) -> x0 = bytes of the white space there, as Python's strip has it, or 0
blank_here:
        cmp     x1, x26
        b.hs    9f
        ldrb    w9, [x1]
        sub     x11, x26, x1
        cmp     w9, #0x80
        b.hs    1f
blank_ascii:                                    // w9
        cmp     w9, #10
        b.eq    8f
        tbnz    w24, #2, 9f
        cmp     w9, #' '
        b.eq    8f
        sub     w10, w9, #9
        cmp     w10, #5
        b.lo    8f
        sub     w10, w9, #0x1C
        cmp     w10, #4
        b.lo    8f
        b       9f
1:      tbnz    w24, #2, 9f
        cmp     x11, #2
        b.lo    9f
        ldrb    w10, [x1, #1]
        cmp     w9, #0xC2
        b.ne    2f
        cmp     w10, #0x85                      // U+0085, U+00A0
        mov     w12, #0xA0
        ccmp    w10, w12, #4, ne
        mov     x0, #2
        b.eq    7f
        b       9f
2:      cmp     x11, #3
        b.lo    9f
        ldrb    w11, [x1, #2]
        orr     w9, w10, w9, lsl #8
        mov     x0, #3
        mov     w12, #0xE19A                    // U+1680
        cmp     w9, w12
        mov     w12, #0xE380                    // U+3000
        ccmp    w9, w12, #4, ne
        b.eq    3f
        mov     w12, #0xE281                    // U+205F
        cmp     w9, w12
        b.eq    4f
        mov     w12, #0xE280                    // U+2000 to U+200A, U+2028, U+2029, U+202F
        cmp     w9, w12
        b.ne    9f
        cmp     w11, #0x8A
        b.ls    7f
        cmp     w11, #0xAF
        b.eq    7f
        sub     w11, w11, #0xA8
        cmp     w11, #1
        b.ls    7f
        b       9f
3:      cmp     w11, #0x80
        b.eq    7f
        b       9f
4:      cmp     w11, #0x9F
        b.eq    7f
9:      mov     x0, #0
7:      ret
8:      mov     x0, #1
        ret
// blank_last(x25 = start, x26 = end, w24) -> x0 = bytes of the white space in front of the end, or 0
blank_last:
        cmp     x25, x26
        b.hs    9f
        ldrb    w9, [x26, #-1]
        tbz     w9, #7, blank_ascii
        sub     x1, x26, #1                     // to the first byte of that character (a text is UTF-8)
1:      cmp     x1, x25
        b.ls    2f
        ldrb    w9, [x1]
        and     w9, w9, #0xC0
        cmp     w9, #0x80
        b.ne    2f
        sub     x1, x1, #1
        b       1b
2:      stp     x1, x30, [sp, #-16]!
        bl      blank_here
        ldp     x1, x30, [sp], #16
        sub     x9, x26, x1                     // (all of it)
        cmp     x0, x9
        csel    x0, x0, xzr, eq
        ret
9:      mov     x0, #0
        ret

// ---- what the rules write ----

// emit(x1, x2 = a text): to where cap collects, or to the prompt
emit:
        cbz     x2, 2f
        ldr     w9, [x28, #V_CAPS]
        cbz     w9, 1f
        ldp     x9, x0, [x28, #V_KEPT]
        SIZE_OF x10, RULE_KEPT, 1
        add     x9, x9, x10
        sub     x9, x9, x0
        cmp     x9, x2
        b.lo    vm_limit
        str     x30, [sp, #-16]!
        bl      k_memcpy
        str     x0, [x28, #V_KEPT_AT]
        ldr     x30, [sp], #16
2:      ret
1:      stp     x1, x30, [sp, #-32]!
        str     x2, [sp, #16]
        bl      seg_text
        ldr     x2, [sp, #16]
        ldp     x1, x30, [sp], #32
out_put:                                        // into the open segment
        ldp     x0, x9, [x28, #V_OUT]
        sub     x9, x9, x0
        cmp     x9, x2
        b.lo    vm_full
        str     x30, [sp, #-16]!
        bl      k_memcpy
        str     x0, [x28, #V_OUT]
        ldr     x30, [sp], #16
        ret

emit_byte:                                      // w0
        add     x1, x28, #V_BYTE
        strb    w0, [x1]
        mov     x2, #1
        b       emit

// seg_text(): a segment of text is open
seg_text:
        ldr     x9, [x28, #V_OPEN]
        cbnz    x9, 1f
        str     x30, [sp, #-16]!
        bl      seg_new
        mov     w10, #2
        str     w10, [x9]
        str     x9, [x28, #V_OPEN]
        ldr     x30, [sp], #16
1:      ret
// seg_new() -> x9 = a new segment's head {kind, length 0}
seg_new:
        ldp     x9, x11, [x28, #V_OUT]
        add     x10, x9, #8
        cmp     x10, x11
        b.hi    vm_full
        str     x10, [x28, #V_OUT]
        str     xzr, [x9]
        str     xzr, [x28, #V_TOKS]
        ldr     w10, [x28, #V_SEGS]
        add     w10, w10, #1
        str     w10, [x28, #V_SEGS]
        ret
// seg_close(): the open one has its length
seg_close:
        ldr     x9, [x28, #V_OPEN]
        cbz     x9, 1f
        ldr     x10, [x28, #V_OUT]
        sub     x10, x10, x9
        sub     w10, w10, #8
        str     w10, [x9, #4]
        str     xzr, [x28, #V_OPEN]
1:      ret

// pool_take(x2 = bytes) -> x0 = room for them. Clobbers x9, x10
pool_take:
        ldp     x0, x9, [x28, #V_POOL_AT]       // (the pool ends where V_KEPT begins)
        sub     x9, x9, x0
        cmp     x9, x2
        b.lo    vm_limit
        add     x10, x0, x2
        str     x10, [x28, #V_POOL_AT]
        ret
// pool_copy(x1, x2) -> x0 = a copy; pool_text: with a zero byte after it
pool_text:
        str     x30, [sp, #-16]!
        add     x2, x2, #1
        bl      pool_take
        sub     x2, x2, #1
        strb    wzr, [x0, x2]
        b       1f
pool_copy:
        str     x30, [sp, #-16]!
        bl      pool_take
1:      str     x0, [sp, #8]
        bl      k_memcpy
        ldp     x30, x0, [sp], #16
        ret

// ---- nodes ----

node_new:                                       // -> x0, all zero. Clobbers x9, x10
        ldp     x0, x9, [x28, #V_NODE_AT]       // (they end where the pool begins)
        add     x10, x0, #N_SIZE
        cmp     x10, x9
        b.hi    vm_limit
        str     x10, [x28, #V_NODE_AT]
        stp     xzr, xzr, [x0]
        stp     xzr, xzr, [x0, #16]
        stp     xzr, xzr, [x0, #32]
        stp     xzr, xzr, [x0, #48]
        str     xzr, [x0, #64]
        ret

// node_find(x0 = object, x1, x2 = name) -> x0 = the member, or 0. Keeps x1 to x3
node_find:
        ldr     x0, [x0, #N_FIRST]
1:      cbz     x0, 4f
        STEP
        ldr     w9, [x0, #N_KEYLEN]
        cmp     x9, x2
        b.ne    3f
        ldr     x10, [x0, #N_KEY]
        CHARGE  x9
2:      cbz     x9, 4f
        sub     x9, x9, #1
        ldrb    w11, [x10, x9]
        ldrb    w12, [x1, x9]
        cmp     w11, w12
        b.eq    2b
3:      ldr     x0, [x0, #N_NEXT]
        b       1b
4:      ret

// node_set(x0 = array or object, x1, x2 = name, x3 = a node that stands nowhere yet): its last element, or its member of that
// name. A name that comes twice keeps its first place and its last value
node_set:
        str     x1, [x3, #N_KEY]
        str     w2, [x3, #N_KEYLEN]
        ldr     w9, [x0, #N_KIND]
        cmp     w9, #'{'
        b.ne    2f
        stp     x0, x30, [sp, #-16]!
        bl      node_find
        mov     x4, x0
        ldp     x0, x30, [sp], #16
        cbz     x4, 2f
        ldr     x5, [x4, #N_NEXT]               // it becomes the new one, in its place
        ldp     x9, x10, [x3]
        stp     x9, x10, [x4]
        ldr     x9, [x3, #16]
        stp     x9, x5, [x4, #16]
        ldp     x9, x10, [x3, #32]
        stp     x9, x10, [x4, #32]
        ldp     x9, x10, [x3, #48]
        stp     x9, x10, [x4, #48]
        ldr     x9, [x3, #64]
        str     x9, [x4, #64]
        ret
2:      ldr     x9, [x0, #N_LAST]
        str     x3, [x0, #N_LAST]
        ldr     w10, [x0, #N_COUNT]
        add     w10, w10, #1
        str     w10, [x0, #N_COUNT]
        cbz     x9, 3f
        str     x3, [x9, #N_NEXT]
        ret
3:      str     x3, [x0, #N_FIRST]
        ret

// node_sort(x0 = node, w1 = 1: A to Z as if they were small): an object's members by the bytes of their names; what is equal
// stays in its order. x0 = the object, w1 = that, x2 = the one to put in, x3 = the one after it, x4 = a place, x5 = the one before
node_sort:
        cbz     x0, 9f
        ldr     w9, [x0, #N_KIND]
        cmp     w9, #'{'
        b.ne    9f
        str     x30, [sp, #-16]!
        ldr     x2, [x0, #N_FIRST]
        stp     xzr, xzr, [x0, #N_FIRST]        // and N_LAST
1:      cbz     x2, 8f
        ldr     x3, [x2, #N_NEXT]
        str     xzr, [x2, #N_NEXT]
        ldr     x4, [x0, #N_LAST]
        cbz     x4, 2f
        bl      6f                              // most often it goes behind the last one
        b.hi    3f
        str     x2, [x4, #N_NEXT]
        str     x2, [x0, #N_LAST]
        b       5f
2:      stp     x2, x2, [x0, #N_FIRST]
        b       5f
3:      mov     x5, #0                          // in front of the first one that it is less than
        ldr     x4, [x0, #N_FIRST]
4:      bl      6f
        b.hi    7f
        mov     x5, x4
        ldr     x4, [x4, #N_NEXT]
        b       4b
7:      str     x4, [x2, #N_NEXT]
        add     x9, x0, #N_FIRST
        add     x10, x5, #N_NEXT
        cmp     x5, #0
        csel    x9, x9, x10, eq
        str     x2, [x9]
5:      mov     x2, x3
        b       1b
8:      ldr     x30, [sp], #16
9:      ret
6:      STEP                                    // flags as of the name of x4 against that of x2: higher if x4's comes after it
        ldr     w9, [x4, #N_KEYLEN]
        ldr     w10, [x2, #N_KEYLEN]
        ldr     x11, [x4, #N_KEY]
        ldr     x12, [x2, #N_KEY]
        cmp     w9, w10
        csel    w13, w9, w10, lo
        mov     w6, w13
1:      cbz     w13, 3f
        sub     w13, w13, #1
        ldrb    w14, [x11], #1
        ldrb    w15, [x12], #1
        cbz     w1, 2f
        sub     w16, w14, #'A'
        add     w17, w14, #32
        cmp     w16, #26
        csel    w14, w17, w14, lo
        sub     w16, w15, #'A'
        add     w17, w15, #32
        cmp     w16, #26
        csel    w15, w17, w15, lo
2:      cmp     w14, w15
        b.eq    1b
        sub     w6, w6, w13                     // (charged as far as it went)
        CHARGE  x6
        cmp     w14, w15
        ret
3:      CHARGE  x6
        cmp     w9, w10
        ret

// ---- JSON ----

// json_read(x1, x2 = text) -> x0 = its value, or 0: it is no JSON. js_*: x24 = cursor, x25 = end, x26 = the node, w27 = depth
json_read:
        IN
        mov     x24, x1
        add     x25, x1, x2
        mov     w27, #0
        mov     x9, sp
        str     x9, [x28, #V_JSON_SP]
        bl      js_value
        mov     x26, x0
        bl      js_blank
        cmp     x24, x25
        b.ne    js_bad
        mov     x0, x26
        b       1f
js_bad:
        ldr     x9, [x28, #V_JSON_SP]
        mov     sp, x9
        mov     x0, #0
1:      OUT
        ret

js_blank:                                       // -> w9 = the next byte, or 0
        mov     w9, #0
        cmp     x24, x25
        b.hs    1f
        ldrb    w9, [x24]
        cmp     w9, #' '
        b.hi    1f
        b.eq    2f
        cmp     w9, #13
        b.eq    2f
        sub     w10, w9, #9
        cmp     w10, #1
        b.hi    1f
2:      add     x24, x24, #1
        b       js_blank
1:      ret

js_value:                                       // -> x0 = node
        STEP
        stp     x26, x30, [sp, #-32]!
        bl      js_blank
        cmp     x24, x25
        b.hs    js_bad
        bl      node_new
        mov     x26, x0
        str     x24, [x26, #N_RAW]
        ldrb    w9, [x24]
        str     w9, [x26, #N_KIND]
        add     w27, w27, #1
        cmp     w27, #RULE_JSON
        b.hi    js_bad
        cmp     w9, #'{'
        b.eq    5f
        cmp     w9, #'['
        b.eq    3f
        cmp     w9, #'"'
        b.eq    2f
        sub     x10, x25, x24
        cmp     x10, #4
        b.lo    1f
        ldr     w11, [x24]
        CONST    w12, 0x65757274                 // true
        cmp     w11, w12
        b.eq    11f
        CONST    w12, 0x6C6C756E                 // null
        cmp     w11, w12
        b.eq    11f
        CONST    w12, 0x736C6166                 // fals
        cmp     w11, w12
        b.ne    1f
        cmp     x10, #5
        b.lo    1f
        ldrb    w12, [x24, #4]
        cmp     w12, #'e'
        b.ne    js_bad
        add     x24, x24, #1
11:     add     x24, x24, #4
        b       9f
1:      mov     w9, #'0'
        str     w9, [x26, #N_KIND]
        bl      js_number
        b       8f
2:      bl      js_text
8:      str     x1, [x26, #N_TEXT]
        str     w2, [x26, #N_TEXTLEN]
        b       9f
3:      add     x24, x24, #1                    // an array
        bl      js_blank
        cmp     w9, #']'
        b.eq    7f
4:      bl      js_value
        mov     x3, x0
        mov     x0, x26
        mov     x1, #0
        mov     x2, #0
        bl      node_set
        bl      js_blank
        add     x24, x24, #1
        cmp     w9, #','
        b.eq    4b
        cmp     w9, #']'
        b.eq    9f
        b       js_bad
5:      add     x24, x24, #1                    // an object
        bl      js_blank
        cmp     w9, #'}'
        b.eq    7f
6:      bl      js_blank
        cmp     w9, #'"'
        b.ne    js_bad
        bl      js_text
        stp     x1, x2, [sp, #16]
        bl      js_blank
        cmp     w9, #':'
        b.ne    js_bad
        add     x24, x24, #1
        bl      js_value
        mov     x3, x0
        mov     x0, x26
        ldp     x1, x2, [sp, #16]
        bl      node_set
        bl      js_blank
        add     x24, x24, #1
        cmp     w9, #','
        b.eq    6b
        cmp     w9, #'}'
        b.eq    9f
        b       js_bad
7:      add     x24, x24, #1
9:      sub     w27, w27, #1
        ldr     x9, [x26, #N_RAW]
        sub     x9, x24, x9
        str     w9, [x26, #N_RAWLEN]
        mov     x0, x26
        ldp     x26, x30, [sp], #32
        ret

// js_text: the string at the cursor -> x1, x2: where it is, if it is there as it is, else in the pool. What is no UTF-8, and
// half a pair of \u, becomes U+FFFD. x5 = its beginning, x6 = where the next byte goes, x7 = the end of the pool
js_text:
        str     x30, [sp, #-16]!
        add     x24, x24, #1
        mov     x5, x24
1:      cmp     x24, x25
        b.hs    js_bad
        ldrb    w9, [x24]
        cmp     w9, #'"'
        b.eq    2f
        cmp     w9, #92
        b.eq    3f
        cmp     w9, #0x20
        b.lo    js_bad
        bl      utf8_here
        cbz     x0, 3f
        add     x24, x24, x0
        b       1b
2:      mov     x1, x5
        sub     x2, x24, x5
        add     x24, x24, #1
        mov     x3, x2
        bl      charge
        ldr     x30, [sp], #16
        ret
3:      ldp     x6, x7, [x28, #V_POOL_AT]
        sub     x2, x24, x5
        sub     x9, x7, x6
        cmp     x9, x2
        b.lo    vm_limit
        mov     x0, x6
        mov     x1, x5
        bl      k_memcpy
        mov     x6, x0
.Ljt_next:
        sub     x9, x7, x6
        cmp     x9, #4
        b.lo    vm_limit
        cmp     x24, x25
        b.hs    js_bad
        ldrb    w9, [x24]
        cmp     w9, #'"'
        b.eq    .Ljt_done
        cmp     w9, #92
        b.eq    .Ljt_escape
        cmp     w9, #0x20
        b.lo    js_bad
        bl      utf8_here
        cbnz    x0, 4f
        add     x24, x24, #1
        mov     w4, #0xFFFD
        b       .Ljt_rune
4:      ldrb    w9, [x24], #1
        strb    w9, [x6], #1
        subs    x0, x0, #1
        b.ne    4b
        b       .Ljt_next
.Ljt_done:
        add     x24, x24, #1
        ldr     x1, [x28, #V_POOL_AT]
        str     x6, [x28, #V_POOL_AT]
        sub     x2, x6, x1
        mov     x3, x2
        bl      charge
        ldr     x30, [sp], #16
        ret
.Ljt_escape:
        add     x9, x24, #1
        cmp     x9, x25
        b.hs    js_bad
        ldrb    w9, [x24, #1]
        add     x24, x24, #2
        cmp     w9, #'u'
        b.eq    6f
        ADRL    x10, s_escapes
        mov     w11, #8
5:      ldrb    w12, [x10], #1
        cmp     w12, w9
        b.eq    7f
        subs    w11, w11, #1
        b.ne    5b
        b       js_bad
7:      ldrb    w9, [x10, #7]
        strb    w9, [x6], #1
        b       .Ljt_next
6:      bl      hex4
        cbnz    w0, js_bad
        mov     w4, w9
        and     w10, w9, #0xFC00
        mov     w11, #0xDC00
        cmp     w10, w11
        b.eq    .Ljt_half
        mov     w11, #0xD800
        cmp     w10, w11
        b.ne    .Ljt_rune
        add     x9, x24, #2                     // the first half of a pair, and the other
        cmp     x9, x25
        b.hi    .Ljt_half
        ldrh    w9, [x24]
        mov     w10, #0x755C                    // \u
        cmp     w9, w10
        b.ne    .Ljt_half
        mov     x8, x24
        add     x24, x24, #2
        bl      hex4
        cbnz    w0, 8f
        and     w10, w9, #0xFC00
        mov     w11, #0xDC00
        cmp     w10, w11
        b.ne    8f
        and     w9, w9, #0x3FF
        and     w4, w4, #0x3FF
        orr     w4, w9, w4, lsl #10
        add     w4, w4, #0x10, lsl #12
        b       .Ljt_rune
8:      mov     x24, x8
.Ljt_half:
        mov     w4, #0xFFFD
.Ljt_rune:                                      // w4 as UTF-8
        cmp     w4, #0x80
        b.hs    1f
        strb    w4, [x6], #1
        b       .Ljt_next
1:      and     w9, w4, #63
        orr     w9, w9, #0x80
        lsr     w10, w4, #6
        cmp     w4, #0x800
        b.hs    2f
        orr     w10, w10, #0xC0
        strb    w10, [x6], #1
        strb    w9, [x6], #1
        b       .Ljt_next
2:      and     w10, w10, #63
        orr     w10, w10, #0x80
        lsr     w11, w4, #12
        cbnz    w11, 3f
3:      cmp     w4, #0x10, lsl #12
        b.hs    4f
        orr     w11, w11, #0xE0
        strb    w11, [x6], #1
        b       5f
4:      and     w11, w11, #63
        orr     w11, w11, #0x80
        lsr     w12, w4, #18
        orr     w12, w12, #0xF0
        strb    w12, [x6], #1
        strb    w11, [x6], #1
5:      strb    w10, [x6], #1
        strb    w9, [x6], #1
        b       .Ljt_next

hex4:                                           // -> w9, w0 = 1: no four hex digits. Clobbers x10, x11
        mov     w0, #1
        add     x10, x24, #4
        cmp     x10, x25
        b.hi    3f
        mov     w9, #0
1:      ldrb    w11, [x24], #1
        sub     w11, w11, #'0'
        cmp     w11, #10
        b.lo    2f
        orr     w11, w11, #32
        sub     w11, w11, #('a' - '0')
        cmp     w11, #6
        b.hs    3f
        add     w11, w11, #10
2:      orr     w9, w11, w9, lsl #4
        cmp     x24, x10
        b.lo    1b
        mov     w0, #0
3:      ret

// utf8_here(x24, x25 = end, w9 = the byte there) -> x0 = bytes of the sequence, 0: none. Clobbers x9 to x12
utf8_here:
        mov     x0, #1
        cmp     w9, #0x80
        b.lo    9f
        mov     w10, #0x80                      // bounds of the second byte
        mov     w11, #0xBF
        cmp     w9, #0xC2
        b.lo    8f
        mov     x0, #2
        cmp     w9, #0xE0
        b.lo    1f
        mov     x0, #3
        mov     w12, #0xA0
        csel    w10, w12, w10, eq
        cmp     w9, #0xED
        mov     w12, #0x9F
        csel    w11, w12, w11, eq
        cmp     w9, #0xF0
        b.lo    1f
        mov     x0, #4
        mov     w12, #0x90
        csel    w10, w12, w10, eq
        cmp     w9, #0xF4
        b.hi    8f
        mov     w12, #0x8F
        csel    w11, w12, w11, eq
1:      add     x12, x24, x0
        cmp     x12, x25
        b.hi    8f
        ldrb    w9, [x24, #1]
        cmp     w9, w10
        b.lo    8f
        cmp     w9, w11
        b.hi    8f
        mov     x10, #2
2:      cmp     x10, x0
        b.hs    9f
        ldrb    w9, [x24, x10]
        add     x10, x10, #1
        and     w9, w9, #0xC0
        cmp     w9, #0x80
        b.eq    2b
8:      mov     x0, #0
9:      ret

// js_number: the number at the cursor -> x1, x2: a whole one as it is, any other as Python's repr of the double
js_number:
        str     x30, [sp, #-16]!
        mov     x1, x24
        bl      6f
        cmp     w9, #'-'
        b.ne    1f
        add     x24, x24, #1
        bl      6f
1:      cmp     w9, #'0'
        b.ne    2f
        add     x24, x24, #1
        b       3f
2:      bl      7f
3:      mov     w3, #0
        bl      6f
        cmp     w9, #'.'
        b.ne    4f
        mov     w3, #1
        add     x24, x24, #1
        bl      7f
4:      bl      6f
        orr     w9, w9, #32
        cmp     w9, #'e'
        b.ne    5f
        mov     w3, #1
        add     x24, x24, #1
        bl      6f
        cmp     w9, #'+'
        mov     w10, #'-'
        ccmp    w9, w10, #4, ne
        cinc    x24, x24, eq
        bl      7f
5:      sub     x2, x24, x1
        ldr     x30, [sp], #16
        cbnz    w3, py_float
        cmp     x2, #2                          // -0 is 0
        b.ne    8f
        ldrh    w9, [x1]
        mov     w10, #0x302D
        cmp     w9, w10
        b.ne    8f
        add     x1, x1, #1
        mov     x2, #1
8:      ret
6:      mov     w9, #0                          // -> w9 = the byte there, 0: none
        cmp     x24, x25
        b.hs    8b
        ldrb    w9, [x24]
        ret
7:      mov     x11, x24                        // digits, at least one
9:      cmp     x24, x25
        b.hs    10f
        ldrb    w9, [x24]
        sub     w9, w9, #'0'
        cmp     w9, #10
        b.hs    10f
        add     x24, x24, #1
        b       9b
10:     cmp     x24, x11
        b.eq    js_bad
        ret

// py_float(x1, x2 = a number as JSON has it) -> x1, x2 = repr of the double it is. 15 digits at most are the fewest
// that give their double back; more go through it (19 are read, and more only if the rest makes no difference).
// x24 = minus, x25 = digits, x26 = where the point stands after them
py_float:
        IN
        mov     x24, #0
        ldrb    w9, [x1]
        cmp     w9, #'-'
        b.ne    1f
        mov     x24, #1
        add     x1, x1, #1
        sub     x2, x2, #1
1:      bl      dec_split
        ADRL    x27, s_zero
        cbz     x25, 3f
        add     x9, x26, #300
        cmp     x25, #15
        b.hi    2f
        cmp     x9, #600
        b.ls    5f
2:      mov     x15, #0
        bl      dec_double
        ldr     w9, [x28, #V_MORE]
        cbz     w9, 4f
        str     x0, [x28, #V_FLOAT]
        mov     x15, #1
        bl      dec_double
        ldr     x9, [x28, #V_FLOAT]
        cmp     x0, x9
        b.ne    vm_number
4:      cbz     x0, 3f
        ADRL    x27, s_infinity
        mov     x9, #0x7FF0000000000000
        cmp     x0, x9
        b.eq    3f
        add     x1, x28, #V_FLOAT
        bl      fmt_json64
        add     x1, x28, #V_FLOAT
        sub     x2, x0, x1
        bl      dec_split
        b       5f
3:      ldrb    w2, [x27]                       // {length, bytes}
        add     x2, x2, x24
        bl      pool_take
        mov     x26, x0
        mov     x25, x2
        mov     w9, #'-'
        strb    w9, [x0]
        add     x0, x0, x24
        ldrb    w2, [x27], #1
        mov     x1, x27
        bl      k_memcpy
        mov     x1, x26
        mov     x2, x25
        b       9f
5:      mov     x2, #340                        // (17 digits, at most 16 zeros: far less)
        bl      pool_take
        mov     x27, x0
        mov     w9, #'-'
        strb    w9, [x0]
        add     x0, x0, x24
        add     x1, x28, #V_DIGITS
        mov     w13, #'0'
        mov     w14, #'.'
        sub     x3, x26, #1                     // the exponent
        cmp     x3, #16
        b.ge    7f
        cmn     x3, #4
        b.lt    7f
        tbnz    x3, #63, 11f
        subs    x4, x25, x26                    // digits behind the point
        b.gt    12f
        mov     x2, x25
        bl      k_memcpy
1:      cbz     x4, 2f
        strb    w13, [x0], #1
        add     x4, x4, #1
        b       1b
2:      strb    w14, [x0], #1
        strb    w13, [x0], #1
        b       8f
12:     mov     x2, x26
        bl      k_memcpy
        strb    w14, [x0], #1
        mov     x2, x4
        bl      k_memcpy
        b       8f
11:     strb    w13, [x0], #1
        strb    w14, [x0], #1
1:      cbz     x26, 2f
        strb    w13, [x0], #1
        add     x26, x26, #1
        b       1b
2:      mov     x2, x25
        bl      k_memcpy
        b       8f
7:      ldrb    w9, [x1], #1
        strb    w9, [x0], #1
        subs    x2, x25, #1
        b.eq    1f
        strb    w14, [x0], #1
        bl      k_memcpy
1:      mov     w9, #'e'
        strb    w9, [x0], #1
        mov     w9, #'+'
        mov     w10, #'-'
        cmp     x3, #0
        csel    w9, w9, w10, ge
        cneg    x3, x3, lt
        strb    w9, [x0], #1
        mov     x10, #100
        udiv    x9, x3, x10
        msub    x3, x9, x10, x3
        cbz     x9, 1f
        add     w9, w9, #'0'
        strb    w9, [x0], #1
1:      mov     x10, #10
        udiv    x9, x3, x10
        msub    x3, x9, x10, x3
        add     w9, w9, #'0'
        strb    w9, [x0], #1
        add     w3, w3, #'0'
        strb    w3, [x0], #1
8:      str     x0, [x28, #V_POOL_AT]
        mov     x1, x27
        sub     x2, x0, x27
9:      OUT
        ret

// dec_split(x1, x2 = digits, point, exponent) -> V_DIGITS, x25 = the first 19 at most, without zeros at either end, x26 = where
// the point stands after them; x25 = 0: zero
dec_split:
        add     x0, x28, #V_DIGITS
        add     x2, x1, x2
        mov     x25, #0
        mov     x26, #0
        str     wzr, [x28, #V_MORE]
        mov     x10, #0                         // past the point
1:      cmp     x1, x2
        b.hs    6f
        ldrb    w9, [x1], #1
        cmp     w9, #'.'
        b.ne    2f
        mov     x10, #1
        b       1b
2:      sub     w11, w9, #'0'
        cmp     w11, #10
        b.hs    4f
        orr     x12, x25, x11
        cbnz    x12, 3f
        sub     x26, x26, x10                   // a zero in front of them all
        b       1b
3:      add     x26, x26, #1
        sub     x26, x26, x10
        cmp     x25, #19
        b.hs    9f
        strb    w9, [x0, x25]
        add     x25, x25, #1
        b       1b
9:      cbz     w11, 1b
        str     w11, [x28, #V_MORE]
        b       1b
4:      mov     x11, #0                         // e, a sign, digits
        ldrb    w10, [x1]
        mov     x13, #10
        CONST    x14, 100000
5:      cmp     x1, x2
        b.hs    7f
        ldrb    w9, [x1], #1
        sub     w9, w9, #'0'
        cmp     w9, #10
        b.hs    5b
        cmp     x11, x14
        b.hi    5b
        madd    x11, x11, x13, x9
        b       5b
7:      cmp     w10, #'-'
        cneg    x11, x11, eq
        add     x26, x26, x11
6:      cbz     x25, 8f
        sub     x9, x25, #1
        ldrb    w10, [x0, x9]
        cmp     w10, #'0'
        b.ne    8f
        mov     x25, x9
        b       6b
8:      ret

// dec_double(V_DIGITS, x25, x26, x15 = 1: one more in the last digit) -> x0 = the bits of the double nearest to it: strconv's eiselLemire64, on the table that fmt.s
// has. Leaf
dec_double:
        add     x1, x28, #V_DIGITS
        mov     x0, #0
        mov     x9, #0
        mov     x10, #10
1:      ldrb    w11, [x1, x9]
        sub     w11, w11, #'0'
        madd    x0, x0, x10, x11
        add     x9, x9, #1
        cmp     x9, x25
        b.lo    1b
        add     x0, x0, x15
        sub     x2, x26, x25                    // its power of ten
        cmn     x2, #348
        b.lt    8f
        cmp     x2, #347
        b.gt    9f
        clz     x3, x0
        lsl     x0, x0, x3                      // the digits, up against bit 63
        CONST    x4, 217706
        mul     x4, x2, x4
        asr     x4, x4, #16
        add     x4, x4, #(64 + 1023)
        sub     x4, x4, x3                      // the exponent
        ADRL    x5, pow10 + 348 * 16
        add     x5, x5, x2, lsl #4
        ldp     x6, x7, [x5]                    // low, high
        umulh   x10, x0, x7
        mul     x11, x0, x7
        and     x12, x10, #0x1FF
        cmp     x12, #0x1FF
        b.ne    2f
        adds    x12, x11, x0
        b.cc    2f
        umulh   x12, x0, x6
        adds    x11, x11, x12
        cinc    x10, x10, cs
        cmn     x11, #1                         // a hair below: half way between two, of which 128 bits of the power are just short
        b.ne    2f
        mul     x12, x0, x6
        adds    x12, x12, x0
        adcs    x11, x11, xzr
        cinc    x10, x10, cs
2:      lsr     x12, x10, #63
        eor     x13, x12, #1
        subs    x4, x4, x13
        add     x12, x12, #9
        b.le    5f
        lsr     x0, x10, x12
        neg     x13, x12
        lsl     x13, x10, x13                   // what goes
        orr     x13, x13, x11                   // nothing: half way between two, or there: to the even one
        cbnz    x13, 3f
        and     x13, x0, #3
        cmp     x13, #1
        b.eq    4f
3:      and     x13, x0, #1
        add     x0, x0, x13
4:      lsr     x0, x0, #1
        lsr     x13, x0, #53
        lsr     x0, x0, x13                     // (0 or 1)
        add     x4, x4, x13
        cmp     x4, #0x7FF
        b.ge    9f
        and     x0, x0, #0xFFFFFFFFFFFFF
        orr     x0, x0, x4, lsl #52
        ret
5:      add     x12, x12, #2                    // below the least normal number: fewer digits, and no exponent
        sub     x12, x12, x4                    // that much less of x10
        cmp     x12, #64
        b.hi    8f
        mov     x0, #0
        mov     x13, x10
        b.eq    6f
        lsr     x0, x10, x12
        neg     x12, x12
        lsl     x13, x10, x12                   // what goes
6:      mov     x14, #0x8000000000000000
        cmp     x13, x14
        b.lo    7f
        b.hi    10f
        cbnz    x11, 10f
        tbz     x0, #0, 7f
10:     add     x0, x0, #1
7:      ret
8:      mov     x0, #0
        ret
9:      mov     x0, #0x7FF0000000000000
        ret

// quoted(x1, x2): a text as a JSON string. x24 = what isn't written yet, x25 = cursor, x26 = end
quoted:
        IN
        mov     x24, x1
        mov     x25, x1
        add     x26, x1, x2
        mov     x3, x2
        bl      charge
        EMITC   34                              // "
1:      cmp     x25, x26
        b.hs    6f
        ldrb    w27, [x25], #1
        cmp     w27, #'"'
        mov     w9, #92                         // a backslash
        ccmp    w27, w9, #4, ne
        b.eq    2f
        cmp     w27, #0x20
        b.hs    1b
2:      mov     x1, x24
        sub     x2, x25, x24
        sub     x2, x2, #1
        bl      emit
        mov     x24, x25
        add     x1, x28, #V_ESC
        mov     w9, #0x755C                     // \u00
        movk    w9, #0x3030, lsl #16
        str     w9, [x1]
        mov     x2, #2
        ADRL    x10, s_escapes
        mov     w11, #8
3:      ldrb    w12, [x10, #8]
        cmp     w12, w27
        b.eq    4f
        add     x10, x10, #1
        subs    w11, w11, #1
        b.ne    3b
        lsr     w9, w27, #4
        add     w9, w9, #'0'
        strb    w9, [x1, #4]
        and     w9, w27, #15
        ADRL    x10, s_hex
        ldrb    w9, [x10, x9]
        strb    w9, [x1, #5]
        mov     x2, #6
        b       5f
4:      ldrb    w9, [x10]
        strb    w9, [x1, #1]
5:      bl      emit
        b       1b
6:      mov     x1, x24
        sub     x2, x26, x24
        bl      emit
        EMITC   34                              // "
        OUT
        ret

// dump(x0 = node): it as text, by V_MODE: 0 as json.dumps writes it, 1 without spaces, 2 that with the names sorted, 3 with
// indent=4, 4 as Python's repr. x24 = the node, x25 = a member
dump:
        STEP
        IN
        mov     x24, x0
        mov     w9, #0
        cbz     x0, 1f
        ldr     w9, [x0, #N_KIND]
1:      cmp     w9, #'{'
        b.eq    .Ldu_many
        cmp     w9, #'['
        b.eq    .Ldu_many
        ldr     w10, [x28, #V_MODE]
        ADRL    x1, s_words                     // {null, true, false}, as JSON and as Python have them
        cmp     w9, #'"'
        b.eq    4f
        cmp     w9, #'0'
        b.eq    3f
        .if     RU_dump_4 & TR_KINDS
        cmp     w10, #4
        b.ne    2f
        cbz     w9, .Ldu_r
        add     x1, x1, #18
2:
        .endif
        add     x10, x1, #6
        add     x11, x1, #12
        cmp     w9, #'t'
        csel    x1, x10, x1, eq
        cmp     w9, #'f'
        csel    x1, x11, x1, eq
        ldrb    w2, [x1], #1
        bl      emit
        b       .Ldu_r
3:      ldr     x1, [x24, #N_TEXT]
        ldr     w2, [x24, #N_TEXTLEN]
        .if     RU_dump_4 & TR_KINDS
        cmp     w10, #4
        b.ne    6f
        add     x9, x1, x2
        ldrb    w9, [x9, #-1]                   // Infinity is inf there
        cmp     w9, #'y'
        b.ne    6f
        ldrb    w9, [x1]
        cmp     w9, #'-'
        b.ne    5f
        EMITC   45                              // -
5:      EMITS   "inf"
        b       .Ldu_r
6:
        .endif
        bl      emit
        b       .Ldu_r
4:      ldr     x1, [x24, #N_TEXT]
        ldr     w2, [x24, #N_TEXTLEN]
        bl      .Ldu_string
.Ldu_r: OUT
        ret
.Ldu_string:
        .if     RU_dump_4 & TR_KINDS
        ldr     w10, [x28, #V_MODE]
        cmp     w10, #4
        b.eq    repr
        .endif
        b       quoted
.Ldu_many:
        .if     RU_dump_2 & TR_KINDS
        ldr     w10, [x28, #V_MODE]
        cmp     w10, #2
        b.ne    1f
        mov     w1, #0
        bl      node_sort
1:
        .endif
        ldr     w0, [x24, #N_KIND]
        bl      emit_byte
        ldr     w9, [x28, #V_INDENT]
        add     w9, w9, #1
        str     w9, [x28, #V_INDENT]
        ldr     x25, [x24, #N_FIRST]
        cbz     x25, 5f
2:      bl      .Ldu_line
        ldr     w9, [x24, #N_KIND]
        cmp     w9, #'{'
        b.ne    3f
        ldr     x1, [x25, #N_KEY]
        ldr     w2, [x25, #N_KEYLEN]
        bl      .Ldu_string
        EMITC   58                              // :
        bl      .Ldu_space
3:      mov     x0, x25
        bl      dump
        ldr     x25, [x25, #N_NEXT]
        cbz     x25, 4f
        EMITC   44                              // ,
        ldr     w9, [x28, #V_MODE]
        cmp     w9, #3
        b.eq    2b
        bl      .Ldu_space
        b       2b
4:      bl      6f
        bl      .Ldu_line
        b       7f
5:      bl      6f
7:      ldr     w0, [x24, #N_KIND]
        add     w0, w0, #2                      // ] and } are two after [ and {
        bl      emit_byte
        b       .Ldu_r
6:      ldr     w9, [x28, #V_INDENT]
        sub     w9, w9, #1
        str     w9, [x28, #V_INDENT]
        ret
.Ldu_space:                                     // but not in the short forms
        ldr     w9, [x28, #V_MODE]
        sub     w9, w9, #1
        cmp     w9, #1
        b.ls    1f
        mov     w0, #' '
        b       emit_byte
1:      ret
.Ldu_line:                                      // a new line and what stands in front of it
        .if     RU_dump_3 & TR_KINDS
        ldr     w9, [x28, #V_MODE]
        cmp     w9, #3
        b.ne    3f
        stp     x26, x30, [sp, #-16]!
        EMITC   10
        ldr     w26, [x28, #V_INDENT]
1:      cbz     w26, 2f
        sub     w26, w26, #1
        EMITS   "    "
        b       1b
2:      ldp     x26, x30, [sp], #16
3:
        .endif
        ret

        .if     RU_dump_4 & TR_KINDS
// repr(x1, x2): a text as Python's repr writes it. x24 = what isn't written yet, x25 = cursor, x26 = end, w27 = the quote
repr:
        IN
        mov     x24, x1
        mov     x25, x1
        add     x26, x1, x2
        mov     w27, #39
        mov     w10, #0                         // 1: it has a ', 2: a "
1:      cmp     x25, x26
        b.hs    2f
        STEP
        ldrb    w9, [x25], #1
        orr     w11, w10, #1
        cmp     w9, #39
        csel    w10, w11, w10, eq
        orr     w11, w10, #2
        cmp     w9, #'"'
        csel    w10, w11, w10, eq
        b       1b
2:      mov     x25, x24
        mov     w9, #'"'
        cmp     w10, #1
        csel    w27, w9, w27, eq
        mov     w0, w27
        bl      emit_byte
3:      cmp     x25, x26
        b.hs    9f
        ldrb    w9, [x25]
        cmp     w9, w27
        mov     w10, #92
        ccmp    w9, w10, #4, ne
        b.eq    4f
        cmp     w9, #0x20
        b.lo    5f
        cmp     w9, #0x7F
        b.eq    5f
        b.hi    7f
        add     x25, x25, #1
        b       3b
4:      bl      .Lre_flush
        EMITC   92                              // \
        mov     x24, x25
        add     x25, x25, #1
        b       3b
5:      bl      .Lre_flush                      // a control character
        ldrb    w4, [x25], #1
        mov     x24, x25
        mov     w5, #'n'
        cmp     w4, #10
        b.eq    6f
        mov     w5, #'r'
        cmp     w4, #13
        b.eq    6f
        mov     w5, #'t'
        cmp     w4, #9
        b.ne    .Lre_hex
6:      add     x1, x28, #V_ESC
        mov     w9, #92
        strb    w9, [x1]
        strb    w5, [x1, #1]
        mov     x2, #2
        bl      emit
        b       3b
.Lre_hex:                                       // w4 = a code point that can't be printed
        mov     w5, #'x'
        mov     x2, #2
        cmp     w4, #0x100
        b.lo    1f
        mov     w5, #'u'
        mov     x2, #4
        cmp     w4, #0x10, lsl #12
        b.lo    1f
        mov     w5, #'U'
        mov     x2, #8
1:      add     x1, x28, #V_ESC
        mov     w9, #92
        strb    w9, [x1]
        strb    w5, [x1, #1]
        ADRL    x10, s_hex
        add     x2, x2, #2
        add     x11, x1, x2
        add     x12, x1, #2
2:      and     w9, w4, #15
        lsr     w4, w4, #4
        ldrb    w9, [x10, x9]
        strb    w9, [x11, #-1]!
        cmp     x11, x12
        b.hi    2b
        bl      emit
        b       3b
7:      stp     x24, x25, [sp, #-16]!           // (utf8_here's cursor and end)
        mov     x24, x25
        mov     x25, x26
        bl      utf8_here                       // (every text is UTF-8)
        ldp     x24, x25, [sp], #16
        cbz     x0, vm_limit
        ldrb    w4, [x25]
        mov     w9, #0x7F
        lsr     w9, w9, w0
        and     w4, w4, w9
        mov     x10, #1
1:      ldrb    w9, [x25, x10]
        and     w9, w9, #63
        orr     w4, w9, w4, lsl #6
        add     x10, x10, #1
        cmp     x10, x0
        b.lo    1b
        bl      printable
        cbz     w9, 2f
        add     x25, x25, x0
        b       3b
2:      stp     x4, x0, [sp, #-16]!
        bl      .Lre_flush
        ldp     x4, x0, [sp], #16
        add     x25, x25, x0
        mov     x24, x25
        b       .Lre_hex
9:      bl      .Lre_flush
        mov     w0, w27
        bl      emit_byte
        OUT
        ret
.Lre_flush:
        mov     x1, x24
        sub     x2, x25, x24
        b       emit

// printable(w4 = code point) -> w9 = 1: it is. Keeps x0, x4
printable:
        subs    x19, x19, #32
        b.mi    vm_limit
        ADRL    x10, tr_print
        ADRL    x11, tr_print_end
        mov     w12, w4
        mov     w9, #0                          // 1: the run at hand can be printed
1:      cmp     x10, x11
        b.hs    4f
        mov     w13, #0
        mov     w14, #0
2:      ldrb    w15, [x10], #1
        and     w16, w15, #127
        lsl     w16, w16, w14
        orr     w13, w13, w16
        add     w14, w14, #7
        tbnz    w15, #7, 2b
        subs    w12, w12, w13
        b.lo    3f
        eor     w9, w9, #1
        b       1b
4:      mov     w9, #0
3:      ret
        .endif

// ---- the program as the engine reads it (server/toolcalls.go pack) ----

// entry(x0 = entries, x1 = the offset of their number in the state, w2 = the most) -> x0 = a new one for the text at x22
entry:
        ldr     w9, [x28, x1]
        cmp     w9, w2
        b.hs    vm_limit
        add     w10, w9, #1
        str     w10, [x28, x1]
        mov     w10, #PE_SIZE
        madd    x0, x9, x10, x0
        ldp     x9, x10, [x22]
        str     x9, [x0, #PE_TEXT]
        stp     w10, wzr, [x0, #PE_LEN]         // and PE_NEXT
        ldr     w9, [x28, #V_STATE]
        stp     wzr, w9, [x0, #PE_FLAGS]        // and PE_STATE
        ret

// entries_sort(x0 = entries, w1 = how many, w2 = 1: by state and then by the bytes of their texts, 0: by state)
entries_sort:
        mov     w9, #PE_SIZE
        madd    x1, x1, x9, x0                  // the end
        add     x3, x0, #PE_SIZE                // the next one to put in
1:      cmp     x3, x1
        b.hs    9f
        ldp     x4, x5, [x3]
        ldr     x6, [x3, #16]
        lsr     x7, x6, #32
        mov     x8, x3                          // its place so far
2:      cmp     x8, x0
        b.ls    7f
        STEP
        ldr     w9, [x8, #(PE_STATE - PE_SIZE)]
        cmp     w9, w7
        b.lo    7f
        b.hi    6f
        cbz     w2, 7f
        ldr     x10, [x8, #(PE_TEXT - PE_SIZE)]
        ldr     w11, [x8, #(PE_LEN - PE_SIZE)]
        mov     x12, x4
        cmp     w11, w5
        csel    w13, w11, w5, lo
3:      cbz     w13, 4f
        sub     w13, w13, #1
        ldrb    w14, [x10], #1
        ldrb    w15, [x12], #1
        cmp     w14, w15
        b.eq    3b
        b.lo    7f
        b       6f
4:      cmp     w11, w5
        b.ls    7f
6:      ldp     x9, x10, [x8, #-PE_SIZE]
        ldr     x11, [x8, #(16 - PE_SIZE)]
        stp     x9, x10, [x8]
        str     x11, [x8, #16]
        sub     x8, x8, #PE_SIZE
        b       2b
7:      stp     x4, x5, [x8]
        str     x6, [x8, #16]
        add     x3, x3, #PE_SIZE
        b       1b
9:      ret

// rule_program() -> x0, x1
// x20 = the head, x21 = the texts, x22 = their end, w23 = texts done, w24 = tokens done, w25 = states done, x26 = where the next
// word of a state or a value goes, x27 = the entry at hand
rule_program:
        ENTER
        ADRL    x28, v_all
        mov     x9, sp
        str     x9, [x28, #V_SP]
        ldr     x19, [x28, #V_STEPS]
        ADRL    x0, g_texts
        ldr     w1, [x28, #V_NTEXTS]
        mov     w2, #1
        bl      entries_sort
        ADRL    x0, g_named
        ldr     w1, [x28, #V_NNAMED]
        mov     w2, #0
        bl      entries_sort
        ldp     w9, w10, [x28, #V_NSTATES]      // and V_NTEXTS
        ldp     w11, w12, [x28, #V_NNAMED]      // and V_NVALUES
        mov     w13, #20
        mul     w2, w9, w13
        add     w13, w10, w11
        add     w2, w2, w13, lsl #4
        mov     w13, #12
        madd    w2, w12, w13, w2
        add     w2, w2, #32
        bl      pool_take
        mov     x20, x0
        add     x21, x0, x2
        mov     x22, x21
        str     wzr, [x28, #V_NSTRINGS]
        ldp     w9, w10, [x28, #V_NSTATES]
        mov     w13, #1
        stp     w13, w9, [x20]
        stp     w10, w11, [x20, #8]
        str     w12, [x20, #16]
        str     xzr, [x20, #24]
        // the texts are numbered as the server does it: state by state its texts, then its tokens
        mov     w23, #0
        mov     w24, #0
        mov     w25, #0
        add     x26, x20, #32
1:      ldr     w9, [x28, #V_NSTATES]
        cmp     w25, w9
        b.hs    5f
        ADRL    x10, g_states
        ldr     w9, [x10, x25, lsl #2]
        stp     w9, w23, [x26]
        str     w24, [x26, #12]
2:      ldr     w9, [x28, #V_NTEXTS]
        cmp     w23, w9
        b.hs    3f
        ADRL    x27, g_texts
        mov     w10, #PE_SIZE
        madd    x27, x23, x10, x27
        ldr     w9, [x27, #PE_STATE]
        cmp     w9, w25
        b.ne    3f
        mov     w10, w23
        bl      .Lpg_entry
        add     w23, w23, #1
        b       2b
3:      ldr     w9, [x26, #4]
        sub     w9, w23, w9
        str     w9, [x26, #8]
4:      bl      .Lpg_named
        b.hs    6f
        ldr     w9, [x27, #PE_STATE]
        cmp     w9, w25
        b.ne    6f
        bl      .Lpg_entry
        add     w24, w24, #1
        b       4b
6:      ldr     w9, [x26, #12]
        sub     w9, w24, w9
        str     w9, [x26, #16]
        add     x26, x26, #20
        add     w25, w25, #1
        b       1b
5:      bl      .Lpg_named                      // the control tokens of no state
        b.hs    7f
        bl      .Lpg_entry
        add     w24, w24, #1
        b       5b
7:      add     x26, x26, x10, lsl #4           // (x10 = texts and tokens)
        mov     w25, #0
        ADRL    x27, g_values
8:      ldr     w9, [x28, #V_NVALUES]
        cmp     w25, w9
        b.hs    9f
        bl      .Lpg_string
        ldr     w10, [x27, #PE_LEN]
        stp     w9, w10, [x26], #8
        ldr     w9, [x27, #PE_FLAGS]
        str     w9, [x26], #4
        add     x27, x27, #PE_SIZE
        add     w25, w25, #1
        b       8b
9:      sub     x9, x22, x21
        str     w9, [x20, #20]
        str     x22, [x28, #V_POOL_AT]
        mov     x0, x20
        sub     x1, x22, x20
        b       vm_exit
.Lpg_named:                                     // x27 = token w24's entry, w10 = its number among all; flags: hs: there is none
        ldp     w11, w9, [x28, #V_NTEXTS]       // and V_NNAMED
        add     w10, w11, w24
        ADRL    x27, g_named
        mov     w12, #PE_SIZE
        madd    x27, x24, x12, x27
        cmp     w24, w9
        ret
.Lpg_entry:                                     // x27 -> entry w10: {its text's place, length, next, flags}
        ldr     w9, [x20, #4]
        mov     w11, #20
        madd    x9, x9, x11, x20
        add     x9, x9, x10, lsl #4
        add     x9, x9, #32
        stp     x9, x30, [sp, #-16]!
        bl      .Lpg_string
        ldp     x10, x30, [sp], #16
        ldr     w11, [x27, #PE_LEN]
        stp     w9, w11, [x10]
        ldr     x11, [x27, #PE_NEXT]            // (and PE_FLAGS)
        str     x11, [x10, #8]
        ret
.Lpg_string:                                    // x27 = an entry -> w9 = its text's place among the texts, each there once
        ADRL    x3, g_strings                   // {place, length}
        ldr     w4, [x28, #V_NSTRINGS]
        ldr     x5, [x27, #PE_TEXT]
        ldr     w6, [x27, #PE_LEN]
        str     x30, [sp, #-16]!
1:      cbz     w4, 3f
        STEP
        ldr     w9, [x3, #4]
        cmp     w9, w6
        b.ne    2f
        ldr     w0, [x3]
        add     x0, x0, x21
        mov     x1, x5
        mov     x2, x6
        CHARGE  x2
        bl      k_memeq
        cbnz    x0, 4f
2:      add     x3, x3, #8
        sub     w4, w4, #1
        b       1b
3:      ldr     w9, [x28, #V_NSTRINGS]
        add     w9, w9, #1
        str     w9, [x28, #V_NSTRINGS]
        sub     x9, x22, x21
        stp     w9, w6, [x3]
        ldr     x9, [x28, #V_KEPT]
        sub     x9, x9, x22
        cmp     x9, x6
        b.lo    vm_limit
        mov     x0, x22
        mov     x1, x5
        mov     x2, x6
        bl      k_memcpy
        mov     x22, x0
4:      ldr     w9, [x3]
        ldr     x30, [sp], #16
        ret

// ---- the model file's own text ----

// rule_template: server/internal/rules/template.go, Find and Text
rule_template:
        .if     RU_own & TR_KINDS
        stp     x29, x30, [sp, #-32]!
        stp     x19, x20, [sp, #16]
        add     x20, x0, x1                     // its end
        ADRL    x19, rule_own + 16
        stp     xzr, xzr, [x19, #-16]
        add     x12, x19, #RULE_OWN_MAX
        ADRL    x9, tr_own
        ldrb    w10, [x9], #1
1:      add     x11, x0, x10
        cmp     x11, x20
        b.hi    9f
        mov     x13, #0
2:      ldrb    w14, [x0, x13]
        ldrb    w15, [x9, x13]
        cmp     w14, w15
        b.ne    3f
        add     x13, x13, #1
        cmp     x13, x10
        b.lo    2b
        mov     x0, x11
        b       4f
3:      add     x0, x0, #1
        b       1b
4:      bl      .Lspace                         // a piece
        add     x11, x0, #3
        cmp     x11, x20
        b.hi    8f
        ldrh    w14, [x0]
        ldrb    w15, [x0, #2]
        CONST   w13, 0x7B7B                     // {{
        mov     w16, #'-'
        cmp     w14, w13
        ccmp    w15, w16, #0, eq
        b.ne    8f
        mov     x0, x11
        bl      .Lspace
        cmp     x0, x20
        b.hs    9f
        ldrb    w13, [x0], #1                   // the quote
        cmp     w13, #'"'
        mov     w14, #'\''
        ccmp    w13, w14, #4, ne
        b.ne    9f
5:      cmp     x0, x20
        b.hs    9f
        ldrb    w14, [x0], #1
        cmp     w14, w13
        b.eq    7f
        cmp     w14, #'\\'
        b.ne    6f
        cmp     x0, x20
        b.hs    9f
        ldrb    w14, [x0], #1
        cmp     w14, #'n'
        b.ne    9f
        mov     w14, #10
6:      cmp     x19, x12
        b.hs    9f
        strb    w14, [x19], #1
        b       5b
7:      bl      .Lspace
        cmp     x0, x20
        b.hs    9f
        ldrb    w14, [x0]
        cmp     w14, #'-'
        cinc    x0, x0, eq
        add     x11, x0, #2
        cmp     x11, x20
        b.hi    9f
        ldrh    w14, [x0]
        CONST   w15, 0x7D7D                     // }}
        cmp     w14, w15
        b.ne    9f
        mov     x0, x11
        b       4b
8:      ADRL    x20, rule_own + 16
        sub     x19, x19, x20
        str     x19, [x20, #-8]
        cmp     x19, #RULE_OWN
        b.ne    9f
        ADRL    x0, v_sha
        bl      sha256_init
        ADRL    x0, v_sha
        mov     x1, x20
        mov     x2, x19
        bl      sha256_update
        ADRL    x0, v_sha
        ADRL    x1, v_own_sum
        bl      sha256_final
        ADRL    x9, tr_own
        ldrb    w10, [x9], #1
        add     x9, x9, x10
        ADRL    x10, v_own_sum
        ldp     x11, x12, [x9]
        ldp     x13, x14, [x10]
        cmp     x11, x13
        ccmp    x12, x14, #0, eq
        b.ne    9f
        ldp     x11, x12, [x9, #16]
        ldp     x13, x14, [x10, #16]
        cmp     x11, x13
        ccmp    x12, x14, #0, eq
        b.ne    9f
        str     x19, [x20, #-16]
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
.Lspace:
        cmp     x0, x20
        b.hs    1f
        ldrb    w14, [x0]
        cmp     w14, #' '
        ccmp    w14, #9, #4, ne
        ccmp    w14, #10, #4, ne
        ccmp    w14, #13, #4, ne
        b.ne    1f
        add     x0, x0, #1
        b       .Lspace
1:
        .endif
        ret

// ---- the requests ----

rule_open:
        ENTER
        mov     x20, x0
        ADRL    x28, v_all
        ldr     x9, [x28, #V_MEM]
        str     x9, [x28, #V_NODE_AT]
        RULE_NODES x11
        mov     x10, #N_SIZE
        madd    x9, x11, x10, x9
        stp     x9, x9, [x28, #V_POOL]          // and V_POOL_AT
        SIZE_OF x10, RULE_POOL, 2
        add     x9, x9, x10
        str     x9, [x28, #V_KEPT]
        SIZE_OF x10, RULE_KEPT, 1
        add     x9, x9, x10
        lsr     x11, x11, #1
        STG     x9, v_msgs                      // (rule_frame's table)
        STG     x11, v_msgs_most
        SIZE_OF x9, RULE_STEPS, 4
        str     x9, [x28, #V_STEPS]
        add     x19, x28, #V_VARS
        mov     x0, x19
        mov     x1, #0
        mov     x2, #(RV_COUNT * 16)
        bl      k_memset
        ldr     x9, [x20, #TL_PARALLEL]
        str     x9, [x19, #(RV_parallel * 16)]
        mov     x9, #0x7fffffff
        str     x9, [x19, #(RV_most * 16)]
        ldr     x9, [x20, #TL_FAMILY]
        str     x9, [x19, #(RV_family * 16)]
        ldr     x9, [x20, #TL_THINK]
        str     x9, [x19, #(RV_think * 16)]
        ldr     x9, [x20, #TL_IDS]
        str     x9, [x28, #V_IDS]
        ldr     x9, [x20, #TL_DATE]
        mov     x10, #10
        str     x9, [x19, #(RV_date * 16)]
        str     x10, [x19, #(RV_date * 16 + 8)]
        ADRL    x10, rule_own
        ldr     x9, [x10], #16
        str     x10, [x19, #(RV_how * 16)]
        str     x9, [x19, #(RV_how * 16 + 8)]
        ldr     x9, [x20, #TL_CLASS]            // what a template of Qwen3 and after it is like, as READY says it
        cmp     x9, #6
        csel    x9, x9, xzr, ls
        ADRL    x10, tl_class
        ldrb    w9, [x10, x9]
        ubfx    x10, x9, #0, #1
        str     x10, [x19, #(RV_thinknl * 16)]
        ubfx    x10, x9, #1, #1
        str     x10, [x19, #(RV_nothink * 16)]
        ubfx    x10, x9, #2, #1
        str     x10, [x19, #(RV_keep * 16)]
        ubfx    x10, x9, #3, #1
        str     x10, [x19, #(RV_efforts * 16)]
        ubfx    x10, x9, #4, #2
        str     x10, [x19, #(RV_coder * 16)]
        ldr     x0, [x20, #TL_EFFORT]
        cbz     x0, 1f
        str     x0, [x19, #(RV_effort * 16)]
        bl      k_strlen
        str     x0, [x19, #(RV_effort * 16 + 8)]
1:      mov     w21, #0
2:      add     x9, x20, x21, lsl #4            // the request's own: their JSON
        ldp     x0, x1, [x9, #TL_RAW]
        cbz     x1, 3f
        bl      read_raw
        cbnz    x0, 8f
        mov     x0, #3
        cbz     x1, 9f
        ADRL    x9, tl_vars
        ldrb    w9, [x9, x21]
        add     x9, x19, x9, lsl #4
        str     x1, [x9]
3:      add     w21, w21, #1
        cmp     w21, #TL_VALUES
        b.lo    2b
        mov     w0, #RF_check
        bl      run
        cbnz    x0, 8f
        mov     x0, x1
        b       9f
8:      ldp     x1, x2, [x28, #V_CODE]          // and V_PARAM
        ldr     x3, [x28, #V_WHY]
        mov     x0, #2
9:      LEAVE

// read_raw(x0, x1 = JSON, its length) -> x0 = 0 and x1 = the value, 0: it is none; 1: past a limit
read_raw:
        ENTER
        ADRL    x28, v_all
        mov     x9, sp
        str     x9, [x28, #V_SP]
        ldr     x19, [x28, #V_STEPS]
        mov     x2, x1
        mov     x1, x0
        bl      json_read
        mov     x1, x0
        mov     x0, #0
        b       vm_exit

rule_frame:
        ENTER
        ADRL    x28, v_all
        mov     x20, x1
        mov     x21, x2
        bl      rule_open
        cmp     x0, #1
        b.ne    7f
        stp     wzr, wzr, [x28, #V_NSTATES]     // and V_NTEXTS
        stp     wzr, wzr, [x28, #V_NNAMED]      // and V_NVALUES
        str     wzr, [x28, #V_SEGS]
        str     xzr, [x28, #V_SHOWN]
        stp     xzr, xzr, [x28, #V_OPEN]        // and V_TOKS
        stp     x20, x21, [x28, #V_OUT]         // and V_OUT_END
        mov     w0, #RF_program
        bl      run
        cbnz    x0, 2f
        mov     w0, #RF_prompt
        bl      run
        cbnz    x0, 11f
        cbnz    x1, 3f
        bl      seg_close                       // (it takes no more room)
        ldr     w1, [x28, #V_SEGS]
        ldr     x0, [x28, #V_OUT]
        b       9f
11:     ldr     x9, [x28, #V_SHOWN]             // nobody needs the outline: without it, where it's in the way
        cbz     x9, 2f
        ldr     w1, [x28, #V_NSHOWN]
        mov     x0, x9
        b       9f
2:      ldr     x3, [x28, #V_WHY]
        ldp     x1, x2, [x28, #V_CODE]          // and V_PARAM
        cmp     x0, #1
        b.eq    85f
        mov     x0, #0
        b       9f
3:      ldr     x24, [x28, #(V_VARS + RV_msgs * 16)]    // msgs, for chat_render
        ldr     x24, [x24, #N_FIRST]
        LDG     x25, v_msgs
        mov     w26, #0
4:      cbz     x24, 6f
        ADRL    x3, s_many
        LDG     x9, v_msgs_most
        cmp     x26, x9
        b.hs    8f
        mov     x0, x24
        ADRL    x1, s_role
        mov     x2, #4
        bl      node_named
        ldrb    w9, [x0]                        // system, user, assistant
        mov     x10, #ROLE_SYSTEM
        cmp     w9, #'s'
        b.eq    5f
        mov     x10, #ROLE_USER
        cmp     w9, #'u'
        b.eq    5f
        mov     x10, #ROLE_ASSISTANT
5:      str     x10, [x25, #MSG_ROLE]
        mov     x0, x24
        ADRL    x1, s_content
        mov     x2, #7
        bl      node_named
        stp     x0, x1, [x25, #MSG_TEXT]
        add     x25, x25, #MSG_SIZE
        add     w26, w26, #1
        ldr     x24, [x24, #N_NEXT]
        b       4b
6:      mov     w1, w26
        LDG     x2, v_msgs
        mov     x0, #1
        b       9f
7:      ADRL    x3, s_limit                     // (it was read once before: nothing but a limit can come of it now)
8:      mov     x1, #0
85:     mov     x0, #-1
9:      LEAVE

// node_named(x0 = one of our own objects, x1, x2 = a name) -> x0, x1 = that member's text, or none
node_named:
        stp     x19, x30, [sp, #-16]!
        mov     x19, #0x100000                  // (node_find counts: an object of ours has five members)
        bl      node_find
        ldp     x19, x30, [sp], #16
        cbz     x0, 1f
        ldr     w1, [x0, #N_TEXTLEN]
        ldr     x0, [x0, #N_TEXT]
        cbnz    x0, 2f
1:      ADRL    x0, s_none
        mov     x1, #0
2:      ret

// x19 = where the next one goes, 0: there was no room, x20 = the end, x21 = an entry, w22 = how many are left
rule_lists:
        ENTER
        mov     x19, x0
        mov     x20, x1
        LDG     x21, v_all + V_VARS + RV_funcs * 16
        cbz     x21, 2f
        ldr     x21, [x21, #N_FIRST]
1:      cbz     x21, 2f
        mov     x0, x21
        ADRL    x1, s_name
        mov     x2, #4
        bl      node_named
        bl      .Lrl_put
        ldr     x21, [x21, #N_NEXT]
        b       1b
2:      bl      .Lrl_end
        mov     x23, x19
        ADRL    x21, g_named
        LDG     w22, v_all + V_NNAMED
3:      cbz     w22, 4f
        sub     w22, w22, #1
        ldr     x0, [x21, #PE_TEXT]
        ldr     w1, [x21, #PE_LEN]
        bl      .Lrl_put
        add     x21, x21, #PE_SIZE
        b       3b
4:      bl      .Lrl_end
        mov     x24, x19
        ADRL    x21, g_texts
        LDG     w22, v_all + V_NTEXTS
        ADRL    x25, g_states
5:      cbz     w22, 7f                         // those of the states whose text is free
        sub     w22, w22, #1
        ldr     w9, [x21, #PE_STATE]
        ldr     w9, [x25, x9, lsl #2]
        tbz     w9, #0, 6f
        ldr     x0, [x21, #PE_TEXT]
        ldr     w1, [x21, #PE_LEN]
        bl      .Lrl_put
6:      add     x21, x21, #PE_SIZE
        b       5b
7:      bl      .Lrl_end
        cmp     x19, #0
        csel    x0, x23, xzr, ne
        mov     x1, x24
        LEAVE
.Lrl_put:                                       // x0, x1: one more, if there is room
        cbz     x19, 9f
        add     x11, x19, x1
        add     x11, x11, #2
        cmp     x11, x20
        b.hi    8f
        strh    w1, [x19], #2
        mov     x2, x1
        mov     x1, x0
        mov     x0, x19
        mov     x19, x11
        b       k_memcpy
.Lrl_end:
        cbz     x19, 9f
        add     x9, x19, #2
        cmp     x9, x20
        b.hi    8f
        mov     w9, #0xFFFF
        strh    w9, [x19], #2
        ret
8:      mov     x19, #0
9:      ret

        .section .rodata
s_no_mem:       .asciz  "http: no memory for the rules for tools\n"
s_inv:          .asciz  "invalid_value"
s_messages:     .asciz  "messages"
s_limit:        .asciz  "the functions, calls and results in this request are more than one request may have"
s_number:       .asciz  "a number in the functions or calls has more digits than are read here"
s_many:         .asciz  "too many messages or functions"
s_hex:          .ascii  "0123456789abcdef"
s_escapes:      .ascii  "\"\\/bfnrt\"\\/"
                .byte   8, 12, 10, 13, 9
s_quote:        .ascii  "<|\"|>"
                .byte   0xFF
s_words:        .ascii  "\004null\000\004true\000\005false\004None\000\004True\000\005False"
s_zero:         .ascii  "\0030.0"
s_infinity:     .ascii  "\010Infinity"
s_role:         .ascii  "role"
s_content:      .ascii  "content"
s_name:         .ascii  "name"
s_none:         .byte   0
tl_vars:        .byte   RV_tools, RV_choose, RV_functions, RV_functioncall, RV_given
tl_class:       .byte   0, 1, 2, 1 | 4, 1 | 4 | 8, 2 | 16, 2 | 32       // thinknl 1, nothink 2, keep 4, efforts 8, coder 16 (1) or 32 (2)

        .bss
        .balign 16
v_msgs:         .skip   8                       // the messages for chat_render, and how many there is room for
v_msgs_most:    .skip   8
        .balign 16
v_all:          .skip   V_VARS + RV_COUNT * 16
        .balign 16
v_stack:        .skip   RULE_STACK * 16
v_stack_end:
v_frames:       .skip   RULE_DEPTH * 32         // per call: where it goes on, whose variables, its first instruction
v_cap_at:       .skip   RULE_CAPS * 8
v_sha:          .skip   SHA_SIZE
v_own_sum:      .skip   32
        .balign 16
rule_own:       .skip   16 + RULE_OWN_MAX       // rule_template
g_states:       .skip   PG_STATES * 4
g_texts:        .skip   PG_TEXTS * PE_SIZE
g_named:        .skip   PG_NAMED * PE_SIZE
g_values:       .skip   PG_VALUES * PE_SIZE
g_strings:      .skip   PG_STRINGS * 8
