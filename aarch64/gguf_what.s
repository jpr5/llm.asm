// gguf_what.s -- why a GGUF file is really refused (included by gguf.s; the rows: shared/gguf_what.inc; x86-64: shared/gguf_what.asm)
.macro  WH_NOTE text:vararg
.endm
.macro  WH_TYPE text, say
        .if     WH_PASS == 1
        WH_ROW  1, \say, "\text"
        .endif
.endm
.macro  WH_ARCH text, say
        .if     WH_PASS == 1
        WH_ROW  2, \say, "\text"
        .endif
.endm
.macro  WH_ROW  key, say, text                  // which key, what is said, its length, the value
        .byte   \key, \say, 9f - 8f
8:
        .ascii  "\text"
9:
.endm
.macro  WH_SAY  say, text
        .if     WH_PASS == 2
wh_say_\say:
        .asciz  "\text"
        .elseif WH_PASS == 3
        .quad   wh_say_\say
        .endif
.endm
        .section .rodata
        .set    WH_PASS, 1
wh_tab:
        .include "gguf_what.inc"
        .byte   0
        .set    WH_PASS, 2
        .include "gguf_what.inc"
wh_none:
        .byte   0
wh_k_type:      .asciz  "general.type"
wh_k_arch:      .asciz  "general.architecture"
wh_k_split:     .asciz  "split.tensors.count"
wh_k_blocks:    .asciz  ".block_count"
wh_k_drafts:    .asciz  ".nextn_predict_layers"
        .set    WH_PASS, 3
        .balign 8
wh_says:
        .include "gguf_what.inc"

        .bss
        .balign 8
gg_asked:       .skip   8                       // gguf_why asks: 1, then gg_what's answer; else 0
        .globl  gg_files
gg_files:       .skip   8                       // 1: the engine has the model's several files (parts.inc)
wh_name:        .skip   48                      // general.architecture's text, if it is one that can be shown; else nothing

        .text
// gguf_why() -> x0 = gg_what's line, or 0, for a file that something else has refused: the GPU engines, which have this loader for
// their tokenizer.  The file is the one that gg_parse would read (g_ld, ld_read)
        .globl  gguf_why
        .type   gguf_why, %function
gguf_why:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADDR    x9, gg_asked
        mov     x10, #1
        str     x10, [x9]
        bl      gg_parse
        ADDR    x9, gg_asked
        ldr     x0, [x9]
        str     xzr, [x9]
        cmp     x0, #1                          // (not asked: no memory, or no GGUF file of version 3)
        csel    x0, xzr, x0, eq
        ldp     x29, x30, [sp], #16
        ret
        .size   gguf_why, . - gguf_why

// gg_what(): the header's keys once more, from the first one -> x0 = a line that says it better than the one that the loader
// stopped with, or 0. A header that can't be read to its end goes back to gg_fail, which then has the first line.
gg_what:
        stp     x29, x30, [sp, #-96]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
        ADDR    x20, g_gg
        ldr     x9, [x20, #GG_WHAT]
        str     x9, [x20, #GG_POS]
        str     xzr, [x20, #GG_WLEN]            // (something else may lie in the window)
        str     xzr, [x20, #GG_WHAT]
        mov     x9, #1
        str     x9, [x20, #GG_WHIN]
        ADDR    x9, wh_name
        strb    wzr, [x9]
        ldr     x22, [x20, #GG_NKV]             // keys left
        mov     w23, #0                         // what is to be said
        mov     x24, #0                         // split.tensors.count
        mov     w25, #0x7FFFFFFF                // layers
        mov     w26, #0                         // those for drafts
        mov     w27, #0                         // 1: a family of ours
        bl      ld_scratch
        cbz     x0, 90f
1:
        cbz     x22, 60f
        sub     x22, x22, #1
        bl      gg_str
        mov     x19, x0                         // which key it is: x28 = 1 .. 5, 0
        mov     x21, x1
        mov     x28, #1
        ADDR    x2, wh_k_type
        mov     x3, #12
        bl      gg_eq
        cbnz    x0, 2f
        mov     x28, #2
        ADDR    x2, wh_k_arch
        mov     x3, #20
        mov     x0, x19
        mov     x1, x21
        bl      gg_eq
        cbnz    x0, 2f
        mov     x28, #3
        ADDR    x2, wh_k_split
        mov     x3, #19
        mov     x0, x19
        mov     x1, x21
        bl      gg_eq
        cbnz    x0, 2f
        mov     x28, #4
        ADDR    x2, wh_k_blocks
        mov     x3, #12
        bl      wh_ends
        cbnz    x0, 2f
        mov     x28, #5
        ADDR    x2, wh_k_drafts
        mov     x3, #21
        bl      wh_ends
        cbnz    x0, 2f
        mov     x28, #0
2:
        bl      gg_u32                          // value type
        cmp     x28, #3
        b.eq    4f
        b.hi    5f
        cmp     x0, #8
        ccmp    x28, #0, #4, eq
        b.ne    10f
3:
        bl      gg_skip_value
        b       1b
4:
        cmp     x0, #5
        b.ne    3b
        bl      gg_u32
        sxtw    x24, w0
        b       1b
5:
        cmp     x0, #4
        b.ne    3b
        bl      gg_u32
        cmp     x28, #4
        csel    w25, w0, w25, eq
        csel    w26, w26, w0, eq
        b       1b
10:                                             // a text: x28 = which of the two keys
        bl      gg_str
        mov     x19, x0
        mov     x21, x1
        ADDR    x13, wh_tab
11:
        ldrb    w9, [x13]
        cbz     w9, 20f
        ldrb    w12, [x13, #2]
        cmp     x9, x28
        b.ne    12f
        mov     x0, x19
        mov     x1, x21
        add     x2, x13, #3
        mov     x3, x12
        bl      gg_eq
        cbz     x0, 12f
        ldrb    w9, [x13, #1]
        cmp     x28, #1                         // (what the file says it is goes before its architecture)
        ccmp    w23, #0, #4, ne
        csel    w23, w9, w23, eq
        b       1b
12:
        add     x13, x13, x12
        add     x13, x13, #3
        b       11b
20:
        cmp     x28, #2
        b.ne    1b
        ADDR    x13, gg_families
21:
        ldp     x2, x3, [x13, #FAM_NAME]
        cbz     x2, 22f
        add     x13, x13, #FAM_SIZE
        mov     x0, x19
        mov     x1, x21
        bl      gg_eq
        cbz     x0, 21b
        mov     w27, #1
        b       1b
22:                                             // its name, if it's at most 47 letters, digits, dots, dashes and underscores
        cmp     x21, #47
        b.hi    1b
        ADDR    x13, wh_name
        mov     x9, #0
23:
        cmp     x9, x21
        b.hs    25f
        ldrb    w10, [x19, x9]
        strb    w10, [x13, x9]
        add     x9, x9, #1
        cmp     w10, #'-'
        b.eq    23b
        cmp     w10, #'.'
        b.eq    23b
        cmp     w10, #'_'
        b.eq    23b
        sub     w11, w10, #'0'
        cmp     w11, #9
        b.ls    23b
        orr     w11, w10, #0x20
        sub     w11, w11, #'a'
        cmp     w11, #25
        b.ls    23b
        mov     x9, #0
25:
        strb    wzr, [x13, x9]
        b       1b
60:
        str     xzr, [x20, #GG_WHIN]
        cbnz    w23, 70f
        cmp     w26, w25
        ccmp    w26, #0, #4, hs
        mov     w23, #5
        b.ne    70f
        ADDR    x9, gg_files                    // (a table that is one of them stands beside the rest: one tensor
        ldr     x9, [x9]                        // fewer)
        cbnz    x9, 65f
        ldr     x9, [x20, #GG_NT]
        mov     w23, #6
        cmp     x24, x9
        b.gt    70f
65:
        cbnz    w27, 90f
        ADDR    x1, wh_name
        ldrb    w9, [x1]
        cbz     w9, 90f
        mov     x0, x1
        bl      gg_strlen
        mov     x2, x0
        ADDR    x1, wh_name
        mov     w23, #7
        b       71f
70:
        mov     x2, #0
71:
        ADDR    x9, wh_says
        sub     w23, w23, #1
        ldr     x0, [x9, x23, lsl #3]
        ADDR    x3, wh_none
        bl      gg_msg
        b       91f
90:
        str     xzr, [x20, #GG_WHIN]
        mov     x0, #0
91:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #96
        ret

// wh_ends(x2 text, x3 its length; the key: x19, x21) -> x0 = 1 if the key ends with it
wh_ends:
        subs    x9, x21, x3
        b.lo    1f
        add     x0, x19, x9
        mov     x1, x3
        b       gg_eq
1:
        mov     x0, #0
        ret
