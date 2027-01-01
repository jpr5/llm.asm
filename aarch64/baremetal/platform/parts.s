// ============================================================================
// parts.s -- a payload file stored in parts. The firmware reads FAT, and
// FAT32 holds no file of 4 GiB, so mkimage.sh stores a larger model as
//   MODEL.BIN    its first P bytes
//   MODEL.BIN.2  the next P bytes, and so on (.3, .4 ..), the last one shorter
// The check file (MODEL.CRC) names P (its u32 at offset 24, 0 for one file)
// and the whole file's size, so how many parts there are and how long each
// one is are known before anything is read. Above efi_file_read (efi.s) the
// parts are one file: one offset space, one size, one check file.
//
//   file_open(x0 = name)      every file that the image reads: with its length, or that it isn't there, or can't be read
//   parts_one(x0 = file)      the payload is this one file
//   parts_open(x0 = bytes of the whole file, x1 = P, x2 = bytes of the first
//              part) -> x0 = 0, or -1 with the message in g_vf_msg: a part is
//              missing, has another length than it should, or is one too many
//   parts_extra(x0 = number)  -> x0 = 1 if a part of that number is there
//   parts_close()             the parts after the first
//   part_name(x0 = number from 1) -> x0 = its file name
// ============================================================================

        .include "bm.inc"

        .equ    F_CLOSE,        16
        .equ    F_GETPOS,       48
        .equ    F_SETPOS,       56
        .equ    NAME_CUT,       120             // as efi_open

        .text
        .global file_open, parts_one, parts_open, parts_extra, parts_close, part_name
        .global g_part_file, g_part_size, g_part_n

        .type parts_one, %function
parts_one:
        STG     x0, g_part_file
        mov     x9, #-1                         // every offset is in the first file
        STG     x9, g_part_size
        mov     x9, #1
        STG     x9, g_part_n
        ret
        .size parts_one, . - parts_one

        .type part_name, %function
part_name:
        ADRL    x9, g_cfg
        ldr     x9, [x9, #CFG_MODEL]
        ADRL    x10, g_part_name
        mov     x11, #0
1:      ldrb    w12, [x9, x11]
        cbz     w12, 2f
        strb    w12, [x10, x11]
        add     x11, x11, #1
        cmp     x11, #NAME_CUT - 5
        b.lo    1b
2:      add     x11, x10, x11
        cmp     x0, #1
        b.ls    4f
        mov     w12, #'.'
        strb    w12, [x11], #1
        mov     x13, #100                       // up to three digits (PARTS_MAX), without zeros in front
        mov     x14, #10
        mov     x16, #0
3:      udiv    x15, x0, x13
        msub    x0, x15, x13, x0
        orr     x16, x16, x15
        cmp     x13, #1
        ccmp    x16, #0, #0, ne
        b.eq    5f
        add     w15, w15, #'0'
        strb    w15, [x11], #1
5:      udiv    x13, x13, x14
        cbnz    x13, 3b
4:      strb    wzr, [x11]
        mov     x0, x10
        ret
        .size part_name, . - part_name

// file_open(x0 = name) -> x0 = the file, at its start, and x1 = its bytes; x0 = 0: there is no such file; x0 = -1: it is there,
// and cannot be opened, or does not say how long it is
        .type file_open, %function
file_open:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        bl      efi_open
        mov     x19, x0
        cbnz    x0, 1f
        LDG     x9, g_open_err
        cbz     x9, 4f
        b       3f
1:      mov     x1, #-1                         // to the end, which says how long it is, and back
        ldr     x9, [x19, #F_SETPOS]
        blr     x9
        tbnz    x0, #63, 2f
        mov     x0, x19
        add     x1, x29, #24
        ldr     x9, [x19, #F_GETPOS]
        blr     x9
        tbnz    x0, #63, 2f
        mov     x0, x19
        mov     x1, #0
        ldr     x9, [x19, #F_SETPOS]
        blr     x9
        tbnz    x0, #63, 2f
        mov     x0, x19
        ldr     x1, [x29, #24]
        b       5f
2:      mov     x0, x19
        ldr     x9, [x19, #F_CLOSE]
        blr     x9
3:      mov     x0, #-1
4:      mov     x1, #0
5:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size file_open, . - file_open

        .type parts_extra, %function
parts_extra:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      part_name
        bl      efi_open
        cbz     x0, 2f
        ldr     x9, [x0, #F_CLOSE]
        blr     x9
        mov     x0, #1
        b       1f
2:      LDG     x9, g_open_err                  // none, or one that can't be opened: that is there
        cmp     x9, #0
        cset    x0, ne
1:      ldp     x29, x30, [sp], #16
        ret
        .size parts_extra, . - parts_extra

        .type parts_open, %function
parts_open:
        ENTER   16
        mov     x19, x0                         // the whole file
        mov     x20, x1                         // bytes of a part
        mov     x21, x2                         // this part's bytes
        STG     x20, g_part_size
        add     x22, x19, x20
        sub     x22, x22, #1
        udiv    x22, x22, x20                   // parts
        ADRL    x24, g_part_file
        mov     x23, #1                         // this part
        b       2f
1:      mov     x0, x23
        bl      part_name
        bl      file_open
        cbz     x0, .Lpo_missing
        tbnz    x0, #63, .Lpo_unread
        mov     x21, x1
        sub     x9, x23, #1
        str     x0, [x24, x9, lsl #3]
        STG     x23, g_part_n
2:      sub     x9, x23, #1
        msub    x26, x9, x20, x19               // what is left of the file from here
        cmp     x26, x20
        csel    x26, x26, x20, lo               // this part's length
        cmp     x21, x26
        b.ne    .Lpo_length
        add     x23, x23, #1
        cmp     x23, x22
        b.ls    1b
        mov     x0, x23                         // and no part after the last
        bl      parts_extra
        cbnz    x0, .Lpo_extra
        bl      msg_reset                       // "loading MODEL.BIN (3 parts)..."
        ADRL    x0, s_open
        bl      msg_cat
        mov     x0, x22
        bl      msg_dec
        ADRL    x0, s_parts_c
        bl      msg_cat
        ADRL    x0, g_vf_msg
        bl      efi_puts
        mov     x0, #0
        LEAVE   16
.Lpo_missing:                                   // "MODEL.BIN.2 is missing: MODEL.CRC expects MODEL.BIN in 3 parts"
        bl      msg_part
        ADRL    x0, s_missing
        b       .Lpo_expects
.Lpo_unread:                                    // "MODEL.BIN.2 cannot be read: MODEL.CRC expects MODEL.BIN in 3 parts"
        bl      msg_part
        ADRL    x0, s_unread
        b       .Lpo_expects
.Lpo_extra:
        bl      msg_part
        ADRL    x0, s_there
.Lpo_expects:
        bl      msg_cat
        ADRL    x0, g_vf_cname
        bl      msg_cat
        ADRL    x0, s_expects
        bl      msg_cat
        bl      msg_model
        ADRL    x0, s_in
        bl      msg_cat
        mov     x0, x22
        bl      msg_dec
        ADRL    x0, s_parts
        bl      msg_cat
        b       .Lpo_fail
.Lpo_length:                                    // "MODEL.BIN.2 has N bytes, MODEL.CRC expects M in part 2 of 3: ..."
        bl      msg_part
        ADRL    x0, s_has
        bl      msg_cat
        mov     x0, x21
        bl      msg_dec
        ADRL    x0, s_bytes
        bl      msg_cat
        ADRL    x0, g_vf_cname
        bl      msg_cat
        ADRL    x0, s_expects
        bl      msg_cat
        mov     x0, x26
        bl      msg_dec
        ADRL    x0, s_in_part
        bl      msg_cat
        mov     x0, x23
        bl      msg_dec
        ADRL    x0, s_of
        bl      msg_cat
        mov     x0, x22
        bl      msg_dec
        ADRL    x0, s_place
        bl      msg_cat
.Lpo_fail:
        mov     x0, #-1
        LEAVE   16
        .size parts_open, . - parts_open

// msg_part(): "error: " and the name of part x23
msg_part:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      msg_reset
        ADRL    x0, s_err
        bl      msg_cat
        mov     x0, x23
        bl      part_name
        bl      msg_cat
        ldp     x29, x30, [sp], #16
        ret

        .type parts_close, %function
parts_close:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        ADRL    x19, g_part_file
        LDG     x20, g_part_n
1:      cmp     x20, #1
        b.ls    2f
        sub     x20, x20, #1
        ldr     x0, [x19, x20, lsl #3]
        ldr     x9, [x0, #F_CLOSE]
        blr     x9
        b       1b
2:      STG     xzr, g_part_file
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size parts_close, . - parts_close

        .section .rodata
s_open:         .asciz " ("
s_parts_c:      .asciz " parts)"
s_err:          .asciz "error: "
s_missing:      .asciz " is missing: "
s_unread:       .asciz " cannot be read: "
s_there:        .asciz " is there, but "
s_expects:      .asciz " expects "
s_in:           .asciz " in "
s_parts:        .asciz " parts\n"
s_has:          .asciz " has "
s_bytes:        .asciz " bytes, "
s_in_part:      .asciz " in part "
s_of:           .asciz " of "
s_place:        .asciz ": the part is cut short or not in its place\n"

        .bss
        .balign 8
g_part_n:       .quad 0                         // parts opened (1: one file)
g_part_size:    .quad 0                         // bytes of every part but the last
g_part_name:    .skip 128

// what says which function runs next: in front of every buffer (link.ld)
        .section .bss.front, "aw", %nobits
        .balign 64
g_part_file:    .skip 8 * PARTS_MAX
