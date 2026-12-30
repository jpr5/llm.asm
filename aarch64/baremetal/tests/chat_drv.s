// chat_drv.s -- a Linux program around aarch64/chat.inc, for server/chat_asm_test.go (make
// test-chat-a64). What it reads and writes: x86/baremetal/tests/chat_drv.asm.
        .include "chat.inc"
        .equ    IN_MAX, 4 << 20
        .global _start
_start:
.Lcase: CT_ADDR x1, in
        mov     x2, #8
        bl      read_all
        cbnz    x0, .Lend
        CT_ADDR x1, in
        ldr     x2, [x1]
        bl      read_all
        cbnz    x0, .Lend
        CT_ADDR x20, in
        CT_ADDR x19, args
        ldp     x9, x10, [x20]
        str     x9, [x19, #CR_KIND]
        str     x10, [x19, #CR_FLAGS]
        ldr     x21, [x20, #16]
        str     x21, [x19, #CR_NMSG]
        add     x9, x20, #24
        str     x9, [x19, #CR_IDS]
        add     x9, x20, #64
        str     x9, [x19, #CR_DATE]
        add     x10, x20, #80                   // {role, bytes}
        add     x11, x10, x21, lsl #4           // the texts
        CT_ADDR x12, msgs
        str     x12, [x19, #CR_MSGS]
1:      cbz     x21, 2f
        ldp     x13, x14, [x10], #16
        stp     x13, x11, [x12]
        str     x14, [x12, #CM_LEN]
        add     x11, x11, x14
        add     x12, x12, #CM_SIZE
        sub     x21, x21, #1
        b       1b
2:      CT_ADDR x22, out
        add     x9, x22, #1 << 20
        stp     x22, x9, [x19, #CR_OUT]
        ldr     w9, [x19, #CR_KIND]
        tbnz    w9, #8, .Lreply
        tbnz    w9, #9, .Lthinks
        mov     x0, x19
        bl      chat_render
        mov     x23, #0                         // what to write: x22, its length
        cbz     x0, 5f
        tbnz    x0, #63, 3f
        sub     x23, x0, x22
        mov     x0, #1
        b       5f
3:      ldr     x22, [x19, #CR_WHY]
4:      ldrb    w9, [x22, x23]
        cbz     w9, 5f
        add     x23, x23, #1
        b       4b
5:      CT_ADDR x1, head
        ldr     x9, [x19, #CR_SEGS]
        ldr     w10, [x19, #CR_FLAGS]
        tbz     w10, #4, 51f                    // CRF_SPLIT
        ldr     x10, [x19, #CR_SPLITN]
        orr     x9, x9, x10, lsl #32
51:
        stp     x0, x9, [x1]
        str     x23, [x1, #16]
        mov     x2, #24
        bl      write_all
        mov     x1, x22
        mov     x2, x23
        bl      write_all
        b       .Lcase
.Lthinks:
        and     x0, x9, #255
        ldr     x1, [x19, #CR_FLAGS]
        bl      chat_thinks
        mov     x23, #0
        b       5b
.Lreply:
        CT_ADDR x24, filt
        and     w9, w9, #255
        ldr     w10, [x19, #CR_FLAGS]
        stp     w9, w10, [x24]
        str     xzr, [x24, #8]
        mov     x25, x22
        ldp     x26, x27, [x19, #CR_MSGS]
6:      mov     x0, x24
        ldr     w3, [x26, #CM_ROLE]
        ldp     x1, x2, [x26, #CM_TEXT]
        ldr     x4, [x19, #CR_IDS]
        bl      chat_reply
        str     w2, [x25], #4
7:      cbz     x2, 8f
        ldrb    w9, [x1], #1
        strb    w9, [x25], #1
        sub     x2, x2, #1
        b       7b
8:      add     x26, x26, #CM_SIZE
        subs    x27, x27, #1
        b.ne    6b
        sub     x23, x25, x22
        mov     x0, #1
        b       5b
.Lend:  mov     x0, #0
        mov     x8, #93
        svc     #0
read_all:                                       // x1, x2 -> x0 = 1: the end
        cbz     x2, 1f
        mov     x0, #0
        mov     x8, #63
        svc     #0
        cmp     x0, #0
        b.le    2f
        add     x1, x1, x0
        sub     x2, x2, x0
        b       read_all
1:      mov     x0, #0
        ret
2:      mov     x0, #1
        ret
write_all:
        cbz     x2, 1f
        mov     x0, #1
        mov     x8, #64
        svc     #0
        cmp     x0, #0
        b.le    1f
        add     x1, x1, x0
        sub     x2, x2, x0
        b       write_all
1:      ret
        .bss
        .balign 16
args:   .skip   CR_SIZE
head:   .skip   24
filt:   .skip   CF_SIZE
        .balign 16
msgs:   .skip   CM_SIZE * 4096
in:     .skip   IN_MAX
out:    .skip   (1 << 20) + 64
