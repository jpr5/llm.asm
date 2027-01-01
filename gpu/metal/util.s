// ============================================================================
// gpu/metal/util.s -- output buffer, number formatting and parsing, clock.
// macOS gives programs no stable system-call ABI, so the few OS services
// this program needs (write, open, mmap, the clock) are libSystem's.
// ============================================================================
        .include "metal.inc"

        .text
        .p2align 2

// ----------------------------------------------------------------------------
// ob_str(x0 = NUL-terminated string): append to the output buffer.
// ob_mem(x0 = ptr, x1 = len). ob_ch(w0 = byte). Clobber x0-x4.
// ----------------------------------------------------------------------------
        .globl ob_str
ob_str:
        mov     x1, x0
1:      ldrb    w2, [x1]
        cbz     w2, 2f
        add     x1, x1, #1
        b       1b
2:      sub     x1, x1, x0
        // fall through
        .globl ob_mem
ob_mem:
        LADR    x2, g_ob
        LDRG    x3, g_obn
        cbz     x1, 4f
3:      ldrb    w4, [x0], #1
        strb    w4, [x2, x3]
        add     x3, x3, #1
        and     x3, x3, #0xFFFF                 // 64 KiB ring: flush often enough
        subs    x1, x1, #1
        b.ne    3b
4:      adrp    x2, g_obn@PAGE
        str     x3, [x2, g_obn@PAGEOFF]
        ret

        .globl ob_ch
ob_ch:
        LADR    x2, g_ob
        LDRG    x3, g_obn
        strb    w0, [x2, x3]
        add     x3, x3, #1
        and     x3, x3, #0xFFFF
        adrp    x2, g_obn@PAGE
        str     x3, [x2, g_obn@PAGEOFF]
        ret

// ob_u64(x0 = value): decimal.
        .globl ob_u64
ob_u64:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        add     x2, sp, #47                     // build backwards in [sp+16, sp+48)
        mov     x3, #10
        mov     x4, #0
1:      udiv    x5, x0, x3
        msub    x6, x5, x3, x0
        add     w6, w6, #'0'
        strb    w6, [x2, #-1]!
        add     x4, x4, #1
        mov     x0, x5
        cbnz    x0, 1b
        mov     x0, x2
        mov     x1, x4
        bl      ob_mem
        ldp     x29, x30, [sp], #48
        ret

// ob_f2(d0 = value >= 0 or < 0): fixed point, 2 decimals.
        .globl ob_f2
ob_f2:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     d8, [sp, #16]
        fmov    d8, d0
        fcmp    d8, #0.0
        b.ge    1f
        mov     w0, #'-'
        bl      ob_ch
        fneg    d8, d8
1:      mov     x0, #100
        scvtf   d1, x0
        fmul    d0, d8, d1
        fcvtas  x0, d0                          // round to nearest, ties away
        mov     x1, #100
        udiv    x2, x0, x1
        msub    x3, x2, x1, x0
        str     x3, [sp, #24]
        mov     x0, x2
        bl      ob_u64
        mov     w0, #'.'
        bl      ob_ch
        ldr     x3, [sp, #24]
        mov     x1, #10
        udiv    x2, x3, x1
        msub    x4, x2, x1, x3
        str     x4, [sp, #24]
        add     w0, w2, #'0'
        bl      ob_ch
        ldr     x4, [sp, #24]
        add     w0, w4, #'0'
        bl      ob_ch
        ldr     d8, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// ob_flush(w0 = fd): what standard output doesn't take ends the program: nobody would know that something is missing
        .globl ob_flush
ob_flush:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LADR    x1, g_ob
        LDRG    x2, g_obn
        cbz     x2, 1f
        str     x0, [sp, #-16]!
        bl      sys_write_all
        ldr     x1, [sp], #16
        adrp    x2, g_obn@PAGE
        str     xzr, [x2, g_obn@PAGEOFF]
        cbz     x0, 1f
        cmp     w1, #1
        b.ne    1f
        LADR    x0, s_lost
        bl      die
1:      ldp     x29, x30, [sp], #16
        ret

// ob_often(x0 = ids printed so far): every 1,024th time what is there goes to stdout, before the ring goes round
        .globl ob_often
ob_often:
        tst     x0, #1023
        b.ne    1f
        mov     w0, #1
        b       ob_flush
1:      ret

// refusal(x0 = message, x1 = what it is about, or 0) -> x0, x1: these, or, where the model file is none that any engine runs, what it
// is, in the CPU engines' words.  Once: what it asks may come back here
refusal:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x0, x1, [sp, #16]
        adrp    x9, g_refused@PAGE
        add     x9, x9, g_refused@PAGEOFF
        ldp     x0, x1, [x9]
        stp     xzr, xzr, [x9]
        cbz     x0, 1f
        bl      file_why                        // (cpuglue.s)
1:      ldp     x9, x1, [sp, #16]
        cmp     x0, #0
        csel    x0, x0, x9, ne
        csel    x1, xzr, x1, ne
        ldp     x29, x30, [sp], #32
        ret

// die(x0 = message): message and newline to stderr, exit with g_exit: 1, and
// EXIT_REFUSED in a worker before its READY (main.s, worker.s), which tells the
// server not to start it again (server/engine.go engineRefused).
        .globl die
die:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      refusal
        mov     x19, x0
        mov     w0, #2
        bl      ob_flush
        LADR    x0, s_err
        bl      ob_str
        mov     x0, x19
        bl      ob_str
        mov     w0, #10
        bl      ob_ch
        mov     w0, #2
        bl      ob_flush
        adrp    x1, g_exit@PAGE
        ldr     w0, [x1, g_exit@PAGEOFF]
        bl      _exit

// die2(x0 = message, x1 = what it is about): "error: message what"
        .globl die2
die2:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      refusal
        mov     x19, x0
        mov     x20, x1
        mov     w0, #2
        bl      ob_flush
        LADR    x0, s_err
        bl      ob_str
        mov     x0, x19
        bl      ob_str
        cbz     x20, 1f
        mov     x0, x20
        bl      ob_str
1:      mov     w0, #10
        bl      ob_ch
        mov     w0, #2
        bl      ob_flush
        adrp    x1, g_exit@PAGE
        ldr     w0, [x1, g_exit@PAGEOFF]
        bl      _exit

// now_ns() -> x0 nanoseconds (CLOCK_UPTIME_RAW)
        .globl now_ns
now_ns:
        mov     w0, #8
        b       _clock_gettime_nsec_np

// parse_u64(x0 = string) -> x0 value, x1 = first byte not a digit
        .globl parse_u64
parse_u64:
        mov     x1, x0
        mov     x0, #0
        mov     x3, #10
1:      ldrb    w2, [x1]
        sub     w2, w2, #'0'
        cmp     w2, #9
        b.hi    2f
        madd    x0, x0, x3, x2
        add     x1, x1, #1
        b       1b
2:      ret

// streq(x0, x1) -> x0 1 if the NUL-terminated strings are equal
        .globl streq
streq:
1:      ldrb    w2, [x0], #1
        ldrb    w3, [x1], #1
        cmp     w2, w3
        b.ne    2f
        cbnz    w2, 1b
        mov     x0, #1
        ret
2:      mov     x0, #0
        ret

// memeq(x0, x1, x2 = n) -> x0 1 if equal
        .globl memeq
memeq:
        cbz     x2, 2f
1:      ldrb    w3, [x0], #1
        ldrb    w4, [x1], #1
        cmp     w3, w4
        b.ne    3f
        subs    x2, x2, #1
        b.ne    1b
2:      mov     x0, #1
        ret
3:      mov     x0, #0
        ret

        .section __TEXT,__cstring
.ifndef NVOPS
s_err:  .asciz  "tie-metal: "
.else
s_err:  .asciz  "tie-nv: "
.endif

s_lost: .asciz  "what this run was to print is cut short or missing: standard output can't be written"

        .zerofill __DATA,__bss,g_ob,65536,4
        .zerofill __DATA,__bss,g_obn,8,3
        .globl g_refused
        .zerofill __DATA,__bss,g_refused,16,3   // the model file: where it is mapped, its bytes

        .section __DATA,__data
        .globl g_exit
        .p2align 2
g_exit: .long   1
