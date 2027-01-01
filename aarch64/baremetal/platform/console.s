// ============================================================================
// console.s -- serial console after ExitBootServices.
//
// The UART comes from the ACPI SPCR table: ARM PL011 / SBSA generic UART
// (QEMU virt) or a memory-mapped 16550 (byte registers, or 32-bit registers
// when the SPCR's access size says so, as Linux's SPCR code decides). A
// Hyper-V guest without an SPCR gets Hyper-V's first PL011. It is used
// as the firmware left it (baud rate and line settings untouched), polled,
// with no interrupts. It has to lie where the firmware has no memory
// (fw_device), or what the image says would be written over the model or the
// image itself, after both were measured.
// ============================================================================

        .include "bm.inc"

        .text
        .global con_init, kputc, kputs, kwrite, kputu, kputx
.ifdef BM_PROMPT                                // without the prompt nothing reads the console
        .global con_getc, con_readline
.endif

// con_init(): locate the UART. Without an SPCR the console stays silent.
        .type con_init, %function
con_init:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x20, #0
        // uart=KIND:HEXADDR overrides the SPCR
        ADRL    x9, g_cfg
        ldr     x19, [x9, #CFG_UART]
        cbz     x19, .Lspcr
        mov     x20, x19                        // find the address after ':'
1:      ldrb    w9, [x20], #1
        cbz     w9, .Lspcr
        cmp     w9, #':'
        b.ne    1b
        mov     x0, x20
        bl      k_atox
        mov     x12, x0
        ldrb    w9, [x19]
        cmp     w9, #'8'
        b.eq    2f
.if BM_CLOUD == 0
        ldrb    w9, [x19, #1]
        cmp     w9, #'c'                        // pciserial
        b.eq    3f
.endif
        mov     w13, #UART_PL011
        b       .Lset
2:      mov     w13, #UART_8250_8
        ldrb    w9, [x19, #4]
        cmp     w9, #'w'
        b.ne    .Lset
        mov     w13, #UART_8250_32
        b       .Lset
.if BM_CLOUD == 0
3:      // 16550 on a PCI card: I/O BAR inside the given I/O window; set 8N1
        mov     x20, x12
        mov     w0, #0x1B36
        ADRL    x1, pciserial_ids
        bl      pci_find
        cbz     x0, 9f
        ldrh    w9, [x0, #4]
        orr     w9, w9, #1                      // I/O decode on
        strh    w9, [x0, #4]
        ldr     w9, [x0, #0x10]
        and     x9, x9, #0xFFFC
        add     x12, x20, x9
        mov     x0, x12
        mov     x1, #8
        bl      fw_device
        cbz     x0, .Lrefuse
        strb    wzr, [x12, #1]                  // no interrupts
        mov     w9, #0x03
        strb    w9, [x12, #3]                   // 8 data bits, 1 stop bit
        mov     w13, #UART_8250_8
        b       .Lset
.endif
.Lspcr: movz    w0, #0x5053
        movk    w0, #0x5243, lsl #16            // "SPCR"
        bl      acpi_find
        cbnz    x0, 0f
.if WITH_AZURE == 0
        b       9f
.else
        bl      hv_detect                       // Hyper-V without an SPCR: its
        cbz     x0, 9f                          // first PL011 is at a fixed address
        ldr     x12, =0xEFFEC000
        mov     w13, #UART_PL011
        b       .Lhave
.endif
0:
        ldrb    w9, [x0, #36]                   // interface type
        ldrb    w10, [x0, #40]                  // address space: 0 = memory
        ldrb    w11, [x0, #43]                  // access size: 1 byte .. 3 dword
        ldr     x12, [x0, #44]                  // base address
        cbnz    w10, 9f
        cbz     x12, 9f
        mov     w13, #UART_PL011
        cmp     w9, #0x03                       // ARM PL011
        b.eq    1f
        cmp     w9, #0x0E                       // ARM SBSA generic UART
        b.eq    1f
        cmp     w9, #0x0D                       // ARM SBSA UART, 32-bit access (old value)
        b.eq    1f
        mov     w13, #UART_8250_8               // 16550 and compatibles: byte registers
        cmp     w11, #3                         // unless accessed as 32-bit words
        b.ne    1f
        mov     w13, #UART_8250_32
.Lset:
1:      mov     x0, x12
        mov     x1, #0x48                       // a PL011's registers
        mov     x9, #8                          // a 16550's eight: bytes,
        cmp     w13, #UART_8250_8
        csel    x1, x9, x1, eq
        mov     x9, #32                         // or 32 bits each
        cmp     w13, #UART_8250_32
        csel    x1, x9, x1, eq
        bl      fw_device
        cbz     x0, .Lrefuse
.Lhave: STG     x12, g_uart_base
        STG     w13, g_uart_type
9:      cmn     x20, #1
        b.ne    10f
        KPUTS   "console: the UART's address in LLM.CFG (uart=) or the SPCR table is not a device's: not used\n"
10:     ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
.Lrefuse:
        mov     x20, #-1                        // said above, if there is a console
        cbz     x19, 9b
        mov     x19, #0                         // uart=: then the SPCR's
        b       .Lspcr
        .size con_init, . - con_init

        .section .rodata
        .balign 2
pciserial_ids:  .short 0x0002, 0
        .text

// kputc(w0 = byte), raw. Clobbers x9-x11. After one wait that was too long it looks once
// a byte and drops what the UART does not take, until it is ready again.
        .equ    TX_ROUNDS,      0x100000
.macro  TX_WAIT ld, off, ready                  // x10 = registers; \ready w11, #5: the transmitter takes a byte
        LDG     w9, g_uart_stuck, x11
        cmp     w9, #0
        mov     w9, #TX_ROUNDS
        mov     w11, #1
        csel    w9, w9, w11, eq
91:     \ld     w11, [x10, #\off]
        \ready  w11, #5, 92f
        subs    w9, w9, #1
        b.ne    91b
        b       .Ltx_stuck
92:     STG     wzr, g_uart_stuck, x11
.endm
        .type kputc, %function
kputc:
        LDG     w9, g_uart_type, x10
        LDG     x10, g_uart_base, x11
        cmp     w9, #UART_PL011
        b.eq    1f
        cmp     w9, #UART_8250_8
        b.eq    3f
        cmp     w9, #UART_8250_32
        b.eq    5f
        ret
1:      TX_WAIT ldr, 0x18, tbz                  // FR: TXFF
        str     w0, [x10]
        ret
3:      TX_WAIT ldrb, 5, tbnz                   // LSR: THRE
        strb    w0, [x10]
        ret
5:      TX_WAIT ldr, 20, tbnz
        str     w0, [x10]
        ret
.Ltx_stuck:
        mov     w9, #1
        STG     w9, g_uart_stuck, x11
        ret
        .size kputc, . - kputc

// kwrite(x0 = buffer, x1 = length): "\n" is sent as CR LF.
        .type kwrite, %function
kwrite:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        add     x20, x0, x1
1:      cmp     x19, x20
        b.hs    3f
        ldrb    w0, [x19], #1
        cmp     w0, #'\n'
        b.ne    2f
        mov     w0, #'\r'
        bl      kputc
        mov     w0, #'\n'
2:      bl      kputc
        b       1b
3:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size kwrite, . - kwrite

// kputs(x0 = NUL-terminated string)
        .type kputs, %function
kputs:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x12, x0
        bl      k_strlen
        mov     x1, x0
        mov     x0, x12
        bl      kwrite
        ldp     x29, x30, [sp], #16
        ret
        .size kputs, . - kputs

// kputu(x0 = value): unsigned decimal
        .type kputu, %function
kputu:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        add     x9, sp, #47
        mov     x10, x9
        mov     x11, #10
1:      udiv    x12, x0, x11
        msub    x13, x12, x11, x0
        add     w13, w13, #'0'
        strb    w13, [x10, #-1]!
        mov     x0, x12
        cbnz    x0, 1b
        sub     x1, x9, x10
        mov     x0, x10
        bl      kwrite
        ldp     x29, x30, [sp], #48
        ret
        .size kputu, . - kputu

// kputx(x0 = value): 16 hex digits
        .type kputx, %function
kputx:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     w20, #60
1:      lsr     x0, x19, x20
        and     w0, w0, #15
        cmp     w0, #10
        add     w9, w0, #'0'
        add     w0, w0, #'a' - 10
        csel    w0, w9, w0, lo
        bl      kputc
        subs    w20, w20, #4
        b.pl    1b
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size kputx, . - kputx

.ifdef BM_PROMPT
// con_getc() -> x0 = received byte, or -1 if none is waiting. Clobbers x9-x11.
        .type con_getc, %function
con_getc:
        LDG     w9, g_uart_type, x10
        LDG     x10, g_uart_base, x11
        mov     x0, #-1
        cmp     w9, #UART_PL011
        b.eq    1f
        cmp     w9, #UART_8250_8
        b.eq    3f
        cmp     w9, #UART_8250_32
        b.eq    5f
        ret
1:      ldr     w11, [x10, #0x18]
        tbnz    w11, #4, 9f                     // RXFE
        ldr     w0, [x10]
        and     x0, x0, #0xFF
        ret
3:      ldrb    w11, [x10, #5]
        tbz     w11, #0, 9f
        ldrb    w0, [x10]
        ret
5:      ldr     w11, [x10, #20]
        tbz     w11, #0, 9f
        ldr     w0, [x10]
        and     x0, x0, #0xFF
9:      ret
        .size con_getc, . - con_getc

// con_readline(x0 = buffer, x1 = size) -> x0 = length (no line end), or -1 on
// Ctrl-D at the start of a line. Echoes; backspace / DEL erase.
        .type con_readline, %function
con_readline:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        sub     x20, x1, #1
        mov     x21, #0
1:      bl      con_getc
        tbz     x0, #63, 2f
        bl      power_poll
        cbz     x0, 1b
        bl      power_off
2:      cmp     w0, #'\r'
        b.eq    8f
        cmp     w0, #'\n'
        b.eq    8f
        cmp     w0, #4
        b.ne    3f
        cbnz    x21, 1b
        mov     x0, #-1
        b       9f
3:      cmp     w0, #8
        b.eq    4f
        cmp     w0, #127
        b.ne    5f
4:      cbz     x21, 1b
        sub     x21, x21, #1
        mov     w0, #8
        bl      kputc
        mov     w0, #' '
        bl      kputc
        mov     w0, #8
        bl      kputc
        b       1b
5:      cmp     x21, x20
        b.hs    1b
        strb    w0, [x19, x21]
        add     x21, x21, #1
        bl      kputc
        b       1b
8:      mov     w0, #'\r'
        bl      kputc
        mov     w0, #'\n'
        bl      kputc
        mov     x0, x21
9:      ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size con_readline, . - con_readline
.endif

        .bss
        .balign 8
        .global g_uart_base, g_uart_type
g_uart_base:    .quad 0
g_uart_type:    .quad 0
g_uart_stuck:   .quad 0                         // the last wait for it was too long
