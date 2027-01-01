// ============================================================================
// pci.s -- PCI configuration access through the ECAM windows named by the
// ACPI MCFG table: each of its entries has a base address, a segment and a
// range of buses, and bus B's functions are at base + (B << 20), whatever the
// first bus is. An EC2 c8g has three entries for segment 0 (bus 0, buses 1 to
// 35 and 36 to 42), with the network card on bus 39. A function is named by
// the address of its configuration space. The firmware has enumerated the
// buses; BARs are used as found, and a BAR it left unassigned can be placed at
// the start of the parent bridge's window (pci_bar_fix).
// ============================================================================

        .include "bm.inc"

        .text
        .global pci_find, pci_bar, pci_enable, pci_bdf, pci_bridge_of, pci_dump
        .global pci_bar_fix, pci_bar_size, pci_quiet

        .equ    PCI_WINDOWS,    32              // entries that are looked at
        .equ    W_START,        0               // its first bus's configuration space
        .equ    W_END,          8
        .equ    W_ID,           16              // segment << 16 | first bus << 8
        .equ    W_SIZE,         24

// pci_windows() -> x9 = the first window, x10 = the end of them (0: there are
// none). Reads the MCFG table once; a window in memory is none (fw_regs). Clobbers x0, x9-x17.
pci_windows:
        LDG     x9, g_pci_win_end
        cbnz    x9, 3f
        stp     x29, x30, [sp, #-16]!
        movz    w0, #0x434D
        movk    w0, #0x4746, lsl #16            // "MCFG"
        bl      acpi_find
        ldp     x29, x30, [sp], #16
        cbz     x0, 3f
        ldr     w11, [x0, #4]
        add     x11, x0, x11                    // end of the table
        add     x12, x0, #44                    // its first entry
        ADRL    x13, g_pci_win
        add     x14, x13, #PCI_WINDOWS * W_SIZE
1:      add     x9, x12, #16
        cmp     x9, x11
        b.hi    2f
        cmp     x13, x14
        b.hs    2f
        ldr     x0, [x12]                       // base: bus 0's configuration space
        ldrh    w15, [x12, #8]                  // segment
        ldrb    w16, [x12, #10]                 // first bus
        ldrb    w17, [x12, #11]                 // last bus
        mov     x12, x9
        cbz     x0, 1b
        cmp     w17, w16
        b.lo    1b
        stp     x29, x30, [sp, #-32]!
        stp     x0, x1, [sp, #16]
        sub     x1, x17, x16
        add     x1, x1, #1
        lsl     x1, x1, #20
        add     x0, x0, x16, lsl #20
        bl      fw_regs
        mov     x9, x0
        ldp     x0, x1, [sp, #16]
        ldp     x29, x30, [sp], #32
        cbz     x9, 1b
        add     x9, x0, x16, lsl #20
        str     x9, [x13, #W_START]
        add     x17, x17, #1
        add     x9, x0, x17, lsl #20
        str     x9, [x13, #W_END]
        lsl     x15, x15, #16
        orr     x15, x15, x16, lsl #8
        str     x15, [x13, #W_ID]
        add     x13, x13, #W_SIZE
        b       1b
2:      STG     x13, g_pci_win_end
3:      ADRL    x9, g_pci_win
        LDG     x10, g_pci_win_end
        ret

// pci_window_of(x0 = configuration space) -> x9 = its window or 0, x10 = the
// end of the windows, x11 = the window's start, x12 = its end. Keeps x0.
pci_window_of:
        stp     x29, x30, [sp, #-32]!
        str     x0, [sp, #16]
        bl      pci_windows
        ldr     x0, [sp, #16]
        ldp     x29, x30, [sp], #32
1:      cmp     x9, x10
        b.hs    2f
        ldp     x11, x12, [x9]                  // W_START, W_END
        cmp     x0, x11
        ccmp    x0, x12, #2, hs                 // lo: inside
        b.lo    3f
        add     x9, x9, #W_SIZE
        b       1b
2:      mov     x9, #0
3:      ret

// pci_next(x0 = previous configuration space or 0) -> x0 = next present
// function, or 0 after the last, window by window. Clobbers x9-x17.
        .type pci_next, %function
pci_next:
        stp     x29, x30, [sp, #-16]!
        cbz     x0, 2f
        bl      pci_window_of
        cbz     x9, 8f
        // single-function device: skip its other functions
        sub     x13, x0, x11
        tst     x13, #0x7000
        b.ne    1f
        ldrb    w14, [x0, #0x0E]
        tbnz    w14, #7, 1f
        add     x0, x0, #0x7000
1:      add     x0, x0, #0x1000
        b       4f
2:      bl      pci_windows
3:      cmp     x9, x10
        b.hs    8f
        ldp     x11, x12, [x9]                  // W_START, W_END
        mov     x0, x11
4:      cmp     x0, x12
        b.hs    5f
        ldrh    w13, [x0]
        mov     w14, #0xFFFF
        cmp     w13, w14
        b.ne    9f
        sub     x13, x0, x11
        tst     x13, #0x7000                    // no function 0: no device
        b.ne    1b
        add     x0, x0, #0x7000
        b       1b
5:      add     x9, x9, #W_SIZE
        b       3b
8:      mov     x0, #0
9:      ldp     x29, x30, [sp], #16
        ret
        .size pci_next, . - pci_next

// pci_find(w0 = vendor, x1 = table of 16-bit device ids ending in 0)
//   -> x0 = configuration space address of the first match, or 0
        .type pci_find, %function
pci_find:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        mov     x20, x1
        mov     x0, #0
1:      bl      pci_next
        cbz     x0, 9f
        ldr     w9, [x0]
        and     w10, w9, #0xFFFF
        cmp     w10, w19
        b.ne    1b
        lsr     w9, w9, #16
        mov     x10, x20
2:      ldrh    w11, [x10], #2
        cbz     w11, 1b
        cmp     w11, w9
        b.ne    2b
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size pci_find, . - pci_find

// pci_bdf(x0 = configuration space)
//   -> x0 = segment << 16 | bus << 8 | device << 3 | function
        .type pci_bdf, %function
pci_bdf:
        stp     x29, x30, [sp, #-16]!
        bl      pci_window_of
        cbz     x9, 1f                          // (not one of pci_next's)
        sub     x0, x0, x11
        ldr     x9, [x9, #W_ID]
        add     x0, x9, x0, lsr #12
1:      ldp     x29, x30, [sp], #16
        ret
        .size pci_bdf, . - pci_bdf

// pci_bridge_of(x0 = configuration space) -> x0 = the PCI-PCI bridge whose
// secondary bus the device sits on, or 0 (device on a root bus)
        .type pci_bridge_of, %function
pci_bridge_of:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        bl      pci_bdf
        mov     x19, x0                         // our segment and bus
        mov     x0, #0
1:      bl      pci_next
        cbz     x0, 9f
        ldrb    w9, [x0, #0x0E]
        and     w9, w9, #0x7F
        cmp     w9, #1                          // header type 1: bridge
        b.ne    1b
        ldrb    w9, [x0, #0x19]                 // secondary bus
        ubfx    x10, x19, #8, #8
        cmp     x9, x10
        b.ne    1b
        mov     x20, x0
        bl      pci_bdf
        eor     x9, x0, x19
        mov     x0, x20
        lsr     x9, x9, #16                     // another segment's bus of that number
        cbnz    x9, 1b
9:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size pci_bridge_of, . - pci_bridge_of

// pci_bar(x0 = configuration space, w1 = BAR number) -> x0 = memory address
// (0 for an I/O or unassigned BAR, and for one that names memory). Clobbers x9-x11.
        .type pci_bar, %function
pci_bar:
        add     x9, x0, #0x10
        add     x9, x9, x1, lsl #2
        ldr     w10, [x9]
        mov     x0, #0
        tbnz    w10, #0, 1f                     // I/O space
        and     x0, x10, #0xFFFFFFF0
        ubfx    w11, w10, #1, #2
        cmp     w11, #2                         // 64-bit
        b.ne    2f
        ldr     w11, [x9, #4]
        orr     x0, x0, x11, lsl #32
2:      cbz     x0, 1f
        stp     x29, x30, [sp, #-32]!
        stp     x0, x1, [sp, #16]
        mov     x1, #4096
        bl      fw_regs
        cmp     x0, #0
        ldp     x0, x1, [sp, #16]
        ldp     x29, x30, [sp], #32
        csel    x0, x0, xzr, ne
1:      ret
        .size pci_bar, . - pci_bar

// pci_bar_size(x0 = configuration space, w1 = BAR number) -> x0 = size in
// bytes of a memory BAR (0: I/O space or not implemented). The BAR briefly
// holds all ones; memory decoding is off meanwhile. Clobbers x9-x15.
        .type pci_bar_size, %function
pci_bar_size:
        add     x9, x0, #0x10
        add     x9, x9, x1, lsl #2
        ldr     w10, [x9]                       // as assigned
        mov     x15, #0
        tbnz    w10, #0, 9f                     // I/O space
        ldrh    w11, [x0, #4]
        bic     w12, w11, #2
        strh    w12, [x0, #4]
        mov     w13, #-1
        str     w13, [x9]
        ldr     w14, [x9]
        str     w10, [x9]
        and     w14, w14, #0xFFFFFFF0           // address bits the device implements
        ubfx    w13, w10, #1, #2
        cmp     w13, #2                         // 64-bit
        b.ne    1f
        ldr     w10, [x9, #4]
        mov     w13, #-1
        str     w13, [x9, #4]
        ldr     w13, [x9, #4]
        str     w10, [x9, #4]
        orr     x14, x14, x13, lsl #32
        cbz     x14, 2f
        neg     x15, x14
        b       2f
1:      cbz     w14, 2f
        neg     w15, w14
2:      strh    w11, [x0, #4]
9:      mov     x0, x15
        ret
        .size pci_bar_size, . - pci_bar_size

// pci_bar_fix(x0 = configuration space, w1 = BAR number, w2 = 1 for the
// bridge's prefetchable window, 0 for its memory window)
//   -> x0 = BAR address. A BAR the firmware left at 0 is set to the start of
// the parent bridge's window (the device must be alone behind that bridge,
// as an ENA function is). 0 if that cannot be done.
        .type pci_bar_fix, %function
pci_bar_fix:
        ENTER
        mov     x19, x0
        mov     w20, w1
        mov     w21, w2
        bl      pci_bar
        cbnz    x0, 9f
        add     x22, x19, #0x10
        add     x22, x22, x20, lsl #2
        ldr     w23, [x22]                      // BAR type bits
        tbnz    w23, #0, 8f
        mov     w9, #-1                         // is the BAR implemented at all?
        str     w9, [x22]
        ldr     w9, [x22]
        str     w23, [x22]
        and     w9, w9, #0xFFFFFFF0
        cbz     w9, 8f
        mov     x0, x19
        bl      pci_bridge_of
        cbz     x0, 8f
        mov     x24, x0
        ldrh    w9, [x24, #4]
        orr     w9, w9, #6                      // bridge: memory + bus master
        strh    w9, [x24, #4]
        cbnz    w21, 1f
        ldrh    w9, [x24, #0x20]                // memory base
        and     x9, x9, #0xFFF0
        lsl     x25, x9, #16
        b       2f
1:      ldrh    w9, [x24, #0x24]                // prefetchable base
        and     x10, x9, #0xFFF0
        lsl     x25, x10, #16
        and     w9, w9, #0xF
        cmp     w9, #1                          // 64-bit window
        b.ne    2f
        ldr     w9, [x24, #0x28]
        orr     x25, x25, x9, lsl #32
2:      cbz     x25, 8f
        mov     x0, x25                         // (what the bridge says)
        mov     x1, #4096
        bl      fw_regs
        cbz     x0, 8f
        str     w25, [x22]
        ubfx    w9, w23, #1, #2
        cmp     w9, #2
        b.ne    3f
        lsr     x9, x25, #32
        str     w9, [x22, #4]
3:      mov     x0, x25
        b       9f
8:      mov     x0, #0
9:      LEAVE
        .size pci_bar_fix, . - pci_bar_fix

// pci_enable(x0 = configuration space): memory decode + bus master, INTx off
        .type pci_enable, %function
pci_enable:
        ldrh    w9, [x0, #4]
        mov     w10, #0x406
        orr     w9, w9, w10
        strh    w9, [x0, #4]
        ret
        .size pci_enable, . - pci_enable

// pci_quiet(): no device reaches this machine's memory any more (Bus Master off in all but the bridges), before a reset
// (kernel.s): a network card can still be at its last work, and not every reset takes it along. What starts next turns
// on what it uses
        .type pci_quiet, %function
pci_quiet:
        stp     x29, x30, [sp, #-16]!
        mov     x0, #0
1:      bl      pci_next
        cbz     x0, 2f
        ldrb    w9, [x0, #0x0E]                 // header type 1: a bridge
        and     w9, w9, #0x7F
        cmp     w9, #1
        b.eq    1b
        ldrh    w9, [x0, #4]
        and     w9, w9, #~4
        strh    w9, [x0, #4]
        b       1b
2:      dsb     sy
        ldp     x29, x30, [sp], #16
        ret
        .size pci_quiet, . - pci_quiet

// pci_dump(): one console line per ECAM window and per function (bring-up trace)
        .type pci_dump, %function
pci_dump:
        ENTER
        bl      pci_windows
        mov     x19, x9
        mov     x20, x10
        cbnz    x10, 1f
        KPUTS   "pci: no MCFG table, no configuration access\n"
        b       9f
1:      cmp     x19, x20
        b.hs    3f
        KPUTS   "pci: ecam "
        ldp     x9, x21, [x19]                  // W_START, W_END
        sub     x21, x21, x9
        ldr     x22, [x19, #W_ID]
        ubfx    x10, x22, #8, #8                // first bus
        sub     x0, x9, x10, lsl #20
        add     x21, x10, x21, lsr #20
        bl      kputx
        KPUTS   " segment "
        lsr     x0, x22, #16
        bl      kputu
        KPUTS   " buses "
        ubfx    x0, x22, #8, #8
        bl      kputu
        KPUTS   "-"
        sub     x0, x21, #1
        bl      kputu
        KPUTS   "\n"
        add     x19, x19, #W_SIZE
        b       1b
3:
        mov     x19, #0
2:      mov     x0, x19
        bl      pci_next
        cbz     x0, 9f
        mov     x19, x0
        KPUTS   "pci: "
        mov     x0, x19
        bl      pci_bdf
        mov     x20, x0
        lsr     x0, x0, #16
        cbz     x0, 4f                          // (another segment than 0 is named)
        bl      kputx4
        KPUTS   ":"
4:      mov     x0, x20
        bl      kputx4
        KPUTS   " id "
        ldrh    w0, [x19]
        bl      kputx4
        KPUTS   ":"
        ldrh    w0, [x19, #2]
        bl      kputx4
        KPUTS   " class "
        ldrh    w0, [x19, #0x0A]
        bl      kputx4
        KPUTS   " cmd "
        ldrh    w0, [x19, #4]
        bl      kputx4
        KPUTS   " bar0 "
        ldr     w0, [x19, #0x10]
        bl      kputx
        KPUTS   " bar2 "
        ldr     w0, [x19, #0x18]
        bl      kputx
        KPUTS   "\n"
        b       2b
9:      LEAVE
        .size pci_dump, . - pci_dump

// kputx4(w0): four hex digits
kputx4: stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        mov     w20, #12
1:      lsr     w0, w19, w20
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

        .bss
        .balign 8
g_pci_win_end:  .quad 0                         // 0: the table hasn't been read, or there is none
g_pci_win:      .skip PCI_WINDOWS * W_SIZE
