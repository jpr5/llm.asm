// ============================================================================
// pci_scan.s -- platform/pci.s and smmu.s as a Linux program, on configuration
// spaces in memory. Reads records from stdin: {address, bytes, kind}, 64-bit
// words. Kind 0: that memory (whole pages) comes to be, all ones, as buses
// without devices read. Kind 1: the bytes follow, and go there. Kind 2: the
// address is the MCFG table's, 3: the IORT's. Kind 4: ENA's function is looked
// for, its BARs 0 and 2 are placed as ena.s does, and the SMMU is looked for;
// what came of it goes to stdout, with pci_dump's lines before it. Nothing else
// is mapped: a look beside the windows is a fault. Driven by pci_test.py.
// ============================================================================

        .include "bm.inc"

        .text
        .global _start, kputs, kputx, kputu, kputc, acpi_find, fw_regs

_start: ADRL    x19, record
        mov     x0, x19
        mov     x1, #24
        bl      take
        ldp     x20, x21, [x19]
        ldr     x22, [x19, #16]
        cbz     x22, 1f
        cmp     x22, #1
        b.eq    2f
        cmp     x22, #2
        b.eq    3f
        cmp     x22, #3
        b.eq    4f
        b       5f
1:      mov     x0, x20                         // mmap(address, bytes, read | write, private | anonymous | fixed)
        mov     x1, x21
        mov     x2, #3
        mov     x3, #0x32
        mov     x4, #-1
        mov     x5, #0
        mov     x8, #222
        svc     #0
        cmp     x0, x20
        b.ne    bad
        mov     x9, #-1
        add     x10, x20, x21
11:     stp     x9, x9, [x20], #16
        cmp     x20, x10
        b.lo    11b
        b       _start
2:      mov     x0, x20
        mov     x1, x21
        bl      take
        b       _start
3:      STG     x20, g_mcfg
        b       _start
4:      STG     x20, g_iort
        b       _start

5:      bl      pci_dump
        mov     w0, #0x1D0F
        ADRL    x1, ids
        bl      pci_find
        mov     x20, x0
        KPUTS   "card "
        mov     x0, x20
        bl      kputx
        cbz     x20, 6f
        mov     x0, x20
        bl      pci_bdf
        mov     x21, x0
        KPUTS   " id "
        mov     x0, x21
        bl      kputx
        mov     x0, x20
        bl      pci_bridge_of
        mov     x22, x0
        KPUTS   " bridge "
        mov     x0, x22
        bl      kputx
        mov     x0, x20
        mov     w1, #0
        mov     w2, #0
        bl      pci_bar_fix
        mov     x22, x0
        KPUTS   " bar0 "
        mov     x0, x22
        bl      kputx
        mov     x0, x20
        mov     w1, #2
        mov     w2, #1
        bl      pci_bar_fix
        mov     x22, x0
        KPUTS   " bar2 "
        mov     x0, x22
        bl      kputx
        KPUTS   "\n"
        mov     x0, x21
        bl      smmu_bypass
        b       7f
6:      KPUTS   "\n"
7:      mov     x0, #0
        mov     x8, #93
        svc     #0
bad:    mov     x0, #9
        mov     x8, #93
        svc     #0

// fw_regs, as acpi.s's: the addresses from 3 to 4 GiB are memory here, all others may be a device's
fw_regs:
        lsr     x0, x0, #30
        cmp     x0, #3
        cset    x0, ne
        ret

take:   mov     x9, x0                          // (address, bytes): from stdin
        mov     x10, x1
1:      cbz     x10, 2f
        mov     x0, #0
        mov     x1, x9
        mov     x2, x10
        mov     x8, #63
        svc     #0
        cmp     x0, #0
        b.le    bad
        add     x9, x9, x0
        sub     x10, x10, x0
        b       1b
2:      ret

kputs:  mov     x9, x0
        mov     x2, #0
1:      ldrb    w10, [x9, x2]
        cbz     w10, 2f
        add     x2, x2, #1
        b       1b
2:      mov     x1, x9
        mov     x0, #1
        mov     x8, #64
        svc     #0
        ret
kputc:  ADRL    x9, text
        strb    w0, [x9]
        strb    wzr, [x9, #1]
        mov     x0, x9
        b       kputs
kputu:                                          // (in hex too: the test knows)
kputx:  ADRL    x9, text + 20
        strb    wzr, [x9]
1:      and     x10, x0, #15
        cmp     x10, #10
        add     x11, x10, #'0'
        add     x12, x10, #'a' - 10
        csel    x10, x11, x12, lo
        strb    w10, [x9, #-1]!
        lsr     x0, x0, #4
        cbnz    x0, 1b
        mov     x0, x9
        b       kputs
acpi_find:                                      // clobbers no more than the real one: x9-x13
        movz    w9, #0x434D
        movk    w9, #0x4746, lsl #16            // "MCFG"
        cmp     w0, w9
        b.eq    1f
        LDG     x0, g_iort, x9
        ret
1:      LDG     x0, g_mcfg, x9
        ret

        .section .rodata
        .balign 2
ids:    .hword  0x0EC2, 0x1EC2, 0xEC20, 0xEC21, 0

        .bss
        .balign 16
record: .skip   32
g_mcfg: .quad   0
g_iort: .quad   0
text:   .skip   32
