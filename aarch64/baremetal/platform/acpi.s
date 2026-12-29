// ============================================================================
// acpi.s -- find ACPI tables through the RSDP that UEFI handed over.
// ACPI tables live in ACPI-reclaim memory, which stays mapped and untouched
// after ExitBootServices. Here too: whether an address is a device's, by the
// firmware's memory map (fw_device).
// ============================================================================

        .include "bm.inc"

        .text
        .global acpi_find, acpi_google, fw_device

// acpi_find(w0 = signature, 4 ASCII bytes little-endian) -> x0 = table or 0.
// A table without all the fields that every caller reads (acpi_least) is none;
// whoever reads further looks at its length.
// Clobbers x9-x13.
        .type acpi_find, %function
acpi_find:
        LDG     x9, g_rsdp
        cbz     x9, 3f
        ldr     x9, [x9, #24]                   // XsdtAddress
        cbz     x9, 3f
        ldr     w10, [x9, #4]                   // table length
        add     x10, x9, x10                    // end
        add     x9, x9, #36                     // first entry
1:      add     x11, x9, #8
        cmp     x11, x10
        b.hi    3f
        ldr     x12, [x9], #8                   // (unaligned 64-bit pointers)
        cbz     x12, 1b
        ldr     w13, [x12]
        cmp     w13, w0
        b.ne    1b
        ADRL    x9, acpi_least
2:      ldp     w10, w11, [x9], #8
        cmp     w10, w0
        ccmp    w10, #0, #4, ne
        b.ne    2b
        ldr     w13, [x12, #4]
        cmp     w13, w11
        b.lo    3f
        mov     x0, x12
        ret
3:      mov     x0, #0
        ret
        .size acpi_find, . - acpi_find

        .section .rodata
        .balign 4
acpi_least:                                     // signature, bytes
        .ascii  "FACP"
        .word   116                             // (the first version's)
        .ascii  "APIC"
        .word   44
        .ascii  "MCFG"
        .word   60
        .ascii  "SPCR"
        .word   52
        .ascii  "IORT"
        .word   48
        .ascii  "TPM2"
        .word   52
        .word   0, 36
        .text

// acpi_google() -> x0 = 1 on a Google Cloud machine (OEM id "Google" in the
// FADT), else 0. Clobbers x9-x14.
        .type acpi_google, %function
acpi_google:
        mov     x14, x30
        ldr     w0, =0x50434146                 // "FACP"
        bl      acpi_find
        cbz     x0, 1f
        ldur    w9, [x0, #10]                   // OEM id, 6 bytes
        ldrh    w10, [x0, #14]
        ldr     w11, =0x676F6F47                // "Goog"
        mov     w12, #0x656C                    // "le"
        cmp     w9, w11
        ccmp    w10, w12, #0, eq
        cset    x0, eq
1:      ret     x14
        .size acpi_google, . - acpi_google

// fw_device(x0 = address, x1 = bytes) -> x0 = 1 if registers may be there: the
// firmware's memory map says nothing of these addresses, or that they are
// devices or reserved. 0 for memory of any kind (free, the firmware's, this
// image's): an address that LLM.CFG or a table names as a device's is not
// touched there. Clobbers x1, x9-x11, x14-x16.
        .type fw_device, %function
fw_device:
        adds    x1, x0, x1                      // end
        b.cs    4f
        ADRL    x9, g_mmap_buf
        LDG     x10, g_mmap_size
        add     x10, x9, x10
        LDG     x11, g_mmap_desc_size
        cbz     x11, 4f
1:      add     x14, x9, x11
        cmp     x14, x10
        b.hi    3f
        ldr     w15, [x9]
        cbz     w15, 2f                         // EfiReservedMemoryType
        sub     w15, w15, #11                   // EfiMemoryMappedIO, EfiMemoryMappedIOPortSpace
        cmp     w15, #1
        b.ls    2f
        ldr     x15, [x9, #8]                   // start
        ldr     x16, [x9, #24]
        add     x16, x15, x16, lsl #12          // end
        cmp     x0, x16
        b.hs    2f
        cmp     x1, x15
        b.hi    4f
2:      mov     x9, x14
        b       1b
3:      mov     x0, #1
        ret
4:      mov     x0, #0
        ret
        .size fw_device, . - fw_device
        .ltorg
