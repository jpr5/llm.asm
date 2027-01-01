// ============================================================================
// efi.s -- UEFI application entry (boot services phase).
//
// efi_entry(ImageHandle, SystemTable):
//   1. apply the image's own R_AARCH64_RELATIVE relocations
//   2. read \LLM.CFG from the boot volume (Loaded Image -> Simple File
//      System), so no disk driver is needed
//   3. find the ACPI RSDP and count the cores
//   4. the payload file LLM.CFG names: engine_load reads the byte ranges it
//      asks for (verify.s vf_read) into memory it asks for (efi_load_alloc);
//      if the engine leaves the file alone, read all of it into memory
//      (the model check of verify.s on the bytes as they arrive). A model
//      over FAT32's 4 GiB is stored in parts and read as one file (parts.s)
//   5. note the wall-clock time
//   6. GetMemoryMap + ExitBootServices, then jump to kernel_main
// Nothing here knows what the payload file contains: byte ranges only.
// ============================================================================

        .include "bm.inc"

        // EFI_SYSTEM_TABLE
        .equ    ST_CONOUT,      64
        .equ    ST_RUNTIME,     88
        .equ    ST_BOOT,        96
        .equ    ST_NTABLES,     104
        .equ    ST_TABLES,      112
        // EFI_BOOT_SERVICES
        .equ    BS_ALLOC_PAGES, 40
        .equ    BS_FREE_PAGES,  48
        .equ    BS_GET_MMAP,    56
        .equ    BS_HANDLE_PROT, 152
        .equ    BS_EXIT_BS,     232
        .equ    BS_WATCHDOG,    256
        // EFI_FILE_PROTOCOL
        .equ    F_OPEN,         8
        .equ    F_CLOSE,        16
        .equ    F_READ,         32
        .equ    F_GETPOS,       48
        .equ    F_SETPOS,       56
        .equ    READ_CHUNK,     0x800000        // 8 MiB per Read call
        .equ    MMAP_BUF_SIZE,  65536

        .text
        .global efi_entry
        .type efi_entry, %function
efi_entry:
        ENTER   32
        // ---- self-relocation: *(base + r_offset) = base + r_addend ----
        ADRL    x9, _image_base
        ADRL    x10, _rela
        ADRL    x11, _erela
1:      cmp     x10, x11
        b.hs    2f
        ldp     x12, x13, [x10]
        ldr     x14, [x10, #16]
        add     x10, x10, #24
        cmp     w13, #0x403                     // R_AARCH64_RELATIVE
        b.ne    1b
        add     x14, x14, x9
        str     x14, [x9, x12]
        b       1b
2:
        mrs     x9, cntvct_el0                  // boot time is counted from here
        STG     x9, g_boot_t0
        STG     x0, g_efi_image
        STG     x1, g_efi_systab
        mov     x19, x1
        ldr     x20, [x19, #ST_BOOT]

        ADRL    x0, s_banner
        bl      efi_puts

        // no watchdog reset while a large file loads
        mov     x0, #0
        mov     x1, #0
        mov     x2, #0
        mov     x3, #0
        ldr     x9, [x20, #BS_WATCHDOG]
        blr     x9

        // boot volume: image handle -> loaded image -> device -> file system
        LDG     x0, g_efi_image
        ADRL    x1, guid_loaded_image
        add     x2, x29, #96
        ldr     x9, [x20, #BS_HANDLE_PROT]
        blr     x9
        tbnz    x0, #63, .Lno_volume
        ldr     x9, [x29, #96]
        ldr     x0, [x9, #24]                   // DeviceHandle
        ADRL    x1, guid_sfs
        add     x2, x29, #96
        ldr     x9, [x20, #BS_HANDLE_PROT]
        blr     x9
        tbnz    x0, #63, .Lno_volume
        ldr     x0, [x29, #96]
        add     x1, x29, #104
        ldr     x9, [x0, #8]                    // OpenVolume
        blr     x9
        tbnz    x0, #63, .Lno_volume
        ldr     x21, [x29, #104]                // root directory
        STG     x21, g_efi_root

        // ---- configuration file (optional) ----
        bl      efi_cfg
        bl      cfg_defaults
        // the clock's rate, which every time limit rests on: with 0 (a division by it gives 0) none would ever end
        mrs     x22, cntfrq_el0
.ifdef BM_SELFTEST
        LDG     x0, g_cfg + CFG_SELFTEST        // selftest=no_clock: as if it were 0
        cbz     x0, 5f
        ADRL    x1, s_st_noclock
        bl      k_streq
        cmp     x0, #0
        csel    x22, x22, xzr, eq
5:
.endif
        cbz     x22, .Lno_clock

        // ---- ACPI RSDP from the configuration tables ----
        ldr     x9, [x19, #ST_NTABLES]
        ldr     x10, [x19, #ST_TABLES]
        ADRL    x11, guid_acpi20
        ldp     x12, x13, [x11]
7:      cbz     x9, 8f
        ldp     x14, x15, [x10]
        cmp     x14, x12
        ccmp    x15, x13, #0, eq
        b.eq    71f
        add     x10, x10, #24
        sub     x9, x9, #1
        b       7b
71:     ldr     x14, [x10, #16]
        STG     x14, g_rsdp
8:      LDG     x9, g_rsdp                      // without the tables nothing here knows of a console, a
        cbnz    x9, 80f                         // network card or a way to switch the machine off: said while
        LDG     x9, g_cfg + CFG_UART            // the firmware can still say it (uart=: a console at least)
        cbnz    x9, 80f
        ADRL    x0, s_err_acpi
        b       .Lfail
80:
        bl      cpu_discover                    // core count, for the engine's load step
        ADRL    x26, g_load
        LDG     x0, g_cfg_err                   // LLM.CFG not read, or not all of it,
        cbnz    x0, 31f
        bl      cfg_check                       // or a key or a number that is none: nothing is loaded or served
        cbnz    x0, 31f
        bl      st_load                         // steer=
        cbz     x0, 32f
31:     mov     x22, x0
        bl      env_fill
        str     x22, [x0, #ENV_ERRMSG]          // said again on the platform's console
        mov     w9, #LOAD_FAILED_CFG
        str     x9, [x26, #LOAD_FAILED]
        mov     x0, x22
        bl      efi_puts
        mov     x23, #0                         // no file
        b       35f
32:

        // ---- payload file: the engine's load step reads what it needs
        // through vf_read; an engine that does not gets the whole file
        // in memory ----
        ADRL    x9, g_cfg
        ldr     x22, [x9, #CFG_MODEL]
        ADRL    x0, s_loading
        bl      efi_puts
        mov     x0, x22
        bl      efi_puts
        mov     x0, x22
        bl      file_open
        mov     x24, x1                         // size
        cmn     x0, #1                          // it is there, and cannot be read
        b.eq    .Lno_model
        mov     x23, x0                         // file
        STG     x23, g_efi_model
        cbnz    x0, 30f
        ADRL    x0, s_no_payload                // the engine decides if it needs one
        bl      efi_puts
        b       31f
30:     bl      parts_one
        cbz     x24, .Lno_model
31:     str     x24, [x26, #LOAD_FILE]
        ADRL    x9, g_boot_t0
        mrs     x10, cntvct_el0
        ldr     x9, [x9]
        sub     x10, x10, x9
        mov     x9, #1000
        mul     x10, x10, x9
        mrs     x9, cntfrq_el0
        udiv    x10, x10, x9
        STG     x10, g_boot_load_ms
        bl      env_fill                        // main.s: what LLM.CFG says
        mov     x25, x0
        str     x24, [x25, #ENV_FILE_SIZE]
        ADRL    x9, vf_read
        ADRL    x10, efi_load_alloc
        stp     x9, x10, [x25, #ENV_READ]
        ADRL    x9, efi_load_free
        stp     x9, xzr, [x25, #ENV_FREE]       // and no message yet
        cbz     x23, 41f                        // the model check (verify.s), when there is a file
        mov     x0, x24
        mov     x1, x25
        bl      vf_begin
        tbnz    x0, #63, 38f
        ldr     x24, [x25, #ENV_FILE_SIZE]      // all of its parts
        b       33f
41:     mov     x0, x25                         // no file: nor a later part of one
        bl      vf_absent
        tbnz    x0, #63, 38f
33:
.if ATTESTATION
        cbz     x23, 331f                       // on AWS with a TPM (nitro.s): whole into memory
        bl      attest_will                     // first, so what is measured is then what the
        cbz     x0, 331f                        // engine gets, whatever the disk says next
        mov     x9, #1
        STG     x9, g_copy_first
        b       321f
.endif
331:    mov     x0, x25
        bl      engine_load
        STG     x0, g_payload_spent             // LOAD_DONE is 0
.if ATTESTATION
        LDG     x9, g_copy_first
        cbz     x9, 332f
        cmp     x0, #0
        b.gt    37f                             // LOAD_WHOLE: it is there already
.endif
332:    cbz     x0, 37f
        tbz     x0, #63, 32f
        bl      vf_failed                       // a block did not match: that is the error
        cbnz    x0, 39f
.if ATTESTATION
        LDG     x9, g_copy_first                // no room for the engine's image beside the
        cbz     x9, 334f                        // copy: again without one, and without evidence
        ldr     x9, [x26, #LOAD_WANT]
        cbz     x9, 334f
        ldr     x9, [x26, #LOAD_MEM]
        cbnz    x9, 334f
        LDG     x0, g_payload
        LDG     x1, g_payload_len
        bl      efi_pages_free
        STG     xzr, g_payload
        STG     xzr, g_payload_len
        str     xzr, [x26, #LOAD_WANT]
        str     xzr, [x25, #ENV_ERRMSG]
        ADRL    x9, vf_read
        str     x9, [x25, #ENV_READ]
        bl      vf_again                        // the model check starts again, too
333:    STG     xzr, g_copy_first
        mov     x9, #1
        STG     x9, g_att_fail
        ADRL    x0, s_no_copy
        bl      efi_puts
        b       331b
.endif
334:
        LDG     x9, g_part_n                    // of a model in parts, check the rest of it: parts
        cmp     x9, #1                          // in the wrong order are no model the engine knows,
        b.ls    42f                             // and the check says which part it is
        ldr     x28, [x25, #ENV_ERRMSG]
        mov     x0, x25
        bl      vf_end
        tbnz    x0, #63, 38f
        str     x28, [x25, #ENV_ERRMSG]
42:     mov     w9, #1                          // reported again on the platform's console
        str     x9, [x26, #LOAD_FAILED]
        ADRL    x0, s_nl
        bl      efi_puts
        ldr     x0, [x25, #ENV_ERRMSG]
        cbz     x0, 34f
        bl      efi_puts
        b       35f
32:     cbz     x23, 50f                        // no file: nothing to read
321:    mov     x0, #0                          // AllocateAnyPages
        mov     x1, #2                          // EfiLoaderData
        add     x2, x24, #0xFFF
        lsr     x2, x2, #12
        add     x3, x29, #104
        ldr     x9, [x20, #BS_ALLOC_PAGES]
        blr     x9
        tbz     x0, #63, 322f
.if ATTESTATION
        LDG     x9, g_copy_first
        cbnz    x9, 333b
.endif
        b       .Lno_mem
322:    mov     x0, #0
        mov     x1, x24
        ldr     x2, [x29, #104]
        bl      vf_read
        cbz     x0, 40f
        bl      vf_failed
        cbnz    x0, 39f
        b       .Lno_model
40:     ldr     x9, [x29, #104]
        STG     x9, g_payload
        STG     x24, g_payload_len
.if ATTESTATION
        LDG     x9, g_copy_first
        cbz     x9, 37f                         // the engine has asked for it whole
        ADRL    x9, efi_copy_read
        str     x9, [x25, #ENV_READ]
        b       331b
.endif
37:     ADRL    x0, s_nl
        bl      efi_puts
        cbz     x23, 35f
        mov     x0, x25                         // blocks not yet checked, then the verdict
        bl      vf_end
        tbz     x0, #63, 35f
        b       38f
39:     mov     x0, x25                         // the message of the block that did not match
        bl      vf_end
38:     mov     w9, #LOAD_FAILED_CHECK          // reported again on the platform's console
        str     x9, [x26, #LOAD_FAILED]
        ADRL    x0, s_nl
        bl      efi_puts
        ldr     x0, [x25, #ENV_ERRMSG]
        bl      efi_puts
        b       35f
34:     ADRL    x0, s_nl
        bl      efi_puts
35:     cbz     x23, 36f
        bl      parts_close
        mov     x0, x23
        ldr     x9, [x23, #F_CLOSE]
        blr     x9
        STG     xzr, g_efi_model
36:     mov     w0, #BOOT_MODEL
        bl      boot_mark
50:

        // ---- does the firmware offer a network stack? (reported only) ----
        ADRL    x0, s_fw_net
        bl      efi_puts
        ADRL    x0, guid_snp
        bl      efi_has
        ADRL    x0, s_fw_tcp
        bl      efi_puts
        ADRL    x0, guid_tcp4_sb
        bl      efi_has
        ADRL    x0, s_nl
        bl      efi_puts

        // ---- wall clock (RuntimeServices->GetTime), best effort ----
        ldr     x9, [x19, #ST_RUNTIME]
        add     x0, x29, #96
        mov     x1, #0
        ldr     x9, [x9, #24]
        blr     x9
        tbnz    x0, #63, 6f
        add     x0, x29, #96
        bl      efi_time_to_unix
        cbz     x0, 6f
        STG     x0, g_epoch_base
        mrs     x9, cntvct_el0
        STG     x9, g_epoch_cnt
6:      bl      wd_efi                          // did the watchdog end the last start?
        // ---- what the ACPI tables say, printed while the firmware console
        // still works (the platform's own console depends on the SPCR) ----
        movz    w0, #0x5053
        movk    w0, #0x5243, lsl #16            // "SPCR"
        bl      acpi_find
        cbz     x0, 81f
        mov     x22, x0
        ADRL    x0, s_spcr
        bl      efi_puts
        ldrb    w0, [x22, #36]                  // interface type
        bl      efi_puthex
        ADRL    x0, s_spcr_gas
        bl      efi_puts
        ldr     w0, [x22, #40]                  // space id, bit width, bit offset, access size
        bl      efi_puthex
        ADRL    x0, s_addr
        bl      efi_puts
        ldr     x0, [x22, #44]
        bl      efi_puthex
        ADRL    x0, s_nl
        bl      efi_puts
81:     movz    w0, #0x434D
        movk    w0, #0x4746, lsl #16            // "MCFG"
        bl      acpi_find
        cbz     x0, 82f
        ldr     w9, [x0, #4]
        add     x9, x0, x9
        str     x9, [x29, #96]                  // end of the table
        add     x22, x0, #44                    // its entries
81:     add     x10, x22, #16
        ldr     x9, [x29, #96]
        cmp     x10, x9
        b.hi    82f
        ADRL    x0, s_mcfg
        bl      efi_puts
        ldr     x0, [x22]
        bl      efi_puthex
        ADRL    x0, s_segment
        bl      efi_puts
        ldrh    w0, [x22, #8]
        bl      efi_puthex
        ADRL    x0, s_buses
        bl      efi_puts
        ldrb    w0, [x22, #10]
        bl      efi_puthex
        ADRL    x0, s_to
        bl      efi_puts
        ldrb    w0, [x22, #11]
        bl      efi_puthex
        ADRL    x0, s_nl
        bl      efi_puts
        add     x22, x22, #16
        b       81b
82:     movz    w0, #0x4F49
        movk    w0, #0x5452, lsl #16            // "IORT"
        bl      acpi_find
        cbz     x0, 83f
        ADRL    x0, s_iort
        bl      efi_puts
83:
.if ATTESTATION
        movz    w0, #0x5054
        movk    w0, #0x324D, lsl #16            // "TPM2"
        bl      acpi_find
        cbz     x0, 84f
        mov     x22, x0
        ADRL    x0, s_tpm2
        bl      efi_puts
        ldr     w0, [x22, #48]
        bl      efi_puthex
        ADRL    x0, s_tpm2_at
        bl      efi_puts
        ldr     x0, [x22, #40]
        bl      efi_puthex
        ADRL    x0, s_nl
        bl      efi_puts
.endif
84:
        .ifdef BM_TLS
        bl      tls_key                         // the key of HTTPS, which is measured next
        cbnz    x0, .Lfail
        .endif
.if ATTESTATION
        bl      attest_efi_files                // the manifest, the model, the event log
.endif
        LDG     x0, g_payload                   // a file the engine made its own image of
        cbz     x0, 85f                         // (GGUF): measured, and not needed again
        LDG     x9, g_payload_spent
        cbnz    x9, 85f
        LDG     x1, g_payload_len
        bl      efi_pages_free
        STG     xzr, g_payload
        STG     xzr, g_payload_len
85:
        ADRL    x0, s_exit_bs
        bl      efi_puts

        // ---- memory map + ExitBootServices (retry once on a stale key) ----
        mov     w27, #2
9:      mov     x9, #MMAP_BUF_SIZE
        ADRL    x0, g_mmap_size
        str     x9, [x0]
        ADRL    x1, g_mmap_buf
        add     x2, x29, #96                    // map key
        ADRL    x3, g_mmap_desc_size
        add     x4, x29, #104                   // descriptor version
        ldr     x9, [x20, #BS_GET_MMAP]
        blr     x9
        tbnz    x0, #63, .Lno_map
        LDG     x0, g_efi_image
        ldr     x1, [x29, #96]
        ldr     x9, [x20, #BS_EXIT_BS]
        blr     x9
        tbz     x0, #63, 10f
        subs    w27, w27, #1
        b.ne    9b
        b       .Lno_map
10:     mov     w0, #BOOT_EBS
        bl      boot_mark
        b       kernel_main                     // boot services are gone

.Lno_volume:
        ADRL    x0, s_err_volume
        b       .Lfail
.Lno_clock:
        ADRL    x0, s_err_clock
        b       .Lfail
.Lno_model:
        ADRL    x0, s_err_model
        b       .Lfail
.Lno_mem:
        ADRL    x0, s_err_mem
        b       .Lfail
.Lno_map:
        ADRL    x0, s_err_map
.Lfail:
        bl      efi_puts
        mov     x0, #1
        orr     x0, x0, #(1 << 63)              // EFI_LOAD_ERROR
        LEAVE   32
        .size efi_entry, . - efi_entry

// efi_read_on(x0 = file, x1 = destination, x2 = most) -> x0 = bytes read, up to the file's end or `most` of them, however
// few the firmware gives at a time; -1: a read failed
        .type   efi_read_on, %function
efi_read_on:
        ENTER   16
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        mov     x22, #0
1:      subs    x9, x21, x22
        b.eq    2f
        str     x9, [x29, #96]
        mov     x0, x19
        add     x1, x29, #96
        add     x2, x20, x22
        ldr     x9, [x19, #F_READ]
        blr     x9
        tbnz    x0, #63, 3f
        ldr     x9, [x29, #96]
        cbz     x9, 2f
        sub     x10, x21, x22
        cmp     x9, x10
        b.hi    3f
        add     x22, x22, x9
        b       1b
2:      mov     x0, x22
        b       9f
3:      mov     x0, #-1
9:      LEAVE   16
        .size   efi_read_on, . - efi_read_on

// ----------------------------------------------------------------------------
// efi_cfg(): \LLM.CFG into g_cfg, or g_cfg_err = why not. Only a file that is not there
// leaves the defaults: with one that cannot be read, or not all of it, the line that asks for a
// token could be missing without a word
// ----------------------------------------------------------------------------
        .type   efi_cfg, %function
efi_cfg:
        ENTER
        ADRL    x0, s_cfg_name
        bl      efi_open
        mov     x19, x0
        ADRL    x21, s_cfg_unread
        cbnz    x0, 1f
        LDG     x9, g_open_err
        cbz     x9, 9f
        STG     x21, g_cfg_err
        b       9f
1:      ADRL    x1, g_cfg_buf
        mov     x2, #CFG_BUF_SIZE               // one byte more than it may have
        bl      efi_read_on
        mov     x20, x0
        tbz     x0, #63, 2f
        STG     x21, g_cfg_err
        mov     x20, #0
2:      cmp     x20, #CFG_BUF_SIZE
        b.lo    3f
        ADRL    x9, s_cfg_long
        STG     x9, g_cfg_err
3:      mov     x0, x19
        ldr     x9, [x19, #F_CLOSE]
        blr     x9
.if ATTESTATION
        ADRL    x0, g_cfg_buf                   // measured as read (cfg_parse changes it)
        mov     x1, x20
        bl      attest_efi_cfg
.endif
        ADRL    x0, g_cfg_buf
        mov     x1, x20
        bl      cfg_parse
9:      LEAVE
        .size   efi_cfg, . - efi_cfg

// ----------------------------------------------------------------------------
// The platform's side of the engine's load step (ENV_READ, ENV_ALLOC,
// ENV_FREE): byte ranges of the payload file through the firmware's file
// protocol, and memory that stays the engine's after ExitBootServices
// (EfiLoaderData: the allocator of kernel.s hands out conventional memory
// only). Valid until the file is closed, i.e. during engine_load. A file
// stored in parts (parts.s) is one file here: a read may cross from one
// part to the next. Everybody but the model check reads through vf_read
// (verify.s).
//
// efi_file_read(x0 = offset, x1 = length, x2 = destination) -> 0, or -1
// ----------------------------------------------------------------------------
        .global efi_file_read, efi_load_alloc, efi_load_free, efi_cfg, g_open_err
        .type efi_file_read, %function
efi_file_read:
        ENTER   16
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        ADRL    x23, g_load
        mrs     x24, cntvct_el0
        LDG     x25, g_vf_ticks                 // the model check's time is not the read's
        LDG     x22, g_efi_model
        cbz     x22, 8f
        mov     x26, #-1                        // the part the file position is set in
1:      cbz     x20, 7f
        LDG     x10, g_part_size
        udiv    x27, x19, x10                   // the part this offset is in
        msub    x11, x27, x10, x19              // and where in it
        sub     x28, x10, x11                   // bytes to that part's end
        cmp     x27, x26
        b.eq    2f
        LDG     x9, g_part_n
        cmp     x27, x9
        b.hs    8f
        mov     x26, x27
        ADRL    x9, g_part_file
        ldr     x22, [x9, x27, lsl #3]
        mov     x0, x22
        mov     x1, x11
        ldr     x9, [x22, #F_SETPOS]
        blr     x9
        tbnz    x0, #63, 8f
2:      mov     x9, #READ_CHUNK
        cmp     x20, x9
        csel    x9, x20, x9, lo
        cmp     x28, x9
        csel    x9, x28, x9, lo
        stp     x9, x9, [x29, #96]              // (the second one stays: what it is asked for)
        mov     x0, x22
        add     x1, x29, #96
        mov     x2, x21
        ldr     x9, [x22, #F_READ]
        blr     x9
        tbnz    x0, #63, 8f
        ldr     x9, [x29, #96]
        cbz     x9, 8f                          // the file ends early
        ldr     x10, [x29, #104]
        cmp     x9, x10
        b.hi    8f                              // more than it was asked for
        mov     x0, x19                         // the model check, while the bytes are fresh
        mov     x1, x21
        mov     x2, x9
        bl      vf_feed
        cbnz    x0, 8f
        ldr     x9, [x29, #96]
        add     x19, x19, x9
        add     x21, x21, x9
        sub     x20, x20, x9
        ldr     x10, [x23, #LOAD_READ]
        add     x11, x10, x9
        str     x11, [x23, #LOAD_READ]
        eor     x10, x10, x11                   // a dot per READ_CHUNK bytes read
        lsr     x10, x10, #23
        cbz     x10, 1b
        ADRL    x0, s_dot
        bl      efi_puts
        b       1b
7:      mov     x19, #0
        b       9f
8:      mov     x19, #-1
9:      mrs     x9, cntvct_el0
        sub     x9, x9, x24
        LDG     x10, g_vf_ticks
        sub     x10, x10, x25
        sub     x9, x9, x10
        ldr     x10, [x23, #LOAD_TICKS]
        add     x10, x10, x9
        str     x10, [x23, #LOAD_TICKS]
        mov     x0, x19
        LEAVE   16
        .size efi_file_read, . - efi_file_read

.if ATTESTATION
// efi_copy_read(x0 = offset, x1 = length, x2 = destination) -> 0, or -1: the same from
// the copy in memory (g_payload)
        .type efi_copy_read, %function
efi_copy_read:
        LDG     x9, g_payload_len
        cmp     x0, x9
        b.hi    1f
        sub     x9, x9, x0
        cmp     x1, x9
        b.hi    1f
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDG     x9, g_payload
        add     x9, x9, x0
        mov     x0, x2
        mov     x2, x1
        mov     x1, x9
        bl      k_memcpy
        mov     x0, #0
        ldp     x29, x30, [sp], #16
        ret
1:      mov     x0, #-1
        ret
        .size efi_copy_read, . - efi_copy_read
.endif

// ----------------------------------------------------------------------------
// For the model check (verify.s): memory given back before ExitBootServices,
// and a small file read whole.
// efi_pages_alloc(x0 = bytes) -> memory or 0; efi_pages_free(x0 = block, x1 = bytes)
// efi_slurp(x0 = ASCII name) -> x0 = memory holding the file, x1 = bytes; x0 = 0, x1 = 0:
//   no such file; x0 = -1: unreadable, empty, or over 64 MiB
// ----------------------------------------------------------------------------
        .global efi_pages_alloc, efi_pages_free, efi_slurp, efi_puts, efi_open
        .type efi_pages_alloc, %function
efi_pages_alloc:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        add     x2, x0, #0xFFF
        lsr     x2, x2, #12
        mov     x0, #0                          // AllocateAnyPages
        mov     x1, #2                          // EfiLoaderData
        add     x3, x29, #16
        LDG     x9, g_efi_systab
        ldr     x9, [x9, #ST_BOOT]
        ldr     x9, [x9, #BS_ALLOC_PAGES]
        blr     x9
        mov     x9, x0
        ldr     x0, [x29, #16]
        tbz     x9, #63, 1f
        mov     x0, #0
1:      ldp     x29, x30, [sp], #32
        ret
        .size efi_pages_alloc, . - efi_pages_alloc

        .type efi_pages_free, %function
efi_pages_free:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        add     x1, x1, #0xFFF
        lsr     x1, x1, #12
        LDG     x9, g_efi_systab
        ldr     x9, [x9, #ST_BOOT]
        ldr     x9, [x9, #BS_FREE_PAGES]
        blr     x9
        ldp     x29, x30, [sp], #16
        ret
        .size efi_pages_free, . - efi_pages_free

        .type efi_slurp, %function
efi_slurp:
        ENTER   16
        bl      file_open
        cmp     x0, #0
        b.le    9f                              // no such file, or one that cannot be read
        mov     x19, x0
        mov     x20, x1
        cbz     x20, 7f
        mov     x9, #0x4000000
        cmp     x20, x9
        b.hi    7f
        mov     x0, x20
        bl      efi_pages_alloc
        cbz     x0, 7f
        mov     x21, x0
        mov     x0, x19
        mov     x1, x21
        mov     x2, x20
        bl      efi_read_on
        cmp     x0, x20
        b.ne    6f
        mov     x0, x19
        ldr     x9, [x19, #F_CLOSE]
        blr     x9
        mov     x0, x21
        mov     x1, x20
        b       9f
6:      mov     x0, x21
        mov     x1, x20
        bl      efi_pages_free
7:      mov     x0, x19
        ldr     x9, [x19, #F_CLOSE]
        blr     x9
        mov     x0, #-1
9:      LEAVE   16
        .size efi_slurp, . - efi_slurp

// efi_load_alloc(x0 = bytes, x1 = flags, unused) -> memory or 0. Not zeroed.
        .type efi_load_alloc, %function
efi_load_alloc:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        adds    x19, x0, #0xFFF
        lsr     x19, x19, #12                   // pages
        b.cs    3f                              // (a size close to 2^64)
        mov     x0, #0                          // AllocateAnyPages
        mov     x1, #2                          // EfiLoaderData
        mov     x2, x19
        add     x3, x29, #24
        LDG     x9, g_efi_systab
        ldr     x9, [x9, #ST_BOOT]
        ldr     x9, [x9, #BS_ALLOC_PAGES]
        blr     x9
        tbz     x0, #63, 1f
4:      ADRL    x9, g_load
        lsl     x10, x19, #12
        str     x10, [x9, #LOAD_WANT]
        mov     x0, #0
        b       2f
1:      ADRL    x9, g_load
        ldr     x10, [x9, #LOAD_MEM]
        add     x10, x10, x19, lsl #12
        str     x10, [x9, #LOAD_MEM]
        ldr     x11, [x9, #LOAD_PEAK]
        cmp     x10, x11
        csel    x11, x10, x11, hi
        str     x11, [x9, #LOAD_PEAK]
        ldr     x0, [x29, #24]
2:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
3:      mov     x19, #0xFFFFFFFFFFFFF
        b       4b
        .size   efi_load_alloc, . - efi_load_alloc

// efi_load_free(x0 = block, x1 = bytes)
        .type efi_load_free, %function
efi_load_free:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        add     x1, x1, #0xFFF
        lsr     x1, x1, #12
        ADRL    x9, g_load
        ldr     x10, [x9, #LOAD_MEM]
        sub     x10, x10, x1, lsl #12
        str     x10, [x9, #LOAD_MEM]
        LDG     x9, g_efi_systab
        ldr     x9, [x9, #ST_BOOT]
        ldr     x9, [x9, #BS_FREE_PAGES]
        blr     x9
        ldp     x29, x30, [sp], #16
        ret
        .size efi_load_free, . - efi_load_free

// ----------------------------------------------------------------------------
// efi_puts(x0 = NUL-terminated ASCII): ConOut->OutputString, "\n" as CR LF.
// ----------------------------------------------------------------------------
        .type efi_puts, %function
efi_puts:
        stp     x29, x30, [sp, #-176]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
1:      add     x9, x29, #32                    // up to 64 UTF-16 units + NUL
        mov     x10, #0
2:      ldrb    w11, [x19]
        cbz     w11, 3f
        cmp     x10, #62
        b.hs    3f
        add     x19, x19, #1
        cmp     w11, #'\n'
        b.ne    21f
        mov     w12, #'\r'
        strh    w12, [x9, x10, lsl #1]
        add     x10, x10, #1
21:     strh    w11, [x9, x10, lsl #1]
        add     x10, x10, #1
        b       2b
3:      strh    wzr, [x9, x10, lsl #1]
        cbz     x10, 4f
        LDG     x0, g_efi_systab
        ldr     x0, [x0, #ST_CONOUT]
        mov     x1, x9
        ldr     x9, [x0, #8]                    // OutputString
        blr     x9
        b       1b
4:      ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #176
        ret
        .size efi_puts, . - efi_puts

// efi_puthex(x0 = value): "0x" and the significant hex digits
efi_puthex:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        add     x9, x29, #16
        mov     w10, #'0'
        strb    w10, [x9], #1
        mov     w10, #'x'
        strb    w10, [x9], #1
        mov     w11, #60
        mov     w12, #0                         // a digit has been written
1:      lsr     x10, x0, x11
        and     w10, w10, #15
        orr     w12, w12, w10
        cbnz    w12, 2f
        cbnz    w11, 3f
2:      cmp     w10, #10
        add     w13, w10, #'0'
        add     w10, w10, #'a' - 10
        csel    w10, w13, w10, lo
        strb    w10, [x9], #1
3:      subs    w11, w11, #4
        b.pl    1b
        strb    wzr, [x9]
        add     x0, x29, #16
        bl      efi_puts
        ldp     x29, x30, [sp], #48
        ret

// efi_has(x0 = protocol GUID): print "yes" or "no" (LocateProtocol)
efi_has:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        mov     x1, #0
        add     x2, x29, #16
        LDG     x9, g_efi_systab
        ldr     x9, [x9, #ST_BOOT]
        ldr     x9, [x9, #320]                  // LocateProtocol
        blr     x9
        ADRL    x9, s_yes
        tbz     x0, #63, 1f
        ADRL    x9, s_no
1:      mov     x0, x9
        bl      efi_puts
        ldp     x29, x30, [sp], #32
        ret

// ----------------------------------------------------------------------------
// efi_open(x0 = ASCII file name in the volume root) -> x0 = file or 0; then
// g_open_err = 0: no such file, else what the firmware says is wrong with it
// ----------------------------------------------------------------------------
        .type efi_open, %function
efi_open:
        stp     x29, x30, [sp, #-304]!
        mov     x29, sp
        add     x9, x29, #32
        mov     w10, #'\\'
        strh    w10, [x9], #2
        mov     x11, #0
1:      ldrb    w10, [x0], #1
        strh    w10, [x9], #2
        cbz     w10, 2f
        add     x11, x11, #1
        cmp     x11, #120
        b.lo    1b
        strh    wzr, [x9]
2:      LDG     x0, g_efi_root
        add     x1, x29, #16
        add     x2, x29, #32
        mov     x3, #1                          // EFI_FILE_MODE_READ
        mov     x4, #0
        ldr     x9, [x0, #F_OPEN]
        blr     x9
        tbnz    x0, #63, 3f
        ldr     x0, [x29, #16]
        b       4f
3:      ldr     x9, =0x800000000000000E         // EFI_NOT_FOUND
        sub     x9, x0, x9
        STG     x9, g_open_err
        mov     x0, #0
4:      ldp     x29, x30, [sp], #304
        ret
        .size efi_open, . - efi_open

        .ltorg

        .section .rodata
        .balign 8
guid_loaded_image:
        .long   0x5B1B31A1
        .short  0x9562, 0x11D2
        .byte   0x8E, 0x3F, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B
guid_sfs:
        .long   0x964E5B22
        .short  0x6459, 0x11D2
        .byte   0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B
guid_acpi20:
        .long   0x8868E871
        .short  0xE4F1, 0x11D3
        .byte   0xBC, 0x22, 0x00, 0x80, 0xC7, 0x3C, 0x88, 0x81
guid_snp:                                       // EFI_SIMPLE_NETWORK_PROTOCOL
        .long   0xA19832B9
        .short  0xAC25, 0x11D3
        .byte   0x9A, 0x2D, 0x00, 0x90, 0x27, 0x3F, 0xC1, 0x4D
guid_tcp4_sb:                                   // EFI_TCP4_SERVICE_BINDING_PROTOCOL
        .long   0x00720665
        .short  0x67EB, 0x4A99
        .byte   0xBA, 0xF7, 0xD3, 0xC3, 0x3A, 0x1C, 0x7C, 0xC9
s_spcr:         .asciz "acpi: SPCR interface type "
s_spcr_gas:     .asciz ", address space/width/offset/access "
s_addr:         .asciz ", address "
s_mcfg:         .asciz "acpi: MCFG ecam "
s_segment:      .asciz ", segment "
s_buses:        .asciz ", buses "
s_to:           .asciz " to "
s_iort:         .asciz "acpi: IORT present\n"
.if ATTESTATION
s_tpm2:         .asciz "acpi: TPM2 start method "
s_tpm2_at:      .asciz ", control area "
s_no_copy:      .asciz "\nattest: no room to measure the model in memory first: this start gives no evidence\n"
.endif
s_fw_net:       .asciz "firmware network protocols present: SNP "
s_fw_tcp:       .asciz ", TCP4 "
s_yes:          .asciz "yes"
s_no:           .asciz "no"
s_banner:       .asciz "\nllm.asm bare metal (UEFI, AArch64)\n"
s_cfg_name:     .asciz "LLM.CFG"
s_cfg_unread:   .asciz "error: LLM.CFG cannot be read\n"
s_cfg_long:     .asciz "error: LLM.CFG has more than 4095 bytes\n"
        .if     CFG_BUF_SIZE != 4096
        .error  "s_cfg_long"
        .endif
s_loading:      .asciz "loading "
s_dot:          .asciz "."
s_no_payload:   .asciz ": not found\n"
s_nl:           .asciz "\n"
s_exit_bs:      .asciz "leaving boot services\n"
s_err_volume:   .asciz "error: cannot open the boot volume\n"
s_err_clock:    .asciz "error: the firmware has not set the clock's rate (CNTFRQ_EL0 is 0)\n"
.ifdef BM_SELFTEST
s_st_noclock:   .asciz "no_clock"
.endif
s_err_acpi:     .asciz "error: the firmware gives no ACPI tables (2.0), and this image finds the machine's console and network card by them\n"
s_err_model:    .asciz "\nerror: cannot read the payload file\n"
s_err_mem:      .asciz "\nerror: not enough memory for the payload file\n"
s_err_map:      .asciz "error: ExitBootServices failed\n"

        .bss
        .balign 16
        .global g_efi_image, g_efi_systab, g_efi_root, g_rsdp
        .global g_payload, g_payload_len, g_epoch_base, g_epoch_cnt
        .global g_mmap_buf, g_mmap_size, g_mmap_desc_size, g_cfg_buf
        .global g_load
g_efi_image:    .quad 0
g_rsdp:         .quad 0
g_payload:      .quad 0
g_payload_len:  .quad 0
g_payload_spent: .quad 0                        // 0: the engine has its own image of it
.if ATTESTATION
g_copy_first:   .quad 0                         // 1: read whole before the load step
.endif
g_load:         .skip LOAD_SIZE                 // the load step's figures (bm.inc)
g_epoch_base:   .quad 0
g_epoch_cnt:    .quad 0
g_mmap_size:    .quad 0
g_mmap_desc_size: .quad 0
g_cfg_err:      .quad 0                         // LLM.CFG was not read: why
g_open_err:     .quad 0                         // efi_open
g_cfg_buf:      .skip CFG_BUF_SIZE + 16
g_mmap_buf:     .skip MMAP_BUF_SIZE

// what says which function runs next: in front of every buffer (link.ld)
        .section .bss.front, "aw", %nobits
        .balign 64
g_efi_systab:   .quad 0
g_efi_root:     .quad 0
g_efi_model:    .quad 0                         // payload file, while it is open
