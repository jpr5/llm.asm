// ============================================================================
// verify.s -- the model check: the payload file against its check file.
//
// The check file (MODEL.CRC beside MODEL.BIN: the model's name with the
// extension replaced) holds one CRC32C per block of the payload file; its
// format is server/internal/modelcrc's. What the engine asks for goes through
// vf_read: the firmware reads whole blocks, vf_feed compares each right after
// the Read call, and only then the engine gets it. The bytes that it keeps are
// the ones that were compared, also where it reads a place twice; a block that
// it wants a part of is read into a block of our own, which the next read may
// go on from. Blocks that nobody asked for are read after the load step
// (vf_end), so that all of the file has been compared. A mismatch stops the
// boot like any other load error, naming the file and the offset.
//
// A model stored in parts (parts.s: MODEL.BIN, MODEL.BIN.2 ..) is one file
// here: the check file holds the length of a part and covers all of them,
// and vf_begin opens them. Without its check file a model in parts does not
// start, since nothing else says how many parts there are; with verify=0
// the parts' number and lengths are still compared with the check file's.
//
//   vf_begin(x0 = payload bytes, x1 = plat_env)  before the load step; sets
//                                   ENV_FILE_SIZE for a file in parts
//   vf_absent(x0 = plat_env)        no payload file: -1 if a later part is there
//   vf_read(x0 = file offset, x1 = length, x2 = destination)  the engine's reads
//   vf_feed(x0 = file offset, x1 = bytes, x2 = length)  efi_file_read
//   vf_end(x0 = plat_env)                        after it, file still open
//   vf_json / vf_print                           /v1/internal/boot, console
//
// No check file: the boot goes on, and the model is reported "unverified".
// verify=0 in LLM.CFG: no check at all ("off"). CRC32C finds accidental
// damage (a cut-short copy, zeroed or flipped bytes); signatures and the
// sha256 pins are what stand against a deliberate change.
//
// CRC32C with the CRC32 instructions (ARMv8.1 and later), three streams at
// once where the CPU has PMULL to join them (ID_AA64ISAR0_EL1), one stream
// otherwise. Nothing here runs after the load step: inference is untouched.
// ============================================================================

        .arch   armv8.2-a+crc+aes
        .include "bm.inc"

        .equ    VF_NONE,        0               // no payload file
        .equ    VF_OFF,         1               // verify=0
        .equ    VF_UNVERIFIED,  2               // no check file (or no CRC32 instructions)
                                                // 3 VF_ON (bm.inc): checking; after vf_end: verified
        .equ    VF_FAILED,      4

        .equ    HDR,            32              // check file header
        .equ    MAGIC,          0x43524354      // "TCRC"
        .equ    MIN_SHIFT,      12              // blocks of 4 KiB ..
        .equ    MAX_SHIFT,      23              //   .. 8 MiB
        .equ    H_PART,         24              // u32: bytes of a part, 0 for one file
        .equ    ST_DONE,        63              // block state: bit 63 checked, bits 32..55 bytes
                                                // hashed so far, bits 0..31 the running CRC
        .equ    STREAM,         1024            // three-stream CRC: bytes per stream and step
        // g_vf
        .equ    VF_ST,          0               // block states (8 bytes each)
        .equ    VF_SHIFT,       8               //   (ldp pairs: keep these in order)
        .equ    VF_SIZE,        16              // payload bytes
        .equ    VF_TAB,         24              // the check file's CRC table
        .equ    VF_BUF,         32              // the check file in memory, and its length
        .equ    VF_BUFLEN,      40
        .equ    VF_NBLK,        48
        .equ    VF_STLEN,       56
        .equ    VF_BAD,         64              // offset of the block that did not match
        .equ    VF_REREAD,      72
        .equ    VF_HOLD,        80              // vf_read: memory for one block,
        .equ    VF_HELD,        88              //   the first byte of the block in it, or -1
        .equ    VF_END,         96
        .equ    VF_NAME_MAX,    128
        .equ    VF_MSG_MAX,     320

        .text
        .global vf_begin, vf_again, vf_read, vf_feed, vf_end, vf_failed, vf_json, vf_print, g_vf_state, g_vf_ticks, g_vf_check
        .global vf_absent, msg_reset, msg_cat, msg_dec, msg_model, g_vf_msg, g_vf_cname     // parts.s

// ----------------------------------------------------------------------------
// crc_upd(w0 = crc, x1 = bytes, x2 = length) -> w0: the CRC32 instruction's
// value (no inversions). Clobbers x0-x9, v0-v3.
// ----------------------------------------------------------------------------
        .type crc_upd, %function
crc_upd:
        LDG     x8, g_vf_pmull
        cbz     x8, 4f
        mov     x8, #3 * STREAM
1:      cmp     x2, x8
        b.lo    4f
        mov     w3, #0
        mov     w4, #0
        mov     x5, #STREAM / 8
2:      ldr     x6, [x1, #STREAM]
        ldr     x7, [x1, #2 * STREAM]
        crc32cx w3, w3, x6
        ldr     x6, [x1], #8
        crc32cx w4, w4, x7
        crc32cx w0, w0, x6
        subs    x5, x5, #1
        b.ne    2b
        add     x1, x1, #2 * STREAM
        // first stream moved 2*STREAM bytes on, the second STREAM: crc * x^(8n-33), then
        // the CRC instruction over the 64-bit product reduces it (crc << 8n mod P)
        mov     w0, w0
        fmov    d0, x0
        ADRL    x9, k_2s
        ldr     d1, [x9]
        pmull   v0.1q, v0.1d, v1.1d
        mov     w3, w3
        fmov    d2, x3
        ldr     d3, [x9, #8]
        pmull   v2.1q, v2.1d, v3.1d
        eor     v0.16b, v0.16b, v2.16b
        fmov    x6, d0
        crc32cx w0, wzr, x6
        eor     w0, w0, w4
        sub     x2, x2, x8
        b       1b
4:      cmp     x2, #32
        b.lo    6f
5:      ldp     x6, x7, [x1], #16
        crc32cx w0, w0, x6
        crc32cx w0, w0, x7
        ldp     x6, x7, [x1], #16
        crc32cx w0, w0, x6
        crc32cx w0, w0, x7
        sub     x2, x2, #32
        cmp     x2, #32
        b.hs    5b
6:      cmp     x2, #8
        b.lo    7f
        ldr     x6, [x1], #8
        crc32cx w0, w0, x6
        sub     x2, x2, #8
        b       6b
7:      cbz     x2, 8f
        ldrb    w6, [x1], #1
        crc32cb w0, w0, w6
        sub     x2, x2, #1
        b       7b
8:      ret
        .size crc_upd, . - crc_upd

// ----------------------------------------------------------------------------
// vf_feed(x0 = file offset, x1 = bytes just read, x2 = length) -> x0 = 0, or
// -1: a block does not match (g_vf_bad = its offset, g_vf_state = VF_FAILED)
// ----------------------------------------------------------------------------
        .type vf_feed, %function
vf_feed:
        LDG     x9, g_vf_state
        cmp     x9, #VF_ON
        b.eq    1f
        mov     x0, #0
        ret
1:      ENTER   16
        mrs     x27, cntvct_el0
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        ADRL    x22, g_vf
        ldp     x23, x24, [x22, #VF_ST]         // block states, block shift
        ldp     x25, x26, [x22, #VF_SIZE]       // file bytes, CRC table
.Lfd_loop:
        cbz     x21, .Lfd_ok
        lsr     x28, x19, x24                   // block
        lsl     x10, x28, x24                   // its first byte
        cmp     x10, x25
        b.hs    .Lfd_ok                         // past the end: not ours to judge
        sub     x11, x19, x10                   // offset in the block
        mov     x12, #1
        lsl     x12, x12, x24
        sub     x13, x25, x10
        cmp     x13, x12
        csel    x13, x13, x12, lo               // block length
        sub     x14, x13, x11
        cmp     x14, x21
        csel    x14, x14, x21, lo               // this piece
        str     x14, [x29, #96]
        ldr     x15, [x23, x28, lsl #3]
        tbnz    x15, #ST_DONE, .Lfd_next
        ubfx    x16, x15, #32, #24              // bytes hashed in order
        cmp     x11, x16
        b.hi    .Lfd_bad                        // (cannot be: a gap before this piece)
        add     x17, x11, x14
        cmp     x17, x16
        b.ls    .Lfd_next                       // all of it hashed before
        str     x17, [x29, #104]
        mov     w0, w15
        add     x1, x20, x16
        sub     x1, x1, x11
        sub     x2, x17, x16
        bl      crc_upd
        ldr     x17, [x29, #104]
        lsl     x10, x28, x24
        mov     x12, #1
        lsl     x12, x12, x24
        sub     x13, x25, x10
        cmp     x13, x12
        csel    x13, x13, x12, lo
        cmp     x17, x13
        b.lo    2f
        mvn     w0, w0                          // block complete: its CRC32C
        ldr     w9, [x26, x28, lsl #2]
        cmp     w0, w9
        b.ne    .Lfd_bad
        mov     x15, #1 << ST_DONE
        b       3f
2:      mov     w15, w0
        orr     x15, x15, x17, lsl #32
3:      str     x15, [x23, x28, lsl #3]
        b       .Lfd_next
.Lfd_next:
        ldr     x14, [x29, #96]
        add     x19, x19, x14
        add     x20, x20, x14
        sub     x21, x21, x14
        b       .Lfd_loop
.Lfd_bad:
        lsl     x10, x28, x24
        str     x10, [x22, #VF_BAD]
        mov     x9, #VF_FAILED
        STG     x9, g_vf_state
        mov     x19, #-1
        b       .Lfd_out
.Lfd_ok:
        mov     x19, #0
.Lfd_out:
        mrs     x9, cntvct_el0
        sub     x9, x9, x27
        LDG     x10, g_vf_ticks
        add     x10, x10, x9
        STG     x10, g_vf_ticks
        mov     x0, x19
        LEAVE   16
        .size vf_feed, . - vf_feed

// vf_again(): every block: nothing hashed, CRC ~0. The file is about to be read, for
// the first time or again (efi.s). Clobbers x9-x12
vf_again:
        LDG     x9, g_vf_state
        cmp     x9, #VF_ON
        b.ne    2f
        ADRL    x12, g_vf
        ldr     x9, [x12, #VF_ST]
        ldr     x10, [x12, #VF_NBLK]
        mov     x11, #-1
        str     x11, [x12, #VF_HELD]
        mov     x11, #0xFFFFFFFF
1:      cbz     x10, 2f
        str     x11, [x9], #8
        sub     x10, x10, #1
        b       1b
2:      ret

// ----------------------------------------------------------------------------
// vf_read(x0 = file offset, x1 = length, x2 = destination) -> x0 = 0, or -1:
// efi_file_read for everybody but the check itself. While a check file is at
// hand every byte that comes back has been compared in this reading
// ----------------------------------------------------------------------------
        .type vf_read, %function
vf_read:
        LDG     x9, g_vf_state
        cmp     x9, #VF_ON
        b.eq    1f
        cmp     x9, #VF_FAILED
        b.eq    10f
        b       efi_file_read
10:     mov     x0, #-1                         // nothing more of a file that did not match
        ret
1:      ENTER
        mov     x19, x0
        mov     x20, x1                         // left
        mov     x21, x2
        ADRL    x22, g_vf
        ldp     x23, x24, [x22, #VF_ST]         // block states, block shift
        ldr     x25, [x22, #VF_SIZE]
        mov     x9, #1
        lsl     x26, x9, x24                    // bytes of a block
2:      cbz     x20, 8f
        subs    x27, x25, x19                   // bytes to the file's end
        b.ls    9f
        sub     x9, x26, #1
        ands    x10, x19, x9                    // where in its block
        b.ne    4f
        cmp     x20, x27                        // all the rest of the file, or as many whole blocks
        b.hi    9f
        mov     x28, x20
        b.eq    3f
        bics    x28, x20, x9
        b.eq    4f
3:      mov     x0, x19
        mov     x1, x28
        bl      vf_fresh
        mov     x0, x19
        mov     x1, x28
        mov     x2, x21
        bl      efi_file_read
        cbnz    x0, 9f
        b       7f
4:      sub     x28, x19, x10                   // a block of our own, unless it is there from the last time
        ldr     x9, [x22, #VF_HELD]
        cmp     x9, x28
        b.eq    5f
        mov     x9, #-1
        str     x9, [x22, #VF_HELD]
        mov     x0, x28
        sub     x1, x25, x28
        cmp     x1, x26
        csel    x1, x1, x26, lo                 // its bytes
        mov     x27, x1
        bl      vf_fresh
        mov     x0, x28
        mov     x1, x27
        ldr     x2, [x22, #VF_HOLD]
        bl      efi_file_read
        cbnz    x0, 9f
        str     x28, [x22, #VF_HELD]
5:      sub     x9, x25, x28
        cmp     x9, x26
        csel    x9, x9, x26, lo
        sub     x10, x19, x28
        sub     x9, x9, x10                     // bytes of the block from here on
        ldr     x1, [x22, #VF_HOLD]
        add     x1, x1, x10
        cmp     x9, x20
        csel    x28, x9, x20, lo
        mov     x0, x21
        mov     x2, x28
        bl      k_memcpy
7:      add     x19, x19, x28
        add     x21, x21, x28
        sub     x20, x20, x28
        b       2b
8:      mov     x0, #0
        LEAVE
9:      mov     x0, #-1
        LEAVE
        .size vf_read, . - vf_read

// vf_fresh(x0 = a block's first byte, x1 = bytes), of vf_read (x23, x24, x26): these
// blocks are about to be read: nothing hashed, CRC ~0. Clobbers x0, x1, x9
vf_fresh:
        lsr     x0, x0, x24
        add     x0, x23, x0, lsl #3
        add     x1, x1, x26
        sub     x1, x1, #1
        lsr     x1, x1, x24
        mov     x9, #0xFFFFFFFF
1:      cbz     x1, 2f
        str     x9, [x0], #8
        sub     x1, x1, #1
        b       1b
2:      ret

// vf_failed() -> x0 = 1 if a block did not match
vf_failed:
        LDG     x9, g_vf_state
        cmp     x9, #VF_FAILED
        cset    x0, eq
        ret

// ----------------------------------------------------------------------------
// vf_begin(x0 = payload bytes, x1 = plat_env) -> x0 = 0, or -1 with
// ENV_ERRMSG set: the check file is damaged or belongs to another file.
// Prints one line on the firmware console.
// ----------------------------------------------------------------------------
        .type vf_begin, %function
vf_begin:
        ENTER
        mov     x19, x0
        mov     x20, x1
        ADRL    x22, g_vf
        str     x19, [x22, #VF_SIZE]
        bl      vf_names
        ADRL    x9, g_cfg
        ldr     x0, [x9, #CFG_VERIFY]
        cbz     x0, 1f
        ADRL    x1, s_off
        bl      k_streq
        cbz     x0, 1f
        mov     x9, #VF_OFF
        STG     x9, g_vf_state
        ADRL    x0, s_is_off
        bl      efi_puts
        b       .Lvb_unchecked
1:      mrs     x9, id_aa64isar0_el1
        ubfx    x10, x9, #16, #4                // CRC32
        ubfx    x11, x9, #4, #4                 // AES: 2 = with PMULL
        cmp     x11, #2
        cset    x11, hs
        STG     x11, g_vf_pmull
        cbnz    x10, 2f
        mov     x9, #VF_UNVERIFIED
        STG     x9, g_vf_state
        ADRL    x0, s_no_insn
        bl      efi_puts
        b       .Lvb_unchecked
2:      ADRL    x0, g_vf_cname
        bl      efi_slurp
        cbnz    x0, 3f
        mov     x0, #2                          // no check file: no model in parts
        bl      parts_extra
        cbnz    x0, .Lvb_no_crc
        mov     x9, #VF_UNVERIFIED              // and boot, unverified
        STG     x9, g_vf_state
        ADRL    x0, s_nl
        bl      efi_puts
        ADRL    x0, s_mc
        bl      efi_puts
        ADRL    x0, s_no
        bl      efi_puts
        ADRL    x0, g_vf_cname
        bl      efi_puts
        ADRL    x0, s_unverified
        bl      efi_puts
        b       .Lvb_ok
3:      cmn     x0, #1
        b.eq    .Lvb_unreadable
        mov     x23, x0                         // check file
        mov     x24, x1
        stp     x23, x24, [x22, #VF_BUF]
        cmp     x24, #HDR + 4
        b.lo    .Lvb_damaged
        sub     x0, x24, #HDR                   // states: 8 bytes per 4-byte entry
        lsl     x0, x0, #1
        str     x0, [x22, #VF_STLEN]
        bl      efi_pages_alloc
        cbz     x0, .Lvb_nomem
        str     x0, [x22, #VF_ST]
        // header: magic, version, block size, count, length, the table's own CRC
        ldp     w9, w10, [x23]
        movz    w11, #(MAGIC & 0xFFFF)
        movk    w11, #(MAGIC >> 16), lsl #16
        cmp     w9, w11
        b.ne    .Lvb_damaged
        cmp     w10, #1
        b.ne    .Lvb_damaged
        ldr     x25, [x23, #8]                  // its file size
        ldr     w9, [x23, #16]                  // block size
        sub     w10, w9, #1
        tst     w9, w10
        b.ne    .Lvb_damaged
        clz     w10, w9
        mov     w11, #31
        sub     w10, w11, w10                   // log2
        cmp     w10, #MIN_SHIFT
        b.lo    .Lvb_damaged
        cmp     w10, #MAX_SHIFT
        b.hi    .Lvb_damaged
        str     x10, [x22, #VF_SHIFT]
        ldr     w11, [x23, #20]                 // blocks
        add     x12, x25, x9
        sub     x12, x12, #1
        lsr     x12, x12, x10
        cmp     x12, x11
        b.ne    .Lvb_damaged
        add     x12, x11, x11
        add     x12, x12, x12
        add     x12, x12, #HDR
        cmp     x12, x24
        b.ne    .Lvb_damaged
        str     x11, [x22, #VF_NBLK]
        mov     w0, #-1
        mov     x1, x23
        mov     x2, #28
        bl      crc_upd
        add     x1, x23, #HDR
        sub     x2, x24, #HDR
        bl      crc_upd
        mvn     w0, w0
        ldr     w9, [x23, #28]
        cmp     w0, w9
        b.ne    .Lvb_damaged
        STG     w0, g_vf_check
        ldr     w1, [x23, #H_PART]
        cbz     w1, 6f
        ldr     w9, [x23, #16]                  // parts: whole blocks, two or more of them
        sub     w9, w9, #1
        tst     w1, w9
        b.ne    .Lvb_damaged
        bl      vf_parts
        cmp     x0, #1
        b.eq    .Lvb_damaged
        tbnz    x0, #63, .Lvb_fail
        b       7f
6:      mov     x0, #2                          // one file: no second part
        bl      parts_extra
        cbnz    x0, .Lvb_extra
        cmp     x25, x19
        b.ne    .Lvb_other
7:      mov     x9, #1
        ldr     x10, [x22, #VF_SHIFT]
        lsl     x0, x9, x10
        bl      efi_pages_alloc                 // a block of our own (vf_read)
        cbz     x0, .Lvb_nomem
        str     x0, [x22, #VF_HOLD]
        add     x9, x23, #HDR
        str     x9, [x22, #VF_TAB]
        mov     x9, #VF_ON
        STG     x9, g_vf_state
        bl      vf_again
.Lvb_ok:
        mov     x0, #0
        LEAVE
        // the contents are not checked (verify=0, or no CRC32 instructions), but a
        // model in parts is still all there: numbers and lengths as in the check
        // file. Anything else about the check file is left alone, as for one file.
.Lvb_unchecked:
        ADRL    x0, g_vf_cname
        bl      efi_slurp
        mov     x23, x0
        cbz     x0, 8f
        cmn     x0, #1
        b.eq    8f
        stp     x0, x1, [x22, #VF_BUF]
        cmp     x1, #HDR + 4
        b.lo    8f
        ldp     w9, w10, [x23]
        movz    w11, #(MAGIC & 0xFFFF)
        movk    w11, #(MAGIC >> 16), lsl #16
        cmp     w9, w11
        ccmp    w10, #1, #0, eq
        b.ne    8f
        ldr     x25, [x23, #8]
        ldr     w1, [x23, #H_PART]
        cbz     w1, 8f
        bl      vf_parts
        tbnz    x0, #63, .Lvb_fail
        cbnz    x0, 8f
        bl      vf_release
        b       .Lvb_ok
8:      mov     x0, #2
        bl      parts_extra
        cbnz    x0, 9f
        bl      vf_release
        b       .Lvb_ok
9:      cbz     x23, .Lvb_no_crc
.Lvb_extra:                                     // "MODEL.BIN.2 is there, but MODEL.CRC expects MODEL.BIN as one file"
        bl      msg_second
        ADRL    x0, s_there
        bl      msg_cat
        ADRL    x0, g_vf_cname
        bl      msg_cat
        ADRL    x0, s_expects
        bl      msg_cat
        bl      msg_model
        ADRL    x0, s_one
        bl      msg_cat
        b       .Lvb_fail
.Lvb_no_crc:                                    // "MODEL.BIN.2 is there, but no MODEL.CRC: ..."
        bl      msg_second
        ADRL    x0, s_there_no
        bl      msg_cat
        ADRL    x0, g_vf_cname
        bl      msg_cat
        ADRL    x0, s_needs
        bl      msg_cat
        b       .Lvb_fail
.Lvb_unreadable:
        bl      msg_reset
        ADRL    x0, s_err_read
        bl      msg_cat
        ADRL    x0, g_vf_cname
        bl      msg_cat
        ADRL    x0, s_nl
        bl      msg_cat
        b       .Lvb_fail
.Lvb_nomem:
        bl      msg_reset
        ADRL    x0, s_err_mem
        bl      msg_cat
        b       .Lvb_fail
.Lvb_damaged:
        bl      msg_reset
        ADRL    x0, s_err
        bl      msg_cat
        ADRL    x0, g_vf_cname
        bl      msg_cat
        ADRL    x0, s_damaged
        bl      msg_cat
        b       .Lvb_fail
.Lvb_other:                                     // "MODEL.BIN has N bytes, MODEL.CRC expects M ..."
        bl      msg_reset
        ADRL    x0, s_err
        bl      msg_cat
        bl      msg_model
        ADRL    x0, s_has
        bl      msg_cat
        mov     x0, x19
        bl      msg_dec
        ADRL    x0, s_bytes_c
        bl      msg_cat
        ADRL    x0, g_vf_cname
        bl      msg_cat
        ADRL    x0, s_expects
        bl      msg_cat
        mov     x0, x25
        bl      msg_dec
        ADRL    x0, s_other1
        bl      msg_cat
        ADRL    x0, g_vf_cname
        bl      msg_cat
        ADRL    x0, s_other2
        bl      msg_cat
.Lvb_fail:
        bl      vf_release
        mov     x9, #VF_FAILED
        STG     x9, g_vf_state
        ADRL    x9, g_vf_msg
        str     x9, [x20, #ENV_ERRMSG]
        mov     x0, #-1
        LEAVE
        .size vf_begin, . - vf_begin

// vf_parts(x1 = bytes of a part), of vf_begin (x19, x20, x25): open the parts
// of a file of x25 bytes -> x0 = 0, x19 and the sizes above it set; -1 with the
// message in g_vf_msg; 1: no such number of parts
vf_parts:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x0, #1
        cmp     x25, x1
        b.ls    9f
        mov     x9, #PARTS_MAX
        mul     x9, x9, x1
        cmp     x25, x9
        b.hi    9f
        mov     x0, x25
        mov     x2, x19
        bl      parts_open
        cbnz    x0, 9f
        mov     x19, x25
        ADRL    x9, g_vf
        str     x19, [x9, #VF_SIZE]
        str     x19, [x20, #ENV_FILE_SIZE]
        ADRL    x9, g_load
        str     x19, [x9, #LOAD_FILE]
9:      ldp     x29, x30, [sp], #16
        ret

// msg_second(): "error: " and the second part's name
msg_second:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      msg_reset
        ADRL    x0, s_err
        bl      msg_cat
        mov     x0, #2
        bl      part_name
        bl      msg_cat
        ldp     x29, x30, [sp], #16
        ret

// vf_absent(x0 = plat_env): there is no payload file -> x0 = 0, or -1 with
// ENV_ERRMSG set: its second part is there
        .type vf_absent, %function
vf_absent:
        ENTER
        mov     x20, x0
        mov     x0, #2
        bl      parts_extra
        cbz     x0, 9f
        bl      msg_reset                       // "MODEL.BIN is missing, but MODEL.BIN.2 is there"
        ADRL    x0, s_err
        bl      msg_cat
        bl      msg_model
        ADRL    x0, s_missing_but
        bl      msg_cat
        mov     x0, #2
        bl      part_name
        bl      msg_cat
        ADRL    x0, s_there_nl
        bl      msg_cat
        mov     x9, #VF_FAILED
        STG     x9, g_vf_state
        ADRL    x9, g_vf_msg
        str     x9, [x20, #ENV_ERRMSG]
        mov     x0, #-1
9:      LEAVE
        .size vf_absent, . - vf_absent

// ----------------------------------------------------------------------------
// vf_end(x0 = plat_env) -> x0 = 0, or -1 with ENV_ERRMSG set. After the load
// step, with the payload file still open: blocks that nobody has asked for
// are read and checked. Also the place a mismatch found during the load step
// is turned into its message.
// ----------------------------------------------------------------------------
        .type vf_end, %function
vf_end:
        ENTER
        mov     x20, x0
        LDG     x9, g_vf_state
        cmp     x9, #VF_FAILED
        b.eq    .Lve_mismatch
        cmp     x9, #VF_ON
        b.ne    .Lve_ret0
        ADRL    x22, g_vf
        mrs     x27, cntvct_el0
        LDG     x26, g_vf_ticks                 // hashing so far; the re-read is timed whole
        ADRL    x21, g_load
        ldp     x24, x25, [x21, #LOAD_READ]     // LOAD_READ, LOAD_TICKS: the engine's reads only
        mov     x9, #-1
        str     x9, [x22, #VF_HELD]
        mov     x19, #0                         // next block to look at
1:      mov     x0, x19
        bl      vf_pending
        tbnz    x0, #63, 2f
        add     x19, x0, #1
        mov     x0, x1
        mov     x1, x2
        ldr     x2, [x22, #VF_HOLD]
        bl      vf_read
        cbnz    x0, 3f
        b       1b
3:      bl      vf_failed
        cbnz    x0, .Lve_mismatch
        bl      msg_reset                       // the firmware read failed
        ADRL    x0, s_err_read
        bl      msg_cat
        bl      msg_model
        ADRL    x0, s_nl
        bl      msg_cat
        b       .Lve_fail
2:      ldp     x9, x10, [x21, #LOAD_READ]
        sub     x9, x9, x24
        str     x9, [x22, #VF_REREAD]
        stp     x24, x25, [x21, #LOAD_READ]
        mrs     x9, cntvct_el0
        sub     x9, x9, x27
        add     x9, x9, x26
        STG     x9, g_vf_ticks
        bl      vf_release
        ADRL    x0, s_mc
        bl      efi_puts
        ADRL    x0, s_verified
        bl      efi_puts
        ADRL    x0, g_vf_cname
        bl      efi_puts
        bl      msg_reset
        ADRL    x0, s_comma
        bl      msg_cat
        bl      vf_ms
        bl      msg_dec
        ADRL    x0, s_ms_nl
        bl      msg_cat
        ADRL    x0, g_vf_msg
        bl      efi_puts
.Lve_ret0:
        mov     x0, #0
        LEAVE
.Lve_mismatch:
        bl      vf_mismatch_msg
.Lve_fail:
        bl      vf_release
        mov     x9, #VF_FAILED
        STG     x9, g_vf_state
        ADRL    x9, g_vf_msg
        str     x9, [x20, #ENV_ERRMSG]
        mov     x0, #-1
        LEAVE
        .size vf_end, . - vf_end

// vf_mismatch_msg(): "error: MODEL.BIN is damaged: the block at offset N does not match MODEL.CRC\n";
// of a model in parts the part, and N in the whole model: "error: MODEL.BIN.2 is damaged or not in
// its place: the block at offset N of the model does not match MODEL.CRC\n"
vf_mismatch_msg:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      msg_reset
        ADRL    x0, s_err
        bl      msg_cat
        LDG     x9, g_part_n
        cmp     x9, #1
        b.hi    1f
        bl      msg_model
        ADRL    x0, s_bad1
        bl      msg_cat
        ADRL    x9, g_vf
        ldr     x0, [x9, #VF_BAD]
        bl      msg_dec
        b       2f
1:      ADRL    x9, g_vf
        ldr     x0, [x9, #VF_BAD]
        LDG     x9, g_part_size
        udiv    x0, x0, x9
        add     x0, x0, #1
        bl      part_name
        bl      msg_cat
        ADRL    x0, s_bad3
        bl      msg_cat
        ADRL    x9, g_vf
        ldr     x0, [x9, #VF_BAD]
        bl      msg_dec
        ADRL    x0, s_bad4
        bl      msg_cat
2:      ADRL    x0, s_bad2
        bl      msg_cat
        ADRL    x0, g_vf_cname
        bl      msg_cat
        ADRL    x0, s_nl
        bl      msg_cat
        ldp     x29, x30, [sp], #16
        ret

// vf_pending(x0 = first block to look at) -> x0 = the next block not yet
// checked (or -1), x1 = file offset and x2 = length to read for it
vf_pending:
        ADRL    x9, g_vf
        ldp     x10, x11, [x9, #VF_ST]          // states, shift
        ldr     x12, [x9, #VF_NBLK]
        ldr     x13, [x9, #VF_SIZE]
1:      cmp     x0, x12
        b.hs    9f
        ldr     x14, [x10, x0, lsl #3]
        tbz     x14, #ST_DONE, 2f
        add     x0, x0, #1
        b       1b
2:      lsl     x1, x0, x11                     // block start
        mov     x15, #1
        lsl     x15, x15, x11
        sub     x16, x13, x1
        cmp     x16, x15
        csel    x2, x16, x15, lo                // block length
        ret
9:      mov     x0, #-1
        ret

// vf_release(): give the check file, the block states and our own block back
vf_release:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        ADRL    x19, g_vf
        ldp     x0, x1, [x19, #VF_BUF]
        stp     xzr, xzr, [x19, #VF_BUF]
        cbz     x0, 1f
        bl      efi_pages_free
1:      ldr     x0, [x19, #VF_ST]
        ldr     x1, [x19, #VF_STLEN]
        str     xzr, [x19, #VF_ST]
        cbz     x0, 2f
        bl      efi_pages_free
2:      ldr     x0, [x19, #VF_HOLD]
        mov     x9, #1
        ldr     x10, [x19, #VF_SHIFT]
        lsl     x1, x9, x10
        str     xzr, [x19, #VF_HOLD]
        cbz     x0, 3f
        bl      efi_pages_free
3:      ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret

// vf_names(): g_vf_cname = the model's name with its extension replaced by
// .CRC (MODEL.BIN -> MODEL.CRC; a name without one gets .CRC appended)
vf_names:
        ADRL    x9, g_cfg
        ldr     x9, [x9, #CFG_MODEL]
        ADRL    x10, g_vf_cname
        mov     x11, #0                         // length
        mov     x12, #-1                        // last '.' after the last '\' or '/'
1:      ldrb    w13, [x9, x11]
        cbz     w13, 3f
        cmp     x11, #VF_NAME_MAX - 5
        b.hs    3f
        strb    w13, [x10, x11]
        cmp     w13, #'.'
        csel    x12, x11, x12, eq
        cmp     w13, #'\\'
        b.eq    2f
        cmp     w13, #'/'
        b.ne    21f
2:      mov     x12, #-1
21:     add     x11, x11, #1
        b       1b
3:      tbnz    x12, #63, 4f
        mov     x11, x12
4:      ADRL    x13, s_dotcrc
5:      ldrb    w14, [x13], #1
        strb    w14, [x10, x11]
        add     x11, x11, #1
        cbnz    w14, 5b
        ret

// vf_ms() -> x0 = milliseconds of the check (hashing, and the re-read)
vf_ms:
        LDG     x0, g_vf_ticks
        mov     x10, #1000
        mul     x0, x0, x10
        mrs     x10, cntfrq_el0
        udiv    x0, x0, x10
        ret

// ---- the message buffer, g_vf_msg ----
msg_reset:
        ADRL    x9, g_vf_mlen
        str     xzr, [x9]
        ADRL    x9, g_vf_msg
        strb    wzr, [x9]
        ret

// msg_cat(x0 = string). Clobbers x9-x12.
msg_cat:
        ADRL    x9, g_vf_mlen
        ldr     x10, [x9]
        ADRL    x11, g_vf_msg
1:      ldrb    w12, [x0], #1
        cbz     w12, 2f
        cmp     x10, #VF_MSG_MAX - 1
        b.hs    2f
        strb    w12, [x11, x10]
        add     x10, x10, #1
        b       1b
2:      strb    wzr, [x11, x10]
        str     x10, [x9]
        ret

// msg_model(): the payload file's name
msg_model:
        ADRL    x0, g_cfg
        ldr     x0, [x0, #CFG_MODEL]
        b       msg_cat

// msg_dec(x0 = value): decimal
msg_dec:
        sub     sp, sp, #32
        add     x9, sp, #31
        strb    wzr, [x9]
        mov     x10, #10
1:      udiv    x11, x0, x10
        msub    x12, x11, x10, x0
        add     w12, w12, #'0'
        strb    w12, [x9, #-1]!
        mov     x0, x11
        cbnz    x0, 1b
        mov     x0, x9
        stp     x29, x30, [sp, #-16]!
        bl      msg_cat
        ldp     x29, x30, [sp], #16
        add     sp, sp, #32
        ret

// ----------------------------------------------------------------------------
// vf_json(): ,"model_check":"..","model_check_ms":N,"model_check_reread_bytes":N
// and ,"model_parts":N for a model stored in parts
// (ob_* of http.s). vf_print(): the console line of boot_print.
// ----------------------------------------------------------------------------
vf_state_name:
        LDG     x9, g_vf_state
        ADRL    x10, vf_names_tab
        ldr     x0, [x10, x9, lsl #3]
        ret

        .type vf_json, %function
vf_json:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ADRL    x0, s_j_mc
        bl      ob_s
        bl      vf_state_name
        bl      ob_s
        ADRL    x0, s_j_ms
        bl      ob_s
        bl      vf_ms
        bl      ob_u
        ADRL    x0, s_j_reread
        bl      ob_s
        ADRL    x9, g_vf
        ldr     x0, [x9, #VF_REREAD]
        bl      ob_u
        LDG     x9, g_part_n
        cmp     x9, #1
        b.ls    1f
        ADRL    x0, s_j_parts
        bl      ob_s
        LDG     x0, g_part_n
        bl      ob_u
1:      ldp     x29, x30, [sp], #16
        ret
        .size vf_json, . - vf_json

        .type vf_print, %function
vf_print:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        KPUTS   "model check: "
        bl      vf_state_name
        bl      kputs
        LDG     x9, g_vf_state
        cmp     x9, #VF_ON
        b.ne    1f
        KPUTS   ", "
        bl      vf_ms
        bl      kputu
        KPUTS   " ms, "
        ADRL    x9, g_vf
        ldr     x0, [x9, #VF_REREAD]
        bl      kputu
        KPUTS   " bytes read again"
1:      KPUTS   "\n"
        ldp     x29, x30, [sp], #16
        ret
        .size vf_print, . - vf_print

        .section .rodata
        .balign 8
k_2s:   .quad   0xa51b6135                      // x^(8*2*STREAM-33) mod P (reflected)
k_1s:   .quad   0x170076fa                      // x^(8*STREAM-33) mod P
s_off:          .asciz "0"
s_dotcrc:       .asciz ".CRC"
s_nl:           .asciz "\n"
s_mc:           .asciz "model check: "
s_is_off:       .asciz "\nmodel check: off (verify=0)\n"
s_no_insn:      .asciz "\nmodel check: no CRC32 instructions on this CPU, the model is not verified\n"
s_no:           .asciz "no "
s_unverified:   .asciz ", the model is not verified\n"
s_verified:     .asciz "verified against "
s_comma:        .asciz ", "
s_ms_nl:        .asciz " ms\n"
s_err:          .asciz "error: "
s_err_read:     .asciz "error: cannot read "
s_err_mem:      .asciz "error: not enough memory for the model check\n"
s_damaged:      .asciz " is damaged (not a model check file, or cut short)\n"
s_has:          .asciz " has "
s_bytes_c:      .asciz " bytes, "
s_expects:      .asciz " expects "
s_other1:       .asciz ": the file is cut short, or "
s_other2:       .asciz " belongs to another model file\n"
s_bad1:         .asciz " is damaged: the block at offset "
s_bad2:         .asciz " does not match "
s_bad3:         .asciz " is damaged or not in its place: the block at offset "
s_bad4:         .asciz " of the model"
s_there:        .asciz " is there, but "
s_there_no:     .asciz " is there, but no "
s_there_nl:     .asciz " is there\n"
s_one:          .asciz " as one file\n"
s_needs:        .asciz ": a model in parts does not start without its check file\n"
s_missing_but:  .asciz " is missing, but "
s_j_mc:         .asciz ",\"model_check\":\""
s_j_ms:         .asciz "\",\"model_check_ms\":"
s_j_reread:     .asciz ",\"model_check_reread_bytes\":"
s_j_parts:      .asciz ",\"model_parts\":"
n_none:         .asciz "none"
n_off:          .asciz "off"
n_unv:          .asciz "unverified"
n_ver:          .asciz "verified"
n_fail:         .asciz "failed"

        .section .data
        .balign 8
vf_names_tab:   .quad n_none, n_off, n_unv, n_ver, n_fail


        .bss
        .balign 8
g_vf_state:     .quad 0
g_vf_check:     .quad 0                         // u32 the check file's own CRC (receipt.s)
g_vf_pmull:     .quad 0
g_vf_mlen:      .quad 0
g_vf_ticks:     .quad 0                         // timer ticks spent on the check
g_vf:           .skip VF_END
g_vf_cname:     .skip VF_NAME_MAX
g_vf_msg:       .skip VF_MSG_MAX
