// ============================================================================
// tpm.s -- a TPM 2.0 through its CRB interface, our own driver, for nitro.s: the
// ARM side of x86/baremetal/platform/tpm.asm. After ExitBootServices, boot core
// only (the HTTP loop).
//
// The commands use a password session with empty auth and nothing else: the TPM is
// the hypervisor's, reached through memory that nobody but it and this image sees, so
// the traffic needs no HMAC or parameter encryption. Everything that the TPM returns is
// copied out of its response buffer once, with its size read once and checked, and
// parsed from the copy.
//
//   cb_start, cb_*, cb_send   build a command in g_tpm_cmd and send it; the
//                             answer is in g_tpm_rsp, g_tpm_rsplen bytes
//   rsp_u16                   a field of it
//   tpm_nv_*                  NV indices
//
// The builder's functions clobber x0-x3, x9-x12, x16; the others what a C function does.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    CRB_LOC_CTRL,   0x08
        .equ    CRB_CTRL_REQ,   0x40
        .equ    CRB_CTRL_STS,   0x44
        .equ    CRB_CTRL_START, 0x4C
        .equ    CRB_CMD_SIZE,   0x58
        .equ    CRB_CMD_LO,     0x5C
        .equ    CRB_CMD_HI,     0x60
        .equ    CRB_RSP_SIZE,   0x64
        .equ    CRB_RSP_LO,     0x68
        .equ    CRB_RSP_HI,     0x6C
        .equ    CRB_PAGES,      0x5000          // the five localities'
        .equ    TPM_BUF,        4096
        .equ    TPM_TIMEOUT_S,  20              // per command

        .equ    RH_OWNER,       0x40000001
        .equ    RS_PW,          0x40000009
        .equ    NV_CHUNK,       512
        .equ    RC_RETRY,       0x922
        .equ    RC_YIELDED,     0x908
        .equ    RC_TESTING,     0x90A

        .text
        .global cb_u8, cb_u16, cb_u32, cb_mem, cb_start, cb_pw, cb_send, rsp_u16
        .global tpm_nv_read, tpm_nv_define, tpm_nv_undefine, tpm_nv_write, tpm_say
        .global g_tpm_rsp, g_tpm_rsplen

// crb_open() -> x0 = 0, or -1: the registers that the ACPI table TPM2 names, if it says
// that this TPM is of this kind (start method 7: the control area), the command and
// response buffers that they name, and locality 0
        .type crb_open, %function
crb_open:
        ENTER
        LDG     x0, g_crb_ok
        cbnz    x0, 8f
.ifdef BM_TPMSIM
        bl      sim_find                        // a test's stand-in (Makefile, tpmsim)
.else
        ldr     w0, =0x324D5054                 // "TPM2"
        bl      acpi_find
        cbz     x0, 7f
        ldr     w9, [x0, #4]                    // the table's length
        cmp     w9, #52
        b.lo    7f
        ldr     w9, [x0, #48]
        cmp     w9, #7
        b.ne    7f
        ldr     x19, [x0, #40]
        sub     x19, x19, #CRB_CTRL_REQ
        mov     x0, x19
        mov     x1, #4096
        bl      fw_regs
        cbz     x0, 7f                          // (that is memory)
        mov     x0, x19
.endif
        mov     x19, x0
        tst     x19, #0xFFF                     // a page of its own, inside what mmu.s maps
        b.ne    7f
        cbz     x19, 7f
        lsr     x9, x19, #40
        cbnz    x9, 7f
        STG     x19, g_crb
        ldr     w20, [x19, #CRB_CMD_LO]
        ldr     w9, [x19, #CRB_CMD_HI]
        orr     x20, x20, x9, lsl #32
        mov     x0, x20
        ldr     w1, [x19, #CRB_CMD_SIZE]
        bl      crb_buf_ok
        cbz     x0, 7f
        STG     x20, g_crb_cmd
        STG     x1, g_crb_cmdsz
        ldr     w20, [x19, #CRB_RSP_LO]
        ldr     w9, [x19, #CRB_RSP_HI]
        orr     x20, x20, x9, lsl #32
        mov     x0, x20
        ldr     w1, [x19, #CRB_RSP_SIZE]
        bl      crb_buf_ok
        cbz     x0, 7f
        STG     x20, g_crb_rsp
        STG     x1, g_crb_rspsz
        mov     w9, #1
        str     w9, [x19, #CRB_LOC_CTRL]        // request locality 0
        STG     x9, g_crb_ok
8:      mov     x0, #0
        b       9f
7:      KPUTS   "tpm: no CRB interface that this image can use\n"
        mov     x0, #-1
9:      LEAVE
        .size crb_open, . - crb_open

// crb_buf_ok(x0 = address, x1 = size) -> x0 = 1 if [address, +size) lies in the CRB's pages
// and size is 1 KiB or more; x1 = min(size, TPM_BUF). Device memory: 8-byte aligned.
// A buffer elsewhere could be in the way of this image's own memory: refused.
crb_buf_ok:
        mov     x9, x0
        mov     x0, #0
        cmp     x1, #1024
        b.lo    9f
        tst     x9, #7
        b.ne    9f
        mov     x10, #TPM_BUF
        cmp     x1, x10
        csel    x1, x1, x10, lo
        LDG     x10, g_crb
        cmp     x9, x10
        b.lo    9f
        adds    x11, x9, x1                     // its end
        b.cs    9f                              // (past the last address: the sum would be a low one)
        add     x10, x10, #CRB_PAGES
        cmp     x11, x10
        b.hi    9f
        mov     x0, #1
9:      ret

// crb_wait(x0 = register, x1 = why) -> x0 = 0 once its bit 0 is 0, or -1
crb_wait:
        ENTER
        mov     x19, x0
        bl      plat_clock_ns
        mov     x20, x0
1:      ldr     w9, [x19]
        tbz     w9, #0, 2f
        yield
        bl      plat_clock_ns
        sub     x0, x0, x20
        ldr     x9, =TPM_TIMEOUT_S * 1000000000
        cmp     x0, x9
        b.lo    1b
        KPUTS   "tpm: no answer\n"
        mov     x0, #-1
        b       3f
2:      mov     x0, #0
3:      LEAVE

// crb_copy(x0 = to, x1 = from, x2 = bytes), one of them the TPM's buffer, both on 4 bytes.
// The hypervisor may answer each access to that buffer itself.  It learns the register
// from the fault only for a load or store of one register without writeback, so nothing
// else may touch the buffer (k_memcpy hung a Graviton3 for good).  Clobbers x9, x10
crb_copy:
        mov     x9, #0
1:      add     x10, x9, #4
        cmp     x10, x2
        b.hi    2f
        ldr     w10, [x1, x9]
        str     w10, [x0, x9]
        add     x9, x9, #4
        b       1b
2:      cmp     x9, x2
        b.hs    3f
        ldrb    w10, [x1, x9]
        strb    w10, [x0, x9]
        add     x9, x9, #1
        b       2b
3:      ret

// crb_cmd(x0 = command, x1 = length) -> x0 = the TPM response code, or -1
// (no answer, or a malformed one). The response is copied to g_tpm_rsp, g_tpm_rsplen
// bytes.
        .type crb_cmd, %function
crb_cmd:
        ENTER
        mov     x20, x0
        mov     x21, x1
        bl      crb_open
        cbnz    x0, 8f
        LDG     x9, g_crb_cmdsz
        cmp     x21, x9
        b.hi    8f
        LDG     x19, g_crb
        mov     w9, #1
        str     w9, [x19, #CRB_CTRL_REQ]        // cmdReady
        dsb     sy
        add     x0, x19, #CRB_CTRL_REQ
        bl      crb_wait
        cbnz    x0, 8f
        LDG     x0, g_crb_cmd
        mov     x1, x20
        mov     x2, x21
        bl      crb_copy
        dsb     sy
        mov     w9, #1
        str     w9, [x19, #CRB_CTRL_START]
        dsb     sy
        add     x0, x19, #CRB_CTRL_START
        bl      crb_wait
        cbnz    x0, 8f
        dsb     sy
        ldr     w9, [x19, #CRB_CTRL_STS]
        tbnz    w9, #0, 8f                      // tpmSts: fatal error
        LDG     x1, g_crb_rsp
        ldr     w9, [x1]                        // tag, responseSize (read once), code
        ldr     w10, [x1, #4]
        orr     x9, x9, x10, lsl #32
        lsr     x9, x9, #16
        rev     w9, w9
        cmp     w9, #10
        b.lo    8f
        LDG     x10, g_crb_rspsz
        cmp     x9, x10
        b.hi    8f
        STG     x9, g_tpm_rsplen
        ADRL    x0, g_tpm_rsp
        mov     x2, x9
        bl      crb_copy
        ADRL    x9, g_tpm_rsp
        ldur    w0, [x9, #6]
        rev     w0, w0
        b       9f
8:      mov     x0, #-1
9:      LEAVE
        .size crb_cmd, . - crb_cmd

// ---- command builder: g_cb is the next byte of g_tpm_cmd ----
cb_u8:  LDG     x9, g_cb
        strb    w0, [x9], #1
        STG     x9, g_cb
        ret
cb_u16: LDG     x9, g_cb
        rev16   w10, w0
        strh    w10, [x9], #2
        STG     x9, g_cb
        ret
cb_u32: LDG     x9, g_cb
        rev     w10, w0
        str     w10, [x9], #4
        STG     x9, g_cb
        ret
// cb_mem(x0 = bytes, x1 = length)
cb_mem: stp     x29, x30, [sp, #-16]!
        mov     x2, x1
        mov     x1, x0
        LDG     x0, g_cb
        bl      k_memcpy
        STG     x0, g_cb
        ldp     x29, x30, [sp], #16
        ret
// cb_start(w0 = tag, w1 = command code)
cb_start:
        stp     x29, x30, [sp, #-32]!
        str     w1, [sp, #16]
        ADRL    x9, g_tpm_cmd
        STG     x9, g_cb
        bl      cb_u16
        mov     w0, #0
        bl      cb_u32                          // size, patched by cb_send
        ldr     w0, [sp, #16]
        ldp     x29, x30, [sp], #32
        b       cb_u32
// cb_pw(): the authorization area with one password session, empty auth
cb_pw:  stp     x29, x30, [sp, #-16]!
        mov     w0, #9
        bl      cb_u32
        ldr     w0, =RS_PW
        bl      cb_u32
        mov     w0, #0
        bl      cb_u16                          // nonce
        mov     w0, #0
        bl      cb_u8                           // attributes
        mov     w0, #0
        bl      cb_u16                          // hmac (the password): empty
        ldp     x29, x30, [sp], #16
        ret
// cb_send() -> x0 = response code, or -1. While the TPM says that it is busy, the
// command is sent again, after 10, 20, 40, 80 and 160 ms
        .type cb_send, %function
cb_send:
        ENTER
        ldr     x19, =10000000                  // ns
1:      ADRL    x0, g_tpm_cmd
        LDG     x1, g_cb
        sub     x1, x1, x0
        rev     w9, w1
        stur    w9, [x0, #2]
        bl      crb_cmd
        cmp     x0, #RC_RETRY
        b.eq    2f
        cmp     x0, #RC_YIELDED
        b.eq    2f
        cmp     x0, #RC_TESTING
        b.ne    8f
2:      ldr     x9, =160000000
        cmp     x19, x9
        b.hi    9f
        bl      plat_clock_ns
        add     x20, x0, x19
3:      yield
        bl      plat_clock_ns
        cmp     x0, x20
        b.lo    3b
        lsl     x19, x19, #1
        b       1b
8:      ADRL    x9, tpm_bye                     // a TPM that answers is told before the machine
        cmn     x0, #1                          // stops, one that doesn't isn't waited for then
        csel    x9, xzr, x9, eq
        ADRL    x10, g_power_bye
        str     x9, [x10]
9:      LEAVE
        .size cb_send, . - cb_send

// tpm_bye(): TPM2_Shutdown(CLEAR), the last command before a power-off or a restart of ours. A TPM
// that isn't told takes the next start for one after a power cut
        .type tpm_bye, %function
tpm_bye:
        stp     x29, x30, [sp, #-16]!
        mov     w0, #0x8001
        mov     w1, #0x145                      // Shutdown
        bl      cb_start
        mov     w0, #0                          // TPM_SU_CLEAR
        bl      cb_u16
        bl      cb_send
        ldp     x29, x30, [sp], #16
        ret
        .size tpm_bye, . - tpm_bye

// rsp_u16(x0 = offset) -> w0: a big-endian field of the copied response; the caller
// checks the bounds
rsp_u16:
        ADRL    x9, g_tpm_rsp
        ldrh    w0, [x9, x0]
        rev16   w0, w0
        ret

// tpm_nv_read(w0 = index, w1 = auth handle, x2 = destination, x3 = bytes)
// -> x0 = response code
        .type tpm_nv_read, %function
tpm_nv_read:
        ENTER
        mov     w19, w0
        mov     w20, w1
        mov     x21, x2
        mov     x22, x3
        mov     x23, #0                         // offset
1:      cmp     x23, x22
        b.hs    8f
        mov     w0, #0x8002
        mov     w1, #0x14E                      // NV_Read
        bl      cb_start
        mov     w0, w20
        bl      cb_u32
        mov     w0, w19
        bl      cb_u32
        bl      cb_pw
        sub     x24, x22, x23
        mov     x9, #NV_CHUNK
        cmp     x24, x9
        csel    x24, x24, x9, lo                // this chunk's size
        mov     w0, w24
        bl      cb_u16                          // size
        mov     w0, w23
        bl      cb_u16                          // offset
        bl      cb_send
        cbnz    x0, 9f
        mov     x0, #14
        bl      rsp_u16                         // the data's size
        cmp     x0, x24
        b.ne    7f
        add     x9, x24, #16
        LDG     x10, g_tpm_rsplen
        cmp     x9, x10
        b.hi    7f
        add     x0, x21, x23
        ADRL    x1, g_tpm_rsp + 16
        mov     x2, x24
        add     x23, x23, x24
        bl      k_memcpy
        b       1b
7:      mov     x0, #-1
        b       9f
8:      mov     x0, #0
9:      LEAVE
        .size tpm_nv_read, . - tpm_nv_read

// tpm_nv_define(w0 = index, w1 = attributes, w2 = bytes, w3 = the hash of its
// name) -> x0 = response code. The owner's auth and the index's are empty
        .type tpm_nv_define, %function
tpm_nv_define:
        ENTER
        mov     w19, w0
        mov     w20, w1
        mov     w21, w2
        mov     w22, w3
        mov     w0, #0x8002
        mov     w1, #0x12A                      // NV_DefineSpace
        bl      cb_start
        ldr     w0, =RH_OWNER
        bl      cb_u32
        bl      cb_pw
        mov     w0, #0
        bl      cb_u16                          // auth: empty
        mov     w0, #14
        bl      cb_u16                          // TPM2B_NV_PUBLIC size
        mov     w0, w19
        bl      cb_u32
        mov     w0, w22
        bl      cb_u16
        mov     w0, w20
        bl      cb_u32
        mov     w0, #0
        bl      cb_u16                          // authPolicy: empty
        mov     w0, w21
        bl      cb_u16                          // dataSize
        bl      cb_send
        LEAVE
        .size tpm_nv_define, . - tpm_nv_define

// tpm_nv_undefine(w0 = index) -> x0 = response code
        .type tpm_nv_undefine, %function
tpm_nv_undefine:
        ENTER
        mov     w19, w0
        mov     w0, #0x8002
        mov     w1, #0x122                      // NV_UndefineSpace
        bl      cb_start
        ldr     w0, =RH_OWNER
        bl      cb_u32
        mov     w0, w19
        bl      cb_u32
        bl      cb_pw
        bl      cb_send
        LEAVE
        .size tpm_nv_undefine, . - tpm_nv_undefine

// tpm_nv_write(w0 = index, x1 = bytes, x2 = length <= NV_CHUNK) -> x0 =
// response code: from offset 0, through the index's own auth
        .type tpm_nv_write, %function
tpm_nv_write:
        ENTER
        mov     w19, w0
        mov     x20, x1
        mov     x21, x2
        mov     w0, #0x8002
        mov     w1, #0x137                      // NV_Write
        bl      cb_start
        mov     w0, w19
        bl      cb_u32
        mov     w0, w19
        bl      cb_u32
        bl      cb_pw
        mov     w0, w21
        bl      cb_u16
        mov     x0, x20
        mov     x1, x21
        bl      cb_mem
        mov     w0, #0
        bl      cb_u16                          // offset
        bl      cb_send
        LEAVE
        .size tpm_nv_write, . - tpm_nv_write

// tpm_say(x0 = step, x1 = response code): "attest: STEP: rc RC"
tpm_say:
        ENTER
        mov     x19, x0
        mov     x20, x1
        KPUTS   "attest: "
        mov     x0, x19
        bl      kputs
        KPUTS   ": rc "
        mov     x0, x20
        bl      kputx
        KPUTS   "\n"
        LEAVE

.ifdef BM_TPMSIM
// The test image's TPM: QEMU's virt machine has none with a CRB, so a test program
// answers in this page of the guest's memory, which it shares
// (server/internal/attest/verify/image_nitro_arm_test.go). Never shipped.
sim_find:
        stp     x29, x30, [sp, #-16]!
        KPUTS   "tpmsim: "
        ADRL    x0, g_sim
        bl      kputx
        KPUTS   "\n"
        ADRL    x0, g_sim
        add     x9, x0, #0x80
        str     w9, [x0, #CRB_CMD_LO]
        str     w9, [x0, #CRB_RSP_LO]
        lsr     x9, x9, #32
        str     w9, [x0, #CRB_CMD_HI]
        str     w9, [x0, #CRB_RSP_HI]
        mov     w9, #0xF80
        str     w9, [x0, #CRB_CMD_SIZE]
        str     w9, [x0, #CRB_RSP_SIZE]
        ldp     x29, x30, [sp], #16
        ret
        .bss
        .balign 4096
g_sim:  .skip   4096
        .text
.endif
        .ltorg

        .bss
        .balign 16
g_crb:          .quad 0                         // the CRB registers
g_crb_ok:       .quad 0
g_crb_cmd:      .quad 0
g_crb_cmdsz:    .quad 0
g_crb_rsp:      .quad 0
g_crb_rspsz:    .quad 0
g_cb:           .quad 0
g_tpm_rsplen:   .quad 0
g_tpm_cmd:      .skip TPM_BUF
g_tpm_rsp:      .skip TPM_BUF
