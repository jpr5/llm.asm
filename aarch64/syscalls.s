// ============================================================================
// syscalls.s -- Raw Linux AArch64 syscall wrappers & tiny formatting helpers
// Port of shared/syscalls.asm. Zero libc, zero external libraries.
//
// Calling convention: AAPCS64. Integer args x0..x7, FP args v0..v7, result in
// x0 / s0 / d0. Callee-saved x19-x28, x29, x30 (by the usual frame) and the low
// 64 bits of v8-v15. The Linux AArch64 `svc #0` preserves every register except
// x0, so the wrappers below need no frames of their own unless they call.
// x18 is never touched.
// ============================================================================

        .include "constants.inc"

        .text

        .global sys_openat_ro
        .global sys_openat_wr
        .global sys_close
        .global sys_fstat
        .global sys_mmap_file
        .global sys_mmap_anon
        .global sys_munmap
        .global sys_write_all
        .global sys_clock_ns
        .global sys_exit_group
        .global str_len
        .global str_eq
        .global parse_u64
        .global parse_f32
        .global write_cstr
        .global write_u64
        .global write_f64_2dp

// ----------------------------------------------------------------------------
// int64 sys_openat_ro(const char *path)
// x0 = path -> x0 = fd (or negative errno). Clobbers x1-x3, x8.
// ----------------------------------------------------------------------------
        .type sys_openat_ro, %function
sys_openat_ro:
        mov     x1, x0
        mov     x0, #AT_FDCWD
        mov     x2, #O_RDONLY
        mov     x3, #0
        mov     x8, #SYS_openat
        svc     #0
        ret
        .size sys_openat_ro, . - sys_openat_ro

// ----------------------------------------------------------------------------
// int64 sys_openat_wr(const char *path)    (O_WRONLY|O_CREAT|O_TRUNC, 0644)
// x0 = path -> x0 = fd (or negative errno). Clobbers x1-x3, x8.
// ----------------------------------------------------------------------------
        .type sys_openat_wr, %function
sys_openat_wr:
        mov     x1, x0
        mov     x0, #AT_FDCWD
        mov     x2, #O_WRONLY_CREAT_TR
        mov     x3, #MODE_0644
        mov     x8, #SYS_openat
        svc     #0
        tbnz    x0, #63, wr_note
        ret
        .size sys_openat_wr, . - sys_openat_wr

// wr_note: output that was asked for isn't there (x0 = -errno, kept). The first time is written down, and
// sys_exit_group says so instead of ending with 0: no caller has to look, and none can forget to.
// Clobbers x8, x10.
        .type wr_note, %function
wr_note:
        adrp    x8, wr_err
        add     x8, x8, :lo12:wr_err
        ldr     x10, [x8]
        cbnz    x10, 1f
        str     x0, [x8]
1:
        ret
        .size wr_note, . - wr_note

// ----------------------------------------------------------------------------
// int64 sys_close(int fd)                  x0 = fd. Clobbers x8, x10.
// ----------------------------------------------------------------------------
        .type sys_close, %function
sys_close:
        mov     x8, #SYS_close
        svc     #0
        cmn     x0, #5                  // EIO, ENOSPC, EDQUOT: some file systems say only here that a write failed
        b.eq    wr_note
        cmn     x0, #28
        b.eq    wr_note
        cmn     x0, #122
        b.eq    wr_note
        ret
        .size sys_close, . - sys_close

// ----------------------------------------------------------------------------
// int64 sys_fstat(int fd, void *statbuf)   x0 = fd, x1 = buf (128 bytes on
// AArch64, st_size at +48). Clobbers x8.
// ----------------------------------------------------------------------------
        .type sys_fstat, %function
sys_fstat:
        mov     x8, #SYS_fstat
        svc     #0
        ret
        .size sys_fstat, . - sys_fstat

// ----------------------------------------------------------------------------
// void *sys_mmap_file(uint64 size, int fd)
// x0 = size, x1 = fd -> x0 = mapped addr (or negative errno). PROT_READ,
// MAP_PRIVATE, offset 0. Clobbers x1-x5, x8.
// ----------------------------------------------------------------------------
        .type sys_mmap_file, %function
sys_mmap_file:
        mov     x4, x1                  // fd
        mov     x1, x0                  // length
        mov     x0, #0                  // addr = NULL
        mov     x2, #PROT_READ
        mov     x3, #MAP_PRIVATE
        mov     x5, #0                  // offset = 0
        mov     x8, #SYS_mmap
        svc     #0
        ret
        .size sys_mmap_file, . - sys_mmap_file

// ----------------------------------------------------------------------------
// void *sys_mmap_anon(uint64 size)
// x0 = size -> x0 = mapped addr (zeroed, page-aligned). Clobbers x1-x5, x8.
// ----------------------------------------------------------------------------
        .type sys_mmap_anon, %function
sys_mmap_anon:
        .ifdef  BUF_FENCE               // (make test-fence: what is written or read past the end ends the engine)
        stp     x30, x0, [sp, #-32]!
        add     x0, x0, #4095           // whole pages, and one more that nothing may touch
        and     x0, x0, #-4096
        add     x0, x0, #4096
        str     x0, [sp, #16]
        bl      1f
        ldr     x1, [sp, #16]
        cmn     x0, #4095
        b.hs    2f
        str     x0, [sp, #24]
        add     x0, x0, x1
        sub     x0, x0, #4096
        mov     x1, #4096
        mov     x2, #0                  // PROT_NONE
        mov     x8, #226                // mprotect
        svc     #0
        ldr     x0, [sp, #24]
        ldr     x1, [sp, #8]
        neg     x1, x1                  // the end as near to that page as 64 bytes allow
        and     x1, x1, #0xfc0
        add     x0, x0, x1
2:
        ldp     x30, x1, [sp], #32
        ret
1:
        .endif
        mov     x1, x0                  // length
        mov     x0, #0                  // addr = NULL
        mov     x2, #PROT_RW
        mov     x3, #MAP_PRIV_ANON
        mov     x4, #-1                 // fd = -1
        mov     x5, #0                  // offset = 0
        mov     x8, #SYS_mmap
        svc     #0
        .if     SPLITTING
        cmn     x0, #4095
        b.lo    3f
        adrp    x1, g_map_must
        ldr     x1, [x1, :lo12:g_map_must]
        cbnz    x1, 4f
3:
        .endif
        ret
        .if     SPLITTING
// One machine of a split model that goes another way for want of memory leaves the others waiting for it: once they compute, it ends,
// and they with it. g_map_must isn't 0 from then on
4:
        mov     x0, #2
        adrp    x1, map_msg
        add     x1, x1, :lo12:map_msg
        bl      write_cstr
        mov     x0, #1
        b       sys_exit_group
        .endif
        .size sys_mmap_anon, . - sys_mmap_anon

// ----------------------------------------------------------------------------
// int64 sys_munmap(void *addr, uint64 size)   Clobbers x8.
// ----------------------------------------------------------------------------
        .type sys_munmap, %function
sys_munmap:
        .ifdef  BUF_FENCE               // (the block's own pages; the one behind them stays, for a file's block has none, and there it is another's)
        add     x1, x1, x0
        add     x1, x1, #4095
        and     x1, x1, #-4096
        and     x0, x0, #-4096
        sub     x1, x1, x0
        .endif
        mov     x8, #SYS_munmap
        svc     #0
        ret
        .size sys_munmap, . - sys_munmap

// ----------------------------------------------------------------------------
// int64 sys_write_all(int fd, const void *buf, uint64 len)
// Handles partial writes and EINTR. Returns 0 on success, <0 on error (and the
// run ends with an error then, whoever doesn't look: wr_note; stderr's own aside).
// Clobbers x1, x2, x8-x11.
// ----------------------------------------------------------------------------
        .type sys_write_all, %function
sys_write_all:
        mov     w9, w0                  // fd (32-bit, as x86 `mov ebx, edi`)
        mov     x10, x1                 // buf
        mov     x11, x2                 // remaining
1:
        cbz     x11, 3f
        mov     w0, w9
        mov     x1, x10
        mov     x2, x11
        mov     x8, #SYS_write
        svc     #0
        cmn     x0, #4                  // EINTR?
        b.eq    1b
        cmp     x0, #0
        b.le    4f
        add     x10, x10, x0
        sub     x11, x11, x0
        b       1b
3:
        mov     x0, #0
2:
        ret
4:
        cbnz    x0, 5f
        mov     x0, #-5                 // (nothing written and no reason: EIO)
5:
        cmp     w9, #2
        b.ne    wr_note
        ret
        .size sys_write_all, . - sys_write_all

// ----------------------------------------------------------------------------
// uint64 sys_clock_ns(void)
// Returns CLOCK_MONOTONIC time in nanoseconds. Clobbers x1, x8-x11.
// ----------------------------------------------------------------------------
        .type sys_clock_ns, %function
sys_clock_ns:
        sub     sp, sp, #16             // struct timespec { int64 tv_sec; int64 tv_nsec; }
        mov     x0, #CLOCK_MONOTONIC
        mov     x1, sp
        mov     x8, #SYS_clock_gettime
        svc     #0
        ldp     x9, x10, [sp]
        movz    x11, #0xCA00
        movk    x11, #0x3B9A, lsl #16   // 1000000000
        madd    x0, x9, x11, x10        // tv_sec * 1e9 + tv_nsec (mod 2^64, as imul/add)
        add     sp, sp, #16
        ret
        .size sys_clock_ns, . - sys_clock_ns

// ----------------------------------------------------------------------------
// uint64 sys_clock_real_s(void)
// Returns CLOCK_REALTIME seconds since 1970, 0 if the call fails. Clobbers
// x1, x8, x9.
// ----------------------------------------------------------------------------
        .global sys_clock_real_s
        .type sys_clock_real_s, %function
sys_clock_real_s:
        sub     sp, sp, #16
        mov     x0, #0                  // CLOCK_REALTIME
        mov     x1, sp
        mov     x8, #SYS_clock_gettime
        svc     #0
        ldr     x9, [sp]
        cmp     x0, #0
        csel    x0, x9, xzr, eq
        tbz     x0, #63, 1f
        mov     x0, #0
1:
        add     sp, sp, #16
        ret
        .size sys_clock_real_s, . - sys_clock_real_s

// ----------------------------------------------------------------------------
// void sys_exit_group(int code)            Does not return.
// ----------------------------------------------------------------------------
        .type sys_exit_group, %function
sys_exit_group:
        cbnz    w0, 1f                  // 0 only if all that was to be written was written (wr_note)
        adrp    x9, wr_err
        ldr     x19, [x9, :lo12:wr_err]
        cbz     x19, 1f
        mov     w0, #2
        adrp    x1, wr_msg
        add     x1, x1, :lo12:wr_msg
        mov     x2, #(wr_msg_e - wr_msg)
        bl      sys_write_all
        mov     w0, #2
        neg     x1, x19
        bl      write_u64
        mov     w0, #2
        adrp    x1, wr_msg2
        add     x1, x1, :lo12:wr_msg2
        mov     x2, #2
        bl      sys_write_all
        mov     w0, #1
1:
        mov     x8, #SYS_exit_group
        svc     #0
        brk     #0
        .size sys_exit_group, . - sys_exit_group

// ----------------------------------------------------------------------------
// uint64 str_len(const char *s)            x0 = s -> x0. Clobbers x9, x10.
// ----------------------------------------------------------------------------
        .type str_len, %function
str_len:
        mov     x9, x0
        mov     x0, #0
1:
        ldrb    w10, [x9, x0]
        cbz     w10, 2f
        add     x0, x0, #1
        b       1b
2:
        ret
        .size str_len, . - str_len

// ----------------------------------------------------------------------------
// int str_eq(const char *a, const char *b) -> 1 if equal, 0 otherwise
// x0 = a, x1 = b -> x0. Clobbers x1, x9, x10.
// ----------------------------------------------------------------------------
        .type str_eq, %function
str_eq:
1:
        ldrb    w9, [x0]
        ldrb    w10, [x1]
        cmp     w9, w10
        b.ne    3f
        cbz     w9, 2f
        add     x0, x0, #1
        add     x1, x1, #1
        b       1b
2:
        mov     x0, #1
        ret
3:
        mov     x0, #0
        ret
        .size str_eq, . - str_eq

// ----------------------------------------------------------------------------
// uint64 parse_u64(const char *s)
// Parses unsigned decimal integer until non-digit (wraps mod 2^64 like x86).
// x0 = s -> x0. Clobbers x9-x11.
// ----------------------------------------------------------------------------
        .type parse_u64, %function
parse_u64:
        mov     x9, x0
        mov     x0, #0
        mov     x11, #10
1:
        ldrb    w10, [x9]
        sub     w10, w10, #'0'
        cmp     w10, #9
        b.hi    2f
        madd    x0, x0, x11, x10        // rax*10 + digit
        add     x9, x9, #1
        b       1b
2:
        ret
        .size parse_u64, . - parse_u64

// ----------------------------------------------------------------------------
// float parse_f32(const char *s) -> s0
// Parses simple decimal float like "0.0", "0.6", "-0.95", "1.25".
// Same FP64 operation sequence as x86 (unfused mul then add), final RNE
// narrowing to float. x0 = s. Clobbers x0, x9-x11, v0-v4.
// ----------------------------------------------------------------------------
        .type parse_f32, %function
parse_f32:
        movi    d0, #0                  // accumulator (+0.0, double)
        adrp    x10, .Lsc_d
        add     x10, x10, :lo12:.Lsc_d
        ldr     d1, [x10, #0]           // 10.0
        ldr     d4, [x10, #8]           // 0.1
        mov     w9, #0                  // sign flag
        ldrb    w11, [x0]
        cmp     w11, #'-'
        b.ne    1f
        mov     w9, #1
        add     x0, x0, #1
1:                                      // integer part
        ldrb    w11, [x0]
        sub     w11, w11, #'0'
        cmp     w11, #9
        b.hi    2f
        fmul    d0, d0, d1              // acc * 10
        scvtf   d2, w11
        fadd    d0, d0, d2              // + digit
        add     x0, x0, #1
        b       1b
2:
        ldrb    w11, [x0]
        cmp     w11, #'.'
        b.ne    4f
        add     x0, x0, #1
        fmov    d3, d4                  // weight = 0.1
3:                                      // fractional part
        ldrb    w11, [x0]
        sub     w11, w11, #'0'
        cmp     w11, #9
        b.hi    4f
        scvtf   d2, w11
        fmul    d2, d2, d3              // digit * weight
        fadd    d0, d0, d2
        fmul    d3, d3, d4              // weight * 0.1
        add     x0, x0, #1
        b       3b
4:
        cbz     w9, 5f
        fneg    d0, d0                  // x86: vxorpd with sign bit
5:
        fcvt    s0, d0
        ret
        .size parse_f32, . - parse_f32

// ----------------------------------------------------------------------------
// void write_cstr(int fd, const char *s)
// ----------------------------------------------------------------------------
        .type write_cstr, %function
write_cstr:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        mov     x20, x1
        mov     x0, x1
        bl      str_len
        mov     x2, x0
        mov     w0, w19
        mov     x1, x20
        bl      sys_write_all
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size write_cstr, . - write_cstr

// ----------------------------------------------------------------------------
// void write_u64(int fd, uint64 val)       Decimal, no padding.
// ----------------------------------------------------------------------------
        .type write_u64, %function
write_u64:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        // buffer: [sp+16 .. sp+48), written backwards from sp+47
        add     x9, sp, #47             // end ptr (exclusive)
        mov     x10, x9                 // write ptr
        mov     x11, #10
        cbnz    x1, 1f
        mov     w12, #'0'
        strb    w12, [x10, #-1]!
        b       2f
1:
        udiv    x12, x1, x11
        msub    x13, x12, x11, x1       // digit = val % 10
        add     w13, w13, #'0'
        strb    w13, [x10, #-1]!
        mov     x1, x12
        cbnz    x1, 1b
2:
        sub     x2, x9, x10             // length
        mov     x1, x10
        bl      sys_write_all           // w0 still = fd
        ldp     x29, x30, [sp], #48
        ret
        .size write_u64, . - write_u64

// ----------------------------------------------------------------------------
// void write_f64_2dp(int fd, double val)   (val in d0)
// Formats non-negative double with 2 decimal places (e.g., "123.45").
// Mirrors x86: t = trunc(val*100 + 0.5) (unfused); if t is "negative" -> 0.
// x86 vcvttsd2si returns INT64_MIN for NaN/out-of-range; A64 fcvtzs saturates
// (+big -> INT64_MAX, NaN -> 0). +big is mapped to INT64_MIN so both reach the
// "negative -> 0" path; NaN gives 0 on both.
// ----------------------------------------------------------------------------
        .type write_f64_2dp, %function
write_f64_2dp:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     w19, w0
        adrp    x9, .Lsc_d
        add     x9, x9, :lo12:.Lsc_d
        ldr     d1, [x9, #16]           // 100.0
        ldr     d2, [x9, #24]           // 0.5
        fmul    d0, d0, d1
        fadd    d0, d0, d2
        fcvtzs  x0, d0
        adds    xzr, x0, #1             // V set iff x0 == INT64_MAX
        cinc    x0, x0, vs              // INT64_MAX -> INT64_MIN (x86 indefinite)
        cmp     x0, #0
        csel    x0, xzr, x0, lt
        mov     x10, #100
        udiv    x1, x0, x10             // int part
        msub    x20, x1, x10, x0        // frac 0..99
        mov     w0, w19
        bl      write_u64
        mov     w9, #'.'
        strb    w9, [sp, #32]
        mov     x10, #10
        udiv    x11, x20, x10           // tens
        msub    x12, x11, x10, x20      // ones
        add     w11, w11, #'0'
        add     w12, w12, #'0'
        strb    w11, [sp, #33]
        strb    w12, [sp, #34]
        mov     w0, w19
        add     x1, sp, #32
        mov     x2, #3
        bl      sys_write_all
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret
        .size write_f64_2dp, . - write_f64_2dp

// where a call ends to a part that this build is without (scripts/asm_split.py --cut); the no-OS
// images have their own (platform/kernel.s)
        .weak   tie_absent
tie_absent:
        brk     #0x7E1

        .section .rodata
        .balign 16
.Lsc_d:
        // Exact bit patterns copied from the x86 object (shared/syscalls.asm .rodata)
        .quad   0x4024000000000000      // +0  d_ten   = 10.0
        .quad   0x3FB999999999999A      // +8  d_tenth = 0.1
        .quad   0x4059000000000000      // +16 d_100   = 100.0
        .quad   0x3FE0000000000000      // +24 d_half  = 0.5
wr_msg:
        .ascii  "error: what this run was to write is cut short or missing: writing failed (errno "
wr_msg_e:
wr_msg2:
        .ascii  ")\n"
        .if     SPLITTING
map_msg:
        .asciz  "error: --split: no memory for what a request needs, so this machine ends, and the others with it; the answer cannot be finished\n"
        .endif

        .data
        .balign 8
wr_err: .quad   0                       // the first write that failed: -errno
        .if     SPLITTING
        .global g_map_must
g_map_must: .quad 0                     // sys_mmap_anon: no memory is the end
        .endif
