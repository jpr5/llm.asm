// ============================================================================
// split_open.s -- one model over several machines (split.inc), in the ARM engine: the
// options, who is at the other ends, and the greeting. shared/split_open.asm (x86-64) has
// the description.
//
//   sp_flag(x0 = an argument) -> x0 = where the pointer to its value goes, 1: it takes none,
//               0: not one of these
//   sp_parse -> x0 = 0, or the error line; x1 = this machine (from 0, as inside), x2 = machines (0: no
//               --split); before the model is loaded
//   sp_open(x0 = g_ctx, w1 = what else has to be alike: the modes): the greeting, after the
//               model is loaded
// ============================================================================
        .arch   armv8.2-a
        .include "constants.inc"

        .global sp_flag
        .global sp_parse
        .global sp_open

        .equ    SP_VERSION,     4
        .equ    SP_KIND,        2               // ARM64 (1: x86-64)
        .equ    SP_WAIT,        120             // seconds
        .equ    SP_LOAD,        3600
        .equ    SP_KEY_MIN,     32              // --split-secret's file
        .equ    SP_KEY_MAX,     4096
        .equ    SP_SHA,         104             // SHA_SIZE
        .equ    SYS_readv,      65
        .equ    SYS_writev,     66
        .equ    SYS_getpeername, 205
        .equ    SYS_setsockopt, 208
        .equ    SYS_getrandom,  278
        .equ    AF_UNIX,        1
        .equ    AF_INET,        2
        .equ    AF_INET6,       10

        .bss
        .balign 16
sp_sha:         .skip   SP_SHA
        .balign 16
sp_limit:       .skip   16                      // seconds and microseconds, for the kernel
sp_all:         .skip   8                       // machines, from --split
sp_a_arg:       .skip   8                       // the options' values, 0: none
sp_a_model:     .skip   8
sp_a_wait:      .skip   8
sp_a_secret:    .skip   8
sp_plain:       .skip   8                       // --split-unencrypted
sp_addr:        .skip   128                     // struct sockaddr_storage
sp_alen:        .skip   8
        .balign 16
sp_key:         .skip   64                      // HMAC's key
sp_pad:         .skip   64
sp_mac:         .skip   32
sp_mac2:        .skip   32
sp_text:        .skip   SP_KEY_MAX + 16         // the secret's file; then what is proven

        .data
        .balign 8
sp_seconds:     .quad   SP_WAIT

        .section .rodata
sp_f_split:     .asciz  "--split"
sp_f_model:     .asciz  "--split-model"
sp_f_wait:      .asciz  "--split-wait"
sp_f_secret:    .asciz  "--split-secret"
sp_f_plain:     .asciz  "--split-unencrypted"
sp_e_arg:       .asciz  "error: --split wants P/N:FD,FD,.. : this machine's number from 1, the machines (2 to 8), a connected socket for each other one\n"
sp_e_hello:     .asciz  "error: --split: another machine has another model, another kind of engine or another count of machines\n"
sp_e_model:     .asciz  "error: --split-model wants 64 hexadecimal digits, the SHA-256 of the model\n"
sp_e_other:     .asciz  "error: --split: another machine was given another model (--split-model)\n"
sp_e_wait:      .asciz  "error: --split-wait wants seconds, 0 (never) to 1000000\n"
sp_e_steer:     .asciz  "error: --split: another machine was given another steering (--steer)\n"
sp_e_modes:     .asciz  "error: --split: another machine was given another context length (-c) or other modes (--exact, --fast.., --kv)\n"
sp_e_plain:     .asciz  "error: --split: a socket leads to another address than this machine's own, and nothing that goes over it is encrypted. Let the server open the connections (SPLIT, TLS 1.3), or use a tunnel such as WireGuard and say --split-unencrypted with --split-secret FILE\n"
sp_e_secret:    .asciz  "error: --split-secret wants a file of 32 to 4096 random bytes, the same on every machine (head -c 32 /dev/urandom > FILE)\n"
sp_e_one:       .asciz  "error: --split: one machine was given a secret (--split-secret) and another wasn't\n"
sp_e_proof:     .asciz  "error: --split: another machine was given another secret (--split-secret)\n"
sp_e_random:    .asciz  "error: --split: the system gives no random numbers (getrandom)\n"
        .balign 16
sp_proof:       .asciz  "TIE split proof"
sp_magic:       .quad   0x54494C5053454954      // "TIESPLIT"
sp_flags:       .quad   sp_f_split, sp_a_arg, sp_f_model, sp_a_model, sp_f_wait, sp_a_wait, sp_f_secret, sp_a_secret, 0

        .text

.macro  ADDR reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
.endm
// SPQ reg, var: a 64-bit variable (reg an x register)
.macro  SPQ     reg, var
        adrp    \reg, \var
        ldr     \reg, [\reg, :lo12:\var]
.endm

        .type sp_flag, %function
sp_flag:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        ADDR    x20, sp_flags
1:
        ldr     x1, [x20], #16
        cbz     x1, 2f
        mov     x0, x19
        bl      str_eq
        cbz     x0, 1b
        ldur    x0, [x20, #-8]
        b       3f
2:
        mov     x0, x19
        ADDR    x1, sp_f_plain
        bl      str_eq
        ADDR    x9, sp_plain
        ldr     x10, [x9]
        orr     x10, x10, x0
        str     x10, [x9]
3:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size sp_flag, . - sp_flag

// sp_num(x1 text) -> w0 = its decimal digits, x1 past them, w2 = 0; w2 = 1: none
sp_num:
        mov     w0, #0
        mov     w2, #1
        mov     w4, #10
1:
        ldrb    w3, [x1]
        sub     w3, w3, #'0'
        cmp     w3, #9
        b.hi    2f
        madd    w0, w0, w4, w3
        add     x1, x1, #1
        mov     w2, #0
        lsr     w3, w0, #20
        cbz     w3, 1b
        mov     w2, #1
2:
        ret

        .type sp_parse, %function
sp_parse:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        SPQ     x1, sp_a_arg
        mov     x19, #0
        mov     x20, #0
        mov     x0, #0
        cbz     x1, .Lspo_ret
        bl      sp_num
        cbnz    w2, .Lspo_bad
        sub     w19, w0, #1                     // P (0: out of range below)
        ldrb    w3, [x1], #1
        cmp     w3, #'/'
        b.ne    .Lspo_bad
        bl      sp_num
        cbnz    w2, .Lspo_bad
        mov     w20, w0                         // N
        cmp     w20, #2
        ccmp    w20, #SP_MAX, #2, hs            // (below 2: as if above)
        b.hi    .Lspo_bad
        cmp     w19, w20
        b.hs    .Lspo_bad
        mov     w5, #':'
        mov     x6, #0
1:
        cmp     x6, x19
        b.eq    2f
        ldrb    w3, [x1], #1
        cmp     w3, w5
        b.ne    .Lspo_bad
        bl      sp_num
        cbnz    w2, .Lspo_bad
        ADDR    x7, sp_fd
        str     w0, [x7, x6, lsl #2]
        mov     w5, #','
2:
        add     x6, x6, #1
        cmp     x6, x20
        b.lo    1b
        ldrb    w3, [x1]
        cbnz    w3, .Lspo_bad
        SPQ     x1, sp_a_model                  // 64 hex digits -> 32 bytes of the greeting
        cbz     x1, 5f
        ADDR    x4, sp_hdr + 16
        mov     x6, #0
3:
        ldrb    w3, [x1, x6]
        sub     w5, w3, #'0'
        cmp     w5, #10
        b.lo    4f
        orr     w3, w3, #0x20
        sub     w5, w3, #'a'
        cmp     w5, #6
        b.hs    .Lspo_bad_model
        add     w5, w5, #10
4:
        lsr     x7, x6, #1
        ldrb    w3, [x4, x7]
        orr     w3, w5, w3, lsl #4
        strb    w3, [x4, x7]
        add     x6, x6, #1
        cmp     x6, #64
        b.lo    3b
        ldrb    w3, [x1, x6]
        cbnz    w3, .Lspo_bad_model
5:
        ADDR    x9, sp_me
        str     x19, [x9]
        ADDR    x9, sp_all
        str     x20, [x9]
        SPQ     x1, sp_a_wait
        cbz     x1, 6f
        bl      sp_num
        cbnz    w2, .Lspo_bad_wait
        ldrb    w3, [x1]
        cbnz    w3, .Lspo_bad_wait
        movz    w4, #1000000 & 0xffff
        movk    w4, #1000000 >> 16, lsl #16
        cmp     w0, w4
        b.hi    .Lspo_bad_wait
        ADDR    x9, sp_seconds
        str     x0, [x9]
6:
        bl      sp_guard
.Lspo_ret:
        mov     x1, x19
        mov     x2, x20
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
.Lspo_bad_wait:
        ADDR    x0, sp_e_wait
        b       .Lspo_ret
.Lspo_bad_model:
        ADDR    x0, sp_e_model
        b       .Lspo_ret
.Lspo_bad:
        ADDR    x0, sp_e_arg
        b       .Lspo_ret
        .size sp_parse, . - sp_parse

// sp_wait(x0 = seconds): how long a read or a write of each socket may take. Leaf; x0-x14 clobbered
sp_wait:
        ADDR    x9, sp_limit
        str     x0, [x9]
        SPQ     x10, sp_me
        SPQ     x11, sp_all
        ADDR    x12, sp_fd
        mov     x13, #0
1:
        cmp     x13, x10
        b.eq    3f
        mov     x14, #20                        // SO_RCVTIMEO, then SO_SNDTIMEO (include/uapi/asm-generic/socket.h)
2:
        ldr     w0, [x12, x13, lsl #2]
        mov     x1, #1                          // SOL_SOCKET
        mov     x2, x14
        mov     x3, x9
        mov     x4, #16
        mov     x8, #SYS_setsockopt
        svc     #0                              // (refused: the caller's own limits)
        add     x14, x14, #1
        cmp     x14, #21
        b.eq    2b
3:
        add     x13, x13, #1
        cmp     x13, x11
        b.lo    1b
        ret

        .type sp_open, %function
sp_open:
        SPQ     x9, sp_all
        cbnz    x9, 1f
        ret
1:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x20, x9
        mov     x21, x0
        ADDR    x9, sp_hdr
        stp     w21, w1, [x9, #48]
        SPQ     x10, sp_a_secret
        cmp     x10, #0
        cset    x10, ne
        str     x10, [x9, #56]
        add     x0, x9, #64
        mov     x1, #32
        mov     x2, #0
        mov     x8, #SYS_getrandom
        svc     #0
        cmp     x0, #32
        ADDR    x1, sp_e_random
        b.ne    sp_refuse
        // the greeting: in place of a number and a length what has to be equal
        mov     x10, #(SP_VERSION << 4 | SP_KIND) << 8          // version, kind of engine | N
        add     x10, x10, x20
        ADDR    x9, sp_hdr
        SPQ     x11, sp_magic
        stp     x10, x11, [x9]
        SPQ     x0, sp_seconds
        cbz     x0, 2f
        mov     x10, #SP_LOAD
        cmp     x0, x10
        csel    x0, x0, x10, hi
        bl      sp_wait
2:
        mov     x19, #0
3:
        mov     x0, x19
        bl      sp_greet
        add     x19, x19, #1
        cmp     x19, x20
        b.lo    3b
        ADDR    x9, sp_seq
        mov     x10, #1
        str     x10, [x9]
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size sp_open, . - sp_open

// sp_start(x0 = g_ctx, w1 = the steering's checksum): after the model is loaded: the shape and the steering have to be the same
// everywhere, and all take the least context that any machine has memory for (ctx_mem_cap)
        .global sp_start
        .type sp_start, %function
sp_start:
        SPQ     x9, sp_all
        cbnz    x9, 1f
        ret
1:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     w20, w1
        ADDR    x10, sp_n                       // from here on products are split
        str     x9, [x10]
        ldr     x0, [x19, #CTX_DIM]
        movz    x11, #1000003 & 0xffff
        movk    x11, #1000003 >> 16, lsl #16
        .irp    f, CTX_HIDDEN_DIM, CTX_N_LAYERS, CTX_N_HEADS, CTX_N_KV_HEADS, CTX_VOCAB_SIZE
        ldr     x12, [x19, #\f]
        madd    x0, x0, x11, x12
        .endr
        ADDR    x1, sp_e_hello
        bl      sp_same
        mov     w0, w20
        ADDR    x1, sp_e_steer
        bl      sp_same
        ldr     x0, [x19, #CTX_MAX_SEQ]
        bl      sp_least
        ADDR    x1, sp_e_modes
        cbz     x0, sp_refuse                   // (nobody of ours has room for none)
        str     x0, [x19, #CTX_MAX_SEQ]
        ADDR    x9, g_prompt_cap
        ldr     x10, [x9]
        cmp     x10, x0
        csel    x10, x10, x0, lo
        str     x10, [x9]
        SPQ     x0, sp_seconds
        cbz     x0, 2f
        bl      sp_wait
2:
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size sp_start, . - sp_start
// x0 is the same everywhere (the least is the largest), or all end with the line x1
sp_same:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x21, x1
        bl      sp_least
        mov     x20, x0
        mvn     x0, x19
        bl      sp_least
        mvn     x0, x0
        mov     x1, x21
        cmp     x0, x20
        b.ne    sp_refuse
        ldr     x21, [sp, #32]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #48
        ret

// sp_greet(x0 = machine): the greeting to it and from it. Another one than ours: the end
sp_greet:
        SPQ     x9, sp_me
        cmp     x0, x9
        b.ne    1f
        ret
1:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        mov     x19, x0
        mov     x20, x9
        ADDR    x21, sp_hdr
        ADDR    x22, sp_in
        mov     x10, x21
        mov     x11, x22
        mov     x12, #SP_HELLO
        bl      sp_both
        ldp     q0, q1, [x21]
        ldp     q2, q3, [x22]
        ldr     q4, [x21, #32]
        ldr     q5, [x22, #32]
        eor     v0.16b, v0.16b, v2.16b
        ADDR    x1, sp_e_hello
        bl      sp_alike
        eor     v0.16b, v1.16b, v3.16b
        eor     v4.16b, v4.16b, v5.16b
        orr     v0.16b, v0.16b, v4.16b
        ADDR    x1, sp_e_other
        bl      sp_alike
        ldp     x9, x10, [x21, #48]
        ldp     x11, x12, [x22, #48]
        cmp     x9, x11
        ADDR    x1, sp_e_modes
        b.ne    sp_refuse
        cmp     x10, x12
        ADDR    x1, sp_e_one
        b.ne    sp_refuse
        cbz     x10, 2f
        mov     x0, x20                         // ours to it, its to us, and what its has to be
        mov     x1, x19
        mov     x2, x21
        mov     x3, x22
        ADDR    x4, sp_mac
        bl      sp_prove
        ADDR    x10, sp_mac
        ADDR    x11, sp_mac2
        mov     x12, #32
        bl      sp_both
        mov     x0, x19
        mov     x1, x20
        mov     x2, x22
        mov     x3, x21
        ADDR    x4, sp_mac
        bl      sp_prove
        ADDR    x9, sp_mac
        ldp     q0, q1, [x9]
        ADDR    x9, sp_mac2
        ldp     q2, q3, [x9]
        eor     v0.16b, v0.16b, v2.16b
        eor     v1.16b, v1.16b, v3.16b
        orr     v0.16b, v0.16b, v1.16b
        ADDR    x1, sp_e_proof
        bl      sp_alike
2:
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
// x12 bytes from x10 to machine x19, as many from it to x11
sp_both:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x11, x12, [sp, #16]
        mov     x1, #SYS_writev
        bl      1f
        ldp     x10, x12, [sp, #16]
        mov     x1, #SYS_readv
        bl      1f
        ldp     x29, x30, [sp], #32
        ret
1:
        ADDR    x9, sp_iov
        stp     x10, x12, [x9]
        mov     x0, x19
        mov     x2, #1
        b       sp_io
// v0 = 0, or the end with the line x1
sp_alike:
        umaxv   b0, v0.16b
        fmov    w9, s0
        cbnz    w9, sp_refuse
        ret
sp_refuse:
        mov     w0, #2
        bl      write_cstr
        mov     x0, #1
        b       sys_exit_group

// sp_far(x0 = machine) -> x0 = 0: its socket stays on this machine; 1: it leads elsewhere; -1: no connected socket. Leaf
sp_far:
        ADDR    x9, sp_fd
        ldr     w0, [x9, x0, lsl #2]
        ADDR    x1, sp_addr
        ADDR    x2, sp_alen
        mov     x9, #128
        str     x9, [x2]
        mov     x8, #SYS_getpeername
        svc     #0
        cbnz    x0, 4f
        ADDR    x1, sp_addr
        ldrh    w9, [x1]
        cmp     w9, #AF_UNIX
        b.eq    1f
        cmp     w9, #AF_INET
        b.eq    2f
        cmp     w9, #AF_INET6
        b.ne    3f
        ldp     x9, x10, [x1, #8]
        cbnz    x9, 3f
        mov     x9, #1 << 56                    // ::1, or ::ffff:127.x.x.x
        cmp     x10, x9
        b.eq    1f
        mov     w9, #0xFFFF0000
        cmp     w10, w9
        b.ne    3f
        ldrb    w9, [x1, #20]
        cmp     w9, #127
        b.ne    3f
1:
        mov     x0, #0
        ret
2:
        ldrb    w9, [x1, #4]
        cmp     w9, #127
        b.eq    1b
3:
        mov     x0, #1
        ret
4:
        mov     x0, #-1
        ret

// sp_guard -> x0 = 0, or the error line: the secret is read, and each socket looked at
sp_guard:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        SPQ     x0, sp_a_secret
        cbz     x0, 7f
        bl      sys_openat_ro
        tbnz    x0, #63, 8f
        mov     x19, x0
        mov     x20, #0
1:
        mov     x0, x19
        ADDR    x1, sp_text
        add     x1, x1, x20
        mov     x2, #SP_KEY_MAX + 1
        subs    x2, x2, x20
        b.eq    2f
        mov     x8, #SYS_read
        svc     #0
        cmn     x0, #4                          // EINTR
        b.eq    1b
        add     x20, x20, x0
        cmp     x0, #0
        b.gt    1b
        csel    x20, x20, xzr, eq               // (an error: nothing)
2:
        mov     x0, x19
        bl      sys_close
        cmp     x20, #SP_KEY_MIN
        b.lo    8f
        cmp     x20, #SP_KEY_MAX
        b.hi    8f
        cmp     x20, #64                        // HMAC's key: these bytes, or their SHA-256 where a block doesn't hold them
        b.hi    4f
        ADDR    x9, sp_text
        ADDR    x10, sp_key
3:
        subs    x20, x20, #1
        ldrb    w11, [x9, x20]
        strb    w11, [x10, x20]
        b.ne    3b
        b       5f
4:
        ADDR    x0, sp_sha
        bl      sha256_init
        ADDR    x0, sp_sha
        ADDR    x1, sp_text
        mov     x2, x20
        bl      sha256_update
        ADDR    x0, sp_sha
        ADDR    x1, sp_key
        bl      sha256_final
5:
        ADDR    x9, sp_text
        mov     x10, #SP_KEY_MAX + 16
6:
        subs    x10, x10, #16
        stp     xzr, xzr, [x9], #16
        b.ne    6b
7:
        mov     x21, #0
9:
        SPQ     x9, sp_me
        cmp     x21, x9
        b.eq    10f
        mov     x0, x21
        bl      sp_far
        cbz     x0, 10f
        mov     x9, x0
        ADDR    x0, sp_e_arg
        tbnz    x9, #63, 11f
        ADDR    x0, sp_e_plain
        SPQ     x9, sp_plain
        cbz     x9, 11f
        SPQ     x9, sp_a_secret
        cbz     x9, 11f
10:
        add     x21, x21, #1
        SPQ     x9, sp_all
        cmp     x21, x9
        b.lo    9b
        mov     x0, #0
11:
        ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
8:
        ADDR    x0, sp_e_secret
        b       11b

// sp_prove(x0 = who proves, x1 = to whom, x2 = its greeting, x3 = the other's, x4 = 32 bytes out)
sp_prove:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x19, [sp, #16]
        mov     x19, x4
        ADDR    x9, sp_proof
        ldr     q0, [x9]
        ADDR    x9, sp_text
        str     q0, [x9], #16
        stp     w0, w1, [x9], #8
        mov     x10, x2
        mov     x12, #2
1:
        mov     x11, #SP_HELLO
2:
        ldr     x13, [x10], #8
        str     x13, [x9], #8
        subs    x11, x11, #8
        b.ne    2b
        mov     x10, x3
        subs    x12, x12, #1
        b.ne    1b
        movi    v0.16b, #0x36
        bl      3f
        ADDR    x0, sp_sha
        ADDR    x1, sp_text
        mov     x2, #24 + 2 * SP_HELLO
        bl      sha256_update
        ADDR    x0, sp_sha
        mov     x1, x19
        bl      sha256_final
        movi    v0.16b, #0x5C
        bl      3f
        ADDR    x0, sp_sha
        mov     x1, x19
        mov     x2, #32
        bl      sha256_update
        ADDR    x0, sp_sha
        mov     x1, x19
        bl      sha256_final
        ldr     x19, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
3:                                              // v0 = the pad's bytes: the key's block goes in first
        stp     x29, x30, [sp, #-16]!
        ADDR    x9, sp_key
        ldp     q1, q2, [x9]
        ldp     q3, q4, [x9, #32]
        eor     v1.16b, v1.16b, v0.16b
        eor     v2.16b, v2.16b, v0.16b
        eor     v3.16b, v3.16b, v0.16b
        eor     v4.16b, v4.16b, v0.16b
        ADDR    x9, sp_pad
        stp     q1, q2, [x9]
        stp     q3, q4, [x9, #32]
        ADDR    x0, sp_sha
        bl      sha256_init
        ADDR    x0, sp_sha
        ADDR    x1, sp_pad
        mov     x2, #64
        bl      sha256_update
        ldp     x29, x30, [sp], #16
        ret
