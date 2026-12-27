// ============================================================================
// tls.s -- HTTPS between tcp.s and http.s, in images built with BM_TLS: the ARM side of
// x86/baremetal/platform/tls.asm, function by function.
// The protocol is rustls and the crypto is HACL* (x86/baremetal/tls, linked as
// one object). This file gives them memory, random bytes, the time and a way out, and
// carries the bytes:
//
//   T_RX  what TCP received, encrypted  -> tls_step -> TL_TEXT, which http.s reads
//   tcp_write(text)                     -> tls_write -> T_TX, for TCP to send
//
// Every connection has a pool of memory of its own. Rust can't go on after a fault or
// without memory: such a call ends in tls_abort, which goes back to where tls_guard was
// called. The connection is reset, and its pool starts over. Nothing else is touched:
// the server's settings, which all connections read, are in another pool and don't change.
// All of it runs on the boot core, between two steps of the engine. So no more than TLS_TURNS
// handshakes go on in each round (tls_turn): a signature for each of 32 connections in one
// round would hold up everybody's answers. One alone would be too few: a step can take
// seconds, and 32 clients who come together would wait for 64 of them.
//
// Random numbers: the CPU's (FEAT_RNG: RNDRRS, RNDR) where it has them. Not every ARM server
// chip does (Graviton2). There the UEFI firmware is asked before boot services end
// (EFI_RNG_PROTOCOL, UEFI 2.11 chapter 37.5), and what it gives seeds HACL*'s HMAC_DRBG
// (NIST SP 800-90A; lib.rs, tls_seed and tls_draw). With neither there is no HTTPS, and the
// image doesn't start.
//
// The library uses no floating-point or vector register (build.sh), so the ones of our
// callers stay as they are, also when a call ends in tls_abort.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    TL_CONN,        0               // rustls's connection
        .equ    TL_STATE,       8               // TLS_*
        .equ    TL_TEXT,        16              // TCP_RX_SIZE bytes: the request, TL_TEXT_LEN of it so far
        .equ    TL_TEXT_LEN,    24
        .equ    TL_POOL,        32
        .equ    TL_TURNS,       40              // the turns its handshake has had, up to 2
        .equ    TL_SEEN,        48              // T_RX_LEN after its last turn: only more is a reason for another
        .equ    H_START,        T_APP + 8       // http.s: from when READ_TIMEOUT_S counts
        .equ    TLS_TURNS,      4               // handshakes in one round, each about 1 ms
        .equ    TL_SHIFT,       1               // a record here is half a TCP record
        .equ    TL_SIZE,        64
        .if     (TL_SIZE << TL_SHIFT) != T_SIZE
        .error  "tl_of divides by T_SIZE"
        .endif
        .if     (TCP_MAX_CONN & (TCP_MAX_CONN - 1)) || TCP_MAX_CONN > 64
        .error  "tls_turn has a bit for each connection, and counts in a power of two of them"
        .endif
        .equ    TLS_HELLO,      1               // in its handshake
        .equ    TLS_OPEN,       2
        .equ    TLS_OVER,       3
        .ifndef TLS_POOL                        // (a test makes it too small)
        .equ    TLS_POOL,       98304           // a connection takes 19 KB; an upload one record of 16 KB more
        .endif
        .equ    CERT_MAX,       1024
        .equ    TLS_STACK,      16384           // more than any call uses: tls_guard clears so much
        .equ    TLS_OUT,        8192            // a handshake's answer: under 2 KB
        .equ    TLS_MORE,       534             // what a record adds to its text at the most (tls_room)
        .equ    TLS_LAST,       2048            // of T_TX, kept free for tls_bye and an alert
        .equ    DIED,           -2              // tls_guard: the call ended in tls_abort
        .equ    SEED,           64              // bytes from the firmware, twice

        // lib.rs: struct Step, and what tls_step returns
        .equ    SP_IN,          0
        .equ    SP_IN_LEN,      8
        .equ    SP_OUT,         16
        .equ    SP_OUT_ROOM,    24
        .equ    SP_TEXT,        32
        .equ    SP_TEXT_ROOM,   40
        .equ    SP_USED,        48
        .equ    SP_OUT_LEN,     56
        .equ    SP_TEXT_LEN,    64
        .equ    SP_SIZE,        72
        .equ    STEP_WAIT,      0
        .equ    STEP_OPEN,      1
        .equ    STEP_ENDED,     2
        .equ    STEP_FULL,      3

        // a block of a pool: its size with this header, and whether it is taken
        .equ    B_SIZE,         0               // 0 = the pool's end
        .equ    B_TAKEN,        8
        .equ    B_HEAD,         16

        // CALL f: f of the library, through tls_guard. Its arguments are in place
        .macro  CALL f
        ADRL    x16, \f
        bl      tls_guard
        .endm

        .text
        .global tls_key, tls_init, g_tls_info, tls_new, tls_turn, tls_pump, tls_text, tls_tx, tls_bye, tls_forget
        .global tls_alloc, tls_free, tls_random, tls_time, tls_abort

// tls_key() -> x0 = 0, or why there can't be any HTTPS (a text for the console). Makes the
// server's key: new at every start, nowhere but in this VM's memory. Before ExitBootServices,
// as nitro.s measures its public half (g_tls_info), and as the firmware's random numbers end
// there. There is no plat_alloc yet, so the server's settings live in the image's own memory.
        .type tls_key, %function
tls_key:
        ENTER
        .ifndef TLS_NO_RNDR                     // (a test acts as if the CPU had none)
        mrs     x9, id_aa64isar0_el1
        lsr     x9, x9, #60                     // RNDR and RNDRRS
        .else
        mov     x9, #0
        .endif
        STG     x9, g_tls_rndr
        ADRL    x0, g_tls_keep
        bl      pool_use
        LDG     x9, g_tls_rndr
        cbnz    x9, 1f
        bl      firmware_seed
        ADRL    x19, s_no_random
        cbz     x0, 8f
        ADRL    x0, g_tls_seed
        mov     x1, #2 * SEED
        CALL    tls_seed
        mov     x20, x0
        ADRL    x0, g_tls_seed
        mov     w1, #0
        mov     x2, #2 * SEED
        bl      k_memset
        ADRL    x19, s_no_key
        cmn     x20, #2
        b.eq    8f
1:      ADRL    x0, g_tls_info
        CALL    tls_start
        ADRL    x19, s_no_key
        cbz     x0, 8f
        cmn     x0, #2
        b.eq    8f
        STG     x0, g_tls_server
        mov     x19, #0
8:      mov     x0, x19
        LEAVE
        .size tls_key, . - tls_key

// firmware_seed() -> x0 = 1: g_tls_seed has 2 * SEED bytes from the firmware; 0: it has none to give
firmware_seed:
        ENTER   16
        LDG     x9, g_efi_systab
        ldr     x9, [x9, #96]                   // boot services
        ldr     x9, [x9, #320]                  // LocateProtocol
        ADRL    x0, guid_rng
        mov     x1, #0
        add     x2, x29, #96
        blr     x9
        tbnz    x0, #63, 8f
        ldr     x19, [x29, #96]
        cbz     x19, 8f
        ADRL    x20, g_tls_seed
        mov     w21, #2
1:      mov     x0, x19
        mov     x1, #0                          // its default algorithm
        mov     x2, #SEED
        mov     x3, x20
        ldr     x9, [x19, #8]                   // GetRNG
        blr     x9
        cbnz    x0, 8f                          // a warning is no success either
        add     x20, x20, #SEED
        subs    w21, w21, #1
        b.ne    1b
        // No word 0, nor all ones, nor there twice: less than 2^-56 likely with true random numbers, and
        // what a firmware does that only says it gave some
        ADRL    x9, g_tls_seed
        mov     x10, #0
2:      ldr     x11, [x9, x10, lsl #3]
        add     x12, x11, #1
        cmp     x12, #1
        b.ls    8f
        add     x12, x10, #1
3:      cmp     x12, #2 * SEED / 8
        b.hs    4f
        ldr     x13, [x9, x12, lsl #3]
        cmp     x13, x11
        b.eq    8f
        add     x12, x12, #1
        b       3b
4:      add     x10, x10, #1
        cmp     x10, #2 * SEED / 8
        b.lo    2b
        mov     x0, #1
        b       9f
8:      mov     x0, #0
9:      LEAVE   16
        .size firmware_seed, . - firmware_seed

// tls_init(): the certificate, now that the address is known, and every connection's
// buffers. Stops the machine if it can't: it would be open to everybody on the way.
        .type tls_init, %function
tls_init:
        ENTER
        ADRL    x19, g_tls
        mov     w20, #0
1:      mov     x0, #TCP_RX_SIZE
        bl      plat_alloc
        cbz     x0, 7f
        str     x0, [x19, #TL_TEXT]
        ldr     x0, =TLS_POOL
        bl      plat_alloc
        cbz     x0, 7f
        str     x0, [x19, #TL_POOL]
        add     x19, x19, #TL_SIZE
        add     w20, w20, #1
        cmp     w20, #TCP_MAX_CONN
        b.lo    1b

        ADRL    x9, g_tls_keep
        STG     x9, g_tls_pool
        LDG     x0, g_tls_server
        ADRL    x1, g_tls_ips                   // its own address, and the one that the cloud gives it
        LDG     w9, g_net_ip                    // on the outside
        LDG     x10, g_md_public
        stp     w9, w10, [x1]
        cmp     w10, #0
        ccmp    w10, w9, #4, ne
        cset    x2, ne
        add     x2, x2, #1
        ADRL    x3, g_tls_cert
        mov     x4, #CERT_MAX
        CALL    tls_certificate
        cbz     x0, 8f
        cmn     x0, #2
        b.eq    8f
        mov     x20, x0
        KPUTS   "tls: HTTPS only, TLS 1.3. The certificate, made at this start: "
        mov     x0, x20
        bl      kputu
        KPUTS   " bytes\ntls: random numbers: "
        LDG     x9, g_tls_rndr
        ADRL    x0, s_rndr
        ADRL    x10, s_firmware
        cmp     x9, #0
        csel    x0, x0, x10, ne
        bl      kputs
        KPUTS   "tls: the key's SHA-256: "
        ADRL    x0, g_tls_info                  // what the evidence has. The console is the cloud's: where nobody
        mov     x1, #TLS_INFO                   // signs evidence, it still shows whose machine answers
        ADRL    x2, g_tls_sha
        bl      sha_of
        ADRL    x19, g_tls_sha
        mov     w20, #4
2:      ldr     x0, [x19], #8
        rev     x0, x0
        bl      kputx
        subs    w20, w20, #1
        b.ne    2b
        KPUTS   "\n"
        LEAVE
7:      ADRL    x0, s_no_mem
        bl      plat_fatal
8:      ADRL    x0, s_no_key
        bl      plat_fatal
        .size tls_init, . - tls_init
        .ltorg

        // TL_OF reg, tcb: a connection's record here. Clobbers x16
        .macro  TL_OF reg, tcb
        ADRL    x16, g_tcbs
        sub     \reg, \tcb, x16
        ADRL    x16, g_tls
        add     \reg, x16, \reg, lsr #TL_SHIFT
        .endm

// tls_text(x0 = tcb) -> x0 = the request as far as it came, x1 = its length
        .type tls_text, %function
tls_text:
        TL_OF   x9, x0
        ldp     x0, x1, [x9, #TL_TEXT]
        ret
        .size tls_text, . - tls_text

// ----------------------------------------------------------------------------
// What the library asks for
// ----------------------------------------------------------------------------

// pool_use(x0 = pool): empty it, and take memory from it from now on. Clobbers x0-x2, x9-x11
pool_use:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        str     x0, [sp, #16]
        mov     w1, #0
        ldr     x2, =TLS_POOL
        bl      k_memset                        // nothing of the last connection stays
        ldr     x0, [sp, #16]
        ldr     x9, =TLS_POOL - B_HEAD
        str     x9, [x0, #B_SIZE]
        add     x9, x0, x9                      // the end: size 0
        mov     x10, #1
        str     x10, [x9, #B_TAKEN]
        STG     x0, g_tls_pool
        ldp     x29, x30, [sp], #32
        ret

// tls_alloc(x0 = bytes, x1 = align) -> x0, or 0: the first free block that is
// long enough. Free ones that follow each other become one on the way.
        .type tls_alloc, %function
tls_alloc:
        cmp     x1, #B_HEAD
        b.hi    8f
        ldr     x9, =TLS_POOL
        cmp     x0, x9
        b.hi    8f
        add     x0, x0, #B_HEAD + 15
        and     x0, x0, #-16                    // the block needed
        LDG     x9, g_tls_pool
1:      ldr     x10, [x9, #B_SIZE]
        cbz     x10, 8f
        ldr     x11, [x9, #B_TAKEN]
        cbnz    x11, 4f
2:      add     x12, x9, x10
        ldr     x11, [x12, #B_TAKEN]
        cbnz    x11, 3f
        ldr     x11, [x12, #B_SIZE]
        add     x10, x10, x11
        str     x10, [x9, #B_SIZE]
        b       2b
3:      subs    x11, x10, x0
        b.lo    4f
        cmp     x11, #2 * B_HEAD                // the rest is a block of its own, if it is worth one
        b.lo    5f
        str     x0, [x9, #B_SIZE]
        add     x12, x9, x0
        stp     x11, xzr, [x12]
5:      mov     x11, #1
        str     x11, [x9, #B_TAKEN]
        add     x0, x9, #B_HEAD
        ret
4:      add     x9, x9, x10
        b       1b
8:      mov     x0, #0
        ret
        .size tls_alloc, . - tls_alloc

// tls_free(x0 = block, or 0)
        .type tls_free, %function
tls_free:
        cbz     x0, 1f
        stur    xzr, [x0, #B_TAKEN - B_HEAD]
1:      ret
        .size tls_free, . - tls_free

// tls_random(x0 = 32 bytes): from the CPU: RNDRRS, which is seeded anew for each number, or RNDR if
// that has nothing for long. Not 0, nor all ones, nor the same twice: CPUs have given each and
// called it random. On a CPU without them, from HMAC_DRBG (tls_draw). No other source: without
// one of them there is no key and no connection.
        .type tls_random, %function
tls_random:
        LDG     x9, g_tls_rndr
        cbz     x9, tls_draw
        mov     x1, #0
        mov     x2, #0                          // the word before
1:      mov     w3, #0                          // tries
2:      mrs     x4, s3_3_c2_c4_1                // RNDRRS: Z set = nothing
        b.eq    3f
        add     x5, x4, #1
        cmp     x5, #1                          // 0 or all ones
        b.ls    3f
        cmp     x4, x2
        b.ne    6f
3:      yield
        add     w3, w3, #1
        cmp     w3, #1000
        b.lo    2b
        mov     w3, #0
4:      mrs     x4, s3_3_c2_c4_0                // RNDR
        b.eq    5f
        add     x5, x4, #1
        cmp     x5, #1
        b.ls    5f
        cmp     x4, x2
        b.ne    6f
5:      add     w3, w3, #1
        cmp     w3, #1000
        b.lo    4b
        b       tls_abort
6:      mov     x2, x4
        str     x4, [x0, x1, lsl #3]
        add     x1, x1, #1
        cmp     x1, #4
        b.lo    1b
        ret
        .size tls_random, . - tls_random

        .type tls_time, %function
tls_time:
        b       plat_unix_time
        .size tls_time, . - tls_time

// tls_guard(x16 = function, its arguments in place) -> x0 = what it returns, or DIED. The stack
// that the call has used is cleared: HACL* leaves expanded keys there, and a signature its nonce
tls_guard:
        ENTER
        mov     x9, sp
        STG     x9, g_tls_back, x17
        blr     x16
.Lback: mov     x10, sp
        sub     x9, x10, #TLS_STACK
1:      stp     xzr, xzr, [x9], #16             // (an interrupt of the firmware's uses the same bytes, and is
        cmp     x9, x10                         // done with them after)
        b.lo    1b
        STG     xzr, g_tls_back
        LEAVE
        .size tls_guard, . - tls_guard

        .type tls_abort, %function
tls_abort:
        LDG     x9, g_tls_back
        cbz     x9, 1f
        mov     sp, x9
        mov     x0, #DIED
        b       .Lback
1:      ADRL    x9, g_tls_out + TLS_OUT         // outside a call: can't be
        mov     sp, x9
        ADRL    x0, s_lost
        bl      plat_fatal
        .size tls_abort, . - tls_abort

// ----------------------------------------------------------------------------
// A connection
// ----------------------------------------------------------------------------

// tls_new(x0 = tcb): the first look at a connection. -> x0 = 0, or 1: no
        .type tls_new, %function
tls_new:
        ENTER
        TL_OF   x19, x0
        str     xzr, [x19, #TL_STATE]
        str     xzr, [x19, #TL_TEXT_LEN]
        stp     xzr, xzr, [x19, #TL_TURNS]      // and TL_SEEN
        ldr     x0, [x19, #TL_POOL]
        bl      pool_use
        LDG     x0, g_tls_server
        CALL    tls_accept
        cmn     x0, #2
        b.eq    8f
        str     x0, [x19, #TL_CONN]
        mov     x9, #TLS_HELLO
        str     x9, [x19, #TL_STATE]
        mov     x0, #0
        b       9f
8:      mov     x0, #1
9:      LEAVE
        .size tls_new, . - tls_new

// tls_turn(): at the start of a round, the next TLS_TURNS connections after the last one
// whose handshakes have something new to read. (Those that ended are TLS_OVER.)
        .type tls_turn, %function
tls_turn:
        LDG     x9, g_tls_last
        ADRL    x10, g_tls
        ADRL    x11, g_tcbs
        mov     x12, #0                         // a bit for each that has its turn
        mov     w13, #TLS_TURNS
        mov     w14, #TCP_MAX_CONN
1:      add     x9, x9, #1
        and     x9, x9, #TCP_MAX_CONN - 1
        add     x15, x10, x9, lsl #6            // TL_SIZE
        ldr     x1, [x15, #TL_STATE]
        cmp     x1, #TLS_HELLO
        b.ne    2f
        ldr     x1, [x15, #TL_SEEN]
        add     x15, x11, x9, lsl #(6 + TL_SHIFT)
        ldr     w2, [x15, #T_STATE]
        cmp     w2, #TS_OPEN
        b.ne    2f
        ldr     x2, [x15, #T_RX_LEN]
        cmp     x2, x1
        b.eq    2f
        mov     x1, #1
        lsl     x1, x1, x9
        orr     x12, x12, x1
        STG     x9, g_tls_last
        subs    w13, w13, #1
        b.eq    3f
2:      subs    w14, w14, #1
        b.ne    1b
3:      STG     x12, g_tls_turn
        ret
        .size tls_turn, . - tls_turn

// tls_pump(x0 = tcb): what TCP has, as far as it goes. -> x0 = 1: there may be
// more of the request (tls_text), 0: not yet, 2: not yet, and not for want of the
// client: its handshake waits for a turn, -1: the connection is over
// x19 = tcb, x20 = its record here, x21 = g_tls_step, w22 = what tls_step says
        .type tls_pump, %function
tls_pump:
        ENTER
        mov     x19, x0
        TL_OF   x20, x0
        ldr     x9, [x20, #TL_STATE]
        cmp     x9, #TLS_HELLO
        b.lo    .Lpu_over
        cmp     x9, #TLS_OVER
        b.eq    .Lpu_over
        ldr     x10, [x19, #T_RX_LEN]
        cbz     x10, .Lpu_idle
        cmp     x9, #TLS_HELLO
        b.ne    1f
        ldr     x9, [x20, #TL_SEEN]             // nothing new: it's the client that keeps us waiting
        cmp     x9, x10
        b.eq    .Lpu_idle
        ADRL    x9, g_tls                       // a handshake waits for its turn
        sub     x9, x20, x9
        lsr     x9, x9, #6
        LDG     x10, g_tls_turn
        lsr     x10, x10, x9
        tbz     x10, #0, .Lpu_later
        ldr     x9, [x20, #TL_TURNS]
        cmp     x9, #2
        b.hs    1f
        add     x9, x9, #1
        str     x9, [x20, #TL_TURNS]
1:      // room for all that this call can say: a handshake's answer, or an alert
        ldr     x9, [x19, #T_TX_LEN]
        mov     x10, #TCP_TX_SIZE - TLS_OUT
        cmp     x9, x10
        b.hi    .Lpu_idle
        ldr     x9, [x20, #TL_POOL]
        STG     x9, g_tls_pool
        ADRL    x21, g_tls_step
        ldp     x9, x10, [x19, #T_RX]           // and T_RX_LEN
        stp     x9, x10, [x21, #SP_IN]
        ADRL    x9, g_tls_out
        mov     x10, #TLS_OUT
        stp     x9, x10, [x21, #SP_OUT]
        ldp     x9, x10, [x20, #TL_TEXT]        // and TL_TEXT_LEN
        add     x9, x9, x10
        mov     x11, #TCP_RX_SIZE
        sub     x10, x11, x10
        stp     x9, x10, [x21, #SP_TEXT]
        ldr     x0, [x20, #TL_CONN]
        mov     x1, x21
        CALL    tls_step
        cmn     x0, #2                          // (tls_step's own are 32 bits wide)
        b.eq    .Lpu_died
        mov     w22, w0
        // what it took leaves the front of the buffer
        ldp     x0, x2, [x19, #T_RX]
        ldr     x9, [x21, #SP_USED]
        sub     x2, x2, x9
        str     x2, [x19, #T_RX_LEN]
        str     x2, [x20, #TL_SEEN]
        cbz     x9, 2f
        add     x1, x0, x9
        bl      k_memcpy
2:      ldr     x9, [x21, #SP_TEXT_LEN]
        ldr     x10, [x20, #TL_TEXT_LEN]
        add     x10, x10, x9
        str     x10, [x20, #TL_TEXT_LEN]
        ldr     x2, [x21, #SP_OUT_LEN]
        cbz     x2, 3f
        ldp     x0, x9, [x19, #T_TX]            // and T_TX_LEN
        add     x0, x0, x9
        add     x9, x9, x2
        str     x9, [x19, #T_TX_LEN]
        ADRL    x1, g_tls_out
        bl      k_memcpy
        mov     x0, x19
        bl      tcp_flush
3:      cmp     w22, #STEP_WAIT
        b.lt    .Lpu_failed
        b.eq    .Lpu_wait
        mov     x9, #TLS_OPEN
        str     x9, [x20, #TL_STATE]
        cmp     w22, #STEP_ENDED
        b.ne    4f
        ldr     w9, [x19, #T_FLAGS]             // as when TCP's other end has closed its side
        orr     w9, w9, #TF_FIN_RCVD
        str     w9, [x19, #T_FLAGS]
4:      mov     x0, #1
        b       9f
.Lpu_later:                                     // the client's time begins when it is its turn again.
        ldr     x9, [x20, #TL_TURNS]            // Twice, as a handshake takes: not for one that comes
        cmp     x9, #2                          // byte by byte
        b.hs    .Lpu_idle
        bl      plat_clock_ns
        str     x0, [x19, #H_START]
        mov     x0, #2
        b       9f
.Lpu_idle:
        ldr     x0, [x20, #TL_STATE]            // 1 with TLS_OPEN, 0 in the handshake
        sub     x0, x0, #1
        b       9f
.Lpu_wait:
        ldr     x9, [x19, #T_RX_LEN]            // full, and no record in it: can't be
        mov     x10, #TCP_RAW_SIZE
        cmp     x9, x10
        b.hs    .Lpu_died
        mov     x0, #0
        b       9f
.Lpu_failed:                                    // the alert is on its way
        mov     x9, #TLS_OVER
        str     x9, [x20, #TL_STATE]
.Lpu_over:
        mov     x0, #-1
        b       9f
.Lpu_died:
        mov     x9, #TLS_OVER
        str     x9, [x20, #TL_STATE]
        mov     x0, x19
        bl      tcp_reset
        mov     x0, #-1
9:      LEAVE
        .size tls_pump, . - tls_pump

// tls_tx(x0 = tcb, x1 = text, x2 = length) -> x0 = bytes taken (maybe 0): what
// tcp_write is in these images. Less than all of it only when T_TX is full.
// x19 = tcb, x20 = its record here, x21 = text, x22 = left, x23 = this record's, x24 = taken
        .type tls_tx, %function
tls_tx:
        ENTER
        mov     x19, x0
        TL_OF   x20, x0
        mov     x21, x1
        mov     x22, x2
        mov     x24, #0
        cbz     x22, 8f
        ldr     w9, [x19, #T_FLAGS]
        tbnz    w9, #4, 8f                      // TF_DEAD
        ldr     x9, [x20, #TL_STATE]
        cmp     x9, #TLS_OPEN
        b.ne    7f                              // nobody to say it to: never in the clear
1:      // as much as fits, with room kept for the last word (tls_bye) and an alert
        ldr     x9, [x19, #T_TX_LEN]
        mov     x5, #TCP_TX_SIZE - TLS_LAST
        sub     x5, x5, x9
        subs    x23, x5, #2 * TLS_MORE          // two records at the most (tls_room)
        b.le    6f
        mov     x9, #16384
        cmp     x23, x9
        csel    x23, x23, x9, lo
        cmp     x23, x22
        csel    x23, x23, x22, lo
        mov     x1, x21
        mov     x2, x23
        mov     w3, #0
        bl      tls_say
        cbz     x0, 7f
        add     x24, x24, x23
        add     x21, x21, x23
        subs    x22, x22, x23
        b.ne    1b
6:      cbz     x24, 8f
        mov     x0, x19
        bl      tcp_flush
        b       8f
7:      mov     x24, #0
        mov     x9, #TLS_OVER
        str     x9, [x20, #TL_STATE]
        mov     x0, x19
        bl      tcp_reset
8:      mov     x0, x24
        LEAVE
        .size tls_tx, . - tls_tx

// tls_say(x19 = tcb, x20 = its record, x1 = text, x2 = length, w3 = 1: and no more,
// x5 = room): encrypt it behind what T_TX has. -> x0 = 0: it failed
tls_say:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     x9, [x20, #TL_POOL]
        STG     x9, g_tls_pool
        ldp     x4, x9, [x19, #T_TX]            // and T_TX_LEN
        add     x4, x4, x9
        ldr     x0, [x20, #TL_CONN]
        CALL    tls_write
        cmn     x0, #2
        b.eq    1f
        ldr     x9, [x19, #T_TX_LEN]
        add     x9, x9, x0
        str     x9, [x19, #T_TX_LEN]
        b       2f
1:      mov     x0, #0
2:      ldp     x29, x30, [sp], #16
        ret
        .size tls_say, . - tls_say

// tls_bye(x0 = tcb): tcp_close is about to end the connection. Without this
// word the other side can't tell the end of an answer from one that was cut off.
// Then tls_forget.
        .type tls_bye, %function
tls_bye:
        ENTER
        mov     x19, x0
        TL_OF   x20, x0
        ldr     x9, [x20, #TL_STATE]
        cmp     x9, #TLS_OPEN
        b.ne    1f
        ldr     w9, [x19, #T_FLAGS]
        tbnz    w9, #4, 1f                      // TF_DEAD
        mov     x1, x20                         // no text: the length is 0
        mov     x2, #0
        mov     w3, #1
        ldr     x9, [x19, #T_TX_LEN]
        mov     x5, #TCP_TX_SIZE
        sub     x5, x5, x9
        bl      tls_say
1:      mov     x0, x19
        bl      tls_forget
        LEAVE
        .size tls_bye, . - tls_bye

// tls_forget(x0 = tcb): the connection is over, and the application is done with it
// (tls_bye, tcp_abort). Its keys and its request go now, not when somebody else takes the place.
// The request is in TL_TEXT, and in T_RX too, where it was decrypted in place.
        .type tls_forget, %function
tls_forget:
        ENTER
        mov     x19, x0
        TL_OF   x20, x0
        str     xzr, [x20, #TL_CONN]
        ldr     x9, [x20, #TL_STATE]
        cbz     x9, 1f                          // never looked at: nothing there
        mov     x9, #TLS_OVER
        str     x9, [x20, #TL_STATE]
        ldr     x0, [x20, #TL_POOL]
        bl      pool_use
        ldr     x0, [x19, #T_RX]
        mov     w1, #0
        mov     x2, #TCP_RAW_SIZE
        bl      k_memset
        ldp     x0, x2, [x20, #TL_TEXT]         // a call that ended in tls_abort may have written more
        mov     x9, #TCP_RAW_SIZE               // than was counted, but no more than T_RX holds
        add     x2, x2, x9
        mov     x9, #TCP_RX_SIZE
        cmp     x2, x9
        csel    x2, x2, x9, lo
        mov     w1, #0
        bl      k_memset
        str     xzr, [x20, #TL_TEXT_LEN]
1:      LEAVE
        .size tls_forget, . - tls_forget
        .ltorg

        .section .rodata
        .balign 8
guid_rng:                                       // EFI_RNG_PROTOCOL 3152bca5-eade-433d-862e-c01cdc291f44
        .long   0x3152BCA5
        .short  0xEADE, 0x433D
        .byte   0x86, 0x2E, 0xC0, 0x1C, 0xDC, 0x29, 0x1F, 0x44
s_no_random:    .asciz "tls: this CPU has no RNDR and the firmware no random numbers (EFI_RNG_PROTOCOL), and HTTPS needs them\n"
s_no_mem:       .asciz "tls: not enough memory\n"
s_no_key:       .asciz "tls: the key or the certificate could not be made\n"
s_lost:         .asciz "tls: a fault outside a call\n"
s_rndr:         .asciz "the CPU's (RNDR)\n"
s_firmware:     .asciz "the firmware's at this start (EFI_RNG_PROTOCOL), and HMAC_DRBG from them\n"

        .bss
        .balign 16
g_tls:          .skip TCP_MAX_CONN * TL_SIZE
g_tls_step:     .skip SP_SIZE
g_tls_turn:     .quad 0                         // tls_turn: a bit for each connection,
g_tls_last:     .quad 0                         // and the number of the last one
g_tls_server:   .quad 0
g_tls_pool:     .quad 0                         // where tls_alloc takes memory from
g_tls_back:     .quad 0                         // tls_guard's stack, 0 outside
g_tls_rndr:     .quad 0                         // not 0: the CPU has RNDR
g_tls_info:     .skip TLS_INFO + 5
g_tls_ips:      .skip 8
g_tls_sha:      .skip 32
g_tls_seed:     .skip 2 * SEED
g_tls_cert:     .skip CERT_MAX
        .balign 16
g_tls_out:      .skip TLS_OUT
g_tls_keep:     .skip TLS_POOL                  // the key and the server's settings, for good
