// ============================================================================
// sha256.s -- SHA-256 (FIPS 180-4) for replay receipts (receipt.s): a
// fingerprint of public data, no keys and no secrets.
//
//   sha256_init(x0 = ctx)                       ctx: SHA_SIZE bytes, 8-aligned
//   sha256_update(x0 = ctx, x1 = bytes, x2 = n) any lengths, in order
//   sha256_final(x0 = ctx, x1 = out)            32 bytes; ctx is used up
//   g_sha_hw: 0 not looked at yet, 1 plain instructions, 2 the ARMv8 SHA2
//             instructions (ID_AA64ISAR0_EL1, at the first block)
//
// No platform calls, so the file also links into a Linux test program
// (aarch64/baremetal/tests/sha256_drv.s; Linux answers the ID register read
// for a program). Clobbers x0-x17 and v0-v5, v16-v19.
// ============================================================================

        .arch   armv8.2-a+crypto

        .equ    SC_H,           0               // u32 x 8
        .equ    SC_LEN,         32              // bytes so far
        .equ    SC_BUF,         40              // the bytes of an unfinished block
                                                // SHA_SIZE (bm.inc): 104
        .macro  ADRS reg, sym
        adrp    \reg, \sym
        add     \reg, \reg, :lo12:\sym
        .endm

        .text
        .global sha256_init, sha256_update, sha256_final, g_sha_hw

        .type sha256_init, %function
sha256_init:
        ADRS    x9, sha_h0
        ldp     q0, q1, [x9]
        stp     q0, q1, [x0]
        str     xzr, [x0, #SC_LEN]
        ret
        .size sha256_init, . - sha256_init

        .type sha256_update, %function
sha256_update:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        str     x21, [sp, #32]
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        ldr     x9, [x19, #SC_LEN]
        add     x10, x9, x21
        str     x10, [x19, #SC_LEN]
        ands    x9, x9, #63
        b.eq    3f
        add     x11, x19, #SC_BUF               // fill the unfinished block first
1:      cbz     x21, 6f
        ldrb    w12, [x20], #1
        strb    w12, [x11, x9]
        sub     x21, x21, #1
        add     x9, x9, #1
        cmp     x9, #64
        b.lo    1b
        mov     x0, x19
        mov     x1, x11
        mov     x2, #1
        bl      blocks
3:      lsr     x2, x21, #6                     // whole blocks where they lie
        cbz     x2, 4f
        mov     x0, x19
        mov     x1, x20
        add     x20, x20, x2, lsl #6
        bl      blocks
4:      and     x21, x21, #63                   // the rest
        add     x11, x19, #SC_BUF
5:      cbz     x21, 6f
        ldrb    w12, [x20], #1
        strb    w12, [x11], #1
        sub     x21, x21, #1
        b       5b
6:      ldp     x19, x20, [sp, #16]
        ldr     x21, [sp, #32]
        ldp     x29, x30, [sp], #48
        ret
        .size sha256_update, . - sha256_update

        .type sha256_final, %function
sha256_final:
        stp     x29, x30, [sp, #-32]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        mov     x19, x0
        mov     x20, x1
        ldr     x9, [x19, #SC_LEN]
        and     x9, x9, #63
        add     x11, x19, #SC_BUF
        mov     w12, #0x80
        strb    w12, [x11, x9]
        add     x9, x9, #1
        cmp     x9, #56
        b.ls    2f
1:      cmp     x9, #64                         // no room for the length: one more block
        b.hs    11f
        strb    wzr, [x11, x9]
        add     x9, x9, #1
        b       1b
11:     mov     x0, x19
        mov     x1, x11
        mov     x2, #1
        bl      blocks
        add     x11, x19, #SC_BUF
        mov     x9, #0
2:      cmp     x9, #56
        b.hs    3f
        strb    wzr, [x11, x9]
        add     x9, x9, #1
        b       2b
3:      ldr     x10, [x19, #SC_LEN]             // the length in bits, big-endian
        lsl     x10, x10, #3
        rev     x10, x10
        str     x10, [x11, #56]
        mov     x0, x19
        mov     x1, x11
        mov     x2, #1
        bl      blocks
        mov     x9, #0
4:      ldr     w10, [x19, x9]
        rev     w10, w10
        str     w10, [x20, x9]
        add     x9, x9, #4
        cmp     x9, #32
        b.lo    4b
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #32
        ret
        .size sha256_final, . - sha256_final

// blocks(x0 = state, x1 = data, x2 = blocks, at least 1). Leaf.
        .type blocks, %function
blocks:
        ADRS    x9, g_sha_hw
        ldr     w10, [x9]
        cmp     w10, #1
        b.eq    blocks_plain
        b.hi    blocks_sha2
        mrs     x11, id_aa64isar0_el1           // the first time: the SHA2 field
        ubfx    x11, x11, #12, #4
        cmp     x11, #0
        cset    w10, ne
        add     w10, w10, #1
        str     w10, [x9]
        b       blocks

// ---- with the SHA2 instructions: v16, v17 = state, v0-v3 the schedule ----
        .macro  R4 i, w0, w1, w2, w3
        ld1     {v5.4s}, [x9], #16
        add     v5.4s, v5.4s, \w0\().4s        // W + K
        .if     \i < 12
        sha256su0 \w0\().4s, \w1\().4s
        .endif
        mov     v4.16b, v16.16b
        sha256h q16, q17, v5.4s
        sha256h2 q17, q4, v5.4s
        .if     \i < 12
        sha256su1 \w0\().4s, \w2\().4s, \w3\().4s
        .endif
        .endm
blocks_sha2:
        ld1     {v16.4s, v17.4s}, [x0]
1:      ADRS    x9, sha_k
        ld1     {v0.16b, v1.16b, v2.16b, v3.16b}, [x1], #64
        rev32   v0.16b, v0.16b
        rev32   v1.16b, v1.16b
        rev32   v2.16b, v2.16b
        rev32   v3.16b, v3.16b
        mov     v18.16b, v16.16b
        mov     v19.16b, v17.16b
        .irp    i, 0, 4, 8, 12
        R4      \i, v0, v1, v2, v3
        R4      \i, v1, v2, v3, v0
        R4      \i, v2, v3, v0, v1
        R4      \i, v3, v0, v1, v2
        .endr
        add     v16.4s, v16.4s, v18.4s
        add     v17.4s, v17.4s, v19.4s
        subs    x2, x2, #1
        b.ne    1b
        st1     {v16.4s, v17.4s}, [x0]
        ret

// ---- without them: W[0..63] on the stack, a..h in w3-w8, w10, w11 ----
blocks_plain:
        sub     sp, sp, #256
1:      mov     x9, #0
2:      ldr     w12, [x1], #4
        rev     w12, w12
        str     w12, [sp, x9]
        add     x9, x9, #4
        cmp     x9, #64
        b.lo    2b
3:      add     x13, sp, x9
        ldr     w12, [x13, #-60]                // s0 = ror 7 ^ ror 18 ^ shr 3
        ror     w14, w12, #7
        eor     w14, w14, w12, ror #18
        eor     w14, w14, w12, lsr #3
        ldr     w12, [x13, #-8]                 // s1 = ror 17 ^ ror 19 ^ shr 10
        ror     w15, w12, #17
        eor     w15, w15, w12, ror #19
        eor     w15, w15, w12, lsr #10
        add     w14, w14, w15
        ldr     w12, [x13, #-64]
        add     w14, w14, w12
        ldr     w12, [x13, #-28]
        add     w14, w14, w12
        str     w14, [x13]
        add     x9, x9, #4
        cmp     x9, #256
        b.lo    3b
        ldp     w3, w4, [x0]
        ldp     w5, w6, [x0, #8]
        ldp     w7, w8, [x0, #16]
        ldp     w10, w11, [x0, #24]
        ADRS    x17, sha_k
        mov     x9, #0
4:      ror     w12, w7, #6                     // S1(e)
        eor     w12, w12, w7, ror #11
        eor     w12, w12, w7, ror #25
        and     w13, w7, w8                     // ch(e, f, g)
        bic     w14, w10, w7
        orr     w13, w13, w14
        add     w12, w12, w13
        add     w12, w12, w11
        ldr     w13, [x17, x9]
        add     w12, w12, w13
        ldr     w13, [sp, x9]
        add     w12, w12, w13                   // t1
        ror     w13, w3, #2                     // S0(a)
        eor     w13, w13, w3, ror #13
        eor     w13, w13, w3, ror #22
        and     w14, w3, w4                     // maj(a, b, c)
        and     w15, w3, w5
        eor     w14, w14, w15
        and     w15, w4, w5
        eor     w14, w14, w15
        add     w13, w13, w14                   // t2
        mov     w11, w10
        mov     w10, w8
        mov     w8, w7
        add     w7, w6, w12
        mov     w6, w5
        mov     w5, w4
        mov     w4, w3
        add     w3, w12, w13
        add     x9, x9, #4
        cmp     x9, #256
        b.lo    4b
        ldp     w12, w13, [x0]
        add     w3, w3, w12
        add     w4, w4, w13
        stp     w3, w4, [x0]
        ldp     w12, w13, [x0, #8]
        add     w5, w5, w12
        add     w6, w6, w13
        stp     w5, w6, [x0, #8]
        ldp     w12, w13, [x0, #16]
        add     w7, w7, w12
        add     w8, w8, w13
        stp     w7, w8, [x0, #16]
        ldp     w12, w13, [x0, #24]
        add     w10, w10, w12
        add     w11, w11, w13
        stp     w10, w11, [x0, #24]
        subs    x2, x2, #1
        b.ne    1b
        add     sp, sp, #256
        ret
        .size blocks, . - blocks

        .section .rodata
        .balign 16
sha_k:
        .word   0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5
        .word   0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5
        .word   0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3
        .word   0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174
        .word   0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc
        .word   0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da
        .word   0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7
        .word   0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967
        .word   0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13
        .word   0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85
        .word   0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3
        .word   0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070
        .word   0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5
        .word   0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3
        .word   0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208
        .word   0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
sha_h0:
        .word   0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a
        .word   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19

        .data
        .balign 4
g_sha_hw:       .word 0
