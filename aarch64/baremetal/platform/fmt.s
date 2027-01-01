// ============================================================================
// fmt.s -- numbers as the Go server prints them, and its exp, for the
// embeddings and rerank answers (vec.s). AAPCS64; no platform calls, so the
// file also links into a Linux test program (tests/fmt_test.py).
//
//   fmt_g32(w0 = float32 bits, x1 = dst) -> x0 = end
//       strconv.AppendFloat(float64(x), 'g', -1, 32): the shortest digits
//       that read back as the same float32, %e below 1e-4 and from 1e21
//   fmt_json64(x0 = float64 bits, x1 = dst) -> x0 = end
//       encoding/json's float64: the shortest digits, %f from 1e-6 below
//       1e21, else %e with a one-digit exponent where it has one
//   exp_exact(d0) -> d0
//       e**d0 as server/exp.go's exactExp (Go's arm64 math.Exp)
//
// The shortest digits are strconv's own algorithm (ftoaryu.go,
// ryuFtoaShortest), step for step, on its table of powers of ten (pow10.inc,
// scripts/gen_pow10.py), so the bytes are the server's.
// ============================================================================

        .text
        .global fmt_g32, fmt_json64, exp_exact, pow10

// ----------------------------------------------------------------------------
// Ryu state, in x19-x28 of ryu_shortest's callers:
//   x19 = digit buffer start (the slice d.d; advances when leading digits go)
//   x20 = nd, x21 = dp
// ----------------------------------------------------------------------------

// div10(x0) -> x0 = x0 / 10, x1 = x0 % 10 (unsigned 64). Leaf; x9.
div10:
        mov     x9, #10
        udiv    x1, x0, x9
        msub    x9, x1, x9, x0
        mov     x0, x1
        mov     x1, x9
        ret

// ryu_digits32(w0 = lower, w1 = central, w2 = upper, w3 = c0, w4 = cup,
// x5 = endindex): ryuDigits32. Leaf; x0-x17.
ryu_digits32:
        cbnz    w2, 1f
        add     x21, x5, #1                     // upper 0: dp = endindex + 1
        ret
1:      mov     x6, #0                          // trimmed
        mov     x7, #0                          // cNextDigit
        mov     w15, #10
2:      cbz     w2, 5f
        add     w8, w0, #9
        udiv    w8, w8, w15                     // l = (lower + 9) / 10
        udiv    w10, w1, w15                    // c = central / 10
        msub    w11, w10, w15, w1               // cdigit
        udiv    w12, w2, w15                    // u = upper / 10
        cmp     w8, w12
        b.hi    5f                              // l > u
        add     w13, w10, #1                    // l == c + 1 && c < u: c++, cdigit 0, cup false
        cmp     w8, w13
        b.ne    3f
        cmp     w10, w12
        b.hs    3f
        add     w10, w10, #1
        mov     w11, #0
        mov     w4, #0
3:      add     x6, x6, #1
        cmp     x7, #0                          // c0 = c0 && cNextDigit == 0
        csel    w3, w3, wzr, eq
        mov     x7, x11
        mov     w0, w8
        mov     w1, w10
        mov     w2, w12
        b       2b
5:      cbz     x6, 6f                          // trimmed: cup from the last trimmed digit
        mov     w4, #1
        cmp     x7, #5
        b.hi    6f
        mov     w4, #0
        b.lo    6f
        mov     w4, #1                          // exactly 5: up unless c0 and central even
        cbz     w3, 6f
        and     w4, w1, #1
6:      cmp     w1, w2
        b.hs    7f
        cbz     w4, 7f
        add     w1, w1, #1
7:      sub     x5, x5, x6                      // endindex -= trimmed
        mov     x9, x1                          // v
        mov     x10, x5                         // n
8:      cmp     x10, x20
        b.le    9f
        mov     x11, #100
        udiv    x12, x9, x11
        msub    x13, x12, x11, x9               // v % 100
        mov     x11, #10
        udiv    x14, x13, x11
        msub    x16, x14, x11, x13
        add     w16, w16, #'0'
        add     w14, w14, #'0'
        strb    w16, [x19, x10]
        sub     x17, x10, #1
        strb    w14, [x19, x17]
        sub     x10, x10, #2
        mov     x9, x12
        b       8b
9:      cmp     x10, x20
        b.ne    10f
        add     w9, w9, #'0'
        strb    w9, [x19, x10]
10:     add     x20, x5, #1                     // nd = endindex + 1
        add     x21, x20, x6                    // dp = nd + trimmed
        ret

// ryu_digits(x0 = lower, x1 = central, x2 = upper, w3 = c0, w4 = cup):
// ryuDigits, then the trailing and leading zeros trimmed
ryu_digits:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     x9, =1000000000
        udiv    x10, x0, x9                     // lhi
        msub    x11, x10, x9, x0                // llo
        udiv    x12, x1, x9                     // chi
        msub    x13, x12, x9, x1                // clo
        udiv    x14, x2, x9                     // uhi
        msub    x15, x14, x9, x2                // ulo
        cbnz    x14, 1f
        mov     w0, w11                         // denormals: the low digits only
        mov     w1, w13
        mov     w2, w15
        mov     x5, #8
        bl      ryu_digits32
        b       4f
1:      cmp     x10, x14
        b.hs    2f
        cbz     x11, 11f                        // lhi < uhi: nine digits at once
        add     x10, x10, #1
11:     cmp     x13, #0
        csel    w3, w3, wzr, eq                 // c0 = c0 && clo == 0
        ldr     x9, =500000000
        cmp     x13, x9                         // cup = clo > 5e8 || (clo == 5e8 && cup)
        mov     w16, #1
        csel    w4, w16, w4, hi
        csel    w4, wzr, w4, lo
        mov     w0, w10
        mov     w1, w12
        mov     w2, w14
        mov     x5, #8
        bl      ryu_digits32
        add     x21, x21, #9
        b       4f
2:      mov     x20, #0                         // the high part's digits, then the low
        mov     x16, #9
        mov     x17, x12
        mov     x9, #10
3:      cbz     x17, 31f
        udiv    x10, x17, x9
        msub    x11, x10, x9, x17
        sub     x16, x16, #1
        add     w11, w11, #'0'
        strb    w11, [x19, x16]
        mov     x17, x10
        b       3b
31:     add     x19, x19, x16                   // d = d[n:]
        mov     x9, #9
        sub     x20, x9, x16                    // nd = 9 - n
        ldr     x9, =1000000000
        udiv    x10, x0, x9
        msub    x11, x10, x9, x0
        mov     w0, w11                         // llo, clo, ulo
        mov     w1, w13
        mov     w2, w15
        add     x5, x20, #8
        bl      ryu_digits32
4:      cbz     x20, 5f                         // trailing zeros
        sub     x9, x20, #1
        ldrb    w10, [x19, x9]
        cmp     w10, #'0'
        b.ne    5f
        mov     x20, x9
        b       4b
5:      cbz     x20, 6f                         // leading zeros
        ldrb    w10, [x19]
        cmp     w10, #'0'
        b.ne    6f
        sub     x20, x20, #1
        sub     x21, x21, #1
        add     x19, x19, #1
        b       5b
6:      ldp     x29, x30, [sp], #16
        ret

// div5(x0 = m, x1 = k) -> x0 = 1 if 5^k divides m (m 0: 1). Leaf; x9-x11.
div5:
        cbz     x0, 2f
        mov     x9, #5
1:      cbz     x1, 2f
        udiv    x10, x0, x9
        msub    x11, x10, x9, x0
        cbnz    x11, 3f
        mov     x0, x10
        sub     x1, x1, #1
        b       1b
2:      mov     x0, #1
        ret
3:      mov     x0, #0
        ret

// mulpow(x0 = m, x1 = e2, x2 = q, w3 = 32-bit) -> x0 = resM, x1 = resE,
// x2 = exact: mult64bitPow10 / mult128bitPow10. Leaf; x9-x15.
mulpow:
        cbnz    x2, 2f
        cbz     w3, 1f
        lsl     x0, x0, #6                      // P == 1<<63
        sub     x1, x1, #6
        mov     x2, #1
        ret
1:      lsl     x0, x0, #8                      // P == 1<<127
        sub     x1, x1, #8
        mov     x2, #1
        ret
2:      adrp    x9, pow10
        add     x9, x9, :lo12:pow10
        add     x10, x2, #348
        add     x9, x9, x10, lsl #4
        ldp     x10, x11, [x9]                  // low, high words
        ldr     x12, =108853                    // mulByLog10Log2(q) = (q * 108853) >> 15
        mul     x12, x2, x12
        asr     x12, x12, #15
        cbz     w3, 4f
        tbz     x2, #63, 3f                     // inverse powers rounded up
        add     x11, x11, #1
3:      mul     x13, x0, x11                    // lo
        umulh   x14, x0, x11                    // hi
        add     x1, x1, x12
        sub     x1, x1, #6                      // - 63 + 57
        lsl     x9, x14, #7
        orr     x0, x9, x13, lsr #57
        mov     w0, w0                          // uint32
        lsl     x13, x13, #7
        cmp     x13, #0
        cset    x2, eq
        ret
4:      tbz     x2, #63, 5f
        add     x10, x10, #1                    // pow[0] += 1 (no carry, as strconv)
5:      add     x1, x1, x12
        sub     x1, x1, #8                      // - 127 + 119
        mul     x13, x0, x10                    // l0
        umulh   x14, x0, x10                    // l1
        mul     x15, x0, x11                    // h0
        umulh   x9, x0, x11                     // h1
        adds    x14, x14, x15                   // mid
        adc     x9, x9, xzr
        lsl     x9, x9, #9
        orr     x0, x9, x14, lsr #55
        lsl     x14, x14, #9
        orr     x14, x14, x13
        cmp     x14, #0
        cset    x2, eq
        ret

// ryu_shortest(x0 = mant, x1 = exp (signed), w2 = 1 for float32, x3 = buffer
// of 32 bytes) -> x19 = digits, x20 = nd, x21 = dp: ryuFtoaShortest.
// Clobbers x0-x17, x22-x28.
ryu_shortest:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x19, x3
        mov     x20, #0
        mov     x21, #0
        cbz     x0, .Lrs_ret
        mov     x22, x0                         // mant
        mov     x23, x1                         // exp
        mov     w24, w2                         // float32
        cmp     x23, #0                         // an exact integer with fewer bits
        b.gt    1f
        rbit    x9, x22
        clz     x9, x9                          // trailing zeros
        neg     x10, x23
        cmp     x9, x10
        b.lt    1f
        lsr     x0, x22, x10
        mov     x1, x0
        mov     x2, x0
        mov     w3, #1
        mov     w4, #0
        bl      ryu_digits
        b       .Lrs_ret
1:      // computeBounds
        mov     x9, #23
        mov     x10, #-127
        cbnz    w24, 2f
        mov     x9, #52
        mov     x10, #-1023
2:      mov     x11, #1
        lsl     x11, x11, x9
        add     x10, x10, #1
        sub     x10, x10, x9                    // bias + 1 - mantbits
        cmp     x22, x11
        b.ne    3f
        cmp     x23, x10
        b.eq    3f
        lsl     x25, x22, #2                    // border of an exponent
        sub     x25, x25, #1                    // lower
        lsl     x26, x22, #2                    // central
        add     x27, x26, #2                    // upper
        sub     x28, x23, #2                    // e2
        b       4f
3:      lsl     x26, x22, #1
        sub     x25, x26, #1
        add     x27, x26, #1
        sub     x28, x23, #1
4:      cbnz    x28, 5f
        mov     x0, x25
        mov     x1, x26
        mov     x2, x27
        mov     w3, #1
        mov     w4, #0
        bl      ryu_digits
        b       .Lrs_ret
5:      neg     x9, x28                         // q = mulByLog2Log10(-e2) + 1
        ldr     x10, =78913
        mul     x9, x9, x10
        asr     x9, x9, #18
        add     x9, x9, #1
        stp     x9, x28, [sp, #-48]!            // [sp] q, [sp, 8] e2
        str     x22, [sp, #40]
        mov     x0, x25
        mov     x1, x28
        mov     x2, x9
        mov     w3, w24
        bl      mulpow
        stp     x0, x2, [sp, #16]               // dl, dl0
        mov     x0, x26
        ldp     x2, x1, [sp]
        mov     w3, w24
        bl      mulpow
        mov     x22, x0                         // dc
        mov     x23, x2                         // dc0
        mov     x0, x27
        ldp     x2, x1, [sp]
        mov     w3, w24
        bl      mulpow
        mov     x24, x0                         // du
        mov     x28, x1                         // e2 of the last
        str     x2, [sp, #32]                   // du0
        ldr     x9, [sp]                        // q
        cmp     x9, #55                         // large positive powers: never exact
        b.le    6f
        str     xzr, [sp, #24]
        mov     x23, #0
        str     xzr, [sp, #32]
6:      tbz     x9, #63, 7f                     // -24 <= q < 0: maybe exact
        cmn     x9, #24
        b.lt    7f
        neg     x1, x9
        mov     x0, x25
        bl      div5
        cbz     x0, 61f
        mov     x9, #1
        str     x9, [sp, #24]
61:     ldr     x9, [sp]
        neg     x1, x9
        mov     x0, x26
        bl      div5
        cbz     x0, 62f
        mov     x23, #1
62:     ldr     x9, [sp]
        neg     x1, x9
        mov     x0, x27
        bl      div5
        cbz     x0, 7f
        mov     x9, #1
        str     x9, [sp, #32]
7:      neg     x9, x28                         // extra
        mov     x10, #1
        lsl     x10, x10, x9
        sub     x10, x10, #1                    // extraMask
        ldr     x11, [sp, #16]                  // dl
        and     x12, x11, x10                   // fracl
        lsr     x11, x11, x9
        and     x13, x22, x10                   // fracc
        lsr     x22, x22, x9                    // dc
        and     x14, x24, x10                   // fracu
        lsr     x24, x24, x9                    // du
        ldr     x15, [sp, #32]                  // du0
        ldr     x16, [sp, #40]                  // mant
        // uok = !du0 || fracu > 0; if du0 && fracu == 0: uok = mant even
        mov     x17, #1
        cbz     x15, 8f
        cbnz    x14, 8f
        mvn     x17, x16
        and     x17, x17, #1
8:      cbnz    x17, 9f
        sub     x24, x24, #1
9:      // cup
        sub     x1, x9, #1
        mov     x2, #1
        lsl     x2, x2, x1                      // 1 << (extra - 1)
        cbz     x23, 10f
        cmp     x13, x2                         // exact: above half, or half and dc odd
        cset    w4, hi
        b.ne    11f
        and     w4, w22, #1
        b       11f
10:     lsr     x3, x13, x1                     // truncated: the bit below
        cmp     x3, #1
        cset    w4, eq
11:     // lok = dl0 && fracl == 0 && mant even
        ldr     x3, [sp, #24]
        cbz     x3, 12f
        cbnz    x12, 12f
        tbnz    x16, #0, 12f
        b       13f
12:     add     x11, x11, #1
13:     // c0 = dc0 && fracc == 0
        mov     w3, #0
        cbz     x23, 14f
        cmp     x13, #0
        cset    w3, eq
14:     mov     x0, x11
        mov     x1, x22
        mov     x2, x24
        bl      ryu_digits
        ldr     x9, [sp]
        sub     x21, x21, x9                    // dp -= q
        add     sp, sp, #48
.Lrs_ret:
        ldp     x29, x30, [sp], #16
        ret
        .ltorg

// ----------------------------------------------------------------------------
// fmtE / fmtF of strconv. x19 digits, x20 nd, x21 dp; x0 dst, w1 neg, x2 prec
// -> x0 end. Leaf; x9-x13.
// ----------------------------------------------------------------------------
put_e:
        cbz     w1, 1f
        mov     w9, #'-'
        strb    w9, [x0], #1
1:      mov     w9, #'0'
        cbz     x20, 2f
        ldrb    w9, [x19]
2:      strb    w9, [x0], #1
        cbz     x2, 5f
        mov     w9, #'.'
        strb    w9, [x0], #1
        mov     x10, #1                         // i
        add     x11, x2, #1
        cmp     x20, x11
        csel    x11, x20, x11, lo               // m = min(nd, prec + 1)
3:      cmp     x10, x11
        b.hs    4f
        ldrb    w9, [x19, x10]
        strb    w9, [x0], #1
        add     x10, x10, #1
        b       3b
4:      cmp     x10, x2
        b.hi    5f
        mov     w9, #'0'
        strb    w9, [x0], #1
        add     x10, x10, #1
        b       4b
5:      mov     w9, #'e'
        strb    w9, [x0], #1
        sub     x10, x21, #1                    // exp = dp - 1, 0 for zero
        cmp     x20, #0
        csel    x10, xzr, x10, eq
        mov     w9, #'+'
        tbz     x10, #63, 6f
        mov     w9, #'-'
        neg     x10, x10
6:      strb    w9, [x0], #1
        mov     x12, #10
        cmp     x10, #10
        b.hs    7f
        mov     w9, #'0'
        strb    w9, [x0], #1
        add     w9, w10, #'0'
        strb    w9, [x0], #1
        ret
7:      cmp     x10, #100
        b.hs    8f
        udiv    x11, x10, x12
        msub    x13, x11, x12, x10
        add     w11, w11, #'0'
        strb    w11, [x0], #1
        add     w13, w13, #'0'
        strb    w13, [x0], #1
        ret
8:      mov     x9, #100
        udiv    x11, x10, x9
        msub    x10, x11, x9, x10
        add     w11, w11, #'0'
        strb    w11, [x0], #1
        udiv    x11, x10, x12
        msub    x13, x11, x12, x10
        add     w11, w11, #'0'
        strb    w11, [x0], #1
        add     w13, w13, #'0'
        strb    w13, [x0], #1
        ret

put_f:
        cbz     w1, 1f
        mov     w9, #'-'
        strb    w9, [x0], #1
1:      cmp     x21, #0
        b.le    4f
        cmp     x20, x21
        csel    x11, x20, x21, lo               // m = min(nd, dp)
        mov     x10, #0
2:      cmp     x10, x11
        b.hs    3f
        ldrb    w9, [x19, x10]
        strb    w9, [x0], #1
        add     x10, x10, #1
        b       2b
3:      cmp     x10, x21
        b.hs    5f
        mov     w9, #'0'
        strb    w9, [x0], #1
        add     x10, x10, #1
        b       3b
4:      mov     w9, #'0'
        strb    w9, [x0], #1
5:      cbz     x2, 8f
        mov     w9, #'.'
        strb    w9, [x0], #1
        mov     x10, #0
6:      cmp     x10, x2
        b.hs    8f
        mov     w9, #'0'
        add     x11, x21, x10                   // j = dp + i
        tbnz    x11, #63, 7f
        cmp     x11, x20
        b.hs    7f
        ldrb    w9, [x19, x11]
7:      strb    w9, [x0], #1
        add     x10, x10, #1
        b       6b
8:      ret

// NaN, +Inf, -Inf (strconv's spelling); x0 dst, w1 neg, x2 mantissa -> x0 end
put_special:
        cbz     x2, 1f
        mov     w9, #'N'
        strb    w9, [x0], #1
        mov     w9, #'a'
        strb    w9, [x0], #1
        mov     w9, #'N'
        strb    w9, [x0], #1
        ret
1:      mov     w9, #'+'
        cbz     w1, 2f
        mov     w9, #'-'
2:      strb    w9, [x0], #1
        mov     w9, #'I'
        strb    w9, [x0], #1
        mov     w9, #'n'
        strb    w9, [x0], #1
        mov     w9, #'f'
        strb    w9, [x0], #1
        ret

.macro  FMT_ENTER
        stp     x29, x30, [sp, #-128]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #32]
        stp     x23, x24, [sp, #48]
        stp     x25, x26, [sp, #64]
        stp     x27, x28, [sp, #80]
.endm
.macro  FMT_LEAVE
        ldp     x19, x20, [sp, #16]
        ldp     x21, x22, [sp, #32]
        ldp     x23, x24, [sp, #48]
        ldp     x25, x26, [sp, #64]
        ldp     x27, x28, [sp, #80]
        ldp     x29, x30, [sp], #128
        ret
.endm

// ----------------------------------------------------------------------------
        .type fmt_g32, %function
fmt_g32:
        FMT_ENTER
        sub     sp, sp, #32                     // the digit buffer
        str     x1, [sp, #32 + 96]              // dst
        lsr     w9, w0, #31
        str     x9, [sp, #32 + 104]             // neg
        ubfx    w10, w0, #23, #8                // exponent
        and     w11, w0, #0x7fffff              // mantissa
        cmp     w10, #255
        b.ne    1f
        mov     x0, x1
        mov     w1, w9
        mov     x2, x11
        bl      put_special
        b       9f
1:      cbnz    w10, 2f
        add     w10, w10, #1                    // denormal
        b       3f
2:      orr     w11, w11, #0x800000
3:      sub     x10, x10, #127                  // exp += bias
        sub     x1, x10, #23                    // exp - mantbits
        mov     x0, x11
        mov     w2, #1
        mov     x3, sp
        bl      ryu_shortest
        // 'g', shortest: %e when dp - 1 < -4 or >= 6
        ldr     x0, [sp, #32 + 96]
        ldr     x1, [sp, #32 + 104]
        sub     x9, x21, #1
        cmn     x9, #4
        b.lt    4f
        cmp     x9, #6
        b.ge    4f
        subs    x2, x20, x21                    // prec = max(nd - dp, 0)
        csel    x2, xzr, x2, lt
        bl      put_f
        b       9f
4:      sub     x2, x20, #1                     // prec = nd - 1
        bl      put_e
9:      add     sp, sp, #32
        FMT_LEAVE
        .size fmt_g32, . - fmt_g32

// ----------------------------------------------------------------------------
        .type fmt_json64, %function
fmt_json64:
        FMT_ENTER
        sub     sp, sp, #32
        str     x1, [sp, #32 + 96]
        lsr     x9, x0, #63
        str     x9, [sp, #32 + 104]
        ubfx    x10, x0, #52, #11
        and     x11, x0, #0xfffffffffffff
        mov     x9, #2047
        cmp     x10, x9
        b.ne    1f
        ldr     x0, [sp, #32 + 96]
        ldr     x1, [sp, #32 + 104]
        mov     x2, x11
        bl      put_special
        b       9f
1:      // 'e' when the magnitude is not zero and below 1e-6 or from 1e21
        mov     x12, #0
        and     x13, x0, #0x7fffffffffffffff
        cbz     x13, 11f
        fmov    d0, x13
        ldr     d1, =0x3EB0C6F7A0B5ED8D         // 1e-6
        fcmp    d0, d1
        b.lt    10f
        ldr     d1, =0x444B1AE4D6E2EF50         // 1e21
        fcmp    d0, d1
        b.lt    11f
10:     mov     x12, #1
11:     str     x12, [sp, #32 + 112]
        cbnz    x10, 2f
        add     x10, x10, #1
        b       3f
2:      orr     x11, x11, #0x10000000000000
3:      sub     x10, x10, #1023
        sub     x1, x10, #52
        mov     x0, x11
        mov     w2, #0
        mov     x3, sp
        bl      ryu_shortest
        ldr     x0, [sp, #32 + 96]
        ldr     x1, [sp, #32 + 104]
        ldr     x9, [sp, #32 + 112]
        cbnz    x9, 4f
        subs    x2, x20, x21
        csel    x2, xzr, x2, lt
        bl      put_f
        b       9f
4:      subs    x2, x20, #1
        csel    x2, xzr, x2, lt
        mov     x22, x0
        bl      put_e
        sub     x9, x0, x22                     // e-0d -> e-d
        cmp     x9, #4
        b.lo    9f
        ldurb   w9, [x0, #-4]
        cmp     w9, #'e'
        b.ne    9f
        ldurb   w9, [x0, #-3]
        cmp     w9, #'-'
        b.ne    9f
        ldurb   w9, [x0, #-2]
        cmp     w9, #'0'
        b.ne    9f
        ldurb   w9, [x0, #-1]
        sturb   w9, [x0, #-2]
        sub     x0, x0, #1
9:      add     sp, sp, #32
        FMT_LEAVE
        .size fmt_json64, . - fmt_json64
        .ltorg

// ----------------------------------------------------------------------------
// exp_exact(d0) -> d0: Go's arm64 math.Exp (math/exp_arm64.s), instruction for
// instruction. Leaf; d0-d7, d16-d24, x0-x8 (d8-d15 kept).
// ----------------------------------------------------------------------------
        .type exp_exact, %function
exp_exact:
        fcmp    d0, d0
        b.ne    9f                              // NaN: itself
        ldr     d1, =0x40862E42FEFA39EF         // Overflow 7.09782712893383973096e+02
        fcmp    d0, d1
        b.gt    7f
        ldr     d1, =0xC0874910D52D3051         // Underflow -7.45133219101941108420e+02
        fcmp    d0, d1
        b.lt    8f
        mov     x0, #0x3e30000000000000         // NearZero 2**-28
        fmov    d2, x0
        fabs    d3, d0
        fmov    d1, #1.0
        fcmp    d3, d2
        b.lt    6f
        ldr     d2, =0x3FF71547652B82FE         // Log2e
        fmov    d3, #0.5
        fnmsub  d4, d2, d0, d3                  // Log2e*x - 0.5
        fmadd   d3, d2, d0, d3                  // Log2e*x + 0.5
        fcmp    d0, #0.0
        fcsel   d3, d4, d3, lt                  // k
        fcvtzs  x1, d3
        scvtf   d3, x1
        ldr     d4, =0x3FE62E42FEE00000         // Ln2Hi
        ldr     d5, =0x3DEA39EF35793C76         // Ln2Lo
        fmsub   d4, d4, d3, d0                  // hi = x - k*Ln2Hi
        fmul    d5, d5, d3                      // lo = k*Ln2Lo
        fsub    d6, d4, d5                      // r = hi - lo
        fmul    d7, d6, d6                      // t = r*r
        ldr     d17, =0x3E66376972BEA4D0         // P5
        ldr     d18, =0xBEBBBD41C5D26BF1         // P4
        fmadd   d22, d17, d7, d18                 // P4+t*P5
        ldr     d19, =0x3F11566AAF25DE2C        // P3
        fmadd   d22, d22, d7, d19               // P3+t*(P4+t*P5)
        ldr     d20, =0xBF66C16C16BEBD93        // P2
        fmadd   d22, d22, d7, d20
        ldr     d21, =0x3FC5555555555555        // P1
        fmadd   d22, d22, d7, d21
        fmsub   d22, d22, d7, d6                // c = r - t*(P1+...)
        fmov    d23, #2.0
        fsub    d23, d23, d22
        fmul    d24, d22, d6
        fdiv    d24, d24, d23                   // (r*c)/(2-c)
        fsub    d24, d5, d24                    // lo-(r*c)/(2-c)
        fsub    d24, d24, d4                    // (lo-(r*c)/(2-c))-hi
        fsub    d16, d1, d24                    // y = 1-((lo-(r*c)/(2-c))-hi)
        // y * 2**k, as the assembly scales it
        fmov    x0, d16
        and     x2, x0, #0xfffffffffffff        // fraction
        lsr     x5, x0, #52                     // exponent
        add     x5, x5, x1
        cmp     x5, #1
        b.ge    1f
        add     x5, x5, #52                     // denormal
        mov     x8, #0x3cb0000000000000         // 2**-52
        fmov    d1, x8
1:      orr     x0, x2, x5, lsl #52
        fmov    d0, x0
        fmul    d0, d0, d1
        ret
6:      fadd    d0, d1, d0                      // 1 + x
9:      ret
7:      mov     x0, #0x7ff0000000000000
        fmov    d0, x0
        ret
8:      fmov    d0, xzr
        ret
        .size exp_exact, . - exp_exact
        .ltorg

        .section .rodata
        .balign 16
pow10:
.macro  P10_NOTE text:vararg
.endm
.macro  P10 low, high, q
        .quad   \low, \high
.endm
        .include "pow10.inc"
