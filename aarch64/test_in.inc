// ============================================================================
// test_in.inc -- how a test program on Linux reads its cases from stdin: shared/test_in.inc
// ============================================================================

        .equ    TEST_LARGE,     3
        .equ    TEST_SHORT,     4

// FITS value, most, a register for it (unsigned)
.macro  FITS reg, most, tmp
        ldr     \tmp, =\most
        cmp     \reg, \tmp
        b.hi    test_large
.endm

// test_in(x0 = where, x1 = bytes, x2 = where the room ends, w3 = the program's status when the input is at its end)
test_in:
        sub     x2, x2, x0
        cmp     x1, x2
        b.hi    test_large
        mov     x9, x0
        mov     x10, x1
        mov     w11, w3
1:      cbz     x10, 3f
        mov     x0, #0
        mov     x1, x9
        mov     x2, x10
        mov     x8, #63                         // read
        svc     #0
        cmp     x0, #0
        b.le    2f
        add     x9, x9, x0
        sub     x10, x10, x0
        mov     w11, #TEST_SHORT
        b       1b
2:      mov     w0, w11
        b       test_exit
3:      ret
test_short:
        mov     w0, #TEST_SHORT
        b       test_exit
test_large:
        mov     w0, #TEST_LARGE
test_exit:
        mov     x8, #94                         // exit_group
        svc     #0
        .ltorg
