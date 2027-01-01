; ============================================================================
; test_in.inc -- how a test program on Linux reads its cases from stdin.  A case says how large it is, and is
; made by a script from anything, a model's vocabulary too: one that is larger than the room for it ends the
; program with TEST_LARGE, and one that ends early with TEST_SHORT, before anything is done with it.
; aarch64/test_in.inc is the same.  scripts/test_driver_input.py has the programs that use it.
; ============================================================================

%define TEST_LARGE 3
%define TEST_SHORT 4

; FITS value, most (unsigned)
%macro FITS 2
    cmp     %1, %2
    ja      test_large
%endmacro

; test_in(rdi = where, rsi = bytes, rdx = where the room ends, ecx = the program's status when the input is at its end)
test_in:
    sub     rdx, rdi
    FITS    rsi, rdx
    mov     r8, rdi
    mov     r9, rsi
    mov     r10d, ecx
.l: test    r9, r9
    jz      .r
    xor     edi, edi
    mov     rsi, r8
    mov     rdx, r9
    xor     eax, eax                        ; read
    syscall
    cmp     rax, -4                         ; EINTR
    je      .l
    test    rax, rax
    jle     .end
    add     r8, rax
    sub     r9, rax
    mov     r10d, TEST_SHORT
    jmp     .l
.end:
    mov     edi, r10d
    jmp     test_exit
.r: ret
test_large:
    mov     edi, TEST_LARGE
test_exit:
    mov     eax, 231                        ; exit_group
    syscall
