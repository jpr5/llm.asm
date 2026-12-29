; screen_test.asm -- nettest's console on screens of any size, as a Linux program
; (make test-nettest-screen): every row and column it may be sent to, on a text screen
; and on a framebuffer that end where memory does. A write past the end stops the
; program; so does text that a screen has room for and does not show. The network
; cards' code is not linked, nor called.
%define _start nettest_start
%include "nettest.asm"
%undef _start

section .text
bits 64
default abs
global _start
_start:
    cld
    mov     r15d, 1                     ; rows
.size:
    xor     r14d, r14d                  ; 0: text, 1: framebuffer
.kind:
    mov     dword [cols], 80
    mov     [rows], r15d
    mov     r13d, 80 * 2                ; bytes a row
    mov     dword [fb_type], 2
    test    r14d, r14d
    jz      .place
    mov     dword [fb_type], 1
    mov     dword [fb_pitch], 80 * 8 * 4
    mov     r13d, 80 * 8 * 4 * 16
.place:
    imul    r13d, r15d                  ; the screen ends where the memory does
    mov     eax, room_end
    sub     eax, r13d
    mov     [fb_base], rax
    call    con_clear
    xor     r12d, r12d                  ; the row to go to
.row:
    mov     edi, r12d
    mov     esi, 78
    call    goto
    mov     al, 'x'                     ; to the end of a row, past it, and on
    call    putc
    call    putc
    call    putc
    mov     al, 10
    call    putc
    mov     al, 'y'
    call    putc
    cmp     r12d, r15d
    jae     .below
    test    r14d, r14d
    jnz     .next
    imul    eax, r12d, 160              ; it is shown where there is a row
    add     rax, [fb_base]
    cmp     byte [rax + 78 * 2], 'x'
    jne     .bad
    jmp     .next
.below:
    cmp     dword [cur_row], r15d       ; and what belongs below the screen stays there
    jb      .bad
.next:
    inc     r12d
    cmp     r12d, 40
    jb      .row
    inc     r14d
    cmp     r14d, 2
    jb      .kind
    inc     r15d
    cmp     r15d, 31
    jb      .size
    xor     edi, edi
    jmp     .exit
.bad:
    mov     edi, 1
.exit:
    mov     eax, 60
    syscall

section .bss
alignb 4096
room:       resb 80 * 8 * 4 * 16 * 31
alignb 4096
room_end:
