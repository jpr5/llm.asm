; text_drv.asm -- Linux test driver of what a client gets of an answer's text, and of
; its hash in the receipt (aarch64/baremetal/tests/text_test.py): platform/http.asm's
; utf8_push and ob_json, platform/receipt.asm's rc_begin and rc_text, as api.asm calls
; them. stdin is records {u32 stream, u32 tokens, tokens x {u32 n, n bytes}}; stdout per
; record {u32 n, n bytes: the JSON strings a client gets, 32 bytes sha256}.
%include "bm.inc"
%define INSZ    1048576
extern  utf8_push, ob_json, rc_begin, rc_text, sha256_final
extern  g_content, g_content_len, g_utf, g_ob, ob_into
section .text
global _start
%include "test_in.inc"
_start:
    lea     rax, [content]
    mov     [g_content], rax
    lea     rax, [utf]
    mov     [g_utf], rax
    lea     r12, [inbuf]
    xor     r13d, r13d                  ; bytes read
.rd:
    xor     eax, eax
    xor     edi, edi
    lea     rsi, [r12 + r13]
    mov     edx, INSZ
    sub     rdx, r13
    jz      .go
    syscall
    test    rax, rax
    jle     .go
    add     r13, rax
    jmp     .rd
.go:
    add     r13, r12                    ; end
.rec:
    lea     rax, [r12 + 8]
    cmp     rax, r13
    ja      .end
    mov     r14d, [r12]                 ; stream
    mov     r15d, [r12 + 4]             ; tokens
    mov     r12, rax
    mov     qword [g_content_len], 0
    lea     rdi, [json + 4]
    mov     esi, 8 * INSZ - 4
    call    ob_into
    lea     rdi, [rc]
    lea     rsi, [utf]
    call    rc_begin
.tok:
    test    r15, r15
    jz      .last
    dec     r15
    lea     rsi, [r12 + 4]
    mov     rax, r13
    sub     rax, rsi
    js      test_large
    mov     ecx, [r12]                  ; the token's bytes behind what is there
    FITS    rcx, rax
    mov     rdi, [g_content]
    add     rdi, [g_content_len]
    add     [g_content_len], rcx
    rep     movsb
    mov     r12, rsi
    test    r14, r14
    jz      .tok
    xor     edi, edi
    call    piece
    jmp     .tok
.last:
    mov     edi, 1
    call    piece
    lea     rdi, [rc + RC_TEXT]
    mov     rsi, [g_ob]
    call    sha256_final
    mov     rdx, [g_ob]
    add     rdx, 32
    lea     rsi, [json]
    sub     rdx, rsi
    lea     eax, [rdx - 36]
    mov     [rsi], eax
    mov     eax, 1
    mov     edi, 1
    syscall
    jmp     .rec
.end:
    xor     edi, edi
    jmp     test_exit
piece:                                  ; (edi = final)
    sub     rsp, 8
    call    utf8_push
    lea     rdi, [rc]
    call    rc_text
    mov     rdi, [g_utf]
    mov     rsi, [g_utf_len]
    call    ob_json
    add     rsp, 8
    ret
extern  g_utf_len
section .bss
alignb 16
rc:         resb RC_SIZE + 8
content:    resb INSZ
utf:        resb 3 * INSZ
json:       resb 8 * INSZ
inbuf:      resb INSZ
