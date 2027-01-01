; ============================================================================
; util.asm -- string and memory helpers of the platform (no libc).
; Each clobbers only rax, rcx, rdx, rsi, rdi, r8 unless it says otherwise.
; ============================================================================

%include "bm.inc"

section .text
global k_strlen, k_streq, k_atou, k_atox, k_memcpy, k_memset, k_memeq, utf8_ok, json_ok, efi_time_to_unix
%define CLOCK_END 250000000000          ; in the year 9892

; k_strlen(rdi = string) -> rax = bytes before the NUL
k_strlen:
    mov     rax, rdi
.l: cmp     byte [rax], 0
    je      .e
    inc     rax
    jmp     .l
.e: sub     rax, rdi
    ret

; k_streq(rdi, rsi = strings) -> rax = 1 if equal, else 0
k_streq:
.l: mov     al, [rdi]
    cmp     al, [rsi]
    jne     .no
    test    al, al
    jz      .yes
    inc     rdi
    inc     rsi
    jmp     .l
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; k_atou(rdi = decimal string) -> rax = value, rdx = first unparsed byte
k_atou:
    xor     eax, eax
.l: movzx   ecx, byte [rdi]
    sub     ecx, '0'
    cmp     ecx, 9
    ja      .e
    imul    rax, rax, 10
    add     rax, rcx
    inc     rdi
    jmp     .l
.e: mov     rdx, rdi
    ret

; k_atox(rdi = hex string, optional 0x) -> rax = value, rdx = first unparsed byte
k_atox:
    xor     eax, eax
    cmp     byte [rdi], '0'
    jne     .l
    movzx   ecx, byte [rdi + 1]
    or      ecx, 0x20
    cmp     ecx, 'x'
    jne     .l
    add     rdi, 2
.l: movzx   ecx, byte [rdi]
    lea     edx, [rcx - '0']
    cmp     edx, 9
    jbe     .d
    or      ecx, 0x20
    lea     edx, [rcx - 'a']
    cmp     edx, 5
    ja      .e
    add     edx, 10
.d: shl     rax, 4
    or      rax, rdx
    inc     rdi
    jmp     .l
.e: mov     rdx, rdi
    ret

; k_memcpy(rdi = dst, rsi = src, rdx = n) -> rax = dst + n
k_memcpy:
    mov     rcx, rdx
    rep     movsb
    mov     rax, rdi
    ret

; k_memset(rdi = dst, esi = byte, rdx = n)
k_memset:
    mov     eax, esi
    mov     rcx, rdx
    rep     stosb
    ret

; k_memeq(rdi, rsi, rdx = n) -> rax = 1 if the n bytes are equal
k_memeq:
    mov     rcx, rdx
    cmp     rcx, rcx                    ; ZF = 1: n = 0 compares equal
    repe    cmpsb
    sete    al
    movzx   eax, al
    ret

; utf8_ok(rdi = bytes, rsi = n) -> eax = 1 if all of them are UTF-8 (RFC 3629: no longer form than needed, no
; surrogate, nothing past U+10FFFF), else 0. Clobbers rcx, rdx, rsi, rdi, r8, xmm0
utf8_ok:
    add     rsi, rdi                    ; the end
.ascii:                                 ; 16 at a time
    lea     rax, [rdi + 16]
    cmp     rax, rsi
    ja      .one
    movdqu  xmm0, [rdi]
    pmovmskb eax, xmm0
    test    eax, eax
    jnz     .skip
    add     rdi, 16
    jmp     .ascii
.skip:
    bsf     eax, eax                    ; the first that is no ASCII
    add     rdi, rax
.one:
    cmp     rdi, rsi
    jae     .yes
    movzx   eax, byte [rdi]
    inc     rdi
    test    al, al
    jns     .one
    mov     ecx, 1                      ; bytes that follow, and the first one's limits
    mov     edx, 0x80
    mov     r8d, 0xBF
    cmp     eax, 0xC2
    jb      .no
    cmp     eax, 0xE0
    jb      .rest
    ja      .three
    mov     edx, 0xA0
.three:
    inc     ecx
    cmp     eax, 0xED
    jne     .notlow
    mov     r8d, 0x9F
.notlow:
    cmp     eax, 0xF0
    jb      .rest
    inc     ecx
    cmp     eax, 0xF4
    ja      .no
    jne     .notlast
    mov     r8d, 0x8F
.notlast:
    cmp     eax, 0xF0
    jne     .rest
    mov     edx, 0x90
.rest:
    mov     rax, rsi
    sub     rax, rdi
    cmp     rax, rcx
    jb      .no
.next:
    movzx   eax, byte [rdi]
    inc     rdi
    cmp     eax, edx
    jb      .no
    cmp     eax, r8d
    ja      .no
    mov     edx, 0x80
    mov     r8d, 0xBF
    dec     ecx
    jnz     .next
    jmp     .ascii
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; json_ok(rdi = bytes, rsi = n) -> eax = 1 if they are one JSON value (RFC 8259) with at most 64 objects and lists inside each other, as the
; server takes them (encoding/json, server/admit.go), else 0. What reads a request afterwards sees nothing but JSON, so it can't make
; something else of it than the server does. Clobbers rcx, rdx, rsi, rdi, r8, r9
%macro JSON_NEXT 0                      ; eax = the next byte that is no blank
%%l:
    cmp     rdi, rsi
    jae     .no
    movzx   eax, byte [rdi]
    inc     rdi
    cmp     eax, ' '
    ja      %%r
    je      %%l
    cmp     eax, 10
    je      %%l
    cmp     eax, 13
    je      %%l
    cmp     eax, 9
    je      %%l
%%r:
%endmacro
%macro JSON_DIGITS 0                    ; one or more
    xor     r9d, r9d
%%l:
    cmp     rdi, rsi
    jae     %%r
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      %%r
    inc     rdi
    inc     r9
    jmp     %%l
%%r:
    test    r9, r9
    jz      .no
%endmacro
json_ok:
    add     rsi, rdi                    ; the end
    xor     ecx, ecx                    ; objects and lists that are open,
    xor     edx, edx                    ; and a bit for each, the innermost lowest: 1 for an object
.value:
    JSON_NEXT
.value_at:
    xor     r8d, r8d                    ; a text, no name
    cmp     eax, '"'
    je      .chars
    cmp     eax, '{'
    je      .object
    cmp     eax, '['
    je      .list
    cmp     eax, '-'
    je      .minus
    sub     eax, '0'
    cmp     eax, 9
    jbe     .int
    lea     rax, [rdi + 3]
    cmp     rax, rsi
    ja      .no
    mov     eax, [rdi - 1]
    add     rdi, 3
    cmp     eax, 'true'
    je      .after
    cmp     eax, 'null'
    je      .after
    cmp     eax, 'fals'
    jne     .no
    cmp     rdi, rsi
    jae     .no
    inc     rdi
    cmp     byte [rdi - 1], 'e'
    je      .after
    jmp     .no
.object:
    cmp     ecx, 64
    jae     .no
    inc     ecx
    lea     rdx, [rdx * 2 + 1]
    JSON_NEXT
    cmp     eax, '}'
    je      .pop
    jmp     .name_at
.list:
    cmp     ecx, 64
    jae     .no
    inc     ecx
    add     rdx, rdx
    JSON_NEXT
    cmp     eax, ']'
    je      .pop
    jmp     .value_at
.name:
    JSON_NEXT
.name_at:
    cmp     eax, '"'
    jne     .no
    mov     r8d, 1
.chars:
    cmp     rdi, rsi
    jae     .no
    movzx   eax, byte [rdi]
    inc     rdi
    cmp     eax, ' '
    jb      .no
    cmp     eax, '\'
    je      .escape
    cmp     eax, '"'
    jne     .chars
    test    r8d, r8d
    jz      .after
    JSON_NEXT
    cmp     eax, ':'
    je      .value
    jmp     .no
.escape:
    cmp     rdi, rsi
    jae     .no
    movzx   eax, byte [rdi]
    inc     rdi
    cmp     eax, '"'
    je      .chars
    cmp     eax, '\'
    je      .chars
    cmp     eax, '/'
    je      .chars
    cmp     eax, 'b'
    je      .chars
    cmp     eax, 'f'
    je      .chars
    cmp     eax, 'n'
    je      .chars
    cmp     eax, 'r'
    je      .chars
    cmp     eax, 't'
    je      .chars
    cmp     eax, 'u'
    jne     .no
    lea     rax, [rdi + 4]
    cmp     rax, rsi
    ja      .no
    mov     r9d, 4
.hex:
    movzx   eax, byte [rdi]
    inc     rdi
    sub     eax, '0'
    cmp     eax, 9
    jbe     .hexed
    add     eax, '0'
    or      eax, 0x20
    sub     eax, 'a'
    cmp     eax, 5
    ja      .no
.hexed:
    dec     r9d
    jnz     .hex
    jmp     .chars
.minus:
    cmp     rdi, rsi
    jae     .no
    movzx   eax, byte [rdi]
    inc     rdi
    sub     eax, '0'
    cmp     eax, 9
    ja      .no
.int:
    test    eax, eax                    ; nothing stands behind a zero in front
    jz      .fraction
.ints:
    cmp     rdi, rsi
    jae     .after
    movzx   eax, byte [rdi]
    sub     eax, '0'
    cmp     eax, 9
    ja      .fraction
    inc     rdi
    jmp     .ints
.fraction:
    cmp     rdi, rsi
    jae     .after
    cmp     byte [rdi], '.'
    jne     .exponent
    inc     rdi
    JSON_DIGITS
.exponent:
    cmp     rdi, rsi
    jae     .after
    movzx   eax, byte [rdi]
    or      eax, 0x20
    cmp     eax, 'e'
    jne     .after
    inc     rdi
    cmp     rdi, rsi
    jae     .no
    movzx   eax, byte [rdi]
    cmp     eax, '+'
    je      .signed
    cmp     eax, '-'
    jne     .power
.signed:
    inc     rdi
.power:
    JSON_DIGITS
.after:                                 ; behind a value
    test    ecx, ecx
    jz      .end
    JSON_NEXT
    cmp     eax, ','
    je      .more
    cmp     eax, '}'
    je      .closed
    cmp     eax, ']'
    jne     .no
    test    dl, 1
    jnz     .no
    jmp     .pop
.closed:
    test    dl, 1
    jz      .no
.pop:
    dec     ecx
    shr     rdx, 1
    jmp     .after
.more:
    test    dl, 1
    jnz     .name
    jmp     .value
.end:                                   ; blanks alone
    cmp     rdi, rsi
    jae     .yes
    movzx   eax, byte [rdi]
    inc     rdi
    cmp     eax, ' '
    je      .end
    cmp     eax, 10
    je      .end
    cmp     eax, 13
    je      .end
    cmp     eax, 9
    je      .end
.no:
    xor     eax, eax
    ret
.yes:
    mov     eax, 1
    ret

; ----------------------------------------------------------------------------
; efi_time_to_unix(rdi = EFI_TIME*) -> rax = seconds since 1970 (UTC assumed
; when the time zone is unspecified), or 0: it's no time after 1970 and before the year 9892, so there is no clock. A year
; has four digits wherever a date is written. Days-from-civil algorithm.
; ----------------------------------------------------------------------------
efi_time_to_unix:
    movzx   eax, word [rdi]             ; year
    movzx   ecx, byte [rdi + 2]         ; month
    movzx   r8d, byte [rdi + 3]         ; day
    cmp     ecx, 2
    ja      .y
    dec     eax                         ; y -= (m <= 2)
.y: xor     edx, edx
    mov     r9d, 400
    div     r9d                         ; eax = era, edx = yoe
    mov     r10d, eax
    mov     r11d, edx
    lea     eax, [rcx + 9]
    cmp     ecx, 2
    jbe     .m
    lea     eax, [rcx - 3]
.m: imul    eax, eax, 153
    add     eax, 2
    xor     edx, edx
    mov     r9d, 5
    div     r9d
    lea     r8d, [rax + r8 - 1]         ; doy
    imul    eax, r11d, 365
    mov     ecx, r11d
    shr     ecx, 2
    add     eax, ecx
    mov     ecx, eax
    mov     eax, r11d
    xor     edx, edx
    mov     r9d, 100
    div     r9d
    sub     ecx, eax
    add     ecx, r8d                    ; doe
    imul    rax, r10, 146097
    add     rax, rcx
    sub     rax, 719468                 ; days since 1970-01-01
    imul    rax, rax, 86400
    movzx   ecx, byte [rdi + 4]
    imul    ecx, ecx, 3600
    add     rax, rcx
    movzx   ecx, byte [rdi + 5]
    imul    ecx, ecx, 60
    add     rax, rcx
    movzx   ecx, byte [rdi + 6]
    add     rax, rcx
    mov     rcx, CLOCK_END              ; (before 1970 is a very large number here)
    cmp     rax, rcx
    jb      .r
    xor     eax, eax
.r: ret
