; date.inc -- the date, for receipt.asm, and for min.asm in the image without a network

; plat_date(edi = days since 1970, rsi = 10 bytes): YYYY-MM-DD
plat_date:
    mov     ecx, 1970
.y: mov     r8d, 365                    ; the days of year ecx
    test    ecx, 3
    jnz     .have
    mov     eax, ecx
    xor     edx, edx
    mov     r9d, 100
    div     r9d
    test    edx, edx
    jnz     .leap
    test    eax, 3
    jnz     .have
.leap:
    inc     r8d
.have:
    cmp     edi, r8d
    jb      .month
    sub     edi, r8d
    inc     ecx
    jmp     .y
.month:
    sub     r8d, 365 - 28               ; February's
    mov     r10d, ecx
    xor     ecx, ecx                    ; month - 1
.m: mov     eax, 30                     ; 30 or 31: 31 at 0, 2, 4, 6, 7, 9, 11
    bt      dword [rel .long], ecx
    adc     eax, 0
    cmp     ecx, 1
    cmove   eax, r8d
    cmp     edi, eax
    jb      .put
    sub     edi, eax
    inc     ecx
    jmp     .m
.put:
    lea     r11d, [rdi + 1]
    lea     r9d, [rcx + 1]
    mov     eax, r10d
    xor     edx, edx
    mov     ecx, 100
    div     ecx
    mov     r8d, edx
    call    .two
    mov     eax, r8d
    call    .two
    mov     byte [rsi], '-'
    inc     rsi
    mov     eax, r9d
    call    .two
    mov     byte [rsi], '-'
    inc     rsi
    mov     eax, r11d
.two:                                   ; eax < 100
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    add     dl, '0'
    mov     [rsi], al
    mov     [rsi + 1], dl
    add     rsi, 2
    ret
align 4
.long:  dd 0xAD5
