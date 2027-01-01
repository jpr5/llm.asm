; ============================================================================
; unused.asm -- the fields of a request that did nothing, named in the answer's header as server/unused.go does:
;
;   Tie-Unused: top_k, messages[].name
;
; and whether one of the others is there twice (un_twice): such a request is refused.
;
; Which fields there are is in shared/request_fields.inc, which the server's structures write.
; A port of aarch64/baremetal/platform/unused.s.
; ============================================================================

%include "bm.inc"
%include "job.inc"

extern g_jobs, k_memcpy, k_memset

%define UN_NAME         64              ; bytes of a name, and "..." after a longer one
%define UN_VALUE        480             ; and of all of them (server/unused.go unusedBytes, unusedMost)
%define UN_SIZE         512             ; the header's line, with its zero byte
%define UN_PATH         128
%define UN_LIST         2               ; an entry of the table: a list (1: an object)

section .text
global unused_scan, unused_keep, unused_over, unused_line, un_twice

; unused_scan(rdi = body, rsi = its length, edx = RF_CHAT ...): before anything is parsed, which changes the texts in it.
; r12 = cursor, r13 = end, r14 = the table, r15 = bytes in un_path
unused_scan:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    lea     r13, [rdi + rsi]
    lea     r14, [rel request_fields]
    xor     r15d, r15d
    mov     dword [rel un_n], 0
    mov     dword [rel un_twice], 0
    mov     byte [rel un_line], 0
    movzx   edi, word [r14 + rdx * 2]   ; (the routes' come first)
    call    value
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; unused_keep(rdi = job): the line goes with the job.
unused_keep:
    call    of_job
    mov     rdi, rax
    lea     rsi, [rel un_line]
    mov     edx, UN_SIZE
    jmp     k_memcpy

; unused_over(rdi = job): it's gone
unused_over:
    call    of_job
    mov     rdi, rax
    mov     esi, OVER
    mov     edx, UN_SIZE
    jmp     k_memset

; unused_line(rdi = job) -> rax = its line, a CR LF in front, or 0
unused_line:
    call    of_job
    xor     ecx, ecx
    cmp     byte [rax], 0
    cmove   rax, rcx
    ret

of_job:
    lea     rax, [rel g_jobs]
    sub     rdi, rax
    mov     rax, rdi
    xor     edx, edx
    mov     ecx, J_SIZE / UN_SIZE
    div     rcx
    lea     rcx, [rel un_jobs]
    add     rax, rcx
    ret

; space() -> eax = the next byte that is no white space, 0: the end. Clobbers nothing else.
space:
    cmp     r12, r13
    jae     .z
    movzx   eax, byte [r12]
    cmp     eax, ' '
    je      .n
    cmp     eax, 10
    je      .n
    cmp     eax, 13
    je      .n
    cmp     eax, 9
    je      .n
    ret
.n: inc     r12
    jmp     space
.z: xor     eax, eax
    ret

; text(): past the text at the cursor -> rax, rdx = what is between its quotes, ecx = 1: there is a backslash in it
text:
    inc     r12
    mov     rax, r12
    xor     ecx, ecx
.l: cmp     r12, r13
    jae     .e
    movzx   edx, byte [r12]
    inc     r12
    cmp     edx, '"'
    je      .q
    cmp     edx, '\'
    jne     .l
    mov     ecx, 1
    inc     r12
    jmp     .l
.q: lea     rdx, [r12 - 1]
    sub     rdx, rax
    ret
.e: mov     r12, r13
    mov     rdx, r12
    sub     rdx, rax
    jns     .r
    xor     edx, edx
.r: ret

; skip(): past a value. Clobbers rax, rcx, rdx, r8.
skip:
    xor     r8d, r8d                    ; how deep
.l: call    space
    test    eax, eax
    jz      .r
    cmp     eax, '"'
    je      .text
    cmp     eax, '{'
    je      .open
    cmp     eax, '['
    je      .open
    cmp     eax, '}'
    je      .close
    cmp     eax, ']'
    je      .close
.w: inc     r12                         ; a comma, a colon, or a number or a word to its end
    cmp     eax, ','
    je      .next
    cmp     eax, ':'
    je      .next
    cmp     r12, r13
    jae     .next
    movzx   eax, byte [r12]
    cmp     eax, ' '
    jbe     .next
    cmp     eax, ','
    je      .next
    cmp     eax, ':'
    je      .next
    cmp     eax, ']'
    je      .next
    cmp     eax, '}'
    je      .next
    jmp     .w
.text:
    call    text
    jmp     .next
.open:
    inc     r8d
    inc     r12
    jmp     .l
.close:
    dec     r8d
    inc     r12
.next:
    test    r8d, r8d
    jg      .l
.r: ret

; value(edi = where the table says what this one may have, 0: anything): goes over it
value:
    call    space
    test    edi, edi
    jz      skip
    movzx   ecx, byte [r14 + rdi]
    cmp     ecx, UN_LIST
    je      .list
    cmp     eax, '{'
    jne     skip
    push    rbx
    push    rbp
    push    r15
    push    0                           ; a bit for each of its names that was there
    mov     ebp, edi
    inc     r12
    test    r15d, r15d
    jz      .key
    mov     al, '.'
    call    path
.key:
    call    space
    test    eax, eax
    jz      .r
    cmp     eax, ','
    je      .comma
    cmp     eax, '"'
    jne     .end                        ; the object's end, or no JSON: the parser says so
    call    text
    mov     rbx, rax
    mov     r9, rdx
    mov     r10d, ecx
    call    space
    cmp     eax, ':'
    jne     .colon
    inc     r12
.colon:
    test    r10d, r10d
    jz      .plain
    call    unescape
    jc      .pass
.plain:
    movzx   ecx, byte [r14 + rbp + 1]   ; is it one of them?
    lea     r8, [r14 + rbp + 2]
.f: test    ecx, ecx
    jz      .unknown
    movzx   edx, byte [r8]
    cmp     rdx, r9
    jne     .n
    lea     rsi, [r8 + 1]
    mov     rdi, rbx
    mov     rax, rcx
    mov     ecx, edx
    cmp     ecx, ecx
    repe    cmpsb
    mov     rcx, rax
    je      .known
.n: lea     r8, [r8 + rdx + 3]
    dec     ecx
    jmp     .f
.known:
    movzx   eax, byte [r14 + rbp + 1]
    sub     eax, ecx
    bts     qword [rsp], rax
    jnc     .once
    mov     dword [rel un_twice], 1
.once:
    movzx   edi, word [r8 + rdx + 1]
    test    edi, edi
    jz      .pass
    push    r15
    push    rdi
    mov     rsi, rbx
.p: mov     al, [rsi]
    inc     rsi
    call    path
    dec     r9
    jnz     .p
    pop     rdi
    call    value
    pop     r15
    jmp     .key
.unknown:
    test    r10d, r10d                  ; (nobody writes a name so)
    jnz     .pass
    call    space
    cmp     eax, 'n'                    ; (null is as if it weren't there)
    je      .pass
    call    named
.pass:
    call    skip
    jmp     .key
.comma:
    inc     r12
    jmp     .key
.end:
    inc     r12
    cmp     eax, '}'
    je      .r
    mov     r12, r13
.r: add     rsp, 8
    pop     r15
    pop     rbp
    pop     rbx
    ret
.list:
    cmp     eax, '['
    jne     skip
    push    rbp
    push    r15
    movzx   ebp, word [r14 + rdi + 1]
    inc     r12
    mov     al, '['
    call    path
    mov     al, ']'
    call    path
.item:
    call    space
    test    eax, eax
    jz      .lr
    cmp     eax, ','
    je      .lcomma
    cmp     eax, ']'
    je      .lend
    mov     edi, ebp
    call    value
    jmp     .item
.lcomma:
    inc     r12
    jmp     .item
.lend:
    inc     r12
.lr:
    pop     r15
    pop     rbp
    ret

; unescape(rbx, r9 = a name with backslashes) -> rbx, r9 = it as it is read; CF: none that the table can have. Only \u00XX stands for a
; letter of such a name. Clobbers rax, rcx, rdx, rsi, rdi.
unescape:
    lea     rcx, [rbx + r9]
    mov     rsi, rbx
    lea     rdi, [rel un_esc]
    mov     rbx, rdi
    xor     r9d, r9d
.l: cmp     rsi, rcx
    jae     .r                          ; (CF = 0: it is the end, never past it)
    movzx   eax, byte [rsi]
    inc     rsi
    cmp     eax, '\'
    jne     .put
    lea     rdx, [rsi + 5]
    cmp     rdx, rcx
    ja      .no
    cmp     dword [rsi - 1], '\u00'
    jne     .no
    movzx   eax, byte [rsi + 3]
    call    .hex
    mov     edx, eax
    shl     edx, 4
    movzx   eax, byte [rsi + 4]
    call    .hex
    or      eax, edx
    add     rsi, 5
.put:
    cmp     r9d, UN_NAME
    jae     .no
    mov     [rdi + r9], al
    inc     r9d
    jmp     .l
.no:
    stc
.r: ret
.hex:                                   ; al -> eax (of valid JSON: a digit)
    cmp     eax, '9'
    jbe     .d
    or      eax, 0x20
    sub     eax, 'a' - '0' - 10
.d: sub     eax, '0'
    and     eax, 15
    ret

; path(al): one byte more on the way here
path:
    cmp     r15d, UN_PATH
    jae     .r
    lea     rcx, [rel un_path]
    mov     [rcx + r15], al
    inc     r15d
.r: ret

; named(rbx, r9 = a name): it did nothing.  With the way to it, in a header's characters, once.
named:
    mov     r11d, [rel un_n]            ; bytes behind the header's name; UN_VALUE: no more fit
    cmp     r11d, UN_VALUE
    jae     .r
    lea     rdi, [rel un_name]
    xor     edx, edx                    ; bytes of it
    lea     rsi, [rel un_path]
    mov     ecx, r15d
    call    .put
    mov     rsi, rbx
    mov     rcx, r9
    call    .put
    test    edx, edx
    jnz     .there
    mov     byte [rdi], '?'
    inc     edx
.there:
    lea     rsi, [rel un_line + UN_HEAD] ; is it there already?
    lea     r8, [rsi + r11]             ; the end
.o: cmp     rsi, r8
    jae     .new
    mov     rcx, rsi
.c: cmp     rcx, r8                     ; to the comma behind it
    jae     .c1
    cmp     byte [rcx], ','
    je      .c1
    inc     rcx
    jmp     .c
.c1:
    lea     r10, [rcx + 2]
    sub     rcx, rsi
    cmp     ecx, edx
    jne     .o1
    lea     rdi, [rel un_name]
    cmp     ecx, ecx
    repe    cmpsb
    je      .r
.o1:
    mov     rsi, r10
    jmp     .o
.new:
    lea     rdi, [rel un_line + UN_HEAD]
    test    r11d, r11d
    jnz     .more
    push    rdi
    lea     rdi, [rel un_line]
    lea     rsi, [rel un_head]
    mov     ecx, UN_HEAD
    rep     movsb
    pop     rdi
    jmp     .copy
.more:
    add     rdi, r11
    mov     word [rdi], ', '
    add     rdi, 2
    add     r11d, 2
.copy:
    lea     eax, [r11 + rdx + 5]        ; and ", ..." has to fit behind it
    cmp     eax, UN_VALUE
    ja      .full
    add     r11d, edx
    lea     rsi, [rel un_name]
    mov     ecx, edx
    rep     movsb
    mov     byte [rdi], 0
    mov     [rel un_n], r11d
.r: ret
.full:
    mov     dword [rdi], '...'          ; (and a zero byte)
    mov     dword [rel un_n], UN_VALUE
    ret
; rsi, rcx to rdi, edx = bytes there
.put:
    test    rcx, rcx
    jz      .putr
    cmp     edx, UN_NAME
    ja      .putr                       ; (over: with its dots)
    je      .dots
    movzx   eax, byte [rsi]
    inc     rsi
    dec     rcx
    push    rcx
    lea     ecx, [rax - '0']
    cmp     ecx, 10
    jb      .good
    mov     ecx, eax
    or      ecx, 0x20
    sub     ecx, 'a'
    cmp     ecx, 26
    jb      .good
    cmp     eax, '_'
    je      .good
    cmp     eax, '-'
    je      .good
    cmp     eax, '.'
    je      .good
    cmp     eax, '['
    je      .good
    cmp     eax, ']'
    je      .good
    mov     eax, '?'
.good:
    pop     rcx
    mov     [rdi + rdx], al
    inc     edx
    jmp     .put
.dots:
    mov     dword [rdi + rdx], '...'
    add     edx, 3
.putr:
    ret

section .rodata
un_head:        db 13, 10, "Tie-Unused: "
UN_HEAD         equ $ - un_head
; ---- shared/request_fields.inc ----
%macro RF_NOTE 0+
%endmacro
%macro RF_B 1+
    db %1
%endmacro
%macro RF_R 2                           ; where a route's are, behind %2 bytes of decide's
    dw %1 - (1 - DECIDE) * %2
%endmacro
%macro RF_D 1+                          ; decide's own
%if DECIDE
    db %1
%endif
%endmacro
%macro RF_E 1+                          ; those of embeddings and rerank: the last ones
%if EMBEDDINGS
    db %1
%endif
%endmacro
request_fields:
%include "request_fields.inc"

section .bss
alignb 16
alignb 16
un_jobs:        resb TCP_MAX_CONN * UN_SIZE

; of the request that is being read (bm.inc)
section request nobits alloc noexec write align=16
alignb 16
un_line:        resb UN_SIZE + 16
un_name:        resb UN_NAME + 8
un_path:        resb UN_PATH
un_n:           resd 1
un_twice:       resd 1                  ; the last body scanned has a field twice
un_esc:         resb UN_NAME
