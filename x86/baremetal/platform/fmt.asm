; ============================================================================
; fmt.asm -- numbers as the Go server prints them, and its exp, for the
; embeddings and rerank answers (vec.asm); the x86-64 twin of
; aarch64/baremetal/platform/fmt.s, with the same bytes. System V calls; no
; platform calls, so the file also links into a Linux test program
; (aarch64/baremetal/tests/fmt_test.py).
;
;   fmt_g32(edi = float32 bits, rsi = dst) -> rax = end
;       strconv.AppendFloat(float64(x), 'g', -1, 32)
;   fmt_json64(rdi = float64 bits, rsi = dst) -> rax = end
;       encoding/json's float64
;   exp_exact(xmm0) -> xmm0
;       e**x as server/exp.go's exactExp (Go's arm64 math.Exp): the same
;       fused multiply-adds (FMA3)
;
; The shortest digits are strconv's algorithm (ftoaryu.go,
; ryuFtoaShortest), step for step, on its table of powers of ten
; (pow10.inc, scripts/gen_pow10.py).
; Each saves rbx, rbp and r12-r15; clobbers the other general registers and
; xmm0-xmm15.
; ============================================================================

bits 64
default rel

section .text
global fmt_g32, fmt_json64, exp_exact, pow10

; Ryu state: rbx = digit buffer start (advances when leading digits go),
; r12 = nd, r13 = dp. The ryu_* routines clobber every other register.

; ryu_digits32(edi = lower, esi = central, edx = upper, r8d = c0, r9d = cup,
; r10 = endindex): ryuDigits32
ryu_digits32:
    test    edx, edx
    jnz     .go
    lea     r13, [r10 + 1]              ; upper 0: dp = endindex + 1
    ret
.go:
    mov     r11d, edx                   ; upper
    xor     r14, r14                    ; trimmed
    xor     r15, r15                    ; cNextDigit
    mov     ecx, 10
.loop:
    test    r11d, r11d
    jz      .done
    lea     eax, [rdi + 9]              ; l = (lower + 9) / 10
    xor     edx, edx
    div     ecx
    mov     ebp, eax
    mov     eax, esi                    ; c, cdigit
    xor     edx, edx
    div     ecx
    mov     r9d, r9d
    push    rax                         ; c
    push    rdx                         ; cdigit
    mov     eax, r11d                   ; u
    xor     edx, edx
    div     ecx
    mov     edx, eax                    ; u
    pop     rax                         ; cdigit
    pop     rcx                         ; c
    cmp     ebp, edx
    ja      .brk                        ; l > u
    lea     r10d, [rcx + 1]
    cmp     ebp, r10d                   ; l == c + 1 && c < u
    jne     .t
    cmp     ecx, edx
    jae     .t
    inc     ecx
    xor     eax, eax
    xor     r9d, r9d
.t: inc     r14
    test    r15, r15                    ; c0 = c0 && cNextDigit == 0
    jz      .c0k
    xor     r8d, r8d
.c0k:
    mov     r15d, eax
    mov     edi, ebp
    mov     esi, ecx
    mov     r11d, edx
    mov     ecx, 10
    ; endindex is kept on the stack across the loop
    jmp     .loop
.brk:
.done:
    ; (r10 was used as a temporary in the loop: the caller's endindex is at [rsp + 8])
    mov     r10, [rsp + 8]
    test    r14, r14
    jz      .rnd
    mov     r9d, 1
    cmp     r15, 5
    ja      .rnd
    mov     r9d, 0
    jb      .rnd
    mov     r9d, 1                      ; exactly 5: up unless c0 and central even
    test    r8d, r8d
    jz      .rnd
    mov     r9d, esi
    and     r9d, 1
.rnd:
    cmp     esi, r11d
    jae     .fill
    test    r9d, r9d
    jz      .fill
    inc     esi
.fill:
    sub     r10, r14                    ; endindex -= trimmed
    mov     eax, esi                    ; v
    mov     rdi, r10                    ; n
.f2:
    cmp     rdi, r12
    jle     .f1
    xor     edx, edx
    mov     ecx, 100
    div     ecx                         ; eax = v / 100, edx = v % 100
    push    rax
    mov     eax, edx
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     dl, '0'
    add     al, '0'
    mov     [rbx + rdi], dl
    mov     [rbx + rdi - 1], al
    pop     rax
    sub     rdi, 2
    jmp     .f2
.f1:
    cmp     rdi, r12
    jne     .end
    add     al, '0'
    mov     [rbx + rdi], al
.end:
    lea     r12, [r10 + 1]              ; nd = endindex + 1
    lea     r13, [r12 + r14]            ; dp = nd + trimmed
    ret

; call_d32: ryu_digits32 with endindex r10 kept at [rsp + 8] for its loop
%macro D32 0
    push    r10
    call    ryu_digits32
    add     rsp, 8
%endmacro

; ryu_digits(rdi = lower, rsi = central, rdx = upper, r8d = c0, r9d = cup):
; ryuDigits, then trailing and leading zeros trimmed
ryu_digits:
    push    rbp
    mov     rcx, 1000000000
    mov     rax, rdi
    push    rdx
    xor     edx, edx
    div     rcx
    mov     r10, rax                    ; lhi
    mov     r11, rdx                    ; llo
    mov     rax, rsi
    xor     edx, edx
    div     rcx
    push    rax                         ; chi  [rsp]
    push    rdx                         ; clo  [rsp]
    mov     rax, [rsp + 16]             ; upper
    xor     edx, edx
    div     rcx                         ; rax = uhi, rdx = ulo
    pop     rsi                         ; clo
    pop     rbp                         ; chi
    add     rsp, 8
    test    rax, rax
    jnz     .hi
    mov     edi, r11d                   ; denormals: the low digits only
    ; esi = clo
    ; edx = ulo
    mov     r10, 8
    D32
    jmp     .trim
.hi:
    cmp     r10, rax
    jae     .same
    test    r11, r11                    ; lhi < uhi: nine digits at once
    jz      .nz
    inc     r10
.nz:
    test    rsi, rsi                    ; c0 = c0 && clo == 0
    jz      .c0
    xor     r8d, r8d
.c0:
    cmp     rsi, 500000000              ; cup = clo > 5e8 || (clo == 5e8 && cup)
    jb      .cupno
    ja      .cupyes
    jmp     .cupk
.cupno:
    xor     r9d, r9d
    jmp     .cupk
.cupyes:
    mov     r9d, 1
.cupk:
    mov     edi, r10d
    mov     esi, ebp
    mov     edx, eax
    mov     r10, 8
    D32
    add     r13, 9
    jmp     .trim
.same:
    ; the high part's digits, then the low
    push    rdx                         ; ulo
    push    rsi                         ; clo
    push    r11                         ; llo
    xor     r12, r12
    mov     r10, 9
    mov     eax, ebp
    mov     ecx, 10
.hd:
    test    eax, eax
    jz      .hdd
    xor     edx, edx
    div     ecx
    dec     r10
    add     dl, '0'
    mov     [rbx + r10], dl
    jmp     .hd
.hdd:
    add     rbx, r10                    ; d = d[n:]
    mov     r12, 9
    sub     r12, r10                    ; nd = 9 - n
    pop     rdi                         ; llo
    pop     rsi                         ; clo
    pop     rdx                         ; ulo
    lea     r10, [r12 + 8]
    D32
.trim:
    test    r12, r12                    ; trailing zeros
    jz      .lead
    cmp     byte [rbx + r12 - 1], '0'
    jne     .lead
    dec     r12
    jmp     .trim
.lead:
    test    r12, r12                    ; leading zeros
    jz      .ret
    cmp     byte [rbx], '0'
    jne     .ret
    dec     r12
    dec     r13
    inc     rbx
    jmp     .lead
.ret:
    pop     rbp
    ret

; div5(rdi = m, rsi = k) -> eax = 1 if 5^k divides m (m 0: 1); rcx, rdx
div5:
    test    rdi, rdi
    jz      .y
    mov     rax, rdi
    mov     ecx, 5
.l: test    rsi, rsi
    jz      .y
    xor     edx, edx
    div     rcx
    test    rdx, rdx
    jnz     .n
    dec     rsi
    jmp     .l
.y: mov     eax, 1
    ret
.n: xor     eax, eax
    ret

; mulpow(rdi = m, rsi = e2, rdx = q, ecx = 1 for 32-bit) -> rax = resM,
; rsi = resE, edx = exact: mult64bitPow10 / mult128bitPow10. r8-r11.
mulpow:
    test    rdx, rdx
    jnz     .table
    mov     rax, rdi
    test    ecx, ecx
    jz      .q0w
    shl     rax, 6                      ; P == 1<<63
    sub     rsi, 6
    mov     edx, 1
    ret
.q0w:
    shl     rax, 8                      ; P == 1<<127
    sub     rsi, 8
    mov     edx, 1
    ret
.table:
    lea     r8, [pow10]
    lea     r9, [rdx + 348]
    shl     r9, 4
    mov     r10, [r8 + r9]              ; low word
    mov     r11, [r8 + r9 + 8]          ; high word
    imul    r9, rdx, 108853             ; mulByLog10Log2(q) = (q * 108853) >> 15
    sar     r9, 15
    add     rsi, r9
    test    ecx, ecx
    jz      .w
    test    rdx, rdx                    ; inverse powers rounded up
    jns     .p32
    inc     r11
.p32:
    sub     rsi, 6                      ; - 63 + 57
    mov     rax, rdi
    mul     r11                         ; rdx:rax = hi:lo
    mov     r8, rdx
    shl     r8, 7
    mov     r9, rax
    shr     r9, 57
    or      r8, r9
    shl     rax, 7
    xor     edx, edx
    test    rax, rax
    sete    dl
    mov     eax, r8d                    ; uint32
    ret
.w:
    test    rdx, rdx
    jns     .p128
    inc     r10                         ; pow[0] += 1 (no carry, as strconv)
.p128:
    sub     rsi, 8                      ; - 127 + 119
    mov     rax, rdi
    mul     r10                         ; rdx = l1, rax = l0
    mov     r8, rax                     ; l0
    mov     r9, rdx                     ; l1
    mov     rax, rdi
    mul     r11                         ; rdx = h1, rax = h0
    add     r9, rax                     ; mid
    adc     rdx, 0
    shl     rdx, 9
    mov     rax, r9
    shr     rax, 55
    or      rax, rdx
    shl     r9, 9
    or      r9, r8
    xor     edx, edx
    test    r9, r9
    sete    dl
    ret

; ryu_shortest(rdi = mant, rsi = exp (signed), edx = 1 for float32, rcx =
; buffer of 32 bytes) -> rbx = digits, r12 = nd, r13 = dp: ryuFtoaShortest
ryu_shortest:
    push    rbp
    sub     rsp, 80                     ; [0] q, [8] e2, [16] dl, [24] dl0, [32] du0,
                                        ; [40] mant, [48] float32, [56] lower, [64] central, [72] upper
    mov     rbx, rcx
    xor     r12, r12
    xor     r13, r13
    test    rdi, rdi
    jz      .ret
    mov     [rsp + 40], rdi
    mov     [rsp + 48], rdx
    test    rsi, rsi                    ; an exact integer with fewer bits
    jg      .bounds
    tzcnt   rax, rdi
    mov     rcx, rsi
    neg     rcx
    cmp     rax, rcx
    jl      .bounds
    shr     rdi, cl
    mov     rsi, rdi
    mov     rdx, rdi
    mov     r8d, 1
    xor     r9d, r9d
    call    ryu_digits
    jmp     .ret
.bounds:
    mov     r8, 23
    mov     r9, -127
    test    edx, edx
    jnz     .b1
    mov     r8, 52
    mov     r9, -1023
.b1:
    mov     ecx, r8d
    mov     r10, 1
    shl     r10, cl                     ; 1 << mantbits
    inc     r9
    sub     r9, r8                      ; bias + 1 - mantbits
    cmp     rdi, r10
    jne     .reg
    cmp     rsi, r9
    je      .reg
    lea     rax, [rdi*4]                ; border of an exponent
    lea     r8, [rax - 1]
    lea     r10, [rax + 2]
    lea     rbp, [rsi - 2]
    jmp     .b2
.reg:
    lea     rax, [rdi*2]
    lea     r8, [rax - 1]
    lea     r10, [rax + 1]
    lea     rbp, [rsi - 1]
.b2:
    mov     [rsp + 56], r8
    mov     [rsp + 64], rax
    mov     [rsp + 72], r10
    test    rbp, rbp
    jnz     .q
    mov     rdi, r8
    mov     rsi, rax
    mov     rdx, r10
    mov     r8d, 1
    xor     r9d, r9d
    call    ryu_digits
    jmp     .ret
.q:
    mov     rax, rbp                    ; q = mulByLog2Log10(-e2) + 1
    neg     rax
    imul    rax, rax, 78913
    sar     rax, 18
    inc     rax
    mov     [rsp], rax
    mov     [rsp + 8], rbp
    mov     rdi, [rsp + 56]
    mov     rsi, rbp
    mov     rdx, rax
    mov     ecx, [rsp + 48]
    call    mulpow
    mov     [rsp + 16], rax             ; dl
    mov     [rsp + 24], rdx             ; dl0
    mov     rdi, [rsp + 64]
    mov     rsi, [rsp + 8]
    mov     rdx, [rsp]
    mov     ecx, [rsp + 48]
    call    mulpow
    mov     r14, rax                    ; dc
    mov     r15, rdx                    ; dc0
    mov     rdi, [rsp + 72]
    mov     rsi, [rsp + 8]
    mov     rdx, [rsp]
    mov     ecx, [rsp + 48]
    call    mulpow
    mov     rbp, rax                    ; du
    mov     [rsp + 8], rsi              ; e2 of the last
    mov     [rsp + 32], rdx             ; du0
    mov     rax, [rsp]
    cmp     rax, 55                     ; large positive powers: never exact
    jle     .ex1
    mov     qword [rsp + 24], 0
    xor     r15, r15
    mov     qword [rsp + 32], 0
.ex1:
    test    rax, rax                    ; -24 <= q < 0: maybe exact
    jns     .ex2
    cmp     rax, -24
    jl      .ex2
    mov     rdi, [rsp + 56]
    mov     rsi, rax
    neg     rsi
    call    div5
    test    eax, eax
    jz      .d1
    mov     qword [rsp + 24], 1
.d1:
    mov     rdi, [rsp + 64]
    mov     rsi, [rsp]
    neg     rsi
    call    div5
    test    eax, eax
    jz      .d2
    mov     r15d, 1
.d2:
    mov     rdi, [rsp + 72]
    mov     rsi, [rsp]
    neg     rsi
    call    div5
    test    eax, eax
    jz      .ex2
    mov     qword [rsp + 32], 1
.ex2:
    mov     rcx, [rsp + 8]
    neg     rcx                         ; extra
    mov     r8, 1
    shl     r8, cl
    dec     r8                          ; extraMask
    mov     rdi, [rsp + 16]             ; dl
    mov     r9, rdi
    and     r9, r8                      ; fracl
    shr     rdi, cl
    mov     r10, r14
    and     r10, r8                     ; fracc
    shr     r14, cl                     ; dc
    mov     r11, rbp
    and     r11, r8                     ; fracu
    shr     rbp, cl                     ; du
    ; uok = !du0 || fracu > 0; if du0 && fracu == 0: uok = mant even
    mov     eax, 1
    cmp     qword [rsp + 32], 0
    je      .u1
    test    r11, r11
    jnz     .u1
    mov     rax, [rsp + 40]
    not     rax
    and     eax, 1
.u1:
    test    eax, eax
    jnz     .u2
    dec     rbp
.u2:
    ; cup
    dec     ecx                         ; extra - 1
    mov     rdx, 1
    shl     rdx, cl                     ; 1 << (extra - 1)
    xor     r9d, r9d
    test    r15, r15
    jz      .ct
    cmp     r10, rdx                    ; exact: above half, or half and dc odd
    ja      .cu1
    jb      .cu0
    mov     r9d, r14d
    and     r9d, 1
    jmp     .cu0
.cu1:
    mov     r9d, 1
    jmp     .cu0
.ct:
    mov     rax, r10                    ; truncated: the bit below
    shr     rax, cl
    cmp     rax, 1
    sete    r9b
.cu0:
    ; lok = dl0 && fracl == 0 && mant even (fracl was in r9: recompute)
    mov     rax, [rsp + 16]
    mov     rcx, [rsp + 8]
    neg     rcx
    mov     r8, 1
    shl     r8, cl
    dec     r8
    and     rax, r8                     ; fracl
    cmp     qword [rsp + 24], 0
    je      .lno
    test    rax, rax
    jnz     .lno
    test    byte [rsp + 40], 1
    jnz     .lno
    jmp     .lok
.lno:
    inc     rdi
.lok:
    ; c0 = dc0 && fracc == 0
    xor     r8d, r8d
    test    r15, r15
    jz      .c0
    test    r10, r10
    setz    r8b
.c0:
    mov     rsi, r14
    mov     rdx, rbp
    call    ryu_digits
    sub     r13, [rsp]                  ; dp -= q
.ret:
    add     rsp, 80
    pop     rbp
    ret

; put_e / put_f: fmtE / fmtF of strconv. rbx digits, r12 nd, r13 dp;
; rdi dst, esi neg, rdx prec -> rax end. rcx, r8-r11.
put_e:
    test    esi, esi
    jz      .s
    mov     byte [rdi], '-'
    inc     rdi
.s: mov     al, '0'
    test    r12, r12
    jz      .f
    mov     al, [rbx]
.f: mov     [rdi], al
    inc     rdi
    test    rdx, rdx
    jz      .exp
    mov     byte [rdi], '.'
    inc     rdi
    mov     r8, 1                       ; i
    lea     r9, [rdx + 1]
    cmp     r12, r9
    cmovb   r9, r12                     ; m = min(nd, prec + 1)
.d: cmp     r8, r9
    jae     .z
    mov     al, [rbx + r8]
    mov     [rdi], al
    inc     rdi
    inc     r8
    jmp     .d
.z: cmp     r8, rdx
    ja      .exp
    mov     byte [rdi], '0'
    inc     rdi
    inc     r8
    jmp     .z
.exp:
    mov     byte [rdi], 'e'
    inc     rdi
    lea     rax, [r13 - 1]              ; exp = dp - 1, 0 for zero
    test    r12, r12
    jnz     .e1
    xor     eax, eax
.e1:
    mov     cl, '+'
    test    rax, rax
    jns     .e2
    mov     cl, '-'
    neg     rax
.e2:
    mov     [rdi], cl
    inc     rdi
    mov     r8d, 10
    cmp     rax, 10
    jae     .e3
    mov     byte [rdi], '0'
    add     al, '0'
    mov     [rdi + 1], al
    lea     rax, [rdi + 2]
    ret
.e3:
    cmp     rax, 100
    jae     .e4
    xor     edx, edx
    div     r8
    add     al, '0'
    add     dl, '0'
    mov     [rdi], al
    mov     [rdi + 1], dl
    lea     rax, [rdi + 2]
    ret
.e4:
    xor     edx, edx
    mov     r9d, 100
    div     r9
    add     al, '0'
    mov     [rdi], al
    mov     eax, edx
    xor     edx, edx
    div     r8
    add     al, '0'
    add     dl, '0'
    mov     [rdi + 1], al
    mov     [rdi + 2], dl
    lea     rax, [rdi + 3]
    ret

put_f:
    test    esi, esi
    jz      .s
    mov     byte [rdi], '-'
    inc     rdi
.s: test    r13, r13
    jle     .zero
    mov     r9, r13
    cmp     r12, r9
    cmovb   r9, r12                     ; m = min(nd, dp)
    xor     r8, r8
.d: cmp     r8, r9
    jae     .p
    mov     al, [rbx + r8]
    mov     [rdi], al
    inc     rdi
    inc     r8
    jmp     .d
.p: cmp     r8, r13
    jae     .frac
    mov     byte [rdi], '0'
    inc     rdi
    inc     r8
    jmp     .p
.zero:
    mov     byte [rdi], '0'
    inc     rdi
.frac:
    test    rdx, rdx
    jz      .end
    mov     byte [rdi], '.'
    inc     rdi
    xor     r8, r8
.fl:
    cmp     r8, rdx
    jae     .end
    mov     al, '0'
    lea     r9, [r13 + r8]              ; j = dp + i
    test    r9, r9
    js      .fz
    cmp     r9, r12
    jae     .fz
    mov     al, [rbx + r9]
.fz:
    mov     [rdi], al
    inc     rdi
    inc     r8
    jmp     .fl
.end:
    mov     rax, rdi
    ret

; NaN, +Inf, -Inf: rdi dst, esi neg, rdx mantissa -> rax end
put_special:
    test    rdx, rdx
    jz      .inf
    mov     dword [rdi], 'NaN'
    lea     rax, [rdi + 3]
    ret
.inf:
    mov     byte [rdi], '+'
    test    esi, esi
    jz      .p
    mov     byte [rdi], '-'
.p: mov     dword [rdi + 1], 'Inf'
    lea     rax, [rdi + 4]
    ret

%macro FMT_ENTER 0
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72                     ; [0..31] digits, [32] dst, [40] neg, [48] 'e'
%endmacro
%macro FMT_LEAVE 0
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endmacro

fmt_g32:
    FMT_ENTER
    mov     [rsp + 32], rsi
    mov     eax, edi
    shr     eax, 31
    mov     [rsp + 40], rax             ; neg
    mov     eax, edi
    shr     eax, 23
    and     eax, 0xff                   ; exponent
    mov     edx, edi
    and     edx, 0x7fffff               ; mantissa
    cmp     eax, 255
    jne     .fin
    mov     rdi, rsi
    mov     esi, [rsp + 40]
    call    put_special
    jmp     .ret
.fin:
    test    eax, eax
    jnz     .norm
    inc     eax                         ; denormal
    jmp     .b
.norm:
    or      edx, 0x800000
.b: sub     rax, 127 + 23               ; exp + bias - mantbits
    mov     rdi, rdx
    mov     rsi, rax
    mov     edx, 1
    lea     rcx, [rsp]
    call    ryu_shortest
    mov     rdi, [rsp + 32]
    mov     esi, [rsp + 40]
    lea     rax, [r13 - 1]              ; 'g', shortest: %e when dp - 1 < -4 or >= 6
    cmp     rax, -4
    jl      .e
    cmp     rax, 6
    jge     .e
    mov     rdx, r12
    sub     rdx, r13                    ; prec = max(nd - dp, 0)
    jns     .f
    xor     edx, edx
.f: call    put_f
    jmp     .ret
.e: lea     rdx, [r12 - 1]
    call    put_e
.ret:
    FMT_LEAVE

fmt_json64:
    FMT_ENTER
    mov     [rsp + 32], rsi
    mov     rax, rdi
    shr     rax, 63
    mov     [rsp + 40], rax
    mov     rax, rdi
    shr     rax, 52
    and     eax, 0x7ff
    mov     rdx, 0x000fffffffffffff
    and     rdx, rdi
    cmp     eax, 0x7ff
    jne     .fin
    mov     rdi, rsi
    mov     esi, [rsp + 40]
    call    put_special
    jmp     .ret
.fin:
    ; 'e' when the magnitude is not zero and below 1e-6 or from 1e21
    xor     ecx, ecx
    mov     r8, 0x7fffffffffffffff
    and     r8, rdi
    jz      .fmt
    movq    xmm0, r8
    mov     r9, 0x3EB0C6F7A0B5ED8D      ; 1e-6
    movq    xmm1, r9
    ucomisd xmm0, xmm1
    jb      .ise
    mov     r9, 0x444B1AE4D6E2EF50      ; 1e21
    movq    xmm1, r9
    ucomisd xmm0, xmm1
    jb      .fmt
.ise:
    mov     ecx, 1
.fmt:
    mov     [rsp + 48], rcx
    test    eax, eax
    jnz     .norm
    inc     eax
    jmp     .b
.norm:
    mov     r9, 0x0010000000000000
    or      rdx, r9
.b: sub     rax, 1023 + 52
    mov     rdi, rdx
    mov     rsi, rax
    xor     edx, edx
    lea     rcx, [rsp]
    call    ryu_shortest
    mov     rdi, [rsp + 32]
    mov     esi, [rsp + 40]
    cmp     qword [rsp + 48], 0
    jne     .e
    mov     rdx, r12
    sub     rdx, r13
    jns     .f
    xor     edx, edx
.f: call    put_f
    jmp     .ret
.e: lea     rdx, [r12 - 1]
    test    rdx, rdx
    jns     .e0
    xor     edx, edx
.e0:
    mov     r14, rdi
    call    put_e
    mov     rcx, rax                    ; e-0d -> e-d
    sub     rcx, r14
    cmp     rcx, 4
    jb      .ret
    cmp     byte [rax - 4], 'e'
    jne     .ret
    cmp     byte [rax - 3], '-'
    jne     .ret
    cmp     byte [rax - 2], '0'
    jne     .ret
    mov     cl, [rax - 1]
    mov     [rax - 2], cl
    dec     rax
.ret:
    FMT_LEAVE

; exp_exact(xmm0) -> xmm0: Go's arm64 math.Exp (math/exp_arm64.s), operation
; for operation, its fused multiply-adds as FMA3. rax, rcx, rdx, xmm1-xmm15.
exp_exact:
    ucomisd xmm0, xmm0
    jp      .ret                        ; NaN: itself
    mov     rax, 0x40862E42FEFA39EF     ; Overflow
    movq    xmm1, rax
    ucomisd xmm0, xmm1
    ja      .over
    mov     rax, 0xC0874910D52D3051     ; Underflow
    movq    xmm1, rax
    ucomisd xmm0, xmm1
    jb      .under
    mov     rax, 0x3e30000000000000     ; NearZero 2**-28
    movq    xmm2, rax
    mov     rax, 0x7fffffffffffffff
    movq    xmm3, rax
    andpd   xmm3, xmm0                  ; |x|
    mov     rax, 0x3ff0000000000000
    movq    xmm1, rax                   ; 1.0
    ucomisd xmm3, xmm2
    jb      .near
    mov     rax, 0x3FF71547652B82FE     ; Log2e
    movq    xmm2, rax
    mov     rax, 0x3fe0000000000000     ; 0.5
    movq    xmm3, rax
    movapd  xmm4, xmm2
    vfmsub213sd xmm4, xmm0, xmm3        ; Log2e*x - 0.5
    vfmadd213sd xmm2, xmm0, xmm3        ; Log2e*x + 0.5
    movapd  xmm3, xmm2
    xorpd   xmm5, xmm5
    ucomisd xmm0, xmm5
    jae     .k
    movapd  xmm3, xmm4                  ; x < 0
.k: cvttsd2si rcx, xmm3                 ; int(k), toward zero (as FCVTZS)
    cvtsi2sd xmm3, rcx
    mov     rax, 0x3FE62E42FEE00000     ; Ln2Hi
    movq    xmm4, rax
    mov     rax, 0x3DEA39EF35793C76     ; Ln2Lo
    movq    xmm5, rax
    vfnmadd213sd xmm4, xmm3, xmm0       ; hi = x - k*Ln2Hi
    mulsd   xmm5, xmm3                  ; lo = k*Ln2Lo
    movapd  xmm6, xmm4
    subsd   xmm6, xmm5                  ; r = hi - lo
    movapd  xmm7, xmm6
    mulsd   xmm7, xmm6                  ; t = r*r
    mov     rax, 0x3E66376972BEA4D0     ; P5
    movq    xmm13, rax
    mov     rax, 0xBEBBBD41C5D26BF1     ; P4
    movq    xmm9, rax
    vfmadd213sd xmm13, xmm7, xmm9       ; P4+t*P5
    mov     rax, 0x3F11566AAF25DE2C     ; P3
    movq    xmm9, rax
    vfmadd213sd xmm13, xmm7, xmm9
    mov     rax, 0xBF66C16C16BEBD93     ; P2
    movq    xmm9, rax
    vfmadd213sd xmm13, xmm7, xmm9
    mov     rax, 0x3FC5555555555555     ; P1
    movq    xmm9, rax
    vfmadd213sd xmm13, xmm7, xmm9
    vfnmadd213sd xmm13, xmm7, xmm6      ; c = r - t*(P1+...)
    mov     rax, 0x4000000000000000     ; 2.0
    movq    xmm14, rax
    subsd   xmm14, xmm13
    movapd  xmm15, xmm13
    mulsd   xmm15, xmm6
    divsd   xmm15, xmm14                ; (r*c)/(2-c)
    movapd  xmm8, xmm5
    subsd   xmm8, xmm15                 ; lo-(r*c)/(2-c)
    subsd   xmm8, xmm4                  ; (lo-(r*c)/(2-c))-hi
    movapd  xmm0, xmm1
    subsd   xmm0, xmm8                  ; y = 1-((lo-(r*c)/(2-c))-hi)
    ; y * 2**k, as the assembly scales it
    movq    rax, xmm0
    mov     rdx, 0x000fffffffffffff
    and     rdx, rax                    ; fraction
    shr     rax, 52                     ; exponent
    add     rax, rcx
    cmp     rax, 1
    jge     .n
    add     rax, 52                     ; denormal
    mov     rcx, 0x3cb0000000000000     ; 2**-52
    movq    xmm1, rcx
.n: shl     rax, 52
    or      rax, rdx
    movq    xmm0, rax
    mulsd   xmm0, xmm1
.ret:
    ret
.near:
    addsd   xmm0, xmm1                  ; x + 1
    ret
.over:
    mov     rax, 0x7ff0000000000000
    movq    xmm0, rax
    ret
.under:
    xorpd   xmm0, xmm0
    ret

section .rodata
align 16
pow10:
%macro P10_NOTE 0-*
%endmacro
%macro P10 3
    dq      %1, %2
%endmacro
%include "pow10.inc"
