; ============================================================================
; kernels/sm86/q5_conv.inc - rows of the types that K-quants cannot hold (any
; multiple of 32 values), made Q8_0 rows on the host as they load
; ============================================================================

; cv_q4kb: a Q4_K row's blocks as they are
cv_q4kb:
    lea rcx,[rdx+rdx*8]                 ; 144 bytes per 256 weights
    shr rcx,4
    rep movsb
    ret

; cv_q50(rdi = dst row, rsi = src row, rdx = cols): a Q5_0 row (per 32 weights
; fp16 d, their high bits, their low nibbles; w = d (q - 16)) as the Q8_0 row
; of codes q - 16 and the same scales, as the CPU engines' loaders make it
cv_q50:
    lea r8,[rdi+rdx]                    ; the scales after the K codes
    shr rdx,5
.b: movzx eax,word [rsi]
    mov [r8],ax
    mov r9d,[rsi+2]                     ; the high bits, weight i at bit i
    xor ecx,ecx
.w: movzx eax,byte [rsi+6+rcx]          ; low nibbles: weight i, i + 16
    mov r10d,eax
    and eax,15
    shr r10d,4
    bt r9d,ecx
    jnc .l
    or eax,16
.l: lea r11d,[rcx+16]
    bt r9d,r11d
    jnc .h
    or r10d,16
.h: sub eax,16
    sub r10d,16
    mov [rdi+rcx],al
    mov [rdi+rcx+16],r10b
    inc ecx
    cmp ecx,16
    jb .w
    add rsi,22
    add rdi,32
    add r8,2
    dec rdx
    jnz .b
    ret

; cv_q51r(rdi = dst row, rsi = src row, rdx = cols, 64 k): a Q5_1 row in the order of fast mode's
; kernels (gemma_tile.inc), the same weights: of two blocks 32 bytes of low nibbles, their fifth
; bits, {d, -m} of each
cv_q51r:
    push rbx
    shr rdx,6
    lea r11,[rel q51_bits]
    movdqa xmm5,[rel q51_c15]
.g: mov eax,[rsi]                       ; {d, m} of the two blocks
    mov ecx,[rsi+24]
    xor eax,0x80000000
    xor ecx,0x80000000
    mov [rdi+40],eax
    mov [rdi+44],ecx
    movdqu xmm0,[rsi+8]                 ; a byte: weights i, i + 16 of the first
    movdqu xmm1,[rsi+32]                ; ... of the second
    movdqa xmm2,xmm0
    movdqa xmm3,xmm1
    pand xmm0,xmm5
    pand xmm1,xmm5
    psllw xmm1,4
    por xmm0,xmm1
    psrlw xmm2,4
    pand xmm2,xmm5
    movdqa xmm4,xmm5
    pandn xmm4,xmm3
    por xmm2,xmm4
    movdqu [rdi],xmm0
    movdqu [rdi+16],xmm2
    mov eax,[rsi+4]                     ; the fifth bits, weight i at bit i
    mov ecx,[rsi+28]
    xor r10d,r10d                       ; the half
.h: xor r8d,r8d
%assign _w 0
%rep 4                                  ; four weights: bit k to byte k
    mov r9d,eax
    mov ebx,ecx
    and r9d,15
    and ebx,15
    mov r9d,[r11+r9*4]
    mov ebx,[r11+rbx*4]
    shl r9d,_w
    shl ebx,(4 + _w)
    or r8d,r9d
    or r8d,ebx
    shr eax,4
    shr ecx,4
%assign _w (_w + 1)
%endrep
    mov [rdi+32+r10*4],r8d
    inc r10d
    cmp r10d,2
    jb .h
    add rsi,48
    add rdi,48
    dec rdx
    jnz .g
    pop rbx
    ret
align 16
q51_c15:    times 16 db 15
q51_bits:
%assign _w 0
%rep 16
    dd ((_w & 1) | ((_w >> 1) & 1) << 8 | ((_w >> 2) & 1) << 16 | ((_w >> 3) & 1) << 24)
%assign _w (_w + 1)
%endrep

; cv_q51(rdi = dst row, rsi = src row, rdx = cols): a Q5_1 row (per 32 weights
; fp16 d, fp16 m, their high bits, their low nibbles) as a Q8_0 row by the float
; route (docs/EXACT.md "Load-time conversions"), in the steps of the CPU
; engines' loaders (shared/gguf.asm .q51): w = fl(fl(q d) + m), the scale
; s = fp16(fl(max |w| / 127)), codes rint(fl(w fl(1 / s))) in -127 .. 127,
; zeros where s is 0. SSE2 alone; the 32 weights on the stack between
cv_q51:
    sub rsp,136
    lea r8,[rdi+rdx]                    ; the scales after the K codes
    shr rdx,5
.b: movzx eax,word [rsi]
    call q80_h2f
    movaps xmm4,xmm0                    ; d
    movzx eax,word [rsi+2]
    call q80_h2f
    movaps xmm5,xmm0                    ; m
    movd xmm6,[rsi+4]
    pshufd xmm6,xmm6,0                  ; the high bits
    movdqu xmm1,[rsi+8]                 ; weight i, i + 16: the low, high nibble
    movdqa xmm2,xmm1
    psrlw xmm2,4
    pand xmm1,[rel .c15]
    pand xmm2,[rel .c15]
    pxor xmm7,xmm7                      ; max |w|
    lea r10,[rel .bits]
    xor ecx,ecx
.w: pxor xmm3,xmm3                      ; four weights: their nibbles as u32
    movdqa xmm0,xmm1
    punpcklbw xmm0,xmm3
    punpcklwd xmm0,xmm3
    psrldq xmm1,4
    movdqa xmm3,xmm6
    pand xmm3,[r10+rcx]
    pcmpeqd xmm3,[r10+rcx]
    pand xmm3,[rel .c16]
    por xmm0,xmm3
    cvtdq2ps xmm0,xmm0
    mulps xmm0,xmm4
    addps xmm0,xmm5
    movups [rsp+rcx],xmm0
    andps xmm0,[rel .abs]
    maxps xmm7,xmm0
    add ecx,16
    cmp ecx,64
    jne .n
    movdqa xmm1,xmm2
.n: cmp ecx,128
    jb .w
    mov r11,rsp
    call q80_float
    add rsi,24
    add rdi,32
    add r8,2
    dec rdx
    jnz .b
    add rsp,136
    ret

; cv_bf16q(rdi = dst row, rsi = src row, rdx = cols): a BF16 row as a Q8_0 row by the float route
cv_bf16q:
    sub rsp,136
    lea r8,[rdi+rdx]                    ; the scales after the K codes
    shr rdx,5
.b: pxor xmm7,xmm7                      ; max |w|
    xor ecx,ecx
.w: movdqu xmm1,[rsi+rcx]
    pxor xmm0,xmm0
    pxor xmm2,xmm2
    punpcklwd xmm0,xmm1                 ; a BF16 is an f32's upper half
    punpckhwd xmm2,xmm1
    movups [rsp+rcx*2],xmm0
    movups [rsp+rcx*2+16],xmm2
    andps xmm0,[rel cv_q51.abs]
    andps xmm2,[rel cv_q51.abs]
    maxps xmm7,xmm0
    maxps xmm7,xmm2
    add ecx,16
    cmp ecx,64
    jb .w
    mov r11,rsp
    call q80_float
    add rsi,64
    add rdi,32
    add r8,2
    dec rdx
    jnz .b
    add rsp,136
    ret

; q80_float(r11 = 32 weights f32, xmm7 = the largest of |w|, in any lane, rdi =
; their codes, r8 = their fp16 scale): the float route's Q8_0 block
q80_float:
    movhlps xmm0,xmm7
    maxps xmm7,xmm0
    pshufd xmm0,xmm7,1
    maxss xmm7,xmm0
    divss xmm7,[rel q80_127]
    call q80_f2h
    mov [r8],ax
    test eax,eax
    jz .zero
    call q80_h2f
    movss xmm4,[rel q80_one]
    divss xmm4,xmm0
    shufps xmm4,xmm4,0                  ; fl(1 / s)
    xor ecx,ecx
.q: movups xmm0,[r11+rcx*4]
    movups xmm1,[r11+rcx*4+16]
    movups xmm2,[r11+rcx*4+32]
    movups xmm3,[r11+rcx*4+48]
    mulps xmm0,xmm4
    mulps xmm1,xmm4
    mulps xmm2,xmm4
    mulps xmm3,xmm4
    cvtps2dq xmm0,xmm0                  ; to nearest even
    cvtps2dq xmm1,xmm1
    cvtps2dq xmm2,xmm2
    cvtps2dq xmm3,xmm3
    packssdw xmm0,xmm1
    packssdw xmm2,xmm3
    pmaxsw xmm0,[rel q80_m127]
    pmaxsw xmm2,[rel q80_m127]
    packsswb xmm0,xmm2
    movdqu [rdi+rcx],xmm0
    add ecx,16
    cmp ecx,32
    jb .q
    ret
.zero:
    pxor xmm0,xmm0
    movdqu [rdi],xmm0
    movdqu [rdi+16],xmm0
    ret

; q80_f2h(xmm7 = f32, not negative) -> eax its fp16, to nearest, ties to even
q80_f2h:
    movd eax,xmm7
    cmp eax,113 << 23
    jae .norm
    mov ecx,0x3f000000                  ; a subnormal one: 0.5's unit is 2^-24
    movd xmm0,ecx
    addss xmm0,xmm7
    movd eax,xmm0
    sub eax,ecx
    ret
.norm:
    mov ecx,eax
    shr ecx,13
    and ecx,1
    lea eax,[rax+rcx+0xfff-(112 << 23)]
    shr eax,13
    ret

; q80_h2f(eax = an fp16) -> xmm0 it as four f32: exact, subnormals too
q80_h2f:
    mov ecx,eax
    and eax,0x7fff
    shl eax,13
    movd xmm0,eax
    mulss xmm0,[rel q80_p112]
    and ecx,0x8000
    shl ecx,16
    movd xmm3,ecx
    orps xmm0,xmm3
    shufps xmm0,xmm0,0
    ret

; cv_q6k80: a Q6_K row as a Q8_0 row by the integer route (docs/EXACT.md
; "Load-time conversions"): per 32 weights d v, v the products of their codes
; and scales, m the largest |v|: codes sign(v) floor((254 |v| + m) / (2 m)), the
; scale fp16(fl(fl(d m) / 127)). The quotient's fl cannot round up to the next
; integer (|v| <= 4096: it is 1 / 8192 away at least)
cv_q6k80:
    sub rsp,72                          ; (no red zone: the no-OS image's interrupts)
    lea r8,[rdi+rdx]
    shr rdx,8
.sb:
    movzx eax,word [rsi+208]
    call q80_h2f
    movaps xmm6,xmm0                    ; d
    xor r9d,r9d                         ; the 32: strand s of half h (4 h + s)
.b: mov eax,r9d
    shr eax,2
    mov r10d,eax
    shl r10d,6                          ; ql: 64 h + 32 (s & 1)
    shl eax,5                           ; qh: 128 + 32 h
    lea r11,[rsi+rax+128]
    test r9d,1
    jz .e
    add r10d,32
.e: mov eax,r9d
    and eax,3
    add eax,eax
    movd xmm5,eax                       ; the high bits' place
    pxor xmm7,xmm7                      ; the largest |v|, words
    xor ecx,ecx
.v: lea rax,[rsi+r10]                   ; 16 weights
    movdqu xmm0,[rax+rcx]
    test r9d,2
    jz .lo
    psrlw xmm0,4
.lo:
    pand xmm0,[rel cv_q51.c15]
    movdqu xmm1,[r11+rcx]
    psrlw xmm1,xmm5
    pand xmm1,[rel q80_b3]
    psllw xmm1,4
    por xmm0,xmm1
    psubb xmm0,[rel q80_b32]
    mov eax,ecx
    shr eax,4
    lea eax,[rax+r9*2]
    movsx eax,byte [rsi+192+rax]        ; their scale
    movd xmm2,eax
    pshuflw xmm2,xmm2,0
    pshufd xmm2,xmm2,0
    movdqa xmm1,xmm0
    punpcklbw xmm0,xmm0
    punpckhbw xmm1,xmm1
    psraw xmm0,8
    psraw xmm1,8
    pmullw xmm0,xmm2
    pmullw xmm1,xmm2
    movdqu [rsp+rcx*2],xmm0
    movdqu [rsp+rcx*2+16],xmm1
    pxor xmm2,xmm2
    pxor xmm3,xmm3
    psubw xmm2,xmm0
    psubw xmm3,xmm1
    pmaxsw xmm0,xmm2
    pmaxsw xmm1,xmm3
    pmaxsw xmm7,xmm0
    pmaxsw xmm7,xmm1
    add ecx,16
    cmp ecx,32
    jb .v
    pshufd xmm0,xmm7,0x4e
    pmaxsw xmm7,xmm0
    pshufd xmm0,xmm7,1
    pmaxsw xmm7,xmm0
    pshuflw xmm0,xmm7,1
    pmaxsw xmm7,xmm0
    movd eax,xmm7
    movzx eax,ax                        ; m
    test eax,eax
    jz .zero
    cvtsi2ss xmm4,eax                   ; m
    movaps xmm5,xmm4
    shufps xmm5,xmm5,0
    movaps xmm3,xmm5
    addps xmm3,xmm3                     ; 2 m
    xor ecx,ecx
.q: movdqu xmm0,[rsp+rcx*2]             ; 8 weights
    movdqa xmm7,xmm0
    psraw xmm7,15                       ; the signs
    pxor xmm0,xmm7
    psubw xmm0,xmm7
    pxor xmm2,xmm2
    movdqa xmm1,xmm0
    punpcklwd xmm0,xmm2
    punpckhwd xmm1,xmm2
    cvtdq2ps xmm0,xmm0
    cvtdq2ps xmm1,xmm1
    mulps xmm0,[rel q80_254]
    mulps xmm1,[rel q80_254]
    addps xmm0,xmm5
    addps xmm1,xmm5
    divps xmm0,xmm3
    divps xmm1,xmm3
    cvttps2dq xmm0,xmm0
    cvttps2dq xmm1,xmm1
    packssdw xmm0,xmm1
    pxor xmm0,xmm7
    psubw xmm0,xmm7
    packsswb xmm0,xmm0
    movq [rdi+rcx],xmm0
    add ecx,8
    cmp ecx,32
    jb .q
    movaps xmm7,xmm6
    mulss xmm7,xmm4
    divss xmm7,[rel q80_127]
    ; (d may be negative in a file made by hand: its sign apart)
    movd r11d,xmm7
    andps xmm7,[rel cv_q51.abs]
    call .f2h
    shr r11d,16
    and r11d,0x8000
    or eax,r11d
    mov [r8],ax
.n: add rdi,32
    add r8,2
    inc r9d
    cmp r9d,8
    jb .b
    add rsi,210
    dec rdx
    jnz .sb
    add rsp,72
    ret
.f2h:
    jmp q80_f2h
.zero:
    pxor xmm0,xmm0
    movdqu [rdi],xmm0
    movdqu [rdi+16],xmm0
    mov word [r8],0
    jmp .n

; cv_q5k80: a Q5_K row as a Q8_0 row by the float route: w = fl(fl(fl(d sc) q)
; - fl(dmin mn)) (k_x_cv_q5k's steps)
cv_q5k80:
    sub rsp,136
    lea r8,[rdi+rdx]
    shr rdx,8
.sb:
    xor r9d,r9d                         ; sub-block j
.b: movzx eax,word [rsi]
    call q80_h2f
    movaps xmm4,xmm0
    movzx eax,word [rsi+2]
    call q80_h2f
    movaps xmm5,xmm0
    movzx eax,byte [rsi+r9+4]           ; X
    movzx ecx,byte [rsi+r9+8]           ; Y
    cmp r9d,4
    jae .hi
    and eax,63
    and ecx,63
    jmp .sc
.hi:
    movzx r10d,byte [rsi+r9]            ; Z: scales[j - 4]
    shr r10d,6
    shl r10d,4
    shr eax,6
    shl eax,4
    mov r11d,ecx
    and r11d,15
    or r10d,r11d
    shr ecx,4
    or ecx,eax
    mov eax,r10d
.sc:
    cvtsi2ss xmm0,eax
    mulss xmm4,xmm0
    shufps xmm4,xmm4,0                  ; fl(d sc)
    cvtsi2ss xmm0,ecx
    mulss xmm5,xmm0
    shufps xmm5,xmm5,0                  ; fl(dmin mn)
    mov eax,r9d
    shr eax,1
    shl eax,5
    lea r10,[rsi+rax+48]                ; the codes' bytes
    movd xmm6,r9d
    pxor xmm7,xmm7
    xor ecx,ecx
.w: movdqu xmm0,[r10+rcx]               ; 16 weights
    test r9d,1
    jz .lo
    psrlw xmm0,4
.lo:
    pand xmm0,[rel cv_q51.c15]
    movdqu xmm1,[rsi+rcx+16]
    psrlw xmm1,xmm6
    pand xmm1,[rel q80_b1]
    psllw xmm1,4
    por xmm0,xmm1
    pxor xmm3,xmm3
%assign _i 0
%rep 4
    movdqa xmm1,xmm0
%if _i & 2
    punpckhbw xmm1,xmm3
%else
    punpcklbw xmm1,xmm3
%endif
%if _i & 1
    punpckhwd xmm1,xmm3
%else
    punpcklwd xmm1,xmm3
%endif
    cvtdq2ps xmm1,xmm1
    mulps xmm1,xmm4
    subps xmm1,xmm5
    movups [rsp+rcx*4+16*_i],xmm1
    andps xmm1,[rel cv_q51.abs]
    maxps xmm7,xmm1
%assign _i (_i + 1)
%endrep
    add ecx,16
    cmp ecx,32
    jb .w
    mov r11,rsp
    call q80_float
    add rdi,32
    add r8,2
    inc r9d
    cmp r9d,8
    jb .b
    add rsi,176
    dec rdx
    jnz .sb
    add rsp,136
    ret

align 16
cv_q51.c15: times 16 db 15
cv_q51.c16: times 4 dd 16
cv_q51.abs: times 4 dd 0x7fffffff
cv_q51.bits:
%assign _i 0
%rep 32
    dd 1 << _i
%assign _i (_i + 1)
%endrep
q80_m127:   times 8 dw -127
q80_b3:     times 16 db 3
q80_b1:     times 16 db 1
q80_b32:    times 16 db 32
q80_254:    times 4 dd 254.0
q80_127:    dd 127.0
q80_one:    dd 1.0
q80_p112:   dd 0x77800000               ; 2^112
