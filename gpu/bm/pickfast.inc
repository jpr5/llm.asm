; ============================================================================
; gpu/bm/pickfast.inc -- what shared/pick.inc calls for each token, for the GPU engine's front end: the bytes of
; shared/math.asm's result_ok, argmax_f32 and sample_top_p with fewer passes over the logits.  There one token is a small part of a
; forward pass; here it's what the GPU waits for.  -DPICK_PLAIN leaves it out (scripts/gpu/test_pick.sh holds the two together).
;
;   the largest      four vectors at once, then where it stands first
;   exp and its sum  the scaling, the subtraction and exp in one loop, with no store but where one is needed.  Eight lanes are
;                    added up in the order of softmax_avx2, which the sum's bits hang on
;   top_p            what can reach the threshold is noted on the way: only those are looked at again
;   no top_p         where the running sum passes u.  That sum is a chain of single additions, each rounded; here it is
;                    bounded from both sides, 32 ids at a time, and where the bounds leave no doubt the id is the chain's.
;                    Else the chain itself
;   the top n        one pass that keeps the n largest
;
; What is out of the ordinary (a temperature whose inverse isn't a normal number, no finite logit, few ids) goes to
; shared/math.asm.  AVX2 and FMA, as shared/math.asm's default build.  Nothing here is outside the request's record and the stack.
; ============================================================================
%define PF_MIN          64              ; ids at least
%define PF_MAX          (1 << 20)       ; and at most
%define PF_MAP          (PF_MAX / 64)   ; bytes: a bit for eight ids

extern fast_expf_avx2

section .rodata
align 32
pf_exp_lo:      times 8 dd 0xC2317217   ; shared/math.asm f_exp_*
pf_log2e:       times 8 dd 1.4426950408889634
pf_ln2_hi:      times 8 dd 0.693359375
pf_ln2_lo:      times 8 dd -0.000212194440
pf_c2:          times 8 dd 0.5
pf_c3:          times 8 dd 0.1666666716337204
pf_c4:          times 8 dd 0.0416666679084301
pf_c5:          times 8 dd 0.008333333767950535
pf_c6:          times 8 dd 0.0013888889225199819
pf_one:         times 8 dd 1.0
pf_magic:       times 8 dd 12582912.0   ; 1.5 * 2^23: a float added to it is rounded to a whole number, in its low bits
pf_near:        dd 0.98
pf_tiny:        dd 1.0e-5               ; f_tiny
pf_2p24:        dd 5.960464477539063e-8 ; f_inv_2p24
align 8
pf_chain:       dq 2.0e-6               ; over 32 * 2^-24: 32 additions, each off by half a unit in the last place at most
pf_block:       dq 1.0e-6               ; over 5 * 2^-24: a block's own sum
pf_over:        dq 1.00001

section .text
; exp_step REG: REG = exp(REG) for eight values <= 0, fast_expf_avx2's bytes: 2^k goes into the exponent, which is that
; multiplication (k >= -64), and what is under its lower end is masked at the end.  Clobbers ymm1, ymm2, ymm3
%macro PF_EXP 1
    vcmpps ymm3,%1,[rel pf_exp_lo],13
    vmulps ymm1,%1,[rel pf_log2e]
    vaddps ymm2,ymm1,ymm13
    vsubps ymm1,ymm2,ymm13
    vfnmadd231ps %1,ymm1,ymm14
    vfnmadd231ps %1,ymm1,ymm15
    vmovaps ymm1,[rel pf_c6]
    vfmadd213ps ymm1,%1,[rel pf_c5]
    vfmadd213ps ymm1,%1,[rel pf_c4]
    vfmadd213ps ymm1,%1,[rel pf_c3]
    vfmadd213ps ymm1,%1,[rel pf_c2]
    vfmadd213ps ymm1,%1,ymm12
    vfmadd213ps ymm1,%1,ymm12
    vpslld ymm2,ymm2,23
    vpaddd ymm1,ymm1,ymm2
    vandps %1,ymm1,ymm3
%endmacro
%macro PF_EXP_CONSTS 0
    vmovaps ymm12,[rel pf_one]
    vmovaps ymm13,[rel pf_magic]
    vmovaps ymm14,[rel pf_ln2_hi]
    vmovaps ymm15,[rel pf_ln2_lo]
%endmacro

; pf_ok(rdi = f32s, rsi = how many) -> eax 1: none is infinite or a NaN, and not all are the same number.  result_ok's
%macro PF_NANS 0
    vmovups ymm4,[rdi+rcx*4-128]
    vmovups ymm5,[rdi+rcx*4-96]
    vmovups ymm6,[rdi+rcx*4-64]
    vmovups ymm7,[rdi+rcx*4-32]
    vsubps ymm4,ymm4,ymm4               ; 0, or a NaN
    vsubps ymm5,ymm5,ymm5
    vsubps ymm6,ymm6,ymm6
    vsubps ymm7,ymm7,ymm7
    vorps ymm0,ymm0,ymm4
    vorps ymm1,ymm1,ymm5
    vorps ymm2,ymm2,ymm6
    vorps ymm3,ymm3,ymm7
%endmacro
pf_ok:
    cmp rsi,PF_MIN
    jb result_ok
    vxorps ymm0,ymm0,ymm0
    vxorps ymm1,ymm1,ymm1
    vxorps ymm2,ymm2,ymm2
    vxorps ymm3,ymm3,ymm3
    mov ecx,32
.l: PF_NANS
    add rcx,32
    cmp rcx,rsi
    jbe .l
    mov rcx,rsi                         ; the last 32 (some of them again)
    PF_NANS
    vorps ymm0,ymm0,ymm1
    vorps ymm2,ymm2,ymm3
    vorps ymm0,ymm0,ymm2
    vcmpps ymm0,ymm0,ymm0,3
    xor eax,eax
    vtestps ymm0,ymm0
    jnz .no
    inc eax
    jmp result_differs
.no:
    ret

; pf_max(rdi = f32s, none a NaN, rsi = how many, 32 or more) -> xmm0 = the largest; keeps rdi, rsi
pf_max:
    vmovups ymm0,[rdi]
    vmovups ymm1,[rdi+32]
    vmovups ymm2,[rdi+64]
    vmovups ymm3,[rdi+96]
    mov ecx,64
.l: cmp rcx,rsi
    ja .last
    vmaxps ymm0,ymm0,[rdi+rcx*4-128]
    vmaxps ymm1,ymm1,[rdi+rcx*4-96]
    vmaxps ymm2,ymm2,[rdi+rcx*4-64]
    vmaxps ymm3,ymm3,[rdi+rcx*4-32]
    add rcx,32
    jmp .l
.last:                                  ; the last 32 (some of them again)
    vmaxps ymm0,ymm0,[rdi+rsi*4-128]
    vmaxps ymm1,ymm1,[rdi+rsi*4-96]
    vmaxps ymm2,ymm2,[rdi+rsi*4-64]
    vmaxps ymm3,ymm3,[rdi+rsi*4-32]
    vmaxps ymm0,ymm0,ymm1
    vmaxps ymm2,ymm2,ymm3
    vmaxps ymm0,ymm0,ymm2
    vextractf128 xmm1,ymm0,1
    vmaxps xmm0,xmm0,xmm1
    vmovhlps xmm1,xmm0,xmm0
    vmaxps xmm0,xmm0,xmm1
    vmovshdup xmm1,xmm0
    vmaxss xmm0,xmm0,xmm1
    ret

; pf_argmax(rdi = f32s, none a NaN, rsi = how many) -> rax = where the largest stands first, xmm0 = it.  argmax_f32's
pf_argmax:
    cmp rsi,PF_MIN
    jb argmax_f32
    call pf_max
    vbroadcastss ymm1,xmm0
    xor ecx,ecx
.l: lea rax,[rcx+32]
    cmp rax,rsi
    ja .rest
    vcmpps ymm2,ymm1,[rdi+rcx*4],0
    vcmpps ymm3,ymm1,[rdi+rcx*4+32],0
    vcmpps ymm4,ymm1,[rdi+rcx*4+64],0
    vcmpps ymm5,ymm1,[rdi+rcx*4+96],0
    vorps ymm6,ymm2,ymm3
    vorps ymm7,ymm4,ymm5
    vorps ymm6,ymm6,ymm7
    vtestps ymm6,ymm6
    jnz .here
    mov rcx,rax
    jmp .l
.here:
    vmovmskps eax,ymm2
    vmovmskps edx,ymm3
    shl edx,8
    or eax,edx
    vmovmskps edx,ymm4
    shl edx,16
    or eax,edx
    vmovmskps edx,ymm5
    shl edx,24
    or eax,edx
    tzcnt eax,eax
    add rax,rcx
    ret
.rest:
    vucomiss xmm0,[rdi+rcx*4]
    je .r
    inc rcx
    jmp .rest
.r: mov rax,rcx
    ret

; pf_sum MODE: over rdi = f32s, rsi = how many, with ymm8 = the factor, ymm9 = the largest product: xmm7 = the sum of
; e = exp(x * factor - largest) in softmax_avx2's order, xmm10 = the largest e.  MODE 0: no more; 1: every e to rdx; 2: eight
; with one of ymm11 or more go to rdx, their bit to r8; the last ones, fewer than eight, go there without a bit
%macro PF_SUM 1
    PF_EXP_CONSTS
    vxorps ymm7,ymm7,ymm7
    vxorps ymm10,ymm10,ymm10
    xor ecx,ecx
%%l:
    lea rax,[rcx+8]
    cmp rax,rsi
    ja %%tail
%if %1 == 0
    vmovups ymm0,[rdi+rcx*4]
%else
    vmulps ymm0,ymm8,[rdi+rcx*4]
%endif
    vsubps ymm0,ymm0,ymm9
    PF_EXP ymm0
    vaddps ymm7,ymm7,ymm0
    vmaxps ymm10,ymm10,ymm0
%if %1 == 1
    vmovups [rdx+rcx*4],ymm0
%elif %1 == 2
    vcmpps ymm1,ymm0,ymm11,13
    vtestps ymm1,ymm1
    jnz %%note
%%noted:
%endif
    mov rcx,rax
    jmp %%l
%if %1 == 2
%%note:
    vmovups [rdx+rcx*4],ymm0
    shr ecx,3
    bts [r8],rcx
    mov rcx,rax
    jmp %%l
%endif
%%tail:
    vextractf128 xmm1,ymm7,1
    vaddps xmm7,xmm7,xmm1
    vhaddps xmm7,xmm7,xmm7
    vhaddps xmm7,xmm7,xmm7
    vextractf128 xmm1,ymm10,1
    vmaxps xmm10,xmm10,xmm1
    vmovhlps xmm1,xmm10,xmm10
    vmaxps xmm10,xmm10,xmm1
    vmovshdup xmm1,xmm10
    vmaxss xmm10,xmm10,xmm1
%%t:
    cmp rcx,rsi
    jae %%r
    vmovss xmm0,[rdi+rcx*4]
%if %1
    vmulss xmm0,xmm0,xmm8
%endif
    vsubss xmm0,xmm0,xmm9
    PF_EXP ymm0
    vaddss xmm7,xmm7,xmm0
    vmaxss xmm10,xmm10,xmm0
%if %1
    vmovss [rdx+rcx*4],xmm0
%endif
    inc rcx
    jmp %%t
%%r:
%endmacro

; pf_sample: sample_top_p's arguments and its answer
pf_sample:
    test r9,r9
    jnz sample_top_p
    lea rax,[rdx-PF_MIN]
    cmp rax,PF_MAX - PF_MIN
    ja sample_top_p
    vmovss xmm8,[rel pf_one]
    vdivss xmm8,xmm8,xmm0
    vmovd eax,xmm8
    sub eax,0x00800000
    cmp eax,0x7F000000
    jae sample_top_p
    vmovaps xmm4,xmm0                   ; (kept for sample_top_p)
    mov r10,rcx
    mov r11,rsi
    mov rsi,rdx
    call .largest
    vmulss xmm9,xmm0,xmm8
    vmovd eax,xmm9
    and eax,0x7FFFFFFF
    cmp eax,0x7F800000
    jae .plain
    vbroadcastss ymm8,xmm8
    vbroadcastss ymm9,xmm9
    mov rdx,r11
    push rbx
    push rbp
    mov rbp,rsp
    ; u: xorshift64*
    mov rax,[r10]
    mov rbx,rax
    shr rbx,12
    xor rax,rbx
    mov rbx,rax
    shl rbx,25
    xor rax,rbx
    mov rbx,rax
    shr rbx,27
    xor rax,rbx
    mov [r10],rax
    mov rbx,0x2545F4914F6CDD1D
    imul rax,rbx
    shr rax,40
    vxorps xmm6,xmm6,xmm6
    vcvtsi2ss xmm6,xmm6,eax
    vmulss xmm6,xmm6,[rel pf_2p24]
    vmovss xmm5,[rel pf_one]
    vsubss xmm5,xmm5,xmm1               ; 1 - top_p
    vucomiss xmm5,[rel pf_tiny]
    jbe .all
    ; ---- top_p: kept is p >= the largest p * (1 - top_p); the largest e is 1, so that no smaller e than nearly that can be
    sub rsp,PF_MAP
    mov r8,rsp
    lea rcx,[rsi+511]
    shr rcx,9
    xor eax,eax
.zero:
    mov [r8+rcx*8-8],rax
    dec rcx
    jnz .zero
    vmulss xmm11,xmm5,[rel pf_near]
    vbroadcastss ymm11,xmm11
    PF_SUM 2
    vmovss xmm0,[rel pf_one]
    vdivss xmm0,xmm0,xmm7
    vmulss xmm3,xmm10,xmm0
    vmulss xmm3,xmm3,xmm5               ; the threshold
    vbroadcastss ymm8,xmm0
    vbroadcastss ymm9,xmm3
    ; their probabilities, and the sum of those kept
    vxorps xmm4,xmm4,xmm4
    xor r9d,r9d                         ; a word of the bits
.k_w:
    mov r10,[r8+r9*8]
.k_b:
    test r10,r10
    jz .k_n
    tzcnt rax,r10
    btr r10,rax
    mov rcx,r9
    shl rcx,6
    add rcx,rax
    shl rcx,5
    add rcx,rdx
    vmulps ymm0,ymm8,[rcx]
    vmovups [rcx],ymm0
    vcmpps ymm1,ymm0,ymm9,13
    vmovmskps eax,ymm1
.k_a:
    test eax,eax
    jz .k_b
    tzcnt ebx,eax
    btr eax,ebx
    vaddss xmm4,xmm4,[rcx+rbx*4]
    jmp .k_a
.k_n:
    inc r9
    lea rax,[rsi+511]
    shr rax,9
    cmp r9,rax
    jb .k_w
    mov rcx,rsi
    and rcx,-8
.k_t:
    cmp rcx,rsi
    jae .k_r
    vmulss xmm0,xmm8,[rdx+rcx*4]
    vmovss [rdx+rcx*4],xmm0
    vucomiss xmm0,xmm3
    jb .k_tn
    vaddss xmm4,xmm4,xmm0
.k_tn:
    inc rcx
    jmp .k_t
.k_r:
    vmulss xmm6,xmm6,xmm4               ; u of that sum
    ; and the first of them whose running sum gets there
    vxorps xmm4,xmm4,xmm4
    xor r9d,r9d
    xor r11d,r11d                       ; the last one kept
.c_w:
    mov r10,[r8+r9*8]
.c_b:
    test r10,r10
    jz .c_n
    tzcnt rax,r10
    btr r10,rax
    mov rcx,r9
    shl rcx,6
    add rcx,rax
    shl rcx,3
    vcmpps ymm1,ymm9,[rdx+rcx*4],2
    vmovmskps eax,ymm1
.c_a:
    test eax,eax
    jz .c_b
    tzcnt ebx,eax
    btr eax,ebx
    lea r11,[rcx+rbx]
    vaddss xmm4,xmm4,[rdx+r11*4]
    vucomiss xmm4,xmm6
    jae .c_r
    jmp .c_a
.c_n:
    inc r9
    lea rax,[rsi+511]
    shr rax,9
    cmp r9,rax
    jb .c_w
    mov rcx,rsi
    and rcx,-8
.c_t:
    cmp rcx,rsi
    jae .c_r
    vmovss xmm0,[rdx+rcx*4]
    vucomiss xmm0,xmm3
    jb .c_tn
    mov r11,rcx
    vaddss xmm4,xmm4,xmm0
    vucomiss xmm4,xmm6
    jae .c_r
.c_tn:
    inc rcx
    jmp .c_t
.c_r:
    mov rax,r11
.r: mov rsp,rbp
    pop rbp
    pop rbx
    ret
.largest:
    vmovaps xmm5,xmm1
    call pf_max
    vmovaps xmm1,xmm5
    ret
.plain:
    mov rdx,rsi
    mov rsi,r11
    mov rcx,r10
    vmovaps xmm0,xmm4
    xor r9d,r9d
    jmp sample_top_p
    ; ---- every id: the first whose running sum reaches u
.all:
    PF_SUM 1
    vmovss xmm0,[rel pf_one]
    vdivss xmm8,xmm0,xmm7
    vbroadcastss ymm8,xmm8
    vcvtss2sd xmm9,xmm9,xmm6            ; u
    vxorpd xmm4,xmm4,xmm4               ; the true sum so far
    vxorpd xmm5,xmm5,xmm5               ; how far the chain can be from it
    xor ecx,ecx
.b: lea rax,[rcx+32]
    cmp rax,rsi
    ja .chain
    vmulps ymm0,ymm8,[rdx+rcx*4]
    vmulps ymm1,ymm8,[rdx+rcx*4+32]
    vmulps ymm2,ymm8,[rdx+rcx*4+64]
    vmulps ymm3,ymm8,[rdx+rcx*4+96]
    vaddps ymm0,ymm0,ymm1
    vaddps ymm2,ymm2,ymm3
    vaddps ymm0,ymm0,ymm2
    vextractf128 xmm1,ymm0,1
    vaddps xmm0,xmm0,xmm1
    vmovhlps xmm1,xmm0,xmm0
    vaddps xmm0,xmm0,xmm1
    vmovshdup xmm1,xmm0
    vaddss xmm0,xmm0,xmm1
    vcvtss2sd xmm0,xmm0,xmm0            ; the block's
    vaddsd xmm10,xmm4,xmm0
    ; an addition is off by half a unit of the sum's last place at most, and never by more than what is added
    vaddsd xmm1,xmm10,xmm5
    vmulsd xmm1,xmm1,[rel pf_chain]
    vmulsd xmm2,xmm0,[rel pf_over]
    vminsd xmm1,xmm1,xmm2
    vmulsd xmm2,xmm0,[rel pf_block]
    vaddsd xmm1,xmm1,xmm2
    vaddsd xmm11,xmm5,xmm1
    vaddsd xmm1,xmm10,xmm11
    vucomisd xmm1,xmm9
    jae .in
    vmovapd xmm4,xmm10
    vmovapd xmm5,xmm11
    mov rcx,rax
    jmp .b
.in:                                    ; it may be in this block (rcx .. rax)
    vsubsd xmm2,xmm9,xmm11              ; under this: surely not there yet
    vaddsd xmm3,xmm9,xmm11              ; from this on: surely there
.i: vmulss xmm0,xmm8,[rdx+rcx*4]
    vcvtss2sd xmm0,xmm0,xmm0
    vaddsd xmm1,xmm4,xmm0
    vucomisd xmm1,xmm2
    jae .i_at
    vmovapd xmm4,xmm1
    inc rcx
    cmp rcx,rax
    jb .i
    jmp .chain                          ; (on the edge)
.i_at:
    vucomisd xmm4,xmm2                  ; not there before it, and there with it?
    jae .chain
    vucomisd xmm1,xmm3
    jb .chain
    mov rax,rcx
    jmp .r
.chain:                                 ; sample_top_p's .full_cdf
    vxorps xmm4,xmm4,xmm4
    vxorps xmm5,xmm5,xmm5
    xor eax,eax
    xor r11d,r11d
.ch:
    cmp rax,rsi
    jae .ch_r
    vmulss xmm0,xmm8,[rdx+rax*4]
    vucomiss xmm0,xmm5
    jbe .ch_n
    mov r11,rax
    vaddss xmm4,xmm4,xmm0
    vucomiss xmm4,xmm6
    jae .ch_r
.ch_n:
    inc rax
    jmp .ch
.ch_r:
    mov rax,r11
    jmp .r

; pf_logz(rdi = the logits, rsi = how many) -> CF clear, rax = argmax_f32's, xmm0 = p of it, softmax_avx2's; CF set: not here
pf_logz:
    cmp rsi,PF_MIN
    jb .r
    call pf_argmax
    vmovd ecx,xmm0
    and ecx,0x7FFFFFFF
    cmp ecx,0x7F800000
    cmc
    jc .r
    push rax
    vbroadcastss ymm9,xmm0
    PF_SUM 0
    pop rax
    vmovss xmm0,[rdi+rax*4]
    vsubss xmm0,xmm0,xmm9
    PF_EXP ymm0
    vmovss xmm1,[rel pf_one]
    vdivss xmm1,xmm1,xmm7
    vmulss xmm0,xmm0,xmm1
    clc
.r: ret

; pf_top(rdi = the logits, rsi = how many, edx = n, 1 .. 20, rcx = {u32 id, f32 logit} * n) -> eax 1: the n largest, falling,
; of equals the lower id first, as n times argmax_f32 with the found ones at -inf; 0: fewer than n are over -inf
pf_top:
    push rbx
    push r12
    push r13
    cmp rsi,PF_MIN
    jb .no
    mov r8,rcx
    mov r9d,edx
    xor r10d,r10d                       ; how many there are
    mov eax,0xFF800000                  ; what the next one has to exceed
    vmovd xmm0,eax
    vbroadcastss ymm0,xmm0
    xor r11d,r11d
.l: lea rax,[r11+32]
    cmp rax,rsi
    ja .rest
    vcmpps ymm1,ymm0,[rdi+r11*4],1
    vcmpps ymm2,ymm0,[rdi+r11*4+32],1
    vcmpps ymm3,ymm0,[rdi+r11*4+64],1
    vcmpps ymm4,ymm0,[rdi+r11*4+96],1
    vorps ymm5,ymm1,ymm2
    vorps ymm6,ymm3,ymm4
    vorps ymm5,ymm5,ymm6
    vtestps ymm5,ymm5
    jnz .some
    mov r11,rax
    jmp .l
.some:
    vmovmskps r12d,ymm1
    vmovmskps eax,ymm2
    shl eax,8
    or r12d,eax
    vmovmskps eax,ymm3
    shl eax,16
    or r12d,eax
    vmovmskps eax,ymm4
    shl eax,24
    or r12d,eax
.s: tzcnt ebx,r12d
    btr r12d,ebx
    add rbx,r11
    call .take
    test r12d,r12d
    jnz .s
    add r11,32
    jmp .l
.rest:
    cmp r11,rsi
    jae .end
    mov rbx,r11
    call .take
    inc r11
    jmp .rest
.end:
    xor eax,eax
    cmp r10d,r9d
    sete al
    jmp .r
.no:
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret
.take:                                  ; id rbx, if it exceeds the last one's
    vmovss xmm7,[rdi+rbx*4]
    vucomiss xmm7,xmm0
    jbe .t_r
    mov ecx,r10d
    cmp ecx,r9d
    jb .t_room
    dec ecx                             ; the last one goes
    jmp .t_put
.t_room:
    inc r10d
.t_put:                                 ; rcx: a free place, after those that aren't smaller
    test ecx,ecx
    jz .t_here
    vucomiss xmm7,[r8+rcx*8-4]
    jbe .t_here
    mov rax,[r8+rcx*8-8]
    mov [r8+rcx*8],rax
    dec ecx
    jmp .t_put
.t_here:
    mov [r8+rcx*8],ebx
    vmovss [r8+rcx*8+4],xmm7
    cmp r10d,r9d
    jb .t_r
    vbroadcastss ymm0,[r8+r9*8-4]
.t_r:
    ret
