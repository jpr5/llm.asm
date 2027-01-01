; ============================================================================
; dn_replay.inc -- a pass with guesses leaves a DeltaNet's or Mamba-2's state as it is behind the pass's first token
; (docs/USAGE.md "Guess-ahead"), included by transformer.asm.  aarch64/dn_replay.inc is the same.
;
; The first token of a pass is one of the text; those behind it are guesses.  Its update of a head's state S goes into S,
; the guesses' go to a scratch of one head, and what they were made of is kept: k, v, dec, beta (Mamba-2: x, B, dA, dt).  Of the guesses that were
; right dn_pn says how many, and the next pass runs their updates on S before that of its own token of the text, with the head in the
; cache anyway.  So no copy of S is made or put back, and the operations on it are those of a text without guesses, in their order.
;
;   dn_ready() -> rax 0: there is room for it, or the model has no such layer (dn_kept 0); below 0: no memory
;   dn_rn                u64: 1: the pass that runs now has guesses (0: all of its tokens go into S)
;   dn_way               u8 by row of it: 0 a token of the text, 1 its request's first guess, 2 a guess behind that
;   dn_pn, dn_pf         u8 by row: kept updates that its S lacks, and the first one's place: a guess's is its row less one
;   dn_flip()            a pass with guesses is over: what it kept is what dn_pn and dn_pf speak of now, and the next one writes elsewhere.
;                        Clobbers rax
;   dn_settle()          those of row 0 go into S now, across the pool: before anybody but such a pass reads it
;   dn_settle_at(rdi S)  the same for this one
;   dn_forget()          a text is over: what is kept of it goes
; ============================================================================
%if MTP_RUN
global dn_ready, dn_settle, dn_settle_at, dn_forget, dn_flip, dn_rn, dn_way, dn_pn, dn_pf, dn_used, dn_kept, dn_states
%if Q35B
extern deltanet_head_to, deltanet_head_on
%else
extern ssm_scan_head_to, ssm_scan_head_on
global gh_state
%endif
; what one guess's update of a head was made of
%define DNK_DEC     0
%define DNK_BETA    4
%define DNK_K       64
%define DNK_V       (64 + 512)
%define DNK_X       64                  ; (Mamba-2: dA, dt, from here x, and B behind it)

section .bss
alignb 8
dn_rn:      resq 1
dn_s:       resq 1                      ; dn_settle_range's S
dn_way:     resb PREFILL_BATCH_MAX
dn_pn:      resb PREFILL_BATCH_MAX
dn_pf:      resb PREFILL_BATCH_MAX
alignb 8
dn_l:       resq 1                      ; layers with a state, heads of each, bytes of a head's S, and of what one guess's update of it was made of
dn_h:       resq 1
dn_sb:      resq 1
dn_kb:      resq 1
dn_kept:    resq 1                      ; [DN_MOST][layer][head] dn_kb (0: no memory yet, or no such layer)
dn_old:     resq 1                      ; the same of the pass before
dn_scr:     resq 1                      ; [head] a state: a layer's heads run at once, its layers one after the other
dn_used:    resq 1                      ; places of dn_kept that a text wrote
section .text

; dn_states() -> rax = bytes of all S (a multiple of 64), which stand in front of the conv histories.  Leaf; clobbers nothing else
dn_states:
    push    rcx
%if Q35B
    lea     rcx, [rel g_ctx]
    mov     rax, [rcx + CTX_N_LIN]
    imul    rax, [rcx + CTX_LIN_HEADS]
    shl     rax, 16
%else
    mov     rax, [rel g_gh_nssm]
    imul    rax, [rel g_gh_h]
    imul    rax, [rel g_gh_p]
    imul    rax, [rel g_gh_n]
    shl     rax, 2
%endif
    pop     rcx
    ret

dn_ready:
    xor     eax, eax
    mov     [rel dn_rn], rax
    cmp     [rel dn_kept], rax
    jne     .ret
    call    dn_states
    test    rax, rax
    jz      .ret
%if Q35B
    lea     rcx, [rel g_ctx]
    mov     rax, [rcx + CTX_N_LIN]
    mov     rcx, [rcx + CTX_LIN_HEADS]
    mov     edx, 65536
    mov     esi, DNK_V + 512
%else
    mov     rax, [rel g_gh_nssm]
    mov     rcx, [rel g_gh_h]
    mov     rdx, [rel g_gh_p]
    mov     rsi, [rel g_gh_n]
    lea     rdi, [rdx + rsi]
    imul    rdx, rsi
    shl     rdx, 2
    lea     rsi, [rdi*4 + DNK_X + 63]
    and     rsi, -64
%endif
    mov     [rel dn_l], rax
    mov     [rel dn_h], rcx
    mov     [rel dn_sb], rdx
    mov     [rel dn_kb], rsi
    push    rbx
    push    r12
    push    r13                         ; 3 pushes + ret = 32
    imul    rax, rcx
    imul    rax, rsi                    ; one guess's
    imul    r12, rax, DN_FIRST
    imul    rbx, rax, DN_MOST
    mov     r13, rcx
    imul    r13, rdx                    ; the scratch
    lea     rdi, [rbx*2 + r13]
    call    sys_mmap_anon
    test    rax, rax
    js      .out
    mov     [rel dn_kept], rax
    lea     rcx, [rax + rbx]
    mov     [rel dn_old], rcx
    add     rbx, rcx
    mov     [rel dn_scr], rbx
    mov     rcx, r12                    ; pages are made now, for so many guesses: the first pass with guesses is timed
    call    .touch
    mov     rcx, r12
    mov     rax, [rel dn_old]
    call    .touch
    mov     rcx, r13
    mov     rax, rbx
    call    .touch
    xor     eax, eax
.out:
    pop     r13
    pop     r12
    pop     rbx
.ret:
    ret
.touch:                                 ; rcx bytes at rax
    mov     byte [rax], 0
    add     rax, 4096
    sub     rcx, 4096
    ja      .touch
    ret

; dn_place(r10 which of the kept, r13 layer, r12 head) -> r11.  Leaf
dn_place:
    mov     r11, r10
    imul    r11, [rel dn_l]
    add     r11, r13
    imul    r11, [rel dn_h]
    add     r11, r12
    imul    r11, [rel dn_kb]
    add     r11, [rel dn_kept]
    ret

dn_flip:
    mov     qword [rel dn_rn], 0
    mov     rax, [rel dn_kept]
    xchg    rax, [rel dn_old]
    mov     [rel dn_kept], rax
    ret

%if Q35B
; dn_step: deltanet_head_avx2's arguments (rdi S, rsi q, rdx k, rcx v, r8 o, r9 scratch, xmm0 dec, xmm1 beta), and rax = which
; token of the pass, r13 layer, r12 head.  Clobbers what that does
dn_step:
    cmp     qword [rel dn_rn], 0
    je      .text
    lea     r10, [rel dn_way]
    movzx   r10d, byte [r10 + rax]
    test    r10d, r10d
    jz      .text
    push    r10
    lea     r10, [rax - 1]              ; a guess
    call    dn_place
    pop     r10
    vmovss  [r11 + DNK_DEC], xmm0
    vmovss  [r11 + DNK_BETA], xmm1
%assign i 0
%rep 16
    vmovups ymm2, [rdx + i]
    vmovups ymm3, [rcx + i]
    vmovups [r11 + DNK_K + i], ymm2
    vmovups [r11 + DNK_V + i], ymm3
%assign i i + 32
%endrep
    mov     rax, r12
    shl     rax, 16
    add     rax, [rel dn_scr]
    cmp     r10d, 2                     ; a request's first guess reads S, the others what the one before left
    cmove   rdi, rax
    jmp     deltanet_head_to
.text:
    lea     r10, [rel dn_pn]
    cmp     byte [r10 + rax], 0
    je      deltanet_head_avx2
    push    rsi
    push    rdx
    push    rcx
    push    r8
    sub     rsp, 8                      ; 4 pushes + 8 + ret = 48
    vmovss  [rsp], xmm0
    vmovss  [rsp + 4], xmm1
    call    dn_catch
    vmovss  xmm0, [rsp]
    vmovss  xmm1, [rsp + 4]
    add     rsp, 8
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    jmp     deltanet_head_avx2

; dn_catch(rax row, rdi S, r9 scratch, r13 layer, r12 head): the kept updates that it lacks, one or more.  Keeps rdi, r9
dn_catch:
    lea     r10, [rel dn_pn]
    movzx   r11d, byte [r10 + rax]
    movzx   r10d, byte [r10 + rax + (dn_pf - dn_pn)]
    add     r11, r10
    push    r11
    push    r11
.l: call    dn_place
    sub     r11, [rel dn_kept]
    add     r11, [rel dn_old]
    vmovss  xmm0, [r11 + DNK_DEC]
    vmovss  xmm1, [r11 + DNK_BETA]
    lea     rdx, [r11 + DNK_K]
    lea     rcx, [r11 + DNK_V]
    push    r10
    call    deltanet_head_on
    pop     r10
    inc     r10
    cmp     r10, [rsp]
    jb      .l
    pop     r11
    pop     r11
    ret

%else
; ssm_step: ssm_scan_head's arguments (rdi S, rsi x, rdx B, rcx C, r8 y, r9 P, r10 N, xmm0 dA, xmm1 dt, xmm2 D), and rbp = which token of the
; pass, rbx the layer's entry, r12 head.  Clobbers what that does, and r10
ssm_step:
    cmp     qword [rel dn_rn], 0
    je      .text
    lea     rax, [rel dn_way]
    movzx   eax, byte [rax + rbp]
    test    eax, eax
    jz      .text
    push    r12
    push    r13
    push    rax
    push    r10
    mov     r13d, [rbx + GHL_ORD]
    lea     r10, [rbp - 1]              ; a guess
    call    dn_place
    pop     r10
    vmovss  [r11 + DNK_DEC], xmm0
    vmovss  [r11 + DNK_BETA], xmm1
    xor     eax, eax
.x: vmovups ymm3, [rsi + rax*4]
    vmovups [r11 + DNK_X + rax*4], ymm3
    add     rax, 8
    cmp     rax, r9
    jb      .x
    lea     r11, [r11 + r9*4 + DNK_X]
    xor     eax, eax
.b: vmovss  xmm3, [rdx + rax*4]
    vmovss  [r11 + rax*4], xmm3
    inc     rax
    cmp     rax, r10
    jb      .b
    imul    r12, [rel dn_sb]
    add     r12, [rel dn_scr]
    pop     rax
    cmp     eax, 2                      ; a request's first guess reads S, the others what the one before left
    cmove   rdi, r12
    call    ssm_scan_head_to
    pop     r13
    pop     r12
    ret
.text:
    lea     rax, [rel dn_pn]
    cmp     byte [rax + rbp], 0
    je      ssm_scan_head
    push    r13
    push    rsi
    push    rdx
    push    rcx
    push    r8
    push    r9
    push    r10
    sub     rsp, 16
    vmovss  [rsp], xmm0
    vmovss  [rsp + 4], xmm1
    vmovss  [rsp + 8], xmm2
    mov     r13d, [rbx + GHL_ORD]
    mov     rax, rbp
    call    dn_catch
    vmovss  xmm0, [rsp]
    vmovss  xmm1, [rsp + 4]
    vmovss  xmm2, [rsp + 8]
    add     rsp, 16
    pop     r10
    pop     r9
    pop     r8
    pop     rcx
    pop     rdx
    pop     rsi
    pop     r13
    jmp     ssm_scan_head

; dn_catch(rax row, rdi S, r13 layer, r12 head): the kept updates that it lacks, one or more.  Keeps rdi
dn_catch:
    lea     r10, [rel dn_pn]
    movzx   r11d, byte [r10 + rax]
    movzx   r10d, byte [r10 + rax + (dn_pf - dn_pn)]
    add     r11, r10
    push    r11
    push    r11
.l: call    dn_place
    sub     r11, [rel dn_kept]
    add     r11, [rel dn_old]
    vmovss  xmm0, [r11 + DNK_DEC]
    vmovss  xmm1, [r11 + DNK_BETA]
    lea     rsi, [r11 + DNK_X]
    mov     r9, [rel g_gh_p]
    lea     rdx, [rsi + r9*4]
    push    r10
    mov     r10, [rel g_gh_n]
    call    ssm_scan_head_on
    pop     r10
    inc     r10
    cmp     r10, [rsp]
    jb      .l
    pop     r11
    pop     r11
    ret
%endif

dn_settle:
%if Q35B
    mov     rdi, [rel g_ctx + CTX_BUF_DN_STATE]
%else
    mov     rdi, [rel gh_state]
%endif
dn_settle_at:
    cmp     byte [rel dn_pn], 0
    je      .ret
    sub     rsp, 8
    mov     [rel dn_s], rdi
    lea     rdi, [rel dn_settle_range]
    mov     rsi, [rel dn_l]
    imul    rsi, [rel dn_h]
    call    tp_run
    mov     byte [rel dn_pn], 0
    add     rsp, 8
.ret:
    ret

; dn_settle_range(rdi i0, rsi i1): of all layers' heads
dn_settle_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    sub     rsp, 520                    ; 4 pushes + 520 + ret = 560
    mov     rbx, rdi
    mov     rbp, rsi
.l: cmp     rbx, rbp
    jae     .done
    mov     rax, rbx
    xor     edx, edx
    div     qword [rel dn_h]
    mov     r13, rax
    mov     r12, rdx
    mov     rdi, rbx
    imul    rdi, [rel dn_sb]
    add     rdi, [rel dn_s]
    mov     r9, rsp
    xor     eax, eax                    ; (row 0's)
    call    dn_catch
    inc     rbx
    jmp     .l
.done:
    add     rsp, 520
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

dn_forget:
    xor     eax, eax
    mov     [rel dn_pn], al
    mov     [rel dn_rn], rax
    cmp     [rel dn_used], rax
    je      .ret
    mov     rcx, [rel dn_l]
    imul    rcx, [rel dn_h]
    imul    rcx, [rel dn_kb]
    imul    rcx, [rel dn_used]
    shr     rcx, 2
    mov     rdx, rcx
    mov     rdi, [rel dn_kept]
    xor     eax, eax
    cld
    rep     stosd
    mov     rcx, rdx
    mov     rdi, [rel dn_old]
    rep     stosd
    mov     rcx, [rel dn_h]             ; and the scratch
    imul    rcx, [rel dn_sb]
    shr     rcx, 2
    mov     rdi, [rel dn_scr]
    rep     stosd
    mov     [rel dn_used], rax
.ret:
    ret
%endif
