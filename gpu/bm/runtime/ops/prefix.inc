; ============================================================================
; runtime/ops/prefix.inc -- the start of a prompt that is in the cache already
; (included by prog.asm, for every backend).
;
; A chat sends its whole history with each message.  ops_keep, in lo_reset's
; place, compares the new prompt's ids with those that the cache was filled
; from and sets the position behind what is the same; the caller then reads the
; rest.  Every byte that comes out is a fresh start's:
;   exact mode   from any position that was read as a prompt: K and V there
;                don't depend on the chunk (docs/EXACT.md).  Not from one that a
;                step read: a file's Q6_K matrices have another form for those
;                (prog.asm wsel)
;   fast mode    from a whole chunk's end, counted from position 0: the
;                chunks before it had the same ids at the same places in both,
;                and those after it are the ones that a fresh start cuts
;   a ring       (ring(w), opg.inc) only while the w - 1 positions before the
;                new start have not been written over
;   other state  (`zero`: conv, delta, Mamba) has seen every token and can't go
;                back: always a fresh start
; The prompt's last token is always read, for its logits.
; PFX_PLANT, for the test (scripts/gpu/test_prefix.py), leaves a rule out: 1 a
; step's positions count too, 2 one position more than is the same, 3 the ring, 4 the
; answer of a damaged file (finite.inc).
; ============================================================================
%define PFX_IDS         65536           ; (the longest context a program has)
%ifndef PFX_PLANT
%define PFX_PLANT       0
%endif

section .bss
alignb 8
pfx_ring:       resq 1                  ; positions that can be gone back, over all rings (-1: any)
pfx_n:          resd 1                  ; positions 0 .. n - 1 were read as a prompt, without a gap
pfx_full:       resd 1                  ; and up to here in whole chunks
pfx_high:       resd 1                  ; positions written since the last fresh start (at the last ops_keep)
pfx_ids:        resd PFX_IDS            ; the ids they read

section .text
global ops_keep

; pfx_init(): before the caches are made
pfx_init:
    mov qword [rel pfx_ring],-1
pfx_reset:
    mov dword [rel pfx_n],0
    mov dword [rel pfx_full],0
    mov dword [rel pfx_high],0
    ret

; pfx_room(rcx = a window, rax = its ring's positions, rdx = the context): keeps all but rcx
pfx_room:
    cmp rax,rdx                         ; (nothing in it is written over)
    jae .r
    neg rcx
    lea rcx,[rax+rcx+1]                 ; R - (w - 1)
    cmp rcx,[rel pfx_ring]
    jae .r
    mov [rel pfx_ring],rcx
.r: ret

; pfx_add(rdi = ids, esi = how many): a chunk that has run, g_pos behind it
pfx_add:
    cmp dword [rel ops_failed],0
    jne .r
    mov edx,[rel g_pos]
    cmp edx,PFX_IDS
    ja .r
    sub edx,esi
    cmp edx,[rel pfx_n]                 ; (a step came between)
    jne .r
    mov ecx,esi
    cmp rcx,[rel g_chunk_max]
    jne .n
    cmp edx,[rel pfx_full]
    jne .n
    add [rel pfx_full],esi
.n: add [rel pfx_n],esi
    lea rax,[rel pfx_ids]
    lea rax,[rax+rdx*4]
    mov rsi,rdi
    mov rdi,rax
    rep movsd
.r: ret

; ops_keep(rdi = a prompt's ids, rsi = how many) -> rax: as many of them stand in
; the cache and the position is behind them: lo_prefill takes the rest (at least
; one). 0: as after lo_reset
ops_keep:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,rsi
    mov eax,[rel g_pos]
    cmp eax,[rel pfx_high]
    jbe .h
    mov [rel pfx_high],eax
.h: cmp dword [rel ops_failed],0
    jne .fresh
%if PFX_PLANT != 4
    cmp dword [rel fin_hit],0           ; it read a damaged weight: so would what is kept
    jne .fresh
%endif
    call pfx_can
    jz .fresh
    test r13,r13
    jz .fresh
    lea rcx,[r13-1]
    mov eax,[rel pfx_n]
    cmp rcx,rax
    cmova rcx,rax
    lea rdx,[rel pfx_ids]
    xor ebx,ebx
.l: cmp rbx,rcx
    jae .same
    mov eax,[rdx+rbx*4]
    cmp eax,[r12+rbx*4]
    jne .same
    inc rbx
    jmp .l
.same:
%if PFX_PLANT == 2
    cmp rbx,rcx
    adc rbx,0
%endif
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jnz .ring
    mov eax,[rel pfx_full]
    cmp rbx,rax
    cmova rbx,rax
    mov rax,rbx
    xor edx,edx
    div qword [rel g_chunk_max]
    sub rbx,rdx
.ring:
%if PFX_PLANT != 3
    mov eax,[rel pfx_high]
    sub rax,rbx
    cmp rax,[rel pfx_ring]
    ja .fresh
%endif
    test rbx,rbx
    jz .fresh
    mov [rel g_pos],ebx
    mov [rel pfx_n],ebx
    cmp [rel pfx_full],ebx
    jbe .f
    mov [rel pfx_full],ebx
.f: call fin_reset
    mov rax,rbx
    jmp .r
.fresh:
    call lo_reset
    xor eax,eax
.r: pop r13
    pop r12
    pop rbx
    ret

; ops_out_clear(): the last answer's token back to 0, for tieops: a run whose token nothing wrote (no GPU behind it) shows
global ops_out_clear
ops_out_clear:
    sub rsp,8
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_out_tok
    mov rcx,[rel ops_ctx+OC_STATE]
    mov dword [rcx+rax],0
    add rsp,8
    ret

; pfx_can() -> ZF 0: no layer has a state that can't go back
pfx_can:
    mov rdx,[rel g_prog]
    mov eax,[rdx+PH_ST]
    add rax,rdx
    xor ecx,ecx
    lea r8,[rel g_st_bytes]
.s: cmp ecx,[rdx+PH_NST]
    jae .y
    cmp qword [r8+rcx*8],0
    je .n
    cmp dword [rax+8],0
    jne .no
.n: add rax,12
    inc ecx
    jmp .s
.y: or eax,1
    ret
.no:
    xor eax,eax
    ret
