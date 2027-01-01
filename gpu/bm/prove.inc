; ============================================================================
; gpu/bm/prove.inc -- a result was no number, or all numbers of it were the same (result_ok): was it that request, or
; is it the GPU?  (included by engine.asm; the containers' engine and the GPU images')
;
;   engine_odd     a request has ended with GEN_NOT_FINITE
;   engine_prove   a prompt that is known to be sound, a full chunk long, as real ones are read, and a written token.
;                  Right is: numbers, and not all the same.  Nothing is recorded at the start that it is held
;                  against, so a start costs nothing, and a GPU that was wrong from the start isn't taken for right
;
; What follows from a wrong one is the host's: a container's worker ends (gpu/vfio/worker.asm), an image restarts.
; ============================================================================
%define PROVE_IDS       2048
%macro PV_NOTE 0-1+
%endmacro
%macro PV_RULE 2
%xdefine %1 %2
%endmacro
%include "../../shared/prove_rules.inc"    ; (PV_EVERY_S: as the CPU engines')
%define PROVE_NS        (PV_EVERY_S * 1000000000)

engine_odd:
    mov byte [rel g_odd],1
    ret

; engine_prove(edi = 1: now; 0: when a result was odd, and the last look is a minute ago) -> eax 1: the GPU computes
; wrongly; 0: it doesn't, or this isn't the time.  Its own rows are thrown away
engine_prove:
    push rbx
    push r12
    push r13                            ; 3 pushes + ret = 32
    test edi,edi
    jnz .now
    cmp byte [rel g_odd],0
    je .right
    cmp qword [rel g_proved],0
    je .now
    call plat_clock_ns
    sub rax,[rel g_proved]
    mov rcx,PROVE_NS
    cmp rax,rcx
    jb .right
.now:
    call gpu_gone                       ; (that has a word of its own)
    test eax,eax
    jnz .right
    cmp qword [rel g_req],0
    jne .right
    mov r13,[rel g_ms]                  ; several slots: one without a request, or later
    test r13,r13
    jz .place
    xor ebx,ebx
.slot:
    mov edi,ebx
    call ml_of
    cmp dword [rax+ML_STATE],ML_FREE
    je .select
    inc ebx
    cmp ebx,[rel g_nslots]
    jb .slot
    jmp .right
.select:
    mov edi,ebx
    mov rax,[r13+MS_SELECT]
    call call_es
.place:
    mov byte [rel g_odd],0
    call plat_clock_ns
    mov [rel g_proved],rax
    lea rdi,[rel s_prove]
    mov esi,s_prove_n
    lea rdx,[rel g_prove]
    mov ecx,PROVE_IDS
    mov rax,[rel g_fe]
    mov rax,[rax+FE_ENCODE]
    call call_es
    test rax,rax
    jle .right
    mov rbx,rax                         ; its ids, again and again
    mov r12d,PROVE_IDS
    mov rax,[rel g_ctx]
    dec rax
    cmp r12,rax
    cmova r12,rax
    lea rdi,[rel g_prove]
    lea rsi,[rel g_prove]
    lea rdi,[rdi+rbx*4]
    mov rcx,r12
    sub rcx,rbx
    jbe .long
    rep movsd                           ; (over itself: that is what repeats them)
.long:
    mov byte [rel g_cancel],0
    call cache_reset
    lea rdi,[rel g_prove]
    mov rsi,r12
    call run_ids
    call graph_failed
    jnz .right                          ; (a pass that didn't run says so by itself)
    mov rax,[rel g_ops+LO_HEAD]
    call call_es
    mov ebx,eax
    call .look
    jz .wrong
    cmp byte [rel g_embed],0
    jne .fine
    mov edi,ebx
    mov rax,[rel g_ops+LO_STEP]
    call call_es
    mov ebx,eax
    call graph_failed
    jnz .fine
    call .look
    jz .wrong
.fine:
    call cache_reset
.right:
    xor eax,eax
    jmp .r
.wrong:
    call cache_reset
    mov eax,1
.r: pop r13
    pop r12
    pop rbx
    ret

; (ebx = the token that the GPU chose) -> ZF: it's wrong
.look:
    cmp ebx,-1
    je .r1
    cmp qword [rel g_lhost],0
    je .unseen
    sub rsp,8
    call fetch_logits
    call graph_failed
    jnz .unread
    mov rdi,[rel g_lhost]
    mov rsi,[rel g_vocab]
    cmp byte [rel g_embed],0
    jne .all
    mov rcx,[rel g_fe]
    mov rcx,[rcx+FE_DATA]
    mov esi,[rcx+FI_LIMIT]
.all:
    call result_ok
    add rsp,8
    test eax,eax
.r1:ret
.unread:
    add rsp,8
.unseen:
    or eax,1
    ret

section .rodata
s_prove:        db "The quick brown fox jumps over the lazy dog, while five boxing wizards pack a box with 1,234 dozen jugs. "
s_prove_n       equ $ - s_prove
section .bss
alignb 8
g_proved:       resq 1                  ; when it was done last
g_odd:          resb 1                  ; 1: a result was no number since
g_wrong:        resb 1                  ; 1: and the GPU was found wrong (engine_lost): stays
alignb 4
g_prove:        resd PROVE_IDS
section .text
