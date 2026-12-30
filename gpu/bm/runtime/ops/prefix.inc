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
;                (prog.asm wsel).  Of these only the multiples of ops_keep_step:
;                whoever tries out how a prompt begins, and has its owner, then has
;                to guess so many tokens at once to see anything
;   fast mode    from a whole chunk's end, counted from position 0: the
;                chunks before it had the same ids at the same places in both,
;                and those after it are the ones that a fresh start cuts
;   a ring       (ring(w), opg.inc) only while the w - 1 positions before the
;                new start have not been written over
;   other state  (`zero`: conv, delta, Mamba) has seen every token and can't go
;                back: from the last place that there is a copy of it for (copies.inc: the sm86
;                build), else a fresh start
; The prompt's last token is always read, for its logits.
; Whose it is: a request says who owns its prompt (32 bytes, the server's:
; server/README.md) and finds only what the same owner left. Without an owner, or
; with another one, ops_keep is lo_reset: the same passes, the same launches, 0
; back; and what a request without an owner reads is not written down.
; Whose a prompt is, and how much of it is the same, is one piece of code with the CPU engine's (shared/keep_same.inc), and
; the step one number with all engines' (shared/keep_rules.inc).
; Several requests at once (slots): a record for each, pfx_slot says whose is at
; hand.
; PFX_PLANT, for the test (scripts/gpu/test_prefix.py), leaves a rule out: 1 a
; step's positions count too, 2 one position more than is the same, 3 the ring, 4 the
; answer of a damaged file (finite.inc), 5 the owner, 6 the copy of a state put back; 7 (fuzz_slots.py)
; whose record it is among several slots.
; ============================================================================
; What is kept of a prompt: the numbers that all engines have (keep_rules.inc)
%macro KP_NOTE 0-1+
%endmacro
%macro KP_RULE 2
%xdefine %1 %2
%endmacro
%include "../../../../shared/keep_rules.inc"
%define PFX_IDS         65536           ; (the longest context a program has)
%ifndef PFX_SLOTS
%define PFX_SLOTS       1
%endif
%ifndef PFX_PLANT
%define PFX_PLANT       0
%endif

; a slot's record
%define PR_OWNER        0               ; 32 bytes
%define PR_OWNED        32              ; u32 1: it has one (0: nothing is kept)
%define PR_N            36              ; positions 0 .. n - 1 were read as a prompt, without a gap
%define PR_FULL         40              ; and up to here in whole chunks
%define PR_HIGH         44              ; positions written since the last fresh start (at the last ops_keep)
%define PR_TAIL         48              ; the last two prompts parted so many tokens before the first one's end, and 1 (0: not known)
%define PR_SIZE         64

section .bss
alignb 8
pfx_ring:       resq 1                  ; positions that can be gone back, over all rings (-1: any)
pfx_cur:        resd 1                  ; the slot at hand
pfx_tail:       resd 1                  ; PR_TAIL as the prompt at hand has it
alignb 16
pfx_rec:        resb PR_SIZE * PFX_SLOTS
pfx_ids:        resd PFX_IDS * PFX_SLOTS ; the ids they read

section .data
align 4
global ops_keep_step
ops_keep_step:  dd KP_STEP              ; a power of two; a test's small prompts have a smaller one

section .text
global ops_keep

%include "../../../../shared/keep_same.inc"

%ifdef OPS_DRAFT
%include "copies.inc"
%endif

; pfx_init(): before the caches are made
pfx_init:
    mov qword [rel pfx_ring],-1
    mov dword [rel pfx_cur],0
; pfx_drop(): nothing is kept, in no slot (a pass failed: what it wrote is unknown)
pfx_drop:
    lea rax,[rel pfx_rec]
    mov ecx,PFX_SLOTS
.l: mov dword [rax+PR_OWNED],0
    mov dword [rax+PR_N],0
    mov dword [rax+PR_FULL],0
    add rax,PR_SIZE
    dec ecx
    jnz .l
%ifdef OPS_DRAFT
    xor edi,edi
    jmp ck_drop
%else
    ret
%endif

; pfx_slot(edi = a slot): the one at hand
pfx_slot:
%if PFX_PLANT != 7
    mov [rel pfx_cur],edi
%endif
    ret

; pfx_at() -> rax: the record of the slot at hand
pfx_at:
    mov eax,[rel pfx_cur]
    imul eax,eax,PR_SIZE
    lea rcx,[rel pfx_rec]
    add rax,rcx
    ret

; pfx_reset(): the slot at hand is empty and nobody's
pfx_reset:
    call pfx_at
    mov dword [rax+PR_OWNED],0
    mov dword [rax+PR_N],0
    mov dword [rax+PR_FULL],0
    mov dword [rax+PR_HIGH],0
    mov dword [rax+PR_TAIL],0
%ifdef OPS_DRAFT
    cmp dword [rel pfx_cur],0
    jne .r
    xor edi,edi
    jmp ck_drop
.r:
%endif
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
    mov edx,esi
    mov ecx,[rel g_pos]
    sub ecx,edx
    mov rsi,rdi
    mov edi,[rel pfx_cur]
; pfx_read(edi = slot, rsi = ids, edx = how many, ecx = the first one's position):
; a piece of a prompt that has run
pfx_read:
    cmp dword [rel ops_failed],0
    jne .r
    mov r8d,edi
    imul eax,edi,PR_SIZE
    lea r9,[rel pfx_rec]
    add r9,rax
    cmp dword [r9+PR_OWNED],0
    je .r
    lea eax,[rcx+rdx]
    cmp eax,PFX_IDS
    ja .r
    cmp ecx,[r9+PR_N]                   ; (a step came between)
    jne .r
    mov eax,edx
    cmp rax,[rel g_chunk_max]
    jne .n
    cmp ecx,[r9+PR_FULL]
    jne .n
    add [r9+PR_FULL],edx
.n: add [r9+PR_N],edx
    imul rax,r8,PFX_IDS
    add rax,rcx
    lea rdi,[rel pfx_ids]
    lea rdi,[rdi+rax*4]
    mov ecx,edx
    rep movsd
.r: ret

; ops_keep(rdi = a prompt's ids, rsi = how many, rdx = its owner, 32 bytes, or 0)
; -> rax: as many of them stand in the cache and the position is behind them:
; lo_prefill takes the rest (at least one). 0: as after lo_reset
ops_keep:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r15,rdx
    call pfx_at
    mov r14,rax
    mov eax,[rel g_pos]
    cmp eax,[r14+PR_HIGH]
    jbe .h
    mov [r14+PR_HIGH],eax
.h: mov dword [rel pfx_tail],0
    test r15,r15                        ; whose: before anything else is looked at
    jz .fresh
    cmp dword [r14+PR_OWNED],0
    je .fresh
    cmp dword [rel ops_failed],0
    jne .fresh
%if PFX_PLANT != 4
    cmp dword [rel fin_hit],0           ; it read a damaged weight: so would what is kept
    jne .fresh
%endif
    test r13,r13
    jz .fresh
    lea rdx,[r13-1]
    mov eax,[r14+PR_N]
    cmp rdx,rax
    cmova rdx,rax
    mov eax,[rel pfx_cur]
    imul rax,rax,PFX_IDS * 4
    lea r8,[rel pfx_ids]
    add r8,rax
    mov r9,r12
    lea rdi,[r14+PR_OWNER]
    mov rsi,r15
%if PFX_PLANT == 5
    mov rsi,rdi
%endif
    call kp_same
    test rax,rax                        ; another owner's
    js .fresh
    mov rbx,rax
%if PFX_PLANT == 2
    cmp rbx,rdx
    adc rbx,0
%endif
    ; how far before the last prompt's end they part
    mov ecx,[r14+PR_N]
    sub ecx,ebx
    jz .tail
    lea rax,[r13-1]
    cmp rbx,rax
    jb .tail
    mov ecx,[r14+PR_TAIL]               ; (they don't: this one is a part of it)
    dec ecx
.tail:
    inc ecx
    cmp rcx,[rel g_chunk_max]
    ja .far
    mov [rel pfx_tail],ecx
.far:
    test dword [rel ops_mode],PM_EXACT | PM_XTEST
    jz .whole
    mov eax,[rel ops_keep_step]
    neg eax
    and ebx,eax
    jmp .state
.whole:
    mov eax,[r14+PR_FULL]
    cmp rbx,rax
    cmova rbx,rax
    mov rax,rbx
    xor edx,edx
    div qword [rel g_chunk_max]
    sub rbx,rdx
.state:
    test rbx,rbx
    jz .fresh
    call pfx_can
    jnz .ring
%ifdef OPS_DRAFT
    cmp dword [rel pfx_cur],0
    jne .fresh
    mov edi,ebx
    call ck_find
    test eax,eax
    jz .fresh
    mov ebx,eax
    mov edi,ecx
    xor esi,esi
%if PFX_PLANT != 6
    call ck_run
    test eax,eax
    jnz .fresh
%endif
    mov rdi,r12
    mov esi,ebx
    call pack_run_to
%else
    jmp .fresh
%endif
.ring:
%if PFX_PLANT != 3
    mov eax,[r14+PR_HIGH]
    sub rax,rbx
    cmp rax,[rel pfx_ring]
    ja .fresh
%endif
    mov [rel g_pos],ebx
    mov [r14+PR_N],ebx
    cmp [r14+PR_FULL],ebx
    jbe .f
    mov [r14+PR_FULL],ebx
.f: mov eax,[rel pfx_tail]
    mov [r14+PR_TAIL],eax
%ifdef OPS_DRAFT
    mov edi,ebx
    call ck_drop
%endif
    call fin_reset
    mov rax,rbx
    jmp .r
.fresh:
    call lo_reset
    test r15,r15                        ; (nobody's: not written down)
    jz .none
    movdqu xmm0,[r15]
    movdqu xmm1,[r15+16]
    movdqu [r14+PR_OWNER],xmm0
    movdqu [r14+PR_OWNER+16],xmm1
    mov dword [r14+PR_OWNED],1
    mov eax,[rel pfx_tail]
    mov [r14+PR_TAIL],eax
.none:
    xor eax,eax
.r: pop r15
    pop r14
    pop r13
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
