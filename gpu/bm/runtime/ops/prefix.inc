; ============================================================================
; runtime/ops/prefix.inc -- the start of a prompt that is in the cache already
; (included by prog.asm, for every backend).
;
; A chat sends its whole history with each message.  ops_keep, in lo_reset's
; place, compares the new prompt's ids with those that the cache was filled
; from and sets the position behind what is the same; the caller then reads the
; rest.  In exact mode every byte that comes out is a fresh start's; fast mode
; rounds by the chunk, and its chunks after the place are others:
;   from         any position that was read as a prompt: K and V there
;                don't depend on the chunk in exact mode (docs/EXACT.md).  Not from one that a
;                step read: a file's Q6_K matrices have another form for those
;                (prog.asm wsel).  Of these only the multiples of ops_keep_step:
;                whoever tries out how a prompt begins, and has its owner, then has
;                to guess so many tokens at once to see anything
;   a ring       (ring(w), opg.inc) only while the w - 1 positions before the
;                new start have not been written over
;   other state  (`zero`: conv, delta, Mamba) has seen every token and can't go
;                back: from the last place that there is a copy of it for (copies.inc: the sm86
;                build), else a fresh start
; The prompt's last token is always read, for its logits.
; From where a prompt goes on is the one rule of all engines: kp_place (shared/keep_same.inc).  For an owner that is a
; prompt_cache_key (WF_KEYED, exact mode alone) the caller gives the token that ends a message, and a message's end is a place, too.
; Whose it is: a request says who owns its prompt (32 bytes, the server's:
; server/README.md) and finds only what the same owner left. Without an owner, or
; with another one, ops_keep is lo_reset: the same passes, the same launches, 0
; back; and what a request without an owner reads is not written down.
; Whose a prompt is, how much of it is the same and where it goes on is one piece of code with the CPU engine's
; (shared/keep_same.inc), and the step one number with all engines' (shared/keep_rules.inc).
; Several requests at once (slots): a record for each, pfx_slot says whose is at
; hand.
; PFX_PLANT, for the test (scripts/gpu/test_prefix.py), leaves a rule out: 1 a
; step's positions count too, 2 one position more than is the same, 3 the ring, 4 the
; answer of a damaged file (finite.inc), 5 the owner, 6 the copy of a state put back; 7 (fuzz_slots.py)
; whose record it is among several slots; 8 whole steps alone in the place of a copy; 9 the steps: a prompt goes on from any token;
; 10 a key's prompt goes on from any token behind the last message's end (gpu_slots_test.py); 11 whose copies of a state; 12 an older copy than the place says; 13 the kind of rotary
; factors (longrope.inc); 14 no more than 65,536 ids are written down.  15 is none: 32 ids are, so a longer prompt goes on from there at the
; most, and its answers have to be a fresh start's all the same.
; ============================================================================
; Without the module (KEPT=0) prefixnone.inc is in its place.
; PFX_WROTE: ebx = a slot -> rdx = sl_pos.  Its rings were written up to there, before a guess goes back (slots_guess.inc)
%macro PFX_WROTE 0
    imul eax,ebx,PR_SIZE                ; (its rings were written so far)
    lea rcx,[rel pfx_rec]
    add rcx,rax
    lea rdx,[rel sl_pos]
    mov eax,[rdx+rbx*4]
    cmp eax,[rcx+PR_HIGH]
    jbe .high
    mov [rcx+PR_HIGH],eax
.high:
%endmacro
; PFX_STEPPED: r12.. as gpu_step has them, a step has run: what it read isn't a prompt's (but in a test's build, 1)
%macro PFX_STEPPED 0
%if PFX_PLANT == 1
    push rbx
    mov rdi,rsp
    mov esi,1
    call pfx_add
    pop rbx
%endif
%endmacro
%ifndef PFX_SLOTS
%define PFX_SLOTS       1
%endif
%ifndef PFX_PLANT
%define PFX_PLANT       0
%endif
%if PFX_PLANT == 14
%define PFX_IDS         65536
%elif PFX_PLANT == 15
%define PFX_IDS         32
%else
%define PFX_IDS         CTX_OWN         ; the longest context that size_context gives: a prompt's ids are written down to its end
%endif

; a slot's record
%define PR_OWNER        0               ; 32 bytes
%define PR_OWNED        32              ; u32 1: it has one (0: nothing is kept)
%define PR_N            36              ; positions 0 .. n - 1 were read as a prompt, without a gap
%define PR_HIGH         44              ; positions written since the last fresh start (at the last ops_keep)
%define PR_TAIL         48              ; the last two prompts parted so many tokens before the first one's end at the most, and 1 (0: not known)
%define PR_END          52              ; a keyed owner's prompt: where its last message ends, else 0
%define PR_LEN          56              ; how long the prompt at hand is, also when it is read in several calls: more than PR_N when not all of it was
%define PR_SIZE         64
%define PFX_NEXT        33              ; what stands there between two prompts that part in the first step: a message's end and the
                                        ; beginning of the answer, as chat templates have them, are shorter

section .bss
alignb 8
RINGS_BSS
pfx_cur:        resd 1                  ; the slot at hand
pfx_tail:       resd 1                  ; PR_TAIL as the prompt at hand has it
pfx_any:        resd 1                  ; 1: the prompt at hand is a key's, and goes on from other tokens than multiples, too
pfx_eom:        resd 1                  ; the token that ends a message, for a key's; else -1
pfx_end:        resd 1                  ; PR_END as the prompt at hand has it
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
    add rax,PR_SIZE
    dec ecx
    jnz .l
%ifdef OPS_DRAFT
    jmp ck_drop_all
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
    mov dword [rax+PR_HIGH],0
    mov dword [rax+PR_TAIL],0
    mov dword [rax+PR_END],0
%ifdef OPS_DRAFT
    xor edi,edi
    jmp ck_drop
%else
    ret
%endif

RINGS_ROOM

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
    add [r9+PR_N],edx
    imul rax,r8,PFX_IDS
    add rax,rcx
    lea rdi,[rel pfx_ids]
    lea rdi,[rdi+rax*4]
    mov ecx,edx
    rep movsd
.r: ret

; ops_keep(rdi = a prompt's ids, rsi = how many, rdx = its owner, 32 bytes, or 0, ecx = the token that ends a message if the owner
; is a prompt_cache_key and the mode is exact, else -1)
; -> rax: as many of them stand in the cache and the position is behind them:
; lo_prefill takes the rest (at least one). 0: as after lo_reset
ops_keep:
    cmp dword [rel ops_lost],0
    jne fam_no
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13,rsi
    mov r15,rdx
    mov [rel pfx_eom],ecx
    mov dword [rel pfx_end],0
    mov dword [rel pfx_any],0
    test ecx,ecx
    js .noend
    mov dword [rel pfx_any],1
    mov r9d,ecx
    mov rsi,r12
    mov rdx,r13
    call kp_ends
    mov [rel pfx_end],eax
.noend:
    call pfx_at
    mov r14,rax
    call lr_kind                        ; which rotary factors the prompt has (longrope.inc)
    push rax
    push rax
    mov eax,[rel g_pos]
    cmp eax,[r14+PR_HIGH]
    jbe .h
    mov [r14+PR_HIGH],eax
.h: mov dword [rel pfx_tail],0
    test r15,r15                        ; whose: before anything else is looked at
    jz .fresh
%if PFX_PLANT != 13
    mov eax,[rsp]                       ; what is there was read with the others: none of it
    cmp eax,[rel lr_long]
    jne .fresh
%endif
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
    ; how far before its end the next prompt may part from this one.  Where a copy is taken goes by it, and the prompt after that
    ; shows where: so it is made of the whole steps that are the same, never of the tokens, and without one of nothing at all
%if PFX_PLANT == 8
    mov ecx,[r14+PR_N]
    sub ecx,ebx
    inc ecx
%else
    mov edx,[rel ops_keep_step]
    neg edx
    and edx,ebx
    jnz .shares
    mov ecx,PFX_NEXT
    cmp r13,[rel g_chunk_max]           ; (a prompt of one chunk is read as one: whoever asks once waits no longer for a chat's sake)
    ja .near
    jmp .far
.shares:
    mov ecx,[r14+PR_N]
    sub ecx,edx
    inc ecx
    cmp rcx,[rel g_chunk_max]
    ja .far
.near:
%endif
    mov [rel pfx_tail],ecx
.far:
    mov rdi,rbx
    mov rsi,r12
    mov rdx,r13
    mov r10d,[rel ops_keep_step]
%if PFX_PLANT == 9
    mov r10d,1
%endif
    movsxd r9,dword [rel pfx_eom]
    xor r8d,r8d                         ; (no answer stays)
    xor ecx,ecx
    mov eax,[r14+PR_LEN]                ; where the last one's messages end, if all of it was read
    cmp [r14+PR_N],eax
    jne .part
    mov ecx,[r14+PR_END]
.part:
    call kp_place
%if PFX_PLANT == 10
    test ecx,ecx
    jz .planted
    cmp rcx,rdi
    cmovbe rax,rdi
.planted:
%endif
    mov rbx,rax
.state:
    test rbx,rbx
    jz .fresh
    call pfx_can
    jnz .ring
%ifdef OPS_DRAFT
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
    mov esi,[rel lr_long]               ; (of the text that is there; the prompt goes on with it)
    call text_new
    mov [rel lr_long],esi
    mov [rel g_pos],ebx
%ifdef OPS_DRAFT
%ifdef OPS_MTP
    call pfx_can
    jnz .no_layer
    mov eax,[rel dr_on]                 ; (the output behind the last token that is kept waits for the layer: the copy had it)
    mov [rel dr_have],eax
.no_layer:
%endif
%endif
    mov [r14+PR_N],ebx
    mov eax,[rel pfx_tail]
    mov [r14+PR_TAIL],eax
    mov eax,[rel pfx_end]
    mov [r14+PR_END],eax
    mov [r14+PR_LEN],r13d
%ifdef OPS_DRAFT
    mov edi,ebx
    call ck_drop
%endif
    mov rax,rbx
    jmp .r
.fresh:
    call lo_reset
    mov eax,[rsp]
    mov [rel lr_want],eax
    test r15,r15                        ; (nobody's: not written down)
    jz .none
    movdqu xmm0,[r15]
    movdqu xmm1,[r15+16]
    movdqu [r14+PR_OWNER],xmm0
    movdqu [r14+PR_OWNER+16],xmm1
    mov dword [r14+PR_OWNED],1
    mov eax,[rel pfx_tail]
    mov [r14+PR_TAIL],eax
    mov eax,[rel pfx_end]
    mov [r14+PR_END],eax
    mov [r14+PR_LEN],r13d
.none:
    xor eax,eax
.r: pop rcx
    pop rcx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

RINGS_CAN
