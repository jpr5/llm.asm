; ============================================================================
; runtime/ops/rings.inc -- how far a text can go back: what has a ring of positions, and what has a state that has seen every token.
; Kept prompts (prefix.inc) and guesses (slots_guess.inc) go by it.  Pieces, each where prefix.inc or prefixnone.inc wants it
; ============================================================================
; What is kept of a prompt: the numbers that all engines have (keep_rules.inc); steer_rules.inc is written the same way
%macro KP_NOTE 0-1+
%endmacro
%macro KP_RULE 2
%xdefine %1 %2
%endmacro
%include "../../../../shared/keep_rules.inc"

%macro RINGS_BSS 0
pfx_ring:       resq 1                  ; positions that can be gone back, over all rings (-1: any)
%endmacro

%macro RINGS_ROOM 0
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
%endmacro

%macro RINGS_CAN 0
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
%endmacro
