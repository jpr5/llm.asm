; ============================================================================
; runtime/ops/prefixnone.inc -- in place of prefix.inc and copies.inc in an engine without the module that keeps the start of a prompt for its
; owner's next one (KEPT=0; docs/build-your-own.md): each prompt is read whole, and no copy of a state is taken while it is read
; ============================================================================
%macro PFX_WROTE 0
    lea rdx,[rel sl_pos]
%endmacro
%macro PFX_STEPPED 0
%endmacro
section .bss
alignb 8
RINGS_BSS
ck_n:           resd 1                  ; copies of a state for a prompt: none (draft.inc)
section .data
align 4
global ops_keep_step
ops_keep_step:  dd 0                    ; (the host's setting: nothing goes by it)
section .text
global ops_keep
pfx_init:
    mov qword [rel pfx_ring],-1
pfx_drop:
pfx_slot:
pfx_reset:
pfx_add:
pfx_read:
%ifdef OPS_DRAFT
ck_alloc:
ck_chunk:
ck_cut:                                 ; (rax = a chunk's tokens: all of them)
%endif
    ret

RINGS_ROOM

; ops_keep(rsi = a prompt's tokens; what else prefix.inc's has isn't looked at) -> rax 0: as after lo_reset, for a text of so many
ops_keep:
    cmp dword [rel ops_lost],0
    jne fam_no
    call lr_kind
    push rax
    call lo_reset
    pop rax
    mov [rel lr_want],eax
    xor eax,eax
    ret

RINGS_CAN
