; ============================================================================
; gpu/bm/null/answers.inc -- what a graph's launches write into the state block, where no GPU runs them (the null family's, and that of
; tieops, gpu/bm/linux/main.asm): each word there that says that nobody has written it (runtime/ops/pass.inc) is a 0 when the graph has ended
;
;   null_block(rdi = bytes, rax = where): an allocation, remembered if it can be a state block.  Clobbers rcx, rdx
;   null_answer(): behind each wait.  Clobbers rcx, rdx, rsi
; ============================================================================
%define NULL_STATE      16384           ; (runtime/ops/prog.asm alloc_buffers)
%define NULL_STATES     64
section .text
null_mine:
    cmp rdi,NULL_STATE
    jne .r
    mov ecx,[rel null_states]
    cmp ecx,NULL_STATES
    jae .r
    inc dword [rel null_states]
    lea rdx,[rel null_state]
    mov [rdx+rcx*8],rax
.r: ret

null_answer:
    xor ecx,ecx
.b: cmp ecx,[rel null_states]
    jae .r
    lea rdx,[rel null_state]
    mov rdx,[rdx+rcx*8]
    inc ecx
    test rdx,rdx
    jz .b
    xor esi,esi
.w: cmp dword [rdx+rsi],-2              ; (PASS_NOBODY)
    jne .n
    mov dword [rdx+rsi],0
.n: add esi,4
    cmp esi,4096                        ; (behind it are the ids)
    jb .w
    jmp .b
.r: ret

section .bss
alignb 8
null_state:     resq NULL_STATES        ; the allocations of a state block's size
null_states:    resd 1
section .text
