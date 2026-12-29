; ============================================================================
; runtime/ops/null_model.inc -- a test's model behind the null family, which has no GPU (prog.asm with NULL_MODEL;
; scripts/gpu/test_slots_server.sh): what the GPU would have written.  Each slot's "cache" has a number a position, made
; of the one before it and of the token there; the token chosen comes from the last one.  So an answer hangs on every token
; before it, in that slot, at that place: a start kept that isn't the prompt's, a slot taken for another one's or a
; position that is off gives another answer.  It says letters, spaces and line ends, and in one place of 61 the turn's end.
; ============================================================================
%define NM_MAX          8192            ; positions a slot (a test's contexts are at most that)
%define NM_BYTES        1000            ; synth-g4-turns.gguf's token of byte 0

section .bss
alignb 8
nm_kv:          resq NM_MAX * (SL_MAX + 1)
section .rodata
nm_letters:     db "abcdefghilnorst ", 0

section .text
; nm_feed(edi = slot, rsi = ids, ecx = how many, edx = the first one's position): the pass has read them
nm_feed:
    imul eax,edi,NM_MAX
    add eax,edx
    lea r8,[rel nm_kv]
    lea r8,[r8+rax*8]                   ; [r8] what the position before left
    mov r9,0x9e3779b97f4a7c15
    test edx,edx
    jnz .l
    mov [r8],r9
.l: test ecx,ecx
    jz .r
    mov eax,[rsi]
    xor rax,[r8]
    imul rax,r9
    mov r10,rax
    shr r10,29
    xor rax,r10
    add r8,8
    mov [r8],rax
    add rsi,4
    dec ecx
    jmp .l
.r: ret

; nm_say(edi = slot, edx = positions read, rsi = the row of its logits) -> eax: the token, which has the largest one
nm_say:
    push rbx
    imul eax,edi,NM_MAX
    add eax,edx
    lea r8,[rel nm_kv]
    mov r9,[r8+rax*8]
    lea r8,[rel nm_letters]
    xor ecx,ecx
.l: mov rax,r9                          ; every letter's logit: 0 .. 7
    shr rax,cl
    and eax,7
    cvtsi2ss xmm0,eax
    movzx eax,byte [r8+rcx]
    movss [rsi+rax*4+NM_BYTES*4],xmm0
    inc ecx
    cmp ecx,16
    jb .l
    mov eax,[rel tok_im_end]
    mov dword [rsi+rax*4],0
    mov rax,r9
    shr rax,20
    xor edx,edx
    mov ecx,61
    div rcx
    mov ebx,[rel tok_im_end]
    test edx,edx
    jz .is
    and eax,15
    movzx ebx,byte [r8+rax]
    add ebx,NM_BYTES
.is:
    mov dword [rsi+rbx*4],__float32__(9.0)
    mov eax,ebx
    pop rbx
    ret

; nm_run(rdi = ids, esi = how many from g_pos on, edx: 1 with the head): a graph of the request at hand has run
nm_run:
    cmp dword [rel ops_failed],0
    jne .r
    push rbx
    push r12
    sub rsp,8
    mov ebx,esi
    mov r12d,edx
    mov ecx,esi
    mov rsi,rdi
    mov edi,[rel sl_cur]
    mov edx,[rel g_pos]
    call nm_feed
    test r12d,r12d
    jz .no
    mov edi,[rel sl_cur]
    mov edx,[rel g_pos]
    add edx,ebx
    mov rsi,[rel logits_va]
    call nm_say
    mov ebx,eax
    mov edi,[rel ops_ctx+OC_FAM]
    call pack_out_tok
    mov rcx,[rel ops_ctx+OC_STATE]
    mov [rcx+rax],ebx
.no:
    add rsp,8
    pop r12
    pop rbx
.r: ret
