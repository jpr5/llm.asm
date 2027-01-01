; ============================================================================
; runtime/ops/null_model.inc -- a test's model behind the null family, which has no GPU (prog.asm with NULL_MODEL;
; scripts/gpu/test_slots_server.sh): what the GPU would have written.  Each slot's "cache" has a number a position, made
; of the one before it and of the token there; the token chosen comes from the last one.  So an answer hangs on every token
; before it, in that slot, at that place: a start kept that isn't the prompt's, a slot taken for another one's or a
; position that is off gives another answer.  It says letters, spaces and line ends, and in one place of 61 the turn's end.
; NULL_ENDLESS (scripts/gpu/test_fail.sh): no answer ends by itself, also of models with a vocabulary so small that its last ids
; are ends of their own; there a letter's token is the id of its byte.
; ============================================================================
%ifndef NM_MAX                          ; (-DNM_MAX=16385: make test-baremetal-long-text-gpu, whose requests come to 10,514 positions)
%define NM_MAX          8193            ; positions a slot, and the start (the other tests' contexts are at most 8,192)
%endif
%define NM_BYTES        1000            ; synth-g4-turns.gguf's token of byte 0; a smaller vocabulary's: 128 before its end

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
    cmp dword [rel ops_lost],0          ; (a GPU whose end nobody saw: that memory is its own from then on, and its answer is none)
    jne .lost
    push rbx
    imul eax,edi,NM_MAX
    add eax,edx
    lea r8,[rel nm_kv]
    mov r9,[r8+rax*8]
    lea r8,[rel nm_letters]
    mov edi,[rel vocab]
    sub edi,128
    mov ecx,NM_BYTES
    cmp edi,ecx
    cmova edi,ecx
%ifdef NULL_ENDLESS
    cmp dword [rel vocab],8192
    jae .many
    xor edi,edi
.many:
%endif
    xor ecx,ecx
.l: mov rax,r9                          ; every letter's logit: 0 .. 7
    shr rax,cl
    and eax,7
    cvtsi2ss xmm0,eax
    movzx eax,byte [r8+rcx]
    add eax,edi
    movss [rsi+rax*4],xmm0
    inc ecx
    cmp ecx,16
    jb .l
    mov eax,[rel tok_im_end]
%ifdef NULL_ENDLESS
    mov dword [rsi+rax*4],__float32__(-100.0)
%else
    mov dword [rsi+rax*4],0
%endif
    mov rax,r9
    shr rax,20
    xor edx,edx
    mov ecx,61
    div rcx
    mov ebx,[rel tok_im_end]
%ifndef NULL_ENDLESS
    test edx,edx
    jz .is
%endif
    and eax,15
    movzx ebx,byte [r8+rax]
    add ebx,edi
.is:
    mov dword [rsi+rbx*4],__float32__(9.0)
    mov eax,ebx
%ifdef NULL_ODD
    call nm_odd
%endif
    pop rbx
    ret
.lost:
    mov eax,[rel tok_im_end]
    ret

%ifdef NULL_ODD
; nm_odd(rsi = the row of the logits, eax = the token) -> eax: a GPU that computes wrongly (gpu/vfio/odd_test.py): file descriptor 9 has
; three u32: 1 one logit is a NaN, 2 all are the same, 3 no token and the logits are as they were, 0 nothing is odd; behind how many rows of logits; for how many.
; An image has no such file: NULL_ODD_AT=N, from the Nth row since the start on a NaN (scripts/gpu/hang.sh odd)
nm_odd:
%ifdef NULL_ODD_AT
    inc dword [rel nm_rows]
    cmp dword [rel nm_rows],NULL_ODD_AT
    jb .sound
    mov dword [rsi+NM_BYTES*4+4*'e'],0x7fc00000
    mov eax,-1
.sound:
    ret
section .bss
alignb 4
nm_rows:        resd 1
section .text
%else
    push r12
    push r13
    sub rsp,24
    mov r12,rsi
    mov r13d,eax
    mov edi,9
    mov rsi,rsp
    mov edx,12
    xor r10d,r10d
    mov eax,17                          ; pread64
    syscall
    cmp eax,12
    jne .r
    cmp dword [rsp],0
    je .r
    cmp dword [rsp+4],0
    je .now
    dec dword [rsp+4]
    jmp .w
.now:
    cmp dword [rsp+8],0
    je .r
    dec dword [rsp+8]
    mov r13d,-1
    cmp dword [rsp],3
    je .w
    mov dword [r12+NM_BYTES*4+4*'e'],0x7fc00000
    cmp dword [rsp],1
    je .w
    xor r13d,r13d                       ; the first of them
    lea rcx,[rel nm_letters]
    xor edx,edx
.l: movzx eax,byte [rcx+rdx]
    mov [r12+rax*4+NM_BYTES*4],r13d
    inc edx
    cmp edx,16
    jb .l
    mov eax,[rel tok_im_end]
    mov [r12+rax*4],r13d
.w: mov edi,9
    mov rsi,rsp
    mov edx,12
    xor r10d,r10d
    mov eax,18                          ; pwrite64
    syscall
.r: mov eax,r13d
    add rsp,24
    pop r13
    pop r12
    ret
%endif
%endif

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
%ifdef OPS_MTP
    cmp dword [rel dr_on],0             ; (a graph's head writes here, wherever the host read a guess's scores last: dr_step)
    cmovne rsi,[rel dr_one_log]
%endif
    mov eax,1                           ; (an embedding model's vector is no row of scores, and has no place for the turn's end: token 1, and nothing is written there)
    mov ecx,[rel tok_im_end]
    cmp ecx,[rel vocab]
    jae .said
    call nm_say
.said:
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
