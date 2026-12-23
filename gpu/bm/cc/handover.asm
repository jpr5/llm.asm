; gpu/bm/cc/handover.asm -- what a call to the server costs (no GPU): COUNT
; tokens of one range named, one submit and one wait each, on the memfd with
; number 3. PAUSES between two tokens, for a server that has gone to sleep.
; handover COUNT PAUSES; TestHandover (server/internal/gpucc/worker) times it.
bits 64
default rel
extern cc_open, cc_alloc, cc_submit, cc_wait, cc_send
global _start
section .text
_start:
    mov rbx,rsp
    mov edi,3
    call cc_open
    test rax,rax
    jnz .bad
    mov rdi,[rbx+16]
    call num
    mov r12,rax
    mov rdi,[rbx+24]
    call num
    mov r13,rax
    mov edi,16384
    mov esi,11
    call cc_alloc
    test rax,rax
    jz .bad
    mov r14,rax
    xor r15d,r15d
.l: cmp r15,r12
    jae .done
    inc r15
    mov [r14],r15                       ; the server's test looks for it
    mov rdi,r14
    mov esi,32
    call cc_send
    mov rdi,r14
    mov esi,8
    call cc_submit
    lea rdi,[r14+64]
    mov rsi,r15
    call cc_wait
    test eax,eax
    jz .bad
    cmp [r14+64],r15                    ; and the answer is here
    jne .bad
    mov rcx,r13
    test rcx,rcx
    jz .l
.p: pause
    dec rcx
    jnz .p
    jmp .l
.done:
    xor edi,edi
    jmp .x
.bad:
    mov edi,1
.x: mov eax,231
    syscall
num:
    xor eax,eax
.n: movzx ecx,byte [rdi]
    sub ecx,'0'
    jb .r
    imul rax,rax,10
    add rax,rcx
    inc rdi
    jmp .n
.r: ret
