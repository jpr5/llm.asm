bits 64
default rel
%define QKV 24
section .data
kv_span: dq 3*1048576+4096
kv_backed: dq 0
kvwidth: dq 1024
kv_half: db 1
nlayer: dq 3
state_ptrs: dq 0x1000000,0x2000000,0,0,0x3000000,0x4000000
section .bss
layers: resb 960
count: resq 1
partial: resb 1
size_sum: resq 1
section .text
global _start
_start:
    mov qword [layers+320+QKV],1
    mov edi,1
    call kv_cover
    cmp qword [count],4
    jne fail_gpu
    mov edi,512
    call kv_cover
    cmp qword [count],4
    jne fail_gpu
    mov edi,513
    call kv_cover
    cmp qword [count],8
    jne fail_gpu
    mov edi,1537
    call kv_cover
    mov rax,[kv_span]
    cmp [kv_backed],rax
    jne fail_gpu
    shl rax,2
    cmp [size_sum],rax
    jne fail_gpu
    mov edi,1
    call kv_cover
    cmp qword [count],16
    jne fail_gpu
    call kv_release
    call kv_release
    cmp qword [count],0
    jne fail_gpu
    mov qword [kv_backed],0
    mov byte [partial],1
.retry:
    mov edi,513
    call kv_cover
    jmp failed
.partial_failure:
    ; Fail on the second plane of either the first or the second stripe.
    ; Release all handles, including K of the unfinished stripe.
    movzx eax,byte [partial]
    cmp [count],rax
    jne failed
    call kv_release
    cmp qword [count],0
    jne failed
    cmp byte [partial],5
    je .done
    mov byte [partial],5
    jmp .retry
.done:
    cmp qword [kv_backed],1048576
    jne failed
    xor edi,edi
    jmp exit
fail_gpu:
    cmp byte [partial],0
    jne _start.partial_failure
failed:
    mov edi,1
exit:
    mov eax,231
    syscall

gpu_commit_kv:
    mov rax,[count]
    and eax,3
    inc eax
    shl rax,24
    add rax,[kv_backed]
    cmp rsi,rax
    jne failed
    cmp byte [partial],0
    je .ok
    movzx eax,byte [partial]
    cmp [count],rax
    jne .ok
    xor eax,eax
    ret
.ok:
    inc qword [count]
    mov edx,[count]
    add edx,100
    add [size_sum],rdi
    ret
gpu_free_kv:
    sub edi,100
    cmp edi,[count]
    jne failed
    dec qword [count]
    ret
%include "kv_cover.inc"
