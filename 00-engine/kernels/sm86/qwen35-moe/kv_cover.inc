; Map all planes before submitting any graph. Keep pages across /clear.
; The speculative path reserves its own lookahead and remains eager.
kv_cover:
    cmp qword [kv_span],0
    je .done
    imul rdi,[kvwidth]
    shl rdi,2
    mov cl,[kv_half]
    shr rdi,cl
    cmp rdi,[kv_backed]
    jbe .done
    push r12
    push r13
    push r14
    push r15
    add rdi,(1<<20)-1
    and rdi,-(1<<20)
    cmp rdi,[kv_span]
    cmova rdi,[kv_span]
    mov r15,rdi
.next:
    mov r14,r15
    sub r14,[kv_backed]
    mov eax,1<<20
    cmp r14,rax
    cmova r14,rax
    xor r12d,r12d
    mov r13d,layers
.layer:
    cmp qword [r13+QKV],0
    jne .skip
    mov rdi,r14
    mov rsi,[state_ptrs+r12*8]
    add rsi,[kv_backed]
    call kv_map
    mov rdi,r14
    mov rsi,[state_ptrs+r12*8+8]
    add rsi,[kv_backed]
    call kv_map
.skip:
    add r13,320
    add r12,2
    mov rax,[nlayer]
    add rax,rax
    cmp r12,rax
    jb .layer
    add [kv_backed],r14
    cmp [kv_backed],r15
    jb .next
    pop r15
    pop r14
    pop r13
    pop r12
.done:
    ret

; At most 64 layers * 2 planes * (65536 tokens * 64 heads * 256 floats / MiB).
section .bss
kv_handles: resd 64*2*4096
kv_count: resd 1
section .text
kv_map:
    call gpu_commit_kv
    test rax,rax
    jz fail_gpu
    mov ecx,[kv_count]
    mov [kv_handles+rcx*4],edx
    inc dword [kv_count]
    ret

; A partially populated stripe owns handles too, even before kv_backed advances.
kv_release:
    mov ecx,[kv_count]
    test ecx,ecx
    jz .done
    dec ecx
    mov [kv_count],ecx
    mov edi,[kv_handles+rcx*4]
    call gpu_free_kv
    jmp kv_release
.done:
    ret
