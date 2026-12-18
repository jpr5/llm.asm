; ============================================================================
; kernels/gfx11/tests/hw/fakeamd.asm - gpu_if.inc's calls without a GPU, for
; checking the hardware path on a CPU: host memory in an arena at
; 0x4000000000 (the same address for CPU and "GPU"), and a trace of what a
; GPU would be asked to do (./g11trace.bin): A records (an allocation:
; address, bytes, flags), S records (a submitted IB: its dwords, then the
; whole arena as it stands, so the IB's launches can run on the emulator
; against the memory they would have seen). gpu_wait_u64 finds nothing done
; and writes the target itself. tests/hw/replay.py runs a trace.
; Records: u64 kind ('A' / 'S'), u64 a, u64 b, u64 c; S: a = IB address,
; b = dwords, c = arena bytes, then the IB and the arena.
; ============================================================================
bits 64
default rel
global gpu_init, gpu_alloc, gpu_dma_copy, gpu_submit_compute, gpu_wait_u64
global gpu_fill_qmd_base, gpu_sm_count
%define ARENA 0x4000000000
%define ARENA_BYTES (4 << 30)
section .text
gpu_init:
    mov eax,9
    mov rdi,ARENA
    mov rsi,ARENA_BYTES
    mov edx,3
    mov r10d,0x22 | 0x4000 | 0x10           ; PRIVATE|ANON|NORESERVE|FIXED
    mov r8,-1
    xor r9d,r9d
    syscall
    mov rcx,ARENA
    cmp rax,rcx
    jne .fail
    mov [rel cur],rax
    mov eax,257
    mov edi,-100
    lea rsi,[rel fname]
    mov edx,0x241
    mov r10d,0o644
    syscall
    test eax,eax
    js .fail
    mov [rel tfd],eax
    mov dword [rel gpu_sm_count],54
    xor eax,eax
    ret
.fail:
    mov rax,-1
    ret

gpu_alloc:
    mov rcx,[rel cur]
    add rcx,4095
    and rcx,-4096
    lea rax,[rdi+4095]
    and rax,-4096
    add rax,rcx
    mov [rel cur],rax
    mov qword [rel rec],'A'
    mov [rel rec+8],rcx
    mov [rel rec+16],rdi
    mov esi,esi
    mov [rel rec+24],rsi
    push rcx
    lea rsi,[rel rec]
    mov edx,32
    call twrite
    pop rax
    mov rdx,rax
    ret

gpu_dma_copy:
    mov rcx,rdx
    rep movsb
    mov eax,1
    ret

gpu_submit_compute:
    push rbx
    push r12
    mov rbx,rdi
    mov r12d,esi
    mov qword [rel rec],'S'
    mov [rel rec+8],rbx
    mov [rel rec+16],r12
    mov rax,[rel cur]
    mov rcx,ARENA
    sub rax,rcx
    mov [rel rec+24],rax
    lea rsi,[rel rec]
    mov edx,32
    call twrite
    mov rsi,rbx
    mov edx,r12d
    shl edx,2
    call twrite
    ; the arena, in pieces
    mov rbx,ARENA
.a: mov rdx,[rel cur]
    sub rdx,rbx
    jz .d
    cmp rdx,1 << 30
    jbe .w
    mov edx,1 << 30
.w: mov rsi,rbx
    call twrite
    test rax,rax
    jle .d
    add rbx,rax
    jmp .a
.d: pop r12
    pop rbx
    ret

gpu_wait_u64:
    mov [rdi],rsi
    mov eax,1
    ret

gpu_fill_qmd_base:
    ret

twrite:
    mov eax,1
    mov edi,[rel tfd]
    syscall
    ret

section .data
fname: db 'g11trace.bin',0
section .bss
alignb 8
rec: resq 4
cur: resq 1
tfd: resd 1
gpu_sm_count: resd 1
