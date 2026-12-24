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
; With -DCOSIM (emuamd.o): the records go to the FIFO ./g11.req instead, and
; each submit waits for the arena as the IB left it on ./g11.rsp:
; tests/hw/cosim.py runs the launches on the emulator as they come, so a
; whole program (tieops) runs on the emulated GPU.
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
%ifdef COSIM
    mov edx,1                               ; O_WRONLY
%else
    mov edx,0x241
%endif
    mov r10d,0o644
    syscall
    test eax,eax
    js .fail
    mov [rel tfd],eax
%ifdef COSIM
    mov eax,257
    mov edi,-100
    lea rsi,[rel rname]
    xor edx,edx                             ; O_RDONLY
    syscall
    test eax,eax
    js .fail
    mov [rel rfd],eax
%endif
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
.d:
%ifdef COSIM
    ; the arena back, as the launches left it
    mov rbx,ARENA
.r: mov rdx,[rel cur]
    sub rdx,rbx
    jz .e
    cmp rdx,1 << 30
    jbe .rd
    mov edx,1 << 30
.rd:
    xor eax,eax
    mov edi,[rel rfd]
    mov rsi,rbx
    syscall
    test rax,rax
    jle .dead
    add rbx,rax
    jmp .r
.dead:
    mov eax,231                             ; exit_group(70): the emulator is gone
    mov edi,70
    syscall
.e:
%endif
    pop r12
    pop rbx
    ret

gpu_wait_u64:
    mov [rdi],rsi
    mov eax,1
    ret

gpu_fill_qmd_base:
    ret

%ifdef COSIM
; the GPU container's family's calls (gpu/bm/amd/family.asm); little VRAM: every
; submit carries what is allocated to the emulator and back
global gpu_vram_free, gpu_idle, gpu_fw_refused
%ifndef EMU_VRAM
%define EMU_VRAM (64 << 20)
%endif
gpu_vram_free:
    mov rax,ARENA + EMU_VRAM
    sub rax,[rel cur]
    ret
gpu_idle:
gpu_fw_refused:
    xor eax,eax
    ret
%endif

twrite:
    mov eax,1
    mov edi,[rel tfd]
    syscall
    ret

section .data
%ifdef COSIM
fname: db 'g11.req',0
rname: db 'g11.rsp',0
%else
fname: db 'g11trace.bin',0
%endif
section .bss
alignb 8
rec: resq 4
cur: resq 1
tfd: resd 1
rfd: resd 1
gpu_sm_count: resd 1
