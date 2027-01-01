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
; With -DNULLGPU (nullamd.o): nothing is written down and nothing runs, and
; the page behind each allocation can't be touched: for what a program does
; with a file that somebody made for it (scripts/gpu/hostile.sh amd).
; With -DUSED=N: what is given out isn't zero but full of bytes N, as the card's memory is after another program had it.
; With -DNULLGPU -DWAIT_US=N: each submit takes so long, so that there is something to end in its middle (gpu/vfio/ended_test.py)
; With -DNULLGPU -DLAUNCHES (launchamd.o): the same, and what would start is written down, as scripts/gpu/trace/trace_nvrm.asm
; does with TRACE_TENSORS: ./trace.bin has the A records and, for each launch, an L record (its kernel's address, then 512
; bytes of arguments), ./tensors.bin the op runtime's records of the file's tensors (scripts/gpu/test_launch_types.py).
; Copies of 1 MiB and more are left out: the files are holes.
; ============================================================================
bits 64
default rel
global gpu_init, gpu_alloc, gpu_dma_copy, gpu_submit_compute, gpu_wait_u64
global gpu_fill_qmd_base, gpu_sm_count
%ifdef LAUNCHES                         ; (as trace_nvrm.asm)
%define ARENA 0xE100000000
%else
%define ARENA 0x4000000000
%endif
%ifdef NULLGPU
%define ARENA_BYTES (64 << 30)
%else
%define ARENA_BYTES (4 << 30)
%endif
%ifdef LAUNCHES
extern t_rec, g_nt
%define TR_SIZE 112                     ; (runtime/ops/ops.inc)
%endif
%define STATE_BYTES 16384               ; (runtime/ops/prog.asm alloc_buffers)
%define STATES 64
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
    lea rax,[rdi+4095+4096]                 ; and a page that is nobody's: what goes past the end is found
    and rax,-4096
    add rax,rcx
    mov rdx,ARENA + ARENA_BYTES
    cmp rax,rdx
    ja .full
    mov [rel cur],rax
%ifdef NULLGPU
    push rdi
    push rsi
    push rcx
    lea rdi,[rax-4096]
    mov esi,4096
    xor edx,edx                             ; PROT_NONE
    mov eax,10                              ; mprotect
    syscall
    pop rcx
    pop rsi
    pop rdi
%endif
    mov qword [rel rec],'A'
    mov [rel rec+8],rcx
    mov [rel rec+16],rdi
    mov esi,esi
    mov [rel rec+24],rsi
    push rcx
%ifdef NULLGPU
    cmp rdi,STATE_BYTES                     ; a state block
    jne .other
    mov edx,[rel nstates]
    cmp edx,STATES
    jae .other
    inc dword [rel nstates]
    lea rax,[rel states]
    mov [rax+rdx*8],rcx
.other:
%endif
%ifdef USED
    mov rdx,rdi
    mov rdi,rcx
    mov rcx,rdx
    mov al,USED
    rep stosb
%endif
    lea rsi,[rel rec]
    mov edx,32
    call twrite
    pop rax
    mov rdx,rax
    ret
.full:
    xor eax,eax
    xor edx,edx
    ret

gpu_dma_copy:
%ifdef LAUNCHES
    cmp rdx,1 << 20
    jae .big
%endif
    mov rcx,rdx
    rep movsb
.big:
    mov eax,1
    ret

gpu_submit_compute:
%ifdef NULLGPU
%ifdef LAUNCHES
    push rdi
    push rsi
    call starts
    pop rsi
    pop rdi
%endif
    ; its fences alone: RELEASE_MEM's 64 bits, as if the launches before had run
%ifdef WAIT_US
    push rdi
    push rsi
    push 0
    push 0
    mov qword [rsp+8],WAIT_US * 1000
    mov rdi,rsp
    xor esi,esi
    mov eax,35                              ; nanosleep
    syscall
    add rsp,16
    pop rsi
    pop rdi
%endif
    lea rsi,[rdi+rsi*4]
.pk:
    cmp rdi,rsi
    jae .pk_end
    mov eax,[rdi]
    mov ecx,eax
    shr ecx,16
    and ecx,0x3fff
    lea rdx,[rdi+rcx*4+8]
    shr eax,8
    cmp al,0x49
    jne .pk_next
    mov rcx,[rdi+12]
    mov rax,[rdi+20]
    mov [rcx],rax
.pk_next:
    mov rdi,rdx
    jmp .pk
.pk_end:
    ; ... and the words of a state block that say that nobody has written them (-2, or -1): 0, as the null family's
    xor ecx,ecx
.st:
    cmp ecx,[rel nstates]
    jae .st_end
    lea rdx,[rel states]
    mov rdx,[rdx+rcx*8]
    inc ecx
    xor esi,esi
.stw: cmp dword [rdx+rsi],-2
    jb .stn                                 ; (-1: what a look leaves until it has found nothing: finite.inc)
    mov dword [rdx+rsi],0
.stn:
    add esi,4
    cmp esi,4096                            ; (behind it are the ids)
    jb .stw
    jmp .st
.st_end:
    ret
%endif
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

%ifdef LAUNCHES
; starts(rdi = an IB, esi = its dwords): an L record for each launch, and the tensors as they are now
starts:
    push rbx
    push r12
    mov rbx,rdi
    lea r12,[rdi+rsi*4]
.p: cmp rbx,r12
    jae .t
    movzx eax,byte [rbx+1]
    cmp eax,0x76                            ; SET_SH_REG: the kernel's address (0x2e0c), its arguments' (0x2e40)
    jne .d
    mov eax,[rbx+4]
    mov rcx,[rbx+8]
    cmp eax,0x2e0c - 0x2c00
    jne .a
    shl rcx,8
    mov [rel rec+8],rcx
.a: cmp eax,0x2e40 - 0x2c00
    jne .n
    mov [rel rec+16],rcx
    jmp .n
.d: cmp eax,0x15                            ; DISPATCH_DIRECT
    jne .n
    mov qword [rel rec],'L'
    lea rsi,[rel rec]
    mov edx,32
    call twrite
    mov rsi,[rel rec+16]
    mov edx,512
    call twrite
.n: mov eax,[rbx]
    shr eax,16
    and eax,0x3fff
    lea rbx,[rbx+rax*4+8]
    jmp .p
.t: mov eax,257
    mov edi,-100
    lea rsi,[rel tname]
    mov edx,0x241
    mov r10d,0o644
    syscall
    test eax,eax
    js .r
    mov ebx,eax
    mov edi,eax
    lea rsi,[rel t_rec]
    imul rdx,[rel g_nt],TR_SIZE
    mov eax,1
    syscall
    mov edi,ebx
    mov eax,3
    syscall
.r: pop r12
    pop rbx
    ret
%endif

gpu_wait_u64:
    mov [rdi],rsi
    mov eax,1
    ret

gpu_fill_qmd_base:
    ret

%ifdef NULLGPU
%define COSIM_CALLS
%define EMU_VRAM ARENA_BYTES
%elifdef COSIM
%define COSIM_CALLS
%endif
%ifdef COSIM_CALLS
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
%ifdef LAUNCHES
%elifdef NULLGPU
    ret
%endif
    mov eax,1
    mov edi,[rel tfd]
    syscall
    ret

section .data
%ifdef COSIM
fname: db 'g11.req',0
rname: db 'g11.rsp',0
%elifdef LAUNCHES
fname: db 'trace.bin',0
tname: db 'tensors.bin',0
%elifdef NULLGPU
fname: db '/dev/null',0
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
nstates: resd 1
states: resq STATES                     ; the allocations of a state block's size (NULLGPU)
