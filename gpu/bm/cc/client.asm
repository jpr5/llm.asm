; ============================================================================
; gpu/bm/cc/client.asm -- the engine's calls to the GPU (bm_env: alloc, dma,
; submit, wait) when somebody else owns it: on a card in confidential mode the
; Go server does (docs/GPU-CC.md, "Go and the assembly worker";
; server/internal/gpucc/worker is the other end). No ioctl and no key here.
;
; Both map one memfd: the block (page 0) and, from ARENA on, the memory of
; every allocation the CPU may touch. Such an allocation lies here at the
; address it has on the GPU, as nvrm.asm's does, but it is the VM's own
; memory: the card sees what cc_send names, at the next submit, and the CPU
; sees what cc_back named, after each wait.
;
; One call at a time: arguments, then REQ raised; the answer, then ANS equal
; to it. Each side watches for a while, then sleeps on a futex and says so.
; ============================================================================
bits 64
default rel

%define B_REQ           0x000           ; u32 calls made
%define B_REQ_SLEEP     0x004           ; u32 1: the server sleeps on REQ
%define B_ANS           0x040           ; u32 calls answered
%define B_ANS_SLEEP     0x044           ; u32 1: the worker sleeps on ANS
%define B_OP            0x080           ; u32
%define B_ARG           0x088           ; u64 x 3
%define B_RES           0x0c0           ; u64 x 2
%define B_SMS           0x0f0           ; u32: the GPU's SMs, from the server
%define B_VRAM          0x0f8           ; u64: bytes free for the model, from the server
%define B_NSEND         0x100           ; u32 ranges to send with the next submit
%define B_SEND          0x108           ; {u64 VA, u64 bytes} x MAX_SEND
%define MAX_SEND        64

%define OP_ALLOC        1               ; bytes, flags -> VA, offset in the memfd (0: the card's alone)
%define OP_DMA          2               ; dst, src, bytes -> 1
%define OP_SUBMIT       3               ; VA, dwords -> 1
%define OP_WAIT         4               ; VA, value -> 1
%define OP_BACK         5               ; VA, bytes -> 1
%define OP_SEND         6               ; -> 1: what is named so far, now
%define OP_ARM          7               ; pushbuffer, dwords | done word's offset from it << 32, state -> 1
%define OP_TURN         8               ; -> 1 | 2: not armed (any more)

%define SPIN            2000            ; looks with a pause between them
%define YIELD           40000           ; then with the CPU offered to others: some
                                        ; 20 ms, longer than a token; then it sleeps

%define SYS_mmap        9
%define SYS_exit_group  231
%define SYS_write       1
%define SYS_sched_yield 24
%define SYS_futex       202
%define MAP_FIXED_NEW   0x100001        ; MAP_SHARED | MAP_FIXED_NOREPLACE

global cc_open, cc_alloc, cc_dma, cc_submit, cc_wait, cc_send, cc_back, cc_arm, cc_turn, cc_vram

section .text

; cc_open(edi = the memfd) -> rax 0 | -errno, edx = the GPU's SMs
cc_open:
    mov [g_fd],edi
    mov r8d,edi
    xor edi,edi
    mov esi,4096
    mov edx,3                           ; read, write
    mov r10d,1                          ; shared
    xor r9d,r9d
    mov eax,SYS_mmap
    syscall
    test rax,rax
    js .r
    mov [g_block],rax
    mov edx,[rax+B_SMS]
    xor eax,eax
.r: ret

; cc_vram() -> rax = the bytes free for the model when the block was made
cc_vram:
    mov rax,[g_block]
    mov rax,[rax+B_VRAM]
    ret

; call_(edi = op, rsi, rdx, rcx = arguments) -> rax, rdx
call_:
    push rbx
    push r12
    mov rbx,[g_block]
    mov [rbx+B_OP],edi
    mov [rbx+B_ARG],rsi
    mov [rbx+B_ARG+8],rdx
    mov [rbx+B_ARG+16],rcx
    mov r12d,1
    lock xadd [rbx+B_REQ],r12d          ; (also a fence before the sleep word)
    inc r12d
    cmp dword [rbx+B_REQ_SLEEP],0
    je .watch
    lea rdi,[rbx+B_REQ]
    mov esi,1                           ; wake
    mov edx,1
    mov eax,SYS_futex
    syscall
.watch:
    mov ecx,SPIN
.s: cmp [rbx+B_ANS],r12d
    je .ok
    pause
    dec ecx
    jnz .s
    push r13
    mov r13d,YIELD
.y: mov eax,SYS_sched_yield
    syscall
    cmp [rbx+B_ANS],r12d
    je .yr
    dec r13d
    jnz .y
.yr:
    pop r13
    cmp [rbx+B_ANS],r12d
    je .ok
    mov eax,1
    xchg [rbx+B_ANS_SLEEP],eax
    mov edx,[rbx+B_ANS]
    cmp edx,r12d
    je .up
    lea rdi,[rbx+B_ANS]
    xor esi,esi                         ; wait, while it still holds edx
    xor r10d,r10d
    mov eax,SYS_futex
    syscall
.up:
    mov dword [rbx+B_ANS_SLEEP],0
    jmp .watch
.ok:
    mov rax,[rbx+B_RES]
    mov rdx,[rbx+B_RES+8]
    test rax,rax                        ; no: the server has given the GPU up,
    jnz .r                              ; and answers no more. Only memory may
    cmp dword [rbx+B_OP],OP_ALLOC       ; run out
    jne lost
.r: pop r12
    pop rbx
    ret

; cc_alloc(rdi = bytes, esi = flags) -> rax = VA (0: none)
cc_alloc:
    push rbx
    push r12
    mov ebx,esi
    mov r12,rdi
    mov edx,esi
    mov rsi,rdi
    mov edi,OP_ALLOC
    call call_
    test rax,rax
    jz .r
    test rdx,rdx                        ; not for the CPU
    jz .r
    mov rbx,rax
    mov r9,rdx
    mov rdi,rax
    lea rsi,[r12+4095]
    and rsi,-4096
    mov edx,3
    mov r10d,MAP_FIXED_NEW
    mov r8d,[g_fd]
    mov eax,SYS_mmap
    syscall
    cmp rax,rbx
    je .r
    xor eax,eax
.r: pop r12
    pop rbx
    ret

; cc_dma(rdi = dst, rsi = src, rdx = bytes) -> eax 1
cc_dma:
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    mov edi,OP_DMA
    jmp call_

; cc_submit(rdi = pushbuffer VA, esi = dwords)
cc_submit:
    mov edx,esi
    mov rsi,rdi
    mov edi,OP_SUBMIT
    jmp call_

; cc_wait(rdi = VA of a u64, rsi = value) -> eax 1
cc_wait:
    mov rdx,rsi
    mov rsi,rdi
    mov edi,OP_WAIT
    jmp call_

; cc_back(rdi = VA, rsi = bytes): after each wait the CPU's copy is the card's
cc_back:
    mov rdx,rsi
    mov rsi,rdi
    mov edi,OP_BACK
    jmp call_

; cc_arm(rdi = VA of a pushbuffer, esi = dwords, rdx = VA of the state block, a
; range of cc_back's, rcx = VA of the u64 its launch sets to 1) -> eax 1:
; from now on cc_turn runs it
cc_arm:
    sub rcx,rdi
    shl rcx,32
    mov esi,esi
    or rsi,rcx
    mov rcx,rdx
    mov rdx,rsi
    mov rsi,rdi
    mov edi,OP_ARM
    jmp call_

; cc_turn() -> eax 1 | 2: the state block in, the launch, the state block
; back
cc_turn:
    mov edi,OP_TURN
    jmp call_

; cc_send(rdi = VA, rsi = bytes): written by the CPU, for the card to see at
; the next submit. Keeps every register but rax, rcx, r11
cc_send:
    mov rax,[g_block]
    mov ecx,[rax+B_NSEND]
    cmp ecx,MAX_SEND
    jb .put
    push rdi
    push rsi
    push rdx
    push r8
    push r9
    push r10
    mov edi,OP_SEND
    call call_
    pop r10
    pop r9
    pop r8
    pop rdx
    pop rsi
    pop rdi
    mov rax,[g_block]
    xor ecx,ecx
.put:
    shl ecx,4
    mov [rax+rcx+B_SEND],rdi
    mov [rax+rcx+B_SEND+8],rsi
    inc dword [rax+B_NSEND]
    ret

; the server said no
lost:
    mov eax,SYS_write
    mov edi,2
    lea rsi,[s_lost]
    mov edx,s_lost_n
    syscall
    mov eax,SYS_exit_group
    mov edi,1
    syscall

section .rodata
s_lost:     db "engine: the server could not reach the GPU (its log says why)", 10
s_lost_n    equ $ - s_lost

section .bss
alignb 8
g_block:    resq 1
g_fd:       resd 1
