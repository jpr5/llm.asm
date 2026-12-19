; trace_nvrm.asm - a fake NVRM that records what an SM86 engine launches,
; without a GPU or a driver.
;
; Linked ahead of the engine's nvrm.o with ld -z muldefs (the engines'
; Makefiles build build/*-trace that way), it replaces gpu_init, gpu_alloc,
; gpu_submit_compute, gpu_submit_copy, gpu_wait_u64 and gpu_dma_copy; the
; QMD helpers stay nvrm.o's. GPU memory is host memory in a 64 GiB
; NORESERVE arena at 0x4000000000 (CPU VA == GPU VA, inside the 40-bit range
; the pushbuffer's addresses take). The kernels do not run: a trace is the
; launch stream, which cmp.py lists and compares.
;
; Records go to ./trace.bin, 32 bytes each unless noted:
;   A  allocation: VA, bytes, flags
;   D  DMA copy: destination VA, bytes, FNV-1a of the bytes
;   S  submit: dword count, then the pushbuffer's dwords
;   H  at each submit, FNV-1a of each CPU-visible allocation up to 1 MiB
;      (up to MAX_HASHED of them; one more stops the run with a message)
;   W  a wait nothing released (the fake GPU releases it)
;   L  16 bytes, then the QMD's 256 and its constant bank 0's first 768:
;      each launch along the DEPENDENT_QMD0 chain from SEND_PCAS_A
; gpu_sm_count reads TRACE_SM_COUNT (82, the RTX 3090's; nasm -D to change).
; A full arena, a failed write to trace.bin or too many hashed allocations
; stop the run (exit 3) with a message on stderr: a trace is never cut short
; without saying so.
bits 64
default rel
global gpu_init, gpu_alloc, gpu_submit_compute, gpu_submit_copy, gpu_wait_u64, gpu_dma_copy
extern gpu_sm_count
%define ARENA 0x4000000000
%define ARENA_BYTES (64 << 30)
%ifndef TRACE_SM_COUNT
%define TRACE_SM_COUNT 82
%endif
%define MAX_HASHED 1024
section .text
gpu_init:
    push rbx
    ; arena
    mov eax,9
    mov rdi,ARENA
    mov rsi,ARENA_BYTES
    mov edx,3
    mov r10d,0x22 | 0x4000 | 0x100000 ; PRIVATE|ANON|NORESERVE|FIXED_NOREPLACE
    mov r8,-1
    xor r9d,r9d
    syscall
    mov rcx,ARENA
    cmp rax,rcx
    jne .fail
    mov [rel cur],rax
    ; trace file
    mov eax,257
    mov edi,-100
    lea rsi,[rel fname]
    mov edx,0x241                     ; O_WRONLY|O_CREAT|O_TRUNC
    mov r10d,0o644
    syscall
    test eax,eax
    js .fail
    mov [rel tfd],eax
    mov dword [rel gpu_sm_count],TRACE_SM_COUNT
    xor eax,eax
    pop rbx
    ret
.fail:
    mov rax,-1
    pop rbx
    ret

; gpu_alloc(rdi = size, esi = flags) -> rax = va, rdx = handle
gpu_alloc:
    push rbx
    mov rax,ARENA_BYTES
    cmp rdi,rax
    ja .full
    mov rbx,0x1000
    test esi,1                        ; SYSMEM
    jnz .pg
    cmp rdi,8 << 20
    jb .pg
    mov rbx,2 << 20
.pg:
    lea rax,[rbx-1]
    add rdi,rax
    not rax
    and rdi,rax
    mov rcx,[rel cur]
    lea rdx,[rbx-1]
    add rcx,rdx
    not rdx
    and rcx,rdx
    lea rax,[rcx+rdi]
    mov rdx,ARENA + ARENA_BYTES
    cmp rax,rdx
    ja .full
    mov [rel cur],rax
    ; CPU-visible (flags bit 1) and at most 1 MiB: hashed at each submit
    test esi,2
    jz .nocpu
    cmp rdi,1 << 20
    ja .nocpu
    mov eax,[rel ncpu]
    cmp eax,MAX_HASHED
    jae .many
    lea rdx,[rel cpu_tab]
    shl eax,4
    mov [rdx+rax],rcx
    mov [rdx+rax+8],rdi
    inc dword [rel ncpu]
.nocpu:
    ; record A: addr, size, flags
    mov byte [rel rec],'A'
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
    pop rbx
    ret
.full:
    lea rsi,[rel msg_full]
    mov edx,msg_full_len
    jmp die
.many:
    lea rsi,[rel msg_many]
    mov edx,msg_many_len
    jmp die

; gpu_dma_copy(rdi = dst, rsi = src, rdx = bytes)
gpu_dma_copy:
    push rbx
    push r12
    push r13
    mov r12,rdi
    mov r13,rsi
    mov rbx,rdx
    mov rcx,rdx
    rep movsb
    ; hash
    mov rsi,r13
    mov rcx,rbx
    mov rax,0xcbf29ce484222325
    mov r8,0x100000001b3
.h8: cmp rcx,8
    jb .h1
    xor rax,[rsi]
    imul rax,r8
    add rsi,8
    sub rcx,8
    jmp .h8
.h1: test rcx,rcx
    jz .hd
    movzx edx,byte [rsi]
    xor rax,rdx
    imul rax,r8
    inc rsi
    dec rcx
    jmp .h1
.hd:
    mov byte [rel rec],'D'
    mov [rel rec+8],r12
    mov [rel rec+16],rbx
    mov [rel rec+24],rax
    lea rsi,[rel rec]
    mov edx,32
    call twrite
    pop r13
    pop r12
    pop rbx
    ret

gpu_wait_u64:
    mov rax,[rdi]
    cmp rax,rsi
    jae .ok
    ; never released: record W and return (a fake GPU cannot finish it)
    mov byte [rel rec],'W'
    mov [rel rec+8],rdi
    mov [rel rec+16],rsi
    push rsi
    push rdi
    lea rsi,[rel rec]
    mov edx,32
    call twrite
    pop rdi
    pop rsi
    mov [rdi],rsi
.ok:
    mov eax,1
    ret

gpu_submit_copy:
    ret

; gpu_submit_compute(rdi = pushbuffer, esi = dwords)
gpu_submit_compute:
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov r12,rdi
    mov r13d,esi
    mov byte [rel rec],'S'
    mov [rel rec+8],r13
    lea rsi,[rel rec]
    mov edx,32
    call twrite
    ; P: the pushbuffer's dwords (count in the S record)
    mov rsi,r12
    mov edx,r13d
    shl edx,2
    call twrite
    ; H: the hash of each CPU-visible allocation
    xor r15d,r15d
.hl:
    cmp r15d,[rel ncpu]
    jae .hd
    mov eax,r15d
    shl eax,4
    lea rdx,[rel cpu_tab]
    mov rsi,[rdx+rax]
    mov rcx,[rdx+rax+8]
    push rsi
    push rcx
    mov rax,0xcbf29ce484222325
    mov r8,0x100000001b3
.h8: cmp rcx,8
    jb .h9
    xor rax,[rsi]
    imul rax,r8
    add rsi,8
    sub rcx,8
    jmp .h8
.h9:
    pop rcx
    pop rsi
    mov byte [rel rec],'H'
    mov [rel rec+8],rsi
    mov [rel rec+16],rcx
    mov [rel rec+24],rax
    lea rsi,[rel rec]
    mov edx,32
    call twrite
    inc r15d
    jmp .hl
.hd:
    xor r14d,r14d                     ; dword index
.pb:
    cmp r14d,r13d
    jae .done
    mov eax,[r12+r14*4]
    mov ebx,eax
    shr ebx,16
    and ebx,0x1fff                    ; count
    mov ecx,eax
    and ecx,0x1fff
    shl ecx,2                         ; method
    inc r14d
    cmp ecx,0x02b4                    ; SEND_PCAS_A
    jne .not_pcas
    mov eax,[r12+r14*4]
    shl rax,8
    mov rdi,rax
    call walk
    jmp .adv
.not_pcas:
    cmp ecx,0x005c                    ; SEM_ADDR_LO (5 dwords)
    jne .adv
    mov eax,[r12+r14*4]
    mov edx,[r12+r14*4+4]
    shl rdx,32
    or rax,rdx
    mov ecx,[r12+r14*4+8]
    mov edx,[r12+r14*4+12]
    shl rdx,32
    or rcx,rdx
    mov [rax],rcx
.adv:
    add r14d,ebx
    jmp .pb
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; walk(rdi = root QMD): record each QMD and its cbuf0 along DEP0, then the releases
walk:
    push rbx
    push r12
    mov rbx,rdi
    xor r12d,r12d
.l:
    mov byte [rel rec],'L'
    mov [rel rec+8],rbx
    lea rsi,[rel rec]
    mov edx,16
    call twrite
    mov rsi,rbx
    mov edx,256
    call twrite
    mov eax,[rbx+32*4]
    mov edx,[rbx+33*4]
    and edx,0x1ffff
    shl rdx,32
    or rax,rdx
    mov rsi,rax
    mov edx,768
    call twrite
    ; release
    mov eax,[rbx+25*4]
    test eax,1 << 23
    jz .norel
    mov ecx,[rbx+24*4]
    and eax,0xff
    shl rax,32
    or rax,rcx
    mov rcx,[rbx+26*4]
    mov [rax],rcx
.norel:
    inc r12d
    cmp r12d,100000
    jae .r
    mov eax,[rbx+16*4]
    test eax,1
    jz .r
    mov eax,[rbx+15*4]
    shl rax,8
    mov rbx,rax
    jmp .l
.r:
    pop r12
    pop rbx
    ret

; twrite(rsi = buf, edx = bytes): all of them, or stop the run
twrite:
    push rbx
    push r12
    mov rbx,rsi
    mov r12d,edx
.w:
    test r12,r12
    jz .ok
    mov eax,1
    mov edi,[rel tfd]
    mov rsi,rbx
    mov rdx,r12
    syscall
    cmp rax,-4                        ; EINTR
    je .w
    test rax,rax
    jle .err
    add rbx,rax
    sub r12,rax
    jmp .w
.ok:
    pop r12
    pop rbx
    ret
.err:
    lea rsi,[rel msg_write]
    mov edx,msg_write_len
    ; fall through

; die(rsi = message, edx = bytes): the message to stderr, exit 3
die:
    mov eax,1
    mov edi,2
    syscall
    mov eax,231                       ; exit_group
    mov edi,3
    syscall

section .data
fname: db 'trace.bin',0
msg_full: db 'trace_nvrm: the 64 GiB arena is full',10
msg_full_len equ $ - msg_full
msg_many: db 'trace_nvrm: more than 1024 CPU-visible allocations to hash',10
msg_many_len equ $ - msg_many
msg_write: db 'trace_nvrm: writing trace.bin failed',10
msg_write_len equ $ - msg_write
section .bss
alignb 16
rec: resb 32
cur: resq 1
tfd: resd 1
ncpu: resd 1
alignb 8
cpu_tab: resq 2 * MAX_HASHED
