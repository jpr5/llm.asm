; scripts/gpu/trace/trace_nvrm.asm -- a fake NVRM that records what a GPU
; engine launches, without a GPU (scripts/gpu/trace/link.sh links it ahead
; of upstream's nvrm.o with -z muldefs). It replaces gpu_init, gpu_alloc,
; gpu_submit_compute, gpu_submit_copy, gpu_wait_u64 and gpu_dma_copy; the
; QMD helpers stay nvrm.o's. Memory is host memory in a 64 GiB NORESERVE
; arena at 0x4000000000 (CPU VA == GPU VA, inside the 40-bit range the
; pushbuffer's addresses take). Records to ./trace.bin, 32 bytes each unless
; noted: A (allocation: VA, bytes, flags), D (DMA: VA, bytes, FNV-1a of the
; bytes), S (submit), H (at each submit, FNV-1a of each CPU-visible
; allocation up to 8 MiB), W (a wait nothing released), L (16 bytes, then
; the QMD's 256 and its constant bank 0's first 768: each launch along the
; DEP0 chain from SEND_PCAS_A). The kernels do not run: a trace is the
; launch stream, which scripts/gpu/trace/cmp.py compares between engines.
; A launch whose program or whose prefetch range (PROGRAM_PREFETCH_ADDR, _SIZE) is not inside one
; allocation, counted in the bytes that were asked for, ends the program with a message and status
; 99: a GPU may stop there (Xid 31), wherever the driver's rounding does not happen to hide it.
; -DTRACE_SHORT (link.sh with TRACE_SHORT=1) counts half of each allocation, to see that it does.
; -DTRACE_GUARD (link.sh with TRACE_GUARD=1): 2 MiB that belong to nobody behind each allocation, and an A record's flags have
; in their upper half how many bytes it has more than were asked for: replay.py --bounds finds what reads or writes there.
; -DTRACE_FB_MB=N (link.sh with TRACE_FB_MB=N): the GPU has N MiB of memory, for tie-gpu, which asks how much is free.
; -DTRACE_CC (link120.sh with TRACE_CC=1): the engine takes the GPU for one in confidential mode.
; gpu_sm_count reads 80 (the A10G's), or TRACE_SMS. Assembled with -DTRACE_DATA (link.sh
; with TRACE_DATA=1), a D record is followed by the bytes it copied and an
; H record by the allocation's bytes, each padded to 8: what scripts/gpu/
; xemu/replay.py needs to run the launches on the emulator.
bits 64
default rel
global gpu_init, gpu_alloc, gpu_submit_compute, gpu_submit_copy, gpu_wait_u64, gpu_dma_copy
%define ARENA 0x4000000000
%ifndef TRACE_SMS
%define TRACE_SMS 80
%endif
%define ARENA_BYTES (64 << 30)
%define ALL_MAX 65536
section .text
gpu_init:
    push rbx
    ; arena
    mov eax,9
    mov rdi,ARENA
    mov rsi,ARENA_BYTES
    mov edx,3
    mov r10d,0x22 | 0x4000 | 0x10    ; PRIVATE|ANON|NORESERVE|FIXED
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
%ifndef NO_SM_COUNT                    ; (upstream's Volta engine has none: link.sh dense70)
    extern gpu_sm_count
    mov dword [rel gpu_sm_count],TRACE_SMS
%endif
%ifdef TRACE_CC                        ; (as if a server owned the GPU, gpu/bm/cc: confidential mode)
    extern g_fam_send
    lea rax,[rel cc_none]
    mov [rel g_fam_send],rax
%endif
%ifdef TRACE_FB_MB                     ; (nvrm.asm GPU_FB_SIZE: the engine goes by three quarters of it)
    extern g_gpu
    mov rax,TRACE_FB_MB << 20
    mov [rel g_gpu+184],rax
%endif
    xor eax,eax
    pop rbx
    ret
.fail:
    mov rax,-1
    pop rbx
    ret

%ifdef TRACE_CC
cc_none:
    ret
%endif

; gpu_alloc(rdi = size, esi = flags) -> rax = va, rdx = handle
gpu_alloc:
    mov rcx,ARENA_BYTES
    cmp rdi,rcx
    ja .full                          ; (more than any card has: refused, as a driver does)
    push rbx
    push rdi                          ; the bytes asked for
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
    ja .fullp
%ifdef TRACE_GUARD
    add rax,2 << 20
%endif
    mov [rel cur],rax
    pop rdx                           ; for walk: where, and the bytes asked for
%ifdef TRACE_GUARD
    mov rax,rdi
    sub rax,rdx
    mov [rel over],eax
%endif
    mov eax,[rel nall]
    cmp eax,ALL_MAX
    jae .many
    push rbx
    lea rbx,[rel all_tab]
    shl eax,4
    mov [rbx+rax],rcx
%ifdef TRACE_SHORT
    shr rdx,1
%endif
    mov [rbx+rax+8],rdx
    pop rbx
    inc dword [rel nall]
    ; CPU-visible (flags bit 1) and at most 8 MiB (Qwen4's staged PLE rows are
    ; 4 MiB): hashed at each submit
    test esi,2
    jz .nocpu
    cmp rdi,8 << 20
    ja .nocpu
    mov eax,[rel ncpu]
    cmp eax,64
    jae .nocpu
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
%ifdef TRACE_GUARD
    mov eax,[rel over]
    mov [rel rec+28],eax
%endif
    push rcx
    lea rsi,[rel rec]
    mov edx,32
    call twrite
    pop rax
    mov rdx,rax
    pop rbx
    ret
.many:
    lea rsi,[rel s_many]
    mov edx,s_many_n
    jmp stop
.fullp:
    pop rdi
    pop rbx
.full:
    xor eax,eax
    ret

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
%ifdef TRACE_DATA
    mov rsi,r12
    mov rdx,rbx
    call tdata
%endif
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
%ifdef TRACE_DATA
    mov eax,r15d
    shl eax,4
    lea rdx,[rel cpu_tab]
    mov rsi,[rdx+rax]
    mov rdx,[rdx+rax+8]
    call tdata
%endif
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

; walk(rdi = root QMD): record each QMD and its cbuf0 along DEP0, then the releases.
; Blackwell: along the v05 forms' dependents, two of them where branches run side by side
; (qmd3_dag.inc): the first branch, the second, then what counts for both; the record's
; dword at 4 says which branch a launch is in (1, 2; 0: none).  Hopper's forms are v04 and
; its graphs one chain: along the v03 forms, as on the other cards
%ifdef SASS_SM120
%ifndef SASS_SM90
%define WALK_V5
%endif
%endif
walk:
    push rbx
    push r12
    push r13
    push r14
    xor r13d,r13d                       ; the branch
    xor r14d,r14d                       ; the second one's first, while the first runs
    mov rbx,rdi
%ifdef SASS_SM120
    sub rbx,1024                        ; SM120: the root is a v05 shadow at
%endif                                  ; +1024 of its slot; the v03 is at +0
    xor r12d,r12d
.l:
%ifdef TRACE_SHADOW                     ; (its v05 or v04 form: an H record; with TRACE_DATA)
    mov byte [rel rec],'H'
    lea rax,[rbx+1024]
    mov [rel rec+8],rax
    mov qword [rel rec+16],384
    mov qword [rel rec+24],0
    lea rsi,[rel rec]
    mov edx,32
    call twrite
    lea rsi,[rbx+1024]
    mov edx,384
    call tdata
%endif
    mov byte [rel rec],'L'
    mov [rel rec+4],r13d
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
    call ahead
    ; release
%ifdef QMD_V02
    ; QMD v02_02 (Volta): RELEASE0 enable DW4 bit 10, address DW23 / DW24,
    ; one 32-bit word of payload DW25; the chain's link DW4 bit 13
    mov eax,[rbx+4*4]
    test eax,1 << 10
    jz .norel
    mov ecx,[rbx+23*4]
    mov eax,[rbx+24*4]
    and eax,0xff
    shl rax,32
    or rax,rcx
    mov ecx,[rbx+25*4]
    mov [rax],ecx
%else
    mov eax,[rbx+25*4]
    test eax,1 << 23
    jz .norel
    mov ecx,[rbx+24*4]
    and eax,0xff
    shl rax,32
    or rax,rcx
%ifdef SASS_SM120
    mov rcx,[rbx+1024+68]               ; the payload enc_submit wrote (v05)
%else
    mov rcx,[rbx+26*4]
%endif
    mov [rax],rcx
%endif
.norel:
    inc r12d
    cmp r12d,100000
    jae .r
%ifdef WALK_V5
    movzx eax,word [rbx+1024+42]        ; a byte a dependent: enable, action << 1, prefetch << 4
    test eax,1
    jz .r
    mov ecx,eax
    shr ecx,1
    and ecx,7
    cmp ecx,1                           ; it starts it
    je .deps
    test r14,r14                        ; it counts for it: the other branch first
    jz .deps
    mov rbx,r14
    xor r14d,r14d
    mov r13d,2
    jmp .l
.deps:
    cmp ecx,1
    je .same
    xor r13d,r13d
.same:
    test eax,1 << 8
    jz .dep0
    mov r14d,[rbx+1024+52]
    shl r14,8
    sub r14,1024
    mov r13d,1
.dep0:
    mov eax,[rbx+1024+48]
    shl rax,8
    lea rbx,[rax-1024]
    jmp .l
%else
%ifdef QMD_V02
    mov eax,[rbx+4*4]
    test eax,1 << 13
%else
    mov eax,[rbx+16*4]
    test eax,1
%endif
    jz .r
    mov eax,[rbx+15*4]
    shl rax,8
    mov rbx,rax
    jmp .l
%endif
.r:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ahead(rbx = a v03 descriptor): the program, and what the GPU fetches of it ahead, inside one allocation
; (v02_02 names no prefetch: the program alone)
ahead:
    mov eax,[rbx+48*4]
    mov ecx,[rbx+49*4]
    and ecx,0x1ffff
    shl rcx,32
    or rax,rcx                        ; the program
    lea rdx,[rax+16]                  ; and the end
%ifndef QMD_V02
    mov ecx,[rbx+51*4]
    mov r8d,ecx
    and r8d,0x1ff
    shl r8,32
    mov r9d,[rbx+8*4]
    or r8,r9
    shl r8,8                          ; where it starts to fetch
    shr ecx,9
    and ecx,0x1ff
    shl ecx,8                         ; how much
    lea r9,[r8+rcx]
    cmp r8,rax
    cmova r8,rax
    mov rax,r8
    cmp r9,rdx
    cmova rdx,r9
%endif
    lea r8,[rel all_tab]
    mov r9d,[rel nall]
.l: test r9d,r9d
    jz .out
    mov rcx,[r8]
    cmp rax,rcx
    jb .n
    add rcx,[r8+8]
    cmp rdx,rcx
    ja .n
    ret
.n: add r8,16
    dec r9d
    jmp .l
.out:
    lea rsi,[rel s_ahead]
    mov edx,s_ahead_n
; stop(rsi, edx = a message): the program ends with it
stop:
    mov eax,1
    mov edi,2
    syscall
    mov edi,99
    mov eax,231
    syscall

%ifdef TRACE_DATA
; tdata(rsi = bytes, rdx = length): them, then zeros to a multiple of 8
tdata:
    push rbx
    push r12
    push r13
    mov rbx,rsi
    mov r12,rdx
    mov r13,rdx
.l: test r12,r12
    jz .pad
    mov rdx,r12
    cmp rdx,1 << 30
    jbe .w
    mov edx,1 << 30
.w: mov rsi,rbx
    call twrite
    test rax,rax
    jle .pad
    add rbx,rax
    sub r12,rax
    jmp .l
.pad:
    mov rdx,r13
    neg rdx
    and edx,7
    jz .r
    lea rsi,[rel zeros8]
    call twrite
.r: pop r13
    pop r12
    pop rbx
    ret
%endif

; twrite(rsi = buf, edx = bytes)
twrite:
    mov eax,1
    mov edi,[rel tfd]
    syscall
    ret

section .data
fname: db 'trace.bin',0
zeros8: dq 0
s_ahead: db "trace: the GPU would fetch code outside the buffer it is in: too little room behind the last kernel", 10
s_ahead_n equ $ - s_ahead
s_many: db "trace: more allocations than all_tab holds", 10
s_many_n equ $ - s_many
section .bss
alignb 16
rec: resb 32
cur: resq 1
tfd: resd 1
over: resd 1
ncpu: resd 1
alignb 8
cpu_tab: resq 128
nall: resq 1
all_tab: resq 2 * ALL_MAX             ; every allocation, and the bytes asked for
