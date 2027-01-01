; ============================================================================
; gpu/bm/linux/pick_card.inc - which of the host's GPUs an engine takes, where it may open more than one (docker run --gpus all): several
; engines on one machine would all take the first.
; - A GPU that another of our engines has isn't taken while there is another: each keeps a lock on its /dev/nvidiaN (flock) until it ends.
;   Containers whose /dev/nvidiaN is the host's own see each other's.
; - Of the others the one with the most memory free, as the driver says: each GPU is started once, by a process of its own that ends with what
;   it opened.  GPUs that can't be started, or that TIE has no kernels for, aren't in the choice.
; - Else (as much free, to 64 MiB) one of them by chance: containers that have their own names for the GPUs and start at the same moment.
; With one GPU nothing of this happens.
; family.asm has nv_start (rdi = the GPU -> rax 0 | -1), nv_vram_free, close_fd, kputs, kputu.
; ============================================================================
%define PC_MAX          64
%define PC_AS_MUCH      64              ; MiB

section .rodata
%ifndef PC_DEV                          ; (a test's: scripts/gpu/test_pick_card.sh)
%define PC_DEV "/dev/nvidia"
%endif
pc_dev:     db PC_DEV
PC_DEV_LEN  equ $ - pc_dev
pc_null:    db "/dev/null", 0
pc_many:    db "gpu: ", 0
pc_many2:   db " GPUs here: taking GPU ", 0
pc_many3:   db ", which has ", 0
pc_many4:   db " MiB free for the model", 10, 0
pc_taken:   db "gpu: another engine of TIE's has each GPU here: sharing one", 10, 0

section .bss
pc_name:    resb PC_DEV_LEN + 4
pc_fd:      resd PC_MAX                 ; the open file of each GPU that this process may open; -1: none
pc_only:    resd 1                      ; 1: nv_start is to try this GPU and no other

section .text
; pick_card() -> eax: the GPU to begin with; 0 where there aren't two
pick_card:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp,24
    xor ebx,ebx                         ; how many may be opened
    xor ebp,ebp
    lea r12,[rel pc_fd]
.open:
    mov edi,ebp
    call pc_open
    mov [r12+rbp*4],eax
    test eax,eax
    js .on
    inc ebx
.on:
    inc ebp
    cmp ebp,PC_MAX
    jb .open
    cmp ebx,2
    jb .as_ever
    xor edi,edi                         ; what the processes find: a page that they share
    mov esi,4096
    mov edx,3
    mov r10d,0x21                       ; MAP_SHARED | MAP_ANONYMOUS
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    cmp rax,-4096
    ja .as_ever
    mov r13,rax
    mov [rsp+8],ebx
    xor ebp,ebp
.look:
    cmp dword [r12+rbp*4],0
    jl .looked
    mov eax,57                          ; fork
    syscall
    test eax,eax
    jz .child
    js .looked
    mov edi,eax
    xor esi,esi
    xor edx,edx
    xor r10d,r10d
    mov eax,61                          ; wait4
    syscall
.looked:
    inc ebp
    cmp ebp,PC_MAX
    jb .look
    xor r14d,r14d                       ; 1: another engine had one
.choose:
    xor ebp,ebp                         ; the most free
    xor r15d,r15d
.most:
    mov eax,[r13+rbp*4]
    cmp eax,r15d
    cmova r15d,eax
    inc ebp
    cmp ebp,PC_MAX
    jb .most
    test r15d,r15d
    jz .none
    sub r15d,PC_AS_MUCH
    mov eax,1
    cmovbe r15d,eax
    xor ebp,ebp                         ; ... and how many have as much
    xor ebx,ebx
.count:
    cmp [r13+rbp*4],r15d
    jb .c_on
    inc ebx
.c_on:
    inc ebp
    cmp ebp,PC_MAX
    jb .count
    mov dword [rsp],0
    mov rdi,rsp
    mov esi,4
    xor edx,edx
    mov eax,318                         ; getrandom
    syscall
    mov eax,[rsp]
    xor edx,edx
    div ebx
    mov ebx,edx                         ; the so many-th of them
    xor ebp,ebp
.take:
    cmp [r13+rbp*4],r15d
    jb .t_on
    dec ebx
    js .this
.t_on:
    inc ebp
    jmp .take
.this:                                  ; (the lock is whose is first; the other goes on to the next)
    mov edi,[r12+rbp*4]
    mov esi,6                           ; LOCK_EX | LOCK_NB
    mov eax,73                          ; flock
    syscall
%ifndef PC_PLANT_LOCK
    cmp eax,-11                         ; (EWOULDBLOCK; a host without such locks has none)
%else
    cmp eax,1
%endif
    jne .mine
    mov dword [r13+rbp*4],0
    mov r14d,1
    jmp .choose
.mine:
    lea rdi,[rel pc_many]
    call kputs
    mov edi,[rsp+8]
    call kputu
    lea rdi,[rel pc_many2]
    call kputs
    mov edi,ebp
    call kputu
    lea rdi,[rel pc_many3]
    call kputs
    mov edi,[r13+rbp*4]
    call kputu
    lea rdi,[rel pc_many4]
    call kputs
    mov ebx,ebp                         ; its file stays open, and the lock with it
    jmp .close
.none:                                  ; (none starts: the first one's own words say why)
    test r14d,r14d
    jz .as_ever
    lea rdi,[rel pc_taken]
    call kputs
.as_ever:
    mov ebx,-1
.close:
    xor ebp,ebp
.cl:
    cmp ebp,ebx
    je .cl_on
    mov edi,[r12+rbp*4]
    test edi,edi
    js .cl_on
    call close_fd
.cl_on:
    inc ebp
    cmp ebp,PC_MAX
    jb .cl
    xor eax,eax
    test ebx,ebx
    cmovns eax,ebx
    add rsp,24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; the process that starts GPU ebp: what it has free, in MiB, goes into the page.  It says nothing: the engine that takes the GPU will
.child:
    lea rdi,[rel pc_null]
    mov esi,1
    mov eax,2
    syscall
    test eax,eax
    js .quiet
    mov edi,eax
    mov esi,2
    mov eax,33                          ; dup2
    syscall
.quiet:
    mov dword [rel pc_only],1
    mov edi,ebp
    call nv_start
    test rax,rax
    jnz .ends
    call nv_vram_free
    shr rax,20
    mov [r13+rbp*4],eax
.ends:
    xor edi,edi
    mov eax,231                         ; exit_group
    syscall

; pc_open(edi = N) -> eax: /dev/nvidiaN, opened, or an error
pc_open:
    push rdi
    lea rsi,[rel pc_dev]
    lea rdi,[rel pc_name]
    mov ecx,PC_DEV_LEN
    rep movsb
    pop rax
    mov ecx,10
    cmp eax,ecx
    jb .one
    xor edx,edx
    div ecx
    add al,'0'
    stosb
    mov eax,edx
.one:
    add al,'0'
    stosb
    mov byte [rdi],0
    lea rdi,[rel pc_name]
    mov esi,0x80002                     ; O_RDWR | O_CLOEXEC
    mov eax,2
    syscall
    ret
