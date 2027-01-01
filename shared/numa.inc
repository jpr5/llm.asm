; ============================================================================
; numa.inc -- where the model lies in memory on a machine with more than one
; memory node (threads.asm, Linux).  As on ARM64 (aarch64/q8sel.inc, "NUMA"):
; the image is made page by page on every node in turn, so that the pool's
; threads read from all the machine's memory.  Left alone, the one thread that
; loads the model puts all of it on its own node: a c8i.24xlarge (48 cores, two
; nodes) wrote Qwen3-4B Q8_0 at 39 tokens a second that way, and 70 spread.
;
;   numa_mode                    -1 by itself, 0 never, 1 always (--numa-interleave)
;   numa_list                    a node list in place of the kernel's (--numa-online, tests)
;   numa_load(rdi 1, rsi -t)     before model_init: the policy, where it helps
;   numa_load(rdi 0)             after it: the kernel's own again
;   numa_map(rdi bytes)          sys_mmap_anon for the model.  Where the kernel refused
;                                the policy the memory is mapped shared: its automatic
;                                balancing (kernel.numa_balancing) leaves that alone, and
;                                it moves private pages to the loader's node after a second
;   numa_spread(rdi, rsi bytes)  new memory for the weights: nothing where the policy
;                                holds; where the kernel refused it (a container with
;                                Docker's default rights: 43 tokens a second for 75),
;                                each node's share is touched first from that node
; ============================================================================
%define SYS_set_mempolicy    238         ; arch/x86/entry/syscalls/syscall_64.tbl
%define MPOL_DEFAULT         0           ; include/uapi/linux/mempolicy.h
%define MPOL_INTERLEAVE      3
%ifndef NUMA_STRIPE_SHIFT
%define NUMA_STRIPE_SHIFT    16          ; numa_spread: 64 KB in turn (every page size goes into it)
%endif
%define MADV_NOHUGEPAGE      15
%define MAP_SHARED_ANON      0x21        ; MAP_SHARED | MAP_ANONYMOUS
%define NUMA_MAXNODE         65          ; the kernel reads maxnode - 1 = 64 bits
%define NUMA_MIN_THREADS     3           ; below that one node's memory is enough (q8sel.inc: measured)

global numa_load
global numa_spread
global numa_map
global numa_mode
global numa_list

section .data
align 8
numa_mode:  dq -1
numa_list:  dq 0
section .rodata
numa_path:  db "/sys/devices/system/node/online", 0
numa_dir:   db "/sys/devices/system/node/node", 0
numa_cpus:  db "/cpulist", 0
section .text

numa_load:
    push    rbx
    sub     rsp, 80                     ; [rsp] the mask, [rsp + 16] the node list
    test    rdi, rdi
    jz      .default
    mov     rbx, [rel numa_mode]
    test    rbx, rbx
    jz      .ret
    jns     .nodes
    lea     rax, [rsi - 1]              ; -t 1 or 2 (0: one per CPU)
    cmp     rax, NUMA_MIN_THREADS - 1
    jb      .ret
.nodes:
    mov     rdi, [rel numa_list]
    test    rdi, rdi
    jnz     .list
    lea     rdi, [rel numa_path]
    call    sys_openat_ro
    test    rax, rax
    js      .ret                        ; no list: one node
    mov     rbx, rax
    mov     rdi, rax
    lea     rsi, [rsp + 16]
    mov     edx, 63
    mov     eax, SYS_read
    syscall
    push    rax
    mov     rdi, rbx
    call    sys_close
    pop     rax
    test    rax, rax
    jle     .ret
    mov     byte [rsp + 16 + rax], 0
    lea     rdi, [rsp + 16]
.list:
    call    numa_nodes
    test    rax, rax
    jz      .ret
    mov     [rsp], rax
    lea     rcx, [rax - 1]
    test    rax, rcx
    jnz     .on
    cmp     qword [rel numa_mode], 1    ; one node: nothing to spread over
    jne     .ret
.on:
    mov     dword [rel numa_on], 1
    mov     [rel numa_mask], rax
    mov     edi, MPOL_INTERLEAVE
    mov     rsi, rsp
    mov     edx, NUMA_MAXNODE
    mov     eax, SYS_set_mempolicy
    syscall
    shr     rax, 63
    mov     [rel numa_refused], eax     ; numa_spread does it
    jmp     .ret
.default:
    mov     dword [rel numa_refused], 0
    cmp     dword [rel numa_on], 0
    je      .ret
    mov     dword [rel numa_on], 0
    mov     edi, MPOL_DEFAULT
    xor     esi, esi
    xor     edx, edx
    mov     eax, SYS_set_mempolicy
    syscall
.ret:
    add     rsp, 80
    pop     rbx
    ret

numa_map:
    cmp     dword [rel numa_refused], 0
    je      sys_mmap_anon
    push    rdi
    mov     rsi, rdi
    xor     edi, edi
    mov     edx, PROT_RW
    mov     r10d, MAP_SHARED_ANON
    mov     r8, -1
    xor     r9d, r9d
    mov     eax, SYS_mmap
    syscall
    pop     rdi
    cmp     rax, -4096
    ja      sys_mmap_anon
    ret

numa_spread:
    cmp     dword [rel numa_refused], 0
    jne     .go
    ret
.go:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 2 * CPUMASK_BYTES + 8  ; [rsp] the thread's CPUs, [rsp + CPUMASK_BYTES] one of them
    mov     rbx, rdi
    lea     r12, [rdi + rsi]            ; end
%if NUMA_STRIPE_SHIFT < 21
    mov     edx, MADV_NOHUGEPAGE        ; 2 MB on one node are half a matrix of a 4B
    mov     eax, SYS_madvise            ; model with 4-bit weights: 68 tokens a second for 106
    syscall
%endif
    mov     rax, [rel numa_mask]
    xor     r13d, r13d                  ; nodes
.count:
    lea     rcx, [rax - 1]
    inc     r13
    and     rax, rcx
    jnz     .count
    mov     rdi, rsp
    mov     ecx, 2 * CPUMASK_BYTES / 8
    xor     eax, eax
    rep     stosq
    xor     edi, edi
    mov     esi, CPUMASK_BYTES
    mov     rdx, rsp
    mov     eax, SYS_sched_getaffinity
    syscall
    test    rax, rax
    js      .out
    xor     ebp, ebp                    ; node
    xor     r14d, r14d                  ; its place among the online ones
.node:
    mov     rax, [rel numa_mask]
    bt      rax, rbp
    jnc     .next
    mov     edi, ebp
    mov     rsi, rsp
    call    numa_cpu
    test    rax, rax
    js      .skip                       ; none of its CPUs is ours
    pxor    xmm0, xmm0
    mov     ecx, CPUMASK_BYTES / 8
.clear:
    movdqu  [rsp + CPUMASK_BYTES + rcx * 8 - 16], xmm0
    sub     ecx, 2
    jnz     .clear
    bts     qword [rsp + CPUMASK_BYTES], rax
    xor     edi, edi                    ; there before the call returns
    mov     esi, CPUMASK_BYTES
    lea     rdx, [rsp + CPUMASK_BYTES]
    mov     eax, SYS_sched_setaffinity
    syscall
    test    rax, rax
    js      .skip
    mov     r15, rbx
    shr     r15, NUMA_STRIPE_SHIFT
    add     r15, r14
    shl     r15, NUMA_STRIPE_SHIFT      ; this node's first stripe
.stripe:
    cmp     r15, r12
    jae     .skip
    lea     rdx, [r15 + (1 << NUMA_STRIPE_SHIFT)]
    cmp     rdx, r12
    cmova   rdx, r12
    mov     rax, r15
    cmp     rax, rbx
    cmovb   rax, rbx
.page:
    mov     byte [rax], 0
    add     rax, 4096
    cmp     rax, rdx
    jb      .page
    mov     rax, r13
    shl     rax, NUMA_STRIPE_SHIFT
    add     r15, rax
    jmp     .stripe
.skip:
    inc     r14
.next:
    inc     ebp
    cmp     ebp, 64
    jb      .node
    xor     edi, edi
    mov     esi, CPUMASK_BYTES
    mov     rdx, rsp
    mov     eax, SYS_sched_setaffinity
    syscall
.out:
    add     rsp, 2 * CPUMASK_BYTES + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; int64 numa_cpu(edi = node, rsi = CPU mask of CPUMASK_BYTES): the first CPU of the
; node that is in the mask, or -1
numa_cpu:
    push    rbx
    push    r12
    sub     rsp, 296                    ; the path, then the list
    mov     r12, rsi
    mov     eax, edi
    mov     rdi, rsp
    lea     rsi, [rel numa_dir]
    call    .copy
    xor     edx, edx                    ; the node: two digits at most
    mov     ecx, 10
    div     ecx
    test    eax, eax
    jz      .ones
    add     al, '0'
    stosb
.ones:
    lea     eax, [rdx + '0']
    stosb
    lea     rsi, [rel numa_cpus]
    call    .copy
    mov     byte [rdi], 0
    mov     rdi, rsp
    call    sys_openat_ro
    test    rax, rax
    js      .none
    mov     rbx, rax
    mov     rdi, rax
    mov     rsi, rsp
    mov     edx, 255
    mov     eax, SYS_read
    syscall
    push    rax
    push    rax
    mov     rdi, rbx
    call    sys_close
    pop     rax
    pop     rax
    test    rax, rax
    jle     .none
    mov     byte [rsp + rax], 0
    mov     rdi, rsp
.item:
    call    numa_nodes.num
    jc      .none
    mov     r8, rcx                     ; first
    cmp     byte [rdi], '-'
    jne     .try
    inc     rdi
    call    numa_nodes.num
    jc      .none
.try:                                   ; r8 .. rcx
    cmp     r8, rcx
    ja      .sep
    cmp     r8, CPUMASK_BYTES * 8 - 1
    ja      .none
    bt      qword [r12], r8
    jc      .found
    inc     r8
    jmp     .try
.sep:
    cmp     byte [rdi], ','
    jne     .none
    inc     rdi
    jmp     .item
.none:
    mov     r8, -1
.found:
    mov     rax, r8
    add     rsp, 296
    pop     r12
    pop     rbx
    ret
.copy:                                  ; the text at rsi to rdi, without its end
    mov     cl, [rsi]
    test    cl, cl
    jz      .copied
    mov     [rdi], cl
    inc     rsi
    inc     rdi
    jmp     .copy
.copied:
    ret

; uint64 numa_nodes(rdi = "0", "0-1", "0,2-3"): the mask of nodes 0..63, up to
; the first byte that is none of that
numa_nodes:
    xor     eax, eax
.item:
    call    .num
    jc      .ret
    mov     r8, rcx                     ; first
    cmp     byte [rdi], '-'
    jne     .fill
    inc     rdi
    call    .num
    jc      .ret
.fill:                                  ; r8 .. rcx
    cmp     r8, rcx
    ja      .sep
    cmp     r8, 63
    ja      .sep
    bts     rax, r8
    inc     r8
    jmp     .fill
.sep:
    cmp     byte [rdi], ','
    jne     .ret
    inc     rdi
    jmp     .item
.ret:
    ret
.num:                                   ; -> rcx, carry: no digit
    xor     ecx, ecx
    movzx   edx, byte [rdi]
    sub     edx, '0'
    cmp     edx, 10
    jae     .bad
.dig:
    imul    rcx, rcx, 10
    add     rcx, rdx
    inc     rdi
    movzx   edx, byte [rdi]
    sub     edx, '0'
    cmp     edx, 10
    jb      .dig
    clc
    ret
.bad:
    stc
    ret

section .bss
numa_on:    resd 1                      ; the policy is ours
numa_refused: resd 1                    ; ... or would be
alignb 8
numa_mask:  resq 1                      ; the nodes online
section .text
