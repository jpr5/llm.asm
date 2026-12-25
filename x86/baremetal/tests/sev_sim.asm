; ============================================================================
; sev_sim.asm -- the image's AMD SEV paths (platform/sev.asm) under QEMU on any
; machine. Linked only into the test image (BM_SEVSIM, make
; test-baremetal-sev-x86), where the bit that says "encrypted" is bit 52 of a page
; table entry, which every CPU ignores. NOT SEV: it shows which pages the image
; calls encrypted and which not, and that it runs on such tables, not that a
; machine with SEV agrees.
; ============================================================================

%include "bm.inc"

%define SHARED_VA       (1 << 45)
%define UC              0x18
%define ADDR            0x000FFFFFFFFFF000

extern g_private, g_pml4, g_dma_low, tdx_dma_alloc, identity_pde, kputs, kputu, plat_exit
global sev_sim

section .text
; the first leaf at or below the table rax (level in ecx: 39, 30, 21, 12) is judged,
; and so on through all of it
walk:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rax
    mov     r13d, ecx
    xor     r12d, r12d
.e: mov     rax, [rbx + r12 * 8]
    test    eax, 1
    jz      .next
    cmp     r13d, 12
    je      .leaf
    test    eax, 0x80
    jnz     .leaf
    mov     rcx, ADDR
    and     rax, rcx
    lea     ecx, [r13 - 9]
    call    walk
    jmp     .next
.leaf:
    mov     rcx, rax
    and     rcx, [rel g_private]
    test    eax, UC
    jz      .ram
    inc     qword [rel n_uc]
    test    rcx, rcx
    jz      .next
    inc     qword [rel n_bad]           ; a device's registers, encrypted
    jmp     .next
.ram:
    test    rcx, rcx
    jz      .plain
    inc     qword [rel n_ram]
    jmp     .next
.plain:
    inc     qword [rel n_shared]
.next:
    inc     r12d
    cmp     r12d, 512
    jb      .e
    pop     r13
    pop     r12
    pop     rbx
    ret

count:
    lea     rdi, [rel n_uc]
    xor     eax, eax
    mov     ecx, 4
    rep     stosq
    mov     rax, [rel g_pml4]
    mov     ecx, 39
    jmp     walk

sev_sim:
    push    rbx
    push    r12
    sub     rsp, 8
    call    count
    mov     rax, [rel n_bad]
    or      rax, [rel n_shared]         ; nothing is shared before it is asked for
    jnz     .no
    cmp     qword [rel n_ram], 0
    je      .no
    mov     edi, 3 << 20                ; two blocks of 2 MiB
    call    tdx_dma_alloc
    mov     rbx, rax
    mov     rcx, SHARED_VA
    cmp     rax, rcx
    jb      .no
    mov     r12, rax
    and     r12, [rel g_dma_low]
    lea     rax, [r12 + rcx]
    cmp     rax, rbx
    jne     .no
    mov     rdi, r12
    and     rdi, ~0x1FFFFF
    call    identity_pde                ; its encrypted mapping is gone
    test    rax, rax
    jnz     .no
    mov     rdi, rbx                    ; zeroed, and it can be written
    mov     ecx, (3 << 20) / 8
    xor     eax, eax
    repe    scasq
    jne     .no
    mov     rdi, rbx
    mov     ecx, (3 << 20) / 8
    mov     rax, 0x5555AAAA5555AAAA
    rep     stosq
    call    count
    cmp     qword [rel n_bad], 0
    jne     .no
    cmp     qword [rel n_shared], 2
    jne     .no
    KPUTS   "sev_sim: ok, "
    mov     rdi, [rel n_ram]
    call    kputu
    KPUTS   " pages encrypted, "
    mov     rdi, [rel n_uc]
    call    kputu
    KPUTS   ` of devices not, 2 shared\n`
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
.no:
    KPUTS   "sev_sim: WRONG, encrypted "
    mov     rdi, [rel n_ram]
    call    kputu
    KPUTS   ", devices "
    mov     rdi, [rel n_uc]
    call    kputu
    KPUTS   ", devices encrypted "
    mov     rdi, [rel n_bad]
    call    kputu
    KPUTS   ", shared "
    mov     rdi, [rel n_shared]
    call    kputu
    KPUTS   `\n`
    mov     edi, 1
    jmp     plat_exit

section .bss
alignb 8
n_uc:           resq 1
n_ram:          resq 1
n_bad:          resq 1
n_shared:       resq 1
