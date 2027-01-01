; la57.inc -- la57_on(): this core goes on in 5-level paging, with one more table on top of those that it has, as a
; firmware may leave it. Through 32-bit mode without paging, where alone CR4.LA57 can change; the stack and the code
; are below 4 GiB, and the GDT is the image's (kernel.asm). For the test images: selftest=la57 (selftest.asm), and the
; stand-in for the TDX module (tdx_sim.asm).
la57_on:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     edi, 4096
    call    plat_alloc_low
    mov     rcx, cr3
    or      rcx, 3
    mov     [rax], rcx
    mov     edi, eax
    lea     rbx, [rel .in64]
    mov     r12, rsp
    push    0x18                        ; 32-bit code
    lea     rax, [rel .in32]
    push    rax
    retfq
bits 32
.in32:
    mov     eax, cr0
    and     eax, 0x7FFFFFFF
    mov     cr0, eax
    mov     eax, cr4
    or      eax, 1 << 12                ; LA57
    mov     cr4, eax
    mov     cr3, edi
    mov     eax, cr0
    or      eax, 0x80000000
    mov     cr0, eax
    push    dword 0x08
    push    ebx
    retf
bits 64
.in64:
    mov     rsp, r12
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
