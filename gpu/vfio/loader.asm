; ============================================================================
; gpu/vfio/loader.asm -- the program the container runs (tie-gpu): a static
; Linux executable that carries TIE's GPU image (gpu/vfio/image.ld, built by
; scripts/gpu/vfio.sh) and places it so that the GPU can use its memory.
;
; The GPU engine, the family adapters and upstream's driver were written for
; a machine where every address is physical (TIE's no-OS image identity-maps
; memory): the driver hands the GPU the addresses of its own data and bss
; (GMMU tables, instance blocks, GPFIFOs, push buffers, semaphores, the
; booter's images), of the GSP firmware and of plat_alloc's memory. Under
; VFIO without an IOMMU (noiommu, EC2 g5) the GPU sees physical memory, so
; all of that has to be at VA == PA, in memory the kernel neither moves nor
; swaps. This loader:
;   1. takes one 1 GiB hugepage (MAP_HUGETLB | MAP_HUGE_1GB; the host reserves
;      it: /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages),
;   2. reads its physical address from /proc/self/pagemap (CAP_SYS_ADMIN),
;   3. moves it to VA == PA (mremap onto a range reserved first with
;      MAP_FIXED_NOREPLACE, so nothing of the process is replaced),
;   4. copies the image's code and constants to ordinary pages just below it
;      and its data to the start of the hugepage (the bss is the hugepage's
;      zeroes), applies the R_X86_64_RELATIVE entries, makes the code
;      read/execute and the constants read-only, and
;   5. calls lv_entry(rdi = image base, rsi = the initial stack (argc, argv,
;      envp), rdx = first free byte of the hugepage, rcx = its end, r8 = the
;      hugepage's address).
; Everything the platform allocates for the GPU comes from the rest of the
; hugepage (gpu/vfio/plat.asm, plat_alloc).
; ============================================================================
bits 64
default rel

%ifndef IMAGE_FILE
%error "IMAGE_FILE: the flat image (scripts/gpu/vfio.sh)"
%endif

%define HP_BYTES        (1 << 30)
%define SYS_WRITE       1
%define SYS_OPEN        2
%define SYS_CLOSE       3
%define SYS_MMAP        9
%define SYS_MPROTECT    10
%define SYS_PREAD64     17
%define SYS_MREMAP      25
%define SYS_EXIT_GROUP  231
%define MAP_SHARED      0x01
%define MAP_PRIVATE     0x02
%define MAP_ANONYMOUS   0x20
%define MAP_POPULATE    0x8000
%define MAP_HUGETLB     0x40000
%define MAP_NOREPLACE   0x100000        ; MAP_FIXED_NOREPLACE
%define MAP_HUGE_1GB    (30 << 26)
%define PROT_R          1
%define PROT_RW         3
%define PROT_RX         5
; image header (gpu/vfio/image.ld)
%define IH_MAGIC        0
%define IH_ENTRY        8
%define IH_ETEXT        16
%define IH_ERODATA      24
%define IH_EDATA        32
%define IH_END          40
%define IH_RELA         48
%define IH_ERELA        56

section .text
global _start
_start:
    mov r15,rsp                         ; argc, argv, envp
    and rsp,-16
    lea r14,[image]
    mov rax,'TIEVIMG1'
    cmp [r14+IH_MAGIC],rax
    jne .bad_image
    mov rax,[r14+IH_END]
    sub rax,[r14+IH_ERODATA]
    cmp rax,HP_BYTES / 2
    ja .bad_image
    ; 1. the hugepage
    xor edi,edi
    mov esi,HP_BYTES
    mov edx,PROT_RW
    mov r10d,MAP_SHARED | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB | MAP_POPULATE
    mov r8,-1
    xor r9d,r9d
    mov eax,SYS_MMAP
    syscall
    cmp rax,-4095
    jae .no_hp
    mov rbx,rax                         ; where the kernel put it
    ; 2. its physical address
    lea rdi,[s_pagemap]
    xor esi,esi
    mov eax,SYS_OPEN
    syscall
    test rax,rax
    js .no_pa
    mov r12,rax
    mov rdi,r12
    lea rsi,[pm_entry]
    mov edx,8
    mov r10,rbx
    shr r10,12
    shl r10,3
    mov eax,SYS_PREAD64
    syscall
    push rax
    mov rdi,r12
    mov eax,SYS_CLOSE
    syscall
    pop rax
    cmp rax,8
    jne .no_pa
    mov rax,[pm_entry]
    bt rax,63
    jnc .no_pa
    mov rcx,(1 << 55) - 1
    and rax,rcx
    jz .no_pa                           ; PFN 0: no CAP_SYS_ADMIN
    shl rax,12
    mov r13,rax                         ; PA
    test r13,HP_BYTES - 1
    jnz .no_pa
    ; 3. VA == PA: reserve the range (fails if anything is there), then move
    mov rdi,r13
    mov esi,HP_BYTES
    xor edx,edx
    mov r10d,MAP_PRIVATE | MAP_ANONYMOUS | MAP_NOREPLACE
    mov r8,-1
    xor r9d,r9d
    mov eax,SYS_MMAP
    syscall
    cmp rax,r13
    jne .no_place
    mov rdi,rbx
    mov esi,HP_BYTES
    mov edx,HP_BYTES
    mov r10d,3                          ; MREMAP_MAYMOVE | MREMAP_FIXED
    mov r8,r13
    mov eax,SYS_MREMAP
    syscall
    cmp rax,r13
    jne .no_place
    ; 4. code and constants just below it
    mov r12,r13
    sub r12,[r14+IH_ERODATA]            ; the image's base
    mov rdi,r12
    mov rsi,[r14+IH_ERODATA]
    mov edx,PROT_RW
    mov r10d,MAP_PRIVATE | MAP_ANONYMOUS | MAP_NOREPLACE
    mov r8,-1
    xor r9d,r9d
    mov eax,SYS_MMAP
    syscall
    cmp rax,r12
    jne .no_place
    mov rdi,r12
    mov rsi,r14
    mov rcx,[r14+IH_ERODATA]
    rep movsb
    mov rdi,r13                         ; data; the bss stays the hugepage's zeroes
    lea rsi,[r14]
    add rsi,[r14+IH_ERODATA]
    mov rcx,[r14+IH_EDATA]
    sub rcx,[r14+IH_ERODATA]
    rep movsb
    mov rsi,[r14+IH_RELA]
    add rsi,r12
    mov rdi,[r14+IH_ERELA]
    add rdi,r12
.rel:
    cmp rsi,rdi
    jae .relocated
    cmp dword [rsi+8],8                 ; R_X86_64_RELATIVE
    jne .bad_image
    mov rax,[rsi]
    mov rdx,[rsi+16]
    add rdx,r12
    mov [r12+rax],rdx
    add rsi,24
    jmp .rel
.relocated:
    mov rdi,r12                         ; code: read/execute
    mov rsi,[r14+IH_ETEXT]
    mov edx,PROT_RX
    mov eax,SYS_MPROTECT
    syscall
    test rax,rax
    jnz .no_place
    mov rdi,r12                         ; constants and relocations: read-only
    add rdi,[r14+IH_ETEXT]
    mov rsi,[r14+IH_ERODATA]
    sub rsi,[r14+IH_ETEXT]
    jz .go
    mov edx,PROT_R
    mov eax,SYS_MPROTECT
    syscall
    test rax,rax
    jnz .no_place
.go:
    ; 5. the platform
    mov rdi,r12
    mov rsi,r15
    mov rdx,r13
    add rdx,[r14+IH_END]
    sub rdx,[r14+IH_ERODATA]
    lea rcx,[r13+HP_BYTES]
    mov r8,r13
    mov rax,r12
    add rax,[r14+IH_ENTRY]
    call rax
    mov edi,eax
    jmp exit
.bad_image:
    lea rsi,[s_bad_image]
    jmp fail
.no_hp:
    lea rsi,[s_no_hp]
    jmp fail
.no_pa:
    lea rsi,[s_no_pa]
    jmp fail
.no_place:
    lea rsi,[s_no_place]
fail:
    mov rdi,rsi
    xor ecx,ecx
.len:
    cmp byte [rdi+rcx],0
    je .put
    inc rcx
    jmp .len
.put:
    mov edi,2
    mov rdx,rcx
    mov eax,SYS_WRITE
    syscall
    mov edi,70
exit:
    mov eax,SYS_EXIT_GROUP
    syscall
    hlt

section .rodata
s_pagemap:      db "/proc/self/pagemap", 0
s_bad_image:    db "tie-gpu: the image inside this program is damaged", 10, 0
s_no_hp:        db "tie-gpu: no 1 GiB hugepage. The host reserves one for each GPU container:", 10
                db "  echo 1 > /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages", 10
                db "  (or hugepagesz=1G hugepages=1 on the kernel command line)", 10, 0
s_no_pa:        db "tie-gpu: cannot read the hugepage's physical address from /proc/self/pagemap", 10
                db "  (the container needs --cap-add SYS_ADMIN: the GPU is given physical addresses)", 10, 0
s_no_place:     db "tie-gpu: cannot place the image at the hugepage's physical address", 10, 0
align 4096
image:          incbin IMAGE_FILE

section .bss
alignb 8
pm_entry:       resq 1
