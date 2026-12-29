; ============================================================================
; tdx.asm -- the image as an Intel TDX guest without a paravisor (Google
; Cloud's C3). Built only into the confidential VM image (BM_CVM, make
; baremetal-image-x86-cvm), where it stays dormant on any other machine;
; release images do not have it.
;
; References: [ghci] Intel's TDX Guest-Host-Communication Interface; [tdx]
; the TDX module's ABI; [linux] arch/x86/coco/tdx/tdx.c, drivers/virt/coco/
; tdx-guest; [acpi] 6.5: MADT multiprocessor wakeup structure, CCEL table.
;
; What differs from an ordinary VM:
;   - The host does nothing for the guest unasked. Port I/O and HLT are
;     requests to it (TDCALL, TDG.VP.VMCALL); done as plain instructions they
;     raise #VE. The platform asks for them by name (io_*), so nothing decodes
;     instructions.
;   - Device registers are of two kinds: some pages are the card's own and
;     have to be touched (gVNIC's doorbells on C3: a request to the host for
;     one is answered and does nothing), others the host plays, which a touch
;     tells with #VE and are then asked for. Three instructions here touch them
;     (tdx_mmio_*), through mappings that say shared, so none can reach
;     private memory, whatever address the host gave a BAR.
;   - #VE is taken for a CPUID leaf the TDX module does not answer (zeros: the
;     host is not asked), HLT, and a shared page at one of those three
;     instructions. Every other cause stops the machine, above all a page of
;     private memory the host took away.
;   - The host reads and writes only memory made shared (tdx_share): whole
;     2 MiB blocks, reached at SHARED_VA + address and through no other
;     mapping. What the host writes there is read once, into private memory,
;     and checked there. The identity map ends below SHARED_VA, or the image
;     does not start (mmu_init): the memory map is partly the host's word.
;   - ACPI tables are the host's word. MCFG, HPET and SPCR, which name
;     addresses to read and write, are not used (acpi_find); the event log and
;     the wakeup mailbox must lie in memory the firmware has set aside.
;   - The other cores wait in the firmware's mailbox loop, in 64-bit mode.
;   - No vTPM: what the image measures goes into RTMR3 (attest.asm).
;
; Only the boot core calls in here, but for #VE.
; ============================================================================

%define IO_DEFINED
%include "bm.inc"

; TDCALL leaves [tdx]
%define TDG_VMCALL      0
%define TDG_INFO        1
%define TDG_EXTEND      2
%define TDG_VEINFO      3
%define TDG_REPORT      4
; TDG.VP.VMCALL requests [ghci]
%define VMC_MAP_GPA     0x10001
%define VMC_GET_QUOTE   0x10002
%define VMC_HLT         12
%define VMC_IO          30
%define VMC_MMIO        48
%define VMC_REGS        0xFC00          ; r10..r15 are the host's to see, no others
%define VMC_RETRY       1
%define EXIT_CPUID      10
%define EXIT_HLT        12
%define EXIT_EPT        48              ; a page not there: a device register the host plays

; shared memory: SHARED_VA (bm.inc) + its address (PML4 slots 64..127)
%define MMIO_VA         (1 << 46)       ; device registers: this + their address (slots 128..191)
%define VA_ROOM         (1 << 45)       ; addresses that fit either
%define BLOCK           0x200000
%define PDE_BITS        0x83            ; present, writable, 2 MiB
%define PDE_UC          0x18
%define PTE_ADDR        0x000FFFFFFFFFF000

%define QB_SIZE         0x8000          ; the quote request: header and data
%define QB_STATUS       8
%define QB_IN           16
%define QB_OUT          20
%define QB_DATA         24
%define REPORT_SIZE     1024
%define QUOTE_MIN       636             ; header, TD report body, signature length
%define QUOTE_RD        568             ; REPORT_DATA in a version 4 quote
%define LOG_MAX         0x100000        ; (the answer it goes into has 4 MiB)
%define CORE_WAIT_US    1000000

%macro  TDCALL 0
%ifdef BM_TDXSIM
    call    tdx_sim                     ; tests/tdx_sim.asm in the TDX module's place
%else
    db      0x66, 0x0F, 0x01, 0xCC
%endif
%endmacro

%ifdef BM_TDXSIM
extern tdx_sim
%endif
extern plat_alloc, k_memset, k_memcpy, kputs, kputx, kputu, acpi_find, pt_set, isr_common
extern g_cvm_tdx, g_sev
extern g_pml4, g_pml5, g_map_top, g_nx, g_mmu_fw, g_mmap_buf, g_mmap_size, g_mmap_desc_size
extern g_cpus, g_ncpus, g_cpus_up, g_tramp_page, g_gdt_ptr, g_idt_ptr, ap_entry64.mine, ap_entry64.lost, plat_clock_ns

section .text
global tdx_detect, tdx_init, tdx_share, tdx_dma_alloc, tdx_fw_mem, tdx_extend, tdx_wake_cores
global tdx_quote_start, tdx_quote_poll, tdx_log_copy, tdx_mmio_rd32, tdx_mmio_wr32, tdx_mmio_wr16
global tdx_map_mmio
global io_out8, io_out16, io_out32, io_in8, io_in16, io_in32, isr20
%ifdef BM_SIM
global identity_pde, mmio_rd32_at, mmio_wr32_at, mmio_wr16_at
%endif
global g_tdx, g_dma_low, g_tdx_quote, g_tdx_quote_len, g_tdx_log, g_tdx_log_len, g_tdx_log_events

; tdx_detect(): g_tdx = 1 in a TD that talks to the TDX module itself, which an
; Azure guest does not (cvm.asm). The module answers this CPUID leaf, not the
; host. Called right after cvm_detect.
tdx_detect:
    push    rbx
    cmp     qword [rel g_cvm_tdx], 0
    jne     .r
    xor     eax, eax
    cpuid
    cmp     eax, 0x21
    jb      .r
    mov     eax, 0x21
    xor     ecx, ecx
    cpuid
    cmp     ebx, 'Inte'
    jne     .r
    cmp     edx, 'lTDX'
    jne     .r
    cmp     ecx, '    '
    jne     .r
    mov     qword [rel g_tdx], 1
.r: pop     rbx
    ret

; vmcall: r11 = request, r12..r15 = its arguments -> r10 = 0 or an error,
; r11..r15 as the host answered. Clobbers rax, rcx. The host sees all of them:
; the caller sets those that the request has no use for to 0.
vmcall:
    xor     r10d, r10d
    mov     ecx, VMC_REGS
    xor     eax, eax                    ; TDG_VMCALL
    TDCALL
    test    rax, rax
    jz      .r
    mov     r10, -1
.r: ret

; ----------------------------------------------------------------------------
; Port I/O (the macros of bm.inc): the instruction, or in a TD a request. As
; the instruction they change nothing but al / ax / eax.
; ----------------------------------------------------------------------------
%macro  IO_OUT 3                        ; name, size, register
%1: cmp     qword [rel g_tdx], 0
    jne     %%t
    out     dx, %3
    ret
%%t:
    push    rcx
    mov     ecx, %2
    call    port_out
    pop     rcx
    ret
%endmacro
%macro  IO_IN 3
%1: cmp     qword [rel g_tdx], 0
    jne     %%t
    in      %3, dx
    ret
%%t:
    push    rcx
    push    r11
    mov     ecx, %2
    call    port_in                     ; r11 = the value
%if %2 == 1
    mov     al, r11b
%elif %2 == 2
    mov     ax, r11w
%else
    mov     eax, r11d
%endif
    pop     r11
    pop     rcx
    ret
%endmacro
IO_OUT  io_out8, 1, al
IO_OUT  io_out16, 2, ax
IO_OUT  io_out32, 4, eax
IO_IN   io_in8, 1, al
IO_IN   io_in16, 2, ax
IO_IN   io_in32, 4, eax

%macro  SAVE_ARGS 0
    push    rax
    push    r10
    push    r12
    push    r13
    push    r14
    push    r15
%endmacro
%macro  RESTORE_ARGS 0
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     r10
    pop     rax
%endmacro

; port_out(dx = port, eax = value, ecx = 1, 2 or 4 bytes). Clobbers rcx.
port_out:
    push    r11
    SAVE_ARGS
    mov     r15d, eax
    mov     r12d, ecx
    shl     ecx, 3                      ; the bytes above the size stay here
    mov     eax, 1
    shl     rax, cl
    dec     rax
    and     r15, rax
    mov     r11d, VMC_IO
    mov     r13d, 1                     ; write
    movzx   r14d, dx
    call    vmcall
    RESTORE_ARGS
    pop     r11
    ret

; port_in(dx = port, ecx = bytes) -> r11 = the value, all ones if the host
; refused. Clobbers rcx.
port_in:
    SAVE_ARGS
    mov     r11d, VMC_IO
    mov     r12d, ecx
    xor     r13d, r13d                  ; read
    movzx   r14d, dx
    xor     r15d, r15d
    call    vmcall
    test    r10, r10
    jz      .ok
    mov     r11, -1
.ok:
    RESTORE_ARGS
    ret

; ----------------------------------------------------------------------------
; Device registers: tdx_mmio_rd32(rdi = address) -> eax, tdx_mmio_wr32,
; tdx_mmio_wr16(rdi = address, esi = value), after tdx_map_mmio. The *_at
; instructions touch the register; if that raises #VE, isr20 goes on at *_ask,
; which asks the host for the same.
; ----------------------------------------------------------------------------
tdx_mmio_rd32:
    mov     rax, MMIO_VA
    add     rax, rdi
mmio_rd32_at:
    mov     eax, [rax]
    ret
mmio_rd32_ask:
    push    rcx
    push    r11
    SAVE_ARGS
    mov     r11d, VMC_MMIO
    mov     r12d, 4
    xor     r13d, r13d
    mov     r14, rdi
    or      r14, [rel g_shared]
    xor     r15d, r15d
    call    vmcall
    test    r10, r10
    jz      .ok
    mov     r11, -1
.ok:
    RESTORE_ARGS
    mov     eax, r11d
    pop     r11
    pop     rcx
    ret

tdx_mmio_wr16:
    push    rax
    mov     rax, MMIO_VA
    add     rax, rdi
mmio_wr16_at:
    mov     [rax], si
    pop     rax
    ret
mmio_wr16_ask:
    pop     rax
    push    rcx
    mov     ecx, 2
    jmp     mmio_wr
tdx_mmio_wr32:
    push    rax
    mov     rax, MMIO_VA
    add     rax, rdi
mmio_wr32_at:
    mov     [rax], esi
    pop     rax
    ret
mmio_wr32_ask:
    pop     rax
    push    rcx
    mov     ecx, 4
mmio_wr:
    push    r11
    SAVE_ARGS
    mov     r15d, esi
    cmp     ecx, 2
    jne     .w
    movzx   r15d, si
.w: mov     r12d, ecx
    mov     r11d, VMC_MMIO
    mov     r13d, 1
    mov     r14, rdi
    or      r14, [rel g_shared]
    call    vmcall
    RESTORE_ARGS
    pop     r11
    pop     rcx
    ret

; ----------------------------------------------------------------------------
; tdx_map_mmio(rdi = address, rsi = bytes) -> rax = 0 once device registers there
; can be used, -1: no memory for a table, an address past VA_ROOM, or page tables
; that are the firmware's, where something else may be mapped there
; ----------------------------------------------------------------------------
tdx_map_mmio:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    and     rbx, -BLOCK
    mov     r12, rdi
    add     r12, rsi                    ; end
    jc      .fail
    cmp     qword [rel g_mmu_fw], 0
    jne     .fail
    mov     rax, VA_ROOM
    cmp     r12, rax
    ja      .fail
.l: cmp     rbx, r12
    jae     .ok
    mov     rdi, rbx
    mov     rsi, MMIO_VA
    mov     edx, PDE_BITS | PDE_UC
    call    shared_pde
    test    rax, rax
    jz      .fail
    add     rbx, BLOCK
    jmp     .l
.ok:
    call    flush
    xor     eax, eax
    jmp     .r
.fail:
    mov     rax, -1
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; isr20: #VE. CPUID and HLT are dealt with and execution goes on after them; a
; device register the host plays is asked for instead (*_at, *_ask above);
; anything else is reported by isr_common as vector 20, its error code the
; exit reason, and stops the machine. The registers go on the stack as FR_*.
; The handler itself does nothing that raises #VE.
; ----------------------------------------------------------------------------
isr20:
    push    0
    push    20
    push    r15
    push    r14
    push    r13
    push    r12
    push    r11
    push    r10
    push    r9
    push    r8
    push    rbp
    push    rdi
    push    rsi
    push    rdx
    push    rcx
    push    rbx
    push    rax
    mov     rbx, rsp
    and     rsp, -16
    xor     ebp, ebp                    ; 1: dealt with
    cmp     qword [rel g_tdx], 0
    je      .out
    mov     eax, TDG_VEINFO
    TDCALL                              ; rcx = reason, r9 = address, r10 = instruction length
    test    rax, rax
    jnz     .out
    mov     ecx, ecx
    mov     [rbx + FR_ERR], rcx
    mov     r10d, r10d
    cmp     r10d, 15
    ja      .out
    cmp     ecx, EXIT_CPUID
    je      .cpuid
    cmp     ecx, EXIT_EPT
    je      .mmio
    cmp     ecx, EXIT_HLT
    jne     .out
    add     [rbx + FR_RIP], r10
    mov     r11d, VMC_HLT
    mov     r12d, 1                     ; interrupts are masked
    xor     r13d, r13d                  ; the host sees these too, and here they are
    xor     r14d, r14d                  ; still those of the code that halts
    xor     r15d, r15d
    call    vmcall
    inc     ebp
    jmp     .out
.mmio:
    test    r9, [rel g_shared]          ; private memory: never
    jz      .out
    mov     rax, [rbx + FR_RIP]
    lea     rcx, [rel mmio_ask]
.m: cmp     qword [rcx], 0
    je      .out
    cmp     [rcx], rax
    je      .ask
    add     rcx, 16
    jmp     .m
.ask:
    mov     rax, [rcx + 8]
    mov     [rbx + FR_RIP], rax
    inc     ebp
    jmp     .out
.cpuid:
    add     [rbx + FR_RIP], r10
    xor     eax, eax
    mov     [rbx + FR_RAX], rax
    mov     [rbx + FR_RBX], rax
    mov     [rbx + FR_RCX], rax
    mov     [rbx + FR_RDX], rax
    inc     ebp
.out:
    mov     rsp, rbx
    cmp     ebp, 1                      ; the flags last through the pops
    pop     rax
    pop     rbx
    pop     rcx
    pop     rdx
    pop     rsi
    pop     rdi
    pop     rbp
    pop     r8
    pop     r9
    pop     r10
    pop     r11
    pop     r12
    pop     r13
    pop     r14
    pop     r15
    jne     isr_common
    lea     rsp, [rsp + 16]
    iretq

; ----------------------------------------------------------------------------
; tdx_init(): after the image has its own page tables. Which address bit marks
; shared memory, and what kind of TD this is (the verifier judges that, from
; the quote).
; ----------------------------------------------------------------------------
tdx_init:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     eax, TDG_INFO
    TDCALL
    mov     r12, rdx                    ; attributes
    and     ecx, 63
    dec     ecx
    mov     eax, 1
    shl     rax, cl
    mov     [rel g_shared], rax
%ifndef BM_TDXSIM                       ; QEMU has no such address bit
    mov     [rel g_shared_pte], rax
%endif
    mov     rax, SHARED_VA - 1
    mov     [rel g_dma_low], rax
    lea     ebx, [rcx + 1]
    KPUTS   "tdx: Intel TDX guest, "
    mov     edi, ebx
    call    kputu
    KPUTS   " address bits, "
    mov     rax, cr4
    bt      rax, 12
    mov     edi, 4
    adc     edi, 0
    call    kputu
    KPUTS   "-level paging, attributes 0x"
    mov     rdi, r12
    call    kputx
    mov     edi, 15                     ; EfiUnacceptedMemoryType
    call    mmap_sum
    test    rax, rax
    jz      .nl
    mov     rbx, rax
    KPUTS   ", MiB the firmware left unaccepted, not used: "
    mov     rdi, rbx
    shr     rdi, 20
    call    kputu
.nl:
    KPUTS   `\n`
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; mmap_sum(edi = UEFI memory type) -> rax = bytes of it in the memory map
mmap_sum:
    xor     eax, eax
    lea     rsi, [rel g_mmap_buf]
    mov     r8, [rel g_mmap_size]
    add     r8, rsi
    mov     r9, [rel g_mmap_desc_size]
    test    r9, r9
    jz      .r
.d: lea     rcx, [rsi + r9]
    cmp     rcx, r8
    ja      .r
    cmp     [rsi], edi
    jne     .n
    mov     rdx, [rsi + 24]
    shl     rdx, 12
    add     rax, rdx
.n: mov     rsi, rcx
    jmp     .d
.r: ret

; tdx_fw_mem(rdi = address, rsi = bytes) -> rax = 1 if all of it is memory the
; firmware set aside (reserved, ACPI tables, ACPI NVS) and in the identity
; map, else 0. What an ACPI table points at has to be there: the image,
; the model and free memory never are.
tdx_fw_mem:
    test    rsi, rsi
    jz      .no
    mov     rdx, rdi
    add     rdx, rsi                    ; end
    jc      .no
    cmp     rdx, [rel g_map_top]
    ja      .no
.cover:                                 ; rdi: covered up to here
    lea     rsi, [rel g_mmap_buf]
    mov     r8, [rel g_mmap_size]
    add     r8, rsi
    mov     r9, [rel g_mmap_desc_size]
    test    r9, r9
    jz      .no
.d: lea     r10, [rsi + r9]
    cmp     r10, r8
    ja      .no                         ; nothing covers rdi
    mov     eax, [rsi]
    test    eax, eax                    ; EfiReservedMemoryType
    jz      .type
    cmp     eax, 9                      ; EfiACPIReclaimMemory
    je      .type
    cmp     eax, 10                     ; EfiACPIMemoryNVS
    jne     .n
.type:
    mov     rcx, [rsi + 8]
    cmp     rdi, rcx
    jb      .n
    mov     rax, [rsi + 24]
    shl     rax, 12
    add     rax, rcx
    cmp     rdi, rax
    jae     .n
    mov     rdi, rax
    cmp     rdi, rdx
    jb      .cover
    mov     eax, 1
    ret
.n: mov     rsi, r10
    jmp     .d
.no:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; tdx_dma_alloc(rdi = bytes) -> rax = zeroed memory a device may use, or 0:
; tdx_share in a TD or an AMD SEV guest, plat_alloc elsewhere. The device is given the address
; & g_dma_low.
; tdx_share(rdi = bytes) -> rax = page-aligned zeroed memory the host can read
; and write, or 0. Cut from 2 MiB blocks: each leaves the identity map first,
; so no private mapping of it remains, then becomes shared, then appears at
; SHARED_VA. Never given back. In an AMD SEV guest (sev.asm) the host is not
; asked: memory is shared as soon as it is mapped without the encryption bit,
; once the encrypted lines are out of the caches.
; ----------------------------------------------------------------------------
tdx_dma_alloc:
    cmp     qword [rel g_tdx], 0
    jne     tdx_share
    cmp     qword [rel g_sev], 0
    je      plat_alloc
tdx_share:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    lea     r12, [rdi + 0xFFF]
    and     r12, ~0xFFF
    mov     rax, [rel g_sh_cur]
    mov     rcx, [rel g_sh_end]
    sub     rcx, rax
    cmp     r12, rcx
    jbe     .cut
    cmp     qword [rel g_mmu_fw], 0     ; the firmware's page tables: not changed
    jne     .fail
    lea     r13, [r12 + BLOCK - 1]
    and     r13, ~(BLOCK - 1)
    mov     rdi, r13
    call    plat_alloc                  ; 2 MiB aligned from that size up
    test    rax, rax
    jz      .fail
    mov     rbx, rax
    lea     rax, [rbx + r13]
    mov     rcx, SHARED_VA
    cmp     rax, rcx
    ja      .fail
    xor     r14d, r14d
.unmap:
    lea     rdi, [rbx + r14]
    call    identity_pde
    test    rax, rax
    jz      .fail
    cmp     qword [rel g_sev], 0
    je      .gone
    mfence
    lea     rcx, [rdi + BLOCK]
.line:
    clflush [rdi]
    add     rdi, 64
    cmp     rdi, rcx
    jb      .line
    mfence
.gone:
    mov     qword [rax], 0
    add     r14, BLOCK
    cmp     r14, r13
    jb      .unmap
    call    flush
    cmp     qword [rel g_sev], 0
    jne     .asked
    mov     rdi, rbx
    mov     rsi, r13
    call    map_gpa
    test    rax, rax
    jnz     .refused
.asked:
    mov     rax, SHARED_VA - 1
    mov     [rel g_dma_low], rax
    xor     r14d, r14d
.map:
    lea     rdi, [rbx + r14]
    mov     rsi, SHARED_VA
    mov     edx, PDE_BITS
    call    shared_pde
    test    rax, rax
    jz      .fail
    add     r14, BLOCK
    cmp     r14, r13
    jb      .map
    call    flush
    mov     rax, SHARED_VA
    add     rbx, rax
    mov     rdi, rbx
    xor     esi, esi
    mov     rdx, r13
    call    k_memset
    lea     rcx, [rbx + r13]
    mov     [rel g_sh_end], rcx
    mov     rax, rbx
.cut:
    lea     rcx, [rax + r12]
    mov     [rel g_sh_cur], rcx
    jmp     .r
.refused:
    KPUTS   `tdx: the host did not share the memory asked for\n`
.fail:
    xor     eax, eax
.r: pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

flush:
    mov     rax, cr3
    mov     cr3, rax
    ret

; identity_pde(rdi = 2 MiB aligned address) -> rax = the address of the
; identity map's entry for it, or 0 unless that is one present 2 MiB page
identity_pde:
    mov     r8, PTE_ADDR
    mov     rax, [rel g_pml4]
    mov     ecx, 39
.l: mov     rdx, rdi
    shr     rdx, cl
    and     edx, 511
    lea     rsi, [rax + rdx * 8]
    mov     rax, [rsi]
    test    eax, 1
    jz      .no
    cmp     ecx, 21
    je      .pde
    test    eax, 0x80
    jnz     .no
    and     rax, r8
    sub     ecx, 9
    jmp     .l
.pde:
    test    eax, 0x80
    jz      .no
    mov     rax, rsi
    ret
.no:
    xor     eax, eax
    ret

; shared_pde(rdi = 2 MiB aligned address, rsi = SHARED_VA or MMIO_VA, edx = the
; entry's bits) -> rax = 1 once it is mapped at rsi + address, shared,
; no-execute; 0: no memory for a table
shared_pde:
    push    rbx
    push    r12
    push    r13
    lea     r12, [rsi + rdi]
    mov     r13d, edx
    or      r13, rdi
    mov     rbx, [rel g_pml4]
    mov     ecx, 39
.l: mov     rdx, r12
    shr     rdx, cl
    and     edx, 511
    lea     rbx, [rbx + rdx * 8]
    cmp     ecx, 21
    je      .pde
    mov     rax, [rbx]
    test    eax, 1
    jnz     .down
    push    rcx
    push    rcx
    mov     edi, 4096
    call    plat_alloc                  ; zeroed
    pop     rcx
    pop     rcx
    test    rax, rax
    jz      .r
    or      rax, 3
    mov     [rbx], rax
.down:
    mov     rbx, PTE_ADDR
    and     rbx, rax
    sub     ecx, 9
    jmp     .l
.pde:
    or      r13, [rel g_shared_pte]
    or      r13, [rel g_nx]
    mov     [rbx], r13
    mov     eax, 1
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; map_gpa(rdi = address, rsi = bytes) -> rax = 0 once the host has them as
; shared memory. The host may do a part and name the address to go on from:
; it has to lie further on each time, three times at the same place at most.
map_gpa:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    or      r12, [rel g_shared]
    lea     rbx, [r12 + rsi]            ; end
    mov     r14d, 3
.again:
    push    r12
    push    r14
    mov     r11d, VMC_MAP_GPA
    mov     r13, rbx
    sub     r13, r12
    xor     r14d, r14d
    xor     r15d, r15d
    call    vmcall
    pop     r14
    pop     r12
    test    r10, r10
    jz      .ok
    cmp     r10, VMC_RETRY
    jne     .no
    cmp     r11, r12
    jb      .no
    cmp     r11, rbx
    jae     .no
    test    r11d, 0xFFF
    jnz     .no
    cmp     r11, r12
    jne     .on
    dec     r14d
    jz      .no
    jmp     .again
.on:
    mov     r12, r11
    mov     r14d, 3
    jmp     .again
.no:
    mov     rax, -1
    jmp     .r
.ok:
    xor     eax, eax
.r: pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Measurements. tdx_extend(rdi = a SHA-256) -> rax = 0: RTMR3 extended with it
; and 16 zero bytes (the register takes 48; the TDX module hashes them in).
; Also before ExitBootServices.
; ----------------------------------------------------------------------------
tdx_extend:
    lea     rdx, [rel g_extend]
    movdqu  xmm0, [rdi]
    movdqu  xmm1, [rdi + 16]
    pxor    xmm2, xmm2
    movdqa  [rdx], xmm0
    movdqa  [rdx + 16], xmm1
    movdqa  [rdx + 32], xmm2
    mov     rcx, rdx
    mov     edx, 3
    mov     eax, TDG_EXTEND
    TDCALL
    ret

; ----------------------------------------------------------------------------
; The quote. The host's quoting enclave makes it from the TD report, which
; takes seconds: tdx_quote_start asks, tdx_quote_poll looks. One at a time.
;
; tdx_quote_start(rdi = 64 bytes of report data) -> rax = 0 asked, 1 the host
; still holds the last request, -1 failed
; ----------------------------------------------------------------------------
tdx_quote_start:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     rbx, [rel g_qb]
    test    rbx, rbx
    jnz     .have
    mov     edi, QB_SIZE
    call    tdx_share
    test    rax, rax
    jz      .fail
    mov     [rel g_qb], rax
    mov     rbx, rax
.have:
    cmp     qword [rel g_qb_out], 0     ; asked, and not seen to end
    je      .ask
    mov     eax, 1
    cmp     qword [rbx + QB_STATUS], -1
    je      .r
.ask:
    lea     rdi, [rel g_repdata]
    mov     rsi, r12
    mov     edx, 64
    call    k_memcpy
    lea     rcx, [rel g_report]
    lea     rdx, [rel g_repdata]
    xor     r8d, r8d
    mov     eax, TDG_REPORT
    TDCALL
    test    rax, rax
    jnz     .fail
    lea     rdi, [rbx + QB_DATA]
    lea     rsi, [rel g_report]
    mov     edx, REPORT_SIZE
    call    k_memcpy
    mov     qword [rbx], 1              ; version
    mov     qword [rbx + QB_STATUS], 0
    mov     dword [rbx + QB_IN], REPORT_SIZE
    mov     dword [rbx + QB_OUT], 0
    mfence
    mov     r11d, VMC_GET_QUOTE
    mov     r12, rbx
    and     r12, [rel g_dma_low]
    or      r12, [rel g_shared]
    mov     r13d, QB_SIZE
    xor     r14d, r14d
    xor     r15d, r15d
    call    vmcall
    test    r10, r10
    jnz     .fail
    mov     qword [rel g_qb_out], 1
    xor     eax, eax
    jmp     .r
.fail:
    mov     rax, -1
.r: pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; tdx_quote_poll() -> rax = 0 not yet, 1 there (g_tdx_quote, g_tdx_quote_len),
; -1 failed. The host's status and length are read once, the quote is copied
; once, and the copy has to be over the report data asked for: the host may
; answer with an old quote, or change the shared memory at any time.
tdx_quote_poll:
    mov     rsi, [rel g_qb]
    mov     rax, [rsi + QB_STATUS]
    cmp     rax, -1
    je      .later
    mov     ecx, [rsi + QB_OUT]
    test    rax, rax
    jnz     .ended
    test    ecx, ecx                    ; success with nothing in it: not started
    jz      .later
.ended:
    mov     qword [rel g_qb_out], 0
    test    rax, rax
    jnz     .fail
    cmp     ecx, QUOTE_MIN
    jb      .fail
    cmp     ecx, QB_SIZE - QB_DATA
    ja      .fail
    mov     [rel g_tdx_quote_len], rcx
    add     rsi, QB_DATA
    lea     rdi, [rel g_tdx_quote]
    rep     movsb
    cmp     word [rel g_tdx_quote], 4   ; version
    jne     .fail
    lea     rdi, [rel g_tdx_quote + QUOTE_RD]
    lea     rsi, [rel g_repdata]
    mov     ecx, 64
    repe    cmpsb
    jne     .fail
    mov     eax, 1
    ret
.later:
    xor     eax, eax
    ret
.fail:
    mov     rax, -1
    ret

; ----------------------------------------------------------------------------
; tdx_log_copy(): the firmware's event log (ACPI CCEL table) into memory of our
; own, up to the last whole event. After ExitBootServices, whose events the
; firmware still adds to RTMR1.
; ----------------------------------------------------------------------------
tdx_log_copy:
    push    rbx
    push    r12
    push    r13
    mov     edi, 'CCEL'
    call    acpi_find
    test    rax, rax
    jz      .none
    cmp     dword [rax + 4], 56
    jb      .none
    cmp     byte [rax + 36], 2          ; CC type: TDX
    jne     .none
    mov     r12, [rax + 40]             ; bytes
    mov     rbx, [rax + 48]             ; address
    cmp     r12, LOG_MAX
    ja      .none
    mov     rdi, rbx
    mov     rsi, r12
    call    tdx_fw_mem
    test    rax, rax
    jz      .where
    mov     rdi, rbx
    mov     rsi, r12
    call    log_len
    mov     r13, rax
    test    rax, rax
    jz      .none
    mov     rdi, r13
    call    plat_alloc
    test    rax, rax
    jz      .none
    mov     [rel g_tdx_log], rax
    mov     [rel g_tdx_log_len], r13
    mov     rdi, rax
    mov     rsi, rbx
    mov     rdx, r13
    call    k_memcpy
    KPUTS   "tdx: firmware event log: "
    mov     rdi, [rel g_tdx_log_events]
    call    kputu
    KPUTS   " events, "
    mov     rdi, r13
    call    kputu
    KPUTS   ` bytes\n`
    jmp     .r
.where:
    KPUTS   `tdx: the CCEL table points outside the firmware's memory: not read\n`
    jmp     .r
.none:
    KPUTS   `tdx: no firmware event log\n`
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; log_len(rdi = event log, rsi = bytes there) -> rax = bytes up to the end of
; the last whole event, 0 if it does not start as a crypto-agile log does;
; g_tdx_log_events. Unused room is 0xFF or 0.
log_len:
    push    rbx
    lea     rdx, [rdi + rsi]            ; end
    xor     eax, eax
    mov     [rel g_tdx_log_events], rax
    cmp     rsi, 32 + 28
    jb      .r
    cmp     dword [rdi + 4], 3          ; EV_NO_ACTION
    jne     .r
    mov     rcx, 'Spec ID '
    cmp     [rdi + 32], rcx
    jne     .r
    mov     ecx, [rdi + 28]
    lea     r8, [rdi + 32]
    add     r8, rcx
.ev:                                    ; r8: end of the last event
    cmp     r8, rdx
    ja      .r
    mov     rax, r8
    sub     rax, rdi
    inc     qword [rel g_tdx_log_events]
    mov     r9, rdx
    sub     r9, r8                      ; room left
    cmp     r9, 16
    jb      .r
    cmp     dword [r8], 4               ; register: MRTD, RTMR0..3
    ja      .r
    cmp     dword [r8 + 4], 0           ; no such event type
    je      .r
    mov     ecx, [r8 + 8]               ; digests
    lea     r10, [rcx - 1]
    cmp     r10d, 8
    jae     .r
    lea     r10, [r8 + 12]
.dig:
    lea     r11, [r10 + 2 + 64 + 4]     ; the largest digest and the data's size
    cmp     r11, rdx
    ja      .r
    movzx   ebx, word [r10]
    mov     r11d, 20
    cmp     ebx, 0x0004                 ; SHA-1
    je      .have
    mov     r11d, 32
    cmp     ebx, 0x000B                 ; SHA-256
    je      .have
    cmp     ebx, 0x0012                 ; SM3
    je      .have
    mov     r11d, 48
    cmp     ebx, 0x000C                 ; SHA-384
    je      .have
    mov     r11d, 64
    cmp     ebx, 0x000D                 ; SHA-512
    jne     .r
.have:
    lea     r10, [r10 + r11 + 2]
    dec     ecx
    jnz     .dig
    mov     ecx, [r10]
    lea     r8, [r10 + rcx + 4]
    jmp     .ev
.r: pop     rbx
    ret

; ----------------------------------------------------------------------------
; tdx_wake_cores(): the other cores (CPU_OFF records with stacks), one after
; the other through the firmware's mailbox [acpi]. A core comes in 64-bit mode
; on the firmware's page tables, so it starts in the page below 1 MiB and
; changes to the image's there.
; ----------------------------------------------------------------------------
tdx_wake_cores:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    cmp     qword [rel g_mmu_fw], 0     ; no page tables of the image's own to give them
    jne     .r
    call    mailbox
    test    rax, rax
    jz      .r
    mov     r12, rax
    mov     rbx, [rel g_tramp_page]
    mov     rdi, rbx
    lea     rsi, [rel stub]
    mov     edx, stub_end - stub
    call    k_memcpy
    mov     rax, [rel g_pml4]
    mov     [rbx + stub_pml4 - stub], rax
    mov     rax, [rel g_pml5]
    mov     [rbx + stub_pml5 - stub], rax
    lea     rax, [rel ap_tdx]
    mov     [rbx + stub_to - stub], rax
    mov     rdi, rbx
    lea     rsi, [rbx + 4096]
    mov     edx, 3                      ; PG_CODE
    call    pt_set
    mov     r13d, 1
.core:
    cmp     r13, [rel g_ncpus]
    jae     .r
    mov     r14, r13
    shl     r14, 7                      ; * CPU_SIZE
    lea     rax, [rel g_cpus]
    add     r14, rax
    inc     r13
    cmp     qword [r14 + CPU_STATE], CPU_OFF
    jne     .core
    mov     [rel g_ap_next], r14
    mov     r15, [rel g_cpus_up]
    mov     eax, [r14 + CPU_APIC_ID]
    mov     [r12 + 4], eax
    mov     [r12 + 8], rbx
    mfence
    mov     word [r12], 1               ; wake up
    call    plat_clock_ns
    lea     r14, [rax + CORE_WAIT_US * 1000]
.wait:                                  ; the firmware has taken it, the core is here
    cmp     word [r12], 0
    jne     .w
    cmp     [rel g_cpus_up], r15
    jne     .core
.w: pause
    call    plat_clock_ns
    cmp     rax, r14
    jb      .wait
    xor     eax, eax                    ; not waited for any longer
    xchg    [rel g_ap_next], rax
    cmp     word [r12], 0               ; a mailbox still full takes no more
    je      .core
.r: KPUTS   "cpu: other cores found in 5-level paging: "
    mov     rdi, [rel g_ap5]
    call    kputu
    KPUTS   `\n`
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; mailbox() -> rax = the wakeup mailbox of the MADT, or 0
mailbox:
    mov     edi, 'APIC'
    call    acpi_find
    test    rax, rax
    jz      .none
    mov     ecx, [rax + 4]
    lea     rdx, [rax + rcx]            ; end
    add     rax, 44
.e: lea     rcx, [rax + 16]
    cmp     rcx, rdx
    ja      .none
    movzx   ecx, byte [rax + 1]
    cmp     ecx, 2
    jb      .none
    cmp     byte [rax], 0x10            ; multiprocessor wakeup
    je      .it
    add     rax, rcx
    jmp     .e
.it:
    cmp     ecx, 16
    jb      .none
    mov     rdi, [rax + 8]
    test    edi, 0xFFF
    jnz     .where
    push    rdi
    mov     esi, 4096
    call    tdx_fw_mem
    pop     rdi
    test    rax, rax
    jz      .where
    mov     rax, rdi
    ret
.where:
    sub     rsp, 8
    KPUTS   `cpu: the wakeup mailbox lies outside the firmware's memory: not used\n`
    add     rsp, 8
    xor     eax, eax
    ret
.none:
    sub     rsp, 8
    KPUTS   `cpu: the firmware has no wakeup mailbox\n`
    add     rsp, 8
    xor     eax, eax
    ret

; ap_tdx: a woken core, on the image's page tables, no stack yet. Which record
; is its own is what the boot core set down for it: no core asks the host for
; its number.
ap_tdx:
    xor     r11d, r11d
    xchg    [rel g_ap_next], r11
    test    r11, r11
    jz      ap_entry64.lost
    lgdt    [rel g_gdt_ptr]
    lidt    [rel g_idt_ptr]
    mov     rax, cr4
    bt      rax, 12                     ; LA57
    jnc     .lvl4
    inc     qword [rel g_ap5]           ; (one core at a time)
.lvl4:
    mov     eax, 0x10
    mov     ds, ax
    mov     es, ax
    mov     ss, ax
    xor     eax, eax
    mov     fs, ax
    mov     gs, ax
    mov     rsp, [r11 + CPU_KSTACK]
    push    0x08
    lea     rax, [rel ap_entry64.mine]
    push    rax
    retfq                               ; reloads CS; r11 = the record (smp.asm)

section .rodata
align 8
mmio_ask:       dq mmio_rd32_at, mmio_rd32_ask, mmio_wr32_at, mmio_wr32_ask, mmio_wr16_at, mmio_wr16_ask, 0
align 16
stub:                                   ; copied to the page below 1 MiB
    cli
    cld
    mov     rcx, cr4                    ; in 4-level paging or 5-level (LA57), whatever
    bt      rcx, 12                     ; the boot core is in
    mov     rax, [rel stub_pml4]
    cmovc   rax, [rel stub_pml5]
    mov     cr3, rax
    jmp     [rel stub_to]
align 8
stub_pml4:      dq 0
stub_pml5:      dq 0
stub_to:        dq 0
stub_end:

section .data
align 8
g_dma_low:      dq -1                   ; what of an address a device is given

section .bss
alignb 1024
g_report:       resb REPORT_SIZE
alignb 64
g_repdata:      resb 64
g_extend:       resb 64
g_tdx:          resq 1                  ; 1: a TDX guest
g_shared:       resq 1                  ; the address bit that says shared
g_shared_pte:   resq 1                  ; the same in a page table entry
g_sh_cur:       resq 1                  ; what is left of the last shared block
g_sh_end:       resq 1
g_qb:           resq 1                  ; the quote request's buffer (shared)
g_qb_out:       resq 1                  ; 1: with the host
g_ap5:          resq 1                  ; other cores in 5-level paging
g_ap_next:      resq 1                  ; the record of the core being started
g_tdx_log:      resq 1
g_tdx_log_len:  resq 1
g_tdx_log_events: resq 1
g_tdx_quote_len: resq 1
g_tdx_quote:    resb QB_SIZE
