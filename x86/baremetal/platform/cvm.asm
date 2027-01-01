; ============================================================================
; cvm.asm -- VMBus in an isolated Hyper-V guest: an Azure confidential VM
; (AMD SEV-SNP or Intel TDX) with a paravisor. Built only into the
; confidential VM image (make baremetal-image-x86-cvm, BM_CVM); release images
; do not have it.
;
; References: [linux] Documentation/virt/hyperv/coco.rst,
; arch/x86/hyperv/ivm.c (hv_ghcb_hypercall, hv_ghcb_msr_read/write,
; hv_ghcb_negotiate_protocol, hv_mark_gpa_visibility, hv_tdx_hypercall,
; hv_tdx_msr_read/write),
; arch/x86/kernel/cpu/mshyperv.c (SynIC registers with a paravisor),
; drivers/hv/hv.c, connection.c, channel.c; [ghcb] AMD's SEV-ES GHCB
; specification (MSR protocol, GHCB layout, VMGEXIT).
;
; What the guest sees (docs: the CVM experiments on Azure DC2as_v5):
;   CPUID 0x40000003 EBX bit 22 isolation; 0x4000000C EAX bit 0 paravisor,
;   EBX bits 3:0 isolation type (2 SNP, 3 TDX), bit 5 shared GPA boundary active,
;   bits 11:6 its bit number. vTOM = 1 << that.
;   The paravisor handles #VC, CPUID, its own emulated devices and ordinary
;   hypercalls through the hypercall page. VMBus is the host's, so:
;   - memory the host reads or writes (rings, netvsc buffers, monitor pages,
;     the SynIC message page) is made host-visible with
;     HvCallModifySparseGpaPageHostVisibility (rep hypercall 0xDB, through
;     the hypercall page) and reached at its GPA + vTOM, a second mapping
;     the image adds (cvm_alias). The host is given the GPA without vTOM
;     (GPADLs), except the monitor pages, which carry it. Where vTOM is no
;     address a 4-level page table can map, the mapping is at 1 << 46.
;   - the SynIC registers (SCONTROL .. SINT15, EOM included) are the
;     hypervisor's, reached through the GHCB page with an MSR exit; a SINT
;     is also written natively with the proxy bit (bit 20), as Linux does.
;   - HvPostMessage and HvSignalEvent go to the hypervisor through the GHCB
;     page (usage 1: a Hyper-V hypercall, its input copied into the page).
;   The GHCB page is the paravisor's: its GPA is in MSR 0xC0010130 with the
;   vTOM bit set, page aligned.
; On TDX the image is a guest of the paravisor inside the TD, so nothing of
; tdx.asm applies: the paravisor takes every #VE, and the TDX module sends each
; TDCALL to it but one, the request to the host (hv_tdcall). That one goes where
; the GHCB goes on SNP: SynIC registers as GHCI's MSR requests, HvPostMessage
; and HvSignalEvent as hypercalls in registers, the message in a page the host
; can read (g_cvm_post).
; No interrupt is taken, as in vmbus.asm. Only the boot core calls in here.
; ============================================================================

%include "bm.inc"

%define MSR_GHCB        0xC0010130
%define GHCB_SA_RAX     0x1F8
%define GHCB_SA_RCX     0x308
%define GHCB_SA_RDX     0x310
%define GHCB_EXIT_CODE  0x390
%define GHCB_EXIT_INFO1 0x398
%define GHCB_EXIT_INFO2 0x3A0
%define GHCB_VALID      0x3F0           ; bit n: the save area qword at n * 8
%define GHCB_PROTO      0xFFA           ; u16 protocol version
%define GHCB_USAGE      0xFFC           ; u32: 0 standard, 1 Hyper-V hypercall
%define HC_OUTGPA       0xFE8           ; [linux] union hv_ghcb .hypercall
%define HC_CONTROL      0xFF0           ; in: call code; out: u16 status
%define HC_MAX_INPUT    0xFE8
%define SVM_EXIT_MSR    0x7C
%define HVCALL_VISIBILITY 0xDB
%define VIS_MAX         510             ; GPAs per call: (4096 - 16) / 8
%define CVM_SNP         2               ; isolation types
%define CVM_TDX         3
%define HV_FAST         1 << 16
%define TDX_RDMSR       31              ; GHCI's sub-functions
%define TDX_WRMSR       32
%define ALIAS_TOP       46              ; the highest slot of the shared mapping
%if (1 << ALIAS_TOP) != MMIO_VA
%error the shared mapping has no part of the address space of its own (bm.inc)
%endif

; VMGEXIT: rep vmmcall
%macro  VMGEXIT 0
    db      0xF3, 0x0F, 0x01, 0xD9
%endmacro

extern plat_alloc, k_memset, k_memcpy, kputs, kputx, kputu, hv_hvc, hv_tdcall
extern g_pml4, g_map_top, g_nx, g_mmap_buf, g_mmap_size, g_mmap_desc_size

section .text
global cvm_detect, cvm_init, cvm_msr, cvm_hvcall, cvm_share, cvm_alias
global g_cvm_on, g_cvm_vtom, g_cvm_low, g_cvm_iso, g_cvm_cfg, g_cvm_tdx

; cvm_detect(): what the paravisor or the host says of the isolation: g_cvm_iso,
; g_cvm_cfg, and g_cvm_tdx = 1 for Intel TDX with a paravisor. Called first of
; all (efi.asm). Nothing here is trusted: a host that lies about it gets an image
; that stops, or one without evidence.
cvm_detect:
    push    rbx
    mov     eax, 1
    cpuid
    bt      ecx, 31                     ; a hypervisor
    jnc     .r
    mov     eax, 0x40000000
    cpuid
    cmp     eax, 0x4000000C
    jb      .r
    cmp     ebx, 'Micr'
    jne     .r
    cmp     ecx, 'osof'
    jne     .r
    cmp     edx, 't Hv'
    jne     .r
    mov     eax, 0x40000003
    cpuid
    bt      ebx, 22                     ; HV_ISOLATION
    jnc     .r
    mov     eax, 0x4000000C
    cpuid
    mov     [rel g_cvm_cfg], eax
    mov     [rel g_cvm_cfg + 4], ebx
    mov     qword [rel g_cvm_iso], 1
    and     ebx, 0xF
    cmp     ebx, CVM_TDX
    jne     .r
    and     eax, 1
    mov     [rel g_cvm_tdx], rax
.r: pop     rbx
    ret

; ----------------------------------------------------------------------------
; cvm_init() -> rax = 1 isolated and ready (g_cvm_on), 0 not an isolated
; guest (nothing changed, nothing printed), -1 isolated but not usable.
; Called by vmbus_init on Hyper-V, before anything touches the SynIC.
; ----------------------------------------------------------------------------
cvm_init:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    xor     r15d, r15d
    cmp     qword [rel g_cvm_iso], 0
    je      .ret
    mov     r12d, [rel g_cvm_cfg]
    mov     r13d, [rel g_cvm_cfg + 4]
    mov     r15, -1
    KPUTS   "cvm: isolation type "
    mov     edi, r13d
    and     edi, 0xF
    call    kputu
    KPUTS   ", paravisor "
    mov     edi, r12d
    and     edi, 1
    call    kputu
    mov     eax, r13d
    and     eax, 0xF
    cmp     eax, CVM_SNP
    je      .kind
    cmp     eax, CVM_TDX
    jne     .unsup
.kind:
    test    r12d, 1
    jz      .unsup
    bt      r13d, 5
    jnc     .unsup
    mov     ecx, r13d
    shr     ecx, 6
    and     ecx, 0x3F
    cmp     ecx, 39                     ; an own PML4 slot
    jb      .unsup
    cmp     ecx, 51                     ; a page table entry's highest
    ja      .unsup
    mov     eax, 1
    shl     rax, cl
    mov     [rel g_cvm_vtom], rax
    mov     r14, 1 << ALIAS_TOP         ; below the non-canonical half
    cmp     rax, r14                    ; (4-level paging)
    cmovb   r14, rax
    mov     [rel g_cvm_va], r14
    KPUTS   ", vTOM 0x"
    mov     rdi, [rel g_cvm_vtom]
    call    kputx

    ; the shared alias: a PDPT in its PML4 slot; page directories
    ; for the identity map's extent now, more as cvm_alias needs them
    mov     rax, r14
    shr     rax, 39
    mov     rcx, [rel g_pml4]
    test    qword [rcx + rax * 8], 1
    jnz     .nomap
    mov     edi, 4096
    call    plat_alloc
    test    rax, rax
    jz      .nomap
    mov     rbx, rax
    mov     rdi, rbx
    xor     esi, esi
    mov     edx, 4096
    call    k_memset
    mov     [rel g_cvm_pdpt], rbx
    mov     rax, r14
    shr     rax, 39
    mov     rcx, [rel g_pml4]
    lea     rdx, [rbx + 3]              ; present, writable
    mov     [rcx + rax * 8], rdx
    mov     rdi, [rel g_map_top]
    dec     rdi
    call    cvm_slot                    ; every slot up to the map's top
    test    rax, rax
    jz      .nomap
    mov     rax, cr3
    mov     cr3, rax
    mov     rax, r14
    dec     rax
    mov     [rel g_cvm_low], rax

    cmp     qword [rel g_cvm_tdx], 0
    jne     .ready

    ; the GHCB page, and the protocol version: SEV_INFO through the MSR
    ; protocol, then the page's GPA back in the MSR
    mov     ecx, MSR_GHCB
    rdmsr
    shl     rdx, 32
    or      rax, rdx
    mov     r13, rax
    KPUTS   ", GHCB 0x"
    mov     rdi, r13
    call    kputx
    test    r13d, 0xFFF
    jnz     .noghcb
    mov     rdi, r13
    and     rdi, [rel g_cvm_low]
    jz      .noghcb
    call    cvm_alias
    test    rax, rax
    jz      .noghcb
    mov     [rel g_cvm_ghcb], rax
    mov     rdi, r13                    ; where the memory map has it
    and     rdi, [rel g_cvm_low]
    call    cvm_mmap_type
    KPUTS   " (memory type "
    mov     rdi, rax
    call    kputu
    KPUTS   ")"
    mov     ecx, MSR_GHCB
    mov     eax, 0x002                  ; SEV_INFO request
    xor     edx, edx
    wrmsr
    VMGEXIT
    mov     ecx, MSR_GHCB
    rdmsr
    shl     rdx, 32
    or      rax, rdx
    mov     r14, rax
    mov     ecx, MSR_GHCB
    mov     rax, r13
    mov     rdx, r13
    shr     rdx, 32
    wrmsr
    KPUTS   ", SEV_INFO 0x"
    mov     rdi, r14
    call    kputx
    mov     eax, r14d
    and     eax, 0xFFF
    cmp     eax, 0x001                  ; SEV_INFO response
    jne     .noproto
    mov     rax, r14
    shr     rax, 48                     ; highest version the host speaks
    mov     rcx, r14
    shr     rcx, 32
    and     ecx, 0xFFFF                 ; lowest
    test    rax, rax
    jz      .noproto
    cmp     ecx, 2
    ja      .noproto
    cmp     rax, 2
    jbe     .v
    mov     eax, 2
.v: mov     [rel g_cvm_ver], rax
    KPUTS   ", GHCB protocol "
    mov     rdi, [rel g_cvm_ver]
    call    kputu
.ready:
    mov     edi, 4096                   ; input page of the visibility call
    call    plat_alloc
    test    rax, rax
    jz      .nomap
    mov     [rel g_cvm_in], rax
    mov     qword [rel g_cvm_on], 1
    mov     r15d, 1
    KPUTS   `\n`
    jmp     .ret
.unsup:
    KPUTS   `: not an SNP or TDX guest with a paravisor and vTOM this image runs on\n`
    jmp     .ret
.nomap:
    KPUTS   `: no memory or PML4 slot for the shared mapping\n`
    jmp     .ret
.noghcb:
    KPUTS   `: no usable GHCB page\n`
    jmp     .ret
.noproto:
    KPUTS   `: no GHCB protocol version in common\n`
.ret:
    mov     rax, r15
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; cvm_mmap_type(rdi = GPA) -> rax = the UEFI memory type of the range that
; holds it, or 99 if the map has none (plat_alloc hands out type 7 only)
cvm_mmap_type:
    lea     rsi, [rel g_mmap_buf]
    mov     r8, [rel g_mmap_size]
    add     r8, rsi
    mov     r9, [rel g_mmap_desc_size]
    mov     eax, 99
    test    r9, r9
    jz      .r
.d: lea     rcx, [rsi + r9]
    cmp     rcx, r8
    ja      .r
    mov     rcx, [rsi + 8]              ; start
    cmp     rdi, rcx
    jb      .n
    mov     rdx, [rsi + 24]
    shl     rdx, 12
    add     rcx, rdx
    cmp     rdi, rcx
    jae     .n
    mov     eax, [rsi]
    ret
.n: add     rsi, r9
    jmp     .d
.r: ret

; cvm_slot(rdi = highest GPA wanted) -> rax = 1 when every 1 GiB slot of the
; shared alias up to it has a page directory of 2 MiB pages (write-back,
; no-execute, address = vTOM + GPA), 0 if a GPA is past 512 GiB or there was
; no memory. The caller flushes the TLB.
cvm_slot:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    shr     r12, 30                     ; last slot
    cmp     r12, 512
    jae     .fail
    xor     ebx, ebx
.s: cmp     rbx, r12
    ja      .ok
    mov     rax, [rel g_cvm_pdpt]
    test    qword [rax + rbx * 8], 1
    jnz     .n
    mov     edi, 4096
    call    plat_alloc
    test    rax, rax
    jz      .fail
    mov     r13, rax
    mov     rdx, rbx
    shl     rdx, 30
    or      rdx, [rel g_cvm_vtom]
    or      rdx, 0x83                   ; present, writable, 2 MiB
    or      rdx, [rel g_nx]
    xor     ecx, ecx
.e: mov     [r13 + rcx * 8], rdx
    add     rdx, 0x200000
    inc     ecx
    cmp     ecx, 512
    jb      .e
    mov     rax, [rel g_cvm_pdpt]
    lea     rdx, [r13 + 3]
    mov     [rax + rbx * 8], rdx
.n: inc     rbx
    jmp     .s
.ok:
    mov     eax, 1
    jmp     .r
.fail:
    xor     eax, eax
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; cvm_alias(rdi = GPA below vTOM) -> rax = the address that reaches it
; host-visible (g_cvm_va + GPA, mapped to vTOM + GPA), or 0
cvm_alias:
    push    rbx
    mov     rbx, rdi
    call    cvm_slot
    test    rax, rax
    jz      .r
    mov     rax, cr3
    mov     cr3, rax
    mov     rax, rbx
    or      rax, [rel g_cvm_va]
.r: pop     rbx
    ret

; ----------------------------------------------------------------------------
; cvm_msr(edi = MSR, rsi = value, edx = 1 write / 0 read) -> rax = the
; value read (0 after a write or a failed exit). [linux] hv_ghcb_msr_write,
; hv_ghcb_hv_call: rcx (and rax, rdx for a write) in the save area,
; sw_exit_code SVM_EXIT_MSR, sw_exit_info_1 = write, VMGEXIT; a non-zero
; low half of sw_exit_info_1 is an error. On TDX [linux] hv_tdx_msr_read and
; hv_tdx_msr_write: the MSR in r12, the value in r13, a value read in r11.
; ----------------------------------------------------------------------------
cvm_msr:
    cmp     qword [rel g_cvm_tdx], 0
    jne     .tdx
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12d, edi
    mov     r13, rsi
    mov     r14d, edx
    mov     rbx, [rel g_cvm_ghcb]
    mov     rdi, rbx
    xor     esi, esi
    mov     edx, 4096
    call    k_memset
    mov     [rbx + GHCB_SA_RCX], r12
    mov     qword [rbx + GHCB_EXIT_CODE], SVM_EXIT_MSR
    mov     [rbx + GHCB_EXIT_INFO1], r14
    mov     qword [rbx + GHCB_EXIT_INFO2], 0
    mov     rax, (1 << 33) | (1 << 50) | (1 << 51) | (1 << 52)  ; rcx, exit code, infos
    test    r14d, r14d
    jz      .v
    mov     ecx, r13d
    mov     [rbx + GHCB_SA_RAX], rcx
    mov     rcx, r13
    shr     rcx, 32
    mov     [rbx + GHCB_SA_RDX], rcx
    bts     rax, 34                     ; rdx
    mov     rcx, 1 << 63                ; rax
    mov     [rbx + GHCB_VALID], rcx
.v: mov     [rbx + GHCB_VALID + 8], rax
    mov     rax, [rel g_cvm_ver]
    mov     [rbx + GHCB_PROTO], ax
    mov     dword [rbx + GHCB_USAGE], 0
    VMGEXIT
    mov     eax, [rbx + GHCB_EXIT_INFO1]
    test    eax, eax
    jnz     .err
    xor     eax, eax
    test    r14d, r14d
    jnz     .r
    mov     eax, [rbx + GHCB_SA_RAX]
    mov     edx, [rbx + GHCB_SA_RDX]
    shl     rdx, 32
    or      rax, rdx
    jmp     .r
.err:
    inc     qword [rel g_cvm_err]
    cmp     qword [rel g_cvm_err], 8    ; the first few only
    ja      .z
    KPUTS   "cvm: the hypervisor refused MSR 0x"
    mov     edi, r12d
    call    kputx
    KPUTS   `\n`
.z: xor     eax, eax
.r: add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.tdx:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12d, edi
    mov     r14d, edx
    mov     r8d, edi
    xor     r9d, r9d
    mov     eax, TDX_WRMSR
    mov     ecx, TDX_RDMSR
    test    edx, edx
    cmovnz  r9, rsi
    cmovz   eax, ecx
    mov     esi, eax
    xor     edi, edi                    ; a request of GHCI's
    xor     edx, edx
    xor     ecx, ecx
    call    hv_tdcall
    test    rax, rax
    jnz     .err
    test    r14d, r14d
    jnz     .r                          ; (rax is 0)
    mov     rax, rdx
    jmp     .r

; ----------------------------------------------------------------------------
; cvm_hvcall(edi = call code, rsi = input, rdx = its bytes) -> rax = the
; hypervisor status (16 bits). [linux] hv_ghcb_hypercall: the page zeroed,
; the protocol version, usage 1, call code in hypercallinput, input from offset 0, no
; output page; VMGEXIT; status in hypercalloutput.callstatus. On TDX [linux]
; hv_tdx_hypercall: an input of 8 bytes in a register (a fast call), a longer
; one in g_cvm_post, whose GPA is given without vTOM; the status in r11.
; ----------------------------------------------------------------------------
cvm_hvcall:
    cmp     qword [rel g_cvm_tdx], 0
    jne     .tdx
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12d, edi
    mov     r13, rsi
    mov     r14, rdx
    cmp     r14, HC_MAX_INPUT
    jbe     .sz
    mov     r14d, HC_MAX_INPUT
.sz:
    mov     rbx, [rel g_cvm_ghcb]
    mov     rdi, rbx
    xor     esi, esi
    mov     edx, 4096
    call    k_memset
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, r14
    call    k_memcpy
    mov     qword [rbx + HC_OUTGPA], 0
    mov     [rbx + HC_CONTROL], r12
    mov     rax, [rel g_cvm_ver]
    mov     [rbx + GHCB_PROTO], ax
    mov     dword [rbx + GHCB_USAGE], 1
    VMGEXIT
    movzx   eax, word [rbx + HC_CONTROL]
    mov     dword [rbx + GHCB_USAGE], 0xFFFFFFFF
    mov     qword [rbx + GHCB_VALID], 0
    mov     qword [rbx + GHCB_VALID + 8], 0
.r: add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.tdx:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12d, edi
    mov     r13, rsi
    mov     r14, rdx
    cmp     r14, 8
    jne     .page
    mov     rdx, [r13]
    or      r12d, HV_FAST
    jmp     .go
.page:
    mov     eax, 0xFFFF                 ; no status of the hypervisor's
    cmp     r14, 4096
    ja      .r
    mov     rbx, [rel g_cvm_post]
    test    rbx, rbx
    jnz     .have
    mov     edi, 4096                   ; (the visibility call needs the
    call    cvm_share                   ; hypercall page, up after cvm_init)
    mov     rbx, rax
    test    rax, rax
    mov     eax, 0xFFFF
    jz      .r
    mov     [rel g_cvm_post], rbx
.have:
    mov     rdi, rbx
    xor     esi, esi
    mov     edx, 4096
    call    k_memset
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, r14
    call    k_memcpy
    mov     rdx, rbx
    and     rdx, [rel g_cvm_low]
.go:
    mov     edi, r12d
    xor     esi, esi
    xor     ecx, ecx
    xor     r8d, r8d
    xor     r9d, r9d
    call    hv_tdcall
    movzx   eax, dx
    jmp     .r

; ----------------------------------------------------------------------------
; cvm_share(rdi = bytes) -> rax = the shared alias of new memory the host
; can read and write, zeroed, or 0. The pages are taken from plat_alloc,
; made host-visible ([linux] hv_mark_gpa_visibility: {u64 partition id
; self, u32 host_visibility 3 (read/write), u32 0, u64 gpa_page_list[]}
; through the hypercall page as a rep call: count in bits 32-43 of the
; control word, the start index in bits 48-59, completed reps in bits 32-43
; of the result), and are never touched below vTOM again.
; ----------------------------------------------------------------------------
cvm_share:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    lea     r12, [rdi + 0xFFF]
    and     r12, ~0xFFF
    mov     rdi, r12
    call    plat_alloc
    test    rax, rax
    jz      .fail
    mov     rbx, rax
    lea     rdi, [rbx + r12 - 1]
    call    cvm_slot
    test    rax, rax
    jz      .fail
    mov     rax, cr3
    mov     cr3, rax
    mov     r13, r12
    shr     r13, 12                     ; pages
    xor     r14d, r14d                  ; made visible so far
.chunk:
    cmp     r14, r13
    jae     .done
    mov     r15, r13
    sub     r15, r14
    cmp     r15, VIS_MAX
    jbe     .c
    mov     r15d, VIS_MAX
.c: mov     rdi, [rel g_cvm_in]
    mov     qword [rdi], -1             ; HV_PARTITION_ID_SELF
    mov     qword [rdi + 8], 3          ; read/write
    mov     rdx, rbx
    shr     rdx, 12
    add     rdx, r14
    xor     ecx, ecx
.pl:
    lea     rax, [rdx + rcx]
    mov     [rdi + 16 + rcx * 8], rax
    inc     rcx
    cmp     rcx, r15
    jb      .pl
    xor     ebp, ebp                    ; reps completed
.rep:
    mov     rdi, r15
    shl     rdi, 32
    mov     rax, rbp
    shl     rax, 48
    or      rdi, rax
    or      rdi, HVCALL_VISIBILITY
    mov     rsi, [rel g_cvm_in]
    xor     edx, edx
    call    hv_hvc
    test    ax, ax
    jnz     .hverr
    mov     rbp, rax
    shr     rbp, 32
    and     ebp, 0xFFF
    cmp     rbp, r15
    jb      .rep
    add     r14, r15
    jmp     .chunk
.done:
    or      rbx, [rel g_cvm_va]
    mov     rdi, rbx
    xor     esi, esi
    mov     rdx, r12
    call    k_memset
    mov     rax, rbx
    jmp     .r
.hverr:
    movzx   ebx, ax
    KPUTS   "cvm: the host visibility call failed, status 0x"
    mov     edi, ebx
    call    kputx
    KPUTS   `\n`
.fail:
    xor     eax, eax
.r: add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .data
align 8
g_cvm_low:      dq -1                   ; GPA mask: g_cvm_va - 1 when isolated

section .bss
alignb 8
g_cvm_on:       resq 1                  ; 1: isolated, the paths here in use
g_cvm_iso:      resq 1                  ; cvm_detect: an isolated Hyper-V guest,
g_cvm_cfg:      resd 2                  ; CPUID 0x4000000C's EAX and EBX,
g_cvm_tdx:      resq 1                  ; Intel TDX with a paravisor
g_cvm_vtom:     resq 1
g_cvm_va:       resq 1                  ; the shared alias: vTOM, or below it
g_cvm_post:     resq 1                  ; TDX: the page of HvPostMessage's input
g_cvm_ghcb:     resq 1                  ; the GHCB page at its shared alias
g_cvm_ver:      resq 1                  ; GHCB protocol version
g_cvm_pdpt:     resq 1                  ; PDPT of the shared alias
g_cvm_in:       resq 1                  ; input page of the visibility call
g_cvm_err:      resq 1
