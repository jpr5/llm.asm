; ============================================================================
; tdx_sim.asm -- stand-ins for the TDX module, the host and Google's firmware,
; so that the confidential VM image's TDX paths (platform/tdx.asm) run under
; QEMU on any machine. Linked only into the test image (BM_TDXSIM, make
; test-baremetal-tdx-x86), where every TDCALL is a call of tdx_sim. NOT TDX:
; it shows that the image asks for the right things and stands what a hostile
; host may answer, not that a real TDX module agrees.
;
;   TDCALL        checked as the TDX module would, port I/O done for the image,
;                 memory "shared" only on paper: the image must have taken it
;                 out of its identity map first.
;   the quote     over COM2 with the test (server/internal/attest/verify/
;                 image_qemu_test.go), which signs with the test signer:
;                 image -> 0xFE + 48 bytes for each RTMR3 extend, 0xFF + the
;                 1024-byte TD report (between them what the firmware prints,
;                 which is text); test -> u32 length, u64 status, bytes.
;   the firmware  an event log and a wakeup mailbox in ACPI NVS memory, named by
;                 ACPI tables of its own (CCEL, a longer MADT), the other cores
;                 waiting at the mailbox.
;
; \LICENSES\SIM.LOG on the boot volume: u32 SF_* flags, u32 how many of the
; log's last bytes the firmware writes only at ExitBootServices, the log.
; ============================================================================

%include "bm.inc"

%define SF_LOG_ELSEWHERE 1              ; the CCEL table names the image's own memory
%define SF_MB_ELSEWHERE 2               ; the wakeup structure does
%define SF_LA57         4               ; the firmware runs in 5-level paging
%define SF_VE_MEMORY    8               ; the host takes a page away: #VE
%define SF_CORES_DEAF   16              ; no core takes the mailbox
%define SF_NO_SHARE     32              ; the host refuses to share memory
%define SF_VE_IO        64              ; a #VE for an instruction the image has none of
%define SF_VE_PRIVATE   128             ; the device register code meets a private page
%define SF_HIGH         256             ; the memory map goes to where shared memory is mapped

%define SHARED_BIT      (1 << 47)
%define SHARED_VA       (1 << 45)
%define COM2            0x2F8
%define AREA            0x40000
%define BS_ALLOC_PAGES  40
%define QUOTE_MAX       0x10000

extern g_tdx, g_efi_systab, g_rsdp, efi_slurp, efi_puts, identity_pde, kputs, plat_alloc_low
extern g_mmap_buf, g_mmap_size, g_mmap_desc_size, g_tramp_page, g_pml4, tramp_start, g_ncpus, clock_delay_us, k_memcpy, pt_set
extern _image_base

section .text
global tdx_sim, tdx_sim_efi, tdx_sim_acpi, tdx_sim_kernel, tdx_sim_park, tdx_sim_late
extern isr20, tdx_map_mmio, tdx_mmio_rd32, tdx_mmio_wr32, tdx_mmio_wr16, mmio_rd32_at, mmio_wr32_at, mmio_wr16_at

%macro  DIE 1                           ; the image did what the TDX module or the host refuses
    [section .rodata]
%%s:    db      10, "sim: FAULT: ", %1, 10, 0
    __SECT__
    lea     rdi, [rel %%s]
    jmp     die
%endmacro
die:
    movzx   eax, byte [rdi]             ; straight to COM1
    test    eax, eax
    jz      .h
    mov     edx, 0x3F8
    out     dx, al
    inc     rdi
    jmp     die
.h: mov     edx, 0x604                  ; q35: off
    mov     eax, 0x2000
    out     dx, ax
    cli
    hlt
    jmp     .h

; ----------------------------------------------------------------------------
; tdx_sim: TDCALL. eax = leaf. Keeps what the TDX module keeps.
; ----------------------------------------------------------------------------
tdx_sim:
    cmp     eax, 0
    je      vmcall
    cmp     eax, 1
    je      .info
    cmp     eax, 2
    je      .extend
    cmp     eax, 3
    je      .veinfo
    cmp     eax, 4
    je      .report
    DIE     "TDCALL leaf"
.info:
    mov     ecx, 48                     ; address bits
    mov     edx, 1 << 28                ; attributes: SEPT_VE_DISABLE
    xor     eax, eax
    ret
.extend:
    test    ecx, 63
    jnz     .bad
    cmp     rdx, 3
    jne     .bad
    push    rsi
    push    rcx
    mov     al, 0xFE
    call    com_put
    mov     rsi, [rsp]
    mov     ecx, 48
    call    com_send
    pop     rcx
    pop     rsi
    xor     eax, eax
    ret
.veinfo:
    mov     ecx, [rel s_ve_reason]
    mov     r10d, [rel s_ve_len]
    mov     r9, [rel s_ve_gpa]
    mov     dword [rel s_ve_reason], 0
    xor     eax, eax
    test    ecx, ecx
    jnz     .r
    mov     rax, 0xC0000B0A00000000     ; nothing pending
.r: ret
.report:
    test    ecx, 1023
    jnz     .bad
    test    edx, 63
    jnz     .bad
    test    r8, r8
    jnz     .bad
    push    rdi
    push    rsi
    push    rcx
    mov     rdi, rcx
    xor     eax, eax
    mov     ecx, 128
    rep     stosq
    mov     rdi, [rsp]
    mov     byte [rdi], 0x81
    add     rdi, 128
    mov     rsi, rdx
    mov     ecx, 64
    rep     movsb
    pop     rcx
    pop     rsi
    pop     rdi
    xor     eax, eax
    ret
.bad:
    DIE     "TDCALL operand"

vmcall:
    cmp     rcx, 0xFC00
    jne     .regs
    push    rbx
    push    rdx
    push    rsi
    push    rdi
    push    r8
    push    r9
    call    pump
    call    .do
    pop     r9
    pop     r8
    pop     rdi
    pop     rsi
    pop     rdx
    pop     rbx
    xor     eax, eax
    ret
.regs:
    DIE     "registers shown to the host"
.do:
    cmp     r11, 30
    je      .io
    cmp     r11, 12
    je      .hlt
    cmp     r11, 0x10001
    je      .map
    cmp     r11, 0x10002
    je      .quote
    cmp     r11, 48
    je      .mmio
    mov     r10, 1 << 63                ; invalid operand
    ret
.hlt:                                   ; r12 = interrupts masked, and nothing else to see
    cmp     r12, 1
    jne     .left
    or      r13, r14
    or      r13, r15
    jnz     .left
    xor     r10d, r10d
    ret
.left:
    DIE     "a register shown to the host that the request does not use"
.mmio:                                  ; r12 = bytes, r13 = write, r14 = address, r15 = value
    btr     r14, 47
    jnc     .mmiobad
    inc     dword [rel s_mmio]
    xor     r10d, r10d
    test    r13, r13
    jnz     .wr
    test    r15, r15
    jnz     .left
    jmp     .rd
.wr:
    cmp     r12, 4
    jne     .mw2
    mov     [r14], r15d
    ret
.mw2:
    cmp     r12, 2
    jne     .mmiobad
    mov     [r14], r15w
    ret
.rd:
    cmp     r12, 4
    jne     .mmiobad
    mov     r11d, [r14]
    ret
.mmiobad:
    DIE     "device register request"
.io:
    mov     edx, r14d
    mov     eax, r15d
    xor     r10d, r10d
    test    r13, r13
    jnz     .out
    test    r15, r15
    jnz     .left
    jmp     .in
.out:
    cmp     r12, 1
    jne     .o2
    cmp     r15, 0xFF
    ja      .wide
    out     dx, al
    ret
.o2:
    cmp     r12, 2
    jne     .o4
    cmp     r15, 0xFFFF
    ja      .wide
    out     dx, ax
    ret
.o4:
    out     dx, eax
    ret
.wide:
    DIE     "more than the port write's bytes shown to the host"
.in:
    mov     r11, 0x5555555500000000     ; what the host leaves above the value
    xor     eax, eax
    cmp     r12, 1
    jne     .i2
    in      al, dx
    or      eax, 0x7700
    or      r11, rax
    ret
.i2:
    cmp     r12, 2
    jne     .i4
    in      ax, dx
    or      eax, 0x770000
    or      r11, rax
    ret
.i4:
    in      eax, dx
    or      r11, rax
    ret

; MapGPA: r12 = address with the shared bit, r13 = bytes. Done in two parts,
; the second asked for twice.
.map:
    mov     rax, r14
    or      rax, r15
    jnz     .left
    test    dword [rel s_flags], SF_NO_SHARE
    jnz     .no
    mov     rax, r12
    or      rax, r13
    test    eax, 0xFFF
    jnz     .mapbad
    mov     rbx, r12
    btr     rbx, 47
    jnc     .mapbad
    test    r13, r13
    jz      .mapbad
    mov     rdi, rbx                    ; every block of it out of the identity map
    and     rdi, -0x200000
.priv:
    push    rdi
    call    identity_pde
    pop     rdi
    test    rax, rax
    jnz     .mapped
    add     rdi, 0x200000
    lea     rax, [rbx + r13]
    cmp     rdi, rax
    jb      .priv
    mov     eax, [rel s_map_step]
    inc     dword [rel s_map_step]
    cmp     eax, 1
    je      .same
    ja      .all
    mov     [rel s_shared], rbx         ; the first half
    mov     rax, r13
    shr     rax, 1
    and     rax, ~0xFFF
    lea     r11, [r12 + rax]
    lea     rax, [rbx + r13]
    mov     [rel s_shared_end], rax
    mov     [rel s_map_next], r11
    mov     r10d, 1
    ret
.same:
    cmp     r12, [rel s_map_next]
    jne     .mapbad
    mov     r11, r12
    mov     r10d, 1
    ret
.all:
    lea     rax, [rbx + r13]
    cmp     rax, [rel s_shared_end]
    jne     .mapbad
    mov     dword [rel s_map_step], 0
    xor     r10d, r10d
    ret
.no:
    mov     r10, 1 << 63
    ret
.mapbad:
    DIE     "MapGPA operand"
.mapped:
    DIE     "MapGPA of memory still mapped as private"

; GetQuote: r12 = address with the shared bit, r13 = bytes
.quote:
    mov     rax, r14
    or      rax, r15
    jnz     .left
    mov     rbx, r12
    btr     rbx, 47
    jnc     .qbad
    cmp     rbx, [rel s_shared]
    jb      .qbad
    lea     rax, [rbx + r13]
    cmp     rax, [rel s_shared_end]
    ja      .qbad
    cmp     dword [rel s_q_on], 0
    jne     .qbad                       ; one at a time
    mov     rax, SHARED_VA
    or      rbx, rax
    cmp     qword [rbx], 1
    jne     .qbad
    cmp     qword [rbx + 8], 0
    jne     .qbad
    cmp     dword [rbx + 16], 1024
    jne     .qbad
    cmp     byte [rbx + 24], 0x81
    jne     .qbad
    mov     [rel s_q_buf], rbx
    mov     [rel s_q_size], r13
    mov     qword [rel s_q_got], 0
    mov     dword [rel s_q_on], 1
    mov     qword [rbx + 8], -1         ; in flight
    mov     al, 0xFF
    call    com_put
    lea     rsi, [rbx + 24]
    mov     ecx, 1024
    call    com_send
    xor     r10d, r10d
    ret
.qbad:
    DIE     "GetQuote operand"

; pump(): what the test has sent; the answer into the shared buffer once it is
; whole. Called with every request, so it goes on while the image works.
pump:
    cmp     dword [rel s_q_on], 0
    je      .r
    mov     r8d, 20000
.l: mov     edx, COM2 + 5
    in      al, dx
    test    al, 1
    jnz     .get
    dec     r8d
    jz      .r
    cmp     qword [rel s_q_got], 0      ; nothing yet: not waited for
    je      .r
    pause
    jmp     .l
.get:
    mov     edx, COM2
    in      al, dx
    mov     rcx, [rel s_q_got]
    lea     rdi, [rel s_q_in]
    mov     [rdi + rcx], al
    inc     rcx
    mov     [rel s_q_got], rcx
    cmp     rcx, 12
    jb      .l
    mov     eax, [rdi]                  ; the length named; the bytes that come are
    mov     r9d, QUOTE_MAX              ; no more than there is room for
    cmp     eax, r9d
    cmova   eax, r9d
    mov     r9, [rel s_q_size]
    sub     r9, 24
    cmp     rax, r9
    cmova   rax, r9
    lea     r9, [rax + 12]
    cmp     rcx, r9
    jb      .l
    mov     rbx, [rel s_q_buf]
    lea     rsi, [rdi + 12]
    lea     rdi, [rbx + 24]
    mov     rcx, rax
    rep     movsb
    mov     eax, [rel s_q_in]
    mov     [rbx + 20], eax
    mov     rax, [rel s_q_in + 4]
    mov     [rbx + 8], rax
    mov     dword [rel s_q_on], 0
.r: ret

; com_put(al), com_send(rsi, ecx = bytes): COM2. Clobbers rax, rcx, rsi.
com_put:
    push    rdx
    mov     ah, al
    mov     edx, COM2 + 5
.w: in      al, dx
    test    al, 0x20
    jz      .w
    mov     al, ah
    mov     edx, COM2
    out     dx, al
    pop     rdx
    ret
com_send:
    lodsb
    call    com_put
    dec     ecx
    jnz     com_send
    ret

; ----------------------------------------------------------------------------
; The firmware, before ExitBootServices
; ----------------------------------------------------------------------------

; area(edi = UEFI memory type, esi = pages) -> rax, zeroed; below 4 GiB
area:
    push    rbx
    sub     rsp, 48
    mov     ebx, esi
    mov     eax, 0xFFFFFFFF
    mov     [rsp + 40], rax
    mov     ecx, 1                      ; AllocateMaxAddress
    mov     edx, edi
    mov     r8d, esi
    lea     r9, [rsp + 40]
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + 96]
    call    [rax + BS_ALLOC_PAGES]
    test    rax, rax
    js      .bad
    mov     rdi, [rsp + 40]
    mov     ecx, ebx
    shl     ecx, 9
    xor     eax, eax
    rep     stosq
    mov     rax, [rsp + 40]
    add     rsp, 48
    pop     rbx
    ret
.bad:
    DIE     "no memory for the firmware's areas"

; tdx_sim_efi(): the boot volume is open
tdx_sim_efi:
    push    rbx
    push    r12
    push    r13
    mov     qword [rel g_tdx], 1
    mov     edx, COM2 + 3               ; COM2: 115200 8N1, FIFOs
    mov     al, 0x80
    out     dx, al
    mov     edx, COM2
    mov     al, 1
    out     dx, al
    inc     edx
    xor     eax, eax
    out     dx, al
    mov     edx, COM2 + 3
    mov     al, 3
    out     dx, al
    mov     edx, COM2 + 2
    mov     al, 0xC7
    out     dx, al
    lea     rdi, [rel s_file]
    call    efi_slurp
    lea     rcx, [rax - 1]
    cmp     rcx, -3
    ja      .bad
    mov     rbx, rax
    lea     r12, [rdx - 8]              ; the log's bytes
    mov     eax, [rbx]
    mov     [rel s_flags], eax
    mov     edi, 10                     ; EfiACPIMemoryNVS
    mov     esi, AREA / 4096
    call    area
    mov     [rel s_log], rax
    mov     rdi, rax
    mov     ecx, AREA / 8
    mov     rax, -1
    rep     stosq
    mov     edi, 10
    mov     esi, 1
    call    area
    mov     [rel s_mb], rax
    mov     r13d, [rbx + 4]             ; bytes that come late
    sub     r12, r13
    lea     rsi, [rbx + 8]
    mov     rdi, [rel s_log]
    mov     rcx, r12
    rep     movsb
    mov     [rel s_late_to], rdi
    mov     [rel s_late], rsi
    mov     [rel s_late_n], r13
    pop     r13
    pop     r12
    pop     rbx
    ret
.bad:
    DIE     "no LICENSES/SIM.LOG"

; tdx_sim_acpi(): g_rsdp's tables again, with a CCEL table and a wakeup
; structure in the MADT
tdx_sim_acpi:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 8
    mov     edi, 9                      ; EfiACPIReclaimMemory
    mov     esi, 4
    call    area
    mov     rbx, rax                    ; +0 RSDP, +0x100 CCEL, +0x200 XSDT, +0x1000 MADT
    mov     rsi, [rel g_rsdp]
    mov     rdi, rbx
    mov     ecx, 36
    rep     movsb
    lea     rax, [rbx + 0x200]
    mov     [rbx + 24], rax
    mov     rsi, [rel g_rsdp]
    mov     rsi, [rsi + 24]
    mov     ecx, [rsi + 4]
    lea     r12, [rbx + 0x200]
    mov     rdi, r12
    rep     movsb                       ; rdi: the end of the entries
    lea     rax, [rbx + 0x100]          ; CCEL
    mov     dword [rax], 'CCEL'
    mov     dword [rax + 4], 56
    mov     byte [rax + 36], 2
    mov     qword [rax + 40], AREA
    mov     rcx, [rel s_log]
    test    dword [rel s_flags], SF_LOG_ELSEWHERE
    jz      .log
    lea     rcx, [rel _image_base]
.log:
    mov     [rax + 48], rcx
    mov     [rdi], rax
    add     dword [r12 + 4], 8
    lea     r13, [r12 + 36]
.e: cmp     r13, rdi
    jae     .done
    mov     rsi, [r13]
    cmp     dword [rsi], 'APIC'
    je      .madt
    add     r13, 8
    jmp     .e
.madt:
    lea     rdi, [rbx + 0x1000]
    mov     [r13], rdi
    mov     ecx, [rsi + 4]
    rep     movsb
    mov     dword [rdi], 0x0010 | (16 << 8) ; type 0x10, 16 bytes, version 0
    mov     dword [rdi + 4], 0
    mov     rax, [rel s_mb]
    test    dword [rel s_flags], SF_MB_ELSEWHERE
    jz      .mb
    lea     rax, [rel _image_base]
.mb:
    mov     [rdi + 8], rax
    add     dword [rbx + 0x1000 + 4], 16
.done:
    mov     [rel g_rsdp], rbx
    add     rsp, 8
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; After ExitBootServices
; ----------------------------------------------------------------------------

; tdx_sim_kernel(): the image has its descriptor tables and its free memory,
; not yet its page tables
tdx_sim_kernel:
    push    rbx
    push    rbp
    push    r12
    mov     rsi, [rel s_late]           ; the firmware's last events
    mov     rdi, [rel s_late_to]
    mov     rcx, [rel s_late_n]
    rep     movsb
    test    dword [rel s_flags], SF_HIGH
    jz      .low
    lea     rdi, [rel g_mmap_buf]       ; one more line at its end
    add     rdi, [rel g_mmap_size]
    mov     rax, [rel g_mmap_desc_size]
    add     [rel g_mmap_size], rax
    mov     qword [rdi], 11             ; EfiMemoryMappedIO
    mov     rax, SHARED_VA
    mov     [rdi + 8], rax
    mov     qword [rdi + 24], 0x800
.low:
    ; #VE as the CPU raises it, but for the instruction being done already
    mov     dword [rel s_ve_reason], 10 ; CPUID
    mov     eax, 0x40000000
    mov     ebx, eax
    mov     ecx, eax
    mov     edx, eax
    mov     r12, 0x1234567812345678
    mov     rbp, r12
    int     20
    or      eax, ebx
    or      eax, ecx
    or      eax, edx
    jnz     .ve
    cmp     rbp, r12
    jne     .ve
    mov     dword [rel s_ve_reason], 12 ; HLT, with something in the registers a request shows
    push    r13
    push    r14
    push    r15
    mov     r13, r12
    mov     r14, r12
    mov     r15, r12
    int     20
    cmp     r13, r12
    jne     .ve
    cmp     r14, r12
    jne     .ve
    cmp     r15, r12
    jne     .ve
    pop     r15
    pop     r14
    pop     r13
    cmp     rbp, r12
    jne     .ve
    KPUTS   `sim: #VE of CPUID and HLT ok\n`
    test    dword [rel s_flags], SF_VE_MEMORY
    jz      .io
    mov     dword [rel s_ve_reason], 48
    int     20
    jmp     .ve
.io:
    test    dword [rel s_flags], SF_VE_IO
    jz      .paging
    mov     dword [rel s_ve_reason], 30
    int     20
    jmp     .ve
.paging:
    test    dword [rel s_flags], SF_LA57
    jz      .r
    mov     edi, 4096
    call    plat_alloc_low
    mov     rcx, cr3
    or      rcx, 3
    mov     [rax], rcx
    mov     edi, eax                    ; 5-level: through 32-bit mode without paging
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
    KPUTS   `sim: 5-level paging\n`
.r: pop     r12
    pop     rbp
    pop     rbx
    ret
.ve:
    DIE     "#VE"

; tdx_sim_late(): the image has its page tables. Device registers, tried on the
; HPET's (the image does not use it in a TDX guest): touched, then with the #VE
; a register the host plays gives, which leads to a request.
%define HPET            0xFED00000
%macro  VE_AT 2                         ; the state at an instruction, then #VE there for an address
    mov     r10, rsp
    push    0x10
    push    r10
    pushfq
    push    0x08
    lea     r11, [rel %1]
    push    r11
    mov     dword [rel s_ve_reason], 48
    mov     r11, %2
    mov     [rel s_ve_gpa], r11
    jmp     isr20
%endmacro
tdx_sim_late:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     edi, HPET
    mov     esi, 4096
    call    tdx_map_mmio
    test    rax, rax
    jnz     .bad
    mov     edi, HPET + 4               ; its period
    call    tdx_mmio_rd32
    mov     ebx, eax
    mov     ecx, HPET + 4
    cmp     ebx, [rcx]
    jne     .bad
    test    ebx, ebx
    jz      .bad
    call    .ve_rd
    cmp     eax, ebx
    jne     .bad
    mov     r12d, HPET + 0x108          ; a comparator
    mov     rdi, r12
    mov     esi, 0x12345678
    call    tdx_mmio_wr32
    cmp     dword [r12], 0x12345678
    jne     .bad
    mov     rax, 0x1111222233334444
    mov     esi, 0x23456789
    call    .ve_wr
    cmp     dword [r12], 0x23456789
    jne     .bad
    mov     rcx, 0x1111222233334444     ; (a write keeps rax)
    cmp     rax, rcx
    jne     .bad
    cmp     dword [rel s_mmio], 2       ; two asked for, two touched
    jne     .bad
    mov     rdi, 1 << 45                ; a BAR past the room there is
    mov     esi, 4096
    call    tdx_map_mmio
    test    rax, rax
    jz      .bad
    KPUTS   `sim: device registers ok\n`
    test    dword [rel s_flags], SF_VE_PRIVATE
    jz      .r
    push    rax
    VE_AT   mmio_wr32_at, HPET          ; the same instruction, a private address: stops
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret
.bad:
    DIE     "device registers"
.ve_rd:
    mov     edi, HPET + 4
    VE_AT   mmio_rd32_at, SHARED_BIT | (HPET + 4)
.ve_wr:
    mov     rdi, r12
    push    rax
    VE_AT   mmio_wr32_at, SHARED_BIT | (HPET + 0x108)

; tdx_sim_park(): the other cores to the mailbox, by INIT and SIPI through the
; image's own start sequence (smp.asm)
tdx_sim_park:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, [rel g_tramp_page]
    mov     rdi, rbx
    lea     rsi, [rel tramp_start]
    mov     edx, 1024                   ; more than it is long
    call    k_memcpy
    mov     rax, [rel g_pml4]
    mov     [rbx + 0xFF0], eax
    lea     rax, [rel sim_core]
    mov     [rbx + 0xFF8], rax
    mov     dword [rbx + 0xFE8], 1 << 11
    mov     rdi, rbx
    lea     rsi, [rbx + 4096]
    mov     edx, 3
    call    pt_set
    mov     r12d, 0xFEE00000
    or      dword [r12 + LAPIC_SVR], 0x1FF
    mov     dword [r12 + LAPIC_ICR_LO], 0x000C4500 ; INIT, all but this one
    mov     edi, 10000
    call    clock_delay_us
    mov     eax, ebx
    shr     eax, 12
    or      eax, 0x000C4600
    mov     [r12 + LAPIC_ICR_LO], eax
    mov     r12, [rel g_ncpus]
    dec     r12
.w: pause
    cmp     [rel s_parked], r12
    jb      .w
    mov     rdi, rbx                    ; the page as the firmware left it
    lea     rsi, [rbx + 4096]
    mov     edx, 1
    call    pt_set
    mov     rdi, rbx
    mov     ecx, 512
    mov     rax, 0xCCCCCCCCCCCCCCCC
    rep     stosq
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

sim_core:
    lock inc qword [rel s_parked]
    mov     eax, 1
    cpuid
    shr     ebx, 24
    mov     rdi, [rel s_mb]
.w: pause
    test    dword [rel s_flags], SF_CORES_DEAF
    jnz     .w
    cmp     word [rdi], 1
    jne     .w
    cmp     [rdi + 4], ebx
    jne     .w
    mov     rax, [rdi + 8]
    mov     word [rdi], 0
    jmp     rax

section .rodata
s_file:         db "LICENSES\SIM.LOG", 0

section .bss
alignb 8
s_flags:        resq 1
s_log:          resq 1
s_mb:           resq 1
s_late:         resq 1
s_late_to:      resq 1
s_late_n:       resq 1
s_parked:       resq 1
s_shared:       resq 1
s_shared_end:   resq 1
s_map_next:     resq 1
s_map_step:     resq 1
s_ve_reason:    resd 1
s_ve_len:       resd 1
s_ve_gpa:       resq 1
s_mmio:         resd 1
s_q_on:         resq 1
s_q_buf:        resq 1
s_q_size:       resq 1
s_q_got:        resq 1
s_q_in:         resb QUOTE_MAX + 16
