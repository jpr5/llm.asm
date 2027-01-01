; ============================================================================
; acpi.asm -- find ACPI tables through the RSDP that UEFI handed over
; (efi.asm stores it in g_rsdp). The XSDT is used when the RSDP has one
; (revision 2 and up), otherwise the RSDT. ACPI tables live in ACPI reclaim
; or NVS memory, which the allocator never hands out. Here too: whether an
; address is a device's, by the firmware's memory map (fw_device).
; ============================================================================

%include "bm.inc"

section .text
global acpi_find, acpi_google, fw_device, fw_regs, g_rsdp
extern g_mmap_buf, g_mmap_size, g_mmap_desc_size
%ifdef BM_CVM
extern g_tdx, g_sev, g_cvm_iso
%endif

; acpi_find(edi = signature, 4 ASCII bytes little-endian) -> rax = table or 0.
; A table without all the fields that every caller reads (acpi_least) is none, and the next of that name is taken;
; whoever reads further looks at its length.
; Clobbers rcx, rdx, rsi, r8.
acpi_find:
%ifdef BM_CVM
    mov     rax, [rel g_tdx]            ; a confidential VM: the tables may be the host's
    or      rax, [rel g_sev]            ; word, and these name addresses to read and write.
    or      rax, [rel g_cvm_iso]
    jz      .any                        ; (Azure has no MCFG and no HPET, and its SPCR says COM1)
    cmp     edi, 'MCFG'
    je      .none
    cmp     edi, 'HPET'
    je      .none
    cmp     edi, 'SPCR'
    je      .none
.any:
%endif
    mov     rsi, [rel g_rsdp]
    test    rsi, rsi
    jz      .none
    cmp     byte [rsi + 15], 2          ; revision
    jb      .rsdt
    mov     rsi, [rsi + 24]             ; XsdtAddress
    test    rsi, rsi
    jz      .rsdt_again
    mov     r8d, 8
    jmp     .scan
.rsdt_again:
    mov     rsi, [rel g_rsdp]
.rsdt:
    mov     esi, [rsi + 16]             ; RsdtAddress
    test    rsi, rsi
    jz      .none
    mov     r8d, 4
.scan:
    mov     ecx, [rsi + 4]              ; table length
    lea     rdx, [rsi + rcx]            ; end
    add     rsi, 36                     ; first entry
.next:
    lea     rcx, [rsi + r8]
    cmp     rcx, rdx
    ja      .none
    cmp     r8d, 8
    jne     .p32
    mov     rax, [rsi]
    jmp     .have
.p32:
    mov     eax, [rsi]
.have:
    mov     rsi, rcx
    test    rax, rax
    jz      .next
    cmp     [rax], edi
    jne     .next
    lea     rcx, [rel acpi_least]
    push    rdx
.least:
    mov     edx, [rcx + 4]
    cmp     [rcx], edi
    je      .long
    cmp     dword [rcx], 0
    je      .long
    add     rcx, 8
    jmp     .least
.long:
    cmp     [rax + 4], edx
    pop     rdx
    jb      .next
    ret
.none:
    xor     eax, eax
    ret

section .rodata
align 4
acpi_least:                             ; signature, bytes
    dd      'FACP', 116                 ; (the first version's)
    dd      'APIC', 44
    dd      'MCFG', 60
    dd      'HPET', 56
    dd      'SPCR', 52
    dd      'TPM2', 52
    dd      'CCEL', 56
    dd      0, 36
section .text

; acpi_google() -> rax = 1 on a Google Cloud machine (OEM id "Google" in the
; FADT), else 0. Clobbers as acpi_find, and edi.
acpi_google:
    mov     edi, 'FACP'
    call    acpi_find
    test    rax, rax
    jz      .r
    cmp     dword [rax + 10], 'Goog'
    jne     .no
    cmp     word [rax + 14], 'le'
    jne     .no
    mov     eax, 1
.r: ret
.no:
    xor     eax, eax
    ret

; fw_device(rdi = address, rsi = bytes) -> rax = 1 if registers may be there: the
; firmware's memory map says nothing of these addresses, or that they are
; devices or reserved. 0 for memory of any kind (free, the firmware's, this
; image's): an address that LLM.CFG or a table names as a device's is not
; touched there. Clobbers rdx, rsi, r8-r11.
fw_device:
    add     rsi, rdi                    ; end
    jc      .no
    lea     rdx, [rel g_mmap_buf]
    mov     r8, [rel g_mmap_size]
    add     r8, rdx
    mov     r9, [rel g_mmap_desc_size]
    test    r9, r9
    jz      .no
.d: lea     r10, [rdx + r9]
    cmp     r10, r8
    ja      .yes
    mov     eax, [rdx]
    test    eax, eax                    ; EfiReservedMemoryType
    jz      .n
    sub     eax, 11                     ; EfiMemoryMappedIO, EfiMemoryMappedIOPortSpace
    cmp     eax, 1
    jbe     .n
    mov     r11, [rdx + 8]              ; start
    mov     rax, [rdx + 24]
    shl     rax, 12
    add     rax, r11                    ; end
    cmp     rdi, rax
    jae     .n
    cmp     rsi, r11
    ja      .no
.n: mov     rdx, r10
    jmp     .d
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; fw_regs(rdi = address, rsi = bytes) -> rax = 1 if a device or a table may have them there: no address goes past the last
; one, and none is in memory that is the image's or that it could get (loader and boot services, free, the firmware's
; runtime and tables).  Unlike fw_device it lets ACPI NVS pass, where some machines have a TPM's page, and kinds that
; only the machine's maker knows.  For what a PCI register, a table or a device names (plat_map_mmio).  Clobbers as fw_device
%define OURS    ((1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 9) | (1 << 14))
fw_regs:
    add     rsi, rdi                    ; end
    jc      .no
    lea     rdx, [rel g_mmap_buf]
    mov     r8, [rel g_mmap_size]
    add     r8, rdx
    mov     r9, [rel g_mmap_desc_size]
    test    r9, r9
    jz      .no
.d: lea     r10, [rdx + r9]
    cmp     r10, r8
    ja      .yes
    mov     eax, [rdx]
    cmp     eax, 14
    ja      .n
    mov     r11d, OURS
    bt      r11d, eax
    jnc     .n
    mov     r11, [rdx + 8]              ; start
    mov     rax, [rdx + 24]
    shl     rax, 12
    add     rax, r11                    ; end
    cmp     rdi, rax
    jae     .n
    cmp     rsi, r11
    ja      .no
.n: mov     rdx, r10
    jmp     .d
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

section .bss
alignb 8
g_rsdp: resq    1
