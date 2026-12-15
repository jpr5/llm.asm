; ============================================================================
; pci_assign.asm -- memory BARs the firmware left unassigned, placed inside
; the parent bridge's windows: a PCI module of the platform for any driver
; whose device comes up that way.
;
; Some firmware programs the bridges' windows but gives the endpoints behind
; them no addresses, leaving that to an OS. EC2's g6 and g6e (NVIDIA L4,
; L40S) are such machines: UEFI enumerates only the legacy bus 0, while under
; the MCFG hierarchy (buses 1..0x31, the GPU at 31:00.0 behind an Amazon
; 1d0f:0200 bridge) the bridges' windows are set and the GPU's BARs read 0,
; its command register 0. pci_bar_fix (pci.asm) covers a function with one
; BAR that may take the start of its bridge's window (ENA); a GPU has three
; (16 MiB registers, a 32 GiB or larger aperture, 32 MiB), so this module
; places them all.
;
; pci_assign_bars sizes the function's memory BARs and places each naturally
; aligned inside its parent bridge's windows, largest first, first fit:
; prefetchable BARs in the prefetchable window (64-bit ones anywhere in it,
; 32-bit ones only while it lies below 4 GiB), the rest in the memory
; window. I/O BARs are left alone. BARs the firmware did assign stay where
; they are and keep their ranges from the others (EC2 g6e.2xlarge assigns
; the L40S's two 64-bit BARs but not its 32-bit register BAR). It does
; nothing when every memory BAR slot holds an address, so it changes nothing
; on machines whose firmware assigns them (EC2 g5, QEMU). As pci_bar_fix, it takes the
; function to be alone behind its bridge (the bridge's window is its own).
; It writes through the function's ECAM page: without an MCFG table (EC2 g5) it
; does nothing: configuration is a copy there, and bus 0 has no bridge.
; The algorithm is that of the upstream loader's pci_assign.inc (gpuAda),
; on this platform's page-per-function configuration access.
; ============================================================================

%include "bm.inc"

extern pci_bar, pci_bar_size, pci_bridge_of, pci_bdf, acpi_find, kputs, kputx

%define PA_SIZE         0               ; per BAR, 32 bytes: bytes it decodes
%define PA_INDEX        8               ; BAR index 0..5
%define PA_FLAGS        16              ; 1: 64-bit, 2: prefetchable, 4: the firmware's (PA_FIXED)
%define PA_FIXED        4
%define PA_ADDR         24              ; placed address; -1 not yet, -2 does not fit

section .text
global pci_assign_bars

; pci_assign_bars(rdi = function's page) -> rax = memory BARs placed (0: none
; needed), or -1 when one or more could not be placed (printed)
pci_assign_bars:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    mov     edi, 'MCFG'                 ; without ECAM the pages are a copy (pci.asm):
    call    acpi_find                   ; no sizing through it, and bus 0 has no
    test    rax, rax                    ; bridge to place under
    jz      .none
    mov     al, [rbx + 0x0E]
    and     al, 0x7F
    jnz     .none                       ; type 0 headers only
    ; every memory BAR slot holding an address: the firmware did its part
    xor     r12d, r12d
.chk:
    mov     eax, [rbx + 0x10 + r12 * 4]
    test    al, 1
    jnz     .chk_next                   ; I/O
    mov     rdi, rbx
    mov     esi, r12d
    call    pci_bar
    test    rax, rax
    jz      .size                       ; one without: size them all
.chk_half:
    mov     eax, [rbx + 0x10 + r12 * 4]
    and     eax, 6
    cmp     eax, 4
    jne     .chk_next
    inc     r12d                        ; upper half of a 64-bit BAR
.chk_next:
    inc     r12d
    cmp     r12d, 6
    jb      .chk
    jmp     .none

    ; size them (pci_bar_size: decoding off while probed). A BAR the firmware
    ; did assign stays where it is (PA_FIXED) and keeps its range from the others.
.size:
    mov     qword [rel g_pa_n], 0
    mov     qword [rel g_pa_free], 0
    xor     r12d, r12d
.sz:
    cmp     r12d, 6
    jae     .sized
    mov     r13d, [rbx + 0x10 + r12 * 4] ; type bits
    test    r13d, 1
    jnz     .sz_next
    mov     rdi, rbx
    mov     esi, r12d
    call    pci_bar_size
    test    rax, rax
    jz      .sz_half                    ; not implemented
    mov     rcx, [rel g_pa_n]
    shl     rcx, 5
    lea     rdx, [rel g_pa]
    add     rdx, rcx
    mov     [rdx + PA_SIZE], rax
    mov     [rdx + PA_INDEX], r12
    xor     ecx, ecx
    mov     eax, r13d
    and     eax, 6
    cmp     eax, 4
    jne     .f32
    or      ecx, 1
.f32:
    test    r13d, 8
    jz      .fpf
    or      ecx, 2
.fpf:
    mov     [rdx + PA_FLAGS], rcx
    mov     qword [rdx + PA_ADDR], -1
    inc     qword [rel g_pa_n]
    mov     rdi, rbx
    mov     esi, r12d
    call    pci_bar
    mov     rcx, [rel g_pa_n]
    dec     rcx
    shl     rcx, 5
    lea     rdx, [rel g_pa]
    add     rdx, rcx
    test    rax, rax
    jz      .unassigned
    mov     [rdx + PA_ADDR], rax
    or      qword [rdx + PA_FLAGS], PA_FIXED
    jmp     .sz_half
.unassigned:
    inc     qword [rel g_pa_free]
.sz_half:
    mov     eax, r13d
    and     eax, 6
    cmp     eax, 4
    jne     .sz_next
    inc     r12d
.sz_next:
    inc     r12d
    jmp     .sz
.sized:
    cmp     qword [rel g_pa_free], 0
    je      .none                       ; every implemented memory BAR has an address

    ; the parent bridge's windows
    mov     rdi, rbx
    call    pci_bridge_of
    test    rax, rax
    jz      .nobridge
    mov     r14, rax
    or      word [r14 + 4], 6           ; bridge: memory + bus master
    movzx   eax, word [r14 + 0x20]      ; memory window, bits 31:20
    and     eax, 0xFFF0
    shl     rax, 16
    mov     [rel g_pa_win], rax
    movzx   eax, word [r14 + 0x22]
    and     eax, 0xFFF0
    shl     rax, 16
    or      rax, 0xFFFFF
    mov     [rel g_pa_win + 8], rax
    movzx   ecx, word [r14 + 0x24]      ; prefetchable window
    movzx   edx, word [r14 + 0x26]
    mov     r8d, ecx
    and     ecx, 0xFFF0
    shl     rcx, 16
    and     edx, 0xFFF0
    shl     rdx, 16
    or      rdx, 0xFFFFF
    and     r8d, 0xF
    cmp     r8d, 1                      ; 64-bit window: upper halves
    jne     .pf32
    mov     eax, [r14 + 0x28]
    shl     rax, 32
    or      rcx, rax
    mov     eax, [r14 + 0x2C]
    shl     rax, 32
    or      rdx, rax
.pf32:
    mov     [rel g_pa_win + 16], rcx
    mov     [rel g_pa_win + 24], rdx
    KPUTS   "pci: "
    mov     rdi, rbx
    call    pci_bdf
    mov     rdi, rax
    call    kputx
    KPUTS   " has unassigned memory BARs; bridge windows "
    mov     rdi, [rel g_pa_win]
    call    kputx
    KPUTS   "-"
    mov     rdi, [rel g_pa_win + 8]
    call    kputx
    KPUTS   ", prefetchable "
    mov     rdi, [rel g_pa_win + 16]
    call    kputx
    KPUTS   "-"
    mov     rdi, [rel g_pa_win + 24]
    call    kputx
    KPUTS   `\n`

    ; place the largest unplaced BAR, first fit in its window
.pick:
    xor     esi, esi                    ; the entry
    xor     r9d, r9d                    ; its size
    xor     ecx, ecx
    lea     rdx, [rel g_pa]
.pick_l:
    cmp     rcx, [rel g_pa_n]
    jae     .picked
    cmp     qword [rdx + PA_ADDR], -1
    jne     .pick_n
    cmp     [rdx + PA_SIZE], r9
    jbe     .pick_n
    mov     r9, [rdx + PA_SIZE]
    mov     rsi, rdx
.pick_n:
    add     rdx, 32
    inc     ecx
    jmp     .pick_l
.picked:
    test    rsi, rsi
    jz      .write
    lea     rdi, [rel g_pa_win]         ; memory window
    mov     rax, [rsi + PA_FLAGS]
    test    al, 2
    jz      .win
    test    al, 1
    jnz     .use_pf
    mov     rdx, [rel g_pa_win + 24]    ; 32-bit prefetchable: only below 4 GiB
    shr     rdx, 32
    jnz     .win
.use_pf:
    lea     rdi, [rel g_pa_win + 16]
.win:
    mov     r10, [rdi]                  ; window base
    mov     r11, [rdi + 8]              ; window limit
    mov     qword [rsi + PA_ADDR], -2   ; until it fits
    cmp     r11, r10
    jbe     .pick                       ; no window
    lea     r8, [r9 - 1]                ; alignment mask
    mov     rax, r10
    add     rax, r8
    jc      .pick
    not     r8
    and     rax, r8                     ; candidate
.retry:
    xor     ecx, ecx
    lea     rdx, [rel g_pa]
.ov:
    cmp     rcx, [rel g_pa_n]
    jae     .fits
    mov     rdi, [rdx + PA_ADDR]
    cmp     rdi, -2
    jae     .ov_n                       ; not placed
    lea     r12, [rdi]
    add     r12, [rdx + PA_SIZE]        ; its end
    cmp     rax, r12
    jae     .ov_n
    lea     r13, [rax + r9]
    cmp     rdi, r13
    jae     .ov_n
    mov     rax, r12                    ; overlaps: past it, aligned
    not     r8
    add     rax, r8
    jc      .pick
    not     r8
    and     rax, r8
    jmp     .retry
.ov_n:
    add     rdx, 32
    inc     ecx
    jmp     .ov
.fits:
    lea     r12, [rax + r9 - 1]
    cmp     r12, rax
    jb      .pick
    cmp     r12, r11
    ja      .pick
    mov     [rsi + PA_ADDR], rax
    jmp     .pick

    ; program what was placed, decoding off meanwhile
.write:
    movzx   r15d, word [rbx + 4]
    mov     eax, r15d
    and     eax, ~2
    mov     [rbx + 4], ax
    xor     r12d, r12d                  ; entry
    xor     r13d, r13d                  ; placed
    xor     ebp, ebp                    ; not placed
.wr:
    cmp     r12, [rel g_pa_n]
    jae     .enable
    mov     r14, r12
    shl     r14, 5
    lea     rax, [rel g_pa]
    add     r14, rax
    test    byte [r14 + PA_FLAGS], PA_FIXED
    jnz     .wn                         ; the firmware's
    mov     rcx, [r14 + PA_INDEX]
    mov     rax, [r14 + PA_ADDR]
    cmp     rax, -2
    jae     .wfail
    mov     [rbx + 0x10 + rcx * 4], eax ; the low type bits are read-only
    test    byte [r14 + PA_FLAGS], 1
    jz      .w32
    shr     rax, 32
    mov     [rbx + 0x14 + rcx * 4], eax
.w32:
    inc     r13
    KPUTS   "pci: BAR "
    mov     rdi, [r14 + PA_INDEX]
    call    kputx
    KPUTS   " placed at "
    mov     rdi, [r14 + PA_ADDR]
    call    kputx
    KPUTS   " size "
    mov     rdi, [r14 + PA_SIZE]
    call    kputx
    KPUTS   `\n`
    jmp     .wn
.wfail:
    inc     ebp
    KPUTS   "pci: BAR "
    mov     rdi, [r14 + PA_INDEX]
    call    kputx
    KPUTS   " size "
    mov     rdi, [r14 + PA_SIZE]
    call    kputx
    KPUTS   ` does not fit the bridge's window: left unassigned\n`
.wn:
    inc     r12
    jmp     .wr
.enable:
    or      r15d, 2                     ; memory decoding on
    mov     [rbx + 4], r15w
    mov     rax, r13
    test    ebp, ebp
    jz      .r
    mov     rax, -1
    jmp     .r
.nobridge:
    KPUTS   "pci: "
    mov     rdi, rbx
    call    pci_bdf
    mov     rdi, rax
    call    kputx
    KPUTS   ` has unassigned memory BARs and no parent bridge to place them under\n`
    mov     rax, -1
    jmp     .r
.none:
    xor     eax, eax
.r: add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .bss
alignb 8
g_pa_n:         resq 1
g_pa_free:      resq 1                  ; of them, BARs without an address
g_pa_win:       resq 4                  ; memory base, limit; prefetchable base, limit
g_pa:           resb 32 * 6
