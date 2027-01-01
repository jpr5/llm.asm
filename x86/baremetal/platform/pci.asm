; ============================================================================
; pci.asm -- PCI configuration space through ECAM (the ACPI MCFG table), a
; window for each of its entries, segment 0's first. A function's configuration
; space is a 4 KiB page of its window, so it is named by the address of that page.
; The window lies in the PCI hole below 4 GiB on q35 (0xE0000000) and is
; mapped uncacheable by mmu.asm; plat_map_mmio covers one placed higher.
; The counterpart of aarch64/baremetal/platform/pci.s, with its BAR placement
; (pci_bar_fix): the firmware of an EC2 x86 instance, like Graviton's, leaves
; the ENA function's BARs at 0 behind a bridge whose windows it did set.
; A machine without an MCFG table (the i440FX-style machine of Google Cloud's
; x86 VMs, for one) has configuration through ports 0xCF8 / 0xCFC only. Then
; the buses are read through the ports into pages of RAM laid out as an ECAM
; window (pci_shadow), so a function is still named by the address of its
; page and read the same way; pci_enable and pci_enable_io write the command
; register through the ports as well, and pci_bar_size asks through them (EC2's
; g5 machines have an ENA and no table). Writes elsewhere (the BAR placement of
; pci_bar_fix) reach only the copy.
; A table can also leave bus 0 out: EC2's g6 machines, whose boot volume's
; controller is on it. pci_at then makes such a copy of the one function asked for.
; ============================================================================

%include "bm.inc"

extern acpi_find, plat_map_mmio, plat_alloc, kputs, kputu, kputx

section .text
global pci_find, pci_bar, pci_bar_size, pci_bar_fix, pci_enable, pci_enable_io, pci_bar_io
global g_pci_unmapped
global pci_quiet, pci_mute, pci_at, pci_bdf, pci_dump, pci_bridge_of, pci_write16

; a window
%define W_PAGE          0               ; its first bus's first page
%define W_N             8               ; functions
%define W_BASE          16              ; the table's address, bus 0's
%define W_BUS0          24
%define W_BUSN          28
%define W_SEG           32
%define W_SIZE          40
%define PCI_WINDOWS     16

; pci_ecam() -> rax = the first window's first page, or 0. Clobbers rcx, rdx, rsi, rdi, r8-r11.
pci_ecam:
    mov     rax, [rel g_pci_ecam]
    test    rax, rax
    jnz     .r0
    mov     edi, 'MCFG'
    call    acpi_find
    test    rax, rax
    jz      pci_shadow
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    ; entries with the same segment and base widen one window: an EC2 x86 instance
    ; splits segment 0 in two (buses 1-0x23, 0x24-0x2a, the ENA function on bus 0x27)
    mov     r12d, [rax + 4]
    add     r12, rax                    ; end of the table
    lea     r13, [rax + 44]             ; its first entry
    lea     r14, [rel g_pci_win]        ; the next free window
    xor     r15d, r15d                  ; 0: segment 0's entries, 1: the others'
.pass:
    mov     rbx, r13
.entry:
    lea     rax, [rbx + 16]
    cmp     rax, r12
    ja      .passed
    movzx   eax, word [rbx + 8]         ; segment
    xor     ecx, ecx
    test    eax, eax
    setnz   cl
    cmp     ecx, r15d
    jne     .next
    mov     rdi, [rbx]
    test    rdi, rdi
    jz      .next
    movzx   r8d, byte [rbx + 10]        ; first bus
    movzx   r9d, byte [rbx + 11]        ; last bus
    cmp     r9d, r8d                    ; a range that ends before it begins is none
    jb      .next
    lea     rsi, [rel g_pci_win]
.same:
    cmp     rsi, r14
    jae     .new
    cmp     [rsi + W_BASE], rdi
    jne     .other
    cmp     [rsi + W_SEG], eax
    jne     .other
    cmp     r8d, [rsi + W_BUS0]
    cmova   r8d, [rsi + W_BUS0]
    cmp     r9d, [rsi + W_BUSN]
    cmovb   r9d, [rsi + W_BUSN]
    mov     [rsi + W_BUS0], r8d
    mov     [rsi + W_BUSN], r9d
    jmp     .next
.other:
    add     rsi, W_SIZE
    jmp     .same
.new:
    lea     rdx, [rel g_pci_win + PCI_WINDOWS * W_SIZE]
    cmp     r14, rdx
    jae     .next
    mov     [r14 + W_BASE], rdi
    mov     [r14 + W_BUS0], r8d
    mov     [r14 + W_BUSN], r9d
    mov     [r14 + W_SEG], eax
    add     r14, W_SIZE
.next:
    add     rbx, 16
    jmp     .entry
.passed:
    inc     r15d
    cmp     r15d, 2
    jb      .pass
    ; mapped, one after the other; one at an address that can't be is left out
    lea     rbx, [rel g_pci_win]
    mov     r13, rbx
.map:
    cmp     rbx, r14
    jae     .mapped
    mov     ecx, [rbx + W_BUS0]
    mov     r15d, [rbx + W_BUSN]
    sub     r15d, ecx
    inc     r15d                        ; buses, of 1 MiB each
    shl     rcx, 20
    add     rcx, [rbx + W_BASE]
    jc      .mnext
    mov     r12, rcx
    mov     rdi, rcx
    mov     rsi, r15
    shl     rsi, 20
    call    plat_map_mmio
    test    rax, rax
    jnz     .unmapped
    mov     [r13 + W_PAGE], r12
    shl     r15, 8
    mov     [r13 + W_N], r15
    mov     rax, [rbx + W_BUS0]         ; and W_BUSN
    mov     [r13 + W_BUS0], rax
    mov     eax, [rbx + W_SEG]
    mov     [r13 + W_SEG], eax
    add     r13, W_SIZE
.mnext:
    add     rbx, W_SIZE
    jmp     .map
.unmapped:                              ; what is behind it is not looked for (nic.asm says so, if it finds no card)
    mov     [rel g_pci_unmapped], r12
    jmp     .mnext
.mapped:
    mov     [rel g_pci_win_end], r13
    lea     rcx, [rel g_pci_win]
    xor     eax, eax
    cmp     r13, rcx
    je      .r
    mov     rax, [rcx + W_PAGE]
    mov     [rel g_pci_ecam], rax
.r: pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.r0:ret

; pci_window_of(rdi = function's page) -> r9 = its window and r10 = its number in it, or r9 = 0
pci_window_of:
    lea     r9, [rel g_pci_win]
.l: cmp     r9, [rel g_pci_win_end]
    jae     .no
    mov     r10, rdi
    sub     r10, [r9 + W_PAGE]
    jb      .n
    shr     r10, 12
    cmp     r10, [r9 + W_N]
    jb      .r
.n: add     r9, W_SIZE
    jmp     .l
.no:
    xor     r9d, r9d
.r: ret

; pci_in(esi = bus << 16 | devfn << 8 | register) -> eax, through the ports. Clobbers rdx.
pci_in:
    mov     eax, esi
    or      eax, 0x80000000
    mov     edx, 0xCF8
    OUTD
    mov     edx, 0xCFC
    IND
    ret

; pci_shadow() -> rax = the first page of a copy of the configuration spaces
; read through ports 0xCF8 / 0xCFC, bus 0 to the last one below PORT_BUSES with
; a device on it (256 functions of 256 bytes each, in a 4 KiB page; an absent
; function has all ones for its vendor), or 0 if nothing answers there (no host
; bridge at 0:0.0) or there is no memory for it. Once. Buses behind a second
; root bridge are found too: a confidential VM with a GPU at Google has it there.
%define PORT_BUSES      64
pci_shadow:
    cmp     qword [rel g_pci_tried], 0
    jne     .none
    mov     qword [rel g_pci_tried], 1
    xor     esi, esi
    call    pci_in
    cmp     ax, 0xFFFF
    je      .none
    push    rbx
    push    r12
    push    r13
    xor     r12d, r12d                  ; the last bus with a device
    mov     esi, 1 << 16
.b: call    pci_in
    cmp     ax, 0xFFFF
    je      .bn
    mov     r12d, esi
    shr     r12d, 16
    or      esi, 31 << 11               ; the next bus
.bn:
    add     esi, 1 << 11                ; function 0 of the next device
    cmp     esi, PORT_BUSES << 16
    jb      .b
    lea     edi, [r12 + 1]
    shl     rdi, 20
    call    plat_alloc
    test    rax, rax
    jz      .nomem
    mov     rbx, rax
    lea     r13d, [r12 + 1]
    shl     r13d, 16                    ; end
    xor     esi, esi
.f: mov     ecx, esi                    ; a function
    shl     rcx, 4
    add     rcx, rbx                    ; its page
    call    pci_in
    mov     [rcx], eax
    cmp     ax, 0xFFFF
    je      .absent
.d: add     esi, 4
    test    esi, 0xFF
    jz      .fn
    add     rcx, 4
    call    pci_in
    mov     [rcx], eax
    jmp     .d
.absent:
    add     esi, 0x100
    test    esi, 0x700                  ; no function 0: no device, and the others aren't asked
    jz      .fn
    lea     eax, [rsi - 0x100]
    test    eax, 0x700
    jnz     .fn
.rest:
    add     rcx, 4096
    mov     dword [rcx], -1
    add     esi, 0x100
    test    esi, 0x700
    jnz     .rest
.fn:
    cmp     esi, r13d
    jb      .f
    lea     rax, [rel g_pci_win]        ; one window, of segment 0
    mov     [rax + W_PAGE], rbx
    mov     [rax + W_BUSN], r12d
    inc     r12
    shl     r12, 8
    mov     [rax + W_N], r12
    add     rax, W_SIZE
    mov     [rel g_pci_win_end], rax
    mov     qword [rel g_pci_ports], 1
    mov     [rel g_pci_ecam], rbx
    mov     rax, rbx
    pop     r13
    pop     r12
    pop     rbx
    ret
.nomem:
    pop     r13
    pop     r12
    pop     rbx
.none:
    xor     eax, eax
    ret

; pci_port(rdi = function's page) -> eax = what port 0xCF8 takes for its register 0 where the page is a
; copy (no MCFG, or not for its bus), or 0: the page is the function's own
pci_port:
    lea     rax, [rel g_pci_one]
    cmp     rdi, rax
    mov     eax, [rel g_pci_one_at]
    je      .out
    xor     eax, eax
    cmp     qword [rel g_pci_ports], 0
    je      .r
    mov     rax, rdi
    sub     rax, [rel g_pci_ecam]
    shr     rax, 12                     ; bus << 8 | devfn
.out:
    shl     eax, 8
    or      eax, 0x80000000
.r: ret

; pci_cmd_out(rdi = function's page): the command register of the copy
; written to the function through the ports (no MCFG, or not for its bus). Clobbers rax, rdx.
pci_cmd_out:
    call    pci_port
    test    eax, eax
    jz      .r
    or      eax, 4
    mov     edx, 0xCF8
    OUTD
    mov     ax, [rdi + 4]
    mov     edx, 0xCFC
    OUTW
.r: ret

; pci_next(rdi = function's page, or 0 to start) -> rax = the next function
; that exists, or 0. Skips functions 1..7 of single-function devices.
pci_next:
    push    rbx
    mov     rbx, rdi
    call    pci_ecam
    test    rax, rax
    jz      .r
    lea     r9, [rel g_pci_win]
    xor     r10d, r10d                  ; function's number in the window
    test    rbx, rbx
    jz      .look
    mov     rdi, rbx
    call    pci_window_of
    xor     eax, eax
    test    r9, r9
    jz      .r
    test    r10d, 7
    jnz     .inc
    test    byte [rbx + 0x0E], 0x80     ; multi-function
    jnz     .inc
    add     r10, 7
.inc:
    inc     r10
.look:
    cmp     r10, [r9 + W_N]
    jae     .window
    mov     rax, r10
    shl     rax, 12
    add     rax, [r9 + W_PAGE]
    cmp     word [rax], 0xFFFF
    jne     .r
    test    r10d, 7                     ; no function 0: no device
    jnz     .inc
    add     r10, 7
    jmp     .inc
.window:                                ; the next one
    add     r9, W_SIZE
    xor     r10d, r10d
    xor     eax, eax
    cmp     r9, [rel g_pci_win_end]
    jb      .look
.r: pop     rbx
    ret

; pci_find(edi = vendor, rsi = 0-terminated list of 16-bit device ids) ->
; rax = function's page, or 0
pci_find:
    push    rbx
    push    r12
    push    r13
    mov     r12d, edi
    mov     r13, rsi
    xor     ebx, ebx
.next:
    mov     rdi, rbx
    call    pci_next
    test    rax, rax
    jz      .r
    mov     rbx, rax
    movzx   ecx, word [rax]
    cmp     ecx, r12d
    jne     .next
    movzx   ecx, word [rax + 2]
    mov     rdx, r13
.id:
    movzx   r8d, word [rdx]
    test    r8d, r8d
    jz      .next
    cmp     r8d, ecx
    je      .r
    add     rdx, 2
    jmp     .id
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; pci_at(edi = bus << 8 | device << 3 | function, in segment 0) -> rax = the function's page, or 0: there is none.
; For a bus that the MCFG table leaves out, the page is a copy (g_pci_one, one function's at a
; time): for pci_bar and pci_enable, and not for what goes by the page's address (pci_bdf)
pci_at:
    push    rbx
    mov     ebx, edi
    call    pci_ecam
    test    rax, rax
    jz      .r
    mov     ecx, ebx
    shr     ecx, 8
%ifdef PCI_TEST_PORTS                   ; a test: as if the table left every bus out
    jmp     .ports
%endif
    cmp     dword [rel g_pci_win + W_SEG], 0
    jne     .ports
    cmp     ecx, [rel g_pci_win + W_BUS0]
    jb      .ports
    cmp     ecx, [rel g_pci_win + W_BUSN]
    ja      .ports
    mov     ecx, [rel g_pci_win + W_BUS0]
    shl     rcx, 8
    sub     rbx, rcx
    shl     rbx, 12
    add     rax, rbx
    cmp     word [rax], 0xFFFF
    jne     .r
.no:
    xor     eax, eax
.r: pop     rbx
    ret
.ports:
    cmp     qword [rel g_pci_ports], 0  ; (no table at all: these are all there are)
    jne     .no
    xor     esi, esi                    ; register
.d: mov     eax, ebx
    shl     eax, 8
    or      eax, esi
    or      eax, 0x80000000
    mov     edx, 0xCF8
    OUTD
    mov     edx, 0xCFC
    IND
    lea     rdx, [rel g_pci_one]
    mov     [rdx + rsi], eax
    add     esi, 4
    cmp     esi, 256
    jb      .d
    mov     [rel g_pci_one_at], ebx
    lea     rax, [rel g_pci_one]
    cmp     word [rax], 0xFFFF
    je      .no
    jmp     .r

; pci_bdf(rdi = function's page) -> rax = segment << 16 | bus << 8 | device << 3 | function
pci_bdf:
    push    r9
    push    r10
    mov     eax, [rel g_pci_one_at]     ; (pci_at's copy is in no window)
    call    pci_window_of
    test    r9, r9
    jz      .r
    mov     ecx, [r9 + W_SEG]
    shl     ecx, 8
    or      ecx, [r9 + W_BUS0]
    shl     rcx, 8
    lea     rax, [r10 + rcx]
.r: pop     r10
    pop     r9
    ret

; pci_bar(rdi = function's page, esi = BAR index) -> rax = memory address the
; BAR holds (0 for an I/O BAR or an unassigned one). 64-bit BARs read whole.
pci_bar:
    lea     rcx, [rdi + 0x10 + rsi * 4]
    mov     edx, [rcx]
    xor     eax, eax
    test    edx, 1                      ; I/O space
    jnz     .r
    mov     eax, edx
    and     eax, 0xFFFFFFF0
    and     edx, 6
    cmp     edx, 4                      ; 64-bit
    jne     .r
    mov     edx, [rcx + 4]
    shl     rdx, 32
    or      rax, rdx
.r: ret

; pci_bar_size(rdi = function's page, esi = BAR index) -> rax = bytes the
; BAR decodes (0 for an I/O BAR or none). Memory decoding is off while the
; BAR is probed with all ones, then the BAR and the command register are put
; back. 64-bit BARs sized whole. Through the ports where the page is a copy: a
; copy gives the ones back, as a BAR of 16 bytes would.
pci_bar_size:
    push    rbx
    push    r12
    lea     rbx, [rdi + 0x10 + rsi * 4]
    call    pci_port
    test    eax, eax
    jnz     .ports
    movzx   r12d, word [rdi + 4]
    mov     ecx, [rbx]
    xor     eax, eax
    test    ecx, 1                      ; I/O space
    jnz     .r
    mov     r8d, ecx                    ; original low half
    mov     edx, ecx
    and     edx, 6
    xor     r9d, r9d                    ; original high half
    mov     r10d, 0xFFFFFFFF            ; probed high half (32-bit BAR: all ones)
    mov     ax, r12w
    and     ax, ~2
    mov     [rdi + 4], ax               ; memory decoding off
    cmp     edx, 4
    jne     .lo
    mov     r9d, [rbx + 4]
    mov     dword [rbx + 4], 0xFFFFFFFF
    mov     r10d, [rbx + 4]
    mov     [rbx + 4], r9d
.lo:
    mov     dword [rbx], 0xFFFFFFFF
    mov     eax, [rbx]
    mov     [rbx], r8d
    mov     [rdi + 4], r12w             ; command register back
.size:
    and     eax, 0xFFFFFFF0
    cmp     edx, 4
    je      .wide
    test    eax, eax                    ; 32-bit BAR with nothing behind it
    jz      .r
.wide:
    shl     r10, 32
    or      rax, r10
    test    rax, rax
    jz      .r
    neg     rax                         ; size = ~mask + 1
.r: pop     r12
    pop     rbx
    ret
.ports:
    lea     r11d, [rax + 0x10 + rsi * 4]
    mov     r8d, [rbx]                  ; original low half
    xor     eax, eax
    test    r8d, 1                      ; I/O space
    jnz     .r
    mov     r9d, [rbx + 4]              ; original high half, of a 64-bit BAR
    mov     r10d, 0xFFFFFFFF
    movzx   r12d, word [rdi + 4]
    and     word [rdi + 4], ~2          ; memory decoding off
    call    pci_cmd_out
    mov     ecx, r8d
    and     ecx, 6
    cmp     ecx, 4
    jne     .plo
    add     r11d, 4
    mov     ecx, r9d
    call    .probe
    mov     r10d, eax
    sub     r11d, 4
.plo:
    mov     ecx, r8d
    call    .probe
    mov     ecx, eax
    mov     [rdi + 4], r12w             ; command register back
    call    pci_cmd_out
    mov     eax, ecx
    mov     edx, r8d
    and     edx, 6
    jmp     .size
.probe:                                 ; (r11d = register, ecx = what is in it) -> eax = what it keeps of all ones. Clobbers rdx
    mov     eax, r11d
    mov     edx, 0xCF8
    OUTD
    mov     eax, 0xFFFFFFFF
    mov     edx, 0xCFC
    OUTD
    IND
    xchg    eax, ecx
    OUTD                                ; and back
    mov     eax, ecx
    ret

; pci_bridge_of(rdi = function's page) -> rax = the PCI-PCI bridge whose
; secondary bus the function sits on, or 0 (a root bus)
pci_bridge_of:
    push    rbx
    push    r12
    sub     rsp, 8
    call    pci_bdf
    shr     rax, 8
    mov     r12, rax                    ; our segment and bus
    xor     ebx, ebx
.l: mov     rdi, rbx
    call    pci_next
    test    rax, rax
    jz      .r
    mov     rbx, rax
    mov     cl, [rax + 0x0E]
    and     cl, 0x7F
    cmp     cl, 1                       ; header type 1: bridge
    jne     .l
    mov     rdi, rax
    call    pci_bdf
    mov     al, [rbx + 0x19]
    mov     ah, al                      ; its secondary bus, in its segment
    shr     rax, 8
    cmp     rax, r12
    mov     rax, rbx
    jne     .l
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; pci_bar_fix(rdi = function's page, esi = BAR index, edx = 1 for the
; bridge's prefetchable window, 0 for its memory window) -> rax = the BAR's
; address. A BAR the firmware left at 0 is set to the start of the parent
; bridge's window (the function must be alone behind that bridge, as an ENA
; function is), as on ARM. 0 if that cannot be done.
pci_bar_fix:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     rbx, rdi
    mov     r12d, esi
    mov     r13d, edx
    call    pci_bar
    test    rax, rax
    jnz     .r
    lea     r14, [rbx + 0x10 + r12 * 4] ; the BAR
    mov     r15d, [r14]                 ; its type bits
    test    r15d, 1
    jnz     .zero
    mov     dword [r14], 0xFFFFFFFF     ; implemented at all?
    mov     eax, [r14]
    mov     [r14], r15d
    and     eax, 0xFFFFFFF0
    jz      .zero
    mov     rdi, rbx
    call    pci_bridge_of
    test    rax, rax
    jz      .zero
    or      word [rax + 4], 6           ; bridge: memory + bus master
    test    r13d, r13d
    jnz     .pref
    movzx   ecx, word [rax + 0x20]      ; memory base
    and     ecx, 0xFFF0
    shl     rcx, 16
    jmp     .set
.pref:
    movzx   edx, word [rax + 0x24]      ; prefetchable base
    mov     ecx, edx
    and     ecx, 0xFFF0
    shl     rcx, 16
    and     edx, 0xF
    cmp     edx, 1                      ; 64-bit window
    jne     .set
    mov     edx, [rax + 0x28]
    shl     rdx, 32
    or      rcx, rdx
.set:
    test    rcx, rcx
    jz      .zero
    mov     [r14], ecx
    mov     eax, r15d
    and     eax, 6
    cmp     eax, 4                      ; 64-bit BAR
    jne     .done
    mov     rax, rcx
    shr     rax, 32
    mov     [r14 + 4], eax
.done:
    mov     rax, rcx
    jmp     .r
.zero:
    xor     eax, eax
.r: pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; pci_write16(rdi = function's page, esi = register offset, edx = value): a
; 16-bit configuration write, through ports 0xCF8 / 0xCFC as well when the
; pages are a copy (no MCFG). Clobbers rax, rcx, rdx, r8.
pci_write16:
    mov     eax, esi
    mov     [rdi + rax], dx
    cmp     qword [rel g_pci_ports], 0
    je      .r
    mov     r8d, edx
    mov     rcx, rdi
    sub     rcx, [rel g_pci_ecam]
    shr     rcx, 12                     ; bus << 8 | devfn
    shl     ecx, 8
    mov     eax, esi
    and     eax, 0xFC
    or      eax, ecx
    or      eax, 0x80000000
    mov     edx, 0xCF8
    OUTD
    mov     edx, esi
    and     edx, 2
    add     edx, 0xCFC
    mov     eax, r8d
    OUTW
.r: ret

; pci_enable(rdi = function's page): memory space, bus master, no INTx
pci_enable:
    or      word [rdi + 4], 0x406
    jmp     pci_cmd_out

; pci_quiet(): no device reaches this machine's memory any more (Bus Master off in all but the bridges), before a reset
; (kernel.asm): a GPU, a disk or a network card can still be at its last work, and not every reset takes it along.  What
; starts next turns on what it uses
pci_quiet:
    push    rbx
    xor     ebx, ebx
.next:
    mov     rdi, rbx
    call    pci_next
    test    rax, rax
    jz      .r
    mov     rbx, rax
    mov     cl, [rax + 0x0E]            ; header type 1: a bridge
    and     cl, 0x7F
    cmp     cl, 1
    je      .next
    mov     rdi, rax
    call    pci_mute
    jmp     .next
.r: lea     rdi, [rel g_pci_one]        ; and the one that pci_at found outside of the table's buses
    cmp     dword [rel g_pci_one_at], 0
    je      .e
    call    pci_mute
.e: pop     rbx
    ret

; pci_mute(rdi = function's page): this device reaches memory no more, until pci_enable
pci_mute:
    and     word [rdi + 4], 0xFFFB
    jmp     pci_cmd_out

; pci_enable_io(rdi = function's page): I/O space decoding on as well
pci_enable_io:
    or      word [rdi + 4], 0x407
    jmp     pci_cmd_out

; pci_bar_io(rdi = function's page, esi = BAR index) -> rax = the I/O port
; base an I/O BAR holds, or 0
pci_bar_io:
    mov     eax, [rdi + 0x10 + rsi * 4]
    test    eax, 1
    jz      .no
    and     eax, 0xFFFC
    ret
.no:
    xor     eax, eax
    ret

; pci_dump(): every function on the console (trace=1)
pci_dump:
    push    rbx
    call    pci_ecam
    test    rax, rax
    jnz     .have
    KPUTS   `pci: no MCFG table and nothing at ports 0xCF8 / 0xCFC: no configuration access\n`
    jmp     .r
.have:
    cmp     qword [rel g_pci_ports], 0
    je      .ecam
    KPUTS   "pci: no MCFG table; bus 0 through ports 0xCF8 / 0xCFC, copied to "
    jmp     .at
.ecam:
    KPUTS   "pci: ecam "
.at:
    lea     rbx, [rel g_pci_win]
.win:
    mov     rdi, [rbx + W_PAGE]
    call    kputx
    KPUTS   " buses "
    mov     edi, [rbx + W_BUS0]
    call    kputu
    KPUTS   "-"
    mov     edi, [rbx + W_BUSN]
    call    kputu
    cmp     dword [rbx + W_SEG], 0
    je      .seg0
    KPUTS   " segment "
    mov     edi, [rbx + W_SEG]
    call    kputu
.seg0:
    KPUTS   `\n`
    add     rbx, W_SIZE
    cmp     rbx, [rel g_pci_win_end]
    jae     .all
    KPUTS   "pci: ecam "
    jmp     .win
.all:
    xor     ebx, ebx
.l: mov     rdi, rbx
    call    pci_next
    test    rax, rax
    jz      .r
    mov     rbx, rax
    KPUTS   "pci: "
    mov     rdi, rbx
    call    pci_bdf
    mov     rdi, rax
    call    kputu
    KPUTS   " id "
    mov     edi, [rbx]
    call    kputx
    KPUTS   " class "
    mov     edi, [rbx + 8]
    call    kputx
    KPUTS   `\n`
    jmp     .l
.r: pop     rbx
    ret

section .bss
alignb 8
g_pci_ecam:     resq 1                  ; the first window's pages
g_pci_unmapped: resq 1                  ; a window of the configuration space that there was no memory to map, or 0
g_pci_win:      resb PCI_WINDOWS * W_SIZE
g_pci_win_end:  resq 1
g_pci_ports:    resq 1                  ; 1: the pages are a copy read through ports 0xCF8 / 0xCFC
g_pci_tried:    resq 1
g_pci_one:      resb 256                ; the copy of one function's registers, and which it is
g_pci_one_at:   resd 1
