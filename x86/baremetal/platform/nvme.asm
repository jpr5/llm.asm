; ============================================================================
; nvme.asm -- reads from the disk the image was started from, after
; ExitBootServices: an NVMe controller (what EC2 gives an EBS volume as).
; For late.asm, which reads the model's files for the first time, and pager.asm, which has a
; model that does not fit in memory. The disk is not trusted: the first reading is what
; is measured, and pager.asm compares every later one with it.
;
;   nvme_efi_note(rdi = the boot volume's handle) -> rax = 0, or -1: it is on no
;             NVMe disk. Before ExitBootServices: which controller and
;             namespace, and where the volume starts on it
;   nvme_open() -> rax = 0 or -1. After it: the controller reset, one queue
;   nvme_read(rdi = byte on the volume, rsi = bytes, rdx = where) -> rax = 0
;             or -1. Whole blocks to a 4 KiB aligned place in RAM (which is mapped
;             to itself), QD commands at a time, by polling, no interrupts
;   nvme_ahead(the same) -> rax = 0: asked for, and nvme_wait says how it went; or -1: not asked
;             for (more than QD commands take, or as nvme_read). Nothing else is read in between
;   nvme_wait() -> rax = 0 or -1: what nvme_ahead asked for is there. 0 when that was nothing
;
; NVM Express Base Specification 1.4. No writes: the one I/O command here is Read.
; ============================================================================

%include "bm.inc"

%define ST_BOOT         96
%define BS_HANDLE_PROT  152
%define BS_LOCATE_PATH  184
%define PCIIO_LOCATION  112             ; EFI_PCI_IO_PROTOCOL.GetLocation

%define NR_CAP          0x00            ; controller registers
%define NR_INTMS        0x0C
%define NR_CC           0x14
%define NR_CSTS         0x1C
%define NR_AQA          0x24
%define NR_ASQ          0x28
%define NR_ACQ          0x30
%define NR_DB           0x1000
%define CC_ON           ((4 << 20) | (6 << 16) | 1) ; 16- and 64-byte entries, 4 KiB pages, enable
%define ADMIN_N         32              ; entries of the admin queue
%define QD              16              ; reads under way at once, fewer than the queue has entries
%define IO_N            64              ; entries of the I/O queue, or as many as the controller takes
%define PIECE_MAX       0x20000         ; 128 KiB a read: 32 pages, 31 of them in its list
; a queue: its entries, their number, where the next goes, the next answer, its phase, its id, and
; a bit for each command under way, and what the numbers of these have above their five lowest bits: another
; one whenever none is under way, so that a second completion of an old command is not one of a new one's
%define Q_SQ            0
%define Q_CQ            8
%define Q_N             16
%define Q_TAIL          20
%define Q_HEAD          24
%define Q_PHASE         28
%define Q_ID            32
%define Q_UNDERWAY      36
%define Q_ROUND         40
%define Q_SIZE          48
%define WAIT_MS         30000           ; a command not done after this never will be

extern g_efi_systab, pci_at, pci_bar, pci_enable, pci_mute, plat_map_mmio, plat_alloc, plat_clock_ns, kputs, kputu

section .text
global nvme_efi_note, nvme_open, nvme_read, nvme_ahead, nvme_wait

nvme_efi_note:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 64
    mov     r12, rdi
    mov     rbx, [rel g_efi_systab]
    mov     rbx, [rbx + ST_BOOT]
    mov     rcx, r12
    lea     rdx, [rel guid_path]
    lea     r8, [rsp + 40]
    mov     qword [r8], 0
    call    [rbx + BS_HANDLE_PROT]
    test    rax, rax
    js      .no
    mov     r13, [rsp + 40]             ; the device path
    test    r13, r13
    jz      .no
    ; its nodes: {u8 type, u8 subtype, u16 length}: an NVMe namespace, then the
    ; partition (none: the volume is the whole disk)
    mov     rsi, r13
    xor     r8d, r8d                    ; namespace
    xor     r9d, r9d                    ; first block
    mov     ecx, 64                     ; nodes at most
.node:
    movzx   eax, word [rsi]
    movzx   edx, word [rsi + 2]
    cmp     al, 0x7F                    ; end
    je      .end
    cmp     edx, 4
    jb      .no
    cmp     eax, 0x1703                 ; messaging, NVMe namespace
    jne     .part
    mov     r8d, [rsi + 4]
.part:
    cmp     eax, 0x0104                 ; media, hard drive
    jne     .on
    mov     r9, [rsi + 8]
.on:
    add     rsi, rdx
    dec     ecx
    jnz     .node
    jmp     .no
.end:
    test    r8d, r8d
    jz      .no
    mov     [rel g_nv_ns], r8d
    mov     [rel g_nv_first], r9
    ; the controller: the PCI function the path goes through
    mov     [rsp + 40], r13
    lea     rcx, [rel guid_pciio]
    lea     rdx, [rsp + 40]
    lea     r8, [rsp + 48]
    call    [rbx + BS_LOCATE_PATH]
    test    rax, rax
    js      .no
    mov     rcx, [rsp + 48]
    lea     rdx, [rel guid_pciio]
    lea     r8, [rsp + 48]
    call    [rbx + BS_HANDLE_PROT]
    test    rax, rax
    js      .no
    mov     rcx, [rsp + 48]             ; GetLocation(this, segment, bus, device, function)
    lea     rdx, [rel g_nv_seg]
    lea     r8, [rel g_nv_bus]
    lea     r9, [rel g_nv_dev]
    lea     rax, [rel g_nv_fn]
    mov     [rsp + 32], rax
    call    [rcx + PCIIO_LOCATION]
    test    rax, rax
    js      .no
    cmp     qword [rel g_nv_seg], 0
    jne     .no
    mov     qword [rel g_nv_known], 1
    xor     eax, eax
    jmp     .r
.no:
    mov     rax, -1
.r: add     rsp, 64
    pop     r13
    pop     r12
    pop     rbx
    ret

nvme_open:
    xor     eax, eax
    cmp     qword [rel g_nv_open], 0    ; (it is already)
    jne     .there
    push    rbx
    push    r12
    push    r13
    lea     rbx, [rel s_none]
    cmp     qword [rel g_nv_known], 0
    je      .bad
    mov     edi, [rel g_nv_bus]
    shl     edi, 5
    or      edi, [rel g_nv_dev]
    shl     edi, 3
    or      edi, [rel g_nv_fn]
    call    pci_at
    test    rax, rax
    jz      .bad
    mov     r12, rax
    cmp     dword [r12 + 8], 0x01080200 ; class: NVM Express (the low byte: its revision)
    jb      .bad
    cmp     dword [r12 + 8], 0x010802FF
    ja      .bad
    mov     rdi, r12
    xor     esi, esi
    call    pci_bar
    test    rax, rax
    jz      .bad
    mov     r13, rax
    mov     rdi, rax
    mov     esi, 0x4000
    call    plat_map_mmio
    test    rax, rax
    jnz     .bad
    mov     [rel g_nv_pci], r12
    mov     rdi, r12
    call    pci_enable
    mov     [rel g_nv_reg], r13
    ; memory: the two queues of each kind, the lists of pages, a page for answers
    mov     edi, 6 * 4096
    call    plat_alloc
    lea     rbx, [rel s_mem]
    test    rax, rax
    jz      .bad
    mov     [rel g_nv_mem], rax
    lea     rbx, [rel s_reset]
    mov     rax, [r13 + NR_CAP]
    mov     rcx, rax
    shr     rcx, 32
    and     ecx, 15
    cmp     ecx, 9                      ; (the four doorbells are in what is mapped)
    ja      .bad
    mov     edx, 4
    shl     edx, cl
    mov     [rel g_nv_stride], edx      ; bytes between two doorbells
    movzx   ecx, ax                     ; CAP.MQES: the entries a queue may have, less one
    lea     rbx, [rel s_small]
    test    ecx, ecx
    jz      .bad
    inc     ecx
    mov     eax, IO_N
    cmp     ecx, eax
    cmova   ecx, eax
    mov     [rel g_nv_q + Q_SIZE + Q_N], ecx
    dec     ecx
    mov     eax, QD
    cmp     ecx, eax
    cmova   ecx, eax
    mov     [rel g_nv_qd], ecx
    lea     rbx, [rel s_reset]
    ; off, whatever the firmware left it doing, then on with our own queues
    ; (CC to 0 as a whole, then all of it in one write: when Linux 5.19 wrote the entries'
    ; sizes first and the bit that turns it on after, AWS's controllers gave no I/O queue)
    mov     dword [r13 + NR_CC], 0
    xor     edi, edi
    call    wait_ready
    jnz     .bad
    mov     dword [r13 + NR_AQA], (ADMIN_N - 1) << 16 | (ADMIN_N - 1)
    mov     rax, [rel g_nv_mem]
    mov     [r13 + NR_ASQ], rax
    add     rax, 4096
    mov     [r13 + NR_ACQ], rax
    mov     dword [r13 + NR_CC], CC_ON
    mov     edi, 1
    call    wait_ready
    jnz     .bad
    ; admin queue 0, I/O queue 1: {submission, completion, entries, tail, head, phase}
    lea     rdi, [rel g_nv_q]
    mov     rax, [rel g_nv_mem]
    mov     [rdi + Q_SQ], rax
    add     rax, 4096
    mov     [rdi + Q_CQ], rax
    mov     dword [rdi + Q_N], ADMIN_N
    mov     dword [rdi + Q_PHASE], 1
    mov     dword [rdi + Q_ID], 0
    add     rdi, Q_SIZE
    add     rax, 4096
    mov     [rdi + Q_SQ], rax
    add     rax, 4096
    mov     [rdi + Q_CQ], rax
    mov     dword [rdi + Q_PHASE], 1
    mov     dword [rdi + Q_ID], 1
    lea     rbx, [rel s_identify]
    ; Identify the controller: the largest transfer
    mov     edi, 6
    xor     esi, esi
    mov     edx, 1
    xor     ecx, ecx
    call    admin
    jnz     .bad
    mov     r12, [rel g_nv_mem]
    add     r12, 5 * 4096
    movzx   ecx, byte [r12 + 77]        ; MDTS: 4 KiB << this, 0: no limit
    mov     eax, PIECE_MAX
    test    ecx, ecx
    jz      .piece
    cmp     ecx, 5
    jae     .piece
    mov     eax, 4096
    shl     eax, cl
.piece:
    mov     [rel g_nv_piece], eax
    ; Identify the namespace: its blocks
    mov     edi, 6
    mov     esi, [rel g_nv_ns]
    xor     edx, edx
    xor     ecx, ecx
    call    admin
    jnz     .bad
    mov     rax, [r12]                  ; blocks in all
    mov     [rel g_nv_blocks], rax
    movzx   eax, byte [r12 + 26]        ; the format in use
    and     eax, 15
    mov     ecx, [r12 + 128 + rax * 4]
    test    ecx, 0xFFFF                 ; (no metadata between the blocks)
    jnz     .bad
    shr     ecx, 16
    movzx   ecx, cl
    cmp     ecx, 9
    jb      .bad
    cmp     ecx, 12
    ja      .bad
    mov     [rel g_nv_shift], ecx
    ; Set Features, Number of Queues: one of each kind (some controllers want it asked).
    ; One that has no such feature may still make the queue
    mov     edi, 9
    xor     esi, esi
    mov     edx, 7
    xor     ecx, ecx
    call    admin
    cmp     eax, -1
    je      .refused
    ; the I/O queue: completion first
    mov     r12d, [rel g_nv_q + Q_SIZE + Q_N]
    dec     r12d
    shl     r12d, 16
    or      r12d, 1                     ; its entries less one, its number
    mov     rax, [rel g_nv_q + Q_SIZE + Q_CQ]
    mov     edi, 5
    xor     esi, esi
    mov     edx, r12d
    mov     ecx, 1                      ; one piece of memory, no interrupts
    call    admin_at
    jz      .completion
    call    refused
    cmp     ebx, -1
    je      .queue
    mov     dword [r13 + NR_INTMS], -1  ; one that wants to interrupt: it may, but every vector is
    mov     rax, [rel g_nv_q + Q_SIZE + Q_CQ]   ; masked, and it is polled all the same
    mov     edi, 5
    xor     esi, esi
    mov     edx, r12d
    mov     ecx, 3
    call    admin_at
    jnz     .refused
.completion:
    mov     rax, [rel g_nv_q + Q_SIZE + Q_SQ]
    mov     edi, 1
    xor     esi, esi
    mov     edx, r12d
    mov     ecx, 1 << 16 | 1            ; answers to queue 1
    call    admin_at
    jnz     .refused
    mov     qword [rel g_nv_open], 1
    xor     eax, eax
    jmp     .r
.refused:
    call    refused
.queue:
    lea     rbx, [rel s_queue]
.bad:
    KPUTS   "nvme: "
    mov     rdi, rbx
    call    kputs
    mov     rax, -1
.r: pop     r13
    pop     r12
    pop     rbx
.there:
    ret

; refused(eax = a command's status), kept in ebx: says it
refused:
    mov     ebx, eax
    sub     rsp, 8
    KPUTS   "nvme: status "
    mov     rdi, rbx
    call    kputu
    KPUTS   " for a queue of "
    mov     edi, [rel g_nv_q + Q_SIZE + Q_N]
    call    kputu
    KPUTS   " entries", 10
    add     rsp, 8
    ret

; wait_ready(edi = 0 or 1), r13 = registers -> ZF set when CSTS.RDY is that
wait_ready:
    push    r14
    push    r15
    push    rbx
    mov     ebx, edi
    call    plat_clock_ns
    mov     r14, rax
.l: mov     eax, [r13 + NR_CSTS]
    cmp     eax, -1                     ; gone
    je      .no
    test    eax, 2                      ; fatal, once it is on
    jz      .state
    test    ebx, ebx
    jnz     .no
.state:
    and     eax, 1
    cmp     eax, ebx
    je      .r
    pause
    call    plat_clock_ns
    sub     rax, r14
    mov     rcx, WAIT_MS * 1000000
    cmp     rax, rcx
    jb      .l
.no:
    or      eax, 1                      ; ZF clear
    test    eax, eax
.r: pop     rbx
    pop     r15
    pop     r14
    ret

; admin(edi = opcode, esi = namespace, edx, ecx = dwords 10, 11) -> ZF set when it
; went well; the answer in the page for it. admin_at: rax = the memory it names
admin:
    mov     rax, [rel g_nv_mem]
    add     rax, 5 * 4096
admin_at:
    push    rbx
    lea     rbx, [rel g_nv_q]
    mov     r8, rbx
    call    entry
    push    rcx
    xor     ecx, ecx
    call    number
    shl     ecx, 16
    or      edi, ecx
    pop     rcx
    mov     [r9], edi
    mov     [r9 + 4], esi
    mov     [r9 + 24], rax
    mov     [r9 + 40], edx
    mov     [r9 + 44], ecx
    call    ring
    call    answer
    test    eax, eax
    pop     rbx
    ret

; entry(r8 = queue) -> r9 = its next submission entry, zeros. Keeps the rest
entry:
    push    rax
    push    rcx
    push    rdi
    mov     r9d, [r8 + Q_TAIL]
    shl     r9, 6
    add     r9, [r8 + Q_SQ]
    mov     rdi, r9
    xor     eax, eax
    mov     ecx, 8
    rep     stosq
    mov     eax, [r8 + Q_TAIL]
    inc     eax
    cmp     eax, [r8 + Q_N]
    jb      .in
    xor     eax, eax
.in:
    mov     [r8 + Q_TAIL], eax
    pop     rdi
    pop     rcx
    pop     rax
    ret

; number(r8 = queue, ecx = 0 to 15, no other one under way has it) -> ecx = the number of the next command, which is
; under way from now on. Keeps the rest
number:
    cmp     dword [r8 + Q_UNDERWAY], 0
    jne     .bit
    inc     dword [r8 + Q_ROUND]
    and     dword [r8 + Q_ROUND], 0x7FF
.bit:
    bts     [r8 + Q_UNDERWAY], ecx
    push    rax
    mov     eax, [r8 + Q_ROUND]
    shl     eax, 5
    or      ecx, eax
    pop     rax
    ret

; ring(r8 = queue): the entries up to its tail are there. Clobbers rax, rcx
ring:
    mov     ecx, [r8 + Q_ID]
    add     ecx, ecx
    imul    ecx, [rel g_nv_stride]
    add     rcx, [rel g_nv_reg]
    mov     eax, [r8 + Q_TAIL]
    sfence
    mov     [rcx + NR_DB], eax
    ret

; answer(r8 = queue) -> eax = 0, or not: the next completion's status, or -1: none came, or one
; for a command that is not under way. One that is done has written all it will write, so nobody
; may take the memory of another for finished
answer:
    push    rbx
    push    r12
    push    r13
    mov     rbx, r8
    mov     r12d, [rbx + Q_HEAD]
    shl     r12, 4
    add     r12, [rbx + Q_CQ]
    call    plat_clock_ns
    mov     r13, rax
.l: movzx   eax, word [r12 + 14]
    mov     ecx, eax
    and     ecx, 1
    cmp     ecx, [rbx + Q_PHASE]
    je      .got
    pause
    call    plat_clock_ns
    sub     rax, r13
    mov     rcx, WAIT_MS * 1000000
    cmp     rax, rcx
    jb      .l
    mov     eax, -1
    jmp     .r
.got:
    movzx   ecx, word [r12 + 12]        ; its command's number
    mov     edx, ecx
    shr     edx, 5
    cmp     edx, [rbx + Q_ROUND]
    jne     .stray
    and     ecx, 31
    btr     [rbx + Q_UNDERWAY], ecx
    jnc     .stray
    shr     eax, 1
    mov     r13d, eax                   ; status
    mov     eax, [rbx + Q_HEAD]
    inc     eax
    cmp     eax, [rbx + Q_N]
    jb      .in
    xor     eax, eax
    xor     dword [rbx + Q_PHASE], 1
.in:
    mov     [rbx + Q_HEAD], eax
    mov     ecx, [rbx + Q_ID]
    lea     ecx, [rcx * 2 + 1]
    imul    ecx, [rel g_nv_stride]
    add     rcx, [rel g_nv_reg]
    mov     [rcx + NR_DB], eax
    mov     eax, r13d
    jmp     .r
.stray:
    mov     eax, -1
.r: mov     r8, rbx
    pop     r13
    pop     r12
    pop     rbx
    ret

nvme_read:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    cmp     dword [rel g_nv_ahead], 0   ; (nobody does: the lists are in use)
    jne     .no
    call    asked
    jnz     .no
    xor     r14d, r14d                  ; reads under way
    xor     ebx, ebx                    ; one failed
.more:
    test    r12, r12
    jz      .drain
    cmp     r14d, [rel g_nv_qd]
    jae     .one
    call    submit
    inc     r14d
    jmp     .more
.drain:
    test    r14d, r14d
    jz      .done
.one:
    ; a list is free again when all before it are done: they are waited for in one go
    call    answer
    dec     r14d
    test    eax, eax
    jz      .fine
    or      ebx, 1
    cmp     eax, -1                     ; no answer: nothing more to wait for
    je      .dead
    xor     r12d, r12d
.fine:
    test    r14d, r14d
    jnz     .one
    jmp     .more
.done:
    test    ebx, ebx
    jnz     .no
    xor     eax, eax
    jmp     .r
.dead:
    call    given_up
.no:
    mov     rax, -1
.r: add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; given_up(): a command got no answer in its time, and the controller may still carry it out: into memory that has
; other work by then. So it is cut off from memory, and stopped; nvme_open starts it anew. Clobbers rax, rdx, rdi
given_up:
    mov     qword [rel g_nv_open], 0
    mov     rdi, [rel g_nv_pci]
    call    pci_mute
    mov     rax, [rel g_nv_reg]
    mov     dword [rax + NR_CC], 0
    mov     eax, [rax + NR_CSTS]        ; (what it had written comes in before the answer to this reading)
    ret

nvme_ahead:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    cmp     dword [rel g_nv_ahead], 0
    jne     .no
    mov     eax, [rel g_nv_piece]       ; all of it at once, or not at all
    imul    eax, [rel g_nv_qd]
    cmp     rsi, rax
    ja      .no
    call    asked
    jnz     .no
.more:
    test    r12, r12
    jz      .ok
    call    submit
    inc     dword [rel g_nv_ahead]
    jmp     .more
.ok:
    xor     eax, eax
    jmp     .r
.no:
    mov     rax, -1
.r: add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

nvme_wait:
    push    rbx
    xor     ebx, ebx
.l: cmp     dword [rel g_nv_ahead], 0
    je      .r
    lea     r8, [rel g_nv_q + Q_SIZE]
    call    answer
    dec     dword [rel g_nv_ahead]
    test    eax, eax
    jz      .l
    or      rbx, -1
    cmp     eax, -1
    jne     .l
    push    rax                         ; no answer (as above)
    call    given_up
    pop     rax
    mov     dword [rel g_nv_ahead], 0
.r: mov     rax, rbx
    pop     rbx
    ret

; asked(rdi = byte on the volume, rsi = bytes, rdx = where) -> ZF set when it can be read: rbp =
; first block, r12 = bytes, r13 = where, r15 = 0, the first list, r8 = the queue
asked:
    cmp     qword [rel g_nv_open], 0
    je      .no
    mov     r12, rsi                    ; bytes left to ask for
    mov     r13, rdx                    ; where
    mov     ecx, [rel g_nv_shift]
    mov     eax, 1
    shl     eax, cl
    dec     eax
    mov     edx, eax                    ; whole blocks, whole pages
    or      eax, 0xFFF
    test    r13, rax
    jnz     .no
    mov     eax, edx
    test    rdi, rax
    jnz     .no
    test    r12, rax
    jnz     .no
    mov     rbp, rdi
    shr     rbp, cl
    add     rbp, [rel g_nv_first]       ; block (the partition's start is in the same blocks)
    jc      .no
    mov     rax, r12
    shr     rax, cl
    add     rax, rbp
    jc      .no
    cmp     rax, [rel g_nv_blocks]
    ja      .no
    xor     r15d, r15d                  ; the list the next one takes
    lea     r8, [rel g_nv_q + Q_SIZE]
    xor     eax, eax
    ret
.no:
    or      eax, 1
    ret

; submit(as asked left it): one Read of the next piece, and past it
submit:
    mov     eax, [rel g_nv_piece]
    cmp     rax, r12
    cmova   rax, r12
    mov     r10, rax                    ; bytes of this one
    call    entry
    mov     ecx, r15d
    call    number
    mov     eax, ecx                    ; Read
    shl     eax, 16
    or      eax, 2
    mov     [r9], eax
    mov     eax, [rel g_nv_ns]
    mov     [r9 + 4], eax
    mov     [r9 + 24], r13
    ; its pages after the first: one in the entry, more in a list
    cmp     r10, 4096
    jbe     .pages
    lea     rax, [r13 + 4096]
    cmp     r10, 8192
    jbe     .second
    mov     rcx, r15
    shl     rcx, 8                      ; 256 bytes a list
    add     rcx, [rel g_nv_mem]
    add     rcx, 4 * 4096
    lea     rdx, [r13 + r10]            ; the end
    mov     rsi, rcx
.page:
    mov     [rsi], rax
    add     rsi, 8
    add     rax, 4096
    cmp     rax, rdx
    jb      .page
    mov     rax, rcx
.second:
    mov     [r9 + 32], rax
.pages:
    mov     [r9 + 40], rbp
    mov     ecx, [rel g_nv_shift]
    mov     rax, r10
    shr     rax, cl
    add     rbp, rax
    dec     eax
    mov     [r9 + 48], eax
    add     r13, r10
    sub     r12, r10
    inc     r15d
    and     r15d, QD - 1
    jmp     ring

section .rodata
align 4
guid_path:      dd 0x09576E91
                dw 0x6D3F, 0x11D2
                db 0x8E, 0x39, 0x00, 0xA0, 0xC9, 0x69, 0x72, 0x3B
guid_pciio:     dd 0x4CF5B200
                dw 0x68B8, 0x4CA5
                db 0x9E, 0xEC, 0xB2, 0x3E, 0x3F, 0x50, 0x02, 0x9A
s_none:         db "the disk's controller was not found", 10, 0
s_mem:          db "no memory for its queues", 10, 0
s_reset:        db "the controller does not start", 10, 0
s_small:        db "the controller takes no queue", 10, 0
s_identify:     db "the controller does not say what it is, or its blocks are of another kind", 10, 0
s_queue:        db "the controller gives no queue", 10, 0

section .bss
alignb 8
g_nv_seg:       resq 1                  ; (UEFI writes 8 bytes each)
g_nv_bus:       resq 1
g_nv_dev:       resq 1
g_nv_fn:        resq 1
g_nv_known:     resq 1
g_nv_open:      resq 1
g_nv_first:     resq 1                  ; the volume's first block on the disk
g_nv_blocks:    resq 1
g_nv_pci:       resq 1                  ; its configuration space
g_nv_reg:       resq 1
g_nv_mem:       resq 1                  ; admin queues, I/O queues, page lists, answers: a page each
g_nv_q:         resb 2 * Q_SIZE
g_nv_ns:        resd 1
g_nv_stride:    resd 1
g_nv_qd:        resd 1                  ; reads under way at once
g_nv_ahead:     resd 1                  ; reads of nvme_ahead that nvme_wait has not seen the end of
g_nv_piece:     resd 1                  ; bytes of a read at most
g_nv_shift:     resd 1                  ; log2 of a block's bytes
