; ============================================================================
; gvnic.asm -- Google Virtual NIC (gVNIC, PCI 1ae0:0042; Google Cloud), polled,
; one TX and one RX queue, no interrupts taken, no offloads, one buffer per
; frame. The x86-64 port of aarch64/baremetal/platform/gvnic.s, which holds
; the references ([reg] [adm] [gqi] [dqo] [ipxe] [doc]: Linux's gve driver
; headers and iPXE's gve.c) and says what each part does; the behaviour,
; the messages and the order of device accesses are the same. All four
; queue formats (GQI-QPL, GQI-RDA, DQO-QPL, DQO-RDA, tried in that order;
; LLM.CFG gvnic= names one).
;
; What differs on x86:
;   - MSI-X: the vectors (needed for DQO, see gvnic.s) point at a spare page
;     of RAM, as iPXE does on x86 (there is no ITS); nothing is taken as an
;     interrupt. Its control word is written with pci_write16, which goes
;     through ports 0xCF8 / 0xCFC on a machine without an MCFG table (Google
;     Cloud's N2, G2 and C3), where configuration is a copy.
;   - BAR sizes are asked for only on a machine with an MCFG table: without
;     one, what is mapped of the doorbell BAR is taken for its size.
;   - No SMMU; memory BARs the firmware left unassigned are placed by the
;     platform (pci_assign_bars), a no-op where they are set.
;
; Registers: rbx = g_gv in everything below that is not a NIC entry; values
; that live across a call are in rbx, rbp, r12-r15 or on the stack. All
; device access goes through gv_rd32 / gv_wr32 / gv_wr16 (gvnic_mmio.asm),
; so that a device model can stand in for the card (x86/baremetal/tests/
; gvnic_mock.c, checked by aarch64/baremetal/tests/gvnic_test.py).
; ============================================================================

%include "bm.inc"

; [reg] BAR 0, big-endian
%define R_DEVSTAT       0x00
%define R_DRVSTAT       0x04
%define R_MAX_TXQ       0x08
%define R_MAX_RXQ       0x0C
%define R_ADMIN_PFN     0x10
%define R_ADMIN_DB      0x14
%define R_ADMIN_EVT     0x18
%define R_ADMIN_HI      0x20
%define R_ADMIN_LO      0x24
%define R_ADMIN_LEN     0x28            ; 16 bits
%define DRVSTAT_RUN     1
; [adm] opcodes
%define OP_DESCRIBE     1
%define OP_CONFIGURE    2
%define OP_REGISTER     3
%define OP_CREATE_TX    5
%define OP_CREATE_RX    6
%define ADMIN_OK        1
%define OPT_GQI_RDA     2
%define OPT_GQI_QPL     3
%define OPT_DQO_RDA     4
%define OPT_DQO_QPL     7
%define OPT_FORMATS     ((1 << OPT_GQI_RDA) | (1 << OPT_GQI_QPL) | (1 << OPT_DQO_RDA) | (1 << OPT_DQO_QPL))
%define MODE_QPL        1
%define MODE_DQO        2
%define RAW_QPL_ID      0xFFFFFFFF
%define TX_QPL_ID       0x18AE5458
%define RX_QPL_ID       0x18AE5258
%define TX_NTFY         0
%define RX_NTFY         1
%define DQO_IRQ_REARM   0x19
%define GQI_RX_PAD      2
%define BUF_SIZE        2048
%define TX_FILL         32
%define RX_FILL         64
%define MIN_RING        16
%define ADMIN_SLOTS     64
%define ADMIN_WAIT_NS   2000000000
%define RESET_WAIT_NS   1000000000
%define TX_WAIT_NS      2000000
%define REARM_NS        50000
%define WATCH_NS        1000000000
%define MAX_RETRIES     5
; driver state (g_gv), as gvnic.s
%define G_CFG           0
%define G_DB            8
%define G_DBSIZE        16
%define G_ADMIN         24
%define G_APROD         32
%define G_SCRATCH       40
%define G_EVENTS        48
%define G_NEVENTS       56
%define G_IRQS          64
%define G_IRQDB         72
%define G_OPTS          88
%define G_MODE          96
%define G_UP            104
%define G_WD_AT         112
%define G_RETRIES       120
%define G_REARM_AT      128
%define G_TX_N          136
%define G_TX_DESC       144
%define G_TX_CMPL       152
%define G_TX_RES        160
%define G_TX_DBA        168
%define G_TX_EVT        176
%define G_TX_BUFS       184
%define G_TX_PROD       192
%define G_TX_CONS       200
%define G_TX_DONE       208
%define G_TX_FILL       216
%define G_TX_BUSY       224
%define G_RX_N          232
%define G_RX_DESC       240
%define G_RX_CMPL       248
%define G_RX_RES        256
%define G_RX_DBA        264
%define G_RX_BUFS       272
%define G_RX_PROD       280
%define G_RX_CONS       288
%define G_RX_DONE       296
%define G_RX_FILL       304
%define G_RX_BUSY       312
%define G_RX_SEQ        320
%define G_RX_SKIP       328
%define G_RX_DBV        336
%define G_FORCE         344
%define G_TX_QBASE      352
%define G_RX_QBASE      360
%define G_TX_TAGS       368
%define G_RX_TAGS       432
%define G_RUNG          496
%define G_TX_MISS       504
%define G_TX_GEN        512
%define G_TX_AT         640
%define G_SIZE          1152
%define ST_RX           0
%define ST_RX_ERROR     1
%define ST_RX_MULTI     2
%define ST_RX_LENGTH    3
%define ST_RX_UNKNOWN   4
%define ST_TX           5
%define ST_TX_REFUSED   6
%define ST_TX_STALE     7
%define ST_TX_MISS      8
%define ST_TX_REINJECT  9
%define ST_TX_LOST      10
%define ST_REARM        11
%define ST_RESTART      12
%define ST_TX_OTHER     13
%define ST_COUNT        14
%define TX_REINJECT_NS  1000000000
%define TX_LOST_NS      5000000000

extern gv_rd32, gv_wr32, gv_wr16
extern pci_find, pci_bdf, pci_bar, pci_bar_size, pci_enable, pci_write16, pci_assign_bars
extern acpi_find, plat_alloc, plat_clock_ns, plat_map_mmio, k_memcpy, k_memset
extern kputs, kputx, kputu, kputc, g_nic_trace, g_nic_mtu, g_cfg, ob_s, ob_u

; In a TDX guest the card can only reach memory made shared (tdx.asm), which
; the image uses at another address than the card: DEV_ADDR reg turns the first
; into the second. Everything the card writes is read from there once and
; checked, or, a frame, copied out first (nic.asm).
%ifdef BM_CVM
extern tdx_dma_alloc, g_dma_low
%define DMA_ALLOC       tdx_dma_alloc
%macro  DEV_ADDR 1
    and     %1, [rel g_dma_low]
%endmacro
%else
%define DMA_ALLOC       plat_alloc
%macro  DEV_ADDR 1
%endmacro
%endif

section .text
global gvnic_probe, gvnic_start, gvnic_tx, gvnic_rx, gvnic_retry, gvnic_json, gvnic_mac, g_gv
global gvnic_stat

; STAT n: count one
%macro  STAT 1
    inc     qword [rel gvnic_stat + 8 * %1]
%endmacro
; TRACE "text", value: when trace=1, "gvnic: text <hex>"
%macro  TRACE 2
    [section .rodata]
%%s:    db      %1, 0
    __SECT__
    mov     rsi, %2
    lea     rdi, [rel %%s]
    call    gv_trace
%endmacro
; SAY "text", value: always printed
%macro  SAY 2
    [section .rodata]
%%s:    db      %1, 0
    __SECT__
    mov     rsi, %2
    lea     rdi, [rel %%s]
    call    gv_say
%endmacro

gv_trace:
    cmp     qword [rel g_nic_trace], 0
    jne     gv_say
    ret
; gv_say(rdi = text, rsi = value): "gvnic: text 0x..."
gv_say:
    push    r12
    push    r13
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    lea     rdi, [rel s_gvnic]
    call    kputs
    mov     rdi, r12
    call    kputs
    lea     rdi, [rel s_sp]
    call    kputs
    mov     rdi, r13
    call    kputx
    lea     rdi, [rel s_nl]
    call    kputs
    add     rsp, 8
    pop     r13
    pop     r12
    ret

; gv_dump(rdi = label, rsi = 64 bytes): "gvnic: label" and the bytes in hex,
; 32 per line, in memory order
gv_dump:
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    mov     r13, rsi
    lea     rdi, [rel s_gvnic]
    call    kputs
    mov     rdi, r12
    call    kputs
    xor     r14d, r14d
.1: test    r14d, 31
    jnz     .2
    lea     rdi, [rel s_nl_indent]
    call    kputs
.2: movzx   r12d, byte [r13 + r14]
    mov     edi, r12d
    shr     edi, 4
    call    .hex
    mov     edi, r12d
    and     edi, 15
    call    .hex
    inc     r14
    cmp     r14, 64
    jb      .1
    lea     rdi, [rel s_nl]
    call    kputs
    pop     r14
    pop     r13
    pop     r12
    ret
.hex:
    lea     eax, [rdi + '0']
    lea     ecx, [rdi + 'a' - 10]
    cmp     edi, 10
    cmovae  eax, ecx
    mov     edi, eax
    jmp     kputc

; ----------------------------------------------------------------------------
; Registers. gv_crd(edi = register) -> eax; gv_cwr(edi = register, esi = value)
; ----------------------------------------------------------------------------
gv_crd:
    sub     rsp, 8
    mov     edi, edi
    add     rdi, [rbx + G_CFG]
    call    gv_rd32
    bswap   eax
    add     rsp, 8
    ret
gv_cwr:
    mov     edi, edi
    add     rdi, [rbx + G_CFG]
    bswap   esi
    jmp     gv_wr32

; gv_reset() -> rax = 0, or 1 if the device did not finish in RESET_WAIT_NS
gv_reset:
    push    r12
    mov     edi, R_ADMIN_PFN
    call    gv_crd
    test    eax, eax
    jz      .ok
    mov     edi, R_ADMIN_PFN
    xor     esi, esi
    call    gv_cwr
    call    plat_clock_ns
    lea     r12, [rax + RESET_WAIT_NS]
.w: mov     edi, R_ADMIN_PFN
    call    gv_crd
    test    eax, eax
    jz      .ok
    call    plat_clock_ns
    cmp     rax, r12
    jb      .w
    mov     eax, 1
    pop     r12
    ret
.ok:
    xor     eax, eax
    pop     r12
    ret

; gv_admin_enable(): the emptied admin queue page to the device
gv_admin_enable:
    push    r12
    mov     qword [rbx + G_APROD], 0
    mov     r12, [rbx + G_ADMIN]
    mov     rdi, r12
    xor     esi, esi
    mov     edx, 4096
    call    k_memset
    DEV_ADDR r12
    mov     edi, R_ADMIN_PFN
    mov     rsi, r12
    shr     rsi, 12
    call    gv_cwr
    mov     edi, R_ADMIN_LO
    mov     esi, r12d
    call    gv_cwr
    mov     edi, R_ADMIN_HI
    mov     rsi, r12
    shr     rsi, 32
    call    gv_cwr
    mov     rdi, [rbx + G_CFG]
    add     rdi, R_ADMIN_LEN
    mov     esi, 0x0010                 ; 4096, big-endian
    call    gv_wr16
    mov     edi, R_DRVSTAT
    mov     esi, DRVSTAT_RUN
    call    gv_cwr
    pop     r12
    ret

; ----------------------------------------------------------------------------
; Admin queue: one page of 64-byte big-endian commands (gvnic.s).
; gv_cmd_new() -> rax = the next slot, zeroed. Clobbers rcx.
; ----------------------------------------------------------------------------
gv_cmd_new:
    mov     rcx, [rbx + G_APROD]
    and     ecx, ADMIN_SLOTS - 1
    shl     ecx, 6
    mov     rax, [rbx + G_ADMIN]
    add     rax, rcx
    xor     ecx, ecx
    mov     [rax], rcx
    mov     [rax + 8], rcx
    mov     [rax + 16], rcx
    mov     [rax + 24], rcx
    mov     [rax + 32], rcx
    mov     [rax + 40], rcx
    mov     [rax + 48], rcx
    mov     [rax + 56], rcx
    ret

; gv_cmd_run(rdi = command) -> rax = 0, or 1 (reason printed)
gv_cmd_run:
    push    r12
    push    r13
    push    r14
    mov     r12, rdi
    cmp     qword [rel g_nic_trace], 0
    je      .0
    lea     rdi, [rel s_d_cmd]
    mov     rsi, r12
    call    gv_dump
.0: mov     rsi, [rbx + G_APROD]
    inc     rsi
    mov     [rbx + G_APROD], rsi
    mfence
    mov     edi, R_ADMIN_DB
    call    gv_cwr
    call    plat_clock_ns
    lea     r14, [rax + ADMIN_WAIT_NS]
.1: mov     edi, R_ADMIN_EVT
    call    gv_crd
    cmp     eax, [rbx + G_APROD]
    je      .2
    mov     edi, R_ADMIN_PFN            ; a reset takes the queue away
    call    gv_crd
    test    eax, eax
    jnz     .11
    SAY     "admin command lost: the device was reset; command", r12
    jmp     .8
.11:
    call    plat_clock_ns
    cmp     rax, r14
    jb      .1
    mov     edi, R_DEVSTAT
    call    gv_crd
    mov     esi, eax
    lea     rdi, [rel s_admin_to]
    call    gv_say
    jmp     .7
.2: mov     r13d, [r12 + 4]
    bswap   r13d
    cmp     qword [rel g_nic_trace], 0
    je      .3
    lea     rdi, [rel s_d_rsp]
    mov     rsi, r12
    call    gv_dump
.3: cmp     r13d, ADMIN_OK
    jne     .4
    xor     eax, eax
    jmp     .9
.4: lea     rdi, [rel s_admin_bad]
    mov     esi, r13d
    call    gv_say
    cmp     qword [rel g_nic_trace], 0
    jne     .8
.7: lea     rdi, [rel s_d_cmd]
    mov     rsi, r12
    call    gv_dump
.8: mov     eax, 1
.9: pop     r14
    pop     r13
    pop     r12
    ret

; ----------------------------------------------------------------------------
; gv_describe() -> 0 / 1: DESCRIBE_DEVICE and the device descriptor (gvnic.s)
; ----------------------------------------------------------------------------
gv_describe:
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    mov     r12, [rbx + G_SCRATCH]
    mov     rdi, r12
    xor     esi, esi
    mov     edx, 4096
    call    k_memset
    call    gv_cmd_new
    mov     dword [rax], OP_DESCRIBE << 24
    mov     rcx, r12
    DEV_ADDR rcx
    bswap   rcx
    mov     [rax + 8], rcx
    mov     dword [rax + 16], 1 << 24
    mov     dword [rax + 20], 0x10 << 16    ; 4096
    mov     rdi, rax
    call    gv_cmd_run
    test    eax, eax
    jnz     .fail
    mov     rsi, [r12]
    bswap   rsi
    TRACE   "pages that may be registered", rsi
    movzx   r13d, word [r12 + 10]
    rol     r13w, 8
    movzx   r14d, word [r12 + 12]
    rol     r14w, 8
    TRACE   "TX ring entries", r13
    TRACE   "RX ring entries", r14
    mov     esi, [r12 + 20]
    TRACE   "pages per queue page list, TX / RX (big-endian)", rsi
    ; each ring: a power of two of at least MIN_RING entries
    lea     eax, [r13 - 1]
    test    eax, r13d
    jnz     .ring
    cmp     r13d, MIN_RING
    jb      .ring
    lea     eax, [r14 - 1]
    test    eax, r14d
    jnz     .ring
    cmp     r14d, MIN_RING
    jb      .ring
    mov     [rbx + G_TX_N], r13
    mov     [rbx + G_RX_N], r14
    mov     eax, r13d                   ; half a ring at most: a full DQO ring looks empty
    shr     eax, 1
    mov     ecx, TX_FILL
    cmp     ecx, eax
    cmovae  ecx, eax
    mov     [rbx + G_TX_FILL], rcx
    mov     eax, r14d
    shr     eax, 1
    mov     ecx, RX_FILL
    cmp     ecx, eax
    cmovae  ecx, eax
    mov     [rbx + G_RX_FILL], rcx
    movzx   r15d, word [r12 + 18]
    rol     r15w, 8
    TRACE   "event counters", r15
    test    r15d, r15d
    jnz     .1
    SAY     "FAILED: the device has no event counters", 0
    jmp     .fail
.1: mov     [rbx + G_NEVENTS], r15
    movzx   ebp, word [r12 + 16]
    rol     bp, 8
    TRACE   "MTU", rbp
    cmp     ebp, 576                    ; the stack's frames fit 1500; less is taken over
    jb      .2
    mov     eax, 1500
    cmp     ebp, eax
    cmovae  ebp, eax
    mov     [rel g_nic_mtu], rbp
.2: mov     eax, [r12 + 24]
    mov     [rel gvnic_mac], eax
    mov     ax, [r12 + 28]
    mov     [rel gvnic_mac + 4], ax
    ; ---- options ----
    movzx   r14d, word [r12 + 30]
    rol     r14w, 8                     ; how many
    movzx   r15d, word [r12 + 32]
    rol     r15w, 8                     ; total length
    mov     eax, 4096
    cmp     r15d, eax
    cmovae  r15d, eax
    mov     r13d, 40                    ; offset of the next option
    xor     ebp, ebp                    ; ids seen
.3: test    r14d, r14d
    jz      .5
    lea     rax, [r13 + 8]
    cmp     rax, r15
    ja      .4
    lea     rcx, [r12 + r13]
    movzx   edx, word [rcx]
    rol     dx, 8                       ; id
    movzx   r8d, word [rcx + 2]
    rol     r8w, 8                      ; length
    add     rax, r8
    cmp     rax, r15
    ja      .4
    mov     r13, rax
    cmp     edx, 64
    jae     .31
    bts     rbp, rdx
.31:
    TRACE   "option id", rdx
    dec     r14d
    jmp     .3
.4: SAY     "option list runs past the descriptor; options read so far", rbp
.5: mov     [rbx + G_OPTS], rbp
    xor     eax, eax
    jmp     .9
.ring:
    mov     rsi, r13
    shl     rsi, 32
    or      rsi, r14
    SAY     "FAILED: ring sizes are not powers of two of 16 or more: TX / RX", rsi
.fail:
    mov     eax, 1
.9: pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; gv_alloc() -> 0 / 1: everything sized by the descriptor, for either format
%macro  GALLOC 1                        ; rdi = bytes -> field %1
    call    DMA_ALLOC
    test    rax, rax
    jz      .nomem
    mov     [rbx + %1], rax
%endmacro
gv_alloc:
    push    r12
    mov     rdi, [rbx + G_NEVENTS]
    shl     rdi, 2
    GALLOC  G_EVENTS
    mov     edi, 4096
    GALLOC  G_IRQS
    mov     edi, 4096
    GALLOC  G_TX_RES
    mov     edi, 4096
    GALLOC  G_RX_RES
    mov     r12, [rbx + G_TX_N]
    mov     rdi, r12
    shl     rdi, 4                      ; 16-byte descriptors in both formats
    GALLOC  G_TX_DESC
    mov     rdi, r12
    shl     rdi, 3                      ; DQO: 8-byte completions
    GALLOC  G_TX_CMPL
    mov     r12, [rbx + G_RX_N]
    mov     rdi, r12
    shl     rdi, 5                      ; GQI: 8-byte slots, DQO: 32-byte descriptors
    GALLOC  G_RX_DESC
    mov     rdi, r12
    shl     rdi, 6                      ; GQI: 64-byte descriptors, DQO: 32-byte completions
    GALLOC  G_RX_CMPL
    mov     edi, TX_FILL * BUF_SIZE
    GALLOC  G_TX_BUFS
    mov     edi, RX_FILL * BUF_SIZE
    GALLOC  G_RX_BUFS
    xor     eax, eax
    pop     r12
    ret
.nomem:
    SAY     "FAILED: out of memory", 0
    mov     eax, 1
    pop     r12
    ret

; gv_dbaddr(edi = doorbell index as the device wrote it, big-endian)
;   -> rax = its address in the doorbell BAR, or 0 if it lies outside. Leaf.
gv_dbaddr:
    bswap   edi
    mov     eax, edi
    shl     rax, 2
    lea     rdx, [rax + 4]
    cmp     rdx, [rbx + G_DBSIZE]
    ja      .2
    add     rax, [rbx + G_DB]
    ret
.2: xor     eax, eax
    ret

; gv_register(edi = page list id, rsi = first page, rdx = bytes) -> 0 / 1
gv_register:
    push    r12
    push    r13
    push    r14
    mov     r12d, edi
    mov     r13, rdx
    shr     r13, 12                     ; pages
    mov     r14, [rbx + G_SCRATCH]
    DEV_ADDR rsi
    xor     ecx, ecx
.1: mov     rax, rsi
    bswap   rax
    mov     [r14 + rcx * 8], rax
    add     rsi, 4096
    inc     rcx
    cmp     rcx, r13
    jb      .1
    call    gv_cmd_new
    mov     dword [rax], OP_REGISTER << 24
    mov     ecx, r12d
    bswap   ecx
    mov     [rax + 8], ecx
    mov     ecx, r13d
    bswap   ecx
    mov     [rax + 12], ecx
    mov     rcx, r14
    DEV_ADDR rcx
    bswap   rcx
    mov     [rax + 16], rcx
    mov     rcx, 4096
    bswap   rcx
    mov     [rax + 24], rcx
    mov     rdi, rax
    call    gv_cmd_run
    pop     r14
    pop     r13
    pop     r12
    ret

; ----------------------------------------------------------------------------
; gv_up() -> 0 / 1: from an enabled admin queue to queues that carry frames,
; in the format G_MODE: configure, register the page lists, create TX, RX.
; r12 = mode, r13 = TX ring entries, r14 = RX ring entries.
; ----------------------------------------------------------------------------
%macro  ZERO 2                          ; field holding an address, bytes (register)
    mov     rdi, [rbx + %1]
    xor     esi, esi
    mov     rdx, %2
    call    k_memset
%endmacro
gv_up:
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    mov     r12, [rbx + G_MODE]
    ; ---- ring state back to the start ----
    xor     eax, eax
    mov     [rbx + G_UP], rax
    mov     [rbx + G_TX_PROD], rax
    mov     [rbx + G_TX_CONS], rax
    mov     [rbx + G_TX_DONE], rax
    mov     [rbx + G_TX_BUSY], rax
    mov     [rbx + G_TX_MISS], rax
    mov     [rbx + G_RX_PROD], rax
    mov     [rbx + G_RX_CONS], rax
    mov     [rbx + G_RX_DONE], rax
    mov     [rbx + G_RX_BUSY], rax
    mov     [rbx + G_RX_SKIP], rax
    mov     [rbx + G_RX_DBV], rax
    mov     qword [rbx + G_RX_SEQ], 1   ; [gqi] 1..7, never 0
    xor     ecx, ecx
.1: mov     [rbx + G_TX_TAGS + rcx], cl
    mov     [rbx + G_RX_TAGS + rcx], cl
    inc     ecx
    cmp     ecx, 64
    jb      .1
    mov     r13, [rbx + G_TX_N]
    mov     r14, [rbx + G_RX_N]
    mov     rbp, r13
    shl     rbp, 4
    ZERO    G_TX_DESC, rbp
    mov     rbp, r13
    shl     rbp, 3
    ZERO    G_TX_CMPL, rbp
    mov     rbp, r14
    shl     rbp, 5
    ZERO    G_RX_DESC, rbp
    mov     rbp, r14
    shl     rbp, 6
    ZERO    G_RX_CMPL, rbp
    ZERO    G_TX_RES, 64
    ZERO    G_RX_RES, 64
    mov     rbp, [rbx + G_NEVENTS]
    shl     rbp, 2
    ZERO    G_EVENTS, rbp
    ZERO    G_IRQS, 128
    ; GQI-QPL names a buffer by its offset in the page list, the others by address
    xor     ecx, ecx
    xor     edx, edx
    cmp     r12, MODE_QPL
    je      .2
    mov     rcx, [rbx + G_TX_BUFS]
    mov     rdx, [rbx + G_RX_BUFS]
    DEV_ADDR rcx
    DEV_ADDR rdx
.2: mov     [rbx + G_TX_QBASE], rcx
    mov     [rbx + G_RX_QBASE], rdx
    test    r12, MODE_DQO
    jnz     .4
    ; GQI: slot i of the data ring always holds buffer i mod fill
    mov     rsi, [rbx + G_RX_DESC]
    mov     r8, [rbx + G_RX_FILL]
    dec     r8
    xor     ecx, ecx
.3: mov     rax, rcx
    and     rax, r8
    shl     rax, 11
    add     rax, rdx
    bswap   rax
    mov     [rsi + rcx * 8], rax
    inc     rcx
    cmp     rcx, r14
    jb      .3
.4: ; ---- CONFIGURE_DEVICE_RESOURCES ----
    call    gv_cmd_new
    mov     dword [rax], OP_CONFIGURE << 24
    mov     rcx, [rbx + G_EVENTS]
    DEV_ADDR rcx
    bswap   rcx
    mov     [rax + 8], rcx
    mov     rcx, [rbx + G_IRQS]
    DEV_ADDR rcx
    bswap   rcx
    mov     [rax + 16], rcx
    mov     ecx, [rbx + G_NEVENTS]
    bswap   ecx
    mov     [rax + 24], ecx
    mov     dword [rax + 28], 2 << 24
    mov     dword [rax + 32], 64 << 24
    lea     ecx, [r12 + 1]
    mov     [rax + 40], cl
    mov     rdi, rax
    call    gv_cmd_run
    test    eax, eax
    jnz     .fail
    ; each block's doorbell: GQI masks the interrupt for good; DQO leaves it for the re-arm
    xor     r15d, r15d
.5: mov     rax, [rbx + G_IRQS]
    mov     rcx, r15
    shl     rcx, 6
    mov     edi, [rax + rcx]
    call    gv_dbaddr
    test    rax, rax
    jz      .db
    mov     [rbx + G_IRQDB + r15 * 8], rax
    TRACE   "notification block doorbell", rax
    mov     rdi, [rbx + G_IRQDB + r15 * 8]
    xor     esi, esi
    test    r12, MODE_DQO
    jnz     .6
    mov     esi, 0x40                   ; GQI_IRQ_MASK, big-endian
.6: call    gv_wr32
    inc     r15
    cmp     r15, 2
    jb      .5
    ; ---- page lists ----
    test    r12, MODE_QPL
    jz      .7
    mov     edi, TX_QPL_ID
    mov     rsi, [rbx + G_TX_BUFS]
    mov     rdx, [rbx + G_TX_FILL]
    shl     rdx, 11
    call    gv_register
    test    eax, eax
    jnz     .fail
    mov     edi, RX_QPL_ID
    mov     rsi, [rbx + G_RX_BUFS]
    mov     rdx, [rbx + G_RX_FILL]
    shl     rdx, 11
    call    gv_register
    test    eax, eax
    jnz     .fail
.7: ; ---- CREATE_TX_QUEUE ----
    call    gv_cmd_new
    mov     dword [rax], OP_CREATE_TX << 24
    mov     rcx, [rbx + G_TX_RES]
    DEV_ADDR rcx
    bswap   rcx
    mov     [rax + 16], rcx
    mov     rcx, [rbx + G_TX_DESC]
    DEV_ADDR rcx
    bswap   rcx
    mov     [rax + 24], rcx
    mov     ecx, RAW_QPL_ID
    test    r12, MODE_QPL
    jz      .71
    mov     ecx, TX_QPL_ID
    bswap   ecx
.71:
    mov     [rax + 32], ecx
    mov     dword [rax + 36], TX_NTFY << 24
    mov     ecx, r13d
    xchg    cl, ch
    mov     [rax + 48], cx
    test    r12, MODE_DQO
    jz      .72
    mov     rdx, [rbx + G_TX_CMPL]
    DEV_ADDR rdx
    bswap   rdx
    mov     [rax + 40], rdx
    mov     [rax + 50], cx
.72:
    mov     rdi, rax
    call    gv_cmd_run
    test    eax, eax
    jnz     .fail
    mov     r15, [rbx + G_TX_RES]       ; [adm] gve_queue_resources: u32 doorbell index, u32 counter index
    mov     edi, [r15]
    call    gv_dbaddr
    test    rax, rax
    jz      .db
    mov     [rbx + G_TX_DBA], rax
    TRACE   "TX doorbell", rax
    mov     ecx, [r15 + 4]
    bswap   ecx
    cmp     rcx, [rbx + G_NEVENTS]
    jb      .73
    SAY     "FAILED: TX event counter index beyond the counters:", rcx
    jmp     .fail
.73:
    mov     rax, [rbx + G_EVENTS]
    lea     rax, [rax + rcx * 4]
    mov     [rbx + G_TX_EVT], rax
    TRACE   "TX event counter", rcx
    ; ---- CREATE_RX_QUEUE ----
    call    gv_cmd_new
    mov     dword [rax], OP_CREATE_RX << 24
    mov     dword [rax + 20], RX_NTFY << 24
    mov     rcx, [rbx + G_RX_RES]
    DEV_ADDR rcx
    bswap   rcx
    mov     [rax + 24], rcx
    mov     rcx, [rbx + G_RX_CMPL]
    DEV_ADDR rcx
    bswap   rcx
    mov     [rax + 32], rcx
    mov     rcx, [rbx + G_RX_DESC]
    DEV_ADDR rcx
    bswap   rcx
    mov     [rax + 40], rcx
    mov     ecx, RAW_QPL_ID
    test    r12, MODE_QPL
    jz      .74
    mov     ecx, RX_QPL_ID
    bswap   ecx
.74:
    mov     [rax + 48], ecx
    mov     ecx, r14d
    xchg    cl, ch
    mov     [rax + 52], cx
    mov     word [rax + 54], 0x0008     ; 2048, big-endian
    test    r12, MODE_DQO
    jz      .75
    mov     [rax + 56], cx
.75:
    mov     rdi, rax
    call    gv_cmd_run
    test    eax, eax
    jnz     .fail
    mov     r15, [rbx + G_RX_RES]
    mov     edi, [r15]
    call    gv_dbaddr
    test    rax, rax
    jz      .db
    mov     [rbx + G_RX_DBA], rax
    TRACE   "RX doorbell", rax
    call    gv_refill
    test    r12, MODE_DQO
    jz      .8
    call    gv_rearm
.8: call    plat_clock_ns
    add     rax, WATCH_NS
    mov     [rbx + G_WD_AT], rax
    mov     qword [rbx + G_REARM_AT], 0
    mov     qword [rbx + G_UP], 1
    xor     eax, eax
    jmp     .9
.db:
    SAY     "FAILED: the device named a doorbell outside the doorbell BAR, whose size is", [rbx + G_DBSIZE]
.fail:
    mov     eax, 1
.9: pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; gv_rearm(): DQO, both queue interrupts (little-endian doorbell)
gv_rearm:
    sub     rsp, 8
    mov     rdi, [rbx + G_IRQDB]
    mov     esi, DQO_IRQ_REARM
    call    gv_wr32
    mov     rdi, [rbx + G_IRQDB + 8]
    mov     esi, DQO_IRQ_REARM
    call    gv_wr32
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; gv_refill(): offer the device every free receive buffer (gvnic.s).
; GQI: the doorbell is the (big-endian) count of slots the device may use.
; DQO: descriptors, the doorbell the ring index in multiples of 8.
; ----------------------------------------------------------------------------
gv_refill:
    sub     rsp, 8
    mov     r8, [rbx + G_RX_PROD]
    mov     r9, [rbx + G_RX_CONS]
    mov     r10, [rbx + G_RX_FILL]
    test    qword [rbx + G_MODE], MODE_DQO
    jnz     .2
    add     r9, r10
    cmp     r8, r9
    je      .9
    mov     [rbx + G_RX_PROD], r9
    mfence
    mov     rdi, [rbx + G_RX_DBA]
    mov     esi, r9d
    bswap   esi
    call    gv_wr32
    jmp     .9
.2: mov     r11, [rbx + G_RX_N]
    dec     r11                         ; ring mask
    lea     rdx, [r10 - 1]              ; fill mask
    mov     rcx, [rbx + G_RX_BUSY]
.3: mov     rax, r8
    sub     rax, r9
    cmp     rax, r10
    jae     .4
    mov     rax, r8
    and     rax, rdx
    movzx   esi, byte [rbx + G_RX_TAGS + rax]   ; buffer number
    mov     rax, r8
    and     rax, r11
    shl     rax, 5
    add     rax, [rbx + G_RX_DESC]
    xor     edi, edi
    mov     [rax], rdi
    mov     [rax + 8], rdi
    mov     [rax + 16], rdi
    mov     [rax + 24], rdi
    mov     [rax], si
    mov     rdi, rsi
    shl     rdi, 11
    add     rdi, [rbx + G_RX_QBASE]
    mov     [rax + 8], rdi
    bts     rcx, rsi
    inc     r8
    jmp     .3
.4: mov     [rbx + G_RX_PROD], r8
    mov     [rbx + G_RX_BUSY], rcx
    and     r8, ~7
    cmp     r8, [rbx + G_RX_DBV]
    je      .9
    mov     [rbx + G_RX_DBV], r8
    mfence
    mov     rdi, [rbx + G_RX_DBA]
    mov     esi, r8d
    and     esi, r11d
    call    gv_wr32
.9: add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; gv_reap(): take back transmit buffers (gvnic.s). Leaf; clobbers rax, rcx,
; rdx, rsi, rdi, r8-r11.
; ----------------------------------------------------------------------------
gv_reap:
    test    qword [rbx + G_MODE], MODE_DQO
    jnz     .2
    mov     rax, [rbx + G_TX_EVT]
    mov     eax, [rax]
    bswap   eax
    mov     rcx, [rbx + G_TX_CONS]
    mov     rdx, [rbx + G_TX_PROD]
    mov     esi, eax
    sub     esi, ecx                    ; newly finished
    mov     edi, edx
    sub     edi, ecx                    ; in flight
    cmp     esi, edi
    ja      .1                          ; more than was sent: not believed
    add     rcx, rsi
    mov     [rbx + G_TX_CONS], rcx
.1: ret
.2: mov     r8, [rbx + G_TX_CMPL]
    mov     r9, [rbx + G_TX_N]
    mov     r10, [rbx + G_TX_DONE]
    mov     r11, [rbx + G_TX_FILL]
.3: lea     rax, [r9 - 1]
    and     rax, r10
    lea     rcx, [r8 + rax * 8]
    movzx   edx, byte [rcx + 1]
    mov     esi, edx
    shr     esi, 7                      ; generation
    xor     eax, eax
    test    r10, r9
    setnz   al                          ; odd pass over the ring
    cmp     esi, eax
    je      .9                          ; not written yet
    inc     r10
    shr     edx, 3
    and     edx, 7                      ; type
    movzx   esi, word [rcx + 2]         ; tag
    xor     edi, edi                    ; 1: a miss, not the end of the packet
    cmp     edx, 1
    jne     .30
    mov     edi, 1
    jmp     .4
.30:
    lea     eax, [rdx - 2]
    cmp     eax, 1
    jbe     .31
    STAT    ST_TX_OTHER
    jmp     .3
.31:
    test    esi, 0x8000
    jz      .4
    xor     edi, edi                    ; a packet completion with the miss bit in the tag
    cmp     edx, 2
    sete    dil
    and     esi, 0x7FFF
.4: mov     edx, esi
    and     edx, 63                     ; buffer number
    cmp     rdx, r11
    jae     .5
    mov     rax, [rbx + G_TX_BUSY]
    bt      rax, rdx
    jnc     .5                          ; not one the device holds
    movzx   eax, word [rbx + G_TX_GEN + rdx * 2]
    mov     ecx, esi
    shr     ecx, 6
    cmp     eax, ecx
    jne     .5                          ; an earlier use of the buffer
    mov     rax, [rbx + G_TX_MISS]
    test    edi, edi
    jz      .41
    bts     rax, rdx
    mov     [rbx + G_TX_MISS], rax
    STAT    ST_TX_MISS
    jmp     .3
.41:
    btr     rax, rdx
    mov     [rbx + G_TX_MISS], rax
    mov     rax, [rbx + G_TX_BUSY]
    btr     rax, rdx
    mov     [rbx + G_TX_BUSY], rax
    mov     rax, [rbx + G_TX_CONS]
    lea     rcx, [r11 - 1]
    and     rcx, rax
    mov     [rbx + G_TX_TAGS + rcx], dl ; free again
    inc     rax
    mov     [rbx + G_TX_CONS], rax
    jmp     .3
.5: STAT    ST_TX_STALE
    jmp     .3
.9: mov     [rbx + G_TX_DONE], r10
    ret

; gv_tx_expire(rdi = now): DQO buffers taken back after a miss with no end
; (TX_REINJECT_NS) or no completion at all (TX_LOST_NS). Leaf.
gv_tx_expire:
    mov     r11, [rbx + G_TX_FILL]
    xor     edx, edx
.1: cmp     rdx, r11
    jae     .9
    mov     rax, [rbx + G_TX_BUSY]
    bt      rax, rdx
    jnc     .8
    mov     rcx, rdi
    sub     rcx, [rbx + G_TX_AT + rdx * 8]  ; age
    mov     r8, [rbx + G_TX_MISS]
    mov     r9, TX_LOST_NS
    cmp     rcx, r9
    jae     .3
    bt      r8, rdx
    jnc     .8
    cmp     rcx, TX_REINJECT_NS
    jb      .8
    STAT    ST_TX_REINJECT
    jmp     .4
.3: STAT    ST_TX_LOST
.4: btr     r8, rdx
    mov     [rbx + G_TX_MISS], r8
    btr     rax, rdx
    mov     [rbx + G_TX_BUSY], rax
    mov     rax, [rbx + G_TX_CONS]
    lea     rcx, [r11 - 1]
    and     rcx, rax
    mov     [rbx + G_TX_TAGS + rcx], dl
    inc     rax
    mov     [rbx + G_TX_CONS], rax
.8: inc     rdx
    jmp     .1
.9: ret

; ----------------------------------------------------------------------------
; gvnic_tx(rdi = frame, rsi = length) -> rax = 0 queued, 1 dropped (gvnic.s)
; ----------------------------------------------------------------------------
gvnic_tx:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    lea     rbx, [rel g_gv]
    mov     r12, rdi
    mov     r13, rsi
    cmp     qword [rbx + G_UP], 0
    je      .8
    test    r13, r13
    jz      .8
    cmp     r13, BUF_SIZE
    ja      .8
    call    gv_reap
    xor     r14d, r14d                  ; deadline, once waiting
.1: mov     rax, [rbx + G_TX_PROD]
    sub     rax, [rbx + G_TX_CONS]
    cmp     rax, [rbx + G_TX_FILL]
    jb      .3
    call    plat_clock_ns               ; every buffer is with the device: give it TX_WAIT_NS
    test    r14, r14
    jnz     .2
    lea     r14, [rax + TX_WAIT_NS]
.2: cmp     rax, r14
    jae     .8
    test    qword [rbx + G_MODE], MODE_DQO
    jz      .21
    call    gv_rearm
.21:
    call    gv_reap
    jmp     .1
.3: mov     r14, [rbx + G_TX_PROD]
    mov     rax, [rbx + G_TX_FILL]
    dec     rax
    and     rax, r14
    movzx   r15d, byte [rbx + G_TX_TAGS + rax]  ; buffer number
    mov     rdi, r15
    shl     rdi, 11
    add     rdi, [rbx + G_TX_BUFS]
    mov     rsi, r12
    mov     rdx, r13
    call    k_memcpy
    call    plat_clock_ns
    mov     [rbx + G_TX_AT + r15 * 8], rax
    STAT    ST_TX
    mov     rbp, [rbx + G_TX_N]
    dec     rbp                         ; ring mask
    mov     rax, r14
    and     rax, rbp
    shl     rax, 4
    add     rax, [rbx + G_TX_DESC]
    mov     rcx, r15
    shl     rcx, 11
    add     rcx, [rbx + G_TX_QBASE]
    inc     r14
    test    qword [rbx + G_MODE], MODE_DQO
    jnz     .4
    mov     dword [rax], 0x01000000     ; standard descriptor, 1 in the packet
    mov     edx, r13d
    xchg    dl, dh
    mov     [rax + 4], dx
    mov     [rax + 6], dx
    bswap   rcx
    mov     [rax + 8], rcx
    mov     esi, r14d
    bswap   esi
    jmp     .5
.4: mov     [rax], rcx
    mov     dword [rax + 8], 0x2C       ; dtype 0x0c, end of packet
    movzx   edx, word [rbx + G_TX_GEN + r15 * 2]
    inc     edx
    and     edx, 0x1FF
    mov     [rbx + G_TX_GEN + r15 * 2], dx
    shl     edx, 6
    or      edx, r15d                   ; tag: buffer number, and which use of it
    mov     [rax + 12], dx
    mov     [rax + 14], r13w
    mov     rdx, [rbx + G_TX_BUSY]
    bts     rdx, r15
    mov     [rbx + G_TX_BUSY], rdx
    mov     esi, r14d
    and     esi, ebp
.5: mov     [rbx + G_TX_PROD], r14
    mfence
    mov     rdi, [rbx + G_TX_DBA]
    call    gv_wr32
    xor     eax, eax
    jmp     .9
.8: STAT    ST_TX_REFUSED
    mov     eax, 1
.9: add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; gvnic_rx(rdi = buffer) -> rax = frame length, 0 if none (gvnic.s).
; r12 = buffer, r13 = ring index / where the frame starts, r14 = length,
; r15 = buffer number, rbp = completions looked at, [rsp] = looked again
; ----------------------------------------------------------------------------
gvnic_rx:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 24
    lea     rbx, [rel g_gv]
    mov     r12, rdi
    mov     qword [rsp], 0
    cmp     qword [rbx + G_UP], 0
    je      .idle
    mov     ebp, 64
.next:
    mov     rax, [rbx + G_RX_N]
    mov     rcx, [rbx + G_RX_DONE]
    lea     rdx, [rax - 1]
    and     rdx, rcx                    ; ring index
    mov     r13, rdx
    mov     rsi, [rbx + G_RX_CMPL]
    test    qword [rbx + G_MODE], MODE_DQO
    jnz     .dqo
    shl     rdx, 6
    add     rsi, rdx
    movzx   edx, byte [rsi + 63]
    and     edx, 7
    mov     rdi, [rbx + G_RX_SEQ]
    cmp     edx, edi
    jne     .idle
    inc     edi
    mov     edx, 1
    cmp     edi, 8
    cmovae  edi, edx
    mov     [rbx + G_RX_SEQ], rdi
    movzx   r14d, word [rsi + 60]
    rol     r14w, 8                     ; length with the pad
    movzx   eax, byte [rsi + 62]
    inc     rcx
    mov     [rbx + G_RX_DONE], rcx
    mov     [rbx + G_RX_CONS], rcx      ; in order: the buffer is free again
    mov     rdx, [rbx + G_RX_FILL]
    dec     rdx
    and     rdx, r13
    mov     r15, rdx                    ; buffer number
    mov     r8d, eax
    shr     r8d, 5
    and     r8d, 1                      ; continues
    mov     r9d, eax
    shr     r9d, 3
    and     r9d, 1                      ; error
    mov     r13d, GQI_RX_PAD
    jmp     .have
.dqo:
    shl     rdx, 5
    add     rsi, rdx
    movzx   edx, word [rsi + 4]
    mov     edi, edx
    shr     edi, 14
    and     edi, 1                      ; generation
    xor     r8d, r8d
    test    rcx, rax
    setnz   r8b
    cmp     edi, r8d
    je      .idle
    inc     rcx
    mov     [rbx + G_RX_DONE], rcx
    movzx   r15d, word [rsi + 12]       ; buffer number
    movzx   eax, byte [rsi + 1]
    movzx   edi, byte [rsi + 8]
    mov     r10, [rbx + G_RX_FILL]
    cmp     r15, r10
    jae     .unknown                    ; not a buffer of ours
    mov     r11, [rbx + G_RX_BUSY]
    bt      r11, r15
    jnc     .unknown                    ; not one the device holds
    btr     r11, r15
    mov     [rbx + G_RX_BUSY], r11
    mov     r11, [rbx + G_RX_CONS]
    lea     r9, [r10 - 1]
    and     r9, r11
    mov     [rbx + G_RX_TAGS + r9], r15b    ; free again (offered by the next refill)
    inc     r11
    mov     [rbx + G_RX_CONS], r11
    and     edx, 0x3FFF
    mov     r14d, edx
    mov     r8d, edi
    shr     r8d, 1
    and     r8d, 1
    xor     r8d, 1                      ; continues
    mov     r9d, eax
    shr     r9d, 2
    and     r9d, 1                      ; error
    xor     r13d, r13d
.have:
    mov     rax, [rbx + G_RX_SKIP]
    mov     [rbx + G_RX_SKIP], r8
    mov     edi, ST_RX_ERROR
    test    r9d, r9d
    jnz     .note
    or      eax, r8d
    mov     edi, ST_RX_MULTI
    test    eax, eax
    jnz     .note
    mov     edi, ST_RX_LENGTH
    cmp     r14d, BUF_SIZE
    ja      .note
    cmp     r14, r13
    jbe     .note
    sub     r14, r13
    mov     rsi, r15
    shl     rsi, 11
    add     rsi, [rbx + G_RX_BUFS]
    add     rsi, r13
    mov     rdi, r12
    mov     rdx, r14
    call    k_memcpy
    call    gv_refill
    STAT    ST_RX
    mov     rax, r14
    jmp     .ret
.unknown:
    mov     edi, ST_RX_UNKNOWN
    mov     r14, r15
.note:
    mov     rsi, r14                    ; bytes, or the buffer number
    call    gv_note
    dec     ebp
    jnz     .next
.idle:
    cmp     qword [rbx + G_UP], 0
    je      .i1
    call    gv_refill
.i1:
    call    plat_clock_ns
    mov     r13, rax
    cmp     qword [rbx + G_UP], 0
    je      .i2
    test    qword [rbx + G_MODE], MODE_DQO
    jz      .i2
    cmp     r13, [rbx + G_REARM_AT]
    jb      .i2
    lea     rax, [r13 + REARM_NS]
    mov     [rbx + G_REARM_AT], rax
    call    gv_rearm
    STAT    ST_REARM
    cmp     qword [rsp], 0              ; the device may write completions out as
    jne     .i2                         ; it is re-armed: look once more
    mov     qword [rsp], 1
    mov     ebp, 64
    jmp     .next
.i2:
    cmp     r13, [rbx + G_WD_AT]
    jb      .i3
    mov     rdi, r13
    call    gv_watch
.i3:
    xor     eax, eax
.ret:
    add     rsp, 24
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; gv_watch(rdi = now): once a second. A device whose admin queue register
; reads 0 has been reset by the host: everything is set up again, in the
; format that was running, up to MAX_RETRIES times.
; ----------------------------------------------------------------------------
gv_watch:
    push    r12
    mov     r12, rdi
    lea     rax, [r12 + WATCH_NS]
    mov     [rbx + G_WD_AT], rax
    cmp     qword [rbx + G_UP], 0
    je      .1
    test    qword [rbx + G_MODE], MODE_DQO
    jz      .0
    call    gv_reap                     ; what has completed is not expired
    mov     rdi, r12
    call    gv_tx_expire
.0: mov     edi, R_ADMIN_PFN
    call    gv_crd
    test    eax, eax
    jnz     .9
    mov     qword [rbx + G_UP], 0
    mov     qword [rbx + G_RETRIES], 0
    KPUTS   `gvnic: the device was reset by the host; starting it again\n`
.1: mov     rax, [rbx + G_RETRIES]
    cmp     rax, MAX_RETRIES
    jae     .9
    inc     rax
    mov     [rbx + G_RETRIES], rax
    call    gv_reset
    test    eax, eax
    jnz     .2
    call    gv_admin_enable
    call    gv_up
    test    eax, eax
    jnz     .2
    mov     qword [rbx + G_RETRIES], 0
    STAT    ST_RESTART
    KPUTS   `gvnic: up again\n`
    jmp     .9
.2: cmp     qword [rbx + G_RETRIES], MAX_RETRIES
    jb      .9
    KPUTS   `gvnic: not started again after 5 attempts; the network is down\n`
.9: pop     r12
    ret

; gv_note(edi = ST_RX_* counter, rsi = value): count a dropped receive
; completion; the first four of each kind are said on the console
gv_note:
    push    r12
    push    r13
    sub     rsp, 8
    mov     r12d, edi
    mov     r13, rsi
    lea     rax, [rel gvnic_stat]
    mov     rcx, [rax + r12 * 8]
    inc     rcx
    mov     [rax + r12 * 8], rcx
    cmp     rcx, 4
    ja      .1
    KPUTS   "gvnic: receive completion dropped: "
    lea     rax, [rel gv_stat_names]
    mov     rdi, [rax + r12 * 8]
    call    kputs
    KPUTS   ", value "
    mov     rdi, r13
    call    kputx
    KPUTS   `\n`
.1: add     rsp, 8
    pop     r13
    pop     r12
    ret

; gvnic_json(): NIC interface entry: ,"queue_format":"..",<counters> for
; /v1/internal/boot (ob_* of http.asm)
gvnic_json:
    push    rbx
    push    r12
    sub     rsp, 8
    lea     rbx, [rel g_gv]
    lea     rdi, [rel s_j_format]
    call    ob_s
    mov     rax, [rbx + G_MODE]
    lea     rcx, [rel gv_names]
    mov     rdi, [rcx + rax * 8]
    call    ob_s
    lea     rdi, [rel s_j_flight]
    call    ob_s
    mov     rdi, [rbx + G_TX_PROD]
    sub     rdi, [rbx + G_TX_CONS]
    call    ob_u
    lea     rdi, [rel s_j_rxout]
    call    ob_s
    mov     rdi, [rbx + G_RX_PROD]
    sub     rdi, [rbx + G_RX_CONS]
    call    ob_u
    xor     r12d, r12d
.1: lea     rdi, [rel s_j_comma]
    call    ob_s
    lea     rax, [rel gv_stat_names]
    mov     rdi, [rax + r12 * 8]
    call    ob_s
    lea     rdi, [rel s_j_colon]
    call    ob_s
    lea     rax, [rel gvnic_stat]
    mov     rdi, [rax + r12 * 8]
    call    ob_u
    inc     r12
    cmp     r12, ST_COUNT
    jb      .1
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; gv_ladder(rdi = first rung of gv_order to try) -> 0 with queues running, 1
; if no format from that rung on is offered or none of them started. An
; attempt after the first resets the device.
; r12 = rung, r13 = commands since the hand-over, r14 = option id, r15 = mode
; ----------------------------------------------------------------------------
gv_ladder:
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, [rbx + G_APROD]
.5: cmp     r12, 4
    jb      .51
    mov     eax, 1
    jmp     .9
.51:
    lea     rax, [rel gv_order]
    movzx   r14d, byte [rax + r12 * 2]
    movzx   r15d, byte [rax + r12 * 2 + 1]
    mov     rax, [rbx + G_FORCE]
    test    rax, rax
    jz      .52
    dec     rax
    cmp     rax, r15
    jne     .7
    jmp     .6
.52:
    mov     rax, [rbx + G_OPTS]
    test    rax, OPT_FORMATS
    jnz     .53
    test    r12, r12                    ; nothing offered: the original format only
    jnz     .7
    jmp     .6
.53:
    bt      rax, r14
    jnc     .7
.6: cmp     r13, 1                      ; only DESCRIBE so far: nothing to undo
    jbe     .61
    mov     qword [rbx + G_UP], 0
    call    gv_reset
    test    eax, eax
    jnz     .62
    call    gv_admin_enable
.61:
    mov     r13d, 2
    mov     [rbx + G_MODE], r15
    mov     [rbx + G_RUNG], r12
    TRACE   "queue format tried (0 GQI-RDA, 1 GQI-QPL, 2 DQO-RDA, 3 DQO-QPL)", r15
    call    gv_up
    test    eax, eax
    jz      .8
    SAY     "queue format did not start (0 GQI-RDA, 1 GQI-QPL, 2 DQO-RDA, 3 DQO-QPL):", r15
    jmp     .7
.62:
    SAY     "FAILED: the device did not come out of reset", 0
    mov     eax, 1
    jmp     .9
.7: inc     r12
    jmp     .5
.8: KPUTS   "gvnic: up, queue format "
    lea     rax, [rel gv_names]
    mov     rdi, [rax + r15 * 8]
    call    kputs
    KPUTS   ", MTU "
    mov     rdi, [rel g_nic_mtu]
    call    kputu
    KPUTS   ", ring entries TX "
    mov     rdi, [rbx + G_TX_N]
    call    kputu
    KPUTS   " RX "
    mov     rdi, [rbx + G_RX_N]
    call    kputu
    KPUTS   `\n`
    xor     eax, eax
.9: add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; gvnic_retry(): NIC interface entry, called when the card started and then
; nothing came back from the network. -> rax = 0 if the next queue format the
; device offers is running instead, 1 if there is none (or gvnic= named one).
gvnic_retry:
    push    rbx
    lea     rbx, [rel g_gv]
    mov     eax, 1
    cmp     qword [rbx + G_FORCE], 0
    jne     .9
    cmp     qword [rbx + G_UP], 0
    je      .9
    KPUTS   `gvnic: nothing received in this queue format; trying the next one offered\n`
    mov     rdi, [rbx + G_RUNG]
    inc     rdi
    call    gv_ladder
    test    eax, eax
    jz      .9
    cmp     qword [rbx + G_UP], 0
    je      .1
    KPUTS   `gvnic: no other queue format is offered\n`
    jmp     .2                          ; the one that was running stays
.1: KPUTS   `gvnic: FAILED: no other queue format started; the network is down\n`
.2: mov     eax, 1
.9: pop     rbx
    ret

; gv_strcaseeq(rdi, rsi) -> eax = 1 if equal but for ASCII case. Leaf.
gv_strcaseeq:
.l: movzx   eax, byte [rdi]
    movzx   ecx, byte [rsi]
    lea     edx, [rax - 'A']
    cmp     edx, 25
    ja      .a
    or      eax, 0x20
.a: lea     edx, [rcx - 'A']
    cmp     edx, 25
    ja      .b
    or      ecx, 0x20
.b: cmp     eax, ecx
    jne     .no
    test    eax, eax
    jz      .yes
    inc     rdi
    inc     rsi
    jmp     .l
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; gvnic_start(rdi = register BAR, rsi = doorbell BAR, rdx = its size)
;   -> rax = 0 when the card can send and receive, 1 otherwise (reason printed)
; ----------------------------------------------------------------------------
gvnic_start:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 8
    lea     rbx, [rel g_gv]
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     rdi, rbx
    xor     esi, esi
    mov     edx, G_SIZE
    call    k_memset
    mov     [rbx + G_CFG], r12
    mov     [rbx + G_DB], r13
    mov     [rbx + G_DBSIZE], r14
    mov     edi, R_DEVSTAT
    call    gv_crd
    TRACE   "device status", rax
    mov     edi, R_MAX_TXQ
    call    gv_crd
    TRACE   "TX queues offered", rax
    mov     edi, R_MAX_RXQ
    call    gv_crd
    TRACE   "RX queues offered", rax
    mov     edi, R_ADMIN_PFN
    call    gv_crd
    TRACE   "admin queue page register as found", rax
    ; ---- gvnic= in LLM.CFG ----
    mov     r12, [rel g_cfg + CFG_GVNIC]
    test    r12, r12
    jz      .2
    xor     r13d, r13d
.1: lea     rax, [rel gv_names]
    mov     rsi, [rax + r13 * 8]
    mov     rdi, r12
    call    gv_strcaseeq
    test    eax, eax
    jnz     .11
    inc     r13
    cmp     r13, 4
    jb      .1
    KPUTS   `gvnic: gvnic= is none of gqi-rda, gqi-qpl, dqo-rda, dqo-qpl; ignored\n`
    jmp     .2
.11:
    inc     r13
    mov     [rbx + G_FORCE], r13
.2: mov     edi, 4096
    call    DMA_ALLOC
    test    rax, rax
    jz      .nomem
    mov     [rbx + G_ADMIN], rax
    mov     edi, 4096
    call    DMA_ALLOC
    test    rax, rax
    jz      .nomem
    mov     [rbx + G_SCRATCH], rax
    ; ---- reset, admin queue, descriptor: several tries ----
    xor     r12d, r12d
.3: call    gv_reset
    test    eax, eax
    jnz     .31
    call    gv_admin_enable
    call    gv_describe
    test    eax, eax
    jz      .4
.31:
    inc     r12
    cmp     r12, 3
    jb      .3
    mov     edi, R_DEVSTAT
    call    gv_crd
    SAY     "FAILED: no device description after 3 tries; device status", rax
    jmp     .fail
.4: SAY     "options offered (bit 2 GQI-RDA, 3 GQI-QPL, 4 DQO-RDA, 7 DQO-QPL)", [rbx + G_OPTS]
    call    gv_alloc
    test    eax, eax
    jnz     .fail
    xor     edi, edi                    ; the first format that starts
    call    gv_ladder
    test    eax, eax
    jz      .9
    SAY     "FAILED: no queue format started; options offered", [rbx + G_OPTS]
    jmp     .fail
.nomem:
    SAY     "FAILED: out of memory", 0
.fail:
    mov     qword [rbx + G_UP], 0
    mov     eax, 1
.9: add     rsp, 8
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; gv_msix(rdi = function's page): MSI-X on, every vector aimed at a spare page
; of RAM (iPXE's dummy target on x86), the two queue vectors unmasked. Nothing
; is taken as an interrupt; a DQO device writes its completions out when it
; asserts one. Without the capability the driver goes on.
; r12 = page, r13 = capability (then the vector), r14 = vectors, r15 = table,
; rbp = target, [rsp] = message control, [rsp + 8] = BAR, then cap offset
; ----------------------------------------------------------------------------
gv_msix:
    push    r12
    push    r13
    push    r14
    push    r15
    push    rbp
    sub     rsp, 16
    mov     r12, rdi
    test    byte [r12 + 6], 0x10
    jz      .none                       ; no capability list
    movzx   eax, byte [r12 + 0x34]
    mov     ecx, 48
.1: and     eax, 0xFC
    jz      .none
    lea     r13, [r12 + rax]
    cmp     byte [r13], 0x11            ; MSI-X
    je      .2
    movzx   eax, byte [r13 + 1]
    dec     ecx
    jnz     .1
    jmp     .none
.2: movzx   eax, word [r13 + 2]         ; message control
    mov     [rsp], rax
    and     eax, 0x7FF
    inc     eax
    mov     r14, rax                    ; vectors
    mov     eax, [r13 + 4]              ; table: BAR number and offset
    mov     ecx, eax
    and     ecx, 7
    mov     [rsp + 8], rcx
    and     eax, 0xFFFFFFF8
    mov     r15, rax
    mov     edi, 'MCFG'                 ; sizes only through ECAM
    call    acpi_find
    test    rax, rax
    jz      .21
    mov     rdi, r12
    mov     rsi, [rsp + 8]
    call    pci_bar_size
    test    rax, rax
    jz      .21                         ; size not known: not checked
    mov     rcx, r14
    shl     rcx, 4
    add     rcx, r15
    cmp     rcx, rax
    jbe     .21
    SAY     "the MSI-X table does not fit its BAR; MSI-X left off. Vectors", r14
    jmp     .9
.21:
    mov     rdi, r12
    mov     rsi, [rsp + 8]
    call    pci_bar
    test    rax, rax
    jnz     .3
    SAY     "the BAR of the MSI-X table is not assigned; MSI-X left off. Table word", r15
    jmp     .9
.3: add     r15, rax
%ifdef BM_CVM
    mov     rdi, r15                    ; (elsewhere it is in the map already)
    mov     rsi, r14
    shl     rsi, 4
    call    plat_map_mmio
    test    rax, rax
    jnz     .nomem
%endif
    mov     rax, r13
    sub     rax, r12
    mov     [rsp + 8], rax              ; the capability's offset
    mov     edi, 4096
    call    DMA_ALLOC
    mov     rbp, rax
    test    rax, rax
    jz      .nomem
    DEV_ADDR rbp
    SAY     "MSI-X messages go to a spare page at", rbp
    xor     r13d, r13d
.6: mov     rdi, r13                    ; [PCI] entry: address low, high, data, control
    shl     rdi, 4
    add     rdi, r15
    mov     esi, ebp
    call    gv_wr32
    mov     rdi, r13
    shl     rdi, 4
    lea     rdi, [r15 + rdi + 4]
    mov     rsi, rbp
    shr     rsi, 32
    call    gv_wr32
    mov     rdi, r13
    shl     rdi, 4
    lea     rdi, [r15 + rdi + 8]
    mov     esi, r13d
    call    gv_wr32
    mov     rdi, r13
    shl     rdi, 4
    lea     rdi, [r15 + rdi + 12]
    xor     esi, esi
    cmp     r13, 2                      ; vectors 0 and 1: the TX and RX blocks
    setae   sil                         ; the others stay masked
    call    gv_wr32
    inc     r13
    cmp     r13, r14
    jb      .6
    mov     rdx, [rsp]
    and     edx, ~0x4000                ; function mask off
    or      edx, 0x8000                 ; MSI-X on
    mov     rdi, r12
    mov     rsi, [rsp + 8]
    add     esi, 2
    call    pci_write16
    SAY     "MSI-X vectors", r14
    jmp     .9
.nomem:
    SAY     "no memory for MSI-X: DQO completions may arrive late. Vectors", r14
    jmp     .9
.none:
    movzx   eax, word [r12 + 6]
    SAY     "no MSI-X capability: DQO completions may arrive late. PCI status", rax
.9: add     rsp, 16
    pop     rbp
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    ret

; ----------------------------------------------------------------------------
; gvnic_probe(): NIC interface entry. -> rax = 0 if a gVNIC function is up, 1
; if there is none, 2 if one was found and could not be started (said why).
; rbx = the function's page, r12 = bus/dev/fn, r13 = register BAR,
; r14 = doorbell BAR, r15 = its size
; ----------------------------------------------------------------------------
gvnic_probe:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     edi, 0x1AE0
    lea     rsi, [rel gv_ids]
    call    pci_find
    test    rax, rax
    jnz     .1
    mov     eax, 1
    jmp     .9
.1: mov     rbx, rax
    mov     rdi, rbx
    call    pci_bdf
    mov     r12, rax
    SAY     "PCI function (bus/dev/fn)", r12
    movzx   eax, byte [rbx + 8]
    TRACE   "PCI revision", rax
    mov     rdi, rbx                    ; BARs the firmware left at 0 (none on GCP so far)
    call    pci_assign_bars
    mov     rdi, rbx
    xor     esi, esi
    call    pci_bar
    mov     r13, rax
    mov     rdi, rbx
    mov     esi, 2
    call    pci_bar
    mov     r14, rax
    SAY     "register BAR", r13
    SAY     "doorbell BAR", r14
    test    r13, r13
    jz      .2
    test    r14, r14
    jnz     .3
.2: SAY     "FAILED: a BAR is not assigned", 0
    mov     eax, 2
    jmp     .9
.3: xor     r15d, r15d                  ; sizes only through ECAM (pci.asm)
    mov     edi, 'MCFG'
    call    acpi_find
    test    rax, rax
    jz      .4
    mov     rdi, rbx
    mov     esi, 2
    call    pci_bar_size
    mov     r15, rax
.4: TRACE   "doorbell BAR size", r15
    mov     rdi, r13                    ; both BARs uncacheable, wherever they are
    mov     esi, 1 << 20
    call    plat_map_mmio
    test    rax, rax
    jnz     .nomap
    test    r15, r15                    ; no size: what is mapped of it, so that no doorbell is outside of that
    jnz     .41
    mov     r15d, 1 << 20
.41:
    mov     rdi, r14
    mov     rsi, r15
    call    plat_map_mmio
    test    rax, rax
    jnz     .nomap
    mov     rdi, rbx
    call    pci_enable
    mov     rdi, rbx
    call    gv_msix
    mov     rdi, r13
    mov     rsi, r14
    mov     rdx, r15
    call    gvnic_start
    test    eax, eax
    jz      .9
    mov     eax, 2
    jmp     .9
.nomap:
    SAY     "FAILED: the BARs could not be mapped", 0
    mov     eax, 2
.9: pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

section .data
align 8
gv_names:       dq s_m0, s_m1, s_m2, s_m3   ; by mode
gv_stat_names:  dq s_st0, s_st1, s_st2, s_st3, s_st4, s_st5, s_st6, s_st7, s_st8, s_st9
                dq s_st10, s_st11, s_st12, s_st13

section .rodata
gv_order:       db OPT_GQI_QPL, MODE_QPL, OPT_GQI_RDA, 0
                db OPT_DQO_QPL, MODE_DQO | MODE_QPL, OPT_DQO_RDA, MODE_DQO
align 2
gv_ids:         dw 0x0042, 0
s_m0:           db "GQI-RDA", 0
s_m1:           db "GQI-QPL", 0
s_m2:           db "DQO-RDA", 0
s_m3:           db "DQO-QPL", 0
s_st0:          db "rx_frames", 0
s_st1:          db "rx_dropped_error", 0
s_st2:          db "rx_dropped_several_buffers", 0
s_st3:          db "rx_dropped_length", 0
s_st4:          db "rx_dropped_unknown_buffer", 0
s_st5:          db "tx_frames", 0
s_st6:          db "tx_refused", 0
s_st7:          db "tx_stale_completions", 0
s_st8:          db "tx_miss_completions", 0
s_st9:          db "tx_taken_back_after_miss", 0
s_st10:         db "tx_taken_back_no_completion", 0
s_st11:         db "interrupt_rearms", 0
s_st12:         db "restarts_after_host_reset", 0
s_st13:         db "tx_other_completions", 0
s_j_format:     db `,"queue_format":"`, 0
s_j_flight:     db `","tx_in_flight":`, 0
s_j_rxout:      db `,"rx_buffers_offered":`, 0
s_j_comma:      db `,"`, 0
s_j_colon:      db `":`, 0
s_gvnic:        db "gvnic: ", 0
s_sp:           db " ", 0
s_nl:           db 10, 0
s_nl_indent:    db 10, "  ", 0
s_admin_to:     db "FAILED: admin command timed out, device status", 0
s_admin_bad:    db "admin command refused, status", 0
s_d_cmd:        db "admin command", 0
s_d_rsp:        db "admin command as answered", 0

section .bss
alignb 16
gvnic_mac:      resb 8
gvnic_stat:     resq ST_COUNT
g_gv:           resb G_SIZE
