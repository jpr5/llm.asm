; ============================================================================
; hv_mock.asm -- off-hardware test of platform/vmbus.asm, netvsc.asm,
; hv_ic.asm and the Hyper-V side of power.asm (Linux x86-64 user program,
; driven by aarch64/baremetal/tests/hv_test.py --arch x86, which plays the
; Hyper-V host). A port of aarch64/baremetal/tests/hv_mock.s.
;
; The driver objects are linked unchanged (the default platform objects, or
; with BM_CVM those of the confidential VM image: outside an isolated guest
; their CVM paths stay dormant, as on a normal VM). This file replaces the
; hypercall entry (hv_hvc and the hypercall page of platform/hv_call.asm)
; and the platform services under the drivers:
;
;   memory     plat_alloc hands out pages of a file mapped MAP_SHARED at
;              MEM_BASE (argv[1]). The Python side maps the same file, so a
;              guest physical address is MEM_BASE + file offset on both
;              sides, and the host model reads and writes the message page,
;              the ring buffers and the receive / send buffers in place.
;   hypercall  hv_hvc writes {control, input, output, 0, 0, 0, 0} (56 bytes)
;              to stdout and reads the answer {rax, -, -} (24 bytes) from
;              stdin: the record of the ARM mock, x86's registers in it.
;   MSRs       vmbus.asm reads and writes the synthetic registers with
;              rdmsr / wrmsr, which fault in a user program: a SIGSEGV
;              handler takes the fault, sends {0xFFFF0002, msr} (rdmsr) or
;              {0xFFFF0003, msr, value} (wrmsr) the same way, puts the value
;              read in edx:eax and steps over the instruction. Any other
;              fault ends the program (status 5) with its address.
;   detection  g_hv_on (vmbus.asm) is preset: this is Hyper-V, whatever
;              CPUID of the machine running the test says.
;   ACPI       acpi_find returns a FADT without a PM1 event block (as Azure's
;              generation 2 FADT has none to watch): power_init takes the
;              shutdown channel.
;
;
; With MOCK_TDX (hv_mock_tdx, the confidential VM image's objects) this is an
; Azure guest on Intel TDX under a paravisor: cvm_detect's findings are preset,
; hv_tdcall (platform/hv_tdcall.asm) sends {0xFFFF0004, r10, r11, rdx, r8, r12,
; r13} and takes {r10, r11}, the shared alias (1 << 46 + GPA) maps the same file,
; and a page made visible to the host can no longer be reached at its own address,
; as in a TD. NOT TDX: it shows what is asked of whom, by [linux]'s reading.
;
; Between hypercalls the program asks the Python side what to do next with
; a call no hypervisor has (control 0xFFFF0001: input = result of the last
; command, output = a second value) and gets {command, a, b}:
;   0 exit   1 netvsc_probe (second value: the MAC)   2 netvsc_rx into a
;   buffer whose address is the second value   3 netvsc_tx(a, b)
;   4 hv_ic_init   5 hv_ic_poll   6 power_init   7 power_poll
;   8 power_off: plat_exit ends the program after reporting 1 (onexit
;     poweroff) or 2 (reboot) as the last "result"
;   9 power_json: the text it appends (through ob_s / ob_u) is at the
;     address in the second value, its length the result
; The console goes to stderr.
; ============================================================================

bits 64
default rel

%include "bm.inc"

%define SYS_read        0
%define SYS_write       1
%define SYS_open        2
%define SYS_mmap        9
%define SYS_rt_sigaction 13
%define SYS_rt_sigreturn 15
%define SYS_exit        60
%define SIGSEGV         11
%define SA_SIGINFO      4
%define SA_RESTORER     0x04000000
%define SA_NODEFER      0x40000000
%define MEM_BASE        0x20000000
%define MEM_SIZE        16 * 1048576
%define HEAP_START      MEM_BASE + 0x10000      ; below: the test's own scratch
%define CALL_NEXT       0xFFFF0001
%define CALL_RDMSR      0xFFFF0002
%define CALL_WRMSR      0xFFFF0003
%define CALL_TDCALL     0xFFFF0004
%define SYS_mprotect    10
%define ALIAS           (1 << 46)
%define HVCALL_VISIBILITY 0xDB
; ucontext_t: uc_flags 8, uc_link 8, uc_stack 24, then mcontext gregs[]
%define UC_GREGS        40
%define G_RDX           12
%define G_RAX           13
%define G_RCX           14
%define G_RIP           16

extern netvsc_probe, netvsc_rx, netvsc_tx, netvsc_mac
extern hv_ic_init, hv_ic_poll, power_init, power_poll, power_off, power_json
extern k_atou, g_hv_on
%ifdef MOCK_TDX
extern g_cvm_iso, g_cvm_cfg, g_cvm_tdx
%endif

section .text
global _start
global io_in16, io_out16                ; (the confidential VM image's power.asm)
global hv_hvc, hv_tdcall, hv_hypercall_page, acpi_find, plat_alloc, plat_clock_ns, plat_exit
global cfg_num, con_getc, kputs, kputx, kputu, ob_s, ob_u, g_cfg
; what cvm.asm takes from the platform (the BM_CVM objects)
global g_pml4, g_map_top, g_nx, g_mmap_buf, g_mmap_size, g_mmap_desc_size

; ---- the hypervisor ---------------------------------------------------------
; call7(rdi, rsi, rdx) -> rax, rdx = the answer's first two words (the third
; in m_b): one record out, one answer in. Clobbers rcx, rsi, rdi, r8-r11.
call7:
    push    rbx
    sub     rsp, 64
    mov     [rsp], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], rdx
    xor     eax, eax
    mov     [rsp + 24], rax
    mov     [rsp + 32], rax
    mov     [rsp + 40], rax
    mov     [rsp + 48], rax
    mov     eax, SYS_write
    mov     edi, 1
    mov     rsi, rsp
    mov     edx, 56
    syscall
    cmp     rax, 56
    jne     dead
    xor     ebx, ebx                    ; bytes of the answer read
.rd:
    mov     eax, SYS_read
    xor     edi, edi
    lea     rsi, [rsp + rbx]
    mov     edx, 24
    sub     edx, ebx
    syscall
    test    rax, rax
    jle     dead
    add     rbx, rax
    cmp     rbx, 24
    jb      .rd
    mov     rax, [rsp + 16]
    mov     [rel m_b], rax
    mov     rax, [rsp]
    mov     rdx, [rsp + 8]
    add     rsp, 64
    pop     rbx
    ret
dead:                                   ; the other side is gone
    mov     eax, SYS_exit
    mov     edi, 4
    syscall

; hv_hvc(rdi = control, rsi = input or fast input, rdx = output or fast
; input) -> rax = status. Clobbers what the real one may (rcx, rdx, rsi,
; r8-r11).
hv_hvc:
%ifdef MOCK_TDX
    push    rdi
    push    rsi
    sub     rsp, 8
    call    call7
    add     rsp, 8
    pop     rsi
    pop     rdi
    cmp     di, HVCALL_VISIBILITY
    jne     .r
    test    ax, ax
    jnz     .r
    push    rbx                         ; done: those pages' own addresses are gone
    push    r12
    push    r13
    mov     rbx, rax
    mov     r12, rsi
    mov     r13, rdi
    shr     r13, 48                     ; start index
.p: mov     rax, rbx
    shr     rax, 32
    and     eax, 0xFFF
    cmp     r13, rax
    jae     .d
    mov     rdi, [r12 + 16 + r13 * 8]
    shl     rdi, 12
    mov     esi, 4096
    xor     edx, edx                    ; PROT_NONE
    mov     eax, SYS_mprotect
    syscall
    test    rax, rax
    jnz     dead
    inc     r13
    jmp     .p
.d: mov     rax, rbx
    pop     r13
    pop     r12
    pop     rbx
.r: ret
%else
    push    rdi
    call    call7
    pop     rdi
    ret
%endif

; hv_tdcall as platform/hv_tdcall.asm says
hv_tdcall:
    sub     rsp, 56 + 24 + 8
    mov     eax, CALL_TDCALL
    mov     [rsp], rax
    mov     [rsp + 8], rdi
    mov     [rsp + 16], rsi
    mov     [rsp + 24], rdx
    mov     [rsp + 32], rcx
    mov     [rsp + 40], r8
    mov     [rsp + 48], r9
    mov     eax, SYS_write
    mov     edi, 1
    mov     rsi, rsp
    mov     edx, 56
    syscall
    cmp     rax, 56
    jne     dead
    xor     r8d, r8d
.rd:
    xor     eax, eax                    ; SYS_read
    xor     edi, edi
    lea     rsi, [rsp + 56 + r8]
    mov     edx, 24
    sub     edx, r8d
    syscall
    test    rax, rax
    jle     dead
    add     r8, rax
    cmp     r8, 24
    jb      .rd
    mov     rax, [rsp + 56]
    mov     rdx, [rsp + 64]
    add     rsp, 56 + 24 + 8
    ret

; the SIGSEGV handler: rdi = signal, rsi = siginfo, rdx = ucontext
segv:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdx
    mov     r12, [rbx + UC_GREGS + G_RIP * 8]
    cmp     byte [r12], 0x0F
    jne     .crash
%ifdef MOCK_TDX
    cmp     byte [r12 + 1], 0x20        ; mov rax, cr3
    je      .cr3
    cmp     byte [r12 + 1], 0x22        ; mov cr3, rax
    je      .cr3
%endif
    cmp     byte [r12 + 1], 0x30        ; wrmsr
    je      .wr
    cmp     byte [r12 + 1], 0x32        ; rdmsr
    jne     .crash
    mov     edi, CALL_RDMSR
    mov     esi, [rbx + UC_GREGS + G_RCX * 8]
    xor     edx, edx
    call    call7
    mov     edx, eax                    ; edx:eax = the value
    shr     rax, 32
    xchg    eax, edx
    mov     [rbx + UC_GREGS + G_RAX * 8], rax
    mov     [rbx + UC_GREGS + G_RDX * 8], rdx
    jmp     .step
.wr:
    mov     edi, CALL_WRMSR
    mov     esi, [rbx + UC_GREGS + G_RCX * 8]
    mov     edx, [rbx + UC_GREGS + G_RDX * 8]
    shl     rdx, 32
    mov     eax, [rbx + UC_GREGS + G_RAX * 8]
    or      rdx, rax
    call    call7
    test    rax, rax                    ; nonzero: the register refuses the value
    jnz     .crash
.step:
    add     qword [rbx + UC_GREGS + G_RIP * 8], 2
    add     rsp, 8
    pop     r12
    pop     rbx
    ret
%ifdef MOCK_TDX
.cr3:
    inc     qword [rbx + UC_GREGS + G_RIP * 8]
    jmp     .step
%endif
.crash:
    lea     rdi, [rel s_crash]
    call    kputs
    mov     rdi, r12
    call    kputx
    lea     rdi, [rel s_nl]
    call    kputs
    mov     eax, SYS_exit
    mov     edi, 5
    syscall
restorer:
    mov     eax, SYS_rt_sigreturn
    syscall

; ---- platform stubs ---------------------------------------------------------
plat_alloc:                             ; page aligned, from the shared file (zero)
    lea     rax, [rdi + 0xFFF]
    and     rax, ~0xFFF
    mov     rcx, [rel m_heap]
    lea     rdx, [rcx + rax]
    cmp     rdx, MEM_BASE + MEM_SIZE
    ja      .no
    mov     [rel m_heap], rdx
    mov     rax, rcx
    ret
.no:
    xor     eax, eax
    ret
plat_clock_ns:                          ; 1 ms per call: timeouts end quickly
    mov     rax, [rel m_clock]
    add     rax, 1000000
    mov     [rel m_clock], rax
    ret
; acpi_find(edi = signature) -> rax = table or 0
acpi_find:
    xor     eax, eax
    cmp     edi, 'FACP'
    jne     .r
    lea     rax, [rel m_fadt]
.r: ret
; no port is used here: Hyper-V has the stop signal
io_in16:
io_out16:
    ud2
; plat_exit: report what onexit= asks for (1 poweroff, 2 anything else), then stop
plat_exit:
    and     rsp, -16
    mov     rax, [rel g_cfg + CFG_ONEXIT]
    mov     esi, 2
    test    rax, rax
    jz      .rep
    cmp     byte [rax], 'p'
    jne     .rep
    mov     esi, 1
.rep:
    mov     edi, CALL_NEXT
    xor     edx, edx
    call    call7
    mov     eax, SYS_exit
    xor     edi, edi
    syscall
con_getc:
    mov     rax, -1
    ret
cfg_num:
    test    rdi, rdi
    jnz     k_atou
    xor     eax, eax
    ret
; ob_s(rdi = string), ob_u(rdi = number): what http.asm offers power_json
ob_s:
    mov     rcx, [rel m_ob]
    mov     rdx, [rel m_ob_len]
.l: mov     al, [rdi]
    test    al, al
    jz      .d
    mov     [rcx + rdx], al
    inc     rdi
    inc     rdx
    jmp     .l
.d: mov     [rel m_ob_len], rdx
    ret
ob_u:
    sub     rsp, 40
    lea     rsi, [rsp + 31]
    mov     byte [rsi], 0
    mov     rax, rdi
    mov     ecx, 10
.l: xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .l
    mov     rdi, rsi
    call    ob_s
    add     rsp, 40
    ret
; console -> stderr. Clobber only rax, rcx, rdx, rsi, rdi, r8-r11.
kputs:
    mov     rsi, rdi
    xor     edx, edx
.n: cmp     byte [rsi + rdx], 0
    je      .w
    inc     rdx
    jmp     .n
.w: mov     eax, SYS_write
    mov     edi, 2
    syscall
    ret
kputu:                                  ; decimal
    sub     rsp, 40
    lea     rsi, [rsp + 32]
    mov     rax, rdi
    mov     ecx, 10
.l: xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .l
    lea     rdx, [rsp + 32]
    sub     rdx, rsi
    mov     eax, SYS_write
    mov     edi, 2
    syscall
    add     rsp, 40
    ret
kputx:                                  ; 16 hex digits
    sub     rsp, 24
    mov     ecx, 16
    lea     rsi, [rsp + 16]
.l: mov     eax, edi
    and     eax, 15
    cmp     eax, 10
    jb      .d
    add     eax, 'a' - 10 - '0'
.d: add     eax, '0'
    dec     rsi
    mov     [rsi], al
    shr     rdi, 4
    dec     ecx
    jnz     .l
    mov     eax, SYS_write
    mov     edi, 2
    mov     edx, 16
    syscall
    add     rsp, 24
    ret

; ---- the test program -------------------------------------------------------
_start:
    mov     r12, [rsp]                  ; argc
    mov     r13, [rsp + 16]             ; argv[1]: the memory file
    mov     r14, [rsp + 24]             ; argv[2]: trace= value, if any
    and     rsp, -16
    cmp     r12, 2
    jb      .bad
    mov     eax, SYS_open
    mov     rdi, r13
    mov     esi, 2                      ; O_RDWR
    xor     edx, edx
    syscall
    test    rax, rax
    js      .bad
    mov     r8, rax
    mov     eax, SYS_mmap
    mov     edi, MEM_BASE
    mov     esi, MEM_SIZE
    mov     edx, 3                      ; read | write
    mov     r10d, 0x11                  ; MAP_SHARED | MAP_FIXED
    xor     r9d, r9d
    syscall
    cmp     rax, MEM_BASE
    jne     .bad
%ifdef MOCK_TDX
    mov     eax, SYS_mmap               ; the shared alias: the same file (r8)
    mov     rdi, ALIAS + MEM_BASE
    mov     esi, MEM_SIZE
    mov     edx, 3
    mov     r10d, 0x11
    xor     r9d, r9d
    syscall
    test    rax, rax
    js      .bad
%endif
    mov     qword [rel m_heap], HEAP_START
    cmp     r12, 3
    jb      .notrace
    mov     [rel g_cfg + CFG_TRACE], r14
.notrace:
    mov     qword [rel g_hv_on], 1      ; Hyper-V
%ifdef MOCK_TDX
    mov     qword [rel g_cvm_iso], 1
    mov     dword [rel g_cvm_cfg], 1    ; a paravisor
    mov     dword [rel g_cvm_cfg + 4], 3 | 1 << 5 | 47 << 6 ; TDX, vTOM bit 47
    mov     qword [rel g_cvm_tdx], 1
    mov     qword [rel g_map_top], MEM_BASE + MEM_SIZE
    lea     rax, [rel m_pml4]
    mov     [rel g_pml4], rax
%endif
    lea     rax, [rel segv]             ; struct kernel_sigaction
    mov     [rel m_sa], rax
    mov     qword [rel m_sa + 8], SA_SIGINFO | SA_RESTORER | SA_NODEFER
    lea     rax, [rel restorer]
    mov     [rel m_sa + 16], rax
    mov     eax, SYS_rt_sigaction
    mov     edi, SIGSEGV
    lea     rsi, [rel m_sa]
    xor     edx, edx
    mov     r10d, 8
    syscall
    test    rax, rax
    jnz     .bad
    mov     edi, 4096
    call    plat_alloc
    mov     r15, rax                    ; receive buffer
    mov     edi, 4096
    call    plat_alloc
    mov     [rel m_ob], rax
    xor     ebx, ebx                    ; result of the last command
    xor     ebp, ebp                    ; second value
.next:
    mov     edi, CALL_NEXT
    mov     rsi, rbx
    mov     rdx, rbp
    call    call7                       ; rax = command, rdx = a
    mov     r12, rdx
    mov     r13, [rel m_b]              ; b
    xor     ebp, ebp
    test    rax, rax
    jz      .exit
    cmp     rax, 1
    je      .probe
    cmp     rax, 2
    je      .rx
    cmp     rax, 3
    je      .tx
    cmp     rax, 4
    je      .icinit
    cmp     rax, 5
    je      .icpoll
    cmp     rax, 6
    je      .pinit
    cmp     rax, 7
    je      .ppoll
    cmp     rax, 8
    je      .poff
    cmp     rax, 9
    je      .pjson
.bad:
    mov     edi, 3
    jmp     out
.probe:
    call    netvsc_probe
    mov     rbx, rax
    mov     rbp, [rel netvsc_mac]
    jmp     .next
.rx:
    mov     rdi, r15
    call    netvsc_rx
    mov     rbx, rax
    mov     rbp, r15
    jmp     .next
.tx:
    mov     rdi, r12
    mov     rsi, r13
    call    netvsc_tx
    mov     rbx, rax
    jmp     .next
.icinit:
    call    hv_ic_init
    mov     rbx, rax
    jmp     .next
.icpoll:
    call    hv_ic_poll
    mov     rbx, rax
    jmp     .next
.pinit:
    call    power_init
    xor     ebx, ebx
    jmp     .next
.ppoll:
    call    power_poll
    mov     rbx, rax
    jmp     .next
.pjson:
    mov     qword [rel m_ob_len], 0
    call    power_json
    mov     rbx, [rel m_ob_len]
    mov     rbp, [rel m_ob]
    jmp     .next
.poff:
    call    power_off
.exit:
    xor     edi, edi
out:
    mov     eax, SYS_exit
    syscall

section .text.hvpage progbits alloc exec nowrite align=4096
hv_hypercall_page:
    times 4096 db 0

section .rodata
s_crash:        db "hv_mock: fault at ", 0
s_nl:           db 10, 0

section .data
align 8
; FADT: only the fields power.asm reads; no PM1 event block
m_fadt:         db "FACP"
                dd 276
                times 268 db 0

section .bss
alignb 8
%ifdef MOCK_TDX
alignb 4096
m_pml4:         resb 4096
%endif
m_heap:         resq 1
m_clock:        resq 1
m_ob:           resq 1
m_ob_len:       resq 1
m_b:            resq 1
m_sa:           resq 4
g_cfg:          resq CFG_COUNT
g_pml4:         resq 1
g_map_top:      resq 1
g_nx:           resq 1
g_mmap_buf:     resq 1
g_mmap_size:    resq 1
g_mmap_desc_size: resq 1
