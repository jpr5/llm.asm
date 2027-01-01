; ============================================================================
; console.asm -- serial console after ExitBootServices: a 16550 UART.
;
; Where it is, first match:
;   uart=io:HEX | 8250:HEX | 8250w:HEX in LLM.CFG (I/O port, MMIO byte
;   registers, MMIO 32-bit registers)
;   the ACPI SPCR (interface type 0 or 1, 16550 / 16450; the address in
;   system I/O or memory space)
;   COM1, I/O port 0x3F8: what EC2, Azure, Google Cloud and QEMU give a
;   guest (ttyS0 on Linux)
; Registers in memory space have to lie where the firmware has no memory
; (fw_device), or what the image says would be written over the model or the
; image itself, after both were measured. A confidential VM has none.
; The port is set to 115200 8N1 with the FIFOs on and interrupts off. If no
; UART answers, output is dropped (an absent port reads 0xFF: "ready").
; ============================================================================

%include "bm.inc"

%define UART_IO         1
%define UART_MMIO8      2
%define UART_MMIO32     3

extern g_cfg, acpi_find, fw_device, k_strlen, k_atox, power_poll, power_off

section .text
global con_init, kputc, kwrite, kputs, kputu, kputx
%ifdef BM_PROMPT                        ; without the prompt nothing reads the console
global con_getc, con_readline
%endif
global g_uart_base, g_uart_type
%ifdef BM_CVM
extern g_tdx, g_sev, g_cvm_iso
%endif

; con_init()
con_init:
    push    rbx
    mov     qword [rel g_uart_type], UART_IO
    mov     qword [rel g_uart_base], 0x3F8
    lea     rax, [rel g_cfg]
    mov     rbx, [rax + CFG_UART]
    test    rbx, rbx
    jz      .spcr
    mov     eax, [rbx]
    and     eax, 0x00FFFFFF
    cmp     eax, 'io:'
    je      .ovr3
    cmp     eax, '825'
    jne     .spcr
    cmp     word [rbx + 3], '0:'
    je      .ovr8
    cmp     word [rbx + 3], '0w'
    jne     .spcr
    cmp     byte [rbx + 5], ':'
    jne     .spcr
    mov     ecx, UART_MMIO32
    lea     rdi, [rbx + 6]
    jmp     .ovr
.ovr8:
    mov     ecx, UART_MMIO8
    lea     rdi, [rbx + 5]
    jmp     .ovr
.ovr3:
    mov     ecx, UART_IO
    lea     rdi, [rbx + 3]
.ovr:
    push    rcx
    call    k_atox
    pop     rcx
    test    rax, rax
    jz      .spcr
    mov     rdi, rax
    call    uart_set
    test    eax, eax
    jnz     .program
    or      rbx, -1                     ; said below, once there is a console
.spcr:
    mov     edi, 'SPCR'
    call    acpi_find
    test    rax, rax
    jz      .program
    movzx   ecx, byte [rax + 36]        ; interface type
    cmp     ecx, 1
    ja      .program                    ; not a 16550 / 16450
    mov     rdx, [rax + 44]             ; GAS address
    test    rdx, rdx
    jz      .program
    movzx   ecx, byte [rax + 40]        ; space id
    cmp     ecx, 1
    je      .spcr_io
    test    ecx, ecx
    jnz     .program
    movzx   ecx, byte [rax + 43]        ; access size: 3 = dword
    cmp     ecx, 3
    mov     ecx, UART_MMIO8
    mov     eax, UART_MMIO32
    cmove   ecx, eax
    mov     rdi, rdx
    call    uart_set
    test    eax, eax
    jnz     .program
    or      rbx, -1
    jmp     .program
.spcr_io:
    mov     [rel g_uart_base], rdx
.program:
    ; 115200 8N1, FIFOs on, no interrupts
    mov     esi, 1
    xor     eax, eax
    call    uart_wr                     ; IER = 0
    mov     esi, 3
    mov     eax, 0x80
    call    uart_wr                     ; LCR: divisor latch
    xor     esi, esi
    mov     eax, 1
    call    uart_wr                     ; DLL = 1 (115200)
    mov     esi, 1
    xor     eax, eax
    call    uart_wr                     ; DLM = 0
    mov     esi, 3
    mov     eax, 3
    call    uart_wr                     ; LCR: 8N1
    mov     esi, 2
    mov     eax, 0xC7
    call    uart_wr                     ; FCR: FIFOs on, cleared
    mov     esi, 4
    mov     eax, 3
    call    uart_wr                     ; MCR: DTR, RTS
    cmp     rbx, -1
    jne     .r
    KPUTS   `console: the UART's address in LLM.CFG (uart=) or the SPCR table is not a device's: not used\n`
.r: pop     rbx
    ret

; uart_set(rdi = address, ecx = kind) -> eax = 1 once it is the console, 0: there
; is memory. Clobbers rdx, rsi, r8-r11.
uart_set:
    cmp     ecx, UART_IO
    je      .set
%ifdef BM_CVM
    mov     rax, [rel g_tdx]
    or      rax, [rel g_sev]
    or      rax, [rel g_cvm_iso]
    jnz     .no
%endif
    mov     esi, 8                      ; eight registers, a byte or 32 bits each
    cmp     ecx, UART_MMIO8
    je      .look
    mov     esi, 32
.look:
    call    fw_device
    test    eax, eax
    jz      .r
.set:
    mov     [rel g_uart_type], rcx
    mov     [rel g_uart_base], rdi
    mov     eax, 1
    ret
%ifdef BM_CVM
.no:
    xor     eax, eax
%endif
.r: ret

; uart_wr(esi = register, al = value). Clobbers rdx, rcx.
uart_wr:
    mov     rdx, [rel g_uart_base]
    mov     rcx, [rel g_uart_type]
    cmp     ecx, UART_IO
    jne     .m
    add     edx, esi
    OUTB
    ret
.m: cmp     ecx, UART_MMIO8
    jne     .w
    mov     [rdx + rsi], al
    ret
.w: mov     [rdx + rsi * 4], eax
    ret

; uart_rd(esi = register) -> al. Clobbers rdx, rcx.
uart_rd:
    mov     rdx, [rel g_uart_base]
    mov     rcx, [rel g_uart_type]
    cmp     ecx, UART_IO
    jne     .m
    add     edx, esi
    INB
    ret
.m: cmp     ecx, UART_MMIO8
    jne     .w
    mov     al, [rdx + rsi]
    ret
.w: mov     eax, [rdx + rsi * 4]
    ret

; kputc(dil = byte), raw. Clobbers rax, rcx, rdx, rsi, r8. After one wait that was too long
; it looks once a byte and drops what the UART does not take, until it is ready again.
%define TX_ROUNDS       1000000
kputc:
    mov     r8d, TX_ROUNDS
    cmp     qword [rel g_uart_stuck], 0
    je      .wait
    mov     r8d, 1
.wait:
    mov     esi, 5                      ; LSR: transmitter ready
    call    uart_rd
    test    al, 0x20
    jnz     .send
    pause
    dec     r8d
    jnz     .wait
    mov     qword [rel g_uart_stuck], 1
    ret
.send:
    mov     qword [rel g_uart_stuck], 0
    xor     esi, esi
    mov     eax, edi
    jmp     uart_wr

; kwrite(rdi = buffer, rsi = length): "\n" goes out as CR LF.
kwrite:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    lea     r12, [rdi + rsi]
.l: cmp     rbx, r12
    jae     .e
    movzx   r13d, byte [rbx]
    inc     rbx
    cmp     r13d, 10
    jne     .c
    mov     edi, 13
    call    kputc
.c: mov     edi, r13d
    call    kputc
    jmp     .l
.e: pop     r13
    pop     r12
    pop     rbx
    ret

; kputs(rdi = NUL-terminated string)
kputs:
    push    rdi
    call    k_strlen
    pop     rdi
    mov     rsi, rax
    jmp     kwrite

; kputu(rdi = value): unsigned decimal
kputu:
    sub     rsp, 40
    lea     r8, [rsp + 32]
    mov     rsi, r8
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
    sub     r8, rsi
    mov     rsi, r8
    call    kwrite
    add     rsp, 40
    ret

; kputx(rdi = value): 16 hex digits
kputx:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12d, 60
.l: mov     rax, rbx
    mov     ecx, r12d
    shr     rax, cl
    and     eax, 15
    lea     edi, [rax + '0']
    cmp     eax, 10
    jb      .d
    lea     edi, [rax + 'a' - 10]
.d: call    kputc
    sub     r12d, 4
    jns     .l
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

%ifdef BM_PROMPT
; con_getc() -> rax = received byte, or -1 if none is waiting
con_getc:
    mov     esi, 5
    call    uart_rd
    test    al, 1                       ; data ready
    jz      .none
    cmp     al, 0xFF                    ; no UART at all
    je      .none
    xor     esi, esi
    call    uart_rd
    movzx   eax, al
    ret
.none:
    mov     rax, -1
    ret

; con_readline(rdi = buffer, rsi = size) -> rax = length (no line end), or -1
; on Ctrl-D at the start of a line. Echoes; backspace / DEL erase.
con_readline:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    lea     r12, [rsi - 1]
    xor     r13d, r13d
.get:
    call    con_getc
    test    rax, rax
    jns     .got
    call    power_poll                  ; the power button while the prompt waits
    test    rax, rax
    jz      .get
    call    power_off
.got:
    cmp     eax, 13
    je      .enter
    cmp     eax, 10
    je      .enter
    cmp     eax, 4
    jne     .bs
    test    r13, r13
    jnz     .get
    mov     rax, -1
    jmp     .ret
.bs:
    cmp     eax, 8
    je      .erase
    cmp     eax, 127
    jne     .char
.erase:
    test    r13, r13
    jz      .get
    dec     r13
    mov     edi, 8
    call    kputc
    mov     edi, ' '
    call    kputc
    mov     edi, 8
    call    kputc
    jmp     .get
.char:
    cmp     r13, r12
    jae     .get
    mov     [rbx + r13], al
    inc     r13
    mov     edi, eax
    call    kputc
    jmp     .get
.enter:
    mov     edi, 13
    call    kputc
    mov     edi, 10
    call    kputc
    mov     rax, r13
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret
%endif

section .bss
alignb 8
g_uart_base:    resq 1
g_uart_type:    resq 1
g_uart_stuck:   resq 1                  ; the last wait for it was too long
