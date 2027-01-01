; ============================================================================
; tis.asm -- a TPM 2.0 through its FIFO registers (TCG PC Client Platform TPM Profile,
; "FIFO interface"), our own driver: Google's virtual TPM has them, where AWS's and
; Azure's have a command buffer (tpm.asm, which this stands below: cb_send calls it).
; After ExitBootServices, boot core only, locality 0.
;
; The registers are the host's to answer. What it says of a length is checked against
; our buffer, and every wait ends.
; ============================================================================

%include "bm.inc"

%define TIS_BASE        0xFED40000
%define TIS_ACCESS      0x00            ; u8
%define  A_VALID        0x80
%define  A_ACTIVE       0x20
%define  A_REQUEST      0x02
%define TIS_STS         0x18            ; u32: bits 8-23 how many bytes it takes or gives now
%define  S_VALID        0x80
%define  S_READY        0x40
%define  S_GO           0x20
%define  S_DATA         0x10
%define  S_EXPECT       0x08
%define TIS_FIFO        0x24            ; u8
%define TPM_BUF         4096
%define TIS_WAIT_NS     2000000000      ; for a register
%define TIS_CMD_NS      20000000000     ; for a command

extern kputs, plat_map_mmio, plat_clock_ns, g_tpm_rsp, g_tpm_rsplen

section .text
global tis_cmd

; wait_sts(edi = bits, esi = their values, rdx = ns) -> rax = 0, or -1: not in time
wait_sts:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     ebx, edi
    mov     r12d, esi
    mov     r13, rdx
    call    plat_clock_ns
    add     r13, rax
    mov     r14d, TIS_BASE
.l: mov     eax, [r14 + TIS_STS]
    and     eax, ebx
    cmp     eax, r12d
    je      .ok
    pause
    call    plat_clock_ns
    cmp     rax, r13
    jb      .l
    mov     rax, -1
    jmp     .r
.ok:
    xor     eax, eax
.r: add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; burst() -> rax = how many bytes the FIFO takes or gives now, or 0: none in time
burst:
    push    rbx
    call    plat_clock_ns
    mov     rbx, TIS_WAIT_NS
    add     rbx, rax
.l: mov     ecx, TIS_BASE
    mov     eax, [rcx + TIS_STS]
    shr     eax, 8
    and     eax, 0xFFFF
    jnz     .r
    pause
    call    plat_clock_ns
    cmp     rax, rbx
    jb      .l
    xor     eax, eax
.r: pop     rbx
    ret

; tis_open() -> rax = 0 with locality 0 ours, or -1
tis_open:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, TIS_BASE
    cmp     qword [rel g_tis_ok], 0
    jne     .look
    mov     edi, TIS_BASE
    mov     esi, 0x1000
    call    plat_map_mmio
    test    rax, rax
    jnz     .no
    mov     qword [rel g_tis_ok], 1
.look:
    mov     al, [rbx + TIS_ACCESS]
    cmp     al, 0xFF                    ; nobody there
    je      .no
    and     al, A_VALID | A_ACTIVE
    cmp     al, A_VALID | A_ACTIVE
    je      .ok
    mov     byte [rbx + TIS_ACCESS], A_REQUEST
    call    plat_clock_ns
    mov     r12, TIS_WAIT_NS
    add     r12, rax
.l: mov     al, [rbx + TIS_ACCESS]
    and     al, A_VALID | A_ACTIVE
    cmp     al, A_VALID | A_ACTIVE
    je      .ok
    pause
    call    plat_clock_ns
    cmp     rax, r12
    jb      .l
.no:
    mov     rax, -1
    jmp     .r
.ok:
    xor     eax, eax
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; tis_in(rdi = where to, rsi = bytes) -> rax = 0, or -1
tis_in:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    mov     ebx, TIS_BASE
.l: test    r13, r13
    jz      .ok
    mov     edi, S_VALID | S_DATA
    mov     esi, edi
    mov     rdx, TIS_WAIT_NS
    call    wait_sts
    test    rax, rax
    jnz     .r
    call    burst
    test    rax, rax
    jz      .no
    cmp     rax, r13
    cmova   rax, r13
    sub     r13, rax
.b: mov     cl, [rbx + TIS_FIFO]
    mov     [r12], cl
    inc     r12
    dec     rax
    jnz     .b
    jmp     .l
.no:
    mov     rax, -1
    jmp     .r
.ok:
    xor     eax, eax
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; tis_cmd(rdi = command, rsi = length) -> rax = the TPM's response code, or -1 (no
; answer, or a malformed one). The response is in g_tpm_rsp, g_tpm_rsplen bytes
tis_cmd:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    call    tis_open
    test    rax, rax
    jnz     .fail
    mov     ebx, TIS_BASE
    mov     byte [rbx + TIS_STS], S_READY
    mov     edi, S_READY
    mov     esi, edi
    mov     rdx, TIS_WAIT_NS
    call    wait_sts
    test    rax, rax
    jnz     .fail
.w: call    burst
    test    rax, rax
    jz      .fail
    cmp     rax, r13
    cmova   rax, r13
    sub     r13, rax
.b: mov     cl, [r12]
    mov     [rbx + TIS_FIFO], cl
    inc     r12
    dec     rax
    jnz     .b
    test    r13, r13
    jnz     .w
    mov     edi, S_VALID | S_EXPECT     ; it has the whole command
    mov     esi, S_VALID
    mov     rdx, TIS_WAIT_NS
    call    wait_sts
    test    rax, rax
    jnz     .fail
    mov     byte [rbx + TIS_STS], S_GO
    mov     edi, S_VALID | S_DATA
    mov     esi, edi
    mov     rdx, TIS_CMD_NS
    call    wait_sts
    test    rax, rax
    jnz     .fail
    lea     rdi, [rel g_tpm_rsp]
    mov     esi, 10
    call    tis_in
    test    rax, rax
    jnz     .fail
    mov     esi, [rel g_tpm_rsp + 2]    ; the whole answer's length
    bswap   esi
    cmp     esi, 10
    jb      .fail
    cmp     esi, TPM_BUF
    ja      .fail
    mov     [rel g_tpm_rsplen], rsi
    sub     esi, 10
    lea     rdi, [rel g_tpm_rsp + 10]
    call    tis_in
    test    rax, rax
    jnz     .fail
    mov     byte [rbx + TIS_STS], S_READY
    mov     eax, [rel g_tpm_rsp + 6]
    bswap   eax
    jmp     .r
.fail:
    KPUTS   `tpm: no answer\n`
    mov     rax, -1
.r: pop     r13
    pop     r12
    pop     rbx
    ret

section .bss
alignb 8
g_tis_ok:           resq 1
