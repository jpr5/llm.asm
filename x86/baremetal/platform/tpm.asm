; ============================================================================
; tpm.asm -- a TPM 2.0 through its CRB interface, our own driver: what the
; attesting images share (attest.asm on Azure, nitro.asm on AWS; google.asm has other
; registers below it, tis.asm). After
; ExitBootServices, boot core only (the HTTP loop).
;
; The commands use a password session with empty auth and nothing else: the TPM is
; the paravisor's or the hypervisor's, reached through memory that nobody but
; it and this image sees, so the traffic needs no HMAC or parameter encryption.
; Everything that the TPM returns is copied out of its response buffer once,
; with its size read once and checked, and parsed from the copy.
;
;   cb_start, cb_*, cb_send   build a command in g_tpm_cmd and send it; the
;                             answer is in g_tpm_rsp, g_tpm_rsplen bytes
;   rsp_u16, rsp_u32          its fields
;   tpm_nv_*                  NV indices
;   tpm_pcr_*                 a PCR: extended by an event, read (the GPU images)
;   tpm_bye                   TPM2_Shutdown, which power_off calls once a TPM has answered here
; ============================================================================

%include "bm.inc"

%define CRB_BASE        0xFED40000
%define CRB_LOC_STATE   0x00
%define CRB_LOC_CTRL    0x08
%define CRB_CTRL_REQ    0x40
%define CRB_CTRL_STS    0x44
%define CRB_CTRL_START  0x4C
%define CRB_CMD_SIZE    0x58
%define CRB_CMD_LO      0x5C
%define CRB_CMD_HI      0x60
%define CRB_RSP_SIZE    0x64
%define CRB_RSP_LO      0x68
%define CRB_RSP_HI      0x6C
%define TPM_BUF         4096
%define TPM_TIMEOUT_NS  20000000000     ; 20 s per command

%define RH_OWNER        0x40000001
%define RS_PW           0x40000009
%define NV_CHUNK        512
%define RC_RETRY        0x922
%define RC_YIELDED      0x908
%define RC_TESTING      0x90A

%ifdef BM_TIS                          ; the registers are tis.asm's
extern tis_cmd
%else
extern g_map_top
%endif
%ifndef BM_CVM
extern acpi_find, fw_regs
%endif
extern kputs, kputx, plat_map_mmio, plat_clock_ns, g_power_bye

section .text
global cb_u8, cb_u16, cb_u32, cb_mem, cb_start, cb_pw, cb_send, rsp_u16, rsp_u32
global tpm_nv_size, tpm_nv_read, tpm_nv_define, tpm_nv_undefine, tpm_nv_write, tpm_say
%ifdef BM_PAGER
global tpm_pcr_event, tpm_pcr_read
%endif
global g_tpm_rsp, g_tpm_rsplen

%ifndef BM_TIS
; crb_open() -> rax = 0, or -1: the command and response buffers the CRB
; registers name (Azure: the firmware's, which stay usable), locality 0
crb_open:
    xor     eax, eax
    cmp     qword [rel g_crb_ok], 0
    jne     .r
    push    rbx
    call    crb_find
    mov     rbx, [rel g_crb]
    mov     rdi, rbx
    mov     esi, 0x1000
    call    plat_map_mmio
    test    rax, rax
    jnz     .bad
    mov     eax, [rbx + CRB_CMD_LO]
    mov     edx, [rbx + CRB_CMD_HI]
    shl     rdx, 32
    or      rax, rdx
    mov     ecx, [rbx + CRB_CMD_SIZE]
    mov     rdi, rax
    mov     esi, ecx
    call    crb_buf_ok
    test    rax, rax
    jz      .bad
    mov     [rel g_crb_cmd], rdi
    mov     [rel g_crb_cmdsz], rsi
    mov     edi, [rbx + CRB_RSP_LO]
    mov     eax, [rbx + CRB_RSP_HI]
    shl     rax, 32
    or      rdi, rax
    mov     esi, [rbx + CRB_RSP_SIZE]
    call    crb_buf_ok
    test    rax, rax
    jz      .bad
    mov     [rel g_crb_rsp], rdi
    mov     [rel g_crb_rspsz], rsi
    mov     dword [rbx + CRB_LOC_CTRL], 1 ; request locality 0
    mov     qword [rel g_crb_ok], 1
    xor     eax, eax
    pop     rbx
    ret
.bad:
    KPUTS   `tpm: the CRB buffers are not usable\n`
    mov     rax, -1
    pop     rbx
.r: ret

; crb_find(): g_crb = the CRB registers: where they are on a PC, and where a paravisor
; has them. On AWS the ACPI table TPM2 says it, if it names a TPM of this kind (start
; method 7, the control area). In a confidential VM the table may be the host's word,
; so nobody asks it there
crb_find:
    mov     ecx, CRB_BASE
    mov     [rel g_crb], rcx
%ifndef BM_CVM
    sub     rsp, 8
    mov     edi, 'TPM2'
    call    acpi_find
    add     rsp, 8
    test    rax, rax
    jz      .r
    cmp     dword [rax + 4], 52         ; the table's length
    jb      .r
    cmp     dword [rax + 48], 7
    jne     .r
    mov     rdx, [rax + 40]
    test    rdx, rdx
    jz      .r
    sub     rdx, CRB_CTRL_REQ
    mov     [rel g_crb], rdx
.r:
%endif
    ret

; crb_buf_ok(rdi = address, rsi = size) -> rax = 1 if [address, +size) is
; inside the CRB page, or in the identity map where devices may have something and
; this image has no memory (fw_regs), and size is 1 KiB or more; rsi = min(size, TPM_BUF).
; Keeps rdi. (In a confidential VM the registers are the paravisor's, which is trusted
; with all of the memory, and its buffers may be in the firmware's: not asked there)
crb_buf_ok:
    xor     eax, eax
    cmp     rsi, 1024
    jb      .r
    mov     ecx, TPM_BUF
    cmp     rsi, rcx
    cmova   rsi, rcx
    mov     rdx, rdi
    add     rdx, rsi                    ; its end
    jc      .r                          ; (past the last address: the sum would be a low one)
    mov     rcx, [rel g_crb]
    cmp     rdi, rcx
    jb      .map
    add     rcx, 0x1000
    cmp     rdx, rcx
    jbe     .y
.map:
    test    rdi, rdi
    jz      .r
    cmp     rdx, [rel g_map_top]
    ja      .r
%ifndef BM_CVM
    push    rsi
    call    fw_regs
    pop     rsi
    ret
%endif
.y: mov     eax, 1
.r: ret

; crb_cmd(rdi = command, rsi = length) -> rax = the TPM response code, or -1
; (no answer, or a malformed one). The response is copied to g_tpm_rsp,
; g_tpm_rsplen bytes.
crb_cmd:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    call    crb_open
    test    rax, rax
    jnz     .fail
    cmp     r13, [rel g_crb_cmdsz]
    ja      .fail
    mov     rbx, [rel g_crb]
    mov     dword [rbx + CRB_CTRL_REQ], 1 ; cmdReady
    call    plat_clock_ns
    mov     r14, rax
.rdy:
    test    dword [rbx + CRB_CTRL_REQ], 1
    jz      .go
    pause
    call    plat_clock_ns
    sub     rax, r14
    mov     rcx, TPM_TIMEOUT_NS
    cmp     rax, rcx
    jb      .rdy
    jmp     .tmo
.go:
    mov     rdi, [rel g_crb_cmd]
    mov     rsi, r12
    mov     rcx, r13
    rep     movsb
    mfence
    mov     dword [rbx + CRB_CTRL_START], 1
    call    plat_clock_ns
    mov     r14, rax
.poll:
    test    dword [rbx + CRB_CTRL_START], 1
    jz      .done
    pause
    call    plat_clock_ns
    sub     rax, r14
    mov     rcx, TPM_TIMEOUT_NS
    cmp     rax, rcx
    jb      .poll
.tmo:
    KPUTS   `tpm: no answer\n`
    jmp     .fail
.done:
    test    dword [rbx + CRB_CTRL_STS], 1 ; tpmSts: fatal error
    jnz     .fail
    mov     rsi, [rel g_crb_rsp]
    mov     eax, [rsi + 2]              ; responseSize, read once
    bswap   eax
    cmp     eax, 10
    jb      .fail
    cmp     rax, [rel g_crb_rspsz]
    ja      .fail
    mov     [rel g_tpm_rsplen], rax
    lea     rdi, [rel g_tpm_rsp]
    mov     rcx, rax
    rep     movsb
    mov     eax, [rel g_tpm_rsp + 6]
    bswap   eax
    jmp     .r
.fail:
    mov     rax, -1
.r: add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%endif

; ---- command builder: g_cb is the next byte of g_tpm_cmd. Each clobbers
; rax, rcx, rdx only. ----
cb_u8:
    mov     rax, [rel g_cb]
    mov     [rax], dil
    inc     rax
    mov     [rel g_cb], rax
    ret
cb_u16:
    mov     rax, [rel g_cb]
    mov     edx, edi
    xchg    dl, dh
    mov     [rax], dx
    add     rax, 2
    mov     [rel g_cb], rax
    ret
cb_u32:
    mov     rax, [rel g_cb]
    mov     edx, edi
    bswap   edx
    mov     [rax], edx
    add     rax, 4
    mov     [rel g_cb], rax
    ret
; cb_mem(rdi = bytes, rsi = length): clobbers rsi, rdi too
cb_mem:
    mov     rcx, rsi
    mov     rsi, rdi
    mov     rdi, [rel g_cb]
    rep     movsb
    mov     [rel g_cb], rdi
    ret
; cb_start(edi = tag, esi = command code)
cb_start:
    push    rsi
    lea     rax, [rel g_tpm_cmd]
    mov     [rel g_cb], rax
    call    cb_u16
    xor     edi, edi
    call    cb_u32                      ; size, patched by cb_send
    pop     rdi
    jmp     cb_u32
; cb_pw(): the authorization area with one password session, empty auth
cb_pw:
    mov     edi, 9
    call    cb_u32
    mov     edi, RS_PW
    call    cb_u32
    xor     edi, edi
    call    cb_u16                      ; nonce
    xor     edi, edi
    call    cb_u8                       ; attributes
    xor     edi, edi
    jmp     cb_u16                      ; hmac (the password): empty
; cb_send() -> rax = response code, or -1. While the TPM says that it is busy, the
; command is sent again, after 10, 20, 40, 80 and 160 ms
cb_send:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, 10000000               ; ns
.l: lea     rdi, [rel g_tpm_cmd]
    mov     rsi, [rel g_cb]
    sub     rsi, rdi
    mov     eax, esi
    bswap   eax
    mov     [rdi + 2], eax
%ifdef BM_TIS
    call    tis_cmd
%else
    call    crb_cmd
%endif
    cmp     rax, RC_RETRY
    je      .again
    cmp     rax, RC_YIELDED
    je      .again
    cmp     rax, RC_TESTING
    jne     .answer
.again:
    cmp     ebx, 160000000
    ja      .r
    mov     [rsp], rax
    call    plat_clock_ns
    lea     r12, [rax + rbx]
.w: pause
    call    plat_clock_ns
    cmp     rax, r12
    jb      .w
    add     ebx, ebx
    mov     rax, [rsp]
    jmp     .l
.answer:
    lea     rcx, [rel tpm_bye]          ; a TPM that answers is told before the machine stops,
    xor     edx, edx                    ; one that doesn't isn't waited for then
    cmp     rax, -1
    cmove   rcx, rdx
    mov     [rel g_power_bye], rcx
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; tpm_bye(): TPM2_Shutdown(CLEAR), the last command before a power-off or a restart of ours. A TPM
; that isn't told takes the next start for one after a power cut
tpm_bye:
    sub     rsp, 8
    mov     edi, 0x8001
    mov     esi, 0x145                  ; Shutdown
    call    cb_start
    xor     edi, edi                    ; TPM_SU_CLEAR
    call    cb_u16
    call    cb_send
    add     rsp, 8
    ret

; rsp_u16(edi = offset) -> eax, rsp_u32(edi = offset) -> eax: big-endian
; fields of the copied response; the caller checks the bounds
rsp_u16:
    lea     rax, [rel g_tpm_rsp]
    movzx   eax, word [rax + rdi]
    xchg    al, ah
    ret
rsp_u32:
    lea     rax, [rel g_tpm_rsp]
    mov     eax, [rax + rdi]
    bswap   eax
    ret

; tpm_nv_size(edi = index) -> rax = response code (0: rdx = the data size; TPM_NO_INDEX: there is no such index)
tpm_nv_size:
    push    rbx
    mov     ebx, edi
    mov     edi, 0x8001
    mov     esi, 0x169                  ; NV_ReadPublic
    call    cb_start
    mov     edi, ebx
    call    cb_u32
    call    cb_send
    test    rax, rax
    jnz     .r
    cmp     qword [rel g_tpm_rsplen], 24
    jb      .bad
    mov     edi, 22                     ; authPolicy size
    call    rsp_u16
    lea     ebx, [rax + 24]             ; dataSize offset
    lea     eax, [rbx + 2]
    cmp     rax, [rel g_tpm_rsplen]
    ja      .bad
    mov     edi, ebx
    call    rsp_u16
    mov     edx, eax
    xor     eax, eax
    jmp     .r
.bad:
    mov     rax, -1
.r: pop     rbx
    ret

; tpm_nv_read(edi = index, esi = auth handle, rdx = destination, rcx = bytes)
; -> rax = response code
tpm_nv_read:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     ebx, edi
    mov     r12d, esi
    mov     r13, rdx
    mov     r14, rcx
    xor     r15d, r15d                  ; offset
.l: cmp     r15, r14
    jae     .ok
    mov     edi, 0x8002
    mov     esi, 0x14E                  ; NV_Read
    call    cb_start
    mov     edi, r12d
    call    cb_u32
    mov     edi, ebx
    call    cb_u32
    call    cb_pw
    mov     rdi, r14
    sub     rdi, r15
    mov     eax, NV_CHUNK
    cmp     rdi, rax
    cmova   rdi, rax
    mov     [rsp], rdi                  ; this chunk's size
    call    cb_u16                      ; size
    mov     edi, r15d
    call    cb_u16                      ; offset
    call    cb_send
    test    rax, rax
    jnz     .r
    mov     edi, 14
    call    rsp_u16                     ; the data's size
    cmp     rax, [rsp]
    jne     .bad
    lea     rcx, [rax + 16]
    cmp     rcx, [rel g_tpm_rsplen]
    ja      .bad
    lea     rdi, [r13 + r15]
    lea     rsi, [rel g_tpm_rsp + 16]
    mov     rcx, rax
    add     r15, rax
    rep     movsb
    jmp     .l
.bad:
    mov     rax, -1
    jmp     .r
.ok:
    xor     eax, eax
.r: add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; tpm_nv_define(edi = index, esi = attributes, edx = bytes, ecx = the hash of its
; name) -> rax = response code. The owner's auth and the index's are empty
tpm_nv_define:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     ebx, edi
    mov     r12d, esi
    mov     r13d, edx
    mov     r14d, ecx
    mov     edi, 0x8002
    mov     esi, 0x12A                  ; NV_DefineSpace
    call    cb_start
    mov     edi, RH_OWNER
    call    cb_u32
    call    cb_pw
    xor     edi, edi
    call    cb_u16                      ; auth: empty
    mov     edi, 14
    call    cb_u16                      ; TPM2B_NV_PUBLIC size
    mov     edi, ebx
    call    cb_u32
    mov     edi, r14d
    call    cb_u16
    mov     edi, r12d
    call    cb_u32
    xor     edi, edi
    call    cb_u16                      ; authPolicy: empty
    mov     edi, r13d
    call    cb_u16                      ; dataSize
    call    cb_send
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; tpm_nv_undefine(edi = index) -> rax = response code
tpm_nv_undefine:
    push    rbx
    mov     ebx, edi
    mov     edi, 0x8002
    mov     esi, 0x122                  ; NV_UndefineSpace
    call    cb_start
    mov     edi, RH_OWNER
    call    cb_u32
    mov     edi, ebx
    call    cb_u32
    call    cb_pw
    call    cb_send
    pop     rbx
    ret

; tpm_nv_write(edi = index, rsi = bytes, rdx = length <= NV_CHUNK) -> rax =
; response code: from offset 0, through the index's own auth
tpm_nv_write:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    mov     edi, 0x8002
    mov     esi, 0x137                  ; NV_Write
    call    cb_start
    mov     edi, ebx
    call    cb_u32
    mov     edi, ebx
    call    cb_u32
    call    cb_pw
    mov     edi, r13d
    call    cb_u16
    mov     rdi, r12
    mov     rsi, r13
    call    cb_mem
    xor     edi, edi
    call    cb_u16                      ; offset
    call    cb_send
    pop     r13
    pop     r12
    pop     rbx
    ret

%ifdef BM_PAGER
; tpm_pcr_event(edi = PCR, rsi = bytes, rdx = length, 1024 at most) -> rax = response code.
; The TPM hashes the bytes for each of its active banks and extends them all: what the
; firmware's HashLogExtendEvent does with the same bytes, without the log
tpm_pcr_event:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    mov     edi, 0x8002
    mov     esi, 0x13C                  ; PCR_Event
    call    cb_start
    mov     edi, ebx
    call    cb_u32
    call    cb_pw
    mov     edi, r13d
    call    cb_u16
    mov     rdi, r12
    mov     rsi, r13
    call    cb_mem
    call    cb_send
    pop     r13
    pop     r12
    pop     rbx
    ret

; tpm_pcr_read(edi = PCR, below 24, rsi = 48 bytes for its value) -> rax = response code, or
; -1: an answer of another form, or no SHA-384 bank
tpm_pcr_read:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    mov     r12, rsi
    mov     edi, 0x8001
    mov     esi, 0x17E                  ; PCR_Read
    call    cb_start
    mov     edi, 1                      ; one bank:
    call    cb_u32
    mov     edi, 0x000C                 ; SHA-384
    call    cb_u16
    mov     edi, 3                      ; a bit for each PCR, in three bytes
    call    cb_u8
    xor     eax, eax
    bts     eax, ebx
    mov     [rsp], eax
    mov     rdi, rsp
    mov     esi, 3
    call    cb_mem
    call    cb_send
    test    rax, rax
    jnz     .r
    ; header 10, u32 counter, the selection again (10 bytes), u32 values, u16 length, value
    cmp     qword [rel g_tpm_rsplen], 30 + 48
    jne     .bad
    mov     edi, 24
    call    rsp_u32
    cmp     eax, 1
    jne     .bad
    mov     edi, 28
    call    rsp_u16
    cmp     eax, 48
    jne     .bad
    mov     rdi, r12
    lea     rsi, [rel g_tpm_rsp + 30]
    mov     ecx, 48
    rep     movsb
    xor     eax, eax
    jmp     .r
.bad:
    mov     rax, -1
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret
%endif

; tpm_say(rdi = step, rax = response code): "attest: STEP: rc RC"
tpm_say:
    push    rax
    push    rdi
    KPUTS   "attest: "
    pop     rdi
    call    kputs
    KPUTS   ": rc "
    pop     rdi
    call    kputx
    KPUTS   `\n`
    ret

section .bss
alignb 8
g_crb:              resq 1              ; the CRB registers
g_crb_ok:           resq 1
g_crb_cmd:          resq 1
g_crb_cmdsz:        resq 1
g_crb_rsp:          resq 1
g_crb_rspsz:        resq 1
g_cb:               resq 1
g_tpm_rsplen:       resq 1
alignb 16
g_tpm_cmd:          resb TPM_BUF
g_tpm_rsp:          resb TPM_BUF
