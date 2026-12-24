; ============================================================================
; attest.asm -- attestation on an Azure confidential VM (AMD SEV-SNP or Intel
; TDX, with a paravisor) and in an Intel TDX guest on Google Cloud. Built only into the
; confidential VM image (BM_CVM, make baremetal-image-x86-cvm); release images
; do not have it. On Azure:
;
; Before ExitBootServices (EFI_TCG2_PROTOCOL, the firmware's):
;   attest_efi_cfg    LLM.CFG as read, before cfg_parse changes it
;   attest_efi_files  \LICENSES\BUILD.JSON (the build manifest) and the model
;                     as loaded, then a copy of the TCG event log
; Each is one HashLogExtendEvent into PCR 15 (EV_IPL, "tie:config",
; "tie:manifest", "tie:model"): the firmware hashes the bytes and extends
; every active bank with the digest, PCR = H(PCR || H(data)), the container
; path's rule (server/internal/attest), so the SHA-256 digests in the log
; are the files' SHA-256 and replay from zero gives PCR 15. A file that is
; not there is measured as zero bytes (the digest of nothing) and marked
; absent. The bytes the engine runs on are the bytes that were hashed: the
; engine takes the model from that buffer, whole (LOAD_WHOLE) or, a GGUF file,
; piece by piece (efi_copy_read).
;
; After ExitBootServices (the vTPM's CRB interface, our own driver):
;   attest_http       GET /v1/attestation?nonce=HEX (16 to 64 bytes): the
;                     container path's evidence (tie.attestation/v1) with
;                     kind "baremetal" and the event log.
; The TPM commands use a password session with empty auth and nothing else:
; the vTPM is inside the encrypted boundary (the paravisor, VMPL0), so its
; traffic needs no HMAC or parameter encryption. The nonce is hashed by the
; vTPM (TPM2_Hash), as the container path does it with Go's SHA-256:
; quote qualifyingData = SHA-256(nonce), NV 0x01400002 (report data, defined
; here as the container does) = SHA-256(nonce) || 32 zeros, then NV
; 0x01400001 (the HCL report, which the paravisor regenerates with that
; report data when it is read from offset 0, but not within two seconds or so of
; the last time: an older one is read again, HCL_TRIES times at most).
; On Intel TDX the HCL report holds a TD report, which nobody else can check: the
; Azure host's quoting enclave makes it a TD quote (metadata.asm, md_quote_start).
;
; No hashing or signing code for this: the firmware and the vTPM do all of it.
; Everything the vTPM returns is copied out of its response buffer once,
; with its size read once and checked, and parsed from the copy.
;
; In a TDX guest (tdx.asm) there is no vTPM of the guest's own. The same three
; files are hashed here (sha256.asm) and extend RTMR3 in the same order, also
; before ExitBootServices. The evidence is a TD quote over
; REPORT_DATA = SHA-256(nonce) || M, M = the three digests replayed from zero
; by the container path's rule, and the firmware's event log, which says what
; RTMR1 is made of.
;
; What takes the host or the paravisor time does not hold up the server:
; attest_http says "later" and is called again (http.asm). One request at a time,
; the others in the order they came (tq_turn).
; ============================================================================

%include "bm.inc"

%define ST_BOOT         96
%define BS_ALLOC_PAGES  40
%define BS_LOCATE_PROT  320
%define F_CLOSE         16
%define F_READ          32
%define F_GETPOS        48
%define F_SETPOS        56
%define TCG2_GETLOG     8
%define TCG2_HASHLOG    16

%define ATT_PCR         15
%define EV_IPL          0x0D
%define BUILD_MAX       1048576         ; a build manifest is a few KiB
%define LOG_MAX         0x100000        ; event log copy, at most (the answer has 4 MiB)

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
%define CRB_RSP_PA      0x68
%define TPM_BUF         4096
%define TPM_TIMEOUT_NS  20000000000     ; 20 s per command

%define AK_HANDLE       0x81000003
%define NV_REPORT       0x01400001
%define NV_USERDATA     0x01400002
%define NV_AKCERT       0x01C101D0
%define RH_OWNER        0x40000001
%define RH_NULL         0x40000007
%define RS_PW           0x40000009
%define NV_CHUNK        512
%define HCL_MAX         8192
%define AKCERT_MAX      4096
%define AKPUB_MAX       1024
%define QUOTE_MAX       2048

extern efi_puts, efi_puthex, efi_putu, efi_open, g_efi_systab, g_payload, g_payload_len
extern g_tsc_stall_hz, g_cfg, g_map_top
extern kputs, kputx, kputu, plat_map_mmio, plat_clock_ns, k_strlen
extern g_ob, ob_s, ob_c, ob_u, ob_json
extern g_tdx, tdx_extend, tdx_quote_start, tdx_quote_poll
extern g_tdx_quote, g_tdx_quote_len, g_tdx_log, g_tdx_log_len
extern sha256_init, sha256_update, sha256_final, k_memeq, rc_known
extern md_quote_start, md_quote_poll, g_tcbs

%define HCL_TD          32              ; HCL report: the TD report in it,
%define HCL_TYPE        1224            ; u32: the hardware report's type,
%define HCL_RTLEN       1232            ; u32 and
%define HCL_RT          1236            ; the runtime data (JSON)
%define HCL_TYPE_TDX    4
%define HCL_TRIES       8
%define HCL_WAIT_NS     500000000
%define AZ_READ         1               ; g_az_step: waits to read the HCL report again
%define AZ_QUOTE        2               ;            waits for the TD quote
%define QUOTE_MIN       636             ; a TD quote: header, TD report body, signature length
%define QUOTE_RD        568             ; REPORT_DATA in version 4
%define QUOTE_ROOM      0x8000 - 24     ; g_tdx_quote (tdx.asm)
%define TDX_TIMEOUT_NS  60000000000     ; a quote not there by then is given up
%define H_START         T_APP + 8       ; http.asm: when a connection was first looked at

; EPUTS "text": a literal on the firmware console
%macro  EPUTS 1+
    [section .rodata]
%%s:    db      %1, 0
    __SECT__
    lea     rdi, [rel %%s]
    call    efi_puts
%endmacro

; OBS "text": a literal into the answer
%macro  OBS 1+
    [section .rodata]
%%s:    db      %1, 0
    __SECT__
    lea     rdi, [rel %%s]
    call    ob_s
%endmacro

; an EFI_TCG2_EVENT, packed: Size, Header {HeaderSize 14, HeaderVersion 1,
; PCRIndex, EventType}, the event data
%macro  TCGEV 2
%1:     dd      %%e - %1
        dd      14
        dw      1
        dd      ATT_PCR
        dd      EV_IPL
        db      %2
%%e:
%endmacro

section .text
global attest_efi_cfg, attest_efi_files, attest_http

; ----------------------------------------------------------------------------
; Before ExitBootServices. Called from efi.asm (System V here; the firmware
; calls are Microsoft ABI).
; ----------------------------------------------------------------------------

; tcg2_locate() -> rax = EFI_TCG2_PROTOCOL, or 0 (said once)
tcg2_locate:
    sub     rsp, 40
    mov     rax, [rel g_tdx]            ; a TDX guest: RTMR3, no protocol asked
    test    rax, rax
    jnz     .r
    mov     rax, [rel g_tcg2]
    cmp     qword [rel g_att_tried], 0
    jne     .r
    mov     qword [rel g_att_tried], 1
    lea     rcx, [rel guid_tcg2]
    xor     edx, edx
    lea     r8, [rel g_tcg2]
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_LOCATE_PROT]
    test    rax, rax
    jns     .ok
    mov     qword [rel g_tcg2], 0
    EPUTS   `attest: no TCG2 protocol: nothing measured\n`
.ok:
    mov     rax, [rel g_tcg2]
.r: add     rsp, 40
    ret

; measure(rdi = bytes, rsi = length, rdx = EFI_TCG2_EVENT): one
; HashLogExtendEvent into PCR 15; a failure is said and remembered
measure:
    cmp     qword [rel g_tdx], 0
    jne     measure_tdx
    sub     rsp, 56
    mov     rax, [rel g_tcg2]
    mov     rcx, rax
    mov     r8, rdi
    test    rsi, rsi
    jnz     .a
    lea     r8, [rel g_att_dummy]       ; zero bytes at a valid address
.a: mov     r9, rsi
    mov     [rsp + 32], rdx
    xor     edx, edx                    ; flags
    call    [rax + TCG2_HASHLOG]
    test    rax, rax
    jns     .r
    mov     [rsp + 40], rax
    EPUTS   "attest: HashLogExtendEvent failed: "
    mov     rdi, [rsp + 40]
    call    efi_puthex
    EPUTS   `\n`
    mov     qword [rel g_att_fail], 1
.r: add     rsp, 56
    ret

; the same in a TDX guest: SHA-256 of the bytes, kept as the next of g_att_dig
; (config, manifest, model), into RTMR3
measure_tdx:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    mov     rbx, [rel g_att_ndig]
    cmp     rbx, 3
    jae     .fail
    shl     rbx, 5
    lea     rax, [rel g_att_dig]
    add     rbx, rax
    lea     rdi, [rel g_att_sha]
    call    sha256_init
    lea     rdi, [rel g_att_sha]
    mov     rsi, r12
    mov     rdx, r13
    call    sha256_update
    lea     rdi, [rel g_att_sha]
    mov     rsi, rbx
    call    sha256_final
    mov     rdi, rbx
    call    tdx_extend
    test    rax, rax
    jnz     .fail
    inc     qword [rel g_att_ndig]
    jmp     .r
.fail:
    EPUTS   `attest: RTMR3 could not be extended\n`
    mov     qword [rel g_att_fail], 1
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; attest_efi_cfg(rdi = LLM.CFG bytes, rsi = length)
attest_efi_cfg:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 48
    mov     rbx, rdi
    mov     r12, rsi
    call    tcg2_locate
    test    rax, rax
    jz      .r
    mov     rdi, rbx
    mov     rsi, r12
    lea     rdx, [rel ev_config]
    call    measure
    mov     qword [rel g_att_cfg_done], 1
.r: add     rsp, 48
    pop     r13
    pop     r12
    pop     rbx
    ret

; attest_efi_files(): the manifest and the model, then the event log
attest_efi_files:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48
    call    tcg2_locate
    test    rax, rax
    jz      .done
    cmp     qword [rel g_att_cfg_done], 0
    jne     .man
    mov     qword [rel g_att_cfg_absent], 1 ; no LLM.CFG: zero bytes
    lea     rdi, [rel g_att_dummy]
    xor     esi, esi
    lea     rdx, [rel ev_config]
    call    measure
.man:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r15, rax
    lea     rdi, [rel s_build_file]
    call    efi_open
    test    rax, rax
    jz      .noman
    mov     r12, rax
    mov     rcx, r12                    ; size: seek to the end, read the position
    mov     rdx, -1
    call    [r12 + F_SETPOS]
    mov     rcx, r12
    lea     rdx, [rsp + 40]
    call    [r12 + F_GETPOS]
    mov     r13, [rsp + 40]
    mov     rcx, r12
    xor     edx, edx
    call    [r12 + F_SETPOS]
    cmp     r13, BUILD_MAX
    ja      .mfail
    xor     ecx, ecx                    ; AllocateAnyPages
    mov     edx, 2                      ; EfiLoaderData: kept after ExitBootServices
    lea     r8, [r13 + 0x1000]
    shr     r8, 12
    lea     r9, [rsp + 40]
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_ALLOC_PAGES]
    test    rax, rax
    js      .mfail
    mov     r14, [rsp + 40]
    xor     ebx, ebx
.rd:
    cmp     rbx, r13
    jae     .rdok
    mov     rax, r13
    sub     rax, rbx
    mov     [rsp + 40], rax
    mov     rcx, r12
    lea     rdx, [rsp + 40]
    lea     r8, [r14 + rbx]
    call    [r12 + F_READ]
    test    rax, rax
    js      .mfail
    mov     rax, [rsp + 40]
    test    rax, rax
    jz      .mfail
    add     rbx, rax
    jmp     .rd
.rdok:
    mov     [rel g_att_build], r14
    mov     [rel g_att_build_len], r13
    mov     rcx, r12
    call    [r12 + F_CLOSE]
    mov     rdi, r14
    mov     rsi, r13
    jmp     .mmeas
.mfail:
    EPUTS   `attest: cannot read the build manifest\n`
    mov     qword [rel g_att_fail], 1
    mov     rcx, r12
    call    [r12 + F_CLOSE]
.noman:
    mov     qword [rel g_att_build_absent], 1
    lea     rdi, [rel g_att_dummy]
    xor     esi, esi
.mmeas:
    lea     rdx, [rel ev_manifest]
    call    measure
    mov     rdi, [rel g_payload]        ; the model, as the engine will take it
    mov     rsi, [rel g_payload_len]
    test    rdi, rdi
    jnz     .mod
    mov     qword [rel g_att_model_absent], 1
    lea     rdi, [rel g_att_dummy]
    xor     esi, esi
.mod:
    lea     rdx, [rel ev_model]
    call    measure
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, r15
    mov     r15, rax
    cmp     qword [rel g_tdx], 0        ; a TDX guest: tdx_log_copy, later
    jne     .tdx
    call    log_copy
    EPUTS   "attest: PCR 15: config, manifest"
    jmp     .said
.tdx:
    EPUTS   "attest: RTMR3: config, manifest"
.said:
    cmp     qword [rel g_att_build_absent], 0
    je      .s1
    EPUTS   " (absent)"
.s1:
    EPUTS   ", model "
    mov     rdi, [rel g_payload_len]
    call    efi_putu
    EPUTS   " bytes, in "
    mov     rax, r15
    mov     rcx, [rel g_tsc_stall_hz]
    test    rcx, rcx
    jz      .s2
    mov     edx, 1000
    mul     rdx
    div     rcx
.s2:
    mov     rdi, rax
    call    efi_putu
    cmp     qword [rel g_tdx], 0
    je      .s3
    EPUTS   ` ms\n`
    jmp     .done
.s3:
    EPUTS   " ms; event log "
    mov     rdi, [rel g_att_log_events]
    call    efi_putu
    EPUTS   " events, "
    mov     rdi, [rel g_att_log_len]
    call    efi_putu
    EPUTS   " bytes, PCR 15 events "
    mov     rdi, [rel g_att_ndig]
    call    efi_putu
    EPUTS   `\n`
.done:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; log_copy(): GetEventLog (TCG 2.0 format), copied into memory that stays
; ours; the SHA-256 digests of the PCR 15 EV_IPL events go to g_att_dig
log_copy:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 64
    mov     qword [rsp + 56], 0
    mov     rax, [rel g_tcg2]
    mov     rcx, rax
    mov     edx, 2                      ; EFI_TCG2_EVENT_LOG_FORMAT_TCG_2
    lea     r8, [rsp + 40]              ; location
    lea     r9, [rsp + 48]              ; last entry
    lea     r10, [rsp + 56]             ; truncated
    mov     [rsp + 32], r10
    call    [rax + TCG2_GETLOG]
    test    rax, rax
    js      .fail
    mov     r13, [rsp + 40]
    test    r13, r13
    jz      .fail
    movzx   eax, byte [rsp + 56]
    mov     [rel g_att_log_trunc], rax
    mov     rdi, r13
    mov     rsi, [rsp + 48]
    call    log_walk
    mov     [rel g_att_log_events], rax
    mov     r12, rdx
    test    r12, r12
    jz      .fail
    cmp     r12, LOG_MAX
    ja      .fail
    xor     ecx, ecx
    mov     edx, 2
    lea     r8, [r12 + 0xFFF]
    shr     r8, 12
    lea     r9, [rsp + 40]
    mov     rax, [rel g_efi_systab]
    mov     rax, [rax + ST_BOOT]
    call    [rax + BS_ALLOC_PAGES]
    test    rax, rax
    js      .fail
    mov     rdi, [rsp + 40]
    mov     [rel g_att_log], rdi
    mov     [rel g_att_log_len], r12
    mov     rsi, r13
    mov     rcx, r12
    rep     movsb
    jmp     .r
.fail:
    EPUTS   `attest: no event log\n`
    mov     qword [rel g_att_fail], 1
.r: add     rsp, 64
    pop     r13
    pop     r12
    pop     rbx
    ret

; log_walk(rdi = first event, rsi = last event) -> rax = events, rdx = bytes
; through the end of the last one. The first event is a TCG_PCR_EVENT (the
; spec id event, SHA-1 layout), the rest TCG_PCR_EVENT2. The firmware's log,
; read before ExitBootServices.
log_walk:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     qword [rel g_att_ndig], 0
    mov     eax, [rdi + 28]             ; TCG_PCR_EVENT: 32-byte header + data
    lea     r8, [rdi + 32 + rax]
    mov     r9d, 1
    cmp     rsi, rdi
    je      .end
.n: cmp     r8, rsi
    ja      .end
    xor     r11d, r11d                  ; 1: a PCR 15 EV_IPL event
    cmp     dword [r8], ATT_PCR
    jne     .np
    cmp     dword [r8 + 4], EV_IPL
    jne     .np
    mov     r11d, 1
.np:
    mov     ecx, [r8 + 8]               ; digest count
    lea     r10, [r8 + 12]
.d: test    ecx, ecx
    jz      .ev
    movzx   eax, word [r10]
    add     r10, 2
    mov     edx, 20
    cmp     eax, 0x0004
    je      .a
    mov     edx, 32
    cmp     eax, 0x000B
    je      .sha256
    cmp     eax, 0x0012
    je      .a
    mov     edx, 48
    cmp     eax, 0x000C
    je      .a
    mov     edx, 64
    cmp     eax, 0x000D
    je      .a
    jmp     .end                        ; unknown algorithm: stop here
.sha256:
    test    r11d, r11d
    jz      .a
    mov     r12, [rel g_att_ndig]
    cmp     r12, 3
    jae     .a
    shl     r12, 5
    lea     rax, [rel g_att_dig]
    add     r12, rax
    mov     rax, [r10]
    mov     [r12], rax
    mov     rax, [r10 + 8]
    mov     [r12 + 8], rax
    mov     rax, [r10 + 16]
    mov     [r12 + 16], rax
    mov     rax, [r10 + 24]
    mov     [r12 + 24], rax
    inc     qword [rel g_att_ndig]
.a: add     r10, rdx
    dec     ecx
    jmp     .d
.ev:
    mov     eax, [r10]
    lea     r8, [r10 + 4 + rax]
    inc     r9d
    jmp     .n
.end:
    mov     eax, r9d
    mov     rdx, r8
    sub     rdx, rbx
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; After ExitBootServices: the vTPM through its CRB interface. Boot core only
; (the HTTP loop).
; ----------------------------------------------------------------------------

; crb_open() -> rax = 0, or -1: the command and response buffers the CRB
; registers name (Azure: the firmware's, which stay usable), locality 0
crb_open:
    xor     eax, eax
    cmp     qword [rel g_crb_ok], 0
    jne     .r
    push    rbx
    mov     edi, CRB_BASE
    mov     esi, 0x1000
    call    plat_map_mmio
    mov     ebx, CRB_BASE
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
    mov     rdi, [rbx + CRB_RSP_PA]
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
    KPUTS   `attest: the vTPM's CRB buffers are not usable\n`
    mov     rax, -1
    pop     rbx
.r: ret

; crb_buf_ok(rdi = address, rsi = size) -> rax = 1 if [address, +size) is
; inside the CRB page or the identity map and size is 1 KiB or more;
; rsi = min(size, TPM_BUF). Keeps rdi.
crb_buf_ok:
    xor     eax, eax
    cmp     rsi, 1024
    jb      .r
    mov     ecx, TPM_BUF
    cmp     rsi, rcx
    cmova   rsi, rcx
    lea     rdx, [rdi + rsi]
    mov     ecx, CRB_BASE
    cmp     rdi, rcx
    jb      .map
    add     ecx, 0x1000
    cmp     rdx, rcx
    jbe     .y
.map:
    test    rdi, rdi
    jz      .r
    cmp     rdx, [rel g_map_top]
    ja      .r
.y: mov     eax, 1
.r: ret

; crb_cmd(rdi = command, rsi = length) -> rax = the TPM response code, or -1
; (no answer, or a malformed one). The response is copied to g_att_rsp,
; g_att_rsplen bytes.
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
    mov     ebx, CRB_BASE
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
    KPUTS   `attest: the vTPM did not answer\n`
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
    mov     [rel g_att_rsplen], rax
    lea     rdi, [rel g_att_rsp]
    mov     rcx, rax
    rep     movsb
    mov     eax, [rel g_att_rsp + 6]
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

; ---- command builder: g_cb is the next byte of g_att_cmd. Each clobbers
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
    lea     rax, [rel g_att_cmd]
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
; cb_send() -> rax = response code, or -1
cb_send:
    lea     rdi, [rel g_att_cmd]
    mov     rsi, [rel g_cb]
    sub     rsi, rdi
    mov     eax, esi
    bswap   eax
    mov     [rdi + 2], eax
    jmp     crb_cmd

; rsp_u16(edi = offset) -> eax, rsp_u32(edi = offset) -> eax: big-endian
; fields of the copied response; the caller checks the bounds
rsp_u16:
    lea     rax, [rel g_att_rsp]
    movzx   eax, word [rax + rdi]
    xchg    al, ah
    ret
rsp_u32:
    lea     rax, [rel g_att_rsp]
    mov     eax, [rax + rdi]
    bswap   eax
    ret

; tpm_nv_size(edi = index) -> rax = response code (0: rdx = the data size)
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
    cmp     qword [rel g_att_rsplen], 24
    jb      .bad
    mov     edi, 22                     ; authPolicy size
    call    rsp_u16
    lea     ebx, [rax + 24]             ; dataSize offset
    lea     eax, [rbx + 2]
    cmp     rax, [rel g_att_rsplen]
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
    cmp     rcx, [rel g_att_rsplen]
    ja      .bad
    lea     rdi, [r13 + r15]
    lea     rsi, [rel g_att_rsp + 16]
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

; tpm_readpub_ak() -> rax = response code; the AK's public area (TPMT_PUBLIC)
; in g_att_akpub, g_att_akpub_len bytes
tpm_readpub_ak:
    mov     edi, 0x8001
    mov     esi, 0x173                  ; ReadPublic
    call    cb_start
    mov     edi, AK_HANDLE
    call    cb_u32
    call    cb_send
    test    rax, rax
    jnz     .r
    mov     edi, 10
    call    rsp_u16
    cmp     eax, AKPUB_MAX
    ja      .bad
    lea     ecx, [rax + 12]
    cmp     rcx, [rel g_att_rsplen]
    ja      .bad
    mov     [rel g_att_akpub_len], rax
    mov     rcx, rax
    lea     rdi, [rel g_att_akpub]
    lea     rsi, [rel g_att_rsp + 12]
    rep     movsb
    xor     eax, eax
    ret
.bad:
    mov     rax, -1
.r: ret

; tpm_hash(rdi = bytes, rsi = length <= 1024) -> rax = response code; the
; SHA-256 in g_att_ud, followed by 32 zeros (the HCL report data)
tpm_hash:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     edi, 0x8001
    mov     esi, 0x17D                  ; Hash
    call    cb_start
    mov     edi, r12d
    call    cb_u16
    mov     rdi, rbx
    mov     rsi, r12
    call    cb_mem
    mov     edi, 0x000B                 ; TPM_ALG_SHA256
    call    cb_u16
    mov     edi, RH_NULL
    call    cb_u32
    call    cb_send
    test    rax, rax
    jnz     .r
    cmp     qword [rel g_att_rsplen], 44
    jb      .bad
    mov     edi, 10
    call    rsp_u16
    cmp     eax, 32
    jne     .bad
    lea     rdi, [rel g_att_ud]
    lea     rsi, [rel g_att_rsp + 12]
    mov     ecx, 32
    rep     movsb
    xor     eax, eax
    mov     ecx, 32
    rep     stosb
    jmp     .r
.bad:
    mov     rax, -1
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; tpm_userdata() -> rax = response code: NV 0x01400002 defined if it is
; not there (owner auth; attributes as the container path's), then written
; with g_att_ud through its own auth
tpm_userdata:
    mov     edi, NV_USERDATA
    call    tpm_nv_size
    test    rax, rax
    jz      .write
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
    mov     edi, NV_USERDATA
    call    cb_u32
    mov     edi, 0x000B                 ; nameAlg SHA-256
    call    cb_u16
    mov     edi, 0x02060006             ; OWNERWRITE AUTHWRITE OWNERREAD AUTHREAD NO_DA, ordinary
    call    cb_u32
    xor     edi, edi
    call    cb_u16                      ; authPolicy: empty
    mov     edi, 64
    call    cb_u16                      ; dataSize
    call    cb_send
    test    rax, rax
    jnz     .r
.write:
    mov     edi, 0x8002
    mov     esi, 0x137                  ; NV_Write
    call    cb_start
    mov     edi, NV_USERDATA
    call    cb_u32
    mov     edi, NV_USERDATA
    call    cb_u32
    call    cb_pw
    mov     edi, 64
    call    cb_u16
    lea     rdi, [rel g_att_ud]
    mov     esi, 64
    call    cb_mem
    xor     edi, edi
    call    cb_u16                      ; offset
    call    cb_send
.r: ret

; tpm_pcrs(rdi = 3-byte selection, rsi = count, rdx = destination) -> rax =
; response code; the SHA-256 values, in PCR order
tpm_pcrs:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     edi, 0x8001
    mov     esi, 0x17E                  ; PCR_Read
    call    cb_start
    mov     edi, 1
    call    cb_u32
    mov     edi, 0x000B
    call    cb_u16
    mov     edi, 3
    call    cb_u8
    mov     rdi, rbx
    mov     esi, 3
    call    cb_mem
    call    cb_send
    test    rax, rax
    jnz     .r
    mov     rax, r12                    ; 28 + count * 34 bytes
    imul    rax, rax, 34
    add     rax, 28
    cmp     rax, [rel g_att_rsplen]
    ja      .bad
    mov     edi, 14
    call    rsp_u32
    cmp     eax, 1
    jne     .bad
    mov     edi, 18
    call    rsp_u16
    cmp     eax, 0x000B
    jne     .bad
    lea     rax, [rel g_att_rsp]
    cmp     byte [rax + 20], 3
    jne     .bad
    mov     ecx, [rax + 21]             ; the selection given back: all of it
    xor     ecx, [rbx]
    and     ecx, 0xFFFFFF
    jnz     .bad
    mov     edi, 24
    call    rsp_u32
    cmp     rax, r12
    jne     .bad
    xor     ecx, ecx
.d: cmp     rcx, r12
    jae     .ok
    imul    rdi, rcx, 34
    add     edi, 30                     ; digest i: size at 28 + 34 i, value after it
    push    rcx
    push    rdi
    sub     edi, 2
    call    rsp_u16
    pop     rsi
    pop     rcx
    cmp     eax, 32
    jne     .bad
    lea     rax, [rel g_att_rsp]
    add     rsi, rax
    mov     rdi, rcx
    shl     rdi, 5
    add     rdi, r13
    push    rcx
    mov     ecx, 32
    rep     movsb
    pop     rcx
    inc     rcx
    jmp     .d
.bad:
    mov     rax, -1
    jmp     .r
.ok:
    xor     eax, eax
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; tpm_quote() -> rax = response code; TPMS_ATTEST in g_att_quote and
; TPMT_SIGNATURE in g_att_sig. qualifyingData: g_att_qd (att_bind).
; PCRs 0-7 and 15, SHA-256; the AK's own scheme.
tpm_quote:
    mov     edi, 0x8002
    mov     esi, 0x158                  ; Quote
    call    cb_start
    mov     edi, AK_HANDLE
    call    cb_u32
    call    cb_pw
    mov     edi, 32
    call    cb_u16
    lea     rdi, [rel g_att_qd]
    mov     esi, 32
    call    cb_mem
    mov     edi, 0x0010                 ; TPM_ALG_NULL
    call    cb_u16
    mov     edi, 1
    call    cb_u32
    mov     edi, 0x000B
    call    cb_u16
    mov     edi, 3
    call    cb_u8
    lea     rdi, [rel sel_quote]
    mov     esi, 3
    call    cb_mem
    call    cb_send
    test    rax, rax
    jnz     .r
    cmp     qword [rel g_att_rsplen], 16
    jb      .bad
    mov     edi, 10
    call    rsp_u32                     ; parameterSize
    lea     r8, [rax + 14]              ; end of the parameters
    cmp     r8, [rel g_att_rsplen]
    ja      .bad
    mov     edi, 14
    call    rsp_u16                     ; quoted: TPM2B_ATTEST
    cmp     eax, QUOTE_MAX
    ja      .bad
    lea     r9, [rax + 16]              ; signature start
    cmp     r9, r8
    ja      .bad
    mov     [rel g_att_quote_len], rax
    lea     rdi, [rel g_att_quote]
    lea     rsi, [rel g_att_rsp + 16]
    mov     rcx, rax
    rep     movsb
    mov     rcx, r8
    sub     rcx, r9
    cmp     rcx, QUOTE_MAX
    ja      .bad
    mov     [rel g_att_sig_len], rcx
    lea     rdi, [rel g_att_sig]
    lea     rsi, [rel g_att_rsp]
    add     rsi, r9
    rep     movsb
    xor     eax, eax
    ret
.bad:
    mov     rax, -1
.r: ret

; ---- answer helpers ----

; ob_hex(rdi = bytes, rsi = length): lower-case hex
ob_hex:
    mov     rdx, [rel g_ob]
    lea     r8, [rel hexdig]
.l: test    rsi, rsi
    jz      .e
    movzx   eax, byte [rdi]
    mov     ecx, eax
    shr     eax, 4
    and     ecx, 15
    mov     al, [r8 + rax]
    mov     cl, [r8 + rcx]
    mov     [rdx], al
    mov     [rdx + 1], cl
    add     rdx, 2
    inc     rdi
    dec     rsi
    jmp     .l
.e: mov     [rel g_ob], rdx
    ret

; ob_b64(rdi = bytes, rsi = length): standard base64 with padding, in quotes
; (Go's encoding/json for []byte)
ob_b64:
    push    rbx
    mov     rdx, [rel g_ob]
    mov     byte [rdx], '"'
    inc     rdx
    lea     r8, [rel b64dig]
.l: cmp     rsi, 3
    jb      .tail
    movzx   eax, byte [rdi]
    shl     eax, 8
    mov     al, [rdi + 1]
    shl     eax, 8
    mov     al, [rdi + 2]
    call    .quad
    add     rdi, 3
    sub     rsi, 3
    jmp     .l
.tail:
    test    rsi, rsi
    jz      .end
    movzx   eax, byte [rdi]
    shl     eax, 16
    cmp     rsi, 2
    jb      .one
    movzx   ecx, byte [rdi + 1]
    shl     ecx, 8
    or      eax, ecx
    call    .quad
    mov     byte [rdx - 1], '='
    jmp     .end
.one:
    call    .quad
    mov     word [rdx - 2], '=='
.end:
    mov     byte [rdx], '"'
    inc     rdx
    mov     [rel g_ob], rdx
    pop     rbx
    ret
.quad:                                  ; eax = 24 bits -> 4 characters at rdx
    mov     ebx, eax
    shr     ebx, 18
    and     ebx, 63
    mov     cl, [r8 + rbx]
    mov     [rdx], cl
    mov     ebx, eax
    shr     ebx, 12
    and     ebx, 63
    mov     cl, [r8 + rbx]
    mov     [rdx + 1], cl
    mov     ebx, eax
    shr     ebx, 6
    and     ebx, 63
    mov     cl, [r8 + rbx]
    mov     [rdx + 2], cl
    mov     ebx, eax
    and     ebx, 63
    mov     cl, [r8 + rbx]
    mov     [rdx + 3], cl
    add     rdx, 4
    ret

; ob_event(rdi = name, rsi = path, rdx = digest index, rcx = absent)
ob_event:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    OBS     `{"name":"`
    mov     rdi, rbx
    call    ob_s
    OBS     `","path":`
    mov     rdi, r12
    call    k_strlen
    mov     rdi, r12
    mov     rsi, rax
    call    ob_json
    OBS     `,"sha256":"`
    mov     rdi, r13
    shl     rdi, 5
    lea     rax, [rel g_att_dig]
    add     rdi, rax
    mov     esi, 32
    call    ob_hex
    OBS     `"`
    test    r14, r14
    jz      .e
    OBS     `,"absent":true`
.e: OBS     `}`
    add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ob_pcr(edi = index, rsi = 32-byte value)
ob_pcr:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     ebx, edi
    mov     r12, rsi
    OBS     `"`
    mov     edi, ebx
    call    ob_u
    OBS     `":"`
    mov     rdi, r12
    mov     esi, 32
    call    ob_hex
    OBS     `"`
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ob_events(): ","events":[...]
ob_events:
    sub     rsp, 8
    OBS     `","events":[`
    lea     rdi, [rel s_n_config]
    lea     rsi, [rel s_p_config]
    xor     edx, edx
    mov     rcx, [rel g_att_cfg_absent]
    call    ob_event
    OBS     `,`
    lea     rdi, [rel s_n_manifest]
    lea     rsi, [rel s_p_manifest]
    mov     edx, 1
    mov     rcx, [rel g_att_build_absent]
    call    ob_event
    OBS     `,`
    lea     rdi, [rel s_n_model]
    mov     rsi, [rel g_cfg + CFG_MODEL]
    test    rsi, rsi
    jnz     .mp
    lea     rsi, [rel s_empty]
.mp:
    mov     edx, 2
    mov     rcx, [rel g_att_model_absent]
    call    ob_event
    OBS     `]`
    add     rsp, 8
    ret

; sha_of(rdi = bytes, rsi = length, rdx = 32 bytes for the SHA-256, which may be
; the bytes themselves)
sha_of:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    lea     rdi, [rel g_att_sha]
    call    sha256_init
    lea     rdi, [rel g_att_sha]
    mov     rsi, rbx
    mov     rdx, r12
    call    sha256_update
    lea     rdi, [rel g_att_sha]
    mov     rsi, r13
    call    sha256_final
    pop     r13
    pop     r12
    pop     rbx
    ret

; parse_nonce(rdi = request, rsi = header length) -> rax = nonce bytes in
; g_att_nonce (16 to 64), or 0: "nonce=HEX" in the request line's query. The
; limit of 64 also keeps SHA-256(nonce) apart from what att_bind makes.
parse_nonce:
    lea     r10, [rel s_q_nonce]
    mov     r11d, 6
    lea     r9, [rel g_att_nonce]
    call    parse_param
    cmp     rax, 16
    jge     .r
    xor     eax, eax
.r: ret

; parse_receipt(rdi = request, rsi = header length) -> rax = 0: no "receipt=HEX"
; in the query; 32: its bytes are in g_att_rec; else: not a SHA-256.
; g_att_rec_on says so for att_bind and the evidence
parse_receipt:
    lea     r10, [rel s_q_receipt]
    mov     r11d, 8
    lea     r9, [rel g_att_rec]
    call    parse_param
    xor     ecx, ecx
    cmp     rax, 32
    sete    cl
    mov     [rel g_att_rec_on], rcx
    cmp     rax, -2
    jne     .r
    xor     eax, eax
    ret
.r: test    rax, rax                    ; "receipt=" and nothing is no SHA-256 either
    jnz     .q
    dec     rax
.q: ret

; att_bind(rdi = SHA-256(nonce), rsi = 32 bytes for what the hardware is to sign):
; the same 32 bytes, or, for evidence that names a receipt, SHA-256 of
; "TIE receipt v1", 0, SHA-256(nonce) and the receipt's SHA-256: 79 bytes, more than
; a nonce can have (server/internal/attest/evidence.go, ReceiptBinding)
att_bind:
    movdqu  xmm0, [rdi]
    movdqu  xmm1, [rdi + 16]
    cmp     qword [rel g_att_rec_on], 0
    jne     .rec
    movdqu  [rsi], xmm0
    movdqu  [rsi + 16], xmm1
    ret
.rec:
    lea     rdi, [rel g_att_bind]
    movdqu  [rdi + 15], xmm0
    movdqu  [rdi + 31], xmm1
    movdqu  xmm0, [rel g_att_rec]
    movdqu  xmm1, [rel g_att_rec + 16]
    movdqu  [rdi + 47], xmm0
    movdqu  [rdi + 63], xmm1
    mov     rax, [rel s_bind]
    mov     [rdi], rax
    mov     rax, [rel s_bind + 7]
    mov     [rdi + 7], rax
    mov     rdx, rsi
    mov     esi, 79
    jmp     sha_of

; parse_param(rdi = request, rsi = header length, r10 = "NAME=", r11 = its length, r9 = 64
; bytes) -> rax = how many bytes NAME=HEX in the request line's query has, now at r9;
; -1: no whole bytes of hex, or more than 64; -2: no such parameter
parse_param:
    xor     ecx, ecx
.q: cmp     rcx, rsi                    ; the '?' of the request line
    jae     .none
    movzx   eax, byte [rdi + rcx]
    cmp     eax, `\r`
    je      .none
    cmp     eax, `\n`
    je      .none
    inc     rcx
    cmp     eax, '?'
    jne     .q
.par:                                   ; rcx: start of a parameter
    lea     rax, [rcx + r11]
    cmp     rax, rsi
    jae     .none
    xor     r8d, r8d
.n: movzx   eax, byte [r10 + r8]
    lea     rdx, [rcx + r8]
    cmp     al, [rdi + rdx]
    jne     .skip
    inc     r8
    cmp     r8, r11
    jb      .n
    add     rcx, r11
    xor     r8d, r8d                    ; bytes
.h: lea     rax, [rcx + 1]
    cmp     rax, rsi
    jae     .bad
    movzx   eax, byte [rdi + rcx]
    call    .nib
    js      .end
    mov     edx, eax
    movzx   eax, byte [rdi + rcx + 1]
    call    .nib
    js      .bad                        ; an odd digit count
    shl     edx, 4
    or      eax, edx
    cmp     r8, 64
    jae     .bad
    mov     [r9 + r8], al
    inc     r8
    add     rcx, 2
    jmp     .h
.end:
    movzx   eax, byte [rdi + rcx]
    cmp     eax, ' '
    je      .len
    cmp     eax, '&'
    jne     .bad
.len:
    mov     rax, r8
    ret
.skip:                                  ; to the next '&', or the end
    cmp     rcx, rsi
    jae     .none
    movzx   eax, byte [rdi + rcx]
    inc     rcx
    cmp     eax, '&'
    je      .par
    cmp     eax, ' '
    jne     .skip
.none:
    mov     rax, -2
    ret
.bad:
    mov     rax, -1
    ret
.nib:                                   ; eax = hex digit -> 0..15, or -1 (SF)
    cmp     eax, '0'
    jb      .nn
    cmp     eax, '9'
    jbe     .nd
    or      eax, 0x20
    cmp     eax, 'a'
    jb      .nn
    cmp     eax, 'f'
    ja      .nn
    sub     eax, 'a' - 10
    test    eax, eax
    ret
.nd:
    sub     eax, '0'
    test    eax, eax
    ret
.nn:
    mov     eax, -1
    test    eax, eax
    ret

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

; which_receipt(rdi = request, rsi = header length) -> rax = 0: evidence for the nonce
; alone, or for a receipt that this image wrote (g_att_rec, g_att_rec_on). Else an
; HTTP status, rdx = code, rcx = message: the hardware signs for no other receipt
which_receipt:
    sub     rsp, 8
    call    parse_receipt
    test    rax, rax
    jz      .r
    cmp     rax, 32
    jne     .bad
    lea     rdi, [rel g_att_rec]
    call    rc_known
    test    eax, eax
    jz      .unknown
    xor     eax, eax
.r: add     rsp, 8
    ret
.bad:
    mov     eax, 400
    lea     rdx, [rel s_c_receipt]
    lea     rcx, [rel s_m_receipt]
    jmp     .r
.unknown:
    mov     eax, 404
    lea     rdx, [rel s_c_unknown]
    lea     rcx, [rel s_m_unknown]
    jmp     .r

; ob_receipt(): behind the nonce's digits, the receipt's, if there is one
ob_receipt:
    cmp     qword [rel g_att_rec_on], 0
    je      .r
    sub     rsp, 8
    OBS     `","receipt":"`
    lea     rdi, [rel g_att_rec]
    mov     esi, 32
    call    ob_hex
    add     rsp, 8
.r: ret

; ----------------------------------------------------------------------------
; attest_http(rdi = request, rsi = header length, rdx = connection) -> eax =
; HTTP status: 200 with the evidence at g_ob (ob_reset done by the caller), or
; an error with rdx = code, rcx = message (nothing written). 0: not yet, call
; again with the same request
; r13 = request, r14 = its length, r15 = connection
; ----------------------------------------------------------------------------
attest_http:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    cmp     qword [rel g_att_ndig], 3   ; measured before ExitBootServices
    jb      .off
    cmp     qword [rel g_att_fail], 0
    jne     .off
    mov     r13, rdi
    mov     r14, rsi
    mov     r15, rdx
    mov     rdi, r15
    call    tq_turn
    mov     rcx, [rel g_tq_conn]        ; the connection being answered
    test    rcx, rcx
    jz      .free
    mov     rdx, [rcx + H_START]
    cmp     rdx, [rel g_tq_start]
    jne     .free                       ; that one is gone, its place another's
    cmp     rcx, r15
    je      .on
    cmp     dword [rcx + T_STATE], TS_OPEN
    jne     .free
    test    dword [rcx + T_FLAGS], TF_DEAD | TF_APP_DONE
    jz      .later
.free:
    mov     qword [rel g_tq_conn], 0
    test    rax, rax
    jz      .later                      ; somebody asked before
    mov     rdi, r13
    mov     rsi, r14
    call    parse_nonce
    test    rax, rax
    jz      .badnonce
    mov     [rel g_tq_nonce_len], rax
    call    which_receipt               ; (rdi, rsi: still the request)
    test    rax, rax
    jnz     .r
    cmp     qword [rel g_tdx], 0
    jne     .tstart
    jmp     .astart
.on:                                    ; this connection's turn goes on
    cmp     qword [rel g_tdx], 0
    jne     .tpoll
    cmp     qword [rel g_az_step], AZ_QUOTE
    je      .aquote
    call    plat_clock_ns
    sub     rax, [rel g_tq_at]
    cmp     rax, HCL_WAIT_NS
    jae     .hcl
.later:
    xor     eax, eax
    jmp     .r

    ; ---- Azure ----
.astart:
    lea     rdi, [rel g_att_nonce]
    mov     rsi, [rel g_tq_nonce_len]
    call    tpm_hash
    lea     rdi, [rel s_st_hash]
    test    rax, rax
    jnz     .tpmfail
    lea     rdi, [rel g_att_ud]
    lea     rsi, [rel g_att_qd]
    call    att_bind
    call    tpm_readpub_ak
    lea     rdi, [rel s_st_ak]
    test    rax, rax
    jnz     .tpmfail
    ; AK certificate (informational): index auth, else owner
    mov     qword [rel g_att_akcert_len], 0
    mov     edi, NV_AKCERT
    call    tpm_nv_size
    test    rax, rax
    jnz     .nocert
    cmp     edx, AKCERT_MAX
    ja      .nocert
    mov     ebx, edx
    mov     edi, NV_AKCERT
    mov     esi, NV_AKCERT
    lea     rdx, [rel g_att_akcert]
    mov     ecx, ebx
    call    tpm_nv_read
    test    rax, rax
    jz      .cert
    mov     edi, NV_AKCERT
    mov     esi, RH_OWNER
    lea     rdx, [rel g_att_akcert]
    mov     ecx, ebx
    call    tpm_nv_read
    test    rax, rax
    jnz     .nocert
.cert:
    mov     [rel g_att_akcert_len], rbx
.nocert:
    ; the HCL report, refreshed with SHA-256(nonce): Azure's, if it is there
    mov     qword [rel g_att_hcl_len], 0
    mov     qword [rel g_att_ud_err], 0
    mov     edi, NV_REPORT
    call    tpm_nv_size
    test    rax, rax
    jnz     .nohcl
    cmp     edx, HCL_MAX
    ja      .nohcl
    mov     [rel g_az_size], rdx
    mov     qword [rel g_az_left], HCL_TRIES
    call    tpm_userdata
    test    rax, rax
    jz      .udok
    mov     [rel g_att_ud_err], rax
    lea     rdi, [rel s_st_ud]
    call    tpm_say
.udok:
.hcl:
    mov     r12, [rel g_az_size]
    mov     edi, NV_REPORT
    mov     esi, RH_OWNER
    lea     rdx, [rel g_att_hcl]
    mov     ecx, r12d
    call    tpm_nv_read
    test    rax, rax
    jz      .hclok
    mov     edi, NV_REPORT
    mov     esi, NV_REPORT
    lea     rdx, [rel g_att_hcl]
    mov     ecx, r12d
    call    tpm_nv_read
    lea     rdi, [rel s_st_hcl]
    test    rax, rax
    jnz     .tpmfail
.hclok:
    mov     [rel g_att_hcl_len], r12
    call    hcl_fresh
    test    rax, rax
    jnz     .fresh
    cmp     qword [rel g_az_left], 0    ; it never came: the verifier says so
    je      .fresh
    dec     qword [rel g_az_left]
    mov     qword [rel g_az_step], AZ_READ
    jmp     .hold
.fresh:
    cmp     r12, HCL_RT
    jb      .nohcl
    cmp     dword [rel g_att_hcl + HCL_TYPE], HCL_TYPE_TDX
    jne     .nohcl
    mov     eax, [rel g_att_hcl + HCL_RTLEN]
    sub     r12, HCL_RT
    cmp     rax, r12
    ja      .noquote
    lea     rdi, [rel g_att_hcl + HCL_RT] ; the REPORT_DATA to expect
    mov     rsi, rax
    lea     rdx, [rel g_az_rd]
    call    sha_of
    lea     rdi, [rel g_att_hcl + HCL_TD]
    call    md_quote_start
    mov     qword [rel g_az_step], AZ_QUOTE
.hold:                                  ; this connection keeps the turn
    mov     [rel g_tq_conn], r15
    mov     rax, [r15 + H_START]
    mov     [rel g_tq_start], rax
    call    plat_clock_ns
    mov     [rel g_tq_at], rax
    jmp     .later
.aquote:
    lea     rdi, [rel g_tdx_quote]
    mov     esi, QUOTE_ROOM
    call    md_quote_poll
    test    rax, rax
    jz      .later
    js      .noquote
    mov     [rel g_tdx_quote_len], rax
    call    quote_ok
    test    rax, rax
    jz      .noquote
.nohcl:
    lea     rdi, [rel sel_0_7]
    mov     esi, 8
    lea     rdx, [rel g_att_pcrs]
    call    tpm_pcrs
    lea     rdi, [rel s_st_pcr]
    test    rax, rax
    jnz     .tpmfail
    lea     rdi, [rel sel_15]
    mov     esi, 1
    lea     rdx, [rel g_att_pcrs + 8 * 32]
    call    tpm_pcrs
    lea     rdi, [rel s_st_pcr]
    test    rax, rax
    jnz     .tpmfail
    call    tpm_quote
    lea     rdi, [rel s_st_quote]
    test    rax, rax
    jnz     .tpmfail

    ; ---- the evidence ----
    mov     qword [rel g_tq_conn], 0
    OBS     `{"schema":"tie.attestation/v1","kind":"baremetal","nonce":"`
    lea     rdi, [rel g_att_nonce]
    mov     rsi, [rel g_tq_nonce_len]
    call    ob_hex
    call    ob_receipt
    OBS     `","arch":"amd64","pcr":15,"pcr_base":"`
    lea     rdi, [rel g_att_zero]
    mov     esi, 32
    call    ob_hex
    call    ob_events
    OBS     `,"pcrs":{`
    xor     ebx, ebx
.p: mov     edi, ebx
    mov     rsi, rbx
    shl     rsi, 5
    lea     rax, [rel g_att_pcrs]
    add     rsi, rax
    call    ob_pcr
    OBS     `,`
    inc     ebx
    cmp     ebx, 8
    jb      .p
    mov     edi, 15
    lea     rsi, [rel g_att_pcrs + 8 * 32]
    call    ob_pcr
    OBS     `},"quote":{"attest":`
    lea     rdi, [rel g_att_quote]
    mov     rsi, [rel g_att_quote_len]
    call    ob_b64
    OBS     `,"signature":`
    lea     rdi, [rel g_att_sig]
    mov     rsi, [rel g_att_sig_len]
    call    ob_b64
    OBS     `},"ak":{"public":`
    lea     rdi, [rel g_att_akpub]
    mov     rsi, [rel g_att_akpub_len]
    call    ob_b64
    OBS     `,"handle":"0x81000003"`
    mov     rsi, [rel g_att_akcert_len]
    test    rsi, rsi
    jz      .akend
    lea     rdi, [rel g_att_akcert]
    call    der_len                     ; the index is larger than the certificate
    mov     rsi, rax
    push    rsi
    push    rsi
    OBS     `,"cert":`
    pop     rsi
    pop     rsi
    lea     rdi, [rel g_att_akcert]
    call    ob_b64
.akend:
    OBS     `}`
    cmp     qword [rel g_att_hcl_len], 0
    je      .noplat
    cmp     dword [rel g_att_hcl + HCL_TYPE], HCL_TYPE_TDX
    je      .aztdx
    OBS     `,"platform":{"type":"azure-sev-snp","hcl_report":`
    jmp     .hclrep
.aztdx:
    OBS     `,"platform":{"type":"azure-tdx","td_quote":`
    lea     rdi, [rel g_tdx_quote]
    mov     rsi, [rel g_tdx_quote_len]
    call    ob_b64
    OBS     `,"hcl_report":`
.hclrep:
    lea     rdi, [rel g_att_hcl]
    mov     rsi, [rel g_att_hcl_len]
    call    ob_b64
    cmp     qword [rel g_att_ud_err], 0
    jne     .uderr
    OBS     `,"user_data":"`
    lea     rdi, [rel g_att_ud]
    mov     esi, 64
    call    ob_hex
    OBS     `"}`
    jmp     .noplat
.uderr:
    OBS     `,"user_data_error":"the vTPM refused NV 0x01400002"}`
.noplat:
    mov     rsi, [rel g_att_build_len]
    test    rsi, rsi
    jz      .nobuild
    OBS     `,"build":`
    mov     rdi, [rel g_att_build]
    mov     rsi, [rel g_att_build_len]
    call    ob_b64
.nobuild:
    OBS     `,"event_log":`
    mov     rdi, [rel g_att_log]
    mov     rsi, [rel g_att_log_len]
    call    ob_b64
    OBS     `}\n`
    mov     eax, 200
    jmp     .r

    ; ---- a TDX guest ----
.tpoll:
    call    tdx_quote_poll
    cmp     rax, 1
    je      .tquote
    test    rax, rax
    jnz     .noquote
    call    plat_clock_ns
    sub     rax, [rel g_tq_at]
    mov     rcx, TDX_TIMEOUT_NS
    cmp     rax, rcx
    jb      .later
.noquote:
    mov     qword [rel g_tq_conn], 0
    KPUTS   `attest: the host gave no quote for this report\n`
    mov     eax, 500
    lea     rdx, [rel s_c_failed]
    lea     rcx, [rel s_m_noquote]
    jmp     .r
.tstart:
    lea     rdi, [rel g_att_nonce]      ; REPORT_DATA: SHA-256(nonce), or att_bind's || M
    mov     rsi, [rel g_tq_nonce_len]
    lea     rdx, [rel g_att_ud]
    call    sha_of
    lea     rdi, [rel g_att_ud]
    mov     rsi, rdi
    call    att_bind
    lea     rbx, [rel g_att_m]
    pxor    xmm0, xmm0
    movdqu  [rbx], xmm0
    movdqu  [rbx + 16], xmm0
    xor     r12d, r12d
.m: mov     rcx, r12                    ; M = SHA-256(M || digest)
    shl     rcx, 5
    lea     rax, [rel g_att_dig]
    movdqu  xmm0, [rax + rcx]
    movdqu  xmm1, [rax + rcx + 16]
    movdqu  [rbx + 32], xmm0
    movdqu  [rbx + 48], xmm1
    mov     rdi, rbx
    mov     esi, 64
    mov     rdx, rbx
    call    sha_of
    inc     r12
    cmp     r12, 3
    jb      .m
    movdqu  xmm0, [rbx]
    movdqu  xmm1, [rbx + 16]
    movdqu  [rel g_att_ud + 32], xmm0
    movdqu  [rel g_att_ud + 48], xmm1
    lea     rdi, [rel g_att_ud]
    call    tdx_quote_start
    cmp     rax, 1
    je      .tbusy
    test    rax, rax
    jnz     .noquote
    jmp     .hold
.tquote:
    mov     qword [rel g_tq_conn], 0
    OBS     `{"schema":"tie.attestation/v1","kind":"baremetal","nonce":"`
    lea     rdi, [rel g_att_nonce]
    mov     rsi, [rel g_tq_nonce_len]
    call    ob_hex
    call    ob_receipt
    OBS     `","arch":"amd64","pcr_base":"`
    lea     rdi, [rel g_att_zero]
    mov     esi, 32
    call    ob_hex
    call    ob_events
    OBS     `,"platform":{"type":"tdx","td_quote":`
    lea     rdi, [rel g_tdx_quote]
    mov     rsi, [rel g_tdx_quote_len]
    call    ob_b64
    OBS     `}`
    mov     rax, [rel g_tdx_log]
    mov     [rel g_att_log], rax
    mov     rax, [rel g_tdx_log_len]
    mov     [rel g_att_log_len], rax
    jmp     .noplat
.tbusy:
    mov     eax, 503
    lea     rdx, [rel s_c_failed]
    lea     rcx, [rel s_m_busy]
    jmp     .r

.tpmfail:
    mov     qword [rel g_tq_conn], 0
    call    tpm_say
    mov     eax, 500
    lea     rdx, [rel s_c_failed]
    lea     rcx, [rel s_m_failed]
    jmp     .r
.badnonce:
    mov     eax, 400
    lea     rdx, [rel s_c_nonce]
    lea     rcx, [rel s_m_nonce]
    jmp     .r
.off:
    mov     eax, 404
    lea     rdx, [rel s_c_notfound]
    lea     rcx, [rel s_m_off]
.r: pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; tq_turn(rdi = connection): it waits for evidence -> rax = 1 if none that has
; waited longer still does, else 0
tq_turn:
    mov     r8, [rdi + H_START]
    lea     rsi, [rel g_tcbs]
    lea     rdx, [rel g_tq_want]
    mov     rax, rdi
    sub     rax, rsi
    shr     rax, 7
%if T_SIZE != 128
%error "tq_turn divides by T_SIZE"
%endif
    mov     [rdx + rax * 8], r8
    mov     ecx, TCP_MAX_CONN
.l: mov     rax, [rdx]                  ; when that one was first looked at
    test    rax, rax
    jz      .n
    cmp     rax, r8
    jae     .n
    cmp     rax, [rsi + H_START]
    jne     .gone                       ; another connection's place by now
    cmp     dword [rsi + T_STATE], TS_OPEN
    jne     .gone
    test    dword [rsi + T_FLAGS], TF_DEAD | TF_APP_DONE
    jnz     .gone
    xor     eax, eax
    ret
.gone:
    mov     qword [rdx], 0
.n: add     rdx, 8
    add     rsi, T_SIZE
    dec     ecx
    jnz     .l
    mov     eax, 1
    ret

; hcl_fresh() -> rax = 1 if the HCL report's runtime data has "user-data" as
; written (g_att_ud, hex in either case), or it could not be written, or the
; report has no such field to look at; 0: an older report
hcl_fresh:
    mov     eax, 1
    cmp     qword [rel g_att_ud_err], 0
    jne     .r
    mov     rcx, [rel g_att_hcl_len]
    sub     rcx, HCL_RT + s_userdata_len + 128
    jbe     .r
    lea     rdi, [rel g_att_hcl + HCL_RT]
    lea     rsi, [rel s_userdata]
.f: xor     edx, edx                    ; find the field
.c: mov     r8b, [rsi + rdx]
    cmp     r8b, [rdi + rdx]
    jne     .n
    inc     edx
    cmp     edx, s_userdata_len
    jb      .c
    add     rdi, s_userdata_len
    lea     rsi, [rel g_att_ud]
    lea     r9, [rel hexdig]
    xor     edx, edx
.d: movzx   r8d, byte [rsi]             ; a byte, two digits
    mov     r10d, r8d
    shr     r8d, 4
    and     r10d, 15
    mov     r8b, [r9 + r8]
    mov     r10b, [r9 + r10]
    mov     r11b, [rdi]
    or      r11b, 0x20                  ; lower case; digits have the bit
    cmp     r11b, r8b
    jne     .old
    mov     r11b, [rdi + 1]
    or      r11b, 0x20
    cmp     r11b, r10b
    jne     .old
    inc     rsi
    add     rdi, 2
    inc     edx
    cmp     edx, 64
    jb      .d
.r: ret
.n: inc     rdi
    dec     rcx
    jnz     .f
    ret
.old:
    xor     eax, eax
    ret

; quote_ok() -> rax = 1 if g_tdx_quote is a TD quote over the HCL report's runtime
; data: version 4 or, 6 bytes longer before the body, 5; REPORT_DATA = g_az_rd
; and 32 zeros. For the host's mistakes: the verifier checks it all again.
quote_ok:
    sub     rsp, 8
    lea     rdi, [rel g_tdx_quote]
    mov     rcx, [rel g_tdx_quote_len]
    movzx   eax, word [rdi]
    cmp     eax, 4
    je      .v
    cmp     eax, 5
    jne     .no
    add     rdi, 6
    sub     rcx, 6
    jbe     .no
.v: cmp     rcx, QUOTE_MIN
    jb      .no
    add     rdi, QUOTE_RD
    lea     rsi, [rel g_az_rd]
    mov     edx, 64
    call    k_memeq
    jmp     .r
.no:
    xor     eax, eax
.r: add     rsp, 8
    ret

; der_len(rdi = DER, rsi = bytes available) -> rax = the first element's
; length (rsi if it does not parse or does not fit)
der_len:
    mov     rax, rsi
    cmp     rsi, 4
    jb      .r
    cmp     byte [rdi], 0x30
    jne     .r
    movzx   ecx, byte [rdi + 1]
    cmp     ecx, 0x80
    jb      .short
    cmp     ecx, 0x81
    je      .one
    cmp     ecx, 0x82
    jne     .r
    movzx   ecx, word [rdi + 2]
    xchg    cl, ch
    add     ecx, 4
    jmp     .fit
.one:
    movzx   ecx, byte [rdi + 2]
    add     ecx, 3
    jmp     .fit
.short:
    add     ecx, 2
.fit:
    cmp     rcx, rsi
    ja      .r
    mov     rax, rcx
.r: ret

section .rodata
align 8
guid_tcg2:                              ; EFI_TCG2_PROTOCOL 607f766c-7455-42be-930b-e4d76db2720f
    dd      0x607f766c
    dw      0x7455, 0x42be
    db      0x93, 0x0b, 0xe4, 0xd7, 0x6d, 0xb2, 0x72, 0x0f
TCGEV   ev_config, "tie:config"
TCGEV   ev_manifest, "tie:manifest"
TCGEV   ev_model, "tie:model"
sel_0_7:        db 0xFF, 0x00, 0x00
sel_15:         db 0x00, 0x80, 0x00
sel_quote:      db 0xFF, 0x80, 0x00
hexdig:         db "0123456789abcdef"
b64dig:         db "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
s_build_file:   db "LICENSES\BUILD.JSON", 0
s_n_config:     db "config", 0
s_n_manifest:   db "manifest", 0
s_n_model:      db "model", 0
s_p_config:     db "LLM.CFG", 0
s_p_manifest:   db "LICENSES/BUILD.JSON", 0
s_empty:        db 0
s_st_hash:      db "TPM2_Hash", 0
s_st_ak:        db "ReadPublic 0x81000003", 0
s_st_ud:        db "NV 0x01400002 (report data)", 0
s_st_hcl:       db "NV_Read 0x01400001 (HCL report)", 0
s_st_pcr:       db "PCR_Read", 0
s_st_quote:     db "Quote", 0
s_userdata:     db '"user-data":"'
s_userdata_len  equ $ - s_userdata
s_c_failed:     db "attestation_failed", 0
s_m_failed:     db "the TPM did not produce evidence", 0
s_m_noquote:    db "the host gave no quote", 0
s_m_busy:       db "the host has not finished an earlier quote", 0
s_c_nonce:      db "invalid_nonce", 0
s_m_nonce:      db "nonce must be 16 to 64 bytes in hex", 0
s_q_nonce:      db "nonce="
s_q_receipt:    db "receipt="
s_bind:         db "TIE receipt v1", 0
s_c_receipt:    db "invalid_receipt", 0
s_m_receipt:    db "receipt must be the SHA-256 of a receipt, in hex", 0
s_c_unknown:    db "unknown_receipt", 0
s_m_unknown:    db "this image has written no such receipt since it started, or more than 1,024 since that one", 0
s_c_notfound:   db "not_found", 0
s_m_off:        db "attestation is off: nothing was measured at boot", 0

section .bss
alignb 16
g_tcg2:             resq 1
g_att_tried:        resq 1
g_att_fail:         resq 1
g_att_cfg_done:     resq 1
g_att_cfg_absent:   resq 1
g_att_build:        resq 1
g_att_build_len:    resq 1
g_att_build_absent: resq 1
g_att_model_absent: resq 1
g_att_log:          resq 1
g_att_log_len:      resq 1
g_att_log_events:   resq 1
g_att_log_trunc:    resq 1
g_att_ndig:         resq 1
g_att_dig:          resb 3 * 32
g_att_dummy:        resq 1
g_crb_ok:           resq 1
g_crb_cmd:          resq 1
g_crb_cmdsz:        resq 1
g_crb_rsp:          resq 1
g_crb_rspsz:        resq 1
g_cb:               resq 1
g_att_rsplen:       resq 1
g_att_akpub_len:    resq 1
g_att_akcert_len:   resq 1
g_att_hcl_len:      resq 1
g_att_ud_err:       resq 1
g_att_quote_len:    resq 1
g_att_sig_len:      resq 1
g_att_nonce:        resb 64
g_att_ud:           resb 64
g_att_qd:           resb 32             ; what the vTPM's quote is asked for with
g_att_rec:          resb 32             ; the receipt that the evidence is for,
g_att_rec_on:       resq 1              ; if there is one
g_att_bind:         resb 80
g_att_zero:         resb 32
g_att_m:            resb 64
g_att_sha:          resb SHA_SIZE
g_tq_want:          resq TCP_MAX_CONN   ; H_START of each place's connection that waits
g_az_step:          resq 1              ; AZ_*, for g_tq_conn
g_az_size:          resq 1              ; bytes of the HCL report's index
g_az_left:          resq 1              ; tries left for a fresh one
g_az_rd:            resb 64             ; SHA-256(runtime data) and 32 zeros
g_tq_conn:          resq 1              ; the connection being answered over time, or 0
g_tq_start:         resq 1              ; its H_START: the place may be another's by now
g_tq_at:            resq 1
g_tq_nonce_len:     resq 1
g_att_pcrs:         resb 9 * 32
alignb 16
g_att_cmd:          resb TPM_BUF
g_att_rsp:          resb TPM_BUF
g_att_akpub:        resb AKPUB_MAX
g_att_akcert:       resb AKCERT_MAX
g_att_hcl:          resb HCL_MAX
g_att_quote:        resb QUOTE_MAX
g_att_sig:          resb QUOTE_MAX
