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
; piece by piece (efi_copy_read). With HTTPS (BM_TLS) a fourth, "tie:tls": the public
; half of the key that tls.asm has just made (SubjectPublicKeyInfo), whose SHA-256 a client
; compares with the key of its own connection.
;
; After ExitBootServices (the vTPM's CRB interface, our own driver):
;   attest_http       GET /v1/attestation?nonce=HEX (16 to 64 bytes): the
;                     container path's evidence (tie.attestation/v1) with
;                     kind "baremetal" and the event log.
; The nonce is hashed by the vTPM (TPM2_Hash), as the container path does it with
; Go's SHA-256:
; quote qualifyingData = SHA-256(nonce), NV 0x01400002 (report data, defined
; here as the container does) = SHA-256(nonce) || 32 zeros, then NV
; 0x01400001 (the HCL report, which the paravisor regenerates with that
; report data when it is read from offset 0, but not within two seconds or so of
; the last time: an older one is read again, HCL_TRIES times at most).
; On Intel TDX the HCL report holds a TD report, which nobody else can check: the
; Azure host's quoting enclave makes it a TD quote (metadata.asm, md_quote_start).
;
; No hashing or signing code for this: the firmware and the vTPM do all of it.
; The TPM's driver is tpm.asm; what AWS's evidence has too is in evidence.asm.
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
%include "evidence.inc"

%define ST_BOOT         96
%define BS_ALLOC_PAGES  40
%define F_CLOSE         16
%define F_READ          32
%define F_GETPOS        48
%define F_SETPOS        56

%define AK_HANDLE       0x81000003
%define NV_REPORT       0x01400001
%define NV_USERDATA     0x01400002
%define NV_AKCERT       0x01C101D0
%define RH_OWNER        0x40000001
%define RH_NULL         0x40000007
%define HCL_MAX         8192
%define AKCERT_MAX      4096
%define AKPUB_MAX       1024
%define QUOTE_MAX       2048

extern efi_puts, efi_putu, efi_open, g_efi_systab, g_payload, g_payload_len
extern g_tsc_stall_hz
extern kputs, plat_clock_ns
%ifdef BM_TLS
extern tls_unasked
%endif
extern g_ob, ob_s, ob_u
extern cb_u8, cb_u16, cb_u32, cb_mem, cb_start, cb_pw, cb_send, rsp_u16, rsp_u32
extern tpm_nv_size, tpm_nv_read, tpm_nv_define, tpm_nv_write, tpm_say, g_tpm_rsp, g_tpm_rsplen
extern g_tdx, tdx_extend, tdx_quote_start, tdx_quote_poll
extern g_tdx_quote, g_tdx_quote_len, g_tdx_log, g_tdx_log_len
extern k_memeq
extern md_quote_start, md_quote_poll, g_tcbs
%ifdef BM_TLS
extern ev_tls, g_tls_info
%endif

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

section .text
global attest_efi_cfg, attest_efi_files, attest_http

; ----------------------------------------------------------------------------
; Before ExitBootServices. Called from efi.asm (System V here; the firmware
; calls are Microsoft ABI).
; ----------------------------------------------------------------------------

; measure_ready() -> rax != 0 if there is something to measure into: a TDX guest's
; RTMR3, else the firmware's TPM protocol
measure_ready:
    mov     rax, [rel g_tdx]
    test    rax, rax
    jz      tcg2_locate
    ret

; measure(rdi = bytes, rsi = length, rdx = EFI_TCG2_EVENT): into PCR 15 or RTMR3
measure:
    cmp     qword [rel g_tdx], 0
    je      tcg2_extend
; in a TDX guest: SHA-256 of the bytes, kept as the next of g_att_dig
; (config, manifest, model, tls), into RTMR3
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    mov     rbx, [rel g_att_ndig]
    cmp     rbx, ATT_EVENTS
    jae     .fail
    shl     rbx, 5
    lea     rax, [rel g_att_dig]
    add     rbx, rax
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, rbx
    call    sha_of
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
    call    measure_ready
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
    call    measure_ready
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
%ifdef BM_TLS
    lea     rdi, [rel g_tls_info]
    mov     esi, TLS_INFO
    lea     rdx, [rel ev_tls]
    call    measure
%endif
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

; ----------------------------------------------------------------------------
; After ExitBootServices: the vTPM through its CRB interface. Boot core only
; (the HTTP loop).
; ----------------------------------------------------------------------------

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
    cmp     rcx, [rel g_tpm_rsplen]
    ja      .bad
    mov     [rel g_att_akpub_len], rax
    mov     rcx, rax
    lea     rdi, [rel g_att_akpub]
    lea     rsi, [rel g_tpm_rsp + 12]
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
    cmp     qword [rel g_tpm_rsplen], 44
    jb      .bad
    mov     edi, 10
    call    rsp_u16
    cmp     eax, 32
    jne     .bad
    lea     rdi, [rel g_att_ud]
    lea     rsi, [rel g_tpm_rsp + 12]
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
    sub     rsp, 8
    mov     edi, NV_USERDATA
    call    tpm_nv_size
    test    rax, rax
    jz      .write
    mov     edi, NV_USERDATA
    mov     esi, 0x02060006             ; OWNERWRITE AUTHWRITE OWNERREAD AUTHREAD NO_DA, ordinary
    mov     edx, 64
    mov     ecx, 0x000B                 ; SHA-256
    call    tpm_nv_define
    test    rax, rax
    jnz     .r
.write:
    mov     edi, NV_USERDATA
    lea     rsi, [rel g_att_ud]
    mov     edx, 64
    call    tpm_nv_write
.r: add     rsp, 8
    ret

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
    cmp     rax, [rel g_tpm_rsplen]
    ja      .bad
    mov     edi, 14
    call    rsp_u32
    cmp     eax, 1
    jne     .bad
    mov     edi, 18
    call    rsp_u16
    cmp     eax, 0x000B
    jne     .bad
    lea     rax, [rel g_tpm_rsp]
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
    lea     rax, [rel g_tpm_rsp]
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
    cmp     qword [rel g_tpm_rsplen], 16
    jb      .bad
    mov     edi, 10
    call    rsp_u32                     ; parameterSize
    lea     r8, [rax + 14]              ; end of the parameters
    cmp     r8, [rel g_tpm_rsplen]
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
    lea     rsi, [rel g_tpm_rsp + 16]
    mov     rcx, rax
    rep     movsb
    mov     rcx, r8
    sub     rcx, r9
    cmp     rcx, QUOTE_MAX
    ja      .bad
    mov     [rel g_att_sig_len], rcx
    lea     rdi, [rel g_att_sig]
    lea     rsi, [rel g_tpm_rsp]
    add     rsi, r9
    rep     movsb
    xor     eax, eax
    ret
.bad:
    mov     rax, -1
.r: ret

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
    cmp     qword [rel g_att_ndig], ATT_EVENTS ; measured before ExitBootServices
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
    call    ob_end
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
    cmp     r12, ATT_EVENTS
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
%ifdef BM_TLS
    mov     rdi, r15
    call    tls_unasked
%endif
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
sel_0_7:        db 0xFF, 0x00, 0x00
sel_15:         db 0x00, 0x80, 0x00
sel_quote:      db 0xFF, 0x80, 0x00
s_build_file:   db "LICENSES\BUILD.JSON", 0
s_st_hash:      db "TPM2_Hash", 0
s_st_ak:        db "ReadPublic 0x81000003", 0
s_st_ud:        db "NV 0x01400002 (report data)", 0
s_st_hcl:       db "NV_Read 0x01400001 (HCL report)", 0
s_st_pcr:       db "PCR_Read", 0
s_st_quote:     db "Quote", 0
s_userdata:     db '"user-data":"'
s_userdata_len  equ $ - s_userdata
s_m_noquote:    db "the host gave no quote", 0
s_m_busy:       db "the host has not finished an earlier quote", 0

section .bss
alignb 16
g_att_cfg_done:     resq 1
g_att_akpub_len:    resq 1
g_att_akcert_len:   resq 1
g_att_hcl_len:      resq 1
g_att_ud_err:       resq 1
g_att_quote_len:    resq 1
g_att_sig_len:      resq 1
g_att_ud:           resb 64
g_att_qd:           resb 32             ; what the vTPM's quote is asked for with
g_att_m:            resb 64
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
g_att_akpub:        resb AKPUB_MAX
g_att_akcert:       resb AKCERT_MAX
g_att_hcl:          resb HCL_MAX
g_att_quote:        resb QUOTE_MAX
g_att_sig:          resb QUOTE_MAX
