; ============================================================================
; google.asm -- attestation of the no-OS image with a GPU in confidential mode, on
; Google Cloud (docs/ATTESTATION.md, "The no-OS image with a GPU in confidential
; mode"). It takes nitro.asm's place in that image. On any other machine it does nothing,
; and GET /v1/attestation is a 404.
;
; Before ExitBootServices the image hashes LLM.CFG, the build manifest, the model and
; the GPU's firmware, each as the bytes in memory that it then uses, and has the
; firmware's TPM driver extend each SHA-256 into PCR 15 (TPM2_PCR_Extend, so
; PCR = SHA-256(PCR || SHA-256(file)), the rule of server/internal/attest). The
; firmware's log knows nothing of these; the evidence has them, and they replay to the PCR.
;
; With HTTPS (BM_TLS) the next is the key that shared/tls made at this start (SHA-256 of its
; SubjectPublicKeyInfo), as in nitro.asm.
;
; Once the session with the GPU is open, attest_gpu extends the last: the SHA-256 of what
; the GPU signed for it. In there are this start's random numbers and both halves of
; the key exchange. So Google's virtual TPM, whose key names the VM, vouches for this
; session, and the evidence shows that the GPU which signs the report has the other end of it.
;
; GET /v1/attestation?nonce=HEX[&receipt=HEX]: the GPU's report over SHA-256("TIE GPU nonce v1",
; 0, N, PCR 15) and the TPM's quote over N, with N = SHA-256(nonce), or what names the receipt
; too (att_bind). The certificates between Google's key and Google's root are not
; in it: tie fetches them (--fetch-certs).
; ============================================================================

%include "bm.inc"
%include "evidence.inc"

%define TCG2_SUBMIT     24
%define NV_AK_CERT      0x01C10002      ; Google's P-256 key: its certificate, and the template that
%define NV_AK_TEMPLATE  0x01C10003      ; makes it again (server/internal/attest/google.go)
%define RH_OWNER        0x40000001
%define RH_ENDORSEMENT  0x4000000B
%define CERT_MAX        8192
%define TEMPLATE_MAX    1024
%define QUOTE_MAX       2048
%define SAID_MAX        2048
%define REPORT_MAX      4608
%define CARD_CERTS_MAX  4096
%define PCRS            0xFBFF          ; 0-9 and 11-15
%define NDIG            4

extern attest_take
extern efi_puts, efi_putu, efi_slurp, g_payload, g_payload_len, g_tsc_stall_hz
extern acpi_find, kputs, g_ob, g_ob_end, ob_s, ob_u, ob_json, k_memeq
extern g_pg_on, g_pg_sha, g_ple_mem, g_ple_len
extern cb_u8, cb_u16, cb_u32, cb_mem, cb_start, cb_pw, cb_send, rsp_u16, rsp_u32
extern tpm_nv_size, tpm_nv_read, tpm_say, g_tpm_rsp, g_tpm_rsplen
extern gpu_report, gpu_said, gpu_certificates ; the family's (gpu/bm/gb20x)
%ifdef BM_TLS
extern g_tls_info
%endif

%include "tpmlock.inc"

section .text
global attest_efi_cfg, attest_efi_files, attest_http, attest_gpu
global g_fw, g_fw_len, on_aws, attest_late

; what late.asm and kernel.asm ask, as nitro.asm answers it: here the firmware reads the model, and all of the
; files are measured before ExitBootServices
on_aws:
    xor     eax, eax
attest_late:
    ret

; attest_efi_cfg(rdi = LLM.CFG bytes, rsi = length): before cfg_parse changes them
attest_efi_cfg:
    mov     qword [rel g_have_cfg], 1
    lea     rdx, [rel g_dig]
    jmp     sha_of

; on_google() -> rax = 1 on a machine of Google's (OEM id "Google" in the FADT), else 0
on_google:
    sub     rsp, 8
    mov     edi, 'FACP'
    call    acpi_find
    test    rax, rax
    jz      .r
    mov     ecx, [rax + 10]
    or      ecx, 0x20202020
    cmp     ecx, 'goog'
    jne     .no
    movzx   ecx, word [rax + 14]
    or      ecx, 0x2020
    cmp     ecx, 'le'
    jne     .no
    mov     eax, 1
.r: add     rsp, 8
    ret
.no:
    xor     eax, eax
    jmp     .r

; digest(rdi = bytes or 0, rsi = length, rdx = 32 bytes, rcx = flag): the SHA-256; without
; bytes that of nothing, and the flag set
digest:
    test    rdi, rdi
    jnz     sha_of
    mov     qword [rcx], 1
    lea     rdi, [rel g_att_dummy]
    xor     esi, esi
    jmp     sha_of

; efi_extend(rdi = 32 bytes): into PCR 15, through the firmware's TPM driver, which has the
; TPM until ExitBootServices
efi_extend:
    sub     rsp, 56
    movdqu  xmm0, [rdi]
    movdqu  xmm1, [rdi + 16]
    movdqu  [rel x_digest], xmm0
    movdqu  [rel x_digest + 16], xmm1
    mov     rax, [rel g_tcg2_at]
    mov     rcx, rax
    mov     edx, x_len
    lea     r8, [rel x_cmd]
    mov     r9d, 1024                   ; (as much as it says it may be)
    lea     r10, [rel g_efi_rsp]
    mov     dword [r10 + 6], -1
    mov     [rsp + 32], r10
    call    [rax + TCG2_SUBMIT]
    test    rax, rax
    js      .no
    cmp     dword [rel g_efi_rsp + 6], 0
    je      .r
.no:
    EPUTS   `attest: the TPM did not take a measurement\n`
    mov     qword [rel g_att_fail], 1
.r: add     rsp, 56
    ret

%ifdef BM_SIM
; the test's firmware is not Google's: its word on the memory's encryption, as Google's writes it
sim_word:
    lea     rdi, [rel sim_event + 18]
    mov     esi, 32
    lea     rdx, [rel sim_event]
    jmp     tcg2_extend
%endif

; attest_efi_files(): hash and extend, then keep the event log
attest_efi_files:
    push    r12
    push    r13
    sub     rsp, 8
    call    on_google
    test    rax, rax
    jz      .r
    call    tcg2_locate
    test    rax, rax
    jz      .r
    mov     [rel g_tcg2_at], rax
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r13, rax
%ifdef BM_SIM
    call    sim_word
%endif
    cmp     qword [rel g_have_cfg], 0
    jne     .man
    xor     edi, edi
    lea     rdx, [rel g_dig]
    lea     rcx, [rel g_att_cfg_absent]
    call    digest
.man:
    lea     rdi, [rel s_build_file]
    call    efi_slurp
    cmp     rax, -1
    je      .noread
    test    rax, rax
    jz      .noman
    cmp     rdx, BUILD_MAX              ; more has no room in the answer
    ja      .noread
    mov     [rel g_att_build], rax
    mov     [rel g_att_build_len], rdx
.noman:
    mov     rdi, rax
    mov     rsi, rdx
    lea     rdx, [rel g_dig + 32]
    lea     rcx, [rel g_att_build_absent]
    call    digest
    cmp     qword [rel g_pg_on], 0      ; a model that is not all in memory: its hash is of the
    je      .model                      ; bytes that pager.asm lets through, and no others
    lea     rsi, [rel g_pg_sha]
    lea     rdi, [rel g_dig + 64]
    mov     ecx, 32
    rep     movsb
    jmp     .fw
.model:
    mov     rdi, [rel g_payload]
    mov     rsi, [rel g_payload_len]
    lea     rdx, [rel g_dig + 64]
    lea     rcx, [rel g_att_model_absent]
    call    digest
.fw:
    mov     rdi, [rel g_fw]
    mov     rsi, [rel g_fw_len]
    lea     rdx, [rel g_dig + 96]
    lea     rcx, [rel g_att_fw_absent]
    call    digest
    mov     r12d, NDIG
    mov     rdi, [rel g_ple_mem]
    test    rdi, rdi
    jz      .extend
    mov     rsi, [rel g_ple_len]
    lea     rdx, [rel g_dig + 128]
    call    sha_of
    inc     r12d
.extend:
%ifdef BM_TLS                           ; the key of its HTTPS, after the files
    lea     rdi, [rel g_tls_info]
    mov     esi, TLS_INFO
    mov     edx, r12d
    shl     rdx, 5
    lea     rax, [rel g_dig]
    add     rdx, rax
    call    sha_of
    inc     r12d
%endif
    mov     [rel g_ndig], r12
    lea     r12, [rel g_dig]
.e: mov     rdi, r12
    call    efi_extend
    add     r12, 32
    mov     rax, [rel g_ndig]
    shl     rax, 5
    lea     rcx, [rel g_dig]
    add     rax, rcx
    cmp     r12, rax
    jb      .e
    call    log_copy
    lea     rsi, [rel g_dig]
    lea     rdi, [rel g_att_dig]
    mov     ecx, (NDIG + 1 + ATT_TLS) * 32
    rep     movsb
    mov     rax, [rel g_ndig]
    mov     [rel g_att_ndig], rax
    EPUTS   "attest: PCR 15: config, manifest, model and GPU firmware, in "
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, r13
    mov     ecx, 1000
    mul     rcx
    mov     rcx, [rel g_tsc_stall_hz]
    test    rcx, rcx
    jz      .ms
    div     rcx
.ms:
    mov     rdi, rax
    call    efi_putu
    EPUTS   ` ms\n`
.r: add     rsp, 8
    pop     r13
    pop     r12
    ret
.noread:
    EPUTS   `attest: cannot use the build manifest\n`
    mov     qword [rel g_att_fail], 1
    jmp     .r

; ----------------------------------------------------------------------------
; After ExitBootServices: the TPM through our own driver (tpm.asm, tis.asm). Boot core only
; ----------------------------------------------------------------------------

; replay(): g_value = PCR 15 as the measurements make it, from zero
replay:
    push    rbx
    push    r12
    push    r13
    pxor    xmm0, xmm0
    movdqu  [rel g_value], xmm0
    movdqu  [rel g_value + 16], xmm0
    xor     ebx, ebx
    lea     r12, [rel g_dig]
    mov     r13, [rel g_ndig]
.l: cmp     rbx, r13
    ja      .r
    lea     rsi, [r12]
    jb      .file
    lea     rsi, [rel g_session]        ; the last: what the GPU signed
.file:
    movdqu  xmm0, [rsi]
    movdqu  xmm1, [rsi + 16]
    movdqu  [rel g_value + 32], xmm0
    movdqu  [rel g_value + 48], xmm1
    lea     rdi, [rel g_value]
    mov     esi, 64
    mov     rdx, rdi
    call    sha_of
    add     r12, 32
    inc     rbx
    jmp     .l
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; pcr_read(edi = index, rsi = 32 bytes) -> rax = response code
pcr_read:
    push    rbx
    push    r12
    sub     rsp, 24
    mov     ebx, edi
    mov     r12, rsi
    mov     edi, 0x8001
    mov     esi, 0x17E                  ; PCR_Read
    call    cb_start
    mov     edi, 1
    call    cb_u32
    mov     edi, 0x000B                 ; SHA-256
    call    cb_u16
    mov     edi, 3
    call    cb_u8
    mov     eax, 1
    mov     ecx, ebx
    shl     eax, cl
    mov     [rsp], eax
    mov     rdi, rsp
    mov     esi, 3
    call    cb_mem
    call    cb_send
    test    rax, rax
    jnz     .r
    ; head 10, counter 4, one selection 4 + 6, one digest 4 + 2 + 32
    cmp     qword [rel g_tpm_rsplen], 62
    jne     .bad
    mov     edi, 24
    call    rsp_u32
    cmp     eax, 1
    jne     .bad
    mov     edi, 28
    call    rsp_u16
    cmp     eax, 32
    jne     .bad
    movdqu  xmm0, [rel g_tpm_rsp + 30]
    movdqu  xmm1, [rel g_tpm_rsp + 46]
    movdqu  [r12], xmm0
    movdqu  [r12 + 16], xmm1
    xor     eax, eax
.r: add     rsp, 24
    pop     r12
    pop     rbx
    ret
.bad:
    mov     rax, -1
    jmp     .r

; nv_get(edi = index, rsi = where to, rdx = room) -> rax = response code, rdx = bytes: by the
; index's own empty auth, else the owner's
nv_get:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 8
    mov     ebx, edi
    mov     r12, rsi
    mov     r13, rdx
    call    tpm_nv_size
    test    rax, rax
    jnz     .r
    cmp     rdx, r13
    ja      .bad
    mov     r14, rdx
    mov     edi, ebx
    mov     esi, ebx
    mov     rdx, r12
    mov     rcx, r14
    call    tpm_nv_read
    test    rax, rax
    jz      .ok
    mov     edi, ebx
    mov     esi, RH_OWNER
    mov     rdx, r12
    mov     rcx, r14
    call    tpm_nv_read
    test    rax, rax
    jnz     .r
.ok:
    mov     rdx, r14
    xor     eax, eax
.r: add     rsp, 8
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.bad:
    mov     rax, -1
    jmp     .r

; tpm_unlock(): ends the TPM's lock, if there is one and nobody has set a password for that. Why, and
; what the numbers and lines are: server/internal/attest/tpmlock.go, which the Go server runs
tpm_unlock:
    sub     rsp, 8
    mov     edi, LOCK_ASK_TAG
    mov     esi, LOCK_ASK_CODE
    call    cb_start
    lea     rdi, [rel lock_ask]
    mov     esi, LOCK_ASK_LEN
    call    cb_mem
    call    cb_send
    test    rax, rax
    jnz     .r
    cmp     qword [rel g_tpm_rsplen], LOCK_ANSWER
    jne     .r
    mov     edi, LOCK_NAME
    call    rsp_u32
    cmp     eax, LOCK_PROPERTY
    jne     .r
    mov     edi, LOCK_VALUE
    call    rsp_u32
    and     eax, LOCK_MASK
    cmp     eax, LOCK_MASK
    je      .kept
    cmp     eax, LOCK_IS
    jne     .r
    mov     edi, LOCK_END_TAG
    mov     esi, LOCK_END_CODE
    call    cb_start
    lea     rdi, [rel lock_end]
    mov     esi, LOCK_END_LEN
    call    cb_mem
    call    cb_send
    lea     rdi, [rel lock_ended]
    call    tpm_say
    jmp     .r
.kept:
    KPUTS   "attest: "
    lea     rdi, [rel lock_kept]
    call    kputs
    KPUTS   `\n`
.r: add     rsp, 8
    ret

; make_ak() -> rax = response code, rdi = the step: Google's key again, from its template
; (CreatePrimary in the endorsement hierarchy); g_ak = its handle, g_akpub = its public part
make_ak:
    push    rbx
    call    tpm_unlock
    mov     edi, NV_AK_CERT
    lea     rsi, [rel g_akcert]
    mov     edx, CERT_MAX
    call    nv_get
    lea     rbx, [rel s_st_cert]
    test    rax, rax
    jnz     .r
    lea     rdi, [rel g_akcert]
    mov     rsi, rdx
    call    der_len
    mov     [rel g_akcert_len], rax
    mov     edi, NV_AK_TEMPLATE
    lea     rsi, [rel g_template]
    mov     edx, TEMPLATE_MAX
    call    nv_get
    lea     rbx, [rel s_st_template]
    test    rax, rax
    jnz     .r
    mov     [rel g_template_len], rdx
    lea     rbx, [rel s_st_ak]
    mov     edi, 0x8002
    mov     esi, 0x131                  ; CreatePrimary
    call    cb_start
    mov     edi, RH_ENDORSEMENT
    call    cb_u32
    call    cb_pw
    mov     edi, 4                      ; no auth, no data
    call    cb_u16
    xor     edi, edi
    call    cb_u32
    mov     edi, [rel g_template_len]
    call    cb_u16
    lea     rdi, [rel g_template]
    mov     rsi, [rel g_template_len]
    call    cb_mem
    xor     edi, edi                    ; nothing from outside
    call    cb_u16
    xor     edi, edi                    ; and no PCRs
    call    cb_u32
    call    cb_send
    test    rax, rax
    jnz     .r
    cmp     qword [rel g_tpm_rsplen], 20
    jb      .bad
    mov     edi, 10
    call    rsp_u32
    mov     [rel g_ak], eax
    mov     edi, 18
    call    rsp_u16
    cmp     eax, TEMPLATE_MAX
    ja      .bad
    lea     ecx, [rax + 20]
    cmp     rcx, [rel g_tpm_rsplen]
    ja      .bad
    mov     [rel g_akpub_len], rax
    mov     rcx, rax
    lea     rsi, [rel g_tpm_rsp + 20]
    lea     rdi, [rel g_akpub]
    rep     movsb
    xor     eax, eax
    jmp     .r
.bad:
    mov     rax, -1
.r: mov     rdi, rbx
    pop     rbx
    ret

; attest_gpu(): the session with the GPU is open and everything measured. Called once, by
; the family. A failure is said, and there is no evidence then; but Google puts its key's
; certificate into the TPM when it likes, also after the image has started, so that one is
; looked for again with each request for evidence (attest_http)
attest_gpu:
    push    rbx
    push    r12
    push    r13
    cmp     qword [rel g_att_ndig], NDIG + ATT_TLS ; measured before ExitBootServices
    jb      .r
    cmp     qword [rel g_att_fail], 0
    jne     .r
    lea     rdi, [rel g_said]
    mov     esi, SAID_MAX
    call    gpu_said
    lea     rdi, [rel s_st_said]
    test    rax, rax
    jle     .say
    mov     [rel g_said_len], rax
    lea     rdi, [rel g_said]
    mov     rsi, rax
    lea     rdx, [rel g_session]
    call    sha_of
    lea     rdi, [rel g_cards]
    mov     esi, CARD_CERTS_MAX
    call    gpu_certificates
    lea     rdi, [rel s_st_said]
    test    rax, rax
    jle     .say
    mov     [rel g_cards_len], rax
    mov     edi, 0x8002                 ; PCR_Extend
    mov     esi, 0x182
    call    cb_start
    mov     edi, 15
    call    cb_u32
    call    cb_pw
    mov     edi, 1
    call    cb_u32
    mov     edi, 0x000B
    call    cb_u16
    lea     rdi, [rel g_session]
    mov     esi, 32
    call    cb_mem
    call    cb_send
    lea     rdi, [rel s_st_extend]
    test    rax, rax
    jnz     .say
    call    replay
    mov     edi, 15
    lea     rsi, [rel g_pcrs + 15 * 32]
    call    pcr_read
    lea     rdi, [rel s_st_pcr]
    test    rax, rax
    jnz     .say
    lea     rdi, [rel g_pcrs + 15 * 32]
    lea     rsi, [rel g_value]
    mov     edx, 32
    call    k_memeq
    test    rax, rax
    jz      .other
    mov     qword [rel g_ready], 2
    call    make_ak
    test    rax, rax
    jnz     .say
    mov     qword [rel g_ready], 1
    KPUTS   `attest: the GPU's session is in PCR 15 too, and Google's key is there\n`
    jmp     .r
.other:
    KPUTS   `attest: PCR 15 holds something else too: no evidence\n`
    jmp     .r
.say:
    call    tpm_say
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; quote() -> rax = response code: PCRS and g_bound, signed by Google's key
quote:
    mov     edi, 0x8002
    mov     esi, 0x158                  ; Quote
    call    cb_start
    mov     edi, [rel g_ak]
    call    cb_u32
    call    cb_pw
    mov     edi, 32
    call    cb_u16
    lea     rdi, [rel g_bound]
    mov     esi, 32
    call    cb_mem
    mov     edi, 0x0010                 ; the key's own scheme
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
    mov     [rel g_quote_len], rax
    lea     rdi, [rel g_quote]
    lea     rsi, [rel g_tpm_rsp + 16]
    mov     rcx, rax
    rep     movsb
    mov     rcx, r8
    sub     rcx, r9
    cmp     rcx, QUOTE_MAX
    ja      .bad
    mov     [rel g_sig_len], rcx
    lea     rdi, [rel g_sig]
    lea     rsi, [rel g_tpm_rsp]
    add     rsi, r9
    rep     movsb
    xor     eax, eax
    ret
.bad:
    mov     rax, -1
.r: ret

; ob_raw(rdi = bytes, rsi = length): ob_b64 without its quotes
ob_raw:
    cmp     qword [rel g_ob_end], 0     ; (it is full: there may be no such byte)
    je      .r
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, [rel g_ob]
    dec     rbx                         ; the first quote goes over a byte that is there,
    movzx   r12d, byte [rbx]
    mov     [rel g_ob], rbx
    call    ob_b64
    mov     [rbx], r12b                 ; which comes back
    dec     qword [rel g_ob]
    add     rsp, 8
    pop     r12
    pop     rbx
.r: ret

; ob_cert(rdi = DER, rsi = length): a certificate as PEM, inside a JSON string
ob_cert:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    OBS     "-----BEGIN CERTIFICATE-----\n"
.l: mov     esi, 48                     ; lines of 64 characters
    cmp     r12, rsi
    cmovb   rsi, r12
    mov     rdi, rbx
    add     rbx, rsi
    sub     r12, rsi
    call    ob_raw
    OBS     "\n"
    test    r12, r12
    jnz     .l
    OBS     "-----END CERTIFICATE-----\n"
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; attest_http(rdi = request, rsi = header length, rdx = connection) -> eax = HTTP
; status: 200 with the evidence at g_ob, or an error with rdx = code, rcx = message
attest_http:
    push    rbx
    push    r12
    push    r13
    cmp     qword [rel g_ready], 0
    je      .off
    mov     rbx, rdi
    mov     r12, rsi
    call    parse_nonce
    test    rax, rax
    jz      .badnonce
    mov     r13, rax
    mov     rdi, rbx
    mov     rsi, r12
    call    which_receipt
    test    rax, rax
    jnz     .r
    call    attest_take                 ; evidence without the token: not always
    test    eax, eax
    jnz     .r
    cmp     qword [rel g_ready], 2
    jne     .key
    call    make_ak
    test    rax, rax
    jnz     .notyet
    mov     qword [rel g_ready], 1
    KPUTS   `attest: Google's key is there now\n`
.key:
    lea     rdi, [rel g_att_nonce]
    mov     rsi, r13
    lea     rdx, [rel g_sum]
    call    sha_of
    lea     rdi, [rel g_sum]
    lea     rsi, [rel g_bound]
    call    att_bind
    movdqu  xmm0, [rel g_bound]         ; the GPU's nonce (server/internal/attest/gpu.go)
    movdqu  xmm1, [rel g_bound + 16]
    movdqu  [rel g_ask + 17], xmm0
    movdqu  [rel g_ask + 33], xmm1
    movdqu  xmm0, [rel g_value]
    movdqu  xmm1, [rel g_value + 16]
    movdqu  [rel g_ask + 49], xmm0
    movdqu  [rel g_ask + 65], xmm1
    lea     rdi, [rel g_ask]
    mov     esi, 81
    lea     rdx, [rel g_sum]
    call    sha_of
    lea     rdi, [rel g_sum]
    lea     rsi, [rel g_report]
    mov     edx, REPORT_MAX
    call    gpu_report
    lea     rdi, [rel s_st_report]
    test    rax, rax
    jle     .failed
    mov     [rel g_report_len], rax
    xor     ebx, ebx
.p: bt      dword [rel w_pcrs], ebx
    jnc     .pn
    mov     edi, ebx
    mov     esi, ebx
    shl     esi, 5
    lea     rax, [rel g_pcrs]
    add     rsi, rax
    call    pcr_read
    lea     rdi, [rel s_st_pcr]
    test    rax, rax
    jnz     .failed
.pn:
    inc     ebx
    cmp     ebx, 16
    jb      .p
    call    quote
    lea     rdi, [rel s_st_quote]
    test    rax, rax
    jnz     .failed

    OBS     `{"schema":"tie.attestation/v1","kind":"baremetal","nonce":"`
    lea     rdi, [rel g_att_nonce]
    mov     rsi, r13
    call    ob_hex
    call    ob_receipt
    OBS     `","arch":"amd64","pcr":15,"pcr_base":"`
    lea     rdi, [rel g_att_zero]
    mov     esi, 32
    call    ob_hex
    call    ob_events
    cmp     qword [rel g_ob_end], 0     ; (it is full: there may be no such byte)
    je      .gpu
    dec     qword [rel g_ob]            ; one more, before the list ends
.gpu:
    OBS     `,{"name":"gpu","path":"SPDM","sha256":"`
    lea     rdi, [rel g_session]
    mov     esi, 32
    call    ob_hex
    OBS     `"}],"pcrs":{`
    xor     ebx, ebx
.o: bt      dword [rel w_pcrs], ebx
    jnc     .on
    test    ebx, ebx
    jz      .o1
    OBS     `,`
.o1:
    OBS     `"`
    mov     edi, ebx
    call    ob_u
    OBS     `":"`
    mov     edi, ebx
    shl     edi, 5
    lea     rax, [rel g_pcrs]
    add     rdi, rax
    mov     esi, 32
    call    ob_hex
    OBS     `"`
.on:
    inc     ebx
    cmp     ebx, 16
    jb      .o
    OBS     `},"quote":{"attest":`
    lea     rdi, [rel g_quote]
    mov     rsi, [rel g_quote_len]
    call    ob_b64
    OBS     `,"signature":`
    lea     rdi, [rel g_sig]
    mov     rsi, [rel g_sig_len]
    call    ob_b64
    OBS     `},"ak":{"public":`
    lea     rdi, [rel g_akpub]
    mov     rsi, [rel g_akpub_len]
    call    ob_b64
    OBS     `,"cert":`
    lea     rdi, [rel g_akcert]
    mov     rsi, [rel g_akcert_len]
    call    ob_b64
    OBS     `},"platform":{"type":"google-vtpm"},"gpu":{"report":`
    lea     rdi, [rel g_report]
    mov     rsi, [rel g_report_len]
    call    ob_b64
    OBS     `,"session":`
    lea     rdi, [rel g_said]
    mov     rsi, [rel g_said_len]
    call    ob_b64
    OBS     `,"chain":"`
    lea     rdi, [rel g_cards]          ; the chip's certificate, and behind it the one that
    mov     rsi, [rel g_cards_len]      ; signs, which goes first; then NVIDIA's two for this chip
    call    der_len
    mov     rbx, rax
    lea     rdi, [rel g_cards]
    add     rdi, rbx
    mov     rsi, [rel g_cards_len]
    sub     rsi, rbx
    call    ob_cert
    lea     rdi, [rel g_cards]
    mov     rsi, rbx
    call    ob_cert
    cmp     qword [rel g_ob_end], 0
    je      .chained
    mov     r12, [rel g_ob]             ; (inside the string: without quotes, as in ob_raw)
    dec     r12
    mov     bl, [r12]
    mov     [rel g_ob], r12
    lea     rdi, [rel nvidia]
    mov     esi, nvidia_len
    call    ob_json
    mov     [r12], bl
.chained:
    OBS     `}`
    call    ob_end
    mov     eax, 200
    jmp     .r
.failed:
    call    tpm_say
    mov     eax, 500
    lea     rdx, [rel s_c_failed]
    lea     rcx, [rel s_m_none]
    jmp     .r
.notyet:
    call    tpm_say
    mov     eax, 503
    lea     rdx, [rel s_c_notyet]
    lea     rcx, [rel s_m_notyet]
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
.r: pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
s_build_file:   db "LICENSES\BUILD.JSON", 0
s_m_none:       db "the TPM or the GPU did not produce evidence", 0
s_c_notyet:     db "attestation_not_ready", 0
s_m_notyet:     db "Google hasn't put the certificate for its key into this machine's TPM yet: ask again", 0
s_st_cert:      db "NV 0x01C10002 (Google's certificate for its key)", 0
s_st_template:  db "NV 0x01C10003 (the key's template)", 0
s_st_ak:        db "CreatePrimary (Google's key)", 0
s_st_extend:    db "PCR_Extend", 0
s_st_pcr:       db "PCR_Read", 0
s_st_quote:     db "Quote", 0
s_st_said:      db "the GPU's session", 0
s_st_report:    db "the GPU's report", 0
sel_quote:      db PCRS & 0xFF, PCRS >> 8, 0
align 4
w_pcrs:         dd PCRS
nvidia:         incbin "server/internal/attest/verify/nvidia-gb202.pem" ; NVIDIA's certificates between its root and this chip
nvidia_len      equ $ - nvidia

section .data
; TPM2_PCR_Extend(15, SHA-256), as the firmware sends it on
x_cmd:          db 0x80, 0x02
                dd x_len << 24          ; big-endian
                db 0, 0, 0x01, 0x82, 0, 0, 0, 15
                db 0, 0, 0, 9, 0x40, 0, 0, 9, 0, 0, 0, 0, 0
                db 0, 0, 0, 1, 0, 0x0B
x_digest:       times 32 db 0
x_len           equ $ - x_cmd
g_ask:          db "TIE GPU nonce v1", 0
                times 64 db 0
%ifdef BM_SIM
sim_event:      dd 18 + 32, 14
                dw 1
                dd 0, 0x11              ; PCR 0, EV_NONHOST_INFO
                db "GCE NonHostInfo", 0, 1 ; AMD SEV
                times 15 db 0
%endif

section .bss
alignb 16
g_dig:          resb (NDIG + 1 + ATT_TLS) * 32 ; SHA-256 of config, manifest, model, firmware, PLE table, HTTPS key
g_session:      resb 32                 ; and of what the GPU signed for the session
g_value:        resb 64                 ; PCR 15; the second half is replay's
g_bound:        resb 32                 ; what the TPM signs for a request
g_sum:          resb 32
g_pcrs:         resb 16 * 32
g_ndig:         resq 1
g_have_cfg:     resq 1
g_ready:        resq 1                  ; 1: evidence; 2: measured, but Google's key isn't there yet
g_fw:           resq 1                  ; the GPU's firmware as the family read it, or 0
g_fw_len:       resq 1
g_ak:           resq 1
g_akcert_len:   resq 1
g_template_len: resq 1
g_akpub_len:    resq 1
g_quote_len:    resq 1
g_sig_len:      resq 1
g_said_len:     resq 1
g_cards_len:    resq 1
g_report_len:   resq 1
alignb 16
g_efi_rsp:      resb 1024
g_akcert:       resb CERT_MAX
g_template:     resb TEMPLATE_MAX
g_akpub:        resb TEMPLATE_MAX
g_quote:        resb QUOTE_MAX
g_sig:          resb QUOTE_MAX
g_said:         resb SAID_MAX
g_cards:        resb CARD_CERTS_MAX
g_report:       resb REPORT_MAX

; what says which function runs next: in front of every buffer (link.ld)
section .bss.front nobits alloc noexec write align=64
alignb 64
g_tcg2_at:      resq 1
