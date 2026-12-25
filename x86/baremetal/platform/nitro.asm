; ============================================================================
; nitro.asm -- attestation on an AWS instance with NitroTPM, in the CPU engine's
; image (BM_NITRO_CPU) and the GPU images (scripts/gpu/bm.sh, BM_NITRO). Anywhere else,
; and in an instance whose AMI has no TPM, it does nothing, and GET /v1/attestation is a 404.
;
; Before ExitBootServices the image hashes LLM.CFG, the build manifest, the model
; and a GPU's firmware, each as the bytes in memory that it then uses, and extends
; each SHA-256 into PCR 15 through the firmware's TPM protocol. In the SHA-384 bank,
; the only one that AWS signs, that is PCR = SHA-384(PCR || SHA-384(digest)), the rule
; of the server (server/internal/attest/nitrotpm.go). The firmware has measured
; the image itself into PCR 4.
;
; GET /v1/attestation?nonce=HEX[&receipt=HEX] asks NitroTPM for an attestation document
; over all PCRs, signed by AWS. Its nonce field is 32 bytes that att_bind makes:
; SHA-256(nonce), or what names the receipt too, never the client's own bytes.
; The document is asked for as AWS's nitro-tpm-attest does it: an NV index with
; the request in it, a vendor command, and the answer is in the index.
; ============================================================================

%include "bm.inc"
%include "evidence.inc"

%define NV_DOC          0x01000000
%define DOC_MAX         5 * 1024 + 32   ; AWS: 5 KiB, and what the request brings
%define NV_ATTRS        0x00040004      ; AUTHWRITE AUTHREAD, ordinary
%define ALG_SHA512      0x000D
%define CC_NSM_REQUEST  0x20000001      ; TPM2_VENDOR_AWS_NSM_REQUEST
%ifdef BM_NITRO_CPU
%define NDIG            3
%else
%define NDIG            4               ; the GPU's firmware too; a Qwen4 model's table fifth
%endif

extern efi_puts, efi_putu, efi_slurp, g_payload, g_payload_len, g_tsc_stall_hz
extern acpi_find, kputs, g_ob, ob_s
extern cb_u32, cb_start, cb_pw, cb_send
%ifndef BM_NITRO_CPU
extern g_pg_on, g_pg_sha, g_ple_mem, g_ple_len
%endif
extern tpm_nv_read, tpm_nv_define, tpm_nv_undefine, tpm_nv_write, tpm_say

; EXTEND i, event: digest i into PCR 15
%macro  EXTEND 2
    lea     rdi, [rel g_dig + 32 * %1]
    mov     esi, 32
    lea     rdx, [rel %2]
    call    tcg2_extend
%endmacro

section .text
global attest_efi_cfg, attest_efi_files, attest_http
%ifdef BM_NITRO_CPU
global attest_will
%else
global g_fw, g_fw_len
%endif

; attest_efi_cfg(rdi = LLM.CFG bytes, rsi = length): before cfg_parse changes them
attest_efi_cfg:
    mov     qword [rel g_have_cfg], 1
    lea     rdx, [rel g_dig]
    jmp     sha_of

; on_aws() -> rax = 1 on an AWS instance (OEM id "AMAZON" in the FADT), else 0
on_aws:
    sub     rsp, 8
    mov     edi, 'FACP'
    call    acpi_find
    test    rax, rax
    jz      .r
    cmp     dword [rax + 10], 'AMAZ'
    jne     .no
    cmp     word [rax + 14], 'ON'
    jne     .no
    mov     eax, 1
.r: add     rsp, 8
    ret
.no:
    xor     eax, eax
    jmp     .r

%ifdef BM_NITRO_CPU
; attest_will() -> rax != 0: attest_efi_files is going to measure (on AWS, and there is a
; TPM), so efi.asm reads the model whole into memory first
attest_will:
    sub     rsp, 8
    call    on_aws
    test    rax, rax
    jz      .r
    call    tcg2_locate
.r: add     rsp, 8
    ret
%endif

; digest(rdi = bytes or 0, rsi = length, rdx = 32 bytes, rcx = flag): the SHA-256; without
; bytes that of nothing, and the flag set
digest:
    test    rdi, rdi
    jnz     sha_of
    mov     qword [rcx], 1
    lea     rdi, [rel g_att_dummy]
    xor     esi, esi
    jmp     sha_of

; attest_efi_files(): hash and extend, then keep the event log
attest_efi_files:
    push    r13
    cmp     qword [rel g_att_fail], 0   ; efi.asm: no room for the model's copy
    jne     .r
    call    on_aws
    test    rax, rax
    jz      .r
    call    tcg2_locate
    test    rax, rax
    jz      .r
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r13, rax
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
    cmp     rdx, BUILD_MAX
    jbe     .have
    test    rax, rax
    jz      .have                       ; no file
.noread:
    EPUTS   `attest: cannot use the build manifest\n`
    mov     qword [rel g_att_fail], 1
    jmp     .r
.have:
    test    rax, rax
    jz      .noman
    mov     [rel g_att_build], rax
    mov     [rel g_att_build_len], rdx
.noman:
    mov     rdi, rax
    mov     rsi, rdx
    lea     rdx, [rel g_dig + 32]
    lea     rcx, [rel g_att_build_absent]
    call    digest
%ifndef BM_NITRO_CPU
    cmp     qword [rel g_pg_on], 0      ; a model that is not all in memory: its hash is of the
    je      .model                      ; bytes that pager.asm lets through, and no others
    lea     rsi, [rel g_pg_sha]
    lea     rdi, [rel g_dig + 64]
    mov     ecx, 32
    rep     movsb
    jmp     .fw
%endif
.model:
    mov     rdi, [rel g_payload]
    mov     rsi, [rel g_payload_len]
    lea     rdx, [rel g_dig + 64]
    lea     rcx, [rel g_att_model_absent]
    call    digest
.fw:
%ifndef BM_NITRO_CPU
    mov     rdi, [rel g_fw]
    mov     rsi, [rel g_fw_len]
    lea     rdx, [rel g_dig + 96]
    lea     rcx, [rel g_att_fw_absent]
    call    digest
%endif
    EXTEND  0, ev_config
    EXTEND  1, ev_manifest
    EXTEND  2, ev_model
%ifndef BM_NITRO_CPU
    EXTEND  3, ev_firmware
    mov     qword [rel g_ndig], NDIG
    mov     rdi, [rel g_ple_mem]
    test    rdi, rdi
    jz      .files
    mov     rsi, [rel g_ple_len]
    lea     rdx, [rel g_dig + 128]
    call    sha_of
    EXTEND  4, ev_ple
    inc     qword [rel g_ndig]
.files:
%else
    mov     qword [rel g_ndig], NDIG
%endif
    call    log_copy
    lea     rsi, [rel g_dig]            ; (the log's own digests are of the digests)
    lea     rdi, [rel g_att_dig]
    mov     ecx, (NDIG + 1) * 32
    rep     movsb
    mov     rax, [rel g_ndig]
    mov     [rel g_att_ndig], rax
%ifdef BM_NITRO_CPU
    EPUTS   "attest: PCR 15: config, manifest and model, in "
%else
    EPUTS   "attest: PCR 15: config, manifest, model and GPU firmware, in "
%endif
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
.r: pop     r13
    ret

; nsm_request() -> rax = response code: AWS's command on the index
nsm_request:
    sub     rsp, 8
    mov     edi, 0x8002
    mov     esi, CC_NSM_REQUEST
    call    cb_start
    mov     edi, NV_DOC
    call    cb_u32
    mov     edi, NV_DOC
    call    cb_u32
    call    cb_pw
    call    cb_send
    add     rsp, 8
    ret

; document() -> rax = 0: AWS's document over g_req_nonce, g_doc_len bytes at g_doc_at;
; else that has failed, and the console says where
document:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     edi, NV_DOC                 ; one that a start before this left behind
    call    tpm_nv_undefine
    mov     edi, NV_DOC
    mov     esi, NV_ATTRS
    mov     edx, DOC_MAX
    mov     ecx, ALG_SHA512
    call    tpm_nv_define
    lea     rdi, [rel s_st_define]
    test    rax, rax
    jnz     .say
    mov     edi, NV_DOC
    lea     rsi, [rel g_req]
    mov     edx, g_req_len
    call    tpm_nv_write
    lea     r12, [rel s_st_write]
    test    rax, rax
    jnz     .undo
    call    nsm_request
    lea     r12, [rel s_st_nsm]
    test    rax, rax
    jnz     .undo
    mov     edi, NV_DOC
    mov     esi, NV_DOC
    lea     rdx, [rel g_doc]
    mov     ecx, DOC_MAX
    call    tpm_nv_read
    lea     r12, [rel s_st_read]
.undo:
    mov     rbx, rax
    mov     edi, NV_DOC
    call    tpm_nv_undefine
    mov     rax, rbx
    mov     rdi, r12
    test    rax, rax
    jz      .parse
.say:
    call    tpm_say
.fail:
    mov     eax, 1
    jmp     .r
.parse:
    ; {"Attestation": {"document": bytes}} in CBOR; {"Error": ..} if AWS refuses. What
    ; the bytes say is the verifier's to check
    lea     rsi, [rel g_doc]
    mov     rax, [rel s_document]
    xor     ecx, ecx
.f: cmp     rax, [rsi + rcx]
    je      .found
    inc     ecx
    cmp     ecx, 64
    jb      .f
.bad:
    KPUTS   `attest: NitroTPM gave no document\n`
    jmp     .fail
.found:
    cmp     byte [rsi + rcx + 8], 0x59  ; a byte string with a length of two bytes
    jne     .bad
    movzx   eax, word [rsi + rcx + 9]
    xchg    al, ah
    lea     rdi, [rsi + rcx + 11]
    lea     edx, [rcx + rax + 11]
    cmp     edx, DOC_MAX
    ja      .bad
    mov     [rel g_doc_at], rdi
    mov     [rel g_doc_len], rax
    xor     eax, eax
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; attest_http(rdi = request, rsi = header length, rdx = connection) -> eax = HTTP
; status: 200 with the evidence at g_ob, or an error with rdx = code, rcx = message
attest_http:
    push    rbx
    push    r12
    push    r13
    cmp     qword [rel g_att_ndig], NDIG ; measured before ExitBootServices
    jb      .off
    cmp     qword [rel g_att_fail], 0
    jne     .off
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
    lea     rdi, [rel g_att_nonce]
    mov     rsi, r13
    lea     rdx, [rel g_sum]
    call    sha_of
    lea     rdi, [rel g_sum]
    lea     rsi, [rel g_req_nonce]
    call    att_bind
    call    document
    test    rax, rax
    jnz     .failed
    OBS     `{"schema":"tie.attestation/v1","kind":"baremetal","nonce":"`
    lea     rdi, [rel g_att_nonce]
    mov     rsi, r13
    call    ob_hex
    call    ob_receipt
    OBS     `","arch":"amd64","pcr":15,"pcr_base":"`
    lea     rdi, [rel g_att_zero]
    mov     esi, 48
    call    ob_hex
    call    ob_events
    OBS     `,"platform":{"type":"nitrotpm","document":`
    mov     rdi, [rel g_doc_at]
    mov     rsi, [rel g_doc_len]
    call    ob_b64
    OBS     `}`
    call    ob_end
    mov     eax, 200
    jmp     .r
.failed:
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
.r: pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
s_build_file:   db "LICENSES\BUILD.JSON", 0
s_document:     db "document"
s_st_define:    db "NV_DefineSpace (NitroTPM)", 0
s_st_write:     db "NV_Write (NitroTPM)", 0
s_st_nsm:       db "AWS's document command", 0
s_st_read:      db "NV_Read (NitroTPM)", 0

section .data
; the request, CBOR: {"Attestation": {"user_data": null, "nonce": 32 bytes, "public_key": null}}
g_req:          db 0xA1, 0x6B, "Attestation", 0xA3, 0x69, "user_data", 0xF6, 0x65, "nonce", 0x58, 32
g_req_nonce:    times 32 db 0
                db 0x6A, "public_key", 0xF6
g_req_len       equ $ - g_req

section .bss
alignb 16
g_dig:          resb (NDIG + 1) * 32    ; SHA-256 of config, manifest, model, firmware, PLE table
g_ndig:         resq 1
alignb 16
g_sum:          resb 32
g_have_cfg:     resq 1
%ifndef BM_NITRO_CPU
g_fw:           resq 1                  ; the GPU's firmware as the family read it, or 0
g_fw_len:       resq 1
%endif
g_doc_at:       resq 1
g_doc_len:      resq 1
g_doc:          resb DOC_MAX
