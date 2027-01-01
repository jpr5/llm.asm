// ============================================================================
// nitro.s -- attestation on an AWS Graviton instance with NitroTPM (docs/ATTESTATION.md,
// "On AWS's CPU instances"): the ARM side of x86/baremetal/platform/nitro.asm and of what
// evidence.asm has for it. Anywhere else, and in an instance whose AMI has no TPM, it
// does nothing, and GET /v1/attestation is a 404.
//
// Before ExitBootServices the image hashes LLM.CFG, the build manifest and the model,
// each as the bytes in memory that it then uses, and extends each SHA-256 into PCR 15
// through the firmware's TPM protocol. In the SHA-384 bank, the only one that AWS signs,
// that is PCR = SHA-384(PCR || SHA-384(digest)), the rule of the server
// (server/internal/attest/nitrotpm.go). The firmware has measured the image itself
// into PCR 4. With HTTPS (BM_TLS) the last digest in PCR 15 is that of the key that tls.s
// made at this start (SubjectPublicKeyInfo).
//
// GET /v1/attestation?nonce=HEX[&receipt=HEX] asks NitroTPM for an attestation document
// over all PCRs, signed by AWS. Its nonce field is 32 bytes that att_bind makes:
// SHA-256(nonce), or what names the receipt too, never the client's own bytes.
// The document is asked for as AWS's nitro-tpm-attest does it: an NV index with
// the request in it, a vendor command, and the answer is in the index.
// ============================================================================

        .arch   armv8.2-a
        .include "bm.inc"

        .equ    ST_BOOT,        96
        .equ    BS_LOCATE_PROT, 320
        .equ    TCG2_GETLOG,    8
        .equ    TCG2_HASHLOG,   16
        .equ    ATT_PCR,        15
        .equ    EV_IPL,         0x0D
        .equ    LOG_MAX,        0x100000        // event log copy, at most (the answer has 4 MiB)
        .equ    BUILD_MAX,      1048576         // a build manifest is a few KiB
        .equ    NV_DOC,         0x01000000
        .equ    DOC_MAX,        5 * 1024 + 32   // AWS: 5 KiB, and what the request brings
// AUTHWRITE AUTHREAD NO_DA, ordinary. Without NO_DA the TPM takes each power cut after a request for a wrong
// password, and after a few of them it lets nobody write there for a while. The password is empty: there is nothing to guess
        .equ    NV_ATTRS,       0x02040004
        .equ    ALG_SHA512,     0x000D
        .equ    CC_NSM_REQUEST, 0x20000001      // TPM2_VENDOR_AWS_NSM_REQUEST
        .equ    NDIG,           3
        .equ    NONCE_MAX,      64              // keeps SHA-256(nonce) apart from what att_bind makes

        // O label: a string of .rodata into the answer; E label: on the firmware's console
        .macro  O label
        ADRL    x0, \label
        bl      ob_s
        .endm
        .macro  E label
        ADRL    x0, \label
        bl      efi_puts
        .endm
        // an EFI_TCG2_EVENT, packed: Size, Header {HeaderSize 14, HeaderVersion 1,
        // PCRIndex, EventType}, the event data
        .macro  TCGEV label, text
\label: .long   9f - \label
        .long   14
        .short  1
        .long   ATT_PCR, EV_IPL
        .ascii  "\text"
9:
        .endm

        .text
        .global attest_efi_cfg, attest_will, attest_efi_files, attest_http, g_att_fail, sha_of

// attest_efi_cfg(x0 = LLM.CFG bytes, x1 = length): before cfg_parse changes them
        .type attest_efi_cfg, %function
attest_efi_cfg:
        mov     x9, #1
        STG     x9, g_have_cfg
        ADRL    x2, g_att_dig
        b       sha_of
        .size attest_efi_cfg, . - attest_efi_cfg

// on_aws() -> x0 = 1 on an AWS instance (OEM id "AMAZON" in the FADT), else 0
on_aws: stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        ldr     w0, =0x50434146                 // "FACP"
        bl      acpi_find
        cbz     x0, 1f
        ldur    w9, [x0, #10]                   // OEM id, 6 bytes
        ldrh    w10, [x0, #14]
        ldr     w11, =0x5A414D41                // "AMAZ"
        mov     w12, #0x4E4F                    // "ON"
        cmp     w9, w11
        ccmp    w10, w12, #0, eq
        cset    x0, eq
1:      ldp     x29, x30, [sp], #16
        ret

// attest_will() -> x0 != 0: attest_efi_files is going to measure (on AWS, and there is a
// TPM), so efi.s reads the model whole into memory first
        .type attest_will, %function
attest_will:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        bl      on_aws
        cbz     x0, 1f
        bl      tcg2_locate
1:      ldp     x29, x30, [sp], #16
        ret
        .size attest_will, . - attest_will

// tcg2_locate() -> x0 = EFI_TCG2_PROTOCOL, or 0 (said once)
tcg2_locate:
        stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        LDG     x9, g_att_tried
        cbnz    x9, 1f
        mov     x9, #1
        STG     x9, g_att_tried
        ADRL    x0, guid_tcg2
        mov     x1, #0
        ADRL    x2, g_tcg2
        LDG     x9, g_efi_systab
        ldr     x9, [x9, #ST_BOOT]
        ldr     x9, [x9, #BS_LOCATE_PROT]
        blr     x9
        tbz     x0, #63, 1f
        STG     xzr, g_tcg2
        E       s_no_tcg2
1:      LDG     x0, g_tcg2
        ldp     x29, x30, [sp], #16
        ret

// extend(x0 = digest, x1 = EFI_TCG2_EVENT): one HashLogExtendEvent of the 32 bytes into
// PCR 15; a failure is said and remembered
extend: stp     x29, x30, [sp, #-16]!
        mov     x29, sp
        mov     x4, x1
        mov     x2, x0
        mov     x3, #32
        mov     x1, #0                          // flags
        LDG     x0, g_tcg2
        ldr     x9, [x0, #TCG2_HASHLOG]
        blr     x9
        tbz     x0, #63, 1f
        mov     x9, #1
        STG     x9, g_att_fail
        E       s_ext_fail
1:      ldp     x29, x30, [sp], #16
        ret

// digest(x0 = bytes or 0, x1 = length, x2 = 32 bytes, x3 = flag): the SHA-256; without
// bytes that of nothing, and the flag set
digest: cbnz    x0, sha_of
        mov     x9, #1
        str     x9, [x3]
        mov     x1, #0
        ADRL    x0, g_att_zero
        b       sha_of

// sha_of(x0 = bytes, x1 = length, x2 = 32 bytes for the SHA-256, which may be
// the bytes themselves)
sha_of: ENTER
        mov     x19, x0
        mov     x20, x1
        mov     x21, x2
        ADRL    x0, g_att_sha
        bl      sha256_init
        ADRL    x0, g_att_sha
        mov     x1, x19
        mov     x2, x20
        bl      sha256_update
        ADRL    x0, g_att_sha
        mov     x1, x21
        bl      sha256_final
        LEAVE

// attest_efi_files(): hash and extend, then keep the event log
        .type attest_efi_files, %function
attest_efi_files:
        ENTER
        LDG     x9, g_att_fail                  // efi.s: no room for the model's copy
        cbnz    x9, 9f
        bl      attest_will
        cbz     x0, 9f
        mrs     x19, cntvct_el0
        LDG     x9, g_have_cfg
        cbnz    x9, 1f
        mov     x0, #0
        ADRL    x2, g_att_dig
        ADRL    x3, g_att_absent
        bl      digest
1:      ADRL    x0, s_build_file
        bl      efi_slurp
        cmn     x0, #1
        b.eq    2f
        cbz     x0, 3f                          // no file
        mov     x9, #BUILD_MAX
        cmp     x1, x9
        b.ls    3f
2:      E       s_bad_build
        mov     x9, #1
        STG     x9, g_att_fail
        b       9f
3:      cmp     x0, #0
        csel    x1, xzr, x1, eq
        STG     x0, g_att_build
        STG     x1, g_att_build_len
        ADRL    x2, g_att_dig + 32
        ADRL    x3, g_att_absent + 8
        bl      digest
        LDG     x0, g_payload
        LDG     x1, g_payload_len
        ADRL    x2, g_att_dig + 64
        ADRL    x3, g_att_absent + 16
        bl      digest
        ADRL    x0, g_att_dig
        ADRL    x1, ev_config
        bl      extend
        ADRL    x0, g_att_dig + 32
        ADRL    x1, ev_manifest
        bl      extend
        ADRL    x0, g_att_dig + 64
        ADRL    x1, ev_model
        bl      extend
        ADRL    x20, g_att_dig + 32 * NDIG
        bl      st_proof                        // steer=: what steers it
        cbz     x0, 4f
        mov     x2, x20
        bl      sha_of
        mov     x0, x20
        ADRL    x1, ev_steer
        bl      extend
        add     x20, x20, #32
4:
        .ifdef BM_TLS                           // the key that tls.s made at this start
        ADRL    x0, g_tls_info
        mov     x1, #TLS_INFO
        mov     x2, x20
        bl      sha_of
        mov     x0, x20
        ADRL    x1, ev_tls
        bl      extend
        .endif
        bl      log_copy
        mov     x9, #1
        STG     x9, g_att_done
        E       s_measured
        mrs     x9, cntvct_el0
        sub     x9, x9, x19
        mov     x10, #1000
        mul     x9, x9, x10
        mrs     x10, cntfrq_el0
        udiv    x0, x9, x10
        bl      efi_putu
        E       s_ms
9:      LEAVE
        .size attest_efi_files, . - attest_efi_files

// efi_putu(x0 = value): decimal, on the firmware's console
efi_putu:
        stp     x29, x30, [sp, #-48]!
        mov     x29, sp
        add     x9, sp, #47
        strb    wzr, [x9]
        mov     x10, #10
1:      udiv    x11, x0, x10
        msub    x12, x11, x10, x0
        add     w12, w12, #'0'
        strb    w12, [x9, #-1]!
        mov     x0, x11
        cbnz    x0, 1b
        mov     x0, x9
        bl      efi_puts
        ldp     x29, x30, [sp], #48
        ret

// log_copy(): GetEventLog (TCG 2.0 format), copied into memory that stays ours
log_copy:
        ENTER   32                              // [sp, #96]: location, last entry, truncated
        str     xzr, [sp, #112]
        LDG     x0, g_tcg2
        mov     x1, #2                          // EFI_TCG2_EVENT_LOG_FORMAT_TCG_2
        add     x2, sp, #96
        add     x3, sp, #104
        add     x4, sp, #112
        ldr     x9, [x0, #TCG2_GETLOG]
        blr     x9
        tbnz    x0, #63, 8f
        ldp     x0, x1, [sp, #96]
        cbz     x0, 8f
        mov     x19, x0
        bl      log_walk
        mov     x20, x0
        cbz     x20, 8f
        cmp     x20, #LOG_MAX
        b.hi    8f
        mov     x0, x20
        bl      efi_pages_alloc
        cbz     x0, 8f
        STG     x0, g_att_log
        STG     x20, g_att_log_len
        mov     x1, x19
        mov     x2, x20
        bl      k_memcpy
        b       9f
8:      E       s_no_log
        mov     x9, #1
        STG     x9, g_att_fail
9:      LEAVE   32

// log_walk(x0 = first event, x1 = last event) -> x0 = bytes through the end of the last
// one. The first event is a TCG_PCR_EVENT (the spec id event, SHA-1 layout), the rest
// TCG_PCR_EVENT2. The firmware's log, read before ExitBootServices.
log_walk:
        ldr     w9, [x0, #28]                   // TCG_PCR_EVENT: 32-byte header + data
        add     x2, x0, #32
        add     x2, x2, x9
        cmp     x1, x0
        b.eq    9f
1:      cmp     x2, x1
        b.hi    9f
        ldr     w4, [x2, #8]                    // digest count
        add     x5, x2, #12
2:      cbz     w4, 5f
        ldrh    w6, [x5], #2
        mov     x7, #20
        cmp     w6, #0x0004
        b.eq    4f
        mov     x7, #32
        cmp     w6, #0x000B
        b.eq    4f
        cmp     w6, #0x0012
        b.eq    4f
        mov     x7, #48
        cmp     w6, #0x000C
        b.eq    4f
        mov     x7, #64
        cmp     w6, #0x000D
        b.ne    9f                              // unknown algorithm: stop here
4:      add     x5, x5, x7
        sub     w4, w4, #1
        b       2b
5:      ldr     w6, [x5]
        add     x2, x5, #4
        add     x2, x2, x6
        b       1b
9:      sub     x0, x2, x0
        ret

// ---- the request ----

        // NIB reg, bad: a hex digit's value, or to bad with reg as it was. Clobbers w14
        .macro  NIB reg, bad
        sub     w14, \reg, #'0'
        cmp     w14, #9
        b.ls    .Lnib\@
        orr     w14, \reg, #0x20
        sub     w14, w14, #'a'
        cmp     w14, #5
        b.hi    \bad
        add     w14, w14, #10
.Lnib\@:
        mov     \reg, w14
        .endm

// asks_receipt(x0 = request, x1 = header length) -> x0 = 1: there is a "receipt=" in the
// query, whatever it says. Touches nothing of the evidence
        .type asks_receipt, %function
        .global asks_receipt
asks_receipt:
        stp     x29, x30, [sp, #-80]!
        ADRL    x2, s_q_receipt
        mov     x3, #8
        add     x4, sp, #16
        bl      parse_param
        cmn     x0, #2
        cset    x0, ne
        ldp     x29, x30, [sp], #80
        ret
        .size asks_receipt, . - asks_receipt

// parse_param(x0 = request, x1 = header length, x2 = "NAME=", x3 = its length, x4 = 64
// bytes) -> x0 = how many bytes NAME=HEX in the request line's query has, now at x4;
// -1: no whole bytes of hex, or more than 64; -2: no such parameter
        .type parse_param, %function
parse_param:
        mov     x9, #0
1:      cmp     x9, x1                          // the '?' of the request line
        b.hs    8f
        ldrb    w10, [x0, x9]
        cmp     w10, #'\r'
        b.eq    8f
        cmp     w10, #'\n'
        b.eq    8f
        add     x9, x9, #1
        cmp     w10, #'?'
        b.ne    1b
2:      add     x10, x9, x3                     // x9: start of a parameter
        cmp     x10, x1
        b.hs    8f
        mov     x11, #0
3:      ldrb    w12, [x2, x11]
        add     x13, x9, x11
        ldrb    w13, [x0, x13]
        cmp     w12, w13
        b.ne    7f
        add     x11, x11, #1
        cmp     x11, x3
        b.lo    3b
        mov     x9, x10
        mov     x11, #0                         // bytes
4:      add     x10, x9, #1
        cmp     x10, x1
        b.hs    .Lpp_bad
        ldrb    w12, [x0, x9]
        NIB     w12, .Lpp_end
        ldrb    w13, [x0, x10]
        NIB     w13, .Lpp_bad                   // an odd digit count
        cmp     x11, #NONCE_MAX
        b.hs    .Lpp_bad
        orr     w12, w13, w12, lsl #4
        strb    w12, [x4, x11]
        add     x11, x11, #1
        add     x9, x9, #2
        b       4b
.Lpp_end:
        cmp     w12, #' '
        b.eq    6f
        cmp     w12, #'&'
        b.ne    .Lpp_bad
6:      mov     x0, x11
        ret
7:      cmp     x9, x1                          // to the next '&', or the end
        b.hs    8f
        ldrb    w10, [x0, x9]
        add     x9, x9, #1
        cmp     w10, #'&'
        b.eq    2b
        cmp     w10, #' '
        b.ne    7b
8:      mov     x0, #-2
        ret
.Lpp_bad:
        mov     x0, #-1
        ret
        .size parse_param, . - parse_param

// att_bind(x0 = SHA-256(nonce), x1 = 32 bytes for what AWS is to sign): the same 32
// bytes, or, for evidence that names a receipt, SHA-256 of "TIE receipt v1", 0,
// SHA-256(nonce) and the receipt's SHA-256: 79 bytes, more than a nonce can have
// (server/internal/attest/evidence.go, ReceiptBinding)
att_bind:
        ldp     q0, q1, [x0]
        LDG     x9, g_att_rec_on
        cbnz    x9, 1f
        stp     q0, q1, [x1]
        ret
1:      ADRL    x0, g_att_bind
        ADRL    x9, s_bind
        ldr     x10, [x9]
        ldur    x11, [x9, #7]
        str     x10, [x0]
        stur    x11, [x0, #7]
        ADRL    x9, g_att_rec
        ldp     q2, q3, [x9]
        stur    q0, [x0, #15]
        stur    q1, [x0, #31]
        stur    q2, [x0, #47]
        stur    q3, [x0, #63]
        mov     x2, x1
        mov     x1, #79
        b       sha_of

// ---- the answer ----

// att_hex(x0 = bytes, x1 = length): lower-case hex at g_ob
att_hex:
        mov     x13, x30
        mov     x12, x0
        lsl     x0, x1, #1
        bl      ob_need
        b.lo    3f
        mov     x0, x12
        ADRL    x10, hexdig
1:      cbz     x1, 2f
        ldrb    w11, [x0], #1
        lsr     w12, w11, #4
        and     w11, w11, #15
        ldrb    w12, [x10, x12]
        ldrb    w11, [x10, x11]
        strb    w12, [x9], #1
        strb    w11, [x9], #1
        sub     x1, x1, #1
        b       1b
2:      STG     x9, g_ob
3:      ret     x13

// att_b64(x0 = bytes, x1 = length): standard base64 with padding, in quotes
// (Go's encoding/json for []byte)
att_b64:
        mov     x14, x30
        mov     x12, x0
        lsl     x0, x1, #1                      // (4 for 3, and at most 6 more)
        add     x0, x0, #6
        bl      ob_need
        b.lo    6f
        mov     x0, x12
        ADRL    x10, b64dig
        mov     w11, #'"'
        strb    w11, [x9], #1
1:      cbz     x1, 5f
        ldrb    w12, [x0], #1
        lsl     w12, w12, #16
        cmp     x1, #2
        b.lo    2f
        ldrb    w13, [x0], #1
        orr     w12, w12, w13, lsl #8
        cmp     x1, #3
        b.lo    2f
        ldrb    w13, [x0], #1
        orr     w12, w12, w13
2:      ubfx    x13, x12, #18, #6               // 24 bits: 4 characters
        ldrb    w13, [x10, x13]
        strb    w13, [x9], #1
        ubfx    x13, x12, #12, #6
        ldrb    w13, [x10, x13]
        strb    w13, [x9], #1
        ubfx    x13, x12, #6, #6
        ldrb    w13, [x10, x13]
        strb    w13, [x9], #1
        and     x13, x12, #63
        ldrb    w13, [x10, x13]
        strb    w13, [x9], #1
        cmp     x1, #3
        b.lo    3f
        sub     x1, x1, #3
        b       1b
3:      mov     w13, #'='
        sturb   w13, [x9, #-1]
        cmp     x1, #2
        b.eq    5f
        sturb   w13, [x9, #-2]
5:      strb    w11, [x9], #1
        STG     x9, g_ob
6:      ret     x14

// ob_event(x0 = index, x1 = text up to the path, x2 = path): {"name":..,"path":..,"sha256":..}
ob_event:
        ENTER
        mov     x19, x0
        mov     x20, x2
        mov     x0, x1
        bl      ob_s
        mov     x0, x20
        bl      k_strlen
        mov     x1, x0
        mov     x0, x20
        bl      ob_json
        O       s_e_sha
        ADRL    x0, g_att_dig
        add     x0, x0, x19, lsl #5
        mov     x1, #32
        bl      att_hex
        ADRL    x9, g_att_absent
        ldr     x9, [x9, x19, lsl #3]
        ADRL    x0, s_e_end
        ADRL    x10, s_e_absent
        cmp     x9, #0
        csel    x0, x0, x10, eq
        bl      ob_s
        LEAVE

// document() -> x0 = 0: AWS's document over g_req_nonce, g_doc_len bytes at g_doc_at;
// else that has failed, and the console says where
        .type document, %function
document:
        ENTER
        mov     w0, #NV_DOC                     // one that a start before this left behind
        bl      tpm_nv_undefine
        mov     w0, #NV_DOC
        ldr     w1, =NV_ATTRS
        mov     w2, #DOC_MAX
        mov     w3, #ALG_SHA512
        bl      tpm_nv_define
        mov     x20, x0
        ADRL    x19, s_st_define
        cbnz    x0, 7f
        mov     w0, #NV_DOC
        ADRL    x1, g_req
        mov     x2, #g_req_len
        bl      tpm_nv_write
        mov     x20, x0
        ADRL    x19, s_st_write
        cbnz    x0, 1f
        mov     w0, #0x8002                     // AWS's command on the index
        ldr     w1, =CC_NSM_REQUEST
        bl      cb_start
        mov     w0, #NV_DOC
        bl      cb_u32
        mov     w0, #NV_DOC
        bl      cb_u32
        bl      cb_pw
        bl      cb_send
        mov     x20, x0
        ADRL    x19, s_st_nsm
        cbnz    x0, 1f
        mov     w0, #NV_DOC
        mov     w1, #NV_DOC
        ADRL    x2, g_doc
        mov     x3, #DOC_MAX
        bl      tpm_nv_read
        mov     x20, x0
        ADRL    x19, s_st_read
1:      mov     w0, #NV_DOC
        bl      tpm_nv_undefine
        cbnz    x20, 7f
        // {"Attestation": {"document": bytes}} in CBOR; {"Error": ..} if AWS refuses. What
        // the bytes say is the verifier's to check
        ADRL    x9, g_doc
        ADRL    x10, s_document
        ldr     x10, [x10]
        mov     x11, #0
2:      ldr     x12, [x9, x11]
        cmp     x12, x10
        b.eq    3f
        add     x11, x11, #1
        cmp     x11, #64
        b.lo    2b
        b       6f
3:      add     x9, x9, x11
        ldrb    w12, [x9, #8]                   // a byte string with a length of two bytes
        cmp     w12, #0x59
        b.ne    6f
        ldurh   w12, [x9, #9]
        rev16   w12, w12
        add     x13, x11, x12
        add     x13, x13, #11
        mov     x14, #DOC_MAX
        cmp     x13, x14
        b.hi    6f
        add     x9, x9, #11
        STG     x9, g_doc_at
        STG     x12, g_doc_len
        mov     x0, #0
        b       9f
6:      KPUTS   "attest: NitroTPM gave no document\n"
        b       8f
7:      mov     x0, x19
        mov     x1, x20
        bl      tpm_say
8:      mov     x0, #1
9:      LEAVE
        .size document, . - document

// attest_http(x0 = request, x1 = header length) -> x0 = HTTP status: 200 with the
// evidence at g_ob, or an error with x1 = code, x2 = message
        .type attest_http, %function
attest_http:
        ENTER
        mov     x19, x0
        mov     x20, x1
        LDG     x9, g_att_done                  // measured before ExitBootServices
        cbz     x9, .Lah_off
        LDG     x9, g_att_fail
        cbnz    x9, .Lah_off
        ADRL    x2, s_q_nonce
        mov     x3, #6
        ADRL    x4, g_att_nonce
        bl      parse_param
        mov     x21, x0                         // the nonce's length
        cmp     x21, #16
        b.lt    .Lah_nonce
        mov     x0, x19
        mov     x1, x20
        ADRL    x2, s_q_receipt
        mov     x3, #8
        ADRL    x4, g_att_rec
        bl      parse_param
        STG     xzr, g_att_rec_on
        cmn     x0, #2                          // no such parameter: for the nonce alone
        b.eq    1f
        cmp     x0, #32
        b.ne    .Lah_receipt
        mov     x9, #1
        STG     x9, g_att_rec_on
        ADRL    x0, g_att_rec                   // AWS signs for a receipt that this image
        bl      rc_known                        // wrote, and for no other
        cbz     x0, .Lah_unknown
1:      bl      attest_take                     // evidence without the token: not always
        cbnz    x0, 9f
        ADRL    x0, g_att_nonce
        mov     x1, x21
        ADRL    x2, g_sum
        bl      sha_of
        ADRL    x0, g_sum
        ADRL    x1, g_req_nonce
        bl      att_bind
        bl      document
        cbnz    x0, .Lah_failed
        O       s_a_nonce
        ADRL    x0, g_att_nonce
        mov     x1, x21
        bl      att_hex
        LDG     x9, g_att_rec_on
        cbz     x9, 2f
        O       s_a_receipt
        ADRL    x0, g_att_rec
        mov     x1, #32
        bl      att_hex
2:      O       s_a_base
        ADRL    x0, g_att_zero
        mov     x1, #48
        bl      att_hex
        O       s_a_events
        mov     x0, #0
        ADRL    x1, s_e_config
        ADRL    x2, s_p_config
        bl      ob_event
        mov     x0, #1
        ADRL    x1, s_e_manifest
        ADRL    x2, s_p_manifest
        bl      ob_event
        mov     x0, #2
        ADRL    x1, s_e_model
        ADRL    x9, g_cfg
        ldr     x2, [x9, #CFG_MODEL]
        ADRL    x9, s_empty
        cmp     x2, #0
        csel    x2, x9, x2, eq
        bl      ob_event
        LDG     x9, g_st_pack
        cbz     x9, 5f
        mov     x0, #NDIG
        ADRL    x1, s_e_steer
        ADRL    x9, g_cfg
        ldr     x2, [x9, #CFG_STEER]
        bl      ob_event
5:
        .ifdef BM_TLS
        LDG     x9, g_st_pack
        cmp     x9, #0
        cset    x0, ne
        add     x0, x0, #NDIG
        ADRL    x1, s_e_tls
        ADRL    x2, s_p_tls
        bl      ob_event
        .endif
        O       s_a_ends
        bl      st_evidence
        O       s_a_doc
        LDG     x0, g_doc_at
        LDG     x1, g_doc_len
        bl      att_b64
        LDG     x9, g_att_build_len
        cbz     x9, 3f
        O       s_a_build
        LDG     x0, g_att_build
        LDG     x1, g_att_build_len
        bl      att_b64
        b       4f
3:      O       s_a_nobuild
4:      O       s_a_log
        LDG     x0, g_att_log
        LDG     x1, g_att_log_len
        bl      att_b64
        O       s_a_end
        mov     x0, #200
        b       9f
.Lah_failed:
        mov     x0, #500
        ADRL    x1, s_c_failed
        ADRL    x2, s_m_failed
        b       9f
.Lah_nonce:
        mov     x0, #400
        ADRL    x1, s_c_nonce
        ADRL    x2, s_m_nonce
        b       9f
.Lah_receipt:
        mov     x0, #400
        ADRL    x1, s_c_receipt
        ADRL    x2, s_m_receipt
        b       9f
.Lah_unknown:
        mov     x0, #404
        ADRL    x1, s_c_unknown
        ADRL    x2, s_m_unknown
        b       9f
.Lah_off:
        mov     x0, #404
        ADRL    x1, s_c_notfound
        ADRL    x2, s_m_off
9:      LEAVE
        .size attest_http, . - attest_http
        .ltorg

        .section .rodata
        .balign 8
guid_tcg2:                                      // EFI_TCG2_PROTOCOL 607f766c-7455-42be-930b-e4d76db2720f
        .long   0x607f766c
        .short  0x7455, 0x42be
        .byte   0x93, 0x0b, 0xe4, 0xd7, 0x6d, 0xb2, 0x72, 0x0f
        TCGEV   ev_config, "tie:config"
        TCGEV   ev_manifest, "tie:manifest"
        TCGEV   ev_model, "tie:model"
        TCGEV   ev_steer, "tie:steer"
s_e_steer:      .asciz ",{\"name\":\"steer\",\"path\":"
        .ifdef BM_TLS
        TCGEV   ev_tls, "tie:tls"
s_e_tls:        .asciz ",{\"name\":\"tls\",\"path\":"
s_p_tls:        .asciz "HTTPS key"
        .endif
s_document:     .ascii "document"
s_bind:         .asciz "TIE receipt v1"
hexdig:         .ascii "0123456789abcdef"
b64dig:         .ascii "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
s_build_file:   .asciz "LICENSES\\BUILD.JSON"
s_no_tcg2:      .asciz "attest: no TCG2 protocol: nothing measured\n"
s_ext_fail:     .asciz "attest: HashLogExtendEvent failed\n"
s_no_log:       .asciz "attest: no event log\n"
s_bad_build:    .asciz "attest: cannot use the build manifest\n"
s_measured:     .asciz "attest: PCR 15: config, manifest and model, in "
s_ms:           .asciz " ms\n"
s_st_define:    .asciz "NV_DefineSpace (NitroTPM)"
s_st_write:     .asciz "NV_Write (NitroTPM)"
s_st_nsm:       .asciz "AWS's document command"
s_st_read:      .asciz "NV_Read (NitroTPM)"
s_q_nonce:      .ascii "nonce="
s_q_receipt:    .ascii "receipt="
s_a_nonce:      .asciz "{\"schema\":\"tie.attestation/v1\",\"kind\":\"baremetal\",\"nonce\":\""
s_a_receipt:    .asciz "\",\"receipt\":\""
s_a_base:       .asciz "\",\"arch\":\"arm64\",\"pcr\":15,\"pcr_base\":\""
s_a_events:     .asciz "\",\"events\":["
s_e_config:     .asciz "{\"name\":\"config\",\"path\":"
s_e_manifest:   .asciz ",{\"name\":\"manifest\",\"path\":"
s_e_model:      .asciz ",{\"name\":\"model\",\"path\":"
s_e_sha:        .asciz ",\"sha256\":\""
s_e_end:        .asciz "\"}"
s_e_absent:     .asciz "\",\"absent\":true}"
s_p_config:     .asciz "LLM.CFG"
s_p_manifest:   .asciz "LICENSES/BUILD.JSON"
s_empty:        .asciz ""
s_a_ends:       .asciz "]"
s_a_doc:        .asciz ",\"platform\":{\"type\":\"nitrotpm\",\"document\":"
s_a_build:      .asciz "},\"build\":"
s_a_nobuild:    .asciz "}"
s_a_log:        .asciz ",\"event_log\":"
s_a_end:        .asciz "}\n"
s_c_receipt:    .asciz "invalid_receipt"
s_m_receipt:    .asciz "receipt must be the SHA-256 of a receipt, in hex"
s_c_unknown:    .asciz "unknown_receipt"
s_m_unknown:    .asciz "this image has written no such receipt since it started, or more than 1,024 since that one"
s_c_failed:     .asciz "attestation_failed"
s_m_failed:     .asciz "the TPM did not produce evidence"
s_c_nonce:      .asciz "invalid_nonce"
s_m_nonce:      .asciz "nonce must be 16 to 64 bytes in hex"
s_c_notfound:   .asciz "not_found"
s_m_off:        .asciz "attestation is off: nothing was measured at boot"

        .section .data
// the request, CBOR: {"Attestation": {"user_data": null, "nonce": 32 bytes, "public_key": null}}
g_req:          .byte 0xA1, 0x6B
                .ascii "Attestation"
                .byte 0xA3, 0x69
                .ascii "user_data"
                .byte 0xF6, 0x65
                .ascii "nonce"
                .byte 0x58, 32
g_req_nonce:    .skip 32
                .byte 0x6A
                .ascii "public_key"
                .byte 0xF6
        .equ    g_req_len, . - g_req

        .bss
        .balign 16
g_att_dig:      .skip (NDIG + 1 + ATT_TLS) * 32 // SHA-256 of config, manifest, model, what steers it, the key of HTTPS
g_att_absent:   .skip (NDIG + 1 + ATT_TLS) * 8                // 1: there was none
g_att_tried:    .quad 0
g_att_fail:     .quad 0
g_att_done:     .quad 0
g_have_cfg:     .quad 0
g_att_build:    .quad 0
g_att_build_len: .quad 0
g_att_log:      .quad 0
g_att_log_len:  .quad 0
g_doc_at:       .quad 0
g_doc_len:      .quad 0
g_att_rec_on:   .quad 0                         // the receipt that the evidence is for,
        .balign 16
g_att_rec:      .skip NONCE_MAX                 // if there is one
g_att_nonce:    .skip NONCE_MAX
g_sum:          .skip 32
g_att_bind:     .skip 80
g_att_zero:     .skip 48
        .balign 8
g_att_sha:      .skip SHA_SIZE
g_doc:          .skip DOC_MAX + 8

// what says which function runs next: in front of every buffer (link.ld)
        .section .bss.front, "aw", %nobits
        .balign 64
g_tcg2:         .quad 0
