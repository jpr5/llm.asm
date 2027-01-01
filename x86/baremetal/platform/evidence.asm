; ============================================================================
; evidence.asm -- the evidence of a no-OS image (docs/ATTESTATION.md, "The bare
; metal image"), as far as every platform makes it alike: the firmware's TPM
; protocol and event log before ExitBootServices, then the request
; (?nonce=HEX&receipt=HEX) and the parts of the answer. attest.asm (Azure, Intel
; TDX), nitro.asm (AWS) and google.asm (a GPU in confidential mode) do the rest; an image has one of them.
; ============================================================================

%include "bm.inc"

%define ST_BOOT         96
%define BS_ALLOC_PAGES  40
%define BS_LOCATE_PROT  320
%define TCG2_GETLOG     8
%define TCG2_HASHLOG    16
%define ATT_PCR         15
%define EV_IPL          0x0D
%define LOG_MAX         0x100000        ; event log copy, at most (the answer has 4 MiB)

extern g_st_pack, st_evidence            ; steer.asm
extern efi_puts, efi_puthex, g_efi_systab, g_cfg, k_strlen
extern g_ob, ob_need, ob_s, ob_json
extern sha256_init, sha256_update, sha256_final, rc_known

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
global asks_receipt, tcg2_locate, tcg2_extend, log_copy, ob_hex, ob_b64, ob_events, ob_receipt, ob_end, sha_of, parse_nonce, which_receipt, att_bind, der_len
global ev_config, ev_steer, ev_manifest, ev_model, ev_firmware, ev_ple, hexdig, s_c_failed, s_m_failed, s_c_nonce, s_m_nonce, s_c_notfound, s_m_off
global g_att_fail, g_att_cfg_absent, g_att_build, g_att_build_len, g_att_build_absent, g_att_model_absent, g_att_fw_absent
global g_att_log, g_att_log_len, g_att_log_events, g_att_ndig, g_att_dig, g_att_dummy, g_att_nonce, g_att_zero

; tcg2_locate() -> rax = EFI_TCG2_PROTOCOL, or 0 (said once)
tcg2_locate:
    sub     rsp, 40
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

; tcg2_extend(rdi = bytes, rsi = length, rdx = EFI_TCG2_EVENT): one
; HashLogExtendEvent into PCR 15; a failure is said and remembered
tcg2_extend:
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
    cmp     r12, ATT_EVENTS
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
; ---- answer helpers ----

; ob_hex(rdi = bytes, rsi = length): lower-case hex
ob_hex:
    mov     rdx, rdi
    lea     rdi, [rsi * 2]
    call    ob_need
    mov     rdi, rdx
    mov     rdx, rax
    jc      .no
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
.no:
    ret

; ob_b64(rdi = bytes, rsi = length): standard base64 with padding, in quotes
; (Go's encoding/json for []byte)
ob_b64:
    push    rbx
    mov     rbx, rdi
    lea     rdi, [rsi * 2 + 6]          ; (4 for 3, and at most 6 more)
    call    ob_need
    mov     rdi, rbx
    mov     rdx, rax
    jc      .no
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
.no:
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
    call    files_n
    cmp     eax, 4                      ; a GPU image: the GPU's firmware
    jb      .steer
    OBS     `,`
    lea     rdi, [rel s_n_firmware]
    lea     rsi, [rel s_p_firmware]
    mov     edx, 3
    mov     rcx, [rel g_att_fw_absent]
    call    ob_event
    call    files_n
    cmp     eax, 5                      ; and a Qwen4 model's PLE table
    jb      .steer
    OBS     `,`
    lea     rdi, [rel s_n_ple]
    mov     rsi, [rel g_cfg + CFG_PLE]
    mov     edx, 4
    xor     ecx, ecx
    call    ob_event
.steer:
    cmp     qword [rel g_st_pack], 0    ; what steers it (steer.asm), after all of these
    je      .tls
    OBS     `,`
    call    files_n
    mov     edx, eax
    lea     rdi, [rel s_n_steer]
    mov     rsi, [rel g_cfg + CFG_STEER]
    xor     ecx, ecx
    call    ob_event
.tls:
%ifdef BM_TLS                           ; the last one: the key of its HTTPS
    OBS     `,`
    lea     rdi, [rel s_n_tls]
    lea     rsi, [rel s_p_tls]
    mov     rdx, [rel g_att_ndig]
    dec     rdx
    xor     ecx, ecx
    call    ob_event
%endif
    OBS     `]`
    add     rsp, 8
    ret

; files_n() -> eax = how many of the digests are of files that every image of the kind has: without what steers it and the key of HTTPS
files_n:
    mov     eax, [rel g_att_ndig]
    sub     eax, ATT_TLS
    cmp     qword [rel g_st_pack], 0
    je      .r
    dec     eax
.r: ret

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

; parse_nonce(rdi = request, rsi = header length) -> rax = nonce bytes in
; g_att_nonce (16 to 64), or 0: "nonce=HEX" in the request line's query. The
; limit of 64 also keeps SHA-256(nonce) apart from what att_bind makes.
parse_nonce:
    lea     r10, [rel s_q_nonce]
    mov     r11d, 6
    lea     r9, [rel g_att_nonce]
    mov     edx, 64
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
    mov     edx, 32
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

; asks_receipt(rdi = request, rsi = header length) -> rax = 1: there is a "receipt=" in the
; query, whatever it says. Touches nothing of the evidence that is being made
asks_receipt:
    sub     rsp, 72
    lea     r10, [rel s_q_receipt]
    mov     r11d, 8
    mov     r9, rsp
    mov     edx, 64
    call    parse_param
    xor     ecx, ecx
    cmp     rax, -2
    setne   cl
    mov     eax, ecx
    add     rsp, 72
    ret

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

; parse_param(rdi = request, rsi = header length, r10 = "NAME=", r11 = its length, r9 = rdx
; bytes) -> rax = how many bytes NAME=HEX in the request line's query has, now at r9;
; -1: no whole bytes of hex, or more than rdx; -2: no such parameter
parse_param:
    push    rbx
    mov     rbx, rdx
    call    .look
    pop     rbx
    ret
.look:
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
    cmp     r8, rbx                     ; the buffer is full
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

; ob_end(): the build manifest and the event log, and the evidence's last brace
ob_end:
    sub     rsp, 8
    call    st_evidence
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
    add     rsp, 8
    ret

section .rodata
align 8
guid_tcg2:                              ; EFI_TCG2_PROTOCOL 607f766c-7455-42be-930b-e4d76db2720f
    dd      0x607f766c
    dw      0x7455, 0x42be
    db      0x93, 0x0b, 0xe4, 0xd7, 0x6d, 0xb2, 0x72, 0x0f
TCGEV   ev_config, "tie:config"
TCGEV   ev_manifest, "tie:manifest"
TCGEV   ev_model, "tie:model"
TCGEV   ev_steer, "tie:steer"
TCGEV   ev_firmware, "tie:firmware"
TCGEV   ev_ple, "tie:ple"
%ifdef BM_TLS
global ev_tls
TCGEV   ev_tls, "tie:tls"
s_n_tls:        db "tls", 0
s_p_tls:        db "HTTPS key", 0
%endif
hexdig:         db "0123456789abcdef"
b64dig:         db "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
s_n_config:     db "config", 0
s_n_manifest:   db "manifest", 0
s_n_model:      db "model", 0
s_n_steer:      db "steer", 0
s_n_ple:        db "ple", 0
s_n_firmware:   db "firmware", 0
s_p_config:     db "LLM.CFG", 0
s_p_manifest:   db "LICENSES/BUILD.JSON", 0
s_p_firmware:   db "GSP.DAT", 0
s_empty:        db 0
s_q_nonce:      db "nonce="
s_q_receipt:    db "receipt="
s_bind:         db "TIE receipt v1", 0
s_c_receipt:    db "invalid_receipt", 0
s_m_receipt:    db "receipt must be the SHA-256 of a receipt, in hex", 0
s_c_unknown:    db "unknown_receipt", 0
s_m_unknown:    db "this image has written no such receipt since it started, or more than 1,024 since that one", 0
s_c_failed:     db "attestation_failed", 0
s_m_failed:     db "the TPM did not produce evidence", 0
s_c_nonce:      db "invalid_nonce", 0
s_m_nonce:      db "nonce must be 16 to 64 bytes in hex", 0
s_c_notfound:   db "not_found", 0
s_m_off:        db "attestation is off: nothing was measured at boot", 0

section .bss
alignb 16
g_att_tried:        resq 1
g_att_fail:         resq 1
g_att_cfg_absent:   resq 1
g_att_build:        resq 1
g_att_build_len:    resq 1
g_att_build_absent: resq 1
g_att_model_absent: resq 1
g_att_fw_absent:    resq 1
g_att_log:          resq 1
g_att_log_len:      resq 1
g_att_log_events:   resq 1
g_att_log_trunc:    resq 1
g_att_ndig:         resq 1
g_att_dig:          resb (6 + ATT_TLS) * 32
g_att_dummy:        resq 1
g_att_nonce:        resb 64
g_att_rec:          resb 32             ; the receipt that the evidence is for,
g_att_rec_on:       resq 1              ; if there is one
g_att_bind:         resb 80
g_att_zero:         resb 48
g_att_sha:          resb SHA_SIZE

; what says which function runs next: in front of every buffer (link.ld)
section .bss.front nobits alloc noexec write align=64
alignb 64
g_tcg2:             resq 1
