; ============================================================================
; receipt.asm -- replay receipts (docs/RECEIPTS.md): "receipt": true in a chat
; request adds a record to the answer with what it takes to produce the answer
; again and check it. The same bytes as server/receipt.go for the same facts.
; A port of aarch64/baremetal/platform/receipt.s.
;
;   rc_unavailable() -> rax = 0, or why this image gives no receipts
;   rc_begin(rdi = rc, rsi = sha256 of the request)
;   rc_prompt(rdi = rc, rsi = token ids, rdx = bytes)   the engine's PROMPT frames
;   rc_token(rdi = rc, esi = token id)                  one generated token
;   rc_text(rdi = rc)                   the answer's text that utf8_push has just put
;                                       in g_utf: what the client gets, piece by piece
;   rc_write(rdi = rc, rsi = created)   "receipt":{...} at g_ob, of the request
;                                       in g_gen
;   rc_known(rdi = sha256 of a receipt) -> eax = 1: it is one of the last RC_KEPT
;                                       that rc_write wrote (evidence.asm)
;
; The model's fingerprint is not worked out here: the image's LLM.CFG has it
; (model_sha256=) with the CRC of the model check file it was made with
; (model_crc=), and it counts only if that check file is the one on the volume
; and the model passed it at this start (verify.asm).
; ============================================================================

%include "bm.inc"

extern k_streq, k_strlen, ob_s, ob_u, ob_c, ob_json, fmt_g32
extern sha256_init, sha256_update, sha256_final
extern g_utf, g_utf_len, g_cfg, g_ob, g_gen, g_engine_info, g_vf_state, g_vf_check

%define RC_KEPT         1024            ; a power of two

%ifdef BM_PAGER
extern g_ple_mem, g_ple_state, g_ple_check
%endif

section .text
%ifdef BM_ATTEST
global rc_known
%endif
global rc_unavailable, rc_begin, rc_prompt, rc_token, rc_text, rc_write, rc_effort, plat_date

rc_unavailable:
    lea     rax, [s_m_mode]
    cmp     qword [g_engine_info + EI_EXACT], 0
    je      .r
    cmp     qword [g_vf_state], VF_ON   ; checked, and passed
    jne     .no
    mov     rdi, [g_cfg + CFG_MODEL_SHA]
    mov     rsi, [g_cfg + CFG_MODEL_CRC]
    mov     eax, [g_vf_check]
    call    .named
    test    eax, eax
    jz      .no
%ifdef BM_PAGER
    cmp     qword [g_ple_mem], 0        ; a Qwen4 model: its second file too
    je      .yes
    cmp     qword [g_ple_state], VF_ON
    jne     .no
    mov     rdi, [g_cfg + CFG_PLE_SHA]
    mov     rsi, [g_cfg + CFG_PLE_CRC]
    mov     eax, [g_ple_check]
    call    .named
    test    eax, eax
    jz      .no
.yes:
%endif
    xor     eax, eax
.r: ret
.no:
    lea     rax, [s_m_model]
    ret
.named:                                 ; (rdi = its sha256=, rsi = its crc=, eax = the check
    test    rdi, rdi                    ; file's own CRC) -> eax = 1: LLM.CFG names that file
    jz      .no_name
    test    rsi, rsi
    jz      .no_name
    sub     rsp, 40
    mov     [rsp + 16], rsi
    mov     [rsp + 24], eax
    call    k_strlen
    cmp     rax, 64
    jne     .no24
    mov     rsi, [rsp + 16]
    mov     eax, [rsp + 24]             ; 8 hex digits
    mov     ecx, 8
    lea     r8, [hexd]
    mov     byte [rsp + 8], 0
.h: mov     edx, eax
    and     edx, 15
    mov     dl, [r8 + rdx]
    mov     [rsp + rcx - 1], dl
    shr     eax, 4
    dec     ecx
    jnz     .h
    mov     rdi, rsp
    call    k_streq
    test    eax, eax
    jz      .no24
    add     rsp, 40
    mov     eax, 1
    ret
.no24:
    add     rsp, 40
.no_name:
    xor     eax, eax
    ret

rc_begin:
    push    rbx
    mov     rbx, rdi
    movdqu  xmm0, [rsi]
    movdqu  xmm1, [rsi + 16]
    movdqu  [rbx + RC_INPUT], xmm0
    movdqu  [rbx + RC_INPUT + 16], xmm1
    xor     eax, eax
    mov     [rbx + RC_NPROMPT], rax
    mov     [rbx + RC_NOUT], rax
    mov     qword [rbx + RC_ON], 1
    lea     rdi, [rbx + RC_PROMPT]
    call    sha256_init
    lea     rdi, [rbx + RC_OUTPUT]
    call    sha256_init
    lea     rdi, [rbx + RC_TEXT]
    call    sha256_init
    pop     rbx
    ret

rc_prompt:
    mov     rax, rdx
    shr     rax, 2
    add     [rdi + RC_NPROMPT], rax
    add     rdi, RC_PROMPT
    jmp     sha256_update

rc_token:
    push    rsi                         ; the id's 4 bytes, and alignment
    inc     qword [rdi + RC_NOUT]
    add     rdi, RC_OUTPUT
    mov     rsi, rsp
    mov     edx, 4
    call    sha256_update
    pop     rsi
    ret

rc_text:
    add     rdi, RC_TEXT
    mov     rsi, [g_utf]
    mov     rdx, [g_utf_len]
    jmp     sha256_update

; S "text": a literal at g_ob
%macro  S 1
    [section .rodata]
%%s:    db      %1, 0
    __SECT__
    lea     rdi, [%%s]
    call    ob_s
%endmacro

; plat_date(edi = days since 1970, rsi = 10 bytes): YYYY-MM-DD
plat_date:
    mov     ecx, 1970
.y: mov     r8d, 365                    ; the days of year ecx
    test    ecx, 3
    jnz     .have
    mov     eax, ecx
    xor     edx, edx
    mov     r9d, 100
    div     r9d
    test    edx, edx
    jnz     .leap
    test    eax, 3
    jnz     .have
.leap:
    inc     r8d
.have:
    cmp     edi, r8d
    jb      .month
    sub     edi, r8d
    inc     ecx
    jmp     .y
.month:
    sub     r8d, 365 - 28               ; February's
    mov     r10d, ecx
    xor     ecx, ecx                    ; month - 1
.m: mov     eax, 30                     ; 30 or 31: 31 at 0, 2, 4, 6, 7, 9, 11
    bt      dword [rel .long], ecx
    adc     eax, 0
    cmp     ecx, 1
    cmove   eax, r8d
    cmp     edi, eax
    jb      .put
    sub     edi, eax
    inc     ecx
    jmp     .m
.put:
    lea     r11d, [rdi + 1]
    lea     r9d, [rcx + 1]
    mov     eax, r10d
    xor     edx, edx
    mov     ecx, 100
    div     ecx
    mov     r8d, edx
    call    .two
    mov     eax, r8d
    call    .two
    mov     byte [rsi], '-'
    inc     rsi
    mov     eax, r9d
    call    .two
    mov     byte [rsi], '-'
    inc     rsi
    mov     eax, r11d
.two:                                   ; eax < 100
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    add     dl, '0'
    mov     [rsi], al
    mov     [rsi + 1], dl
    add     rsi, 2
    ret
align 4
.long:  dd 0xAD5

; rc_effort(edi = thinking is on, 0 or 1) -> rax = the reasoning effort in this model's prompt, its
; name in 8 bytes, 0: it has none (as the server's receipts, server/api.go). Clobbers rcx
rc_effort:
    mov     rcx, [g_engine_info + EI_TMPL]
    mov     rax, 'medium'
    cmp     ecx, 13                     ; gpt-oss
    je      .r
    mov     rax, 'xhigh'
    cmp     ecx, 21                     ; Muse Glimmer
    je      .r
    mov     rax, 'high'
    cmp     ecx, 22                     ; Inkling 2
    je      .r
    cmp     ecx, 18                     ; Qwen4: high, or off
    je      .qwen4
    mov     rcx, [g_engine_info + EI_THINK]
    and     ecx, 8 | 16
    cmp     ecx, 8                      ; Qwen3.8, when it thinks
    jne     .none
    mov     rax, 'xhigh'
    test    edi, edi
    jnz     .r
.none:
    xor     eax, eax
.r: ret
.qwen4:
    test    edi, edi
    jnz     .r
    mov     rax, 'off'
    ret

rc_write:
    push    rbx
    push    r12
    sub     rsp, 40                     ; a digest
    mov     rbx, rdi
    mov     r12, rsi
    mov     rax, [g_ob]
    add     rax, 10                     ; behind "receipt":
    mov     [rsp + 32], rax
    S       '"receipt":{"spec":"replay-receipt/0","model":{"name":'
    mov     rdi, [g_engine_info + EI_NAME]
    call    zjson
    S       ',"sha256":'
    mov     rdi, [g_cfg + CFG_MODEL_SHA]
    call    zjson
%ifdef BM_PAGER
    cmp     qword [g_ple_mem], 0
    je      .one
    S       ',"ple_sha256":'
    mov     rdi, [g_cfg + CFG_PLE_SHA]
    call    zjson
.one:
%endif
    S       '},"engine":{"name":"tie","version":'
    mov     rdi, [g_cfg + CFG_VERSION]
    call    known
    S       ',"commit":'
    mov     rdi, [g_cfg + CFG_COMMIT]
    call    known
    S       {'},"arithmetic":"tie-exact/', TIE_EXACT_VERSION, '","mode":"exact","input":{"sha256":"'}
    lea     rsi, [rbx + RC_INPUT]
    call    ob_hex
    S       '"},"prompt":{"sha256":"'
    lea     rdi, [rbx + RC_PROMPT]
    call    .digest
    S       '","tokens":'
    mov     rdi, [rbx + RC_NPROMPT]
    call    ob_u
    S       '},"settings":{"temperature":'
    mov     edi, [g_gen + GR_TEMP]
    call    .f32
    S       ',"top_p":'
    mov     edi, [g_gen + GR_TOP_P]
    call    .f32
    S       ',"seed":'
    mov     rdi, [g_gen + GR_SEED]      ; signed, as the request gives it
    test    rdi, rdi
    jns     .pos
    mov     edi, '-'
    call    ob_c
    mov     rdi, [g_gen + GR_SEED]
    neg     rdi
.pos:
    call    ob_u
    S       ',"max_tokens":'
    mov     rdi, [g_gen + GR_MAX_TOKENS]
    call    ob_u
    S       ',"thinking":'
    lea     rdi, [s_true]
    lea     rax, [s_false]
    test    qword [g_gen + GR_FLAGS], GRF_THINK
    cmovz   rdi, rax
    call    ob_s
    mov     rdi, [g_gen + GR_FLAGS]
    and     edi, GRF_THINK
    call    rc_effort
    test    rax, rax
    jz      .no_effort
    mov     [rsp], rax
    mov     qword [rsp + 8], 0
    S       ',"reasoning_effort":"'
    mov     rdi, rsp
    call    ob_s
    mov     edi, '"'
    call    ob_c
.no_effort:
    mov     edi, [g_gen + GR_DAY]       ; gpt-oss, Muse Glimmer: what the system message says
    test    edi, edi
    jz      .no_day
    mov     rsi, rsp
    call    plat_date
    mov     byte [rsp + 10], 0
    S       ',"prompt_date":"'
    mov     rdi, rsp
    call    ob_s
    mov     edi, '"'
    call    ob_c
.no_day:
    S       ',"context":'
    mov     rdi, [g_engine_info + EI_CTX]
    call    ob_u
    S       ',"kv":'
    mov     rdi, [g_engine_info + EI_EXACT]
    call    zjson
    S       '},"output":{"sha256":"'
    lea     rdi, [rbx + RC_OUTPUT]
    call    .digest
    S       '","tokens":'
    mov     rdi, [rbx + RC_NOUT]
    call    ob_u
    S       ',"finish_reason":"'
    lea     rdi, [s_stop]
    lea     rax, [s_length]
    cmp     qword [g_gen + GR_STOP], GS_STOP
    cmovne  rdi, rax
    call    ob_s
    S       '","text_sha256":"'
    lea     rdi, [rbx + RC_TEXT]
    call    .digest
    S       '"},"created":'
    mov     rdi, r12
    call    ob_u
    mov     edi, '}'
    call    ob_c
    mov     qword [rbx + RC_ON], 0
%ifdef BM_ATTEST
    lea     rdi, [g_rc_sha]             ; the receipt's own sha256, for evidence that names it
    call    sha256_init
    lea     rdi, [g_rc_sha]
    mov     rsi, [rsp + 32]
    mov     rdx, [g_ob]
    sub     rdx, rsi
    call    sha256_update
    lea     rdi, [g_rc_sha]
    mov     rsi, [g_rc_count]
    and     esi, RC_KEPT - 1
    shl     esi, 5
    lea     rax, [g_rc_kept]
    add     rsi, rax
    call    sha256_final
    inc     qword [g_rc_count]
%endif
    add     rsp, 40
    pop     r12
    pop     rbx
    ret
.digest:                                ; (rdi = its hash state)
    lea     rsi, [rsp + 8]
    sub     rsp, 8
    call    sha256_final
    add     rsp, 8
    lea     rsi, [rsp + 8]
    jmp     ob_hex
.f32:                                   ; (edi = float32 bits)
    mov     rsi, [g_ob]
    sub     rsp, 8
    call    fmt_g32
    add     rsp, 8
    mov     [g_ob], rax
    ret

%ifdef BM_ATTEST
rc_known:
    mov     rcx, [g_rc_count]
    mov     eax, RC_KEPT
    cmp     rcx, rax
    cmova   rcx, rax
    lea     rdx, [g_rc_kept]
    movdqu  xmm0, [rdi]
    movdqu  xmm1, [rdi + 16]
    xor     eax, eax
.l: test    rcx, rcx
    jz      .r
    dec     rcx
    movdqa  xmm2, [rdx]
    movdqa  xmm3, [rdx + 16]
    add     rdx, 32
    pcmpeqb xmm2, xmm0
    pcmpeqb xmm3, xmm1
    pand    xmm2, xmm3
    pmovmskb r8d, xmm2
    cmp     r8d, 0xFFFF
    jne     .l
    inc     eax
.r: ret

section .bss
alignb 16
g_rc_kept:      resb RC_KEPT * 32       ; the oldest gives way to the newest
g_rc_count:     resq 1                  ; receipts written since the start
g_rc_sha:       resb SHA_SIZE
section .text
%endif

; known(rdi = string or 0): as a JSON string, "unknown" when absent
known:
    test    rdi, rdi
    jnz     zjson
    lea     rdi, [s_unknown]
zjson:                                  ; zjson(rdi = NUL-terminated string)
    push    rdi
    call    k_strlen
    pop     rdi
    mov     rsi, rax
    jmp     ob_json

; ob_hex(rsi = 32 bytes): 64 hex digits
ob_hex:
    mov     rdi, [g_ob]
    lea     r8, [hexd]
    mov     ecx, 32
.l: movzx   eax, byte [rsi]
    inc     rsi
    mov     edx, eax
    shr     eax, 4
    and     edx, 15
    mov     al, [r8 + rax]
    mov     dl, [r8 + rdx]
    mov     [rdi], al
    mov     [rdi + 1], dl
    add     rdi, 2
    dec     ecx
    jnz     .l
    mov     [g_ob], rdi
    ret

section .rodata
hexd:           db "0123456789abcdef"
s_true:         db "true", 0
s_false:        db "false", 0
s_stop:         db "stop", 0
s_length:       db "length", 0
s_unknown:      db "unknown", 0
s_m_mode:       db "receipts need exact mode: start the image with engine=--exact in LLM.CFG", 0
s_m_model:      db "this image has no checked fingerprint of its model file (model_sha256= and model_crc= in LLM.CFG, and MODEL.CRC)", 0
