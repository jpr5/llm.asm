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
;   rc_write(rdi = rc, rsi = created)   "receipt":{...} at g_ob, of the request
;                                       in g_gen
;
; The model's fingerprint is not worked out here: the image's LLM.CFG has it
; (model_sha256=) with the CRC of the model check file it was made with
; (model_crc=), and it counts only if that check file is the one on the volume
; and the model passed it at this start (verify.asm).
; ============================================================================

%include "bm.inc"

extern k_streq, k_strlen, ob_s, ob_u, ob_c, ob_json, fmt_g32
extern sha256_init, sha256_update, sha256_final
extern g_cfg, g_ob, g_gen, g_engine_info, g_vf_state, g_vf_check

section .text
global rc_unavailable, rc_begin, rc_prompt, rc_token, rc_write

rc_unavailable:
    lea     rax, [s_m_mode]
    cmp     qword [g_engine_info + EI_EXACT], 0
    je      .r
    cmp     qword [g_vf_state], VF_ON   ; checked, and passed
    jne     .no
    mov     rdi, [g_cfg + CFG_MODEL_SHA]
    test    rdi, rdi
    jz      .no
    sub     rsp, 24
    call    k_strlen
    cmp     rax, 64
    jne     .no24
    mov     rsi, [g_cfg + CFG_MODEL_CRC]
    test    rsi, rsi
    jz      .no24
    mov     eax, [g_vf_check]           ; the check file's own CRC, 8 hex digits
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
    add     rsp, 24
    xor     eax, eax
.r: ret
.no24:
    add     rsp, 24
.no:
    lea     rax, [s_m_model]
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

; S "text": a literal at g_ob
%macro  S 1
    [section .rodata]
%%s:    db      %1, 0
    __SECT__
    lea     rdi, [%%s]
    call    ob_s
%endmacro

rc_write:
    push    rbx
    push    r12
    sub     rsp, 40                     ; a digest
    mov     rbx, rdi
    mov     r12, rsi
    S       '"receipt":{"spec":"replay-receipt/0","model":{"name":'
    mov     rdi, [g_engine_info + EI_NAME]
    call    zjson
    S       ',"sha256":'
    mov     rdi, [g_cfg + CFG_MODEL_SHA]
    call    zjson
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
    S       '"},"created":'
    mov     rdi, r12
    call    ob_u
    mov     edi, '}'
    call    ob_c
    mov     qword [rbx + RC_ON], 0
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
s_m_mode:       db "receipts need exact mode on the CPU engine: start the image with engine=--exact in LLM.CFG", 0
s_m_model:      db "this image has no checked fingerprint of its model file (model_sha256= and model_crc= in LLM.CFG, and MODEL.CRC)", 0
