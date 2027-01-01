; ============================================================================
; vec.asm -- the requests that ask for a model's numbers and not for text: a store for each connection, the message of an error, the
; pieces of an engine's frame.  embed.inc has /v1/embeddings and /v1/rerank, decide.asm /v1/decide.
; A port of aarch64/baremetal/platform/vec.s.
; ============================================================================

%define REQ_MACROS
%include "bm.inc"
HAS_MORE

%define VIN_MAX         2048            ; inputs of one request (embeddings), as server/
%define VIN_SZ          24              ; per input: text, length, id count | 1 << 63
%if EMBEDDINGS + DECIDE
%define VIN_CONN        VIN_MAX * VIN_SZ
%else
%define VIN_CONN        256             ; (store_over)
%endif
%define J_VKIND         368
%define SEG_TEXT        2
%define W_MAXPAY        1048576         ; limits of one frame (server/protocol.go)
%define W_MAXMARK       1024
%define SEG_GROUP       4
%define SEG_CAND        5
%assign EM_PART 1
%include "embed.inc"

extern utf8_ok, json_ok
extern k_memset, k_memeq, k_memcpy, k_strlen, js_ws, js_str, js_null, js_bool, js_num, js_skip, js_raw
extern ob_reset, ob_s, ob_c, ob_u, ob_json, http_reply, http_error, gen_error, api_vec_job, engine_start
extern fmt_g32, ob_f64, ob_into, ob_back, exp_exact
extern g_tcbs, g_engine_info, g_ob, g_resp, s_ct_json, s_t_invalid

extern unused_scan, un_twice
section .text
global vec_path
global conn_in, m_reset, m_s, m_n, m_end, vec_fail, vec_fail_job, json_room, model_json ; for decide.asm
global seg_mark, seg_text_open, put_bytes, g_vtcb
extern decide_finalize, st_read, st_rest, st_put, s_st_code, s_st_param

; vec_path(rdi = job) -> rax = its path, for the console line (api.asm job_enter)
vec_path:
    lea     rax, [rel s_path_emb]
    cmp     qword [rdi + J_VKIND], 1
    je      .r
    lea     rax, [rel s_path_rr]
    cmp     qword [rdi + J_VKIND], VK_DECIDE
    jne     .r
    lea     rax, [rel s_path_decide]
.r: ret

; conn_in(rdi = tcb) -> rax = its VIN_CONN bytes of what a request lists (decide.asm: its store)
conn_in:
    mov     rax, rdi
    lea     rcx, [rel g_tcbs]
    sub     rax, rcx
    shr     rax, 7                      ; T_SIZE 128
    imul    rax, rax, VIN_CONN
    lea     rcx, [rel g_vin]
    add     rax, rcx
    ret

; ---- the error message builder ---------------------------------------------
; m_reset; m_s(rdi = string); m_n(rdi = signed number); m_end -> rax.
; Leaves; clobber rax, rcx, rdx, rsi, rdi, r8.
m_reset:
    lea     rax, [rel g_vmsg]
    mov     [rel g_vmsg_p], rax
    ret
m_s:
    mov     rax, [rel g_vmsg_p]
.l: movzx   ecx, byte [rdi]
    test    ecx, ecx
    jz      .e
    mov     [rax], cl
    inc     rax
    inc     rdi
    jmp     .l
.e: mov     [rel g_vmsg_p], rax
    ret
m_n:
    mov     r8, [rel g_vmsg_p]
    mov     rax, rdi
    test    rax, rax
    jns     .p
    mov     byte [r8], '-'
    inc     r8
    neg     rax
.p: sub     rsp, 32
    lea     rsi, [rsp + 32]
    mov     ecx, 10
.d: xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .d
    lea     rdi, [rsp + 32]
.c: cmp     rsi, rdi
    jae     .z
    mov     al, [rsi]
    mov     [r8], al
    inc     rsi
    inc     r8
    jmp     .c
.z: add     rsp, 32
    mov     [rel g_vmsg_p], r8
    ret
m_end:
    mov     rax, [rel g_vmsg_p]
    mov     byte [rax], 0
    lea     rax, [rel g_vmsg]
    ret

%assign EM_PART 2
%include "embed.inc"

; vec_fail(edi = status, rsi = type, rdx = code, rcx = param, r8 = message):
; the error answer ("" or 0 param: null), to the connection of the request
vec_fail:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    push    r8
    test    r15, r15
    jz      .z
    cmp     byte [r15], 0
    jne     .z
    xor     r15d, r15d
.z: mov     rbx, [rel g_vtcb]           ; http_reply sends to rbx's connection
    call    ob_reset
    pop     r8
    mov     edi, r12d
    mov     rsi, r13
    mov     rdx, r14
    mov     rcx, r15
    call    http_error
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%assign EM_PART 3
%include "embed.inc"
; seg_mark(edi = kind): GROUP, CAND or MARK
seg_mark:
    mov     [rbp], edi
    mov     dword [rbp + 4], 0
    add     rbp, 8
    ret
; seg_text_open(edi = length)
seg_text_open:
    mov     dword [rbp], SEG_TEXT
    mov     [rbp + 4], edi
    add     rbp, 8
    ret
; put_bytes(rdi = bytes, rsi = length)
put_bytes:
    mov     rdx, rsi
    mov     rsi, rdi
    mov     rdi, rbp
    add     rbp, rdx
    jmp     k_memcpy
%assign EM_PART 4
%include "embed.inc"

; json_room(rdi = bytes, rsi = length) -> rax = at least the bytes that ob_json
; makes of them (six for a control character and < > &, two for a quote, a
; backslash and each byte of U+2028). Leaf; clobbers rcx, rdx.
json_room:
    mov     eax, 2
    xor     edx, edx
.l: cmp     rdx, rsi
    jae     .r
    movzx   ecx, byte [rdi + rdx]
    inc     rdx
    cmp     ecx, 0x20
    jb      .six
    cmp     ecx, '&'
    je      .six
    cmp     ecx, '<'
    je      .six
    cmp     ecx, '>'
    je      .six
    cmp     ecx, '"'
    je      .two
    cmp     ecx, '\'
    je      .two
    cmp     ecx, 0xE2
    je      .four
    inc     rax
    jmp     .l
.two:
    add     rax, 2
    jmp     .l
.four:
    add     rax, 4
    jmp     .l
.six:
    add     rax, 6
    jmp     .l
.r: ret

; vec_fail_job(edi, rsi, rdx, rcx, r8): the error answer of a job (into its
; answer buffer: no connection needed)
vec_fail_job:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12d, edi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    push    r8
    call    ob_reset
    pop     r8
    mov     edi, r12d
    mov     rsi, r13
    mov     rdx, r14
    mov     rcx, r15
    call    http_error
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; model_json: the served model's name as a JSON string, at g_ob
model_json:
    push    rbx
    mov     rbx, [rel g_engine_info + EI_NAME]
    mov     rdi, rbx
    call    k_strlen
    mov     rsi, rax
    mov     rdi, rbx
    call    ob_json
    pop     rbx
    ret

%assign EM_PART 5
%include "embed.inc"

section .rodata
s_path_emb:     db "/v1/embeddings", 0
s_path_rr:      db "/v1/rerank", 0
s_path_decide:  db "/v1/decide", 0
%assign EM_PART 6
%include "embed.inc"

section .bss
alignb 16
g_vin:          resb TCP_MAX_CONN * VIN_CONN

; of the request that is being read (bm.inc)
section request nobits alloc noexec write align=16
alignb 16
%assign EM_PART 7
%include "embed.inc"
g_vmsg_p:       resq 1
g_vtcb:         resq 1
%assign EM_PART 8
%include "embed.inc"
g_vmsg:         resb 1536               ; (the names of all steering files: steer.asm)

%assign EM_PART 9
%include "embed.inc"
