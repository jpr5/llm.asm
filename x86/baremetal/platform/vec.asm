; ============================================================================
; vec.asm -- POST /v1/embeddings and POST /v1/rerank, the same requests and
; the same answers as the Go front end (server/embeddings.go,
; server/rerank.go). A port of aarch64/baremetal/platform/vec.s, which says
; what each part does; the bytes of the answers are the same.
; r12 = JSON cursor and r13 = end of the body while a request is read.
; ============================================================================

%include "bm.inc"

%define VIN_MAX         2048            ; inputs of one request (embeddings), as server/
%define DOC_MAX         1024            ; documents of one rerank request
%define VIN_SZ          24              ; per input: text, length, id count | 1 << 63
%define VIN_CONN        VIN_MAX * VIN_SZ
%define W_MAXPAY        1048576         ; limits of one frame (server/protocol.go)
%define W_MAXSEG        4096
%define W_MAXMARK       1024
%define BODY_OFF        4096            ; where an embeddings body starts in J_OUT
%define OUT_LIMIT       4194304 - 4096 - 1024   ; body bytes it may take; behind them its end without the model's name

; the job (api.asm): its kind, then this file's state
%define J_SLOTV         8
%define J_FLAGSV        32
%define J_OUTV          40
%define J_TEXTV         64
%define J_GRV           136
%define J_VKIND         352
%define J_V             360
%if J_GRV + GR_SIZE > J_VKIND
%error "J_GRV"
%endif
%define V_N             0
%define V_NEXT          8
%define V_END           16
%define V_FMT           24
%define V_DIM           32
%define V_HASDIM        40
%define V_TOPN          48
%define V_RETDOC        56
%define V_INSTR         64
%define V_INSTR_LEN     72
%define V_QUERY         80
%define V_QUERY_LEN     88
%define V_NPROMPT       96
%define V_GOT           104
%define V_ERR           112
%define V_BODY          120
%define V_VDIM          128
%define V_ACK           136
%define V_IN            144
%define V_EOS           152
%define V_SIZE          160
%define VE_ENGINE       1
%define VE_DIMS         2
%define VE_BIG          3

%define R_MODEL         0
%define R_MODEL_LEN     8
%define R_EFMT          16
%define R_EFMT_LEN      24
%define R_HAS_EFMT      32
%define R_RAW           40
%define R_RAW_END       48
%define R_HAS_RAW       56
%define R_HAS_QUERY     64
%define R_HAS_INSTR     72
%define R_TOPN          80
%define R_HAS_TOPN      88
%define VRAW_SIZE       96

%define Q3_IM_START     151644
%define Q3_IM_END       151645
%define Q3_THINK_S      151667
%define Q3_THINK_E      151668
%define Q3_YES          9693
%define Q3_NO           2152
%define Q3_VOCAB_MIN    151669

%define SYS_LEN         150
%define PRE_A_LEN       17
%define PRE_B_LEN       10
%define DOC_LEN         12
%define DEF_INSTR_LEN   74
%define RR_PRE_FIXED    12 + 8 + SYS_LEN + 12 + 9 + 12 + 8 + PRE_A_LEN + PRE_B_LEN + 1
%define RR_DOC_FIXED    8 + (8 + DOC_LEN) + 12 + 9 + 12 + 18 + 12 + 10 + 12 + 10 + 2 * (8 + 12)

%define SEG_TOKENS      1
%define SEG_TEXT        2
%define SEG_GROUP       4
%define SEG_CAND        5
%define SEG_MARK        6

extern k_memset, k_memeq, k_memcpy, k_strlen, js_ws, js_str, js_null, js_bool, js_num, js_skip, js_raw
extern ob_reset, ob_s, ob_c, ob_u, ob_json, http_reply, http_error, gen_error, api_vec_job, engine_start
extern fmt_g32, fmt_json64, exp_exact
extern g_tcbs, g_engine_info, g_ob, g_resp, s_ct_json, s_t_invalid

section .text
global api_vec, vec_done, vec_finalize, vec_path

; if the key (r14, length r15) is %1, go to %2
%macro  KEY 2
    [section .rodata]
%%k:    db      %1
%%e:
    __SECT__
    cmp     r15, %%e - %%k
    jne     %%no
    mov     rdi, r14
    lea     rsi, [rel %%k]
    mov     rdx, r15
    call    k_memeq
    test    eax, eax
    jnz     %2
%%no:
%endmacro

; answer 400 (or %4) with code / param / message and leave api_vec
%macro  FAIL 3-4 400
    [section .rodata]
%%c:    db      %1, 0
%%p:    db      %2, 0
%%m:    db      %3, 0
    __SECT__
    mov     edi, %4
    lea     rdx, [rel %%c]
    lea     rcx, [rel %%p]
    lea     r8, [rel %%m]
    jmp     .fail
%endmacro

; append the literal %1 to the message being built
%macro  MS 1
    [section .rodata]
%%t:    db      %1, 0
    __SECT__
    lea     rdi, [rel %%t]
    call    m_s
%endmacro

%macro  WS 0
    call    js_ws
%endmacro

%macro  EXPECT 1
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, %1
    jne     .bad_json
%endmacro

; push / pop of every callee-saved register (6 pushes: rsp stays aligned
; as at the call)
%macro  SAVE 0
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
%endmacro
%macro  RESTORE 0
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
%endmacro

; vec_path(rdi = job) -> rax = its path, for the console line (api.asm job_enter)
vec_path:
    lea     rax, [rel s_path_emb]
    cmp     qword [rdi + J_VKIND], 1
    je      .r
    lea     rax, [rel s_path_rr]
.r: ret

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

; js_int -> rax = value, rdx = 1 if the value is an integer literal; else
; rdx = 0 and the cursor where it was. Clobbers rcx, rsi, r8-r11, xmm0.
js_int:
    push    rbx
    mov     rbx, r12
    call    js_num
    cmp     rdx, 1
    je      .r
    mov     r12, rbx
    xor     edx, edx
.r: pop     rbx
    ret

; count_items: the cursor just past '[' -> rax = the array's items (the
; cursor moved; nothing in the array changed)
count_items:
    push    rbx
    xor     ebx, ebx
    WS
    cmp     byte [r12], ']'
    je      .e
.l: call    js_raw
    inc     rbx
    WS
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    jne     .e
    WS
    jmp     .l
.e: mov     rax, rbx
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; api_vec(rdi = tcb, rsi = body, rdx = length, ecx = 1 embeddings, 2 rerank)
; ----------------------------------------------------------------------------
api_vec:
    SAVE
    sub     rsp, 8
    mov     rbx, rdi
    mov     r12, rsi
    lea     r13, [rsi + rdx]
    mov     ebp, ecx
    mov     [rel g_vtcb], rbx
    lea     rdi, [rel g_vreq]
    xor     esi, esi
    mov     edx, V_SIZE
    call    k_memset
    lea     rdi, [rel g_vraw]
    xor     esi, esi
    mov     edx, VRAW_SIZE
    call    k_memset
    mov     rax, rbx                    ; this connection's input list
    lea     rcx, [rel g_tcbs]
    sub     rax, rcx
    shr     rax, 7                      ; T_SIZE 128
    imul    rax, rax, VIN_CONN
    lea     rcx, [rel g_vin]
    add     rax, rcx
    mov     [rel g_vreq + V_IN], rax
    mov     rax, [rel g_engine_info + EI_VOCAB]
    test    rax, rax                    ; an engine without a vocabulary (echo, the GPU engine): refused
    jz      .not_found
    mov     rax, [rel g_engine_info + EI_EOS]
    mov     [rel g_vreq + V_EOS], rax

    WS
    EXPECT  '{'
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .key
    inc     r12
    jmp     .obj_done
.key:
    WS
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     r14, rax
    mov     r15, rdx
    WS
    EXPECT  ':'
    WS
    call    js_null
    test    eax, eax
    jnz     .next                       ; null: as if absent
    KEY     "model", .k_model
    cmp     ebp, 2
    je      .rkeys
    KEY     "input", .k_raw
    KEY     "encoding_format", .k_efmt
    KEY     "dimensions", .k_dims
    KEY     "user", .k_str
    jmp     .other
.rkeys:
    KEY     "query", .k_query
    KEY     "documents", .k_raw
    KEY     "top_n", .k_topn
    KEY     "return_documents", .k_retdoc
    KEY     "instruction", .k_instr
.other:
    call    js_skip                     ; anything else: passed over
    test    eax, eax
    jnz     .bad_json
    jmp     .next
.k_model:
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     [rel g_vraw + R_MODEL], rax
    mov     [rel g_vraw + R_MODEL_LEN], rdx
    jmp     .next
.k_str:
    call    js_str
    test    rax, rax
    jz      .bad_json
    jmp     .next
.k_raw:                                 ; passed over as it is; read once when checked
    mov     qword [rel g_vraw + R_HAS_RAW], 1
    mov     [rel g_vraw + R_RAW], r12
    call    js_raw
    test    eax, eax
    jnz     .bad_json
    mov     [rel g_vraw + R_RAW_END], r12
    jmp     .next
.k_efmt:
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     [rel g_vraw + R_EFMT], rax
    mov     [rel g_vraw + R_EFMT_LEN], rdx
    mov     qword [rel g_vraw + R_HAS_EFMT], 1
    jmp     .next
.k_dims:
    call    js_int
    test    rdx, rdx
    jz      .bad_json
    mov     [rel g_vreq + V_DIM], rax
    mov     qword [rel g_vreq + V_HASDIM], 1
    jmp     .next
.k_query:
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     [rel g_vreq + V_QUERY], rax
    mov     [rel g_vreq + V_QUERY_LEN], rdx
    mov     qword [rel g_vraw + R_HAS_QUERY], 1
    jmp     .next
.k_instr:
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     [rel g_vreq + V_INSTR], rax
    mov     [rel g_vreq + V_INSTR_LEN], rdx
    mov     qword [rel g_vraw + R_HAS_INSTR], 1
    jmp     .next
.k_topn:
    call    js_int
    test    rdx, rdx
    jz      .bad_json
    mov     [rel g_vraw + R_TOPN], rax
    mov     qword [rel g_vraw + R_HAS_TOPN], 1
    jmp     .next
.k_retdoc:
    call    js_bool
    test    rdx, rdx
    jz      .bad_json
    mov     [rel g_vreq + V_RETDOC], rax
.next:
    WS
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .key
    cmp     eax, '}'
    jne     .bad_json
.obj_done:
    WS
    cmp     r12, r13
    jne     .trailing

    ; ---- checked in server/'s order ----
    mov     r15, [rel g_vraw + R_MODEL_LEN]     ; model: absent, "" or the one served
    test    r15, r15
    jz      .model_ok
    mov     rdi, [rel g_engine_info + EI_NAME]
    call    k_strlen
    cmp     rax, r15
    jne     .no_model
    mov     rdi, [rel g_engine_info + EI_NAME]
    mov     rsi, [rel g_vraw + R_MODEL]
    mov     rdx, r15
    call    k_memeq
    test    eax, eax
    jz      .no_model
.model_ok:
    cmp     ebp, 2
    je      .rerank

    ; ---- embeddings ----
    cmp     qword [rel g_vraw + R_HAS_EFMT], 0
    je      .efmt_ok
    mov     r14, [rel g_vraw + R_EFMT]
    mov     r15, [rel g_vraw + R_EFMT_LEN]
    test    r15, r15
    jz      .efmt_ok                    ; "": float
    KEY     "float", .efmt_ok
    KEY     "base64", .b64
    FAIL    "invalid_value", "encoding_format", "encoding_format must be float or base64"
.b64:
    mov     qword [rel g_vreq + V_FMT], 1
.efmt_ok:
    cmp     qword [rel g_vraw + R_HAS_RAW], 0
    jne     .has_input
    FAIL    "invalid_value", "input", "input is required"
.has_input:
    call    emb_inputs                  ; rax = 0, or the error answered
    test    rax, rax
    jnz     .ret
    jmp     .job

    ; ---- rerank ----
.rerank:
    cmp     qword [rel g_engine_info + EI_TMPL], 0
    jne     .no_vocab
    cmp     qword [rel g_engine_info + EI_VOCAB], Q3_VOCAB_MIN
    jae     .vocab_ok
.no_vocab:
    FAIL    "not_a_reranker", "", "the served model does not have the Qwen3 vocabulary the reranker prompt needs", 404
.vocab_ok:
    cmp     qword [rel g_vraw + R_HAS_QUERY], 0
    je      .no_query
    cmp     qword [rel g_vreq + V_QUERY_LEN], 0
    jne     .query_ok
.no_query:
    FAIL    "invalid_value", "query", "query must be a non-empty UTF-8 string"
.query_ok:
    cmp     qword [rel g_vraw + R_HAS_INSTR], 0
    jne     .instr_given
    lea     rax, [rel s_def_instr]      ; the model card's instruction
    mov     [rel g_vreq + V_INSTR], rax
    mov     qword [rel g_vreq + V_INSTR_LEN], DEF_INSTR_LEN
    jmp     .docs
.instr_given:
    cmp     qword [rel g_vreq + V_INSTR_LEN], 0
    jne     .docs
    FAIL    "invalid_value", "instruction", "instruction must be a non-empty UTF-8 string"
.docs:
    call    rr_docs                     ; rax = 0, or the error answered
    test    rax, rax
    jnz     .ret
    mov     rax, [rel g_vreq + V_N]
    mov     [rel g_vreq + V_TOPN], rax
    cmp     qword [rel g_vraw + R_HAS_TOPN], 0
    je      .fit
    mov     rcx, [rel g_vraw + R_TOPN]
    cmp     rcx, 1
    jge     .topn_ok
    FAIL    "invalid_value", "top_n", "top_n must be at least 1"
.topn_ok:
    cmp     rcx, rax
    cmovg   rcx, rax
    mov     [rel g_vreq + V_TOPN], rcx
.fit:
    call    docs_fit                    ; rax = 0, or the error answered
    test    rax, rax
    jnz     .ret

    ; ---- a job of api.asm; the engine request is this file's frames ----
.job:
    mov     rdi, rbx
    call    api_vec_job                 ; rax = job, or 0: the queue is full
    test    rax, rax
    jnz     .made
    mov     edi, 503
    lea     rsi, [rel s_t_server]
    lea     rdx, [rel s_queue_full]
    xor     ecx, ecx
    lea     r8, [rel s_m_queue_full]
    jmp     .fail_typed
.made:
    mov     r14, rax
    mov     [r14 + J_VKIND], rbp
    lea     rdi, [r14 + J_V]
    lea     rsi, [rel g_vreq]
    mov     edx, V_SIZE
    call    k_memcpy
    mov     eax, GK_POINT
    mov     ecx, GK_SCORE
    cmp     ebp, 2
    cmove   eax, ecx
    mov     [r14 + J_GRV + GR_KIND], eax
    lea     rax, [rel vec_build]
    mov     [r14 + J_GRV + GR_BUILD], rax
    lea     rax, [rel vec_result]
    mov     [r14 + J_GRV + GR_RESULT], rax
    mov     [r14 + J_GRV + GR_CTX], r14
    mov     qword [r14 + J_GRV + GR_EMIT], 0
    jmp     .ret

.trailing:
    FAIL    "invalid_json", "", "unexpected data after the JSON object"
.bad_json:
    FAIL    "invalid_json", "", "invalid JSON body"
.no_model:
    FAIL    "model_not_found", "model", "this server does not serve that model", 404
.not_found:
    FAIL    "not_supported", "", "the served engine does not compute embeddings or rerank scores", 404
.fail:
    lea     rsi, [rel s_t_invalid]      ; edi = status, rdx code, rcx param, r8 message
.fail_typed:
    call    vec_fail
.ret:
    add     rsp, 8
    RESTORE
    ret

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

; fail_msg(rdx = code, rcx = param): 400 with the message built in g_vmsg
fail_msg:
    push    rdx
    push    rcx
    sub     rsp, 8
    call    m_end
    mov     r8, rax
    add     rsp, 8
    pop     rcx
    pop     rdx
    mov     edi, 400
    lea     rsi, [rel s_t_invalid]
    jmp     vec_fail

; m_input(rdi = index): the message so far "input[i]"
m_input:
    push    rbx
    mov     rbx, rdi
    call    m_reset
    MS      "input["
    mov     rdi, rbx
    call    m_n
    MS      "]"
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; emb_inputs -> rax = 0, or 1 with the error answered (vec.s, emb_inputs).
; r14 = write pointer, r15 = inputs, rbx = items, rbp = after '['
; ----------------------------------------------------------------------------
emb_inputs:
    SAVE
    sub     rsp, 8
    mov     r12, [rel g_vraw + R_RAW]
    mov     r13, [rel g_vraw + R_RAW_END]
    mov     r14, [rel g_vreq + V_IN]
    xor     r15d, r15d
    cmp     byte [r12], '"'
    jne     .arr
    call    js_str                      ; a string: one input
    test    rax, rax
    jz      .json
    test    rdx, rdx
    jz      .empty
    call    .put_text
    jmp     .done
.arr:
    cmp     byte [r12], '['
    jne     .shape
    inc     r12
    mov     rbp, r12                    ; after '['
    call    count_items
    mov     rbx, rax
    mov     r12, rbp
    WS
    test    rbx, rbx
    jnz     .first
    call    m_reset
    MS      "input is an empty array"
    jmp     .fail
.first:
    movzx   eax, byte [r12]             ; an integer first: one input of ids
    cmp     eax, '-'
    je      .num
    sub     eax, '0'
    cmp     eax, 9
    ja      .many
.num:
    mov     [rsp], r12
    call    js_int
    mov     r12, [rsp]
    test    rdx, rdx
    jz      .many                       ; not an integer: as an element
    lea     r12, [rbp - 1]
    xor     edi, edi
    call    ids_scan                    ; rax = count, -1 not integers, -2 an id out of range
    cmp     rax, -2
    je      .fail
    test    rax, rax
    jns     .one
    call    m_reset
    MS      "input mixes token ids with other values"
    jmp     .fail
.one:
    call    .put_ids
    jmp     .done
.many:                                  ; strings and id arrays, at most 2048
    cmp     rbx, VIN_MAX
    jbe     .loop
    call    m_reset
    MS      "input holds "
    mov     rdi, rbx
    call    m_n
    MS      " items; at most 2048"
    jmp     .fail
.loop:
    cmp     r15, VIN_MAX                ; what was counted is not what is read: malformed
    jae     .json
    WS
    cmp     byte [r12], '"'
    jne     .ids
    call    js_str
    test    rax, rax
    jz      .json
    test    rdx, rdx
    jz      .empty
    call    .put_text
    jmp     .sep
.ids:                                   ; (a list goes on only as it was counted: .loop, VIN_MAX)
    cmp     byte [r12], '['
    jne     .elem
    mov     rdi, r15
    call    ids_scan
    cmp     rax, -2
    je      .fail
    test    rax, rax
    js      .elem
    jz      .empty
    call    .put_ids
.sep:
    WS
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .loop
    cmp     eax, ']'                    ; the list ends where js_raw found its end
    jne     .json
    cmp     r12, r13
    jne     .json
    jmp     .done
.elem:
    mov     rdi, r15
    call    m_input
    MS      " must be a string or an array of token ids"
    jmp     .fail
.empty:
    mov     rdi, r15
    call    m_input
    MS      " is empty"
    jmp     .fail
.json:
    mov     edi, 400
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_invalid_json]
    xor     ecx, ecx
    lea     r8, [rel s_m_badjson]
    call    vec_fail
    mov     eax, 1
    jmp     .ret
.shape:
    call    m_reset
    MS      "input must be a string, an array of strings, an array of token ids or an array of arrays of token ids"
.fail:
    lea     rdx, [rel s_invalid_value]
    lea     rcx, [rel s_input]
    call    fail_msg
    mov     eax, 1
    jmp     .ret
.done:
    mov     [rel g_vreq + V_N], r15
    call    inputs_fit                  ; each input alone fits a frame
.ret:
    add     rsp, 8
    RESTORE
    ret
.put_text:                              ; rax = text, rdx = length
    mov     [r14], rax
    mov     [r14 + 8], rdx
    mov     qword [r14 + 16], 0
    add     r14, VIN_SZ
    inc     r15
    ret
.put_ids:                               ; rax = count; g_ids_text / g_ids_len
    bts     rax, 63
    mov     [r14 + 16], rax
    mov     rax, [rel g_ids_text]
    mov     [r14], rax
    mov     rax, [rel g_ids_len]
    mov     [r14 + 8], rax
    add     r14, VIN_SZ
    inc     r15
    ret

; ids_scan(rdi = input index): the cursor on '[' of a list (vec.s, ids_scan)
; -> rax = count (g_ids_text / g_ids_len: the text between the brackets),
; -1: not all integers, -2: an id out of range (the message built)
ids_scan:
    SAVE
    sub     rsp, 8
    mov     rbp, rdi                    ; index
    inc     r12
    mov     [rel g_ids_text], r12
    xor     r15d, r15d                  ; pass: 0 types, 1 range
    mov     r14, [rel g_engine_info + EI_VOCAB]
.pass:
    mov     r12, [rel g_ids_text]
    xor     ebx, ebx                    ; count
    WS
    movzx   eax, byte [r12]
    cmp     eax, ']'
    je      .end
.l: call    js_int
    test    rdx, rdx
    jz      .notint
    test    r15, r15
    jz      .ok
    test    rax, rax
    js      .range
    cmp     rax, r14
    jae     .range
.ok:
    inc     rbx
    WS
    movzx   eax, byte [r12]
    cmp     eax, ','
    jne     .end
    inc     r12
    WS
    jmp     .l
.end:
    cmp     eax, ']'
    jne     .notint
    test    r15, r15
    jnz     .last
    mov     r15d, 1
    jmp     .pass
.last:
    mov     rax, r12
    sub     rax, [rel g_ids_text]
    mov     [rel g_ids_len], rax
    inc     r12
    mov     rax, rbx
    jmp     .ret
.notint:
    mov     rax, -1
    jmp     .ret
.range:
    mov     r13, rax                    ; (r13 is not needed again: restored)
    mov     rdi, rbp
    call    m_input
    MS      "["
    mov     rdi, rbx
    call    m_n
    MS      "] = "
    mov     rdi, r13
    call    m_n
    MS      " is not a token id (vocabulary "
    mov     rdi, r14
    call    m_n
    MS      ")"
    mov     rax, -2
.ret:
    add     rsp, 8
    pop     r15
    pop     r14
    pop     rcx                         ; r13: the caller's end of body
    mov     r13, rcx
    pop     rcx                         ; r12: ours (the cursor moves on)
    pop     rbp
    pop     rbx
    ret

; emb_size(rdi = entry) -> rax = bytes of its group in a POINT payload
emb_size:
    mov     rax, [rdi + 8]
    mov     rcx, [rdi + 16]
    btr     rcx, 63
    jnc     .t
    lea     rax, [rcx * 4]
.t: add     rax, 8 + 8 + 12 + 8
    ret

; inputs_fit -> rax = 0, or 1 with "input[i] is too long ..." answered
inputs_fit:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, [rel g_vreq + V_IN]
    xor     r12d, r12d
.l: cmp     r12, [rel g_vreq + V_N]
    jae     .ok
    mov     rdi, rbx
    call    emb_size
    add     rax, 16
    cmp     rax, W_MAXPAY
    ja      .long
    add     rbx, VIN_SZ
    inc     r12
    jmp     .l
.long:
    mov     rdi, r12
    call    m_input
    MS      " is too long for one engine request (1048576 bytes)"
    lea     rdx, [rel s_ctx_exceeded]
    lea     rcx, [rel s_input]
    call    fail_msg
    mov     eax, 1
    jmp     .r
.ok:
    xor     eax, eax
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; rr_docs -> rax = 0, or 1 with the error answered (vec.s, rr_docs).
; r14 = write pointer, r15 = documents
; ----------------------------------------------------------------------------
rr_docs:
    SAVE
    sub     rsp, 8
    cmp     qword [rel g_vraw + R_HAS_RAW], 0
    je      .count                      ; absent or null
    mov     r12, [rel g_vraw + R_RAW]
    mov     r13, [rel g_vraw + R_RAW_END]
    cmp     byte [r12], '"'             ; "" is as none; any other string is not a list
    jne     .arr
    lea     rax, [r12 + 2]
    cmp     rax, r13
    je      .count
    jmp     .badjson
.arr:
    cmp     byte [r12], '['
    jne     .badjson
    inc     r12
    mov     rbp, r12
    call    count_items
    test    rax, rax
    jz      .count
    cmp     rax, DOC_MAX
    ja      .count
    mov     r12, rbp
    mov     r14, [rel g_vreq + V_IN]
    xor     r15d, r15d
.l: WS
    movzx   eax, byte [r12]
    cmp     eax, '"'
    jne     .obj
    call    js_str
    test    rax, rax
    jz      .badjson
    jmp     .put
.obj:
    cmp     eax, '{'
    jne     .shape
    call    doc_text                    ; rax = text or 0, rdx = length
    test    rax, rax
    jnz     .put
    cmp     rdx, -1
    je      .badjson
    jmp     .shape
.put:
    cmp     r15, DOC_MAX                ; what was counted is not what is read: malformed
    jae     .badjson
    test    rdx, rdx
    jz      .empty
    mov     [r14], rax
    mov     [r14 + 8], rdx
    mov     qword [r14 + 16], 0
    add     r14, VIN_SZ
    inc     r15
    WS
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .l
    cmp     eax, ']'                    ; the list ends where js_raw found its end
    jne     .badjson
    cmp     r12, r13
    jne     .badjson
    mov     [rel g_vreq + V_N], r15
    xor     eax, eax
    jmp     .ret
.count:
    call    m_reset
    MS      "documents must hold 1 to 1024 items"
    jmp     .fail
.shape:
    call    m_reset
    MS      "documents["
    mov     rdi, r15
    call    m_n
    MS      '] must be a string or {"text": string}'
    jmp     .fail
.empty:
    call    m_reset
    MS      "documents["
    mov     rdi, r15
    call    m_n
    MS      "] must be a non-empty UTF-8 string"
.fail:
    lea     rdx, [rel s_invalid_value]
    lea     rcx, [rel s_documents]
    call    fail_msg
    mov     eax, 1
    jmp     .ret
.badjson:
    mov     edi, 400
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_invalid_json]
    xor     ecx, ecx
    lea     r8, [rel s_m_badjson]
    call    vec_fail
    mov     eax, 1
.ret:
    add     rsp, 8
    RESTORE
    ret

; doc_text: the cursor on '{' -> rax = the string of its last "text" key (0 if
; none, null, or once one was not a string), rdx = its length; the cursor
; past '}'. rax = 0, rdx = -1: malformed (js_raw, which has passed over it, looks
; at quotes and brackets only). rbx = text (-1: poisoned), rbp = length.
doc_text:
    push    rbx
    push    rbp
    push    r14
    push    r15
    sub     rsp, 8
    xor     ebx, ebx
    xor     ebp, ebp
    inc     r12
    WS
    cmp     byte [r12], '}'
    je      .close
.l: WS
    call    js_str
    test    rax, rax
    jz      .mal
    mov     r14, rax
    mov     r15, rdx
    WS
    cmp     r12, r13
    jae     .mal
    cmp     byte [r12], ':'
    jne     .mal
    inc     r12
    WS
    KEY     "text", .text
    call    js_skip
    test    eax, eax
    jnz     .mal
    jmp     .sep
.text:
    call    js_null
    test    eax, eax
    jz      .str
    cmp     rbx, -1
    je      .sep
    xor     ebx, ebx                    ; "text": null
    jmp     .sep
.str:
    cmp     byte [r12], '"'
    jne     .poison                     ; not a string: the whole object fails
    call    js_str
    test    rax, rax
    jz      .mal
    cmp     rbx, -1
    je      .sep
    mov     rbx, rax
    mov     rbp, rdx
    jmp     .sep
.poison:
    call    js_skip
    test    eax, eax
    jnz     .mal
    mov     rbx, -1
.sep:
    WS
    cmp     r12, r13
    jae     .mal
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, ','
    je      .l
    cmp     eax, '}'
    je      .end
.mal:
    xor     ebx, ebx
    mov     rbp, -1
    jmp     .end
.close:
    inc     r12
.end:
    xor     eax, eax
    cmp     rbx, -1
    cmovne  rax, rbx
    mov     rdx, rbp
    add     rsp, 8
    pop     r15
    pop     r14
    pop     rbp
    pop     rbx
    ret

; rr_prefix_size -> rax = bytes of the shared prefix
rr_prefix_size:
    mov     rax, [rel g_vreq + V_INSTR_LEN]
    add     rax, [rel g_vreq + V_QUERY_LEN]
    add     rax, RR_PRE_FIXED
    ret

; docs_fit -> rax = 0, or 1 with "the query plus documents[i] is too long ..."
docs_fit:
    push    rbx
    push    r12
    sub     rsp, 8
    call    rr_prefix_size
    lea     rbx, [rax + 16]
    xor     r12d, r12d
.l: cmp     r12, [rel g_vreq + V_N]
    jae     .ok
    imul    rax, r12, VIN_SZ
    add     rax, [rel g_vreq + V_IN]
    mov     rax, [rax + 8]
    add     rax, rbx
    add     rax, RR_DOC_FIXED
    cmp     rax, W_MAXPAY
    ja      .long
    inc     r12
    jmp     .l
.long:
    call    m_reset
    MS      "the query plus documents["
    mov     rdi, r12
    call    m_n
    MS      "] is too long for one engine request (1048576 bytes)"
    lea     rdx, [rel s_ctx_exceeded]
    lea     rcx, [rel s_documents]
    call    fail_msg
    mov     eax, 1
    jmp     .r
.ok:
    xor     eax, eax
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; vec_build(rdi = job, rsi = dst, rdx = end) -> rax = end of the payload, 0:
; nothing fits (vec.s, vec_build). rbx = job, r15 = its state, rbp = write
; pointer, r14 = entry, r12 = segments, r13 = marks; [rsp] bytes, [rsp + 8]
; next input, [rsp + 16] payload start
; ----------------------------------------------------------------------------
vec_build:
    SAVE
    sub     rsp, 24
    mov     rbx, rdi
    lea     r15, [rbx + J_V]
    mov     qword [r15 + V_GOT], 0
    mov     qword [r15 + V_ACK], 0
    mov     [rsp + 16], rsi
    lea     rbp, [rsi + 16]
    xor     r12d, r12d
    xor     r13d, r13d
    mov     qword [rsp], 16
    mov     rax, [r15 + V_NEXT]
    mov     [rsp + 8], rax
    cmp     qword [rbx + J_VKIND], 2
    jne     .l
    mov     rax, [r15 + V_INSTR_LEN]
    add     rax, [r15 + V_QUERY_LEN]
    add     rax, RR_PRE_FIXED
    add     [rsp], rax
    mov     r12d, 6
    call    put_prefix
.l: mov     rax, [rsp + 8]
    cmp     rax, [r15 + V_N]
    jae     .stop
    imul    r14, rax, VIN_SZ
    add     r14, [r15 + V_IN]
    cmp     qword [rbx + J_VKIND], 2
    je      .doc
    mov     rdi, r14
    call    emb_size
    mov     ecx, 4                      ; segments, marks of the group
    mov     edx, 2
    jmp     .fits
.doc:
    mov     rax, [r14 + 8]
    add     rax, RR_DOC_FIXED
    mov     ecx, 14
    mov     edx, 3
.fits:
    add     rcx, r12
    add     rdx, r13
    add     rax, [rsp]
    cmp     rdx, W_MAXMARK
    ja      .stop
    cmp     rcx, W_MAXSEG
    ja      .stop
    cmp     rax, W_MAXPAY
    ja      .stop
    mov     r12, rcx
    mov     r13, rdx
    mov     [rsp], rax
    cmp     qword [rbx + J_VKIND], 2
    je      .pdoc
    call    put_emb_group
    jmp     .nx
.pdoc:
    call    put_doc_group
.nx:
    inc     qword [rsp + 8]
    jmp     .l
.stop:
    mov     rax, [rsp + 8]
    cmp     rax, [r15 + V_NEXT]
    je      .none                       ; nothing fits: no frame
    mov     [r15 + V_END], rax
    mov     rcx, [rsp + 16]
    mov     dword [rcx], 0              ; flags
    mov     [rcx + 4], r12d             ; segments
    mov     qword [rcx + 8], 0
    mov     rax, rbp
    jmp     .ret
.none:
    xor     eax, eax
.ret:
    add     rsp, 24
    RESTORE
    ret

; segment writers at rbp (advanced)
; seg_tok(edi = id): a TOKENS segment of one id
seg_tok:
    mov     dword [rbp], SEG_TOKENS
    mov     dword [rbp + 4], 1
    mov     [rbp + 8], edi
    add     rbp, 12
    ret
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
; put_text(rdi = bytes, rsi = length): a whole TEXT segment
put_text:
    push    rdi
    push    rsi
    sub     rsp, 8
    mov     edi, esi
    call    seg_text_open
    add     rsp, 8
    pop     rsi
    pop     rdi
    jmp     put_bytes

; put_emb_group (r14 = entry, r15 = state): GROUP, the text or ids, the
; <|endoftext|> segment, MARK
put_emb_group:
    push    r12
    push    r13
    sub     rsp, 8
    mov     edi, SEG_GROUP
    call    seg_mark
    mov     rdi, [r14]
    mov     rsi, [r14 + 8]
    mov     rax, [r14 + 16]
    btr     rax, 63
    jc      .ids
    call    put_text
    jmp     .eos
.ids:
    mov     dword [rbp], SEG_TOKENS     ; the ids, read again from the JSON
    mov     [rbp + 4], eax
    add     rbp, 8
    mov     r12, rdi
    lea     r13, [rdi + rsi]
.l: call    js_ws
    cmp     r12, r13
    jae     .eos
    cmp     byte [r12], ','
    jne     .n
    inc     r12
    jmp     .l
.n: call    js_num
    mov     [rbp], eax
    add     rbp, 4
    jmp     .l
.eos:
    mov     edi, [r15 + V_EOS]
    call    seg_tok
    mov     edi, SEG_MARK
    call    seg_mark
    add     rsp, 8
    pop     r13
    pop     r12
    ret

; put_prefix (r15 = state): the reranker prompt up to the document
put_prefix:
    sub     rsp, 8
    mov     edi, Q3_IM_START
    call    seg_tok
    lea     rdi, [rel s_sys]
    mov     esi, SYS_LEN
    call    put_text
    mov     edi, Q3_IM_END
    call    seg_tok
    lea     rdi, [rel s_nl]
    mov     esi, 1
    call    put_text
    mov     edi, Q3_IM_START
    call    seg_tok
    mov     rdi, [r15 + V_INSTR_LEN]    ; "user\n<Instruct>: " I "\n<Query>: " Q "\n"
    add     rdi, [r15 + V_QUERY_LEN]
    add     rdi, PRE_A_LEN + PRE_B_LEN + 1
    call    seg_text_open
    lea     rdi, [rel s_pre_a]
    mov     esi, PRE_A_LEN
    call    put_bytes
    mov     rdi, [r15 + V_INSTR]
    mov     rsi, [r15 + V_INSTR_LEN]
    call    put_bytes
    lea     rdi, [rel s_pre_b]
    mov     esi, PRE_B_LEN
    call    put_bytes
    mov     rdi, [r15 + V_QUERY]
    mov     rsi, [r15 + V_QUERY_LEN]
    call    put_bytes
    lea     rdi, [rel s_nl]
    mov     esi, 1
    call    put_bytes
    add     rsp, 8
    ret

; put_doc_group (r14 = entry)
put_doc_group:
    sub     rsp, 8
    mov     edi, SEG_GROUP
    call    seg_mark
    mov     rdi, [r14 + 8]
    add     rdi, DOC_LEN
    call    seg_text_open
    lea     rdi, [rel s_doc]
    mov     esi, DOC_LEN
    call    put_bytes
    mov     rdi, [r14]
    mov     rsi, [r14 + 8]
    call    put_bytes
    mov     edi, Q3_IM_END
    call    seg_tok
    lea     rdi, [rel s_nl]
    mov     esi, 1
    call    put_text
    mov     edi, Q3_IM_START
    call    seg_tok
    lea     rdi, [rel s_asst]
    mov     esi, 10
    call    put_text
    mov     edi, Q3_THINK_S
    call    seg_tok
    lea     rdi, [rel s_nl2]
    mov     esi, 2
    call    put_text
    mov     edi, Q3_THINK_E
    call    seg_tok
    lea     rdi, [rel s_nl2]
    mov     esi, 2
    call    put_text
    mov     edi, SEG_CAND
    call    seg_mark
    mov     edi, Q3_YES
    call    seg_tok
    mov     edi, SEG_CAND
    call    seg_mark
    mov     edi, Q3_NO
    call    seg_tok
    add     rsp, 8
    ret

; ----------------------------------------------------------------------------
; vec_result(rdi = job, esi = frame type, rdx = payload, ecx = length)
; (vec.s, vec_result). rbx = job, r15 = state, r12 = payload, r13 = values
; printed, r14 = write pointer, rbp = value index; [rsp] the borrowed g_ob,
; g_vinv = 1 / the norm
; ----------------------------------------------------------------------------
vec_result:
    SAVE
    sub     rsp, 24
    mov     rbx, rdi
    lea     r15, [rbx + J_V]
    mov     r12, rdx
    cmp     qword [rbx + J_VKIND], 2
    je      .score
    cmp     esi, WT_HIDDEN
    jne     .bad
    cmp     ecx, 16
    jb      .bad
    mov     eax, [r12 + 8]              ; values
    lea     rdx, [rax * 4 + 16]
    cmp     edx, ecx
    jne     .bad
    test    eax, eax
    jz      .bad
    mov     edx, [r12]                  ; group: in order
    cmp     rdx, [r15 + V_GOT]
    jne     .bad
    cmp     dword [r12 + 4], 0          ; mark 0
    jne     .bad
    inc     qword [r15 + V_GOT]
    cmp     qword [r15 + V_ERR], 0
    jne     .ret
    mov     [rsp + 16], rdx             ; group
    cmp     qword [r15 + V_VDIM], 0     ; the first vector: its length, and
    jne     .dimok                      ; dimensions checked against it
    mov     [r15 + V_VDIM], rax
    cmp     qword [r15 + V_HASDIM], 0
    je      .dimok
    mov     rcx, [r15 + V_DIM]
    cmp     rcx, 1
    jl      .dims
    cmp     rcx, rax
    ja      .dims
.dimok:
    mov     r13, rax                    ; values printed: dimensions, or all
    cmp     qword [r15 + V_HASDIM], 0
    je      .room
    mov     r13, [r15 + V_DIM]
    cmp     r13, rax
    ja      .bad
.room:
    mov     rdi, [rel g_engine_info + EI_NAME] ; room for the worst case, and for the
    call    k_strlen                    ; model's name behind the last vector
    mov     rsi, rax
    mov     rdi, [rel g_engine_info + EI_NAME]
    call    json_room
    mov     rcx, r13
    shl     rcx, 4
    lea     rax, [rax + rcx + 128]
    add     rax, [r15 + V_BODY]
    cmp     rax, OUT_LIMIT
    ja      .big
    ; L2 norm of the first r13 values, float64, fused (server/'s embedVector)
    xorpd   xmm0, xmm0
    xor     ecx, ecx
.ss:
    cmp     rcx, r13
    jae     .ssd
    cvtss2sd xmm1, [r12 + 16 + rcx * 4]
    vfmadd231sd xmm0, xmm1, xmm1
    inc     rcx
    jmp     .ss
.ssd:
    xorpd   xmm2, xmm2                  ; ss 0: zeros
    xorpd   xmm1, xmm1
    ucomisd xmm0, xmm1
    je      .inv
    sqrtsd  xmm1, xmm0
    mov     rax, 0x3ff0000000000000
    movq    xmm2, rax
    divsd   xmm2, xmm1                  ; inv = 1 / sqrt(ss)
.inv:
    movsd   [rel g_vinv], xmm2          ; (fmt_g32 clobbers every xmm register)
    ; the answer at J_OUT + BODY_OFF + V_BODY
    mov     rax, [rel g_ob]
    mov     [rsp], rax                  ; g_ob is borrowed: put back at the end
    mov     rax, [rbx + J_OUTV]
    add     rax, BODY_OFF
    add     rax, [r15 + V_BODY]
    mov     [rel g_ob], rax
    cmp     qword [r15 + V_BODY], 0
    jne     .comma
    lea     rdi, [rel s_emb_head]
    call    ob_s
    jmp     .obj
.comma:
    mov     edi, ','
    call    ob_c
.obj:
    lea     rdi, [rel s_emb_obj]
    call    ob_s
    mov     rdi, [r15 + V_NEXT]
    add     rdi, [rsp + 16]
    call    ob_u
    lea     rdi, [rel s_emb_vec]
    call    ob_s
    mov     r14, [rel g_ob]
    xor     ebp, ebp
    cmp     qword [r15 + V_FMT], 0
    jne     .b64
    mov     byte [r14], '['
    inc     r14
.f: cmp     rbp, r13
    jae     .fe
    test    rbp, rbp
    jz      .f1
    mov     byte [r14], ','
    inc     r14
.f1:
    call    .value                      ; xmm0 = the value, normalised (float32)
    movd    edi, xmm0
    mov     rsi, r14
    call    fmt_g32
    mov     r14, rax
    inc     rbp
    jmp     .f
.fe:
    mov     byte [r14], ']'
    inc     r14
    jmp     .close
.b64:                                   ; base64 of the little-endian float32s
    mov     byte [r14], '"'
    inc     r14
    lea     rsi, [rel b64_digits]
    xor     r8d, r8d                    ; bits held
    xor     r9d, r9d                    ; count of bits held
.bv:
    cmp     rbp, r13
    jae     .bend
    call    .value
    movd    r10d, xmm0
    mov     r11d, 4
.bb:
    movzx   eax, r10b                   ; byte by byte, low first
    shr     r10d, 8
    shl     r8, 8
    or      r8, rax
    add     r9, 8
.bo:
    cmp     r9, 6
    jb      .bk
    sub     r9, 6
    mov     rax, r8
    mov     ecx, r9d
    shr     rax, cl
    and     eax, 63
    mov     al, [rsi + rax]
    mov     [r14], al
    inc     r14
    jmp     .bo
.bk:
    mov     ecx, r9d
    mov     rax, 1
    shl     rax, cl
    dec     rax
    and     r8, rax
    dec     r11d
    jnz     .bb
    inc     rbp
    jmp     .bv
.bend:
    test    r9, r9                      ; the rest, padded
    jz      .bq
    mov     ecx, 6
    sub     ecx, r9d
    shl     r8, cl
    and     r8d, 63
    mov     al, [rsi + r8]
    mov     [r14], al
    mov     byte [r14 + 1], '='
    add     r14, 2
    cmp     r9, 2
    jne     .bq
    mov     byte [r14], '='             ; 2 bits held: "=="
    inc     r14
.bq:
    mov     byte [r14], '"'
    inc     r14
.close:
    mov     byte [r14], '}'
    inc     r14
    mov     rax, [rbx + J_OUTV]
    add     rax, BODY_OFF
    sub     r14, rax
    mov     [r15 + V_BODY], r14
    mov     rax, [rsp]
    mov     [rel g_ob], rax
    jmp     .ret
.score:
    cmp     esi, WT_SCORED
    jne     .bad
    cmp     ecx, 24
    jne     .bad
    mov     eax, [r12]                  ; group
    mov     edx, [r12 + 4]              ; candidate
    mov     rcx, [r15 + V_END]
    sub     rcx, [r15 + V_NEXT]
    cmp     rax, rcx
    jae     .bad
    cmp     edx, 1
    ja      .bad
    add     rax, [r15 + V_NEXT]         ; the document
    shl     rax, 4
    add     rax, [rbx + J_TEXTV]
    mov     rcx, [r12 + 16]
    mov     [rax + rdx * 8], rcx
    inc     qword [r15 + V_GOT]
    jmp     .ret
.dims:
    mov     qword [r15 + V_ERR], VE_DIMS
    jmp     .ret
.big:
    mov     qword [r15 + V_ERR], VE_BIG
    jmp     .ret
.bad:
    mov     qword [r15 + V_ERR], VE_ENGINE
.ret:
    xor     eax, eax
    add     rsp, 24
    RESTORE
    ret
; .value: xmm0 = float32(float64(value rbp) * inv); r12 payload, g_vinv inv
.value:
    cvtss2sd xmm0, [r12 + 16 + rbp * 4]
    mulsd   xmm0, [rel g_vinv]
    cvtsd2ss xmm0, xmm0
    ret

; ----------------------------------------------------------------------------
; vec_done(rdi = job) -> rax = 1: the job runs on; 0: it is over (vec.s)
; ----------------------------------------------------------------------------
vec_done:
    push    rbx
    push    r15
    sub     rsp, 8
    mov     rbx, rdi
    lea     r15, [rbx + J_V]
    cmp     qword [r15 + V_ACK], 0
    jne     .taken
    mov     qword [r15 + V_ACK], 1
    cmp     dword [rbx + J_GRV + GR_STATUS], 0
    jne     .over                       ; refused: the error answer
    mov     eax, WS_POINTED             ; SCORED / POINTED, else the engine
    mov     ecx, WS_SCORED              ; stopped it short
    cmp     qword [rbx + J_VKIND], 2
    cmove   eax, ecx
    cmp     [rbx + J_GRV + GR_WSTOP], eax
    jne     .short
    mov     rax, [r15 + V_END]          ; every result of the frame
    sub     rax, [r15 + V_NEXT]
    cmp     qword [rbx + J_VKIND], 2
    jne     .cnt
    shl     rax, 1                      ; two candidates a document
.cnt:
    cmp     rax, [r15 + V_GOT]
    je      .acc
.short:
    cmp     qword [r15 + V_ERR], 0
    jne     .acc
    mov     qword [r15 + V_ERR], VE_ENGINE
.acc:
    mov     rax, [rbx + J_GRV + GR_NPROMPT]
    add     [r15 + V_NPROMPT], rax
    mov     rax, [r15 + V_END]
    mov     [r15 + V_NEXT], rax
.taken:
    cmp     qword [r15 + V_ERR], 0
    jne     .over
    mov     rax, [r15 + V_NEXT]
    cmp     rax, [r15 + V_N]
    jae     .over
    test    qword [rbx + J_FLAGSV], 4   ; JF_GONE
    jnz     .over
    lea     rdi, [rbx + J_GRV]          ; the next frame in the same slot
    mov     rsi, [rbx + J_SLOTV]
    call    engine_start
    cmp     rax, START_AGAIN
    je      .on                         ; not now: the next look
    test    rax, rax
    jz      .on
    mov     [rbx + J_GRV + GR_STATUS], eax  ; refused at once
    mov     dword [rbx + J_GRV + GR_DONE], 1
.over:
    xor     eax, eax
    jmp     .r
.on:
    mov     eax, 1
.r: add     rsp, 8
    pop     r15
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; vec_finalize(rdi = job): the answer or the error, the job entered (vec.s)
; rbx = job, r15 = state
; ----------------------------------------------------------------------------
vec_finalize:
    SAVE
    sub     rsp, 24
    mov     rbx, rdi
    lea     r15, [rbx + J_V]
    movsxd  rax, dword [rbx + J_GRV + GR_STATUS]
    test    rax, rax
    jz      .ok
    lea     rbp, [rbx + J_GRV]          ; gen_error reads GR_ERRMSG at rbp
    call    gen_error                   ; edi status, rsi type, rdx code, rcx param, r8 message
    cmp     byte [rcx], 'm'             ; "messages" -> input / documents
    jne     .f
    lea     rcx, [rel s_input]
    cmp     qword [rbx + J_VKIND], 2
    jne     .f
    lea     rcx, [rel s_documents]
.f: call    vec_fail_job
    jmp     .ret
.ok:
    mov     rax, [r15 + V_ERR]
    cmp     rax, VE_ENGINE
    jne     .e2
    mov     edi, 500
    lea     rsi, [rel s_t_server]
    lea     rdx, [rel s_engine_error]
    xor     ecx, ecx
    lea     r8, [rel s_m_engine]
    call    vec_fail_job
    jmp     .ret
.e2:
    cmp     rax, VE_DIMS
    jne     .e3
    call    m_reset
    MS      "dimensions must be between 1 and "
    mov     rdi, [r15 + V_VDIM]
    call    m_n
    call    m_end
    mov     r8, rax
    mov     edi, 400
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_invalid_value]
    lea     rcx, [rel s_dimensions]
    call    vec_fail_job
    jmp     .ret
.e3:
    cmp     rax, VE_BIG
    jne     .answer
    mov     edi, 413
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_too_large]
    xor     ecx, ecx
    lea     r8, [rel s_m_too_large]
    call    vec_fail_job
    jmp     .ret
.answer:
    cmp     qword [rbx + J_VKIND], 2
    je      .rerank
    ; ---- embeddings: the vectors are in J_OUT; the tail, then the reply
    mov     r12, [rbx + J_OUTV]
    add     r12, BODY_OFF               ; body start
    mov     rax, [rel g_resp]
    mov     [rsp], rax
    mov     rax, [rel g_ob]
    mov     [rsp + 8], rax
    mov     [rel g_resp], r12
    mov     rax, r12
    add     rax, [r15 + V_BODY]
    mov     [rel g_ob], rax
    lea     rdi, [rel s_emb_tail]
    call    ob_s
    call    model_json
    call    usage_json
    mov     edi, 200
    lea     rsi, [rel s_ct_json]
    xor     edx, edx
    call    http_reply
    mov     rax, [rsp]
    mov     [rel g_resp], rax
    mov     rax, [rsp + 8]
    mov     [rel g_ob], rax
    jmp     .ret
.rerank:
    ; ---- rerank: scores, a stable sort, the first top_n
    mov     r12, [rbx + J_TEXTV]        ; lp pairs, then scores, then the order
    mov     r13, [r15 + V_N]
    mov     r14, r13
    shl     r14, 4
    add     r14, r12                    ; scores (f64)
    lea     rbp, [r14 + r13 * 8]        ; order (u32)
    xor     ecx, ecx
.sc:
    cmp     rcx, r13
    jae     .sort
    mov     [rsp + 16], rcx
    mov     rax, rcx
    shl     rax, 4
    movsd   xmm0, [r12 + rax + 8]       ; no
    subsd   xmm0, [r12 + rax]           ; - yes
    call    exp_exact
    mov     rax, 0x3ff0000000000000
    movq    xmm1, rax
    addsd   xmm0, xmm1
    divsd   xmm1, xmm0
    mov     rcx, [rsp + 16]
    movsd   [r14 + rcx * 8], xmm1
    mov     [rbp + rcx * 4], ecx
    inc     rcx
    jmp     .sc
.sort:                                  ; insertion sort, higher first, stable
    mov     ecx, 1
.s1:
    cmp     rcx, r13
    jae     .out
    mov     r8d, [rbp + rcx * 4]
    movsd   xmm3, [r14 + r8 * 8]
    mov     r9, rcx
.s2:
    test    r9, r9
    jz      .s3
    mov     r10d, [rbp + r9 * 4 - 4]
    movsd   xmm4, [r14 + r10 * 8]
    ucomisd xmm4, xmm3                  ; move on while the one before is lower
    jae     .s3                         ; (or unordered, as fcmp / b.ge)
    mov     [rbp + r9 * 4], r10d
    dec     r9
    jmp     .s2
.s3:
    mov     [rbp + r9 * 4], r8d
    inc     rcx
    jmp     .s1
.out:
    call    ob_reset
    lea     rdi, [rel s_rr_model]
    call    ob_s
    call    model_json
    lea     rdi, [rel s_rr_results]
    call    ob_s
    xor     ecx, ecx
.o1:
    cmp     rcx, [r15 + V_TOPN]
    jae     .oe
    mov     [rsp + 16], rcx
    test    rcx, rcx
    jz      .o2
    mov     edi, ','
    call    ob_c
.o2:
    mov     rcx, [rsp + 16]
    mov     r13d, [rbp + rcx * 4]       ; the document
    lea     rdi, [rel s_rr_index]
    call    ob_s
    mov     rdi, r13
    call    ob_u
    lea     rdi, [rel s_rr_score]
    call    ob_s
    mov     rdi, [r14 + r13 * 8]
    mov     rsi, [rel g_ob]
    call    fmt_json64
    mov     [rel g_ob], rax
    cmp     qword [r15 + V_RETDOC], 0
    je      .o3
    lea     rdi, [rel s_rr_doc]
    call    ob_s
    imul    rax, r13, VIN_SZ
    add     rax, [r15 + V_IN]
    mov     rdi, [rax]
    mov     rsi, [rax + 8]
    call    json_room                   ; as a JSON string it can be six times as long
    add     rax, [rel g_ob]
    sub     rax, [rel g_resp]
    cmp     rax, OUT_LIMIT
    ja      .toobig
    call    ob_json
    mov     edi, '}'
    call    ob_c
.o3:
    mov     edi, '}'
    call    ob_c
    mov     rcx, [rsp + 16]
    inc     rcx
    jmp     .o1
.toobig:
    mov     edi, 413
    lea     rsi, [rel s_t_invalid]
    lea     rdx, [rel s_too_large]
    xor     ecx, ecx
    lea     r8, [rel s_m_too_large]
    call    vec_fail_job
    jmp     .ret
.oe:
    lea     rdi, [rel s_rr_usage]
    call    ob_s
    call    usage_json
    mov     edi, 200
    lea     rsi, [rel s_ct_json]
    xor     edx, edx
    call    http_reply
.ret:
    add     rsp, 24
    RESTORE
    ret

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

; usage_json (r15 = state): {"prompt_tokens":N,"total_tokens":N}}\n
usage_json:
    sub     rsp, 8
    lea     rdi, [rel s_usage_a]
    call    ob_s
    mov     rdi, [r15 + V_NPROMPT]
    call    ob_u
    lea     rdi, [rel s_usage_b]
    call    ob_s
    mov     rdi, [r15 + V_NPROMPT]
    call    ob_u
    lea     rdi, [rel s_usage_c]
    call    ob_s
    add     rsp, 8
    ret

section .rodata
s_path_emb:     db "/v1/embeddings", 0
s_path_rr:      db "/v1/rerank", 0
s_input:        db "input", 0
s_documents:    db "documents", 0
s_dimensions:   db "dimensions", 0
s_invalid_value: db "invalid_value", 0
s_invalid_json: db "invalid_json", 0
s_ctx_exceeded: db "context_length_exceeded", 0
s_engine_error: db "engine_error", 0
s_too_large:    db "answer_too_large", 0
s_t_server:     db "server_error", 0
s_queue_full:   db "queue_full", 0
s_m_queue_full: db "too many requests waiting; retry later", 0
s_m_engine:     db "engine failure", 0
s_m_badjson:    db "invalid JSON body", 0
s_m_too_large:  db "the answer would exceed 4 MiB; send fewer inputs at a time", 0
s_emb_head:     db '{"object":"list","data":[', 0
s_emb_obj:      db '{"object":"embedding","index":', 0
s_emb_vec:      db ',"embedding":', 0
s_emb_tail:     db '],"model":', 0
s_usage_a:      db ',"usage":{"prompt_tokens":', 0
s_usage_b:      db ',"total_tokens":', 0
s_usage_c:      db "}}", 10, 0
s_rr_model:     db '{"model":', 0
s_rr_results:   db ',"object":"list","results":[', 0
s_rr_index:     db '{"index":', 0
s_rr_score:     db ',"relevance_score":', 0
s_rr_doc:       db ',"document":{"text":', 0
s_rr_usage:     db "]", 0
s_sys:          db "system", 10, 'Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".'
s_sys_end:
s_pre_a:        db "user", 10, "<Instruct>: "
s_pre_a_end:
s_pre_b:        db 10, "<Query>: "
s_pre_b_end:
s_doc:          db "<Document>: "
s_doc_end:
s_def_instr:    db "Given a web search query, retrieve relevant passages that answer the query"
s_def_instr_end:
s_nl:           db 10
s_nl2:          db 10, 10
s_asst:         db "assistant", 10
b64_digits:     db "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
; the lengths above, checked: a negative count is an error
    times (s_sys_end - s_sys) - SYS_LEN db 0
    times SYS_LEN - (s_sys_end - s_sys) db 0
    times (s_pre_a_end - s_pre_a) - PRE_A_LEN db 0
    times PRE_A_LEN - (s_pre_a_end - s_pre_a) db 0
    times (s_pre_b_end - s_pre_b) - PRE_B_LEN db 0
    times PRE_B_LEN - (s_pre_b_end - s_pre_b) db 0
    times (s_doc_end - s_doc) - DOC_LEN db 0
    times DOC_LEN - (s_doc_end - s_doc) db 0
    times (s_def_instr_end - s_def_instr) - DEF_INSTR_LEN db 0
    times DEF_INSTR_LEN - (s_def_instr_end - s_def_instr) db 0

section .bss
alignb 16
g_vreq:         resb V_SIZE
g_vraw:         resb VRAW_SIZE
g_vmsg_p:       resq 1
g_vtcb:         resq 1
g_ids_text:     resq 1
g_ids_len:      resq 1
g_vinv:         resq 1
g_vmsg:         resb 512
g_vin:          resb TCP_MAX_CONN * VIN_CONN
