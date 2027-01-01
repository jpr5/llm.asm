; ============================================================================
; keep.asm -- kept prompts: whose prompt a chat request brings, and which
; engine slot it gets. aarch64/baremetal/platform/keep.s in x86-64; the engine
; compares the tokens itself, so a slot chosen badly costs time and never an
; answer's bytes.
;
;   keep_owner(rdi = gen_req, rsi = tcb)
;                      its GR_OWNER and GRF_OWNER: a digest of its prompt_cache_key
;                      and, unless that is one that nobody guesses, of the client's
;                      address and of what the request says of its user; or
;                      no GRF_OWNER: nothing is kept for it (prompt_cache=, Cache-Control)
;   keep_slot(rdi = gen_req) -> rax = a free engine slot, or -1
;   keep_ran(rdi = gen_req, rsi = slot)   the slot has it now
;
;   keep_note()        which setting holds, and a line that says so: prompt_cache=
;                      in LLM.CFG, or TIE_PROMPT_CACHE in the user data where that
;                      is stricter (LLM.CFG is measured, the user data isn't);
;                      token: with a token neither address nor user counts
;   keep_models()      the same for GET /v1/models: ,"prompt_cache":".."
;
; One client can have several chats, so a slot is chosen by what
; is in it: the one whose last request's messages are the first of this one,
; then one whose first long message begins the same, then the one that has been
; idle for the longest time, an empty one first.
; ============================================================================

%include "bm.inc"
%if KEPT == 0
%include "keep_none.inc"             ; without the module
%else

%define KEY_OPEN_MIN    32              ; a shorter key can be guessed: the address counts too
%define KEEP_START      1024            ; bytes that a long message is known by
%define KS_OWNER        0               ; a slot's record
%define KS_ALL          32              ; hash of all messages of its last request
%define KS_START        40              ; of the first long one's start, 0: none
%define KS_SEQ          48              ; when that was, 0: never
%define KS_SHIFT        6

global keep_owner, keep_slot, keep_ran, keep_note, keep_models, g_anew, g_keep_mode
extern c_ckey, c_users, g_api_slots, g_slot_job, g_net_key, siphash24, cfg_keep, g_cfg
extern sha256_init, sha256_update, sha256_final, g_st_pack
extern g_md_keep, engine_keeps, kputs, ob_s

section .text

keep_note:
    push    rbx
    push    r12
    sub     rsp, 8
    call    engine_keeps
    test    eax, eax
    jz      .r                          ; g_keep_mode stays 0: nothing is kept, and nothing said
    call    cfg_keep                    ; (cfg_check has seen it: one of the words)
    mov     ebx, eax
    lea     r12, [rel s_by_default]
    cmp     qword [rel g_cfg + CFG_PROMPT_CACHE], 0
    je      .md
    lea     r12, [rel s_by_cfg]
.md:
    mov     rax, [rel g_md_keep]
    test    rax, rax
    jz      .set
    jns     .word
    KPUTS   `kept prompts: TIE_PROMPT_CACHE in the user data is not client, token, key or off: taken as off\n`
    mov     eax, KEEP_OFF               ; (whoever wrote it wanted something else than the default)
.word:
    cmp     eax, ebx
    je      .set
    ja      .stricter
    KPUTS   `kept prompts: TIE_PROMPT_CACHE in the user data is less strict than LLM.CFG: ignored\n`
    jmp     .set
.stricter:
    mov     ebx, eax
    lea     r12, [rel s_by_md]
.set:
    mov     [rel g_keep_mode], rbx
    KPUTS   "kept prompts: "
    call    keep_name
    mov     rdi, rax
    call    kputs
    mov     rdi, r12
    call    kputs
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; keep_name() -> rax = g_keep_mode's word (not 0)
keep_name:
    imul    rax, [rel g_keep_mode], KEEP_NAME
    lea     rcx, [rel keep_names - KEEP_NAME]
    add     rax, rcx
    ret

keep_models:
    sub     rsp, 8
    cmp     qword [rel g_keep_mode], 0
    je      .r
    lea     rdi, [rel s_mode_a]
    call    ob_s
    call    keep_name
    mov     rdi, rax
    call    ob_s
    lea     rdi, [rel s_mode_b]
    call    ob_s
.r: add     rsp, 8
    ret

keep_owner:
    push    rbx
    push    r12
    sub     rsp, 40                     ; the key's length, the address, user's length, safety_identifier's
    mov     rbx, rdi
    mov     r12, rsi
    and     qword [rbx + GR_FLAGS], ~(GRF_OWNER | GRF_KEYED)
    mov     dword [rbx + GR_CACHED], -1
    cmp     qword [rel g_anew], 0
    jne     .r
    mov     rax, [rel g_keep_mode]
    test    eax, eax
    jz      .r
    cmp     eax, KEEP_OFF
    je      .r
    mov     rcx, [rel c_ckey + 8]       ; (as server/keep.go ownerOf)
    test    rcx, rcx
    jnz     .key
    cmp     eax, KEEP_KEY
    je      .r
.key:
    pxor    xmm0, xmm0
    movdqu  [rsp], xmm0
    movdqu  [rsp + 16], xmm0
    mov     [rsp], rcx
    cmp     rcx, KEY_OPEN_MIN           ; nobody guesses it
    jae     .hash
    lea     rsi, [rel g_cfg]
    mov     rsi, [rsi + CFG_TOKEN]
    cmp     eax, KEEP_TOKEN
    je      .by_token
    test    rsi, rsi
    jnz     .names
    cmp     eax, KEEP_KEY               ; (an open image: a short key is anybody's)
    je      .r
.names:
    mov     rdx, [rel c_users + 8]
    mov     [rsp + 16], rdx
    mov     rdx, [rel c_users + 24]
    mov     [rsp + 24], rdx
    jmp     .address
.by_token:
    test    rsi, rsi
    jnz     .hash
.address:
    mov     edx, [r12 + T_PEER_IP]
    mov     [rsp + 8], rdx
.hash:
    lea     rdi, [rel ks_sha]
    call    sha256_init
    lea     rdi, [rel ks_sha]
    mov     rsi, rsp
    mov     edx, 32
    call    sha256_update
    lea     rdi, [rel ks_sha]
    mov     rsi, [rel c_users]
    mov     rdx, [rsp + 16]
    call    sha256_update
    lea     rdi, [rel ks_sha]
    mov     rsi, [rel c_users + 16]
    mov     rdx, [rsp + 24]
    call    sha256_update
    lea     rdi, [rel ks_sha]
    mov     rsi, [rel c_ckey]
    mov     rdx, [rel c_ckey + 8]
    call    sha256_update
    cmp     qword [rel g_st_pack], 0    ; a prompt that was read with one steering is never continued with another
    je      .unsteered
    mov     eax, [rbx + GR_STEER]
    mov     [rsp], eax
    mov     eax, [rbx + GR_STRENGTH]
    mov     [rsp + 4], eax
    lea     rdi, [rel ks_sha]
    mov     rsi, rsp
    mov     edx, 8
    call    sha256_update
.unsteered:
    lea     rdi, [rel ks_sha]
    lea     rsi, [rbx + GR_OWNER]
    call    sha256_final
    or      qword [rbx + GR_FLAGS], GRF_OWNER
    cmp     qword [rel c_ckey + 8], 0
    je      .r
    or      qword [rbx + GR_FLAGS], GRF_KEYED
.r: add     rsp, 40
    pop     r12
    pop     rbx
    ret

; keep_find(rdi = an owner, esi = KS_ALL or KS_START, rdx = the hash there) ->
; rax = a free slot whose last request is so, or -1. Leaf; clobbers rcx, r8, r9.
keep_find:
    lea     r8, [rel g_ks]
    lea     r9, [rel g_slot_job]
    xor     eax, eax
.l: cmp     rax, [rel g_api_slots]
    jae     .no
    cmp     qword [r9 + rax * 8], 0
    jne     .n
    cmp     qword [r8 + KS_SEQ], 0
    je      .n
    cmp     [r8 + rsi], rdx
    jne     .n
%assign i 0
%rep 4
    mov     rcx, [r8 + KS_OWNER + i]
    cmp     rcx, [rdi + i]
    jne     .n
%assign i i + 8
%endrep
    ret
.n: add     r8, 1 << KS_SHIFT
    inc     rax
    jmp     .l
.no:
    mov     rax, -1
    ret

keep_slot:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
    mov     rbx, rdi
    xor     eax, eax
    mov     [rel g_ks_new], rax
    mov     [rel g_ks_new + 8], rax
    ; the one that has been idle for the longest time; none: nothing else to find out
    mov     r15, -1                     ; the slot
    lea     rdx, [rel g_ks]
    lea     rsi, [rel g_slot_job]
    mov     rcx, -1
.idle:
    cmp     rax, [rel g_api_slots]
    jae     .idle_done
    cmp     qword [rsi + rax * 8], 0
    jne     .idle_next
    cmp     [rdx + KS_SEQ], rcx
    jae     .idle_next
    mov     rcx, [rdx + KS_SEQ]
    mov     r15, rax
.idle_next:
    add     rdx, 1 << KS_SHIFT
    inc     rax
    jmp     .idle
.idle_done:
    test    r15, r15
    js      .r
    test    qword [rbx + GR_FLAGS], GRF_OWNER
    jz      .r
    cmp     dword [rbx + GR_KIND], 0
    jne     .r
    mov     r12, [rbx + GR_NMSG]
    mov     r13, [rbx + GR_MSGS]
    xor     ebp, ebp                    ; hash of the messages so far
    xor     r14d, r14d                  ; the first long one's start
    mov     qword [rsp + 40], -1        ; the slot that has them
.msg:
    test    r12, r12
    jz      .all
    lea     rdi, [rel g_net_key]
    mov     rsi, [r13 + MSG_TEXT]
    mov     rdx, [r13 + MSG_LEN]
    call    siphash24
    mov     [rsp + 16], rax
    mov     [rsp], rbp
    mov     rax, [r13 + MSG_ROLE]
    mov     [rsp + 8], rax
    mov     rax, [r13 + MSG_LEN]
    mov     [rsp + 24], rax
    test    r14, r14
    jnz     .known
    cmp     rax, KEEP_START
    jb      .known
    lea     rdi, [rel g_net_key]
    mov     rsi, [r13 + MSG_TEXT]
    mov     edx, KEEP_START
    call    siphash24
    mov     r14, rax
.known:
    lea     rdi, [rel g_net_key]
    mov     rsi, rsp
    mov     edx, 32
    call    siphash24
    mov     rbp, rax
    lea     rdi, [rbx + GR_OWNER]
    mov     esi, KS_ALL
    mov     rdx, rbp
    call    keep_find
    test    rax, rax
    js      .not_here
    mov     [rsp + 40], rax
.not_here:
    add     r13, MSG_SIZE
    dec     r12
    jmp     .msg
.all:
    mov     [rel g_ks_new], rbp
    mov     [rel g_ks_new + 8], r14
    mov     rax, [rsp + 40]
    test    rax, rax
    jns     .take
    test    r14, r14
    jz      .r
    lea     rdi, [rbx + GR_OWNER]
    mov     esi, KS_START
    mov     rdx, r14
    call    keep_find
    test    rax, rax
    js      .r
.take:
    mov     r15, rax
.r: mov     rax, r15
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

keep_ran:
    shl     rsi, KS_SHIFT
    lea     rcx, [rel g_ks]
    add     rcx, rsi
    inc     qword [rel g_ks_seq]
    mov     qword [rcx + KS_SEQ], 0     ; nothing is kept of one without an owner
    test    qword [rdi + GR_FLAGS], GRF_OWNER
    jz      .r
    cmp     dword [rdi + GR_KIND], 0
    jne     .r
%assign i 0
%rep 4
    mov     rax, [rdi + GR_OWNER + i]
    mov     [rcx + KS_OWNER + i], rax
%assign i i + 8
%endrep
    mov     rax, [rel g_ks_new]
    mov     [rcx + KS_ALL], rax
    mov     rax, [rel g_ks_new + 8]
    mov     [rcx + KS_START], rax
    mov     rax, [rel g_ks_seq]
    mov     [rcx + KS_SEQ], rax
.r: ret

section .rodata
keep_names:     db "token", 0, 0, "client", 0, "key", 0, 0, 0, 0, "off", 0, 0, 0, 0 ; KEEP_NAME bytes each
s_by_default:   db ` (the default)\n`, 0
s_by_cfg:       db ` (prompt_cache= in LLM.CFG)\n`, 0
s_by_md:        db ` (TIE_PROMPT_CACHE in the user data)\n`, 0
s_mode_a:       db ',"prompt_cache":"', 0
s_mode_b:       db '"', 0

section .bss
alignb 16
g_ks:       resb MAX_SLOTS << KS_SHIFT
g_ks_seq:   resq 1
g_ks_new:   resq 2                      ; the request that keep_slot looked at: KS_ALL, KS_START
g_keep_mode: resq 1                     ; KEEP_*; 0: not settled, or the engine keeps none

; of the request that is being read (bm.inc)
section request nobits alloc noexec write align=16
alignb 16
ks_sha:     resb SHA_SIZE
g_anew:     resq 1                      ; the request's Cache-Control: read its prompt whole (http.asm)
%endif
