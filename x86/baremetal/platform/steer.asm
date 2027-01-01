; ============================================================================
; steer.asm -- steering (docs/STEERING.md, docs/BAREMETAL.md "Steering"): steer= in LLM.CFG names a file beside the
; model, which `tie build` made from steering files (server/internal/steer/image.go; shared/steer_rules.inc has its
; layout), and steer_sha256= its fingerprint. The engine gets the list in it, and a request that picks one of its files
; brings a number and strengths, as in the server.
;
;   st_load() -> rax = 0 (also with steering off: steering=0, or none of the three), or the message: nothing is loaded or
;     served then.
;                Before ExitBootServices
;   st_read()    the cursor on the value of "steering", which isn't null -> eax = 0, or 1: malformed
;   st_pick() -> rax = 0, or why this request can't have what it asks for: in g_st_file, g_st_alpha
;   st_rest() -> the same for a route where nobody can choose: the default
;   st_put(rdi = gen_req)   that into the request
;   st_size(rdi = gen_req) -> rax = bytes that st_block will write, 0: it isn't steered
;   st_block(rdi = where, rsi = gen_req) -> rax = behind the block of an engine's frame (WF_STEER)
;   st_receipt(rdi = gen_req), st_models()   their member at g_ob; nothing without steer=. With steering=0 the receipt's is "none"
;   st_proof() -> rax = the text whose SHA-256 the attestation measures, rdx = its length; 0: no steer=
;   st_evidence()   the evidence's member at g_ob, which that text can be made from again
; A port of server/steer.go. aarch64/baremetal/platform/steer.s is the same.
; STEERING=0: what is left without the module.  A request's field is read, as everywhere, and there is nothing to choose; an LLM.CFG that
; wants steering stops the image.
; ============================================================================

%define REQ_MACROS
%include "bm.inc"
%macro KP_NOTE 0-1+
%endmacro
%macro KP_RULE 2
%xdefine %1 %2
%endmacro
%include "steer_rules.inc"

%define S_ASKED         0               ; g_said: "steering" of the request that is being read
%define S_FLAGS         4
%define S_NAME          8
%define S_NAME_LEN      16
%define S_STRENGTH      24
%define SAID_SIZE       32
%define SAID_WRONG      1               ; what a request said: neither a name nor an object of the two
%define SAID_NO_NUMBER  2               ; its strength is something else than a number
%define SAID_STRENGTH   4

extern g_cfg, efi_slurp, sha256_init, sha256_update, sha256_final, k_memeq, k_memset
extern k_strlen, js_ws, js_str, js_null, js_num, js_skip, ob_s, ob_f32
extern m_reset, m_s, m_end

section .text
global st_load, st_read, st_pick, st_rest, st_put, st_size, st_block, st_receipt, st_models, st_proof, st_evidence
global g_st_pack, g_st_taken

; ---- at the start -----------------------------------------------------------
st_load:
    push    rbx
    push    r12
    sub     rsp, 40 + SHA_SIZE + 8
    mov     rdi, [rel g_cfg + CFG_STEER]
    mov     rax, [rel g_cfg + CFG_STEERING]
    test    rax, rax
    jz      .off
    lea     rcx, [rel s_switch]         ; 0 or 1, and nothing behind it
    movzx   edx, word [rax]
    cmp     edx, '0'
    je      .on_purpose
    cmp     edx, '1'
    jne     .no
%if STEERING
    lea     rcx, [rel s_no_file]
    test    rdi, rdi
    jz      .no
    call    efi_slurp
    test    rax, rax
    lea     rcx, [rel s_unread]
    jle     .no
    mov     rbx, rax
    mov     r12, rdx
    lea     rdi, [rsp + 40]             ; its fingerprint is the one in LLM.CFG
    call    sha256_init
    lea     rdi, [rsp + 40]
    mov     rsi, rbx
    mov     rdx, r12
    call    sha256_update
    lea     rdi, [rsp + 40]
    mov     rsi, rsp
    call    sha256_final
    lea     rcx, [rel s_other]
    mov     rdi, [rel g_cfg + CFG_STEER_SHA]
    test    rdi, rdi
    jz      .no
    xor     edx, edx
.hex:
    movzx   eax, byte [rsp + rdx]
    mov     esi, eax
    shr     esi, 4
    call    .digit
    mov     esi, eax
    and     esi, 15
    call    .digit
    inc     edx
    cmp     edx, 32
    jb      .hex
    cmp     byte [rdi], 0
    jne     .no
    mov     rdi, rbx
    mov     rsi, r12
    call    st_whole
    test    eax, eax
    lea     rcx, [rel s_broken]
    jz      .no
    mov     [rel g_st_pack], rbx
    xor     eax, eax
    jmp     .r
%else
    lea     rcx, [rel s_off]
    jmp     .no
%endif
.on_purpose:                            ; steering=0: the file of steer= doesn't steer, and receipts say so
    xor     eax, eax
    test    rdi, rdi
    setnz   byte [rel g_st_off]
    jmp     .r
.off:                                   ; a file, or its fingerprint, and no steering=1: somebody expects steered answers
    lea     rcx, [rel s_off]
    or      rdi, [rel g_cfg + CFG_STEER_SHA]
    jnz     .no
    xor     eax, eax
    jmp     .r
%if STEERING
.digit:                                 ; esi: a hex digit, which has to stand at rdi
    lea     r8d, [rsi + '0']
    lea     r9d, [rsi + 'a' - 10]
    cmp     esi, 10
    cmovae  r8d, r9d
    movzx   r9d, byte [rdi]
    inc     rdi
    cmp     r8d, r9d
    je      .ok
    add     rsp, 8                      ; (never past the end of a short one: its zero byte is no digit)
%endif
.no:
    mov     rax, rcx
.r: add     rsp, 40 + SHA_SIZE + 8
    pop     r12
    pop     rbx
    ret
%if STEERING
.ok:
    ret

; st_whole(rdi = the file, rsi = its bytes) -> eax = 1: everything that it leads to is in it. Leaf
st_whole:
    xor     eax, eax
    cmp     rsi, STEER_PACK + STEER_PACK_FILE
    jb      .r
    lea     rcx, [rel s_magic]
    mov     rdx, [rcx]
    cmp     [rdi], rdx
    jne     .r
    cmp     dword [rdi + 8], 1
    jne     .r
    cmp     byte [rdi + rsi - 1], 0     ; every text ends
    jne     .r
    mov     ecx, [rdi + SK_FILES]
    lea     edx, [rcx - 1]
    cmp     edx, STEER_FILES
    jae     .r
    cmp     [rdi + SK_DEFAULT], ecx
    ja      .r
    mov     rdx, [rdi + SK_LIST]        ; the list: a multiple of 64, and all of it
    test    edx, 63
    jnz     .r
    cmp     rdx, rsi
    jae     .r
    mov     r8, rsi
    sub     r8, rdx
    cmp     [rdi + SK_LIST_LEN], r8
    jae     .r
%assign i 0
%rep 4                                  ; to SK_PROOF
    cmp     [rdi + SK_MODELS + i], rsi
    jae     .r
%assign i i + 8
%endrep
    mov     r9d, ecx
    shl     r9d, 6                      ; STEER_PACK_FILE
    add     r9d, STEER_PACK
    cmp     r9, rsi
    ja      .r
    lea     r8, [rdi + STEER_PACK]
.file:
    mov     r9, rsi                     ; (a name is as long as it says, and its zero byte comes after it)
    sub     r9, [r8 + SR_NAME]
    jbe     .r
    mov     edx, [r8 + SR_NAME_LEN]
    cmp     rdx, r9
    jae     .r
    cmp     [r8 + SR_HEAD], rsi
    jae     .r
    cmp     [r8 + SR_TAIL], rsi
    jae     .r
    cmp     [r8 + SR_LIMIT_TEXT], rsi
    jae     .r
    mov     edx, [r8 + SR_COUNT]
    cmp     edx, 4095
    ja      .r
    shl     edx, 4
    mov     r9, rsi
    sub     r9, rdx
    jb      .r
    cmp     [r8 + SR_SCALES], r9
    ja      .r
    add     r8, STEER_PACK_FILE
    dec     ecx
    jnz     .file
    inc     eax
.r: ret
%endif

; ---- a request --------------------------------------------------------------
st_begin:
    lea     rdi, [rel g_said]
    xor     esi, esi
    mov     edx, SAID_SIZE
    jmp     k_memset

st_read:
    push    r14
    push    r15
    sub     rsp, 8
    call    st_begin                    ; (named twice: the last one counts)
    mov     dword [rel g_said + S_ASKED], 1
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '"'
    je      .name
    cmp     byte [r12], '{'
    je      .object
    or      dword [rel g_said + S_FLAGS], SAID_WRONG
    call    js_skip
    test    eax, eax
    jnz     .bad_json
    jmp     .ok
.name:
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     [rel g_said + S_NAME], rax
    mov     [rel g_said + S_NAME_LEN], rdx
    jmp     .ok
.object:
    inc     r12
    WS
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '}'
    jne     .key
    inc     r12
    jmp     .ok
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
    KEY     "name", .k_name
    KEY     "strength", .k_strength
.wrong:
    or      dword [rel g_said + S_FLAGS], SAID_WRONG
.skip:
    call    js_skip
    test    eax, eax
    jnz     .bad_json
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
.ok:
    xor     eax, eax
.r: add     rsp, 8
    pop     r15
    pop     r14
    ret
.bad_json:
    mov     eax, 1
    jmp     .r
.k_name:
    mov     qword [rel g_said + S_NAME], 0
    call    js_null
    test    eax, eax
    jnz     .next
    cmp     r12, r13
    jae     .bad_json
    cmp     byte [r12], '"'
    jne     .wrong
    call    js_str
    test    rax, rax
    jz      .bad_json
    mov     [rel g_said + S_NAME], rax
    mov     [rel g_said + S_NAME_LEN], rdx
    jmp     .next
.k_strength:
    and     dword [rel g_said + S_FLAGS], ~(SAID_NO_NUMBER | SAID_STRENGTH)
    call    js_null
    test    eax, eax
    jnz     .next
    cmp     r12, r13
    jae     .bad_json
    movzx   eax, byte [r12]
    cmp     eax, '-'
    je      .number
    sub     eax, '0'
    cmp     eax, 9
    jbe     .number
    or      dword [rel g_said + S_FLAGS], SAID_NO_NUMBER
    jmp     .skip
.number:
    call    js_num
    test    edx, edx
    jz      .bad_json
    movsd   [rel g_said + S_STRENGTH], xmm0
    or      dword [rel g_said + S_FLAGS], SAID_STRENGTH
    jmp     .next

st_rest:
    mov     qword [rel g_st_file], 0    ; and g_st_alpha
    cmp     dword [rel g_said + S_ASKED], 0
    je      st_default
    lea     rax, [rel s_rest]
    ret

st_default:                             ; rax = 0; clobbers rcx, rdx
    mov     rcx, [rel g_st_pack]
    test    rcx, rcx
    jz      .r
    mov     edx, [rcx + SK_DEFAULT]
    test    edx, edx
    jz      .r
    mov     [rel g_st_file], edx
    shl     edx, 6                      ; STEER_PACK_FILE
    mov     eax, [rcx + rdx + STEER_PACK - STEER_PACK_FILE + SR_ALPHA]
    mov     [rel g_st_alpha], eax
.r: xor     eax, eax
    ret

st_pick:
    push    rbx
    push    r12
    push    r13
    mov     qword [rel g_st_file], 0
    mov     rbx, [rel g_st_pack]
    cmp     dword [rel g_said + S_ASKED], 0
    je      .default
    lea     rax, [rel s_no_files]
%if STEERING
    test    rbx, rbx
    jz      .r
    lea     rax, [rel s_fixed]
    test    dword [rbx + SK_FLAGS], SKF_FIXED
    jnz     .r
    lea     rax, [rel s_form]
    test    dword [rel g_said + S_FLAGS], SAID_WRONG
    jnz     .r
    cmp     qword [rel g_said + S_NAME], 0
    je      .r
    lea     rax, [rel s_number]
    test    dword [rel g_said + S_FLAGS], SAID_NO_NUMBER
    jnz     .r
    mov     r12, [rel g_said + S_NAME]
    mov     r13, [rel g_said + S_NAME_LEN]
    cmp     r13, 4
    jne     .find
    cmp     dword [r12], 'none'
    jne     .find
    lea     rax, [rel s_none_strength]
    test    dword [rel g_said + S_FLAGS], SAID_STRENGTH
    jnz     .r
    xor     eax, eax
    jmp     .r
%else
    jmp     .r
%endif
.default:
    call    st_default
.r: pop     r13
    pop     r12
    pop     rbx
    ret
%if STEERING
.find:                                  ; r12, r13 the name; from now on r12 = the file, from 1
    push    rbp
    sub     rsp, 8
    mov     rbp, r12
    xor     r12d, r12d
.file:
    cmp     r12d, [rbx + SK_FILES]
    jae     .unknown
    mov     eax, r12d
    shl     eax, 6
    inc     r12d
    lea     rcx, [rbx + rax + STEER_PACK]
    mov     eax, [rcx + SR_NAME_LEN]
    cmp     rax, r13
    jne     .file
    mov     rdi, [rcx + SR_NAME]
    add     rdi, rbx
    mov     rsi, rbp
    mov     rdx, r13
    call    k_memeq
    test    eax, eax
    jz      .file
    mov     r13d, r12d
    shl     r13d, 6
    lea     r13, [rbx + r13 + STEER_PACK - STEER_PACK_FILE]
    mov     eax, [r13 + SR_ALPHA]
    test    dword [rel g_said + S_FLAGS], SAID_STRENGTH
    jz      .have
    movsd   xmm0, [rel g_said + S_STRENGTH]
    movsd   xmm1, [rel d_most]
    ucomisd xmm0, xmm1
    ja      .range
    xorpd   xmm2, xmm2
    subsd   xmm2, xmm1
    ucomisd xmm0, xmm2
    jb      .range
    cvtsd2ss xmm0, xmm0
    movss   xmm1, [r13 + SR_LIMIT]      ; between 0 and the largest one, which can be below 0
    xorps   xmm2, xmm2
    ucomiss xmm1, xmm2
    jb      .minus
    ucomiss xmm0, xmm2
    jb      .range
    ucomiss xmm0, xmm1
    ja      .range
    jmp     .fits
.minus:
    ucomiss xmm0, xmm2
    ja      .range
    ucomiss xmm0, xmm1
    jb      .range
.fits:
    movd    eax, xmm0
    test    eax, 0x7FFFFFFF
    jnz     .have
    xor     eax, eax                    ; 0 has no sign here
.have:
    mov     [rel g_st_file], r12d
    mov     [rel g_st_alpha], eax
    xor     eax, eax
.found:
    add     rsp, 8
    pop     rbp
    jmp     .r
.unknown:
    call    m_reset
    lea     rdi, [rel s_unknown]
    call    m_s
    mov     rdi, [rbx + SK_NAMES]
    add     rdi, rbx
    call    m_s
    lea     rdi, [rel s_and_none]
    call    m_s
    call    m_end
    jmp     .found
.range:
    call    m_reset
    lea     rdi, [rel s_between]
    call    m_s
    mov     rdi, [r13 + SR_LIMIT_TEXT]
    add     rdi, rbx
    call    m_s
    lea     rdi, [rel s_for]
    call    m_s
    mov     rdi, [r13 + SR_NAME]
    add     rdi, rbx
    call    m_s
    call    m_end
    jmp     .found

%endif
st_put:
    mov     eax, [rel g_st_file]
    mov     [rdi + GR_STEER], eax
    mov     eax, [rel g_st_alpha]
    mov     [rdi + GR_STRENGTH], eax
    ret

; ---- for the engine ---------------------------------------------------------
%if STEERING
; the record of a request's file: rdi = gen_req -> rcx, rax = 0: none. Leaf; clobbers rdx
st_record:
    mov     eax, [rdi + GR_STEER]
    test    eax, eax
    jz      .r
    mov     rdx, [rel g_st_pack]
    mov     ecx, eax
    shl     ecx, 6                      ; STEER_PACK_FILE
    lea     rcx, [rdx + rcx + STEER_PACK - STEER_PACK_FILE]
.r: ret

st_size:
    call    st_record
    test    eax, eax
    jz      .r
    mov     eax, [rcx + SR_COUNT]
    lea     eax, [rax * 4 + 8]
.r: ret

st_block:
    mov     r8, rdi
    mov     rdi, rsi
    call    st_record
    mov     r9d, eax                    ; the file
    cvtss2sd xmm1, dword [rdi + GR_STRENGTH]
    movsd   xmm2, [rcx + SR_DIVIDE]
    mov     esi, [rcx + SR_COUNT]
    mov     rcx, [rcx + SR_SCALES]
    add     rcx, rdx
    xor     edx, edx
.one:                                   ; strength x scale x scale, rounded, over what the engine keeps its stream divided by
    cmp     edx, esi
    jae     .end
    movapd  xmm0, xmm1
    mulsd   xmm0, [rcx]
    mulsd   xmm0, [rcx + 8]
    cvtsd2ss xmm0, xmm0
    cvtss2sd xmm0, xmm0
    divsd   xmm0, xmm2
    cvtsd2ss xmm0, xmm0
    movss   [r8], xmm0
    add     rcx, 16
    add     r8, 4
    inc     edx
    jmp     .one
.end:
    mov     [r8], esi
    mov     [r8 + 4], r9d
    lea     rax, [r8 + 8]
    ret

%else
st_size:                                ; no request is steered
    xor     eax, eax
    ret
st_block:
    ud2

%endif
; ---- what the image says ----------------------------------------------------
st_receipt:
    cmp     qword [rel g_st_pack], 0
    jne     .loaded
    cmp     byte [rel g_st_off], 0
    je      .none
    sub     rsp, 8
    lea     rdi, [rel s_member]
    call    ob_s
    lea     rdi, [rel s_said_none]
    call    ob_s
    add     rsp, 8
    ret
%if STEERING
.loaded:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    lea     rdi, [rel s_member]
    call    ob_s
    mov     rdi, rbx
    call    st_record
    test    eax, eax
    jnz     .file
    lea     rdi, [rel s_said_none]
    call    ob_s
    jmp     .list
.file:
    mov     r12, rcx
    mov     rdi, [r12 + SR_HEAD]
    add     rdi, [rel g_st_pack]
    call    ob_s
    mov     edi, [rbx + GR_STRENGTH]
    call    ob_f32
    mov     rdi, [r12 + SR_TAIL]
    add     rdi, [rel g_st_pack]
    call    ob_s
.list:
    mov     rbx, [rel g_st_pack]
    test    dword [rbx + SK_FLAGS], SKF_FIXED
    jnz     .r
    lea     rdi, [rel s_list]
    call    ob_s
    mov     rdi, [rbx + SK_DIGEST]
    add     rdi, rbx
    call    ob_s
    lea     rdi, [rel s_quote]
    call    ob_s
.r: add     rsp, 8
    pop     r12
    pop     rbx
%else
.loaded:
    ud2
%endif
.none:
    ret

%if STEERING
st_models:
    mov     rax, [rel g_st_pack]
    test    rax, rax
    jz      .none
    lea     rdi, [rel s_member]
st_member:                              ; the member rdi and what /v1/models says
    sub     rsp, 8
    call    ob_s
    mov     rdi, [rel g_st_pack]
    add     rdi, [rdi + SK_MODELS]
    call    ob_s
    add     rsp, 8
st_models.none:
    ret

st_evidence:
    mov     rax, [rel g_st_pack]
    test    rax, rax
    jz      st_models.none
    lea     rdi, [rel s_member]
    lea     rcx, [rel s_files]
    test    dword [rax + SK_FLAGS], SKF_FIXED
    cmovz   rdi, rcx
    jmp     st_member

st_proof:
    push    rbx
    mov     rbx, [rel g_st_pack]
    test    rbx, rbx
    jz      .r
    add     rbx, [rbx + SK_PROOF]
    mov     rdi, rbx
    call    k_strlen
    mov     rdx, rax
.r: mov     rax, rbx
    pop     rbx
    ret

%else
st_models:
st_evidence:
    ret
st_proof:
    xor     eax, eax
    ret

%endif
section .rodata
align 8
%if STEERING
d_most:         dq 100.0
s_magic:        db "TIESTPAK"
s_off:          db "error: steer= in LLM.CFG, and steering=1 is missing: with steering=0 nothing is steered", 10, 0
s_no_file:      db "error: steering=1 in LLM.CFG, and nothing says with which file: steer= names one", 10, 0
%else
s_off:          db "error: LLM.CFG has steering=1 or a steering file, and this image was built without steering: tie build --steering makes one that has the module", 10, 0
%endif
s_switch:       db "error: steering= in LLM.CFG: 0 or 1", 10, 0
%if STEERING
s_unread:       db "error: steer= in LLM.CFG: the file isn't there or can't be read", 10, 0
s_other:        db "error: steer= in LLM.CFG: the file isn't the one that steer_sha256= names", 10, 0
s_broken:       db "error: steer= in LLM.CFG: not a file that tie build makes from steering files", 10, 0
%endif
s_no_files:     db "this server has no steering files to choose from", 0
%if STEERING
s_fixed:        db "one steering file steers every request to this server, and a request can't change that", 0
s_form:         db `steering must be a name, or {"name": "...", "strength": 0.5}`, 0
s_number:       db "steering.strength must be a number", 0
s_none_strength: db `steering "none" has no strength`, 0
%endif
s_rest:         db "steering can be chosen in /v1/chat/completions and /v1/decide alone", 0
%if STEERING
s_unknown:      db "no steering file has this name: there are ", 0
s_and_none:     db ", and none", 0
s_between:      db "steering.strength must be between 0 and ", 0
s_for:          db " for ", 0
%endif
s_member:       db `,"steering":`, 0
%if STEERING
s_files:        db `,"steering_files":`, 0
%endif
s_said_none:    db `"none"`, 0
%if STEERING
s_list:         db `,"steering_list":"`, 0
s_quote:        db '"', 0
%endif

section .bss
alignb 8
g_st_pack:      resq 1                  ; steer='s file, or 0
g_st_taken:     resq 1                  ; 1: the engine has said that it steers by the list
g_st_off:       resq 1                  ; 1: steer= names a file, and steering=0

; of the request that is being read (bm.inc)
section request nobits alloc noexec write align=16
alignb 16
g_said:         resb SAID_SIZE          ; "steering" of the request that is being read
g_st_file:      resd 1                  ; what it gets: a file, from 1, 0: none
g_st_alpha:     resd 1                  ; and its strength
