; ============================================================================
; gemma_mtp.inc -- the small model that guesses tokens for a Gemma 4 model
; (docs/USAGE.md, "The model's own guessing layer"), included by transformer.asm.
; aarch64/gemma_mtp.inc is the same.
;
; It comes in a file of its own (--mtp mtp-NAME.gguf, general.architecture
; gemma4-assistant) and has a few layers of its own width d, but no keys and
; values: each of its layers reads those that the big model keeps, a sliding
; one the big model's last sliding layer's, a global one its last global one's.
; For the token to come after token t at position p:
;     x = pre_projection [embedding of t * sqrt(W) | h]      W the big model's width, h its last
;                                                            output (normed), the one that gave t
;     each layer: gemma.inc's, with a query alone, at position p over the keys and values before p
;     x = rmsnorm(x);  scores = own embedding x;  h' = post_projection x
; and the token after that from [the guess | h'], at the same position over the
; same keys and values: it was made to work so.
; (transformers: models/gemma4_assistant, SinglePositionMultiTokenCandidateGenerator)
;
; What it gives is a guess.  Nothing here can change a score of the model's.
; Every matrix is kept in Q8_0, whatever its type in the file.
;
; The entry points are those of every kind of guessing layer (mtp.inc says more):
;   gmm_ready() -> eax  gmm_saw(rdi output, esi token)
;   gmm_room()  gmm_few()  gmm_catch()  gmm_guess(rdi u32 *out, esi i) -> eax how sure  gmm_wipe()
;   gmm_at(rdi position, rsi KV block table)  before gmm_guess: where the newest token will stand, and its request's cache
; and for a start:
;   gmm_is(rdi, rsi: the model's general.architecture, its length) -> eax 1: such a file goes with it
;   gmm_look() -> rax    a file that the gate has seen (parts_mtp.inc): 0: it is this model's, or what is wrong
;   gmm_load() -> rax    after the model: its weights; 0, an error line, or -1: no memory
; ============================================================================
%if GMM_ON
extern gg_row8, gg_frowb, gg_numbers, argmax_f32
global gmm_ready, gmm_saw, gmm_room, gmm_few, gmm_catch, gmm_guess, gmm_wipe, gmm_at
global gmm_bytes, gmm_mem

%macro SM_NOTE 0+
%endmacro
%macro SM_ARCH 2
%if SM_PASS == 1
%strlen sm_n %2
gmm_a_%1: db sm_n, %2
%endif
%endmacro
%macro SM_KEY 2
%if SM_PASS == 1
%strlen sm_n %2
gmm_k_%1: db sm_n, %2
%endif
%endmacro
%macro SM_SAY 2
%if SM_PASS == 1
gmm_r_%1: db %2, 0
%endif
%endmacro
%macro SM_NUM 2
%if SM_PASS == 0
%xdefine %1 %2
%endif
%endmacro
%macro SM_SAME 1
%if SM_PASS == 2
%strlen sm_n %1
    db sm_n, %1
%endif
%endmacro
%macro SM_SIZE 4                        ; most, step, which, the name
%if SM_PASS == 3
%strlen sm_n %1
    dd %4
    db %3, SM_S_%2, sm_n, %1
%endif
%endmacro
%macro SM_TOP 5                         ; the name, values, rows, kind, where
%if SM_PASS == 4
%strlen sm_n %1
    db sm_n, %1, SM_D_%2, SM_D_%3, SM_K_%5, GMMT_%4
%endif
%endmacro
%macro SM_LAY 5
%if SM_PASS == 5
%strlen sm_n %1
    db sm_n, %1, SM_D_%2, SM_D_%3, SM_K_%5, GMML_%4
%endif
%endmacro
%define GMMT_PRE        0               ; gmm_top
%define GMMT_POST       8
%define GMMT_ON         16
%define GMMT_EMB        24
%define GMMT_DIV        32
%define GMML_AN         GM_AN           ; gmm_lt: a layer's entry is one of gemma.inc's (gm_prep reads it)
%define GMML_QN         GM_QN
%define GMML_FN         GM_FN
%define GMML_PA         GM_PA
%define GMML_PF         GM_PF
%define GMML_OS         GM_OS
%define GMML_WQ         GM_WQ
%define GMML_WO         GM_WO
%define GMML_WG         GM_WG
%define GMML_WU         0               ; (behind WG)
%define GMML_WD         GM_WD
%assign SM_PASS 0
%include "gemma_mtp_rules.inc"

section .rodata
%assign SM_PASS 1
%include "gemma_mtp_rules.inc"
gmm_r_none:     db 0
gmm_same:
%assign SM_PASS 2
%include "gemma_mtp_rules.inc"
    db 0
gmm_sizes:
%assign SM_PASS 3
%include "gemma_mtp_rules.inc"
    dd 0
gmm_tops:
%assign SM_PASS 4
%include "gemma_mtp_rules.inc"
    db 0
gmm_lays:
%assign SM_PASS 5
%include "gemma_mtp_rules.inc"
    db 0

section .bss
alignb 16
gmm_write:  resd 1                      ; gmm_walk: 1: the weights are written, 0: looked at
gmm_map:    resq 1                      ; the file, until its weights are there (0: none), and its bytes
gmm_size:   resq 1
gmm_p:      resq 1                      ; gmm_at's
gmm_kv:     resq 1
gmm_num_:                               ; the file's numbers, by SM_S_*
            resd SM_SIZES
alignb 8
gmm_dim:    resq SM_DIMS                ; by SM_D_*
gmm_dim_w   equ gmm_dim + 8 * SM_D_W    ; (tests/gemma_mtp_test.py)
gmm_rows:   resq 1                      ; of its embedding: those that are kept
gmm_bytes:  resq 1                      ; its weights and buffers
gmm_wb:     resq 1                      ; its weights alone
gmm_mem:    resq 1                      ; where they are (0: no small model)
gmm_hs:     resq 1                      ; [MTP_TEXTS][W] the outputs, by slot
gmm_eh:     resq 1                      ; [2 W]
gmm_x:      resq 1                      ; [d]
gmm_xb:     resq 1                      ; [d]
gmm_gu:     resq 1                      ; [2 F]
gmm_lg:     resq 1                      ; [rows]
gmm_ws:     resq 1                      ; gmm_eh .. the end of gmm_lg, bytes
gmm_top:    resq 5                      ; GMMT_*
gmm_tab0:   resq 1                      ; what of g_ctx is put back
gmm_heads0: resq 1
gmm_told:   resd 1                      ; 1: gmm_lt has the big model's layers (GM_KVL)
alignb 8
gmm_lt:     resb SM_LAYERS * GM_LT_SZ
section .text

; ---- a start ----

; gmm_is(rdi = a name, rsi = its length) -> eax = 1: that of the family whose models have such a file.  Leaf
gmm_is:
    xor     eax, eax
    movzx   ecx, byte [rel gmm_a_MODEL]
    cmp     rsi, rcx
    jne     .ret
    lea     rsi, [rel gmm_a_MODEL + 1]
    repe    cmpsb
    sete    al
.ret:
    ret

; gmm_key(rdi = a file that the gate has seen, rsi = its end, rdx = a family, r8 = a key: each its length and its letters)
; -> as mf_key: rax = where FAMILY.KEY's value is, edx its type, or rax = 0
gmm_key:
    push    rdi
    push    rsi
    lea     rdi, [rel mf_name]
    movzx   ecx, byte [rdx]
    lea     rsi, [rdx + 1]
    mov     edx, ecx
    cld
    rep     movsb
    mov     byte [rdi], '.'
    inc     rdi
    movzx   ecx, byte [r8]
    lea     rsi, [r8 + 1]
    lea     edx, [rdx + rcx + 1]
    rep     movsb
    mov     ecx, edx
    lea     rdx, [rel mf_name]
    pop     rsi
    pop     rdi
    jmp     mf_key

; gmm_num(the same, r9 = i) -> eax = its whole number, of a list the i-th; carry: there is none
gmm_num:
    push    r9
    call    gmm_key
    pop     r9
    test    rax, rax
    jz      .no
    cmp     edx, 9
    jne     .one
    mov     edx, [rax]
    cmp     r9, [rax + 4]               ; (all of the list lies in the file: the gate)
    jae     .no
    add     rax, 12
    jmp     .nth
.one:
    xor     r9d, r9d
.nth:
    cmp     edx, 4
    je      .u32
    cmp     edx, 5
    je      .u32
    cmp     edx, 7
    je      .byte
.no:
    stc
    ret
.u32:
    mov     eax, [rax + r9 * 4]
    clc
    ret
.byte:
    movzx   eax, byte [rax + r9]
    clc
    ret

; of the file (r13, its end r14), of the model (r12, [mf_end]): key r8, r9 as gmm_num
gmm_its:
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gmm_a_FILE]
    jmp     gmm_num
gmm_big:
    mov     rdi, r12
    mov     rsi, [rel mf_end]
    lea     rdx, [rel gmm_a_MODEL]
    jmp     gmm_num

; gmm_why(rsi = what is wrong, up to a 0 or a line's end; r8 = a name that belongs to it: its length and its letters) -> rax = both, a line
gmm_why:
    lea     rdi, [rel mf_why]
    cld
.text:
    lodsb
    stosb
    test    al, al
    jz      .name
    cmp     al, 10
    jne     .text
.name:
    dec     rdi
    movzx   ecx, byte [r8]
    lea     rsi, [r8 + 1]
    rep     movsb
    mov     word [rdi], 10
    lea     rax, [rel mf_why]
    ret

; gmm_look(): the file of --mtp against the model: r12 = the model's first file, [mf_end] its end, mf_embd its embedding's dimensions;
; r13 = the file, r14 = its end, g_gate_rec its tensors -> rax = 0, or what is wrong
gmm_look:
    push    rbx
    push    rbp
    push    r15                         ; 3 pushes + ret = 32
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel mf_s_arch]
    mov     ecx, mf_s_arch_n
    call    mf_key
    test    rax, rax
    jz      .arch
    cmp     edx, 8
    jne     .arch
    movzx   ecx, byte [rel gmm_a_FILE]
    cmp     rcx, [rax]
    jne     .arch
    lea     rdi, [rax + 8]
    lea     rsi, [rel gmm_a_FILE + 1]
    cld
    repe    cmpsb
    jne     .arch
    ; its own numbers
    lea     rbx, [rel gmm_sizes]
.size:
    cmp     dword [rbx], 0
    je      .sized
    lea     r8, [rbx + 6]
    xor     r9d, r9d
    call    gmm_its
    lea     r8, [rbx + 6]
    jc      .key
    cmp     eax, [rbx]
    ja      .key
    movzx   ecx, byte [rbx + 4]
    cmp     eax, ecx
    jb      .key
    mov     ebp, eax
    xor     edx, edx
    div     ecx
    test    edx, edx
    jnz     .key
    movzx   ecx, byte [rbx + 5]
    lea     rdx, [rel gmm_num_]
    mov     [rdx + rcx * 4], ebp
    movzx   ecx, byte [rbx + 6]
    lea     rbx, [rbx + rcx + 7]
    jmp     .size
.differs:
    lea     rsi, [rel mf_r_KEY]
    mov     r8, rbx
    jmp     .why
.key:
    lea     rsi, [rel gmm_r_KEY]
.why:
    call    gmm_why
    jmp     .ret
.arch:
    lea     rax, [rel mf_r_ARCH]
    jmp     .ret
.width:
    lea     rsi, [rel gmm_r_WIDTH]
    lea     r8, [rel gmm_r_none]
    jmp     .why
.heads:
    lea     rsi, [rel gmm_r_HEADS]
    lea     r8, [rel gmm_r_none]
    jmp     .why
.sized:
    lea     rdx, [rel gmm_dim]
    mov     qword [rdx + 8 * SM_D_ONE], 1
    mov     eax, [rel gmm_num_ + 4 * SM_S_D]
    mov     [rdx + 8 * SM_D_D], rax
    mov     eax, [rel gmm_num_ + 4 * SM_S_F]
    mov     [rdx + 8 * SM_D_F], rax
    mov     eax, [rel gmm_num_ + 4 * SM_S_HG]
    shr     eax, 1
    mov     [rdx + 8 * SM_D_HG], rax
    mov     rcx, [rel mf_embd + 8]
    mov     [rdx + 8 * SM_D_V], rcx
    mov     eax, SM_FIRST + SM_MARKS
    cmp     rcx, SM_MARK + SM_MARKS
    cmovb   rax, rcx
    mov     [rel gmm_rows], rax
    mov     eax, [rel gmm_num_ + 4 * SM_S_W]
    mov     [rdx + 8 * SM_D_W], rax
    lea     rcx, [rax + rax]
    mov     [rdx + 8 * SM_D_W2], rcx
    cmp     rax, [rel mf_embd]
    jne     .width
    ; what both say
    lea     rbx, [rel gmm_same]
.same:
    cmp     byte [rbx], 0
    je      .same_all
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel gmm_a_FILE]
    mov     r8, rbx
    call    gmm_key
    mov     r15, rax
    mov     ebp, edx
    mov     rdi, r12
    mov     rsi, [rel mf_end]
    lea     rdx, [rel gmm_a_MODEL]
    mov     r8, rbx
    call    gmm_key
    test    rax, rax
    jz      .same_next
    test    r15, r15
    jz      .same_next
    lea     ecx, [rdx - 4]              ; (four bytes each: UINT32, INT32, FLOAT32)
    cmp     ecx, 2
    ja      .differs
    cmp     edx, ebp
    jne     .differs
    mov     eax, [rax]
    cmp     eax, [r15]
    jne     .differs
.same_next:
    movzx   eax, byte [rbx]
    lea     rbx, [rbx + rax + 1]
    jmp     .same
.same_all:
    lea     r8, [rel gmm_k_HEADS]       ; no more heads than the big model has: its buffers
    xor     r9d, r9d
    call    gmm_big
    jc      .heads
    cmp     [rel gmm_num_ + 4 * SM_S_H], eax
    ja      .heads
    ; each layer, and the big model's that it reads
    xor     ebx, ebx
.layer:
    imul    r15d, ebx, GM_LT_SZ
    lea     rax, [rel gmm_lt]
    add     r15, rax
    lea     r8, [rel gmm_k_PATTERN]
    mov     r9d, ebx
    call    gmm_its
    lea     r8, [rel gmm_k_PATTERN]
    jc      .key
    cmp     eax, 1                      ; (carry: 0)
    sbb     eax, eax
    lea     eax, [rax + GMF_SH + GMF_SWA]
    mov     [r15 + GM_FL], rax
    lea     r8, [rel gmm_k_KVS]
    mov     r9d, ebx
    call    gmm_its
    lea     r8, [rel gmm_k_KVS]
    jc      .key
    mov     ebp, eax                    ; its KV heads
    test    eax, eax
    jz      .heads
    mov     eax, [rel gmm_num_ + 4 * SM_S_H]
    xor     edx, edx
    div     ebp
    test    edx, edx
    jnz     .heads
    lea     r8, [rel gmm_k_COUNT]
    xor     r9d, r9d
    call    gmm_big
    jc      .heads
    mov     [r15 + GM_KVL], rax
.kind:
    sub     qword [r15 + GM_KVL], 1
    jc      .heads
    lea     r8, [rel gmm_k_PATTERN]
    mov     r9, [r15 + GM_KVL]
    call    gmm_big
    jc      .heads
    cmp     eax, 1
    sbb     eax, eax
    lea     eax, [rax + GMF_SH + GMF_SWA]
    cmp     [r15 + GM_FL], rax
    jne     .kind
    lea     r8, [rel gmm_k_KVS]
    mov     r9, [r15 + GM_KVL]
    call    gmm_big
    jc      .heads
    cmp     eax, ebp
    jne     .heads
    inc     ebx
    cmp     ebx, [rel gmm_num_ + 4 * SM_S_N]
    jb      .layer
    xor     edi, edi
    call    gmm_walk
.ret:
    pop     r15
    pop     rbp
    pop     rbx
    ret

; gmm_walk(edi = 0: every tensor of the file (r13; g_gate_rec) is there as it has to be, and gmm_wb, gmm_bytes say what it takes;
; 1: its weights go to gmm_mem, gmm_top and gmm_lt say where) -> rax = 0, or what is wrong
; rbx = the entry (its name's length), rbp = the layer, -1: the tensors of none; r12 = the record, r15 = bytes so far
gmm_walk:
    push    rbx
    push    rbp
    push    r12
    push    r14
    push    r15
    sub     rsp, 48                     ; 5 pushes + 48 + ret = 96
    mov     [rel gmm_write], edi
    xor     r15d, r15d
    mov     rbp, -1
    lea     rbx, [rel gmm_tops]
.entry:
    movzx   ecx, byte [rbx]
    test    ecx, ecx
    jz      .next_layer
    lea     rdi, [rel mf_name + 1]      ; [mf_name] = the name's length, for gmm_why
    test    rbp, rbp
    js      .name
    mov     dword [rdi], "blk."
    lea     eax, [rbp + '0']            ; (SM_LAYERS: one digit)
    mov     [rdi + 4], al
    mov     byte [rdi + 5], '.'
    add     rdi, 6
.name:
    lea     rsi, [rbx + 1]
    cld
    rep     movsb
    mov     rbx, rsi                    ; its numbers
    lea     rax, [rel mf_name + 1]
    sub     rdi, rax
    mov     [rel mf_name], dil
    mov     rsi, rdi
    mov     rdi, rax
    call    gate_find
    test    rax, rax
    jz      .bad
    mov     r12, rax
    lea     rdx, [rel gmm_dim]
    movzx   eax, byte [rbx]
    mov     rax, [rdx + rax * 8]        ; K
    movzx   ecx, byte [rbx + 1]
    mov     rcx, [rdx + rcx * 8]        ; rows
    cmp     [r12 + GR_NE], rax
    jne     .bad
    cmp     [r12 + GR_NE + 8], rcx
    jne     .bad
    cmp     dword [r12 + GR_DIMS], 2
    ja      .bad
    mov     [rsp], rax
    mov     [rsp + 8], rcx
    cmp     dword [rel gmm_write], 0
    je      .shape
    mov     eax, [r12 + GR_TYPE]        ; no infinities, no NaN
    mov     rsi, [r12 + GR_AT]
    add     rsi, r13
    mov     rdx, [r12 + GR_BYTES]
    call    gg_numbers
    test    eax, eax
    jnz     .bad
.shape:
    movzx   r14d, byte [rbx + 2]
    cmp     r14d, SM_K_VEC
    je      .vector
    cmp     r14d, SM_K_DIV
    je      .vector
    ; a matrix: rows of codes and scales
    mov     rdi, [rsp]
    mov     esi, [r12 + GR_TYPE]
    call    gg_frowb
    test    rax, rax
    jz      .bad
    mov     [rsp + 16], rax             ; bytes of a row in the file
    mov     rax, [rsp]
    test    al, 31
    jnz     .bad
    mov     rcx, rax
    shr     rcx, 4
    add     rax, rcx
    mov     [rsp + 24], rax             ; and here: 32 codes and their scale, 16 bits
    cmp     r14d, SM_K_TOK
    jne     .all
    mov     rcx, [rel gmm_rows]
    mov     [rsp + 8], rcx
.all:
    cmp     r14d, SM_K_BEH
    je      .behind
    add     r15, 63
    and     r15, -64
.behind:
    mov     rax, r15
    mov     rcx, [rsp + 24]
    imul    rcx, [rsp + 8]
    add     r15, rcx
    cmp     dword [rel gmm_write], 0
    je      .next
    add     rax, [rel gmm_mem]
    mov     [rsp + 32], rax
    cmp     r14d, SM_K_BEH
    je      .placed
    call    .place
.placed:
    mov     qword [rsp + 40], 0
.row:
    mov     rax, [rsp + 40]
    cmp     r14d, SM_K_TOK
    jne     .this
    call    gmm_token
.this:
    imul    rax, [rsp + 16]
    mov     rsi, [r12 + GR_AT]
    add     rsi, r13
    add     rsi, rax
    mov     rdi, [rsp + 32]
    mov     edx, [rsp]
    mov     ecx, [r12 + GR_TYPE]
    call    gg_row8
    mov     rax, [rsp + 24]
    add     [rsp + 32], rax
    inc     qword [rsp + 40]
    mov     rax, [rsp + 40]
    cmp     rax, [rsp + 8]
    jb      .row
    jmp     .next
.vector:
    cmp     dword [r12 + GR_TYPE], 0    ; F32
    jne     .bad
    cmp     dword [rel gmm_write], 0
    je      .room
    mov     rsi, [r12 + GR_AT]
    add     rsi, r13
    mov     rcx, [rsp]
    cmp     r14d, SM_K_DIV
    jne     .copy
    mov     rdi, [rel g_gm_ropeff]      ; the positions' divisors: the big model's
    test    rdi, rdi
    jz      .bad
    repe    cmpsd
    jne     .bad
    jmp     .next
.copy:
    lea     rax, [r15 + 63]
    and     rax, -64
    add     rax, [rel gmm_mem]
    mov     rdi, rax
    rep     movsd
    call    .place
.room:
    mov     rax, [rsp]
    add     r15, 63
    and     r15, -64
    lea     r15, [r15 + rax * 4]
.next:
    add     rbx, 4
    jmp     .entry
.next_layer:
    inc     rbp
    mov     eax, [rel gmm_num_ + 4 * SM_S_N]
    cmp     rbp, rax
    jae     .done
    imul    ecx, ebp, GM_LT_SZ
    lea     rdx, [rel gmm_lt]
    mov     eax, [rel gmm_num_ + 4 * SM_S_HS]
    test    qword [rdx + rcx + GM_FL], GMF_SWA
    cmovz   eax, [rel gmm_num_ + 4 * SM_S_HG]
    lea     rdx, [rel gmm_dim]
    mov     [rdx + 8 * SM_D_HD], rax
    mov     ecx, [rel gmm_num_ + 4 * SM_S_H]
    imul    rax, rcx
    mov     [rdx + 8 * SM_D_Q], rax
    lea     rbx, [rel gmm_lays]
    jmp     .entry
.done:
    add     r15, 63
    and     r15, -64
    mov     [rel gmm_wb], r15
    mov     rax, [rel gmm_dim + 8 * SM_D_W2]    ; and the buffers
    add     rax, [rel gmm_dim + 8 * SM_D_D]
    add     rax, [rel gmm_dim + 8 * SM_D_D]
    add     rax, [rel gmm_dim + 8 * SM_D_F]
    add     rax, [rel gmm_dim + 8 * SM_D_F]
    add     rax, [rel gmm_rows]
    lea     rax, [rax * 4 + 64]
    mov     [rel gmm_ws], rax
    imul    rcx, [rel gmm_dim + 8 * SM_D_W], MTP_TEXTS * 4
    add     rax, rcx
    add     rax, r15
    mov     [rel gmm_bytes], rax
    xor     eax, eax
.ret:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r12
    pop     rbp
    pop     rbx
    ret
.bad:
    lea     rsi, [rel gmm_r_TENSOR]
    lea     r8, [rel mf_name]
    call    gmm_why
    jmp     .ret
.place:                                 ; rax = where this tensor is: into gmm_top or the layer's entry
    movzx   ecx, byte [rbx + 3]
    lea     rdx, [rel gmm_top]
    test    rbp, rbp
    js      .put
    imul    edx, ebp, GM_LT_SZ
    lea     rdi, [rel gmm_lt]
    add     rdx, rdi
.put:
    mov     [rdx + rcx], rax
    ret

; gmm_token(rax = one of the rows that are kept) -> rax = its token.  Leaf; clobbers rcx
gmm_token:
    lea     rcx, [rax + SM_MARK - SM_FIRST]
    cmp     rax, SM_FIRST
    jb      .ret
    cmp     qword [rel gmm_rows], SM_FIRST + SM_MARKS   ; (else the vocabulary's own rows)
    cmove   rax, rcx
.ret:
    ret

; gmm_load(): the big model is loaded: the small one's weights, out of the file that gmm_look has seen -> rax = 0; the error line; -1:
; no memory
gmm_load:
    xor     eax, eax
    cmp     qword [rel gmm_map], 0
    je      .none
    push    rbx
    push    r13
    push    r14                         ; 3 pushes + ret = 32
    mov     r13, [rel gmm_map]
    cmp     dword [rel g_gg_mtpw], 0    ; (nobody guesses)
    je      .drop
    mov     rdi, r13
    mov     rsi, [rel gmm_size]
    xor     edx, edx
    xor     ecx, ecx
    mov     dword [rel g_gate_aside], 1
    call    gate_memory
    mov     dword [rel g_gate_aside], 0
    test    rax, rax
    jnz     .bad
    mov     rdi, [rel gmm_bytes]
    call    sys_mmap_anon
    cmp     rax, -4096
    ja      .mem
    mov     [rel gmm_mem], rax
    add     rax, [rel gmm_wb]
    mov     [rel gmm_eh], rax
    mov     rcx, [rel gmm_dim + 8 * SM_D_W2]
    lea     rax, [rax + rcx * 4]
    mov     [rel gmm_x], rax
    mov     rcx, [rel gmm_dim + 8 * SM_D_D]
    lea     rax, [rax + rcx * 4]
    mov     [rel gmm_xb], rax
    lea     rax, [rax + rcx * 4]
    mov     [rel gmm_gu], rax
    mov     rcx, [rel gmm_dim + 8 * SM_D_F]
    lea     rax, [rax + rcx * 8]
    mov     [rel gmm_lg], rax
    mov     rax, [rel gmm_eh]
    add     rax, [rel gmm_ws]
    mov     [rel gmm_hs], rax
    mov     [rel mtp_h], rax            ; (slot 0's, at hand)
    mov     rcx, [rel gmm_dim + 8 * SM_D_W]
    lea     rdx, [rel mtp_recs + mtp_h - mtp_rec]
    mov     r8d, MTP_TEXTS
.slot:
    mov     [rdx], rax
    lea     rax, [rax + rcx * 4]
    add     rdx, mtp_rec_end - mtp_rec
    dec     r8d
    jnz     .slot
    mov     edi, 1
    call    gmm_walk
    test    rax, rax
    jnz     .bad
.drop:
    mov     rdi, r13
    mov     rsi, [rel gmm_size]
    call    sys_munmap
    mov     qword [rel gmm_map], 0
    xor     eax, eax
    jmp     .ret
.bad:
    mov     rsi, rax
    call    mf_say
    jmp     .ret
.mem:
    mov     rax, -1
.ret:
    pop     r14
    pop     r13
    pop     rbx
.none:
    ret

; ---- a text ----

gmm_ready:
    xor     eax, eax
    cmp     qword [rel gmm_mem], 0
    je      .ret
    inc     eax
    cmp     dword [rel gmm_told], 0
    jne     .ret
    ; whose keys and values each layer reads: what the big model's last layer of its kind reads itself
    mov     dword [rel gmm_told], 1
    lea     rdx, [rel gmm_lt]
    mov     ecx, [rel gmm_num_ + 4 * SM_S_N]
.layer:
    imul    r8, [rdx + GM_KVL], GM_LT_SZ
    add     r8, [rel g_gm_lt]
    mov     r8, [r8 + GM_KVL]
    mov     [rdx + GM_KVL], r8
    add     rdx, GM_LT_SZ
    dec     ecx
    jnz     .layer
.ret:
    ret

gmm_room:                               ; (only the newest output counts: nothing to do in these three)
    ret
gmm_few:
    ret
gmm_catch:
    ret

; Leaf.  Clobbers rax, rcx, rsi, rdi
gmm_saw:
    mov     [rel mtp_t], esi
    mov     qword [rel mtp_wait], 1
    mov     rsi, rdi
    mov     rdi, [rel mtp_h]
    mov     rcx, [rel gmm_dim + 8 * SM_D_W]
    cld
    rep     movsd
    ret

gmm_at:
    mov     [rel gmm_p], rdi
    mov     [rel gmm_kv], rsi
    ret

; what a request left: its newest output and token, the inputs and the scores.  Leaf
gmm_wipe:
    xor     eax, eax
    mov     [rel mtp_wait], rax
    mov     [rel mtp_t], eax
    cld
    mov     rdi, [rel mtp_h]
    mov     rcx, [rel gmm_dim + 8 * SM_D_W]
    rep     stosd
    mov     rdi, [rel gmm_eh]
    mov     rcx, [rel gmm_ws]
    shr     rcx, 2
    rep     stosd
    ret

; gmm_norm(rdi to, rsi from, rdx weight, rcx values): with the model's eps.  rbx = g_ctx
gmm_norm:
    vmovss  xmm0, [rbx + CTX_RMS_EPS]
    jmp     rmsnorm_avx2

gmm_guess:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8                      ; 6 pushes + 8 + ret = 64
    mov     r13, rdi
    mov     r14d, esi
    lea     rbx, [rel g_ctx]
    mov     qword [rel mtp_wait], 0
    mov     rax, [rbx + CTX_N_HEADS]
    mov     [rel gmm_heads0], rax
    mov     rax, [rbx + CTX_KV_TABLE]
    mov     [rel gmm_tab0], rax
    mov     rax, [rel gmm_kv]
    mov     [rbx + CTX_KV_TABLE], rax
    call    gm_tab_fill
    GM_SAVE
    mov     eax, [rel gmm_num_ + 4 * SM_S_H]
    mov     [rbx + CTX_N_HEADS], rax
    mov     rax, [rel gm_q]
    mov     [rbx + CTX_BUF_Q], rax
    mov     rax, [rel gm_att]
    mov     [rbx + CTX_BUF_ATT_OUT], rax
    mov     rax, [rel gm_scr]
    mov     [rbx + CTX_BUF_ATT_SCR], rax
%if Q4_ON
    xor     edi, edi                    ; every matrix Q8_0
    call    matmul_set_wq4
%endif
    ; one position for all of the guesses
    mov     rdi, [rel gm_save + 8 * GMS_COS]
    mov     rsi, [rel gm_save + 8 * GMS_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rel gm_save + 8 * GMS_HD]
    shr     rcx, 1
    mov     r8, [rel gmm_p]
    call    compute_rope_cs
    mov     rdi, [rel gm_cos]
    mov     rsi, [rel gm_sin]
    mov     rdx, [rel gm_inv]
    mov     rcx, [rel g_gm_hdg]
    shr     rcx, 1
    mov     r8, [rel gmm_p]
    call    compute_rope_cs
    test    r14d, r14d
    jnz     .next
    mov     rsi, [rel mtp_h]            ; the model's output is the input's second half
    mov     rdi, [rel gmm_eh]
    mov     rcx, [rbx + CTX_DIM]
    lea     rdi, [rdi + rcx * 4]
    cld
    rep     movsd
    mov     edi, [rel mtp_t]
    jmp     .token
.next:                                  ; from the guess before: gmm_x is as that left it
    mov     rdi, [rel gmm_top + GMMT_POST]
    mov     rsi, [rel gmm_x]
    mov     rcx, [rbx + CTX_DIM]
    mov     rdx, [rel gmm_eh]
    lea     rdx, [rdx + rcx * 4]
    mov     r8, [rel gmm_dim + 8 * SM_D_D]
    call    tp_matmul_q8_0
    mov     edi, [r13 + r14 * 4 - 4]
.token:                                 ; edi = the newest token
    mov     rsi, [rel gmm_eh]
    call    gm_emb_row
    mov     rdi, [rel gmm_eh]
    call    gm_emb_in
    mov     rdi, [rel gmm_top + GMMT_PRE]
    mov     rsi, [rel gmm_eh]
    mov     rdx, [rel gmm_x]
    mov     rcx, [rel gmm_dim + 8 * SM_D_D]
    mov     r8, [rel gmm_dim + 8 * SM_D_W2]
    call    tp_matmul_q8_0
    lea     r12, [rel gmm_lt]
    mov     ebp, [rel gmm_num_ + 4 * SM_S_N]
.layer:
    call    gmm_layer
    add     r12, GM_LT_SZ
    dec     ebp
    jnz     .layer
    mov     rdi, [rel gmm_x]
    mov     rsi, rdi
    mov     rdx, [rel gmm_top + GMMT_ON]
    mov     rcx, [rel gmm_dim + 8 * SM_D_D]
    call    gmm_norm
    mov     rdi, [rel gmm_top + GMMT_EMB]
    mov     rsi, [rel gmm_x]
    mov     rdx, [rel gmm_lg]
    mov     rcx, [rel gmm_rows]
    mov     r8, [rel gmm_dim + 8 * SM_D_D]
    call    tp_matmul_q8_0
    mov     rdi, [rel gmm_lg]
    mov     rsi, [rel gmm_rows]
    call    argmax_f32
    mov     r15, rax
    call    gmm_token
    mov     [r13 + r14 * 4], eax
    mov     rdi, [rel gmm_lg]
    mov     rsi, [rel gmm_rows]
    mov     edx, r15d
    call    mtp_sure
    mov     r15d, eax
    GM_RESTORE
    mov     rax, [rel gmm_heads0]
    mov     [rbx + CTX_N_HEADS], rax
    mov     rax, [rel gmm_tab0]
    mov     [rbx + CTX_KV_TABLE], rax
    mov     eax, r15d
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; gmm_layer(r12 = its entry): gmm_x through one layer (gemma_forward's, with a query alone).  rbx = g_ctx
gmm_layer:
    sub     rsp, 8
    mov     rsi, [rel gm_save + 8 * GMS_HB]     ; its shape into g_ctx, as gemma_forward does
    test    qword [r12 + GM_FL], GMF_SWA
    jz      .global
    mov     rax, [rel gm_save + 8 * GMS_HD]
    mov     rcx, [rel gm_save + 8 * GMS_KV]
    mov     r9, [rel gm_save + 8 * GMS_TAB]
    mov     rdi, [rel gm_save + 8 * GMS_COS]
    mov     r8, [rel gm_save + 8 * GMS_SIN]
    jmp     .shape
.global:
    mov     rax, rsi                    ; a head's strip: the sliding head's times hdg / hd
    mul     qword [rel g_gm_hdg]
    div     qword [rel gm_save + 8 * GMS_HD]
    mov     rsi, rax
    mov     rax, [rel g_gm_hdg]
    mov     rcx, [rel g_gm_kvg]
    mov     r9, [rel gm_tab]
    mov     rdi, [rel gm_cos]
    mov     r8, [rel gm_sin]
.shape:
    mov     [rbx + CTX_HEAD_DIM], rax
    mov     [rbx + CTX_N_KV_HEADS], rcx
    mov     [rbx + CTX_KV_TABLE], r9
    mov     [rbx + CTX_KV_HEAD_BYTES], rsi
    mov     [rbx + CTX_BUF_COS], rdi
    mov     [rbx + CTX_BUF_SIN], r8
    imul    rcx, rax
    mov     [rbx + CTX_KV_DIM], rcx
    lea     rdx, [rax * 4]
    cmp     dword [rel g_kv_f16], 0
    je      .rb
    shr     rdx, 1
.rb:
    mov     [rel g_kv_rb], rdx
    imul    rax, [rbx + CTX_N_HEADS]
    mov     [rbx + CTX_Q_DIM], rax
    ; q = W rmsnorm(x), each head normed, at its position
    mov     rdi, [rel gmm_xb]
    mov     rsi, [rel gmm_x]
    mov     rdx, [r12 + GM_AN]
    mov     rcx, [rel gmm_dim + 8 * SM_D_D]
    call    gmm_norm
    mov     rdi, [r12 + GM_WQ]
    mov     rsi, [rel gmm_xb]
    mov     rdx, [rbx + CTX_BUF_Q]
    mov     rcx, [rbx + CTX_Q_DIM]
    mov     r8, [rel gmm_dim + 8 * SM_D_D]
    call    tp_matmul_q8_0
    mov     rdi, r12
    mov     rsi, [rel gmm_p]
    xor     edx, edx
    mov     rcx, [rbx + CTX_BUF_Q]
    mov     r8, [rbx + CTX_BUF_COS]
    mov     r9, [rbx + CTX_BUF_SIN]
    mov     r10, [rbx + CTX_KV_TABLE]
    call    gm_prep
    ; over the keys and values before that position: the newest token has none yet
    xor     eax, eax
    test    qword [r12 + GM_FL], GMF_SWA
    jz      .lo
    mov     rcx, [rel gmm_p]
    inc     rcx
    sub     rcx, [rel g_gm_win]
    cmova   rax, rcx
.lo:
    mov     [rel g_att_lo], rax
    mov     qword [rel ga_pair], 0
    mov     qword [rel g_att_gen], 1
    mov     rdi, [r12 + GM_KVL]
    imul    rdi, [rbx + CTX_KV_LAYER_BYTES]
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     rdx, rax
    shl     rdx, 32
    mov     eax, [rel gm_attsc]
    or      rdx, rax
    mov     rsi, [rel gmm_p]
    dec     rsi
    mov     rcx, [rbx + CTX_N_HEADS]
    call    ga_attend
    xor     eax, eax
    mov     [rel g_att_lo], rax
    mov     [rel g_att_c0], rax
    mov     [rel g_att_gen], rax
    ; x += rmsnorm(W_o a)
    mov     rdi, [r12 + GM_WO]
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rel gmm_xb]
    mov     rcx, [rel gmm_dim + 8 * SM_D_D]
    mov     r8, [rbx + CTX_Q_DIM]
    call    tp_matmul_q8_0
    mov     rdx, [r12 + GM_PA]
    call    .sum
    ; x += rmsnorm(W_down (gelu(W_gate h) * W_up h)), h = rmsnorm(x)
    mov     rdi, [rel gmm_xb]
    mov     rsi, [rel gmm_x]
    mov     rdx, [r12 + GM_FN]
    mov     rcx, [rel gmm_dim + 8 * SM_D_D]
    call    gmm_norm
    mov     rdi, [r12 + GM_WG]
    mov     rsi, [rel gmm_xb]
    mov     rdx, [rel gmm_gu]
    mov     rcx, [rel gmm_dim + 8 * SM_D_F]
    add     rcx, rcx
    mov     r8, [rel gmm_dim + 8 * SM_D_D]
    call    tp_matmul_q8_0
    mov     rdi, [rel gmm_gu]
    mov     rdx, [rel gmm_dim + 8 * SM_D_F]
    lea     rsi, [rdi + rdx * 4]
    call    gm_gelu_mul
    mov     rdi, [r12 + GM_WD]
    mov     rsi, [rel gmm_gu]
    mov     rdx, [rel gmm_xb]
    mov     rcx, [rel gmm_dim + 8 * SM_D_D]
    mov     r8, [rel gmm_dim + 8 * SM_D_F]
    call    tp_matmul_q8_0
    mov     rdx, [r12 + GM_PF]
    call    .sum
    mov     rax, [r12 + GM_OS]
    mov     eax, [rax]
    mov     rdi, [rel gmm_x]
    mov     rcx, [rel gmm_dim + 8 * SM_D_D]
    add     rsp, 8
    jmp     gm_scale
.sum:                                   ; x += rmsnorm(xb, rdx)
    sub     rsp, 8
    mov     rdi, [rel gmm_xb]
    mov     rsi, rdi
    mov     rcx, [rel gmm_dim + 8 * SM_D_D]
    call    gmm_norm
    mov     rdi, [rel gmm_x]
    mov     rsi, [rel gmm_xb]
    mov     rdx, [rel gmm_dim + 8 * SM_D_D]
    add     rsp, 8
    jmp     vec_add_avx2
%endif
