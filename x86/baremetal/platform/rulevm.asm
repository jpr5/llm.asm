; ============================================================================
; rulevm.asm -- the rules for tools (server/internal/rules/tools.rules), run: what a request
; says of tools is checked, and a conversation with them becomes the segments of a prompt and
; the grammar program of its answer.  The server runs the same instructions
; (server/rulevm.go); here they come out of shared/tool_rules.inc.
;
;   rule_open(rdi = TL_*) -> eax: 0 the request has nothing to do with tools, 1 it has, 2 it is
;       refused: rdx = code, rcx = param, r8 = message, 3 a value isn't JSON
;   rule_frame(rdi = TL_*, rsi = dst, rdx = end) -> rax = the end of the segments there and
;       edx = how many; 0: no room; -1: refused, r8 = why, rdx = code or 0, rcx = param; 1: the prompt is that of ordinary
;       messages, rdx of them at rcx (MSG_*)
;   rule_template(rdi = the model file's chat template, rsi = its bytes): takes the text of its maker's that the rules need
;                                 into rule_own: {u64 its bytes, 0: it isn't there; u64 what stood there, whatever it was; the text}
;   rule_program() -> rax, rdx = after rule_frame: the packed program, or rdx = 0: no room
;   rule_lists(rdi = dst, rsi = end) -> after rule_frame: the names of the request's functions, each {u16 bytes, the
;       bytes}, 0xFFFF at the end; rax -> the same of the program's control tokens; rdx -> of the texts that are a call if an
;       answer begins with one. rax = 0: no room
;
; Nothing of a request is an instruction or an address here.  Its JSON becomes nodes, its texts
; stay where they are or go into the pool, and every way through is counted (rbp): nodes, pool,
; stack, calls and steps have ends, and past one the request is refused.
;
; rbp = steps left, r12 = next instruction, r13 = the function's variables, r14 = the end of
; the stack, r15 = tr_code.  A value is two words: a number, a node or 0, or a text and its length.
; A port is aarch64/baremetal/platform/rulevm.s.
; ============================================================================

%include "bm.inc"
HAS_MORE

%define RULE_POOL       4194304         ; bytes of texts that aren't in the request as they are
%define RULE_KEPT       2097152         ; bytes that cap collects
%define RULE_CAPS       32
%define PG_STATES       384             ; of a program, as the engine takes it (shared/jgram.asm P_*)
%define PG_TEXTS        1024
%define PG_NAMED        256
%define PG_VALUES       128

%define N_KIND          0               ; a node: '{' '[' '"' '0' 't' 'f' 'n'
%define N_NUM           4               ; a number of the rules' own
%define N_FIRST         8               ; its members or elements,
%define N_LAST          16
%define N_NEXT          24              ; the next one beside it,
%define N_COUNT         32
%define N_KEYLEN        36              ; its name there,
%define N_KEY           40
%define N_TEXT          48              ; its text, or a number's
%define N_RAW           56              ; and how the client wrote it
%define N_TEXTLEN       64
%define N_RAWLEN        68
%define N_SIZE          72

%define PE_TEXT         0               ; an entry of a program: its text,
%define PE_LEN          8
%define PE_NEXT         12
%define PE_FLAGS        16              ; the function it chooses + 1, 1 << 31: the arguments begin; a value's flags
%define PE_STATE        20              ; and whose it is, unsigned: the control tokens of none come last
%define PE_SIZE         24

; ---- shared/tool_rules.inc, once per pass ----
%ifndef TR_KINDS                        ; the kinds of models that this image is for (RK_*)
%define TR_KINDS        0xFFFFFFFF
%endif
%macro TR_NOTE 0+
%endmacro
%macro TR_NUM 2+
%if TR_PASS == 1
%assign %1 %2
%endif
%endmacro
%macro TR_OP 2
%if TR_PASS == 1
%assign RO_%1 %2
%elif TR_PASS == 2
%if (%2) & TR_KINDS
    dd      rop_%1 - $                  ; (from its own place: the code may be in many sections)
%else
    dd      vm_limit - $
%endif
%endif
%endmacro
%macro TR_FN 5                          ; name, number, kinds, parameters, variables with them
%if TR_PASS == 3
%assign tr_in (%3) & TR_KINDS
%if tr_in
tr_f_%2:
    db      %4, %5
%endif
%elif TR_PASS == 4
%if (%3) & TR_KINDS
    dw      tr_f_%2 - tr_code
%else
    dw      0
%endif
%endif
%endmacro
%macro TR_C 1+
%if TR_PASS == 3
%if tr_in
    db      %1
%endif
%endif
%endmacro
%macro TR_S 1
    TR_C    %1
%endmacro
%macro TR_TEXT 2
%if TR_PASS == 3
%assign tr_in (%2) & TR_KINDS
%if tr_in
tr_t_%1:
    dw      tr_e_%1 - tr_t_%1 - 2
%endif
%elif TR_PASS == 5
%if (%2) & TR_KINDS
    dw      tr_t_%1 - tr_code
%else
    dw      0
%endif
%endif
%endmacro
%macro TR_TEND 1
%if TR_PASS == 3
%if tr_in
tr_e_%1:
%endif
%endif
%endmacro
%macro TR_PAIRS 1
%if TR_PASS == 3
%assign tr_in RU_esc_%1 & TR_KINDS
tr_p_%1:
%endif
%endmacro
%macro TR_OWN 0
%if TR_PASS == 3
%assign tr_in RU_own & TR_KINDS
tr_own:
%endif
%endmacro
%macro TR_PRINT 0
%if TR_PASS == 3
%assign tr_in RU_dump_4 & TR_KINDS
tr_print:
%endif
%endmacro
%macro TR_END 0
%if TR_PASS == 3
tr_print_end:
%endif
%endmacro
%assign tr_in 0
%assign TR_PASS 1
%include "tool_rules.inc"
%define HAS(x)  (RU_%+x & TR_KINDS)

section .rodata
align 4
rop_table:
%assign TR_PASS 2
%include "tool_rules.inc"
align 2
tr_fns:
%assign TR_PASS 4
%include "tool_rules.inc"
tr_texts:
%assign TR_PASS 5
%include "tool_rules.inc"
tr_code:
    dw      0                           ; (0: not in this image)
%assign TR_PASS 3
%include "tool_rules.inc"

extern k_memcpy, k_memset, k_strlen, plat_alloc, plat_no_mem, fmt_json64, pow10
extern sha256_init, sha256_update, sha256_final

section .text
global rule_init, rule_open, rule_frame, rule_program, rule_lists, rule_template, rule_own

; push a value: a, b
%macro  PUSHV 2
    lea     rcx, [rel v_stack_end]
    cmp     r14, rcx
    jae     vm_limit
    mov     qword [r14], %1
    mov     qword [r14 + 8], %2
    add     r14, 16
%endmacro
; one more step of a loop
%macro  STEP 0
    dec     rbp
    js      vm_limit
%endmacro
%macro  EMIT 1                          ; a text of ours
    [section .rodata]
%%t:    db      %1
%%e:
    __SECT__
    lea     rsi, [rel %%t]
    mov     edx, %%e - %%t
    call    emit
%endmacro
%macro  ENTER_ 0
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
%endmacro
%macro  LEAVE_ 0
    add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endmacro

; rule_init(): its memory, once
rule_init:
    sub     rsp, 8
    call    rule_nodes
    imul    rdi, rax, N_SIZE + MSG_SIZE / 2 ; (a message is two values and more)
    SIZE_OF rax, RULE_POOL, 2
    add     rdi, rax
    SIZE_OF rax, RULE_KEPT, 1
    add     rdi, rax
    call    plat_alloc
    test    rax, rax
    jz      .no
    mov     [rel v_mem], rax
    add     rsp, 8
    ret
.no:
    lea     rdi, [rel s_no_mem]
    call    plat_no_mem

rule_nodes:                             ; -> rax: JSON values of a request and of what the rules make of it: so many there is room for
    SIZE_OF rax, VALUES_MOST, -3
    sub     rax, [rel g_less]
    ret

; ---- the machine ----

; run(edi = function) -> eax = 0 and rdx = its number; 1: refused (v_code, v_param, v_why)
run:
    ENTER_
    mov     [rel v_sp], rsp
    mov     rbp, [rel v_steps]
    lea     r15, [rel tr_code]
    lea     r14, [rel v_stack]
    mov     r13, r14
    lea     r12, [rel tr_code]
    xor     eax, eax
    mov     [rel v_depth], eax
    mov     [rel v_caps], eax
    mov     rax, [rel v_kept]
    mov     [rel v_kept_at], rax
    mov     eax, edi
    jmp     vm_call

vm_done:
    lea     rax, [rel v_stack]
    xor     edx, edx
    cmp     r14, rax
    cmova   rdx, [rax]
    xor     eax, eax
vm_exit:
    mov     rsp, [rel v_sp]
    mov     [rel v_steps], rbp
    LEAVE_
vm_limit:                               ; from anywhere under run
    lea     rax, [rel s_inv]
    mov     [rel v_code], rax
    lea     rax, [rel s_messages]
    mov     [rel v_param], rax
    lea     rax, [rel s_limit]
vm_refuse:
    mov     [rel v_why], rax
    mov     eax, 1
    xor     edx, edx
    jmp     vm_exit
vm_number:                              ; between two doubles, and which is nearer takes the digits that aren't read
    lea     rax, [rel s_inv]
    mov     [rel v_code], rax
    lea     rax, [rel s_messages]
    mov     [rel v_param], rax
    lea     rax, [rel s_number]
    jmp     vm_refuse
vm_full:                                ; the frame has no more room
    mov     eax, 2
    jmp     vm_exit

rop_call:
    movzx   eax, byte [r12]
    inc     r12
vm_call:                                ; eax = the function
    lea     rcx, [rel tr_fns]
    movzx   eax, word [rcx + rax * 2]
    test    eax, eax
    jz      vm_limit
    lea     rsi, [r15 + rax]
    mov     eax, [rel v_depth]
    inc     eax
    cmp     eax, RULE_DEPTH
    ja      vm_limit
    mov     [rel v_depth], eax
    shl     eax, 5
    lea     rdi, [rel v_frames]
    mov     [rdi + rax - 32], r12
    mov     [rdi + rax - 24], r13
    lea     rcx, [rsi + 2]
    mov     [rdi + rax - 16], rcx       ; (jumps count from there)
    movzx   ecx, byte [rsi]
    shl     ecx, 4
    mov     r13, r14
    sub     r13, rcx
    movzx   edx, byte [rsi + 1]
    shl     edx, 4
    lea     rdi, [r13 + rdx]
    lea     rcx, [rel v_stack_end]
    cmp     rdi, rcx
    ja      vm_limit
    pxor    xmm0, xmm0
.zero:
    cmp     r14, rdi
    jae     .in
    movups  [r14], xmm0
    add     r14, 16
    jmp     .zero
.in:
    lea     r12, [rsi + 2]
vm_next:
    STEP
    movzx   eax, byte [r12]
    inc     r12
    lea     rcx, [rel rop_table]
    lea     rcx, [rcx + rax * 4]
    movsxd  rax, dword [rcx]
    add     rax, rcx
    jmp     rax

rop_retv:
    movups  xmm0, [r14 - 16]
    movups  [r13], xmm0
    lea     r14, [r13 + 16]
    jmp     vm_return
rop_ret:
    mov     r14, r13
vm_return:
    mov     eax, [rel v_depth]
    dec     eax
    mov     [rel v_depth], eax
    shl     eax, 5
    lea     rdi, [rel v_frames]
    mov     r12, [rdi + rax]
    mov     r13, [rdi + rax + 8]
    test    eax, eax
    jz      vm_done
    jmp     vm_next

rop_jz:
    sub     r14, 16
    cmp     qword [r14], 0
    je      rop_jmp
    add     r12, 2
    jmp     vm_next
rop_jmp:                                ; from the function's first instruction on
    movzx   r12d, word [r12]
    mov     eax, [rel v_depth]
    shl     eax, 5
    lea     rcx, [rel v_frames]
    add     r12, [rcx + rax - 16]
    jmp     vm_next

rop_int:
    movzx   eax, word [r12]
    add     r12, 2
    jmp     push_num
rop_load:
    movzx   eax, byte [r12]
    inc     r12
    shl     eax, 4
    mov     rdx, [r13 + rax + 8]
    mov     rax, [r13 + rax]
    jmp     push_two
rop_store:
    movzx   eax, byte [r12]
    inc     r12
    shl     eax, 4
    sub     r14, 16
    movups  xmm0, [r14]
    movups  [r13 + rax], xmm0
    jmp     vm_next
rop_get:
    movzx   eax, byte [r12]
    inc     r12
    shl     eax, 4
    lea     rcx, [rel v_vars]
    mov     rdx, [rcx + rax + 8]
    mov     rax, [rcx + rax]
    jmp     push_two
rop_put:
    movzx   eax, byte [r12]
    inc     r12
    shl     eax, 4
    lea     rcx, [rel v_vars]
    sub     r14, 16
    movups  xmm0, [r14]
    movups  [rcx + rax], xmm0
    jmp     vm_next
rop_drop:
    sub     r14, 16
    jmp     vm_next

rop_str:
    call    text_at
    mov     rax, rsi
push_two:                               ; rax, rdx
    PUSHV   rax, rdx
    jmp     vm_next
push_num:                               ; rax
    xor     edx, edx
    jmp     push_two
rop_lit:
    call    text_at
    call    emit
    jmp     vm_next
rop_emit:
    sub     r14, 16
    mov     rsi, [r14]
    mov     rdx, [r14 + 8]
    call    emit
    jmp     vm_next

; ---- numbers ----
rop_not:
    xor     eax, eax
    cmp     [r14 - 16], rax
    sete    al
set_top:                                ; rax instead of the topmost value
    mov     [r14 - 16], rax
    mov     qword [r14 - 8], 0
    jmp     vm_next
set_two:                                ; rax instead of the two topmost
    sub     r14, 16
    jmp     set_top
rop_add:
    mov     rax, [r14 - 32]
    add     rax, [r14 - 16]
    jmp     set_two
rop_sub:
    mov     rax, [r14 - 32]
    sub     rax, [r14 - 16]
    jmp     set_two
rop_same:                               ; (of nodes)
rop_eq:
    mov     rcx, [r14 - 32]
    xor     eax, eax
    cmp     rcx, [r14 - 16]
    sete    al
    jmp     set_two
rop_gt:
    mov     rcx, [r14 - 32]
    xor     eax, eax
    cmp     rcx, [r14 - 16]
    setg    al
    jmp     set_two
rop_number:
    sub     r14, 16
    mov     rax, [r14]
    lea     rsi, [rel v_digits + 32]
    mov     r8, rax
    mov     r9, rsi
    neg     rax
    cmovs   rax, r8
    mov     ecx, 10
.d: xor     edx, edx
    div     rcx
    add     edx, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .d
    test    r8, r8
    jns     .out
    dec     rsi
    mov     byte [rsi], '-'
.out:
    mov     rdx, r9
    sub     rdx, rsi
    call    emit
    jmp     vm_next
rop_space:
    sub     r14, 16
    mov     rbx, [r14]
.l: dec     rbx
    js      vm_next
    mov     al, ' '
    call    emit_byte
    STEP
    jmp     .l
rop_id:
    mov     rax, [r14 - 16]
    cmp     rax, 10                     ; (READY's, chat.inc CR_IDS)
    jae     vm_limit
    mov     rcx, [rel v_ids]
    mov     eax, [rcx + rax * 4]
    jmp     set_top

; ---- texts ----
rop_len:
    mov     rax, [r14 - 8]
    jmp     set_top
rop_runes:
    mov     rsi, [r14 - 16]
    mov     rcx, [r14 - 8]
    call    charge
    xor     eax, eax
.l: dec     rcx
    js      set_top
    mov     dl, [rsi]
    inc     rsi
    and     dl, 0xC0
    cmp     dl, 0x80
    je      .l
    inc     rax
    jmp     .l
rop_teq:
    mov     rcx, [r14 - 24]
    xor     eax, eax
    cmp     rcx, [r14 - 8]
    jne     set_two
    mov     rdi, [r14 - 32]
    mov     rsi, [r14 - 16]
    call    same_bytes
    jmp     set_two
rop_starts:
    mov     rdi, [r14 - 32]
    xor     eax, eax
    mov     rcx, [r14 - 8]
    cmp     [r14 - 24], rcx
    jb      set_two
    mov     rsi, [r14 - 16]
    call    same_bytes
    jmp     set_two
rop_ends:
    mov     rdi, [r14 - 32]
    xor     eax, eax
    mov     rcx, [r14 - 8]
    mov     rdx, [r14 - 24]
    sub     rdx, rcx
    jb      set_two
    add     rdi, rdx
    mov     rsi, [r14 - 16]
    call    same_bytes
    jmp     set_two
rop_find:                               ; the first place, or -1
    mov     r9d, 1
    xor     r8d, r8d
    jmp     look
rop_last:
    mov     r9, -1
    mov     r8, [r14 - 24]
    sub     r8, [r14 - 8]
look:                                   ; r8 = where first, r9 = the step
    mov     r10, [r14 - 24]
    sub     r10, [r14 - 8]              ; the last place
    mov     rcx, [r14 - 24]
    call    charge
.at:
    test    r8, r8
    js      .no
    cmp     r8, r10
    jg      .no
    mov     rdi, [r14 - 32]
    add     rdi, r8
    mov     rsi, [r14 - 16]
    mov     rcx, [r14 - 8]
    test    rcx, rcx
    jz      .yes
    mov     al, [rsi]
    cmp     al, [rdi]
    jne     .next
    call    same_bytes
    test    eax, eax
    jnz     .yes
.next:
    add     r8, r9
    jmp     .at
.yes:
    mov     rax, r8
    jmp     set_two
.no:
    mov     rax, -1
    jmp     set_two
rop_part:                               ; text, from, to: as much of that as there is
    sub     r14, 32
    mov     rax, [r14 + 16]             ; to
    xor     ecx, ecx
    test    rax, rax
    cmovs   rax, rcx
    mov     rdx, [r14 - 8]
    cmp     rax, rdx
    cmovg   rax, rdx
    mov     rdx, [r14]                  ; from
    test    rdx, rdx
    cmovs   rdx, rcx
    cmp     rdx, rax
    cmovg   rdx, rax
    add     [r14 - 16], rdx
    sub     rax, rdx
    mov     [r14 - 8], rax
    jmp     vm_next
rop_byte:
    mov     rax, [r14 - 16]
    cmp     rax, [r14 - 24]
    jae     vm_limit
    add     rax, [r14 - 32]
    movzx   eax, byte [rax]
    jmp     set_two
rop_upper:                              ; a to z
    mov     rsi, [r14 - 16]
    mov     rdx, [r14 - 8]
    call    pool_copy
    mov     [r14 - 16], rax
    mov     rcx, [r14 - 8]
.l: dec     rcx
    js      vm_next
    mov     dl, [rax + rcx]
    sub     dl, 'a'
    cmp     dl, 26
    jae     .l
    sub     byte [rax + rcx], 32
    jmp     .l
rop_strip:                              ; 1 in front, 2 behind, 4 newlines only
    movzx   ebx, byte [r12]
    inc     r12
    mov     rsi, [r14 - 16]
    mov     rdi, [r14 - 8]
    mov     rcx, rdi
    call    charge
    add     rdi, rsi                    ; the end
    test    ebx, 1
    jz      .behind
.l: call    blank_first
    test    eax, eax
    jz      .behind
    add     rsi, rax
    jmp     .l
.behind:
    test    ebx, 2
    jz      .done
.r: call    blank_last
    test    eax, eax
    jz      .done
    sub     rdi, rax
    jmp     .r
.done:
    mov     [r14 - 16], rsi
    sub     rdi, rsi
    mov     [r14 - 8], rdi
    jmp     vm_next
rop_cap:
    mov     eax, [rel v_caps]
    cmp     eax, RULE_CAPS
    jae     vm_limit
    mov     rdx, [rel v_kept_at]
    lea     rcx, [rel v_cap_at]
    mov     [rcx + rax * 8], rdx
    inc     eax
    mov     [rel v_caps], eax
    jmp     vm_next
rop_capend:
    mov     eax, [rel v_caps]
    dec     eax
    mov     [rel v_caps], eax
    lea     rcx, [rel v_cap_at]
    mov     rsi, [rcx + rax * 8]
    mov     rdx, [rel v_kept_at]
    mov     [rel v_kept_at], rsi
    sub     rdx, rsi
    mov     rbx, rdx
    call    pool_copy
    mov     rdx, rbx
    jmp     push_two
%if RO_digest & TR_KINDS
rop_digest:                             ; SHA-256, in hex
    lea     rdi, [rel v_sha]
    call    sha256_init
    lea     rdi, [rel v_sha]
    mov     rsi, [r14 - 16]
    mov     rdx, [r14 - 8]
    call    sha256_update
    lea     rdi, [rel v_sha]
    lea     rsi, [rel v_digits]
    call    sha256_final
    mov     edx, 64
    call    pool_take
    mov     [r14 - 16], rax
    mov     qword [r14 - 8], 64
    lea     rsi, [rel v_digits]
    lea     rdi, [rel s_hex]
    mov     ecx, 32
.l: movzx   edx, byte [rsi]
    mov     r8d, edx
    shr     edx, 4
    and     r8d, 15
    mov     dl, [rdi + rdx]
    mov     [rax], dl
    mov     dl, [rdi + r8]
    mov     [rax + 1], dl
    inc     rsi
    add     rax, 2
    dec     ecx
    jnz     .l
    jmp     vm_next
%endif

; ---- JSON values ----
rop_member:
    call    text_at
    mov     rdi, [r14 - 16]
    xor     eax, eax
    test    rdi, rdi
    jz      set_top
    cmp     dword [rdi + N_KIND], '{'
    jne     set_top
    call    node_find
    jmp     set_top
rop_kind:
    mov     rax, [r14 - 16]
    test    rax, rax
    jz      set_top
    mov     eax, [rax + N_KIND]
    jmp     set_top
rop_first:
    mov     rax, [r14 - 16]
    test    rax, rax
    jz      set_top
    mov     rax, [rax + N_FIRST]
    jmp     set_top
rop_next:
    mov     rax, [r14 - 16]
    test    rax, rax
    jz      set_top
    mov     rax, [rax + N_NEXT]
    jmp     set_top
rop_count:
    mov     rax, [r14 - 16]
    test    rax, rax
    jz      set_top
    mov     eax, [rax + N_COUNT]
    jmp     set_top
rop_num:
    mov     rax, [r14 - 16]
    test    rax, rax
    jz      set_top
    mov     eax, [rax + N_NUM]
    jmp     set_top
rop_setnum:
    sub     r14, 32
    mov     rax, [r14]
    mov     ecx, [r14 + 16]
    test    rax, rax
    jz      vm_limit
    mov     [rax + N_NUM], ecx
    jmp     vm_next
rop_key:
    mov     rcx, [r14 - 16]
    xor     eax, eax
    xor     edx, edx
    test    rcx, rcx
    jz      set_text
    mov     rax, [rcx + N_KEY]
    mov     edx, [rcx + N_KEYLEN]
set_text:                               ; rax, rdx instead of the topmost value
    mov     [r14 - 16], rax
    mov     [r14 - 8], rdx
    jmp     vm_next
rop_text:
    mov     rcx, [r14 - 16]
    xor     eax, eax
    xor     edx, edx
    test    rcx, rcx
    jz      set_text
    cmp     dword [rcx + N_KIND], '"'
    jne     set_text
    mov     rax, [rcx + N_TEXT]
    mov     edx, [rcx + N_TEXTLEN]
    jmp     set_text
rop_truthy:                             ; as in a template's "if"
    mov     rdx, [r14 - 16]
    xor     eax, eax
    test    rdx, rdx
    jz      set_top
    mov     ecx, [rdx + N_KIND]
    cmp     ecx, 't'
    sete    al
    je      set_top
    cmp     ecx, '"'
    je      .text
    cmp     ecx, '0'
    je      .number
    mov     ecx, [rdx + N_COUNT]        ; (0 for f and n)
    jmp     .some
.text:
    mov     ecx, [rdx + N_TEXTLEN]
.some:
    test    ecx, ecx
    setnz   al
    jmp     set_top
.number:                                ; one that has more than -, 0 and .
    mov     ecx, [rdx + N_TEXTLEN]
    mov     rsi, [rdx + N_TEXT]
.n: dec     ecx
    js      set_top
    movzx   edx, byte [rsi]
    inc     rsi
    cmp     edx, '0'
    je      .n
    sub     edx, '-'
    cmp     edx, 1
    jbe     .n
    inc     eax
    jmp     set_top
rop_has:                                ; that text among the elements
    mov     rdi, [r14 - 32]
    mov     rsi, [r14 - 16]
    mov     rdx, [r14 - 8]
    xor     eax, eax
    test    rdi, rdi
    jz      set_two
    cmp     dword [rdi + N_KIND], '['
    jne     set_two
    mov     r8, [rdi + N_FIRST]
    mov     r9, rsi
.l: xor     eax, eax
    test    r8, r8
    jz      set_two
    STEP
    cmp     dword [r8 + N_KIND], '"'
    jne     .n
    cmp     [r8 + N_TEXTLEN], edx
    jne     .n
    mov     rdi, [r8 + N_TEXT]
    mov     rsi, r9
    mov     ecx, edx
    call    same_bytes
    test    eax, eax
    jnz     set_two
.n: mov     r8, [r8 + N_NEXT]
    jmp     .l
rop_new:
    call    node_new
    mov     rcx, [r14 - 16]
    mov     [rax + N_KIND], ecx
    jmp     set_top
rop_string:
    call    node_new
    mov     rcx, [r14 - 16]
    mov     [rax + N_TEXT], rcx
    mov     rcx, [r14 - 8]
    mov     [rax + N_TEXTLEN], ecx
    mov     dword [rax + N_KIND], '"'
    jmp     set_top
rop_attach:                             ; to an array, or an object by that name
    sub     r14, 48
    mov     rbx, [r14 + 32]
    test    rbx, rbx
    jnz     .is
    call    node_new
    mov     rbx, rax
.is:
    mov     rdi, [r14]
    test    rdi, rdi
    jz      vm_limit
    mov     rsi, [r14 + 16]
    mov     rdx, [r14 + 24]
    mov     rax, rbx
    call    node_set
    jmp     vm_next
rop_sort:
    movzx   esi, byte [r12]
    inc     r12
    mov     rdi, [r14 - 16]
    call    node_sort
    jmp     vm_next
rop_parse:
    mov     rsi, [r14 - 16]
    mov     rdx, [r14 - 8]
    call    json_read
    jmp     set_top
rop_raw:                                ; without the white space between its parts
    sub     r14, 16
    mov     rcx, [r14]
    test    rcx, rcx
    jz      vm_next
    mov     rbx, [rcx + N_RAW]
    mov     ecx, [rcx + N_RAWLEN]
    push    r12
    push    r13
    lea     r13, [rbx + rcx]
    call    charge
.run:                                   ; from rbx on: up to a blank outside a text
    mov     r12, rbx
    xor     ecx, ecx                    ; in a text
.c: cmp     r12, r13
    jae     .end
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, '"'
    jne     .not
    xor     ecx, 1
    jmp     .c
.not:
    cmp     eax, '\'
    jne     .plain
    test    ecx, ecx
    jz      .c
    inc     r12
    jmp     .c
.plain:
    cmp     eax, ' '
    ja      .c
    test    ecx, ecx
    jnz     .c
    dec     r12
    mov     rsi, rbx
    mov     rdx, r12
    sub     rdx, rbx
    call    emit
    lea     rbx, [r12 + 1]
    jmp     .run
.end:
    mov     rsi, rbx
    mov     rdx, r13
    sub     rdx, rbx
    call    emit
    pop     r13
    pop     r12
    jmp     vm_next
rop_dump:
    movzx   eax, byte [r12]
    inc     r12
    mov     [rel v_mode], eax
    mov     dword [rel v_indent], 0
    sub     r14, 16
    mov     rdi, [r14]
%if HAS(dump_4)
    cmp     eax, 4
    jne     .go
    test    rdi, rdi
    jz      vm_next
    cmp     dword [rdi + N_KIND], '"'   ; str() of a text is the text
    jne     .go
    mov     rsi, [rdi + N_TEXT]
    mov     edx, [rdi + N_TEXTLEN]
    call    emit
    jmp     vm_next
.go:
%endif
    call    dump
    jmp     vm_next
rop_esc:
    movzx   ebx, byte [r12]
    inc     r12
    sub     r14, 16
    mov     rsi, [r14]
    mov     rdx, [r14 + 8]
%if HAS(esc_1) | HAS(esc_2) | HAS(esc_3)
    lea     rax, [rel tr_p_1]
    cmp     ebx, 1
    je      .pairs
    lea     rax, [rel tr_p_2]
    cmp     ebx, 2
    je      .pairs
    lea     rax, [rel tr_p_3]
    cmp     ebx, 3
    je      .pairs
%endif
    call    quoted
    jmp     vm_next
%if HAS(esc_1) | HAS(esc_2) | HAS(esc_3)
.pairs:                                 ; rax = {length, bytes} of what is replaced and of what stands there instead ...
    push    r12
    push    r13
    push    r15
    mov     r15, rax
    mov     rbx, rsi                    ; what is not written yet
    mov     r12, rsi
    lea     r13, [rsi + rdx]
.at:
    cmp     r12, r13
    jae     .out
    STEP
    mov     r8, r15
.pair:
    movzx   ecx, byte [r8]
    test    ecx, ecx
    jz      .no
    inc     r8
    mov     r10d, ecx
    mov     rax, r13
    sub     rax, r12
    cmp     rax, rcx
    jb      .past
    mov     rdi, r12
    mov     rsi, r8
    repe    cmpsb
    je      .put
.past:
    add     r8, r10
    movzx   ecx, byte [r8]
    lea     r8, [r8 + rcx + 1]
    jmp     .pair
.no:
    inc     r12
    jmp     .at
.put:
    push    r10
    push    r8
    mov     rsi, rbx
    mov     rdx, r12
    sub     rdx, rbx
    call    emit
    pop     r8
    pop     r10
    add     r12, r10
    mov     rbx, r12
    add     r8, r10
    movzx   edx, byte [r8]
    lea     rsi, [r8 + 1]
    call    emit
    jmp     .at
.out:
    mov     rsi, rbx
    mov     rdx, r13
    sub     rdx, rbx
    call    emit
    pop     r15
    pop     r13
    pop     r12
    jmp     vm_next
%endif

; ---- the prompt ----
rop_tok:
    sub     r14, 16
    call    seg_close
    mov     rcx, [rel v_toks]
    test    rcx, rcx
    jnz     .more
    call    seg_new
    mov     dword [rcx], 1
    mov     [rel v_toks], rcx
.more:
    mov     rdi, [rel v_out]
    lea     rax, [rdi + 4]
    cmp     rax, [rel v_out_end]
    ja      vm_full
    mov     [rel v_out], rax
    mov     eax, [r14]
    mov     [rdi], eax
    inc     dword [rcx + 4]
    jmp     vm_next
rop_named:
    sub     r14, 16
    call    seg_close
    cmp     qword [r14 + 8], 0          ; without a text: the outline of the calls begins (tools.rules)
    jne     .text
    mov     rax, [rel v_out]
    mov     [rel v_shown], rax
    mov     eax, [rel v_segs]
    mov     [rel v_nshown], eax
.text:
    call    seg_new
    mov     dword [rcx], 7
    mov     [rel v_open], rcx
    mov     rsi, [r14]
    mov     rdx, [r14 + 8]
    call    out_put
    call    seg_close
    jmp     vm_next
rop_mark:                               ; Gemma's quote: the piece has its text and a byte for it in front, and that byte for each
    call    seg_text
    mov     rax, [rel v_open]
    cmp     dword [rax], 8
    je      .quoted
    mov     dword [rax], 8
    lea     rsi, [rel s_quote]          ; (room for them)
    mov     edx, 6
    call    out_put
    mov     rsi, [rel v_out]
    mov     rdi, rsi
    sub     rsi, 7
    dec     rdi
    mov     rax, [rel v_open]
    add     rax, 8
.back:
    cmp     rsi, rax
    jb      .front
    mov     cl, [rsi]
    mov     [rdi], cl
    dec     rsi
    dec     rdi
    jmp     .back
.front:
    mov     rdi, rax
    lea     rsi, [rel s_quote]
    mov     ecx, 6
    rep     movsb
.quoted:
    lea     rsi, [rel s_quote + 5]
    mov     edx, 1
    call    out_put
    jmp     vm_next

; ---- the program ----
rop_state:
    mov     eax, [rel g_nstates]
    cmp     eax, PG_STATES
    jae     vm_limit
    mov     edx, [r14 - 16]
    lea     rcx, [rel g_states]
    mov     [rcx + rax * 4], edx
    mov     [rel v_state], eax
    inc     dword [rel g_nstates]
    jmp     set_top
rop_into:
    sub     r14, 16
    mov     eax, [r14]
    mov     [rel v_state], eax
    jmp     vm_next
rop_on:                                 ; text, next, function + 1, start
    sub     r14, 64
    lea     rdi, [rel g_texts]
    lea     rsi, [rel g_ntexts]
    mov     ecx, PG_TEXTS
    call    entry
    mov     eax, [r14 + 16]
    mov     [rdi + PE_NEXT], eax
    mov     eax, [r14 + 32]
    cmp     qword [r14 + 48], 0
    je      .plain
    or      eax, 1 << 31
.plain:
    mov     [rdi + PE_FLAGS], eax
    jmp     vm_next
rop_ontok:                              ; token, next, start
    sub     r14, 48
    lea     rdi, [rel g_named]
    lea     rsi, [rel g_nnamed]
    mov     ecx, PG_NAMED
    call    entry
    mov     eax, [r14 + 16]
    mov     [rdi + PE_NEXT], eax
    mov     eax, [r14 + 32]
    shl     eax, 31
    mov     [rdi + PE_FLAGS], eax
    jmp     vm_next
rop_control:                            ; (after every state's)
    sub     r14, 16
    lea     rdi, [rel g_named]
    lea     rsi, [rel g_nnamed]
    mov     ecx, PG_NAMED
    call    entry
    mov     dword [rdi + PE_STATE], -1
    jmp     vm_next
rop_value:                              ; schema, flags
    sub     r14, 32
    lea     rdi, [rel g_values]
    lea     rsi, [rel g_nvalues]
    mov     ecx, PG_VALUES
    call    entry
    mov     eax, [r14 + 16]
    mov     [rdi + PE_FLAGS], eax
    jmp     vm_next

rop_fail:                               ; param, code, message
    sub     r14, 48
    mov     rsi, [r14]
    mov     rdx, [r14 + 8]
    call    pool_text
    mov     [rel v_param], rax
    mov     rsi, [r14 + 16]
    mov     rdx, [r14 + 24]
    call    pool_text
    mov     [rel v_code], rax
    mov     rsi, [r14 + 32]
    mov     rdx, [r14 + 40]
    call    pool_text
    mov     [rel v_why], rax
    mov     eax, 1
    jmp     vm_exit

; ---- of the instructions ----

; text_at: the text whose number is next -> rsi, rdx
text_at:
    movzx   eax, word [r12]
    add     r12, 2
    lea     rcx, [rel tr_texts]
    movzx   eax, word [rcx + rax * 2]
    movzx   edx, word [r15 + rax]
    lea     rsi, [r15 + rax + 2]
    ret

; charge(rcx = bytes): a step for every 16
charge:
    mov     rax, rcx
    shr     rax, 4
    sub     rbp, rax
    js      vm_limit
    ret

; same_bytes(rdi, rsi, rcx = n) -> eax = 1 if they are, charged as they are long.  Keeps rdx, r8 to r11
same_bytes:
    call    charge
    xor     eax, eax
    cmp     eax, eax
    repe    cmpsb
    sete    al
    ret

; blank_first(rsi, rdi = end, ebx & 4: newlines only) -> eax = bytes of the white space there, as Python's strip has it, or 0
blank_first:
    xor     eax, eax
    cmp     rsi, rdi
    jae     .r
    movzx   ecx, byte [rsi]
    call    blank_byte
    jnz     .r
    test    ebx, 4
    jnz     .r
    mov     rdx, rdi
    sub     rdx, rsi
    cmp     rdx, 2
    jb      .r
    movzx   ecx, word [rsi]
    call    blank_two
    jnz     .r
    cmp     rdx, 3
    jb      .r
    movzx   ecx, word [rsi]
    movzx   edx, byte [rsi + 2]
    jmp     blank_three
.r: ret
blank_last:                             ; the same in front of rdi
    xor     eax, eax
    cmp     rsi, rdi
    jae     .r
    movzx   ecx, byte [rdi - 1]
    call    blank_byte
    jnz     .r
    test    ebx, 4
    jnz     .r
    mov     rdx, rdi
    sub     rdx, rsi
    cmp     rdx, 2
    jb      .r
    movzx   ecx, word [rdi - 2]
    call    blank_two
    jnz     .r
    cmp     rdx, 3
    jb      .r
    movzx   ecx, word [rdi - 3]
    movzx   edx, byte [rdi - 1]
    jmp     blank_three
.r: ret
blank_byte:                             ; ecx -> eax = 1 or 0, ZF
    cmp     ecx, 10
    je      .y
    test    ebx, 4
    jnz     .n
    cmp     ecx, ' '
    je      .y
    lea     edx, [rcx - 9]
    cmp     edx, 5
    jb      .y
    lea     edx, [rcx - 0x1C]
    cmp     edx, 4
    jb      .y
.n: xor     eax, eax
    ret
.y: mov     eax, 1
    test    eax, eax
    ret
blank_two:                              ; U+0085, U+00A0
    mov     eax, 2
    cmp     ecx, 0x85C2
    je      .y
    cmp     ecx, 0xA0C2
    je      .y
    xor     eax, eax
.y: test    eax, eax
    ret
blank_three:                            ; ecx, edx: U+1680, U+2000 to U+200A, U+2028, U+2029, U+202F, U+205F, U+3000
    mov     eax, 3
    cmp     ecx, 0x9AE1
    je      .q80
    cmp     ecx, 0x80E3
    je      .q80
    cmp     ecx, 0x81E2
    jne     .gen
    cmp     edx, 0x9F
    je      .y
    jmp     .n
.q80:
    cmp     edx, 0x80
    je      .y
    jmp     .n
.gen:
    cmp     ecx, 0x80E2
    jne     .n
    cmp     edx, 0x80
    jb      .n
    cmp     edx, 0x8A
    jbe     .y
    cmp     edx, 0xAF
    je      .y
    sub     edx, 0xA8
    cmp     edx, 1
    jbe     .y
.n: xor     eax, eax
.y: ret

; ---- what the rules write ----

; emit(rsi, rdx = a text): to where cap collects, or to the prompt
emit:
    test    rdx, rdx
    jz      .r
    cmp     dword [rel v_caps], 0
    je      .out
    mov     rdi, [rel v_kept_at]
    mov     rax, [rel v_kept]
    add     rax, RULE_KEPT
    add     rax, [rel g_more]
    add     rax, [rel g_more]
    sub     rax, rdi
    cmp     rax, rdx
    jb      vm_limit
    mov     rcx, rdx
    rep     movsb
    mov     [rel v_kept_at], rdi
.r: ret
.out:
    push    rsi
    push    rdx
    call    seg_text
    pop     rdx
    pop     rsi
out_put:                                ; into the open segment
    mov     rdi, [rel v_out]
    mov     rax, [rel v_out_end]
    sub     rax, rdi
    cmp     rax, rdx
    jb      vm_full
    mov     rcx, rdx
    rep     movsb
    mov     [rel v_out], rdi
    ret

emit_byte:                              ; al
    lea     rsi, [rel v_byte]
    mov     [rsi], al
    mov     edx, 1
    jmp     emit

; seg_text(): a segment of text is open
seg_text:
    cmp     qword [rel v_open], 0
    jne     .r
    call    seg_new
    mov     dword [rcx], 2
    mov     [rel v_open], rcx
.r: ret
; seg_new() -> rcx = a new segment's head {kind, length 0}
seg_new:
    mov     rcx, [rel v_out]
    lea     rax, [rcx + 8]
    cmp     rax, [rel v_out_end]
    ja      vm_full
    mov     [rel v_out], rax
    mov     qword [rcx], 0
    mov     qword [rel v_toks], 0
    inc     dword [rel v_segs]
    ret
; seg_close(): the open one has its length
seg_close:
    mov     rax, [rel v_open]
    test    rax, rax
    jz      .r
    mov     rcx, [rel v_out]
    sub     rcx, rax
    sub     ecx, 8
    mov     [rax + 4], ecx
    mov     qword [rel v_open], 0
.r: ret

; pool_take(rdx = bytes) -> rax = room for them.  Keeps all but rcx
pool_take:
    mov     rax, [rel v_pool_at]
    mov     rcx, [rel v_kept]           ; (the pool ends there)
    sub     rcx, rax
    cmp     rcx, rdx
    jb      vm_limit
    lea     rcx, [rax + rdx]
    mov     [rel v_pool_at], rcx
    ret
; pool_copy(rsi, rdx) -> rax = a copy; pool_text: with a zero byte after it
pool_text:
    inc     rdx
    call    pool_take
    dec     rdx
    mov     byte [rax + rdx], 0
    jmp     copy_in
pool_copy:
    call    pool_take
copy_in:
    mov     rdi, rax
    mov     rcx, rdx
    rep     movsb
    ret

; ---- nodes ----

node_new:                               ; -> rax, all zero
    mov     rax, [rel v_node_at]
    mov     rcx, [rel v_pool]           ; (they end there)
    sub     rcx, rax
    cmp     rcx, N_SIZE
    jb      vm_limit
    lea     rcx, [rax + N_SIZE]
    mov     [rel v_node_at], rcx
    push    rdi
    mov     rdi, rax
    push    rax
    xor     eax, eax
    mov     ecx, N_SIZE / 8
    rep     stosq
    pop     rax
    pop     rdi
    ret

; node_find(rdi = object, rsi, rdx = name) -> rax = the member, or 0.  Keeps rdi, rsi, rdx
node_find:
    mov     r8, [rdi + N_FIRST]
    mov     r9, rdi
    mov     r10, rsi
.l: xor     eax, eax
    test    r8, r8
    jz      .r
    STEP
    cmp     [r8 + N_KEYLEN], edx
    jne     .n
    mov     rdi, [r8 + N_KEY]
    mov     rsi, r10
    mov     ecx, edx
    call    same_bytes
    test    eax, eax
    jnz     .is
.n: mov     r8, [r8 + N_NEXT]
    jmp     .l
.is:
    mov     rax, r8
.r: mov     rdi, r9
    mov     rsi, r10
    ret

; node_set(rdi = array or object, rsi, rdx = name, rax = a node that stands nowhere yet): its last element, or its member of that
; name.  A name that comes twice keeps its first place and its last value
node_set:
    mov     [rax + N_KEY], rsi
    mov     [rax + N_KEYLEN], edx
    cmp     dword [rdi + N_KIND], '{'
    jne     .add
    push    rax
    call    node_find
    pop     rcx
    xchg    rax, rcx                    ; rcx = the one there
    test    rcx, rcx
    jz      .add
    mov     r8, [rcx + N_NEXT]          ; it becomes the new one, in its place
    mov     rsi, rax
    mov     rdi, rcx
    push    rcx
    mov     ecx, N_SIZE / 8
    rep     movsq
    pop     rcx
    mov     [rcx + N_NEXT], r8
    ret
.add:
    mov     rcx, [rdi + N_LAST]
    mov     [rdi + N_LAST], rax
    inc     dword [rdi + N_COUNT]
    test    rcx, rcx
    jz      .first
    mov     [rcx + N_NEXT], rax
    ret
.first:
    mov     [rdi + N_FIRST], rax
    ret

; node_sort(rdi = node, esi = 1: A to Z as if they were small): an object's members by the bytes of their names; what is equal
; stays in its order
node_sort:
    test    rdi, rdi
    jz      .r
    cmp     dword [rdi + N_KIND], '{'
    jne     .r
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r15d, esi
    mov     rbx, [r12 + N_FIRST]        ; the next one to put in
    xor     eax, eax
    mov     [r12 + N_FIRST], rax
    mov     [r12 + N_LAST], rax
.one:
    test    rbx, rbx
    jz      .end
    mov     r14, [rbx + N_NEXT]
    mov     qword [rbx + N_NEXT], 0
    mov     rdi, [r12 + N_LAST]
    test    rdi, rdi
    jz      .only
    call    .before                     ; most often it goes behind the last one
    ja      .search
    mov     [rdi + N_NEXT], rbx
    mov     [r12 + N_LAST], rbx
    jmp     .next
.only:
    mov     [r12 + N_FIRST], rbx
    mov     [r12 + N_LAST], rbx
    jmp     .next
.search:                                ; in front of the first one that it is less than
    xor     r13d, r13d                  ; the one before that
    mov     rdi, [r12 + N_FIRST]
.s: call    .before
    ja      .here
    mov     r13, rdi
    mov     rdi, [rdi + N_NEXT]
    jmp     .s
.here:
    mov     [rbx + N_NEXT], rdi
    lea     rax, [r12 + N_FIRST]
    test    r13, r13
    jz      .link
    lea     rax, [r13 + N_NEXT]
.link:
    mov     [rax], rbx
.next:
    mov     rbx, r14
    jmp     .one
.end:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
.r: ret
.before:                                ; flags as of the name of rdi against that of rbx: above if rdi's comes after it
    STEP
    mov     ecx, [rdi + N_KEYLEN]
    mov     edx, [rbx + N_KEYLEN]
    mov     r10d, ecx
    cmp     ecx, edx
    cmova   ecx, edx
    mov     r8, [rdi + N_KEY]
    mov     r9, [rbx + N_KEY]
    xor     r11d, r11d
.b: cmp     r11, rcx
    jae     .len
    movzx   eax, byte [r8 + r11]
    movzx   esi, byte [r9 + r11]
    inc     r11
    cmp     eax, esi
    je      .b
    test    r15d, r15d
    jz      .cmp
    push    rcx
    lea     ecx, [rax - 'A']
    cmp     ecx, 26
    jae     .a
    add     eax, 32
.a: lea     ecx, [rsi - 'A']
    cmp     ecx, 26
    jae     .c
    add     esi, 32
.c: pop     rcx
.cmp:
    cmp     eax, esi
    je      .b
    shr     r11, 4                      ; (charged as far as it went)
    sub     rbp, r11
    js      vm_limit
    cmp     eax, esi
    ret
.len:
    shr     r11, 4
    sub     rbp, r11
    js      vm_limit
    cmp     r10d, edx
    ret

; ---- JSON ----

; json_read(rsi, rdx = text) -> rax = its value, or 0: it is no JSON.  js_*: r12 = cursor, r13 = end, r15 = depth
json_read:
    push    rbx
    push    r12
    push    r13
    push    r15
    sub     rsp, 8
    mov     r12, rsi
    lea     r13, [rsi + rdx]
    xor     r15d, r15d
    mov     [rel v_json_sp], rsp
    call    js_value
    call    js_blank
    cmp     r12, r13
    je      json_done
js_bad:
    mov     rsp, [rel v_json_sp]
    xor     eax, eax
json_done:
    add     rsp, 8
    pop     r15
    pop     r13
    pop     r12
    pop     rbx
    ret

js_blank:                               ; -> ecx = the next byte, or -1
.l: mov     ecx, -1
    cmp     r12, r13
    jae     .r
    movzx   ecx, byte [r12]
    cmp     ecx, ' '
    ja      .r
    je      .n
    cmp     ecx, 9
    je      .n
    cmp     ecx, 10
    je      .n
    cmp     ecx, 13
    jne     .r
.n: inc     r12
    jmp     .l
.r: ret

js_value:                               ; -> rax = node
    STEP
    call    js_blank
    push    rbx
    call    node_new
    mov     rbx, rax
    mov     [rbx + N_RAW], r12
    cmp     r12, r13
    jae     js_bad
    movzx   ecx, byte [r12]
    mov     [rbx + N_KIND], ecx
    inc     r15d
    cmp     r15d, RULE_JSON
    ja      js_bad
    cmp     ecx, '{'
    je      .object
    cmp     ecx, '['
    je      .array
    cmp     ecx, '"'
    je      .string
    mov     rax, r13
    sub     rax, r12
    cmp     rax, 4
    jb      .number
    mov     edx, [r12]
    cmp     edx, 'true'
    je      .word
    cmp     edx, 'null'
    je      .word
    cmp     rax, 5
    jb      .number
    cmp     edx, 'fals'
    jne     .number
    cmp     byte [r12 + 4], 'e'
    jne     js_bad
    inc     r12
.word:
    add     r12, 4
    jmp     .end
.number:
    mov     dword [rbx + N_KIND], '0'
    call    js_number
    jmp     .end
.string:
    call    js_text
    mov     [rbx + N_TEXT], rax
    mov     [rbx + N_TEXTLEN], edx
    jmp     .end
.array:
    inc     r12
    call    js_blank
    cmp     ecx, ']'
    je      .close
.element:
    call    js_value
    mov     rdi, rbx
    xor     esi, esi
    xor     edx, edx
    call    node_set
    call    js_blank
    inc     r12
    cmp     ecx, ','
    je      .element
    cmp     ecx, ']'
    je      .end
    jmp     js_bad
.object:
    inc     r12
    call    js_blank
    cmp     ecx, '}'
    je      .close
.member:
    call    js_blank
    cmp     ecx, '"'
    jne     js_bad
    call    js_text
    push    rax
    push    rdx
    call    js_blank
    cmp     ecx, ':'
    jne     js_bad
    inc     r12
    call    js_value
    pop     rdx
    pop     rsi
    mov     rdi, rbx
    call    node_set
    call    js_blank
    inc     r12
    cmp     ecx, ','
    je      .member
    cmp     ecx, '}'
    je      .end
    jmp     js_bad
.close:
    inc     r12
.end:
    dec     r15d
    mov     rax, r12
    sub     rax, [rbx + N_RAW]
    mov     [rbx + N_RAWLEN], eax
    mov     rax, rbx
    pop     rbx
    ret

; js_text: the string at the cursor -> rax, rdx: where it is, if it is there as it is, else in the pool.  What is no UTF-8, and
; half a pair of \u, becomes U+FFFD
js_text:
    inc     r12
    mov     r8, r12                     ; its beginning
.same:
    cmp     r12, r13
    jae     js_bad
    movzx   eax, byte [r12]
    cmp     eax, '"'
    je      .whole
    cmp     eax, '\'
    je      .copy
    cmp     eax, 0x20
    jb      js_bad
    call    utf8_here
    test    ecx, ecx
    jz      .copy
    add     r12, rcx
    jmp     .same
.whole:
    mov     rax, r8
    mov     rdx, r12
    sub     rdx, r8
    inc     r12
    mov     rcx, rdx
    push    rax
    call    charge
    pop     rax
    ret
.copy:                                  ; r9 = where the next byte goes; the pool has room for 3 bytes for each one left up to its end
    mov     r9, [rel v_pool_at]
    push    r9
    mov     rcx, r12
    sub     rcx, r8
    mov     rax, [rel v_kept]
    sub     rax, r9
    cmp     rax, rcx
    jb      vm_limit
    mov     rsi, r8
    mov     rdi, r9
    rep     movsb
    mov     r9, rdi
.next:
    mov     rax, [rel v_kept]
    sub     rax, r9
    cmp     rax, 4
    jb      vm_limit
    cmp     r12, r13
    jae     js_bad
    movzx   eax, byte [r12]
    cmp     eax, '"'
    je      .done
    cmp     eax, '\'
    je      .escape
    cmp     eax, 0x20
    jb      js_bad
    call    utf8_here
    test    ecx, ecx
    jnz     .bytes
    inc     r12
    mov     eax, 0xFFFD
    jmp     .rune
.bytes:
    mov     al, [r12]
    mov     [r9], al
    inc     r12
    inc     r9
    dec     ecx
    jnz     .bytes
    jmp     .next
.done:
    inc     r12
    mov     [rel v_pool_at], r9
    pop     rax
    mov     rdx, r9
    sub     rdx, rax
    mov     rcx, rdx
    push    rax
    call    charge
    pop     rax
    ret
.escape:
    lea     rax, [r12 + 1]
    cmp     rax, r13
    jae     js_bad
    movzx   eax, byte [r12 + 1]
    add     r12, 2
    cmp     eax, 'u'
    je      .u
    lea     rsi, [rel s_escapes]
    mov     ecx, 8
.e: cmp     al, [rsi]
    je      .known
    inc     rsi
    dec     ecx
    jnz     .e
    jmp     js_bad
.known:
    mov     al, [rsi + 8]
    mov     [r9], al
    inc     r9
    jmp     .next
.u: call    hex4
    jc      js_bad
    mov     r10d, eax
    and     eax, 0xFC00
    cmp     eax, 0xD800
    jne     .single
    lea     rax, [r12 + 2]              ; the first half of a pair, and the other
    cmp     rax, r13
    ja      .half
    cmp     word [r12], '\u'
    jne     .half
    mov     r11, r12
    add     r12, 2
    call    hex4
    jc      .not
    mov     ecx, eax
    and     ecx, 0xFC00
    cmp     ecx, 0xDC00
    jne     .not
    shl     r10d, 10
    lea     eax, [r10 + rax + 0x10000 - (0xD800 << 10) - 0xDC00]
    jmp     .rune
.not:
    mov     r12, r11
.half:
    mov     eax, 0xFFFD
    jmp     .rune
.single:
    cmp     eax, 0xDC00
    je      .half
    mov     eax, r10d
.rune:                                  ; eax as UTF-8
    cmp     eax, 0x80
    jae     .two
    mov     [r9], al
    inc     r9
    jmp     .next
.two:
    mov     ecx, eax
    and     ecx, 63
    or      ecx, 0x80
    cmp     eax, 0x800
    jae     .three
    shr     eax, 6
    or      eax, 0xC0
    mov     [r9], al
    mov     [r9 + 1], cl
    add     r9, 2
    jmp     .next
.three:
    mov     edx, eax
    shr     edx, 6
    and     edx, 63
    or      edx, 0x80
    cmp     eax, 0x10000
    jae     .four
    shr     eax, 12
    or      eax, 0xE0
    mov     [r9], al
    mov     [r9 + 1], dl
    mov     [r9 + 2], cl
    add     r9, 3
    jmp     .next
.four:
    mov     esi, eax
    shr     esi, 12
    and     esi, 63
    or      esi, 0x80
    shr     eax, 18
    or      eax, 0xF0
    mov     [r9], al
    mov     [r9 + 1], sil
    mov     [r9 + 2], dl
    mov     [r9 + 3], cl
    add     r9, 4
    jmp     .next

hex4:                                   ; -> eax, CF: no four hex digits
    lea     rax, [r12 + 4]
    cmp     rax, r13
    ja      .no
    xor     eax, eax
    mov     ecx, 4
.d: movzx   edx, byte [r12]
    inc     r12
    sub     edx, '0'
    cmp     edx, 10
    jb      .add
    or      edx, 32
    sub     edx, 'a' - '0'
    cmp     edx, 6
    jae     .no
    add     edx, 10
.add:
    shl     eax, 4
    or      eax, edx
    dec     ecx
    jnz     .d
    clc
    ret
.no:
    stc
    ret

; utf8_here(r12, r13 = end, eax = the byte there) -> ecx = bytes of the sequence, 0: none.  Clobbers eax, edx, esi, edi
utf8_here:
    mov     ecx, 1
    cmp     eax, 0x80
    jb      .r
    mov     esi, 0x80                   ; bounds of the second byte
    mov     edi, 0xBF
    mov     ecx, 2
    cmp     eax, 0xC2
    jb      .no
    cmp     eax, 0xE0
    jb      .seq
    lea     ecx, [rcx + 1]
    jne     .e
    mov     esi, 0xA0
.e: cmp     eax, 0xED
    jne     .e1
    mov     edi, 0x9F
.e1:
    cmp     eax, 0xF0
    jb      .seq
    inc     ecx
    cmp     eax, 0xF0
    jne     .f
    mov     esi, 0x90
.f: cmp     eax, 0xF4
    ja      .no
    jne     .seq
    mov     edi, 0x8F
.seq:
    lea     rdx, [r12 + rcx]
    cmp     rdx, r13
    ja      .no
    movzx   eax, byte [r12 + 1]
    cmp     eax, esi
    jb      .no
    cmp     eax, edi
    ja      .no
    mov     edx, 2
.rest:
    cmp     edx, ecx
    jae     .r
    movzx   eax, byte [r12 + rdx]
    inc     edx
    and     eax, 0xC0
    cmp     eax, 0x80
    je      .rest
.no:
    xor     ecx, ecx
.r: ret

; js_number: the number at the cursor, for node rbx: a whole one as it is, any other as Python's repr of the double
js_number:
    mov     r8, r12
    call    .peek
    cmp     eax, '-'
    jne     .int
    inc     r12
    call    .peek
.int:
    cmp     eax, '0'
    jne     .ds
    inc     r12
    jmp     .dot
.ds:
    call    .digits
.dot:
    xor     r9d, r9d
    call    .peek
    cmp     eax, '.'
    jne     .exp
    inc     r9d
    inc     r12
    call    .digits
.exp:
    call    .peek
    or      eax, 32
    cmp     eax, 'e'
    jne     .over
    inc     r9d
    inc     r12
    call    .peek
    cmp     eax, '+'
    je      .sign
    cmp     eax, '-'
    jne     .ed
.sign:
    inc     r12
.ed:
    call    .digits
.over:
    mov     rdx, r12
    sub     rdx, r8
    test    r9d, r9d
    jnz     .float
    cmp     rdx, 2                      ; -0 is 0
    jne     .put
    cmp     word [r8], '-0'
    jne     .put
    inc     r8
    dec     rdx
.put:
    mov     [rbx + N_TEXT], r8
    mov     [rbx + N_TEXTLEN], edx
    ret
.float:
    mov     rsi, r8
    call    py_float
    mov     [rbx + N_TEXT], rax
    mov     [rbx + N_TEXTLEN], edx
    ret
.peek:                                  ; -> eax = the byte there, 0: none
    xor     eax, eax
    cmp     r12, r13
    jae     .p
    movzx   eax, byte [r12]
.p: ret
.digits:
    mov     r10, r12
.d: call    .peek
    sub     eax, '0'
    cmp     eax, 10
    jae     .dd
    inc     r12
    jmp     .d
.dd:
    cmp     r12, r10
    je      js_bad
    ret

; py_float(rsi, rdx = a number as JSON has it) -> rax, rdx = repr of the double it is.  15 digits at most are the fewest
; that give their double back; more go through it (19 are read, and more only if the rest makes no difference)
py_float:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    xor     r14d, r14d                  ; minus
    cmp     byte [rsi], '-'
    jne     .split
    inc     r14d
    inc     rsi
    dec     rdx
.split:
    call    dec_split
    lea     r15, [rel s_zero]
    test    r12, r12
    jz      .word
    lea     rax, [r13 + 300]
    cmp     r12, 15
    ja      .through
    cmp     rax, 600
    jbe     .lay
.through:
    xor     edi, edi
    call    dec_double
    cmp     byte [rel v_more], 0
    je      .is
    push    rax
    mov     edi, 1
    call    dec_double
    pop     rcx
    cmp     rax, rcx
    jne     vm_number
.is:
    lea     r15, [rel s_zero]
    test    rax, rax
    jz      .word
    lea     r15, [rel s_infinity]
    mov     rcx, 0x7FF0000000000000
    cmp     rax, rcx
    je      .word
    mov     rdi, rax
    lea     rsi, [rel v_float]
    call    fmt_json64
    lea     rsi, [rel v_float]
    mov     rdx, rax
    sub     rdx, rsi
    call    dec_split
    jmp     .lay
.word:                                  ; r15 = {length, bytes}
    movzx   edx, byte [r15]
    add     rdx, r14
    call    pool_take
    push    rax
    mov     rdi, rax
    mov     byte [rdi], '-'
    add     rdi, r14
    movzx   ecx, byte [r15]
    lea     rsi, [r15 + 1]
    rep     movsb
    pop     rax
    jmp     .r
.lay:                                   ; r12 digits, the point after the r13th
    mov     edx, 340                    ; (17 digits, at most 16 zeros: far less)
    call    pool_take
    mov     r15, rax
    mov     rdi, rax
    mov     byte [rdi], '-'
    add     rdi, r14
    lea     rsi, [rel v_digits]
    lea     rax, [r13 - 1]              ; the exponent
    cmp     rax, 16
    jge     .e
    cmp     rax, -4
    jl      .e
    test    rax, rax
    jns     .big
    mov     word [rdi], '0.'
    add     rdi, 2
    mov     rcx, r13
    neg     rcx
    mov     al, '0'
    rep     stosb
    mov     rcx, r12
    rep     movsb
    jmp     .laid
.big:
    mov     rcx, r13
    cmp     r12, r13
    jg      .point
    mov     rcx, r12
    rep     movsb
    mov     rcx, r13
    sub     rcx, r12
    mov     al, '0'
    rep     stosb
    mov     word [rdi], '.0'
    add     rdi, 2
    jmp     .laid
.point:
    rep     movsb
    mov     byte [rdi], '.'
    inc     rdi
    mov     rcx, r12
    sub     rcx, r13
    rep     movsb
    jmp     .laid
.e: movsb
    mov     rcx, r12
    dec     rcx
    jz      .en
    mov     byte [rdi], '.'
    inc     rdi
    rep     movsb
.en:
    mov     word [rdi], 'e+'
    test    rax, rax
    jns     .es
    mov     byte [rdi + 1], '-'
    neg     rax
.es:
    add     rdi, 2
    mov     ecx, 10
    xor     edx, edx
    div     ecx
    mov     r8d, edx
    cmp     eax, 10
    jb      .e2
    xor     edx, edx
    div     ecx
    add     al, '0'
    stosb
    mov     eax, edx
.e2:
    add     al, '0'
    stosb
    lea     eax, [r8 + '0']
    stosb
.laid:
    mov     [rel v_pool_at], rdi
    mov     rax, r15
    mov     rdx, rdi
    sub     rdx, r15
.r: pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; dec_split(rsi, rdx = digits, point, exponent) -> v_digits, r12 = the first 19 at most, without zeros at either end, r13 = where
; the point stands after them; r12 = 0: zero
dec_split:
    lea     rdi, [rel v_digits]
    lea     r9, [rsi + rdx]
    xor     r12d, r12d
    xor     r13d, r13d
    xor     r8d, r8d                    ; past the point
    mov     byte [rel v_more], 0
.l: cmp     rsi, r9
    jae     .strip
    movzx   eax, byte [rsi]
    inc     rsi
    cmp     eax, '.'
    jne     .c
    mov     r8d, 1
    jmp     .l
.c: sub     eax, '0'
    cmp     eax, 10
    jae     .exp
    test    r12, r12
    jnz     .digit
    test    eax, eax
    jnz     .digit
    sub     r13, r8                     ; a zero in front of them all
    jmp     .l
.digit:
    inc     r13
    sub     r13, r8
    cmp     r12, 19
    jae     .more
    add     al, '0'
    mov     [rdi + r12], al
    inc     r12
    jmp     .l
.more:
    or      [rel v_more], al
    jmp     .l
.exp:                                   ; e, a sign, digits
    xor     ecx, ecx
    movzx   r10d, byte [rsi]
.x: cmp     rsi, r9
    jae     .xs
    movzx   eax, byte [rsi]
    inc     rsi
    sub     eax, '0'
    cmp     eax, 10
    jae     .x
    cmp     ecx, 100000
    ja      .x
    imul    ecx, ecx, 10
    add     ecx, eax
    jmp     .x
.xs:
    cmp     r10d, '-'
    jne     .plus
    neg     rcx
.plus:
    add     r13, rcx
.strip:
    test    r12, r12
    jz      .r
    cmp     byte [rdi + r12 - 1], '0'
    jne     .r
    dec     r12
    jmp     .strip
.r: ret

; dec_double(v_digits, r12, r13, rdi = 1: one more in the last digit) -> rax = the bits of the double nearest to it: strconv's eiselLemire64, on the table that fmt.asm
; has
dec_double:
    lea     rsi, [rel v_digits]
    xor     eax, eax
    xor     ecx, ecx
.d: movzx   edx, byte [rsi + rcx]
    sub     edx, '0'
    lea     rax, [rax + rax * 4]
    lea     rax, [rdx + rax * 2]
    inc     rcx
    cmp     rcx, r12
    jb      .d
    add     rax, rdi
    mov     r8, r13
    sub     r8, r12                     ; its power of ten
    cmp     r8, -348
    jl      .zero
    cmp     r8, 347
    jg      .inf
    bsr     rcx, rax
    xor     ecx, 63
    shl     rax, cl
    mov     rbx, rax                    ; the digits, up against bit 63
    imul    r9, r8, 217706
    sar     r9, 16
    add     r9, 64 + 1023
    sub     r9, rcx                     ; the exponent
    add     r8, 348
    shl     r8, 4
    lea     rcx, [rel pow10]
    add     r8, rcx
    mul     qword [r8 + 8]              ; rdx:rax
    mov     r10, rdx
    mov     r11, rax
    mov     ecx, edx
    and     ecx, 0x1FF
    cmp     ecx, 0x1FF
    jne     .round
    lea     rax, [r11 + rbx]
    cmp     rax, rbx
    jae     .round
    mov     rax, rbx
    mul     qword [r8]
    add     r11, rdx
    adc     r10, 0
    cmp     r11, -1                     ; a hair below: half way between two, of which 128 bits of the power are just short
    jne     .round
    add     rax, rbx
    adc     r11, 0
    adc     r10, 0
.round:
    mov     rcx, r10
    shr     rcx, 63
    lea     eax, [rcx + 9]
    xor     ecx, 1
    sub     r9, rcx
    jle     .small
    mov     ecx, eax
    mov     rax, r10
    shr     rax, cl
    mov     rdx, r10                    ; what goes
    neg     ecx
    shl     rdx, cl
    or      rdx, r11                    ; nothing: half way between two, or there: to the even one
    jnz     .up
    mov     edx, eax
    and     edx, 3
    cmp     edx, 1
    je      .cut
.up:
    mov     rdx, rax
    and     edx, 1
    add     rax, rdx
.cut:
    shr     rax, 1
    mov     rdx, rax
    shr     rdx, 53
    jz      .fits
    shr     rax, 1
    inc     r9
.fits:
    cmp     r9, 0x7FF
    jge     .inf
    shl     rax, 12
    shr     rax, 12
    shl     r9, 52
    or      rax, r9
    ret
.small:                                 ; below the least normal number: fewer digits, and no exponent
    lea     ecx, [rax + 2]
    sub     rcx, r9                     ; that much less of r10
    mov     rdx, r10
    xor     eax, eax
    cmp     rcx, 64
    ja      .zero
    je      .rest
    mov     rax, r10
    shr     rax, cl
    neg     ecx
    shl     rdx, cl                     ; what goes
.rest:
    mov     rcx, 1 << 63
    cmp     rdx, rcx
    jb      .least
    ja      .more
    test    r11, r11
    jnz     .more
    test    eax, 1
    jz      .least
.more:
    inc     rax
.least:
    ret
.zero:
    xor     eax, eax
    ret
.inf:
    mov     rax, 0x7FF0000000000000
    ret

; quoted(rsi, rdx): a text as a JSON string
quoted:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rsi                    ; what isn't written yet
    mov     r12, rsi
    lea     r13, [rsi + rdx]
    mov     rcx, rdx
    call    charge
    mov     al, '"'
    call    emit_byte
.l: cmp     r12, r13
    jae     .end
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, '"'
    je      .esc
    cmp     eax, '\'
    je      .esc
    cmp     eax, 0x20
    jae     .l
.esc:
    push    rax
    mov     rsi, rbx
    lea     rdx, [r12 - 1]
    sub     rdx, rbx
    call    emit
    pop     rax
    mov     rbx, r12
    lea     rdi, [rel s_esc]
    mov     word [rdi], '\u'
    mov     word [rdi + 2], '00'
    mov     edx, 2
    lea     rsi, [rel s_escapes]
    mov     ecx, 8
.k: cmp     al, [rsi + 8]
    je      .short
    inc     rsi
    dec     ecx
    jnz     .k
    mov     edx, eax
    shr     edx, 4
    add     edx, '0'
    mov     [rdi + 4], dl
    and     eax, 15
    lea     rcx, [rel s_hex]
    mov     al, [rcx + rax]
    mov     [rdi + 5], al
    mov     edx, 6
    jmp     .put
.short:
    mov     al, [rsi]
    mov     [rdi + 1], al
.put:
    mov     rsi, rdi
    call    emit
    jmp     .l
.end:
    mov     rsi, rbx
    mov     rdx, r13
    sub     rdx, rbx
    call    emit
    mov     al, '"'
    call    emit_byte
    pop     r13
    pop     r12
    pop     rbx
    ret

; dump(rdi = node): it as text, by v_mode: 0 as json.dumps writes it, 1 without spaces, 2 that with the names sorted, 3 with
; indent=4, 4 as Python's repr
dump:
    STEP
    push    rbx
    push    r12
    mov     rbx, rdi
    xor     eax, eax
    test    rdi, rdi
    jz      .kind
    mov     eax, [rbx + N_KIND]
.kind:
    cmp     eax, '{'
    je      .many
    cmp     eax, '['
    je      .many
    cmp     eax, '"'
    je      .text
    cmp     eax, '0'
    je      .number
    lea     rsi, [rel s_words]          ; {null, true, false}, as JSON and as Python have them
%if HAS(dump_4)
    cmp     dword [rel v_mode], 4
    jne     .w
    test    eax, eax
    jz      .r
    lea     rsi, [rel s_words + 18]
.w:
%endif
    xor     ecx, ecx
    cmp     eax, 't'
    je      .w1
    cmp     eax, 'f'
    jne     .w0
    add     rsi, 6
.w1:
    add     rsi, 6
.w0:
    movzx   edx, byte [rsi]
    inc     rsi
    call    emit
    jmp     .r
.number:
    mov     rsi, [rbx + N_TEXT]
    mov     edx, [rbx + N_TEXTLEN]
%if HAS(dump_4)
    cmp     dword [rel v_mode], 4
    jne     .n
    cmp     byte [rsi + rdx - 1], 'y'   ; Infinity is inf there
    jne     .n
    cmp     byte [rsi], '-'
    jne     .inf
    mov     al, '-'
    call    emit_byte
.inf:
    EMIT    "inf"
    jmp     .r
.n:
%endif
    call    emit
    jmp     .r
.text:
    mov     rsi, [rbx + N_TEXT]
    mov     edx, [rbx + N_TEXTLEN]
    call    .string
.r: pop     r12
    pop     rbx
    ret
.string:
%if HAS(dump_4)
    cmp     dword [rel v_mode], 4
    je      repr
%endif
    jmp     quoted
.many:
%if HAS(dump_2)
    cmp     dword [rel v_mode], 2
    jne     .order
    mov     rdi, rbx
    xor     esi, esi
    call    node_sort
.order:
%endif
    mov     eax, [rbx + N_KIND]
    call    emit_byte
    inc     dword [rel v_indent]
    mov     r12, [rbx + N_FIRST]
    test    r12, r12
    jz      .empty
.one:
    call    .line
    cmp     dword [rbx + N_KIND], '{'
    jne     .value
    mov     rsi, [r12 + N_KEY]
    mov     edx, [r12 + N_KEYLEN]
    call    .string
    mov     al, ':'
    call    emit_byte
    call    .space
.value:
    mov     rdi, r12
    call    dump
    mov     r12, [r12 + N_NEXT]
    test    r12, r12
    jz      .close
    mov     al, ','
    call    emit_byte
    cmp     dword [rel v_mode], 3
    je      .one
    call    .space
    jmp     .one
.close:
    dec     dword [rel v_indent]
    call    .line
    jmp     .last
.empty:
    dec     dword [rel v_indent]
.last:
    mov     eax, [rbx + N_KIND]
    add     eax, 2                      ; ] and } are two after [ and {
    call    emit_byte
    jmp     .r
.space:                                 ; but not in the short forms
    mov     eax, [rel v_mode]
    dec     eax
    cmp     eax, 1
    jbe     .q
    mov     al, ' '
    call    emit_byte
.q: ret
.line:                                  ; a new line and what stands in front of it
%if HAS(dump_3)
    cmp     dword [rel v_mode], 3
    jne     .q
    mov     al, 10
    call    emit_byte
    push    qword [rel v_indent]
.g: dec     dword [rsp]
    js      .g1
    EMIT    "    "
    jmp     .g
.g1:
    pop     rax
%endif
    ret

%if HAS(dump_4)
; repr(rsi, rdx): a text as Python's repr writes it.  r12 = cursor, r13 = end, r15 = the quote
repr:
    push    rbx
    push    r12
    push    r13
    push    r15
    mov     rbx, rsi
    mov     r12, rsi
    lea     r13, [rsi + rdx]
    mov     r15d, "'"
    xor     ecx, ecx                    ; 1: it has a ', 2: a "
.q: cmp     r12, r13
    jae     .quote
    STEP
    movzx   eax, byte [r12]
    inc     r12
    cmp     eax, "'"
    jne     .q2
    or      ecx, 1
.q2:
    cmp     eax, '"'
    jne     .q
    or      ecx, 2
    jmp     .q
.quote:
    mov     r12, rbx
    cmp     ecx, 1
    jne     .open
    mov     r15d, '"'
.open:
    mov     eax, r15d
    call    emit_byte
.l: cmp     r12, r13
    jae     .end
    movzx   eax, byte [r12]
    cmp     eax, r15d
    je      .slash
    cmp     eax, '\'
    je      .slash
    cmp     eax, 0x20
    jb      .control
    cmp     eax, 0x7F
    je      .control
    jae     .wide
    inc     r12
    jmp     .l
.slash:
    call    .flush
    mov     al, '\'
    call    emit_byte
    mov     rbx, r12
    inc     r12
    jmp     .l
.control:
    call    .flush
    movzx   eax, byte [r12]
    inc     r12
    mov     rbx, r12
    mov     ecx, 'n'
    cmp     eax, 10
    je      .letter
    mov     ecx, 'r'
    cmp     eax, 13
    je      .letter
    mov     ecx, 't'
    cmp     eax, 9
    je      .letter
.hex:                                   ; eax = a code point that can't be printed
    mov     ecx, 'x'
    mov     edx, 2
    cmp     eax, 0x100
    jb      .form
    mov     ecx, 'u'
    mov     edx, 4
    cmp     eax, 0x10000
    jb      .form
    mov     ecx, 'U'
    mov     edx, 8
.form:
    lea     rdi, [rel s_esc]
    mov     byte [rdi], '\'
    mov     [rdi + 1], cl
    lea     rsi, [rel s_hex]
    mov     ecx, edx
.h: mov     r8d, eax
    and     r8d, 15
    mov     r8b, [rsi + r8]
    mov     [rdi + rcx + 1], r8b
    shr     eax, 4
    dec     ecx
    jnz     .h
    add     edx, 2
    jmp     .put
.letter:
    lea     rdi, [rel s_esc]
    mov     byte [rdi], '\'
    mov     [rdi + 1], cl
    mov     edx, 2
.put:
    mov     rsi, rdi
    call    emit
    jmp     .l
.wide:
    call    utf8_here                   ; (every text is UTF-8)
    test    ecx, ecx
    jz      vm_limit
    movzx   eax, byte [r12]
    mov     edx, 0x7F
    shr     edx, cl
    and     eax, edx
    mov     edx, 1
.bits:
    shl     eax, 6
    movzx   esi, byte [r12 + rdx]
    and     esi, 63
    or      eax, esi
    inc     edx
    cmp     edx, ecx
    jb      .bits
    mov     r8d, eax
    mov     r9d, ecx
    call    printable
    jc      .hidden
    add     r12, r9
    jmp     .l
.hidden:
    push    r8
    push    r9
    call    .flush
    pop     r9
    pop     rax
    add     r12, r9
    mov     rbx, r12
    jmp     .hex
.end:
    call    .flush
    mov     eax, r15d
    call    emit_byte
    pop     r15
    pop     r13
    pop     r12
    pop     rbx
    ret
.flush:
    mov     rsi, rbx
    mov     rdx, r12
    sub     rdx, rbx
    jmp     emit

; printable(eax = code point) -> CF: it is not.  Keeps r8, r9
printable:
    sub     rbp, 32
    js      vm_limit
    lea     rsi, [rel tr_print]
    xor     r10d, r10d                  ; 1: the run at hand can be printed
.run:
    lea     rcx, [rel tr_print_end]
    cmp     rsi, rcx
    jae     .no
    xor     edx, edx
    xor     ecx, ecx
.b: movzx   edi, byte [rsi]
    inc     rsi
    mov     r11d, edi
    and     r11d, 127
    shl     r11d, cl
    or      edx, r11d
    add     ecx, 7
    test    edi, 128
    jnz     .b
    cmp     eax, edx
    jb      .in
    sub     eax, edx
    xor     r10d, 1
    jmp     .run
.in:
    test    r10d, r10d
    jz      .no
    clc
    ret
.no:
    stc
    ret
%endif

; ---- the program as the engine reads it (server/toolcalls.go pack) ----

; entry(rdi = entries, rsi = how many, ecx = the most) -> rdi = a new one for the text at r14
entry:
    mov     eax, [rsi]
    cmp     eax, ecx
    jae     vm_limit
    inc     dword [rsi]
    imul    eax, eax, PE_SIZE
    add     rdi, rax
    mov     rax, [r14]
    mov     [rdi + PE_TEXT], rax
    mov     rax, [r14 + 8]
    mov     [rdi + PE_LEN], eax
    mov     dword [rdi + PE_NEXT], 0
    mov     dword [rdi + PE_FLAGS], 0
    mov     eax, [rel v_state]
    mov     [rdi + PE_STATE], eax
    ret

; entries_sort(rdi = entries, esi = how many, edx = 1: by state and then by the bytes of their texts, 0: by state)
entries_sort:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13d, edx
    imul    ebx, esi, PE_SIZE
    add     rbx, rdi                    ; the end
    lea     r8, [rdi + PE_SIZE]         ; the next one to put in
.one:
    cmp     r8, rbx
    jae     .r
    mov     r14, [r8]
    mov     r15, [r8 + 8]
    mov     r11, [r8 + 16]
    mov     r9, r8
.back:                                  ; r9 = its place so far
    cmp     r9, r12
    jbe     .put
    STEP
    mov     eax, [r9 - PE_SIZE + PE_STATE]
    mov     rcx, r11
    shr     rcx, 32
    cmp     eax, ecx
    jb      .put
    ja      .move
    test    r13d, r13d
    jz      .put
    mov     rsi, [r9 - PE_SIZE + PE_TEXT]
    mov     rdi, r14
    mov     eax, [r9 - PE_SIZE + PE_LEN]
    mov     edx, r15d
    mov     ecx, eax
    cmp     ecx, edx
    cmova   ecx, edx
    cmp     eax, eax
    repe    cmpsb                       ; (rsi against rdi)
    jne     .cmp
    cmp     eax, edx
.cmp:
    jbe     .put
.move:
    movups  xmm1, [r9 - PE_SIZE]
    mov     rax, [r9 - 8]
    movups  [r9], xmm1
    mov     [r9 + 16], rax
    sub     r9, PE_SIZE
    jmp     .back
.put:
    mov     [r9], r14
    mov     [r9 + 8], r15
    mov     [r9 + 16], r11
    add     r8, PE_SIZE
    jmp     .one
.r: pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; rule_program() -> rax, rdx
rule_program:
    ENTER_
    mov     [rel v_sp], rsp
    mov     rbp, [rel v_steps]
    call    pack
    mov     [rel v_steps], rbp
    LEAVE_
; pack: rbx = where the next word goes, r12 = the texts, r13 = their end, r15 = the head, r14 = the entry at hand; on the stack [0]
; how many states are done
pack:
    push    rax
    lea     rdi, [rel g_texts]
    mov     esi, [rel g_ntexts]
    mov     edx, 1
    call    entries_sort
    lea     rdi, [rel g_named]
    mov     esi, [rel g_nnamed]
    xor     edx, edx
    call    entries_sort
    imul    edx, [rel g_nstates], 20
    mov     eax, [rel g_ntexts]
    add     eax, [rel g_nnamed]
    shl     eax, 4
    add     edx, eax
    imul    eax, [rel g_nvalues], 12
    add     edx, eax
    add     edx, 32
    call    pool_take
    mov     r15, rax
    lea     r12, [rax + rdx]
    mov     r13, r12
    mov     dword [rel g_nstrings], 0
    mov     dword [rax], 1
    mov     ecx, [rel g_nstates]
    mov     [rax + 4], ecx
    mov     ecx, [rel g_ntexts]
    mov     [rax + 8], ecx
    mov     ecx, [rel g_nnamed]
    mov     [rax + 12], ecx
    mov     ecx, [rel g_nvalues]
    mov     [rax + 16], ecx
    mov     qword [rax + 24], 0
    ; the texts are numbered as the server does it: state by state its texts, then its tokens
    xor     r14d, r14d                  ; texts done
    xor     r11d, r11d                  ; tokens done
    xor     r10d, r10d                  ; states done
.state:
    cmp     r10d, [rel g_nstates]
    jae     .controls
    imul    eax, r10d, 20
    lea     rbx, [r15 + rax + 32]
    lea     rcx, [rel g_states]
    mov     eax, [rcx + r10 * 4]
    mov     [rbx], eax
    mov     [rbx + 4], r14d
    mov     [rbx + 12], r11d
.texts:
    cmp     r14d, [rel g_ntexts]
    jae     .texts_done
    imul    eax, r14d, PE_SIZE
    lea     rsi, [rel g_texts]
    add     rsi, rax
    cmp     [rsi + PE_STATE], r10d
    jne     .texts_done
    imul    eax, [r15 + 4], 20
    mov     ecx, r14d
    shl     ecx, 4
    add     eax, ecx
    lea     rdi, [r15 + rax + 32]
    call    .entry
    inc     r14d
    jmp     .texts
.texts_done:
    mov     eax, r14d
    sub     eax, [rbx + 4]
    mov     [rbx + 8], eax
.toks:
    cmp     r11d, [rel g_nnamed]
    jae     .toks_done
    call    .named
    cmp     [rsi + PE_STATE], r10d
    jne     .toks_done
    call    .entry
    inc     r11d
    jmp     .toks
.toks_done:
    mov     eax, r11d
    sub     eax, [rbx + 12]
    mov     [rbx + 16], eax
    inc     r10d
    jmp     .state
.controls:
    cmp     r11d, [rel g_nnamed]
    jae     .values
    call    .named
    call    .entry
    inc     r11d
    jmp     .controls
.values:
    call    .named                      ; (rdi = behind the tokens)
    mov     rbx, rdi
    xor     r14d, r14d
.v: cmp     r14d, [rel g_nvalues]
    jae     .done
    imul    eax, r14d, PE_SIZE
    lea     rsi, [rel g_values]
    add     rsi, rax
    call    .string
    mov     [rbx], eax
    mov     eax, [rsi + PE_LEN]
    mov     [rbx + 4], eax
    mov     eax, [rsi + PE_FLAGS]
    mov     [rbx + 8], eax
    add     rbx, 12
    inc     r14d
    jmp     .v
.done:
    mov     rax, r13
    sub     rax, r12
    mov     [r15 + 20], eax
    mov     [rel v_pool_at], r13
    mov     rax, r15
    mov     rdx, r13
    sub     rdx, r15
    pop     rcx
    ret
.named:                                 ; rsi = token r11's entry, rdi = its place
    imul    eax, r11d, PE_SIZE
    lea     rsi, [rel g_named]
    add     rsi, rax
    imul    eax, [r15 + 4], 20
    mov     ecx, [r15 + 8]
    add     ecx, r11d
    shl     ecx, 4
    add     eax, ecx
    lea     rdi, [r15 + rax + 32]
    ret
.entry:                                 ; rsi -> rdi: {its text's place, length, next, flags}
    push    rdi
    call    .string
    pop     rdi
    mov     [rdi], eax
    mov     eax, [rsi + PE_LEN]
    mov     [rdi + 4], eax
    mov     rax, [rsi + PE_NEXT]        ; (and PE_FLAGS)
    mov     [rdi + 8], rax
    ret
.string:                                ; rsi = an entry -> eax = its text's place among the texts, each there once
    push    rsi
    push    r10
    mov     r8, rsi
    lea     r9, [rel g_strings]         ; {place, length}
    mov     r10d, [rel g_nstrings]
.s: test    r10d, r10d
    jz      .new
    STEP
    mov     ecx, [r8 + PE_LEN]
    cmp     [r9 + 4], ecx
    jne     .sn
    mov     edi, [r9]
    add     rdi, r12
    mov     rsi, [r8 + PE_TEXT]
    call    same_bytes
    test    eax, eax
    jnz     .old
.sn:
    add     r9, 8
    dec     r10d
    jmp     .s
.new:
    inc     dword [rel g_nstrings]
    mov     rax, r13
    sub     rax, r12
    mov     [r9], eax
    mov     ecx, [r8 + PE_LEN]
    mov     [r9 + 4], ecx
    mov     rdx, [rel v_kept]
    sub     rdx, r13
    cmp     rdx, rcx
    jb      vm_limit
    mov     rdi, r13
    mov     rsi, [r8 + PE_TEXT]
    rep     movsb
    mov     r13, rdi
.old:
    mov     eax, [r9]
    pop     r10
    pop     rsi
    ret

; ---- the model file's own text ----

; rule_template: server/internal/rules/template.go, Find and Text
rule_template:
%if HAS(own)
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    and     rsp, -16
    lea     rbx, [rdi + rsi]            ; its end
    lea     r12, [rel rule_own + 16]
    xor     eax, eax
    mov     [r12 - 16], rax
    mov     [r12 - 8], rax
    lea     r8, [rel tr_own + 1]
    movzx   edx, byte [r8 - 1]
    mov     r9, rdi
.at:
    lea     rax, [r9 + rdx]
    cmp     rax, rbx
    ja      .r
    mov     rsi, r8
    mov     rdi, r9
    mov     ecx, edx
    inc     r9
    repe    cmpsb
    jne     .at
.piece:                                 ; rdi: behind it, or behind a piece
    call    .space
    lea     rax, [rdi + 3]
    cmp     rax, rbx
    ja      .end
    cmp     word [rdi], '{{'
    jne     .end
    cmp     byte [rdi + 2], '-'
    jne     .end
    mov     rdi, rax
    call    .space
    cmp     rdi, rbx
    jae     .r
    mov     cl, [rdi]                   ; the quote
    cmp     cl, '"'
    je      .text
    cmp     cl, "'"
    jne     .r
.text:
    inc     rdi
    cmp     rdi, rbx
    jae     .r
    mov     al, [rdi]
    cmp     al, cl
    je      .close
    cmp     al, '\'
    jne     .put
    inc     rdi
    cmp     rdi, rbx
    jae     .r
    cmp     byte [rdi], 'n'
    jne     .r
    mov     al, 10
.put:
    lea     rdx, [rel rule_own + 16 + RULE_OWN_MAX]
    cmp     r12, rdx
    jae     .r
    mov     [r12], al
    inc     r12
    jmp     .text
.close:
    inc     rdi
    call    .space
    cmp     rdi, rbx
    jae     .r
    cmp     byte [rdi], '-'
    jne     .brace
    inc     rdi
.brace:
    lea     rax, [rdi + 2]
    cmp     rax, rbx
    ja      .r
    cmp     word [rdi], '}}'
    jne     .r
    mov     rdi, rax
    jmp     .piece
.end:
    lea     rcx, [rel rule_own + 16]
    sub     r12, rcx
    mov     [rcx - 8], r12
    cmp     r12, RULE_OWN
    jne     .r
    lea     rdi, [rel v_sha]
    call    sha256_init
    lea     rdi, [rel v_sha]
    lea     rsi, [rel rule_own + 16]
    mov     rdx, r12
    call    sha256_update
    lea     rdi, [rel v_sha]
    lea     rsi, [rel v_own_sum]
    call    sha256_final
    lea     rsi, [rel tr_own + 1]
    movzx   eax, byte [rsi - 1]
    add     rsi, rax
    lea     rdi, [rel v_own_sum]
    mov     ecx, 32
    repe    cmpsb
    jne     .r
    mov     [rel rule_own], r12
.r: lea     rsp, [rbp - 16]
    pop     r12
    pop     rbx
    pop     rbp
    ret
.space:
    cmp     rdi, rbx
    jae     .spaced
    mov     al, [rdi]
    cmp     al, ' '
    je      .one
    cmp     al, 9
    je      .one
    cmp     al, 10
    je      .one
    cmp     al, 13
    jne     .spaced
.one:
    inc     rdi
    jmp     .space
.spaced:
%endif
    ret

; ---- the requests ----

; rule_open
rule_open:
    push    rbx
    push    r12
    sub     rsp, 8
    mov     rbx, rdi
    mov     rax, [rel v_mem]
    mov     [rel v_node_at], rax
    mov     rcx, rax
    call    rule_nodes
    imul    rdi, rax, N_SIZE
    add     rdi, rcx
    mov     [rel v_pool], rdi
    mov     [rel v_pool_at], rdi
    SIZE_OF rcx, RULE_POOL, 2
    add     rdi, rcx
    mov     [rel v_kept], rdi
    SIZE_OF rcx, RULE_KEPT, 1
    add     rdi, rcx
    mov     [rel v_msgs], rdi           ; (rule_frame's table)
    shr     rax, 1
    mov     [rel v_msgs_most], rax
    SIZE_OF rax, RULE_STEPS, 4
    mov     [rel v_steps], rax
    lea     rdi, [rel v_vars]
    xor     esi, esi
    mov     edx, RV_COUNT * 16
    call    k_memset
    lea     rcx, [rel v_vars]
    mov     rax, [rbx + TL_PARALLEL]
    mov     [rcx + RV_parallel * 16], rax
    mov     qword [rcx + RV_most * 16], 0x7fffffff
    mov     rax, [rbx + TL_FAMILY]
    mov     [rcx + RV_family * 16], rax
    mov     rax, [rbx + TL_THINK]
    mov     [rcx + RV_think * 16], rax
    mov     rax, [rbx + TL_IDS]
    mov     [rel v_ids], rax
    mov     rax, [rbx + TL_DATE]
    mov     [rcx + RV_date * 16], rax
    mov     qword [rcx + RV_date * 16 + 8], 10
    lea     rax, [rel rule_own + 16]
    mov     [rcx + RV_how * 16], rax
    mov     rax, [rel rule_own]
    mov     [rcx + RV_how * 16 + 8], rax
    mov     edx, [rbx + TL_CLASS]       ; what a template of Qwen3 and after it is like, as READY says it
    xor     eax, eax
    cmp     edx, 6
    cmova   edx, eax
    lea     rax, [rel tl_class]
    movzx   edx, byte [rax + rdx]
    mov     eax, edx
    and     eax, 1
    mov     [rcx + RV_thinknl * 16], rax
    shr     edx, 1
    mov     eax, edx
    and     eax, 1
    mov     [rcx + RV_nothink * 16], rax
    shr     edx, 1
    mov     eax, edx
    and     eax, 1
    mov     [rcx + RV_keep * 16], rax
    shr     edx, 1
    mov     eax, edx
    and     eax, 1
    mov     [rcx + RV_efforts * 16], rax
    shr     edx, 1
    mov     [rcx + RV_coder * 16], rdx
    mov     rdi, [rbx + TL_EFFORT]
    test    rdi, rdi
    jz      .values
    mov     [rcx + RV_effort * 16], rdi
    call    k_strlen
    lea     rcx, [rel v_vars]
    mov     [rcx + RV_effort * 16 + 8], rax
.values:
    xor     r12d, r12d
.value:                                 ; the request's own: their JSON
    mov     ecx, r12d
    shl     ecx, 4
    mov     rdi, [rbx + rcx + TL_RAW]
    mov     rsi, [rbx + rcx + TL_RAW + 8]
    test    rsi, rsi
    jz      .none
    call    read_raw
    cmp     eax, 1
    je      .refused
    mov     eax, 3
    test    rdx, rdx
    jz      .r
    lea     rcx, [rel tl_vars]
    movzx   ecx, byte [rcx + r12]
    shl     ecx, 4
    lea     rax, [rel v_vars]
    mov     [rax + rcx], rdx
.none:
    inc     r12d
    cmp     r12d, TL_VALUES
    jb      .value
    mov     edi, RF_check
    call    run
    cmp     eax, 1
    jae     .refused
    mov     eax, edx
    jmp     .r
.refused:
    mov     rdx, [rel v_code]
    mov     rcx, [rel v_param]
    mov     r8, [rel v_why]
    mov     eax, 2
.r: add     rsp, 8
    pop     r12
    pop     rbx
    ret

; read_raw(rdi, rsi = JSON, its length) -> eax = 0 and rdx = the value, 0: it is none; 1: past a limit
read_raw:
    ENTER_
    mov     [rel v_sp], rsp
    mov     rbp, [rel v_steps]
    mov     rdx, rsi
    mov     rsi, rdi
    call    json_read
    mov     rdx, rax
    xor     eax, eax
    jmp     vm_exit

; rule_frame
rule_frame:
    push    rbx
    push    r12
    push    r13
    mov     r12, rsi
    mov     r13, rdx
    call    rule_open
    cmp     eax, 1
    jne     .no
    xor     eax, eax
    mov     [rel g_nstates], eax
    mov     [rel g_ntexts], eax
    mov     [rel g_nnamed], eax
    mov     [rel g_nvalues], eax
    mov     [rel v_segs], eax
    mov     [rel v_open], rax
    mov     [rel v_toks], rax
    mov     [rel v_shown], rax
    mov     [rel v_out], r12
    mov     [rel v_out_end], r13
    mov     edi, RF_program
    call    run
    test    eax, eax
    jnz     .ended
    mov     edi, RF_prompt
    call    run
    test    eax, eax
    jnz     .dropped
    test    edx, edx
    jnz     .messages
    call    seg_close                   ; (it takes no more room)
    mov     edx, [rel v_segs]
    mov     rax, [rel v_out]
    jmp     .r
.dropped:                               ; nobody needs the outline: without it, where it's in the way
    mov     rcx, [rel v_shown]
    test    rcx, rcx
    jz      .ended
    mov     edx, [rel v_nshown]
    mov     rax, rcx
    jmp     .r
.ended:
    mov     r8, [rel v_why]
    mov     rdx, [rel v_code]
    mov     rcx, [rel v_param]
    cmp     eax, 1
    je      .refused
    xor     eax, eax
    jmp     .r
.no:                                    ; (it was read once before: nothing but a limit can come of it now)
    lea     r8, [rel s_limit]
.refuse:
    xor     edx, edx
.refused:
    mov     rax, -1
    jmp     .r
.messages:                              ; msgs, for chat_render
    lea     rbx, [rel v_vars]
    mov     rbx, [rbx + RV_msgs * 16]
    mov     rbx, [rbx + N_FIRST]
    mov     r12, [rel v_msgs]
    xor     r13d, r13d
.m: test    rbx, rbx
    jz      .all
    cmp     r13, [rel v_msgs_most]
    jae     .no_r
    mov     rdi, rbx
    lea     rsi, [rel s_role]
    mov     edx, 4
    call    node_named
    mov     ecx, ROLE_SYSTEM
    mov     al, [rax]                   ; system, user, assistant
    cmp     al, 's'
    je      .role
    mov     ecx, ROLE_USER
    cmp     al, 'u'
    je      .role
    mov     ecx, ROLE_ASSISTANT
.role:
    mov     [r12 + MSG_ROLE], rcx
    mov     rdi, rbx
    lea     rsi, [rel s_content]
    mov     edx, 7
    call    node_named
    mov     [r12 + MSG_TEXT], rax
    mov     [r12 + MSG_LEN], rdx
    add     r12, MSG_SIZE
    inc     r13d
    mov     rbx, [rbx + N_NEXT]
    jmp     .m
.no_r:
    lea     r8, [rel s_many]
    jmp     .refuse
.all:
    mov     edx, r13d
    mov     rcx, [rel v_msgs]
    mov     eax, 1
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; node_named(rdi = one of our own objects, rsi, rdx = a name) -> rax, rdx = that member's text, or none
node_named:
    push    rbp
    mov     rbp, 1 << 20                ; (node_find counts: an object of ours has five members)
    call    node_find
    pop     rbp
    xor     edx, edx
    test    rax, rax
    jz      .none
    mov     edx, [rax + N_TEXTLEN]
    mov     rax, [rax + N_TEXT]
    test    rax, rax
    jnz     .r
.none:
    lea     rax, [rel s_none]
.r: ret

; rule_lists
rule_lists:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    lea     rax, [rel v_vars]
    mov     rbx, [rax + RV_funcs * 16]
    test    rbx, rbx
    jz      .names
    mov     rbx, [rbx + N_FIRST]
.name:
    test    rbx, rbx
    jz      .names
    mov     rdi, rbx
    lea     rsi, [rel s_name]
    mov     edx, 4
    call    node_named
    mov     rsi, rax
    call    .put
    mov     rbx, [rbx + N_NEXT]
    jmp     .name
.names:
    call    .end
    mov     r14, r12
    lea     rbx, [rel g_named]
    mov     r15d, [rel g_nnamed]
.control:
    dec     r15d
    js      .controls
    mov     rsi, [rbx + PE_TEXT]
    mov     edx, [rbx + PE_LEN]
    call    .put
    add     rbx, PE_SIZE
    jmp     .control
.controls:
    call    .end
    push    r12
    lea     rbx, [rel g_texts]
    mov     r15d, [rel g_ntexts]
.text:                                  ; those of the states whose text is free
    dec     r15d
    js      .texts
    mov     eax, [rbx + PE_STATE]
    lea     rcx, [rel g_states]
    test    dword [rcx + rax * 4], 1
    jz      .next
    mov     rsi, [rbx + PE_TEXT]
    mov     edx, [rbx + PE_LEN]
    call    .put
.next:
    add     rbx, PE_SIZE
    jmp     .text
.texts:
    call    .end
    pop     rdx
    xor     eax, eax
    test    r12, r12
    cmovnz  rax, r14
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.put:                                   ; rsi, edx: one more, if there is room; r12 = 0: there was none
    test    r12, r12
    jz      .r
    lea     rax, [r12 + rdx + 2]
    cmp     rax, r13
    ja      .full
    mov     [r12], dx
    lea     rdi, [r12 + 2]
    mov     ecx, edx
    rep     movsb
    mov     r12, rdi
.r: ret
.end:
    test    r12, r12
    jz      .r
    lea     rax, [r12 + 2]
    cmp     rax, r13
    ja      .full
    mov     word [r12], 0xFFFF
    mov     r12, rax
    ret
.full:
    xor     r12d, r12d
    ret

section .rodata
s_no_mem:       db "http: no memory for the rules for tools", 10, 0
s_inv:          db "invalid_value", 0
s_messages:     db "messages", 0
s_limit:        db "the functions, calls and results in this request are more than one request may have", 0
s_number:       db "a number in the functions or calls has more digits than are read here", 0
s_many:         db "too many messages or functions", 0
s_hex:          db "0123456789abcdef"
s_escapes:      db '"\/bfnrt', '"\/', 8, 12, 10, 13, 9
s_quote:        db '<|"|>', 0xFF
s_words:        db 4, "null", 0, 4, "true", 0, 5, "false", 4, "None", 0, 4, "True", 0, 5, "False"
s_zero:         db 3, "0.0"
s_infinity:     db 8, "Infinity"
s_role:         db "role"
s_content:      db "content"
s_name:         db "name"
s_none:         db 0
tl_vars:        db RV_tools, RV_choose, RV_functions, RV_functioncall, RV_given
tl_class:       db 0, 1, 2, 1 | 4, 1 | 4 | 8, 2 | 16, 2 | 32    ; thinknl 1, nothink 2, keep 4, efforts 8, coder 16 (1) or 32 (2)

section .bss
alignb 16
v_vars:         resb RV_COUNT * 16
v_stack:        resb RULE_STACK * 16
v_stack_end:
v_frames:       resb RULE_DEPTH * 32    ; per call: where it goes on, whose variables, its first instruction
v_cap_at:       resq RULE_CAPS
v_mem:          resq 1                  ; the nodes, the pool, what cap collects
v_node_at:      resq 1
v_pool:         resq 1
v_pool_at:      resq 1
v_kept:         resq 1
v_kept_at:      resq 1
v_msgs:         resq 1                  ; the messages for chat_render, and how many there is room for
v_msgs_most:    resq 1
v_steps:        resq 1
v_sp:           resq 1                  ; run's stack: past a limit it is left at once
v_json_sp:      resq 1                  ; json_read's
v_ids:          resq 1
v_code:         resq 1
v_param:        resq 1
v_why:          resq 1
v_out:          resq 1                  ; the segments: where the next byte goes, their end,
v_out_end:      resq 1
v_shown:        resq 1                  ; and where it begins, or 0
v_open:         resq 1                  ; the one that is being written, or 0,
v_toks:         resq 1                  ; one of tokens that may go on, or 0
v_segs:         resd 1
v_nshown:       resd 1                  ; the segments in front of the outline,
v_depth:        resd 1
v_caps:         resd 1
v_mode:         resd 1
v_indent:       resq 1
v_state:        resd 1
g_nstates:      resd 1
g_ntexts:       resd 1
g_nnamed:       resd 1
g_nvalues:      resd 1
g_nstrings:     resd 1
v_byte:         resb 1
v_more:         resb 1                  ; digits that dec_split left out: not 0 when one of them isn't 0
s_esc:          resb 14
alignb 8
v_digits:       resb 64
v_float:        resb 64
v_sha:          resb SHA_SIZE
v_own_sum:      resb 32
alignb 16
rule_own:       resb 16 + RULE_OWN_MAX  ; rule_template
g_states:       resd PG_STATES
g_texts:        resb PG_TEXTS * PE_SIZE
g_named:        resb PG_NAMED * PE_SIZE
g_values:       resb PG_VALUES * PE_SIZE
g_strings:      resq PG_TEXTS + PG_NAMED + PG_VALUES
