; parts_mtp.inc -- parts.inc: a model whose guessing layer (mtp.inc) lies in a file of its own (--mtp FILE: mtp-NAME.gguf; docs/USAGE.md,
; "The model's own guessing layer").  It is one more file behind the model's: of its tensors the front has the layer's
; (blk.N.*, N the model's block_count), of its keys none, and the model's say what a file with the layer inside says.  So the
; loader sees such a file, and nothing behind it knows of two.  aarch64/parts_mtp.inc is the same.
;
; Before that the file is held against the model: mtp_rules.inc has what is asked and what is said.  Its tensors come from the gate's
; records, and the front goes through the gate again, as all of the model does: a file that changes meanwhile does no harm.
%define MF_NAME         128             ; bytes of a key's name that is made here
%define MF_SHOWN        64              ; of one that is said
%define MF_WIDE         32768           ; values of a row at most (model_rules.inc: embedding_length)
%macro MT_NOTE 0+
%endmacro
%macro MT_ARCH 1
%if MT_PASS == 1
%strlen mt_n %1
    db mt_n, %1
%endif
%endmacro
%macro MT_COUNTS 1
%if MT_PASS == 2
%strlen mt_n %1
    db mt_n, %1
%endif
%endmacro
%macro MT_NUM 2
%if MT_PASS == 0
%xdefine %1 %2
%endif
%endmacro
%macro MT_ALIKE 2
%if MT_PASS == 3
    dd %1, %2
%endif
%endmacro
%macro MT_SAY 2
%if MT_PASS == 4
mf_r_%1: db %2, 10, 0
%endif
%endmacro
%macro MT_LINE 2
%if MT_PASS == 4
mf_e_%1: db %2, 10, 0
%endif
%endmacro
%assign MT_PASS 0
%include "mtp_rules.inc"

section .text

; mf_look(ebp = the number that the file gets among the model's, rdi = STAT_SIZE bytes) -> rax = 0, or the error line.  Its row of
; pt_tab is filled in, pt_found and pt_bytes count what the front gets of it.
; r12 = the model's first file, r13 = this one, r14 = where its bytes end, rbx = its row, then a record.
mf_look:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15                         ; 5 pushes + ret = 48
    mov     r15, rdi
    mov     dword [rel mf_small], 0
    ; what the model says of itself
    mov     r12, [rel pt_tab + PT_MAP]
    mov     rdi, r12
    mov     rsi, r12
    add     rsi, [rel pt_tab + PT_SIZE]
    mov     [rel mf_end], rsi
    lea     rdx, [rel mf_s_arch]
    mov     ecx, mf_s_arch_n
    call    mf_key
    test    rax, rax
    jz      .kind
    cmp     edx, 8
    jne     .kind
%if GMM_ON
    push    rax
    push    rax
    lea     rdi, [rax + 8]              ; a small model of its own for this family (gemma_mtp.inc)
    mov     rsi, [rax]
    call    gmm_is
    mov     [rel mf_small], eax
    test    eax, eax
    pop     rax
    pop     rax
    jnz     .emb
%endif
%ifdef GMM_UNREAD
    lea     r8, [rel mf_e_GEMMA]        ; (gpu/vfio/cpuparts.asm)
    cmp     qword [rax], 6
    jne     .not_gemma
    cmp     dword [rax + 8], 'gemm'
    jne     .not_gemma
    cmp     word [rax + 12], 'a4'
    je      .line
.not_gemma:
%endif
    lea     r10, [rel mf_archs]
.arch:
    movzx   ecx, byte [r10]
    test    ecx, ecx
    jz      .kind
    inc     r10
    cmp     rcx, [rax]
    jne     .arch_no
    lea     rdi, [rax + 8]
    mov     rsi, r10
    mov     r8, rcx
    repe    cmpsb
    mov     rcx, r8
    je      .arch_is
.arch_no:
    add     r10, rcx
    jmp     .arch
.arch_is:
    mov     [rel mf_an], rcx            ; the families' own keys begin with "NAME."
    lea     rdi, [rel mf_name]
    mov     rsi, r10
    rep     movsb
    mov     byte [rdi], '.'
    mov     rdi, r12
    lea     r10, [rel mf_counts + 1]
    movzx   ecx, byte [rel mf_counts]
    call    mf_own
    test    rax, rax
    jz      .kind
    cmp     edx, 4                      ; (the gate: a UINT32 from 1 to 255)
    jne     .kind
    mov     ecx, [rax]
    mov     [rel mf_layers], ecx
    sub     rax, r12
    mov     [rel mf_at_bc], rax
    movzx   ecx, byte [rel mf_counts]
    lea     r10, [rel mf_counts + 1]
    add     r10, rcx
    movzx   ecx, byte [r10]
    inc     r10
    mov     rdi, r12
    call    mf_own
    xor     ecx, ecx
    test    rax, rax
    jz      .none_yet
    cmp     dword [rax], 0              ; (the gate: 32 bits)
    lea     r8, [rel mf_e_TWO]
    jne     .line
    mov     rcx, rax
    sub     rcx, r12
.none_yet:
    mov     [rel mf_at_nx], rcx
%if PART_STEP > 1
    mov     rdi, r12
    mov     rsi, [rel mf_end]
    lea     rdx, [rel mf_s_align]
    mov     ecx, mf_s_align_n
    call    mf_key
    mov     rcx, rax
    sub     rcx, r12
    test    rax, rax
    cmovz   rcx, rax
    mov     [rel mf_at_al], rcx
%endif
    ; its embedding, in whichever of its files
.emb:
    mov     qword [rel mf_emb], 0
    lea     rbx, [rel pt_tab]
.model:
    mov     rdi, [rbx + PT_MAP]
    test    rdi, rdi
    jz      .model_next
    mov     rsi, [rbx + PT_SIZE]
    xor     edx, edx
    xor     ecx, ecx
    call    gate_memory
    test    rax, rax
    jnz     .ret
    call    mf_find_emb
    jz      .model_next
    mov     rcx, [rbx + PT_MAP]
    add     rcx, [rax + GR_AT]
    mov     [rel mf_emb], rcx
    mov     ecx, [rax + GR_TYPE]
    mov     [rel mf_embt], ecx
    mov     rcx, [rax + GR_NE]
    mov     [rel mf_embd], rcx
    mov     rcx, [rax + GR_NE + 8]
    mov     [rel mf_embd + 8], rcx
    jmp     .open
.model_next:
    add     rbx, PT_N
    mov     eax, [rel pt_n]
    shl     eax, 6
    lea     rcx, [rel pt_tab]
    add     rcx, rax
    cmp     rbx, rcx
    jb      .model
    ; the file
.open:
    mov     ebx, ebp
    shl     rbx, 6
    lea     rcx, [rel pt_tab]
    add     rbx, rcx
    mov     rdi, rbx
    xor     eax, eax
    mov     ecx, PT_N / 8
    rep     stosq
    mov     rdi, [rel g_mtp_path]
    call    sys_openat_ro
    lea     rsi, [rel mf_r_OPEN]
    test    rax, rax
    js      .fail
    lea     ecx, [rax + 1]
    mov     [rbx + PT_FD], rcx
    lea     ecx, [rbp + 1]
    mov     [rel pt_n], ecx
    mov     [rel mf_n], ecx
    mov     edi, eax
    mov     rsi, r15
    call    sys_fstat
    lea     rsi, [rel mf_r_OPEN]
    test    rax, rax
    js      .fail
    mov     rax, [r15 + STAT_ST_SIZE]
    mov     [rbx + PT_SIZE], rax
%if GMM_ON
    mov     eax, [rel mf_small]
    mov     [rel g_gate_aside], eax
%endif
    call    pt_look                     ; all of its header: the gate
%if GMM_ON
    mov     dword [rel g_gate_aside], 0
%endif
    mov     rsi, rax
    test    rax, rax
    jnz     .fail
    mov     r13, [rbx + PT_MAP]
    mov     r14, r13
    add     r14, [rbx + PT_SIZE]
%if GMM_ON
    cmp     dword [rel mf_small], 0
    je      .joined
    call    gmm_look
    mov     rsi, rax
    test    rax, rax
    jnz     .fail
    mov     [rel gmm_map], r13          ; it stays by itself: the model's files are as many as before
    mov     rax, [rbx + PT_SIZE]
    mov     [rel gmm_size], rax
    mov     rdi, [rbx + PT_FD]
    dec     rdi
    call    sys_close
    mov     rdi, rbx
    xor     eax, eax
    mov     ecx, PT_N / 8
    cld
    rep     stosq
    mov     [rel pt_n], ebp
    mov     [rel mf_n], eax
    jmp     .ret
.joined:
%endif
    ; its keys: the same family ..
    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel mf_s_arch]
    mov     ecx, mf_s_arch_n
    call    mf_key
    lea     rsi, [rel mf_r_ARCH]
    test    rax, rax
    jz      .fail
    cmp     edx, 8
    jne     .fail
    mov     rcx, [rel mf_an]
    cmp     rcx, [rax]
    jne     .fail
    lea     rdi, [rax + 8]
    lea     rsi, [rel mf_name]
    repe    cmpsb
    lea     rsi, [rel mf_r_ARCH]
    jne     .fail
    ; .. one layer more, for guesses ..
    mov     [rel mf_end], r14
    mov     rdi, r13
    lea     r10, [rel mf_counts + 1]
    movzx   ecx, byte [rel mf_counts]
    call    mf_own
    test    rax, rax
    jz      .layers
    mov     ecx, [rel mf_layers]
    inc     ecx
    cmp     [rax], ecx
    jne     .layers
    movzx   ecx, byte [rel mf_counts]
    lea     r10, [rel mf_counts + 1]
    add     r10, rcx
    movzx   ecx, byte [r10]
    inc     r10
    mov     rdi, r13
    call    mf_own
    test    rax, rax
    jz      .layers
    cmp     dword [rax], 1
    jne     .layers
    ; .. and the same numbers
    call    mf_same
    test    rax, rax
    jz      .tensors
    mov     rsi, rax
    jmp     .fail
.tensors:
    lea     rdi, [rel mf_blk + 4]       ; "blk.N."
    mov     eax, [rel mf_layers]
    call    mf_digits
    mov     byte [rdi], '.'
    lea     rax, [rel mf_blk - 1]
    sub     rdi, rax
    mov     [rel mf_blkn], rdi
    xor     r8d, r8d                    ; the layer's tensors, their entries' bytes, 1: the one that every layer has
    xor     r9d, r9d
    xor     r10d, r10d
    lea     r11, [rel g_gate_rec]
    mov     rdx, [rbx + PT_NUM]
.tensor:
    test    rdx, rdx
    jz      .counted
    dec     rdx
    call    mf_ours
    jne     .t_next
    inc     r8d
    mov     eax, [r11 + GR_DIMS]
    lea     r9, [r9 + rax * 8 + 24]
    mov     eax, [r11 + GR_NLEN]
    add     r9, rax
    mov     rcx, rax
    sub     rcx, [rel mf_blkn]
    cmp     ecx, mf_s_eh_n
    jne     .t_next
    mov     rdi, [r11 + GR_NAME]
    add     rdi, [rel mf_blkn]
    add     rdi, r13
    lea     rsi, [rel mf_s_eh]
    repe    cmpsb
    jne     .t_next
    inc     r10d
.t_next:
    add     r11, GR_SIZE
    jmp     .tensor
.counted:
    lea     rsi, [rel mf_r_NONE]
    test    r10d, r10d
    jz      .fail
    add     [rel pt_found], r8d
    add     r9, MF_NAME + 64            ; (and the keys that mf_keys adds)
    add     [rel pt_bytes], r9
    call    mf_find_emb
    jz      .good
    mov     rdx, rax
    call    mf_alike
    test    eax, eax
    lea     rsi, [rel mf_r_EMB]
    jz      .fail
.good:
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.kind:
    lea     r8, [rel mf_e_KIND]
.line:
    mov     dword [rel g_mtp_no], 1
    mov     rax, r8
    jmp     .ret
.layers:
    lea     rsi, [rel mf_r_LAYERS]
.fail:
    call    mf_say
    jmp     .ret

; mf_say(rsi = what is wrong with the file) -> rax = the line that says it, behind the file's words (the gate's begins with ":" or ",":
; no space).  Leaf
mf_say:
    mov     dword [rel g_mtp_no], 1
    lea     rdi, [rel mf_msg + MF_MSG]
    cmp     byte [rsi], 'A'
    jae     .say
    dec     rdi
.say:
    lodsb
    stosb
    test    al, al
    jnz     .say
    lea     rax, [rel mf_msg]
    ret

; mf_key(rdi = a file that the gate has seen, rsi = its end, rdx = a name, rcx = its length) -> rax = where that key's value is, edx = its
; type; or rax = 0
mf_key:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14                         ; 5 pushes + ret = 48
    mov     r12, rsi
    mov     r13, rdx
    mov     r14, rcx
    mov     rbp, [rdi + 16]
    lea     rbx, [rdi + 24]
.next:
    test    rbp, rbp
    jz      .no
    dec     rbp
    call    mf_step
    jc      .no
    cmp     rcx, r14
    jne     .over
    mov     rsi, r13
    mov     r9, rdi
    repe    cmpsb
    jne     .over
    mov     rax, r8
    jmp     .ret
.over:
    mov     rdi, r8
    mov     rsi, r12
    call    ple_gskip
    test    rax, rax
    jz      .no
    mov     rbx, rax
    jmp     .next
.no:
    xor     eax, eax
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; mf_step(rbx = a key's entry, r12 = the file's end) -> rdi = its name, rcx = the length, edx = the value's type, r8 = the value; carry:
; the file ends in it (it has changed: the gate has seen all of it).  Leaf
mf_step:
    mov     rax, r12
    sub     rax, rbx
    sub     rax, 12
    jb      .cut
    mov     rcx, [rbx]
    cmp     rax, rcx
    jb      .cut
    lea     rdi, [rbx + 8]
    mov     edx, [rdi + rcx]
    lea     r8, [rdi + rcx + 4]
    clc
.cut:
    ret

; mf_own(rdi = a file, [mf_end] = its end, r10, ecx = the name behind "FAMILY.") -> as mf_key
mf_own:
    push    rdi
    mov     rax, [rel mf_an]
    lea     rdi, [rel mf_name + 1]
    add     rdi, rax
    lea     rdx, [rax + rcx + 1]
    mov     rsi, r10
    rep     movsb
    mov     rcx, rdx
    pop     rdi
    lea     rdx, [rel mf_name]
    mov     rsi, [rel mf_end]
    jmp     mf_key

; mf_same(): every key of the family that both files have, but for those that count layers -> rax = 0, or what is said; [pt_bytes] has
; room for the lists' further entries then
; (r12 = the model's file, r13, r14 = this one, its end)
mf_same:
    push    rbx
    push    rbp
    push    r12
    push    r15
    sub     rsp, 40                     ; 4 pushes + 40 + ret = 80
    mov     r15, r12
    mov     r12, r14                    ; (mf_step's)
    mov     rbp, [r13 + 16]
    lea     rbx, [r13 + 24]
.next:
    test    rbp, rbp
    jz      .good
    dec     rbp
    call    mf_step
    jc      .good                       ; (the front's gate has the word)
    mov     [rsp], rdi
    mov     [rsp + 8], rcx
    mov     [rsp + 16], rdx
    mov     [rsp + 24], r8
    mov     rdi, r8
    mov     rsi, r12
    call    ple_gskip
    test    rax, rax
    jz      .good
    mov     rbx, rax
    mov     rcx, [rel mf_an]
    inc     rcx
    cmp     [rsp + 8], rcx
    jbe     .next
    mov     rdi, [rsp]
    lea     rsi, [rel mf_name]          ; "FAMILY."
    repe    cmpsb
    jne     .next
    mov     r10, rdi                    ; what is behind it, and its length
    mov     r11, [rsp + 8]
    sub     r11, [rel mf_an]
    dec     r11
    lea     r9, [rel mf_counts]
.count:
    movzx   ecx, byte [r9]
    test    ecx, ecx
    jz      .compare
    inc     r9
    lea     rdx, [r9 + rcx]
    cmp     rcx, r11
    jne     .count_no
    mov     rdi, r10
    mov     rsi, r9
    repe    cmpsb
    je      .next
.count_no:
    mov     r9, rdx
    jmp     .count
.compare:
    mov     rdi, r15
    mov     rsi, r15
    add     rsi, [rel pt_tab + PT_SIZE]
    mov     rdx, [rsp]
    mov     rcx, [rsp + 8]
    call    mf_key
    test    rax, rax
    jz      .next
    cmp     edx, [rsp + 16]
    jne     .differs
    mov     rsi, rax                    ; the value's bytes
    mov     rdi, [rsp + 24]
    cmp     edx, 9
    jne     .one
    call    mf_list                     ; a list: one entry for each layer, and the file's one more?
    jz      .next
    add     [rel pt_bytes], rcx
    imul    rdx, rcx
    mov     rcx, rdx
    add     rsi, 12
    add     rdi, 12
    jmp     .bytes
.one:
    lea     rcx, [rel ple_gsz]
    movzx   ecx, byte [rcx + rdx]       ; (a type that GGUF has: the gate)
    cmp     edx, 8
    jne     .bytes
    mov     rcx, [rdi]                  ; a text, all of it in its file (the walk past it), and the other one is as long
    cmp     rcx, [rsi]
    jne     .differs
    add     rcx, 8
.bytes:
    repe    cmpsb
    je      .next
.differs:
    lea     rdi, [rel mf_why]
    lea     rsi, [rel mf_r_KEY]
.words:
    lodsb
    stosb
    cmp     al, 10
    jne     .words
    dec     rdi
    mov     rsi, [rsp]
    mov     rcx, [rsp + 8]
    mov     eax, MF_SHOWN
    cmp     rcx, rax
    cmova   rcx, rax
.letter:
    lodsb
    lea     edx, [rax - 0x21]
    cmp     dl, 0x7E - 0x21
    jbe     .shown
    mov     al, '?'
.shown:
    stosb
    dec     ecx
    jnz     .letter
    mov     word [rdi], 10
    lea     rax, [rel mf_why]
    jmp     .ret
.good:
    xor     eax, eax
.ret:
    add     rsp, 40
    pop     r15
    pop     r12
    pop     rbp
    pop     rbx
    ret

; mf_list(rsi = a list of the model, rdi = the file's, under one name) -> equal: not one entry for each layer; else rcx = an entry's bytes,
; rdx = the model's layers.  Leaf; clobbers rax
mf_list:
    mov     edx, [rel mf_layers]
    cmp     [rsi + 4], rdx
    jne     .no
    lea     eax, [rdx + 1]
    cmp     [rdi + 4], rax
    jne     .no
    mov     ecx, [rsi]
    cmp     ecx, [rdi]
    jne     .no
    lea     rax, [rel ple_gsz]
    movzx   ecx, byte [rax + rcx]       ; (a type that GGUF has: the gate; 0: texts, lists)
    test    ecx, ecx
    ret
.no:
    cmp     eax, eax
    ret

; mf_lists(rdi = the front's end, its keys being the model's) -> rdi = its new end: the file's last entry behind each list that has one entry
; for each layer (mf_same: the others are the model's)
mf_lists:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14                         ; 5 pushes + ret = 48
    mov     r12, rdi
    mov     rax, [rel pt_front]
    mov     rbp, [rax + 16]
    lea     rbx, [rax + 24]
.next:
    test    rbp, rbp
    jz      .done
    dec     rbp
    call    mf_step
    jc      .done
    mov     r13, rdi                    ; the name
    mov     r14, rcx
    mov     r9d, edx
    push    r8
    push    r9
    mov     rdi, r8
    mov     rsi, r12
    call    ple_gskip
    pop     r9
    pop     r8
    test    rax, rax
    jz      .done
    mov     rbx, rax
    cmp     r9d, 9
    jne     .next
    mov     rcx, [rel mf_an]
    inc     rcx
    cmp     r14, rcx
    jbe     .next
    mov     rdi, r13
    lea     rsi, [rel mf_name]          ; "FAMILY."
    repe    cmpsb
    jne     .next
    mov     eax, [rel mf_n]
    dec     eax
    shl     rax, 6
    lea     rcx, [rel pt_tab]
    add     rcx, rax
    mov     rdi, [rcx + PT_MAP]
    mov     rsi, rdi
    add     rsi, [rcx + PT_SIZE]
    mov     rdx, r13
    mov     rcx, r14
    mov     r13, r8                     ; the list
    call    mf_key
    test    rax, rax
    jz      .next
    cmp     edx, 9
    jne     .next
    mov     rsi, r13
    mov     rdi, rax
    call    mf_list
    jz      .next
    imul    rdx, rcx
    lea     r8, [rsi + rdx + 12]        ; where the entry goes, and where it is
    lea     r9, [rdi + rdx + 12]
    inc     qword [r13 + 4]
    mov     r10, rcx
    mov     rcx, r12
    sub     rcx, r8
    lea     rsi, [r12 - 1]
    lea     rdi, [r12 + r10 - 1]
    std
    rep     movsb
    cld
    mov     rdi, r8
    mov     rsi, r9
    mov     rcx, r10
    rep     movsb
    add     r12, r10
    add     rbx, r10
    jmp     .next
.done:
    mov     rdi, r12
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; mf_ours(r11 = a record of the file, r13 = where that is) -> equal: a tensor of the layer.  Leaf; clobbers rcx, rsi, rdi
mf_ours:
    mov     rcx, [rel mf_blkn]
    cmp     [r11 + GR_NLEN], ecx
    jbe     .no
    mov     rdi, [r11 + GR_NAME]
    add     rdi, r13
    lea     rsi, [rel mf_blk]
    repe    cmpsb
    ret
.no:
    cmp     rcx, 0                      ; (never 0: not equal)
    ret

; mf_digits(eax = a number, rdi = where) -> rdi behind it.  Leaf; clobbers rax, rcx, rdx
mf_digits:
    mov     ecx, 10
    xor     edx, edx
    div     ecx
    push    rdx
    test    eax, eax
    jz      .last
    call    mf_digits
.last:
    pop     rax
    add     al, '0'
    stosb
    ret

; mf_find_emb() -> rax = the record of token_embd.weight in the file that the gate has seen last, a matrix; or zero: none
mf_find_emb:
    lea     rdi, [rel mf_s_emb]
    mov     esi, mf_s_emb_n
    call    gate_find
    test    rax, rax
    ret

; mf_alike(rdx = the record of the file's embedding, r13 = the file) -> eax = 1: it's the model's, in whatever types (mtp_rules.inc)
; rbx = the row, r12, r14, r15 = the files' types and row bytes: on the stack
mf_alike:
    push    rbx
    push    rbp
    push    r12
    push    r14
    push    r15
    sub     rsp, 64                     ; 5 pushes + 64 + ret = 112
    mov     r14, rdx
    mov     rbp, [rel mf_embd]          ; values of a row
    cmp     rbp, [r14 + GR_NE]
    jne     .no
    cmp     rbp, MF_WIDE
    ja      .no
    mov     rax, [rel mf_embd + 8]
    cmp     rax, [r14 + GR_NE + 8]
    jne     .no
    cmp     dword [r14 + GR_DIMS], 2
    jne     .no
    mov     rdi, rbp
    mov     esi, [r14 + GR_TYPE]
    call    gg_frowb
    test    rax, rax
    jz      .no
    mov     [rsp], rax
    mov     rdi, rbp
    mov     esi, [rel mf_embt]
    call    gg_frowb
    test    rax, rax
    jz      .no
    mov     [rsp + 8], rax
    mov     rcx, [rsp]
    cmp     rax, rcx
    cmova   rax, rcx
    imul    rax, rax, 800               ; the coarser one: hundredths of a bit for a weight
    xor     edx, edx
    div     rbp
    lea     rcx, [rel mf_least - 8]
.least:
    add     rcx, 8
    cmp     eax, [rcx]
    jb      .least
    mov     ecx, [rcx + 4]
    mov     [rsp + 16], rcx
    vpxor   xmm0, xmm0, xmm0
    vmovsd  [rsp + 24], xmm0            ; the products' sum, and the squares' of both
    vmovsd  [rsp + 32], xmm0
    vmovsd  [rsp + 40], xmm0
    mov     r12d, 1
.row:
    mov     rbx, [rel mf_embd + 8]
    imul    rbx, r12
    shr     rbx, 6                      ; (a row that is there: r12 is under MT_PARTS)
%if MT_PARTS != 64 || MT_ROWS >= MT_PARTS
%error "MT_PARTS: the shift above"
%endif
    mov     rsi, rbx
    imul    rsi, [rsp]
    add     rsi, [r14 + GR_AT]
    add     rsi, r13
    lea     rdi, [rel mf_rows]
    mov     edx, ebp
    mov     ecx, [r14 + GR_TYPE]
    call    gg_frow
    mov     rsi, rbx
    imul    rsi, [rsp + 8]
    add     rsi, [rel mf_emb]
    lea     rdi, [rel mf_rows + MF_WIDE * 4]
    mov     edx, ebp
    mov     ecx, [rel mf_embt]
    call    gg_frow
    vmovsd  xmm3, [rsp + 24]
    vmovsd  xmm4, [rsp + 32]
    vmovsd  xmm5, [rsp + 40]
    lea     rdi, [rel mf_rows]
    lea     rsi, [rel mf_rows + MF_WIDE * 4]
    xor     ecx, ecx
.value:                                 ; one by one, in this order: the same sum on every CPU
    vcvtss2sd xmm0, xmm0, [rdi + rcx * 4]
    vcvtss2sd xmm1, xmm1, [rsi + rcx * 4]
    vmulsd  xmm2, xmm0, xmm1
    vaddsd  xmm3, xmm3, xmm2
    vmulsd  xmm0, xmm0, xmm0
    vaddsd  xmm4, xmm4, xmm0
    vmulsd  xmm1, xmm1, xmm1
    vaddsd  xmm5, xmm5, xmm1
    inc     rcx
    cmp     rcx, rbp
    jb      .value
    vmovsd  [rsp + 24], xmm3
    vmovsd  [rsp + 32], xmm4
    vmovsd  [rsp + 40], xmm5
    inc     r12d
    cmp     r12d, MT_ROWS
    jbe     .row
    vzeroupper
    vpxor   xmm0, xmm0, xmm0
    vucomisd xmm3, xmm0                 ; (what is no number is not alike, either)
    jbe     .no
    mov     rax, [rsp + 16]             ; products^2 * 1000^2 >= least^2 * squares * squares
    imul    rax, rax
    vcvtsi2sd xmm0, xmm0, rax
    vmulsd  xmm4, xmm4, xmm5
    vmulsd  xmm4, xmm4, xmm0
    vmulsd  xmm3, xmm3, xmm3
    mov     eax, 1000000
    vcvtsi2sd xmm0, xmm0, rax
    vmulsd  xmm3, xmm3, xmm0
    xor     eax, eax
    vucomisd xmm3, xmm4
    setae   al                          ; (carry where one is no number)
    jmp     .ret
.no:
    xor     eax, eax
.ret:
    add     rsp, 64
    pop     r15
    pop     r14
    pop     r12
    pop     rbp
    pop     rbx
    ret

; mf_keys(rax = the front, rdi = behind the model's keys in it) -> rdi moved on: they say what those of a file with the layer say.
; Clobbers rax, rcx, rsi, r8
mf_keys:
    mov     r8, rax
    mov     rcx, [rel mf_at_bc]
    mov     eax, [rel mf_layers]
    inc     eax
    mov     [r8 + rcx], eax
%if PART_STEP > 1                       ; the data begins at a wider step than the model's own: the gate goes by the key
    mov     eax, [rel pt_al]
    mov     rcx, [rel mf_at_al]
    test    rcx, rcx
    jnz     .step
    inc     qword [r8 + 16]
    mov     qword [rdi], mf_s_align_n
    add     rdi, 8
    lea     rsi, [rel mf_s_align]
    mov     ecx, mf_s_align_n
    rep     movsb
    mov     dword [rdi], 4
    mov     [rdi + 4], eax
    add     rdi, 8
    jmp     .stepped
.step:
    mov     [r8 + rcx], eax
.stepped:
%endif
    mov     rcx, [rel mf_at_nx]
    test    rcx, rcx
    jnz     .there
    inc     qword [r8 + 16]             ; one key more: nextn_predict_layers, a UINT32
    mov     rcx, [rel mf_an]
    inc     rcx
    movzx   eax, byte [rel mf_counts]
    lea     rsi, [rel mf_counts + 1]
    add     rsi, rax                    ; the second of them
    movzx   eax, byte [rsi]
    lea     r8, [rsi + 1]
    add     rax, rcx
    stosq
    lea     rsi, [rel mf_name]
    rep     movsb
    mov     rsi, r8
    movzx   ecx, byte [rsi - 1]
    rep     movsb
    mov     dword [rdi], 4
    mov     dword [rdi + 4], 1
    add     rdi, 8
    jmp     mf_lists
.there:
    mov     dword [r8 + rcx], 1
    jmp     mf_lists

; mf_entries(rbx = the file's row, rdi = where to write, r8 = that memory's end): the layer's entries, as pt_entries writes a file's ->
; rax = 0 or -1, rdi moved on
mf_entries:
    push    r13
    push    r14
    push    r15
    mov     r13, [rbx + PT_MAP]
    mov     r14, [rbx + PT_NUM]
    mov     r15, rdi
    lea     r11, [rel g_gate_rec]
.next:
    test    r14, r14
    jz      .done
    dec     r14
    call    mf_ours
    jne     .over
    mov     r9d, [r11 + GR_NLEN]
    mov     r10d, [r11 + GR_DIMS]
    lea     rax, [r9 + r10 * 8 + 24]
    mov     rcx, r8
    sub     rcx, r15
    cmp     rax, rcx
    ja      .cut
    mov     rdi, r15
    mov     rax, r9
    stosq
    mov     rsi, [r11 + GR_NAME]
    add     rsi, r13
    mov     rcx, r9
    rep     movsb
    mov     eax, r10d
    stosd
    lea     rsi, [r11 + GR_NE]
    mov     ecx, r10d
    rep     movsq
    mov     eax, [r11 + GR_TYPE]
    stosd
    mov     rax, [r11 + GR_AT]          ; (inside its file with all its bytes: the gate)
    sub     rax, [rbx + PT_OWN]
    add     rax, [rbx + PT_AT]
    stosq
    mov     r15, rdi
.over:
    add     r11, GR_SIZE
    jmp     .next
.done:
    xor     eax, eax
.ret:
    mov     rdi, r15
    pop     r15
    pop     r14
    pop     r13
    ret
.cut:
    mov     rax, -1
    jmp     .ret

section .rodata
mf_s_arch:      db "general.architecture"
mf_s_arch_n     equ $ - mf_s_arch
%if PART_STEP > 1
mf_s_align:     db "general.alignment"
mf_s_align_n    equ $ - mf_s_align
%endif
mf_s_emb:       db "token_embd.weight"
mf_s_emb_n      equ $ - mf_s_emb
mf_s_eh:        db "nextn.eh_proj.weight"
mf_s_eh_n       equ $ - mf_s_eh
%assign MT_PASS 1
mf_archs:                               ; length, name ..
%include "mtp_rules.inc"
    db 0
%assign MT_PASS 2
mf_counts:                              ; the two that count layers: the trunk's, the guessing ones
%include "mtp_rules.inc"
    db 0
%assign MT_PASS 4
%include "mtp_rules.inc"
align 4
%assign MT_PASS 3
mf_least:
%include "mtp_rules.inc"

section .data
mf_msg:         db "error: the guessing layer's file (--mtp) "
MF_MSG          equ $ - mf_msg
                times 320 db 0
mf_blk:         db "blk."
                times 12 db 0

section .bss
alignb 8
global g_mtp_path, g_mtp_no
g_mtp_path:     resq 1                  ; --mtp FILE (main.asm)
g_mtp_no:       resq 1                  ; 1: this file and this model don't go together, whatever the start (main.asm: the exit status)
mf_end:         resq 1                  ; the end of the file that mf_own reads
mf_an:          resq 1                  ; the family's name, its length
mf_at_bc:       resq 1                  ; where in the model's first file its block_count is
mf_at_nx:       resq 1                  ; and its nextn_predict_layers, 0: it has none
mf_at_al:       resq 1                  ; and its general.alignment, as mf_at_nx
mf_emb:         resq 1                  ; the model's embedding: its data, dimensions, type
mf_embd:        resq 2
mf_blkn:        resq 1                  ; letters of mf_blk
mf_embt:        resd 1
mf_layers:      resd 1                  ; the model's layers
mf_small:       resd 1                  ; 1: the file is a small model of its own (gemma_mtp.inc), and nothing is joined
mf_n:           resd 1                  ; which of pt_tab's rows is this file's, and 1; 0: none
mf_name:        resb MF_NAME            ; "FAMILY." and a key's name behind it
mf_why:         resb 256
alignb 64
mf_rows:        resd 2 * MF_WIDE

section .text
