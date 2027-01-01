; steerload.inc -- --steer PLAN: what server/internal/steer has read out of a steering file
; and checked (File.Plan), or a list of such plans from which each request picks (steer_rules.inc).
; Included by the Linux engine's main.asm; steer.inc applies it.
; steercheck.inc says whether it is a plan for this model: a wrong one ends the engine
; with one line and status 78, which means that it would refuse every start. It never runs
; without its steering.
%define SP_CAP  (260 << 20)             ; a list's: 256 MiB of directions, and their records

extern sys_openat_ro
extern g_steer_cur
extern g_steer_rows
%ifdef QWEN35
extern g_q4k
%else
extern g_gm_on
extern g_gh_on
extern g_gh_lt
extern g_arch_flags
%endif

%macro STEER_BAD 2                      ; j%1: the error %2
    j%-1    %%fine
    lea     rsi, [rel %2]
    jmp     .die
%%fine:
%endmacro

section .text
%ifndef QWEN35
%define STEER_FOLDS                     ; DeepSeek V4.1
%endif
%include "steercheck.inc"
steer_load:                             ; rdi = path, after model_init
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    push    rax                         ; 7 pushes + ret: aligned
    call    sys_openat_ro
    test    rax, rax
    STEER_BAD s, msg_steer_read
    mov     r12, rax                    ; fd: a file, or the server's pipe
    mov     r15d, SP_CAP                ; room for the longest, or for a file's size and a byte more
    sub     rsp, 144                    ; struct stat
    mov     rdi, r12
    mov     rsi, rsp
    mov     eax, 5                      ; fstat
    syscall
    mov     rcx, [rsp + 48]             ; st_size: a pipe has none
    add     rsp, 144
    test    rax, rax
    jnz     .room
    dec     rcx
    cmp     rcx, SP_CAP - 2
    ja      .room
    lea     r15, [rcx + 2]
.room:
    mov     rdi, r15
    call    sys_mmap_anon
    cmp     rax, -4095
    STEER_BAD ae, msg_steer_read
    mov     r13, rax                    ; the plan
    xor     r14d, r14d                  ; its bytes
.read:
    mov     rdi, r12
    lea     rsi, [r13 + r14]
    mov     rdx, r15
    sub     rdx, r14
    jz      .read_all                   ; full: too long, or it would have ended
    xor     eax, eax                    ; read
    syscall
    cmp     rax, -4                     ; EINTR
    je      .read
    test    rax, rax
    STEER_BAD s, msg_steer_read
    add     r14, rax
    test    rax, rax
    jnz     .read
.read_all:
    mov     rdi, r12
    call    sys_close

    ; the families whose layers have no calls yet
%ifndef QWEN35
    cmp     qword [rel g_gm_on], 3      ; Inkling 2
    STEER_BAD e, msg_steer_arch
%endif
    mov     rsi, r13                    ; its CRC-32C, for engines that share a model (--split): all have to have the same
    mov     ecx, r14d
    xor     eax, eax
.sum:
    sub     ecx, 1
    jb      .summed
    crc32   eax, byte [rsi]
    inc     rsi
    jmp     .sum
.summed:
    mov     [rel steer_sum], eax

    mov     rdi, r13
    mov     rsi, r14
    lea     rdx, [rel steer_plans]
    mov     ebx, 1                      ; plans
    mov     rax, 0x5445535453454954     ; "TIESTSET"
    cmp     r14, 8
    jb      .one
    cmp     [r13], rax
    je      .list
.one:
    mov     [rdx], r13
    mov     [rdx + 8], r14
    jmp     .plans
.list:
    call    steer_list
    test    eax, eax
    STEER_BAD z, msg_steer_bad
    cmp     dword [rel opt_worker], 0
    STEER_BAD e, msg_steer_list
    mov     ebx, eax
    mov     [rel steer_n], eax
.plans:
    mov     edi, ebx
    shl     edi, 13                     ; STEER_TAB each
    call    sys_mmap_anon
    cmp     rax, -4095
    STEER_BAD ae, msg_steer_read
    mov     [rel steer_tabs], rax
    xor     r12d, r12d                  ; plan
    xor     ebp, ebp                    ; layers, of all
    xor     r15d, r15d                  ; the most records of one
.plan:
    lea     r14, [rel steer_plans]
    mov     eax, r12d
    shl     eax, 4
    add     r14, rax
    mov     rdi, [r14]
    mov     rsi, [r14 + 8]
    lea     rcx, [rel g_ctx]
    mov     rdx, [rcx + CTX_DIM]
    mov     rcx, [rcx + CTX_N_LAYERS]
    mov     r8d, r12d
    shl     r8d, 13
    add     r8, [rel steer_tabs]
%ifndef QWEN35
    test    qword [rel g_arch_flags], AF_RELU2 ; Nemotron-H: its layers are blocks,
    jz      .layers                     ; one or two of them in a layer here
    call    steer_blocks
    jmp     .checked
.layers:
%endif
    call    steer_check
.checked:
    cmp     eax, 4
    STEER_BAD e, msg_steer_block
    cmp     eax, 1
    STEER_BAD e, msg_steer_bad
    cmp     eax, 2
    STEER_BAD e, msg_steer_dim
    cmp     eax, 0
    STEER_BAD ne, msg_steer_layer
    add     ebp, edx
    mov     rax, [r14]
    mov     ecx, [rax + 20]             ; the stream after a layer: a plan for one copy, or for several
    mov     edx, ecx
    and     edx, 0x300
%ifndef QWEN35
    cmp     qword [rel g_gm_on], 4      ; DeepSeek V4.1 has four, at a fold
    jne     .no_fold
    test    edx, edx
    STEER_BAD z, msg_steer_copies
    jmp     .copies_fine
.no_fold:
%endif
    cmp     edx, 0x300
    STEER_BAD e, msg_steer_copies
    test    edx, edx
    jnz     .copies_fine
%ifdef QWEN35
    cmp     qword [rel g_q4_on], 1      ; Qwen4 has several, and steer_fold is for four
    jne     .one_copy
    cmp     qword [rel g_q4k + 8*Q4K_HC], 4
    STEER_BAD ne, msg_steer_arch
    test    ecx, STEER_FIRST
    STEER_BAD z, msg_steer_copies
    jmp     .copies_fine
.one_copy:
%endif
    test    ecx, STEER_FIRST
    STEER_BAD nz, msg_steer_copies
.copies_fine:
    mov     ecx, [rax + 16]
    cmp     r15d, ecx
    cmovb   r15d, ecx
    mov     edx, [rax + 20]
    and     edx, STEER_RELU | STEER_ADD | STEER_FIRST ; each record gets its plan's flags
.flags:
    dec     ecx
    js      .flagged
    mov     [rax + 64], edx
    add     rax, 32
    jmp     .flags
.flagged:
    inc     r12d
    cmp     r12d, ebx
    jb      .plan
    cmp     dword [rel steer_n], 0
    jne     .choice
    mov     rax, [rel steer_tabs]       ; one plan: every request's
    mov     [rel g_steer_cur], rax
    jmp     .say
.choice:                                ; a slot's own table and records: only pages that are used
    shl     r15d, 5
    lea     edi, [r15 + STEER_TAB]
    mov     [rel steer_slot_sz], rdi
    shl     rdi, 4                      ; WS_MAX
    call    sys_mmap_anon
    cmp     rax, -4095
    STEER_BAD ae, msg_steer_read
    mov     [rel steer_mem], rax
.say:
    mov     edi, 2
    lea     rsi, [rel msg_steer_on]
    call    write_cstr
    mov     edi, 2
    mov     esi, ebp
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_steer_on2]
    call    write_cstr
    pop     rax
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.die:
    mov     edi, 2
    call    write_cstr
    mov     edi, 78
    call    sys_exit_group

; steer_ask(edi = slot, esi = the fixed part of such a frame; rbx = its payload, r12 = the bytes of that, no fewer): what the
; request says about steering, taken off its end: what follows sees a payload without it. From now on
; the slot's passes are steered by that, or not.
;   -> eax: 1 fine; 0 no: a file, a number of strengths or a strength that can't be, or there is nothing to choose
; Keeps rbx, rbp, r13-r15; r12 is the shorter length.
steer_ask:
    cmp     dword [rel steer_n], 0
    jne     .choice
    xor     eax, eax
    test    dword [rbx], WF_STEER
    setz    al
    ret
.choice:
    push    rbp
    push    r13
    push    r14
    push    r15
    mov     ebp, edi
    xor     r15d, r15d                  ; its table: none
    test    dword [rbx], WF_STEER
    jz      .set
    mov     eax, esi
    lea     rcx, [r12 - 8]
    cmp     rcx, rax
    jl      .bad
    mov     edx, [rbx + rcx + 4]
    dec     edx                         ; the file, from 0
    cmp     edx, [rel steer_n]
    jae     .bad
    mov     r9d, [rbx + rcx]            ; strengths
    lea     r8, [rel steer_plans]
    mov     r10d, edx
    shl     r10d, 4
    mov     r8, [r8 + r10]              ; its plan
    cmp     r9d, [r8 + 16]
    jne     .bad
    lea     r10, [r9 * 4]
    sub     rcx, r10
    cmp     rcx, rax
    jl      .bad
    mov     r12, rcx
    and     dword [rbx], ~WF_STEER
    lea     r10, [rbx + rcx]            ; the strengths
    xor     eax, eax
.finite:
    cmp     rax, r9
    jae     .build
    mov     ecx, [r10 + rax * 4]
    inc     rax
    and     ecx, 0x7F800000
    cmp     ecx, 0x7F800000
    jne     .finite
.bad:
    xor     eax, eax
    jmp     .out
.build:
    mov     r15d, ebp
    imul    r15, [rel steer_slot_sz]
    add     r15, [rel steer_mem]
    mov     rdi, r15
    xor     eax, eax
    mov     ecx, STEER_TAB / 8
    cld
    rep stosq                           ; -> rdi: the slot's records
    mov     r11d, edx
    shl     r11d, 13
    add     r11, [rel steer_tabs]       ; the file's table
    add     r8, 64                      ; and its records
    xor     r9d, r9d
.entry:
    mov     rsi, [r11 + r9 * 8]
    test    rsi, rsi
    jz      .next
    mov     ecx, [rsi + 4]
    mov     r13, rsi
    sub     r13, r8
    shr     r13, 3
    add     r13, r10                    ; the first one's strength
    mov     r14, rdi
.record:
    mov     eax, [r13]
    add     r13, 4
    test    eax, 0x7FFFFFFF             ; 0: not there, for h - 0 * w isn't always h
    jz      .skip
    movdqu  xmm0, [rsi]
    movdqu  xmm1, [rsi + 16]
    movdqu  [rdi], xmm0
    movdqu  [rdi + 16], xmm1
    mov     [rdi + 8], eax
    add     rdi, 32
.skip:
    add     rsi, 32
    dec     ecx
    jnz     .record
    mov     rax, rdi
    sub     rax, r14
    jz      .next
    shr     eax, 5
    mov     [r14 + 4], eax
    mov     [r15 + r9 * 8], r14
.next:
    inc     r9d
    cmp     r9d, STEER_TAB / 8
    jb      .entry
.set:
    lea     rax, [rel steer_slots]
    mov     [rax + rbp * 8], r15
    cmp     dword [rel w_nslots], 1
    ja      .fine
    mov     [rel g_steer_cur], r15      ; (with slots ws_kv_in does that)
.fine:
    mov     eax, 1
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     rbp
    ret
%ifndef QWEN35
; steer_blocks(as steer_check): for Nemotron-H, whose file counts every block (a mixer, or an
; FFN) as a layer. The engine's layer is a mixer and the FFN after it, if one comes next.
; eax = 4: a block hasn't the part that the plan is for.
steer_blocks:
    push    rbx
    push    r12
    push    r13
    mov     rbx, r8
    mov     r13, rdi
    lea     rdi, [rel steer_tab2]       ; (a list: what the file before left)
    xor     eax, eax
    mov     ecx, 4 * 256
    cld
    rep stosq
    mov     rdi, r13
    lea     r12, [rel g_ctx]
    mov     r12, [r12 + CTX_N_LAYERS]
    mov     rax, [rel g_gh_lt]
    xor     ecx, ecx                    ; blocks
    mov     r9, r12
.count:
    inc     ecx
    cmp     byte [rax + GHL_NOFFN], 0
    jne     .one
    inc     ecx
.one:
    add     rax, GHL_SZ
    dec     r9
    jnz     .count
    lea     r8, [rel steer_tab2]
    call    steer_check
    test    eax, eax
    jnz     .out
    mov     ecx, [r13 + 20]
    shr     ecx, 8
    and     ecx, 3                      ; the place
    lea     r8, [rel steer_tab2]
    mov     eax, ecx
    shl     eax, 11
    add     r8, rax                     ; by block
    mov     r9, rbx                     ; by layer
    mov     r10, [rel g_gh_lt]
.layer:
    mov     rax, [r8]                   ; the mixer's record
    add     r8, 8
    movzx   r11d, byte [r10 + GHL_NOFFN]
    test    rax, rax
    jz      .ffn
    cmp     ecx, 1
    je      .no_part
    mov     r13d, STEER_ATT
    cmp     ecx, 2
    je      .mixer
    mov     r13d, STEER_MID
    test    r11d, r11d
    jz      .mixer
    mov     r13d, STEER_OUT
.mixer:
    mov     [r9 + r13], rax
.ffn:
    test    r11d, r11d
    jnz     .next
    mov     rax, [r8]                   ; the FFN's
    add     r8, 8
    test    rax, rax
    jz      .next
    cmp     ecx, 2
    je      .no_part
    imul    r13d, ecx, STEER_FFN
    mov     [r9 + r13], rax
.next:
    add     r9, 8
    add     r10, GHL_SZ
    dec     r12
    jnz     .layer
    xor     eax, eax
    jmp     .out
.no_part:
    mov     eax, 4
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret
%endif

section .rodata
msg_steer_on:    db "steering: ", 0
msg_steer_on2:   db " layers", 10, 0
msg_steer_read:  db "error: --steer: the plan can't be read", 10, 0
msg_steer_bad:   db "error: --steer: not a plan that tie or its server makes from a steering file", 10, 0
msg_steer_arch:  db "error: --steer: this kind of model isn't steered yet", 10, 0
msg_steer_block: db "error: --steer: the steering file is for what attention or an FFN adds, at a layer of this model that has none", 10, 0
msg_steer_list:  db "error: --steer: a list of steering files is for --worker, whose requests pick one", 10, 0
msg_steer_copies: db "error: --steer: the steering file is for models with another number of copies of the residual stream", 10, 0
msg_steer_dim:   db "error: --steer: the steering file is for a model of another width", 10, 0
msg_steer_layer: db "error: --steer: the steering file names a layer that this model doesn't have", 10, 0
section .bss
alignb 8
steer_plans:     resq 2 * STEER_FILES   ; each plan's address and bytes
steer_tabs:      resq 1                 ; a table for each
steer_mem:       resq 1                 ; with a list, for each slot: a table and its records, steer_slot_sz bytes
steer_slot_sz:   resq 1
steer_slots:     resq 16                ; WS_MAX: by slot, the table of its request, or 0
steer_sum:       resd 1                 ; the plan's CRC-32C; 0: none
steer_n:         resd 2                 ; the list's plans; 0: no list
section .text
%ifndef QWEN35
section .bss
alignb 8
steer_tab2:      resq 4 * 256           ; steer_blocks: by place and the file's layer
section .text
%endif
