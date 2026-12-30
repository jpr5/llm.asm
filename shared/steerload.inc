; steerload.inc -- --steer PLAN: what server/internal/steer has read out of a steering file
; and checked (File.Plan). Included by the Linux engine's main.asm; steer.inc applies it.
; steercheck.inc says whether it is a plan for this model: a wrong one ends the engine
; with one line and status 78, which means that it would refuse every start. It never runs
; without its steering.
%define SP_CAP  (68 << 20)

extern sys_openat_ro
extern g_steer_tab
extern g_steer_flags
%ifndef QWEN35
extern g_gm_on
extern g_gh_on
extern g_gh_lt
extern g_arch_flags
%endif

%macro STEER_BAD 2                      ; j%1: the error %2
    j%-1    %%fine
    lea     rsi, [rel %2]
    jmp     steer_die
%%fine:
%endmacro

section .text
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
    mov     edi, SP_CAP
    call    sys_mmap_anon
    cmp     rax, -4095
    STEER_BAD ae, msg_steer_read
    mov     r13, rax                    ; the plan
    xor     r14d, r14d                  ; its bytes
.read:
    mov     rdi, r12
    lea     rsi, [r13 + r14]
    mov     edx, SP_CAP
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
%ifdef QWEN35
    cmp     qword [rel g_q4_on], 1      ; Qwen4: several streams
%else
    cmp     qword [rel g_gm_on], 3      ; Inkling 2
%endif
    STEER_BAD e, msg_steer_arch

    lea     rbx, [rel g_ctx]
    mov     rdi, r13
    mov     rsi, r14
    mov     rdx, [rbx + CTX_DIM]
    mov     rcx, [rbx + CTX_N_LAYERS]
    lea     r8, [rel g_steer_tab]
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
    mov     ebp, edx                    ; layers
    mov     r12d, [r13 + 20]
    mov     [rel g_steer_flags], r12d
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
%ifndef QWEN35
; steer_blocks(as steer_check): for Nemotron-H, whose file counts every block (a mixer, or an
; FFN) as a layer. The engine's layer is a mixer and the FFN after it, if one comes next.
; eax = 4: a block hasn't the part that the plan is for. Keeps rbx.
steer_blocks:
    push    rbx
    push    r12
    push    r13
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
    mov     r13, rdi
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
    lea     r9, [rel g_steer_tab]       ; by layer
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
steer_die:
    mov     edi, 2
    call    write_cstr
    mov     edi, 78
    call    sys_exit_group

section .rodata
msg_steer_on:    db "steering: ", 0
msg_steer_on2:   db " layers", 10, 0
msg_steer_read:  db "error: --steer: the plan can't be read", 10, 0
msg_steer_bad:   db "error: --steer: not a plan that tie or its server makes from a steering file", 10, 0
msg_steer_arch:  db "error: --steer: this kind of model isn't steered yet", 10, 0
msg_steer_block: db "error: --steer: the steering file is for what attention or an FFN adds, at a layer of this model that has none", 10, 0
msg_steer_dim:   db "error: --steer: the steering file is for a model of another width", 10, 0
msg_steer_layer: db "error: --steer: the steering file names a layer that this model doesn't have", 10, 0
section .text
%ifndef QWEN35
section .bss
alignb 8
steer_tab2:      resq 3 * 256           ; steer_blocks: by place and the file's layer
section .text
%endif
