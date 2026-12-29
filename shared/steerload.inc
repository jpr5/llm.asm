; steerload.inc -- --steer PLAN: what server/internal/steer has read out of a steering file
; and checked (File.Plan). Included by the Linux engine's main.asm; steer.inc applies it.
; steercheck.inc says whether it is a plan for this model: a wrong one ends the engine
; with one line and status 78, which means that it would refuse every start. It never runs
; without its steering.
%define SP_CAP  (68 << 20)

extern sys_openat_ro
extern g_steer_tab
extern g_steer_flags
extern g_gm_on
extern g_gh_on
extern g_nme_e
extern g_arch_flags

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

    ; Qwen3, dense, and nothing else: the one family this was tried on
    mov     rax, [rel g_arch_flags]
    or      rax, [rel g_gm_on]
    or      rax, [rel g_gh_on]
    or      rax, [rel g_nme_e]
    STEER_BAD nz, msg_steer_arch

    lea     rbx, [rel g_ctx]
    mov     rdi, r13
    mov     rsi, r14
    mov     rdx, [rbx + CTX_DIM]
    mov     rcx, [rbx + CTX_N_LAYERS]
    lea     r8, [rel g_steer_tab]
    call    steer_check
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
msg_steer_arch:  db "error: --steer: only for Qwen3 models without experts", 10, 0
msg_steer_dim:   db "error: --steer: the steering file is for a model of another width", 10, 0
msg_steer_layer: db "error: --steer: the steering file names a layer that this model doesn't have", 10, 0
section .text
