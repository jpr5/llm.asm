; steerload.inc -- --steer PLAN: what server/internal/steer has read out of a steering file
; and checked (File.Plan). Included by the Linux engine's main.asm; steer.inc applies it.
; Nothing in the plan is believed: a wrong one ends the engine with one line and status 78,
; which means that it would refuse every start. It never runs without its steering.
;
;   0  "TIESTEER"   8 u32 version 1   12 u32 width   16 u32 records
;  20  u32 flags: 1 STEER_RELU, 2 reads of their own, 4 STEER_ADD; bits 8 and 9: the place
;  24  zeros to 64
;  64  the records (steer.inc), in the order of their layers, 0 for both addresses
;      zeros to a multiple of 64; then each record's write, f32, and each one's read
%define SP_CAP  (68 << 20)
%define SP_ROWS 4095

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
    cmp     r14, 64
    STEER_BAD b, msg_steer_bad
    mov     rax, 0x5245455453454954     ; "TIESTEER"
    cmp     [r13], rax
    STEER_BAD ne, msg_steer_bad
    cmp     dword [r13 + 8], 1
    STEER_BAD ne, msg_steer_bad
    mov     r12d, [r13 + 20]            ; flags: known ones, a place, and with
    mov     eax, r12d                   ; STEER_ADD no other
    and     eax, ~0x307
    or      rax, [r13 + 24]
    or      rax, [r13 + 32]
    or      rax, [r13 + 40]
    or      rax, [r13 + 48]
    or      rax, [r13 + 56]
    STEER_BAD nz, msg_steer_bad
    mov     eax, r12d
    and     eax, 0x300
    cmp     eax, 0x300
    STEER_BAD e, msg_steer_bad
    mov     eax, r12d
    and     eax, 7
    cmp     eax, STEER_ADD
    STEER_BAD a, msg_steer_bad

    ; Qwen3, dense, and nothing else: the one family this was tried on
    mov     rax, [rel g_arch_flags]
    or      rax, [rel g_gm_on]
    or      rax, [rel g_gh_on]
    or      rax, [rel g_nme_e]
    STEER_BAD nz, msg_steer_arch

    lea     rbx, [rel g_ctx]
    mov     eax, [r13 + 12]
    mov     r8, [rbx + CTX_DIM]
    cmp     rax, r8
    STEER_BAD ne, msg_steer_dim
    mov     r9d, [r13 + 16]             ; records; none: alpha 0
    cmp     r9d, SP_ROWS
    STEER_BAD a, msg_steer_bad
    shl     r8, 2                       ; bytes of a vector
    mov     rcx, r9
    shl     rcx, 5
    add     rcx, 64 + 63
    and     rcx, -64                    ; where the writes begin
    mov     rax, r9
    imul    rax, r8
    lea     rdx, [rcx + rax]            ; where the reads begin: there, or the writes
    add     rax, rdx
    test    r12d, 2
    cmovz   rax, rdx
    cmovz   rdx, rcx
    cmp     rax, r14
    STEER_BAD ne, msg_steer_bad

    ; every value is a finite number
    lea     rsi, [r13 + rcx]
    lea     rdi, [r13 + r14]
.value:
    cmp     rsi, rdi
    jae     .values_ok
    mov     eax, [rsi]
    and     eax, 0x7F800000
    cmp     eax, 0x7F800000
    STEER_BAD e, msg_steer_bad
    add     rsi, 4
    jmp     .value
.values_ok:
    add     rcx, r13                    ; the next write
    add     rdx, r13                    ; the next read
    lea     rsi, [r13 + 64]             ; the next record
    mov     eax, r12d
    and     eax, 0x300                  ; the place's table
    lea     r15, [rel g_steer_tab]
    lea     r15, [r15 + rax * 8]
    mov     r10, -1                     ; the layer before,
    mov     r11d, 1                     ; and the records it had from there on
    xor     ebp, ebp                    ; layers
.record:
    test    r9d, r9d
    jz      .records_done
    mov     rax, [rsi + 16]
    or      rax, [rsi + 24]
    STEER_BAD nz, msg_steer_bad
    mov     eax, [rsi + 8]
    and     eax, 0x7F800000
    cmp     eax, 0x7F800000
    STEER_BAD e, msg_steer_bad
    mov     eax, [rsi + 12]
    and     eax, 0x7F800000
    cmp     eax, 0x7F800000
    STEER_BAD e, msg_steer_bad
    mov     eax, [rsi]
    mov     edi, [rsi + 4]
    cmp     r11d, 1
    je      .new_layer
    dec     r11d                        ; one more of the same layer
    cmp     rax, r10
    STEER_BAD ne, msg_steer_bad
    cmp     edi, r11d
    STEER_BAD ne, msg_steer_bad
    jmp     .take
.new_layer:
    cmp     rax, r10                    ; a new one, further on
    STEER_BAD le, msg_steer_bad
    cmp     rax, [rbx + CTX_N_LAYERS]
    STEER_BAD ae, msg_steer_layer
    lea     r10d, [rdi - 1]
    cmp     r10d, 32
    STEER_BAD ae, msg_steer_bad
    mov     [r15 + rax * 8], rsi
    mov     r10, rax
    mov     r11d, edi
    inc     ebp
.take:
    mov     [rsi + 16], rdx
    mov     [rsi + 24], rcx
    add     rcx, r8
    add     rdx, r8
    add     rsi, 32
    dec     r9d
    jmp     .record
.records_done:
    cmp     r11d, 1
    STEER_BAD ne, msg_steer_bad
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
