; ============================================================================
; ple.asm -- a Qwen4 model's second file, its PLE table, for the GPU images: ple=
; in LLM.CFG names it.  Read whole into memory before the model, and
; checked against its own check file like the model (verify.asm, parts.asm: they
; go by the name in g_cfg's model, which is the table's while this runs).  The
; engine looks rows up in it for every token, so it stays in memory; the model,
; which the card takes, may then be read in pieces (pager.asm).
;
;   ple_load(rdi = plat_env) -> rax = 0 (also without ple=), or -1 with ENV_ERRMSG set.
;             Before ExitBootServices. On AWS it is read after it, with the model (late.asm)
; ============================================================================

%include "bm.inc"

%define F_CLOSE         16
%define F_GETPOS        48
%define F_SETPOS        56

extern g_cfg, g_efi_model, efi_puts, efi_open, efi_file_read, efi_load_alloc, parts_one, parts_close
extern late_file
extern vf_begin, vf_absent, vf_end, vf_failed, g_vf_state, g_vf_check, g_vf_msg, msg_reset, msg_cat, msg_model

section .text
global ple_load, g_ple_mem, g_ple_len, g_ple_state, g_ple_check

ple_load:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 32                     ; what UEFI calls may use
    mov     r13, rdi
    lea     r12, [rel g_cfg]
    mov     rax, [r12 + CFG_PLE]
    test    rax, rax
    jz      .none
    mov     rbx, [r12 + CFG_MODEL]
    mov     [rel g_ple_model], rbx
    mov     [r12 + CFG_MODEL], rax
    lea     rdi, [rel s_loading]
    call    efi_puts
    mov     rdi, [r12 + CFG_MODEL]
    call    efi_puts
    mov     rdi, [r12 + CFG_MODEL]
    call    efi_open
    mov     r15, rax
    mov     [rel g_efi_model], rax      ; (what efi_file_read reads)
    test    rax, rax
    jz      .missing
    mov     rdi, r15
    call    parts_one
    mov     rcx, r15                    ; its length: to the end, and back
    mov     rdx, -1
    call    [r15 + F_SETPOS]
    mov     rcx, r15
    lea     rdx, [rel g_ple_len]
    call    [r15 + F_GETPOS]
    mov     rcx, r15
    xor     edx, edx
    call    [r15 + F_SETPOS]
    mov     r14, [rel g_ple_len]
    test    r14, r14
    jz      .missing
    mov     [r13 + ENV_FILE_SIZE], r14
    mov     rdi, r14
    mov     rsi, r13
    call    vf_begin
    test    rax, rax
    js      .fail
    mov     r14, [r13 + ENV_FILE_SIZE]  ; all of its parts
    mov     rdi, r14
    xor     esi, esi
    call    efi_load_alloc
    mov     rbx, rax
    lea     rdi, [rel s_no_mem]
    test    rax, rax
    jz      .say
    mov     edi, 1
    mov     rsi, r14
    mov     rdx, rbx
    call    late_file
    test    rax, rax
    jz      .late
    xor     edi, edi
    mov     rsi, r14
    mov     rdx, rbx
    call    efi_file_read
    test    rax, rax
    jz      .read
    call    vf_failed                   ; a block that did not match has its own message
    test    rax, rax
    jnz     .end
    lea     rdi, [rel s_unread]
    jmp     .say
.read:
    lea     rdi, [rel s_nl]
    call    efi_puts
.end:
    mov     rdi, r13
    call    vf_end
    test    rax, rax
    js      .fail
    mov     [rel g_ple_mem], rbx
    mov     [rel g_ple_len], r14
    mov     rax, [rel g_vf_state]
    mov     [rel g_ple_state], rax
    mov     eax, [rel g_vf_check]
    mov     [rel g_ple_check], eax
    call    .close
    xor     eax, eax
    jmp     .r
.late:
    lea     rdi, [rel s_nl]
    call    efi_puts
    mov     [rel g_ple_mem], rbx
    mov     [rel g_ple_len], r14
    call    .close
    xor     eax, eax
    jmp     .r
.missing:
    lea     rdi, [rel s_missing]
.say:                                   ; "error: PLE.GGUF ..."
    mov     rbx, rdi
    call    msg_reset
    lea     rdi, [rel s_err]
    call    msg_cat
    call    msg_model
    mov     rdi, rbx
    call    msg_cat
    lea     rax, [rel g_vf_msg]
    mov     [r13 + ENV_ERRMSG], rax
.fail:
    call    .close
    mov     rax, -1
    jmp     .r
.none:
    xor     eax, eax
.r: add     rsp, 32
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.close:                                 ; the file, and the model's name back in its place
    sub     rsp, 40
    test    r15, r15
    jz      .name
    call    parts_close
    mov     rcx, r15
    call    [r15 + F_CLOSE]
    mov     qword [rel g_efi_model], 0
.name:
    mov     rax, [rel g_ple_model]
    mov     [r12 + CFG_MODEL], rax
    add     rsp, 40
    ret

section .rodata
s_loading:      db "loading ", 0
s_nl:           db 13, 10, 0
s_err:          db "error: ", 0
s_missing:      db ", the PLE table that ple= names, is not on the disk", 10, 0
s_no_mem:       db ", the PLE table, does not fit in this machine's memory", 10, 0
s_unread:       db ", the PLE table, cannot be read", 10, 0

section .bss
alignb 8
g_ple_mem:      resq 1                  ; the table in memory, or 0, and its bytes
g_ple_len:      resq 1
g_ple_state:    resq 1                  ; its check (verify.asm VF_*)
g_ple_model:    resq 1                  ; the model's name meanwhile
g_ple_check:    resd 1                  ; the check file's own CRC
