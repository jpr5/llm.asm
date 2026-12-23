; ============================================================================
; parts.asm -- a payload file stored in parts (MODEL.BIN, MODEL.BIN.2 ..),
; since FAT32 holds no file of 4 GiB. The x86-64 side of
; aarch64/baremetal/platform/parts.s: same rules and messages.
;
;   parts_one(rdi = file)     the payload is this one file
;   parts_open(rdi = bytes of the whole file, rsi = bytes of a part, rdx =
;              bytes of the first part) -> rax = 0, or -1 with the message in
;              g_vf_msg: a part is missing, has another length than it should,
;              or is one too many
;   parts_extra(rdi = number) -> rax = 1 if a part of that number is there
;   parts_close()             the parts after the first
;   part_name(rdi = number from 1) -> rax = its file name
; ============================================================================

%include "bm.inc"

%define F_CLOSE         16
%define F_GETPOS        48
%define F_SETPOS        56
%define NAME_CUT        120             ; as efi_open

extern g_cfg, efi_open, efi_puts, g_vf_msg, g_vf_cname
extern msg_reset, msg_cat, msg_dec, msg_model

section .text
global parts_one, parts_open, parts_extra, parts_close, part_name
global g_part_file, g_part_size, g_part_n

parts_one:
    mov     [rel g_part_file], rdi
    mov     qword [rel g_part_size], -1 ; every offset is in the first file
    mov     qword [rel g_part_n], 1
    ret

part_name:
    mov     rsi, [rel g_cfg + CFG_MODEL]
    lea     r8, [rel g_part_name]
    xor     ecx, ecx
.l: mov     al, [rsi + rcx]
    test    al, al
    jz      .e
    mov     [r8 + rcx], al
    inc     ecx
    cmp     ecx, NAME_CUT - 4
    jb      .l
.e: cmp     rdi, 1
    jbe     .z
    mov     byte [r8 + rcx], '.'
    inc     ecx
    mov     eax, edi
    xor     edx, edx
    mov     r9d, 10
    div     r9d
    test    eax, eax
    jz      .u
    add     al, '0'
    mov     [r8 + rcx], al
    inc     ecx
.u: add     dl, '0'
    mov     [r8 + rcx], dl
    inc     ecx
.z: mov     byte [r8 + rcx], 0
    mov     rax, r8
    ret

parts_extra:
    sub     rsp, 40                     ; shadow space
    call    part_name
    mov     rdi, rax
    call    efi_open
    test    rax, rax
    jz      .r
    mov     rcx, rax
    call    [rax + F_CLOSE]
    mov     eax, 1
.r: add     rsp, 40
    ret

parts_open:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; shadow space, a position; rsp 16-aligned
    mov     r12, rdi                    ; the whole file
    mov     r13, rsi                    ; bytes of a part
    mov     r14, rdx                    ; this part's bytes
    mov     [rel g_part_size], r13
    lea     rax, [r12 + r13 - 1]
    xor     edx, edx
    div     r13
    mov     r15, rax                    ; parts
    mov     ebx, 1                      ; this part
    jmp     .length
.next:
    mov     rdi, rbx
    call    part_name
    mov     rdi, rax
    call    efi_open
    test    rax, rax
    jz      .missing
    lea     rcx, [rel g_part_file]
    mov     [rcx + rbx * 8 - 8], rax
    mov     [rel g_part_n], rbx
    mov     rbp, rax                    ; size: seek to the end, read the position
    mov     rcx, rax
    mov     rdx, -1
    call    [rbp + F_SETPOS]
    mov     qword [rsp + 40], 0
    mov     rcx, rbp
    lea     rdx, [rsp + 40]
    call    [rbp + F_GETPOS]
    mov     r14, [rsp + 40]
.length:
    lea     rax, [rbx - 1]
    mul     r13
    mov     rbp, r12
    sub     rbp, rax                    ; what is left of the file from here
    cmp     rbp, r13
    cmova   rbp, r13                    ; this part's length
    cmp     r14, rbp
    jne     .bad_length
    inc     rbx
    cmp     rbx, r15
    jbe     .next
    mov     rdi, rbx                    ; and no part after the last
    call    parts_extra
    test    rax, rax
    jnz     .extra
    call    msg_reset                   ; "loading MODEL.BIN (3 parts)..."
    lea     rdi, [rel s_open]
    call    msg_cat
    mov     rdi, r15
    call    msg_dec
    lea     rdi, [rel s_parts_c]
    call    msg_cat
    lea     rdi, [rel g_vf_msg]
    call    efi_puts
    xor     eax, eax
    jmp     .r
.missing:                               ; "MODEL.BIN.2 is missing: MODEL.CRC expects MODEL.BIN in 3 parts"
    call    msg_part
    lea     rdi, [rel s_missing]
    jmp     .expects
.extra:
    call    msg_part
    lea     rdi, [rel s_there]
.expects:
    call    msg_cat
    lea     rdi, [rel g_vf_cname]
    call    msg_cat
    lea     rdi, [rel s_expects]
    call    msg_cat
    call    msg_model
    lea     rdi, [rel s_in]
    call    msg_cat
    mov     rdi, r15
    call    msg_dec
    lea     rdi, [rel s_parts]
    call    msg_cat
    jmp     .fail
.bad_length:                            ; "MODEL.BIN.2 has N bytes, MODEL.CRC expects M in part 2 of 3: ..."
    call    msg_part
    lea     rdi, [rel s_has]
    call    msg_cat
    mov     rdi, r14
    call    msg_dec
    lea     rdi, [rel s_bytes]
    call    msg_cat
    lea     rdi, [rel g_vf_cname]
    call    msg_cat
    lea     rdi, [rel s_expects]
    call    msg_cat
    mov     rdi, rbp
    call    msg_dec
    lea     rdi, [rel s_in_part]
    call    msg_cat
    mov     rdi, rbx
    call    msg_dec
    lea     rdi, [rel s_of]
    call    msg_cat
    mov     rdi, r15
    call    msg_dec
    lea     rdi, [rel s_place]
    call    msg_cat
.fail:
    mov     rax, -1
.r: add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; msg_part(): "error: " and the name of part rbx
msg_part:
    sub     rsp, 8
    call    msg_reset
    lea     rdi, [rel s_err]
    call    msg_cat
    mov     rdi, rbx
    call    part_name
    mov     rdi, rax
    call    msg_cat
    add     rsp, 8
    ret

parts_close:
    push    rbx
    sub     rsp, 32                     ; shadow space
    mov     rbx, [rel g_part_n]
.l: cmp     rbx, 1
    jbe     .r
    dec     rbx
    lea     rcx, [rel g_part_file]
    mov     rcx, [rcx + rbx * 8]
    call    [rcx + F_CLOSE]
    jmp     .l
.r: mov     qword [rel g_part_file], 0
    add     rsp, 32
    pop     rbx
    ret

section .rodata
s_open:         db " (", 0
s_parts_c:      db " parts)", 0
s_err:          db "error: ", 0
s_missing:      db " is missing: ", 0
s_there:        db " is there, but ", 0
s_expects:      db " expects ", 0
s_in:           db " in ", 0
s_parts:        db " parts", 10, 0
s_has:          db " has ", 0
s_bytes:        db " bytes, ", 0
s_in_part:      db " in part ", 0
s_of:           db " of ", 0
s_place:        db ": the part is cut short or not in its place", 10, 0

section .bss
alignb 8
g_part_n:       resq 1                  ; parts opened (1: one file)
g_part_size:    resq 1                  ; bytes of every part but the last
g_part_file:    resq PARTS_MAX
g_part_name:    resb 128
