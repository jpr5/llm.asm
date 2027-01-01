; ============================================================================
; late.asm -- the first reading of the model's files after ExitBootServices, with our
; own disk driver (nvme.asm), for the GPU images on AWS.  The firmware reads with one
; request at a time, whatever the disk can do.
;
; Before ExitBootServices everything about a file is settled but its bytes: how long it is, the
; memory for it, its check file (verify.asm), and where its pieces lie on the
; disk (pager.asm, fat_files).  late_file keeps that.  After it late_read reads each file
; once from start to end, compares it with its check file and takes its SHA-256,
; which nitro.asm then measures.  Until that is done nothing looks into a file, the
; network card is off, and the GPU has not been touched: who can change a file could
; otherwise have a bug in what reads it write the measurement.
;
; Off AWS, or when the disk is no NVMe disk or the volume isn't FAT32 with clusters of 4 KiB
; or more, the file is read before, through the firmware.  After ExitBootServices there is no way
; back to that: a disk that our driver cannot read then stops the machine.
;
;   late_file(rdi = 0: the model, 1: a Qwen4 model's table, rsi = bytes, rdx = memory for
;             all of it, or 0: in pieces, and pg_load has seen to them) -> rax = 0: it will be read
;             after ExitBootServices, or -1: read it now
;   late_read()   after it, with a clock. Returns with LOAD_FAILED set when a file does not
;                 match its check file: main.asm says it and stops
; ============================================================================

%include "bm.inc"

%define L_ON            0               ; a file: 1: it is read late, 2: it has been
%define L_LEN           8
%define L_MEM           16              ; its memory, 0: in pieces
%define L_EXT           24              ; where it lies (pager.asm)
%define L_NEXT          32
%define L_NAME          40              ; as in g_cfg's model, for what is said about it
%define L_PART_N        48
%define L_PART_SIZE     56
%define L_SHA           64
%define L_VF            96
%define L_SIZE          (L_VF + VF_CTX_SIZE)
%define DOT_SHIFT       28              ; a dot for every 256 MiB
%if L_SIZE & 15
%error "a file's record is a multiple of 16 bytes"
%endif

extern on_aws, nvme_efi_note, nvme_open, fat_files, pg_pass, pg_from_disk, g_efi_volume
extern g_pg_len, g_pg_ext, g_pg_next, g_pg_on, g_pg_sha, pg_ahead, nvme_wait, g_cfg, g_part_n, g_part_size, g_load
extern g_ple_state, g_ple_check, g_vf_ctx, g_vf_state, g_vf_check, vf_feed, vf_late_end, vf_moved
extern env_fill, boot_mark, clock_ms, kputs, kputu, plat_fatal

section .text
global late_file, late_read, late_sha, g_late

late_file:
    push    rbx
    push    r12
    push    r13
    imul    ebx, edi, L_SIZE
    lea     rax, [rel g_late]
    add     rbx, rax
    mov     r12, rsi
    mov     r13, rdx
    call    on_aws
    test    rax, rax
    jz      .no
    test    r13, r13
    jz      .there                      ; pg_load has asked these two
    mov     rdi, [rel g_efi_volume]
    call    nvme_efi_note
    test    rax, rax
    jnz     .no
    mov     [rel g_pg_len], r12
    call    fat_files
    test    rax, rax
    jnz     .no
.there:
    call    keep
    call    vf_moved                    ; its check is the record's alone: the next file has one of its own
    mov     [rbx + L_LEN], r12
    mov     [rbx + L_MEM], r13
    mov     rax, [rel g_cfg + CFG_MODEL]
    mov     [rbx + L_NAME], rax
    mov     qword [rbx + L_ON], 1
    xor     eax, eax
    jmp     .r
.no:
    mov     rax, -1
.r: pop     r13
    pop     r12
    pop     rbx
    ret

; late_sha(edi = file) -> rax = its SHA-256, or 0: it was not read here
late_sha:
    imul    edi, edi, L_SIZE
    lea     rax, [rel g_late]
    add     rdi, rax
    xor     eax, eax
    cmp     qword [rdi + L_ON], 2
    jne     .r
    lea     rax, [rdi + L_SHA]
.r: ret

; keep(rbx = a file's record): what the platform has of the file at hand, and its check
keep:
    mov     rax, [rel g_pg_len]
    mov     [rbx + L_LEN], rax
    mov     rax, [rel g_pg_ext]
    mov     [rbx + L_EXT], rax
    mov     rax, [rel g_pg_next]
    mov     [rbx + L_NEXT], rax
    mov     rax, [rel g_part_n]
    mov     [rbx + L_PART_N], rax
    mov     rax, [rel g_part_size]
    mov     [rbx + L_PART_SIZE], rax
    lea     rsi, [rel g_vf_ctx]
    lea     rdi, [rbx + L_VF]
    mov     ecx, VF_CTX_SIZE / 8
    rep     movsq
    ret

; take(rbx = its record): it is the file at hand again
take:
    mov     rax, [rbx + L_LEN]
    mov     [rel g_pg_len], rax
    mov     rax, [rbx + L_EXT]
    mov     [rel g_pg_ext], rax
    mov     rax, [rbx + L_NEXT]
    mov     [rel g_pg_next], rax
    mov     rax, [rbx + L_PART_N]
    mov     [rel g_part_n], rax
    mov     rax, [rbx + L_PART_SIZE]
    mov     [rel g_part_size], rax
    lea     rsi, [rbx + L_VF]
    lea     rdi, [rel g_vf_ctx]
    mov     ecx, VF_CTX_SIZE / 8
    rep     movsq
    ret

late_read:
    push    rbx
    push    r12
    push    r13
    mov     rax, [rel g_late + L_ON]
    or      rax, [rel g_late + L_SIZE + L_ON]
    jz      .r
    cmp     qword [rel g_load + LOAD_FAILED], 0 ; the start has failed: main.asm says why, and nothing more is read
    jne     .stop
    call    nvme_open
    lea     rdi, [rel s_no_nvme]
    test    rax, rax
    jnz     plat_fatal
    call    env_fill
    mov     [rel g_late_env], rax
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     r13, rax
    KPUTS   "model: reading "
    mov     rdi, [rel g_late + L_LEN]
    add     rdi, [rel g_late + L_SIZE + L_LEN]
    add     rdi, 0xFFFFF
    shr     rdi, 20
    call    kputu
    KPUTS   " MiB from the disk"
    lea     rbx, [rel g_late]
    cmp     qword [rbx + L_ON], 0
    jne     .table
    call    keep                        ; (the model was read before: its verdict, and where it lies)
.table:
    lea     rbx, [rel g_late + L_SIZE]  ; the table, then the model: what is said later is
    call    file                        ; about the model
    test    rax, rax
    jnz     .failed
    lea     rbx, [rel g_late]
    cmp     qword [rbx + L_ON], 0
    jne     .model
    call    take
.model:
    call    file
    test    rax, rax
    jnz     .failed
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, r13
    add     [rel g_load + LOAD_TICKS], rax
    mov     r13, rax
    KPUTS   "model: read, compared and hashed in "
    mov     rdi, r13
    call    clock_ms
    mov     rdi, rax
    call    kputu
    KPUTS   ` ms\n`
    mov     edi, BOOT_MODEL
    call    boot_mark
.r: pop     r13
    pop     r12
    pop     rbx
    ret
.failed:
    mov     qword [rel g_load + LOAD_FAILED], LOAD_FAILED_CHECK
.stop:
    mov     qword [rel g_pg_on], 0
    jmp     .r

; file(rbx = its record) -> rax = 0, or -1: it does not match its check file (the message
; is in ENV_ERRMSG). One that cannot be read stops the machine
file:
    sub     rsp, 8
    cmp     qword [rbx + L_ON], 1
    jne     .ok
    call    take
    mov     r12, [rel g_cfg + CFG_MODEL]
    mov     rax, [rbx + L_NAME]
    mov     [rel g_cfg + CFG_MODEL], rax
    lea     rdi, [rel from_disk]
    mov     rsi, [rbx + L_MEM]
    lea     rdx, [rbx + L_SHA]
    lea     rcx, [rel pg_ahead]
    call    pg_pass
    mov     [rsp], rax
    call    nvme_wait                   ; (what it asked for before it failed)
    KPUTS   `\n`
    cmp     qword [rsp], 0
    je      .check
    cmp     qword [rel g_vf_state], VF_FAILED
    lea     rdi, [rel s_unread]
    jne     plat_fatal
.check:
    mov     rdi, [rel g_late_env]
    call    vf_late_end
    mov     [rel g_cfg + CFG_MODEL], r12
    test    rax, rax
    jnz     .r
    mov     qword [rbx + L_ON], 2
    lea     rax, [rel g_late]
    cmp     rbx, rax
    jne     .table
    cmp     qword [rel g_pg_on], 0
    je      .ok
    lea     rsi, [rbx + L_SHA]          ; (nitro.asm and pager.asm have it from there)
    lea     rdi, [rel g_pg_sha]
    mov     ecx, 4
    rep     movsq
    jmp     .ok
.table:
    mov     rax, [rel g_vf_state]
    mov     [rel g_ple_state], rax
    mov     eax, [rel g_vf_check]
    mov     [rel g_ple_check], eax
.ok:
    xor     eax, eax
.r: add     rsp, 8
    ret

; from_disk(rdi = byte of the file, rsi = bytes, rdx = where) -> rax = 0 or -1: for pg_pass
from_disk:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    call    pg_from_disk
    test    rax, rax
    jnz     .r
    mov     rcx, [rel g_load + LOAD_READ]
    lea     rdx, [rcx + r12]
    mov     [rel g_load + LOAD_READ], rdx
    xor     rcx, rdx
    shr     rcx, DOT_SHIFT
    jz      .feed
    KPUTS   "."
.feed:
    mov     rdi, rbx
    mov     rsi, r13
    mov     rdx, r12
    call    vf_feed
.r: pop     r13
    pop     r12
    pop     rbx
    ret

section .rodata
s_no_nvme:      db "the disk cannot be read", 0
s_unread:       db "the model cannot be read from the disk", 0

section .bss
alignb 16
g_late:         resb 2 * L_SIZE         ; the model, a Qwen4 model's table
g_late_env:     resq 1
