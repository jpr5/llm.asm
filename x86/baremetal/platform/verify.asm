; ============================================================================
; verify.asm -- the model check: the payload file against its check file.
;
; The x86-64 side of aarch64/baremetal/platform/verify.s, same behaviour and
; messages: MODEL.CRC beside MODEL.BIN holds one CRC32C per block of the
; payload (server/internal/modelcrc's format). What the engine asks for goes
; through vf_read: the firmware reads whole blocks, vf_feed compares each right
; after the Read call, and only then the engine gets it. The bytes that it keeps
; are the ones that were compared, also where it reads a place twice; a block
; that it wants a part of is read into a block of our own, which the next read
; may go on from. Blocks that nobody asked for are read after the load step
; (vf_end), so that all of the file has been compared.
; A mismatch stops the boot like any other load error; no check file boots
; "unverified"; verify=0 in LLM.CFG skips the check ("off"). A model stored
; in parts (parts.asm) is one file here, opened by vf_begin; it does not
; start without its check file, which holds the length of a part.
;
;   vf_begin(rdi = payload bytes, rsi = plat_env)  before the load step; sets
;                                  ENV_FILE_SIZE for a file in parts
;   vf_absent(rdi = plat_env)      no payload file: -1 if a later part is there
;   vf_read(rdi = file offset, rsi = length, rdx = destination)  the engine's reads
;   vf_feed(rdi = file offset, rsi = bytes, rdx = length)  efi_file_read
;   vf_end(rdi = plat_env)                         after it, file still open
;   vf_json / vf_print                             /v1/internal/boot, console
;
; CRC32C with SSE4.2's crc32, three streams at once joined with PCLMULQDQ
; (CPUID). Nothing here runs after the load step: inference is untouched.
; ============================================================================

%include "bm.inc"

%define VF_NONE         0               ; no payload file
%define VF_OFF          1               ; verify=0
%define VF_UNVERIFIED   2               ; no check file (or no SSE4.2)
                                        ; 3 VF_ON (bm.inc): checking; after vf_end: verified
                                        ; 4 VF_FAILED (bm.inc): it is not the file that was checked

%define HDR             32
%define MAGIC           0x43524354      ; "TCRC"
%define MIN_SHIFT       12
%define MAX_SHIFT       23
%define H_PART          24              ; u32: bytes of a part, 0 for one file
%define ST_DONE         63              ; block state: bit 63 checked, bits 32..55 bytes
                                        ; hashed so far, bits 0..31 the running CRC
%define STREAM          1024
%define NAME_MAX        128
%define MSG_MAX         320

extern g_cfg, g_load, k_streq, efi_puts, efi_slurp, efi_pages_alloc, efi_pages_free, efi_file_read
extern ob_s, ob_u, kputs, kputu, clock_ms
extern parts_open, parts_extra, part_name, g_part_n, g_part_size

section .text
global vf_begin, vf_again, vf_read, vf_feed, vf_end, vf_failed, vf_json, vf_print, g_vf_state, g_vf_ticks, g_vf_check
global vf_absent, msg_reset, msg_cat, msg_dec, msg_model, g_vf_msg, g_vf_cname ; parts.asm
%ifdef BM_PAGER
global vf_late_end, vf_moved, g_vf_ctx   ; late.asm
%endif

; ----------------------------------------------------------------------------
; crc_upd(edi = crc, rsi = bytes, rdx = length) -> eax: crc32's value (no
; inversions). Clobbers rax, rcx, rdx, rsi, r8, r9, xmm0-xmm3.
; ----------------------------------------------------------------------------
crc_upd:
    mov     eax, edi
    cmp     qword [rel g_vf_clmul], 0
    je      .one
.three:
    cmp     rdx, 3 * STREAM
    jb      .one
    xor     r8d, r8d
    xor     r9d, r9d
    mov     ecx, STREAM / 8
.l3:
    crc32   rax, qword [rsi]
    crc32   r8, qword [rsi + STREAM]
    crc32   r9, qword [rsi + 2 * STREAM]
    add     rsi, 8
    dec     ecx
    jnz     .l3
    add     rsi, 2 * STREAM
    ; first stream moved 2*STREAM bytes on, the second STREAM: crc * x^(8n-33),
    ; then crc32 over the 64-bit product reduces it (crc << 8n mod P)
    movd    xmm0, eax
    movq    xmm1, [rel k_2s]
    pclmulqdq xmm0, xmm1, 0
    movd    xmm2, r8d
    movq    xmm3, [rel k_1s]
    pclmulqdq xmm2, xmm3, 0
    pxor    xmm0, xmm2
    movq    rcx, xmm0
    xor     eax, eax
    crc32   rax, rcx
    xor     eax, r9d
    sub     rdx, 3 * STREAM
    jmp     .three
.one:
    cmp     rdx, 32
    jb      .eight
.l1:
    crc32   rax, qword [rsi]
    crc32   rax, qword [rsi + 8]
    crc32   rax, qword [rsi + 16]
    crc32   rax, qword [rsi + 24]
    add     rsi, 32
    sub     rdx, 32
    cmp     rdx, 32
    jae     .l1
.eight:
    cmp     rdx, 8
    jb      .bytes
    crc32   rax, qword [rsi]
    add     rsi, 8
    sub     rdx, 8
    jmp     .eight
.bytes:
    test    rdx, rdx
    jz      .r
    crc32   eax, byte [rsi]
    inc     rsi
    dec     rdx
    jmp     .bytes
.r: ret

; ----------------------------------------------------------------------------
; vf_feed(rdi = file offset, rsi = bytes just read, rdx = length) -> rax = 0,
; or -1: a block does not match (its offset in g_vf_bad, g_vf_state VF_FAILED)
; ----------------------------------------------------------------------------
vf_feed:
    cmp     qword [rel g_vf_state], VF_ON
    je      .go
    xor     eax, eax
    ret
.go:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     rbx, rdi                    ; offset
    mov     r12, rsi                    ; bytes
    mov     r13, rdx                    ; left
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [rsp], rax                  ; start
.loop:
    test    r13, r13
    jz      .ok
    mov     rcx, [rel g_vf_shift]
    mov     r14, rbx
    shr     r14, cl                     ; block
    mov     rax, r14
    shl     rax, cl                     ; its first byte
    cmp     rax, [rel g_vf_size]
    jae     .ok                         ; past the end: not ours to judge
    mov     r8, rbx
    sub     r8, rax                     ; offset in the block
    mov     r9, [rel g_vf_size]
    sub     r9, rax
    mov     r10d, 1
    shl     r10, cl
    cmp     r9, r10
    cmova   r9, r10                     ; block length
    mov     r15, r9
    sub     r15, r8
    cmp     r15, r13
    cmova   r15, r13                    ; this piece
    mov     r11, [rel g_vf_st]
    mov     rbp, [r11 + r14 * 8]
    bt      rbp, ST_DONE
    jc      .next
    mov     rax, rbp
    shr     rax, 32
    and     eax, 0xFFFFFF               ; bytes hashed in order
    cmp     r8, rax
    ja      .bad                        ; (cannot be: a gap before this piece)
    lea     rcx, [r8 + r15]
    cmp     rcx, rax
    jbe     .next                       ; all of it hashed before
    mov     [rsp + 8], rcx              ; new count
    mov     [rsp + 16], r9              ; block length
    mov     edi, ebp
    lea     rsi, [r12 + rax]
    sub     rsi, r8
    mov     rdx, rcx
    sub     rdx, rax
    call    crc_upd
    mov     rcx, [rsp + 8]
    cmp     rcx, [rsp + 16]
    jb      .part
    not     eax                         ; block complete: its CRC32C
    mov     r11, [rel g_vf_tab]
    cmp     eax, [r11 + r14 * 4]
    jne     .bad
    mov     rbp, 1 << ST_DONE
    jmp     .store
.part:
    mov     ebp, eax
    shl     rcx, 32
    or      rbp, rcx
.store:
    mov     r11, [rel g_vf_st]
    mov     [r11 + r14 * 8], rbp
    jmp     .next
.next:
    add     rbx, r15
    add     r12, r15
    sub     r13, r15
    jmp     .loop
.bad:
    mov     rcx, [rel g_vf_shift]
    shl     r14, cl
    mov     [rel g_vf_bad], r14
    mov     qword [rel g_vf_state], VF_FAILED
    mov     rbx, -1
    jmp     .out
.ok:
    xor     ebx, ebx
.out:
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, [rsp]
    add     [rel g_vf_ticks], rax
    mov     rax, rbx
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; vf_read(rdi = file offset, rsi = length, rdx = destination) -> rax = 0, or -1:
; efi_file_read for everybody but the check itself. While a check file is at hand
; every byte that comes back has been compared in this reading
; ----------------------------------------------------------------------------
vf_read:
    mov     rax, [rel g_vf_state]
    cmp     rax, VF_ON
    je      .go
    cmp     rax, VF_FAILED
    jne     efi_file_read
    mov     rax, -1                     ; nothing more of a file that did not match
    ret
.go:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8
    mov     r12, rdi                    ; offset
    mov     r13, rsi                    ; left
    mov     r14, rdx                    ; destination
.next:
    test    r13, r13
    jz      .ok
    mov     r15, [rel g_vf_size]
    sub     r15, r12                    ; bytes to the file's end
    jbe     .no
    mov     rcx, [rel g_vf_shift]
    mov     eax, 1
    shl     rax, cl
    lea     rbp, [rax - 1]
    and     rbp, r12                    ; where in its block
    jnz     .part
    mov     rbx, r13                    ; all the rest of the file, or as many whole blocks
    cmp     r13, r15
    ja      .no
    je      .whole
    neg     rax
    and     rbx, rax
    jz      .part
.whole:
    mov     rdi, r12
    mov     rsi, rbx
    call    vf_fresh
    mov     rdi, r12
    mov     rsi, rbx
    mov     rdx, r14
    call    efi_file_read
    test    rax, rax
    jnz     .no
    jmp     .on
.part:                                  ; a block of our own, unless it is there from the last time
    mov     rbx, r12
    sub     rbx, rbp
    cmp     rbx, [rel g_vf_held]
    je      .held
    mov     qword [rel g_vf_held], -1
    mov     rdi, rbx
    call    vf_len
    mov     rsi, rax
    mov     rdi, rbx
    call    vf_fresh
    mov     rdi, rbx
    call    vf_len
    mov     rsi, rax
    mov     rdi, rbx
    mov     rdx, [rel g_vf_hold]
    call    efi_file_read
    test    rax, rax
    jnz     .no
    mov     [rel g_vf_held], rbx
.held:
    mov     rdi, rbx
    call    vf_len
    sub     rax, rbp                    ; bytes of the block from here on
    cmp     rax, r13
    cmova   rax, r13
    mov     rbx, rax
    mov     rsi, [rel g_vf_hold]
    add     rsi, rbp
    mov     rdi, r14
    mov     rcx, rbx
    rep     movsb
.on:
    add     r12, rbx
    add     r14, rbx
    sub     r13, rbx
    jmp     .next
.ok:
    xor     eax, eax
    jmp     .r
.no:
    mov     rax, -1
.r: add     rsp, 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; vf_len(rdi = a block's first byte, inside the file) -> rax = its bytes. Clobbers rcx
vf_len:
    mov     rcx, [rel g_vf_shift]
    mov     eax, 1
    shl     rax, cl
    mov     rcx, [rel g_vf_size]
    sub     rcx, rdi
    cmp     rax, rcx
    cmova   rax, rcx
    ret

; vf_fresh(rdi = a block's first byte, rsi = bytes): these blocks are about to be read:
; nothing hashed, CRC ~0. Clobbers rax, rcx, rdi, rsi
vf_fresh:
    mov     rcx, [rel g_vf_shift]
    shr     rdi, cl
    mov     eax, 1
    shl     rax, cl
    lea     rsi, [rsi + rax - 1]
    shr     rsi, cl
    mov     rcx, [rel g_vf_st]
    lea     rdi, [rcx + rdi * 8]
    mov     rcx, rsi
    mov     eax, 0xFFFFFFFF
    rep     stosq
    ret

; vf_failed() -> rax = 1 if a block did not match
vf_failed:
    xor     eax, eax
    cmp     qword [rel g_vf_state], VF_FAILED
    sete    al
    ret

; vf_again(): every block: nothing hashed, CRC ~0. The file is about to be read, for
; the first time or again (efi.asm)
vf_again:
    cmp     qword [rel g_vf_state], VF_ON
    jne     .r
    mov     rdi, [rel g_vf_st]
    mov     rcx, [rel g_vf_nblk]
    mov     eax, 0xFFFFFFFF
    rep     stosq
    mov     qword [rel g_vf_held], -1
.r: ret

; ----------------------------------------------------------------------------
; vf_begin(rdi = payload bytes, rsi = plat_env) -> rax = 0, or -1 with
; ENV_ERRMSG set: the check file is damaged or belongs to another file.
; ----------------------------------------------------------------------------
vf_begin:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; payload bytes
    mov     r13, rsi                    ; env
    mov     [rel g_vf_size], r12
    call    vf_names
    mov     rdi, [rel g_cfg + CFG_VERIFY]
    test    rdi, rdi
    jz      .on
    lea     rsi, [rel s_off]
    call    k_streq
    test    rax, rax
    jz      .on
    mov     qword [rel g_vf_state], VF_OFF
    lea     rdi, [rel s_is_off]
    call    efi_puts
    jmp     .unchecked
.on:
    mov     eax, 1
    cpuid                               ; ECX bit 20 SSE4.2, bit 1 PCLMULQDQ
    xor     eax, eax
    bt      ecx, 1
    setc    al
    mov     [rel g_vf_clmul], rax
    bt      ecx, 20
    jc      .insn
    mov     qword [rel g_vf_state], VF_UNVERIFIED
    lea     rdi, [rel s_no_insn]
    call    efi_puts
    jmp     .unchecked
.insn:
    lea     rdi, [rel g_vf_cname]
    call    efi_slurp
    test    rax, rax
    jnz     .have
    mov     edi, 2                      ; no check file: no model in parts
    call    parts_extra
    test    rax, rax
    jnz     .no_crc
    mov     qword [rel g_vf_state], VF_UNVERIFIED  ; and boot, unverified
    lea     rdi, [rel s_nl]
    call    efi_puts
    lea     rdi, [rel s_mc]
    call    efi_puts
    lea     rdi, [rel s_no]
    call    efi_puts
    lea     rdi, [rel g_vf_cname]
    call    efi_puts
    lea     rdi, [rel s_unverified]
    call    efi_puts
    jmp     .ok
.have:
    cmp     rax, -1
    je      .unreadable
    mov     rbx, rax                    ; check file
    mov     r14, rdx                    ; its bytes
    mov     [rel g_vf_buf], rbx
    mov     [rel g_vf_buflen], r14
    cmp     r14, HDR + 4
    jb      .damaged
    lea     rdi, [r14 - HDR]            ; states: 8 bytes per 4-byte entry
    add     rdi, rdi
    mov     [rel g_vf_stlen], rdi
    call    efi_pages_alloc
    test    rax, rax
    jz      .nomem
    mov     [rel g_vf_st], rax
    cmp     dword [rbx], MAGIC
    jne     .damaged
    cmp     dword [rbx + 4], 1
    jne     .damaged
    mov     r15, [rbx + 8]              ; its file size
    mov     eax, [rbx + 16]             ; block size
    lea     ecx, [rax - 1]
    test    eax, ecx
    jnz     .damaged
    test    eax, eax
    jz      .damaged
    bsr     ecx, eax                    ; log2
    cmp     ecx, MIN_SHIFT
    jb      .damaged
    cmp     ecx, MAX_SHIFT
    ja      .damaged
    mov     [rel g_vf_shift], rcx
    mov     rdx, r15
    add     rdx, rax
    dec     rdx
    shr     rdx, cl                     ; blocks for that size
    mov     eax, [rbx + 20]
    cmp     rdx, rax
    jne     .damaged
    mov     [rel g_vf_nblk], rax
    lea     rax, [rax * 4 + HDR]
    cmp     rax, r14
    jne     .damaged
    mov     edi, -1                     ; its own CRC: header bytes 0..27, then the table
    mov     rsi, rbx
    mov     edx, 28
    call    crc_upd
    mov     edi, eax
    lea     rsi, [rbx + HDR]
    lea     rdx, [r14 - HDR]
    call    crc_upd
    not     eax
    cmp     eax, [rbx + 28]
    jne     .damaged
    mov     [rel g_vf_check], eax
    mov     esi, [rbx + H_PART]
    test    esi, esi
    jz      .one
    mov     eax, [rbx + 16]             ; parts: whole blocks, two or more of them
    dec     eax
    test    esi, eax
    jnz     .damaged
    call    vf_parts
    cmp     rax, 1
    je      .damaged
    test    rax, rax
    js      .fail
    jmp     .sized
.one:
    mov     edi, 2                      ; one file: no second part
    call    parts_extra
    test    rax, rax
    jnz     .extra
    cmp     r15, r12
    jne     .other
.sized:
    mov     rcx, [rel g_vf_shift]
    mov     edi, 1
    shl     rdi, cl
    call    efi_pages_alloc             ; a block of our own (vf_read)
    test    rax, rax
    jz      .nomem
    mov     [rel g_vf_hold], rax
    lea     rax, [rbx + HDR]
    mov     [rel g_vf_tab], rax
    mov     qword [rel g_vf_state], VF_ON
    call    vf_again
.ok:
    xor     eax, eax
    jmp     .ret
    ; the contents are not checked (verify=0, or no SSE4.2), but a model in
    ; parts is still all there: numbers and lengths as in the check file.
    ; Anything else about the check file is left alone, as for one file.
.unchecked:
    lea     rdi, [rel g_vf_cname]
    call    efi_slurp
    mov     rbx, rax
    test    rax, rax
    jz      .alone
    cmp     rax, -1
    je      .alone
    mov     [rel g_vf_buf], rax
    mov     [rel g_vf_buflen], rdx
    cmp     rdx, HDR + 4
    jb      .alone
    cmp     dword [rbx], MAGIC
    jne     .alone
    cmp     dword [rbx + 4], 1
    jne     .alone
    mov     r15, [rbx + 8]
    mov     esi, [rbx + H_PART]
    test    esi, esi
    jz      .alone
    call    vf_parts
    test    rax, rax
    js      .fail
    jnz     .alone
    call    vf_release
    jmp     .ok
.alone:
    mov     edi, 2
    call    parts_extra
    test    rax, rax
    jnz     .second
    call    vf_release
    jmp     .ok
.second:
    test    rbx, rbx
    jz      .no_crc
.extra:                                 ; "MODEL.BIN.2 is there, but MODEL.CRC expects MODEL.BIN as one file"
    call    msg_second
    lea     rdi, [rel s_there]
    call    msg_cat
    lea     rdi, [rel g_vf_cname]
    call    msg_cat
    lea     rdi, [rel s_expects]
    call    msg_cat
    call    msg_model
    lea     rdi, [rel s_one]
    call    msg_cat
    jmp     .fail
.no_crc:                                ; "MODEL.BIN.2 is there, but no MODEL.CRC: ..."
    call    msg_second
    lea     rdi, [rel s_there_no]
    call    msg_cat
    lea     rdi, [rel g_vf_cname]
    call    msg_cat
    lea     rdi, [rel s_needs]
    call    msg_cat
    jmp     .fail
.unreadable:
    call    msg_reset
    lea     rdi, [rel s_err_read]
    call    msg_cat
    lea     rdi, [rel g_vf_cname]
    call    msg_cat
    lea     rdi, [rel s_nl]
    call    msg_cat
    jmp     .fail
.nomem:
    call    msg_reset
    lea     rdi, [rel s_err_mem]
    call    msg_cat
    jmp     .fail
.damaged:
    call    msg_reset
    lea     rdi, [rel s_err]
    call    msg_cat
    lea     rdi, [rel g_vf_cname]
    call    msg_cat
    lea     rdi, [rel s_damaged]
    call    msg_cat
    jmp     .fail
.other:                                 ; "MODEL.BIN has N bytes, MODEL.CRC expects M ..."
    call    msg_reset
    lea     rdi, [rel s_err]
    call    msg_cat
    call    msg_model
    lea     rdi, [rel s_has]
    call    msg_cat
    mov     rdi, r12
    call    msg_dec
    lea     rdi, [rel s_bytes_c]
    call    msg_cat
    lea     rdi, [rel g_vf_cname]
    call    msg_cat
    lea     rdi, [rel s_expects]
    call    msg_cat
    mov     rdi, r15
    call    msg_dec
    lea     rdi, [rel s_other1]
    call    msg_cat
    lea     rdi, [rel g_vf_cname]
    call    msg_cat
    lea     rdi, [rel s_other2]
    call    msg_cat
.fail:
    call    vf_release
    mov     qword [rel g_vf_state], VF_FAILED
    lea     rax, [rel g_vf_msg]
    mov     [r13 + ENV_ERRMSG], rax
    mov     rax, -1
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; vf_parts(rsi = bytes of a part), of vf_begin (r12, r13, r15): open the parts
; of a file of r15 bytes -> rax = 0, r12 and the sizes above it set; -1 with
; the message in g_vf_msg; 1: no such number of parts
vf_parts:
    sub     rsp, 8
    mov     eax, 1
    cmp     r15, rsi
    jbe     .r
    imul    rcx, rsi, PARTS_MAX
    cmp     r15, rcx
    ja      .r
    mov     rdi, r15
    mov     rdx, r12
    call    parts_open
    test    rax, rax
    jnz     .r
    mov     r12, r15
    mov     [rel g_vf_size], r12
    mov     [r13 + ENV_FILE_SIZE], r12
    mov     [rel g_load + LOAD_FILE], r12
.r: add     rsp, 8
    ret

; msg_second(): "error: " and the second part's name
msg_second:
    sub     rsp, 8
    call    msg_reset
    lea     rdi, [rel s_err]
    call    msg_cat
    mov     edi, 2
    call    part_name
    mov     rdi, rax
    call    msg_cat
    add     rsp, 8
    ret

; vf_absent(rdi = plat_env): there is no payload file -> rax = 0, or -1 with
; ENV_ERRMSG set: its second part is there
vf_absent:
    push    rbx
    mov     rbx, rdi
    mov     edi, 2
    call    parts_extra
    test    rax, rax
    jz      .r
    call    msg_reset                   ; "MODEL.BIN is missing, but MODEL.BIN.2 is there"
    lea     rdi, [rel s_err]
    call    msg_cat
    call    msg_model
    lea     rdi, [rel s_missing_but]
    call    msg_cat
    mov     edi, 2
    call    part_name
    mov     rdi, rax
    call    msg_cat
    lea     rdi, [rel s_there_nl]
    call    msg_cat
    mov     qword [rel g_vf_state], VF_FAILED
    lea     rax, [rel g_vf_msg]
    mov     [rbx + ENV_ERRMSG], rax
    mov     rax, -1
.r: pop     rbx
    ret

; ----------------------------------------------------------------------------
; vf_end(rdi = plat_env) -> rax = 0, or -1 with ENV_ERRMSG set. After the load
; step, with the payload file still open: blocks that nobody has asked for are
; read and checked. Also where a mismatch found during the load step gets its
; message.
; ----------------------------------------------------------------------------
vf_end:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 24
    mov     r13, rdi                    ; env
    cmp     qword [rel g_vf_state], VF_FAILED
    je      .mismatch
    cmp     qword [rel g_vf_state], VF_ON
    jne     .ret0
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    mov     [rsp], rax                  ; start: the re-read is timed whole
    mov     rax, [rel g_vf_ticks]
    mov     [rsp + 8], rax              ; hashing so far
    mov     r14, [rel g_load + LOAD_READ]   ; LOAD_READ, LOAD_TICKS: the engine's reads only
    mov     r15, [rel g_load + LOAD_TICKS]
    mov     qword [rel g_vf_held], -1
    xor     ebx, ebx                    ; next block to look at
.next:
    mov     rdi, rbx
    call    vf_pending
    test    rax, rax
    js      .swept
    lea     rbx, [rax + 1]
    mov     rdi, rdx
    mov     rsi, rcx
    mov     rdx, [rel g_vf_hold]
    call    vf_read
    test    rax, rax
    jz      .next
    call    vf_failed
    test    rax, rax
    jnz     .mismatch
    call    msg_reset                   ; the firmware read failed
    lea     rdi, [rel s_err_read]
    call    msg_cat
    call    msg_model
    lea     rdi, [rel s_nl]
    call    msg_cat
    jmp     .fail
.swept:
    mov     rax, [rel g_load + LOAD_READ]
    sub     rax, r14
    mov     [rel g_vf_reread], rax
    mov     [rel g_load + LOAD_READ], r14
    mov     [rel g_load + LOAD_TICKS], r15
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    sub     rax, [rsp]
    add     rax, [rsp + 8]
    mov     [rel g_vf_ticks], rax
    call    vf_release
    lea     rdi, [rel s_mc]             ; (milliseconds only later: the TSC is
    call    efi_puts                    ; measured after the load step)
    lea     rdi, [rel s_verified]
    call    efi_puts
    lea     rdi, [rel g_vf_cname]
    call    efi_puts
    lea     rdi, [rel s_nl]
    call    efi_puts
.ret0:
    xor     eax, eax
    jmp     .ret
.mismatch:
    call    vf_mismatch_msg
.fail:
    call    vf_release
    mov     qword [rel g_vf_state], VF_FAILED
    lea     rax, [rel g_vf_msg]
    mov     [r13 + ENV_ERRMSG], rax
    mov     rax, -1
.ret:
    add     rsp, 24
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

%ifdef BM_PAGER
; vf_moved(): this file's check belongs to late.asm's record now: what is given back from here on, or
; asked for its state, is another file's
vf_moved:
    xor     eax, eax
    mov     [rel g_vf_buf], rax
    mov     [rel g_vf_st], rax
    mov     [rel g_vf_state], rax       ; VF_NONE
    jmp     vf_release                  ; (the block of our own)

; vf_late_end(rdi = plat_env) -> rax = 0, or -1 with ENV_ERRMSG set: vf_end for a file that
; was read after ExitBootServices (late.asm), from its first byte to its last, so that every
; block has been compared. The firmware's memory is not given back any more
vf_late_end:
    push    rbx
    mov     rbx, rdi
    cmp     qword [rel g_vf_state], VF_FAILED
    je      .mismatch
    cmp     qword [rel g_vf_state], VF_ON
    jne     .ok
    xor     edi, edi
    call    vf_pending
    test    rax, rax
    jns     .unread
    KPUTS   "model check: verified against "
    lea     rdi, [rel g_vf_cname]
    call    kputs
    KPUTS   `\n`
.ok:
    xor     eax, eax
    pop     rbx
    ret
.unread:                                ; (cannot be: every byte went through vf_feed)
    call    msg_reset
    lea     rdi, [rel s_err_read]
    call    msg_cat
    call    msg_model
    lea     rdi, [rel s_nl]
    call    msg_cat
    mov     qword [rel g_vf_state], VF_FAILED
    jmp     .fail
.mismatch:
    call    vf_mismatch_msg
.fail:
    lea     rax, [rel g_vf_msg]
    mov     [rbx + ENV_ERRMSG], rax
    mov     rax, -1
    pop     rbx
    ret
%endif

; vf_mismatch_msg(): "error: MODEL.BIN is damaged: the block at offset N does not match MODEL.CRC\n";
; of a model in parts the part, and N in the whole model: "error: MODEL.BIN.2 is damaged or not in
; its place: the block at offset N of the model does not match MODEL.CRC\n"
vf_mismatch_msg:
    sub     rsp, 8
    call    msg_reset
    lea     rdi, [rel s_err]
    call    msg_cat
    cmp     qword [rel g_part_n], 1
    ja      .part
    call    msg_model
    lea     rdi, [rel s_bad1]
    call    msg_cat
    mov     rdi, [rel g_vf_bad]
    call    msg_dec
    jmp     .tail
.part:
    mov     rax, [rel g_vf_bad]
    xor     edx, edx
    div     qword [rel g_part_size]
    lea     rdi, [rax + 1]
    call    part_name
    mov     rdi, rax
    call    msg_cat
    lea     rdi, [rel s_bad3]
    call    msg_cat
    mov     rdi, [rel g_vf_bad]
    call    msg_dec
    lea     rdi, [rel s_bad4]
    call    msg_cat
.tail:
    lea     rdi, [rel s_bad2]
    call    msg_cat
    lea     rdi, [rel g_vf_cname]
    call    msg_cat
    lea     rdi, [rel s_nl]
    call    msg_cat
    add     rsp, 8
    ret

; vf_pending(rdi = first block to look at) -> rax = the next block not yet
; checked (or -1), rdx = file offset and rcx = length to read for it
vf_pending:
    mov     r8, [rel g_vf_st]
    mov     rcx, [rel g_vf_shift]
.l: cmp     rdi, [rel g_vf_nblk]
    jae     .none
    mov     r9, [r8 + rdi * 8]
    bt      r9, ST_DONE
    jnc     .found
    inc     rdi
    jmp     .l
.found:
    mov     rdx, rdi
    shl     rdx, cl                     ; block start
    mov     r10d, 1
    shl     r10, cl
    mov     rcx, [rel g_vf_size]
    sub     rcx, rdx
    cmp     rcx, r10
    cmova   rcx, r10                    ; block length
    mov     rax, rdi
    ret
.none:
    mov     rax, -1
    ret

; vf_release(): give the check file, the block states and our own block back
vf_release:
    sub     rsp, 8
    mov     rdi, [rel g_vf_buf]
    mov     rsi, [rel g_vf_buflen]
    mov     qword [rel g_vf_buf], 0
    test    rdi, rdi
    jz      .st
    call    efi_pages_free
.st:
    mov     rdi, [rel g_vf_st]
    mov     rsi, [rel g_vf_stlen]
    mov     qword [rel g_vf_st], 0
    test    rdi, rdi
    jz      .hold
    call    efi_pages_free
.hold:
    mov     rdi, [rel g_vf_hold]
    mov     rcx, [rel g_vf_shift]
    mov     esi, 1
    shl     rsi, cl
    mov     qword [rel g_vf_hold], 0
    test    rdi, rdi
    jz      .r
    call    efi_pages_free
.r: add     rsp, 8
    ret

; vf_names(): g_vf_cname = the model's name with its extension replaced by
; .CRC (MODEL.BIN -> MODEL.CRC; a name without one gets .CRC appended)
vf_names:
    mov     rsi, [rel g_cfg + CFG_MODEL]
    lea     rdi, [rel g_vf_cname]
    xor     ecx, ecx                    ; length
    mov     rdx, -1                     ; last '.' after the last '\' or '/'
.l: movzx   eax, byte [rsi + rcx]
    test    eax, eax
    jz      .end
    cmp     ecx, NAME_MAX - 5
    jae     .end
    mov     [rdi + rcx], al
    cmp     al, '.'
    cmove   rdx, rcx
    cmp     al, '\'
    je      .sep
    cmp     al, '/'
    jne     .n
.sep:
    mov     rdx, -1
.n: inc     ecx
    jmp     .l
.end:
    test    rdx, rdx
    js      .app
    mov     rcx, rdx
.app:
    lea     rsi, [rel s_dotcrc]
.c: mov     al, [rsi]
    mov     [rdi + rcx], al
    inc     rsi
    inc     rcx
    test    al, al
    jnz     .c
    ret

; vf_ms() -> rax = milliseconds of the check (after clock_init)
vf_ms:
    mov     rdi, [rel g_vf_ticks]
    jmp     clock_ms

; ---- the message buffer, g_vf_msg ----
msg_reset:
    mov     qword [rel g_vf_mlen], 0
    mov     byte [rel g_vf_msg], 0
    ret

; msg_cat(rdi = string). Clobbers rax, rcx, rdx, rdi.
msg_cat:
    mov     rcx, [rel g_vf_mlen]
    lea     rdx, [rel g_vf_msg]
.l: movzx   eax, byte [rdi]
    test    eax, eax
    jz      .e
    cmp     rcx, MSG_MAX - 1
    jae     .e
    mov     [rdx + rcx], al
    inc     rdi
    inc     rcx
    jmp     .l
.e: mov     byte [rdx + rcx], 0
    mov     [rel g_vf_mlen], rcx
    ret

; msg_model(): the payload file's name
msg_model:
    mov     rdi, [rel g_cfg + CFG_MODEL]
    jmp     msg_cat

; msg_dec(rdi = value): decimal
msg_dec:
    sub     rsp, 40
    lea     rsi, [rsp + 31]
    mov     byte [rsi], 0
    mov     rax, rdi
    mov     ecx, 10
.l: xor     edx, edx
    div     rcx
    add     dl, '0'
    dec     rsi
    mov     [rsi], dl
    test    rax, rax
    jnz     .l
    mov     rdi, rsi
    call    msg_cat
    add     rsp, 40
    ret

; ----------------------------------------------------------------------------
; vf_json(): ,"model_check":"..","model_check_ms":N,"model_check_reread_bytes":N
; and ,"model_parts":N for a model stored in parts
; (ob_* of http.asm). vf_print(): the console line of boot_print.
; ----------------------------------------------------------------------------
vf_state_name:
    mov     rax, [rel g_vf_state]
    lea     rcx, [rel vf_names_tab]
    mov     rax, [rcx + rax * 8]
    ret

vf_json:
    sub     rsp, 8
    lea     rdi, [rel s_j_mc]
    call    ob_s
    call    vf_state_name
    mov     rdi, rax
    call    ob_s
    lea     rdi, [rel s_j_ms]
    call    ob_s
    call    vf_ms
    mov     rdi, rax
    call    ob_u
    lea     rdi, [rel s_j_reread]
    call    ob_s
    mov     rdi, [rel g_vf_reread]
    call    ob_u
    cmp     qword [rel g_part_n], 1
    jbe     .r
    lea     rdi, [rel s_j_parts]
    call    ob_s
    mov     rdi, [rel g_part_n]
    call    ob_u
.r: add     rsp, 8
    ret

vf_print:
    sub     rsp, 8
    KPUTS   "model check: "
    call    vf_state_name
    mov     rdi, rax
    call    kputs
    cmp     qword [rel g_vf_state], VF_ON
    jne     .nl
    KPUTS   ", "
    call    vf_ms
    mov     rdi, rax
    call    kputu
    KPUTS   " ms, "
    mov     rdi, [rel g_vf_reread]
    call    kputu
    KPUTS   " bytes read again"
.nl:
    KPUTS   `\n`
    add     rsp, 8
    ret

section .rodata
align 8
k_2s:   dq      0xa51b6135              ; x^(8*2*STREAM-33) mod P (reflected)
k_1s:   dq      0x170076fa              ; x^(8*STREAM-33) mod P
s_off:          db "0", 0
s_dotcrc:       db ".CRC", 0
s_nl:           db 10, 0
s_mc:           db "model check: ", 0
s_is_off:       db 10, "model check: off (verify=0)", 10, 0
s_no_insn:      db 10, "model check: no SSE4.2 on this CPU, the model is not verified", 10, 0
s_no:           db "no ", 0
s_unverified:   db ", the model is not verified", 10, 0
s_verified:     db "verified against ", 0
s_err:          db "error: ", 0
s_err_read:     db "error: cannot read ", 0
s_err_mem:      db "error: not enough memory for the model check", 10, 0
s_damaged:      db " is damaged (not a model check file, or cut short)", 10, 0
s_has:          db " has ", 0
s_bytes_c:      db " bytes, ", 0
s_expects:      db " expects ", 0
s_other1:       db ": the file is cut short, or ", 0
s_other2:       db " belongs to another model file", 10, 0
s_bad1:         db " is damaged: the block at offset ", 0
s_bad2:         db " does not match ", 0
s_bad3:         db " is damaged or not in its place: the block at offset ", 0
s_bad4:         db " of the model", 0
s_there:        db " is there, but ", 0
s_there_no:     db " is there, but no ", 0
s_there_nl:     db " is there", 10, 0
s_one:          db " as one file", 10, 0
s_needs:        db ": a model in parts does not start without its check file", 10, 0
s_missing_but:  db " is missing, but ", 0
s_j_mc:         db `,"model_check":"`, 0
s_j_ms:         db `","model_check_ms":`, 0
s_j_reread:     db `,"model_check_reread_bytes":`, 0
s_j_parts:      db `,"model_parts":`, 0
n_none:         db "none", 0
n_off:          db "off", 0
n_unv:          db "unverified", 0
n_ver:          db "verified", 0
n_fail:         db "failed", 0

section .data
align 8
vf_names_tab:   dq n_none, n_off, n_unv, n_ver, n_fail

section .bss
alignb 8
g_vf_ticks:     resq 1                  ; TSC ticks spent on the check
g_vf_clmul:     resq 1
g_vf_mlen:      resq 1
g_vf_reread:    resq 1
g_vf_hold:      resq 1                  ; vf_read: memory for one block, before ExitBootServices
g_vf_held:      resq 1                  ; the first byte of the block in it, or -1
g_vf_ctx:                               ; one file's check, VF_CTX_SIZE bytes: late.asm has two under way
g_vf_state:     resq 1
g_vf_check:     resq 1                  ; u32 the check file's own CRC (receipt.asm)
g_vf_st:        resq 1                  ; block states (8 bytes each)
g_vf_shift:     resq 1
g_vf_size:      resq 1                  ; payload bytes
g_vf_tab:       resq 1                  ; the check file's CRC table
g_vf_buf:       resq 1                  ; the check file in memory, and its length
g_vf_buflen:    resq 1
g_vf_nblk:      resq 1
g_vf_stlen:     resq 1
g_vf_bad:       resq 1                  ; offset of the block that did not match
g_vf_cname:     resb NAME_MAX
                resb VF_CTX_SIZE - ($ - g_vf_ctx) ; (an error here: bm.inc has too few)
g_vf_msg:       resb MSG_MAX
