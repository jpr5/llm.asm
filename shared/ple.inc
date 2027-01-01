; ple.inc -- transformer.asm: the table of n-gram rows of a model (--ple FILE: the per_layer_token_embd.weight of a
; GGUF file of its own), for Qwen4 (qwen4.inc) and DeepSeek V4.1 (deepseek.inc). A token has
; (ngram - 1) * per rows, which ones and how they are asked for: ple_rows.inc. What a window is, the family says. And heap_sift, for the choice of the best scores, which both make. PLD_*, the numbers of one such set of rows: ple_rows.inc.
%include "ple_rows.inc"
%include "host_ahead.inc"

global g_ple_path, ple_tab
global ple_rows
extern gg_numbers, write_cstr, sys_exit_group

section .text
PLE_ADDRS ple_addrs
HOST_AHEAD ple_host

; ple_rows(rdi n, esi weight type) -> rax = bytes of a PLE table row of n values
; (IQ4_NL 20: n/32 * 18; Q8_0 8: n/32 * 34; E4M3 43: n/32 * 33; F32 0: 4n; F16 1, BF16 30: 2n), any
; other as the loader reads it, 0 when it doesn't (gg_frowb). Leaf.
extern gg_frowb
extern gg_frow
ple_rows:
    mov     rax, rdi
    shr     rax, 5
    cmp     esi, 20
    jne     .q8
    imul    rax, rax, 18
    ret
.q8:
    cmp     esi, 43
    jne     .q80
    imul    rax, rax, 33
    ret
.q80:
    cmp     esi, 8
    jne     .f32
    imul    rax, rax, 34
    ret
.f32:
    test    esi, esi
    jnz     .half
    lea     rax, [rdi*4]
    ret
.half:
    cmp     esi, 1
    je      .two
    cmp     esi, 30
    je      .two
    jmp     gg_frowb
.two:
    lea     rax, [rdi*2]
    ret

%include "gskip.inc"

; ple_own(): no --ple, but the model's own file has the table (one that was joined from several): that one is it
ple_own:
%ifndef BARE_METAL
    cmp     qword [rel g_ple_path], 0
    jne     .ret
    call    gg_table
    test    rax, rax
    jz      .ret
    mov     rax, [rel pt_arg]
    mov     [rel g_ple_path], rax
.ret:
%endif
    ret

; ple_open(rdi = PLD_*) -> rax = 0, or the error line: --ple FILE mapped read-only, its
; GGUF header read in place, per_layer_token_embd.weight found: [phd, rows] of
; any type that ple_rows knows, every head's rows inside it, all of it inside
; the file. -> ple_tab {data, row bytes, rows, type, -, values of a row}.
; [rsp + STAT_SIZE] = the PLD_*; ebx = fd; r12 = file size, then the table's record (model_gate.asm); r13 = the
; mapping.
ple_open:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE + 8
    mov     [rsp + STAT_SIZE], rdi
%ifndef BARE_METAL
    mov     rax, [rel pt_arg]           ; the model's own file (ple_own)?
    cmp     rax, [rel g_ple_path]
    je      .one
%endif
    call    gg_table                    ; a table in it and one beside it: another reader could take the other one
    test    rax, rax
    lea     rax, [rel ple_e_two]
    jnz     .ret
.one:
    mov     rdi, [rel g_ple_path]
    call    sys_openat_ro
    test    rax, rax
    js      .open
    mov     ebx, eax
    mov     edi, ebx
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .open_c
    mov     r12, [rsp + STAT_ST_SIZE]
    cmp     r12, 64
    jb      .open_c
    mov     rdi, r12
    mov     esi, ebx
    call    sys_mmap_file
    mov     r13, rax
    mov     edi, ebx
    call    sys_close
    cmp     r13, -4096
    ja      .open
    mov     rdi, r13                    ; rows from all over it: a page that isn't in memory is
    mov     rsi, r12                    ; read alone, without the disk's read-ahead (advice)
    mov     edx, MADV_RANDOM
    mov     eax, SYS_madvise
    syscall
    mov     rdi, r13                    ; all of its header (model_gate.asm)
    mov     rsi, r12
    xor     edx, edx
    xor     ecx, ecx
    call    gate_memory
    test    rax, rax
    jnz     .ret                        ; (its line)
    lea     rdi, [rel ple_n_table]      ; its record (there is one of a name)
    mov     esi, 27
    call    gate_find
    test    rax, rax
    jz      .tab
    mov     r12, rax
    cmp     dword [r12 + GR_DIMS], 2
    jne     .tab
    mov     rax, [r12 + GR_NE]          ; phd
    mov     r11, [rsp + STAT_SIZE]
    cmp     rax, [r11 + PLD_PHD]
    jne     .tab
    mov     rdi, rax
    mov     esi, [r12 + GR_TYPE]
    call    ple_rows
    test    rax, rax
    jz      .tab
    mov     [rel ple_tab + 8], rax       ; row bytes
    mov     rax, [r12 + GR_NE]
    mov     [rel ple_tab + 40], rax      ; and values
    mov     eax, [r12 + GR_TYPE]
    mov     [rel ple_tab + 24], rax      ; type
    mov     r10, [r12 + GR_NE + 8]      ; rows
    mov     [rel ple_tab + 16], r10
    mov     r11, [rsp + STAT_SIZE]      ; every head's rows inside the table
    mov     rcx, [r11 + PLD_HEADS]
    mov     r8, [r11 + PLD_OFF]
    mov     r9, [r11 + PLD_VOC]
    xor     edx, edx
.hd:
    mov     rax, [r8 + rdx*8]
    add     rax, [r9 + rdx*8]
    cmp     rax, r10
    ja      .tab
    inc     rdx
    cmp     rdx, rcx
    jb      .hd
    mov     r8, [r12 + GR_AT]           ; its data (all of it inside the file: the gate)
    add     r8, r13
    mov     [rel ple_tab], r8
    xor     eax, eax
    jmp     .ret
.open_c:
    mov     edi, ebx
    call    sys_close
.open:
    lea     rax, [rel ple_e_open]
    jmp     .ret
.tab:
    lea     rax, [rel ple_e_tab]
.ret:
    add     rsp, STAT_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ple_last: every model's last step of model_init: ple_warm with a table; without one, whoever named a file is told that
; nobody reads it.  A function of its own: an image for a model without such a table is built without ple_warm
; (scripts/image_parts_x86.tsv)
ple_last:
    sub     rsp, 8
    cmp     qword [rel ple_tab], 0
    je      .none
    call    ple_warm
    jmp     .r
.none:
    cmp     qword [rel g_ple_path], 0
    je      .r
    mov     edi, 2
    lea     rsi, [rel ple_m_unread]
    call    write_cstr
.r: add     rsp, 8
    ret

; ple_warm: model_init's last step for a model with a table (ple_open): the kernel reads the
; table (--ple) into its page cache, as a prompt's tokens touch it all over and a
; page that isn't there costs each of them a disk read. Only with twice the file's
; size of memory left (mem_avail); a file that can't be opened is ple_open's to
; report. In steps of 128 KB: one advice reads no more than the disk's read-ahead
; window. Takes as long as the disk does; nothing to do for pages already there.
; rbx = fd, r12 = size, r13 = offset.
ple_warm:
    push    rbx
    push    r12
    push    r13
    sub     rsp, STAT_SIZE              ; 3 pushes + 144 + ret = 176
    mov     rdi, [rel g_ple_path]
    test    rdi, rdi
    jz      .ret
    call    sys_openat_ro
    test    rax, rax
    js      .ret
    mov     ebx, eax
    mov     edi, ebx
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .close
    mov     r12, [rsp + STAT_ST_SIZE]
    call    mem_avail
    shr     rax, 1
    cmp     rax, r12
    jb      .close
    xor     r13d, r13d
.step:
    cmp     r13, r12
    jae     .close
    mov     edi, ebx
    mov     rsi, r13
    mov     edx, 1 << 17
    mov     r10d, POSIX_FADV_WILLNEED
    mov     eax, SYS_fadvise64
    syscall
    add     r13, 1 << 17
    test    rax, rax                    ; (refused: no other step fares better)
    jz      .step
.close:
    mov     edi, ebx
    call    sys_close
.ret:
    add     rsp, STAT_SIZE
    pop     r13
    pop     r12
    pop     rbx
    ret

; ple_ngram(rdi = PLD_*, rsi = c [ngram] u64, rdx = out [(ngram - 1) * per][phd]): the rows of one window.  A row that isn't in memory: those behind
; it are asked for before it is read (PLE_LOOK).  r12 = the next address, rbp = their end, r13 = a row's bytes, r14 = PLE_LOOK's, r15 = out;
; [rsp] the addresses, behind them [PLN_STEP] bytes from one row of out to the next.
ple_ngram:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
%assign PLN_STEP 8 * (PLE_HEADS_MAX + PLE_FETCH_AT)
    sub     rsp, PLN_STEP + 8
    mov     r15, rdx
    mov     rax, [rdi + PLD_PHD]
    shl     rax, 2
    mov     [rsp + PLN_STEP], rax
    mov     r13, [rel ple_tab + 8]
    mov     rdx, [rel ple_tab]
    mov     rcx, r13
    mov     r8, rsp
    call    ple_addrs
    mov     rbp, r8
    xor     eax, eax                    ; (PLE_NEXT looks past the last one)
%assign PLN_I 0
%rep PLE_FETCH_AT
    mov     [r8 + PLN_I], rax
%assign PLN_I PLN_I + 8
%endrep
    mov     r12, rsp
    xor     r14d, r14d
.row:
    cmp     r12, rbp
    jae     .done
    PLE_NEXT
    PLE_LOOK r13, ple_host
    mov     rdi, rsi
    mov     rsi, r15
    call    ple_row
    add     r15, [rsp + PLN_STEP]
    jmp     .row
.done:
    add     rsp, PLN_STEP + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ple_ahead(rdi = a prompt's tokens, rsi = those that run now (PLE_CHUNK at most), rdx = all that are left, rcx = the first one's position; r8 = the
; tokens before them by position mod 256; r9 = PLD_*, r10d = how many of them; r11 = the family's window(rdi = position, rsi -> its token, those
; before it in front, rdx = c out)), before a chunk runs: rows that don't lie in memory are asked for together, the chunk's own and those of the PLE_CHUNK tokens
; behind it, which come from the disk while the chunk is worked out.  Is a table in memory?  A row of each token is looked at until one is slow; from
; then on nothing is looked at until the prompt ends, and nothing is asked for twice.  No answer depends on it.
; rbx = token, r12 = how many, r13 = the set of rows, r14 = sets left; rbp = the frame
ple_ahead:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 8 * PLE_HEADS_MAX + 128
%define PLA_NOW    rbp - 48
%define PLA_POS    rbp - 56
%define PLA_SETS   rbp - 64
%define PLA_NSETS  rbp - 72
%define PLA_FN     rbp - 80
%define PLA_LAST   rbp - 88
%define PLA_C      rsp + 8 * PLE_HEADS_MAX
    mov     [PLA_NOW], rsi
    mov     [PLA_POS], rcx
    mov     [PLA_SETS], r9
    mov     [PLA_NSETS], r10
    mov     [PLA_FN], r11
    xor     eax, eax
    cmp     rsi, rdx
    setae   al
    mov     [PLA_LAST], rax             ; the prompt ends in this chunk
    lea     r12, [rsi + PLE_CHUNK]
    cmp     r12, rdx
    cmova   r12, rdx
    lea     r11, [rel ple_ids]
    mov     r9d, 7                      ; the tokens before the first one
.was:
    mov     eax, ecx
    sub     eax, r9d
    movzx   eax, al
    mov     eax, [r8 + rax*4]
    mov     edx, 8
    sub     edx, r9d
    mov     [r11 + rdx*4], eax
    dec     r9d
    jnz     .was
    mov     rsi, rdi
    lea     rdi, [r11 + 32]
    mov     rcx, r12
    rep movsd
    xor     ebx, ebx
    cmp     dword [rel ple_cold], 0
    je      .token
    mov     rax, [PLA_POS]
    cmp     rax, [rel ple_asked]
    jne     .token
    mov     rbx, [rel ple_asked + 8]    ; (these came with the chunk before)
.token:
    cmp     rbx, r12
    jae     .r
    cmp     dword [rel ple_cold], 0
    jne     .go
    cmp     rbx, [PLA_NOW]              ; (all in memory: that is all)
    jae     .r
.go:
    mov     rdi, [PLA_POS]
    add     rdi, rbx
    lea     rsi, [rel ple_ids + 32]
    lea     rsi, [rsi + rbx*4]
    lea     rdx, [PLA_C]
    call    [PLA_FN]
    mov     r13, [PLA_SETS]
    mov     r14, [PLA_NSETS]
.set:
    mov     rdi, r13
    lea     rsi, [PLA_C]
    mov     rdx, [rel ple_tab]
    mov     rcx, [rel ple_tab + 8]
    mov     r8, rsp
    call    ple_addrs
    cmp     dword [rel ple_cold], 0
    jne     .ask
    mov     rcx, r8                     ; (of token t row t mod heads: the first heads' rows may lie in memory with the file's start)
    sub     rcx, rsp
    shr     rcx, 3
    mov     rax, rbx
    xor     edx, edx
    div     rcx
    mov     rsi, [rsp + rdx*8]
    mov     r10, [rel ple_tab + 8]
    mov     r15, rbx
    PLE_TIME r10
    mov     rbx, r15
    cmp     eax, PLE_SLOW_TSC
    jb      .next
    mov     dword [rel ple_cold], 1
.ask:
    mov     rdi, rsp
    mov     rsi, r8
    sub     rsi, rdi
    shr     rsi, 3
    mov     edx, [rel ple_tab + 8]
    call    ple_host
.next:
    add     r13, 8 * PLD_N
    dec     r14
    jnz     .set
    inc     rbx
    jmp     .token
.r:
    mov     rax, [PLA_NOW]
    sub     r12, rax
    add     rax, [PLA_POS]
    mov     [rel ple_asked], rax
    mov     [rel ple_asked + 8], r12
    cmp     qword [PLA_LAST], 0
    je      .out
    mov     dword [rel ple_cold], 0
.out:
    lea     rsp, [rbp - 40]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; ple_row(rdi = a row's address, rsi float *out): the row, as ple_values. One with an infinity or a NaN ends the process: the file is damaged, and
; its rows are read as they are needed, not at the start. Clobbers rax, rcx, rdx, rsi, r8-r11, xmm0, xmm1, xmm4, xmm5.
ple_row:
    push    rsi
    call    ple_values
    pop     rsi
    mov     rdx, [rel ple_tab + 40]
    shl     rdx, 2                      ; (what comes out: a scale of ones, and a product that is too large)
    xor     eax, eax                    ; F32
    call    gg_numbers
    test    eax, eax
    jnz     .damaged
    ret
.damaged:
    sub     rsp, 8
    mov     edi, 2
    lea     rsi, [rel ple_e_num]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group
    ud2

; ple_values(rdi = a row's address, rsi float *out): its phd values as
; float32: d * code per block (IQ4_NL: d * kvalues[q]; Q8_0: d * q; d the
; block's f16 scale; E4M3: a byte s, then 32 codes: v * 2^(s - 127), v the 8-bit float of the
; code, sign, 4 bits e, 3 bits m: (8 + m) 2^(e - 10), m 2^-9 for e = 0), F32 as it is, F16 / BF16 widened, any other
; type by the loader's routine for a row. Clobbers what a call may.
ple_values:
    mov     rax, rdi                    ; the row
    mov     ecx, [rel ple_tab + 24]      ; type
    mov     rdx, [rel ple_tab + 40]      ; values
    cmp     ecx, 20
    jne     .q8
    lea     r8, [rel ple_iq4nl]
.iq:
    movzx   r9d, word [rax]
    vmovd   xmm0, r9d
    vcvtph2ps xmm0, xmm0
    xor     r10d, r10d
.iq16:
    movzx   r9d, byte [rax + 2 + r10]
    mov     r11d, r9d
    and     r11d, 15
    vmulss  xmm1, xmm0, [r8 + r11*4]
    vmovss  [rsi + r10*4], xmm1
    shr     r9d, 4
    vmulss  xmm1, xmm0, [r8 + r9*4]
    vmovss  [rsi + r10*4 + 64], xmm1
    inc     r10d
    cmp     r10d, 16
    jb      .iq16
    add     rax, 18
    add     rsi, 128
    sub     rdx, 32
    ja      .iq
    ret
.q8:
    cmp     ecx, 8
    jne     .wide
.q8b:
    movzx   r9d, word [rax]
    vmovd   xmm0, r9d
    vcvtph2ps xmm0, xmm0
    xor     r10d, r10d
.q8v:
    movsx   r9d, byte [rax + 2 + r10]
    vcvtsi2ss xmm1, xmm1, r9d
    vmulss  xmm1, xmm0, xmm1
    vmovss  [rsi + r10*4], xmm1
    inc     r10d
    cmp     r10d, 32
    jb      .q8v
    add     rax, 34
    add     rsi, 128
    sub     rdx, 32
    ja      .q8b
    ret
.wide:
    cmp     ecx, 43
    jne     .floats
.e:
    movzx   r9d, byte [rax]             ; 2^(s - 127)
    shl     r9d, 23
    mov     r11d, 0x00400000            ; (s = 0)
    cmovz   r9d, r11d
    vmovd   xmm0, r9d
    mov     r10d, 1
.e8:
    movzx   r9d, byte [rax + r10]
    mov     r11d, r9d
    and     r11d, 0x7F
    cmp     r11d, 8
    jb      .e_sub
    shl     r11d, 20
    add     r11d, 120 << 23
    vmovd   xmm1, r11d
    jmp     .e_v
.e_sub:
    vcvtsi2ss xmm1, xmm1, r11d
    vmulss  xmm1, xmm1, [rel ple_2m9]
.e_v:
    vmulss  xmm1, xmm1, xmm0
    vmovd   r11d, xmm1
    and     r9d, 0x80                   ; the sign
    shl     r9d, 24
    or      r11d, r9d
    mov     [rsi + r10*4 - 4], r11d
    inc     r10d
    cmp     r10d, 32
    jbe     .e8
    add     rax, 33
    add     rsi, 128
    sub     rdx, 32
    ja      .e
    ret
.floats:
    test    ecx, ecx
    jz      .plain
    cmp     ecx, 1
    je      .plain
    cmp     ecx, 30
    je      .plain
    mov     rdi, rsi
    mov     rsi, rax
    sub     rsp, 8
    call    gg_frow
    add     rsp, 8
    ret
.plain:
    xor     r10d, r10d
.w:
    test    ecx, ecx
    jnz     .wh
    mov     r9d, [rax + r10*4]          ; F32
    jmp     .wput
.wh:
    movzx   r9d, word [rax + r10*2]
    cmp     ecx, 1
    jne     .wb
    vmovd   xmm1, r9d                   ; F16
    vcvtph2ps xmm1, xmm1
    vmovd   r9d, xmm1
    jmp     .wput
.wb:
    shl     r9d, 16                     ; BF16
.wput:
    mov     [rsi + r10*4], r9d
    inc     r10
    cmp     r10, rdx
    jb      .w
    ret

; heap_sift(rdi i): sift entry i of the heap at r10 (r9 entries) down: a parent is
; never better than a child (better: a larger score, or an equal score and the
; lower id: so equal scores keep the lower id). Leaf; clobbers rax, rcx,
; rdx, rdi, r8, xmm0, xmm1.
heap_sift:
.lp:
    lea     rax, [rdi*2 + 1]            ; left child
    cmp     rax, r9
    jae     .done
    mov     rcx, rax                    ; the worse child
    lea     rdx, [rax + 1]
    cmp     rdx, r9
    jae     .cmp
    vmovss  xmm0, [r10 + rax*8]         ; left
    vmovss  xmm1, [r10 + rdx*8]         ; right worse: smaller score, or equal
    vucomiss xmm1, xmm0                 ; and the higher block
    jp      .cmp
    jb      .right
    jne     .cmp
    mov     r8d, [r10 + rdx*8 + 4]
    cmp     r8d, [r10 + rax*8 + 4]
    jbe     .cmp
.right:
    mov     rcx, rdx
.cmp:
    vmovss  xmm0, [r10 + rdi*8]         ; parent
    vmovss  xmm1, [r10 + rcx*8]         ; child worse than the parent: swap
    vucomiss xmm1, xmm0
    jp      .done
    jb      .swap
    jne     .done
    mov     r8d, [r10 + rcx*8 + 4]
    cmp     r8d, [r10 + rdi*8 + 4]
    jbe     .done
.swap:
    mov     rax, [r10 + rdi*8]
    mov     rdx, [r10 + rcx*8]
    mov     [r10 + rdi*8], rdx
    mov     [r10 + rcx*8], rax
    mov     rdi, rcx
    jmp     .lp
.done:
    ret

section .rodata
align 16
ple_iq4nl:                            ; ggml's kvalues_iq4nl
    dd -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0
    dd 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0
ple_n_table:       db "per_layer_token_embd.weight"
ple_m_unread: db "[asm-llm] --ple does nothing here: this model has no table of n-gram rows, so that file isn't read", 10, 0
ple_e_open:   db "error: cannot open or map the PLE table (--ple)", 10, 0
ple_e_two:    db "error: the model's own file has its table of n-gram rows (per_layer_token_embd.weight), and --ple names another one: leave --ple out", 10, 0
ple_e_num:    db "error: the PLE table has a row with a number that is not finite: the file is damaged", 10, 0
ple_e_tab:    db "error: the PLE table (--ple) has no per_layer_token_embd.weight of this model's shape (rows of a type that the engine reads, whole blocks of it; every head's rows inside it)", 10, 0
align 4
ple_2m9:        dd 0x3B000000            ; 2^-9

section .bss
alignb 16
g_ple_path:     resq 1                  ; --ple FILE (main.asm)
ple_ids:        resd 8 + 2 * PLE_CHUNK  ; ple_ahead: the tokens looked at, the 8 before them in front
ple_cold:       resd 1                  ; 1: a row of the prompt that is read came from the disk
alignb 8
ple_asked:      resq 2                  ; ... then the rows of so many tokens (the second) from this position on have been asked for
ple_tab:         resq 6                  ; the table: data (0: none), row bytes, rows, type, alignment, values of a row

section .text
