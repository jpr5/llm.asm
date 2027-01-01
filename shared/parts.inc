; parts.inc -- transformer.asm, on Linux: a GGUF model in several files, as llama.cpp's gguf-split writes them
; (NAME-00001-of-00009.gguf ...; docs/MODELS.md). -m names the first; the others lie beside it. The loader
; sees one file: a front made here (the first file's keys, then every file's tensor entries with their
; places in that one file), then each file's data. A byte or more lies between the data of two files and
; belongs to nobody: a tensor that runs over the end of its file can't be read. The table of n-gram rows
; of a Qwen4 or DeepSeek V4.1 model stays out of it: its file is --ple's, when none was named.
;
; The files are looked at where they are mapped; every length and count in them is compared with the end of
; its file before it is used. The front is written in a second walk with the same checks and one more, the
; end of its memory, so a file that changes meanwhile does no harm.  One file more can stand behind them, the one with the model's
; guessing layer (parts_mtp.inc), also behind a model in one file.
%ifndef PART_STEP
%define PART_STEP       1   ; each file's data lies in the one file as in its own, up to a multiple of this: for an engine
%endif                      ; that maps the files' pages into one range (gpu/vfio/cpuparts.asm)
%define PART_MAX        256 ; files of a model
%define PART_NAME       4096 ; bytes of a path
%define PART_BIG        (1 << 48) ; a file is smaller (the sum of all stays far from 2^64)
%define PT_AT           0 ; pt_tab: where the file's data starts in the one file, how many
%define PT_LEN          8 ; bytes, where in its own file; the descriptor + 1
%define PT_OWN          16
%define PT_FD           24
%define PT_MAP          32 ; while the front is made: the mapping, the file's size,
%define PT_SIZE         40 ; its tensor entries (offset and number)
%define PT_ENT          48
%define PT_NUM          56
%define PT_N            64

section .text

; files_open(rdi = path, esi = its descriptor, rdx = its size; a GGUF file) -> rax = 0 and rdx = the size of
; the one file (one file as it is: its own size), or rax = the error line.
; rbp = index of the file; r12 = cursor, r13 = mapping, r14 = its end.
files_open:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE + 8
    mov     [rel pt_asked], rdx
    mov     dword [rel pt_n], 0
    mov     dword [rel pt_two], 0
    mov     qword [rel pt_missing], 0
    mov     qword [rel pt_found], 0
    mov     qword [rel pt_front], 0
    mov     dword [rel mf_n], 0
    mov     ebx, esi
    ; the name: ...-ddddd-of-ddddd.gguf ?
    lea     rsi, [rel pt_path]
    xor     ecx, ecx
.copy:
    mov     al, [rdi + rcx]
    mov     [rsi + rcx], al
    test    al, al
    jz      .copied
    inc     ecx
    cmp     ecx, PART_NAME
    jb      .copy
    jmp     .alone
.copied:
    sub     ecx, 20
    jb      .alone
    add     rsi, rcx                    ; "-00001-of-00009.gguf"
    cmp     byte [rsi], '-'
    jne     .alone
    cmp     dword [rsi + 6], '-of-'
    jne     .alone
    cmp     dword [rsi + 15], '.ggu'
    jne     .alone
    cmp     byte [rsi + 19], 'f'
    jne     .alone
    inc     rsi
    mov     [rel pt_digits], rsi
    call    pt_number
    mov     r12d, eax
    add     rsi, 9
    call    pt_number
    mov     r15d, eax                   ; files, says the name
    cmp     r12d, -1
    je      .alone
    cmp     r15d, -1
    je      .alone
    cmp     r15d, 2
    jb      .alone
    ; the file's own word
    xor     ebp, ebp
    mov     eax, r12d
    dec     eax
    mov     [rel pt_no], eax            ; (the line for a bad file: this one)
    lea     r8, [rel pt_tab]
    lea     eax, [rbx + 1]
    mov     [r8 + PT_FD], rax
    mov     rdi, [rel pt_asked]
    mov     [r8 + PT_SIZE], rdi
    call    pt_look
    test    rax, rax
    jnz     .fail
    cmp     dword [rel pt_kcount], 1    ; (a file with such a name, and one alone)
    jle     .unmap_alone
    lea     rax, [rel pt_e_first]
    cmp     r12d, 1
    jne     .ret
    lea     rax, [rel pt_e_many]
    cmp     r15d, PART_MAX
    ja      .ret
    call    pt_mine
    test    rax, rax
    jnz     .fail
    mov     eax, [rel pt_ktot]
    mov     [rel pt_total], eax
    mov     eax, [rel pt_align]
%if PART_STEP > 1
    mov     ecx, PART_STEP
    cmp     eax, ecx
    cmovb   eax, ecx
%endif
    mov     [rel pt_al], rax
    mov     eax, [rel pt_karch]
    mov     [rel pt_two], eax
    mov     dword [rel pt_n], 1
    mov     qword [rel gg_files], 1     ; (what a refusal says: gguf_what.asm)
    ; the others
.next:
    inc     ebp
    cmp     ebp, r15d
    jae     .all
    mov     [rel pt_no], ebp
    mov     rdi, [rel pt_digits]
    lea     eax, [rbp + 1]
    call    pt_digit5
    lea     rdi, [rel pt_path]
    call    sys_openat_ro
    mov     [rel pt_n], ebp
    inc     dword [rel pt_n]
    mov     r8d, ebp
    shl     r8, 6
    lea     rcx, [rel pt_tab]
    add     r8, rcx
    mov     qword [r8 + PT_FD], 0
    mov     qword [r8 + PT_MAP], 0
    mov     qword [r8 + PT_SIZE], 0
    mov     qword [r8 + PT_NUM], 0
    mov     qword [r8 + PT_LEN], 0
    test    rax, rax
    js      .missing
    lea     ecx, [rax + 1]
    mov     [r8 + PT_FD], rcx
    mov     edi, eax
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .missing
    mov     r8d, ebp
    shl     r8, 6
    lea     rcx, [rel pt_tab]
    add     r8, rcx
    mov     rax, [rsp + STAT_ST_SIZE]
    mov     [r8 + PT_SIZE], rax
    call    pt_look
    test    rax, rax
    jnz     .fail
    call    pt_mine
    test    rax, rax
    jnz     .fail
    jmp     .next
.missing:                               ; allowed once: the table's, when --ple names another
    mov     eax, ebp
    inc     dword [rel pt_missing]
    mov     [rel pt_missing + 4], eax
    jmp     .next
.all:
    mov     eax, [rel pt_found]
    mov     ecx, [rel pt_missing]
    test    ecx, ecx
    jz      .total
    mov     edx, [rel pt_missing + 4]
    mov     [rel pt_no], edx
    lea     rsi, [rel pt_r_miss]
    cmp     ecx, 1
    jne     .fail_r
    cmp     dword [rel pt_two], 0
    je      .fail_r
    cmp     qword [rel g_ple_path], 0
    je      .fail_r
    inc     eax
    cmp     eax, [rel pt_total]
    jne     .fail_r
.total:
    cmp     eax, [rel pt_total]
    lea     rax, [rel pt_e_total]
    jne     .ret
    cmp     qword [rel g_mtp_path], 0   ; and the file with its guessing layer
    je      .no_layer
    mov     ebp, [rel pt_n]
    mov     rdi, rsp
    call    mf_look
    test    rax, rax
    jnz     .ret
.no_layer:
    ; the front's memory: the first file's keys, all entries, the last step to the alignment
    mov     rdi, [rel pt_kvend]
    add     rdi, [rel pt_bytes]
    add     rdi, [rel pt_al]
    add     rdi, 8
    mov     [rel pt_fcap], rdi
    call    sys_mmap_anon
    cmp     rax, -4096
    lea     rcx, [rel pt_e_mem]
    ja      .fail_c
    mov     [rel pt_front], rax
    mov     rdi, rax
    mov     rsi, [rel pt_tab + PT_MAP]
    mov     rcx, [rel pt_kvend]
    rep     movsb
    cmp     dword [rel mf_n], 0
    je      .keys_done
    mov     rax, [rel pt_front]
    call    mf_keys
.keys_done:
    mov     [rel pt_to], rdi
    mov     rax, [rel pt_front]
    mov     ecx, [rel pt_found]
    sub     ecx, [rel pt_tables]
    mov     [rax + 8], rcx              ; tensors
    ; every file's entries, with their places in the one file; its data after that of the one before
    xor     ebp, ebp
    xor     r15d, r15d                  ; r15 = start of the file's data after the first one's
.place:
    cmp     ebp, [rel pt_n]
    jae     .placed
    mov     [rel pt_no], ebp
    mov     ebx, ebp
    shl     rbx, 6
    lea     rcx, [rel pt_tab]
    add     rbx, rcx
%if PART_STEP > 1
    mov     rax, [rbx + PT_OWN]
    and     eax, PART_STEP - 1
    add     r15, rax
%endif
    mov     [rbx + PT_AT], r15
    mov     r13, [rbx + PT_MAP]
    test    r13, r13
    jz      .step
    mov     r14, r13
    add     r14, [rbx + PT_SIZE]
    mov     r12, r13
    add     r12, [rbx + PT_ENT]
    mov     rdx, [rbx + PT_NUM]
    mov     rdi, [rel pt_to]
    mov     r8, [rel pt_front]
    add     r8, [rel pt_fcap]
    lea     eax, [rbp + 1]
    cmp     eax, [rel mf_n]
    jne     .entries
    call    mf_entries
    jmp     .entered
.entries:
    call    pt_entries
.entered:
    lea     rsi, [rel pt_r_cut]
    test    rax, rax
    js      .fail_r
    lea     rsi, [rel pt_r_out]
    jnz     .fail_r
    mov     [rel pt_to], rdi
.step:
    mov     rax, [rbx + PT_LEN]         ; a byte that is nobody's, and up to the alignment
    add     r15, rax
    add     r15, [rel pt_al]
    mov     rax, [rel pt_al]
    neg     rax
    and     r15, rax
    inc     ebp
    jmp     .place
.placed:
    mov     rax, [rel pt_to]
    sub     rax, [rel pt_front]
    add     rax, [rel pt_al]
    dec     rax
    mov     rcx, [rel pt_al]
    neg     rcx
    and     rax, rcx                    ; the front's length: the first file's data starts there
    mov     [rel pt_flen], rax
    xor     ebp, ebp
    lea     rbx, [rel pt_tab]
    mov     r15, rax
.shift:
    add     [rbx + PT_AT], rax
    cmp     qword [rbx + PT_LEN], 0
    je      .shifted
    mov     r15, [rbx + PT_AT]
    add     r15, [rbx + PT_LEN]         ; the end of the last file with data
.shifted:
    add     rbx, PT_N
    inc     ebp
    cmp     ebp, [rel pt_n]
    jb      .shift
    call    pt_unmap
    mov     rdx, r15
    xor     eax, eax
    jmp     .ret
.unmap_alone:
    mov     dword [rel pt_n], 1
    call    pt_unmap
.alone:
    mov     dword [rel pt_n], 0
    mov     qword [rel gg_files], 0
    cmp     qword [rel g_mtp_path], 0
    jne     .one
    mov     rdx, [rel pt_asked]
    xor     eax, eax
.ret:
    add     rsp, STAT_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.one:                                   ; a model in one file, and the guessing layer's behind it: as the first of one
    xor     ebp, ebp
    mov     r15d, 1
    mov     [rel pt_no], ebp
    mov     [rel pt_n], r15d
    lea     r8, [rel pt_tab]
    lea     eax, [rbx + 1]
    mov     [r8 + PT_FD], rax
    mov     rdi, [rel pt_asked]
    mov     [r8 + PT_SIZE], rdi
    call    pt_look
    test    rax, rax
    jnz     .fail
    mov     [rel pt_kno], ebp
    mov     [rel pt_kcount], r15d
    mov     eax, [rel pt_tab + PT_NUM]
    mov     [rel pt_ktot], eax
    call    pt_mine
    test    rax, rax
    jnz     .fail
    mov     eax, [rel pt_align]
%if PART_STEP > 1
    mov     ecx, PART_STEP
    cmp     eax, ecx
    cmovb   eax, ecx
%endif
    mov     [rel pt_al], rax
    jmp     .all
.fail_c:
    mov     rax, rcx
    jmp     .ret
.fail:
    mov     rsi, rax
.fail_r:                                ; rsi = the reason: "error: file 00003 of this model " + it
    mov     eax, [rel pt_no]
    inc     eax
    lea     rdi, [rel pt_msg + 12]
    call    pt_digit5
    lea     rdi, [rel pt_msg + PT_MSG]
    cmp     byte [rsi], 'A'             ; (the gate's, ": TEXT" or ", tensor NAME: TEXT": no space before that)
    jae     .reason
    dec     rdi
.reason:
    lodsb
    stosb
    test    al, al
    jnz     .reason
    lea     rax, [rel pt_msg]
    jmp     .ret

; pt_number(rsi = five digits) -> eax = the number, or -1. Leaf.
pt_number:
    xor     eax, eax
    xor     ecx, ecx
.d:
    movzx   edx, byte [rsi + rcx]
    sub     edx, '0'
    cmp     edx, 9
    ja      .no
    imul    eax, eax, 10
    add     eax, edx
    inc     ecx
    cmp     ecx, 5
    jb      .d
    ret
.no:
    mov     eax, -1
    ret

; pt_digit5(eax = number, rdi = where): five digits. Leaf.
pt_digit5:
    mov     ecx, 5
    mov     r8d, 10
.d:
    xor     edx, edx
    div     r8d
    add     edx, '0'
    mov     [rdi + rcx - 1], dl
    dec     ecx
    jnz     .d
    ret

; pt_look(ebp = the file, PT_FD and PT_SIZE filled in) -> rax = 0, or the reason why not: maps it, reads its
; keys (pt_kno, pt_kcount, pt_ktot: -1 where it has none; pt_align; pt_karch) and the length of its tensor
; entries: PT_ENT, PT_NUM, PT_OWN, PT_LEN filled in.
pt_look:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     ebx, ebp
    shl     rbx, 6
    lea     rcx, [rel pt_tab]
    add     rbx, rcx
    mov     qword [rbx + PT_MAP], 0
    mov     qword [rbx + PT_LEN], 0
    mov     dword [rel pt_kno], -1
    mov     dword [rel pt_kcount], -1
    mov     dword [rel pt_ktot], -1
    mov     dword [rel pt_align], 32
    mov     dword [rel pt_karch], 0
    mov     rdi, [rbx + PT_SIZE]
    cmp     rdi, 24
    jb      .cut
    mov     rax, PART_BIG
    cmp     rdi, rax
    jae     .cut
    mov     rsi, [rbx + PT_FD]
    dec     rsi
    call    sys_mmap_file
    cmp     rax, -4096
    ja      .cut
    mov     [rbx + PT_MAP], rax
    mov     r13, rax
    mov     r14, rax
    add     r14, [rbx + PT_SIZE]
    mov     rdi, r13                    ; all of its header (model_gate.asm)
    mov     rsi, [rbx + PT_SIZE]
    xor     edx, edx
    xor     ecx, ecx
    call    gate_memory
    test    rax, rax
    jz      .looked
    add     rax, GATE_LINE_FILE
    jmp     .ret
.looked:
    mov     r15, [r13 + 16]             ; keys
    lea     r12, [r13 + 24]
.key:
    test    r15, r15
    jz      .keys
    dec     r15
    mov     rax, r14                    ; its length, itself, the value's type
    sub     rax, r12
    cmp     rax, 12
    jb      .cut
    sub     rax, 12
    mov     rcx, [r12]
    cmp     rcx, rax
    ja      .cut
    lea     rdi, [r12 + 8]
    lea     r8, [rdi + rcx]
    mov     edx, [r8]
    add     r8, 4
    push    rdi
    push    rcx
    push    rdx
    push    r8
    mov     rdi, r8
    mov     rsi, r14
    call    ple_gskip
    pop     r8
    pop     rdx
    pop     rcx
    pop     rdi
    test    rax, rax
    jz      .cut
    mov     r12, rax                    ; past the value: all of it is there
    lea     r10, [rel pt_keys]
.which:
    movzx   r9d, byte [r10]
    test    r9d, r9d
    jz      .key
    cmp     r9, rcx
    jne     .other
    xor     r11d, r11d
.same:
    mov     al, [rdi + r11]
    cmp     al, [r10 + r11 + 2]
    jne     .other
    inc     r11
    cmp     r11, rcx
    jb      .same
    movzx   r9d, byte [r10 + 1]
    test    r9d, r9d
    jz      .arch
    ; a whole number: u16, u32 or i32
    movzx   eax, word [r8]
    cmp     edx, 2
    je      .num
    mov     eax, -2
    cmp     edx, 4
    je      .num4
    cmp     edx, 5
    jne     .num
.num4:
    mov     eax, [r8]
.num:
    lea     r11, [rel pt_kno]
    mov     [r11 + r9*4 - 4], eax
    jmp     .key
.arch:
    cmp     edx, 8
    jne     .key
    lea     r10, [rel pt_archs]
.a:
    movzx   r9d, byte [r10]
    test    r9d, r9d
    jz      .key
    cmp     r9, [r8]
    jne     .a_other
    xor     r11d, r11d
.a_same:
    mov     al, [r8 + r11 + 8]
    cmp     al, [r10 + r11 + 1]
    jne     .a_other
    inc     r11
    cmp     r11, r9
    jb      .a_same
    mov     dword [rel pt_karch], 1
    jmp     .key
.a_other:
    lea     r10, [r10 + r9 + 1]
    jmp     .a
.other:
    lea     r10, [r10 + r9 + 2]
    jmp     .which
.keys:
    mov     eax, [rel pt_align]         ; a power of two, no more than 1 MiB, and no less than what a tensor's place is a
    cmp     eax, 16                     ; multiple of (model_gate.asm), which has to hold in the one file, too
    jb      .cut
    lea     ecx, [rax - 1]
    cmp     ecx, 1 << 20
    jae     .cut
    test    eax, ecx
    jnz     .cut
    mov     rax, r12
    sub     rax, r13
    mov     [rbx + PT_ENT], rax
    mov     rdx, [r13 + 8]
    mov     [rbx + PT_NUM], rdx
    xor     edi, edi
    call    pt_entries
    test    rax, rax
    jnz     .cut
    sub     r12, r13                    ; its data: from the next multiple of its alignment
    mov     ecx, [rel pt_align]
    lea     rax, [r12 + rcx - 1]
    neg     rcx
    and     rax, rcx
    mov     [rbx + PT_OWN], rax
    mov     rcx, [rbx + PT_SIZE]
    sub     rcx, rax
    jbe     .none
    mov     [rbx + PT_LEN], rcx
.none:
    xor     eax, eax
.ret:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
.cut:
    lea     rax, [rel pt_r_cut]
    jmp     .ret

; pt_mine(ebp = the file, just looked at) -> rax = 0, or the reason: it says that it is this one of as many
; files, with as many tensors as the first. Adds its entries up; notes where the first one's end.
pt_mine:
    cmp     [rel pt_kno], ebp
    jne     .other
    cmp     [rel pt_kcount], r15d
    jne     .other
    mov     eax, [rel pt_ktot]
    test    ebp, ebp
    jnz     .same
    mov     dword [rel pt_found], 0
    mov     dword [rel pt_tables], 0
    mov     qword [rel pt_bytes], 0
    mov     rcx, [rel pt_tab + PT_ENT]
    mov     [rel pt_kvend], rcx
    mov     [rel pt_total], eax
    mov     ecx, [rel pt_karch]
    mov     [rel pt_two], ecx
.same:
    cmp     eax, [rel pt_total]
    jne     .other
    test    eax, eax
    js      .other
    mov     r8d, ebp
    shl     r8, 6
    lea     rcx, [rel pt_tab]
    add     r8, rcx
    mov     rax, [r8 + PT_NUM]          ; (no more than its file has room for)
    mov     ecx, [rel pt_total]
    cmp     rax, rcx
    ja      .other
    add     [rel pt_found], eax
    mov     rax, [r8 + PT_SIZE]         ; the entries: no longer than the data's start
    cmp     rax, [r8 + PT_OWN]
    cmova   rax, [r8 + PT_OWN]
    sub     rax, [r8 + PT_ENT]
    add     [rel pt_bytes], rax
    ; the table of n-gram rows: this file is --ple's
    cmp     dword [rel pt_two], 0
    je      .none
    push    rbx
    push    r12
    push    r14
    mov     r12, [r8 + PT_MAP]
    mov     r14, r12
    add     r14, [r8 + PT_SIZE]
    add     r12, [r8 + PT_ENT]
    mov     rbx, [r8 + PT_NUM]
.entry:
    test    rbx, rbx
    jz      .no_table
    dec     rbx
    mov     edx, 1
    xor     edi, edi
    call    pt_entries
    test    rax, rax                    ; (the file has changed)
    jnz     .no_table
    test    ecx, ecx
    jz      .entry
    inc     dword [rel pt_tables]
    cmp     qword [rel g_ple_path], 0
    jne     .entry
    lea     rsi, [rel pt_path]
    lea     rdi, [rel pt_ple]
    mov     [rel g_ple_path], rdi
    mov     ecx, PART_NAME
    rep     movsb
    jmp     .entry
.no_table:
    pop     r14
    pop     r12
    pop     rbx
.none:
    xor     eax, eax
    ret
.other:
    lea     rax, [rel pt_r_other]
    ret

; pt_entries(r12 = cursor, r14 = the file's end, rdx = entries, rdi = where to write them or 0) -> rax = 0,
; -1 (the file or, r8, the memory ends inside one) or 1 (a place outside its file); r12, rdi moved on;
; ecx = 1: the last one is the table of n-gram rows. Writing (rbx = the file's row of pt_tab): the table's is left out, the places
; are those in the one file. An entry: u64 length, the name, u32 dims, u64 each, u32 type, u64 place.
pt_entries:
    xor     ecx, ecx
.entry:
    test    rdx, rdx
    jz      .done
    dec     rdx
    mov     rax, r14
    sub     rax, r12
    sub     rax, 24                     ; length, dims, type, place
    jb      .cut
    mov     r9, [r12]
    cmp     r9, rax
    ja      .cut
    sub     rax, r9
    lea     r10, [r12 + r9 + 8]
    mov     r10d, [r10]                 ; dims
    cmp     r10d, 8
    ja      .cut
    shl     r10d, 3
    cmp     r10, rax
    ja      .cut
    lea     r10, [r10 + r9 + 24]        ; bytes of the entry
    xor     ecx, ecx
    cmp     r9, 27
    jne     .named
    cmp     dword [rel pt_two], 0
    je      .named
    lea     r11, [rel pt_s_ple]
    xor     eax, eax
.name:
    mov     cl, [r12 + rax + 8]
    cmp     cl, [r11 + rax]
    jne     .not
    inc     eax
    cmp     eax, 27
    jb      .name
    mov     ecx, 1
    jmp     .named
.not:
    xor     ecx, ecx
.named:
    test    rdi, rdi
    jz      .skip
    test    ecx, ecx
    jnz     .skip
    mov     rax, r8
    sub     rax, rdi
    cmp     r10, rax
    ja      .cut
    mov     r11, rcx
    mov     rcx, r10
    mov     rsi, r12
    rep     movsb
    mov     rcx, r11
    mov     rax, [rdi - 8]
    cmp     rax, [rbx + PT_LEN]
    ja      .out
    add     rax, [rbx + PT_AT]
    mov     [rdi - 8], rax
.skip:
    add     r12, r10
    jmp     .entry
.done:
    xor     eax, eax
    ret
.cut:
    mov     rax, -1
    ret
.out:
    mov     eax, 1
    ret

; pt_unmap(): the mappings of pt_look
pt_unmap:
    push    rbx
    push    rbp
    push    rax
    lea     rbx, [rel pt_tab]
    mov     ebp, [rel pt_n]
.f:
    mov     rdi, [rbx + PT_MAP]
    test    rdi, rdi
    jz      .n
    mov     rsi, [rbx + PT_SIZE]
    call    sys_munmap
    mov     qword [rbx + PT_MAP], 0
.n:
    add     rbx, PT_N
    dec     ebp
    jnz     .f
    pop     rax
    pop     rbp
    pop     rbx
    ret

; files_close(): the files but the first (its descriptor is the caller's), and the front
files_close:
    push    rbx
    push    rbp
    sub     rsp, 8
    mov     ebp, [rel pt_n]
    test    ebp, ebp
    jz      .ret
    lea     rbx, [rel pt_tab]
.f:
    add     rbx, PT_N
    dec     ebp
    jz      .front
    mov     rdi, [rbx + PT_FD]
    test    rdi, rdi
    jz      .f
    dec     edi
    call    sys_close
    jmp     .f
.front:
    mov     rdi, [rel pt_front]
    mov     rsi, [rel pt_fcap]
    call    sys_munmap
    mov     dword [rel pt_n], 0
.ret:
    add     rsp, 8
    pop     rbp
    pop     rbx
    ret

; files_at(rdi = offset in the one file, rsi = bytes) -> rax = descriptor, rdi = offset in its file; or
; rax = -1: not inside one file's data; or -2: in the front (files_front). Keeps rsi, rdx. Leaf.
files_at:
    cmp     rdi, [rel pt_flen]
    jb      .front
    lea     r8, [rel pt_tab]
    mov     ecx, [rel pt_n]
.f:
    mov     r9, rdi
    sub     r9, [r8 + PT_AT]
    jb      .no
    mov     rax, [r8 + PT_LEN]
    sub     rax, r9
    jbe     .n
    cmp     rsi, rax
    ja      .no
    mov     rax, [r8 + PT_FD]
    dec     rax
    add     r9, [r8 + PT_OWN]
    mov     rdi, r9
    ret
.n:
    add     r8, PT_N
    dec     ecx
    jnz     .f
.no:
    mov     rax, -1
    ret
.front:
    mov     rax, -2
    ret

; files_front(rdi = offset, rsi = bytes, rdx = where): bytes of the front, zeros after it (the loader reads
; the keys and entries in steps that may go past their end; no tensor starts there). rax = 0. Leaf.
files_front:
    mov     rcx, [rel pt_flen]
    sub     rcx, rdi
    cmp     rcx, rsi
    cmova   rcx, rsi
    sub     rsi, rcx
    mov     r8, rsi
    mov     rsi, [rel pt_front]
    add     rsi, rdi
    mov     rdi, rdx
    rep     movsb
    mov     rcx, r8
    xor     eax, eax
    rep     stosb
    ret

section .rodata
pt_keys:        db 8, 1, "split.no", 11, 2, "split.count", 19, 3, "split.tensors.count" ; length, pt_k* (0: arch), name
                db 17, 4, "general.alignment", 20, 0, "general.architecture", 0
pt_archs:       db 8, "qwen4exp", 10, "deepseek41", 0 ; models whose table is a file of its own (qwen4.inc, deepseek.inc)
pt_s_ple:       db "per_layer_token_embd.weight"
pt_e_first:     db "error: this is a later file of a model in several files: name the first one, ...-00001-of-...", 10, 0
pt_e_many:      db "error: the model is in more than 256 files, the most that the engine takes", 10, 0
pt_e_total:     db "error: the files of this model together don't have as many tensors as the first one says (split.tensors.count)", 10, 0
pt_e_mem:       db "error: not enough memory for the model", 10, 0
pt_r_cut:       db "isn't a whole GGUF file (version 3)", 10, 0
pt_r_miss:      db "is missing or can't be opened: all of them belong in one folder", 10, 0
pt_r_other:     db "isn't one of its files: split.no, split.count or split.tensors.count doesn't fit the first one's", 10, 0
pt_r_out:       db "has a tensor that lies outside it", 10, 0

section .data
PT_MSG          equ 32
pt_msg:         db "error: file 00000 of this model ", 0
                times 128 db 0

section .bss
alignb 8
pt_arg:         resq 1                  ; -m's path (model_init)
pt_asked:       resq 1
pt_digits:      resq 1                  ; the file's number in pt_path
pt_front:       resq 1
pt_flen:        resq 1
pt_fcap:        resq 1
pt_to:          resq 1
pt_kvend:       resq 1                  ; bytes of the first file up to its tensor entries
pt_bytes:       resq 1                  ; and of all files' entries
pt_al:          resq 1                  ; the first file's alignment
pt_missing:     resd 2                  ; how many, which one last
pt_found:       resd 2                  ; tensors
pt_tables:      resd 1
pt_total:       resd 1
pt_n:           resd 1                  ; files; 0: one, as it is
pt_no:          resd 1                  ; the one that the error line names
pt_two:         resd 1                  ; the table is a file of its own
pt_karch:       resd 1
pt_kno:         resd 1                  ; pt_look: these four in this order (pt_keys)
pt_kcount:      resd 1
pt_ktot:        resd 1
pt_align:       resd 1
pt_tab:         resb (PART_MAX + 1) * PT_N ; (and the guessing layer's)
pt_path:        resb PART_NAME
pt_ple:         resb PART_NAME

section .text
%include "parts_mtp.inc"
