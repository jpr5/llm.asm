; gguf_what.asm -- why a GGUF file is really refused (included by gguf.asm; the rows: gguf_what.inc; ARM64: aarch64/gguf_what.s)
;
; gg_what(): the header's keys once more, from the first one. -> rax = a line that says it better than the one that the loader
; stopped with, or 0. A header that can't be read to its end goes back to gg_fail, which then has the first line.
; gguf_why(rdi = its reader, LD_OPS_*, rsi = the file's bytes) -> rax = that line alone, or 0, for a file that something else
; has refused: the GPU engines, whose front end is this loader (GG_TOK_ONLY, gpu/bm/front.asm).
%macro WH_NOTE 0+
%endmacro
%macro WH_TYPE 2
%if WH_PASS == 1
    WH_ROW 1, %2, %1
%endif
%endmacro
%macro WH_ARCH 2
%if WH_PASS == 1
    WH_ROW 2, %2, %1
%endif
%endmacro
%macro WH_ROW 3                         ; which key, what is said, its length, the value
%strlen wh_n %3
    db %1, %2, wh_n, %3
%endmacro
%macro WH_SAY 2
%if WH_PASS == 2
wh_say_%1: db %2, 0
%elif WH_PASS == 3
    dq wh_say_%1
%endif
%endmacro

section .rodata
%define WH_PASS 1
wh_tab:
%include "gguf_what.inc"
    db 0
%define WH_PASS 2
%include "gguf_what.inc"
%define WH_PASS 3
align 8
wh_says:
%include "gguf_what.inc"
wh_k_type:      db "general.type"
wh_k_type_e:
wh_k_arch:      db "general.architecture"
wh_k_arch_e:
wh_k_split:     db "split.tensors.count"
wh_k_split_e:
wh_k_blocks:    db ".block_count"
wh_k_blocks_e:
wh_k_drafts:    db ".nextn_predict_layers"
wh_k_drafts_e:

section .bss
gg_what_at:     resq 1                  ; the first key's place in the metadata, from when it is known until gg_release
gg_what_nk:     resq 1                  ; keys
gg_what_in:     resq 1                  ; 1: gg_what is at work
global gg_files
gg_files:       resq 1                  ; 1: the engine has the model's several files (parts.inc)
wh_ptr:         resq 1                  ; a key, or its value
wh_len:         resq 1
wh_name:        resb 48                 ; general.architecture's text, if it is one that can be shown; else nothing

%ifdef GG_TOK_ONLY
gg_asked:       resq 1                  ; gguf_why asks: 1, then gg_what's answer; else 0
global gguf_why

section .text
gguf_why:
    sub     rsp, 8
    mov     qword [rel gg_asked], 1
    call    gguf_load
    add     rsp, 8
    xor     eax, eax
    xchg    rax, [rel gg_asked]
    cmp     rax, 1                      ; (not asked: no memory, or no GGUF file of version 3)
    jne     .r
    xor     eax, eax
.r:
    ret
%endif

section .text
gg_what:
    mov     rax, [rel gg_what_at]
    mov     [rel gg_pos], rax
    mov     qword [rel gg_what_at], 0
    mov     qword [rel gg_what_in], 1
    mov     byte [rel wh_name], 0
    mov     r12, [rel gg_what_nk]
    xor     r13d, r13d                  ; what is to be said
    xor     r14d, r14d                  ; split.tensors.count
    mov     ebp, 0x7FFFFFFF             ; layers
    xor     ebx, ebx                    ; those for drafts
    xor     r15d, r15d                  ; 1: a family of ours
.key:
    test    r12, r12
    jz      .said
    dec     r12
    call    gg_str
    mov     [rel wh_ptr], rax
    mov     [rel wh_len], rdx
    call    gg_u32
    mov     r8d, eax
    cmp     eax, 8
    je      .text
    cmp     eax, 4
    je      .number
    cmp     eax, 5
    jne     .skip
    lea     rdx, [rel wh_k_split]
    mov     ecx, wh_k_split_e - wh_k_split
    mov     rdi, [rel wh_ptr]
    mov     rsi, [rel wh_len]
    call    gg_eq
    test    eax, eax
    jz      .skip
    call    gg_u32
    mov     r14d, eax
    jmp     .key
.number:
    lea     rdx, [rel wh_k_blocks]
    mov     ecx, wh_k_blocks_e - wh_k_blocks
    call    .ends
    jz      .drafts
    call    gg_u32
    mov     ebp, eax
    jmp     .key
.drafts:
    lea     rdx, [rel wh_k_drafts]
    mov     ecx, wh_k_drafts_e - wh_k_drafts
    call    .ends
    jz      .skip
    call    gg_u32
    mov     ebx, eax
    jmp     .key
.skip:
    mov     edi, r8d
    call    gg_skip_value
    jmp     .key
.text:
    lea     rdx, [rel wh_k_type]
    mov     ecx, wh_k_type_e - wh_k_type
    mov     rdi, [rel wh_ptr]
    mov     rsi, [rel wh_len]
    call    gg_eq
    mov     r9d, 1
    test    eax, eax
    jnz     .value
    lea     rdx, [rel wh_k_arch]
    mov     ecx, wh_k_arch_e - wh_k_arch
    mov     rdi, [rel wh_ptr]
    mov     rsi, [rel wh_len]
    call    gg_eq
    test    eax, eax
    jz      .skip
    mov     r9d, 2
.value:                                 ; r9d = which of the two keys
    call    gg_str
    mov     [rel wh_ptr], rax
    mov     [rel wh_len], rdx
    lea     r10, [rel wh_tab]
.row:
    movzx   eax, byte [r10]
    test    eax, eax
    jz      .family
    movzx   r11d, byte [r10 + 2]
    cmp     eax, r9d
    jne     .next
    mov     rdi, [rel wh_ptr]
    mov     rsi, [rel wh_len]
    lea     rdx, [r10 + 3]
    mov     ecx, r11d
    call    gg_eq
    test    eax, eax
    jz      .next
    cmp     r9d, 1                      ; (what the file says it is goes before its architecture)
    je      .take
    test    r13d, r13d
    jnz     .key
.take:
    movzx   r13d, byte [r10 + 1]
    jmp     .key
.next:
    lea     r10, [r10 + r11 + 3]
    jmp     .row
.family:
    cmp     r9d, 2
    jne     .key
    lea     r10, [rel gg_families]
.fam:
    mov     rdx, [r10 + FAM_NAME]
    test    rdx, rdx
    jz      .unknown
    mov     rcx, [r10 + FAM_LEN]
    mov     rdi, [rel wh_ptr]
    mov     rsi, [rel wh_len]
    call    gg_eq
    add     r10, FAM_SIZE
    test    eax, eax
    jz      .fam
    mov     r15d, 1
    jmp     .key
.unknown:                               ; its name, if it's at most 47 letters, digits, dots, dashes and underscores
    mov     rsi, [rel wh_ptr]
    mov     rcx, [rel wh_len]
    cmp     rcx, 47
    ja      .key
    lea     rdi, [rel wh_name]
    xor     edx, edx
.letter:
    cmp     rdx, rcx
    jae     .named
    movzx   eax, byte [rsi + rdx]
    mov     [rdi + rdx], al
    inc     rdx
    cmp     al, '-'
    je      .letter
    cmp     al, '.'
    je      .letter
    cmp     al, '_'
    je      .letter
    cmp     al, '0'
    jb      .noname
    cmp     al, '9'
    jbe     .letter
    or      al, 0x20
    cmp     al, 'a'
    jb      .noname
    cmp     al, 'z'
    jbe     .letter
.noname:
    xor     edx, edx
.named:
    mov     byte [rdi + rdx], 0
    jmp     .key
.said:
    mov     qword [rel gg_what_in], 0
    test    r13d, r13d
    jnz     .say
    mov     r13d, 5
    test    ebx, ebx
    jz      .whole
    cmp     ebx, ebp
    jae     .say
.whole:
    cmp     qword [rel gg_files], 0     ; (a table that is one of them stands beside the rest: one tensor fewer)
    jne     .known
    mov     r13d, 6
    movsxd  rax, r14d
    cmp     rax, [rel gg_nt]            ; (both below 2^63: gg_nt is held to the file's size, a negative one says nothing)
    jg      .say
.known:
    xor     eax, eax
    test    r15d, r15d
    jnz     .ret
    cmp     [rel wh_name], al
    je      .ret
    call    gg_mb_start
    mov     r13d, 7
    call    .line
    mov     rsi, rax
    call    gg_mb_cstr
    lea     rsi, [rel wh_name]
    call    gg_mb_cstr
    jmp     gg_mb_end
.say:
    call    gg_mb_start
    call    .line
    mov     rsi, rax
    call    gg_mb_cstr
    jmp     gg_mb_end
.line:
    lea     rax, [rel wh_says]
    mov     rax, [rax + r13*8 - 8]
.ret:
    ret
.ends:                                  ; whether the key ends with the ecx bytes at rdx: ZF clear
    mov     rdi, [rel wh_ptr]
    mov     rsi, [rel wh_len]
    cmp     rsi, rcx
    jb      .not
    add     rdi, rsi
    sub     rdi, rcx
    mov     rsi, rcx
    call    gg_eq
    test    eax, eax
    ret
.not:
    xor     eax, eax
    ret
