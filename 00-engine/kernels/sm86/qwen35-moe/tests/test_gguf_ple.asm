; gg_parse_ple_mem on a small in-memory PLE GGUF: u32 metadata (including
; general.alignment) must be skipped by its own type and count, the
; alignment must be applied, and the IQ4_NL table found. Exits 0 on
; success, 1 on a wrong result, 2 through fail_gguf.
bits 64
default rel
%include "gguf_qwen35.asm"

%macro gstr 1
    dq %%e - %%s
%%s: db %1
%%e:
%endmacro

section .data
align 64
ple:
    dd 0x46554747, 3                    ; "GGUF", v3
    dq 1, 3                             ; 1 tensor, 3 metadata pairs
    gstr "general.alignment"
    dd 4, 64                            ; u32 64
    gstr "x.count"
    dd 4, 7                             ; another u32
    gstr "general.name"
    dd 8                                ; string
    gstr "ple"
    gstr "per_layer_token_embd.weight"
    dd 2                                ; ndim
    dq 128, 10                          ; ne0, ne1
    dd 20                               ; IQ4_NL
    dq 0                                ; offset
ple_hdr_end:
    times 64 + 10*72 db 0
ple_end:

section .text
global _start
_start:
    lea rdi,[ple]
    mov esi,ple_end - ple
    call gg_parse_ple_mem
    mov edi,1
    mov rax,ple_hdr_end - ple + 63      ; data starts at the next 64-byte boundary
    and rax,-64
    lea rdx,[ple]
    add rax,rdx
    cmp [ple_table_base],rax
    jne exit
    mov edi,3
    cmp qword [ple_table_rows],10
    jne exit
    mov edi,4
    cmp qword [ple_row_bytes],72        ; 128 / 32 * 18
    jne exit
    xor edi,edi
exit:
    mov eax,60
    syscall
fatal:
    mov edi,2
    jmp exit
sys_openat_ro:                          ; file paths are not used here
sys_fstat:
sys_mmap_file:
sys_close:
    mov rax,-1
    ret
