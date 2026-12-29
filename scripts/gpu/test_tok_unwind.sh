#!/bin/sh
# test_tok_unwind.sh -- the op runtime's Qwen3.5 tokenizer (gpu/bm/runtime/ops/tok.asm, kind 2) and a token whose text
# isn't one: no text, the caller's registers and stack as they were, and the next token's text as ever.  Also from a deeper
# stack than the call before, which is where a kept stack pointer is wrong.  No GPU; x86-64 Linux with nasm and ld (LD=).
# TOK=FILE: another tok.asm.  build: only build it.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/tok-unwind
rm -rf "$out"
mkdir -p "$out"
s=$top/00-engine/kernels/sm86
cat > "$out/one.asm" <<'ASM'
%include "tok.asm"
section .text
global _start
kv_find_typed:                          ; a GGUF without keys
    xor eax,eax
    ret
; what the runtime and the dense tokenizer give: not called here
prog_gguf_meta:
gg_parse:
gg_encode_prompt:
tok_encode_bpe:
sys_write_all:
    mov edi,9
    jmp exit
exit:
    mov eax,60
    syscall
%macro PIECE 3                          ; id, its text, status when that isn't what comes
    mov rbx,0x1111
    mov rbp,0x2222
    mov r12,0x3333
    mov r13,0x4444
    mov r14,0x5555
    mov r15,rsp
    mov edi,%1
    call tok_piece
    mov edi,%3
    cmp r15,rsp
    jne exit
    cmp rbx,0x1111
    jne exit
    cmp rbp,0x2222
    jne exit
    cmp r12,0x3333
    jne exit
    cmp r13,0x4444
    jne exit
    cmp r14,0x5555
    jne exit
    cmp rdx,%2.end - %2
    jne exit
    mov rsi,rax
    mov rcx,rdx
    lea rdi,[%2]
    cmp eax,eax
    repe cmpsb
    mov edi,%3
    jne exit
%endmacro
_start:
    mov dword [kind],2
    mov qword [vsize],4
    mov byte [reverse_bytes+'a'],'a'
    lea rax,[t0]
    mov [vstrings],rax
    lea rax,[t1]
    mov [vstrings+8],rax
    lea rax,[t2]
    mov [vstrings+16],rax
    lea rax,[t3]
    mov [vstrings+24],rax
    call init                           ; as at the start: refused, from a stack that is gone afterwards
    cmp rax,-1
    mov edi,1
    jne exit
    PIECE 0,x0,2
    PIECE 1,none,3                      ; past the byte alphabet
    PIECE 2,none,4                      ; longer than a token can be
    PIECE 4,none,5                      ; no such token
    PIECE 0xFFFFFFFF,none,6
    sub rsp,65536
    PIECE 1,none,7
    PIECE 3,x0,8
    xor edi,edi
    jmp exit
init:
    mov edi,2
    call tok_init
    ret
section .data
t0: dq 2
x0: db "aa"
.end:
t1: dq 5
    db "a", 0xe4, 0xb8, 0xad, "a"
t2: dq 5000
    times 5000 db "a"
t3: dq 2
    db "aa"
none:
.end:
section .bss
g_env: resq 1
gg_arch: resq 1
gg_im_end: resd 1
vocab: resq 1
ASM
# (the externs are this file's own)
sed -e '/^extern /d' "${TOK:-$top/gpu/bm/runtime/ops/tok.asm}" > "$out/tok.asm"
nasm -f elf64 -w-all -I"$out/" -I"$s/dense/" -I"$s/qwen35-moe/" -I"$top/gpu/upstream/shared/" "$out/one.asm" -o "$out/one.o"
"${LD:-ld}" -z noexecstack "$out/one.o" -o "$out/one"
[ "${1:-}" != build ] || exit 0
rc=0
"$out/one" || rc=$?
[ "$rc" = 0 ] && echo "test_tok_unwind: ok" || { echo "test_tok_unwind: FAILED ($rc)"; exit 1; }
