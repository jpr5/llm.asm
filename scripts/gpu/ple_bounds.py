#!/usr/bin/env python3
"""ple_bounds.py DIR -- the bounds of upstream's reader for Qwen4's second file.
DIR: 00-engine in a staging tree (bm.sh, build.sh), of which two files are
rewritten in place.

Upstream's Qwen3.5 engine reads the model with every access checked against the
end of the mapped file (gguf_qwen35.asm, gg_open), but the table of a Qwen4
model (--ple-gguf) without: gg_parse_ple_mem here is TIE's, which checks each
read, the alignment, the table's row length and that all its rows are in the
file.  And the rows that the model's keys ask for have to be rows of the table,
and the model wide enough for them (host_qwen4.asm).  Exit status 1 if a file isn't the one this was written for."""
import hashlib
import os
import sys

READER = "kernels/sm86/qwen35-moe/gguf_qwen35.asm"
BEGIN, END = "gg_parse_ple_mem:\n", "%ifndef BAREMETAL_BRIDGE\n; Open and mmap a PLE GGUF shard"
THEIRS = "6ca0dfa7faeaffd0539784aa0620a13ecf06bd3fdc10dc34101a4955d6493ff9"     # sha256 of what is replaced
OURS = """\
gg_parse_ple_mem:                       ; (scripts/gpu/ple_bounds.py: every read inside the file)
    push rbx
    push r12
    push r13
    push r14
    push r15
    mov [ple_file_base],rdi
    lea rax,[rdi+rsi]
    mov [ple_file_end],rax
    mov rsi,rdi                     ; the cursor
    mov eax,24
    call .take
    cmp dword [rdx],0x46554747
    jne fail_gguf
    cmp dword [rdx+4],3
    jne fail_gguf
    mov r12,[rdx+8]                 ; tensors
    mov r14,[rdx+16]                ; keys
    mov r15d,32                     ; default alignment
.pmeta:
    test r14,r14
    jz .ptensors
    mov rbx,rsi
    call .string
    mov eax,4
    call .take
    mov r13d,[rdx]                  ; value type
    mov ecx,1
    cmp r13d,9
    jne .pval
    mov eax,12
    call .take
    mov r13d,[rdx]
    mov rcx,[rdx+4]
.pval:
    cmp r13d,12
    ja fail_gguf
    cmp r13d,8
    je .pstr
    cmp r13d,4                      ; general.alignment
    jne .pskip
    cmp rcx,1
    jne .pskip
    push rcx
    push rsi
    mov rsi,rbx
    lea rdi,[key_alignment]
    call gg_equal
    pop rsi
    pop rcx
    jne .pskip
    mov eax,4
    call .take
    sub rsi,4
    mov r15d,[rdx]
    test r15d,r15d
    jz fail_gguf
    lea eax,[r15-1]
    test eax,r15d
    jnz fail_gguf                   ; a power of two
.pskip:
    lea rdi,[meta_width]
    movzx eax,byte [rdi+r13]
    test eax,eax
    jz fail_gguf                    ; an array of arrays
    mul rcx
    test rdx,rdx
    jnz fail_gguf
    call .take
    jmp .pnext
.pstr:
    test rcx,rcx
    jz .pnext
    call .string
    dec rcx
    jmp .pstr
.pnext:
    dec r14
    jmp .pmeta
.ptensors:
    xor r11d,r11d                   ; 1: the table is found: r8 its offset, r9 its rows
.ptloop:
    test r12,r12
    jz .pdone
    mov rbx,rsi
    call .string
    mov eax,4
    call .take
    mov ecx,[rdx]                   ; dimensions: 1 to 4
    lea eax,[rcx-1]
    cmp eax,3
    ja fail_gguf
    lea eax,[rcx*8+12]
    call .take
    mov r13,[rdx]                   ; ne0
    mov r14d,1                      ; ne1
    cmp ecx,1
    je .pdims
    mov r14,[rdx+8]
.pdims:
    lea rdx,[rdx+rcx*8]
    push qword [rdx+4]              ; its offset
    mov eax,[rdx]
    push rax                        ; its type
    push rsi
    mov rsi,rbx
    lea rdi,[ple_tensor_name]
    call gg_equal
    pop rsi
    pop rcx
    pop rdx
    jne .ptnext
    cmp ecx,20                      ; IQ4_NL
    jne fail_gguf
    cmp r13,128                     ; what a row is read as (iq4nl_dequant_128)
    jne fail_gguf
    mov r8,rdx
    mov r9,r14
    mov r11d,1
.ptnext:
    dec r12
    jmp .ptloop
.pdone:
    test r11d,r11d
    jz fail_gguf
    test r9,r9
    jz fail_gguf
    mov ecx,r15d                    ; the data after the header, aligned
    mov rax,rsi
    sub rax,[ple_file_base]
    lea rax,[rax+rcx-1]
    neg rcx
    and rax,rcx
    add rax,[ple_file_base]
    mov rbx,[ple_file_end]
    sub rbx,rax
    jc fail_gguf
    sub rbx,r8                      ; what the file has from the table's first byte on
    jc fail_gguf
    add r8,rax
    mov rax,r9
    mov ecx,72                      ; 128 / 32 * 18
    mul rcx
    test rdx,rdx
    jnz fail_gguf
    cmp rax,rbx
    ja fail_gguf
    mov [ple_table_base],r8
    mov [ple_table_rows],r9
    mov [ple_row_bytes],rcx
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret
.string:                                ; a string, its text at RDX (keeps RCX)
    mov eax,8
    call .take
    mov rax,[rdx]
.take:                                  ; RAX bytes at the cursor: their address in RDX
    mov rdx,[ple_file_end]
    sub rdx,rsi
    cmp rdx,rax
    jb fail_gguf
    mov rdx,rsi
    add rsi,rax
    ret
"""

ROWS = "kernels/sm86/qwen35-moe/host_qwen4.asm"
PLACE = """\
    lea rdi,[q4_k_ple_voc]
    lea rsi,[ple_vocab]
    mov edx,16
    call qwen4_read_u64_arr
"""
CHECK = """\
    xor ecx,ecx                     ; (scripts/gpu/ple_bounds.py) every head's rows are rows of the table
.ple_head:
    mov rax,[ple_vocab+rcx*8]
    test rax,rax
    jz bad_shape
    add rax,[ple_offset+rcx*8]
    jc bad_shape
    cmp qword [ple_table_base],0
    je .ple_fits
    cmp rax,[ple_table_rows]
    ja bad_shape
.ple_fits:
    inc ecx
    cmp ecx,16
    jb .ple_head
    cmp qword [ple_table_base],0    ; and a token's rows, 16 of 128 values, fit in a row of the model's width:
    je .ple_narrow                  ; that's what the place they are copied to has (qwen4_alloc, s_ple_emb)
    cmp qword [dim],16*128
    jb bad_shape
.ple_narrow:
"""


def edit(path, change):
    with open(path) as f:
        s = f.read()
    with open(path, "w") as f:
        f.write(change(s))


def reader(s):
    if s.count(BEGIN) != 1 or s.count(END) != 1:
        sys.exit("ple_bounds: %s: not the reader this was written for" % READER)
    a, b = s.index(BEGIN), s.index(END)
    if hashlib.sha256(s[a:b].encode()).hexdigest() != THEIRS:
        sys.exit("ple_bounds: %s: upstream's reader has changed: look at it again" % READER)
    return s[:a] + OURS + s[b:]


def rows(s):
    if s.count(PLACE) != 1:
        sys.exit("ple_bounds: %s: %d places, not one" % (ROWS, s.count(PLACE)))
    return s.replace(PLACE, PLACE + CHECK)


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: ple_bounds.py DIR")
    for name, change in ((READER, reader), (ROWS, rows)):
        edit(os.path.join(sys.argv[1], *name.split("/")), change)


if __name__ == "__main__":
    main()
