#!/bin/sh
# test_ple_bounds.sh -- upstream's Qwen3.5 engine reads Qwen4's second file (--ple-gguf) inside the file alone
# (ple_bounds.py): its reader by itself, as build.sh stages it, on small files whose header contradicts them.  No GPU;
# x86-64 Linux with nasm, ld and python3 with numpy.  UNSTAGED=1: upstream's file as it is, to see what the test finds.
# Then the engine whole, on the tracing driver (trace/link.sh): it runs a model that is wide enough for the table's rows,
# and refuses a narrower one.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/ple-bounds
rm -rf "$out"
mkdir -p "$out"
cp -R "$top/00-engine" "$out/00-engine"
cp -R "$top/gpu/upstream/shared" "$out/shared"
[ -n "${UNSTAGED:-}" ] || python3 "$top/scripts/gpu/ple_bounds.py" "$out/00-engine"
q=$out/00-engine/kernels/sm86/qwen35-moe
make -s -C "$q" ASM="nasm -f elf64 -I$q/" test-gguf-ple
cat > "$out/one.asm" <<'ASM'
; one FILE: 0 the reader takes it, 2 it refuses it (3: no such file)
bits 64
default rel
%include "gguf_qwen35.asm"
section .text
global _start
_start:
    mov rdi,[rsp+16]
    call gg_open_ple
    xor edi,edi
    mov rax,[ple_table_rows]            ; its last row's last byte
    mul qword [ple_row_bytes]
    add rax,[ple_table_base]
    mov al,[rax-1]
exit:
    mov eax,60
    syscall
fatal:
    mov edi,2
    jmp exit
sys_openat_ro:
    mov rsi,rdi
    mov edi,-100
    xor edx,edx
    mov eax,257
    syscall
    test rax,rax
    jns .r
    mov edi,3
    jmp exit
.r: ret
sys_fstat:
    mov eax,5
    syscall
    ret
sys_mmap_file:                          ; rdi bytes of rsi, and nothing mapped behind them
    push rdi
    push rsi
    lea rsi,[rdi+(1 << 20)]
    xor edi,edi
    xor edx,edx
    mov r10d,0x4022                     ; private, anonymous, no reserve; no access
    mov r8,-1
    xor r9d,r9d
    mov eax,9
    syscall
    pop r8
    pop rsi
    mov rdi,rax
    mov edx,1
    mov r10d,0x12                       ; private, fixed
    xor r9d,r9d
    mov eax,9
    syscall
    ret
sys_close:
    mov eax,3
    syscall
    ret
ASM
nasm -f elf64 -I"$q/" "$out/one.asm" -o "$out/one.o"
ld -z noexecstack "$out/one.o" -o "$out/one"
python3 "$top/scripts/gpu/test_ple_bounds.py" "$out/one"

make -s -C "$q" build/main.o build/kernels.o build/math.o build/syscalls.o build/tokenizer.o build/pretok.o build/nvrm.o > "$out/build.log"
QWEN35_OBJ=$q/build sh "$top/scripts/gpu/trace/link.sh" qwen35 "$out/engine"
python3 "$top/scripts/gpu/test_ple_width.py" "$out/engine"
