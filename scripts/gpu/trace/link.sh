#!/bin/sh
# link.sh ENGINE OUT -- an engine linked against the tracing NVRM
# (trace_nvrm.asm, ahead of upstream's nvrm.o with -z muldefs): runs on any
# x86-64 Linux, no GPU, and writes ./trace.bin; compare two with cmp.py.
#   ops      TIE's op runtime (build/gpu/ops: scripts/gpu/ops.sh first);
#            OUT MODEL ids FILE N | OUT MODEL bench PP TG [R]
#   qwen35   upstream's Qwen3.5 engine (build/gpu/src: scripts/gpu/build.sh
#            first); OUT -m MODEL --gpu 0 --input-ids FILE -n N --raw
#   dense    upstream's dense engine (build/gpu/src); OUT -m MODEL --gpu 0
#            --kv-fp16 --bench-pp N --bench-tg N | -p TEXT --raw --tokens
# A trace of a model needs its GGUF only for the shapes and the tokenizer:
# a file of the same header with any tensor bytes traces the same.
# TRACE_DATA=1: the trace also holds the bytes copied to the GPU and the
# CPU-visible allocations at each submit (scripts/gpu/xemu/replay.py).
set -eu
top=$(cd "$(dirname "$0")/../../.." && pwd)
[ $# -eq 2 ] || { echo "usage: link.sh ops|qwen35|dense OUT" >&2; exit 2; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
nasm -f elf64 ${TRACE_DATA:+-DTRACE_DATA} "$top/scripts/gpu/trace/trace_nvrm.asm" -o "$tmp/trace_nvrm.o"
L="ld -static -nostdlib -z noexecstack -z muldefs -o $2 $tmp/trace_nvrm.o"
case $1 in
ops)
	o=$top/build/gpu/ops; d=$top/build/gpu/ops-src/00-engine/kernels/sm86/dense/build
	$L $o/linux_main.o $o/prog.o $o/graph.o $o/qmd3.o $o/ops_pack.o $o/tok.o $o/programs.o \
		$d/kernels_sm86.o $o/q35_kernels.o $d/gguf_loader.o $d/tokenizer_gguf.o $d/pretok.o \
		$d/math.o $d/tokenizer.o $d/nvrm.o $d/syscalls.o ;;
qwen35)
	q=$top/build/gpu/src/00-engine/kernels/sm86/qwen35-moe/build
	$L $q/main.o $q/kernels.o $q/math.o $q/syscalls.o $q/tokenizer.o $q/pretok.o $q/nvrm.o ;;
dense)
	d=$top/build/gpu/src/00-engine/kernels/sm86/dense/build
	$L $d/main.o $d/gpu_model.o $d/kernels_sm86.o $d/gguf_loader.o $d/tokenizer_gguf.o \
		$d/tokenizer.o $d/pretok.o $d/math.o $d/sampling.o $d/nvrm.o $d/syscalls.o ;;
*) echo "link.sh: no engine $1 (ops, qwen35, dense)" >&2; exit 2 ;;
esac
echo "trace: $2 ($1)"
