#!/bin/sh
# test_launch_refused.sh -- a launch that can't be described fails the call it is for, also where a row's writer doesn't look
# (scripts/gpu/launch_refused.asm), for NVIDIA's encoder and AMD's.  Seconds; x86-64 Linux with nasm and ld.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
inc="-I$top/gpu/bm/runtime/ops/ -I$top/00-engine/kernels/sm86/dense/"
one() { # NAME ENCODER [FLAG]
	nasm -Werror -f elf64 $inc -o "$d/enc.o" "$top/gpu/bm/runtime/ops/encoders/$2.asm"
	nasm -Werror -f elf64 $inc ${3:-} -o "$d/ask.o" "$top/scripts/gpu/launch_refused.asm"
	ld -static -nostdlib -z noexecstack -o "$d/ask" "$d/ask.o" "$d/enc.o"
	"$d/ask" || { echo "test_launch_refused.sh: $1: FAILED at case $?"; exit 1; }
	echo "test_launch_refused.sh: $1: ok"
}
one NVIDIA qmd3
one AMD pm4 -DAMD
