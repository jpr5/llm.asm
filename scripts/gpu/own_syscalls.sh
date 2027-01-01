#!/bin/sh
# own_syscalls.sh DIR -- DIR/syscalls.o from shared/syscalls.asm, for the GPU engine's command line (gpu/bm/linux/main.asm): the names are
# upstream's, and ours know when a write failed.  Every scripts/gpu/ops*.sh calls it after upstream's objects.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
nasm -Werror -f elf64 -I"$top/shared/" -o "$1/syscalls.o" "$top/shared/syscalls.asm"
