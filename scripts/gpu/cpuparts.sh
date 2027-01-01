#!/bin/sh
# cpuparts.sh OUT -- OUT/worker.o with the CPU engine's reader of a model whose guessing layer is a file of its own in it
# (gpu/vfio/cpuparts.asm): one object, for whoever links the worker
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
nasm -f elf64 -I"$top/shared/" "$top/gpu/vfio/cpuparts.asm" -o "$1/cpuparts.o"
ld -r "$1/worker.o" "$1/cpuparts.o" -o "$1/worker_all.o"
mv "$1/worker_all.o" "$1/worker.o"
