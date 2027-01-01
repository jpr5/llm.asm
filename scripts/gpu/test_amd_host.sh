#!/bin/sh
# test_amd_host.sh -- what the V710's driver reads by numbers that others give it (AMD's firmware files, the host's table and memory
# size, the tool's check file), and the case files of the kernels' runner: each number wrong in turn (make test-amd-host).
# x86-64 Linux with nasm and GNU ld; some seconds
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd); cd "$top"
out=build/gpu/amd-host; mkdir -p "$out"
nasm -Werror -f elf64 -Igpu/amd/ -Igpu/amd/kernels/ -Igpu/vfio/amd/ -I00-engine/kernels/gfx1100/ -I00-engine/kernels/gfx1032/ \
	gpu/vfio/amd/host_test.asm -o "$out/host_test.o"
ld -static -z noexecstack -o "$out/host_test" "$out/host_test.o"
nasm -Werror -DCLOCK_FAST=60 -f elf64 -Igpu/amd/ -Igpu/amd/kernels/ -Igpu/vfio/amd/ -I00-engine/kernels/gfx1100/ -I00-engine/kernels/gfx1032/ \
	gpu/vfio/amd/host_test.asm -o "$out/host_wait.o"
ld -static -z noexecstack -o "$out/host_wait" "$out/host_wait.o"
python3 gpu/vfio/amd_host_test.py "$out/host_test" "$out/host_wait"
DRIVER_OBJ=$top/build/gpu/g11run/nullamd.o sh scripts/gpu/g11run.sh > /dev/null
python3 gpu/bm/kernels/gfx11/tests/hw/case_test.py build/gpu/g11run/g11run
