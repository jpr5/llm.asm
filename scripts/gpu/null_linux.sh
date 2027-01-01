#!/bin/sh
# null_linux.sh -- the GPU containers' engine without a GPU as an ordinary Linux program: build/gpu/vfio/null-linux/tie-gpu.
# scripts/gpu/vfio.sh null's objects, with the platform and worker of the nvidia-linux form in front of them, so that it
# needs no hugepage and no root, and scripts/guard_run can put a guard behind every memory block it takes.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
sh "$top/scripts/gpu/bm.sh" null
b=$top/build/gpu/bm/null
out=$top/build/gpu/vfio/null-linux
mkdir -p "$out"
for m in plat worker; do
	nasm -f elf64 -DNVRM ${RQ_TEST:+-DRQ_TEST} -I"$top/x86/baremetal/platform/" -I"$top/gpu/vfio/" -I"$top/gpu/bm/" -I"$top/shared/" "$top/gpu/vfio/$m.asm" -o "$out/$m.o"
done
sh "$top/scripts/gpu/cpuparts.sh" "$out"
ld -static -nostdlib -z noexecstack -o "$out/tie-gpu" "$out/plat.o" "$out/worker.o" "$b/engine.o" "$b/front_base.o" "$b/front_q35.o" "$b/math.o" "$b/jgram.o" "$b/guess.o" "$b/family.o"
echo "null_linux: $out/tie-gpu"
