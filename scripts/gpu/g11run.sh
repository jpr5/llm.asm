#!/bin/sh
# g11run.sh -- the gfx11 kernels' hardware test runner
# (gpu/bm/kernels/gfx11/tests/hw/g11run.asm), linked two ways:
#   build/gpu/g11run/g11run-fake  on fakeamd.o (no GPU: writes g11trace.bin,
#                                 which tests/hw/replay.py runs on the
#                                 emulator against the cases' expected bytes)
#   build/gpu/g11run/g11run       on a driver's gpu_* calls: DRIVER_OBJ=file.o
#                                 (gpu/bm/amd/gpu_if.inc)
#   build/gpu/g11run/emuamd.o     fakeamd.asm with -DCOSIM: a "driver" for
#                                 tieops whose submits run on the emulator
#                                 (tests/hw/cosim.py)
#   build/gpu/g11run/nullamd.o    the same with -DNULLGPU: nothing runs
#   build/gpu/g11run/launchamd.o  and with -DLAUNCHES: what would start is written down
# Then: python3 gpu/bm/kernels/gfx11/tests/test_kernels.py --write DIR, and
# g11run DIR [GPU]. Needs nasm and GNU ld.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/g11run
mkdir -p "$out"
ops=$top/gpu/bm/runtime/ops
g11=$top/gpu/bm/kernels/gfx11
python3 "$g11/tools/gen_isa.py" > /dev/null
inc="-I$ops/ -I$g11/"
nasm -Werror -f elf64 $inc -o "$out/pm4.o" "$ops/encoders/pm4.asm"
nasm -Werror -f elf64 $inc -o "$out/ops_pack.o" "$g11/ops_pack.asm"
nasm -Werror -f elf64 $inc -o "$out/g11run.o" "$g11/tests/hw/g11run.asm"
nasm -Werror -f elf64 -o "$out/fakeamd.o" "$g11/tests/hw/fakeamd.asm"
nasm -Werror -f elf64 -DCOSIM -o "$out/emuamd.o" "$g11/tests/hw/fakeamd.asm"
nasm -Werror -f elf64 -DNULLGPU -o "$out/nullamd.o" "$g11/tests/hw/fakeamd.asm"
nasm -Werror -f elf64 -DNULLGPU -DLAUNCHES -o "$out/launchamd.o" "$g11/tests/hw/fakeamd.asm"
L="ld -static -nostdlib -z noexecstack"
$L -o "$out/g11run-fake" "$out/g11run.o" "$out/pm4.o" "$out/ops_pack.o" "$out/fakeamd.o"
if [ -n "${DRIVER_OBJ:-}" ]; then
	$L -o "$out/g11run" "$out/g11run.o" "$out/pm4.o" "$out/ops_pack.o" "$DRIVER_OBJ"
fi
ls -l "$out"/g11run*
