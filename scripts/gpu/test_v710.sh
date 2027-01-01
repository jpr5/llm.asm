#!/bin/sh
# test_v710.sh [--emulate] [--images] -- the GPU container's engine for the Radeon
# PRO V710 (scripts/gpu/vfio.sh amd-v710), without the card (gpu/vfio/v710_test.py):
# what it refuses and what it takes. --emulate: also the program on the wave32
# emulator, its tokens against the CPU engine's (a few minutes). --images: also
# the image as it ships (its files, AMD's firmware and licence against
# gpu/firmware.pins, what it says without a card), and one with the emulator's
# program, which answers a chat request. Needs what vfio.sh needs, go, python3
# with numpy; --images Docker, and git.kernel.org for the firmware; x86-64 Linux.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
emulate='' images=''
for a in "$@"; do
	case $a in --emulate) emulate=1 ;; --images) images=1 ;; *) echo "usage: test_v710.sh [--emulate] [--images]" >&2; exit 2 ;; esac
done
make -s build/asm-llm build/server/server
make -s inference MODEL_ARCH=qwen35
[ -f build/gguf/synth-g4-mix.gguf ] || python3 aarch64/tests/gen_gguf.py --out build/gguf > /dev/null
out=build/gpu/v710
rm -rf "$out"
mkdir -p "$out"
sh scripts/gpu/vfio.sh amd-v710
cp build/gpu/vfio/amd-v710/tie-gpu "$out/tie-gpu"
nasm -Werror -f elf64 -Igpu/amd/ -Igpu/amd/kernels/ -Igpu/vfio/amd/ -I00-engine/kernels/gfx1100/ -I00-engine/kernels/gfx1032/ \
	gpu/vfio/amd/fork_test.asm -o "$out/fork_test.o"
ld -static -z noexecstack -o "$out/fork_test" "$out/fork_test.o"
python3 gpu/vfio/v710_test.py --write-models
[ -z "$emulate" ] || python3 tests/exact/gpu/gen_fam_gguf.py --out "$out" --only synth-q35-27b.gguf > /dev/null
set -- --server build/server/server
if [ -n "$emulate$images" ]; then
	# the same program, with the emulator's gpu_* calls, for any model
	sh scripts/gpu/g11run.sh > /dev/null
	BM_TEST_ROWS=1 BM_FAMFLAGS=-DANY_MODEL AMD_DRIVER_OBJ=$top/build/gpu/g11run/emuamd.o sh scripts/gpu/vfio.sh amd-v710
	cp build/gpu/vfio/amd-v710/tie-gpu "$out/tie-gpu-emu"
fi
[ -z "$emulate" ] || set -- "$@" --emulate
if [ -n "$images" ]; then
	mkdir -p "$out/licenses"
	echo "test image" > "$out/licenses/NOTICE.TXT"
	export LICENSES_DIR="$out/licenses"
	WEIGHTS=$out/shape-4b.gguf TIE_MODEL_NAME=shape GPU_PROGRAM=$out/tie-gpu sh scripts/gpu/container.sh amd-v710 localhost/tie-v710-test:shipped
	WEIGHTS=$out/emulated.gguf TIE_MODEL_NAME=synth GPU_PROGRAM=$out/tie-gpu-emu sh scripts/gpu/container.sh amd-v710 localhost/tie-v710-test:emulated
	set -- "$@" --shipped localhost/tie-v710-test:shipped --image localhost/tie-v710-test:emulated
fi
exec python3 gpu/vfio/v710_test.py "$@"
