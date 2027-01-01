#!/bin/sh
# test_hopper.sh [--logits] -- Hopper (H100, H200) without a card: the sm90 build's kernels and launch descriptors
# (tests/exact/gpu/test_sm90.py), its register limits (test_packregs.py), and the GPU container's engine as on such
# a GPU (gpu/vfio/hopper_test.py). --logits: the logits instead, from the build's own bytes on the SASS emulator,
# against the CPU engine's (make inference, for Qwen3 and for Qwen3.5). Needs what vfio.sh needs, python3 with
# numpy; x86-64 Linux. The engine is the one with Hopper's kernels (HOPPER=1); that the one we ship has none and says
# so on such a GPU is scripts/gpu/test_blackwell.sh's to find.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
if [ "${1:-}" = --logits ]; then
	export PACK=sm90
	sh scripts/gpu/test_exact_prompts.sh
	sh scripts/gpu/test_exact_prompts.sh q35
	exec sh scripts/gpu/test_fast_dense.sh qwen3
fi
HOPPER=1 sh scripts/gpu/vfio.sh nvidia-linux > /dev/null
[ -f build/gguf/synth-g4-mix.gguf ] || python3 aarch64/tests/gen_gguf.py --out build/gguf > /dev/null
python3 tests/exact/gpu/test_sm90.py
python3 tests/exact/gpu/test_packregs.py build/gpu/ops_sm90/tieops
sh scripts/gpu/trace/link.sh gpu90 build/tie-gpu90
sh scripts/gpu/trace/link120.sh ops90 build/tieops90
python3 scripts/gpu/check_container.py --program build/gpu/vfio/nvidia-linux/tie-gpu && { echo "check_container.py takes a program with Hopper's kernels" >&2; exit 1; }
python3 gpu/vfio/hopper_test.py
# a build that takes the card without the switch (BM_FAMFLAGS=-DHOPPER_START)
nasm -f elf64 -DWITH_SM90 -DHOPPER_START -Ibuild/gpu/ops-src/00-engine/kernels/sm86/dense/ -Igpu/bm/ gpu/bm/linux/family.asm -o build/family90-start.o
FAMILY_OBJ=build/family90-start.o sh scripts/gpu/trace/link.sh gpu90 build/tie-gpu90-start
exec python3 gpu/vfio/hopper_test.py --starts build/tie-gpu90-start
