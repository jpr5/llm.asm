#!/bin/sh
# test_noos_keep.sh -- the start of a prompt is kept in the no-OS GPU image, too: aarch64/baremetal/tests/multi_test.py kept, in QEMU
# and without a GPU, in exact mode.  A test's model (gpu/bm/runtime/ops/null_model.inc) writes the answers, and they hang on every token
# before them: one that goes on from the wrong place or from somebody else's prompt is another one.
# PLANT=5 leaves the owner out (gpu/bm/runtime/ops/prefix.inc PFX_PLANT), and the test has to fail.
# Needs what bm.sh needs, python3 with numpy, qemu-system-x86_64 with OVMF, mtools, dosfstools and gdisk.
set -eu
cd "$(dirname "$0")/../.."
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
python3 tests/exact/gpu/gen_fam_gguf.py --out "$m" --only synth-q3-tools.gguf > /dev/null
OPS_TEST="-DNULL_MODEL${PLANT:+ -DPFX_PLANT=$PLANT}" BM_FAMFLAGS=-DNULL_SMS=80 sh scripts/gpu/bm.sh null
cp build/gpu/bm/null/BOOTX64.EFI "$m/BOOTX64.EFI"
# (nothing of the test left in the objects)
rm -rf build/gpu/bm/null
rm -f build/gpu/ops/stamp build/gpu/ops/prog.o build/gpu/ops/tops.elf build/gpu/ops/tops.blob build/gpu/ops/tieops
python3 aarch64/baremetal/tests/multi_test.py --arch x86 --efi "$m/BOOTX64.EFI" --model-efi "$m/BOOTX64.EFI" --smp 1 --mem 4G --timeout 400 \
	--kept "$m/synth-q3-tools.gguf" --kept-cfg 'engine_args=--exact\n' kept
