#!/bin/sh
# test_fail.sh [--image] -- a request whose graph the GPU has no kernel for, or
# never finishes, ends in an error and not in an answer, without a GPU: the null
# family (scripts/gpu/null_linux.sh) with a fault put into its op runtime, on
# small models with random weights (gpu/vfio/fail_test.py). --image: the no-OS
# GPU image too, under QEMU (what scripts/gpu/test_receipt.sh needs but for root).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
make -s build/server/server
export OPS_TEST="-DNULL_MODEL -DNULL_ENDLESS"	# (scores for the requests that go well: of scores that are all 0 there is no token)
sh scripts/gpu/null_linux.sh
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
set -- ${1:+--efi build/gpu/bm/null/BOOTX64.EFI}
for f in phi3-g4 q35-g4 gr-g4 ll-g4 nm-g4; do
	python3 tests/exact/gpu/gen_fam_gguf.py --out "$m" --only synth-$f.gguf
	set -- "$@" "$m/synth-$f.gguf"
done
python3 gpu/vfio/fail_test.py --server build/server/server --gpu build/gpu/vfio/null-linux/tie-gpu --elf build/gpu/bm/null/cut/tops.elf "$@"
