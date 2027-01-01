#!/bin/sh
# test_ended.sh [--image] -- a GPU engine that ended in the middle of something leaves nothing to the next one, without a GPU: the null family
# (scripts/gpu/null_linux.sh) behind TIE's server, on a small model with random weights (gpu/vfio/ended_test.py). --image: the no-OS GPU image
# too, under QEMU, reset at every line of its start with its memory kept.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
make -s build/server/server
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
python3 tests/exact/gpu/gen_fam_gguf.py --out "$m" --only synth-ll-g4.gguf
export OPS_TEST=-DNULL_MODEL	# (scores, runtime/ops/null_model.inc: of scores that are all 0 there is no token)
# (with a model for tests, gpu/bm/runtime/ops/null_model.inc: scores that are all the same are no answer)
export OPS_TEST=-DNULL_MODEL
BM_FAMFLAGS="-DNULL_SMS=80 -DNULL_WAIT_US=20000" sh scripts/gpu/null_linux.sh
cp build/gpu/vfio/null-linux/tie-gpu "$m/"
rm -rf build/gpu/bm/null build/gpu/vfio/null-linux	# (nothing of the test left in the objects)
set -- ${1:+--efi build/gpu/bm/null/BOOTX64.EFI}
[ $# = 0 ] || BM_FAMFLAGS=-DNULL_SMS=80 sh scripts/gpu/bm.sh null
python3 gpu/vfio/ended_test.py --server build/server/server --gpu "$m/tie-gpu" "$@" "$m/synth-ll-g4.gguf"
rm -f build/gpu/ops/stamp build/gpu/ops/prog.o build/gpu/ops/tops.elf build/gpu/ops/tops.blob build/gpu/ops/tieops	# (nor in these)
