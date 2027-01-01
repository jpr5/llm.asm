#!/bin/sh
# test_odd.sh -- a result that is no number, or whose numbers are all the same: that request's fault, or the GPU's (gpu/vfio/odd_test.py)?  The
# container's worker with a test's model in place of a GPU.  x86-64 Linux; needs nasm, GNU ld, make, python3 with numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
out=build/gpu/odd; mkdir -p "$out"
[ -f "$out/synth-g4-turns.gguf" ] || python3 aarch64/tests/gen_gguf.py --out "$out" > /dev/null
OPS_TEST="-DNULL_MODEL -DNULL_ODD" BM_FAMFLAGS="-DNULL_SMS=80 -DNULL_ZEROS" sh scripts/gpu/null_linux.sh > "$out/build.log" 2>&1 || { tail -20 "$out/build.log"; exit 1; }
cp build/gpu/vfio/null-linux/tie-gpu "$out/tie-gpu"
# (nothing of the test left in the objects)
rm -rf build/gpu/bm/null build/gpu/vfio/null-linux
rm -f build/gpu/ops/stamp build/gpu/ops/prog.o build/gpu/ops/tops.elf build/gpu/ops/tops.blob build/gpu/ops/tieops
python3 gpu/vfio/odd_test.py "$out/tie-gpu" "$out/synth-g4-turns.gguf"
