#!/bin/sh
# test_lost.sh -- a GPU that did not say in time that its work is over gets nothing more, and the worker ends, without a
# GPU: gpu/vfio/lost_test.py (a pass of which half was sent) against the null family with -DNULL_FAIL.  The passes that
# never end are gpu/vfio/gpu_slots_test.py --fails (scripts/gpu/test_slots_worker.sh).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
# (a drawn token needs scores that aren't all the same: a test's model writes them, null_model.inc)
OPS_TEST=-DNULL_MODEL BM_FAMFLAGS="-DNULL_SMS=80 -DNULL_FAIL" sh scripts/gpu/null_linux.sh
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
cp build/gpu/vfio/null-linux/tie-gpu build/gpu/bm/null/cut/tops.elf "$m/"
rm -rf build/gpu/bm/null build/gpu/vfio/null-linux	# (nothing of the test left in the objects)
rm -f build/gpu/ops/stamp build/gpu/ops/prog.o build/gpu/ops/tops.elf build/gpu/ops/tops.blob build/gpu/ops/tieops
python3 aarch64/tests/gen_gguf.py --out "$m" > /dev/null
for f in ll-g4 gptoss q4-tools q35-g4 nm-g4; do
	python3 tests/exact/gpu/gen_fam_gguf.py --out "$m" --only synth-$f.gguf > /dev/null
done
export QUIET=1
for p in "" --plant=quiet --plant=lose; do	# (planted: as it was before, which the test has to find)
	python3 gpu/vfio/lost_test.py --elf "$m/tops.elf" --gpu "$m/tie-gpu" $p "$m/synth-g4-turns.gguf" "$m/synth-ll-g4.gguf" "$m/synth-gptoss.gguf"
done
python3 gpu/vfio/lost_test.py --elf "$m/tops.elf" --gpu "$m/tie-gpu" --draft "$m/synth-q4-tools.gguf"
python3 gpu/vfio/lost_test.py --elf "$m/tops.elf" --gpu "$m/tie-gpu" --steps "$m/synth-g4-turns.gguf" "$m/synth-ll-g4.gguf" "$m/synth-gptoss.gguf" \
	"$m/synth-q35-g4.gguf" "$m/synth-nm-g4.gguf" "$m/synth-q4-tools.gguf"
