#!/bin/sh
# test_slots_worker.sh -- several requests at a time in the GPU container's worker (tie-gpu --slots N), without a GPU:
# gpu/vfio/slots_test.py on a small model with random weights, against a build whose GPU is none
# (scripts/gpu/null_linux.sh).  The op runtime and the frames are the real ones; the tokens mean nothing.
# Neither root nor a hugepage.  Needs what bm.sh needs, and python3 with numpy.  SLOTS_DIR: a folder with
# synth-g4-turns.gguf (else it is made).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
BM_FAMFLAGS="-DNULL_SMS=80 -DNULL_FAIL" sh scripts/gpu/null_linux.sh
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
cp build/gpu/vfio/null-linux/tie-gpu "$m/tie-gpu"
rm -rf build/gpu/bm/null build/gpu/vfio/null-linux	# (nothing of the test left in the objects)
gg=${SLOTS_DIR:-$m}
[ -f "$gg/synth-g4-turns.gguf" ] || python3 aarch64/tests/gen_gguf.py --out "$gg" > /dev/null
python3 tests/exact/gpu/gen_fam_gguf.py --out "$m" --only synth-gptoss.gguf > /dev/null
export QUIET=1
python3 gpu/vfio/slots_test.py "$m/tie-gpu" "$gg/synth-g4-turns.gguf" --slots 4 --fails
python3 gpu/vfio/slots_test.py "$m/tie-gpu" "$gg/synth-g4-turns.gguf" --slots 16 --fast --fails
python3 gpu/vfio/slots_test.py "$m/tie-gpu" "$m/synth-gptoss.gguf" --slots 8
