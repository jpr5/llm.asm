#!/bin/sh
# test_slots_worker.sh -- several requests at a time in the GPU container's worker (tie-gpu --slots N), without a GPU:
# gpu/vfio/gpu_slots_test.py on a small model with random weights, against a build whose GPU is none
# (scripts/gpu/null_linux.sh).  The op runtime and the frames are the real ones; the tokens mean nothing.
# Neither root nor a hugepage.  Needs what bm.sh needs, and python3 with numpy.  SLOTS_DIR: a folder with
# synth-g4-turns.gguf (else it is made).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
build() { # NAME
	sh scripts/gpu/null_linux.sh
	cp build/gpu/vfio/null-linux/tie-gpu "$m/$1"
	# (nothing of the test left in the objects)
	rm -rf build/gpu/bm/null build/gpu/vfio/null-linux
	rm -f build/gpu/ops/stamp build/gpu/ops/prog.o build/gpu/ops/tops.elf build/gpu/ops/tops.blob build/gpu/ops/tieops
}
BM_FAMFLAGS="-DNULL_SMS=80 -DNULL_FAIL" build tie-gpu
gg=${SLOTS_DIR:-$m}
[ -f "$gg/synth-g4-turns.gguf" ] || python3 aarch64/tests/gen_gguf.py --out "$gg" > /dev/null
python3 tests/exact/gpu/gen_fam_gguf.py --out "$m" --only synth-gptoss.gguf > /dev/null
export QUIET=1
python3 gpu/vfio/gpu_slots_test.py "$m/tie-gpu" "$gg/synth-g4-turns.gguf" --slots 4 --fails
python3 gpu/vfio/gpu_slots_test.py "$m/tie-gpu" "$gg/synth-g4-turns.gguf" --slots 16 --fast --fails
python3 gpu/vfio/gpu_slots_test.py "$m/tie-gpu" "$m/synth-gptoss.gguf" --slots 8
# (guess-ahead chooses its tokens on the host, and of scores that are all 0 there is none: a test's model writes them, null_model.inc)
OPS_TEST=-DNULL_MODEL BM_FAMFLAGS=-DNULL_SMS=80 build tie-gpu-scores
# (gpu/bm/many_guess.inc: every frame with --guess N and auto is the one without; gpt-oss has a sliding window's ring too)
for a in --exact --fast; do
	python3 tests/guess/test_engine.py --bin "$m/tie-gpu-scores" --models "$gg" --only synth-g4-turns.gguf --at 4 --engine-args="$a"
done
python3 tests/guess/test_engine.py --bin "$m/tie-gpu-scores" --models "$m" --only synth-gptoss.gguf --at 4 --engine-args=--exact --ctx 1024
# (runtime/ops/slots_draft.inc: the guesses of the model's own layer for all who write, right and wrong ones, beside those from the text)
python3 -c 'import os, sys; sys.path.insert(0, "tests/exact/gpu"); import test_draft as t; t.save(sys.argv[1] + "/layer.gguf", ("q35", "fast"))' "$m"
for a in --exact --fast; do
	TIE_DRAFT=1 python3 tests/guess/test_engine.py --bin "$m/tie-gpu-scores" --models "$m" --only layer.gguf --at 4 --engine-args="$a"
done
