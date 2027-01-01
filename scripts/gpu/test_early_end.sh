#!/bin/sh
# test_early_end.sh [ARGUMENTS OF test_early_end.py] -- a pass that ends in the middle of its recording leaves nothing changed for the
# next one, for every family of the NVIDIA engine: test_early_end.py on a test's build; and tieops ends there
# with an error (test_tieops_stop.py).  No GPU.  x86-64 Linux; needs nasm, GNU ld, make, python3 with numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
out=build/gpu/early-end; mkdir -p "$out"
# (DRAFT_ROWS: the drafting engine else times one plain step after every 256 tokens, so its launches hang on what it wrote before)
OPS_TEST="-DOPS_FAIL -DDRAFT_ROWS=2" sh scripts/gpu/vfio.sh nvidia-linux > "$out/build.log" 2>&1 || { tail -20 "$out/build.log"; exit 1; }
sh scripts/gpu/trace/link.sh gpu86 "$out/tie-gpu" > /dev/null
sh scripts/gpu/trace/link.sh ops "$out/tieops" > /dev/null
rm -rf build/gpu/ops build/gpu/bm/nvidia-linux build/gpu/vfio/nvidia-linux	# (nothing of the test left in the objects)
python3 tests/exact/gpu/gen_fam_gguf.py --out "$out/gguf" --only synth-q35-g4.gguf > /dev/null
python3 scripts/gpu/test_tieops_stop.py "$out/tieops" "$out/gguf/synth-q35-g4.gguf"
python3 scripts/gpu/test_early_end.py "$out/tie-gpu" "$out/gguf" "$@"
