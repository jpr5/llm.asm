#!/bin/sh
# test_slots_again.sh -- several requests at a time in the GPU container's worker: no submit starts a launch twice
# (scripts/gpu/test_slots_again.py), without a GPU.  x86-64 Linux; needs what vfio.sh needs, and python3 with numpy.
# test_ink_server.sh, which has the same program built, runs it too.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
sh scripts/gpu/vfio.sh nvidia-linux
sh scripts/gpu/trace/link.sh gpu86 build/tie-gpu86
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
python3 aarch64/tests/gen_gguf.py --out "$m" > /dev/null
QUIET=1 python3 scripts/gpu/test_slots_again.py build/tie-gpu86 "$m/synth-g4-turns.gguf"
