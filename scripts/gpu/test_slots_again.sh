#!/bin/sh
# test_slots_again.sh -- several requests at a time in the GPU container's worker: no submit starts a launch twice
# (scripts/gpu/test_slots_again.py), without a GPU.  x86-64 Linux; needs what vfio.sh needs, and python3 with numpy.
# test_ink_server.sh, which has the same program built, runs it too.  And how many requests at a time the engine takes by itself, by
# model and card (test_slots_auto.py).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
sh scripts/gpu/vfio.sh nvidia-linux
sh scripts/gpu/trace/link.sh gpu86 build/tie-gpu86
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
python3 aarch64/tests/gen_gguf.py --out "$m" > /dev/null
QUIET=1 python3 scripts/gpu/test_slots_again.py build/tie-gpu86 "$m/synth-g4-turns.gguf"
for n in 58 80 142 48; do TRACE_FB_MB=32000 TRACE_SMS=$n sh scripts/gpu/trace/link.sh gpu86 "$m/tie-gpu86-$n"; done
sh scripts/gpu/trace/link.sh gpu120 "$m/tie-gpu120"
python3 scripts/gpu/test_slots_auto.py "$m"
