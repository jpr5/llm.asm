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
# (an L4 and an L40S are of a later generation than an A10G: the engine takes its kernels by both, and looks for them before it says how many)
for n in 58 80 142 48; do case $n in 58 | 142) ada=1 ;; *) ada= ;; esac; TRACE_FB_MB=32000 TRACE_SMS=$n TRACE_ADA=$ada sh scripts/gpu/trace/link.sh gpu86 "$m/tie-gpu86-$n"; done
TRACE_FB_MB=5500 TRACE_SMS=58 TRACE_ADA=1 sh scripts/gpu/trace/link.sh gpu86 "$m/tie-gpu86-58-small"
TRACE_FB_MB=29368 TRACE_SMS=58 TRACE_ADA=1 sh scripts/gpu/trace/link.sh gpu86 "$m/tie-gpu86-58-l4"	# (22,026 MiB of it free for a model, as on an L4)
for n in 58 80 142 82; do TRACE_SMS=$n sh scripts/gpu/trace/link.sh gpu120 "$m/tie-gpu120-$n"; done	# (Blackwell cards with as many SMs as an L4, an A10G and an L40S; an RTX PRO 4500)
sh scripts/gpu/trace/link.sh gpu70 "$m/tie-gpu70"
python3 scripts/gpu/test_slots_auto.py "$m"
