#!/bin/sh
# test_blackwell.sh -- the GPU container's engine on a Blackwell card, without
# one (gpu/vfio/blackwell_test.py): tie-gpu of the nvidia-linux family linked
# against the tracing NVRM as such a card. It takes the sm120 pack by itself,
# refuses exact mode, and its launches are tieops'. Needs what vfio.sh needs,
# python3 with numpy; x86-64 Linux.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
sh scripts/gpu/vfio.sh nvidia-linux
sh scripts/gpu/trace/link.sh gpu120 build/tie-gpu120
sh scripts/gpu/trace/link120.sh ops build/tieops120
[ -f build/gguf/synth-g4-mix.gguf ] || python3 aarch64/tests/gen_gguf.py --out build/gguf > /dev/null
exec python3 gpu/vfio/blackwell_test.py
