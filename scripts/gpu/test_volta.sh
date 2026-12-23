#!/bin/sh
# test_volta.sh [--logits] [--quick] -- the GPU container's engine on a V100,
# without one (gpu/vfio/volta_test.py): tie-gpu of the nvidia-linux family
# linked against the tracing NVRM as a Volta GPU. It takes the sm70 pack by
# itself, refuses what that pack cannot compute, and its launches are tieops'.
# --logits: also its logits on the SASS emulator against the CPU engine's
# (slow; with --quick only prompts of 1 and 3 tokens, not 9 and 70). Needs what
# vfio.sh needs, go, python3 with numpy; x86-64 Linux.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
make -s build/asm-llm build/server/server
# as it ships: exact mode refused until this version of it has run on a V100
sh scripts/gpu/vfio.sh nvidia-linux
sh scripts/gpu/trace/link.sh gpu70 build/tie-gpu70-shipped
# with exact mode, for everything else
SM70_EXACT=1 sh scripts/gpu/vfio.sh nvidia-linux
sh scripts/gpu/trace/link.sh gpu70 build/tie-gpu70
sh scripts/gpu/trace/link.sh ops70 build/tieops70
TRACE_DATA=1 sh scripts/gpu/trace/link.sh gpu70 build/tie-gpu70-data
[ -f build/gguf/synth-g4-mix.gguf ] || python3 aarch64/tests/gen_gguf.py --out build/gguf > /dev/null
exec python3 gpu/vfio/volta_test.py --server build/server/server "$@"
