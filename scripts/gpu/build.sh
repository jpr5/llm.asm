#!/bin/sh
# build.sh [TARGET] -- build upstream's GPU engine (00-engine) for TARGET
# (default nvidia-ga10x): its Linux binaries, into build/gpu/TARGET/.
#
# The build runs in a staging tree, build/gpu/src, holding 00-engine and
# gpu/upstream (upstream's shared/ and scripts/check_isa.py at the commit in
# gpu/upstream/COMMIT). Upstream's relative paths (../shared, ../../../../shared,
# ../scripts) then find upstream's files, never this repository's shared/,
# which is the CPU engine's and has diverged from upstream's.
set -eu
target=${1:-nvidia-ga10x}
top=$(cd "$(dirname "$0")/../.." && pwd)
[ -f "$top/00-engine/targets/$target.mk" ] || { echo "build.sh: no target $target in 00-engine/targets" >&2; exit 1; }
[ -f "$top/gpu/upstream/shared/syscalls.asm" ] || { echo "build.sh: gpu/upstream is empty (scripts/gpu/refresh.sh)" >&2; exit 1; }
src=$top/build/gpu/src
out=$top/build/gpu/$target
rm -rf "$src" "$out"
mkdir -p "$src/scripts" "$out"
cp -R "$top/00-engine" "$src/00-engine"
cp -R "$top/gpu/upstream/shared" "$src/shared"
cp "$top/gpu/upstream/scripts/check_isa.py" "$src/scripts/"
rm -rf "$src/00-engine/bin"
python3 "$top/scripts/gpu/code_room.py" "$src/00-engine"
python3 "$top/scripts/gpu/ple_bounds.py" "$src/00-engine"
python3 "$top/scripts/gpu/route_ids.py" "$src/00-engine"
python3 "$top/scripts/gpu/vocab_runs.py" "$src/00-engine"
make -C "$src/00-engine" TARGET="$target" BIN="$out" linux
