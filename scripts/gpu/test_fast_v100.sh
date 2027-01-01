#!/bin/sh
# test_fast_v100.sh -- fast mode on a V100, without one, on the SASS emulator: upstream's kernels in the shapes that no small
# file has (gpu/bm/kernels/sm70/tests/test_fast.py), then whole prompts of each family that the pack takes (test_fast_dense.sh).
# No way through one of upstream's kernels that the pack launches may be without a case (xemu/ways.py).
# PYTHON (default python3) needs numpy; nasm, GNU ld, cc and the CPU engine (make inference)
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
py=${PYTHON:-python3}
sh "$top/scripts/gpu/ops_sm70.sh" > /dev/null
up=$top/build/gpu/ops_sm70-src/00-engine/kernels/sm70/dense/build/kernels_sm70.o
ways=$top/build/gpu/ways-fast70
rm -rf "$ways"; mkdir -p "$ways"
KERNEL_COVER=$ways "$py" "$top/gpu/bm/kernels/sm70/tests/test_fast.py" "$up"
KERNEL_COVER=$ways PACK=sm70 sh "$top/scripts/gpu/test_fast_dense.sh"
"$py" "$top/scripts/gpu/xemu/ways.py" "$ways" sm70="$up@$(ls "$top"/build/gpu/ops_sm70/*.o | paste -sd, -)"
