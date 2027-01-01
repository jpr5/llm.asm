#!/bin/sh
# test_slots_memory.sh -- the context that fits a GPU with several requests at a time (scripts/gpu/test_slots_memory.py), without a GPU
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
sh "$top/scripts/gpu/ops.sh" > /dev/null
python3 "$top/scripts/gpu/test_slots_memory.py" "$@"
# ... and for the small file of every family, whose buffers are what fills a card, up to Qwen4's with its second file
python3 "$top/scripts/gpu/test_memory_end.py" "$top/build/gpu/ops/tieops" "$top/build/gpu/memory-end"
# ... and for files with odd widths, a program each (without --quick: one number at a time; and the other packs: scripts/gpu/ops_sm120.sh ..)
python3 "$top/scripts/gpu/test_odd_memory.py" "$top/build/gpu/ops/tieops" --quick --jobs "${JOBS:-4}"
# ... and which kernels read the cache in the context that it takes by itself
CARD=l4 sh "$top/scripts/gpu/trace/link.sh" ops "$top/build/gpu/ops/tieops-l4"
python3 "$top/scripts/gpu/test_own_context.py" "$top/build/gpu/ops/tieops-l4"
