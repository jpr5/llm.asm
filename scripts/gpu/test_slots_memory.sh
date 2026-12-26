#!/bin/sh
# test_slots_memory.sh -- the context that fits a GPU with several requests at a time (scripts/gpu/test_slots_memory.py), without a GPU
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
sh "$top/scripts/gpu/ops.sh" > /dev/null
python3 "$top/scripts/gpu/test_slots_memory.py" "$@"
