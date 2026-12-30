#!/bin/bash
# bench.sh SIZE: Q8_0, Q4_0 and Q4_K of one model on one machine
set -eu
cd "$(dirname "$0")/../../.."
SIZE=$1 RAM=2G; [ "$SIZE" != 1.7b ] || RAM=4G
q=()
[[ -f models/qwen3-$SIZE-q8_0.asmbin ]] || q+=(q8_0)
[[ -f models/qwen3-$SIZE-q4_0.asmbin ]] || q+=(q4_0)
[[ -f models/qwen3-$SIZE-q4_k.asmbin ]] || q+=(q4_k)
[[ ${#q[@]} = 0 ]] || scripts/ci_fetch_model.sh "$SIZE" "${q[@]}"
make os
python3 scripts/ci_bench.py --ram "$RAM" --rounds 3 --max-tokens 64 \
  --models models/qwen3-$SIZE-q8_0.asmbin models/qwen3-$SIZE-q4_0.asmbin \
           models/qwen3-$SIZE-q4_k.asmbin
