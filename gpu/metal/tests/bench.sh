#!/bin/zsh
# gpu/metal/tests/bench.sh LLAMA_BENCH MODEL.gguf [PP...] -- tie-metal against
# llama.cpp's llama-bench (Metal) on the same machine, interleaved: for each
# round, every prompt length and tg128 on both engines. Prints per-engine
# means (tok/s). Run it alone on the machine.
set -eu
LB=$1; M=$2; shift 2
PPS=(${@:-128 512 2048})
R=${ROUNDS:-3}
TM=${TIE_METAL:-$(dirname $0)/../../../build/metal/tie-metal}
for pp in $PPS; do
  for r in $(seq $R); do
    t=$($TM -m $M --bench $pp 0 1 2>/dev/null | awk '/^pp.* mean/{print $(NF-1)}')
    l=$($LB -m $M -p $pp -n 0 -r 1 -o csv 2>/dev/null | awk -F, 'NR>1{gsub(/"/,"",$(NF-1)); print $(NF-1)}' | tail -1)
    echo "pp$pp round $r tie-metal $t llama.cpp $l"
  done
done
for r in $(seq $R); do
  t=$($TM -m $M --bench 0 128 1 2>/dev/null | awk '/^tg.* mean/{print $(NF-1)}')
  l=$($LB -m $M -p 0 -n 128 -r 1 -o csv 2>/dev/null | awk -F, 'NR>1{gsub(/"/,"",$(NF-1)); print $(NF-1)}' | tail -1)
  echo "tg128 round $r tie-metal $t llama.cpp $l"
done
