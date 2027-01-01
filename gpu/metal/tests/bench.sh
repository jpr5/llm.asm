#!/bin/zsh
# gpu/metal/tests/bench.sh LLAMA_BENCH MODEL.gguf [PP...] -- tie-metal against
# llama.cpp's llama-bench (Metal) on the same machine, interleaved: for each
# round, every prompt length and tg128 on both engines, each run (one
# warm-up, one timed) after COOL seconds of idle GPU (default 10: a laptop's
# GPU slows by 20-30% under minutes of sustained load, which would favour
# whichever engine runs first). The order of the two engines alternates by
# round. Prints tok/s per run. Run it alone on the machine (take
# /tmp/tie-bench.lock around it).
set -euo pipefail
LB=$1; M=$2; shift 2
PPS=(${@:-128 512 2048})
R=${ROUNDS:-3}
C=${COOL:-10}
TM=${TIE_METAL:-$(dirname $0)/../../../build/metal/tie-metal}
tie() {   # tie PP TG -> tok/s
  sleep $C
  if [ $1 -gt 0 ]; then $TM -m $M --fast --bench $1 0 1 2>/dev/null | awk '/^pp.* mean/{print $(NF-1)}'
  else $TM -m $M --fast --bench 0 $2 1 2>/dev/null | awk '/^tg.* mean/{print $(NF-1)}'; fi
}
lla() {   # lla PP TG -> tok/s
  sleep $C
  $LB -m $M -p $1 -n $2 -r 1 -o csv 2>/dev/null | awk -F, 'NR>1{gsub(/"/,"",$(NF-1)); print $(NF-1)}' | tail -1
}
for r in $(seq $R); do
  for t in $PPS tg; do
    if [ $t = tg ]; then pp=0; tg=128; name=tg128; else pp=$t; tg=0; name=pp$t; fi
    if [ $((r % 2)) = 1 ]; then a=$(tie $pp $tg); b=$(lla $pp $tg); else b=$(lla $pp $tg); a=$(tie $pp $tg); fi
    echo "$name round $r tie-metal $a llama.cpp $b"
  done
done
