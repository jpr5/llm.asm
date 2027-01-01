#!/bin/sh
# prof_slots.sh TIEOPS MODEL.gguf OUT [REQUESTS ...] -- on a card: a pass of so many requests (1 2 3 4 8) that write, launch by launch, in both
# modes: OUT/MODE-N.prof, for scripts/gpu/prof.py TIEOPS FILE --skip 2; and by the clock, without the profile (OUT/clock.log)
set -eu
[ $# -ge 3 ] || { sed -n '2,3p' "$0"; exit 2; }
prog=$1 model=$2 out=$3; shift 3
[ $# -gt 0 ] || set -- 1 2 3 4 8
mkdir -p "$out"
python3 - "$out" <<'P'
import random, sys
r = random.Random(3)
for i in range(16):
    open("%s/p%d" % (sys.argv[1], i), "w").write(",".join(str(r.randrange(300, 90000)) for _ in range(640)))
P
for n; do
	a= i=0; while [ $i -lt "$n" ]; do a="$a 0 512 $out/p$i"; i=$((i + 1)); done
	for m in FAST EXACT; do
		e="env TIE_CACHED=1 TIE_$m=t TIE_MAX_SEQ=1024 TIE_PIECE=0"
		echo "$m $n: $($e "$prog" "$model" slots $a 2>&1 | grep '^slots:')" >> "$out/clock.log"
		TIE_LANES=0 TIE_PROF=$out/$m-$n.prof $e "$prog" "$model" slots $a > /dev/null 2>&1
	done
done
