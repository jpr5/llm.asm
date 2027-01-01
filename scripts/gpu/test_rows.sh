#!/bin/sh
# test_rows.sh [test_rows.py's OPTIONS] -- the kernel pack PACK (sm86, sm120, sm70, gfx11, gfx10, gfx12; sm86 with CARD=l4 or l40s has Ada's rows) built, linked
# for tests/exact/gpu/test_rows.py and run by it, row by row, no GPU.  OUT: where it is built (build/gpu/rows-PACK)
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
pack=${PACK:-sm86}
out=${OUT:-$top/build/gpu/rows-$pack${CARD:+-$CARD}}
mkdir -p "$out"
export IMAGE_BASE=0x40000000 TRACE_DATA=1
case $pack in
sm86) sh "$top/scripts/gpu/ops.sh" > "$out/build.log" 2>&1 && sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops" >> "$out/build.log" 2>&1 ;;
sm70) sh "$top/scripts/gpu/ops_sm70.sh" > "$out/build.log" 2>&1 && sh "$top/scripts/gpu/trace/link.sh" ops70 "$out/tieops" >> "$out/build.log" 2>&1 ;;
sm120)	# (its launches on the kernels' sm_86 form: CODE)
	export CODE="$top/build/gpu/ops/tieops"
	sh "$top/scripts/gpu/ops.sh" > "$out/build.log" 2>&1 && sh "$top/scripts/gpu/ops_sm120.sh" >> "$out/build.log" 2>&1 &&
		TRACE_SMS=${SMS:-82} sh "$top/scripts/gpu/trace/link120.sh" ops "$out/tieops" >> "$out/build.log" 2>&1 ;;
gfx*)
	o=$top/build/gpu/ops_$pack
	sh "$top/scripts/gpu/ops_$pack.sh" > "$out/build.log" 2>&1 &&
		"${LD:-ld}" -static -nostdlib -z noexecstack -Ttext-segment=$IMAGE_BASE -o "$out/tieops" $(cat "$o/tieops.o-list") \
			"$o-src/00-engine/kernels/sm86/dense/build/nvrm.o" >> "$out/build.log" 2>&1 ;;
*) echo "test_rows.sh: no pack $pack" >&2; exit 2 ;;
esac || { tail -20 "$out/build.log"; exit 1; }
[ -f "$out/synth-ll-g4.gguf" ] || python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only synth-ll-g4.gguf > /dev/null
exec python3 "$top/tests/exact/gpu/test_rows.py" "$out/tieops" "$out/synth-ll-g4.gguf" --pack "$pack" "$@"
