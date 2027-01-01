#!/bin/sh
# test_narrow.sh [test_narrow.py's OPTIONS] -- the ops with a state on the kernel pack PACK (sm86; sm120), built, linked with guards and run by
# tests/exact/gpu/test_narrow.py, no GPU.  OUT: where it is built (build/gpu/narrow-PACK); needs build/asm-llm and build/asm-llm-qwen35
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
pack=${PACK:-sm86}
out=${OUT:-$top/build/gpu/narrow-$pack}
mkdir -p "$out"
export TRACE_DATA=1 TRACE_GUARD=1
code=
sh "$top/scripts/gpu/ops.sh" > "$out/build.log" 2>&1 || { tail -20 "$out/build.log"; exit 1; }
case $pack in
sm86) sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops" >> "$out/build.log" 2>&1 ;;
sm120)	# (its launches on the kernels' sm_86 form)
	code=$top/build/gpu/ops/tieops
	sh "$top/scripts/gpu/ops_sm120.sh" >> "$out/build.log" 2>&1 &&
		TRACE_SMS=${SMS:-82} sh "$top/scripts/gpu/trace/link120.sh" ops "$out/tieops" >> "$out/build.log" 2>&1 ;;
*) echo "test_narrow.sh: no pack $pack" >&2; exit 2 ;;
esac || { tail -20 "$out/build.log"; exit 1; }
exec python3 "$top/tests/exact/gpu/test_narrow.py" "$out/tieops" ${code:+--code "$code"} "$@"
