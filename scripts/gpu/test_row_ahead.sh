#!/bin/sh
# test_row_ahead.sh [FILE ...] -- a written token on an L4, whose kernels load the experts' rows whole before they compute
# (docs/GPU-OPS.md "A row in one piece"), without a GPU: a prompt of 40 tokens and three written ones in fast and in
# exact mode on the SASS emulator, as on an L4, against a build without those loads (XGE_AHEAD=0). The logits have to be the
# same bytes, and the kernels with the loads have to be among the launches of the one build only; an A10G's launches
# have none. The files are those of tests/exact/gpu/gen_fam_gguf.py without .gguf.
# x86-64 Linux; needs nasm, GNU ld, make, python3 with numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/row-ahead
mkdir -p "$out"
files=${*:-synth-q3moe-f4 synth-q35moe-f4 synth-nl-g4 synth-nm-g4}
for f in $files; do python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only $f.gguf; done > "$out/gguf.log"
for x in without with; do
	NASMENV=$([ $x = with ] || echo -DXGE_AHEAD=0) sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
	CARD=l4 TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-$x" > /dev/null
done
TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-a10g" > /dev/null
seq -s , 30 5 225 > "$out/ids"
one() { # FILE MODE BUILD
	d=$out/$1-$2-$3; rm -rf "$d"; mkdir "$d"
	mode=TIE_EXACT=t; [ $2 != fast ] || mode=TIE_FAST=t
	(cd "$d" && env $mode TIE_MAX_SEQ=128 "$out/tieops-$3" "$out/$1.gguf" ids "$out/ids" 4 > run.log 2>&1) || return 0
	[ $3 = a10g ] || python3 "$top/scripts/gpu/xemu/replay.py" "$out/tieops-$3" "$d/trace.bin" --stop-at-argmax 3 --head-ctas 16 \
		--logits "$d/logits" > "$d/replay.log" 2>&1 || echo "replay.py: status $?" >> "$d/replay.log"
	python3 "$top/scripts/gpu/xemu/replay.py" "$out/tieops-$3" "$d/trace.bin" --names --stop-at-argmax 3 > "$d/names" || :
	rm "$d/trace.bin"
}
rc=0
for f in $files; do
	for x in fast exact; do for c in without with a10g; do one $f $x $c & done; done; wait
	for x in fast exact; do
		a=$out/$f-$x-without b=$out/$f-$x-with
		bad=
		for l in logits.1 logits.2 logits; do [ -s "$a/$l" ] && cmp -s "$a/$l" "$b/$l" || bad="$bad other $l;"; done
		n() { grep -c "k_moe_gate_up_dp4a_a\|k_moe_down_q6k_a" "$1/names" || :; }
		n0=$(n "$a") n1=$(n "$b") n2=$(n "$out/$f-$x-a10g")
		case $f-$x in *moe-f4-fast) [ "$n1" -gt 0 ] || bad="$bad no kernel with the loads;" ;; esac
		[ "$n0" = 0 ] && [ "$n2" = 0 ] || bad="$bad the loads without being asked for ($n0, $n2);"
		if [ -n "$bad" ]; then echo "FAIL $f, $x:$bad"; tail -3 "$a/run.log" "$b/replay.log"; rc=1
		else echo "PASS $f, $x: the same logits, $n1 launches of upstream's kernels with the loads"; fi
	done
done
exit $rc
