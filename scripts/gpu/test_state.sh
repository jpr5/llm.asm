#!/bin/sh
# test_state.sh [FILE ...] | requests -- the state block and a prompt's ids in the card's memory (ops.sh, docs/GPU-OPS.md
# "The state block in the card's memory"), without a GPU.
#   FILE ...   for each family, in fast and in exact mode, a prompt of 40 tokens and a written one, against a build
#              with both in the computer's memory (STATE_HOST=1), on the SASS emulator. The logits have to be the
#              same bytes; no kernel may read the computer's memory or have an address in a state block there, and
#              none but the argmax may write there or into the block. The files are those of
#              tests/exact/gpu/gen_fam_gguf.py without .gguf, or qwen4-ud; none named: all of them but that one
#   requests   the container's engine on the tracing driver: what the GPU is given after a request that was ended,
#              after several, and with drafts, is what a new engine gives it (gpu/vfio/state_test.py)
# TABLE=1: the reads by kernel. x86-64 Linux; needs nasm, GNU ld, make, python3 with numpy, cc for qwen4-ud.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
if [ "${1:-}" = requests ]; then
	# (always two tokens a pass with drafts: otherwise the clock has a say in how many passes there are)
	DRAFT_ROWS=2 OPS_TEST=-DDRAFT_ROWS=2 sh "$top/scripts/gpu/vfio.sh" nvidia-linux > /dev/null
	for x in 86 70 120; do TRACE_DATA=1 TRACE_SMS=$([ $x = 120 ] && echo 82 || echo 80) sh "$top/scripts/gpu/trace/link.sh" "gpu$x" "$top/build/tie-gpu$x-state"; done
	exec python3 "$top/gpu/vfio/state_test.py" --gpu "$top/build/tie-gpu86-state" --volta "$top/build/tie-gpu70-state" --blackwell "$top/build/tie-gpu120-state"
fi
out=$top/build/gpu/state
mkdir -p "$out/lib"
files=${*:-synth-ll-g4 synth-ll-h64 synth-q35-27b synth-q3moe-f4 synth-q35moe-f4 synth-gptoss synth-gm-g16 synth-gm-a4b synth-mu-g16 synth-nm-g4 synth-nl-g4 synth-ink-gf}
for f in $files; do
	case $f in
	qwen4-ud) python3 "$top/tests/exact/models_test.py" --lib-dir "$out/lib" --save "$out" --only $f ;;
	*) python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only $f.gguf ;;
	esac
done > "$out/gguf.log"
for x in host card; do
	STATE_HOST=$([ $x = card ] || echo 1) sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
	TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-$x" > /dev/null
done
seq -s , 30 5 225 > "$out/ids"
seq -s , 30 5 40 > "$out/ids3"
# one FILE MODE host|card: its folder has the logits and what replay.py says
one() {
	d=$out/$1-$2-$3; rm -rf "$d"; mkdir "$d"
	ids=ids ple=; [ $1 != qwen4-ud ] || { ids=ids3; ple=$out/$1.gguf.ple; [ -f "$ple" ] || ple=; }     # (its context is short, and it takes long)
	mode=TIE_EXACT=t; [ $2 != fast ] || mode=TIE_FAST=t
	(cd "$d" && env $mode TIE_MAX_SEQ=128 ${ple:+TIE_PLE_PATH="$ple"} "$out/tieops-$3" "$out/$1.gguf" ids "$out/$ids" 2 > run.log 2>&1) || return 0
	python3 "$top/scripts/gpu/xemu/replay.py" "$out/tieops-$3" "$d/trace.bin" --stop-at-argmax 2 --head-ctas 16 --host-reads \
		--logits "$d/logits" > "$d/replay.log" 2>&1 || echo "replay.py: status $?" >> "$d/replay.log"
	python3 "$top/scripts/gpu/xemu/replay.py" "$out/tieops-$3" "$d/trace.bin" --names --host-reads --stop-at-argmax 3 > "$d/names" || :
	rm "$d/trace.bin"
}
rc=0
# (Qwen4: the rows of its second file that the CPU stages for a chunk are copied into the card's memory, each once)
own='argmax|^q35_k_vram_copy_128'
loads() { awk -v own="$own" '$1 ~ own && NF > 6 { r += $5 } $1 == "all" { print $5 - r }' "$1"; }
for f in $files; do
	for x in fast exact; do for c in host card; do one $f $x $c & done; done; wait
	for x in fast exact; do
		a=$out/$f-$x-host b=$out/$f-$x-card
		[ -f "$a/replay.log" ] && [ -f "$b/replay.log" ] || { echo "$f, $x: FAILED"; tail -3 "$a/run.log" "$b/run.log"; rc=1; continue; }
		[ -z "${TABLE:-}" ] || cat "$a/replay.log" "$b/replay.log"
		bad=
		for l in logits.1 logits; do [ -s "$a/$l" ] && cmp -s "$a/$l" "$b/$l" || bad="$bad other logits;"; done
		grep -q "writes into\|status" "$a/replay.log" "$b/replay.log" && bad="$bad $(grep -h "writes into\|status\|Error" "$a/replay.log" "$b/replay.log" | head -3)"
		r0=$(loads "$a/replay.log") r1=$(loads "$b/replay.log")
		[ "${r0:-0}" -gt 0 ] && [ "${r1:-1}" -eq 0 ] || bad="$bad reads of the computer's memory: ${r0:-none counted}, with the block on the card ${r1:-none counted};"
		n0=$(grep -Ev "$own" "$a/names" | grep -c "the state block" || :) n1=$(grep -c "the state block" "$b/names" || :)
		[ "$n0" -gt 0 ] && [ "$n1" -eq 0 ] || bad="$bad launches with an address in a block in the computer's memory: $n0, with the block on the card $n1;"
		[ -z "$bad" ] || { echo "$f, $x: FAILED:$bad"; rc=1; continue; }
		echo "$f, $x: the same logits; reads of the computer's memory: $r0, with the block on the card 0"
	done
done
[ $rc = 0 ] && echo "test_state: ok"
exit $rc
