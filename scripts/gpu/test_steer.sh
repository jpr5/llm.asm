#!/bin/sh
# test_steer.sh [NAME..] -- steering on the NVIDIA engine (docs/STEERING.md; gpu/bm/runtime/ops/steer.inc), without a GPU: tieops against
# the tracing NVRM, its launches on the SASS emulator, on aarch64/tests/gen_gguf.py's synth-g2-q4k.gguf with the made-up directions of
# tests/steer/steer_test.py.  Exact mode's logits are those of the CPU engine with the same plan (scripts/gpu/exact_prompts.sh), for each
# place, after prompts of one token, a few, a chunk, a tail, and after generated tokens; several requests in one pass, and a prompt that
# begins like the last one, have the bytes that each has alone; no launch reads or writes outside what was allocated; a plan without
# directions leaves every byte that the GPU gets as it is; a plan that isn't one, or is for another model, is refused, and so is every plan on a GPU without the kernel or that hasn't run it.
#   PACK=sm120   the Blackwell build's launches, on the kernels' sm_86 form
#   PACK=gfx11   the V710's pack, prompts alone, on AMD's emulator; and that a normal start refuses it
#   plain        an engine without the module (STEERING=0), and nothing else: the CPU engine's logits, no code of the module in it, a plan refused
#   NAME         only these of the plans below
# With a list of plans each request has its own file and strength, or none, and the bytes that it has in an engine with that one alone.
#   families MODEL..   the other model families, on tests/exact/gpu/gen_fam_gguf.py's small files, and nothing else (mk/steer-gpu.mk; PART: a folder's name)
# Needs what test_exact_prompts.sh needs, and Go for build/tie.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/steer${PACK:+-$PACK}${PART:+-$PART}; rm -rf "$out"; mkdir -p "$out"
gg=${GGUF_DIR:-$top/build/gguf}; m=$gg/synth-g2-q4k.gguf
cpu=${CPU_ENGINE:-$top/build/asm-llm}; tie=${TIE:-$top/build/tie}
for f in "$cpu" "$tie"; do [ -x "$f" ] || { echo "test_steer.sh: no $f (make inference build/tie)"; exit 1; }; done
[ -f "$m" ] || python3 "$top/aarch64/tests/gen_gguf.py" --out "$gg" > "$out/gguf.log"
export TIE_EXACT=t                      # (rows under test)
if [ "${PACK:-}" = gfx11 ]; then	# AMD's, on its emulator: the same plans, against the CPU engine
	sh "$top/scripts/gpu/g11run.sh" > "$out/g11.log" 2>&1 || { tail -20 "$out/g11.log"; exit 1; }
	DRIVER_OBJ=$top/build/gpu/g11run/emuamd.o sh "$top/scripts/gpu/ops_gfx11.sh" > "$out/ops11.log" 2>&1 || { tail -20 "$out/ops11.log"; exit 1; }
	python3 "$top/tests/steer/gpu_plans.py" "$tie" "$out"
	bad=0
	[ $# -gt 0 ] || set -- all ffn att add one
	for p in "$@"; do
		echo "-- $p"
		STEER_PLAN=$out/$p.plan sh "$top/scripts/gpu/exact_prompts.sh" --cosim "$top/build/gpu/ops_gfx11/tieops" "$cpu" "$m" 1 3 5:4 9 > "$out/$p.txt" 2>&1 || bad=1
		cat "$out/$p.txt"
	done
	[ "$(sed 's/.*logits \([0-9a-f]*\) .*/\1/' "$out"/*.txt | sort -u | wc -l)" -gt 4 ] || { echo "FAIL every plan has the same logits"; bad=1; }
	# the row is for tests until a card has run it: a normal start says so and ends
	cp "$out/all.plan" "$out/plan"; echo 300,301 > "$out/ids"
	if (cd "$out" && env TIE_MAX_SEQ=64 TIE_EXACT=1 TIE_STEER_PLAN=plan "$top/build/gpu/ops_gfx11/tieops-null" "$m" nullids ids 1 > said 2>&1) ||
		! grep -q "ops: --steer: no card of this kind has steered such a model yet" "$out/said"; then echo "FAIL not refused in a normal start"; tail -3 "$out/said"; bad=1; else echo "ok   refused in a normal start"; fi
	[ $bad = 0 ] && echo "test_steer.sh: gfx11 ok"
	exit $bad
fi
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
if [ "${PACK:-}" = sm120 ]; then
	sh "$top/scripts/gpu/ops_sm120.sh" > "$out/ops120.log" 2>&1 || { tail -20 "$out/ops120.log"; exit 1; }
	TRACE_DATA=1 TRACE_SMS=82 sh "$top/scripts/gpu/trace/link120.sh" ops "$out/tieops-trace" > /dev/null
	export CODE="$top/build/gpu/ops/tieops" EMU_LOGITS=${EMU_LOGITS:-256}	# (its Q8_0 heads: 4 rows a CTA, 64 CTAs)
else
	TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
fi
python3 "$top/tests/steer/gpu_plans.py" "$tie" "$out"
bad=0
no() { echo "FAIL $*"; bad=1; }
if [ "${1:-}" = plain ]; then
	[ "${STEERING:-1}" = 0 ] || { echo "test_steer.sh: plain is a test of STEERING=0"; exit 2; }
	sh "$top/scripts/gpu/exact_prompts.sh" --emu "$out/tieops-trace" "$cpu" "$m" 1 3+2 5:4 9 || no "other logits without the module"
	echo 300,301 > "$out/ids"
	if (cd "$out" && env TIE_MAX_SEQ=64 TIE_STEER_PLAN=all.plan ./tieops-trace "$m" ids ids 1 > said 2>&1) || ! grep -q "ops: --steer: this engine was built without steering" "$out/said"; then
		no "a plan isn't refused"; tail -3 "$out/said"; else echo "ok   refused: a plan"; fi
	# (named here: steernone.inc's places, the setting that is read to refuse a file, and a program's question whether a layer is steered)
	left=$(nm "$out/tieops-trace" | awk '$2 !~ /[aA]/ && tolower($3) ~ /steer/ {print $3}' | grep -vE '^(ops_steer(_set|_choice)?|slots_steer(\..*)?|s_steer(bad|set)|steer_(ask|upload|all|at|lone|pass|fill|act|dec)(\..*)?|_start\.steer_no|eval\.steer)$' || true)
	[ -z "$left" ] || no "code of the module is in it: $left"
	[ $bad = 0 ] && echo "test_steer.sh: plain ok"
	exit $bad
fi
fam() {
	[ $1 != qwen4-ud ] || [ -f "$out/$1.gguf" ] || { mkdir -p "$out/lib"; python3 "$top/tests/exact/models_test.py" --lib-dir "$out/lib" --save "$out" --only $1 > /dev/null; }
	[ -f "$out/$1.gguf" ] || python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only "$1.gguf" > /dev/null
}
# the other families: a plan for each place, and a prompt with a generated token
if [ "${1:-}" = families ]; then
	shift
	all=$*; seq -s , 300 71 1000 > "$out/ids"; echo 300,371,442 > "$out/ids3"
	for f in "$@"; do
		fam "$f"; python3 "$top/tests/steer/gpu_plans.py" "$tie" "$out" "$out/$f.gguf"
		c=$cpu places="out ffn att"
		case $f in *q35* | *q3moe*) c=${CPU35:-$top/build/asm-llm-qwen35} ;; qwen4*) c=${CPU35:-$top/build/asm-llm-qwen35} places="out ffn att each first" ;; esac
		for p in $places; do
			[ $p = out ] || [ -f "$out/$f.$p.plan" ] || { echo "-- $f has one layer: not $p"; continue; }
			echo "-- $f, $p"
			set -- "$out/ids3" "$out/ids"; case $f in qwen4*) set -- 3+1 20:16 ;; esac
			EMU_LOGITS=256 STEER_PLAN=$out/$f.$p.plan sh "$top/scripts/gpu/exact_prompts.sh" --emu "$out/tieops-trace" "$c" "$out/$f.gguf" "$@" || no "$f, $p"
		done
	done
	none=0
	for f in "$out"/*.none.plan; do	# (Nemotron-H: the FFN's place, of a layer that is a mixer)
		[ -f "$f" ] || continue
		none=$((none + 1))
		b=${f##*/}; b=${b%.none.plan}
		if (cd "$out" && env TIE_MAX_SEQ=64 TIE_STEER_PLAN="$f" ./tieops-trace "$b.gguf" ids ids3 1 > said 2>&1) || ! grep -q "names a place at a layer of this model that has none" "$out/said"; then no "not refused: a place that a layer doesn't have, $b"; tail -3 "$out/said"; else echo "ok   refused: a place that a layer doesn't have, $b"; fi
	done
	case $all in *synth-n*) [ $none -gt 0 ] || no "no file names a place that a layer doesn't have" ;; esac
	[ $bad = 0 ] && echo "test_steer.sh: families ok"
	exit $bad
fi
[ $# -gt 0 ] || set -- all ffn att add one
for p in "$@"; do
	echo "-- $p"
	STEER_PLAN=$out/$p.plan sh "$top/scripts/gpu/exact_prompts.sh" --emu "$out/tieops-trace" "$cpu" "$m" 1 3+2 5:4 9 > "$out/$p.txt" 2>&1 || no "$p"
	cat "$out/$p.txt"
done
sort "$out"/*.txt | grep -c ": SAME" > "$out/n"
[ "$(sed 's/.*logits \([0-9a-f]*\) .*/\1/' "$out"/all.txt "$out"/ffn.txt 2> /dev/null | sort -u | wc -l)" -ne 1 ] || no "every plan has the same logits"

# a plan without directions: all that the GPU gets is what it gets without one; not so with some
launches() { (cd "$out" && rm -f trace.bin && echo 300,301,302,303,304,305,306,307,308 > ids && env TIE_MAX_SEQ=64 "$@" ./tieops-trace "$m" ids ids 2 > /dev/null 2> said && mv trace.bin "$1.trace") || { cat "$out/said"; exit 1; }; }
launches A=0; for p in none all; do launches TIE_STEER_PLAN=$p.plan; mv "$out/TIE_STEER_PLAN=$p.plan.trace" "$out/$p.trace"; done
cmp "$out/A=0.trace" "$out/none.trace" || no "a plan without directions changes what the GPU is given"
! cmp -s "$out/A=0.trace" "$out/all.trace" || no "a plan changes nothing"

# refused, with a line; and in a normal start as long as no card has run the kernel
refused() { # WHAT LINE VAR=VALUE.. MODEL
	what=$1 line=$2; shift 2; model=$1; shift
	if (cd "$out" && env TIE_MAX_SEQ=64 "$@" ./tieops-trace "$model" ids ids 1 > said 2>&1); then no "not refused: $what"; fi
	grep -q "ops: --steer: $line" "$out/said" && echo "ok   refused: $what" || { no "refused, but not for it: $what"; tail -3 "$out/said"; }
}
[ "$(find "$out" -name 'bad-*.plan' | wc -l)" -ge 22 ] || no "gpu_plans.py made fewer broken plans than there were"
for p in "$out"/bad-*.plan; do
	b=${p##*/bad-}; b=${b%.plan}
	case $b in width*) line="the steering file is for a model of another width" ;; layer*) line="the steering file names a layer" ;; *) line="not a plan" ;; esac
	refused "$b" "$line" "$m" TIE_STEER_PLAN="$p"
done
if [ -z "${PACK:-}" ]; then	# (the Blackwell pack doesn't read this small file's tensors)
	fam synth-ink-g3
	refused "a kind of model that isn't steered" "the GPU engine doesn't steer this kind of model" "$out/synth-ink-g3.gguf" TIE_STEER_PLAN="$out/all.plan" TIE_EXACT=0 TIE_FAST=t
fi

if [ -z "${PACK:-}" ]; then	# (the Blackwell runtime has neither)
	# a GPU whose kernels have none (AMD's), and an NVIDIA one that hasn't run the kernel: a line in a normal start
	sh "$top/scripts/gpu/ops_gfx11.sh" > "$out/ops11.log" 2>&1 || { tail -20 "$out/ops11.log"; exit 1; }
	TRACE_SMS=10 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-other" > /dev/null
	without() { # LINE MODE PROGRAM COMMAND
		if (cd "$out" && env TIE_MAX_SEQ=64 TIE_EXACT=$2 TIE_STEER_PLAN=all.plan "$3" "$m" "$4" ids 1 > said 2>&1); then no "not refused: $1"; fi
		grep -q "ops: --steer: $1" "$out/said" && echo "ok   refused: $1" || { no "not said: $1"; tail -3 "$out/said"; }
	}
	without "no card of this kind has steered such a model yet" 1 "$top/build/gpu/ops_gfx11/tieops-null" nullids
	without "no card of this kind has steered such a model yet" 1 ./tieops-other ids
	export TIE_STEER_PLAN="$out/all.plan" QUIET=1
	python3 "$top/scripts/gpu/test_slots.py" "$out/tieops-trace" "$m" --alone 0:11:3,1:1:3,2:20:2@8 || no "several requests"
	EXACT=t python3 "$top/scripts/gpu/test_prefix.py" "$out/tieops-trace" "$m" "@16:40+2,21/45+2" || no "a prompt that begins like the last one"
	unset TIE_STEER_PLAN
	# a file, a strength or none for each request: the bytes that each has in an engine of its own; and places that others had before
	l=$out/all.plan,$out/ffn.plan,$out/att.plan,$out/add.plan,$out/one.plan
	python3 "$top/scripts/gpu/test_slots.py" "$out/tieops-trace" "$m" --alone --steer "$l" 0:5:4/3,0:4:5/1*0.5,0:3:3/4,1:9:2/0,2:12:3/5*2@8 0:6:3/1,0:6:3/1*0,0:6:3/1*-1 || no "a file for each request"
	TIE_SLOTS=2 python3 "$top/scripts/gpu/test_slots.py" "$out/tieops-trace" "$m" --alone --steer "$l" 0:5:1/1,0:4:6/2,2:7:3/3,4:6:2,6:5:2/1*0.7@4 || no "a file for each request, in another's place"
	# and rows guessed behind a request's own (slots_guess.inc), a wrong one among them: each has its request's file
	TIE_GUESS=2x python3 "$top/scripts/gpu/test_slots.py" "$out/tieops-trace" "$m" --alone --steer "$l" 0:5:7/1,0:4:7/2,1:9:6 || no "a file for each request, with guesses"
	# Qwen3.5, whose state every token changes, and whose fast mode reads a matrix once for all of a pass (fast35n_rows.inc)
	f=synth-q35-27b; fam $f; python3 "$top/tests/steer/gpu_plans.py" "$tie" "$out" "$out/$f.gguf"; l=$out/$f.out.plan,$out/$f.ffn.plan,$out/$f.att.plan
	python3 "$top/scripts/gpu/test_slots.py" "$out/tieops-trace" "$out/$f.gguf" --alone --steer "$l" 0:5:3/1,0:4:3/2*0.5,0:3:2,0:6:2/3 || no "a file for each request, $f"
	TIE_FAST=t TIE_EXACT=0 python3 "$top/scripts/gpu/test_slots.py" "$out/tieops-trace" "$out/$f.gguf" --fast --alone --steer "$l" 0:5:3/1,0:4:3/2*0.5,0:3:2 || no "a file for each request, $f, fast mode"
	# no launch reads or writes outside what was allocated: a file for each request, a request that asks for nothing beside them, both modes
	TRACE_DATA=1 TRACE_GUARD=1 CARD=l4 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-guard" > /dev/null
	python3 "$top/scripts/gpu/test_slots.py" "$out/tieops-guard" "$out/$f.gguf" --bounds --steer "$l" 0:5:3/1,0:4:3/2*0.5,0:3:2,1:6:2/3 || no "inside the allocations, $f"
	l=$out/all.plan,$out/ffn.plan,$out/att.plan,$out/add.plan,$out/one.plan
	for mode in "" --fast; do
		python3 "$top/scripts/gpu/test_slots.py" "$out/tieops-guard" "$m" --bounds $mode --steer "$l" 0:5:4/3,0:4:5/1*0.5,0:3:3/4,1:9:2/0,2:12:3/5*2@8 || no "inside the allocations $mode"
	done
	# fast mode, a model with a running state whose q, k and v are products of their own: the decode graph is recorded again before any
	# prompt was read in a piece, and writes where the first one did (copies.inc ck_alloc; one request: the bytes that it has alone)
	f=synth-nm-v8; fam $f; python3 "$top/tests/steer/gpu_plans.py" "$tie" "$out" "$out/$f.gguf"
	python3 "$top/scripts/gpu/test_slots.py" "$out/tieops-trace" "$out/$f.gguf" --fast --alone --steer "$out/$f.out.plan" 0:1:3 0:1:3/1 > "$out/again" 2>&1 || no "fast mode, a decode graph recorded again"
	cat "$out/again"; [ "$(grep -c "; 4 of 4 the same bytes" "$out/again")" = 2 ] || no "fast mode, a decode graph recorded again: other bytes"
fi
[ $bad = 0 ] && echo "test_steer.sh: ok ($(cat "$out/n") comparisons with the CPU engine)"
exit $bad
