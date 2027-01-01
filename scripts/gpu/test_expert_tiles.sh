#!/bin/sh
# test_expert_tiles.sh [CARD ...] -- a prompt's chunk of 512 tokens takes tiles, not a GEMV a token: on an A10G, an L4
# and an L40S (a10g l4 l40s: those alone), in exact and in fast mode, for each family with experts.
# The first row of the pack's table that fits serves a call, so a new row that stands too far
# up can take every number of tokens from the ones below it, with the right answer, slowly.
# No launch runs here: tieops linked against the tracing NVRM writes them down, and
# replay.py --names lists the kernels with their grids. A GEMV of 16 or more
# tokens is an error, and so is a chunk without tiles (a matrix of a few rows and the float router
# have GEMVs alone: those pass). Files: tests/exact/gpu/gen_fam_gguf.py's.
# A model that a card has not run yet starts there with its rows under test (docs/GPU-OPS.md) or
# not at all; that is said, and each file has to start on one card. FILES="synth-..": those alone. No GPU.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/expert-tiles
files=${FILES:-synth-q3moe-f4 synth-q35moe-f4 qwen4-ud synth-gptoss synth-gptoss-e synth-gptoss-q8 synth-gm-a4b synth-nl-g4 synth-nl-g5 synth-ink-g3}
mkdir -p "$out/lib"
for f in $files; do
	case $f in
	qwen4-ud) python3 "$top/tests/exact/models_test.py" --lib-dir "$out/lib" --save "$out" --only $f ;;
	*) python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only $f.gguf ;;
	esac
done > "$out/gguf.log"
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
seq -s , 30 541 > "$out/ids"                  # (512 of them, inside the smallest vocabulary: 1,018 tokens)
seq -s , 30 2 108 > "$out/ids40"
rc=0 ran= cards=${*:-a10g l4 l40s}
for c in $cards; do
	case $c in a10g | l4 | l40s) ;; *) echo "usage: test_expert_tiles.sh [a10g | l4 | l40s ...]" >&2; exit 2 ;; esac
	CARD=$c TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-$c" > /dev/null
	for f in $files; do
		for x in 1 0; do
			what="$f, $c, $([ $x = 1 ] && echo exact || echo fast)"
			d=$out/$f-$c-$x; rm -rf "$d"; mkdir "$d"
			ids=$out/ids ple=
			[ $f != qwen4-ud ] || { ids=$out/ids40; ple=$out/$f.gguf.ple; [ -f "$ple" ] || ple=; }      # (its context is short)
			run() { (cd "$d" && env "$@" TIE_MAX_SEQ=1024 ${ple:+TIE_PLE_PATH="$ple"} "$out/tieops-$c" "$out/$f.gguf" ids "$ids" 1 > run.log 2>&1); }
			if ! run TIE_EXACT=$x; then
				# not a model for that card yet: its rows under test then
				if [ $x = 1 ]; then set -- TIE_EXACT=t; else set -- TIE_FAST=t; fi
				what="$what, under test"
				if ! run "$1"; then
					if grep -q "no pack row\|no card has run\|not run on this GPU" "$d/run.log"; then echo "$what: does not start"
					else echo "$what: FAILED"; tail -3 "$d/run.log"; rc=1; fi
					rm -r "$d"; continue
				fi
			fi
			python3 "$top/scripts/gpu/xemu/replay.py" "$out/tieops-$c" "$d/trace.bin" --names > "$d/names"
			ran="$ran $f"
			awk -v what="$what" '
				$1 ~ /^(q35_|ma_)?k_(x_)?(gr_|ge_|gv_|mv_|gemv_|matvec_|moe_gate_up|moe_down_q[45]k)/ && $1 !~ /_f32_/ && $2 >= 4 && ($3 >= 16 || $4 >= 16) { bad[$1 " " $2 "x" $3 "x" $4]++; nb++ }
				$1 ~ /_(gs|gd|gl|gm|gt|gw|mm|cvg)_|gemm|grouped/ { tiles++ }
				END {
					for (k in bad) print what ": " bad[k] " times a GEMV for a chunk: " k
					print what ": " tiles + 0 " launches of tiles, " nb + 0 " of GEMVs a token"
					exit nb > 0 || !tiles
				}' "$d/names" || rc=1
			[ -n "${KEEP:-}" ] || rm -r "$d"
		done
	done
done
for f in $files; do case "$ran " in *" $f "*) ;; *) echo "$f: started on no card"; rc=1 ;; esac; done
[ $rc = 0 ] && echo "test_expert_tiles: every chunk takes tiles"
exit $rc
