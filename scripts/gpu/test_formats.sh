#!/bin/sh
# test_formats.sh [--amd PACK] [WORD] -- files whose matrices are in types that no kernel reads, or in mixtures, on the op runtime's sm86
# rows, without a GPU: the small models of tests/exact/gpu/gen_fam_gguf.py with other tensor types (retype.py), each line of
# formats.tsv one of them.  Exact mode: every logit compared has the CPU engine's bytes (scripts/gpu/exact_prompts.sh --emu).
# Fast mode: as close to them as tests/exact/gpu/fast_prompts.py asks.  WORD: the lines with it alone.
# formats.tsv's columns: name | base file (qwen4-*: tests/exact/models_test.py's) | types (retype.py's rules) | modes (exact, fast) | engine (q: build/asm-llm-qwen35)
# --amd gfx11 (gfx10, gfx12, several): that AMD pack's rows on the wave32 emulator, for the lines of the families that it has: qwen3 in both
# modes, llama and phi3 in fast mode (exact mode's RoPE on pairs, or on a part of a head, has no row there).
# PACK=sm120: the Blackwell build's rows.
# (Rows under test count: TIE_EXACT=t, TIE_FAST=t.)  JOBS: lines side by side (default 4).  x86-64 Linux; needs nasm, GNU ld, make, python3 with numpy, and both CPU engines.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/formats
if [ "${1:-}" = --amd ]; then                # (several, with blanks: one after the other)
	case $2 in *" "*) for g in $2; do sh "$0" --amd "$g" "${3:-}" || exit 1; done; exit ;; esac
	export PACK=$2; shift 2
fi
[ -z "${PACK:-}" ] || out=$out-$PACK
if [ "${1:-}" != _one ]; then
	q=asm-llm-qwen35; case ${PACK:-} in gfx*) q= ;; esac
	for e in asm-llm $q; do [ -x "$top/build/$e" ] || { echo "test_formats: no build/$e (make inference; MODEL_ARCH=qwen35)"; exit 1; }; done
	mkdir -p "$out"
	if [ "${PACK:-}" = sm120 ]; then
		for s in ops ops_sm120; do sh "$top/scripts/gpu/$s.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }; done
		TRACE_DATA=1 TRACE_SMS=82 sh "$top/scripts/gpu/trace/link120.sh" ops "$out/tieops-trace" > /dev/null
	elif [ -n "${PACK:-}" ]; then
		sh "$top/scripts/gpu/g11run.sh" > /dev/null
		sh "$top/scripts/gpu/ops_$PACK.sh" "$top/build/gpu/g11run/emuamd.o" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
	else
		sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
		TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
	fi
	for n in 1 3 5 9 20; do seq -s , 300 29 $((300 + 29 * (n - 1))) > "$out/ids$n"; done
	fam=.; case ${PACK:-} in gfx*) fam='^(ll|q3|phi3)-' ;; esac
	awk -v fam="$fam" -v word="${1:-.}" '!/^#/ && $0 ~ fam && $0 ~ word' "$top/tests/exact/gpu/formats.tsv" > "$out/lines"
	cut -f1 "$out/lines" > "$out/names"
	[ -s "$out/names" ] || { echo "test_formats: no line with ${1:-}"; exit 2; }
	for b in $(cut -f2 "$out/lines" | sort -u); do
		case $b in
		synth-g4-*) python3 "$top/aarch64/tests/gen_gguf.py" --out "$out/qwen3"; cp "$out/qwen3/$b.gguf" "$out/" ;;
		qwen4-*) mkdir -p "$out/lib"; python3 "$top/tests/exact/models_test.py" --lib-dir "$out/lib" --save "$out" --only "$b" ;;    # (and its table of n-gram rows)
		*) python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only "$b.gguf" ;;
		esac
	done > "$out/gguf.log"
	rc=0
	xargs -P "${JOBS:-4}" -I% sh "$0" _one % < "$out/names" || rc=1
	[ $rc = 0 ] && echo "test_formats: $(wc -l < "$out/names" | tr -d ' ') files, each as the CPU engine reads it"
	exit $rc
fi
l=$(awk -F '\t' -v n="$2" '$1 == n' "$top/tests/exact/gpu/formats.tsv")
f() { printf '%s\n' "$l" | cut -f"$1"; }
d=$out/$2; rm -rf "$d"; mkdir "$d"
cpu=$top/build/asm-llm; [ "$(f 5)" != q ] || cpu=$cpu-qwen35
# shellcheck disable=SC2046
python3 "$top/tests/exact/gpu/retype.py" "$out/$(f 2).gguf" "$d/m.gguf" $(f 3) > "$d/retype.log" 2>&1 || { echo "FAIL $2: $(tail -1 "$d/retype.log")"; exit 1; }
# (a generated token reads other rows than a prompt's in the dense families alone: docs/EXACT.md)
steps=1; [ "$(f 5)" != q ] || steps=
[ ! -f "$out/$(f 2).gguf.ple" ] || cp "$out/$(f 2).gguf.ple" "$d/m.gguf.ple"
rc=0
[ "${PACK:-}" != sm120 ] || export CODE="$top/build/gpu/ops/tieops"
for mode in $(f 4); do
	case ${PACK:-}$mode in sm120*) k="--code $CODE" ;; *) k= ;; esac
	case ${PACK:-}$mode in
	gfx*exact)
		case $2 in ll-* | phi3-*) continue ;; esac
		c=--cosim; [ "$PACK" = gfx11 ] || c=--cosim-$PACK
		EMU_GROUPS=300 EMU_LOGITS=256 TIE_MAX_SEQ=64 sh "$top/scripts/gpu/exact_prompts.sh" "$c" "$top/build/gpu/ops_$PACK/tieops" "$cpu" "$d/m.gguf" "$out/ids1" "$out/ids3" "$out/ids5:4" "$out/ids9" "$out/ids20" > "$d/exact.log" 2>&1 || rc=1 ;;
	gfx*fast) TIE_MAX_SEQ=64 python3 "$top/tests/exact/gpu/fast_prompts.py" --cosim "$PACK" "$top/build/gpu/ops_$PACK/tieops" "$cpu" "$d/m.gguf" "$out/ids1" "$out/ids3" "$out/ids20" --kl 0.001 > "$d/fast.log" 2>&1 || rc=1 ;;
	*exact) TIE_EXACT=t STEPS_REF=$steps EMU_LOGITS=256 TIE_MAX_SEQ=64 sh "$top/scripts/gpu/exact_prompts.sh" --emu "$out/tieops-trace" "$cpu" "$d/m.gguf" "$out/ids1" "$out/ids3+1" "$out/ids9" "$out/ids20" > "$d/exact.log" 2>&1 || rc=1 ;;
	*fast) TIE_MAX_SEQ=64 python3 "$top/tests/exact/gpu/fast_prompts.py" $k "$out/tieops-trace" "$cpu" "$d/m.gguf" "$out/ids3+1" "$out/ids20" --kl 0.001 > "$d/fast.log" 2>&1 || rc=1 ;;
	esac
	if [ $rc = 0 ]; then echo "ok   $2, $mode"; else echo "FAIL $2, $mode"; tail -4 "$d/$mode.log"; break; fi
done
exit $rc
