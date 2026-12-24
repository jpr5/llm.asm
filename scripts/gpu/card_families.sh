#!/bin/sh
# card_families.sh DIR [MODEL.gguf ...] -- on an NVIDIA GPU box, after a change to the loader or the graph programs: does
# every family still load, and are its exact logits the CPU engine's?  First small generated files of every family (written
# to DIR, minutes), then each MODEL given (Qwen4: a link to its table beside it, MODEL.gguf.ple).
#   needs: build/asm-llm (make inference), build/asm-llm-qwen35 (make inference MODEL_ARCH=qwen35), nasm, GNU ld, make,
#   cc, python3 with numpy.  Each file: its prompts through scripts/gpu/exact_prompts.sh, "SAME" or "DIFF" a line.
# TIE_EXACT=t: rows that no card has run yet, too.  Exit 1 if a file did not load or a prompt differed.
set -eu
cd "$(dirname "$0")/../.."
[ $# -ge 1 ] || { echo "usage: card_families.sh DIR [MODEL.gguf ...]" >&2; exit 2; }
d=$1; shift
export TIE_EXACT="${TIE_EXACT:-t}"
mkdir -p "$d"
sh scripts/gpu/ops.sh > "$d/ops.log" 2>&1 || { tail -5 "$d/ops.log"; exit 1; }
python3 tests/exact/gpu/gen_fam_gguf.py --out "$d" > /dev/null
python3 tests/exact/models_test.py --lib-dir "$d/lib" --save "$d" --only qwen4-ud > /dev/null
[ -f build/gguf/synth-g4-mix.gguf ] || python3 aarch64/tests/gen_gguf.py --out build/gguf > /dev/null
for n in 1 3 20; do seq -s , 30 37 $((30 + 37 * (n - 1))) > "$d/ids$n"; done
seq -s , 100 40 24060 > "$d/ids600"
rc=0
run() { # MODEL CASE...
	m=$1; shift
	case $(python3 -c "import sys
b = open(sys.argv[1], 'rb').read(1 << 26); i = b.find(b'general.architecture') + 24; print(b[i + 8:i + 8 + b[i]].decode())" "$m") in
	qwen35* | qwen3moe | qwen4exp) cpu=build/asm-llm-qwen35 ;;
	*) cpu=build/asm-llm ;;
	esac
	echo "== ${m##*/}"
	sh scripts/gpu/exact_prompts.sh build/gpu/ops/tieops "$cpu" "$m" "$@" || rc=1
}
for m in build/gguf/synth-g4-mix.gguf "$d"/synth-*.gguf "$d/qwen4-ud.gguf"; do run "$m" "$d/ids1" "$d/ids3" "$d/ids20"; done
for m in "$@"; do run "$m" "$d/ids3" "$d/ids600"; done
[ $rc = 0 ] && echo "card_families: every file loaded, the logits are the CPU's"
exit $rc
