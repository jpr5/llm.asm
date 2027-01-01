#!/bin/bash
# bbatch.sh -- batched decode on one arm64 machine: this engine's --batch B
# against llama.cpp's llama-batched-bench at the same batch sizes, same GGUF
# file, same prompt length and number of generated tokens.
#
#   WORK=, MODEL=, ENGINE=   as in run.sh (ENGINE: the fast build)
#   BATCHES=     "B ..." (default "1 2 4 8 16")
#   THREADS=     "T ..." (default "15 16")
#   NGEN=        tokens generated per sequence (default 64)
#   ROUNDS=      runs per point, the median is reported (default 3)
set -uo pipefail
: "${WORK:=/var/tmp/load}" "${BATCHES:=1 2 4 8 16}" "${THREADS:=15 16}" "${NGEN:=64}" "${ROUNDS:=3}"
: "${MODEL:?}" "${ENGINE:?}"
SRC=$(cd "$(dirname "$0")/../.." && pwd)
. "$SRC/scripts/quality/defaults.sh"
RIGS="$SRC/scripts/baremetal"
. "$RIGS/rig.sh"
own_dir "$WORK"
OUT=$WORK/out; mkdir -p "$OUT"
R=$OUT/results.md
md() { echo "$*" >> "$R"; }
PROMPT="Explain how a CPU cache works in 3 concise sentences."

dnf install -y gcc-c++ cmake git python3 > /dev/null 2>&1
python3 "$SRC/scripts/bench/best.py" build --work "$WORK" --also llama-batched-bench > "$OUT/llama-build.log" 2>&1     # (every build that may be its fastest here)
LLAMA_TAG=$(awk -F'\t' '$1 == "llama.cpp" { print $2 }' "$SRC/scripts/bench/pins.tsv")
ls "$WORK"/llama/*"@$LLAMA_TAG"/bin/llama-batched-bench > /dev/null || { echo "llama.cpp wasn't built: $OUT/llama-build.log" >&2; exit 1; }

# prompt length as the engine sees it (chat template), for llama.cpp's -npp
NPP=$("$ENGINE" -m "$MODEL" -p "$PROMPT" -n 1 --print-tokens 2>&1 >/dev/null | grep PROMPT_TOKENS | cut -d: -f2 | tr ',' '\n' | wc -l)

med() { sort -g | awk '{a[NR]=$1} END { print a[int((NR + 1) / 2)] }'; }
ours() { # T B -> decode tok/s, all sequences together
	local T=$1 B=$2 i
	for i in $(seq 1 "$ROUNDS"); do
		if [ "$B" = 1 ]; then
			"$ENGINE" -m "$MODEL" -p "$PROMPT" -n "$NGEN" -t "$T" -c 512 2>&1 >/dev/null |
				sed -n 's/.*decode : .*(\([0-9.]*\) tok\/s.*/\1/p'
		else
			"$ENGINE" -m "$MODEL" -p "$PROMPT" -n "$NGEN" -t "$T" -c 512 --batch "$B" 2>&1 >/dev/null |
				sed -n 's/.*batch .*(\([0-9.]*\) tok\/s.*/\1/p'
		fi
	done | med
}
llama() { # T ROUND -> one line per B and way to run it: "B S_TG"
	local b fa
	for b in "$WORK"/llama/*"@$LLAMA_TAG"; do for fa in off on; do
		"$b/bin/llama-batched-bench" -m "$MODEL" -c 4096 -b 2048 -ub 512 -fa $fa -npp "$NPP" -ntg "$NGEN" -npl "$(echo $BATCHES | tr ' ' ',')" -t "$1" 2>/dev/null |
			awk -F'|' '/^\|[ ]*[0-9]/ { gsub(/ /, ""); print $4, $9 }' > "$OUT/llama-t$1-$(basename "$b")-fa$fa-r$2.txt"
	done; done
}
best() { # T B -> llama.cpp's fastest way: the largest of the medians
	local b fa
	for b in "$WORK"/llama/*"@$LLAMA_TAG"; do for fa in off on; do
		cat "$OUT/llama-t$1-$(basename "$b")-fa$fa"-r*.txt | awk -v b="$2" '$1 == b { print $2 }' | med
	done; done | sort -g | tail -n 1
}

md "# Batched decode against llama.cpp"
md ""
md "- machine: $(uname -m), $(nproc) CPUs ${META:-}"
md "- model: $(basename "$MODEL"); prompt $NPP tokens, $NGEN generated per sequence; median of $ROUNDS runs"
md "- this engine: fast build, --batch B (B = 1: the ordinary single-sequence path); llama.cpp $LLAMA_TAG llama-batched-bench, S_TG column (generation throughput of all sequences), the fastest of its builds with flash attention off and on"
md ""
for T in $THREADS; do
	for i in $(seq 1 "$ROUNDS"); do llama "$T" "$i"; done
done
md "| threads | B | this engine, tok/s | llama.cpp, tok/s | ratio |"
md "|---:|---:|---:|---:|---:|"
for T in $THREADS; do
	for B in $BATCHES; do
		o=$(ours "$T" "$B")
		l=$(best "$T" "$B")
		x=$(awk -v o="$o" -v l="$l" 'BEGIN { if (l > 0) printf "%.2f", o / l; else print "-" }')
		md "| $T | $B | $o | $l | $x |"
		echo "T=$T B=$B ours=$o llama=$l x=$x"
	done
done
md ""
md "llama.cpp's runs: llama-t*-BUILD-fa*-r*.txt"
