#!/bin/sh
# test_fast_prompts.sh [q35 | mamba | nmoe | ink | long | long35] -- fast mode's logits for gpt-oss's shapes, from the op
# runtime's kernels on the SASS emulator, against the CPU engine's exact ones.
# Fast mode is allowed to differ: every case has to stay within KL 1e-3 of them,
# and its top token has to be the CPU's or one the CPU scores less than 0.1 below
# it. (Half-precision rounding of the attention alone gives about 1e-4 on these
# files, at random, and moves single logits by 0.05.) No GPU.
#   synth-gptoss.gguf      3 tokens and a generated one; 20, past the window of 5
#                          300 and one, whose attention shares the positions out (gptoss_args.inc HF_SPLIT_MIN)
#   synth-gptoss-q8.gguf   (one layer, Q8_0 experts) the same 3 and 1; 40, more
#                          than the few-token rows take; 130, for Blackwell's own
#                          programs (moe_fast_args.inc FX_ROWS)
# synth-gptoss-e.gguf is no measure of fast mode: its experts' scales span the
# whole range of the format, so a last-bit change of an input picks other tokens.
# mamba: synth-nm-g4.gguf and synth-gh-g4.gguf (Nemotron 3 Nano 4B's and Granite
# 4.0-H's shapes); nmoe: synth-nl-g4.gguf and synth-nl-g5.gguf (Nemotron 3.5
# Lightning's and Nemotron 3 Nano 30B-A3B's): 3 tokens and a generated one; 20; 40.
# q35: synth-q35-g4.gguf (Qwen3.5-4B's types; build/asm-llm-qwen35).  With PACK=sm120 the three also have 150 tokens and a generated one,
# for Blackwell's own programs (read120_rows.inc, moe_fast.inc, gemv120.inc): a chunk's last row goes to the head by itself there.  Granite 4.0-H and
# Nemotron 3 Nano 30B-A3B have no rows in that build.
# ink: synth-ink-gf.gguf (Inkling 2 Mini's shape; every token takes every expert, so that a rounding
# picks no other one): the same 3 and 1; 20; 40.
# long: the dense families' (heads of 128 and 64, with and without biases, groups of 1 to 4): 1,030 tokens and a
# generated one, whose attention shares the positions out (heads_args.inc p_hl; TIE_FAST=t takes it from 256 on).
# long35: the same for Qwen3.5's gated heads of 256 (six query heads a KV head: Qwen3.8-27B's; build/asm-llm-qwen35).
# long also without TIE_FAST, across the position from which on they are taken.
# PACK=sm120: the Blackwell build's launches (SMS=82: on a GPU of so many SMs).
# PACK=sm90: Hopper's build, launches and kernels both (SMS=132).
# FAST=0: without the rows under test. CARD=l4 or l40s: as that card (default: an A10G).
# synth-nm-f4.gguf (mamba): 300 tokens as on an L4, whose tiles of 128 rows by 128 tokens are split between the SMs.
# Needs python3 with numpy, and build/asm-llm (CPU_ENGINE=FILE: another).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
fam=${1:-gptoss}
case $fam in
gptoss) models="synth-gptoss synth-gptoss-q8" ;;
mamba) models="synth-nm-g4"; [ "${PACK:-}" = sm120 ] || models="$models synth-gh-g4"; [ -n "${PACK:-}" ] || models="$models synth-nm-f4" ;;
nmoe) models="synth-nl-g4"; [ "${PACK:-}" = sm120 ] || models="$models synth-nl-g5" ;;
ink) models="synth-ink-gf" ;;
q35) models="synth-q35-g4"; CPU_ENGINE=${CPU_ENGINE:-$top/build/asm-llm-qwen35} ;;
long35) models="synth-q35-27b"; CPU_ENGINE=${CPU_ENGINE:-$top/build/asm-llm-qwen35} ;;
long) models="synth-ll-g4 synth-q2-g4 synth-ll-h64 synth-q2-h64 synth-gr-h64 synth-gr-g4" ;;
*) echo "usage: test_fast_prompts.sh [q35 | mamba | nmoe | ink | long | long35]" >&2; exit 2 ;;
esac
models=${MODELS:-$models}                # (MODELS="synth-..": those alone)
out=$top/build/gpu/fprompts-$fam
cpu=${CPU_ENGINE:-$top/build/asm-llm}
[ -x "$cpu" ] || { echo "test_fast_prompts: no CPU engine at $cpu (make inference)"; exit 1; }
mkdir -p "$out"
for m in $models; do
	python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only $m.gguf
done > "$out/gguf.log"
# (long: files for 2,048 positions, not 512)
case $fam in long*) for m in $models; do
	python3 "$top/scripts/gpu/longer.py" 2048 "$out/$m.gguf"
done ;; esac
[ "${PACK:-}" = sm90 ] || sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
if [ "${PACK:-}" = sm90 ]; then
	sh "$top/scripts/gpu/ops_sm90.sh" > "$out/ops90.log" 2>&1 || { tail -20 "$out/ops90.log"; exit 1; }
	TRACE_DATA=1 TRACE_SMS=${SMS:-132} sh "$top/scripts/gpu/trace/link120.sh" ops90 "$out/tieops-trace" > /dev/null
	export XEMU_ARCH=sm90 XEMU_SCHED=sm120
elif [ "${PACK:-}" = sm120 ]; then              # the Blackwell build's launches, on the kernels' sm_86 form
	sh "$top/scripts/gpu/ops_sm120.sh" > "$out/ops120.log" 2>&1 || { tail -20 "$out/ops120.log"; exit 1; }
	TRACE_DATA=1 TRACE_SMS=${SMS:-82} sh "$top/scripts/gpu/trace/link120.sh" ops "$out/tieops-trace" > /dev/null
	export CODE="$top/build/gpu/ops/tieops"
else
	TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
	CARD=l4 TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-l4" > /dev/null
fi

# one MODEL TOKENS DECODE_STEPS
one() {
	d=$out/$1-$2; rm -rf "$d"; mkdir "$d"
	# enough of the head for the 256 logits compared: a Q6_K one (Granite's) does a row a CTA
	h=64; case $1.$fam in synth-gh* | *.long*) h=256 ;; esac
	e=$out/tieops-trace; [ $1 != synth-nm-f4 ] || e=$out/tieops-l4
	v=1070; case $1 in synth-ink*) v=980 ;; esac        # (the ids within the file's vocabulary)
	s=$(seq 0 $(($2 - 1)) | awk -v v=$v '{ printf "%s%d", (NR > 1 ? "," : ""), 30 + 27 * $1 % v }'); echo "$s" > "$d/ids"
	(cd "$d" && TIE_FAST=${FAST:-t} TIE_MAX_SEQ=${SEQ:-1024} "$e" "$out/$1.gguf" ids ids $(($3 + 1)) > run.log 2>&1) || { tail -5 "$d/run.log"; return 1; }
	python3 "$top/scripts/gpu/xemu/replay.py" "$e" "$d/trace.bin" --jobs "${JOBS:-4}" --stop-at-argmax $(($3 + 1)) \
		-v --head-ctas $h ${CODE:+--code "$CODE"} --logits "$d/gpu" > "$d/replay.log" 2>&1 || { tail -5 "$d/replay.log"; return 1; }
	case $fam.${FAST:-t} in long*.t) false ;; esac || grep -q k_h_attn_l "$d/replay.log" || { echo "$1: k_h_attn_l wasn't taken"; return 1; }
	case $1.$fam.${FAST:-t} in synth-??-g4.long.t | *.long35.t) false ;; esac || grep -q k_h_attn_q "$d/replay.log" || { echo "$1: k_h_attn_q wasn't taken"; return 1; }
	k=0
	while [ $k -le "$3" ]; do
		g=$d/gpu; [ $k -eq "$3" ] || g=$d/gpu.$((k + 1))
		"$cpu" -m "$out/$1.gguf" -c 2048 --tokens "$s" -n 1 --exact --dump-logits "$d/cpu" > "$d/cpu.log" 2>&1 || { tail -5 "$d/cpu.log"; return 1; }
		python3 - "$d/cpu" "$g" "$1, $2 tokens, generated $k" <<'P' || return 1
import sys
import numpy as np
c, g = (np.fromfile(f, np.float32)[:256].astype(float) for f in sys.argv[1:3])    # (the head's first CTAs)
lp = lambda z: z - z.max() - np.log(np.exp(z - z.max()).sum())
kl = float((np.exp(lp(c)) * (lp(c) - lp(g))).sum())
below = c.max() - c[g.argmax()]
ok = kl < 1e-3 and below < 0.1
print("%s: KL %.1e, furthest logit %.2g off, %s: %s" % (
    sys.argv[3], kl, abs(c - g).max(), "another top token, %.2g below" % below if below else "the same top token", "ok" if ok else "TOO FAR"))
sys.exit(not ok)
P
		s=$s,0; k=$((k + 1))                # (the tracing NVRM reads token 0 back)
	done
	rm -r "$d"
}
rc=0
for m in $models; do
	case $fam in long*)
		[ $m = synth-gr-g4 ] || SEQ=2048 one $m 1030 1 || rc=1
		# as it ships: the kernels change in the middle of an answer
		[ $m != synth-gr-g4 ] || (FAST=0; one $m 510 3) || rc=1
		continue ;; esac
	[ $m != synth-nm-f4 ] || { one $m 300 0 || rc=1; continue; }
	one $m 3 1 || rc=1
	[ $m = synth-gptoss-q8 ] || one $m 20 0 || rc=1
	[ $m = synth-gptoss ] || one $m 40 0 || rc=1
	case ${PACK:-}.$fam in sm120.q35 | sm120.mamba | sm120.nmoe) one $m 150 1 || rc=1 ;; esac
	case $m in synth-gptoss) one $m 300 1 || rc=1 ;; synth-gptoss-q8) one $m 130 0 || rc=1 ;; esac
done
[ $rc = 0 ] && echo "test_fast_prompts: fast mode's logits close to the CPU's"
exit $rc
