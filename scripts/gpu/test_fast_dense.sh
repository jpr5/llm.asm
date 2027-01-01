#!/bin/sh
# test_fast_dense.sh [FAMILY ...] -- fast mode's logits for the dense families, from the op runtime's sm86 rows on the
# SASS emulator, and from the CPU engine's --fast, against the model without any 8-bit rounding (tests/exact/gpu/fast_prompts.py: how far they may be). No GPU.
# Small generated files with the tensor types of the real ones:
#   qwen3    synth-g4-mix.gguf (a Q4_K_M file's types: Q4_K, Q6_K attn_v and ffn_down)
#   llama    synth-ll-g4.gguf (Llama 3.1's: Q4_K_M, rope_freqs), synth-ll-q8.gguf (the same in Q8_0) and
#            synth-ll-h64.gguf (3.2 1B's heads of 64 values)
#   mistral  synth-ll-g4u.gguf (Llama's layers with an output matrix of its own)
#   qwen2    synth-q2-g4.gguf (Q4_K_M, biases) and synth-q2-h64.gguf (Qwen2.5-0.5B's Q8_0 file, heads of 64)
#   phi3     synth-phi3-g4.gguf (Q5_K attn_qkv, Q6_K ffn_down)
#   granite  synth-gr-g4.gguf
# Prompts: 3 tokens and a generated one (the GEMVs), 40 (the GEMMs), 140 (two of their tiles of 64 x 128) and 140 in
# chunks of 72, a second chunk past the first's keys. (The phi3 file has 1,024 tokens.)  And for synth-ll-g4 16 prompts of 40 and a
# generated token each, whose average shows a rounding that is a little too coarse (JOBS at once, default 4).
# CARD=l4 or l40s: as that card (default: an A10G); its choice of tiles goes by the number of SMs.
# PACK=sm120: the Blackwell build's launches (SMS=82: on a GPU of so many SMs), with the rows under test.
# PACK=sm90: Hopper's build, launches and kernels both (SMS=132).
# PACK=sm70: the V100's, with the families that it takes (Q4_K and Q6_K files with heads of 128 values), a file all in Q6_K
# among them.
# CPU_ENGINE=FILE: the CPU engine (default build/asm-llm, make inference); GGUF_DIR: where gen_gguf.py's files are
# (default build/gguf, written if missing). Needs nasm, GNU ld, python3 with numpy, cc.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/fdense
gg=${GGUF_DIR:-$top/build/gguf}
cpu=${CPU_ENGINE:-$top/build/asm-llm}
[ -x "$cpu" ] || { echo "test_fast_dense: no CPU engine at $cpu (make inference)"; exit 1; }
mkdir -p "$out"
if [ "${PACK:-}" = sm90 ]; then
	sh "$top/scripts/gpu/ops_sm90.sh" > "$out/ops90.log" 2>&1 || { tail -20 "$out/ops90.log"; exit 1; }
	TRACE_DATA=1 TRACE_SMS=${SMS:-132} sh "$top/scripts/gpu/trace/link120.sh" ops90 "$out/tieops-trace" > /dev/null
	export XEMU_ARCH=sm90 XEMU_SCHED=sm120
elif [ "${PACK:-}" = sm120 ]; then              # on the kernels' sm_86 form
	sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
	sh "$top/scripts/gpu/ops_sm120.sh" > "$out/ops120.log" 2>&1 || { tail -20 "$out/ops120.log"; exit 1; }
	TRACE_DATA=1 TRACE_SMS=${SMS:-82} sh "$top/scripts/gpu/trace/link120.sh" ops "$out/tieops-trace" > /dev/null
	CODE=$top/build/gpu/ops/tieops
elif [ "${PACK:-}" = sm70 ]; then
	sh "$top/scripts/gpu/ops_sm70.sh" > "$out/ops70.log" 2>&1 || { tail -20 "$out/ops70.log"; exit 1; }
	TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops70 "$out/tieops-trace" > /dev/null
	export XEMU_ARCH=sm70
else
	sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
	TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
fi
for n in 3 40 140; do seq -s , 300 5 $((300 + 5 * (n - 1))) > "$out/ids$n"; done
python3 - "$out" > "$out/many" <<'E'
import sys
for i in range(16):
    with open("%s/m%d" % (sys.argv[1], i), "w") as f:
        f.write(",".join(str(300 + (7919 * (40 * i + k) + 1013) % 3700) for k in range(40)))
    print("%s/m%d+1" % (sys.argv[1], i))
E
rc=0
all="qwen3 llama mistral qwen2 phi3 granite"; [ "${PACK:-}" != sm70 ] || all="qwen3 llama mistral"
for f in ${*:-$all}; do
	case ${PACK:-}$f in
	sm70qwen3) files="synth-g4-mix synth-g3-q6k" ;;
	sm70llama) files=synth-ll-g4 ;;
	sm70mistral) files=synth-ll-g4u ;;
	sm70*) echo "test_fast_dense: a V100's pack takes qwen3, llama and mistral, not $f" >&2; exit 2 ;;
	*qwen3) files=synth-g4-mix ;;
	*llama) files="synth-ll-g4 synth-ll-q8 synth-ll-h64" ;;
	*mistral) files=synth-ll-g4u ;;
	*qwen2) files="synth-q2-g4 synth-q2-h64" ;;
	*phi3) files=synth-phi3-g4 ;;
	*granite) files=synth-gr-g4 ;;
	*) echo "test_fast_dense: qwen3, llama, mistral, qwen2, phi3 or granite, not $f" >&2; exit 2 ;;
	esac
	for m in $files; do
		d=$out
		if [ $f = qwen3 ]; then
			d=$gg; [ -f "$d/$m.gguf" ] || python3 "$top/aarch64/tests/gen_gguf.py" --out "$d" > "$out/gguf.log"
		else
			python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only $m.gguf > /dev/null
		fi
		python3 "$top/tests/exact/gpu/fast_prompts.py" "$out/tieops-trace" "$cpu" "$d/$m.gguf" --kl 1e-3 ${CODE:+--code "$CODE"} \
			"$out/ids3+1" "$out/ids40" "$out/ids140" "$out/ids140:72" || rc=1
		[ $m != synth-ll-g4 ] || python3 "$top/tests/exact/gpu/fast_prompts.py" "$out/tieops-trace" "$cpu" "$d/$m.gguf" --kl 1e-3 ${CODE:+--code "$CODE"} \
			--mean 1.25 --at-once "${JOBS:-4}" $(cat "$out/many") || rc=1
	done
done
[ $rc = 0 ] && echo "test_fast_dense: fast mode close to the unrounded model"
exit $rc
