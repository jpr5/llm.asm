#!/bin/sh
# test_fast_lists.sh [q4 | q4idx | ends] -- fast mode's logits for a small file of Qwen3.5-35B-A3B's shapes (synth-q35moe-f6.gguf), from the op
# runtime's kernels on the SASS emulator, against the CPU engine's exact ones (tests/exact/gpu/fast_prompts.py), after 600
# equal tokens in one chunk.  The same few experts get them all, more than the 512 that one list of an expert's
# tokens holds (gpu/bm/kernels/sm86/moe_args.inc mg6_proj).  Then Qwen3.6-35B-A3B's shapes (synth-q36moe-f4.gguf) after
# 400 different tokens, and Qwen3-30B-A3B's (synth-q3moe-f4.gguf) after both.
# q4idx: for a small file of Qwen4-35B-A3B's shapes whose indexer keeps 16 cells, past the 19 positions where it keeps
# every one: a chunk that crosses them, generated tokens that do, chunks of 8, a longer one; and not the logits of the
# same file with every cell kept.  CASES: others.  And in a context that isn't a multiple of four (prog.asm size_context).
# PACK=sm120: the Blackwell build's launches (SMS=82).
# And a file with 12 value heads, no power of two, in its delta rule.
# q4: a small file of Qwen4-35B-A3B's shapes and types with every cell kept, as a Blackwell build's launches (PACK=sm120, on a
# GPU of SMS=82 SMs): a prompt of 150 tokens takes moe_fast.inc's kernels and read120_rows.inc's, and so do its generated ones.
# ends: for synth-q35-27b.gguf, chunks that neither begin nor end at a sixteen of positions: the prompt attention takes the
# whole sixteens and another kernel the rows around them (qwen35_args.inc q_flash_ends), on an L4 and on an A10G.
# Needs python3 with numpy, and build/asm-llm-qwen35 (CPU_ENGINE=FILE: another).  No GPU.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
fam=${1:-q35moe}
out=$top/build/gpu/fprompts-$fam
cpu=${CPU_ENGINE:-$top/build/asm-llm-qwen35}
[ -x "$cpu" ] || { echo "test_fast_lists: no CPU engine at $cpu (make inference MODEL_ARCH=qwen35)"; exit 1; }
mkdir -p "$out"
case $fam in
q35moe)
	python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only synth-q35moe-f6.gguf > "$out/gguf.log"
	python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only synth-q36moe-f4.gguf >> "$out/gguf.log"
	python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only synth-q3moe-f4.gguf >> "$out/gguf.log"
	python3 "$top/scripts/gpu/longer.py" 2048 "$out"/synth-q35moe-f6.gguf "$out"/synth-q36moe-f4.gguf "$out"/synth-q3moe-f4.gguf ;;
ends) python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only synth-q35-27b.gguf > "$out/gguf.log" ;;
q4 | q4idx) python3 - "$top" "$out" $fam <<'P'
import os, sys
sys.path.insert(0, os.path.join(sys.argv[1], "tests/exact"))
import models_test as M
for name, top, more in (("q4", 512, {}),) if sys.argv[3] == "q4" else (("q4idx", 16, {}), ("every-cell", 64, {}), ("q4hv", 64, dict(hk=4, hv=12))):
    blob, table = M.qwen4(shape=dict(dim=512, heads=16, kv_heads=2, head_dim=256, rot=64, per=2, top_k=top, ih=4, **more), table=M.IQ4NL, ffn_gate_exps=M.IQ4XS,
                          ffn_up_exps=M.IQ4XS, ffn_down_exps=M.Q4K, attn_qkv_gate=M.Q5K, hc_attn_up=M.Q6K, hc_ffn_up=M.Q6K, ple_key=M.BF16T,
                          ple_value=M.BF16T, token_embd=M.Q5K, output=M.Q6K)
    for end, b in ((".gguf", blob), (".gguf.ple", table)):
        with open(os.path.join(sys.argv[2], name + end), "wb") as f:
            f.write(b)
P
	;;
*) echo "usage: test_fast_lists.sh [q4 | q4idx | ends]" >&2; exit 2 ;;
esac
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
if [ "$fam" = q4 ]; then
	sh "$top/scripts/gpu/ops_sm120.sh" > "$out/ops120.log" 2>&1 || { tail -20 "$out/ops120.log"; exit 1; }
	TRACE_DATA=1 TRACE_SMS=${SMS:-82} sh "$top/scripts/gpu/trace/link120.sh" ops "$out/tieops-trace" > /dev/null
	for n in 3 40 150 300; do seq 0 $((n - 1)) | awk '{ printf "%s%d", (NR > 1 ? "," : ""), ($1 * 7919 + 1013) % 150000 + 300 }' > "$out/ids$n"; done
	c=; for k in ${CASES:-3+1 40 150+1}; do c="$c $out/ids$k"; done
	TIE_MAX_SEQ=512 exec python3 "$top/tests/exact/gpu/fast_prompts.py" --jobs "${JOBS:-4}" --code "$top/build/gpu/ops/tieops" --tol 0.02 --kl 1e-3 "$out/tieops-trace" "$cpu" "$out/q4.gguf" $c
fi
code=
if [ "$fam/${PACK:-}" = q4idx/sm120 ]; then		# the Blackwell build's launches, its kernels in their sm_86 form
	sh "$top/scripts/gpu/ops_sm120.sh" > "$out/ops120.log" 2>&1 || { tail -20 "$out/ops120.log"; exit 1; }
	TRACE_DATA=1 TRACE_SMS=${SMS:-82} sh "$top/scripts/gpu/trace/link120.sh" ops "$out/tieops-trace" > /dev/null
	code="--code $top/build/gpu/ops/tieops"
else
	CARD=l4 TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
fi
check() { python3 "$top/tests/exact/gpu/fast_prompts.py" --jobs "${JOBS:-4}" $code "$out/tieops-trace" "$cpu" "$@"; }
if [ "$fam" = q4idx ]; then
	python3 -c "print(','.join(str((i * 7919 + 1013) % 150000 + 300) for i in range(18)))" > "$out/odd"
	c=
	for k in ${CASES:-20 17+4 24:8+2 40}; do
		n=${k%%[:+]*}
		python3 -c "import sys; print(','.join(str((i * 7919 + 1013) % 150000 + 300) for i in range(int(sys.argv[1]))))" "$n" > "$out/ids$n"
		c="$c $out/ids$k"
	done
	TIE_MAX_SEQ=64 check --not "$out/every-cell.gguf" "$out/q4idx.gguf" $c
	TIE_MAX_SEQ=43 check "$out/q4idx.gguf" "$out/odd+4"
	TIE_MAX_SEQ=64 check "$out/q4hv.gguf" "$out/odd+1"
elif [ "$fam" = ends ]; then
	for n in 150 90 40; do seq 0 $((n - 1)) | awk '{ printf "%s%d", (NR > 1 ? "," : ""), 30 + 27 * $1 % 1070 }' > "$out/ids$n"; done
	check "$out/synth-q35-27b.gguf" "$out/ids150:75" "$out/ids40"
	CARD=a10g TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
	check "$out/synth-q35-27b.gguf" "$out/ids90:37"
else
	seq 600 | awk '{ printf "%s77", (NR > 1 ? "," : "") }' > "$out/ids"
	TIE_MAX_SEQ=2048 check "$out/synth-q35moe-f6.gguf" "$out/ids:2048"
	seq 400 | awk '{ printf "%s%d", (NR > 1 ? "," : ""), $1 * 37 % 250 + 3 }' > "$out/ids36"
	TIE_MAX_SEQ=2048 check "$out/synth-q36moe-f4.gguf" "$out/ids36"
	TIE_MAX_SEQ=2048 check "$out/synth-q3moe-f4.gguf" "$out/ids:2048" "$out/ids36"
fi
