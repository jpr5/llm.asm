#!/bin/sh
# test_exact_prompts.sh [q35 | phi3 | q3moe | q35moe] -- exact mode's prompt logits from the op runtime's
# sm86 rows equal the CPU engine's, without a GPU: tieops (scripts/gpu/ops.sh)
# linked against the tracing NVRM with TRACE_DATA=1, each prompt's launches
# replayed on the SASS emulator (scripts/gpu/exact_prompts.sh --emu), on
# aarch64/tests/gen_gguf.py's synth-g4-mix.gguf (a Q4_K_M file's types: Q4_K,
# Q6_K attn_v / ffn_down, a tied Q6_K head), for the prompts the runtime
# treats apart:
#   1    a one-token call (the CPU engines read it with their prompt rows: a
#        layer's Q6_K matrices as the Q8_0 rows widened at load)
#   3    a few tokens (B < 8: the GEMVs on the prompt rows)
#   5:4  a one-token tail after a chunk of 4
#   9    a chunk with the GEMMs (B >= 8)
# q35: tests/exact/gpu/gen_fam_gguf.py's synth-q35-g4.gguf instead (the types
# of Unsloth's Qwen3.5-4B Q4_K_M: Q5_K qkv and ssm_out, Q8_0 alpha and beta),
# with a decode step after the three tokens. Its LM head's CTAs are 4 rows,
# not 8: the first 256 logits.
# phi3: synth-phi3-g4.gguf (Phi-4-mini's types: Q5_K attn_qkv, Q6_K ffn_down),
# with a decode step: the CPU engines keep a phi3 file's Q6_K matrices as Q8_0
# rows alone, so a generated token reads those too.
# q3moe: synth-q3moe-g4.gguf (Qwen3-30B-A3B's types: experts, Q4_K and Q6_K
# down rows): one token, a decode step, a one-token tail and, from 16 tokens
# on, the GEMMs by expert.
# q35moe: synth-q35moe-g4.gguf (Qwen3.5-35B-A3B's types: Q8_0 projections and a
# shared expert, Q5_K and Q6_K down rows), the same prompts.
# CPU_ENGINE: the CPU engine (default build/asm-llm, make inference; q35, q3moe, q35moe:
# build/asm-llm-qwen35, make inference MODEL_ARCH=qwen35);
# GGUF_DIR: where gen_gguf.py's files are (default build/gguf, written if
# missing). x86-64 Linux (the traced tieops is an x86-64 program); needs
# nasm, GNU ld, make, python3 with numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/xprompts
gg=${GGUF_DIR:-$top/build/gguf}
case ${1:-} in
q35)
	out=$out-q35; cpu=${CPU_ENGINE:-$top/build/asm-llm-qwen35}
	model=$out/synth-q35-g4.gguf; cases="1 3+1 5:4 9"; export EMU_LOGITS=256 ;;
q3moe)
	out=$out-q3moe; cpu=${CPU_ENGINE:-$top/build/asm-llm-qwen35}
	model=$out/synth-q3moe-g4.gguf; cases="1 3+1 5:4 20"; export TIE_EXACT=${TIE_EXACT:-t} ;;
q35moe)
	out=$out-q35moe; cpu=${CPU_ENGINE:-$top/build/asm-llm-qwen35}
	model=$out/synth-q35moe-g4.gguf; cases="1 3+1 5:4 20"; export TIE_EXACT=${TIE_EXACT:-t} ;;
phi3)
	out=$out-phi3; cpu=${CPU_ENGINE:-$top/build/asm-llm}
	model=$out/synth-phi3-g4.gguf; cases="$out/ids3+1 $out/ids9" ;;
*)
	cpu=${CPU_ENGINE:-$top/build/asm-llm}
	model=$gg/synth-g4-mix.gguf; cases="1 3 5:4 9" ;;
esac
mkdir -p "$out"
[ -x "$cpu" ] || { echo "test_exact_prompts: no CPU engine at $cpu (make inference)"; exit 1; }
if [ -n "${1:-}" ]; then
	python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only "${model##*/}" > "$out/gguf.log"
elif [ ! -f "$model" ]; then
	python3 "$top/aarch64/tests/gen_gguf.py" --out "$gg" > "$out/gguf.log"
fi
# (that file's 1,024 tokens: ids of its own)
[ "${1:-}" != phi3 ] || for n in 3 9; do seq -s , 300 71 $((300 + 71 * (n - 1))) > "$out/ids$n"; done
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
sh "$top/scripts/gpu/exact_prompts.sh" --emu "$out/tieops-trace" "$cpu" "$model" $cases &&
	echo "test_exact_prompts: exact prompt logits as the CPU's"
