#!/bin/sh
# test_exact_prompts.sh -- exact mode's prompt logits from the op runtime's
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
# CPU_ENGINE: the CPU engine (default build/asm-llm, make inference);
# GGUF_DIR: where gen_gguf.py's files are (default build/gguf, written if
# missing). x86-64 Linux (the traced tieops is an x86-64 program); needs
# nasm, GNU ld, make, python3 with numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/xprompts
cpu=${CPU_ENGINE:-$top/build/asm-llm}
gg=${GGUF_DIR:-$top/build/gguf}
mkdir -p "$out"
[ -x "$cpu" ] || { echo "test_exact_prompts: no CPU engine at $cpu (make inference)"; exit 1; }
[ -f "$gg/synth-g4-mix.gguf" ] || python3 "$top/aarch64/tests/gen_gguf.py" --out "$gg" > "$out/gguf.log"
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
sh "$top/scripts/gpu/exact_prompts.sh" --emu "$out/tieops-trace" "$cpu" "$gg/synth-g4-mix.gguf" 1 3 5:4 9 &&
	echo "test_exact_prompts: exact prompt logits as the CPU's"
