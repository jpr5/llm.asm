#!/bin/sh
# test_fast_lists.sh -- fast mode's logits for a small file of Qwen3.5-35B-A3B's shapes (synth-q35moe-f6.gguf), from the op
# runtime's kernels on the SASS emulator, against the CPU engine's exact ones (tests/exact/gpu/fast_prompts.py), after 600
# equal tokens in one chunk.  The same few experts get them all, more than the 512 that one list of an expert's
# tokens holds (gpu/bm/kernels/sm86/moe_args.inc mg6_proj).  Then Qwen3.6-35B-A3B's shapes (synth-q36moe-f4.gguf) after
# 400 different tokens.  Needs python3 with numpy, and build/asm-llm-qwen35
# (CPU_ENGINE=FILE: another).  No GPU.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/fprompts-q35moe
cpu=${CPU_ENGINE:-$top/build/asm-llm-qwen35}
[ -x "$cpu" ] || { echo "test_fast_lists: no CPU engine at $cpu (make inference MODEL_ARCH=qwen35)"; exit 1; }
mkdir -p "$out"
python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only synth-q35moe-f6.gguf > "$out/gguf.log"
python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only synth-q36moe-f4.gguf >> "$out/gguf.log"
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
CARD=l4 TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
seq 600 | awk '{ printf "%s77", (NR > 1 ? "," : "") }' > "$out/ids"
TIE_MAX_SEQ=2048 python3 "$top/tests/exact/gpu/fast_prompts.py" --jobs "${JOBS:-4}" "$out/tieops-trace" "$cpu" "$out/synth-q35moe-f6.gguf" "$out/ids:2048"
seq 400 | awk '{ printf "%s%d", (NR > 1 ? "," : ""), $1 * 37 % 250 + 3 }' > "$out/ids36"
TIE_MAX_SEQ=2048 python3 "$top/tests/exact/gpu/fast_prompts.py" --jobs "${JOBS:-4}" "$out/tieops-trace" "$cpu" "$out/synth-q36moe-f4.gguf" "$out/ids36"
