#!/bin/sh
# test_tails.sh -- prompts whose last chunk is one token (512 k + 1 tokens,
# or any chunk size), Qwen3 and Qwen3.5, as on a GA10x and as on an Ada GPU,
# without a GPU: test_tails.py on tieops (scripts/gpu/ops.sh) linked against
# the tracing NVRM. GGUF_DIR: as test_exact_prompts.sh. x86-64 Linux; needs
# nasm, GNU ld, make, python3 with numpy (the synthetic models).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/tails
gg=${GGUF_DIR:-$top/build/gguf}
mkdir -p "$out"
[ -f "$gg/synth-g4-mix.gguf" ] && [ -f "$gg/synth-q3-q4km.gguf" ] ||
	python3 "$top/aarch64/tests/gen_gguf.py" --out "$gg" > "$out/gguf.log"
python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only synth-q35-g4.gguf > "$out/fam.log"
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
exec python3 "$top/scripts/gpu/test_tails.py" "$out" "$gg/synth-g4-mix.gguf" "$gg/synth-q3-q4km.gguf" \
	"$out/synth-q35-g4.gguf"
