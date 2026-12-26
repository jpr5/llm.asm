#!/bin/sh
# test_slots.sh [CASE..] -- several requests in one pass of the model (gpu/bm/runtime/ops/slots.inc), without a GPU: tieops
# against the tracing NVRM, its launches on the SASS emulator, on aarch64/tests/gen_gguf.py's synth-g4-mix.gguf (a Q4_K_M
# file's types).  In exact mode each request's logits are the bytes it has alone and the contract's; and a tieops built
# with -DSL_PLANT, which reads a prompt's rows for several generated tokens, is found out.  scripts/gpu/test_slots.py has the rest.
# SLOTS_DIR: a folder with synth-g4-mix.gguf (else it is made).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/slots; mkdir -p "$out"
gg=${SLOTS_DIR:-$out/gguf}
[ -f "$gg/synth-g4-mix.gguf" ] || python3 "$top/aarch64/tests/gen_gguf.py" --out "$gg" > "$out/gguf.log"
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
# (the planted one: prog.asm again, linked in the other's place, which then comes back)
o=$top/build/gpu/ops; s=$top/build/gpu/ops-src; k=$s/00-engine/kernels/sm86
nasm -Werror -f elf64 -DOPS_DRAFT -DOPS_SLOTS -DSTATE_VRAM -DSL_PLANT -I"$o/" -I"$top/gpu/bm/runtime/ops/" -I"$top/gpu/bm/kernels/sm86/" \
	-I"$k/dense/" -I"$k/qwen35-moe/" -I"$s/shared/" -o "$out/prog-plant.o" "$top/gpu/bm/runtime/ops/prog.asm"
mv "$o/prog.o" "$out/prog-kept.o"
trap 'mv "$out/prog-kept.o" "$o/prog.o"' EXIT
cp "$out/prog-plant.o" "$o/prog.o"
TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-plant" > /dev/null
python3 "$top/scripts/gpu/test_slots.py" "$out/tieops-trace" "$gg/synth-g4-mix.gguf" --planted "$out/tieops-plant" "$@"
