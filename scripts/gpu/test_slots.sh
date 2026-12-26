#!/bin/sh
# test_slots.sh [CASE..] -- several requests in one pass of the model (gpu/bm/runtime/ops/slots.inc), without a GPU: tieops
# against the tracing NVRM, its launches on the SASS emulator, on aarch64/tests/gen_gguf.py's synth-g4-turns.gguf (a Q4_K_M
# file's types, layer after layer).  In exact mode each request's logits are the bytes it has alone and the contract's; and a tieops built
# with -DSL_PLANT, which reads a prompt's rows for several generated tokens, is found out.  scripts/gpu/test_slots.py has the rest.
# SLOTS_DIR: a folder with synth-g4-turns.gguf (else it is made).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/slots; mkdir -p "$out"
gg=${SLOTS_DIR:-$out/gguf}
[ -f "$gg/synth-g4-turns.gguf" ] || python3 "$top/aarch64/tests/gen_gguf.py" --out "$gg" > "$out/gguf.log"
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
# (the planted one: prog.asm again, linked in the other's place, which then comes back)
o=$top/build/gpu/ops; s=$top/build/gpu/ops-src; k=$s/00-engine/kernels/sm86
prog() {
	nasm -Werror -f elf64 -DOPS_DRAFT -DOPS_SLOTS -DSTATE_VRAM "$1" -I"$o/" -I"$top/gpu/bm/runtime/ops/" -I"$top/gpu/bm/kernels/sm86/" \
		-I"$k/dense/" -I"$k/qwen35-moe/" -I"$s/shared/" -o "$2" "$top/gpu/bm/runtime/ops/prog.asm"
}
prog -DSL_PLANT "$out/prog-plant.o"
# (what sl_step refuses: slots_fits.asm in the place of tieops' main)
prog -DSL_FITS "$out/prog-fits.o"
nasm -Werror -f elf64 -I"$top/gpu/bm/runtime/ops/" -o "$out/fits.o" "$top/scripts/gpu/slots_fits.asm"
d=$k/dense/build
ld -static -nostdlib -z noexecstack -z muldefs -o "$out/slots-fits" "$out/fits.o" "$o/linux_main.o" "$out/prog-fits.o" "$o/graph.o" "$o/qmd3.o" \
	"$o/ops_pack.o" "$o/tok.o" "$o/programs.o" "$d/kernels_sm86.o" "$o/q35_kernels.o" "$o/ma_kernels.o" "$o/ma_moe.o" "$d/gguf_loader.o" \
	"$d/tokenizer_gguf.o" "$d/pretok.o" "$d/math.o" "$d/tokenizer.o" "$d/nvrm.o" "$d/syscalls.o"
python3 "$top/scripts/gpu/test_slots.py" --fits "$out/slots-fits"
mv "$o/prog.o" "$out/prog-kept.o"
trap 'mv "$out/prog-kept.o" "$o/prog.o"' EXIT
cp "$out/prog-plant.o" "$o/prog.o"
TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-plant" > /dev/null
python3 "$top/scripts/gpu/test_slots.py" "$out/tieops-trace" "$gg/synth-g4-turns.gguf" --planted "$out/tieops-plant" "$@"
