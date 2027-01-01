#!/bin/sh
# fuzz_slots.sh [SECONDS] [OPTIONS of fuzz_slots.py] -- several requests in one pass of the model, at random (scripts/gpu/fuzz_slots.py), without a
# GPU: tieops against the tracing NVRM, its launches on the SASS emulator.  First two with a mistake, which has to be found: one that was once there (-DSL_PLANT_PAIR:
# a prompt read beside others got wrong rows where the model has Q6_K matrices beside Q4_K ones), and one where a prompt goes on from what was left in
# another place (-DPFX_PLANT=7); then the real one for
# SECONDS (600).  JOBS=N cases at a time (the CPUs); SLOTS_DIR: a folder with the models (else they're made)
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
sec=${1:-600}; [ $# = 0 ] || shift
out=$top/build/gpu/slots; mkdir -p "$out"
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
o=$top/build/gpu/ops; s=$top/build/gpu/ops-src; k=$s/00-engine/kernels/sm86
mv "$o/prog.o" "$out/prog-kept.o"
trap 'mv "$out/prog-kept.o" "$o/prog.o"' EXIT
plant() { # NAME FLAG
	nasm -Werror -f elf64 -DOPS_DRAFT -DOPS_SLOTS -DSTATE_VRAM "$2" -I"$o/" -I"$top/gpu/bm/runtime/ops/" -I"$top/gpu/bm/kernels/sm86/" \
		-I"$k/dense/" -I"$k/qwen35-moe/" -I"$s/shared/" -I"$top/shared/" -o "$o/prog.o" "$top/gpu/bm/runtime/ops/prog.asm"
	TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-$1" > /dev/null
}
plant pair -DSL_PLANT_PAIR
plant place -DPFX_PLANT=7
mv "$out/prog-kept.o" "$o/prog.o"
trap - EXIT
f() { python3 "$top/scripts/gpu/fuzz_slots.py" "$@" --jobs "${JOBS:-$(nproc)}"; }
gg=${SLOTS_DIR:-$out/gguf}
f "$out/tieops-pair" "$gg" --planted --seconds 1800 --only synth-g4-turns
f "$out/tieops-place" "$gg" --planted --seconds 1800 --only synth-g4-turns --first 8
f "$out/tieops-trace" "$gg" --seconds "$sec" "$@"
