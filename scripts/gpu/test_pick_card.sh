#!/bin/sh
# test_pick_card.sh -- which of a host's GPUs an engine takes where it may open several (gpu/bm/linux/pick_card.inc, test_pick_card.py), without a
# GPU: the container's tie-gpu on the tracing driver.  Needs scripts/gpu/vfio.sh nvidia-linux first (BUILT=1: it's there); x86-64 Linux, nasm, GNU ld, python3 with numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd); cd "$top"
o=$top/build/gpu/pick-card; rm -rf "$o"; mkdir -p "$o/dev"
[ -n "${BUILT:-}" ] || sh scripts/gpu/vfio.sh nvidia-linux > "$o/vfio.log" 2>&1 || { tail -20 "$o/vfio.log"; exit 1; }
python3 aarch64/tests/gen_gguf.py --out "$o/gg" > "$o/gg.log"
prog() { # OUT MIB-GPU-1-HAS-MORE nasm's options
	out=$1 step=$2; shift 2
	nasm -f elf64 -DPC_DEV="'$o/dev/nvidia'" "$@" -Ibuild/gpu/ops-src/00-engine/kernels/sm86/dense/ -Igpu/bm/ gpu/bm/linux/family.asm -o "$o/family.o"
	FAMILY_OBJ=$o/family.o TRACE_FB_MB=20000 TRACE_FB_STEP=$step TRACE_SMS=80 sh scripts/gpu/trace/link.sh gpu86 "$o/$out" > /dev/null
}
prog engine 2000
prog no-lock 2000 -DPC_PLANT_LOCK
TRACE_DEAD=1 prog dead 2000
prog early 2000 -DPC_PLANT_EARLY
python3 scripts/gpu/test_pick_card.py "$o/engine" "$o/no-lock" "$o/dead" "$o/early" "$o/gg/synth-g4-turns.gguf" "$o/dev"
