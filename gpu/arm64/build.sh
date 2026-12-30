#!/bin/sh
# gpu/arm64/build.sh -- build tie-nv, TIE's engine for NVIDIA GPUs on ARM64
# Linux (the first machine: a DGX Spark).  Needs as, ld and python3; on another
# machine TOOL names a cross toolchain (TOOL=aarch64-linux-gnu-).  Output:
# build/arm64/tie-nv.  SYS names the file with sys_call (a test's in its place).
#
#   gpu/spark   the client of NVIDIA's kernel driver, start and printing
#   gpu/arm64   recorder, encoder, the pack's functions, the runner's part here
#   gpu/metal   the program runner and the GGUF reader, shared with Metal (elf.py)
#   aarch64     the CPU engine's RoPE tables and tokenizer
set -eu
cd "$(dirname "$0")/../.."
B=${BUILD_DIR:-build/arm64}
T=${TOOL:-}
mkdir -p "$B/src"
python3 gpu/arm64/gen.py --unpack "$B/src"
python3 gpu/arm64/elf.py "$B/src" gpu/metal/prog.s gpu/metal/gguf.s gpu/metal/util.s gpu/metal/cpuglue.s gpu/metal/metal.inc gpu/metal/ropes.inc
OBJS=
one() { # NAME FILE FLAGS...
    o=$B/$1.o
    f=$2
    shift 2
    "${T}as" "$@" -o "$o" "$f"
    OBJS="$OBJS $o"
}
one sys "${SYS:-gpu/spark/sys.s}" -I gpu/spark
for f in say start nvrm sm120; do one $f gpu/spark/$f.s -I gpu/spark; done
one cards gpu/arm64/cards.s -I gpu/spark -I gpu/arm64
for f in libc main; do one $f gpu/arm64/$f.s -I gpu/spark -I "$B/src"; done
one chips "$B/src/chips.s"
for f in rows120 pack moe nemo gemma q4 fast rec enc; do one $f gpu/arm64/$f.s -I gpu/arm64; done
for f in prog gguf util; do one $f "$B/src/$f.s" --defsym NVOPS=1 -I "$B/src" -I gpu/arm64; done
one cpuglue "$B/src/cpuglue.s" -I aarch64 -I shared
for f in gguf tokenizer pretok arch math; do one cpu_$f aarch64/$f.s -march=armv8.2-a+dotprod -I aarch64 -I shared; done
"${T}ld" -o "$B/tie-nv" $OBJS
echo "$B/tie-nv"
