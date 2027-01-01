#!/bin/sh
# gpu/arm64/build.sh -- build tie-nv, TIE's engine for NVIDIA GPUs on ARM64
# Linux (the first machine: a DGX Spark).  Needs as, ld and python3; on another
# machine TOOL names a cross toolchain (TOOL=aarch64-linux-gnu-).  Output:
# build/arm64/tie-nv.  SYS names the file with sys_call (a test's in its place).
# VA_BASE: where the GPU's addresses begin, VA_GAP=1: a hole behind each buffer, NO_TRIAL=1: no prompt is recorded at the start, all for a test.
#
#   gpu/spark   the client of NVIDIA's kernel driver, start and printing
#   gpu/arm64   recorder, encoder, the pack's functions, the runner's part here
#   gpu/metal   the program runner, the GGUF reader, the worker behind the Go server, shared with Metal (elf.py)
#   aarch64     the CPU engine's RoPE tables, tokenizer, grammars, sampler and plan of what is kept of a prompt
set -eu
cd "$(dirname "$0")/../.."
top=.; MODULES_OF=gpu; . scripts/modules.sh             # (STRUCTURED=0: without that module)
SYMS=$(for d in $MODULE_DEFS; do printf ' --defsym %s' "${d#-D}"; done)
B=${BUILD_DIR:-build/arm64}
T=${TOOL:-}
mkdir -p "$B/src"
python3 gpu/arm64/gen.py --unpack "$B/src"
python3 gpu/arm64/elf.py "$B/src" gpu/metal/prog.s gpu/metal/gguf.s gpu/metal/util.s gpu/metal/cpuglue.s gpu/metal/metal.inc gpu/metal/ropes.inc gpu/metal/longrope.inc \
    gpu/metal/worker.s gpu/metal/args.s gpu/metal/args.inc gpu/metal/draft.s aarch64/modules_a64.inc
mkdir -p "$B/src/cpu"                                   # (where worker.s has them on a Mac)
cp shared/limits.inc shared/keep_rules.inc "$B/src/cpu/"
OBJS=
one() { # NAME FILE FLAGS...
    o=$B/$1.o
    f=$2
    shift 2
    # shellcheck disable=SC2086
    "${T}as" $SYMS "$@" -o "$o" "$f"
    OBJS="$OBJS $o"
}
one sys "${SYS:-gpu/spark/sys.s}" -I gpu/spark
for f in say start nvrm sm120; do one $f gpu/spark/$f.s -I gpu/spark ${VA_BASE:+--defsym VA_BASE=$VA_BASE} ${VA_GAP:+--defsym VA_GAP=$VA_GAP}; done
one cards gpu/arm64/cards.s -I gpu/spark -I gpu/arm64
for f in libc main serve; do one $f gpu/arm64/$f.s -I gpu/spark -I "$B/src"; done
one chips "$B/src/chips.s"
one trial0 gpu/arm64/trial.s --defsym TO=0                # (what lies between the two: prog_nv.inc, trial)
for f in rows120 pack moe nemo gemma q4 fast rec enc; do one $f gpu/arm64/$f.s -I gpu/arm64; done
for f in prog gguf util args draft; do one $f "$B/src/$f.s" --defsym NVOPS=1 ${NO_TRIAL:+--defsym NO_TRIAL=1} -I "$B/src" -I gpu/arm64 -I aarch64 -I shared; done
one trial1 gpu/arm64/trial.s --defsym TO=1
one worker "$B/src/worker.s" --defsym NVOPS=1 -I "$B/src" -I gpu/arm64 -I aarch64 -I shared
one cpuglue "$B/src/cpuglue.s" -I aarch64 -I shared
for f in worker draft; do "${T}objcopy" --redefine-sym ops_begin=w_begin --redefine-sym ops_end=w_end --redefine-sym ops_run=w_run "$B/$f.o"; done
for f in cpupick cpureq cpukeep; do [ ! -f gpu/metal/$f.s ] || one $f gpu/metal/$f.s -march=armv8.2-a+dotprod -I aarch64 -I shared -I gpu/metal; done
for f in gguf model_gate tokenizer pretok arch math jgram guess; do one cpu_$f aarch64/$f.s -march=armv8.2-a+dotprod -I aarch64 -I shared; done
"${T}ld" -o "$B/tie-nv" $OBJS
echo "$B/tie-nv"
