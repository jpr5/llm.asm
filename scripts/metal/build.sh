#!/bin/sh
# scripts/metal/build.sh -- build tie-metal, TIE's Apple GPU engine (macOS,
# Apple silicon). Needs Xcode's command-line tools and its Metal toolchain
# (xcodebuild -downloadComponent MetalToolchain). Output: build/metal/tie-metal.
#
# The worker's tokenizer and sampler are the CPU engine's own code
# (aarch64/), assembled for Mach-O through scripts/metal/macho.py.
#
# The shared Qwen3 graph program is assembled from
# gpu/bm/runtime/ops/families/qwen3.asm (the op layer's tree; NASM, through
# gpu/bm/runtime/ops/opg.inc) and built in;
# OPS_TREE names another checkout that has them.
#
# build.sh null: build/metal/null/tie-metal, the same worker, loader and
# tokenizer with made-up tokens in place of the GPU's (gpu/metal/tests/null.s),
# for tests on any Mac. Needs neither NASM nor the Metal toolchain.
# The three test builds have a zone behind each array of the engine's own memory
# (scripts/metal/zones.py, gpu/metal/tests/zones.c).
#
# build.sh guard: build/metal/guard/tie-metal, the engine with a strip of its own
# on both sides of every buffer and a look at the arena after each launch
# (gpu/metal/tests/guard.c); build.sh trace: build/metal/trace/tie-metal, the same
# without a GPU and without the Metal toolchain: each launch goes to a log alone,
# which gpu/metal/tests/ranges.py holds against the buffers.
set -eu
cd "$(dirname "$0")/../.."
# STEERING=0: without the module that steers (docs/STEERING.md), in build/plain/metal; STRUCTURED=0: without the one for answers in JSON
top=.; MODULES_OF=gpu; . scripts/modules.sh
SYMS=$(for a in $MODULE_ARGS; do printf ' -Wa,--defsym,%s' "$a"; done)
B=${BUILD_DIR:-build$MODULE_DIR/metal}
# The oldest macOS it runs on. kernels.metal uses the Metal 4.0 language
# (tensors, MetalPerformancePrimitives), which came with macOS 26. Not given,
# the tools take the version of the Mac that builds.
MACOS_MIN=26.0
T=${OPS_TREE:-.}
mkdir -p "$B"
SM=${STACK_MINROWS:-4096}
NULL= GUARD=
case "${1:-}" in
"") ;;
null) NULL=1 B=$B/null && mkdir -p "$B" ;;
guard | trace) GUARD=$1 B=$B/$1 && mkdir -p "$B" ;;
*) echo "build.sh: $1? (null, guard, trace, or nothing)" >&2; exit 2 ;;
esac
O=$T/gpu/bm/runtime/ops
if [ -z "$NULL" ]; then
if [ ! -f "$O/opg.inc" ] || [ ! -f "$O/families/qwen3.asm" ]; then
    echo "build.sh: no gpu/bm/runtime/ops/opg.inc and families/qwen3.asm under $T (set OPS_TREE)" >&2
    exit 1
fi
nasm -f bin -DMETAL -I "$O/" -o "$B/qwen3.opb" "$O/families/qwen3.asm"
nasm -f bin -DMETAL -I "$O/" -o "$B/qwen35.opb" "$O/families/qwen35.asm"
nasm -f bin -DMETAL -I "$O/" -o "$B/qwen35moe.opb" "$O/families/qwen35moe.asm"
nasm -f bin -DMETAL -I "$O/" -o "$B/qwen4.opb" "$O/families/qwen4.asm"
{ echo "constant ushort iq3s_rows[512] = {"; sed -n "s/^IQ3_ROWS \(.*\)/\1,/p" shared/iq3s_grid.inc; echo "};"; } > "$B/iq3s_grid.h"
for f in gptoss llama qwen2 qwen3moe phi3 gemma4 muse granite nemotronh nemotronmoe; do nasm -f bin -DMETAL -I "$O/" -I "$O/families/" -o "$B/$f.opb" "$O/families/$f.asm"; done
fi
if [ -z "$NULL" ] && [ "$GUARD" != trace ]; then
xcrun -sdk macosx metal -mmacosx-version-min=$MACOS_MIN -std=metal4.0 -O3 -I "$B" -c gpu/metal/kernels.metal -o "$B/kernels.air"
# exact mode's kernels: IEEE arithmetic, no contraction (docs/EXACT.md)
xcrun -sdk macosx metal -mmacosx-version-min=$MACOS_MIN -std=metal4.0 -O3 -DSTEERING="$STEERING" -I "$B" -fno-fast-math -ffp-contract=off -c gpu/metal/kernels_exact.metal -o "$B/kernels_exact.air"
xcrun -sdk macosx metallib "$B/kernels.air" "$B/kernels_exact.air" -o "$B/tie.metallib"
fi
# the CPU engine's tokenizer, sampler and grammars (aarch64/), assembled for Mach-O
python3 scripts/metal/macho.py "$B/cpu" aarch64/constants.inc aarch64/modules_a64.inc aarch64/crnum.inc shared/compact_rows.inc shared/limits.inc shared/unicode.inc shared/model_rules.inc shared/ds_rules.inc aarch64/gguf_ds.inc shared/iq3s_grid.inc shared/iq_grids.inc shared/finite_rules.inc shared/row_sizes.inc aarch64/row_rs.inc shared/gguf_what.inc \
    aarch64/gguf.s aarch64/model_gate.s aarch64/model_gate.inc aarch64/gguf_iq.inc aarch64/gguf_what.s aarch64/tokenizer.s aarch64/pretok.s aarch64/arch.s aarch64/math.s \
    aarch64/jgram.s aarch64/gskip.inc aarch64/parts.inc aarch64/parts_mtp.inc shared/mtp_rules.inc shared/gemma_mtp_rules.inc gpu/metal/cpuparts.s aarch64/jgfind.inc aarch64/pick.inc aarch64/jgpick.inc aarch64/jgnone.inc aarch64/logprobs.inc gpu/metal/cpupick.s \
    shared/request_rules.inc aarch64/request.inc aarch64/request_rec.inc gpu/metal/cpureq.s \
    shared/keep_rules.inc aarch64/keep.inc aarch64/keep_place.inc aarch64/keep_state.inc gpu/metal/cpukeep.s gpu/metal/cpukeepnone.inc \
    shared/steer_rules.inc aarch64/steercheck.inc gpu/metal/cpusteer.s gpu/metal/cpurows.s shared/guess_rules.inc aarch64/guess.inc aarch64/guess.s
M=gpu/metal
CPU="util gguf args worker main" GPU="mtl opsrt fuse pack fam rows ssm backend lanes prog draft steer standin"       # the engine's own sources
if [ -n "$GUARD$NULL" ]; then
    # what a request leaves is filled with a pattern: whoever reads it in the next one shows
    sed 's/^RQ_RULE RQ_PLANTED, 0/RQ_RULE RQ_PLANTED, 1/' shared/request_rules.inc > "$B/cpu/request_rules.inc"
    # a zone behind each array of the engine's own memory
    python3 scripts/metal/zones.py "$B/zones" gpu/metal/cpuglue.s $(for f in $CPU $GPU; do echo gpu/metal/$f.s; done)
    python3 scripts/metal/zones.py "$B/cpu" "$B"/cpu/*.s
    M=$B/zones
    clang -c -O2 -Wall -Wextra -Werror -arch arm64 -mmacosx-version-min=$MACOS_MIN -o "$B/zones.o" gpu/metal/tests/zones.c
fi
OBJS=${GUARD:+$B/zones.o}${NULL:+$B/zones.o}
for f in gguf model_gate tokenizer pretok arch math jgram cpupick cpureq cpukeep cpuparts ${NULL:+-} cpusteer cpurows guess; do
    [ "$f" != - ] || break
    [ "$f$STEERING" != cpusteer0 ] || continue
    clang -c -arch arm64 -mmacosx-version-min=$MACOS_MIN -march=armv8.2-a+dotprod -Wa,--defsym,MACHO=1 $SYMS -I "$B/cpu" -o "$B/cpu/$f.o" "$B/cpu/$f.s"
    OBJS="$OBJS $B/cpu/$f.o"
done
clang -c -arch arm64 -mmacosx-version-min=$MACOS_MIN -I "$B/cpu" -o "$B/cpuglue.o" "$M/cpuglue.s"
OBJS="$OBJS $B/cpuglue.o"
if [ -n "$NULL" ]; then
    clang -c -arch arm64 -mmacosx-version-min=$MACOS_MIN -I "$B/cpu" -I gpu/metal -o "$B/null.o" gpu/metal/tests/null.s
    OBJS="$OBJS $B/null.o"
fi
if [ -n "$GUARD" ]; then
    clang -c -O2 -Wall -Wextra -Werror -arch arm64 -mmacosx-version-min=$MACOS_MIN $([ "$GUARD" = guard ] || echo -DNODEV) -o "$B/guard.o" gpu/metal/tests/guard.c
    OBJS="$OBJS $B/guard.o"
fi
for f in $CPU ${NULL:+-} $GPU; do
    [ "$f" != - ] || break              # the rest is the GPU's part
    [ "$f$GUARD" != mtltrace ] || continue
    # shellcheck disable=SC2086
    clang -c -arch arm64 -mmacosx-version-min=$MACOS_MIN -I "$B" -I gpu/metal -I "$B/cpu" -I shared -Wa,--defsym,STACK_MINROWS=$SM $SYMS ${GUARD:+-Wa,--defsym,GUARD=1} -o "$B/$f.o" "$M/$f.s"
    OBJS="$OBJS $B/$f.o"
done
[ -n "$NULL" ] || [ "$GUARD" = trace ] && L= || L="-framework Metal -framework CoreFoundation -lobjc"
clang -arch arm64 -mmacosx-version-min=$MACOS_MIN -o "$B/tie-metal" $OBJS $L
echo "$B/tie-metal"
