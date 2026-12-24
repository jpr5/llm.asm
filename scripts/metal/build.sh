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
set -eu
cd "$(dirname "$0")/../.."
B=${BUILD_DIR:-build/metal}
# The oldest macOS it runs on. kernels.metal uses the Metal 4.0 language
# (tensors, MetalPerformancePrimitives), which came with macOS 26. Not given,
# the tools take the version of the Mac that builds.
MACOS_MIN=26.0
T=${OPS_TREE:-.}
mkdir -p "$B"
NR=${MV_NR:-4}
NSG=${MV_NSG:-2}
M2=${MV2_MAXM:-0}
SM=${STACK_MINROWS:-4096}
O=$T/gpu/bm/runtime/ops
if [ ! -f "$O/opg.inc" ] || [ ! -f "$O/families/qwen3.asm" ]; then
    echo "build.sh: no gpu/bm/runtime/ops/opg.inc and families/qwen3.asm under $T (set OPS_TREE)" >&2
    exit 1
fi
nasm -f bin -I "$O/" -o "$B/qwen3.opb" "$O/families/qwen3.asm"
nasm -f bin -I "$O/" -o "$B/qwen35.opb" "$O/families/qwen35.asm"
nasm -f bin -I "$O/" -o "$B/qwen35moe.opb" "$O/families/qwen35moe.asm"
nasm -f bin -I "$O/" -o "$B/qwen4.opb" "$O/families/qwen4.asm"
xcrun -sdk macosx metal -mmacosx-version-min=$MACOS_MIN -std=metal4.0 -O3 -DMV_NR=$NR -DMV_NSG=$NSG -c gpu/metal/kernels.metal -o "$B/kernels.air"
# exact mode's kernels: IEEE arithmetic, no contraction (docs/EXACT.md)
xcrun -sdk macosx metal -mmacosx-version-min=$MACOS_MIN -std=metal4.0 -O3 -fno-fast-math -ffp-contract=off -c gpu/metal/kernels_exact.metal -o "$B/kernels_exact.air"
xcrun -sdk macosx metallib "$B/kernels.air" "$B/kernels_exact.air" -o "$B/tie.metallib"
# the CPU engine's tokenizer and sampler (aarch64/), assembled for Mach-O
python3 scripts/metal/macho.py "$B/cpu" aarch64/constants.inc aarch64/unicode.inc shared/model_rules.inc shared/iq3s_grid.inc \
    aarch64/gguf.s aarch64/tokenizer.s aarch64/pretok.s aarch64/arch.s aarch64/math.s
OBJS=
for f in gguf tokenizer pretok arch math; do
    clang -c -arch arm64 -mmacosx-version-min=$MACOS_MIN -march=armv8.2-a+dotprod -I "$B/cpu" -o "$B/cpu/$f.o" "$B/cpu/$f.s"
    OBJS="$OBJS $B/cpu/$f.o"
done
clang -c -arch arm64 -mmacosx-version-min=$MACOS_MIN -I "$B/cpu" -o "$B/cpuglue.o" gpu/metal/cpuglue.s
OBJS="$OBJS $B/cpuglue.o"
for f in util mtl gguf opsrt pack backend prog worker main; do
    clang -c -arch arm64 -mmacosx-version-min=$MACOS_MIN -I "$B" -I gpu/metal -Wa,--defsym,MV_NR=$NR -Wa,--defsym,MV_NSG=$NSG -Wa,--defsym,MV2_MAXM=$M2 -Wa,--defsym,STACK_MINROWS=$SM -o "$B/$f.o" "gpu/metal/$f.s"
    OBJS="$OBJS $B/$f.o"
done
clang -arch arm64 -mmacosx-version-min=$MACOS_MIN -o "$B/tie-metal" $OBJS -framework Metal -framework CoreFoundation -lobjc
echo "$B/tie-metal"
