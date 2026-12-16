#!/bin/sh
# scripts/metal/build.sh -- build tie-metal, TIE's Apple GPU engine (macOS,
# Apple silicon). Needs Xcode's command-line tools and its Metal toolchain
# (xcodebuild -downloadComponent MetalToolchain). Output: build/metal/tie-metal.
#
# The shared Qwen3 graph program is compiled from gpu/bm/families/qwen3.ops
# with scripts/gpu/opc.py (the op layer's tree) and built in; OPS_TREE names
# another checkout that has them.
set -eu
cd "$(dirname "$0")/../.."
B=${BUILD_DIR:-build/metal}
T=${OPS_TREE:-.}
mkdir -p "$B"
NR=${MV_NR:-4}
NSG=${MV_NSG:-2}
if [ ! -f "$T/scripts/gpu/opc.py" ] || [ ! -f "$T/gpu/bm/families/qwen3.ops" ]; then
    echo "build.sh: no scripts/gpu/opc.py and gpu/bm/families/qwen3.ops under $T (set OPS_TREE)" >&2
    exit 1
fi
python3 "$T/scripts/gpu/opc.py" "$T/gpu/bm/families/qwen3.ops" "$B/qwen3.opb" >/dev/null
xcrun -sdk macosx metal -std=metal4.0 -O3 -DMV_NR=$NR -DMV_NSG=$NSG -c gpu/metal/kernels.metal -o "$B/kernels.air"
xcrun -sdk macosx metallib "$B/kernels.air" -o "$B/tie.metallib"
OBJS=
for f in util mtl gguf opsrt pack backend prog main; do
    clang -c -arch arm64 -I "$B" -I gpu/metal -Wa,--defsym,MV_NR=$NR -Wa,--defsym,MV_NSG=$NSG -o "$B/$f.o" "gpu/metal/$f.s"
    OBJS="$OBJS $B/$f.o"
done
clang -arch arm64 -o "$B/tie-metal" $OBJS -framework Metal -framework CoreFoundation -lobjc
echo "$B/tie-metal"
