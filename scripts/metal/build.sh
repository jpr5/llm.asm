#!/bin/sh
# scripts/metal/build.sh -- build tie-metal, TIE's Apple GPU engine (macOS,
# Apple silicon). Needs Xcode's command-line tools and its Metal toolchain
# (xcodebuild -downloadComponent MetalToolchain). Output: build/metal/tie-metal.
set -eu
cd "$(dirname "$0")/../.."
B=build/metal
mkdir -p "$B"
xcrun -sdk macosx metal -std=metal4.0 -O3 -c gpu/metal/kernels.metal -o "$B/kernels.air"
xcrun -sdk macosx metallib "$B/kernels.air" -o "$B/tie.metallib"
for f in util mtl gguf opsrt pack backend qwen3 main; do
    clang -c -arch arm64 -I gpu/metal -o "$B/$f.o" "gpu/metal/$f.s"
done
clang -arch arm64 -o "$B/tie-metal" "$B/util.o" "$B/mtl.o" "$B/gguf.o" "$B/opsrt.o" "$B/pack.o" "$B/backend.o" "$B/qwen3.o" "$B/main.o" \
    -framework Metal -framework CoreFoundation -lobjc
echo "$B/tie-metal"
