#!/bin/sh
# metal.sh -- the exact contract on an Apple GPU (docs/EXACT.md "Golden suite",
# docs/METAL.md "Exact mode"): make test-exact-metal, on a Mac with Xcode's
# Metal toolchain.
#   1. the golden records through gpu/metal/kernels_exact.metal's kernels
#      (drv/kx_metal.m), the engine's choice of kernel and the two others;
#      records of ops and shapes it has none for are counted, not compared
#      and the kernels whose threads work together, 40 times each: the same bytes
#      (drv/attn_stress.m); and the steps that have to see a subnormal number, which the GPU
#      takes for 0, beside the same in integers (drv/tiny_steps.m)
#   2. whole small models through build/metal/tie-metal (models_test.py --metal)
# METAL_KERNELS=FILE takes another kernels_exact.metal for part 1 (an older one,
# or one broken on purpose). MODELS="--only GLOB": part 2's cases; MODELS=none.
set -eu
cd "$(dirname "$0")/../.."
B=${BUILD:-build}/exact
O=$B/metal
PY=${PYTHON:-python3}
mkdir -p "$O"
sh scripts/metal/build.sh           # (the engine as the source is now, and iq3s_grid.h, which the kernels include)
K=tests/exact/drv/kx_metal.metal
if [ -n "${METAL_KERNELS:-}" ]; then
	sed "s#\"../../../gpu/metal/kernels_exact.metal\"#\"$(cd "$(dirname "$METAL_KERNELS")" && pwd)/$(basename "$METAL_KERNELS")\"#" "$K" > "$O/kx_metal.metal"
	K=$O/kx_metal.metal
fi
xcrun -sdk macosx metal -std=metal4.0 -O3 -fno-fast-math -ffp-contract=off -Wno-unused-function -I gpu/metal -I build/metal -c "$K" -o "$O/kx.air"
xcrun -sdk macosx metal -std=metal4.0 -O3 -I build/metal -c gpu/metal/kernels.metal -o "$O/k.air"
xcrun -sdk macosx metallib "$O/kx.air" "$O/k.air" -o "$O/kx.metallib"
clang -O2 -fobjc-arc -Wall -framework Metal -framework Foundation tests/exact/drv/kx_metal.m -o "$O/kx_metal"
c++ -O2 -ffp-contract=off -I gpu/metal tests/exact/gpu/sf32_test.cc -o "$O/sf32_test" && "$O/sf32_test" 20
clang -O2 -fobjc-arc -Wall -framework Metal -framework Foundation tests/exact/drv/attn_stress.m -o "$O/attn_stress"
clang -O2 -fobjc-arc -Wall -framework Metal -framework Foundation tests/exact/drv/tiny_steps.m -o "$O/tiny_steps"
[ -z "${BUILD_ONLY:-}" ] || exit 0    # (scripts/ci/builds.py)
rc=0
"$O/tiny_steps" "$O/kx.metallib" 8 || rc=1
"$O/attn_stress" "$O/kx.metallib" 40 || rc=1
$PY tests/exact/run_exact.py --golden "$B/golden" --skips --skip-groups 'mv_q8_0f32,mv_q4_0,mm_q4_0' \
	--driver "metal=$O/kx_metal $O/kx.metallib@0" --driver "metal-rows=$O/kx_metal $O/kx.metallib@1" \
	--driver "metal-tiles=$O/kx_metal $O/kx.metallib@2" ${GROUPS_ONLY:+--groups "$GROUPS_ONLY"} || rc=1
[ "${MODELS:-}" = none ] && exit $rc
# shellcheck disable=SC2086
$PY tests/exact/models_test.py --lib-dir "$B/ref" --metal build/metal/tie-metal ${MODELS:-} || rc=1
exit $rc
