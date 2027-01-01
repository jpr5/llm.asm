#!/bin/sh
# test_finite.sh [sm86 | sm120 | sm70 | --amd] -- fast mode and a damaged model file, without a GPU
# (tests/exact/gpu/test_finite_fast.py): for each of NVIDIA's kernel packs
# (sm86 and sm89, sm120, sm70), or the one named, on the tracing NVRM; --amd: for each of AMD's
# (gfx11, gfx10, gfx12) on the wave32 emulator. Needs what ops.sh needs and
# python3 with numpy; x86-64 Linux.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
mkdir -p build/gpu/finite
o=build/gpu/finite/tieops t=tests/exact/gpu/test_finite_fast.py
case ${1:-} in
'' | sm86 | sm120 | sm70)
	case ${1:-sm86} in sm86)
		sh scripts/gpu/ops.sh > /dev/null
		sh scripts/gpu/trace/link.sh ops $o
		python3 $t --q35 --gemma --nemotron --gptoss $o ;;
	esac
	case ${1:-sm120} in sm120)
		sh scripts/gpu/ops_sm120.sh > /dev/null
		sh scripts/gpu/trace/link120.sh ops $o
		python3 $t --q35 $o ;;
	esac
	case ${1:-sm70} in sm70)
		sh scripts/gpu/ops_sm70.sh > /dev/null
		sh scripts/gpu/trace/link.sh ops70 $o
		python3 $t $o ;;
	esac ;;
--amd)
	sh scripts/gpu/g11run.sh > /dev/null
	for v in 11 10 12; do
		echo "gfx$v"
		sh scripts/gpu/ops_gfx$v.sh "$top/build/gpu/g11run/emuamd.o" > /dev/null
		python3 $t --looks $((v == 11)) --cosim gpu/bm/kernels/gfx$v/tests/hw/cosim.py build/gpu/ops_gfx$v/tieops
	done ;;
*) echo "usage: test_finite.sh [sm86 | sm120 | sm70 | --amd]" >&2; exit 2 ;;
esac
rm -rf build/gpu/finite
