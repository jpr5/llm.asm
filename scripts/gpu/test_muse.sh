#!/bin/sh
# test_muse.sh [kernels | fast] -- Muse Glimmer on the NVIDIA GPU engine, without a
# GPU. Exact mode's whole prompts: test_exact_prompts.sh muse.
#   kernels  its sm86 kernels on the SASS emulator, every hazard collected: the
#            exact ones against the contract's reference, byte for byte, the fast
#            ones against binary64 (tests/exact/gpu/test_xmuse.py)
#   fast     fast mode's logits of a whole prompt past the sliding window and of
#            a generated token, on the emulator, near the CPU engine's
#            (tests/exact/gpu/fast_prompts.py). MUSE: g16 (the 30B's grouping of
#            heads, the default) or mix
# x86-64 Linux; needs nasm, GNU ld, make, python3 with numpy, cc.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
out=$top/build/gpu/muse
mkdir -p "$out"
case ${1:-kernels} in
kernels)
	exec python3 tests/exact/gpu/audit_exact.py --only test_xmuse ;;
fast)
	make -s build/asm-llm
	sh scripts/gpu/ops.sh > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
	TRACE_DATA=1 sh scripts/gpu/trace/link.sh ops "$out/tieops-trace"
	m=synth-mu-${MUSE:-g16}.gguf
	python3 tests/exact/gpu/gen_fam_gguf.py --out "$out" --only $m > /dev/null
	seq -s , 300 71 868 > "$out/ids9"
	exec python3 tests/exact/gpu/fast_prompts.py "$out/tieops-trace" build/asm-llm "$out/$m" "$out/ids9+1" ;;
*)
	echo "test_muse.sh: kernels or fast" >&2; exit 2 ;;
esac
