#!/bin/sh
# test_muse.sh [kernels | server | fast] -- Muse Glimmer on the NVIDIA GPU engine, without a
# GPU. Exact mode's whole prompts: test_exact_prompts.sh muse.
#   kernels  its sm86 kernels on the SASS emulator, every hazard collected: the
#            exact ones against the contract's reference, byte for byte, the fast
#            ones against binary64 (tests/exact/gpu/test_xmuse.py)
#   server   the GPU container's engine, tie-gpu of the nvidia-linux family
#            linked against the tracing NVRM as on an A10G, behind the Go
#            server: the prompts' ids are the CPU engine's (gpu/vfio/front_test.py);
#            then the real model's shapes (tests/exact/gpu/test_gemma_shapes.py)
#   fast     fast mode's logits of a whole prompt past the sliding window and of
#            a generated token, on the emulator, near the CPU engine's
#            (tests/exact/gpu/fast_prompts.py); and the same with chunks of 8, where the
#            sliding layers' caches (16 rows then) wrap; 70 tokens at once and in chunks of 40, enough
#            for heads_wide.inc's attention. MUSE: g16 (the 30B's grouping of
#            heads, the default) or mix
# x86-64 Linux; needs nasm, GNU ld, make, python3 with numpy, cc; server: go.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
out=$top/build/gpu/muse
mkdir -p "$out"
case ${1:-kernels} in
kernels)
	exec python3 tests/exact/gpu/audit_exact.py --only test_xmuse ;;
server)
	make -s build/asm-llm build/asm-llm-qwen35 build/server/server
	sh scripts/gpu/vfio.sh nvidia-linux
	sh scripts/gpu/trace/link.sh gpu86 build/tie-gpu86
	sh scripts/gpu/ops.sh > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
	python3 tests/exact/gpu/gen_fam_gguf.py --out "$out" --only synth-mu-g16.gguf > /dev/null
	rc=0
	TIE_FAST=t python3 gpu/vfio/front_test.py --server build/server/server --cpu build/asm-llm --cpu35 build/asm-llm-qwen35 \
		--front build/gpu/vfio/nvidia-linux/front --gpu build/tie-gpu86 "$out/synth-mu-g16.gguf" || rc=1
	for x in 70 120; do sh scripts/gpu/trace/link.sh gpu$x build/tie-gpu$x; done
	for x in l4 l40s a10g; do CARD=$x sh scripts/gpu/trace/link.sh ops build/tieops-$x; done
	for x in ops:tieops gpu86:tie-gpu86; do TRACE_SMS=64 sh scripts/gpu/trace/link.sh ${x%:*} build/${x#*:}-64sm; done
	python3 gpu/vfio/muse_gpu_test.py --server build/server/server || rc=1
	python3 tests/exact/gpu/test_gemma_shapes.py --models muse || rc=1
	exit $rc ;;
fast)
	make -s build/asm-llm
	sh scripts/gpu/ops.sh > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
	TRACE_DATA=1 sh scripts/gpu/trace/link.sh ops "$out/tieops-trace"
	m=synth-mu-${MUSE:-g16}.gguf
	python3 tests/exact/gpu/gen_fam_gguf.py --out "$out" --only $m > /dev/null
	seq -s , 300 71 868 > "$out/ids9"
	seq -s , 300 29 793 > "$out/ids18"
	seq -s , 300 11 1059 > "$out/ids70"
	exec python3 tests/exact/gpu/fast_prompts.py "$out/tieops-trace" build/asm-llm "$out/$m" "$out/ids9+1" "$out/ids18:8+1" "$out/ids70" "$out/ids70:40+1" ;;
*)
	echo "test_muse.sh: kernels, server or fast" >&2; exit 2 ;;
esac
