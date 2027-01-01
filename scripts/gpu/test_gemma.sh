#!/bin/sh
# test_gemma.sh [kernels | server | fast] -- Gemma 4 (12B, 31B, 26B-A4B) on the NVIDIA GPU
# engine, without a GPU. Exact mode's whole prompts: test_exact_prompts.sh gemma.
#   kernels  its sm86 kernels on the SASS emulator, every hazard collected: the
#            exact ones against the contract's reference, byte for byte
#            (tests/exact/gpu/test_xgemma.py), the fast ones against binary64
#            (test_gemma_fast.py, test_gemma_tile.py); and q5_conv.inc's load-time rows (test_q5conv.py)
#   server   the GPU container's engine, tie-gpu of the nvidia-linux family
#            linked against the tracing NVRM as on an A10G, behind the Go
#            server: the prompts' ids and the no-OS image's chat are the CPU
#            engine's (gpu/vfio/front_test.py), its launches tieops', and what
#            it cannot serve is refused (gpu/vfio/gemma_gpu_test.py); then the
#            real models' shapes (tests/exact/gpu/test_gemma_shapes.py)
#   fast     fast mode's logits of a whole prompt past the sliding window (g16: also one of 300 tokens, for gemma_long.inc) and of
#            a generated token, on the emulator, near the CPU engine's
#            (tests/exact/gpu/fast_prompts.py); and the same with chunks of 8,
#            where the sliding layers' caches (16 rows then) wrap. GEMMA: g16 (the 12B's grouping
#            of heads, the default), g8 (the 31B's, in three files) a4b (26B-A4B's experts, in two files)
#            or e2 (E2B's and E4B's per-layer inputs and shared caches, in two files)
# x86-64 Linux; needs nasm, GNU ld, make, python3 with numpy, cc; server: go.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
out=$top/build/gpu/gemma
mkdir -p "$out"
case ${1:-kernels} in
kernels)
	only=${GEMMA_KERNELS:-test_xgemma,test_gemma_fast,test_gemma_tile}      # (gpu.yml: each in a job of its own)
	case $only in *test_gemma_tile*) python3 tests/exact/gpu/test_q5conv.py ;; esac
	exec python3 tests/exact/gpu/audit_exact.py --only "$only" ;;
server)
	make -s build/asm-llm build/asm-llm-qwen35 build/server/server
	sh scripts/gpu/vfio.sh nvidia-linux
	for e in 86 70 120; do sh scripts/gpu/trace/link.sh gpu$e build/tie-gpu$e; done
	sh scripts/gpu/trace/link.sh ops build/tieops86
	rc=0
	for m in synth-gm-g16.gguf synth-gm-g8.gguf synth-gm-e2b.gguf; do
		python3 tests/exact/gpu/gen_fam_gguf.py --out "$out" --only $m > /dev/null
		(cd "$out" && TIE_FAST=t python3 "$top/gpu/vfio/front_test.py" --server "$top/build/server/server" --cpu "$top/build/asm-llm" \
			--cpu35 "$top/build/asm-llm-qwen35" --front "$top/build/gpu/vfio/nvidia-linux/front" --gpu "$top/build/tie-gpu86" $m) || rc=1
	done
	python3 gpu/vfio/gemma_gpu_test.py --server build/server/server || rc=1
	python3 tests/exact/gpu/test_gemma_shapes.py || rc=1
	exit $rc ;;
fast)
	make -s build/asm-llm
	sh scripts/gpu/ops.sh > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
	TRACE_DATA=1 sh scripts/gpu/trace/link.sh ops "$out/tieops-trace"
	CARD=l4 TRACE_DATA=1 sh scripts/gpu/trace/link.sh ops "$out/tieops-l4"    # (Ada's tiles)
	seq -s , 300 71 442 > "$out/ids3"
	seq -s , 300 71 868 > "$out/ids9"
	seq -s , 300 29 793 > "$out/ids18"
	seq -s , 300 13 807 > "$out/ids40"
	seq -s , 300 2 898 > "$out/ids300"
	fp() {
		f=$out/synth-gm-$1.gguf; shift
		python3 tests/exact/gpu/gen_fam_gguf.py --out "$out" --only "${f##*/}" > /dev/null
		python3 tests/exact/gpu/fast_prompts.py "$out/tieops-trace" build/asm-llm "$f" "$@" || rc=1
	}
	ada() {
		f=$out/synth-gm-$1.gguf; shift
		python3 tests/exact/gpu/fast_prompts.py "$out/tieops-l4" build/asm-llm "$f" "$@" || rc=1
	}
	rc=0
	case ${GEMMA:-g16} in
	a4b)	fp a4b "$out/ids3+1" "$out/ids18:8+1"; fp a4q "$out/ids3+1" "$out/ids40+1"
		ada a4q "$out/ids40+1" ;;
	e2)	fp e2q "$out/ids3+1" "$out/ids18:8+1"; fp e2b "$out/ids3+1" "$out/ids40+1" ;;
	g8)	fp g8a "$out/ids3+1" "$out/ids18:8+1"; fp g8b "$out/ids3+1" "$out/ids9+1"
		fp g8q "$out/ids3+1"; ada g8a "$out/ids40+1"; ada g8b "$out/ids40+1" ;;
	*)	fp "${GEMMA:-g16}" "$out/ids3+1" "$out/ids9+1" "$out/ids18:8+1" "$out/ids300+1"; ada "${GEMMA:-g16}" "$out/ids40+1" ;;
	esac
	exit $rc ;;
*)
	echo "test_gemma.sh: kernels, server or fast" >&2; exit 2 ;;
esac
