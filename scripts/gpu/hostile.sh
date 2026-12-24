#!/bin/sh
# hostile.sh files|nv [SECONDS [SEED [KEEP]]] -- scripts/gpu/test_hostile_files.py on generated files of every GPU family
# (make test-gpu-hostile-files, test-gpu-hostile-nv).  Without a GPU:
#   files   the GPU containers' engine with the null family, and for experts, gpt-oss, Gemma 4, Muse Glimmer, Mamba-2 layers and Qwen4 the
#           same runtime on the tracing driver (tieops), under scripts/guard_run.c; x86-64 Linux with nasm, gcc, make, numpy
#   nv      the ARM64 engine for NVIDIA's driver against the model of it; qemu-aarch64 on x86-64
# SECONDS: changes at random for that long too, for each file; what fails goes to the folder KEEP.
set -eu
cd "$(dirname "$0")/../.."
what=$1 s=${2:-0} seed=${3:-1} keep=${4:-build/fuzz-files}
py=${PYTHON:-python3} d=build/hostile-gpu
[ -f build/gguf/synth-y1-yarn.gguf ] || $py aarch64/tests/gen_gguf.py --out build/gguf
case $what in
files)
	sh scripts/gpu/null_linux.sh
	gcc -O2 -o build/guard_run scripts/guard_run.c
	$py tests/exact/gpu/gen_fam_gguf.py --out $d
	$py aarch64/tests/gen_qwen4_gguf.py --out $d/qwen4
	printf '%s\n' $d/synth-*.gguf $d/qwen4/synth-q3-udq4km.gguf build/gguf/synth-g4-mix.gguf build/gguf/synth-y1-yarn.gguf |
		xargs -P "${JOBS:-$(nproc)}" -I{} "$py" scripts/gpu/test_hostile_files.py --gpu build/gpu/vfio/null-linux/tie-gpu \
			--guard build/guard_run --seconds "$s" --seed "$seed" --keep "$keep" {} $d/qwen4/synth-ple-iq4nl.gguf
	# the families that the null one has no kernels for: the runtime records what a card would run
	sh scripts/gpu/ops.sh > /dev/null
	sh scripts/gpu/trace/link.sh ops $d/tieops-trace
	mkdir -p $d/golden
	$py tests/exact/models_test.py --lib-dir $d/golden/lib --save $d/golden --only qwen4-ud > /dev/null
	printf '%s\n' $d/synth-gptoss*.gguf $d/synth-gm-*.gguf $d/synth-mu-*.gguf $d/synth-nm-*.gguf $d/synth-gh-*.gguf $d/synth-nl-*.gguf $d/synth-q3moe-g4.gguf $d/synth-q35moe-g4.gguf $d/golden/qwen4-ud.gguf |
		xargs -P "${JOBS:-$(nproc)}" -I{} "$py" scripts/gpu/test_hostile_files.py --trace $d/tieops-trace \
			--guard build/guard_run --seconds "$s" --seed "$seed" --keep "$keep" {} $d/golden/qwen4-ud.gguf.ple ;;
nv)
	$py tests/exact/gpu/gen_fam_gguf.py --out $d --only synth-q35-g4.gguf
	$py scripts/gpu/test_hostile_files.py --nv --seconds "$s" --seed "$seed" --keep "$keep" \
		build/gguf/synth-g4-mix.gguf build/gguf/synth-y1-yarn.gguf $d/synth-q35-g4.gguf ;;
*) echo "hostile.sh files|nv [SECONDS [SEED [KEEP]]]" >&2; exit 2 ;;
esac
