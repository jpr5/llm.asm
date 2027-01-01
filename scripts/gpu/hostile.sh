#!/bin/sh
# hostile.sh files|null|trace|nv|amd [SECONDS [SEED [KEEP]]] -- scripts/gpu/test_hostile_files.py on generated files of every GPU
# family (make test-gpu-hostile-files, test-gpu-hostile-nv).  Without a GPU:
#   null    the GPU containers' engine with the null family, under scripts/guard_run.c; x86-64 Linux with nasm, gcc, make, numpy;
#           before it how long an embedding may be (gpu/vfio/embed_width_test.py), that Qwen4's second file comes into memory
#           (gpu/vfio/table_ahead_test.py), and upstream's reader (test_ple_bounds.sh)
#   trace   for experts, gpt-oss, Gemma 4, Muse Glimmer, Inkling 2, Mamba-2 layers and Qwen4 the same runtime on the tracing driver
#           (tieops), under the same guard
#   files   both
#   amd     the V710's: tieops with the gfx11 pack, and the container's engine without its check of the model (v710_test.py), both on a driver that
#           runs nothing (tests/hw/fakeamd.asm, NULLGPU), under the same guard
#   nv      the ARM64 engine for NVIDIA's driver against the model of it; qemu-aarch64 on x86-64
# SECONDS: changes at random for that long too, for each file; what fails goes to the folder KEEP.
# HOSTILE_GUARD= (empty): in short and without the guard, for a run that something else traces (scripts/ci/needed/reads.py):
# two files of each kind, and every file of ours read that the whole run reads
set -eu
cd "$(dirname "$0")/../.."
guard=${HOSTILE_GUARD-build/guard_run} most=1000
[ -n "$guard" ] || { most=2; cat tests/hostile/* > /dev/null; }
what=$1 s=${2:-0} seed=${3:-1} keep=${4:-build/fuzz-files}
py=${PYTHON:-python3} d=build/hostile-gpu
[ -f build/gguf/synth-y1-yarn.gguf ] || $py aarch64/tests/gen_gguf.py --out build/gguf
hostile() { # OPTION ENGINE TABLE [OPTION]: the files on standard input, the largest first
	files=$(xargs ls -S) || exit 1          # (a kind of file that isn't there is an error, and not one less)
	printf '%s\n' "$files" | tail -n $most | xargs -P "${JOBS:-$(nproc)}" -I{} "$py" scripts/gpu/test_hostile_files.py "$1" "$2" \
		${guard:+--guard "$guard"} --seconds "$s" --seed "$seed" --keep "$keep" {} ${3:+"$3"} $4
}
null() {
	sh scripts/gpu/null_linux.sh
	$py gpu/vfio/embed_width_test.py build/gpu/vfio/null-linux/tie-gpu ${guard:+--guard "$guard"}
	$py gpu/vfio/no_token_test.py build/gpu/vfio/null-linux/tie-gpu $d/synth-q35-g4.gguf ${guard:+--guard "$guard"}
	$py gpu/vfio/table_ahead_test.py build/gpu/vfio/null-linux/tie-gpu $d/synth-q35-g4.gguf
	sh scripts/gpu/test_ple_bounds.sh
	$py aarch64/tests/gen_qwen4_gguf.py --out $d/qwen4
	printf '%s\n' $d/synth-*.gguf $d/qwen4/synth-q3-udq4km.gguf build/gguf/synth-g4-mix.gguf build/gguf/synth-y1-yarn.gguf |
		hostile --gpu build/gpu/vfio/null-linux/tie-gpu $d/qwen4/synth-ple-iq4nl.gguf ""
}
trace() { # the families that the null one has no kernels for: the runtime records what a card would run
	sh scripts/gpu/ops.sh > /dev/null
	sh scripts/gpu/trace/link.sh ops $d/tieops-trace
	mkdir -p $d/golden
	$py tests/exact/models_test.py --lib-dir $d/golden/lib --save $d/golden --only qwen4-ud > /dev/null
	printf '%s\n' $d/synth-gptoss*.gguf $d/synth-gm-*.gguf $d/synth-mu-*.gguf $d/synth-nm-*.gguf $d/synth-gh-*.gguf $d/synth-nl-*.gguf $d/synth-ink-*.gguf $d/synth-q3moe-g4.gguf $d/synth-q35moe-g4.gguf $d/golden/qwen4-ud.gguf |
		hostile --trace $d/tieops-trace $d/golden/qwen4-ud.gguf.ple ""
	$py -B gpu/arm64/tests/table_test.py --trace $d/tieops-trace # Qwen4's second file
	$py tests/exact/gpu/test_draft.py --save $d/qwen4-draft.gguf # (one with the layer that drafts)
	echo $d/qwen4-draft.gguf | hostile --trace $d/tieops-trace $d/qwen4-draft.gguf.ple --drafts
}
case $what in
files | null | trace)
	# a file is written thousands of times: in memory, where there is room
	[ -n "${TMPDIR:-}" ] || [ ! -w /dev/shm ] || [ "$(df -Pk /dev/shm | awk 'END { print $4 }')" -lt 4000000 ] || export TMPDIR=/dev/shm
	mkdir -p build
	gcc -O2 -o build/guard_run scripts/guard_run.c
	$py tests/exact/gpu/gen_fam_gguf.py --out $d
	if [ "$what" != trace ]; then null; fi
	if [ "$what" != null ]; then trace; fi ;;
amd)
	mkdir -p build $d
	gcc -O2 -o build/guard_run scripts/guard_run.c
	sh scripts/gpu/g11run.sh > /dev/null
	sh scripts/gpu/ops_gfx11.sh "$PWD/build/gpu/g11run/nullamd.o" > /dev/null
	cp build/gpu/ops_gfx11/tieops $d/tieops-amd
	printf '%s\n' build/gguf/synth-g2-q4k.gguf build/gguf/synth-g3-q6k.gguf build/gguf/synth-g4-mix.gguf build/gguf/synth-y1-yarn.gguf | hostile --trace $d/tieops-amd "" ""
	BM_FAMFLAGS=-DANY_MODEL AMD_DRIVER_OBJ=$PWD/build/gpu/g11run/nullamd.o sh scripts/gpu/vfio.sh amd-v710 > /dev/null 2>&1
	cp build/gpu/vfio/amd-v710/tie-gpu $d/tie-gpu-amd
	printf '%s\n' build/gguf/synth-g2-q4k.gguf build/gguf/synth-g4-mix.gguf | hostile --gpu $d/tie-gpu-amd "" "" ;;
nv)
	$py tests/exact/gpu/gen_fam_gguf.py --out $d --only synth-q35-g4.gguf
	$py tests/exact/gpu/gen_fam_gguf.py --out $d --only synth-gm-g16.gguf
	$py scripts/gpu/test_hostile_files.py --nv --seconds "$s" --seed "$seed" --keep "$keep" \
		build/gguf/synth-g4-mix.gguf build/gguf/synth-y1-yarn.gguf $d/synth-q35-g4.gguf $d/synth-gm-g16.gguf
	$py -B gpu/arm64/tests/table_test.py ;; # Qwen4's second file
*) echo "hostile.sh files|null|trace|nv|amd [SECONDS [SEED [KEEP]]]" >&2; exit 2 ;;
esac
