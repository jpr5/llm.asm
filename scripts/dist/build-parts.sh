#!/bin/sh
# build-parts.sh OUT -- the programs that tie build puts a model beside, as far as no published image has them in a layer of its own
# (docs/DISTRIBUTION.md): OUT/NAME, and OUT/parts.list, a line for each: what parts.py calls it, and its file's name.  parts.py --from OUT
#   STEERING=1|0, SPLITTING=0|1   which set: with the module that steers a model (docs/STEERING.md) or without it, without the one that
#               runs a model on several machines (docs/MODELS.md) or with it.  The published images are 1 and 0, the defaults, and give
#               their engines and servers for CPUs themselves; every other set has those.  Splitting is in nothing else, so the sets
#               without it have the rest: the boot files of the images without an operating system, and the GPU container's two
#               programs with every model's code (a published one has its row's)
#   ONLY=cpus   the engines and servers for CPUs alone, for a test
#   GPU_DISKS   the families of the no-OS GPU images (default: nvidia-ga10x nvidia-ad10x nvidia-gb20x)
# Needs make, nasm, GNU binutils, those for AArch64 (aarch64-linux-gnu-), python3 and Docker with BuildKit (the engines and servers come out
# of the Dockerfile's own stages).  DRY_RUN=1: says what it would do
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
. "$top/scripts/modules.sh"
made=build; [ "$STEERING" = 1 ] || made=build/plain
case ${ONLY:=} in "" | cpus) ;; *) echo "build-parts.sh: ONLY is cpus, or not given" >&2; exit 2 ;; esac
export STEERING SPLITTING
: "${GPU_DISKS:=nvidia-ga10x nvidia-ad10x nvidia-gb20x}"
[ $# -eq 1 ] || { sed -n '2,11p' "$0" >&2; exit 2; }
out=$1
mkdir -p "$out"
: > "$out/parts.list"
run() { if [ "${DRY_RUN:-}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
keep() { # WHAT NAME FILE
	run cp "$3" "$out/$2"
	echo "$1 $2" >> "$out/parts.list"
}
cd "$top"
# from the Dockerfile: the toolchain and the settings of the published ones
stage() { # TARGET MACHINE FILE NAME ARG..
	_t=$1 _m=$2 _f=$3 _n=$4; shift 4
	_d=$(mktemp -d)
	run docker buildx build --progress plain --platform "linux/$_m" --target "$_t" --output "type=local,dest=$_d" --build-arg "STEERING=$STEERING" --build-arg "SPLITTING=$SPLITTING" "$@" .
	run mv "$_d/$_f" "$out/$_n"
	rm -rf "$_d"
}
if [ "$SPLITTING" = 0 ] && [ -z "$ONLY" ]; then
	run make tls-sources              # HTTPS (shared/tls)
	run make baremetal-a64-tls BM_ENGINE=asmllm
	keep arm64 boot-arm64.efi "$made/a64/bm/tls-asmllm-dual/BOOTAA64.EFI"
	for e in qwen3:asmllm qwen35:asmllm-qwen35; do
		run make baremetal-x86-nitro-tls "BMX_ENGINE=${e#*:}"
		run make baremetal-x86-tls "BMX_ENGINE=${e#*:}"
		keep "amd64:${e%:*}" "boot-amd64-${e%:*}.efi" "$made/x86/bm/nitro-tls-${e#*:}/BOOTX64.EFI"
		keep "amd64:${e%:*}:attest" "boot-amd64-${e%:*}-attest.efi" "$made/x86/bm/tls-${e#*:}/BOOTX64.EFI"
	done
	for f in $GPU_DISKS; do
		run env NOOS_HTTPS=1 sh scripts/gpu/bm.sh "$f"
		keep "gpu-$f:disk" "boot-gpu-$f.efi" "build/gpu/bm/$f-https/BOOTX64.EFI"
	done
	run sh scripts/gpu/vfio.sh nvidia-linux
	keep gpu-nvidia-linux tie-gpu build/gpu/vfio/nvidia-linux/tie-gpu
	stage server-bin amd64 server server-gpu --build-arg FRONT=gpu
	echo "server-gpu server-gpu" >> "$out/parts.list"
fi
if [ "$STEERING$SPLITTING" != 10 ]; then
	for a in qwen3 qwen35; do
		stage engine-bin amd64 asm-llm "engine-amd64-$a" --build-arg "MODEL_ARCH=$a"
		echo "engine-amd64:$a engine-amd64-$a" >> "$out/parts.list"
	done
	stage engine-bin arm64 asm-llm engine-arm64
	echo "engine-arm64 engine-arm64" >> "$out/parts.list"
	for m in amd64 arm64; do
		stage server-bin "$m" server "server-$m"
		echo "server-$m server-$m" >> "$out/parts.list"
	done
fi
[ "${DRY_RUN:-}" = 1 ] || (cd "$out" && ls -l)
