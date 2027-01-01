#!/bin/sh
# vfio.sh [FAMILY] -- TIE's GPU engine as a Linux program for the container
# form (platform linux-vfio): build/gpu/vfio/FAMILY/tie-gpu, a static
# executable that drives the GPU itself through VFIO, without NVIDIA's kernel
# driver, and serves TIE's Go server as its engine worker (the worker
# protocol on stdin/stdout, as asm-llm --worker). FAMILY: nvidia-ga10x
# (default), nvidia-ad10x, null (no GPU: every path but the GPU's, for a
# test without one), or nvidia-linux: the same program on NVIDIA's own kernel
# driver in place of VFIO (gpu/bm/linux/family.asm, upstream's nvrm.o), one
# binary for GA10x, AD10x, Volta and Blackwell GPUs (it carries the sm86, the
# sm70 and the sm120 kernels and takes the card's), an ordinary static
# executable that needs only /dev/nvidiactl, /dev/nvidia-uvm and /dev/nvidiaN.
# Or nvidia-linux-arm64: the same worker for an ARM64 machine with NVIDIA's kernel driver, a DGX Spark: its
# engine has sources of its own (gpu/arm64/build.sh), and needs no nasm.  On an x86-64 machine that takes binutils for aarch64.
# HOPPER=1: with the sm90 kernels too, for a test on an H100 or H200 (bm.sh).
# MODEL=FILE.gguf or MODEL=row:NAME (nvidia-linux): with what that model, or that row
# of scripts/dist/models.tsv, can reach and no other model's code (scripts/gpu/cut.py).
# Without it the program runs every model.
# Or nvidia-cc: the engine for a Blackwell in confidential mode, which drives
# no GPU itself: it runs under the Go program that owns the card
# (server/cmd/tie-gpu-cc, which carries it; docs/GPU-CC.md).
# Or amd-v710: the same program for a Radeon PRO V710 (Azure's NVads V710 v5) on
# TIE's own driver (gpu/vfio/amd, docs/GPU-AMD.md), with the gfx11 kernels: an
# ordinary static executable too, through VFIO, without amdgpu. AMD_DRIVER_OBJ:
# another object with the driver's gpu_* calls (the emulator's, for a test).
#
# The same objects as the no-OS image (scripts/gpu/bm.sh builds them first):
# the GPU engine, the model engine blobs and kernel packs, and the family
# adapter with upstream's driver, unchanged. What differs is beneath and in
# front of them: gpu/vfio/plat.asm (process, memory, console, clock, VFIO,
# the firmware file) in place of TIE's x86 platform, and gpu/vfio/worker.asm
# (the Go server's worker protocol) in place of the platform's HTTP API,
# which stays in the no-OS images; and one include: the family adapter is
# assembled with gpu/vfio/ ahead of upstream's tree, so its PCI configuration
# accessors are gpu/vfio/pci_cfg.inc's (VFIO's config region, not ports or
# ECAM). gpu/vfio/image.ld links the image; gpu/vfio/loader.asm carries it
# and puts its data at VA == PA in a 1 GiB hugepage when it starts.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
MODULES_OF=gpu; . "$top/scripts/modules.sh"
fam=${1:-nvidia-ga10x}
case $fam in
nvidia-ga10x) dir=ga10x ;;
nvidia-ad10x) dir=ad10x ;;
null)         dir=null ;;
nvidia-linux) dir=linux ;;
nvidia-linux-arm64) dir=arm64 ;;
nvidia-cc)    dir=cc ;;
amd-v710)     dir=amd ;;
*) echo "vfio.sh: no family $fam (nvidia-ga10x, nvidia-ad10x, nvidia-linux, nvidia-linux-arm64, nvidia-cc, amd-v710, null)" >&2; exit 2 ;;
esac
sha() {
	if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}
if [ "$dir" = arm64 ]; then
	out=$top/build/gpu/vfio/$fam
	rm -rf "$out"
	mkdir -p "$out"
	case $(uname -m) in aarch64) tool= ;; *) tool=aarch64-linux-gnu- ;; esac
	tool=${TOOL-$tool}
	TOOL=$tool BUILD_DIR=$out/build sh "$top/gpu/arm64/build.sh" > "$out/build.log" 2>&1 || { tail -20 "$out/build.log" >&2; exit 1; }
	"${tool}strip" -o "$out/tie-gpu" "$out/build/tie-nv"
	echo "vfio: $out/tie-gpu ($fam, $(wc -c < "$out/tie-gpu" | tr -d ' ') bytes, sha256 $(sha "$out/tie-gpu"))"
	exit 0
fi
sh "$top/scripts/gpu/bm.sh" "$fam"
bmo=$top/build/gpu/bm/$fam
bm=$top/build/gpu/bm-src/00-engine/baremetal
out=$top/build/gpu/vfio/$fam
rm -rf "$out"
mkdir -p "$out"
strip=${STRIP--s}	# STRIP= : with its symbols, for a test that reads the program
# the engine's front end alone (gpu/vfio/front_test.py's program: prompts as
# token ids, no GPU)
if [ -f "$bmo/front_base.o" ] && [ -f "$bmo/front_q35.o" ]; then	# (a program for one model has one of them)
	nasm -Werror -f elf64 -I"$top/gpu/bm/" "$top/gpu/bm/linux/front.asm" -o "$out/front.o"
	ld -static -z noexecstack -o "$out/front" "$out/front.o" "$bmo/front_base.o" "$bmo/front_q35.o" "$bmo/math.o" "$bmo/jgram.o"
fi
if [ "$dir" = linux ] || [ "$dir" = cc ]; then
	for m in plat worker; do
		nasm -f elf64 -DNVRM -I"$top/x86/baremetal/platform/" -I"$top/gpu/vfio/" -I"$top/gpu/bm/" -I"$top/shared/" "$top/gpu/vfio/$m.asm" -o "$out/$m.o"
	done
	sh "$top/scripts/gpu/cpuparts.sh" "$out"
	if [ "$dir" = cc ]; then
		# nvrm.o for its gpu_fill_qmd_base alone
		o=ops_sm120; [ "${HOPPER:-0}" = 0 ] || o=ops_sm90
		drivers="$top/build/gpu/$o/cc_client.o $top/build/gpu/$o-src/00-engine/kernels/sm86/dense/build/nvrm.o"
	else
		drivers="$top/build/gpu/ops-src/00-engine/kernels/sm86/dense/build/nvrm.o $bmo/nvrm_v70.o $bmo/nvrm_v120.o $bmo/arch.o"
		[ "${HOPPER:-0}" = 0 ] || drivers="$drivers $bmo/nvrm_v90.o"
	fi
	ld -static -nostdlib $strip --gc-sections -z noexecstack -o "$out/tie-gpu" "$out/plat.o" "$out/worker.o" "$bmo/engine.o" "$bmo"/front_*.o "$bmo/math.o" "$bmo/jgram.o" "$bmo/guess.o" "$bmo/family.o" \
		$drivers
	if [ "$dir" = linux ]; then	# the finished file has nothing of what the cut took out; the other cards' runtimes are their own
		other=$bmo/cut120/tops.elf
		[ ! -f "$bmo/tops70.blob" ] || other="$other $top/build/gpu/ops_sm70/tops.elf"
		[ "${HOPPER:-0}" = 0 ] || other="$other $bmo/cut90/tops.elf"
		[ ! -f "$bmo/q35.elf" ] || other="$other $bmo/q35.elf"
		python3 "$top/scripts/gpu/cut.py" check "$top/build/gpu/ops" "$bmo/cut" "$out/tie-gpu" "$bmo"/front_*.o "$bmo/math.o" "$bmo/jgram.o" "$bmo/guess.o" $other
	fi
	echo "vfio: $out/tie-gpu ($fam, $(wc -c < "$out/tie-gpu" | tr -d ' ') bytes, sha256 $(sha "$out/tie-gpu"))"
	exit 0
fi
if [ "$dir" = amd ]; then
	for m in plat worker; do
		nasm -Werror -f elf64 -DNVRM -DAMDVF ${RQ_TEST:+-DRQ_TEST} -I"$top/x86/baremetal/platform/" -I"$top/gpu/vfio/" -I"$top/gpu/bm/" -I"$top/shared/" "$top/gpu/vfio/$m.asm" -o "$out/$m.o"
	done
	sh "$top/scripts/gpu/cpuparts.sh" "$out"
	drv=${AMD_DRIVER_OBJ:-}
	if [ -z "$drv" ]; then
		drv=$out/gpu_amdvf.o
		# its log on stderr: stdout carries the worker's frames
		nasm -Werror -f elf64 -DLOG_FD=2 -DSHIM_WORKER -I"$top/gpu/amd/" -I"$top/gpu/amd/kernels/" -I"$top/gpu/vfio/amd/" \
			-I"$top/00-engine/kernels/gfx1100/" -I"$top/00-engine/kernels/gfx1032/" "$top/gpu/vfio/amd/gpu_amdvf.asm" -o "$drv"
	fi
	ld -static -nostdlib $strip -z noexecstack -o "$out/tie-gpu" "$out/plat.o" "$out/worker.o" "$bmo/engine.o" "$bmo/front_base.o" "$bmo/front_q35.o" "$bmo/math.o" "$bmo/jgram.o" "$bmo/guess.o" "$bmo/family.o" "$drv"
	echo "vfio: $out/tie-gpu ($fam, $(wc -c < "$out/tie-gpu" | tr -d ' ') bytes, sha256 $(sha "$out/tie-gpu"))"
	exit 0
fi

# 1. the family adapter again, with the VFIO configuration accessors (BM_FAMFLAGS: test builds, as in bm.sh)
famflags=
if [ "$dir" != null ]; then
	version=$(awk '$1 == "version" { print $2 }' "$top/gpu/firmware.pins")
	gsp=$top/build/gpu/firmware/$version/gsp_ga10x.bin
	famflags="-DDMA_ALLOC=plat_dma_alloc -DGSP_BYTES=$(wc -c < "$gsp" | tr -d ' ') -DGSP_CRC32=0x$(python3 -c 'import sys,zlib; print("%08x" % zlib.crc32(open(sys.argv[1],"rb").read()))' "$gsp")"
fi
nasm -f elf64 $famflags ${BM_FAMFLAGS:-} -I"$top/gpu/vfio/" -I"$top/gpu/bm/" -I"$bm/" "$top/gpu/bm/$dir/family.asm" -o "$out/family.o"

# 2. the linux-vfio platform and the worker front
objs=
for m in plat worker; do
	nasm -f elf64 -I"$top/x86/baremetal/platform/" -I"$top/gpu/vfio/" -I"$top/gpu/bm/" -I"$top/shared/" "$top/gpu/vfio/$m.asm" -o "$out/$m.o"
	objs="$objs $out/$m.o"
done
sh "$top/scripts/gpu/cpuparts.sh" "$out"

# 3. the image, and the program that carries it
ld -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
	-T "$top/gpu/vfio/image.ld" $objs "$bmo/engine.o" "$bmo/front_base.o" "$bmo/front_q35.o" "$bmo/math.o" "$bmo/jgram.o" "$bmo/guess.o" "$out/family.o" -o "$out/image.elf"
objcopy -O binary "$out/image.elf" "$out/image.bin"
nasm -f elf64 -DIMAGE_FILE="'$out/image.bin'" "$top/gpu/vfio/loader.asm" -o "$out/loader.o"
# -s: no symbol table, so the program does not carry the checkout's paths
ld -static -s -z noexecstack -o "$out/tie-gpu" "$out/loader.o"
echo "vfio: $out/tie-gpu ($fam, $(wc -c < "$out/tie-gpu" | tr -d ' ') bytes, sha256 $(sha "$out/tie-gpu"))"
