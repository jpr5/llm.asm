#!/bin/sh
# amdvf.sh build | engine | verify-isa | test -- TIE's own driver for the
# Azure Radeon PRO V710 SR-IOV VF (gfx1101), one static Linux program over VFIO:
# build/gpu/amdvf/tie-amdvf (docs/GPU-AMD.md). No amdgpu, no libc, no LLVM in
# the build: nasm and ld. Its kernels use upstream's RDNA3 macros
# (00-engine/kernels/gfx1100/rdna3.inc) and upstream's test kernels
# (gfx1032's hello and copy) are assembled from 00-engine's sources.
#
#   build       nasm + ld (GNU ld, or ld.lld where there is no GNU ld)
#   engine      upstream's gfx1100 engines from 00-engine, with upstream's shared/
#   engine-vf   upstream's dense gfx1100 engine linked with this driver's kfd shim
#   ops         the gfx11 op layer (tieops, the kernel runner) on this driver
#   verify-isa  TIE's own kernels (gpu/amd/kernels/*.s) byte for byte against
#               llvm-mc -mcpu=gfx1100 (a checker only, as upstream's verify-isa)
#   test        on a V710 VM, as root: the VF to vfio-pci (noiommu), then
#               tie-amdvf probe ... reset, tie-amdvf run ... (inside full
#               access: hold; after REL_GPU_INIT_ACCESS: without), and
#               upstream's test_hello over kfd_shim, with the firmware from
#               scripts/gpu/firmware.sh fetch-amd (TIE_FIRMWARE overrides);
#               amdgpu, if present, then takes the VF again as the recovery
#               check (TIE_AMDVF_REBIND=0 skips it; TIE_AMDVF_AMDGPU_ARGS are
#               its module options: on NV24 ip_block_mask=0xfffffe7f, since
#               the host refuses linux-firmware's VCN image there with or
#               without TIE's driver before it).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/amdvf
inc="-I$top/gpu/amd/ -I$top/gpu/amd/kernels/ -I$top/gpu/vfio/amd/ -I$top/00-engine/kernels/gfx1100/ -I$top/00-engine/kernels/gfx1032/"
bdf=${TIE_GPU:-0002:00:00.0}
upstream_tests="test_hello test_gemv test_gemv_k test_bw"

build() {
	mkdir -p "$out"
	nasm -Werror -f elf64 $inc "$top/gpu/vfio/amd/amdvf.asm" -o "$out/amdvf.o"
	if ld -v 2>/dev/null | grep -q GNU; then LD=ld; else LD=ld.lld; fi
	$LD -static -s -z noexecstack -o "$out/tie-amdvf" "$out/amdvf.o"
	echo "amdvf: $out/tie-amdvf ($(wc -c < "$out/tie-amdvf" | tr -d ' ') bytes)"
	# upstream's gfx1100 tests, unchanged, over kfd_shim.asm (kfd.asm's API on
	# TIE's driver): build/gpu/amdvf/upstream/test_*
	mkdir -p "$out/upstream"
	nasm -Werror -f elf64 $inc "$top/gpu/vfio/amd/kfd_shim.asm" -o "$out/upstream/kfd_shim.o"
	for t in $upstream_tests; do
		nasm -f elf64 $inc -DGFX1100 -DTEST_SOURCE="\"$t.asm\"" "$top/gpu/vfio/amd/upstream_test.asm" -o "$out/upstream/$t.o"
		$LD -static -s -z noexecstack -o "$out/upstream/$t" "$out/upstream/$t.o" "$out/upstream/kfd_shim.o"
	done
	echo "amdvf: $out/upstream/{$(echo $upstream_tests | tr ' ' ,)}"
	# the op layer's gpu_* calls (gpu/bm/amd/gpu_if.inc) on this driver: DRIVER_OBJ for
	# tieops and the gfx11 kernel runner
	nasm -Werror -f elf64 $inc "$top/gpu/vfio/amd/gpu_amdvf.asm" -o "$out/gpu_amdvf.o"
	echo "amdvf: $out/gpu_amdvf.o"
}

# upstream's gfx1100 engines (asm-llm-rdna3, asm-llm-qwen4; /dev/kfd), built
# from 00-engine unchanged. Their Makefile finds the host sources at
# ../../../shared, which in upstream's tree is upstream's shared/ but in TIE's
# is TIE's own (diverged: g_chat_pos, g_spm, g_tpl_seq live in TIE's other
# objects), so SHARED points it at upstream's copy, gpu/upstream/shared.
engine() {
	if ld -v 2>/dev/null | grep -q GNU; then LD=ld; else LD=ld.lld; fi
	make -C "$top/00-engine/kernels/gfx1100" BUILD="$out/engine" LD=$LD SHARED="$top/gpu/upstream/shared" \
		"$out/engine/asm-llm-rdna3" "$out/engine/asm-llm-qwen4"
}

# upstream's dense gfx1100 engine (asm-llm-rdna3) on TIE's driver instead of /dev/kfd: the
# engine's objects as upstream's Makefile builds them, linked with kfd_shim.asm assembled with
# -DSHIM_FORK (the VF is let go when the engine exits, however it exits):
# build/gpu/amdvf/engine-vf/asm-llm-rdna3-vf
engine_vf() {
	if ld -v 2>/dev/null | grep -q GNU; then LD=ld; else LD=ld.lld; fi
	e=$out/engine-vf
	objs="gpu_model.o kquant_host.o main.o gguf_loader.o tokenizer_gguf.o sampling.o syscalls.o tokenizer.o pretok.o math.o"
	targets=""
	for o in $objs; do targets="$targets $e/$o"; done
	# shellcheck disable=SC2086
	make -C "$top/00-engine/kernels/gfx1100" BUILD="$e" LD=$LD SHARED="$top/gpu/upstream/shared" $targets
	nasm -Werror -f elf64 $inc -DSHIM_FORK "$top/gpu/vfio/amd/kfd_shim.asm" -o "$e/kfd_shim_fork.o"
	# shellcheck disable=SC2086
	$LD -static -nostdlib --gc-sections -s -z noexecstack -o "$e/asm-llm-rdna3-vf" "$e/kfd_shim_fork.o" $targets
	echo "amdvf: $e/asm-llm-rdna3-vf"
}

# the gfx11 op layer on this driver (docs/GPU-OPS.md, "The gfx11 backend"): the kernel
# runner build/gpu/g11run/g11run and build/gpu/ops_gfx11/tieops, linked with gpu_amdvf.o
ops() {
	[ -f "$out/gpu_amdvf.o" ] || build
	DRIVER_OBJ="$out/gpu_amdvf.o" sh "$top/scripts/gpu/g11run.sh"
	DRIVER_OBJ="$out/gpu_amdvf.o" sh "$top/scripts/gpu/ops_gfx11.sh"
}

verify_isa() {
	mc=$(command -v llvm-mc || ls /usr/lib/llvm-*/bin/llvm-mc 2>/dev/null | tail -1 || true)
	[ -n "$mc" ] || { echo "amdvf.sh: verify-isa needs llvm-mc (a checker only)" >&2; exit 1; }
	mkdir -p "$out/isa"
	rc=0
	for s in "$top"/gpu/amd/kernels/*.s; do
		k=$(basename "$s" .s)
		printf 'bits 64\n%%include "rdna3.inc"\n%%include "%s.inc"\n' "$k" > "$out/isa/$k.asm"
		nasm -f bin $inc "$out/isa/$k.asm" -o "$out/isa/$k.bin"
		grep -v '^//' "$s" | "$mc" -arch=amdgcn -mcpu=gfx1100 -show-encoding > "$out/isa/$k.mc"
		python3 - "$out/isa/$k.mc" "$out/isa/$k.bin" "$k" <<'EOF' || rc=1
import re, sys
want = bytes(int(b, 16) for line in open(sys.argv[1])
             for m in [re.search(r'encoding: \[([^\]]*)\]', line)] if m
             for b in m.group(1).split(','))
blob = open(sys.argv[2], 'rb').read()
got = blob[256:256 + len(want)]        # the descriptor, then the code at +256
ok = got == want
print('%s: %d bytes %s' % (sys.argv[3], len(want), 'match llvm-mc' if ok else 'DIFFER from llvm-mc'))
sys.exit(0 if ok else 1)
EOF
	done
	return $rc
}

run_test() {
	[ "$(id -u)" = 0 ] || { echo "amdvf.sh: test runs as root (VFIO noiommu)" >&2; exit 1; }
	[ -x "$out/tie-amdvf" ] || build
	fw=${TIE_FIRMWARE:-$(sh "$top/scripts/gpu/firmware.sh" dir-amd)}
	[ -d "$fw" ] || sh "$top/scripts/gpu/firmware.sh" fetch-amd
	d=/sys/bus/pci/devices/$bdf
	[ -e "$d" ] || { echo "amdvf.sh: no PCI device $bdf (TIE_GPU=)" >&2; exit 1; }
	if [ -e "$d/driver" ] && [ "$(basename "$(readlink -f "$d/driver")")" = amdgpu ]; then modprobe -r amdgpu; fi
	if [ ! -e "$d/driver" ] || [ "$(basename "$(readlink -f "$d/driver")")" != vfio-pci ]; then
		[ -e "$d/driver" ] && echo "$bdf" > "$d/driver/unbind"
		modprobe vfio enable_unsafe_noiommu_mode=1
		modprobe vfio-pci
		echo vfio-pci > "$d/driver_override"
		echo "$bdf" > /sys/bus/pci/drivers_probe
	fi
	group=/dev/vfio/$(basename "$(readlink -f "$d/iommu_group")")
	[ -e "$group" ] || group=/dev/vfio/noiommu-$(basename "$(readlink -f "$d/iommu_group")")
	mkdir -p "$out/test" && cd "$out/test"
	"$out/tie-amdvf" probe "$group" "$bdf" reset
	TIE_FIRMWARE=$fw "$out/tie-amdvf" run "$group" "$bdf" hold fini reset
	TIE_FIRMWARE=$fw "$out/tie-amdvf" run "$group" "$bdf" fini reset
	TIE_FIRMWARE=$fw TIE_AMDVF_GROUP=$group TIE_GPU=$bdf "$out/upstream/test_hello"
	if [ "${TIE_AMDVF_REBIND:-1}" = 1 ] && modinfo amdgpu > /dev/null 2>&1; then
		echo "$bdf" > "$d/driver/unbind"
		echo > "$d/driver_override"
		modprobe -r amdgpu 2> /dev/null || true
		# shellcheck disable=SC2086
		modprobe amdgpu ${TIE_AMDVF_AMDGPU_ARGS:-} && [ -e "$d/driver" ] &&
			echo "amdvf: amdgpu took the VF again after TIE's driver and the FLR ($(basename "$(readlink -f "$d/driver")"))"
	fi
}

case ${1:-} in
build) build ;;
engine) engine ;;
engine-vf) engine_vf ;;
ops) ops ;;
verify-isa) verify_isa ;;
test) run_test ;;
*) echo "usage: amdvf.sh build | engine | engine-vf | ops | verify-isa | test" >&2; exit 2 ;;
esac
