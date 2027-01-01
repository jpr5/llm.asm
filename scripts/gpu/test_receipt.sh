#!/bin/sh
# test_receipt.sh [PART ...] -- replay receipts (docs/RECEIPTS.md) of the GPU
# container and of the no-OS GPU image, without a GPU: the null family
# (scripts/gpu/vfio.sh null) on small models with random weights. The parts, all
# of them without an argument (gpu.yml runs each in a job of its own):
#   plain       gpu/vfio/receipt_test.py, the container: the CPU container's receipts
#               byte for byte but for the output, replays, refusals, for Phi-3, Granite,
#               Llama and Qwen3.5. Then the no-OS image, bm_test.py receipt under
#               QEMU, its model in one file and in parts: the container's receipts
#               byte for byte
#   filters     the no-OS image, as an A10G: Muse Glimmer's and gpt-oss's, whose
#               prompts have the date and whose replies the image filters
#   qwen4       the no-OS image, as an L4: Qwen4's, with its second file
#               (x86/baremetal/platform/ple.asm)
#   pager       the no-OS image with a model larger than the memory for it
#               (x86/baremetal/platform/pager.asm): the receipts again, in one
#               file and in parts
#   disk        gpu/vfio/pager_test.py: the disk changes between the pager's two
#               readings
#   aws         the same three on a machine that says it is AWS's, where the image
#               reads the model's files after ExitBootServices
#               (x86/baremetal/platform/late.asm): whole, in parts, with a second
#               file, larger than the memory, and with a disk that changes
#   host        there again, a disk that answers the second question for a block with
#               other bytes, and swtpm: PCR 15 has what the image uses (gpu/vfio/host_test.py)
#   off         TIE_OFF_AFTER in the user data (gpu/vfio/off_test.py)
#   ctx         ctx_len= in LLM.CFG does what TIE_CTX_LEN does in the container (gpu/vfio/ctx_test.py)
#   tools       conversations with functions and without, a model of each family: the image's answers are the container's
# Needs what bm.sh needs, go, numpy, qemu-system-x86_64 with OVMF, mtools,
# dosfstools, gdisk, swtpm for host, and but for disk, host, off, ctx and tools root and one free 1 GiB hugepage (reserved here if none is).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
[ $# -gt 0 ] || set -- plain filters qwen4 pager disk aws host off ctx tools
huge=
for p in "$@"; do
	case $p in plain | filters | qwen4 | pager | aws) huge=1 ;; disk | host | off | ctx | tools) ;; *) echo "test_receipt: no part $p" >&2; exit 2 ;; esac
done
hp=/sys/kernel/mm/hugepages/hugepages-1048576kB
if [ -n "$huge" ] && [ "$(cat $hp/free_hugepages 2>/dev/null || echo 0)" = 0 ]; then
	sync
	echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || :
	echo 1 > /proc/sys/vm/compact_memory 2>/dev/null || :
	echo $(($(cat $hp/nr_hugepages 2>/dev/null || echo 0) + 1)) > $hp/nr_hugepages 2>/dev/null || :
	[ "$(cat $hp/free_hugepages 2>/dev/null || echo 0)" != 0 ] || { echo "test_receipt: no 1 GiB hugepage ($hp; root)" >&2; exit 1; }
fi
make -s build/asm-llm build/asm-llm-qwen35 build/server/server build/tie
export OPS_TEST=-DNULL_MODEL	# (scores for every engine built here, runtime/ops/null_model.inc: of scores that are all 0 there is no token)
gpu=build/gpu/vfio/null/tie-gpu
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
python3 tests/exact/gpu/gen_fam_gguf.py --out "$m"
rc=0

plain() {
	OPS_TEST="$OPS_TEST -DNULL_ENDLESS" sh scripts/gpu/vfio.sh null	# (refuse_test.py: an answer that only a full context ends; the other parts' answers end by themselves)
	python3 gpu/vfio/refuse_test.py --server build/server/server --gpu $gpu --moe "$m/synth-q35moe-g4.gguf" || rc=1
	python3 gpu/vfio/receipt_test.py --server build/server/server --cpu build/asm-llm --cpu35 build/asm-llm-qwen35 --gpu $gpu \
		"$m/synth-phi3-g4.gguf" "$m/synth-gr-g4.gguf" "$m/synth-ll-g4.gguf" "$m/synth-q35-g4.gguf" || rc=1
	image synth-phi3-g4 --part 0
	image synth-phi3-g4 --part 1048576
}

# image MODEL [OPTION ...]: the no-OS image's receipts, against the container's
image() {
	f=$m/$1.gguf; shift
	python3 aarch64/baremetal/tests/bm_test.py receipt --arch x86 --efi build/gpu/bm/null/BOOTX64.EFI --linux $gpu \
		--model "$f" "$@" --smp 1 --mem 4G --timeout 400 || rc=1
}

filters() {
	BM_FAMFLAGS=-DNULL_SMS=80 sh scripts/gpu/vfio.sh null
	image synth-mu-g16
	image synth-gptoss
}

qwen4() { # with its second file, as on an L4, which has run it
	mkdir -p "$m/lib"
	python3 tests/exact/models_test.py --lib-dir "$m/lib" --save "$m" --only qwen4-ud > /dev/null
	BM_FAMFLAGS="-DNULL_SMS=58 -DNULL_ADA" sh scripts/gpu/vfio.sh null
	image qwen4-ud --ple "$m/qwen4-ud.gguf.ple" --part 0
	image qwen4-ud --ple "$m/qwen4-ud.gguf.ple" --part 4194304
}

# IMAGE_MIB: clusters of 4 KiB and more, as on the real disks
pager() {
	BM_GPU_FLAGS=-DPG_TEST_FRAMES=4 sh scripts/gpu/vfio.sh null
	export IMAGE_MIB=600
	image synth-ll-g4u --paged --part 0
	image synth-ll-g4u --paged --part 2621440
	unset IMAGE_MIB
}

disk() {
	export IMAGE_MIB=600
	BM_GPU_FLAGS="-DPG_TEST_FRAMES=4 -DPG_TEST_WAIT=4000" sh scripts/gpu/vfio.sh null
	python3 gpu/vfio/pager_test.py --efi build/gpu/bm/null/BOOTX64.EFI "$m/synth-ll-g4u.gguf" || rc=1
	unset IMAGE_MIB
}

aws() {
	export IMAGE_MIB=600
	sh scripts/gpu/vfio.sh null
	image synth-phi3-g4 --oem AMAZON --part 0
	image synth-phi3-g4 --oem AMAZON --part 1048576
	mkdir -p "$m/lib"
	[ -f "$m/qwen4-ud.gguf" ] || python3 tests/exact/models_test.py --lib-dir "$m/lib" --save "$m" --only qwen4-ud > /dev/null
	BM_FAMFLAGS="-DNULL_SMS=58 -DNULL_ADA" sh scripts/gpu/vfio.sh null
	image qwen4-ud --oem AMAZON --ple "$m/qwen4-ud.gguf.ple" --part 4194304
	BM_GPU_FLAGS=-DPG_TEST_FRAMES=4 BM_FAMFLAGS="-DNULL_SMS=58 -DNULL_ADA" sh scripts/gpu/vfio.sh null
	image qwen4-ud --oem AMAZON --paged --ple "$m/qwen4-ud.gguf.ple" --part 0
	sh scripts/gpu/vfio.sh null
	image synth-ll-g4u --oem AMAZON --part 2621440
	BM_GPU_FLAGS="-DPG_TEST_FRAMES=4 -DPG_TEST_WAIT=4000" sh scripts/gpu/vfio.sh null
	python3 gpu/vfio/pager_test.py --oem AMAZON --efi build/gpu/bm/null/BOOTX64.EFI "$m/synth-ll-g4u.gguf" || rc=1
	unset IMAGE_MIB
}

host() {
	BM_GPU_FLAGS=-DPG_TEST_FRAMES=4 sh scripts/gpu/vfio.sh null
	cp build/gpu/bm/null/BOOTX64.EFI "$m/paged.efi"
	sh scripts/gpu/vfio.sh null
	python3 gpu/vfio/host_test.py --efi build/gpu/bm/null/BOOTX64.EFI --paged "$m/paged.efi" "$m/synth-ll-g4u.gguf" || rc=1
}

off() {
	sh scripts/gpu/vfio.sh null
	IMAGE_MIB=600 python3 gpu/vfio/off_test.py --efi build/gpu/bm/null/BOOTX64.EFI "$m/synth-ll-g4u.gguf" || rc=1
}

ctx() {
	sh scripts/gpu/null_linux.sh
	python3 gpu/vfio/ctx_test.py --efi build/gpu/bm/null/BOOTX64.EFI --gpu build/gpu/vfio/null-linux/tie-gpu --server build/server/server || rc=1
}

tools() {
	for t in q3 q35 q4 ll gr gm nl; do python3 tests/exact/gpu/gen_fam_gguf.py --out "$m" --only synth-$t-tools.gguf > /dev/null; done
	sh scripts/gpu/null_linux.sh
	chat synth-q3-tools synth-q35-tools synth-ll-tools synth-gr-tools synth-nl-tools
	BM_FAMFLAGS=-DNULL_SMS=80 sh scripts/gpu/null_linux.sh
	chat synth-mu-g16 synth-gptoss
	BM_FAMFLAGS="-DNULL_SMS=58 -DNULL_ADA" sh scripts/gpu/null_linux.sh     # (as an L4, which has run Qwen4)
	chat synth-q4-tools
	BM_TEST_ROWS=1 sh scripts/gpu/null_linux.sh
	chat synth-gm-tools
}

chat() { # MODEL ...
	models=
	for f in "$@"; do models="$models --model $m/$f.gguf"; done
	python3 aarch64/baremetal/tests/bm_test.py chat --arch x86 --efi build/gpu/bm/null/BOOTX64.EFI --linux build/gpu/vfio/null-linux/tie-gpu \
		$models --smp 1 --mem 4G --timeout 400 --fast --go-server build/server/server || rc=1
}

for p in "$@"; do echo "== $p"; $p; done
exit $rc
