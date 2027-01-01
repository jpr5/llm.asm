#!/bin/sh
# test_cut_image.sh [MODEL ...] -- the no-OS GPU image for one model (MODEL= of scripts/gpu/bm.sh) gives what the engine
# with every model's code gives, under QEMU, without a GPU: the null family on small generated files (gen_fam_gguf.py;
# default: Qwen3's and Qwen3.5's kind, whose front ends differ, and one with other types).  bm_test.py receipt compares
# the image's answers, streams, refusals and receipts with the container's, byte for byte, and bm.sh has
# searched each boot file for what should be gone (cut.py check).  What a kernel computes: test_cut.py.
# Neither root nor a hugepage.  Needs what bm.sh needs, go, numpy, qemu-system-x86_64 with OVMF, mtools, dosfstools, gdisk.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
[ $# -gt 0 ] || set -- synth-q3-tools synth-q35-g4 synth-phi3-g4
make -s build/server/server build/tie
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
for f in "$@"; do python3 tests/exact/gpu/gen_fam_gguf.py --out "$m" --only "$f.gguf" > /dev/null; done
t=-DNULL_MODEL	# (scores, runtime/ops/null_model.inc: of scores that are all 0 there is no token; not in the L4's image below)
OPS_TEST=$t sh scripts/gpu/null_linux.sh > /dev/null
cp build/gpu/vfio/null-linux/tie-gpu "$m/tie-gpu"
whole=$(stat -c %s build/gpu/bm/null/BOOTX64.EFI)
rc=0
for f in "$@"; do
	OPS_TEST=$t MODEL=$m/$f.gguf sh scripts/gpu/bm.sh null > "$m/log" 2>&1 || { tail -5 "$m/log"; echo "FAIL $f: no image"; rc=1; continue; }
	grep '^cut:' "$m/log"
	echo "$f: a boot file of $(stat -c %s build/gpu/bm/null/BOOTX64.EFI) bytes, not $whole"
	python3 aarch64/baremetal/tests/bm_test.py receipt --arch x86 --efi build/gpu/bm/null/BOOTX64.EFI --linux "$m/tie-gpu" \
		--model "$m/$f.gguf" --part 0 --smp 1 --mem 4G --timeout 400 || rc=1
done
# The L4's and L40S's image of a model whose rows ask for the card's family (bm.sh tries it as on each of the two).
f=synth-gptoss
python3 tests/exact/gpu/gen_fam_gguf.py --out "$m" --only "$f.gguf" > /dev/null
if MODEL=$m/$f.gguf sh scripts/gpu/bm.sh nvidia-ad10x > "$m/log" 2>&1; then grep '^cut: it starts' "$m/log"; else tail -5 "$m/log"; echo "FAIL $f: no image for an L4"; rc=1; fi
[ $rc = 0 ] && echo "test_cut_image: ok"
exit $rc
