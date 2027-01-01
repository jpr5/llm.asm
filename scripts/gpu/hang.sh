#!/bin/sh
# hang.sh [lost | odd]: the no-OS GPU image without a GPU, whose 100th kernel never ends; lost: whose 100th wait runs out of time;
# odd: whose logits, a test's model's, have a NaN from the 60th row on
# (make test-baremetal-wd-gpu).
set -eu
cd "$(dirname "$0")/../.."
if [ "${1:-}" = odd ]; then
	OPS_TEST="-DNULL_MODEL -DNULL_ODD -DNULL_ODD_AT=60" BM_FAMFLAGS=-DNULL_SMS=80 sh scripts/gpu/bm.sh null
	# (nothing of the test left in the objects)
	rm -f build/gpu/ops/stamp build/gpu/ops/prog.o build/gpu/ops/tops.elf build/gpu/ops/tops.blob build/gpu/ops/tieops
	exit 0
fi
[ "${1:-}" = lost ] && f=-DNULL_LOST_AT=100 || f=-DNULL_HANG_AT=100
BM_FAMFLAGS=$f exec sh scripts/gpu/bm.sh null
