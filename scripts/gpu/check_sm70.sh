#!/bin/sh
# check_sm70.sh -- the sm70 pack's own kernels (build/gpu/ops_sm70/
# ops_pack.o: scripts/gpu/ops_sm70.sh first) for the Volta timing the SASS
# emulator does not model, no GPU:
#   xemu/sbscan.py   no wait on a scoreboard the instruction before set with
#                    a stall of 1
#   xemu/mioscan.py  no SHFL or memory op reading a fixed-latency result
#                    fewer than 6 cycles after its instruction
# (XEMU_ARCH=sm70: the Volta macros); then the pack's prompt GEMM against
# upstream's on the emulator (gpu/bm/kernels/sm70/tests/test_gemm.py), and its
# exact-mode kernels against the contract's reference, byte for byte
# (tests/test_exact.py; needs cc).
# No way through one of the exact kernels is without a case (xemu/ways.py).
# PYTHON (default python3) needs numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
o=$top/build/gpu/ops_sm70
py=${PYTHON:-python3}
x=$top/scripts/gpu/xemu
[ -f "$o/ops_pack.o" ] || { echo "check_sm70: no $o/ops_pack.o (scripts/gpu/ops_sm70.sh)"; exit 2; }
rc=0
for s in sbscan mioscan; do
	out=$(XEMU_ARCH=sm70 "$py" "$x/$s.py" "$o/ops_pack.o") || { echo "check_sm70: $s failed"; rc=1; continue; }
	n=$(echo "$out" | tail -1)
	echo "$out" | sed '$d' | grep . || true
	echo "check_sm70: $s: $n"
	[ "$n" = 0 ] || rc=1
done
ways=$top/build/gpu/ways-sm70; rm -rf "$ways"; mkdir -p "$ways"
KERNEL_COVER=$ways "$py" "$top/gpu/bm/kernels/sm70/tests/test_gemm.py" "$o/ops_pack.o" \
	"$top/build/gpu/ops_sm70-src/00-engine/kernels/sm70/dense/build/kernels_sm70.o" || rc=1
KERNEL_COVER=$ways "$py" "$top/gpu/bm/kernels/sm70/tests/test_exact.py" "$o/ops_pack.o" || rc=1
"$py" "$x/ways.py" "$ways" sm70="$o/ops_pack.o" || rc=1
exit $rc
