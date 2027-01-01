#!/bin/sh
# draft.sh kernels | kernels120 [CASES...] | switch -- Qwen4's and Qwen3.5's drafting without a GPU (docs/QWEN4.md "Drafting"):
#   kernels  every token's logits as without drafts, on the emulator (tests/exact/gpu/test_draft.py)
#   kernels120  the same with Blackwell's launches (scripts/gpu/ops_sm120.sh): their kernels in their sm_86 form
#   switch   TIE_DRAFT against values and files it isn't meant for, and on cards without the
#            kernels: the container's engine on the tracing driver (gpu/vfio/draft_test.py; needs
#            build/server/server)
# x86-64 Linux with nasm, ld and numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
py=${PYTHON:-python3}
what=${1:-}
[ $# -eq 0 ] || shift
case $what in
kernels)
	sh scripts/gpu/ops.sh > /dev/null
	TRACE_DATA=1 sh scripts/gpu/trace/link.sh ops "$top/build/tieops-draft"
	exec "$py" tests/exact/gpu/test_draft.py build/tieops-draft "$@" ;;
kernels120)
	[ -n "${BUILT:-}" ] || { sh scripts/gpu/ops.sh > /dev/null; sh scripts/gpu/ops_sm120.sh > /dev/null; }
	TRACE_DATA=1 TRACE_SMS=82 sh scripts/gpu/trace/link120.sh ops "$top/build/tieops-draft120"
	export CODE="$top/build/gpu/ops/tieops"
	exec "$py" tests/exact/gpu/test_draft.py build/tieops-draft120 "$@" ;;
switch)
	sh scripts/gpu/vfio.sh nvidia-linux > /dev/null
	for x in 86 70; do sh scripts/gpu/trace/link.sh "gpu$x" "$top/build/tie-gpu$x"; done
	TRACE_FB_MB=32000 TRACE_SMS=82 sh scripts/gpu/trace/link.sh gpu120 "$top/build/tie-gpu120"	# (an RTX PRO 4500's)
	TRACE_SMS=142 sh scripts/gpu/trace/link.sh gpu86 "$top/build/tie-gpu86-l40s"
	exec "$py" gpu/vfio/draft_test.py --gpu build/tie-gpu86 --l40s build/tie-gpu86-l40s --volta build/tie-gpu70 --blackwell build/tie-gpu120 --server build/server/server ;;
*)	echo "draft.sh: kernels, kernels120 or switch" >&2; exit 2 ;;
esac
