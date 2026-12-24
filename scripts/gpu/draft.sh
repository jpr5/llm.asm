#!/bin/sh
# draft.sh kernels [CASES...] | switch -- Qwen4's drafting without a GPU (docs/QWEN4.md "Drafting"):
#   kernels  every token's logits as without drafts, on the emulator (tests/exact/gpu/test_draft.py)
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
switch)
	sh scripts/gpu/vfio.sh nvidia-linux > /dev/null
	for x in 86 70 120; do sh scripts/gpu/trace/link.sh "gpu$x" "$top/build/tie-gpu$x"; done
	exec "$py" gpu/vfio/draft_test.py --gpu build/tie-gpu86 --volta build/tie-gpu70 --blackwell build/tie-gpu120 --server build/server/server ;;
*)	echo "draft.sh: kernels or switch" >&2; exit 2 ;;
esac
