#!/bin/sh
# test_blackwell.sh -- the GPU container's engine on a Blackwell card, without
# one (gpu/vfio/blackwell_test.py): tie-gpu of the nvidia-linux family linked
# against the tracing NVRM as such a card. It takes the sm120 pack by itself,
# refuses exact mode, and its launches are tieops'. The same program on a Hopper
# GPU: it has no kernels for one, and says so. Needs what vfio.sh needs, python3
# with numpy; x86-64 Linux.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
sh scripts/gpu/vfio.sh nvidia-linux
sh scripts/gpu/trace/link.sh gpu120 build/tie-gpu120
sh scripts/gpu/trace/link120.sh ops build/tieops120
[ -f build/gguf/synth-g4-mix.gguf ] || python3 aarch64/tests/gen_gguf.py --out build/gguf > /dev/null
python3 scripts/gpu/check_container.py --program build/gpu/vfio/nvidia-linux/tie-gpu
sh scripts/gpu/trace/link.sh gpu90 build/tie-gpu90-shipped
python3 gpu/vfio/hopper_test.py --shipped build/tie-gpu90-shipped
sh scripts/gpu/trace/link.sh gpucc build/tie-gpucc	# and on a GPU in confidential mode it says that, not a number alone
! build/tie-gpucc -m build/gguf/synth-g4-mix.gguf -c auto -t 1 --exact --worker < /dev/null 2> build/gpucc.err
grep "GPU in confidential mode, which this program can't use" build/gpucc.err
exec python3 gpu/vfio/blackwell_test.py
