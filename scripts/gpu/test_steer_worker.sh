#!/bin/sh
# test_steer_worker.sh -- a steering file in the GPU container (docs/STEERING.md), without a GPU: gpu/vfio/steer_test.py on the worker
# (tie-gpu --steer) and the server with the GPU images' tags, against a build whose GPU is none (scripts/gpu/null_linux.sh).  The op
# runtime, the frames and the plan's way are the real ones; the tokens mean nothing.  Neither root nor a hugepage.
# Needs what bm.sh needs, Go, and python3 with numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
make -s build/tie
(cd server && CGO_ENABLED=0 go build -trimpath -tags gpu,attest,nofetch -o "$m/server" .)
BM_FAMFLAGS="-DNULL_SMS=80" sh scripts/gpu/null_linux.sh > "$m/null.log" 2>&1 || { tail -20 "$m/null.log"; exit 1; }
cp build/gpu/vfio/null-linux/tie-gpu "$m/tie-gpu"
gg=${GGUF_DIR:-$m}
[ -f "$gg/synth-g2-q4k.gguf" ] || python3 aarch64/tests/gen_gguf.py --out "$gg" > /dev/null
[ "$gg" != "$m" ] || python3 tests/exact/gpu/gen_fam_gguf.py --out "$gg" --only synth-ink-g3.gguf > /dev/null
mkdir "$m/plans"
python3 tests/steer/gpu_plans.py build/tie "$m/plans"
python3 gpu/vfio/steer_test.py "$m/tie-gpu" "$gg/synth-g2-q4k.gguf" "$m/plans" --server "$m/server"
# the same engine as an image without an operating system, against that worker and server: IMAGE=yes, needs QEMU, mtools and mkfs.fat
[ -z "${IMAGE:-}" ] || python3 tests/steer/image_test.py --no-gpu --arch x86 --fw "${BMX_FW:-/usr/share/OVMF/OVMF_CODE_4M.fd}" --qemu "${BMX_QEMU:-qemu-system-x86_64}" \
	--efi build/gpu/bm/null/BOOTX64.EFI --linux "$m/tie-gpu" --go-server "$m/server" --tie build/tie --model "$gg/synth-g2-q4k.gguf"
