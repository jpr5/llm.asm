#!/bin/sh
# test_slots_server.sh [arguments of gpu/vfio/slots_server_test.py] -- several requests at a time, from the HTTP API to the
# model engine's passes, at random and without a GPU: the Go server in front of the container's worker, whose answers a test's
# model writes (gpu/bm/runtime/ops/null_model.inc) with a millisecond a pass.  And slots_test.py with those answers: the tokens
# that each request has alone.  About two minutes, no part over one.  Neither root nor a hugepage.  Needs what bm.sh needs, Go, and python3 with numpy.
# SLOTS_DIR: a folder with synth-g4-turns.gguf and synth-q3-tools.gguf (else they are made).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
make -s build/server/server
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
gg=${SLOTS_DIR:-$m}
[ -f "$gg/synth-g4-turns.gguf" ] || python3 aarch64/tests/gen_gguf.py --out "$gg" > /dev/null
# (its vocabulary has <tool_call>)
[ -f "$gg/synth-q3-tools.gguf" ] || python3 tests/exact/gpu/gen_fam_gguf.py --out "$gg" --only synth-q3-tools.gguf > /dev/null
OPS_TEST=-DNULL_MODEL BM_FAMFLAGS="-DNULL_SMS=80 -DNULL_WAIT_US=1000" sh scripts/gpu/null_linux.sh
cp build/gpu/vfio/null-linux/tie-gpu "$m/tie-gpu"
# (nothing of the test left in the objects)
rm -rf build/gpu/bm/null build/gpu/vfio/null-linux
rm -f build/gpu/ops/stamp build/gpu/ops/prog.o build/gpu/ops/tops.elf build/gpu/ops/tops.blob build/gpu/ops/tieops
CTX=1536 QUIET=1 python3 gpu/vfio/slots_test.py "$m/tie-gpu" "$gg/synth-q3-tools.gguf" --slots 4 --card
QUIET=1 python3 gpu/vfio/slots_test.py "$m/tie-gpu" "$gg/synth-g4-turns.gguf" --slots 4 --card --sure --fast
python3 gpu/vfio/slots_server_test.py --server build/server/server --gpu "$m/tie-gpu" --model "$gg/synth-q3-tools.gguf" "$@"
[ $# -gt 0 ] || python3 gpu/vfio/cache_default_test.py --server build/server/server --gpu "$m/tie-gpu" --model "$gg/synth-q3-tools.gguf"
