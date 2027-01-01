#!/bin/sh
# test_cc.sh -- the Blackwell engine on a card in confidential mode, which the
# Go server owns (docs/GPU-CC.md), against the model of such a card
# (make test-gpu-cc, which makes the test models first).
set -eu
cd "$(dirname "$0")/../.."
# small models of the families, for what each has the CPU write for a pass (card/engine_test.go, TestSameMemory)
for f in q35-g4 q35moe-f4 ll-g4; do
	[ -s build/gguf/synth-$f.gguf ] || python3 tests/exact/gpu/gen_fam_gguf.py --out build/gguf --only synth-$f.gguf > /dev/null
	[ -s build/gguf/synth-$f.gguf ]
done
[ -s build/gguf/qwen4-ud.gguf.ple ] || python3 tests/exact/models_test.py --lib-dir build/gguf/lib --save build/gguf --only qwen4-ud > /dev/null
sh scripts/gpu/cc.sh				# the worker of the server's; builds over the next one
sh scripts/gpu/ops_sm120.sh
# (TRACE_CC: with the kernels and buffers that the engine takes in this mode)
TRACE_CC=1 TRACE_DATA=1 sh scripts/gpu/trace/link120.sh ops build/gpu/ops_sm120/trace
# DMTF's libspdm, the other side in the tests of the session without NVIDIA's driver
if [ -z "${LIBSPDM_PEER:-}" ]; then
	LIBSPDM_PEER=$PWD/build/gpu/cc/libspdm-peer
	[ -x "$LIBSPDM_PEER" ] || sh server/internal/gpucc/spdm/testdata/libspdm/build.sh "$LIBSPDM_PEER"
fi
export LIBSPDM_PEER
# the same session for the no-OS image, in a Linux program
if [ -z "${CC_SESSION:-}" ]; then
	CC_SESSION=$PWD/build/gpu/cc/session/cc_test
	sh gpu/cc/session/build.sh fetch
	sh gpu/cc/session/build.sh test "$CC_SESSION"
fi
export CC_SESSION
log=$PWD/build/gpu/cc-test.log
rc=0
(cd server && go test -count=1 -v ./internal/gpucc/...) > "$log" 2>&1 || rc=$?
grep -E '^(ok|FAIL|---|panic)|_test.go' "$log" || true
if grep -q -- '--- SKIP' "$log"; then echo "test_cc: a test was left out"; exit 1; fi
exit $rc
