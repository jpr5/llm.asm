#!/bin/sh
# test_cc.sh -- the Blackwell engine on a card in confidential mode, which the
# Go server owns (docs/GPU-CC.md), against the model of such a card
# (make test-gpu-cc, which makes the test models first).
set -eu
cd "$(dirname "$0")/../.."
sh scripts/gpu/cc.sh				# the worker of the server's; builds over the next one
sh scripts/gpu/ops_sm120.sh
TRACE_DATA=1 sh scripts/gpu/trace/link120.sh ops build/gpu/ops_sm120/trace
log=$PWD/build/gpu/cc-test.log
rc=0
(cd server && go test -count=1 -v ./internal/gpucc/...) > "$log" 2>&1 || rc=$?
grep -E '^(ok|FAIL|---|panic)|_test.go' "$log" || true
if grep -q -- '--- SKIP' "$log"; then echo "test_cc: a test was left out"; exit 1; fi
exit $rc
