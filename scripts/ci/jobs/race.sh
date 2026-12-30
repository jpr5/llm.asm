#!/bin/bash
# race.sh server | 0..5: the Go server and its tools under the race detector, against the engine on a generated model; N: every
# sixth of tie's tests, from the Nth
set -eu
cd "$(dirname "$0")/../../.."
what=$1; cd server
export ASMLLM_ENGINE=$PWD/../build/asm-llm ASMLLM_MODEL=$PWD/../build/synth/synth-s1-v2.asmbin CGO_ENABLED=1
# (not the tests that start hundreds of programs: they run without -race elsewhere)
case "$what" in
[0-5])
  go test -race -c -o tie.test ./cmd/tie
  (cd cmd/tie && ../../tie.test -test.list . | grep '^\(Test\|Fuzz\|Example\)' | grep -Ev '^(TestCheck|TestVerify|TestReplaySays|TestReplayNotes|TestReplayNotRun|TestBuildRefusals)$' | sort) > all.txt
  awk -v n="$what" 'NR % 6 == n' all.txt > mine.txt
  echo "$(wc -l < mine.txt) of $(wc -l < all.txt) tests"; [ -s mine.txt ]
  (cd cmd/tie && ../../tie.test -test.count=1 -test.timeout 30m -test.v -test.run "^($(paste -s -d '|' ../../mine.txt))$") > log.txt 2>&1 || { grep -v '^=== \|^ *--- PASS' log.txt | tail -n 200; exit 1; }
  grep -c '^--- PASS' log.txt; grep '^--- PASS' log.txt | sed 's/.*: \(.*\) (\(.*\)s)/\2 \1/' | sort -rn | head -n 12 ;;
*)
  go test -race -count=1 -timeout 30m $(go list ./... | grep -v '/cmd/tie$')
  go test -race -count=1 -timeout 30m -tags attest . ;;
esac
