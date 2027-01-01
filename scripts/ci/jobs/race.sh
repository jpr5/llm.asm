#!/bin/bash
# race.sh server | attest | 0..5, and with .0 to .3 behind it a quarter of that: the Go server and its tools under the race detector, against the engine on a generated model;
# attest: of the server built with attestation, the tests that the other build doesn't have, and those of proofs, receipts and TLS; N: every sixth of tie's tests, from the Nth
set -eu
cd "$(dirname "$0")/../../.."
what=$1 quarter=; cd server
case "$what" in *.[0-3]) quarter=${what#*.} what=${what%.*} ;; esac
share() { if [ -n "$quarter" ]; then awk -v q="$quarter" 'NR % 4 == q'; else cat; fi; }
export ASMLLM_ENGINE=$PWD/../build/asm-llm ASMLLM_MODEL=$PWD/../build/synth/synth-s1-v2.asmbin CGO_ENABLED=1
# (not the tests that start hundreds of programs: they run without -race elsewhere)
case "$what" in
[0-5])
  go test -race -c -o tie.test ./cmd/tie
  (cd cmd/tie && ../../tie.test -test.list . | grep '^\(Test\|Fuzz\|Example\)' | grep -Ev '^(TestCheck|TestVerify|TestReplaySays|TestReplayNotes|TestReplayNotRun|TestBuildRefusals)$' | sort) > all.txt
  awk -v n="$what" 'NR % 6 == n' all.txt | share > mine.txt
  echo "$(wc -l < mine.txt) of $(wc -l < all.txt) tests"; [ -s mine.txt ]
  (cd cmd/tie && ../../tie.test -test.count=1 -test.timeout 30m -test.v -test.run "^($(paste -s -d '|' ../../mine.txt))$") > log.txt 2>&1 || { grep -v '^=== \|^ *--- PASS' log.txt | tail -n 200; exit 1; }
  # (as scripts/ci/skips.py reads them: the test and, after it, what it said)
  awk '/^=== /{h=""; next} /^ *--- SKIP/{sub(/ \([0-9.]*s\)$/, ""); sub(/^ */, ""); print $0 ": " h; h=""; next} {sub(/^ */, ""); h=h (h == "" ? "" : " ") $0}' log.txt
  grep -c '^--- PASS' log.txt; grep '^--- PASS' log.txt | sed 's/.*: \(.*\) (\(.*\)s)/\2 \1/' | sort -rn | head -n 12 ;;
server) all=$(go list ./...)       # (by itself: a failure in front of a | would be an empty list)
  case "$quarter" in
  '') python3 ../scripts/ci/skips.py go test -race -count=1 -timeout 30m $(echo "$all" | grep -v '/cmd/tie$') ;;
  0) python3 ../scripts/ci/skips.py go test -race -count=1 -timeout 30m $(echo "$all" | grep -v '/cmd/tie$' | grep -vx "$(go list .)") ;;
  *) t=$(mktemp -d); trap 'rm -rf "${t:?}"' EXIT       # (the server's own package takes longer than all others together: a third of its tests each)
    go test -race -list . . > "$t/list"; grep '^\(Test\|Fuzz\|Example\)' "$t/list" | sort | awk -v q="$quarter" 'NR % 3 == q - 1' > "$t/mine"
    echo "$(wc -l < "$t/mine") tests"; [ -s "$t/mine" ]
    python3 ../scripts/ci/skips.py go test -race -count=1 -timeout 30m -run "^($(paste -s -d '|' "$t/mine"))$" . ;;
  esac ;;
attest)
  t=$(mktemp -d); trap 'rm -rf "${t:?}"' EXIT
  go test -list . . > "$t/list"; grep '^\(Test\|Fuzz\|Example\)' "$t/list" | sort > "$t/plain"
  go test -tags attest -list . . > "$t/list"; grep '^\(Test\|Fuzz\|Example\)' "$t/list" | sort > "$t/attest"
  { comm -13 "$t/plain" "$t/attest"; grep -E 'Attest|Proof|Prov|Nonce|TLS|Receipt|Evidence|Confidential|TPM' "$t/attest"; } | sort -u > "$t/mine"
  echo "$(wc -l < "$t/mine") of $(wc -l < "$t/attest") tests"; [ -s "$t/mine" ]
  python3 ../scripts/ci/skips.py go test -race -count=1 -timeout 30m -tags attest -run "^($(paste -s -d '|' "$t/mine"))$" . ;;
*) echo "race.sh: server, attest or 0..5, with .0 to .3 behind it for a quarter" >&2; exit 2 ;;
esac
