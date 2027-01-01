#!/bin/sh
# fuzz.sh SECONDS: every Go fuzz target of server/, for SECONDS each. Exit 1 if one found
# something; its input is then under testdata/fuzz/ beside the test.
set -u
S=${1:?seconds for each target}
cd "$(dirname "$0")/../../server" || exit 1
rc=0 n=0
for f in $(grep -rlE '^func Fuzz' --include='*_test.go' . | sort); do
	for t in $(sed -n 's/^func \(Fuzz[A-Za-z0-9_]*\)(.*/\1/p' "$f"); do
		echo "== $(dirname "$f") $t"
		n=$((n + 1))
		go test -run '^$' -fuzz "^$t\$" -fuzztime "${S}s" "$(dirname "$f")" || rc=1
	done
done
[ "$n" -gt 0 ] || { echo "fuzz.sh: no fuzz target found" >&2; exit 1; }
exit $rc
