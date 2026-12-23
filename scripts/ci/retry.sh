#!/bin/sh
# retry.sh CMD... -- run a command again when it fails: RETRIES times in all
# (default 4), after 10, 20, 40 ... seconds. For transfers and registry calls
# that a dropped connection can break and that may safely run twice. The last
# failure's exit status is the script's.
set -u
[ $# -ge 1 ] || { echo "usage: retry.sh CMD..." >&2; exit 2; }
N=1 PAUSE=10
while :; do
	RC=0
	"$@" || RC=$?
	[ "$RC" -ne 0 ] || exit 0
	if [ "$N" -ge "${RETRIES:-4}" ]; then
		echo "retry.sh: $1 failed $N times, last exit status $RC" >&2
		exit "$RC"
	fi
	echo "retry.sh: $1 failed (exit status $RC, try $N of ${RETRIES:-4}), again in $PAUSE s" >&2
	sleep "$PAUSE"
	N=$((N + 1)) PAUSE=$((PAUSE * 2))
done
