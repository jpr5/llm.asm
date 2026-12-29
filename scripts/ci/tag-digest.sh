#!/bin/sh
# tag-digest.sh REF -- the digest behind an image reference, with crane. Prints
# nothing when the registry says there is no such tag. Any other failure (a
# dropped connection, a login, a busy registry) is tried again, and then fails:
# it does not mean that the tag is free. Only the answer about this very
# manifest counts, and only crane's last one: the server that gives out logins can say 404, too.
set -eu
[ $# -eq 1 ] || { echo "usage: tag-digest.sh REF" >&2; exit 2; }
NAME=${1#*/}
case $NAME in *@*) TAG=${NAME#*@} NAME=${NAME%%@*} ;; *:*) TAG=${NAME##*:} NAME=${NAME%:*} ;; *) TAG=latest ;; esac
ERR=$(mktemp "${TMPDIR:-/tmp}/tag-digest.XXXXXX")
trap 'rm -f "$ERR"' EXIT
for PAUSE in 5 10 20 0; do
	if D=$(crane digest "$1" 2> "$ERR"); then printf '%s\n' "$D"; exit 0; fi
	if grep '^Error: ' "$ERR" | grep -F "/v2/$NAME/manifests/$TAG: " | grep -q ': \(MANIFEST_UNKNOWN\|NAME_UNKNOWN\|unexpected status code 404\)'; then exit 0; fi
	[ "$PAUSE" = 0 ] || sleep "$PAUSE"
done
cat "$ERR" >&2
echo "tag-digest.sh: cannot tell whether $1 exists" >&2
exit 1
