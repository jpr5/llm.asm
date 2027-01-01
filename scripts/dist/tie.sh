#!/bin/sh
# tie.sh ARGS -- build/tie ARGS with the release's variables: VERSION and the others of server/internal/settings/settings.tsv that have
# "scripts" beside them are TIE_VERSION and so on for tie.
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
for n in $(awk -F '\t' '$1 ~ /^TIE_[A-Z_]+$/ && "," $2 "," ~ /,scripts,/ { print $1 }' "$REPO/server/internal/settings/settings.tsv"); do
	if v=$(printenv "${n#TIE_}") && [ -n "$v" ]; then export "$n=$v"; fi
done
exec "$REPO/build/tie" "$@"
