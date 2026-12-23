#!/bin/sh
# promote.sh [--dry-run] ROW KIND -- point the moving tags at the signed
# digest, in the canonical repository and in every mirror:
#   KIND-ROW            e.g. server-qwen3-0.6b-q8_0
#   KIND-MODEL          e.g. server-qwen3-0.6b, for the Q8_0 row of a model only
# The version tag is left alone, and so are the moving ones while a newer
# release is out (newest-release.sh; NEWEST=yes or no answers it by hand):
# a fix release of an older line does not move them back. verify.sh must pass first (SKIP_VERIFY=1
# leaves that out). TAG_TOOL=crane (default) or imagetools.
. "$(dirname "$0")/config.sh"
[ $# -eq 2 ] || die "usage: promote.sh [--dry-run] ROW KIND"
row "$1"; KIND=$2
dist_names; dist_version; tags "$KIND"; digest "$KIND"
: "${TAG_TOOL:=crane}"
case $TAG_TOOL in
crane) need_tool crane ;;
imagetools) need_tool docker "with the buildx plugin" ;;
*) die "TAG_TOOL is crane or imagetools" ;;
esac
if [ -n "$DRY_RUN" ]; then
	say "+ $(q sh "$DIST/newest-release.sh")   # no: the moving tags stay where they are"
else
	N=$(sh "$DIST/newest-release.sh") || die "tags not moved"
	if [ "$N" = no ]; then
		say "a newer release than v$VERSION is out: $T_MOVING not moved"
		exit 0
	fi
fi
for R in $REFS; do
	if [ -z "${SKIP_VERIFY:-}" ]; then
		if [ -n "$DRY_RUN" ]; then say "+ $(q sh "$DIST/verify.sh" "$R")"; else sh "$DIST/verify.sh" "$R" >/dev/null || die "$R does not verify: tags not moved"; fi
	fi
	for T in $T_MOVING; do
		case $TAG_TOOL in
		crane) run crane tag "$R" "$T" ;;
		imagetools) run docker buildx imagetools create -t "${R%@*}:$T" "$R" ;;
		esac
	done
done
