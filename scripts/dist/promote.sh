#!/bin/sh
# promote.sh [--dry-run] ROW KIND -- point the moving tags at the signed
# digest, in the canonical repository and in every mirror:
#   KIND-ROW            e.g. server-qwen3-0.6b-q8_0
#   KIND-MODEL          e.g. server-qwen3-0.6b, for the Q8_0 row of a model only
# The version tag is left alone, and so are the moving ones while a newer
# release is out (newest-release.sh; NEWEST=yes or no answers it by hand):
# a fix release of an older line does not move them back. verify.sh must pass first (SKIP_VERIFY=1
# leaves that out). TAG_TOOL=crane (default) or imagetools.
# ALSO_ATTEST=1: the same image under the names with -attest at the end, too, the version's
# among them. Up to v0.9.1 those were images of their own, beside ones that had no
# attestation in them, and people pull by these names.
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
also=
case ${ALSO_ATTEST:-0} in 0) ;; 1) [ "$KIND" = server ] || die "ALSO_ATTEST=1 is for a server image"; also=1 ;; *) die "ALSO_ATTEST is 0 or 1" ;; esac
point() {  # point IMAGE@DIGEST TAG
	case $TAG_TOOL in
	crane) run crane tag "$1" "$2" ;;
	imagetools) run docker buildx imagetools create -t "${1%@*}:$2" "$1" ;;
	esac
}
checked() {  # checked IMAGE@DIGEST
	[ -z "${SKIP_VERIFY:-}" ] || return 0
	if [ -n "$DRY_RUN" ]; then say "+ $(q sh "$DIST/verify.sh" "$1")"; else sh "$DIST/verify.sh" "$1" >/dev/null || die "$1 does not verify: tags not moved"; fi
}
if [ -n "$also" ]; then
	T_MOVING="$T_MOVING $(printf '%s' "$T_MOVING" | sed 's/ /-attest /g; s/$/-attest/')"
	for R in $REFS; do      # the version's: on another image it isn't moved
		HAS=; [ -n "$DRY_RUN" ] || HAS=$(sh "$REPO/scripts/ci/tag-digest.sh" "${R%@*}:$T_VERSION-attest") || die "cannot read $T_VERSION-attest"
		case $HAS in
		"${R##*@}") ;;
		sha256:*) die "${R%@*}:$T_VERSION-attest is another image: not moved" ;;
		*) checked "$R"; point "$R" "$T_VERSION-attest" ;;
		esac
	done
fi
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
	checked "$R"
	for T in $T_MOVING; do point "$R" "$T"; done
done
