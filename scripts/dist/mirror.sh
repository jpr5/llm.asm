#!/bin/sh
# mirror.sh [--dry-run] ROW KIND -- copy the image build-push.sh pushed from
# the canonical registry to every repository in $MIRRORS, by digest, under
# the same version tag. The copy is the same manifest list with the same
# platform images and buildx attestations, byte for byte, so its digest is
# the canonical one; the script checks that and fails otherwise.
#   COPY_TOOL=crane (default) | skopeo | imagetools
#     crane       crane copy SRC@DIGEST DST:TAG
#     skopeo      skopeo copy --all --preserve-digests
#     imagetools  docker buildx imagetools create -t DST:TAG SRC@DIGEST
# A version tag that exists on a mirror with another digest is an error.
# Needs a login on each mirror (docker login / crane auth login; for ECR
# Public: aws ecr-public get-login-password --region us-east-1).
. "$(dirname "$0")/config.sh"
[ $# -eq 2 ] || die "usage: mirror.sh [--dry-run] ROW KIND"
row "$1"; KIND=$2
dist_names; dist_version; tags "$KIND"; digest "$KIND"
: "${COPY_TOOL:=crane}"
[ -n "$MIRRORS" ] || { say "MIRRORS is empty: nothing to mirror"; exit 0; }
case $COPY_TOOL in
crane) need_tool crane ;;
skopeo) need_tool skopeo ;;
imagetools) need_tool docker "with the buildx plugin" ;;
*) die "COPY_TOOL is crane, skopeo or imagetools" ;;
esac

digest_of() {  # digest_of REF: the manifest digest behind REF, empty if there is none
	case $COPY_TOOL in
	crane) sh "$REPO/scripts/ci/tag-digest.sh" "$1" ;;   # fails when the registry does not say
	skopeo)
		_m=$(mktemp -d "${TMPDIR:-/tmp}/mirror.XXXXXX")
		if skopeo inspect --raw "docker://$1" > "$_m/manifest" 2> "$_m/err"; then printf 'sha256:%s\n' "$(sha256_of "$_m/manifest")"
		elif ! grep -q 'reading manifest .*: \(manifest\|name\) unknown' "$_m/err"; then cat "$_m/err" >&2; rm -rf "$_m"; return 1; fi
		rm -rf "$_m" ;;
	imagetools) if tag_there "$1"; then printf '%s\n' "$HAVE"; fi ;;
	esac
}
copy() {  # copy SRC DST
	case $COPY_TOOL in
	crane) retry crane copy "$1" "$2" ;;
	skopeo) run skopeo copy --all --preserve-digests "docker://$1" "docker://$2" ;;
	imagetools) run docker buildx imagetools create -t "$2" "$1" ;;
	esac
}

SRC="$IMAGE_REPO@$DIGEST"
for M in $MIRRORS; do
	DST="$M:$T_VERSION"
	if [ -z "$DRY_RUN" ]; then
		HAVE=$(digest_of "$DST") || die "cannot tell whether $DST exists"
		if [ "$HAVE" = "$DIGEST" ]; then say "$DST is already $DIGEST"; continue; fi
		[ -z "$HAVE" ] || die "$DST exists with $HAVE, not $DIGEST: a version tag is not moved"
	fi
	copy "$SRC" "$DST"
	if [ -n "$DRY_RUN" ]; then
		say "+ check that $DST has digest $DIGEST"
	else
		# (ECR Public may not know the tag yet in the second after the copy: v0.8.9.  Another digest is an answer)
		for W in 2 5 10 20 40 60 0; do
			GOT=$(digest_of "$DST") || GOT=""
			[ -z "$GOT" ] && [ "$W" -gt 0 ] || break
			sleep "$W"
		done
		[ "$GOT" = "$DIGEST" ] || die "$DST has digest '$GOT' after the copy, expected $DIGEST"
		say "$DST = $DIGEST"
	fi
done
