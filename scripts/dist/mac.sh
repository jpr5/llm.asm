#!/bin/sh
# mac.sh [--dry-run] -- the Mac download of a release: TIE on the Apple GPU,
# PROJECT-vVERSION-macos-arm64.tar.gz (scripts/metal/package.sh, without a model).
#   STEPS="build" (default), or any of: build sign upload
# build    build/dist/mac/NAME.tar.gz and .tar.gz.sha256 (macOS, Apple silicon,
#          Xcode with the Metal toolchain, nasm, Go)
# sign     cosign sign-blob -> .tar.gz.sigstore.json (keyless in the release
#          workflow, or COSIGN_KEY as in sign.sh)
# upload   the three files to the release vVERSION of $GH_REPO (default: the
#          repository of SOURCE_URL), once verify.sh --raw passes. On a draft,
#          files of the same name are replaced; on a published release refused.
. "$(dirname "$0")/config.sh"
[ $# -eq 0 ] || die "usage: mac.sh [--dry-run]   (STEPS=\"build sign upload\")"
dist_names; dist_version; cert_identity
: "${STEPS:=build}"
NAME="$PROJECT-v$VERSION-macos-arm64"
TGZ="$REPO/build/dist/mac/$NAME.tar.gz"
for S in $STEPS; do
	case $S in build|sign|upload) ;; *) die "STEPS: build, sign, upload" ;; esac
done

step_build() {
	need_var COPYRIGHT_NOTICE "the copyright line of this project's own code, e.g. 'Copyright (c) 2026 NAME'"
	dist_revision
	run mkdir -p "$REPO/build/dist/mac"
	run env "OUT=$REPO/build/dist/mac/$NAME" "VERSION=$VERSION" "COPYRIGHT_NOTICE=$COPYRIGHT_NOTICE" \
		sh "$REPO/scripts/metal/package.sh"
	if [ -n "$DRY_RUN" ]; then say "+ write $TGZ.sha256"; return 0; fi
	printf '%s  %s\n' "$(sha256_of "$TGZ")" "$NAME.tar.gz" > "$TGZ.sha256"
	say "$TGZ: $(wc -c < "$TGZ" | tr -d ' ') bytes, sha256 $(cut -d ' ' -f 1 < "$TGZ.sha256")"
}

step_sign() {
	need_tool cosign
	[ -n "$DRY_RUN" ] || [ -f "$TGZ" ] || die "no $TGZ: run the build step first"
	if [ -n "${COSIGN_KEY:-}" ]; then
		for _f in "$TGZ" "$TGZ.sha256"; do retry cosign sign-blob --yes --key "$COSIGN_KEY" --bundle "$_f.sigstore.json" "$_f"; done
	elif [ -n "${ACTIONS_ID_TOKEN_REQUEST_URL:-}" ] || [ -n "${KEYLESS_INTERACTIVE:-}" ] || [ -n "$DRY_RUN" ]; then
		for _f in "$TGZ" "$TGZ.sha256"; do retry cosign sign-blob --yes --bundle "$_f.sigstore.json" "$_f"; done
	else
		die "keyless signing needs the OIDC token of a GitHub Actions run; set COSIGN_KEY, or KEYLESS_INTERACTIVE=1"
	fi
}

step_upload() {
	need_tool gh
	: "${GH_REPO:=${SOURCE_URL#https://github.com/}}"
	case $GH_REPO in *://*) die "SOURCE_URL is not on github.com: set GH_REPO=OWNER/NAME" ;; esac
	CLOBBER=""
	if [ -z "$DRY_RUN" ]; then
		[ -f "$TGZ.sigstore.json" ] || die "no $TGZ.sigstore.json: run the sign step first"
		sh "$DIST/verify.sh" --raw "$TGZ" > /dev/null || die "$TGZ does not match its checksum or signature"
		_draft=$(gh release view "v$VERSION" --repo "$GH_REPO" --json isDraft --jq .isDraft) || die "no release v$VERSION in $GH_REPO"
		[ "$_draft" != true ] || CLOBBER=--clobber
	fi
	# shellcheck disable=SC2086
	retry gh release upload "v$VERSION" --repo "$GH_REPO" $CLOBBER "$TGZ" "$TGZ.sha256" "$TGZ.sigstore.json" "$TGZ.sha256.sigstore.json"
}

for S in $STEPS; do "step_$S"; done
