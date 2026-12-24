#!/bin/sh
# signed-ref.sh REGISTRY/NAME:TAG ... -- each image with the digest that its tag has now,
# REGISTRY/NAME:TAG@sha256:..., once cosign finds that digest signed by this repository's
# release.yml or gpu-container.yml at the very ref that this run is of ($GITHUB_REF).
#
# The release's program `tie` is built with digests out of the registry, and signed. A tag can
# be moved by whoever may write to the registry; the signature can't be made there. So
# what goes into tie is looked up through this. An image that isn't signed stops it.
#   SOURCE_URL, GITHUB_REF   whose workflow, and at which ref
. "$(dirname "$0")/config.sh"
[ $# -ge 1 ] || die "usage: signed-ref.sh REGISTRY/NAME:TAG ..."
[ -n "${SOURCE_URL:-}" ] && [ -n "${GITHUB_REF:-}" ] || die "signed-ref.sh needs SOURCE_URL and GITHUB_REF"
need_tool cosign; need_tool crane
ID="^$(printf '%s/.github/workflows/(release|gpu-container).yml@%s' "$SOURCE_URL" "$GITHUB_REF" | sed 's/[.]/\\./g')\$"
for R; do
	case $R in *@*|*[!A-Za-z0-9:/._-]*) die "$R: want REGISTRY/NAME:TAG" ;; */*:*) ;; *) die "$R: want REGISTRY/NAME:TAG" ;; esac
	D=$(sh "$REPO/scripts/ci/tag-digest.sh" "$R")
	case $D in sha256:*) ;; *) die "$R: no such image" ;; esac
	sh "$REPO/scripts/ci/retry.sh" cosign verify "${R%:*}@$D" --certificate-identity-regexp "$ID" \
		--certificate-oidc-issuer https://token.actions.githubusercontent.com > /dev/null ||
		die "$R: $D is not signed by this release"
	printf '%s@%s\n' "$R" "$D"
done
