#!/bin/sh
# signed-expect.sh FILE ... -- is each of these files what this release's own run signed?  IMG.expect.json, IMG.azure.txt, IMG.gcp.txt
#
# What an image without an operating system has to prove, and what the clouds call it, is built into the release's program `tie`, which is signed.  The files come from the
# jobs that built the images, as artifacts of the run, and any job of a run can put one there.  A signature can't be put there: raw-image.sh
# (the names: the job that published the image) signs the file, and attaches the signature to the draft release.  One that isn't signed by release.yml at the very ref of this run stops it.
#   SOURCE_URL, GITHUB_REF, VERSION   whose workflow, at which ref, and which release
#   GITHUB_SHA                        if set: signed by a run of this very commit
. "$(dirname "$0")/config.sh"
[ $# -ge 1 ] || die "usage: signed-expect.sh IMG.expect.json|IMG.azure.txt|IMG.gcp.txt ..."
[ -n "${SOURCE_URL:-}" ] && [ -n "${GITHUB_REF:-}" ] && [ -n "${VERSION:-}" ] || die "signed-expect.sh needs SOURCE_URL, GITHUB_REF and VERSION"
need_tool cosign; need_tool gh
ID="^$(printf '%s/.github/workflows/release.yml@%s' "$SOURCE_URL" "$GITHUB_REF" | sed 's/[.]/\\./g')\$"
D=$(mktemp -d); trap 'rm -rf "${D:?}"' EXIT
for F; do
	N=$(basename -- "$F")
	case $N in *[!A-Za-z0-9._-]*|-*) die "$F: no name of an image's file" ;; *"-v$VERSION-"*.img.expect.json|*"-v$VERSION-"*.img.azure.txt|*"-v$VERSION-"*.img.gcp.txt) ;; *) die "$F is of no image of version $VERSION" ;; esac
	[ -f "$F" ] || die "no such file: $F"
	sh "$REPO/scripts/ci/retry.sh" gh release download "v$VERSION" --repo "${SOURCE_URL#https://github.com/}" --pattern "$N.sigstore.json" --dir "$D" --clobber ||
		die "$N: the release has no signature of it"
	SAID=$(cosign verify-blob --bundle "$D/$N.sigstore.json" --certificate-identity-regexp "$ID" --certificate-oidc-issuer https://token.actions.githubusercontent.com \
		${GITHUB_SHA:+--certificate-github-workflow-sha "$GITHUB_SHA"} "$F" 2>&1) || { printf '%s\n' "$SAID" >&2; die "$N is not what this release signed"; }
	printf '%s\n' "$SAID" | grep -qx 'Verified OK' || die "$N: cosign did not say that it verified it"
	say "$N: signed by this release"
done
