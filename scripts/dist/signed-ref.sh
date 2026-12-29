#!/bin/sh
# signed-ref.sh REGISTRY/NAME:TAG ... -- each image with the digest that its tag has now,
# REGISTRY/NAME:TAG@sha256:..., once cosign finds that digest signed by this repository's
# release.yml or gpu-container.yml at the very ref that this run is of ($GITHUB_REF), and
# the signed image says that it is the one of that tag.
#
# The release's program `tie` is built with digests out of the registry, and signed. A tag can
# be moved by whoever may write to the registry; the signature can't be made there. So
# what goes into tie is looked up through this. An image that isn't signed stops it, and so
# does one of the same release under another's tag: the label org.opencontainers.image.ref.name
# of each of its platforms, which the signature covers, is the tag it was built for (kind,
# model row, version, -attest).
#   SOURCE_URL, GITHUB_REF   whose workflow, and at which ref
#   GITHUB_SHA               if set: signed by a run of this very commit
. "$(dirname "$0")/config.sh"
[ $# -ge 1 ] || die "usage: signed-ref.sh REGISTRY/NAME:TAG ..."
[ -n "${SOURCE_URL:-}" ] && [ -n "${GITHUB_REF:-}" ] || die "signed-ref.sh needs SOURCE_URL and GITHUB_REF"
need_tool cosign; need_tool crane
ID="^$(printf '%s/.github/workflows/(release|gpu-container).yml@%s' "$SOURCE_URL" "$GITHUB_REF" | sed 's/[.]/\\./g')\$"
RETRY="$REPO/scripts/ci/retry.sh"
for R; do
	case $R in *@*|*[!A-Za-z0-9:/._-]*) die "$R: want REGISTRY/NAME:TAG" ;; */*:*) ;; *) die "$R: want REGISTRY/NAME:TAG" ;; esac
	D=$(sh "$REPO/scripts/ci/tag-digest.sh" "$R")
	case $D in sha256:*) ;; *) die "$R: no such image" ;; esac
	sh "$RETRY" cosign verify "${R%:*}@$D" --certificate-identity-regexp "$ID" \
		--certificate-oidc-issuer https://token.actions.githubusercontent.com \
		${GITHUB_SHA:+--certificate-github-workflow-sha "$GITHUB_SHA"} > /dev/null ||
		die "$R: $D is not signed by this release"
	# by digest from here on, which crane checks: the index, then the settings of each platform's image
	M=$(sh "$RETRY" crane manifest "${R%:*}@$D") || die "$R: cannot read $D"
	PLATFORMS=$(printf '%s' "$M" | python3 -c '
import json, sys
print("\n".join(m["digest"] for m in json.load(sys.stdin)["manifests"] if m.get("platform", {}).get("os") == "linux"))') || die "$R: $D is no index"
	[ -n "$PLATFORMS" ] || die "$R: $D has no image for Linux"
	for P in $PLATFORMS; do
		C=$(sh "$RETRY" crane config "${R%:*}@$P") || die "$R: cannot read $P"
		IS=$(printf '%s' "$C" | python3 -c '
import json, sys
print(((json.load(sys.stdin).get("config") or {}).get("Labels") or {}).get("org.opencontainers.image.ref.name", ""))') || die "$R: cannot read $P"
		[ "$IS" = "${R##*:}" ] || die "$R: $D is this release's, but it was built as '$IS': the tag is on another image"
	done
	printf '%s@%s\n' "$R" "$D"
done
