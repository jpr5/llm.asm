#!/bin/sh
# newest-release.sh -- is VERSION the newest release? Prints yes, or no when a
# release with a higher number is published on GitHub (drafts and names that
# are not vX.Y.Z do not count). A fix release of an older line, or an old
# release's job run again, must not move what follows the newest release: the
# moving container tags (promote.sh), GitHub's "latest" (the release workflow)
# and the Compute Engine image family (publish-gcp.sh). Each asks when it is
# about to, not once at the start: another release may be out by then.
#
#   GH_REPO    the repository, OWNER/NAME (default: from SOURCE_URL)
#   NEWEST     yes or no: the answer, without asking (by hand)
#
# No answer from GitHub is an error (exit status 1), not a yes.
. "$(dirname "$0")/config.sh"
[ $# -eq 0 ] || die "usage: newest-release.sh   (VERSION, GH_REPO, NEWEST)"
case ${NEWEST:-} in yes|no) say "$NEWEST"; exit 0 ;; '') ;; *) die "NEWEST is yes, no or unset" ;; esac
dist_version
: "${GH_REPO:=${SOURCE_URL:-}}"
GH_REPO=${GH_REPO#https://github.com/}
case $GH_REPO in */*/*|*:*|'') die "set GH_REPO=OWNER/NAME, or NEWEST=yes or no" ;; */*) ;; *) die "GH_REPO=$GH_REPO is not OWNER/NAME" ;; esac
need_tool gh "or NEWEST=yes or no"
OUT=$(sh "$REPO/scripts/ci/retry.sh" gh api --paginate "repos/$GH_REPO/releases?per_page=100" \
      --jq '.[] | select(.draft | not) | .tag_name') || die "cannot read the releases of $GH_REPO: whether $VERSION is the newest is not known"
printf '%s\n' "$OUT" | awk -v me="$VERSION" '
	BEGIN { sub(/-.*/, "", me); split(me, m, ".") }
	/^v[0-9]+\.[0-9]+\.[0-9]+$/ {
		split(substr($0, 2), x, ".")
		for (i = 1; i <= 3; i++) if (x[i] + 0 != m[i] + 0) { if (x[i] + 0 > m[i] + 0) higher = 1; break }
	}
	END { print higher ? "no" : "yes" }'
