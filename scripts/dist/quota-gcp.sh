#!/bin/sh
# quota-gcp.sh ROW... -- is there room in the Google Cloud project for the
# release's images? Compute Engine allows so many images per project (quota
# IMAGES), and a release adds its own before prune-gcp.sh deletes the oldest
# ones. The release workflow asks before anything is built; without room the
# release would stop after hours, with everything else published to the draft.
#
#   GCP_PROJECT   the project that holds the images (required)
#   VERSION       the release: images of it that are there already count as made
#   KEEP          release versions kept per family (default 10), for the advice
#
# Changes nothing. Exit status 1: no room. A quota that cannot be read is a
# warning, not a failure.
. "$(dirname "$0")/config.sh"
[ $# -ge 1 ] || die "usage: quota-gcp.sh ROW..."
: "${PROJECT:=tie}" "${KEEP:=10}"
check_name PROJECT "$PROJECT"
dist_version
need_var GCP_PROJECT "the Google Cloud project id that holds the images"
need_tool gcloud "the Google Cloud CLI"
NAMES=""
for A in "$@"; do
	row "$A"
	has_form raw || continue
	for P in $(printf '%s' "$R_PLATFORMS" | tr ',' ' '); do NAMES="$NAMES $(safe "$PROJECT-$ROW-v$VERSION-${P#linux/}")"; done
done
# shellcheck disable=SC2086
set -- $NAMES
[ $# -gt 0 ] || { say "no row with a raw image: no Compute Engine image to make"; exit 0; }
RAW=$#
Q=$(gcloud compute project-info describe --project "$GCP_PROJECT" --flatten='quotas[]' \
    --format='value(quotas.metric,quotas.limit,quotas.usage)' 2>/dev/null | awk '$1 == "IMAGES" { printf "%d %d\n", $2, $3 }') || Q=""
[ -n "$Q" ] || { say "::warning::cannot read the IMAGES quota of $GCP_PROJECT: whether this release's $RAW images fit is not known"; exit 0; }
LIMIT=${Q% *} USED=${Q#* }
HAVE=$(gcloud compute images list --project "$GCP_PROJECT" --no-standard-images --format='value(name)') || die "images list failed"
NEED=0
for N in "$@"; do printf '%s\n' "$HAVE" | grep -qxF "$N" || NEED=$((NEED + 1)); done
say "$GCP_PROJECT: $USED images of a quota of $LIMIT; this release makes $NEED more"
[ $((USED + NEED)) -gt "$LIMIT" ] || exit 0
SUPPORT=$(sh "$DIST/exact-support.sh" list | cut -f 1 | sort -u | grep -c . || true)
say "::error::the IMAGES quota of $GCP_PROJECT has room for $((LIMIT - USED)) images, and this release makes $NEED. Keeping $KEEP releases (DIST_IMAGE_KEEP) and $SUPPORT with support takes room for $(((KEEP + SUPPORT + 1) * RAW)) images while a release runs: raise the quota (IAM & Admin, Quotas, compute.googleapis.com/images), or keep fewer and run prune-gcp.sh first"
exit 1
