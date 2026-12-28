#!/bin/sh
# quota-gcp.sh ROW... -- is there room in the Google Cloud project for the
# release's images? Compute Engine allows so many images per project (quota
# IMAGES), and a release adds its own before prune-gcp.sh deletes the oldest
# ones. The release workflow asks before anything is built; without room the
# release would stop after hours, with everything else published to the draft.
#
# Without room it looks at what prune-gcp.sh would delete once this release is
# out: the images past the newest KEEP releases, this one counted, and none
# that exact-support.tsv names. If the release fits without those, they go now
# (PUBLISH=yes; else it only says so). If it does not fit even then, nothing is
# deleted. So a full quota clears itself, and what goes early is what would go
# a few hours later; should the release fail, the oldest one's images are gone
# all the same (its raw images stay on its GitHub release).
#
#   GCP_PROJECT   the project that holds the images (required)
#   CVM_ROWS      rows whose image for confidential VMs the release makes too
#   VERSION       the release: images of it that are there already count as made
#   KEEP          release versions kept per row and architecture (default 10)
#   GPU_CC_ROWS   rows whose image for a GPU in confidential mode is made too (DIST_GPU_CC_ROWS)
#   EXACT_SUPPORT as for exact-support.sh
#   PUBLISH=yes   needed to delete anything
#
# Exit status 1: no room. A quota that cannot be read is a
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
for A in ${CVM_ROWS:-}; do
	row "$A"
	! has_form raw || NAMES="$NAMES $(safe "$PROJECT-$ROW-v$VERSION-amd64-attest")"
done
for A in ${GPU_CC_ROWS:-}; do NAMES="$NAMES $(safe "$PROJECT-$A-v$VERSION-amd64-nvidia-gb20x-cc")"; done
# shellcheck disable=SC2086
set -- $NAMES
[ $# -gt 0 ] || { say "no row with a raw image: no Compute Engine image to make"; exit 0; }
RAW=$#
Q=$(gcloud compute project-info describe --project "$GCP_PROJECT" --flatten='quotas[]' \
    --format='value(quotas.metric,quotas.limit,quotas.usage)' 2>/dev/null | awk '$1 == "IMAGES" { printf "%d %d\n", $2, $3 }') || Q=""
[ -n "$Q" ] || { say "::warning::cannot read the IMAGES quota of $GCP_PROJECT: whether this release's $RAW images fit is not known"; exit 0; }
LIMIT=${Q% *} USED=${Q#* }
HAVE=$(gcloud compute images list --project "$GCP_PROJECT" --no-standard-images --format='value(name)') || die "images list failed"
NEED=0 NEW=""
for N in "$@"; do printf '%s\n' "$HAVE" | grep -qxF "$N" || { NEED=$((NEED + 1)); NEW="$NEW $N"; }; done
say "$GCP_PROJECT: $USED images of a quota of $LIMIT; this release makes $NEED more"
[ $((USED + NEED)) -gt "$LIMIT" ] || exit 0
SUPPORT=$(sh "$DIST/exact-support.sh" list | cut -f 1 | sort -u | grep -c . || true)
ADVICE="Keeping $KEEP releases (DIST_IMAGE_KEEP) and $SUPPORT with support takes room for $(((KEEP + SUPPORT) * RAW)) images: raise the quota (IAM & Admin, Quotas, compute.googleapis.com/images) or keep fewer"
prune() { env INCOMING="$NEW" KEEP="$KEEP" VERSION="$VERSION" GITHUB_STEP_SUMMARY="${GITHUB_STEP_SUMMARY:-/dev/null}" "$@" sh "$DIST/prune-gcp.sh"; }
# its plan first, with nothing deleted (exit status 2: there is something to delete)
RC=0
PLAN=$(prune PUBLISH= GITHUB_STEP_SUMMARY=/dev/null) || RC=$?
[ "$RC" -eq 0 ] || [ "$RC" -eq 2 ] || { printf '%s\n' "$PLAN"; die "no room for $NEED images, and prune-gcp.sh cannot say what may go"; }
OLD=$(printf '%s\n' "$PLAN" | sed -n 's/^plan: delete \([0-9]*\) images$/\1/p')
if [ $((USED - ${OLD:-0} + NEED)) -gt "$LIMIT" ]; then
	say "::error::the IMAGES quota of $GCP_PROJECT has room for $((LIMIT - USED)) images, this release makes $NEED, and only ${OLD:-0} may go. Nothing was deleted. $ADVICE"
	exit 1
fi
printf '%s\n' "$PLAN" | grep '^remove '
if [ "${PUBLISH:-}" != yes ] || [ -n "$DRY_RUN" ]; then
	say "$OLD images would go now to make room (PUBLISH=yes)"
	exit 0
fi
prune PUBLISH=yes > /dev/null || die "not every old image could be deleted: run this job again"
say "$OLD images of older releases deleted, as after this release: room for its $NEED"
