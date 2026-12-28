#!/bin/sh
# prune-gcp.sh [--dry-run] -- keep the images of the newest KEEP releases in
# each row and architecture (<project>-<row>-<arch>, the image's name without
# its version; a fix release of an older line has no family), the release being published and the
# releases that exact-support.tsv names (the last ones of each exact version
# with support); delete the others. The release workflow's `prune-gcp` job runs it with KEEP
# from DIST_IMAGE_KEEP (10 when unset). A removed release's raw image stays
# on its GitHub release.
#
#   GCP_PROJECT      the project that holds the images (required)
#   KEEP=10          release versions kept per row and architecture
#   INCOMING         names of images VERSION is about to make: they count as
#                    there, so what goes is what would go once they are
#                    (quota-gcp.sh)
#   VERSION          the release being published: never touched (default: the tag v* on HEAD)
#   EXACT_SUPPORT    as for exact-support.sh
#   PUBLISH=yes      needed to change anything (publish_gate)
#
# Nothing is deleted when exact-support.tsv is missing or wrong, or names a
# release with support that has no image in the project.
#
# Only images labelled project=<project> whose name ends in -vX-Y-Z-ARCH, or
# -vX-Y-Z-amd64-attest or -amd64-nvidia-gb20x-cc (as publish-gcp.sh names them), are considered; versions are ordered by number.
# An image that is not READY is left alone. The plan is printed before
# anything changes.
. "$(dirname "$0")/config.sh"
[ $# -eq 0 ] || die "usage: prune-gcp.sh [--dry-run]"
: "${PROJECT:=tie}"
check_name PROJECT "$PROJECT"
dist_version
need_var GCP_PROJECT "the Google Cloud project id that holds the images"
: "${KEEP:=10}"
case $KEEP in ''|*[!0-9]*|0) die "KEEP is a number of release versions, 1 or more" ;; esac
need_tool gcloud "the Google Cloud CLI"
export CLOUDSDK_CORE_DISABLE_PROMPTS=1
SUMMARY=${GITHUB_STEP_SUMMARY:-/dev/null}
TAB=$(printf '\t')

PLAN=$(mktemp "${TMPDIR:-/tmp}/prune-gcp.XXXXXX")
trap 'rm -f "$PLAN"' EXIT
say "project $GCP_PROJECT: keeping the newest $KEEP versions of each $PROJECT row and architecture, and v$VERSION"
support_load
LIST=$(gcloud compute images list --project "$GCP_PROJECT" --no-standard-images \
       --filter="labels.project=$(safe "$PROJECT")" --format='value(name,family,status)') || die "images list failed"
for N in ${INCOMING:-}; do
	printf '%s\n' "$LIST" | cut -f 1 | grep -qxF "$N" || LIST=$(printf '%s\n%s\t\tINCOMING' "$LIST" "$N")
done
# NAME FAMILY STATUS -> GROUP MAJ MIN PAT NAME STATUS, GROUP the name without
# -vX-Y-Z
PARSED=$(printf '%s\n' "$LIST" | awk -F '\t' -v OFS='\t' 'NF {
	if (match($1, /-v[0-9]+-[0-9]+-[0-9]+-[a-z0-9]+(-attest|-nvidia-gb20x-cc)?$/)) {
		g = substr($1, 1, RSTART - 1); v = substr($1, RSTART + 2)
		split(v, x, "-"); a = v; sub(/^[0-9]+-[0-9]+-[0-9]+-/, "", a)
		print g "-" a, x[1] + 0, x[2] + 0, x[3] + 0, $1, $3
	} else print "skip", $1 }')
printf '%s\n' "$PARSED" | awk -F '\t' '$1 == "skip" { print "left alone, name not ...-vX-Y-Z-ARCH: " $2 }'
RANKED=$(printf '%s\n' "$PARSED" | awk -F '\t' 'NF && $1 != "skip"' | sort -t "$TAB" -k1,1 -k2,2nr -k3,3nr -k4,4nr |
	awk -F '\t' -v OFS='\t' '{ if ($1 != lf) k = 0; k++; lf = $1; print k, $1, $2 "." $3 "." $4, $5, $6 }')
support_all_seen "$(printf '%s\n' "$RANKED" | cut -f 3)"
while IFS=$TAB read -r RANK FAM V NAME STATUS; do
	[ -n "$NAME" ] || continue
	if [ "$V" = "$VERSION" ]; then say "keep $NAME (the release being published)"; continue; fi
	if [ "$RANK" -le "$KEEP" ]; then say "keep $NAME (version $RANK of $FAM)"; continue; fi
	if support_of "$V"; then say "keep $NAME ($WHY)"; continue; fi
	if [ "$STATUS" != READY ]; then say "left alone, status $STATUS: $NAME"; continue; fi
	say "remove $NAME (version $RANK of $FAM)"
	printf '%s\t%s\n' "$NAME" "$V" >> "$PLAN"
done <<EOF
$RANKED
EOF
N=$(wc -l < "$PLAN" | tr -d ' ')
say "plan: delete $N images"
echo "### pruned Compute Engine images (keep $KEEP, and v$VERSION)" >> "$SUMMARY"
if [ "$N" -eq 0 ]; then echo "- nothing to remove" >> "$SUMMARY"; exit 0; fi
publish_gate
FAIL=0
while IFS=$TAB read -r NAME V; do
	support_guard "$V" "$NAME"
	if run gcloud compute images delete "$NAME" --project "$GCP_PROJECT" --quiet; then
		echo "- deleted $NAME" >> "$SUMMARY"
	else
		say "::error::images delete $NAME failed"; FAIL=$((FAIL + 1))
	fi
done < "$PLAN"
[ "$FAIL" -eq 0 ] || die "$FAIL deletions failed"
say "done"
