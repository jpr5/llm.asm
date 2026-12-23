#!/bin/sh
# prune-azure.sh [--dry-run] -- keep the image versions of the newest KEEP
# releases in each image definition <project>-<row>-<arch> of the gallery,
# the release being published and the releases that exact-support.tsv names
# (the last ones of each exact version with support); delete the others. The
# release workflow's
# `prune-azure` job runs it with KEEP from DIST_IMAGE_KEEP (10 when unset).
# The image definitions themselves stay. A removed release's raw image stays
# on its GitHub release.
#
#   SUBSCRIPTION, RG, GALLERY   as for publish-azure.sh (defaults <project>-images,
#                               <project>_images)
#   KEEP=10          release versions kept per image definition
#   VERSION          the release being published: never touched (default: the tag v* on HEAD)
#   EXACT_SUPPORT    as for exact-support.sh
#   PUBLISH=yes      needed to change anything (publish_gate)
#
# Nothing is deleted when exact-support.tsv is missing or wrong, or names a
# release with support that has no version in the gallery.
#
# Only versions named X.Y.Z in definitions whose name starts with
# <project>- are considered; versions are ordered by number. A version that
# is not "Succeeded" is left alone. The plan is printed before anything changes.
. "$(dirname "$0")/config.sh"
[ $# -eq 0 ] || die "usage: prune-azure.sh [--dry-run]"
: "${PROJECT:=tie}"
check_name PROJECT "$PROJECT"
dist_version
need_var SUBSCRIPTION "the Azure subscription id"
: "${RG:=$(safe "$PROJECT")-images}"
: "${GALLERY:=$(safe "$PROJECT" | tr - _)_images}"
: "${KEEP:=10}"
case $KEEP in ''|*[!0-9]*|0) die "KEEP is a number of release versions, 1 or more" ;; esac
need_tool az "the Azure CLI"
SUMMARY=${GITHUB_STEP_SUMMARY:-/dev/null}
TAB=$(printf '\t')
az_() { az "$@" --subscription "$SUBSCRIPTION" --only-show-errors; }

PLAN=$(mktemp "${TMPDIR:-/tmp}/prune-azure.XXXXXX")
trap 'rm -f "$PLAN" "$PLAN.seen"' EXIT
: > "$PLAN.seen"
say "gallery $GALLERY ($RG): keeping the newest $KEEP versions of each $PROJECT image, and $VERSION"
support_load
DEFS=$(az_ sig image-definition list -g "$RG" --gallery-name "$GALLERY" --query '[].name' -o tsv) || die "image-definition list failed"
for D in $DEFS; do
	case $D in "$PROJECT"-*) ;; *) say "left alone, not a $PROJECT image: $D"; continue ;; esac
	LIST=$(az_ sig image-version list -g "$RG" --gallery-name "$GALLERY" --gallery-image-definition "$D" \
	       --query '[].[name,provisioningState]' -o tsv) || die "$D: image-version list failed"
	[ -n "$LIST" ] || continue
	printf '%s\n' "$LIST" | awk -F '\t' '$1 !~ /^[0-9]+\.[0-9]+\.[0-9]+$/ { print "left alone, not X.Y.Z: " $1 }'
	RANKED=$(printf '%s\n' "$LIST" | awk -F '\t' -v OFS='\t' '$1 ~ /^[0-9]+\.[0-9]+\.[0-9]+$/ { split($1, x, "."); print x[1], x[2], x[3], $1, $2 }' |
		sort -t "$TAB" -k1,1nr -k2,2nr -k3,3nr | awk -F '\t' -v OFS='\t' '{ print NR, $4, $5 }')
	printf '%s\n' "$RANKED" | cut -f 2 >> "$PLAN.seen"
	while IFS=$TAB read -r RANK V STATE; do
		[ -n "$V" ] || continue
		if [ "$V" = "$VERSION" ]; then say "keep $D $V (the release being published)"; continue; fi
		if [ "$RANK" -le "$KEEP" ]; then say "keep $D $V (version $RANK)"; continue; fi
		if support_of "$V"; then say "keep $D $V ($WHY)"; continue; fi
		if [ "$STATE" != Succeeded ]; then say "left alone, state $STATE: $D $V"; continue; fi
		say "remove $D $V (version $RANK)"
		printf '%s\t%s\n' "$D" "$V" >> "$PLAN"
	done <<EOF
$RANKED
EOF
done
support_all_seen "$(cat "$PLAN.seen")"
N=$(wc -l < "$PLAN" | tr -d ' ')
say "plan: delete $N image versions"
echo "### pruned Azure image versions (keep $KEEP, and $VERSION)" >> "$SUMMARY"
if [ "$N" -eq 0 ]; then echo "- nothing to remove" >> "$SUMMARY"; exit 0; fi
publish_gate
FAIL=0
while IFS=$TAB read -r D V; do
	support_guard "$V" "$D $V"
	if run az sig image-version delete -g "$RG" --gallery-name "$GALLERY" --gallery-image-definition "$D" \
		--gallery-image-version "$V" --subscription "$SUBSCRIPTION" --only-show-errors; then
		echo "- deleted $D $V" >> "$SUMMARY"
	else
		say "::error::image-version delete $D $V failed"; FAIL=$((FAIL + 1))
	fi
done < "$PLAN"
[ "$FAIL" -eq 0 ] || die "$FAIL deletions failed"
say "done"
