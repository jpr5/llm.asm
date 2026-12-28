#!/bin/sh
# machines.sh EXPECT-DIR [NAMED-DIR] -- the images of a release that have no operating
# system, as tie-program.sh takes them (MACHINES): one argument of start-images.py
# --machine for each image and cloud, one a line.
#
# EXPECT-DIR   has the images' IMG.expect.json, each in a folder of its own:
#                PROJECT-ROW-vVERSION-amd64-FAMILY    a GPU image, by the name of its AMI
#                PROJECT-ROW-vVERSION-amd64-nvidia-gb20x-cc   one for a GPU in confidential mode, by
#                                                     the name that Google Cloud gave it
#                PROJECT-ROW-vVERSION-amd64-attest    one for confidential VMs, by the
#                                                     names that the clouds gave it
# NAMED-DIR    has those: IMG.azure.txt and IMG.gcp.txt, as publish-azure.sh and
#              publish-gcp.sh write them. A cloud without a file has no image
# AMI_OWNER    the account of the AMIs. Unset: none was made, and no GPU image is named
. "$(dirname "$0")/config.sh"
[ $# -eq 1 ] || [ $# -eq 2 ] || die "usage: machines.sh EXPECT-DIR [NAMED-DIR]"
dist_names; dist_version
for F in "$1"/*/*.img.expect.json; do
	[ -f "$F" ] || continue
	NAME=$(basename "$F" .img.expect.json); FAMILY=${NAME##*-amd64-}
	ROW=${NAME#"$PROJECT-"}; ROW=${ROW%"-v$VERSION-amd64-$FAMILY"}
	MODEL=$(awk -F '\t' -v r="$ROW" '$1 == r {print $2}' "$DIST/models.tsv")
	[ -n "$MODEL" ] || die "$F is of no row of models.tsv in version $VERSION"
	if [ "$FAMILY" = nvidia-gb20x-cc ]; then WHAT=gpu
	elif [ "$FAMILY" = attest ]; then WHAT=no-os FAMILY=
	else
		[ -z "${AMI_OWNER:-}" ] || say "$MODEL:gpu:aws:$FAMILY:$NAME:$AMI_OWNER=$F"
		continue
	fi
	for T in ${2:+"$2"/*/"$NAME".img.azure.txt} ${2:+"$2"/*/"$NAME".img.gcp.txt}; do
		[ -f "$T" ] || continue
		ID=$(cut -f 2 "$T")
		case $T in
		*.azure.txt) CLOUD=azure; [ "$WHAT" = no-os ] || die "$T: Azure has no image for a GPU" ;;
		*) CLOUD=google; ID=$(printf '%s' "$ID" | sed 's,^projects/\([^/]*\)/global/images/\([^/]*\)$,\1/\2,') ;;
		esac
		case $CLOUD:$ID in
		azure:/CommunityGalleries/*/Images/*/Versions/"$VERSION") ;;
		google:*/*/*|google:/*) die "$T: $ID is no image that tie start can name" ;;
		google:*/*) ;;
		*) die "$T: $ID is no image that tie start can name" ;;
		esac
		say "$MODEL:$WHAT:$CLOUD:$FAMILY:$ID=$F"
	done
done
