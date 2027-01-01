#!/bin/sh
# publish-gcp.sh [--dry-run] ROW -- the released raw image of a row as a
# Compute Engine image in an image family, usable by every Google Cloud user.
# Refuses to run without PUBLISH=yes; first it prints what it would create.
#
#   GCP_PROJECT       the project that holds the public images (required)
#   GCP_LOCATION      storage location of the image (default us)
#   BUCKET            bucket for the upload (default <project name>-images-<GCP_PROJECT>;
#                     created without public access if it does not exist)
#   FAMILY            image family (default <project>-<row>-<arch>, made safe).
#                     A family gives the image made last, whatever its version,
#                     so an image made while a newer release is out goes into
#                     none (newest-release.sh; NEWEST=yes or no answers it by
#                     hand), nor one made while the family has a newer
#                     release's image: that release may not be out yet
#   VISIBILITY        public (default) or private
#   IMG               the image file (default: what raw-image.sh built)
#   RAW_ARCH          arm64 (default) or amd64: which of the row's raw images
#   ATTEST=1          amd64: the raw image for confidential VMs (Intel TDX); names end in -attest
#   GPU_FAMILY=nvidia-gb20x-cc   the no-OS image for an RTX PRO 6000 in confidential mode (g4-standard-48, AMD SEV)
#                     instead; its firmware and licence are checked first (gpu_gate)
#   CLOUDSDK_CONFIG   gcloud's configuration directory (default: gcloud's own)
#
# Names: a Compute Engine name has lower-case letters, digits and hyphens
# only, so dots and underscores become hyphens: image
# <project>-<row>-v<version>-<arch> (tie-qwen3-0-6b-q8-0-v0-6-2-arm64) in
# family <project>-<row>-<arch> (tie-qwen3-0-6b-q8-0-arm64).
#
# It reuses the test rig's pieces (scripts/baremetal/gcp/): pack.py packs the
# image as Compute Engine imports one (disk.raw in a tar.gz, whole GiB, backup
# GPT at the new end), and the image is created with the rig's parameters:
# ARM64 or X86_64, UEFI_COMPATIBLE, GVNIC. Its
# description carries the raw image's sha256. Public means the role Compute
# Image User for allAuthenticatedUsers on this one image. An organisation
# policy that restricts IAM members to its own domain
# (iam.allowedPolicyMemberDomains) makes that step fail. The image path is
# written to IMG.gcp.txt for the release.
#
# Run again after a failure it goes on where it stopped: the image that it has
# made of this raw image is taken up, by its id (IDS, config.sh); any other
# one of this name is refused. The upload has a name of its own, is held to the archive's MD5 and to its
# generation before the image's id is written down, and is deleted when a step fails.
. "$(dirname "$0")/config.sh"
[ $# -eq 1 ] || die "usage: publish-gcp.sh [--dry-run] ROW"
row "$1"
[ -n "${GPU_FAMILY:-}" ] || has_form raw || die "row $ROW has no raw image (forms: $R_FORMS)"
dist_names; dist_version
need_var GCP_PROJECT "the Google Cloud project id that holds the images"
: "${GCP_LOCATION:=us}" "${NEWEST:=}"
: "${BUCKET:=$(safe "$PROJECT")-images-$GCP_PROJECT}"
raw_image
case ${GPU_FAMILY:-} in ''|nvidia-gb20x-cc) ;; *) die "Google Cloud gets no image of $GPU_FAMILY" ;; esac
if [ "$RAW_ARCH" = amd64 ]; then GCP_ARCH=X86_64; else GCP_ARCH=ARM64; fi
GCP_FEATURES=UEFI_COMPATIBLE,GVNIC
[ "$ATTEST" = 0 ] || GCP_FEATURES=$GCP_FEATURES,TDX_CAPABLE   # the raw image for confidential VMs
GPU_DESC=""
[ -z "${GPU_FAMILY:-}" ] || { GCP_FEATURES=$GCP_FEATURES,SEV_CAPABLE GPU_DESC=", NVIDIA RTX PRO 6000 in confidential mode (g4), with NVIDIA's GSP firmware under NVIDIA's licence"; }
: "${FAMILY:=$(safe "$PROJECT-$ROW-$RAW_ARCH$GPU_SUFFIX")}"
need_tool gcloud "the Google Cloud CLI"
need_tool python3
export CLOUDSDK_CORE_PROJECT="$GCP_PROJECT" CLOUDSDK_CORE_DISABLE_PROMPTS=1
NAME=$(safe "$PROJECT-$ROW-v$VERSION-$RAW_ARCH$GPU_SUFFIX")
[ "${#NAME}" -le 63 ] || die "image name $NAME is longer than 63 characters"
[ "${#FAMILY}" -le 63 ] || die "family $FAMILY is longer than 63 characters"
STATE="$WORK/publish"
TAR="$STATE/$NAME.tar.gz"
# (a name of this run's own: two runs never share an object)
TAB=$(printf '\t')
OBJ="gs://$BUCKET/dist/$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')/$NAME.tar.gz"
if [ -f "$IMG.sha256" ]; then ISHA=$(cut -d ' ' -f 1 < "$IMG.sha256"); else ISHA="<sha256 of $RAWNAME>"; fi
HAVE=$(gcloud compute images describe "$NAME" --project "$GCP_PROJECT" --format='value(id,status)' 2>/dev/null) || HAVE=""
IID=${HAVE%%"$TAB"*}
if [ -n "$HAVE" ]; then
	kept gcp "$GCP_PROJECT" "$NAME" "$IID" || [ -n "$DRY_RUN" ] || not_ours gcp "$GCP_PROJECT" "$NAME" "$IID"
	[ "${HAVE#*"$TAB"}" = READY ] || die "image $NAME ($IID) in $GCP_PROJECT is ${HAVE#*"$TAB"}, not READY. Delete it first to publish it again"
	say "# image $NAME exists in $GCP_PROJECT, of this raw image: $IID taken up"
fi

# newer_there: has the family an image of a newer release (its label version, v0-9-1)?
newer_there() {
	_l=$(gcloud compute images list --project "$GCP_PROJECT" --no-standard-images --filter="family=$FAMILY" --format='value(labels.version)') ||
		die "cannot read what is in family $FAMILY"
	printf '%s\n' "$_l" | awk -v me="$VERSION" '
		BEGIN { sub(/-.*/, "", me); split(me, m, ".") }
		/^v[0-9]+-[0-9]+-[0-9]+$/ { split(substr($0, 2), x, "-"); for (i = 1; i <= 3; i++) if (x[i] + 0 != m[i] + 0) { if (x[i] + 0 > m[i] + 0) y = 1; break } }
		END { exit !y }'
}

if [ -n "$DRY_RUN" ] && [ -z "$NEWEST" ]; then
	say "# note: in no family if a newer release than v$VERSION is out (newest-release.sh)"
elif [ -z "$HAVE" ]; then
	N=$(NEWEST=$NEWEST sh "$DIST/newest-release.sh") || die "nothing was created"
	[ "$N" = yes ] || FAMILY=""
	if [ -n "$FAMILY" ] && [ -z "$NEWEST" ] && newer_there; then FAMILY=""; fi
else
	FAMILY=$(gcloud compute images describe "$NAME" --project "$GCP_PROJECT" --format='value(family)') || die "cannot read the family of $NAME"
fi
IN=${FAMILY:+"family $FAMILY"}
: "${IN:=no family (a newer release is out)}"

say "publish-gcp: image $NAME, $IN, project $GCP_PROJECT ($VISIBILITY)"
say ""
say "Would create:"
say "  - bucket gs://$BUCKET in $GCP_LOCATION, if it does not exist (no public access)   [free while empty]"
say "  - object $OBJ, deleted again at the end                     [one-time: Cloud Storage]"
say "  - image $NAME in $IN, stored in $GCP_LOCATION ($GIB GiB of disk, whole GiB)"
say "                                                              [recurring: custom image storage, per GiB-month]"
if [ "$VISIBILITY" = public ]; then
	say "  - IAM binding on that image: allAuthenticatedUsers -> roles/compute.imageUser"
	say "    any Google Cloud user can then create instances from it; those are billed to them"
fi
say "To remove: gcloud compute images delete $NAME --project $GCP_PROJECT (prune-gcp.sh)."
say ""
publish_gate

g() { run gcloud "$@" --project "$GCP_PROJECT"; }

if [ -z "$HAVE" ]; then
# 1. pack (rig: gcp/pack.py)
[ -n "$DRY_RUN" ] || mkdir -p "$STATE"
run python3 "$REPO/scripts/baremetal/gcp/pack.py" "$IMG" "$TAR"

# 2. upload (rig: ensure_bucket of gcp/config.sh)
if [ -n "$DRY_RUN" ]; then
	say "+ gcloud storage buckets describe gs://$BUCKET   # if it does not exist:"
	g storage buckets create "gs://$BUCKET" --location "$GCP_LOCATION" --uniform-bucket-level-access --public-access-prevention
elif ! gcloud storage buckets describe "gs://$BUCKET" --project "$GCP_PROJECT" --format='value(name)' >/dev/null 2>&1; then
	g storage buckets create "gs://$BUCKET" --location "$GCP_LOCATION" --uniform-bucket-level-access --public-access-prevention
fi
# The image is made of what the bucket has at that moment. So the object is looked at before and after: its MD5
# has to be the archive's, and its generation, which is another one after every write, the same. (An upload in
# pieces would have no MD5.) What somebody else wrote is neither published nor deleted
export CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False
GEN=""
uploaded() { gcloud storage objects describe "$OBJ" --project "$GCP_PROJECT" --format='value(generation,md5_hash)' | tr '\t' ' '; }
[ -n "$DRY_RUN" ] || trap '[ -z "$GEN" ] || gcloud storage rm "$OBJ#$GEN" --project "$GCP_PROJECT" >/dev/null 2>&1 || true' EXIT
g storage cp --if-generation-match=0 "$TAR" "$OBJ"
if [ -n "$DRY_RUN" ]; then say "+ $(q gcloud storage objects describe "$OBJ" --format='value(generation,md5_hash)')   # the MD5 of $TAR"
else
	WAS=$(uploaded) || die "cannot read $OBJ"
	MD5=$(python3 -c 'import base64, hashlib, sys
h = hashlib.md5()
with open(sys.argv[1], "rb") as f:
    while b := f.read(1 << 22): h.update(b)
print(base64.b64encode(h.digest()).decode())' "$TAR")
	case ${WAS%% *} in ''|*[!0-9]*) die "cannot read the generation of $OBJ ($WAS)" ;; esac
	[ "${WAS#* }" = "$MD5" ] || die "$OBJ is not the archive that was uploaded: nothing was made of it"
	GEN=${WAS%% *}
fi

# 3. image (rig: make_image of gcp/config.sh). It gets its description and its family, and its id is written down, by
# which another run would take it up, once the object is known to be the one uploaded
cap IID gcloud compute images create "$NAME" --project "$GCP_PROJECT" --format='value(id)' --source-uri "$OBJ" --architecture "$GCP_ARCH" \
	--guest-os-features "$GCP_FEATURES" --storage-location "$GCP_LOCATION" \
	--description "$PROJECT $VERSION, not checked yet" \
	--labels "project=$(safe "$PROJECT"),row=$(safe "$ROW"),version=$(safe "v$VERSION"),arch=$RAW_ARCH"
if [ -z "$DRY_RUN" ]; then
	NOW=$(uploaded) || NOW=""
	[ "$NOW" = "$WAS" ] || { GEN=""; die "$OBJ changed while $NAME was made of it, or could not be read: $NAME may hold another image, and stays private. Look at who writes to the bucket, delete the image, and run again"; }
fi
retry gcloud compute images update "$NAME" ${FAMILY:+--family "$FAMILY"} \
	--description "$PROJECT $VERSION, $R_MODEL $R_QUANT, no operating system$GPU_DESC, raw image sha256 $ISHA" --project "$GCP_PROJECT"
if [ -z "$DRY_RUN" ]; then
	case $IID in ''|*[!0-9]*) die "Google does not say which id $NAME has: $IID" ;; esac
	keep gcp "$GCP_PROJECT" "$NAME" "$IID"
fi
g storage rm "$OBJ${GEN:+#$GEN}"
trap - EXIT
# (a newer release may have put its image there in the meantime: the family gives the image made last)
if [ -n "$FAMILY" ] && [ -z "$DRY_RUN$NEWEST" ] && newer_there; then
	retry gcloud compute images update "$NAME" --clear-family --project "$GCP_PROJECT"
	FAMILY="" IN="no family (a newer release is out)"
fi
[ -n "$DRY_RUN" ] || rm -f "$TAR"
fi

# 4. public
if [ "$VISIBILITY" = public ]; then
	if [ -z "$DRY_RUN" ]; then
		NOW=$(gcloud compute images describe "$NAME" --project "$GCP_PROJECT" --format='value(id)') || die "Google does not say which image $NAME is: nobody else gets it"
		[ "$NOW" = "$IID" ] || die "$NAME is another image by now ($NOW, and it was $IID): nobody else gets it"
	fi
	retry gcloud compute images add-iam-policy-binding "$NAME" --member=allAuthenticatedUsers --role=roles/compute.imageUser --project "$GCP_PROJECT"
fi
say "image projects/$GCP_PROJECT/global/images/$NAME, $IN ($VISIBILITY)"
[ -n "$DRY_RUN" ] || printf '%s\t%s\t%s\t%s\n' "$GCP_LOCATION" "projects/$GCP_PROJECT/global/images/$NAME" \
	"${FAMILY:+projects/$GCP_PROJECT/global/images/family/$FAMILY}" "sha256=$ISHA" > "$IMG.gcp.txt"
