#!/bin/sh
# publish-azure.sh [--dry-run] ROW -- the released raw image of a row as an
# image version in an Azure Compute Gallery, shared as a community gallery.
# Refuses to run without PUBLISH=yes; first it prints what it would create.
#
#   SUBSCRIPTION      the Azure subscription id or name (required)
#   LOCATION          region of the gallery (default westus2)
#   TARGET_REGIONS    regions the version is replicated to (default: $LOCATION; with
#                     ATTEST=1 westus too, where tie start makes its machines)
#   RG                resource group (default <project>-images)
#   GALLERY           gallery name: letters, digits, . and _ (default <project>_images)
#   VISIBILITY        public (default: community gallery) or private: a gallery that is
#                     shared with nobody. One that is shared, or whose sharing can't be read,
#                     is refused, before anything is uploaded
#   community galleries show these to everyone; PUBLISHER_EMAIL and EULA_URL
#   have no default:
#     PUBLIC_PREFIX (default $PROJECT), PUBLISHER_URI (default $SOURCE_URL),
#     PUBLISHER_EMAIL, EULA_URL
#   CREATE_GALLERY=yes  create the gallery if it does not exist (and, with
#                     VISIBILITY=public, share it with the community; not one that has
#                     images already, which may be private ones). Without
#                     it a missing gallery stops the script: the public prefix,
#                     support address and legal URL of a community gallery are
#                     chosen once, by hand, not by a release.
#   IMAGE_FEATURES    --features of a new image definition (default
#                     "DiskControllerTypes=SCSI,NVMe": boots on SCSI sizes and
#                     on the NVMe-only v6 and v7 sizes; "none" for no features)
#   RAW_ARCH          arm64 (default) or amd64: which of the row's raw images;
#                     the image definition is <project>-<row>-<arch> (Arm64 or x64)
#   ATTEST=1          amd64: the raw image for confidential VMs; the definition's name
#                     ends in -attest, and IMAGE_FEATURES says so to Azure
#   IMG               the image file (default: what raw-image.sh built)
#
# It reuses the test rig's pieces (scripts/baremetal/azure/): vhd.py makes
# the fixed VHD, the upload is 2-upload.sh's page blob in a storage account
# without public blob access, deleted again once the version exists (the
# version keeps its own copy). Where the rig attaches the VHD as a managed
# disk, this makes a gallery image version from it: generation 2, Arm64 or x64,
# "Specialized" (the image has no guest agent, so Azure must not wait for
# one). VERSION must be three numbers (Azure's rule for image versions).
# The version carries the raw image's sha256 as the tag sha256; the ids are
# written to IMG.azure.txt for the release.
#
# Run again after a failure it goes on where it stopped: the version
# that it has made of this raw image is taken up, by when Azure says it was
# made (IDS, config.sh); any other one is refused. In GitHub Actions the storage account is deleted when a step fails
# (elsewhere it is kept, and used by the next run).
. "$(dirname "$0")/config.sh"
[ $# -eq 1 ] || die "usage: publish-azure.sh [--dry-run] ROW"
row "$1"
has_form raw || die "row $ROW has no raw image (forms: $R_FORMS)"
dist_names; dist_version
case $VERSION in *[!0-9.]*) die "VERSION=$VERSION: an Azure image version is MAJOR.MINOR.PATCH, numbers only" ;; esac
need_var SUBSCRIPTION "the Azure subscription id"
: "${LOCATION:=westus2}"
if [ "${ATTEST:-0}" = 1 ] && [ "$LOCATION" != westus ]; then : "${TARGET_REGIONS:=$LOCATION westus}"; fi
: "${TARGET_REGIONS:=$LOCATION}"
: "${RG:=$(safe "$PROJECT")-images}"
: "${GALLERY:=$(safe "$PROJECT" | tr - _)_images}"
: "${REPLICAS:=1}"
: "${PUBLIC_PREFIX:=$(safe "$PROJECT")}"
: "${PUBLISHER_URI:=$SOURCE_URL}"
[ "${ATTEST:-0}" = 0 ] || : "${IMAGE_FEATURES:=SecurityType=ConfidentialVMSupported}"
: "${IMAGE_FEATURES:=DiskControllerTypes=SCSI,NVMe}"
[ "$IMAGE_FEATURES" != none ] || IMAGE_FEATURES=""
: "${CREATE_GALLERY:=}"
case $CREATE_GALLERY in ''|yes) ;; *) die "CREATE_GALLERY is yes or unset" ;; esac
raw_image
if [ "$RAW_ARCH" = amd64 ]; then AZ_ARCH=x64; else AZ_ARCH=Arm64; fi
if [ "$VISIBILITY" = public ] && [ -n "$CREATE_GALLERY" ]; then
	need_var PUBLISHER_EMAIL "the support address shown publicly on the community gallery"
	need_var EULA_URL "the legal agreement URL shown publicly (for example the licence of the repository)"
fi
need_tool az "the Azure CLI"
need_tool python3
DEF="$PROJECT-$ROW-$RAW_ARCH$GPU_SUFFIX"
case $DEF in [A-Za-z0-9]*[A-Za-z0-9]) ;; *) die "image definition $DEF must start and end with a letter or digit" ;; esac
case $DEF in *[!A-Za-z0-9._-]*) die "image definition $DEF: letters, digits, . _ - only" ;; esac
[ "${#DEF}" -le 80 ] || die "image definition $DEF is longer than 80 characters"
STATE="$WORK/publish"
VHD="$STATE/${RAWNAME%.img}.vhd"
SA=$(cat "$STATE/azure-storage" 2>/dev/null || true)
[ -n "$SA" ] || SA="img$(head -c 1024 /dev/urandom | LC_ALL=C tr -dc 'a-z0-9' | head -c 16)"   # (a bounded read: with SIGPIPE ignored, tr on the device never ends)
BLOB="https://$SA.blob.core.windows.net/vhds/${RAWNAME%.img}.vhd"
# shellcheck disable=SC2086
NREG=$(printf '%s\n' $TARGET_REGIONS | wc -l | tr -d ' ')
if [ -f "$IMG.sha256" ]; then ISHA=$(cut -d ' ' -f 1 < "$IMG.sha256"); else ISHA="<sha256 of $RAWNAME>"; fi

az_() { run az "$@" --subscription "$SUBSCRIPTION" --only-show-errors; }
# azq ARGS...: a lookup, which runs under --dry-run too; empty when Azure says that there is no such thing. No answer
# (a login that has run out) ends the script, but for --dry-run: taken for "none", it would publish over what is there
azq() {
	_e=$(mktemp "${TMPDIR:-/tmp}/azure.XXXXXX") _rc=0
	az "$@" --subscription "$SUBSCRIPTION" --only-show-errors 2> "$_e" || _rc=$?
	if [ $_rc != 0 ] && [ $_rc != 3 ] && [ -z "$DRY_RUN" ] && ! grep -q 'NotFound)' "$_e"; then
		cat "$_e" >&2; rm -f "$_e"
		echo "publish-azure.sh: Azure did not say whether it exists: az $*" >&2
		return 2
	fi
	rm -f "$_e"
}

# gallery QUERY: what Azure says of the gallery; returns 1 if there is none. No answer stops the
# script (but for --dry-run): it doesn't mean that there is no gallery, or that it is private
gallery() {
	_e=$(mktemp "${TMPDIR:-/tmp}/azure.XXXXXX") _rc=0
	az sig show -g "$RG" --gallery-name "$GALLERY" --query "$1" -o tsv --subscription "$SUBSCRIPTION" --only-show-errors 2> "$_e" || _rc=$?
	if [ $_rc != 0 ] && [ $_rc != 3 ] && [ -z "$DRY_RUN" ] && ! grep -q '(Resource\(Group\)\{0,1\}NotFound)' "$_e"; then
		cat "$_e" >&2; rm -f "$_e"
		echo "publish-azure.sh: cannot read the gallery $GALLERY" >&2
		return 2
	fi
	rm -f "$_e"
	[ $_rc = 0 ]
}
# private_gallery: SHARED is of a gallery that nobody else sees
private_gallery() { case $SHARED in ''|None|Private) return 0 ;; esac; return 1; }

_rc=0; HAVE_GALLERY=$(gallery name) || _rc=$?
[ $_rc != 2 ] || exit 1
SHARED=""
if [ -n "$HAVE_GALLERY" ]; then
	SHARED=$(gallery sharingProfile.permissions) || die "cannot read whom gallery $GALLERY is shared with"
	[ "$VISIBILITY" = public ] || private_gallery || die "gallery $GALLERY is shared ($SHARED): an image in it is not private. Give a gallery of its own (GALLERY=name CREATE_GALLERY=yes)"
	if [ "$VISIBILITY" = public ] && private_gallery && [ -n "$CREATE_GALLERY" ]; then
		_defs=$(az sig image-definition list -g "$RG" --gallery-name "$GALLERY" --query '[].name' -o tsv --subscription "$SUBSCRIPTION" --only-show-errors) || die "cannot read what gallery $GALLERY has in it"
		[ -z "$_defs" ] || die "gallery $GALLERY is private and has images in it: sharing it would share them, too, with any token that is in them. Give another one (GALLERY=name)"
	fi
elif [ -z "$CREATE_GALLERY" ] && [ -z "$DRY_RUN" ]; then
	die "no gallery $GALLERY in $RG ($SUBSCRIPTION): create it once with CREATE_GALLERY=yes"
fi
if [ "$VISIBILITY" = public ] && [ -n "$HAVE_GALLERY" ] && [ "$SHARED" != Community ] && [ -z "$CREATE_GALLERY" ]; then
	die "gallery $GALLERY is not a community gallery (sharing: ${SHARED:-private}); VISIBILITY=private, or share it once with CREATE_GALLERY=yes"
fi
HAVE_DEF="" HAVE_VER=""
[ -z "$HAVE_GALLERY" ] || HAVE_DEF=$(azq sig image-definition show -g "$RG" --gallery-name "$GALLERY" --gallery-image-definition "$DEF" --query name -o tsv)
if [ -n "$HAVE_DEF" ]; then
	HAVE_VER=$(azq sig image-version show -g "$RG" --gallery-name "$GALLERY" --gallery-image-definition "$DEF" --gallery-image-version "$VERSION" \
	           --query '[provisioningState, publishingProfile.publishedDate]' -o tsv)
	if [ -n "$HAVE_VER" ]; then
		HAVE_VER=$(printf '%s\n' "$HAVE_VER" | tr '\t\n' '  ') WHEN=${HAVE_VER#* } WHEN=${WHEN%% *}
		kept azure "$GALLERY" "$DEF/$VERSION" "$WHEN" || [ -n "$DRY_RUN" ] || not_ours azure "$GALLERY" "$DEF/$VERSION" "$WHEN"
		[ "${HAVE_VER%% *}" = Succeeded ] || die "image version $DEF $VERSION in $GALLERY is not complete: $HAVE_VER. Delete it first to publish it again"
		say "# image version $DEF $VERSION exists in $GALLERY, of this raw image: taken up"
	fi
fi

say "publish-azure: gallery $GALLERY, image $DEF, version $VERSION ($VISIBILITY), subscription $SUBSCRIPTION"
say ""
say "Would create (kept unless noted):"
say "  - resource group $RG in $LOCATION, if it does not exist                       [free]"
say "  - storage account $SA with the VHD as a page blob ($GIB GiB), both deleted at the end   [one-time: blob storage]"
if [ -z "$HAVE_GALLERY" ]; then
	say "  - gallery $GALLERY$([ "$VISIBILITY" = public ] && echo ", shared as a community gallery with the public prefix '$PUBLIC_PREFIX'")"
elif [ "$VISIBILITY" = public ] && [ "$SHARED" != Community ]; then
	say "  - gallery $GALLERY exists; shared now as a community gallery with the public prefix '$PUBLIC_PREFIX'"
else
	say "  - gallery $GALLERY exists (sharing: ${SHARED:-private})"
fi
if [ -z "$HAVE_DEF" ]; then
	say "  - image definition $DEF (publisher $OWNER, offer $PROJECT, sku $ROW-$RAW_ARCH$GPU_SUFFIX; Linux, V2, $AZ_ARCH, Specialized${IMAGE_FEATURES:+, $IMAGE_FEATURES})"
else
	say "  - image definition $DEF exists"
fi
say "  - image version $VERSION with $REPLICAS replica(s) in each of: $TARGET_REGIONS, tag sha256=$ISHA"
say "                                              [recurring: Standard HDD snapshot storage of the used size, per replica and per region ($NREG region(s))]"
if [ "$VISIBILITY" = public ]; then
	say "  - public for every Azure user, with the gallery's prefix, publisher URL, support address and legal URL shown to them"
fi
say "To remove: az sig image-version delete (prune-azure.sh), az sig image-definition delete, az sig share reset, az sig delete."
say ""
publish_gate

if [ -z "$HAVE_VER" ]; then
# 1. fixed VHD (rig: azure/vhd.py)
[ -n "$DRY_RUN" ] || mkdir -p "$STATE"
run python3 "$REPO/scripts/baremetal/azure/vhd.py" "$IMG" "$VHD"

# 2. resource group, storage account, page blob (rig: azure/2-upload.sh)
HAVE_RG=$(azq group show --name "$RG" --query name -o tsv)
[ -n "$HAVE_RG" ] ||
	az_ group create --name "$RG" --location "$LOCATION" --tags "purpose=$(safe "$PROJECT")-images" -o none
[ -n "$DRY_RUN" ] || printf '%s\n' "$SA" > "$STATE/azure-storage"
if [ -z "$DRY_RUN" ] && [ -n "${GITHUB_ACTIONS:-}" ]; then
	trap 'az storage account delete -g "$RG" -n "$SA" --yes --subscription "$SUBSCRIPTION" --only-show-errors >/dev/null 2>&1 || true' EXIT
fi
az_ storage account create -g "$RG" -n "$SA" -l "$LOCATION" --sku Standard_LRS --kind StorageV2 \
	--min-tls-version TLS1_2 --allow-blob-public-access false -o none
cap SAKEY az storage account keys list -g "$RG" -n "$SA" --query '[0].value' -o tsv --subscription "$SUBSCRIPTION" --only-show-errors
if [ -z "$DRY_RUN" ]; then export AZURE_STORAGE_ACCOUNT="$SA" AZURE_STORAGE_KEY="$SAKEY"; fi
az_ storage container create --name vhds -o none
az_ storage blob upload --container-name vhds --name "${RAWNAME%.img}.vhd" --file "$VHD" --type page --overwrite -o none
# The version is made of what the blob holds at that moment, so nobody may have written to it since: its ETag is another one after every write
blob_tag() { az storage blob show --container-name vhds --name "${RAWNAME%.img}.vhd" --query properties.etag -o tsv --subscription "$SUBSCRIPTION" --only-show-errors; }
if [ -n "$DRY_RUN" ]; then say "+ az storage blob show ... --query properties.etag   # the same after the version is made"
else WAS=$(blob_tag) && [ -n "$WAS" ] || die "Azure does not say what was uploaded to $SA: nothing was made of it"; fi

# 3. gallery (once), definition (once per row and arch), version
if [ -z "$HAVE_GALLERY" ]; then
	if [ "$VISIBILITY" = public ]; then
		az_ sig create -g "$RG" --gallery-name "$GALLERY" -l "$LOCATION" --permissions community \
			--publisher-uri "$PUBLISHER_URI" --publisher-email "$PUBLISHER_EMAIL" --eula "$EULA_URL" \
			--public-name-prefix "$PUBLIC_PREFIX" -o none
	else
		az_ sig create -g "$RG" --gallery-name "$GALLERY" -l "$LOCATION" -o none
	fi
fi
if [ -z "$HAVE_DEF" ]; then
	set -- sig image-definition create -g "$RG" --gallery-name "$GALLERY" --gallery-image-definition "$DEF" -l "$LOCATION" \
		--publisher "$OWNER" --offer "$PROJECT" --sku "$ROW-$RAW_ARCH$GPU_SUFFIX" --os-type Linux --os-state Specialized \
		--hyper-v-generation V2 --architecture "$AZ_ARCH" \
		--description "$PROJECT, $R_MODEL $R_QUANT, no operating system" -o none
	[ -n "$IMAGE_FEATURES" ] && set -- "$@" --features "$IMAGE_FEATURES"
	az_ "$@"
fi
if [ "$VISIBILITY" = private ] && [ -z "$DRY_RUN" ]; then      # (the upload took a while)
	SHARED=$(gallery sharingProfile.permissions) && private_gallery || die "gallery $GALLERY is shared by now ($SHARED), or can't be read: no image was put into it"
fi
# shellcheck disable=SC2086
az_ sig image-version create -g "$RG" --gallery-name "$GALLERY" --gallery-image-definition "$DEF" \
	--gallery-image-version "$VERSION" -l "$LOCATION" --os-vhd-storage-account "$SA" --os-vhd-uri "$BLOB" \
	--target-regions $TARGET_REGIONS --replica-count "$REPLICAS" --tags "sha256=$ISHA" "release=v$VERSION" -o none
# (a version has no id but its name. When it was made is Azure's own word, which nobody sets)
if [ -z "$DRY_RUN" ]; then
	NOW=$(blob_tag) || NOW=""
	if [ "$NOW" != "$WAS" ]; then
		az_ sig image-version delete -g "$RG" --gallery-name "$GALLERY" --gallery-image-definition "$DEF" --gallery-image-version "$VERSION" -o none ||
			say "::error::$DEF $VERSION in $GALLERY is still there, and may hold another image: delete it"
		die "the upload in $SA changed while $DEF $VERSION was made of it, or could not be read: the version is deleted again. Look at who has the keys of $RG, and run again"
	fi
	WHEN=$(az sig image-version show -g "$RG" --gallery-name "$GALLERY" --gallery-image-definition "$DEF" --gallery-image-version "$VERSION" \
	       --query publishingProfile.publishedDate -o tsv --subscription "$SUBSCRIPTION" --only-show-errors) && [ -n "$WHEN" ] || die "Azure does not say when $DEF $VERSION was made"
	keep azure "$GALLERY" "$DEF/$VERSION" "$WHEN"
fi

# 4. the upload is no longer needed: the version holds its own copy
az_ storage account delete -g "$RG" -n "$SA" --yes -o none
trap - EXIT
[ -n "$DRY_RUN" ] || : > "$STATE/azure-storage"
fi

# 5. public
cap VID az sig image-version show -g "$RG" --gallery-name "$GALLERY" --gallery-image-definition "$DEF" \
	--gallery-image-version "$VERSION" --query id -o tsv --subscription "$SUBSCRIPTION" --only-show-errors
OUTF="$IMG.azure.txt"
if [ "$VISIBILITY" = public ]; then
	if [ "$SHARED" != Community ]; then
		az_ sig share enable-community -g "$RG" --gallery-name "$GALLERY" -o none
	fi
	cap PUBNAME az sig show -g "$RG" --gallery-name "$GALLERY" \
		--query 'sharingProfile.communityGalleryInfo.publicNames[0]' -o tsv --subscription "$SUBSCRIPTION" --only-show-errors
	PUBID="/CommunityGalleries/$PUBNAME/Images/$DEF/Versions/$VERSION"
	say "community gallery $PUBNAME: $PUBID"
	[ -n "$DRY_RUN" ] || printf '%s\t%s\t%s\n' "$TARGET_REGIONS" "$PUBID" "sha256=$ISHA" > "$OUTF"
else
	say "gallery $GALLERY: image $DEF version $VERSION (private): $VID"
	[ -n "$DRY_RUN" ] || printf '%s\t%s\t%s\n' "$TARGET_REGIONS" "$VID" "sha256=$ISHA" > "$OUTF"
fi
