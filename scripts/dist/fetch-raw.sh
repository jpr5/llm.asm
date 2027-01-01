#!/bin/sh
# fetch-raw.sh ROW -- the raw image of a row (RAW_ARCH, default arm64; with
# ATTEST=1 the one for confidential VMs) from
# the GitHub release vVERSION (a draft too, with a token that may see it),
# unpacked to where raw-image.sh builds it: build/dist/ROW/raw/ (with GPU_FAMILY, that GPU image, to gpu/), with its
# .sha256 and .sigstore.json beside it, so that publish-*.sh check and use it
# as they would a local build. A .img.gz uploaded in parts (.part-aa ...) is
# put together first. Needs gh (GH_REPO, GH_TOKEN as gh reads them).
#   MADE=FILE   the image's IMG.sha256 as the job that built it wrote it: the image has to have
#               that sha256. A release's files can be exchanged by whoever may write to it, and
#               another image of the same release is signed too
. "$(dirname "$0")/config.sh"
[ $# -eq 1 ] || die "usage: fetch-raw.sh ROW"
row "$1"
[ -n "${GPU_FAMILY:-}" ] || has_form raw || die "row $ROW has no raw image (forms: $R_FORMS)"
dist_names; dist_version
gpu_family; raw_arch
need_tool gh
F="$PROJECT-$ROW-v$VERSION-$RAW_ARCH$GPU_SUFFIX.img"
D="$RAW_DIR"
[ -n "$DRY_RUN" ] || mkdir -p "$D"
if [ -n "${MADE:-}" ] && [ -z "$DRY_RUN" ]; then
	[ -f "$MADE" ] || die "no $MADE: nothing says which image this run built"
	read -r MADE_SHA MADE_NAME < "$MADE" || [ -n "$MADE_SHA" ]
	[ "$MADE_NAME" = "$F" ] || die "$MADE is the checksum of '$MADE_NAME', not of $F"
	case $MADE_SHA in *[!0-9a-f]*|"") die "$MADE has no sha256" ;; esac
	[ ${#MADE_SHA} -eq 64 ] || die "$MADE has no sha256"
fi
[ -n "$DRY_RUN" ] || rm -f "$D/$F.sigstore.json" "$D/$F.sha256.sigstore.json"   # not one of an earlier run
retry gh release download "v$VERSION" --dir "$D" --clobber -p "$F.gz" -p "$F.gz.part-*" -p "$F.sha256" -p "$F.sigstore.json" -p "$F.sha256.sigstore.json"
[ -z "$DRY_RUN" ] || exit 0
cd "$D" || exit 1
if [ ! -f "$F.gz" ]; then
	set -- "$F".gz.part-*
	[ -f "$1" ] || die "release v$VERSION has neither $F.gz nor its parts"
	cat "$@" > "$F.gz"
	rm -f "$@"
fi
gunzip -f "$F.gz"
[ -f "$F.sha256" ] || die "release v$VERSION has no $F.sha256"
if [ -n "${MADE:-}" ]; then
	_got=$(sha256_of "$F")
	[ "$_got" = "$MADE_SHA" ] || { rm -f "$F"; die "the release's $F is not the image that this run built: sha256 $_got, built $MADE_SHA"; }
fi
# a release's images are signed: one without its bundle is not taken for a cloud image
[ -f "$F.sigstore.json" ] || [ "${CHECKSUM_ONLY:-}" = 1 ] || die "release v$VERSION has no signature for $F ($F.sigstore.json)"
say "$D/$F ($(bytes_of "$F") bytes)"
