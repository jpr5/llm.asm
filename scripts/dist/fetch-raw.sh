#!/bin/sh
# fetch-raw.sh ROW -- the raw image of a row (RAW_ARCH, default arm64; with
# ATTEST=1 the one for confidential VMs) from
# the GitHub release vVERSION (a draft too, with a token that may see it),
# unpacked to where raw-image.sh builds it: build/dist/ROW/raw/ (with GPU_FAMILY, that GPU image, to gpu/), with its
# .sha256 and .sigstore.json beside it, so that publish-*.sh check and use it
# as they would a local build. A .img.gz uploaded in parts (.part-aa ...) is
# put together first. Needs gh (GH_REPO, GH_TOKEN as gh reads them).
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
[ -n "$DRY_RUN" ] || rm -f "$D/$F.sigstore.json"   # not one of an earlier run
retry gh release download "v$VERSION" --dir "$D" --clobber -p "$F.gz" -p "$F.gz.part-*" -p "$F.sha256" -p "$F.sigstore.json"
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
# a release's images are signed: one without its bundle is not taken for a cloud image
[ -f "$F.sigstore.json" ] || [ "${CHECKSUM_ONLY:-}" = 1 ] || die "release v$VERSION has no signature for $F ($F.sigstore.json)"
say "$D/$F ($(wc -c < "$F") bytes)"
