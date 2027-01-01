#!/bin/sh
# raw-image.sh [--dry-run] ROW -- the bare-metal UEFI disk image for one
# model row: the canonical artifact the cloud images are made from.
#   WEIGHTS=FILE   the model file (.asmbin or stock .gguf); one of 4 GiB or
#                  more goes on the volume in parts of 4000 MiB, MODEL.BIN,
#                  MODEL.BIN.2 ... (FAT32 holds no larger file)
#   PART_BYTES=N   tests: parts of N bytes, whatever the model's size
#   TIE_BUILD_MANIFEST=FILE  the build manifest of tie build: on the FAT
#                  volume as \LICENSES\BUILD.JSON, its sha256 in .img.json.  With
#                  go and no baked token IMG.expect.json comes beside the image,
#                  as with ATTEST=1: on AWS the image proves that with NitroTPM
#   RAW_ARCH=arm64 (default) or amd64 (x86-64)
#   ATTEST=1       amd64: the image for confidential VMs, PROJECT-ROW-vVERSION-amd64-attest.img
#                  (make baremetal-x86-cvm), with IMG.expect.json beside it: what
#                  it has to prove (tie verify --expect, tie start --no-os). Needs go
#   NOOS_HTTPS=0   without HTTPS, on port 8080, PROJECT-ROW-vVERSION-ARCH[-attest]-http.img.  By default
#                  an image has HTTPS of its own, on port 8443 (shared/tls): arm64 make
#                  baremetal-a64-tls; amd64 with ATTEST=1 make baremetal-x86-tls, else make
#                  baremetal-x86-nitro-tls.  It needs a TIE_BUILD_MANIFEST and a Linux host, x86-64 or ARM64
#   ROW_PARTS=yes  with HTTPS, not with ATTEST=1: the boot file has only what the row's model file needs
#                  (scripts/image_parts.py), if that very file has run in such an image (image_parts_ran.tsv).
#                  Unset, and for any other file: the general one, which boots any model
#   STEPS="build" (default), or any of: build pack sign upload
#   GPU_FAMILY=nvidia-ga10x|nvidia-ad10x|nvidia-gb20x|nvidia-gb20x-cc   the row's no-OS GPU image of that
#                  family instead (amd64; the row lists the form gpu-FAMILY):
#                  tie build --row ROW --form gpu --gpu FAMILY builds
#                  it as build/dist/ROW/gpu/PROJECT-ROW-vVERSION-amd64-FAMILY.img
#                  (the build step here refuses); pack, sign and upload as
#                  below, and upload refuses it unless it carries NVIDIA's
#                  firmware, licence and README unmodified (gpu_gate in
#                  config.sh: scripts/gpu/firmware.sh check).  A fetch row's image
#                  carries a model of 12 GB and more: it goes to the clouds alone.
#                  pack does nothing, and upload attaches its .sha256, .json,
#                  .expect.json and their bundles, not the image
#
# build    the boot file (arm64: BOOTAA64.EFI, make baremetal-a64-tls, both
#          engine modes; amd64: BOOTX64.EFI, make baremetal-x86, AVX2 with the
#          faster kernels picked at run time, BMX_ENGINE=asmllm-qwen35 for a
#          row of arch qwen35), an LLM.CFG, the licence texts
#          and notice, the model as MODEL.BIN and its check file MODEL.CRC
#          (one CRC32C per 64 KiB, make tie-crc or scripts/tiecrc.py: the
#          image refuses to boot a damaged model) on one FAT32 EFI system partition
#          (aarch64/baremetal/mkimage.sh), as
#            build/dist/ROW/raw/PROJECT-ROW-vVERSION-ARCH.img
#          with .img.sha256 (sha256sum format) and .img.json (what is inside).
# pack     gzip -9n of the image: .img.gz and .img.gz.sha256.
# sign     cosign sign-blob of the .img, of the .img.gz and of their .sha256 (their names) -> .sigstore.json
#          bundles beside them (keyless in the release workflow, or
#          COSIGN_KEY as in sign.sh); of IMG.expect.json too, if there
#          is one: what the image has to prove (tie verify --expect).
#          cosign holds a file in memory more than twice over, and GitHub's
#          runner has 16 GB.  So for a fetch row's GPU image it signs
#          IMG.sha256, which names the image, in the image's place
# upload   gh release upload to the release vVERSION of $GH_REPO (default:
#          the repository of SOURCE_URL): the .img.gz with its .sha256 and
#          bundle, and the .img's .sha256, bundle and .json (to check the
#          image after gunzip). Refused unless LLM.CFG passes cfg_gate
#          (config.sh: no api_key=, no metadata=off, no metadata_addr=) and the
#          .img.gz unpacks to the checked .img. A release that does not exist
#          is created as a draft, so nothing is public until it is published
#          (the release workflow's publish job, or by hand). On a draft,
#          files of the same name are replaced (a job run again); on a
#          published release they are refused. A .img.gz of
#          2 GiB or more is uploaded in parts (GitHub's limit per asset);
#          `cat IMG.gz.part-* > IMG.gz` puts it together again.
#
# LLM.CFG of a released image: mode=server, model_path=MODEL.BIN, port, name. No
# trace, and NO token: a released image must not carry a secret. On a cloud
# it takes the token from TIE_API_KEY in the instance's user data at boot, and
# without one it refuses every /v1/ request; under QEMU (no metadata
# service) it is open (docs/BAREMETAL.md, "Token from the instance
# metadata"). A deployer can also set a token in a private copy with
# set-config.sh (docs/DISTRIBUTION.md, "The bearer token"). For a private
# build only:
#   BAKE_TOKEN=yes TOKEN_FILE=file   put api_key=<first line of file> into LLM.CFG
#   EXTRA_CFG="key=value ..."        more LLM.CFG lines (no api_key= here)
. "$(dirname "$0")/config.sh"
[ $# -eq 1 ] || die "usage: raw-image.sh [--dry-run] ROW   (WEIGHTS=file, STEPS=\"build pack sign upload\")"
row "$1"
[ -n "${GPU_FAMILY:-}" ] || has_form raw || die "row $ROW has no raw image (forms: $R_FORMS)"
dist_names; dist_version; cert_identity; gpu_family; raw_arch
: "${STEPS:=build}"
[ "$NOOS_HTTPS" = 0 ] || [ "$HTTP_PORT" = 8443 ] || die "HTTP_PORT=$HTTP_PORT: tie start looks for an image with HTTPS at port 8443"
: "${HTTP_PORT:=8080}"
: "${EXTRA_CFG:=}"
OUT=$RAW_DIR
NAME="$PROJECT-$ROW-v$VERSION-$RAW_ARCH$GPU_SUFFIX.img"
IMG="$OUT/$NAME"
GZ="$IMG.gz"
LIMIT=2147483648                                # GitHub: each release asset under 2 GiB
ATTACH=yes                                      # the image itself, too
[ -z "${GPU_FAMILY:-}" ] || [ "$R_KIND" != fetch ] || ATTACH=no
PROOF=""                                        # what it has to prove, for an image that can
[ "$ATTEST" = 0 ] && [ -z "${GPU_FAMILY:-}" ] || PROOF="$IMG.expect.json"

for S in $STEPS; do
	case $S in build|pack|sign|upload) ;; *) die "STEPS: build, pack, sign, upload" ;; esac
done

step_build() {
	[ -z "${GPU_FAMILY:-}" ] || die "a GPU image is built by tie build --row $ROW --form gpu --gpu $GPU_FAMILY"
	dist_revision
	need_var WEIGHTS "the model file of row $ROW (.asmbin or .gguf)"
	[ -f "$WEIGHTS" ] || die "WEIGHTS=$WEIGHTS is not a file"
	raw_tools
	DISK_WEIGHTS=$WEIGHTS                   # its path where the disk is made
	[ "$RAW_TOOLS" = host ] || DISK_WEIGHTS=/weights/$(basename "$WEIGHTS")
	BYTES=$(bytes_of "$WEIGHTS")
	PART=${PART_BYTES:-0} NPARTS=1
	[ "$BYTES" -lt 4294967296 ] || [ "$PART" -gt 0 ] || PART=4194304000
	[ "$PART" -eq 0 ] || NPARTS=$(( (BYTES + PART - 1) / PART ))
	SHA=$(sha256_of "$WEIGHTS")
	say "# row $ROW ($R_MODEL, $R_QUANT): raw image $IMG"
	say "# weights $WEIGHTS: $BYTES bytes, sha256 $SHA"
	[ "$NPARTS" -eq 1 ] || say "# on the volume in $NPARTS parts of $PART bytes"
	say "# $(ram_note "$WEIGHTS")"
	[ "$R_SHIP" = yes ] || say "# note: models.tsv marks this row '$R_SHIP' (docs/DISTRIBUTION.md, model matrix)"
	case " $EXTRA_CFG" in *" api_key="*) die "no api_key= in EXTRA_CFG: use BAKE_TOKEN=yes TOKEN_FILE=file" ;; esac
	if [ "$ATTEST" = 1 ]; then
		[ "${BAKE_TOKEN:-}" != yes ] || die "ATTEST=1: LLM.CFG is measured, and the image refuses a token in it (TIE_API_KEY in the user data)"
		need_var TIE_BUILD_MANIFEST "the build manifest, which the image measures (tie build --row $ROW --form raw --attest)"
		[ -n "$DRY_RUN" ] || need_tool go "for IMG.expect.json"
	fi

	[ "$NOOS_HTTPS" = 0 ] || need_var TIE_BUILD_MANIFEST "the build manifest (tie build --row $ROW --form raw): whoever checks the key of HTTPS checks the rest of the evidence too"

	CFG="$OUT/LLM.CFG"
	cfg() {
		say "mode=server"
		say "model_path=MODEL.BIN"
		say "port=$HTTP_PORT"
		cfg_value "the row's model name" "$R_MODEL"
		say "model_name=$R_MODEL"
		# arm64: as the server picks there. amd64: exact, which runs on any
		# AVX2 CPU; --fast needs AVX-512 VNNI and changes only Q4_K prompts
		if [ "$RAW_ARCH" = arm64 ]; then say "engine_args=--fast"; else say "engine_args=--exact"; fi
		set -f
		for _kv in $EXTRA_CFG; do say "$_kv"; done
		set +f
	}
	if [ "${BAKE_TOKEN:-}" = yes ]; then
		need_var TOKEN_FILE "the file whose first line is the token (BAKE_TOKEN=yes)"
		[ -s "$TOKEN_FILE" ] || die "TOKEN_FILE=$TOKEN_FILE is empty or missing"
		say "# LLM.CFG gets api_key= from $TOKEN_FILE: this image is PRIVATE and must not be published"
	else
		say "# LLM.CFG gets no token (released images never carry one)"
	fi
	if [ -n "$DRY_RUN" ]; then
		say "# LLM.CFG would read:"
		cfg | sed 's/^/    /'
		[ "${BAKE_TOKEN:-}" = yes ] && say "    api_key=<first line of $TOKEN_FILE>"
	else
		mkdir -p "$OUT"
		_baked=no
		[ "${BAKE_TOKEN:-}" != yes ] || _baked=yes
		( umask 077; cfg > "$CFG"
		  [ $_baked = no ] || cfg_token "$TOKEN_FILE" >> "$CFG" ) || exit 1
		cfg_check "$CFG" $_baked
	fi

	if [ "$RAW_ARCH" = arm64 ]; then
		_form= _tls=
		if [ "$NOOS_HTTPS" = 1 ]; then
			_form=-tls _tls=tls-
			run make -C "$REPO" tls-sources TLS_ARCHS=aarch64
		fi
		BOOT=BOOTAA64.EFI
		if [ "${ROW_PARTS:-}" = yes ]; then
			[ "$NOOS_HTTPS" = 1 ] && [ "$RAW_TOOLS" = host ] || die "ROW_PARTS=yes is for an image with HTTPS, on a host with the tools (and python3)"
			in_tools make -C "$REPO" tls TLS_ARCHS=aarch64
			in_tools python3 "$REPO/scripts/image_parts.py" build "$DISK_WEIGHTS" any "$OUT/parts"
			EFI="$OUT/parts/BOOTAA64.EFI"
		else
			in_tools make -C "$REPO" "baremetal-a64$_form" BM_ENGINE=asmllm
			EFI="$REPO/build/a64/bm/${_tls}asmllm-dual/BOOTAA64.EFI"
		fi
	else
		# the x86 engine is two builds: Qwen3 (and the GGUF families), and the
		# QWEN35 one for Qwen3.5; the ARM image holds both
		BMX=asmllm; [ "$R_ARCH" = qwen35 ] && BMX=asmllm-qwen35
		_x=x86_64-linux-gnu-                    # the Makefile's names for a cross build
		case $(uname -m) in x86_64) set -- ;; *) set -- HOST_ARCH=x86_64 LD=${_x}ld X86_LD=${_x}ld OBJCOPY=${_x}objcopy X86_OBJCOPY=${_x}objcopy BMX_OBJCOPY=${_x}objcopy ;; esac
		_cvm=; [ "$ATTEST" = 0 ] || _cvm=cvm-
		_form=${_cvm:+-cvm}
		if [ "$NOOS_HTTPS" = 1 ]; then
			if [ "$ATTEST" = 1 ]; then _cvm=tls- _form=-tls; else _cvm=nitro-tls- _form=-nitro-tls; fi
			run make -C "$REPO" tls-sources TLS_ARCHS=x86_64
		fi
		BOOT=BOOTX64.EFI
		if [ "${ROW_PARTS:-}" = yes ] && [ "$ATTEST" = 0 ]; then
			[ "$NOOS_HTTPS" = 1 ] && [ "$RAW_TOOLS" = host ] && [ $# -eq 0 ] || die "ROW_PARTS=yes is for an image with HTTPS, on an x86-64 host with the tools (and python3)"
			in_tools make -C "$REPO" tls TLS_ARCHS=x86_64
			in_tools env RAW_ARCH=amd64 python3 "$REPO/scripts/image_parts.py" build "$DISK_WEIGHTS" any "$OUT/parts"
			EFI="$OUT/parts/BOOTX64.EFI"
		else
			in_tools make -C "$REPO" "baremetal-x86$_form" "BMX_ENGINE=$BMX" "$@"
			EFI="$REPO/build/x86/bm/$_cvm$BMX/BOOTX64.EFI"
		fi
	fi
	if [ -n "$DRY_RUN" ]; then
		say "+ $(q sh "$DIST/licenses.sh" "$ROW" raw "$OUT/licenses")"
	else
		sh "$DIST/licenses.sh" "$ROW" raw "$OUT/licenses"
	fi
	# the model check file: MODEL.CRC beside MODEL.BIN (server/cmd/tie-crc;
	# without Go, scripts/tiecrc.py writes the same file, more slowly)
	if command -v go >/dev/null 2>&1; then
		run make -C "$REPO" tie-crc
		run "$REPO/build/tie-crc" write --part "$PART" -o "$OUT/MODEL.CRC" "$WEIGHTS"
	else
		say "# note: no go here: scripts/tiecrc.py writes MODEL.CRC (about 10 MB/s)"
		run python3 "$REPO/scripts/tiecrc.py" write --part "$PART" -o "$OUT/MODEL.CRC" "$WEIGHTS"
	fi
	# what a replay receipt says of the image (docs/RECEIPTS.md)
	say "# LLM.CFG gets model_sha256=, model_crc=, engine_version= and engine_commit= (replay receipts)"
	if [ -z "$DRY_RUN" ]; then
		sh "$DIST/receipt-cfg.sh" "$OUT/MODEL.CRC" "$SHA" "$VERSION" "$REVISION" >> "$CFG"
	fi
	in_tools env "LICENSES_DIR=$OUT/licenses" "BOOT_NAME=$BOOT" "MODEL_CRC=$OUT/MODEL.CRC" sh "$REPO/aarch64/baremetal/mkimage.sh" "$IMG" "$EFI" "$CFG" "$DISK_WEIGHTS" MODEL.BIN
	if [ -n "$DRY_RUN" ]; then
		say "+ write $IMG.sha256 and $IMG.json"
		return 0
	fi
	rm -f "$IMG.expect.json"
	if [ "$ATTEST" = 1 ] || { [ -n "${TIE_BUILD_MANIFEST:-}" ] && [ "${BAKE_TOKEN:-}" != yes ] && command -v go >/dev/null 2>&1; }; then
		run make -s -C "$REPO" tie
		"$REPO/build/tie" expect --efi "$EFI" --config "$CFG" --manifest "$OUT/licenses/BUILD.JSON" > "$IMG.expect.json.new"
		mv "$IMG.expect.json.new" "$IMG.expect.json"
	fi
	[ "${BAKE_TOKEN:-}" = yes ] && : > "$CFG"      # the token stays in the image only
	ISHA=$(sha256_of "$IMG")
	IBYTES=$(bytes_of "$IMG")
	printf '%s  %s\n' "$ISHA" "$NAME" > "$IMG.sha256"
	MANIFEST_SHA=""
	[ -z "${TIE_BUILD_MANIFEST:-}" ] || MANIFEST_SHA=$(sha256_of "$TIE_BUILD_MANIFEST")
	WLIC=$(weights_license)
	printf '{"file":"%s","bytes":%s,"sha256":"%s","arch":"%s","boot":"uefi","row":"%s","model":"%s","quant":"%s","model_file":"MODEL.BIN","model_check_file":"MODEL.CRC","model_format":"%s","model_bytes":%s,"model_sha256":"%s","upstream":"%s","upstream_revision":"%s","extra_upstream":"%s","version":"%s","revision":"%s","licenses":"MIT AND %s","token_baked":%s%s%s}\n' \
		"$NAME" "$IBYTES" "$ISHA" "$RAW_ARCH" "$ROW" "$R_MODEL" "$R_QUANT" "${WEIGHTS##*.}" "$BYTES" "$SHA" "$R_UPSTREAM" "$R_REVISION" "$R_EXTRA" "$VERSION" "$REVISION" "$WLIC" \
		"$([ "${BAKE_TOKEN:-}" = yes ] && echo true || echo false)" \
		"${MANIFEST_SHA:+,\"build_manifest_sha256\":\"$MANIFEST_SHA\"}" \
		"$([ "$NPARTS" -gt 1 ] && printf ',"model_parts":%s,"model_part_bytes":%s' "$NPARTS" "$PART")" > "$IMG.json"
	say "$IMG: $IBYTES bytes, sha256 $ISHA"
}

step_pack() {
	if [ "$ATTACH" = no ]; then say "# $NAME is not packed: it is not attached to the release"; return 0; fi
	need_tool gzip
	if [ -n "$DRY_RUN" ]; then
		say "+ gzip -9 -n -c $IMG > $GZ; write $GZ.sha256"
		return 0
	fi
	[ -f "$IMG" ] || die "no $IMG: run the build step first"
	gzip -9 -n -c "$IMG" > "$GZ.tmp"
	mv "$GZ.tmp" "$GZ"
	ZSHA=$(sha256_of "$GZ")
	ZBYTES=$(bytes_of "$GZ")
	printf '%s  %s\n' "$ZSHA" "$NAME.gz" > "$GZ.sha256"
	say "$GZ: $ZBYTES bytes, sha256 $ZSHA"
	[ "$ZBYTES" -lt "$LIMIT" ] || say "# note: 2 GiB or more: the upload step sends it in parts"
}

step_sign() {
	need_tool cosign
	[ -n "$DRY_RUN" ] || [ -f "$IMG" ] || die "no $IMG: run the build step first"
	_files="$IMG $IMG.sha256"
	[ "$ATTACH" = yes ] || _files="$IMG.sha256"
	if [ "$ATTACH" = yes ]; then if [ -n "$DRY_RUN" ] || [ -f "$GZ" ]; then _files="$_files $GZ $GZ.sha256"; fi; fi
	[ -n "$PROOF" ] || [ ! -f "$IMG.expect.json" ] || PROOF="$IMG.expect.json"     # (a CPU image built with its manifest has one, too)
	_files="$_files${PROOF:+ $PROOF}"
	[ -n "$DRY_RUN" ] || [ -z "$PROOF" ] || [ -f "$PROOF" ] || die "no $PROOF: run the build step first"
	for _f in $_files; do
		[ -n "$DRY_RUN" ] || [ "$(bytes_of "$_f")" -lt 5368709120 ] || die "$_f: 5 GiB or more, and cosign holds a file in memory more than twice over: sign its checksum"
	done
	if [ -n "${COSIGN_KEY:-}" ]; then
		# (COSIGN_CONFIG: a rehearsal's, without the public log)
		for _f in $_files; do retry cosign sign-blob --yes --key "$COSIGN_KEY" ${COSIGN_CONFIG:+--signing-config "$COSIGN_CONFIG"} --bundle "$_f.sigstore.json" "$_f"; done
	elif [ -n "${ACTIONS_ID_TOKEN_REQUEST_URL:-}" ] || [ -n "${KEYLESS_INTERACTIVE:-}" ] || [ -n "$DRY_RUN" ]; then
		[ -n "${ACTIONS_ID_TOKEN_REQUEST_URL:-}${KEYLESS_INTERACTIVE:-}" ] || say "# keyless: outside GitHub Actions this would be refused (COSIGN_KEY, or KEYLESS_INTERACTIVE=1)"
		for _f in $_files; do retry cosign sign-blob --yes --bundle "$_f.sigstore.json" "$_f"; done
	else
		die "keyless signing needs the OIDC token of a GitHub Actions run; set COSIGN_KEY, or KEYLESS_INTERACTIVE=1"
	fi
}

step_upload() {
	set --
	need_tool gh
	: "${GH_REPO:=${SOURCE_URL#https://github.com/}}"
	case $GH_REPO in */*) ;; *) die "GH_REPO=$GH_REPO is not OWNER/NAME" ;; esac
	case $GH_REPO in *://*) die "SOURCE_URL is not on github.com: set GH_REPO=OWNER/NAME" ;; esac
	TAG="v$VERSION"
	if [ -z "$DRY_RUN" ]; then
		[ "$ATTACH" = no ] || set -- "$GZ" "$GZ.sha256"
		for _f in "$IMG" "$IMG.sha256" "$IMG.json" "$@"; do
			[ -f "$_f" ] || die "no $_f: run the build and pack steps first"
		done
		# a release asset is public once the release is: the gate of publish-*.sh
		VISIBILITY=public cfg_gate "$IMG"
		gpu_gate "$IMG"
		# (a private build need not be signed; the release workflow signs, and verifies without this)
		CHECKSUM_ONLY=1 sh "$DIST/verify.sh" --raw "$IMG" >/dev/null || die "$IMG does not match its checksum or signature"
		ZBYTES=0
		if [ "$ATTACH" = yes ]; then
			CHECKSUM_ONLY=1 sh "$DIST/verify.sh" --raw "$GZ" >/dev/null || die "$GZ does not match its checksum or signature"
			_unz=$(gzip -dc "$GZ" | sha256sum | cut -d ' ' -f 1)
			[ "$_unz" = "$(cut -d ' ' -f 1 < "$IMG.sha256")" ] || die "$GZ does not unpack to $IMG"
			ZBYTES=$(bytes_of "$GZ")
		fi
	elif [ "$ATTACH" = no ]; then
		ZBYTES=0
		say "+ check LLM.CFG of $IMG (no api_key=, no metadata=off, no metadata_addr=) and $IMG against its .sha256 and bundle; the image is not attached"
	else
		ZBYTES=${ZBYTES:-0}
		say "+ check LLM.CFG of $IMG (no api_key=, no metadata=off, no metadata_addr=), $IMG and $GZ against their .sha256 and bundles, and that $GZ unpacks to $IMG"
	fi
	FILES="$IMG.sha256 $IMG.json"
	[ "$ATTACH" = no ] || FILES="$GZ.sha256 $FILES"
	[ -n "$PROOF" ] || [ ! -f "$IMG.expect.json" ] || PROOF="$IMG.expect.json"     # (a CPU image built with its manifest has one, too)
	if [ -n "$PROOF" ]; then
		[ -n "$DRY_RUN" ] || [ -f "$PROOF" ] || die "no $PROOF: run the build step first"
		FILES="$FILES $PROOF"
	fi
	set -- ${PROOF:+"$PROOF.sigstore.json"}
	if [ "$ATTACH" = no ]; then set -- "$IMG.sha256.sigstore.json" "$@"; else set -- "$GZ.sigstore.json" "$GZ.sha256.sigstore.json" "$IMG.sigstore.json" "$IMG.sha256.sigstore.json" "$@"; fi
	for _b in "$@"; do
		if [ -f "$_b" ] || [ -n "$DRY_RUN" ]; then FILES="$FILES $_b"; fi
	done
	if [ "$ATTACH" = no ]; then
		:
	elif [ "$ZBYTES" -ge "$LIMIT" ]; then
		[ -n "$DRY_RUN" ] || rm -f "$GZ".part-*
		run split -b 1900m "$GZ" "$GZ.part-"
		if [ -n "$DRY_RUN" ]; then FILES="$FILES $GZ.part-*"; else FILES="$FILES $(ls "$GZ".part-*)"; fi
	else
		FILES="$GZ $FILES"
	fi
	CLOBBER=""
	if [ -n "$DRY_RUN" ]; then
		say "+ gh release view $TAG --repo $GH_REPO   # if there is no such release:"
		say "+ $(q gh release create "$TAG" --repo "$GH_REPO" --draft --verify-tag --title "$PROJECT $TAG" --notes "Draft made by scripts/dist/raw-image.sh.")"
		say "# a draft: files of the same name are replaced (--clobber); a published release: refused if it has one"
	elif ! gh_release "$TAG" --json isDraft,assets --jq '(.isDraft|tostring), .assets[].name'; then
		gh release create "$TAG" --repo "$GH_REPO" --draft --verify-tag --title "$PROJECT $TAG" \
			--notes "Draft made by scripts/dist/raw-image.sh."
	elif _rel=$GH_REL; [ "$(printf '%s\n' "$_rel" | head -n 1)" = true ]; then
		CLOBBER=--clobber
	else
		for _f in $FILES; do
			if printf '%s\n' "$_rel" | tail -n +2 | grep -qxF "$(basename "$_f")"; then
				die "release $TAG is published and has $(basename "$_f") already: a published asset is not replaced"
			fi
		done
	fi
	# shellcheck disable=SC2086
	retry gh release upload "$TAG" --repo "$GH_REPO" $CLOBBER $FILES
}

for S in $STEPS; do "step_$S"; done
