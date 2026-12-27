#!/bin/sh
# tie-program.sh [--dry-run] [MODEL=REF ...] -- the program `tie` of a release
# (server/cmd/tie: tie start, list, stop and verify), one file for each system:
#   tie-macos-arm64 tie-macos-amd64 tie-linux-amd64 tie-linux-arm64 tie-windows-amd64.exe
# with tie-SHA256SUMS (sha256sum format) and tie-NOTICE.txt (the licences).
#   STEPS="build" (default), or any of: build sign upload
#   MODEL=REF ...  the attesting images `tie start` may run, by their version tag, e.g.
#                  qwen3-4b=ghcr.io/jpr5/tie:server-qwen3-4b-q4_k_m-v1.2.3-attest.
#                  start-images.py reads what each has to prove and it is built
#                  into the program. With none (and no MACHINES or CONTAINERS) the build is
#                  refused, unless NO_IMAGES=1
#   MACHINES       the same for images without an operating system: arguments
#                  of start-images.py --machine, space separated
#   CONTAINERS     the GPU containers, for tie start aws --no-proof: arguments of
#                  start-images.py --container, space separated
#   AMI_REGIONS    the AWS regions with the AMIs of MACHINES, space separated (unset: us-west-2)
#   PARTS          the server images whose engine and server `tie build` puts a model
#                  beside, space separated, as parts.py takes them; or a file that
#                  parts.py wrote. With none `tie build` knows no engine, and says so
# build    build/dist/tie/: the five programs, static, without cgo. The same source,
#          Go version, images and parts give the same bytes. The checkout's own
#          images.json and parts.json are put back afterwards
# sign     cosign sign-blob of each program -> .sigstore.json beside it (keyless in
#          the release workflow, or COSIGN_KEY as in sign.sh)
# upload   all of it to the release vVERSION of $GH_REPO (default: the repository of
#          SOURCE_URL), once verify.sh --raw passes for each. On a draft, files
#          of the same name are replaced; on a published release refused.
. "$(dirname "$0")/config.sh"
dist_names; dist_version; cert_identity
: "${STEPS:=build}" "${MACHINES:=}" "${CONTAINERS:=}" "${AMI_REGIONS:=}" "${NO_IMAGES:=}" "${PARTS:=}"
OUT="$REPO/build/dist/tie"
LIST="$REPO/server/internal/start/images.json"
PARTS_LIST="$REPO/server/internal/imagebuild/parts.json"
PROGRAMS="tie-macos-arm64 tie-macos-amd64 tie-linux-amd64 tie-linux-arm64 tie-windows-amd64.exe"
for S in $STEPS; do
	case $S in build|sign|upload) ;; *) die "STEPS: build, sign, upload" ;; esac
done

put_back() {
	[ ! -f "$OUT/images.json.checkout" ] || mv "$OUT/images.json.checkout" "$LIST"
	[ ! -f "$OUT/parts.json.checkout" ] || mv "$OUT/parts.json.checkout" "$PARTS_LIST"
}

step_build() {
	need_tool go
	dist_revision
	[ $# -gt 0 ] || [ -n "$MACHINES$CONTAINERS" ] || [ "$NO_IMAGES" = 1 ] || die "no image given: tie start would know none (NO_IMAGES=1 to build it all the same)"
	if [ -z "$DRY_RUN" ]; then
		rm -rf "${OUT:?}"
		mkdir -p "$OUT"
		cp "$LIST" "$OUT/images.json.checkout"
		cp "$PARTS_LIST" "$OUT/parts.json.checkout"
		trap put_back EXIT
	fi
	if [ $# -gt 0 ] || [ -n "$MACHINES$CONTAINERS" ]; then
		for _m in $MACHINES; do set -- "$@" --machine "$_m"; done
		for _m in $CONTAINERS; do set -- "$@" --container "$_m"; done
		[ -z "$AMI_REGIONS" ] || set -- "$@" --regions "$AMI_REGIONS"
		run python3 "$DIST/start-images.py" "$@"
	fi
	if [ -f "$PARTS" ]; then run cp "$PARTS" "$PARTS_LIST"
	elif [ -n "$PARTS" ]; then
		# shellcheck disable=SC2086
		run python3 "$DIST/parts.py" $PARTS
	fi
	for P in $PROGRAMS; do
		_t=${P#tie-}; _t=${_t%.exe}
		_os=${_t%-*}; [ "$_os" != macos ] || _os=darwin
		run env GOOS="$_os" GOARCH="${_t#*-}" CGO_ENABLED=0 go build -C "$REPO/server" -buildvcs=false -trimpath \
			-ldflags="-s -w -X main.version=$VERSION -X main.commit=$REVISION" -o "$OUT/$P" ./cmd/tie
	done
	if [ -n "$DRY_RUN" ]; then say "+ write tie-SHA256SUMS and tie-NOTICE.txt in $OUT"; return 0; fi
	cp "$LIST" "$OUT/images.json"           # what is in them, to look at
	cp "$PARTS_LIST" "$OUT/parts.json"
	put_back; trap - EXIT
	{
		cat "$REPO/licenses/notices/tie.txt"
		for _l in Apache-2.0 BSD-3-Clause-Go MIT-llm.asm; do printf '\n==== %s.txt\n\n' "$_l"; cat "$REPO/licenses/$_l.txt"; done
	} > "$OUT/tie-NOTICE.txt"
	: > "$OUT/tie-SHA256SUMS"
	for P in $PROGRAMS; do
		printf '%s  %s\n' "$(sha256_of "$OUT/$P")" "$P" | tee "$OUT/$P.sha256" >> "$OUT/tie-SHA256SUMS"
	done
	cat "$OUT/tie-SHA256SUMS"
}

step_sign() {
	need_tool cosign
	for P in $PROGRAMS; do
		F="$OUT/$P"
		[ -n "$DRY_RUN" ] || [ -f "$F" ] || die "no $F: run the build step first"
		if [ -n "${COSIGN_KEY:-}" ]; then
			retry cosign sign-blob --yes --key "$COSIGN_KEY" --bundle "$F.sigstore.json" "$F"
		elif [ -n "${ACTIONS_ID_TOKEN_REQUEST_URL:-}" ] || [ -n "${KEYLESS_INTERACTIVE:-}" ] || [ -n "$DRY_RUN" ]; then
			retry cosign sign-blob --yes --bundle "$F.sigstore.json" "$F"
		else
			die "keyless signing needs the OIDC token of a GitHub Actions run; set COSIGN_KEY, or KEYLESS_INTERACTIVE=1"
		fi
	done
}

step_upload() {
	need_tool gh
	: "${GH_REPO:=${SOURCE_URL#https://github.com/}}"
	case $GH_REPO in *://*) die "SOURCE_URL is not on github.com: set GH_REPO=OWNER/NAME" ;; esac
	CLOBBER=""
	set --
	for P in $PROGRAMS; do
		if [ -z "$DRY_RUN" ]; then
			[ -f "$OUT/$P.sigstore.json" ] || die "no $OUT/$P.sigstore.json: run the sign step first"
			sh "$DIST/verify.sh" --raw "$OUT/$P" > /dev/null || die "$OUT/$P does not match its checksum or signature"
		fi
		set -- "$@" "$OUT/$P" "$OUT/$P.sigstore.json"
	done
	if [ -z "$DRY_RUN" ]; then
		# a build for a look, without images, is not a release's
		grep -q '"model"' "$OUT/images.json" || die "these programs know no image (NO_IMAGES=1): not for a release"
		_draft=$(gh release view "v$VERSION" --repo "$GH_REPO" --json isDraft --jq .isDraft) || die "no release v$VERSION in $GH_REPO"
		[ "$_draft" != true ] || CLOBBER=--clobber
	fi
	# shellcheck disable=SC2086
	retry gh release upload "v$VERSION" --repo "$GH_REPO" $CLOBBER "$@" "$OUT/tie-SHA256SUMS" "$OUT/tie-NOTICE.txt"
}

for S in $STEPS; do
	case $S in build) step_build "$@" ;; *) "step_$S" ;; esac
done
