#!/bin/sh
# tie-program.sh [--dry-run] [MODEL=REF ...] -- the program `tie` of a release
# (server/cmd/tie: tie start, list, stop and verify), one file for each system:
#   tie-macos-arm64 tie-macos-amd64 tie-linux-amd64 tie-linux-arm64 tie-windows-amd64.exe
# with tie-SHA256SUMS (sha256sum format) and tie-NOTICE.txt (the licences).
#   STEPS="build" (default), or any of: build sign upload
#   MODEL=REF ...  the server images that `tie start` may run, by their version tag, e.g.
#                  qwen3-4b=ghcr.io/jpr5/tie:server-qwen3-4b-q4_k_m-v1.2.3.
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
#   SPLITTING_SET  the folder of build-parts.sh with STEERING=1 SPLITTING=1.  With it there is one more download for Linux on each
#                  processor, for one model on several machines (docs/MODELS.md): tie-splitting-linux-amd64.tar.gz and -arm64.tar.gz,
#                  each a folder with the tie, the server and the engines that have the module, all of one build.  tie finds the
#                  others beside itself.  The five programs above have nothing of it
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
: "${STEPS:=build}" "${MACHINES:=}" "${CONTAINERS:=}" "${AMI_REGIONS:=}" "${NO_IMAGES:=}" "${PARTS:=}" "${SPLITTING_SET:=}"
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

go_tie() { # OS PROCESSOR FILE [TAGS]
	run env GOOS="$1" GOARCH="$2" CGO_ENABLED=0 go build -C "$REPO/server" -buildvcs=false -trimpath ${4:+-tags "$4"} \
		-ldflags="-s -w -X main.version=$VERSION -X main.commit=$REVISION" -o "$3" ./cmd/tie
}

# what a release has of tie: the programs, and the downloads with splitting if they were built
files() { # shellcheck disable=SC2086
	echo $PROGRAMS; for _f in "$OUT"/tie-splitting-*.tar.gz; do [ ! -f "$_f" ] || echo "${_f##*/}"; done; }

splits() { grep -qF "built without splitting" "$1" && return 1; return 0; }         # (a program without the module says so to whoever wants it)

splitting() { # PROCESSOR: the download for it
	_d=tie-splitting-$VERSION-linux-$1
	go_tie linux "$1" "$OUT/$_d/tie" splitting
	set -- "$1" "server-$1:server"
	case $1 in amd64) set -- "$@" engine-amd64-qwen3:asm-llm engine-amd64-qwen35:asm-llm-qwen35 ;; *) set -- "$@" "engine-$1:asm-llm" ;; esac
	_a=$1; shift
	if [ -n "$DRY_RUN" ]; then say "+ pack tie $* into tie-splitting-linux-$_a.tar.gz"; return 0; fi
	for _p; do cp "$SPLITTING_SET/${_p%:*}" "$OUT/$_d/${_p#*:}" || die "SPLITTING_SET has no ${_p%:*}"; done
	for _p in "$OUT/$_d"/*; do splits "$_p" || die "$_p has no module for splitting"; done
	! splits "$OUT/tie-linux-$_a" || die "tie-linux-$_a has the module for splitting: only the download for it does"
	cp "$OUT/tie-NOTICE.txt" "$OUT/$_d/NOTICE.txt"
	for _p in engine server server-attest nvidia-open; do echo; sed "s|@COPYRIGHT_NOTICE@|$COPYRIGHT_NOTICE|g" "$REPO/licenses/notices/$_p.txt"; done >> "$OUT/$_d/NOTICE.txt"
	cat > "$OUT/$_d/README.txt" <<-R
		TIE $VERSION, one model on several machines: https://github.com/jpr5/llm.asm/blob/v$VERSION/docs/MODELS.md#one-model-on-several-machines
		Unpack this on each of the machines and leave the files together: ./tie serve MODEL --split 1/2 --at ADDRESS
	R
	python3 - "$OUT" "$_d" "$OUT/tie-splitting-linux-$_a.tar.gz" <<-'P'
		import gzip, io, os, sys, tarfile
		top, name, to = sys.argv[1:]
		flat = io.BytesIO()                     # the same files give the same bytes
		with tarfile.open(fileobj=flat, mode="w", format=tarfile.USTAR_FORMAT) as t:
		    for f in sorted(os.listdir(os.path.join(top, name))):
		        with open(os.path.join(top, name, f), "rb") as g:
		            b = g.read()
		        i = tarfile.TarInfo(name + "/" + f)
		        i.size, i.mode = len(b), 0o644 if f.endswith(".txt") else 0o755
		        t.addfile(i, io.BytesIO(b))
		with open(to, "wb") as o:
		    o.write(gzip.compress(flat.getvalue(), 9, mtime=0))
	P
	rm -r "${OUT:?}/$_d"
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
		go_tie "$_os" "${_t#*-}" "$OUT/$P"
	done
	if [ -n "$DRY_RUN" ]; then [ -z "$SPLITTING_SET" ] || { splitting amd64; splitting arm64; }; say "+ write tie-SHA256SUMS and tie-NOTICE.txt in $OUT"; return 0; fi
	cp "$LIST" "$OUT/images.json"           # what is in them, to look at
	cp "$PARTS_LIST" "$OUT/parts.json"
	{
		cat "$REPO/licenses/notices/tie.txt"
		for _l in Apache-2.0 BSD-3-Clause-Go MIT-llm.asm; do printf '\n==== %s.txt\n\n' "$_l"; cat "$REPO/licenses/$_l.txt"; done
	} > "$OUT/tie-NOTICE.txt"
	if [ -n "$SPLITTING_SET" ]; then need_var COPYRIGHT_NOTICE "the copyright line of this project's own code"; splitting amd64; splitting arm64; fi
	put_back; trap - EXIT
	: > "$OUT/tie-SHA256SUMS"
	for P in $(files); do
		printf '%s  %s\n' "$(sha256_of "$OUT/$P")" "$P" | tee "$OUT/$P.sha256" >> "$OUT/tie-SHA256SUMS"
	done
	cat "$OUT/tie-SHA256SUMS"
}

step_sign() {
	need_tool cosign
	for P in $(files); do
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
	for P in $(files); do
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
