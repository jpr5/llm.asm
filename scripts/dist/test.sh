#!/bin/sh
# test.sh -- the distribution scripts against stand-ins for cosign, docker,
# make, aws and sleep: no registry, no cloud, no build. Run: make test-dist
#   verify.sh      waiting while a registry says "not there yet", and failing
#                  at once on a signature or attestation that does not verify
#   signed-ref.sh, scripts/ci/index-of.sh  what of the registry the release takes for its own
#   build-push.sh  a version tag that exists: taken up when it is this
#                  release's own image, refused otherwise
#   publish-aws.sh the plan, the gate, block public access for AMIs, EBS
#                  encryption by default, the checks of LLM.CFG, AMI_ID
#   raw-image.sh   build, pack, sign and upload as the release workflow runs
#                  them: what is attached, drafts and published releases, the
#                  refusal of an image with a token
#   fetch-weights.sh  the Kev recipe from a pin file, against a stand-in curl
#                  and exporter; gguf and fetch rows from their pin files
#   public-amis.sh the order and the quota, arm64 and amd64 AMIs, GPU AMIs
#   GPU images     raw-image.sh and publish-aws.sh with GPU_FAMILY: names, the
#                  form the row must list, NVIDIA's files checked (against a
#                  stand-in firmware pin set: no NVIDIA files here)
#   prune-amis.sh  the newest KEEP versions kept per row and architecture (10
#                  by default, 2 in most cases here),
#                  the release being published, the newest public AMI,
#                  what is never touched
#   exact-support.sh  the file of exact versions with support, and that no
#                  prune-*.sh deletes a release it names, with made-up releases
#   smoke.sh       what is asked of each kind of row, and the retries
#   images.sh      the site's image list from a stand-in tag list
#   site-images.sh the list committed to a local stand-in of gh-pages
#   check-guide.py  a guide that promises an image the release doesn't make
#   check-release.sh  the description and topics on GitHub against
#                  repository.json, the changelog entry of a tag, and
#                  exact-support.tsv
#   newest-release.sh  and what asks it: promote.sh, publish-gcp.sh
#   rehearse_test.py   what a dry run hands from job to job (rehearse.py)
#   release_test.py    when the release workflow publishes, and what its plan job plans
#   ../baremetal/test_cleanup.py  that the cloud test rigs delete only what they made
#   ../../docker/test_export_weights.py  the names that a download's index gives
#   share_aws_test.py  the no-OS GPU images' models, stored once at AWS
#   ATTEST=1       the raw image for confidential VMs: raw-image.sh, fetch-raw.sh,
#                  publish-*.sh, prune-gcp.sh, quota-gcp.sh, boot-*.sh, machines.sh
#   GPU containers     their notices, their KIND in mirror.sh and sign.sh, and
#                  scripts/gpu/check_container.py and image_kit.py on
#                  made-up images
#   mirror.sh, quota-gcp.sh, scripts/ci/retry.sh, and publish-*.sh and
#                  raw-image.sh run again after a failure
# The scripts run from a copy in a repository of its own under $TMPDIR, so
# build/ of this tree is not touched. publish-aws.sh and raw-image.sh need
# mtools, dosfstools and gdisk for a small raw image; without them those
# parts are skipped.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$(cd "$HERE/../.." && pwd)
T=$(mktemp -d "${TMPDIR:-/tmp}/dist-test.XXXXXX")
trap 'rm -rf "${T:?}"' EXIT
unset GITHUB_RUN_ID GITHUB_REPOSITORY GITHUB_SERVER_URL ACTIONS_ID_TOKEN_REQUEST_URL \
	CERT_IDENTITY_REGEXP CERT_ISSUER COSIGN_PUBKEY COSIGN_KEY VERIFY_WAIT VERIFY_BACKOFF \
	DIGEST FORCE_TAG OCI_OUT PUSH DRY_RUN PUBLISH IMG SNAPSHOT_ID AMI_ID UNBLOCK_PUBLIC_AMIS \
	PUBLISH_REGIONS AWS_REGION VISIBILITY STEPS WEIGHTS BAKE_TOKEN TOKEN_FILE EXTRA_CFG \
	GH_REPO GH_TOKEN GITHUB_ENV MODEL_REVISION EXTRA_REVISION HF_TOKEN HF_ENDPOINT \
	RAW_ARCH ATTEST CVM_ROWS TIE EXPECT AMI_OWNER TOKEN WAIT GITHUB_STEP_SUMMARY KEEP AMI_REGIONS EXACT_SUPPORT TODAY RETRIES NEWEST INCOMING SHARE_SNAPSHOTS 2>/dev/null || true

R="$T/repo"
mkdir -p "$R/scripts" "$R/aarch64/baremetal"
cp -R "$HERE" "$R/scripts/dist"
rm -f "$R/scripts/dist/config.local.sh"
cp -R "$SRC/licenses" "$R/licenses"
cp "$SRC/aarch64/baremetal/mkimage.sh" "$R/aarch64/baremetal/"
cp "$SRC/scripts/tiecrc.py" "$SRC/scripts/clock.sh" "$SRC/scripts/modules.sh" "$R/scripts/"
mkdir -p "$R/server/internal"; cp "$SRC/server/exact.version" "$R/server/"; cp -R "$SRC/server/internal/modules" "$SRC/server/internal/settings" "$R/server/internal/"
cp -R "$SRC/scripts/ci" "$R/scripts/ci"
# scripts/gpu/firmware.sh with a stand-in pin set (two small files in place
# of NVIDIA's firmware and licence, already "fetched" into build/), so the
# GPU image checks run without NVIDIA's package
mkdir -p "$R/scripts/gpu" "$R/gpu" "$T/fw/firmware"
cp "$SRC/scripts/gpu/firmware.sh" "$SRC/scripts/gpu/image.sh" "$R/scripts/gpu/"
head -c 70000 /dev/urandom > "$T/fw/firmware/gsp_ga10x.bin"
printf 'Stand-in licence text.\n' > "$T/fw/LICENSE"
{
	echo "version 0.0-test"
	echo "run https://stub.invalid/x.run 1 $(printf x | sha256sum | cut -d ' ' -f 1)"
	echo "file firmware/gsp_ga10x.bin 70000 $(sha256sum < "$T/fw/firmware/gsp_ga10x.bin" | cut -d ' ' -f 1)"
	echo "file LICENSE $(wc -c < "$T/fw/LICENSE" | tr -d ' ') $(sha256sum < "$T/fw/LICENSE" | cut -d ' ' -f 1)"
} > "$R/gpu/firmware.pins"
mkdir -p "$R/scripts/baremetal/azure" "$R/scripts/baremetal/gcp"
cp "$SRC/scripts/baremetal/azure/vhd.py" "$R/scripts/baremetal/azure/"
cp "$SRC/scripts/baremetal/gcp/pack.py" "$R/scripts/baremetal/gcp/"
mkdir -p "$R/scripts/site/families"
cp "$SRC/scripts/site/families/release.yml" "$R/scripts/site/families/"
git -C "$R" init -q
git -C "$R" add -A
git -C "$R" -c user.name=test -c user.email=test@example.invalid -c commit.gpgsign=false commit -qm test
D="$R/scripts/dist"
REV=$(git -C "$R" rev-parse HEAD)

export PROJECT=tie OWNER=jpr5 VERSION=0.5.0 SOURCE_URL=https://github.com/jpr5/llm.asm
export COPYRIGHT_NOTICE='Copyright (c) 2026 Test' MIRRORS=public.ecr.aws/alias/tie
export STUB="$T/stub"
mkdir -p "$STUB" "$T/bin"
MAKE=$(command -v make)
OWN_PATH=$PATH
PATH="$T/bin:$PATH"; export PATH

# --- stand-ins -------------------------------------------------------------
# cosign: verify / verify-attestation answer from $STUB/cosign.verify and
# $STUB/cosign.att, one line per call ("ok" or cosign's error text), the
# last line again once they run out.  verify-blob fails with the text of $STUB/cosign.blob, if that is there.
cat > "$T/bin/cosign" <<'EOF'
#!/bin/sh
echo "cosign $*" >> "$STUB/calls"
if [ "$1" = sign-blob ]; then
	prev=""; for a in "$@"; do [ "$prev" = --bundle ] && echo '{"stub":"bundle"}' > "$a"; prev=$a; done
	exit 0
fi
if [ "$1" = verify-blob ]; then
	case " $* " in *" --help "*) echo "Verify a signature on the supplied blob"; exit 0 ;; esac
	[ ! -f "$STUB/cosign.blob" ] || { cat "$STUB/cosign.blob" >&2; exit 1; }
	[ -f "$STUB/cosign.quiet" ] || echo "Verified OK" >&2
	exit 0
fi
case $1 in verify) f=$STUB/cosign.verify ;; verify-attestation) f=$STUB/cosign.att ;; *) exit 0 ;; esac
n=$(cat "$f.n" 2>/dev/null || echo 0); n=$((n + 1)); echo "$n" > "$f.n"
total=$(wc -l < "$f"); [ "$n" -le "$total" ] || n=$total
line=$(sed -n "${n}p" "$f")
if [ "$line" = ok ]; then
	if [ "$1" = verify-attestation ]; then
		p=$(printf '{"predicate":{"Data":"{\\"row\\":\\"stub\\"}","Timestamp":"x"}}' | base64 | tr -d '\n')
		printf '{"payloadType":"application/vnd.in-toto+json","payload":"%s"}\n' "$p"
	else
		echo '[{"critical":{}}]'
	fi
	exit 0
fi
printf 'Error: %s\nmain.go:74: error during command execution: %s\n' "$line" "$line" >&2
exit 1
EOF
# docker: imagetools inspect answers from $STUB/docker.digest and
# $STUB/docker.image.json; no $STUB/docker.digest: the tag does not exist
cat > "$T/bin/docker" <<'EOF'
#!/bin/sh
echo "docker $*" >> "$STUB/calls"
[ "$1 $2 $3" = "buildx imagetools inspect" ] || exit 0
[ ! -f "$STUB/docker.down" ] || { if [ -s "$STUB/docker.down" ]; then cat "$STUB/docker.down"; else echo "ERROR: failed to do request: connection reset by peer"; fi >&2; exit 1; }
[ -f "$STUB/docker.digest" ] || { echo "ERROR: $4: not found" >&2; exit 1; }
case "$*" in
*".Manifest.Digest"*) cat "$STUB/docker.digest" ;;
*"json .Image"*) cat "$STUB/docker.image.json" ;;
*) echo "Name: $4" ;;
esac
EOF
# make: the build; writes the digest into the --metadata-file of DOCKER_FLAGS
cat > "$T/bin/make" <<'EOF'
#!/bin/sh
echo "make $*" >> "$STUB/calls"
flags=""; dir=.; prev=""
for a in "$@"; do
	case $a in DOCKER_FLAGS=*) flags=${a#DOCKER_FLAGS=} ;; esac
	[ "$prev" = -C ] && dir=$a; prev=$a
done
case " $* " in
*" baremetal-a64 "*|*" baremetal-a64-tls "*)
	e=asmllm-dual; case " $* " in *" baremetal-a64-tls "*) e=tls-$e ;; esac
	mkdir -p "$dir/build/a64/bm/$e"
	head -c 4096 /dev/zero > "$dir/build/a64/bm/$e/BOOTAA64.EFI" ;;
*" baremetal-x86 "*|*" baremetal-x86-cvm "*|*" baremetal-x86-tls "*|*" baremetal-x86-nitro-tls "*)
	e=echo; for a in "$@"; do case $a in BMX_ENGINE=*) e=${a#BMX_ENGINE=} ;; esac; done
	case " $* " in
	*" baremetal-x86-cvm "*) e=cvm-$e ;;
	*" baremetal-x86-tls "*) e=tls-$e ;;
	*" baremetal-x86-nitro-tls "*) e=nitro-tls-$e ;;
	esac
	mkdir -p "$dir/build/x86/bm/$e"
	head -c 4096 /dev/zero > "$dir/build/x86/bm/$e/BOOTX64.EFI" ;;
*" tie "*)                # tie expect
	mkdir -p "$dir/build"
	printf '#!/bin/sh\necho "{\\"stub\\":\\"$*\\"}"\n' > "$dir/build/tie"
	chmod +x "$dir/build/tie" ;;
*" tie-crc "*)            # the Go tool, as scripts/tiecrc.py (same files)
	mkdir -p "$dir/build"
	printf '#!/bin/sh\nshift; exec python3 "%s/scripts/tiecrc.py" write "$@"\n' "$dir" > "$dir/build/tie-crc"
	chmod +x "$dir/build/tie-crc" ;;
esac
eval "set -- $flags"
while [ $# -gt 0 ]; do
	case $1 in --metadata-file) printf '{"containerimage.digest":"sha256:%064d"}\n' 7 > "$2" ;; --label) echo "label $2" >> "$STUB/labels" ;; esac
	shift
done
EOF
cat > "$T/bin/sleep" <<'EOF'
#!/bin/sh
echo "$1" >> "$STUB/sleeps"
EOF
# aws: canned answers; block public access per region in $STUB/bpa.REGION
cat > "$T/bin/aws" <<'EOF'
#!/bin/sh
echo "aws $*" >> "$STUB/calls"
region=us-west-2; prev=""
for a in "$@"; do [ "$prev" = --region ] && region=$a; prev=$a; done
case "$1 $2" in
"ec2 get-ebs-encryption-by-default") cat "$STUB/ebd.$region" 2>/dev/null || echo False ;;
"ec2 get-image-block-public-access-state")
	s=$(cat "$STUB/bpa.$region" 2>/dev/null || echo unblocked)
	case $s in pending*) n=${s#pending}; if [ "$n" -ge 1 ]; then echo "pending$((n - 1))" > "$STUB/bpa.$region"; echo block-new-sharing; else echo unblocked > "$STUB/bpa.$region"; echo unblocked; fi ;;
	*) echo "$s" ;; esac ;;
"ec2 disable-image-block-public-access") echo pending2 > "$STUB/bpa.$region"; echo '{"ImageBlockPublicAccessState":"unblocked"}' ;;
"ec2 import-snapshot") echo import-snap-1 ;;
"ec2 describe-import-snapshot-tasks") printf 'completed\tsnap-1\n' ;;
"ec2 describe-snapshots") case "$*" in
	*"tie:base"*) s=$(printf '%s\n' "$*" | sed -n 's/.*--snapshot-ids \([^ ]*\).*/\1/p'); if [ -f "$STUB/tags.fail" ]; then exit 254; fi; if grep -qx "$s" "$STUB/bases" 2>/dev/null; then echo some-row; else echo None; fi ;;
	*"--owner-ids self"*) s=$(printf '%s\n' "$*" | sed -n 's/.*--snapshot-ids \([^ ]*\).*/\1/p'); grep -qx "$s" "$STUB/foreign" 2>/dev/null || echo "$s" ;;
	*) cat "$STUB/encrypted" 2>/dev/null || echo False ;; esac ;;
"sts get-caller-identity") echo 111122223333 ;;
"ec2 deregister-image") [ ! -f "$STUB/hook" ] || sh "$STUB/hook"
	[ ! -f "$STUB/fail" ] || ! printf '%s\n' "$*" | grep -qFf "$STUB/fail" || exit 254 ;;
"ec2 register-image") echo ami-home ;;
"ec2 copy-image") echo "ami-$region" ;;
"ec2 describe-images") case "$*" in
	*"[Name,ImageId,State"*) cat "$STUB/amis.$region" 2>/dev/null ;;
	*"block-device-mapping.snapshot-id"*) s=$(printf '%s\n' "$*" | sed -n 's/.*snapshot-id,Values=\([^ ]*\).*/\1/p'); cat "$STUB/used.$s" 2>/dev/null ;;
	*"Name=name,Values="*"--query Images[0].ImageId "*) cat "$STUB/have.$region" 2>/dev/null || echo None ;;
	*"[ImageId,SourceImageId]"*) n=$(printf '%s\n' "$*" | sed -n 's/.*Name=name,Values=\([^ ]*\).*/\1/p'); cat "$STUB/ids.$region.$n" 2>/dev/null ;;
	*--image-ids*"[ImageId,Public"*) i=$(printf '%s\n' "$*" | sed -n 's/.*--image-ids \([^ ]*\).*/\1/p') n=$(printf '%s\n' "$*" | sed -n 's/.*Name=name,Values=\([^ ]*\).*/\1/p'); cat "$STUB/img.$region.$n" "$STUB/old.$region.$n" 2>/dev/null | grep "^$i	" || echo None ;;
	*"[ImageId,Public"*) n=$(printf '%s\n' "$*" | sed -n 's/.*Name=name,Values=\([^ ]*\).*/\1/p'); cat "$STUB/img.$region.$n" 2>/dev/null || echo None ;;
	*Ebs.SnapshotId*) cat "$STUB/ami-snapshot" 2>/dev/null || echo None ;;
	*OwnerId*) echo 111122223333 ;; *"length(Images)"*) cat "$STUB/public.$region" 2>/dev/null || echo 0 ;; *) echo available ;; esac ;;
"service-quotas get-service-quota") q=$(cat "$STUB/quota.$region" 2>/dev/null || echo 5.0); [ "$q" != FAIL ] || exit 254; echo "$q" ;;
"iam get-role") echo '{}' ;;
# one object: its bytes, and a number for when it was written. $STUB/s3.early: another writer's bytes are
# there right after the upload; $STUB/s3.swap: they come while AWS imports; $STUB/s3.touch: written again, the same bytes
"s3 cp")
	for a in "$@"; do case $a in s3://*) echo "$a" > "$STUB/s3.key" ;; /*) cp "$a" "$STUB/s3.object" ;; esac; done
	echo 1 > "$STUB/s3.when"; [ ! -f "$STUB/s3.early" ] || cp "$STUB/s3.early" "$STUB/s3.object" ;;
"s3api head-object") python3 "$STUB/../s3head.py" "$STUB/s3.object" "$(cat "$STUB/s3.when")" "$*" || exit 254 ;;
esac
if [ "$1 $2" = "ec2 import-snapshot" ]; then
	[ ! -f "$STUB/s3.swap" ] || { cp "$STUB/s3.swap" "$STUB/s3.object"; echo 2 > "$STUB/s3.when"; }
	[ ! -f "$STUB/s3.touch" ] || echo 2 > "$STUB/s3.when"
fi
exit 0
EOF
# what S3 says of an object (staged.py): a sum over the parts' own, or with S3_PART=1000000000000 of one piece
cat > "$T/s3head.py" <<'EOF'
import base64, hashlib, json, os, sys
b, part = open(sys.argv[1], "rb").read(), int(os.environ.get("S3_PART", 8 << 20))
p = [hashlib.sha256(b[i:i + part]).digest() for i in range(0, len(b), part)]
h = p[0] if part > len(b) else hashlib.sha256(b"".join(p)).digest()
print(json.dumps({"ContentLength": min(part, len(b)) if "--part-number" in sys.argv[3] else len(b), "LastModified": sys.argv[2],
                  "ETag": "e", "ChecksumSHA256": base64.b64encode(h).decode() + ("" if part > len(b) else "-%d" % len(p))}))
EOF
# crane: digest answers from $STUB/crane.REF (/ and : as _): a digest, or an
# error text that starts with "!"; no such file: MANIFEST_UNKNOWN. manifest and
# config of a digest: $STUB/manifest.DIGEST, $STUB/config.DIGEST
cat > "$T/bin/crane" <<'EOF'
#!/bin/sh
echo "crane $*" >> "$STUB/calls"
f="$STUB/crane.$(printf '%s' "$2" | tr '/:' '__')"
case $1 in
digest) p=${2#*/}; none="!GET https://${2%%/*}/v2/${p%:*}/manifests/${p##*:}: MANIFEST_UNKNOWN: manifest unknown"
	l=$(cat "$f" 2>/dev/null || echo "$none")
	# ($STUB/crane.late: so many questions after a copy the tag isn't known yet)
	n=$(cat "$STUB/crane.late" 2>/dev/null || echo 0)
	if [ -f "$f" ] && [ "$n" -gt 0 ]; then echo $((n - 1)) > "$STUB/crane.late"; l=$none; fi
	case $l in '!'*) echo "Error: ${l#?}" >&2; exit 1 ;; esac; echo "$l" ;;
copy) echo "${2#*@}" > "$STUB/crane.$(printf '%s' "$3" | tr '/:' '__')" ;;
manifest|config) cat "$STUB/$1.${2#*@}" 2>/dev/null || { echo "Error: MANIFEST_UNKNOWN" >&2; exit 1; } ;;
esac
EOF
# az, gcloud: every call recorded; a storage key, a gallery's public name.
# az: $STUB/az.gallery holds the gallery's sharing (Community, or empty for a
# private one); no such file: there is no gallery. $STUB/az.defs and
# $STUB/az.versions.DEF list image definitions and versions (NAME<TAB>STATE).
# gcloud: $STUB/gcloud.images lists images (NAME<TAB>FAMILY<TAB>STATUS); an
# image named in $STUB/gcloud.exists (NAME<TAB>ID<TAB>STATUS) exists
# already, and one that was made since has the id 4242, or what $STUB/gcloud.other says; $STUB/gcloud.quotas is the project's (METRIC<TAB>LIMIT<TAB>USAGE).
# $STUB/az.definition: the definition of the row exists; $STUB/az.version: its
# version (STATE, then when it was made). A call that has the text in $STUB/fail fails.
cat > "$T/bin/az" <<'EOF'
#!/bin/sh
echo "az $*" >> "$STUB/calls"
[ ! -s "$STUB/fail" ] || ! printf '%s\n' "$*" | grep -qFf "$STUB/fail" || exit 1
case "$1 $2" in
"storage account") case "$3" in keys) echo key ;; esac ;;
"storage blob") case "$3" in show) if [ -f "$STUB/az.written" ] && grep -q 'image-version create' "$STUB/calls"; then echo '"0x2"'; else echo '"0x1"'; fi ;; esac ;;
"sig create") case "$*" in *"--permissions community"*) echo Community ;; *) echo ;; esac > "$STUB/az.gallery" ;;
"sig show")
	[ -f "$STUB/az.gallery" ] || exit 3
	case "$*" in *sharingProfile.permissions*) if [ -f "$STUB/az.shared-later" ] && grep -q 'blob upload' "$STUB/calls"; then cat "$STUB/az.shared-later"; else cat "$STUB/az.gallery"; fi ;; *publicNames*) echo pub-name ;; *) echo gallery ;; esac ;;
"sig image-definition") case "$3" in list) cat "$STUB/az.defs" 2>/dev/null ;; show) cat "$STUB/az.definition" 2>/dev/null || exit 3 ;; esac ;;
"sig image-version") case "$3" in
	list) d=$(printf '%s\n' "$*" | sed -n 's/.*--gallery-image-definition \([^ ]*\).*/\1/p'); cat "$STUB/az.versions.$d" 2>/dev/null ;;
	delete) [ ! -f "$STUB/hook" ] || sh "$STUB/hook" ;;
	show) case "$*" in *"--query id"*) echo /subscriptions/s/galleries/g/images/d/versions/v ;; *"--query publishingProfile.publishedDate"*) echo 2026-12-30T01:02:03.4+00:00 ;; *) cat "$STUB/az.version" 2>/dev/null || exit 3 ;; esac ;;
	esac ;;
"group show") exit 3 ;;
"vm boot-diagnostics") [ "$3" != get-boot-log ] || cat "$STUB/console" 2>/dev/null ;;
"vm show") case "$*" in *vmId*) echo vm-id-1 ;; *) echo 192.0.2.1 ;; esac ;;
esac
exit 0
EOF
cat > "$T/bin/gcloud" <<'EOF'
#!/bin/sh
echo "gcloud $*" >> "$STUB/calls"
[ ! -s "$STUB/fail" ] || ! printf '%s\n' "$*" | grep -qFf "$STUB/fail" || exit 1
case "$*" in
"compute images describe "*) l=$(grep "^$4	" "$STUB/gcloud.exists" 2>/dev/null) || { grep -q "images create $4 " "$STUB/calls" && l="$4	$(cat "$STUB/gcloud.other" 2>/dev/null || echo 4242)	READY"; } || exit 1; case "$*" in *"value(family)"*) cat "$STUB/gcloud.family" 2>/dev/null ;; *"value(id)"*) printf '%s\n' "$l" | cut -f 2 ;; *) printf '%s\n' "${l#*	}" ;; esac ;;
"compute project-info describe "*) cat "$STUB/gcloud.quotas" 2>/dev/null || exit 1 ;;
"compute images delete "*) [ ! -f "$STUB/hook" ] || sh "$STUB/hook" ;;
"compute images list "*) cat "$STUB/gcloud.images" 2>/dev/null ;;
"compute images update "*) [ ! -f "$STUB/gcloud.later" ] || cp "$STUB/gcloud.later" "$STUB/gcloud.images" ;;
"projects describe "*) cat "$STUB/gcloud.number" 2>/dev/null || exit 1 ;;
# one object: its bytes and its generation. $STUB/gcs.early: another writer's are there right after the upload;
# $STUB/gcs.swap: they come while the image is made
"storage cp "*) for a in "$@"; do case $a in /*) cp "$a" "$STUB/gcs.object" ;; esac; done; echo 1001 > "$STUB/gcs.gen"
	[ ! -f "$STUB/gcs.early" ] || cp "$STUB/gcs.early" "$STUB/gcs.object" ;;
"compute images create "*) case "$* " in *" --project p "*) ;; *) exit 1 ;; esac
	case "$*" in *"--format=value(id)"*) echo 4242 ;; *) printf 'NAME PROJECT STATUS\n%s p READY\n' "$4" ;; esac
	[ ! -f "$STUB/gcs.swap" ] || echo 1002 > "$STUB/gcs.gen" ;;
"storage objects describe "*) printf '%s\t%s\n' "$(cat "$STUB/gcs.gen")" "$(python3 -c 'import base64, hashlib, sys; print(base64.b64encode(hashlib.md5(open(sys.argv[1], "rb").read()).digest()).decode())' "$STUB/gcs.object")" ;;
"compute instances get-serial-port-output "*) cat "$STUB/console" 2>/dev/null ;;
"compute instances describe "*) case "$*" in *"value(id)"*) echo 77 ;; *) echo 192.0.2.1 ;; esac ;;
esac
exit 0
EOF
# gh: release view answers from $STUB/gh.release (first line isDraft, then
# the asset names); no such file: there is no release
cat > "$T/bin/gh" <<'EOF'
#!/bin/sh
echo "gh $*" >> "$STUB/calls"
case "$1 $2" in
"api --paginate") [ -f "$STUB/gh.releases" ] || { echo "HTTP 503" >&2; exit 1; }; cat "$STUB/gh.releases" ;;
"api repos/"*) [ -f "$STUB/gh.repo" ] || { echo "HTTP 503" >&2; exit 1; }; cat "$STUB/gh.repo" ;;
"release view") if [ -s "$STUB/gh.down" ]; then n=$(cat "$STUB/gh.down"); [ "$n" -le 0 ] || { echo $((n - 1)) > "$STUB/gh.down"; echo "read: connection reset by peer" >&2; exit 1; }; fi
	[ -f "$STUB/gh.release" ] || { echo "release not found" >&2; exit 1; }; cat "$STUB/gh.release" ;;
esac
exit 0
EOF
# curl: writes the URL and a newline as the file's content, or
# $STUB/curl.json if there is one; fails while $STUB/curl.fail counts down;
# answers 400 to what $STUB/curl.refuse is part of
cat > "$T/bin/curl" <<'EOF'
#!/bin/sh
echo "curl $*" >> "$STUB/calls"
case " $* " in *" -K - "*) sed 's/^/its settings: /' >> "$STUB/calls" ;; esac
out=""; prev=""; url=""
for a in "$@"; do [ "$prev" = -o ] && out=$a; case $a in http*) url=$a ;; esac; prev=$a; done
if [ -s "$STUB/curl.fail" ]; then
	n=$(cat "$STUB/curl.fail"); if [ "$n" -gt 0 ]; then echo $((n - 1)) > "$STUB/curl.fail"; exit 7; fi
fi
if [ -s "$STUB/curl.refuse" ] && printf '%s\n' "$*" | grep -qF -f "$STUB/curl.refuse"; then printf 400; exit 22; fi
if [ -f "$STUB/curl.json" ]; then cat "$STUB/curl.json" > "$out"; else printf '%s\n' "$url" > "$out"; fi
EOF
chmod +x "$T/bin/"*

# --- helpers ---------------------------------------------------------------
PASS=0; FAILED=0
reset() { rm -rf "$STUB"; mkdir -p "$STUB"; : > "$STUB/calls"; rm -rf "$R/build"; }
check() {  # check NAME CONDITION...
	_n=$1; shift
	if "$@"; then PASS=$((PASS + 1)); else FAILED=$((FAILED + 1)); echo "FAIL: $_n" >&2; sed 's/^/    /' "$T/out" >&2; fi
}
runs() { _rc=0; "$@" > "$T/out" 2>&1 || _rc=$?; }      # sets _rc, output in $T/out
rc_is() { [ "$_rc" -eq "$1" ]; }
rc_not0() { [ "$_rc" -ne 0 ]; }
out_has() { grep -q -- "$1" "$T/out"; }
calls_have() { grep -qF -- "$1" "$STUB/calls"; }
calls_re() { grep -q -- "$1" "$STUB/calls"; }
calls_lack() { ! grep -qF -- "$1" "$STUB/calls"; }
count() { grep -cF -- "$1" "$STUB/calls" || true; }
sleeps() { [ -f "$STUB/sleeps" ] || return 0; tr '\n' ' ' < "$STUB/sleeps" | sed 's/ $//'; }
seq_file() { printf '%s\n' "$@" > "$STUB/$F"; }

REF=public.ecr.aws/alias/tie@sha256:45c7646a
NOSIG='no signatures found'
NOATT='no matching attestations: '
HARDSIG='no matching signatures: none of the expected identities matched what was in the certificate, got subjects [https://github.com/other/repo/.github/workflows/x.yml@refs/heads/main] with issuer https://token.actions.githubusercontent.com'
HARDATT='no matching attestations: none of the expected identities matched what was in the certificate'

# --- cosign: one version everywhere, by its sha256 --------------------------
cv=$(sed -n 's/^VERSION=//p' "$SRC/scripts/ci/cosign.sh")
pin() { sed -n "s/^$cv $1 //p" "$SRC/scripts/ci/cosign.sh"; }
: > "$T/out"
check "cosign: the import image has the workflows' version" grep -qx "ARG COSIGN_VERSION=$cv" "$SRC/docker/import/Dockerfile"
check "cosign: and its sha256, amd64" grep -qx "ARG COSIGN_SHA256_AMD64=$(pin linux-amd64)" "$SRC/docker/import/Dockerfile"
check "cosign: and its sha256, arm64" grep -qx "ARG COSIGN_SHA256_ARM64=$(pin linux-arm64)" "$SRC/docker/import/Dockerfile"
check "cosign: the site names it too" grep -q "/cosign:v$cv'" "$SRC/scripts/site/models.rb"
check "cosign: no workflow installs another" sh -c "! grep -rq 'uses: .*cosign' '$SRC/.github/workflows'"

# --- signed-ref.sh: a tag's digest, if this release signed it -----------------
SR="env SOURCE_URL=https://github.com/jpr5/llm.asm GITHUB_REF=refs/tags/v0.5.0 RETRIES=1"
signed_image() {  # signed_image TAG NAME-AMD64 [NAME-ARM64]: the tag, on an index of images built under those names
	reset; F=cosign.verify seq_file ok
	echo sha256:aa > "$STUB/crane.ghcr.io_jpr5_tie_$1"
	printf '{"manifests":[{"digest":"sha256:x8","platform":{"os":"linux","architecture":"amd64"}},{"digest":"sha256:a6","platform":{"os":"linux","architecture":"arm64"}},{"digest":"sha256:sb","platform":{"os":"unknown","architecture":"unknown"}}]}' > "$STUB/manifest.sha256:aa"
	printf '{"config":{"Labels":{"org.opencontainers.image.ref.name":"%s"}}}' "$2" > "$STUB/config.sha256:x8"
	printf '{"config":{"Labels":{"org.opencontainers.image.ref.name":"%s"}}}' "${3:-$2}" > "$STUB/config.sha256:a6"
}
signed_image server-x-v0.5.0 server-x-v0.5.0
runs $SR GITHUB_SHA=c0ffee sh "$D/signed-ref.sh" ghcr.io/jpr5/tie:server-x-v0.5.0
check "signed-ref: the tag with its digest" grep -qx "ghcr.io/jpr5/tie:server-x-v0.5.0@sha256:aa" "$T/out"
check "signed-ref: asks for the digest's signature, not the tag's" calls_have "cosign verify ghcr.io/jpr5/tie@sha256:aa "
check "signed-ref: by this repository's workflows at this very tag" calls_have '^https://github\.com/jpr5/llm\.asm/\.github/workflows/(release|gpu-container)\.yml@refs/tags/v0\.5\.0$'
check "signed-ref: and of this very commit" calls_have "--certificate-github-workflow-sha c0ffee"
signed_image server-x-v0.5.0 server-x-v0.5.0; F=cosign.verify seq_file "$HARDSIG"
runs $SR sh "$D/signed-ref.sh" ghcr.io/jpr5/tie:server-x-v0.5.0
check "signed-ref: signed by another: refused, and no digest" sh -c "[ $_rc -ne 0 ] && ! grep -q '@sha256:aa$' '$T/out'"
for _is in server-y-v0.5.0 eval-x-v0.5.0 server-x-v0.4.9 server-x-v0.5.0-attest ""; do
	signed_image server-x-v0.5.0 "$_is"
	runs $SR sh "$D/signed-ref.sh" ghcr.io/jpr5/tie:server-x-v0.5.0
	check "signed-ref: signed, but built as '$_is': refused, and no digest" sh -c "[ $_rc -ne 0 ] && ! grep -q '@sha256:aa$' '$T/out' && grep -q 'the tag is on another image' '$T/out'"
done
signed_image server-x-v0.5.0 server-x-v0.5.0 server-y-v0.5.0
runs $SR sh "$D/signed-ref.sh" ghcr.io/jpr5/tie:server-x-v0.5.0
check "signed-ref: one platform of another row: refused" rc_not0
signed_image server-x-v0.5.0 server-x-v0.5.0; rm "$STUB/config.sha256:a6"
runs $SR sh "$D/signed-ref.sh" ghcr.io/jpr5/tie:server-x-v0.5.0
check "signed-ref: settings that can't be read: refused" sh -c "[ $_rc -ne 0 ] && ! grep -q '@sha256:aa$' '$T/out'"
reset; runs $SR sh "$D/signed-ref.sh" ghcr.io/jpr5/tie
check "signed-ref: no tag: refused" rc_not0

# --- signed-expect.sh: what tie holds an image to, if this release signed it ----
XP="env SOURCE_URL=https://github.com/jpr5/llm.asm GITHUB_REF=refs/tags/v0.5.0 VERSION=0.5.0 RETRIES=1"
X="$T/tie-x-v0.5.0-amd64-attest.img.expect.json"; echo '{}' > "$X"
reset; runs $XP GITHUB_SHA=c0ffee sh "$D/signed-expect.sh" "$X"
check "signed-expect: signed by this release: taken" sh -c "[ $_rc -eq 0 ] && grep -q 'signed by this release' '$T/out'"
check "signed-expect: the signature is the release's, not one that lies beside the file" calls_have "gh release download v0.5.0 --repo jpr5/llm.asm --pattern tie-x-v0.5.0-amd64-attest.img.expect.json.sigstore.json"
check "signed-expect: by release.yml at this very tag" calls_have '^https://github\.com/jpr5/llm\.asm/\.github/workflows/release\.yml@refs/tags/v0\.5\.0$'
check "signed-expect: and of this very commit" calls_have "--certificate-github-workflow-sha c0ffee"
reset; F=cosign.blob seq_file "$HARDSIG"; runs $XP sh "$D/signed-expect.sh" "$X"
check "signed-expect: signed by another, or changed: refused" sh -c "[ $_rc -ne 0 ] && grep -q 'not what this release signed' '$T/out'"
for _f in tie-x-v0.5.0-amd64-attest.img.azure.txt tie-x-v0.5.0-amd64-attest.img.gcp.txt; do
	echo x > "$T/$_f"; reset; runs $XP sh "$D/signed-expect.sh" "$T/$_f"
	check "signed-expect: $_f, signed: taken" sh -c "[ $_rc -eq 0 ] && grep -q -- '--pattern $_f.sigstore.json' '$STUB/calls'"
	reset; F=cosign.blob seq_file "$HARDSIG"; runs $XP sh "$D/signed-expect.sh" "$T/$_f"
	check "signed-expect: $_f, signed by another: refused" rc_not0
done
cp "$X" "$T/tie-x-v0.4.9-amd64-attest.img.expect.json"; cp "$X" "$T/x.json"
for _f in "$T/tie-x-v0.4.9-amd64-attest.img.expect.json" "$T/x.json" "$T/none-v0.5.0-a.img.expect.json"; do
	reset; runs $XP sh "$D/signed-expect.sh" "$_f"
	check "signed-expect: ${_f##*/}: refused" rc_not0
done

# --- verify.sh -------------------------------------------------------------
reset; F=cosign.verify seq_file "$NOSIG" "$NOSIG" ok; F=cosign.att seq_file ok
runs env VERIFY_WAIT=180 sh "$D/verify.sh" "$REF"
check "verify: signature late, found on the third try" rc_is 0
check "verify: waited 5 then 10 s" [ "$(sleeps)" = "5 10" ]
check "verify: says it is waiting" out_has "not there yet"

reset; F=cosign.verify seq_file ok; F=cosign.att seq_file "$NOATT" "$NOATT" "$NOATT" ok
runs env VERIFY_WAIT=180 sh "$D/verify.sh" "$REF"
check "verify: attestation late (the 0.5.0 case), found" rc_is 0
check "verify: waited 5 10 20 s for it" [ "$(sleeps)" = "5 10 20" ]
check "verify: printed the predicate" out_has '"row": "stub"'

reset; F=cosign.verify seq_file ok; F=cosign.att seq_file "$NOATT"
runs env VERIFY_WAIT=60 sh "$D/verify.sh" "$REF"
check "verify: attestation never comes: fails" rc_not0
check "verify: spent exactly VERIFY_WAIT=60 s waiting" [ "$(sleeps)" = "5 10 20 25" ]
check "verify: says how long it waited" out_has "after waiting 60 s"

reset; F=cosign.verify seq_file "$HARDSIG"; F=cosign.att seq_file ok
runs env VERIFY_WAIT=180 sh "$D/verify.sh" "$REF"
check "verify: another signer fails at once" rc_not0
check "verify: no wait for another signer" [ -z "$(sleeps)" ]
check "verify: no attestation check after a bad signature" calls_lack verify-attestation

reset; F=cosign.verify seq_file ok; F=cosign.att seq_file "$HARDATT"
runs env VERIFY_WAIT=180 sh "$D/verify.sh" "$REF"
check "verify: attestation by another signer fails at once" rc_not0
check "verify: no wait for it" [ -z "$(sleeps)" ]

reset; F=cosign.verify seq_file ok; F=cosign.att seq_file 'none of the attestations matched the predicate type: https://github.com/jpr5/llm.asm/attestations/model/v1, found: https://slsa.dev/provenance/v1'
runs env VERIFY_WAIT=180 sh "$D/verify.sh" "$REF"
check "verify: another predicate type fails at once" rc_not0
check "verify: no wait for another predicate type" [ -z "$(sleeps)" ]

# cosign 3: a referrer is there, the other one is not yet
SIGTYPE=https://sigstore.dev/cosign/sign/v1
NOTYPE='none of the attestations matched the predicate type: https://github.com/jpr5/llm.asm/attestations/model/v1, found: '
reset; F=cosign.verify seq_file ok; F=cosign.att seq_file "$NOTYPE$SIGTYPE" "$NOTYPE$SIGTYPE,$SIGTYPE" ok
runs env VERIFY_WAIT=180 sh "$D/verify.sh" "$REF"
check "verify: the signature is there, the attestation late (cosign 3): found" rc_is 0
check "verify: waited for it" [ "$(sleeps)" = "5 10" ]
reset; F=cosign.verify seq_file ok; F=cosign.att seq_file "$NOTYPE$SIGTYPE,https://slsa.dev/provenance/v1"
runs env VERIFY_WAIT=180 sh "$D/verify.sh" "$REF"
check "verify: a signature and another predicate type fails at once" sh -c "[ $_rc -ne 0 ] && [ ! -f '$STUB/sleeps' ]"
reset; F=cosign.verify seq_file 'no matching signatures exist' ok; F=cosign.att seq_file ok
runs env VERIFY_WAIT=180 sh "$D/verify.sh" "$REF"
check "verify: the attestation is there, the signature late (cosign 3): found" rc_is 0

reset; F=cosign.verify seq_file 'no valid bundles exist in registry' ok; F=cosign.att seq_file 'no valid bundles exist in registry' ok
runs env VERIFY_WAIT=180 sh "$D/verify.sh" "$REF"
check "verify: nothing to read yet (cosign 3, the 0.8.7 case): found" rc_is 0
check "verify: waited for the signature, then for the attestation" [ "$(sleeps)" = "5 10" ]

reset; F=cosign.verify seq_file 'GET https://public.ecr.aws/v2/alias/tie/manifests/sha256-45c7646a.sig: unexpected status code 503 Service Unavailable' ok; F=cosign.att seq_file ok
runs env VERIFY_WAIT=30 sh "$D/verify.sh" "$REF"
check "verify: HTTP 503 is waited out" rc_is 0

reset; F=cosign.verify seq_file "$NOSIG" ok; F=cosign.att seq_file ok
runs sh "$D/verify.sh" "$REF"
check "verify: without VERIFY_WAIT nothing is waited for" rc_not0
check "verify: no sleep without VERIFY_WAIT" [ -z "$(sleeps)" ]

reset
runs env VERIFY_WAIT=300 sh "$D/verify.sh" --dry-run "$REF"
check "verify --dry-run" rc_is 0
check "verify --dry-run: no cosign call" calls_lack "cosign"
check "verify --dry-run: says it would wait" out_has "tried again for up to 300 s"

# --raw: the checksum is served beside the file; who made it only the bundle says
printf 'download\n' > "$T/dl.img"
(cd "$T" && sha256sum dl.img > dl.img.sha256)
reset; runs sh "$D/verify.sh" --raw "$T/dl.img"
check "verify --raw without a signature bundle: fails" rc_not0
check "verify --raw without a signature bundle: says so" out_has "no signature bundle"
runs env CHECKSUM_ONLY=1 sh "$D/verify.sh" --raw "$T/dl.img"
check "verify --raw, CHECKSUM_ONLY=1" rc_is 0
echo '{}' > "$T/dl.img.sigstore.json"
reset; runs sh "$D/verify.sh" --raw "$T/dl.img"
check "verify --raw with a bundle that says no name: refused, and says what is missing" sh -c "[ $_rc -ne 0 ] && grep -q 'dl.img.sha256.sigstore.json' '$T/out'"
echo '{}' > "$T/dl.img.sha256.sigstore.json"
reset; runs sh "$D/verify.sh" --raw "$T/dl.img"
check "verify --raw with its bundles" rc_is 0
check "verify --raw with its bundles: cosign checks the name, too" calls_re "verify-blob --bundle .*dl.img.sha256.sigstore.json --certificate-identity-regexp .*release.* .*dl.img.sha256\$"
check "verify --raw with a bundle: cosign checks it against the release workflow" calls_re "verify-blob --bundle .*dl.img.sigstore.json --certificate-identity-regexp .*release"
# a version in the name: that release has to have signed it, and those before v0.9.4 signed no names
for _v in 0.9.3:0 0.10.0:1 1.0.0:1 0.9.4:1 0.5.12:0; do
	_f="$T/tie-x-v${_v%:*}-arm64.img"; cp "$T/dl.img" "$_f"; (cd "$T" && sha256sum "${_f##*/}" > "$_f.sha256"); echo '{}' > "$_f.sigstore.json"
	reset; runs sh "$D/verify.sh" --raw "$_f"
	check "verify --raw of ${_f##*/}, whose name nobody signed: status ${_v#*:}" sh -c "[ $_rc -eq ${_v#*:} ] && grep -q 'of this name\|signed says that it is' '$T/out'"
	_e=$(printf '%s' "${_v%:*}" | sed 's/[.]/\\./g')
	check "verify --raw of ${_f##*/}: that very release signed it" calls_have "release\\.yml@refs/tags/v$_e\$ "
	rm "$_f" "$_f.sha256" "$_f.sigstore.json"
done
# a name that a tool would take for an option
mkdir -p "$T/opt"; (cd "$T/opt" && echo x > ./--help && sha256sum ./--help | sed 's,\./,,' > ./--help.sha256 && echo '{}' | tee ./--help.sha256.sigstore.json > ./--help.sigstore.json)
: > "$STUB/calls"; runs sh -c "cd '$T/opt' && sh '$D/verify.sh' --raw --help"
check "verify --raw of a file named --help: it is what cosign verifies" sh -c "[ $_rc -eq 0 ] && grep -q 'verify-blob --bundle ./--help.sigstore.json .* ./--help\$' '$STUB/calls'"
touch "$STUB/cosign.quiet"; runs sh "$D/verify.sh" --raw "$T/dl.img"
check "verify --raw: cosign ends well without a word of having verified: refused" rc_not0
rm "$STUB/cosign.quiet"
for _r in --help "" "x y"; do runs sh "$D/verify.sh" "$_r"; check "verify '$_r': no image reference: refused" rc_not0; done
# (an image too large for cosign: its checksum is signed)
mv "$T/dl.img.sigstore.json" "$T/dl.img.sha256.sigstore.json"
reset; runs sh "$D/verify.sh" --raw "$T/dl.img"
check "verify --raw with its checksum's bundle" rc_is 0
check "verify --raw with its checksum's bundle: cosign checks the checksum" calls_re "verify-blob --bundle .*dl.img.sha256.sigstore.json --certificate-identity-regexp .*release.* .*dl.img.sha256\$"
# (the signature is the checksum's, so the comparison is all that ties the image to it)
printf 'changed!\n' > "$T/dl.img"; runs sh "$D/verify.sh" --raw "$T/dl.img"
check "verify --raw: the checksum is signed, the image is another: refused" sh -c "[ $_rc -ne 0 ] && grep -q 'sha256 is' '$T/out'"
runs env CHECKSUM_ONLY=1 sh "$D/verify.sh" --raw "$T/dl.img"
check "verify --raw, CHECKSUM_ONLY=1, of another image: refused" rc_not0
printf 'download\n' > "$T/dl.img"
sed 's/dl.img/other.img/' "$T/dl.img.sha256" > "$T/x" && mv "$T/x" "$T/dl.img.sha256"
runs sh "$D/verify.sh" --raw "$T/dl.img"
check "verify --raw with another image's checksum: refused" rc_not0
rm "$T/dl.img.sha256.sigstore.json"
# tie-import, which makes a customer's own AMI: a curl that has what $T/imp holds
_i="tie-x-v0.9.4-arm64.img"
mkdir -p "$T/imp" "$T/impbin"
cat > "$T/impbin/curl" <<'EOF'
#!/bin/sh
o=""; for a in "$@"; do [ "$p" = -o ] && o=$a; p=$a; done
[ -n "$o" ] || exit 22
f=$IMP/${p##*/}; [ -f "$f" ] || exit 22
cp "$f" "$o"
EOF
cat > "$T/impbin/aws" <<'EOF'
#!/bin/sh
echo "aws $*" >> "$STUB/calls"
case "$*" in *get-caller-identity*) echo 123456789012 ;; *describe-images*) echo None ;; *register-image*) echo ami-0123 ;; *configure*) exit 1 ;; esac
EOF
printf '#!/bin/sh\necho "coldsnap $*" >> "$STUB/calls"\necho snap-0123\n' > "$T/impbin/coldsnap"
chmod +x "$T/impbin/curl" "$T/impbin/aws" "$T/impbin/coldsnap"
imp_files() { # NAME WHOSE: a release's files under NAME, whose checksum says WHOSE
	rm -f "$T/imp/"*; echo image > "$T/imp/$1"; _s=$(sha256sum < "$T/imp/$1" | cut -d ' ' -f 1)
	echo "$_s  $2" > "$T/imp/$1.sha256"; echo "{\"arch\": \"arm64\", \"sha256\": \"$_s\"}" > "$T/imp/$1.json"
	gzip "$T/imp/$1"; for _x in .gz .sha256 ""; do echo '{}' > "$T/imp/$1$_x.sigstore.json"; done
}
imp() { : > "$STUB/calls"; runs env PATH="$T/impbin:$PATH" IMP="$T/imp" TIE_WORK="$T/impwork" TMPDIR="$T" bash "$SRC/docker/import/tie-import" x --region us-west-2 --version "$1"; }
imp_files "$_i" "$_i"; imp 0.9.4
check "tie-import: an AMI of the image" sh -c "[ $_rc -eq 0 ] && grep -q '^ami-0123' '$T/out'"
check "tie-import: cosign checks the image's name, too" calls_re "verify-blob --bundle $_i.sha256.sigstore.json --certificate-identity .*release.yml@refs/tags/v0.9.4 .* $_i.sha256\$"
check "tie-import: it leaves no file" sh -c "[ -z \"\$(ls -A '$T/impwork')\" ]"
rm "$T/imp/$_i.sha256.sigstore.json"; imp 0.9.4
check "tie-import: nobody signed the name: nothing is made" sh -c "[ $_rc -ne 0 ] && ! grep -q '^coldsnap' '$STUB/calls'"
imp_files "$_i" tie-y-v0.9.4-arm64.img; imp 0.9.4
check "tie-import: another image of the same release under this name: nothing is made" sh -c "[ $_rc -ne 0 ] && grep -q 'another image' '$T/out' && ! grep -q '^coldsnap' '$STUB/calls'"
_i="tie-x-v0.9.3-arm64.img"; imp_files "$_i" "$_i"; rm "$T/imp/$_i.sha256.sigstore.json"; imp 0.9.3
check "tie-import: a release from before names were signed" rc_is 0
# fetch-raw.sh, whose image becomes public cloud images: a gh that has what $T/rel holds
_row=$(awk -F '\t' 'NR > 1 && $11 == "yes" && ("," $10 ",") ~ /,raw,/ {print $1; exit}' "$D/models.tsv")
_img="tie-$_row-v0.5.0-arm64.img"
mkdir -p "$T/rel" "$T/ghbin"
printf '#!/bin/sh\nwhile [ "$1" != --dir ]; do shift; done\ncp "%s"/* "$2"\n' "$T/rel" > "$T/ghbin/gh"
chmod +x "$T/ghbin/gh"
printf 'image\n' | gzip -n > "$T/rel/$_img.gz"
printf '%s  %s\n' "$(printf 'image\n' | sha256sum | cut -d ' ' -f 1)" "$_img" > "$T/rel/$_img.sha256"
runs env PATH="$T/ghbin:$PATH" sh "$D/fetch-raw.sh" "$_row"
check "fetch-raw: a release without the image's signature: refused" rc_not0
check "fetch-raw: says so" out_has "no signature"
echo '{}' > "$T/rel/$_img.sigstore.json"
runs env PATH="$T/ghbin:$PATH" sh "$D/fetch-raw.sh" "$_row"
check "fetch-raw: signed" rc_is 0
# the release's files against what this run built
mr() { rm -rf "$R/build"; runs env MADE="$T/made" PATH="$T/ghbin:$PATH" sh "$D/fetch-raw.sh" "$_row"; }
cp "$T/rel/$_img.sha256" "$T/made"; mr
check "fetch-raw MADE: the image that this run built" rc_is 0
printf '%064d  %s\n' 5 "$_img" > "$T/made"; mr
check "fetch-raw MADE: another one, with its own checksum and signature: refused, and not kept" sh -c "[ $_rc -ne 0 ] && grep -q 'not the image that this run built' '$T/out' && [ ! -f '$R/build/dist/$_row/raw/$_img' ]"
sed 's/  .*/  tie-other.img/' "$T/rel/$_img.sha256" > "$T/made"; mr
check "fetch-raw MADE: the checksum of another file: refused" rc_not0
: > "$T/made"; mr
check "fetch-raw MADE: an empty one: refused" rc_not0
rm "$T/made"; mr
check "fetch-raw MADE: none: refused" rc_not0
printf '#!/bin/sh\n[ -f "%s/dropped" ] || { touch "%s/dropped"; echo "connection reset by peer" >&2; exit 1; }\nwhile [ "$1" != --dir ]; do shift; done\ncp "%s"/* "$2"\n' "$T" "$T" "$T/rel" > "$T/ghbin/gh"
reset; runs env PATH="$T/ghbin:$PATH" sh "$D/fetch-raw.sh" "$_row"
check "fetch-raw: a dropped download is tried again" rc_is 0
for _x in .img.gz .img.sha256 .img.sigstore.json; do mv "$T/rel/tie-$_row-v0.5.0-arm64$_x" "$T/rel/tie-$_row-v0.5.0-amd64-attest$_x"; done
reset; touch "$T/dropped"; runs env RAW_ARCH=amd64 ATTEST=1 PATH="$T/ghbin:$PATH" sh "$D/fetch-raw.sh" "$_row"
check "fetch-raw ATTEST=1: the image for confidential VMs" sh -c "[ $_rc -eq 0 ] && [ -s '$R/build/dist/$_row/raw/tie-$_row-v0.5.0-amd64-attest.img' ]"
runs env ATTEST=1 PATH="$T/ghbin:$PATH" sh "$D/fetch-raw.sh" "$_row"
check "fetch-raw ATTEST=1 for arm64: refused" rc_not0

# --- scripts/ci/retry.sh, tag-digest.sh and mirror.sh --------------------------
reset; runs env RETRIES=3 sh "$R/scripts/ci/retry.sh" sh -c 'exit 7'
check "retry: gives up with the last exit status" rc_is 7
check "retry: after 10 and 20 s" [ "$(sleeps)" = "10 20" ]
MT=public.ecr.aws_alias_tie_server-qwen3-0.6b-q8_0-v0.5.0
mi() { : > "$STUB/calls"; runs env DIGEST=sha256:aa sh "$D/mirror.sh" qwen3-0.6b-q8_0 server; }
reset; mi
check "mirror: a tag that is not there: copied" sh -c "[ $_rc -eq 0 ] && grep -q 'crane copy ghcr.io/jpr5/tie@sha256:aa public.ecr.aws/alias/tie:server-qwen3-0.6b-q8_0-v0.5.0' '$STUB/calls'"
mi
check "mirror: there already: not copied" sh -c "[ $_rc -eq 0 ] && ! grep -q 'crane copy' '$STUB/calls'"
reset; echo 2 > "$STUB/crane.late"; mi
check "mirror: the registry knows the tag a little later: waited for" sh -c "[ $_rc -eq 0 ] && [ '$(sleeps)' = '2 5' ]"
reset; echo 99 > "$STUB/crane.late"; mi
check "mirror: the registry never knows it: fails" rc_not0
rm "$STUB/crane.late"
echo sha256:bb > "$STUB/crane.$MT"; mi
check "mirror: there with another digest: refused" sh -c "[ $_rc -ne 0 ] && ! grep -q 'crane copy' '$STUB/calls'"
echo '!read: connection reset by peer' > "$STUB/crane.$MT"; mi
check "mirror: the registry does not say: refused, not taken for free" sh -c "[ $_rc -ne 0 ] && ! grep -q 'crane copy' '$STUB/calls'"
for _m in 'GET https://public.ecr.aws/token/?scope=repository%3Aalias%2Ftie%3Apull&service=x: unexpected status code 404 Not Found: 404 page not found' \
	'GET https://public.ecr.aws/token/?scope=repository%3Aalias%2Ftie%3Apull&service=x: NAME_UNKNOWN: no' 'GET https://public.ecr.aws/v2/alias/tie/manifests/other: MANIFEST_UNKNOWN: manifest unknown'; do
	reset; echo "!$_m" > "$STUB/crane.$MT"; mi
	check "mirror: no login, or an answer about something else: not taken for free ($_m)" sh -c "[ $_rc -ne 0 ] && ! grep -q 'crane copy' '$STUB/calls' && grep -q 'cannot tell whether' '$T/out'"
done
td() { reset; [ -z "$2" ] || echo "!$2" > "$STUB/crane.$(printf '%s' "$1" | tr '/:' '__')"; runs sh "$R/scripts/ci/tag-digest.sh" "$1"; }
td docker.io/a/b:t 'GET https://index.docker.io/v2/a/b/manifests/t: MANIFEST_UNKNOWN: manifest unknown; unknown tag=t'
check "tag-digest: no such tag, from Docker Hub's other name: nothing, and no error" sh -c "[ $_rc -eq 0 ] && [ ! -s '$T/out' ]"
td ghcr.io/a/b:t 'HEAD https://ghcr.io/v2/a/b/manifests/t: unexpected status code 404 Not Found (HEAD responses have no body, use GET for details)'
check "tag-digest: 404 for this very manifest: nothing, and no error" sh -c "[ $_rc -eq 0 ] && [ ! -s '$T/out' ]"
td ghcr.io/a/b:t 'GET https://ghcr.io/token?scope=repository%3Aa%2Fb%3Apull&service=ghcr.io: unexpected status code 404 Not Found'
check "tag-digest: 404 for the login: an error" rc_is 1
td ghcr.io/a/b:t "$(printf 'GET https://ghcr.io/v2/a/b/manifests/t: unexpected status code 500\nHEAD https://ghcr.io/v2/a/b/manifests/t: unexpected status code 404 Not Found')"
check "tag-digest: 404 first, and then another answer: an error" rc_is 1
# the other two tools of mirror.sh
printf '#!/bin/sh\necho "skopeo $*" >> "$STUB/calls"\n[ "$1" = inspect ] || { touch "$STUB/skopeo.there"; exit 0; }\n[ ! -s "$STUB/skopeo.says" ] || { cat "$STUB/skopeo.says" >&2; exit 1; }\n[ -f "$STUB/skopeo.there" ] || { echo "level=fatal msg=\\"Error parsing image name: reading manifest t in public.ecr.aws/alias/tie: manifest unknown\\"" >&2; exit 1; }\nprintf manifest\n' > "$T/bin/skopeo"; chmod +x "$T/bin/skopeo"
MD=sha256:$(printf manifest | sha256sum | cut -d ' ' -f 1)
ms() { : > "$STUB/calls"; runs env COPY_TOOL="$1" DIGEST="$MD" sh "$D/mirror.sh" qwen3-0.6b-q8_0 server; }
reset; ms skopeo; check "mirror with skopeo: not there: copied" sh -c "[ $_rc -eq 0 ] && grep -q 'skopeo copy' '$STUB/calls'"
reset; echo 'requesting bearer token: invalid status code from registry 404 (Not Found)' > "$STUB/skopeo.says"; ms skopeo
check "mirror with skopeo: no login: not taken for free" sh -c "[ $_rc -ne 0 ] && ! grep -q 'skopeo copy' '$STUB/calls'"
reset; echo 'ERROR: failed to authorize: 404 Not Found' > "$STUB/docker.down"; ms imagetools
check "mirror with imagetools: no login: not taken for free" sh -c "[ $_rc -ne 0 ] && ! grep -q 'imagetools create' '$STUB/calls'"
rm "$T/bin/skopeo"
rm -rf "$R/build/dist/$_row"

# --- raw-sizes.tsv: a size for every raw row that ships ----------------------
awk -F '\t' 'NR > 1 && $11 == "yes" && ("," $10 ",") ~ /,raw,/ {print $1}' "$D/models.tsv" > "$T/rawrows"
while read -r _r; do
	# shellcheck disable=SC2016
	check "raw-sizes: $_r has a line" awk -F '\t' -v r="$_r" '$1 == r {f = 1} END {exit !f}' "$D/raw-sizes.tsv"
done < "$T/rawrows"
check "raw-sizes: nine fields a line" awk -F '\t' '!/^#/ && NF != 9 {exit 1}' "$D/raw-sizes.tsv"
check "raw-sizes: every row is in models.tsv" sh -c "for r in \$(awk -F '\t' '!/^#/ && NR > 1 && \$1 != \"row\" {print \$1}' '$D/raw-sizes.tsv'); do awk -F '\t' -v r=\"\$r\" '\$1 == r {f = 1} END {exit !f}' '$D/models.tsv' || exit 1; done"
# shellcheck disable=SC2016
_rs() { sh -c '. "$0"; row "$1"; RAW_ARCH=$2; raw_size "$3" && echo "$SIZE"' "$D/config.sh" "$@"; }
check "raw_size: arm64 AWS of the 0.6B row" [ "$(_rs qwen3-0.6b-q8_0 arm64 aws)" = c7g.large ]
check "raw_size: amd64 Azure of the 4B row" [ "$(_rs qwen3-4b-q4_k_m amd64 azure)" = Standard_D2as_v7 ]
check "raw_size: arm64 Azure of the 4B row: 8 GiB" [ "$(_rs qwen3-4b-q4_k_m arm64 azure)" = Standard_D2ps_v7 ]
check "raw_size: amd64 Google of the Qwen3.5 row" [ "$(_rs qwen3.5-4b-q4_k_m amd64 gcp)" = n2-standard-2 ]
check "raw_size: a row without a line" [ -z "$(_rs qwen3-4b-q8_0 arm64 aws)" ]

# --- index-of.sh: an index of this run's own images ----------------------------
IA=sha256:$(printf '%064d' 11) IB=sha256:$(printf '%064d' 12) IX=sha256:$(printf '%064d' 13)
desc() { printf '{"digest":"sha256:%s","platform":{"os":"%s","architecture":"%s"}}' "$1" "$2" "$3"; }
index() { _f=$1; shift; printf '{"manifests":[%s]}' "$(IFS=,; echo "$*")" > "$STUB/manifest.$_f"; }
two_builds() { reset; index "$IA" "$(desc a linux amd64)" "$(desc as unknown unknown)"; index "$IB" "$(desc b linux arm64)" "$(desc bs unknown unknown)"; }
io() { runs env RETRIES=1 sh "$R/scripts/ci/index-of.sh" "ghcr.io/jpr5/tie@$IX" "$IA" "$IB"; }
two_builds; index "$IX" "$(desc a linux amd64)" "$(desc as unknown unknown)" "$(desc b linux arm64)" "$(desc bs unknown unknown)"; io
check "index-of: the two builds' images: yes" rc_is 0
two_builds; index "$IX" "$(desc a linux amd64)" "$(desc as unknown unknown)" "$(desc c linux arm64)" "$(desc bs unknown unknown)"; io
check "index-of: another image for a platform: no" sh -c "[ $_rc -ne 0 ] && grep -q 'not of this build: sha256:c' '$T/out'"
two_builds; index "$IX" "$(desc a linux arm64)" "$(desc as unknown unknown)" "$(desc b linux amd64)" "$(desc bs unknown unknown)"; io
check "index-of: under each other's platform: no" rc_not0
two_builds; index "$IX" "$(desc a linux amd64)" "$(desc as unknown unknown)"; io
check "index-of: a build is missing: no" rc_not0
two_builds; index "$IX" "$(desc a linux amd64)" "$(desc as unknown unknown)" "$(desc b linux arm64)" "$(desc bs unknown unknown)" "$(desc c linux riscv64)"; io
check "index-of: one more: no" rc_not0
two_builds; io
check "index-of: an index that can't be read: no" rc_not0
two_builds; echo '{"layers":[]}' > "$STUB/manifest.$IA"; index "$IX" "$(desc "${IA#sha256:}" linux amd64)" "$(desc b linux arm64)" "$(desc bs unknown unknown)"; io
check "index-of: a build of one image without attestations: yes" rc_is 0

# --- build-push.sh ---------------------------------------------------------
W="$T/qwen3-0.6b-q8_0.asmbin"
head -c 5000 /dev/zero > "$W"
SHA=$(sha256sum "$W" | cut -d ' ' -f 1)
ROW=qwen3-0.6b-q8_0
WORK="$R/build/dist/$ROW"
OLD=sha256:$(printf '%064d' 1)
RUNURL=https://github.com/jpr5/llm.asm/actions/runs/42
EXACT='^https://github\.com/jpr5/llm\.asm/\.github/workflows/release\.yml@refs/tags/v0\.5\.0$'
image_json() {  # image_json REVISION RUNLABEL [TAG]
	_extra=""; [ -z "$2" ] || _extra=",\"io.github.jpr5.tie.build.run\":\"$2\""
	_l="{\"org.opencontainers.image.revision\":\"$1\",\"org.opencontainers.image.version\":\"0.5.0\",\"org.opencontainers.image.ref.name\":\"${3:-server-$ROW-v0.5.0}\",\"io.github.jpr5.tie.model.sha256\":\"$SHA\"$_extra}"
	printf '{"linux/amd64":{"os":"linux","architecture":"amd64","config":{"Labels":%s}},"linux/arm64":{"os":"linux","architecture":"arm64","config":{"Labels":%s}},"unknown/unknown":{"os":"unknown","architecture":"unknown","config":{}}}\n' "$_l" "$_l" > "$STUB/docker.image.json"
	echo "$OLD" > "$STUB/docker.digest"
}
bp() { runs env WEIGHTS="$W" "$@" sh "$D/build-push.sh" --push "$ROW" server; }
bf() { runs env WEIGHTS="$W" "$@" sh "$D/build-push.sh" "$ROW" server; }

# without --push nothing leaves the machine, and the registry isn't even asked
reset; image_json "0000000000000000000000000000000000000000" ""
bf
check "build-push without --push: built" rc_is 0
check "build-push without --push: into a file" calls_have "OCI_OUT=$WORK/server.oci.tar"
check "build-push without --push: make isn't told to push" calls_lack "PUSH=1"
check "build-push without --push: the registry isn't asked" calls_lack "imagetools"
check "build-push without --push: says so" out_has "not pushed"
bf OCI_OUT="$T/other.tar"
check "build-push OCI_OUT: the file's name" calls_have "OCI_OUT=$T/other.tar"
reset; bp OCI_OUT="$T/other.tar"
check "build-push --push with OCI_OUT: refused" rc_not0
check "build-push --push with OCI_OUT: no build" calls_lack "make -C"
for t in image-server-multi image-eval-multi; do
	runs env -u MAKEFLAGS "$MAKE" -n -C "$SRC" "$t" IMAGE=registry.invalid/x:y
	check "make $t: without PUSH=1 or OCI_OUT nothing is pushed" sh -c "grep -q 'buildx build' '$T/out' && ! grep -q -- '--push' '$T/out'"
	runs env -u MAKEFLAGS "$MAKE" -n -C "$SRC" "$t" IMAGE=registry.invalid/x:y PUSH=1
	check "make $t PUSH=1: pushed" out_has "--push"
done

reset
bp GITHUB_RUN_ID=42 GITHUB_REPOSITORY=jpr5/llm.asm GITHUB_SERVER_URL=https://github.com
check "build-push: no tag: built" rc_is 0
check "build-push: no tag: make ran" calls_have "make -C"
check "build-push --push: make pushes" calls_have "PUSH=1"
check "build-push: digest of the build recorded" [ "$(cat "$WORK/server.digest" 2>/dev/null)" = "sha256:$(printf '%064d' 7)" ]
check "build-push: model.json written" [ -s "$WORK/server.model.json" ]
check "build-push: the run's label set" grep -q "^label io.github.jpr5.tie.build.run=$RUNURL\$" "$STUB/labels"
check "build-push: attestation is in the image" calls_have "ATTESTATION=1"
check "build-push: steering is in the image, and its label says so" sh -c 'grep -q "STEERING=1" "$1" && grep -qx "label io.github.jpr5.tie.build.steering=1" "$2"' - "$STUB/calls" "$STUB/labels"
check "build-push: splitting is not in the image, and its label says so" sh -c 'grep -q "SPLITTING=0" "$1" && grep -qx "label io.github.jpr5.tie.build.splitting=0" "$2"' - "$STUB/calls" "$STUB/labels"
check "build-push: label build.attest=1" grep -qx "label io.github.jpr5.tie.build.attest=1" "$STUB/labels"
check "build-push: the notice names go-tpm" grep -q "go-tpm" "$WORK/licenses-server/NOTICE.TXT"
check "build-push: the notice has NVIDIA's terms" grep -q "from a description of NVIDIA.s open kernel" "$WORK/licenses-server/NOTICE.TXT"

reset
bp SPLITTING=1
check "build-push SPLITTING=1: the module is in the image, and its label says so" sh -c 'grep -q "SPLITTING=1" "$1" && grep -qx "label io.github.jpr5.tie.build.splitting=1" "$2"' - "$STUB/calls" "$STUB/labels"
bp SPLITTING=yes
check "build-push SPLITTING=yes: refused" rc_not0

reset
bp ATTEST=0
check "build-push ATTEST=0: built" rc_is 0
check "build-push ATTEST=0: passed to make" calls_have "ATTESTATION=0"
check "build-push ATTEST=0: label build.attest=0" grep -qx "label io.github.jpr5.tie.build.attest=0" "$STUB/labels"
check "build-push ATTEST=0: the notice names no other module" sh -c '! grep -q go-tpm "$1"' - "$WORK/licenses-server/NOTICE.TXT"

reset
bp ATTEST=yes
check "build-push ATTEST=yes: refused" rc_not0
check "build-push ATTEST=yes: no build" calls_lack "make -C"

reset; image_json "$REV" "$RUNURL"; echo "$OLD" > "$STUB/pushed"
bp GITHUB_RUN_ID=42 GITHUB_REPOSITORY=jpr5/llm.asm GITHUB_SERVER_URL=https://github.com PUSHED_DIGEST="$STUB/pushed"
check "build-push: tag of an earlier attempt of this run: taken up" rc_is 0
check "build-push: taken up without a build" calls_lack "make -C"
check "build-push: taken up without asking cosign" calls_lack "cosign"
check "build-push: existing digest recorded" [ "$(cat "$WORK/server.digest" 2>/dev/null)" = "$OLD" ]
check "build-push: model.json for sign.sh" grep -q "\"sha256\":\"$SHA\"" "$WORK/server.model.json"

# whoever can write to the registry can write the run's URL into a label
reset; image_json "$REV" "$RUNURL"; F=cosign.verify seq_file "$NOSIG"
bp GITHUB_RUN_ID=42 GITHUB_REPOSITORY=jpr5/llm.asm GITHUB_SERVER_URL=https://github.com PUSHED_DIGEST="$STUB/none"
check "build-push: the label of this run, and no digest written down: refused" sh -c "[ $_rc -ne 0 ] && grep -q 'a version tag is not moved' '$T/out' && [ ! -s '$WORK/server.digest' ]"
echo "sha256:$(printf '%064d' 2)" > "$STUB/pushed"
bp GITHUB_RUN_ID=42 GITHUB_REPOSITORY=jpr5/llm.asm GITHUB_SERVER_URL=https://github.com PUSHED_DIGEST="$STUB/pushed"
check "build-push: the label of this run on another digest than it pushed: refused" sh -c "[ $_rc -ne 0 ] && [ ! -s '$WORK/server.digest' ]"
reset; image_json "$REV" "$RUNURL" server-other-v0.5.0; F=cosign.verify seq_file ok; echo "$OLD" > "$STUB/pushed"
bp PUSHED_DIGEST="$STUB/pushed" CERT_IDENTITY_REGEXP="$EXACT"
check "build-push: this release's image under another tag: refused" sh -c "[ $_rc -ne 0 ] && grep -q 'ref.name' '$T/out'"

reset; image_json "$REV" ""; F=cosign.verify seq_file ok
bp CERT_IDENTITY_REGEXP="$EXACT"
check "build-push: tag signed by this ref's workflow: taken up" rc_is 0
check "build-push: signature checked with this ref's identity" calls_have "cosign verify --certificate-identity-regexp $EXACT"
check "build-push: signature checked on the canonical digest" calls_have "ghcr.io/jpr5/tie@$OLD"
check "build-push: signed tag: no build" calls_lack "make -C"

reset; image_json "$REV" ""; F=cosign.verify seq_file "$NOSIG"
bp CERT_IDENTITY_REGEXP="$EXACT"
check "build-push: tag neither signed nor of this run: refused" rc_not0
check "build-push: refused: no build" calls_lack "make -C"
check "build-push: refused: says the tag is not moved" out_has "a version tag is not moved"
check "build-push: refused: no digest recorded" [ ! -s "$WORK/server.digest" ]

reset; image_json "$REV" "https://github.com/jpr5/llm.asm/actions/runs/41"; F=cosign.verify seq_file "$HARDSIG"
bp GITHUB_RUN_ID=42 GITHUB_REPOSITORY=jpr5/llm.asm GITHUB_SERVER_URL=https://github.com CERT_IDENTITY_REGEXP="$EXACT"
check "build-push: tag of another run, signed by someone else: refused" rc_not0

reset; image_json "0000000000000000000000000000000000000000" "$RUNURL"; F=cosign.verify seq_file ok
bp GITHUB_RUN_ID=42 GITHUB_REPOSITORY=jpr5/llm.asm GITHUB_SERVER_URL=https://github.com
check "build-push: tag of another commit: refused even if signed and of this run" rc_not0
check "build-push: says which label differs" out_has "org.opencontainers.image.revision"

reset; image_json "$REV" "$RUNURL"
touch "$STUB/docker.down"; : > "$STUB/calls"; bp
check "build-push: the registry does not say whether the tag exists: stops, no build" sh -c "[ $_rc -ne 0 ] && ! grep -q 'make -C' '$STUB/calls' && grep -q 'cannot tell whether' '$T/out'"
for _m in 'ERROR: failed to authorize: failed to fetch anonymous token: unexpected status from GET request to https://ghcr.io/token?scope=x: 404 Not Found' \
	'ERROR: failed to authorize: https://ghcr.io/token: not found' 'ERROR: ghcr.io/jpr5/other:tag: not found'; do
	echo "$_m" > "$STUB/docker.down"; : > "$STUB/calls"; bp
	check "build-push: no login, or an answer about something else: not taken for a free tag ($_m)" sh -c "[ $_rc -ne 0 ] && ! grep -q 'make -C' '$STUB/calls' && grep -q 'cannot tell whether' '$T/out'"
done
rm "$STUB/docker.down"
bp FORCE_TAG=1
check "build-push: FORCE_TAG=1 builds over an existing tag" calls_have "make -C"

reset
bp DRY_RUN=1
check "build-push --dry-run" rc_is 0
check "build-push --dry-run: no build" calls_lack "make -C"
check "build-push --dry-run: explains the take-up" out_has "take up its digest"

# --- publish-aws.sh --------------------------------------------------------
if command -v mkfs.fat >/dev/null && command -v mcopy >/dev/null && command -v sgdisk >/dev/null && command -v mtype >/dev/null; then
	mkimg() {  # mkimg NAME CFGLINE...: a small raw image with that LLM.CFG, and its .sha256
		_n=$1; shift
		printf '%s\n' mode=server model_path=MODEL.BIN port=8080 model_name=qwen3-0.6b "$@" > "$T/llm.cfg"
		head -c 4096 /dev/zero > "$T/efi"
		sh "$R/aarch64/baremetal/mkimage.sh" "$T/$_n" "$T/efi" "$T/llm.cfg" >/dev/null
		(cd "$T" && sha256sum "$_n" > "$_n.sha256")
	}
	mkimg tie-qwen3-0.6b-q8_0-v0.5.0-arm64.img
	mkimg token.img api_key=s3cret
	mkimg open.img metadata=off
	IMGF="$T/tie-qwen3-0.6b-q8_0-v0.5.0-arm64.img"
	ISHA=$(cut -d ' ' -f 1 < "$IMGF.sha256")
	pa() { runs env IMG="$IMGF" BUCKET=b "$@" sh "$D/publish-aws.sh" "$ROW"; }

	reset; pa
	check "publish-aws: without PUBLISH=yes: status 2" rc_is 2
	check "publish-aws: without PUBLISH=yes: no aws call" [ ! -s "$STUB/calls" ]
	check "publish-aws: plan names the raw image's sha256" out_has "raw image sha256 $ISHA"

	reset; pa DRY_RUN=1 UNBLOCK_PUBLIC_AMIS=yes PUBLISH_REGIONS="us-west-2 us-east-1"
	check "publish-aws --dry-run" rc_is 0
	check "publish-aws --dry-run: no aws call" [ ! -s "$STUB/calls" ]
	check "publish-aws --dry-run: shows the unblock command" out_has "disable-image-block-public-access"
	check "publish-aws --dry-run: IMDSv2 only" out_has "imds-support v2.0"

	reset; echo block-new-sharing > "$STUB/bpa.us-east-1"
	pa PUBLISH=yes PUBLISH_REGIONS="us-east-1 us-west-2"
	check "publish-aws: blocked region without UNBLOCK_PUBLIC_AMIS: stops" rc_not0
	check "publish-aws: stops before anything is created" calls_lack "s3 cp"
	check "publish-aws: account setting untouched" calls_lack "disable-image-block-public-access"
	check "publish-aws: names the blocked region" out_has "us-east-1"

	reset; echo block-new-sharing > "$STUB/bpa.us-east-1"
	pa PUBLISH=yes UNBLOCK_PUBLIC_AMIS=yes PUBLISH_REGIONS="us-east-1 us-west-2"
	check "publish-aws: with UNBLOCK_PUBLIC_AMIS=yes: published" rc_is 0
	check "publish-aws: unblocked the blocked region only" [ "$(count disable-image-block-public-access)" = 1 ]
	check "publish-aws: unblocked us-east-1" calls_have "disable-image-block-public-access --region us-east-1"
	check "publish-aws: waited until unblocked before the upload" sh -c "grep -n . '$STUB/calls' | awk '/disable-image-block/{d=\$0} /s3 cp/{s=\$0} END{exit !(d && s && (d+0) < (s+0))}'"
	check "publish-aws: with a TPM" calls_re "register-image .*--tpm-support v2.0"
	check "publish-aws: registered arm64 UEFI ENA" calls_re "register-image .*--architecture arm64 --boot-mode uefi --ena-support"
	check "publish-aws: IMDSv2 only" calls_have "--imds-support v2.0"
	check "publish-aws: description has the sha256" calls_have "raw image sha256 $ISHA"
	check "publish-aws: home AMI available before the copy" sh -c "grep -n . '$STUB/calls' | awk '/describe-images --region us-west-2 --image-ids ami-home/{if(!w)w=\$0+0} /copy-image/{c=\$0+0} END{exit !(w && c && w < c)}'"
	check "publish-aws: copied to us-east-1" calls_have "copy-image --region us-east-1 --source-region us-west-2 --source-image-id ami-home"
	check "publish-aws: both made public" [ "$(count 'launch-permission Add=[{Group=all}]')" = 2 ]
	check "publish-aws: AMI list written" grep -q "^us-east-1 ami-us-east-1\$" "$IMGF.aws.txt"
	check "publish-aws: AMI list names the owner and the sha256" grep -q "owner account 111122223333" "$IMGF.aws.txt"
	check "publish-aws: S3 object removed" calls_have "s3 rm s3://b/dist/"
	K1=$(cat "$STUB/s3.key")
	check "publish-aws: the object that it uploaded is the one imported" calls_have "S3Key=${K1#s3://b/}}"
	check "publish-aws: and the one removed" calls_have "aws s3 rm $K1"
	check "publish-aws: read the public AMI quota in each region" [ "$(count 'get-service-quota')" = 2 ]
	check "publish-aws: counted public AMIs, deprecated included" calls_re "describe-images --region us-east-1 --owners self --include-deprecated --filters Name=is-public,Values=true"
	check "publish-aws: deprecation time on both AMIs" [ "$(count 'enable-image-deprecation')" = 2 ]
	check "publish-aws: deprecation on the copy" calls_re "enable-image-deprecation --region us-east-1 --image-id ami-us-east-1 --deprecate-at 20[0-9][0-9]-[01][0-9]-[0-3][0-9]T[0-2][0-9]:[0-5][0-9]:00Z"
	check "publish-aws: deprecation about a year out" sh -c "y=\$(grep -o 'deprecate-at 20[0-9][0-9]' '$STUB/calls' | head -1 | cut -c14-); [ \"\$y\" -ge \$((\$(date -u +%Y) + 1)) ]"
	rm -f "$IMGF.aws.txt"

	reset; pa PUBLISH=yes
	check "publish-aws: another run, another key" [ "$K1" != "$(cat "$STUB/s3.key")" ]
	reset; pa PUBLISH=yes S3_PART=1000000000000
	check "publish-aws: an object uploaded in one piece" calls_have "register-image"
	reset; echo other > "$STUB/s3.swap"; pa PUBLISH=yes
	check "publish-aws: another object under the key after the import: no AMI" sh -c "[ $_rc -ne 0 ] && ! grep -q 'register-image' '$STUB/calls' && grep -q 'snap-1 may hold another image' '$T/out'"
	check "publish-aws: and that object isn't ours to delete" calls_lack "s3 rm"
	reset; touch "$STUB/s3.touch"; pa PUBLISH=yes
	check "publish-aws: written again during the import, the same bytes at the end: no AMI" sh -c "[ $_rc -ne 0 ] && ! grep -q 'register-image\|s3 rm' '$STUB/calls'"
	reset; echo other > "$STUB/s3.early"; pa PUBLISH=yes
	check "publish-aws: another object right after the upload: nothing imported, nothing deleted" sh -c "[ $_rc -ne 0 ] && ! grep -q 'import-snapshot \|s3 rm' '$STUB/calls'"
	rm -f "$IMGF.aws.txt"

	reset; echo 4 > "$STUB/public.us-east-1"
	pa PUBLISH=yes PUBLISH_REGIONS="us-west-2 us-east-1"
	check "publish-aws: quota 5, 4 public: published" rc_is 0
	check "publish-aws: names count and quota" out_has "us-east-1: 4 public AMIs of a quota of 5"
	rm -f "$IMGF.aws.txt"

	reset; echo 5 > "$STUB/public.us-east-1"
	pa PUBLISH=yes PUBLISH_REGIONS="us-west-2 us-east-1"
	check "publish-aws: public AMI quota full: stops" rc_not0
	check "publish-aws: quota full: nothing created" calls_lack "s3 cp"
	check "publish-aws: quota full: no import" calls_lack "import-snapshot"
	check "publish-aws: quota full: names region, count and quota" out_has "us-east-1 (5 of 5)"
	check "publish-aws: quota full: says what to do" out_has "Service Quotas"

	reset; echo 5 > "$STUB/public.us-east-1"; echo 500.0 > "$STUB/quota.us-east-1"
	pa PUBLISH=yes PUBLISH_REGIONS="us-west-2 us-east-1"
	check "publish-aws: raised quota (500.0): published" rc_is 0
	rm -f "$IMGF.aws.txt"

	reset; echo FAIL > "$STUB/quota.us-west-2"; echo 5 > "$STUB/public.us-west-2"
	pa PUBLISH=yes
	check "publish-aws: quota unreadable: assumes 5 and stops at 5" rc_not0
	check "publish-aws: quota unreadable: says so" out_has "quota not readable"
	check "publish-aws: quota unreadable: nothing created" calls_lack "s3 cp"

	reset; pa PUBLISH=yes DEPRECATE_AFTER_DAYS=0
	check "publish-aws: DEPRECATE_AFTER_DAYS=0: published" rc_is 0
	check "publish-aws: DEPRECATE_AFTER_DAYS=0: no deprecation call" calls_lack "enable-image-deprecation"
	rm -f "$IMGF.aws.txt"

	reset; pa PUBLISH=yes DEPRECATE_AFTER_DAYS=soon
	check "publish-aws: DEPRECATE_AFTER_DAYS not a number: refused" rc_not0
	check "publish-aws: DEPRECATE_AFTER_DAYS bad: no aws call" [ ! -s "$STUB/calls" ]

	reset; echo 5 > "$STUB/public.us-west-2"
	pa PUBLISH=yes VISIBILITY=private
	check "publish-aws: private: no quota check" calls_lack "get-service-quota"
	check "publish-aws: private: published although the public quota is full" rc_is 0
	check "publish-aws: private: still deprecated" calls_have "enable-image-deprecation"
	rm -f "$IMGF.aws.txt"

	reset; echo True > "$STUB/ebd.us-east-1"
	pa PUBLISH=yes UNBLOCK_PUBLIC_AMIS=yes PUBLISH_REGIONS="us-east-1"
	check "publish-aws: EBS encryption by default in a region: stops" rc_not0
	check "publish-aws: encryption by default: nothing created" calls_lack "s3 cp"

	reset; echo True > "$STUB/encrypted"
	pa PUBLISH=yes
	check "publish-aws: encrypted snapshot: stops" rc_not0
	check "publish-aws: encrypted snapshot: no AMI" calls_lack "register-image"

	reset; runs env IMG="$T/token.img" BUCKET=b PUBLISH=yes sh "$D/publish-aws.sh" "$ROW"
	check "publish-aws: image with api_key=: refused" rc_not0
	check "publish-aws: image with api_key=: no aws call" [ ! -s "$STUB/calls" ]

	reset; runs env IMG="$T/open.img" BUCKET=b PUBLISH=yes sh "$D/publish-aws.sh" "$ROW"
	check "publish-aws: image with metadata=off and no token: refused" rc_not0
	check "publish-aws: metadata=off: no aws call" [ ! -s "$STUB/calls" ]

	reset; pa PUBLISH=yes AMI_ID=ami-tried PUBLISH_REGIONS="us-west-2 eu-west-1"
	check "publish-aws: AMI_ID: published" rc_is 0
	check "publish-aws: AMI_ID: no upload" calls_lack "s3 cp"
	check "publish-aws: AMI_ID: no new registration" calls_lack "register-image"
	check "publish-aws: AMI_ID: copied" calls_have "copy-image --region eu-west-1 --source-region us-west-2 --source-image-id ami-tried"
	check "publish-aws: AMI_ID: made public" calls_have "modify-image-attribute --region us-west-2 --image-id ami-tried"
	rm -f "$IMGF.aws.txt"

	reset; pa PUBLISH=yes VISIBILITY=private
	check "publish-aws: private: registered" calls_have "register-image"
	check "publish-aws: private: never public" calls_lack "Group=all"
	check "publish-aws: private: account setting not read" calls_lack "image-block-public-access"

	# --- raw-image.sh ----------------------------------------------------------
	export RAW_TOOLS=host                   # (make is a stub: no assembler needed)
	RAWW="$T/raw-weights.asmbin"
	head -c 5000 /dev/urandom > "$RAWW"
	RAWD="$WORK/raw"
	RI="$RAWD/tie-$ROW-v0.5.0-arm64.img"
	echo '{}' > "$T/https.json"
	ri() { runs env WEIGHTS="$RAWW" TIE_BUILD_MANIFEST="$T/https.json" "$@" sh "$D/raw-image.sh" "$ROW"; }
	cfg_has() { MTOOLS_SKIP_CHECK=1 mtype -i "$RI@@1048576" ::/LLM.CFG | grep -q "$1"; }
	up() { : > "$STUB/calls"; runs env WEIGHTS="$RAWW" STEPS=upload sh "$D/raw-image.sh" "$ROW"; }

	reset; ri DRY_RUN=1 STEPS="build pack sign upload"
	check "raw-image --dry-run: all steps" rc_is 0
	check "raw-image --dry-run: no build, no gh, no cosign" [ ! -s "$STUB/calls" ]
	check "raw-image --dry-run: LLM.CFG without a token" out_has "LLM.CFG gets no token"
	check "raw-image --dry-run: shows the gzip" out_has "gzip -9 -n"

	reset; ri RAW_TOOLS=tie-raw-tools STEPS=build
	check "raw-image, a host without the tools: make runs in the container" calls_re "docker run --rm --network none --user .* tie-raw-tools make -C .* baremetal-a64-tls"
	check "raw-image, a host without the tools: not on the host" [ "$(grep -c "^make .*baremetal-a64" "$STUB/calls")" = 0 ]
	# a model in parts, as one of 4 GiB or more is stored (PART_BYTES: small ones)
	head -c 200000 /dev/urandom > "$T/parts.asmbin"
	reset; runs env WEIGHTS="$T/parts.asmbin" TIE_BUILD_MANIFEST="$T/https.json" PART_BYTES=65536 STEPS=build sh "$D/raw-image.sh" "$ROW"
	check "raw-image, parts: built" rc_is 0
	check "raw-image, parts: says how much memory" out_has "the machine needs about 3 GiB of memory (arm64"
	check "raw-image, parts: in the manifest" grep -q '"model_parts":4,"model_part_bytes":65536}' "$RI.json"
	for _p in MODEL.BIN MODEL.BIN.2 MODEL.BIN.3 MODEL.BIN.4 MODEL.CRC; do
		MTOOLS_SKIP_CHECK=1 mcopy -n -i "$RI@@1048576" "::/$_p" "$T/$_p" 2>/dev/null || :
	done
	cat "$T/MODEL.BIN" "$T/MODEL.BIN.2" "$T/MODEL.BIN.3" "$T/MODEL.BIN.4" > "$T/joined" 2>/dev/null || :
	check "raw-image, parts: joined, the model" cmp "$T/joined" "$T/parts.asmbin"
	check "raw-image, parts: MODEL.CRC checks the whole model" python3 "$SRC/scripts/tiecrc.py" check --crc "$T/MODEL.CRC" "$T/parts.asmbin"

	reset; ri STEPS="build pack"
	check "raw-image build pack" rc_is 0
	check "raw-image: a small model is one file" sh -c "! MTOOLS_SKIP_CHECK=1 mdir -b -i '$RI@@1048576' ::/ | grep -q 'MODEL.BIN.2'"
	check "raw-image: no parts in the manifest" sh -c "! grep -q model_parts '$RI.json'"
	check "raw-image: built through make baremetal-a64-tls" calls_have "baremetal-a64-tls BM_ENGINE=asmllm"
	check "raw-image: image" [ -s "$RI" ]
	check "raw-image: manifest" [ -s "$RI.json" ]
	check "raw-image: checksum matches" [ "$(cut -d ' ' -f 1 < "$RI.sha256")" = "$(sha256sum "$RI" | cut -d ' ' -f 1)" ]
	check "raw-image: .gz checksum names the .gz" grep -q "  tie-$ROW-v0.5.0-arm64.img.gz\$" "$RI.gz.sha256"
	check "raw-image: .gz checksum matches" [ "$(cut -d ' ' -f 1 < "$RI.gz.sha256")" = "$(sha256sum "$RI.gz" | cut -d ' ' -f 1)" ]
	check "raw-image: .gz unpacks to the image" [ "$(gzip -dc "$RI.gz" | sha256sum | cut -d ' ' -f 1)" = "$(cut -d ' ' -f 1 < "$RI.sha256")" ]
	check "raw-image: LLM.CFG has no token" sh -c "! (MTOOLS_SKIP_CHECK=1 mtype -i '$RI@@1048576' ::/LLM.CFG | grep -q '^token')"
	check "raw-image: LLM.CFG leaves the metadata lookup on" sh -c "! (MTOOLS_SKIP_CHECK=1 mtype -i '$RI@@1048576' ::/LLM.CFG | grep -q '^metadata')"
	check "raw-image: LLM.CFG serves the model" cfg_has '^mode=server'
	check "raw-image: licences on the volume" sh -c "MTOOLS_SKIP_CHECK=1 mdir -b -i '$RI@@1048576' ::/LICENSES | grep -q NOTICE.TXT"
	check "raw-image: manifest says no token" grep -q '"token_baked":false' "$RI.json"
	MTOOLS_SKIP_CHECK=1 mcopy -n -i "$RI@@1048576" ::/MODEL.CRC "$T/raw.crc" 2>/dev/null || :
	check "raw-image: MODEL.CRC on the volume checks MODEL.BIN" python3 "$SRC/scripts/tiecrc.py" check --crc "$T/raw.crc" "$RAWW"
	check "raw-image: LLM.CFG has the model's sha256 and MODEL.CRC's own CRC" python3 -c "
import hashlib, sys
cfg = dict(l.split('=', 1) for l in sys.stdin.read().split() if '=' in l)
crc = open('$T/raw.crc', 'rb').read()
assert cfg['model_sha256'] == hashlib.sha256(open('$RAWW', 'rb').read()).hexdigest()
assert cfg['model_crc'] == '%08x' % int.from_bytes(crc[28:32], 'little') and cfg['engine_version'] and cfg['engine_commit']" <<CFG
$(MTOOLS_SKIP_CHECK=1 mtype -i "$RI@@1048576" ::/LLM.CFG)
CFG

	runs env WEIGHTS="$RAWW" STEPS=sign sh "$D/raw-image.sh" "$ROW"
	check "raw-image sign outside Actions without a key: refused" rc_not0
	runs env WEIGHTS="$RAWW" STEPS=sign ACTIONS_ID_TOKEN_REQUEST_URL=https://stub.invalid sh "$D/raw-image.sh" "$ROW"
	check "raw-image sign (keyless in Actions)" rc_is 0
	check "raw-image sign: the .img" calls_have "sign-blob --yes --bundle $RI.sigstore.json $RI"
	check "raw-image sign: the .img.gz" calls_have "sign-blob --yes --bundle $RI.gz.sigstore.json $RI.gz"
	check "raw-image sign: their names" sh -c "grep -q 'sign-blob .* $RI.sha256\$' '$STUB/calls' && grep -q 'sign-blob .* $RI.gz.sha256\$' '$STUB/calls'"

	rm -f "$STUB/gh.release"; up
	check "raw-image upload: no release yet" rc_is 0
	check "raw-image upload: draft created for the tag" calls_have "release create v0.5.0 --repo jpr5/llm.asm --draft --verify-tag"
	check "raw-image upload: the .gz and what checks it" calls_have "release upload v0.5.0 --repo jpr5/llm.asm $RI.gz $RI.gz.sha256 $RI.sha256 $RI.json $RI.expect.json $RI.gz.sigstore.json $RI.gz.sha256.sigstore.json $RI.sigstore.json $RI.sha256.sigstore.json $RI.expect.json.sigstore.json"
	check "raw-image upload: all four bundles checked" [ "$(count verify-blob)" = 4 ]
	check "raw-image upload: not the unpacked image" calls_lack "$RI "

	printf 'true\ntie-%s-v0.5.0-arm64.img.gz\n' "$ROW" > "$STUB/gh.release"; up
	check "raw-image upload to a draft: replaces" rc_is 0
	check "raw-image upload to a draft: --clobber" calls_have "release upload v0.5.0 --repo jpr5/llm.asm --clobber"
	check "raw-image upload to a draft: no new release" calls_lack "release create"

	printf 'false\nother.txt\n' > "$STUB/gh.release"; up
	check "raw-image upload to a published release without those files" rc_is 0
	check "raw-image upload to a published release: no --clobber" calls_lack "--clobber"

	printf 'false\ntie-%s-v0.5.0-arm64.img.json\n' "$ROW" > "$STUB/gh.release"; up
	check "raw-image upload: a published asset is not replaced" rc_not0
	check "raw-image upload: refused before any upload" calls_lack "release upload"
	rm -f "$STUB/gh.release"

	printf 'other\n' | gzip -n > "$RI.gz"
	(cd "$RAWD" && sha256sum "$(basename "$RI").gz" > "$(basename "$RI").gz.sha256")
	rm -f "$RI.gz.sigstore.json"; up
	check "raw-image upload: a .gz that is not the image: refused" rc_not0
	check "raw-image upload: says so" out_has "does not unpack"
	check "raw-image upload: nothing uploaded" calls_lack "release upload"

	printf 'tok3n\n' > "$T/token"
	reset; ri STEPS="build pack" BAKE_TOKEN=yes TOKEN_FILE="$T/token"
	check "raw-image: private build with a token" rc_is 0
	check "raw-image: the token is in LLM.CFG" cfg_has '^api_key=tok3n'
	up
	check "raw-image upload: image with api_key=: refused" rc_not0
	check "raw-image upload: names the token line" out_has "api_key= line"
	check "raw-image upload: token image: no gh call" calls_lack "gh release"

	reset; ri STEPS="build pack"
	sh "$D/set-config.sh" "$RI" metadata=off >/dev/null
	(cd "$RAWD" && sha256sum "$(basename "$RI")" > "$(basename "$RI").sha256")
	gzip -9 -n -c "$RI" > "$RI.gz"
	(cd "$RAWD" && sha256sum "$(basename "$RI").gz" > "$(basename "$RI").gz.sha256")
	up
	check "raw-image upload: metadata=off without a token: refused" rc_not0
	check "raw-image upload: metadata=off: no gh call" calls_lack "gh release"

	reset; ri STEPS="build pack"
	echo 2 > "$STUB/gh.down"; printf 'true\n' > "$STUB/gh.release"; up
	check "raw-image upload: GitHub drops two calls: asked again, no second draft" sh -c "[ $_rc -eq 0 ] && grep -q 'release upload' '$STUB/calls' && ! grep -q 'release create' '$STUB/calls'"
	echo 9 > "$STUB/gh.down"; up
	check "raw-image upload: GitHub does not answer: stops, no second draft" sh -c "[ $_rc -ne 0 ] && ! grep -q 'release create\|release upload' '$STUB/calls'"

	# --- raw-image.sh and publish-aws.sh: the x86-64 image ---------------------
	RX="$RAWD/tie-$ROW-v0.5.0-amd64.img"
	reset; ri RAW_ARCH=amd64 TIE_BUILD_MANIFEST="$T/https.json" STEPS="build pack"
	check "raw-image amd64: built" rc_is 0
	check "raw-image amd64: through make baremetal-x86-nitro-tls" calls_have "baremetal-x86-nitro-tls BMX_ENGINE=asmllm"
	check "raw-image amd64: the Qwen3 build for a qwen3 row" calls_lack "asmllm-qwen35"
	check "raw-image amd64: not the arm64 build" calls_lack "baremetal-a64"
	check "raw-image amd64: image named amd64" [ -s "$RX" ]
	check "raw-image amd64: boots BOOTX64.EFI" sh -c "MTOOLS_SKIP_CHECK=1 mdir -b -i '$RX@@1048576' ::/EFI/BOOT | grep -q BOOTX64.EFI"
	check "raw-image amd64: exact mode in LLM.CFG" sh -c "MTOOLS_SKIP_CHECK=1 mtype -i '$RX@@1048576' ::/LLM.CFG | grep -qx 'engine_args=--exact'"
	check "raw-image amd64: manifest says amd64" grep -q '"arch":"amd64"' "$RX.json"
	check "raw-image amd64: .gz checksum names it" grep -q "  tie-$ROW-v0.5.0-amd64.img.gz\$" "$RX.gz.sha256"
	check "raw-image arm64: manifest says arm64" sh -c "! [ -f '$RI.json' ] || grep -q '\"arch\":\"arm64\"' '$RI.json'"
	# HTTPS of its own: every image has it
	reset; ri RAW_ARCH=amd64 ATTEST=1 TIE_BUILD_MANIFEST="$T/https.json" DRY_RUN=1 STEPS=build
	check "raw-image ATTEST=1: dry run" rc_is 0
	check "raw-image ATTEST=1: the sources of HTTPS first, then the image with it" sh -c "tr '\n' ' ' < '$T/out' | grep -q 'tls-sources.*baremetal-x86-tls BMX_ENGINE=asmllm'"
	check "raw-image amd64: port 8443, where tie start looks" out_has "^ *port=8443$"
	reset; ri RAW_ARCH=amd64 TIE_BUILD_MANIFEST="$T/https.json" DRY_RUN=1 STEPS=build
	check "raw-image amd64: the image for AWS, with HTTPS" sh -c "[ $_rc -eq 0 ] && tr '\n' ' ' < '$T/out' | grep -q 'tls-sources.*baremetal-x86-nitro-tls BMX_ENGINE=asmllm' && grep -q '^ *port=8443$' '$T/out' && grep -q 'v0.5.0-amd64.img' '$T/out'"
	reset; ri RAW_ARCH=amd64 ATTEST=1 NOOS_HTTPS=0 TIE_BUILD_MANIFEST="$T/https.json" DRY_RUN=1 STEPS=build
	check "raw-image NOOS_HTTPS=0: without, and its name says so" sh -c "[ $_rc -eq 0 ] && grep -q 'baremetal-x86-cvm' '$T/out' && grep -q '^ *port=8080$' '$T/out' && grep -q 'v0.5.0-amd64-attest-http.img' '$T/out' && ! grep -q 'tls-sources' '$T/out'"
	reset; ri RAW_ARCH=arm64 DRY_RUN=1 STEPS=build
	check "raw-image arm64: the image with HTTPS" sh -c "[ $_rc -eq 0 ] && tr '\n' ' ' < '$T/out' | grep -q 'tls-sources.*baremetal-a64-tls BM_ENGINE=asmllm' && grep -q '^ *port=8443$' '$T/out' && grep -q 'v0.5.0-arm64.img' '$T/out'"
	reset; ri RAW_ARCH=arm64 NOOS_HTTPS=0 DRY_RUN=1 STEPS=build
	check "raw-image arm64 NOOS_HTTPS=0: without, and its name says so" sh -c "[ $_rc -eq 0 ] && grep -q 'baremetal-a64 BM_ENGINE' '$T/out' && grep -q '^ *port=8080$' '$T/out' && grep -q 'v0.5.0-arm64-http.img' '$T/out' && ! grep -q 'tls-sources' '$T/out'"
	for _a in amd64 arm64; do
		reset; ri RAW_ARCH=$_a TIE_BUILD_MANIFEST= DRY_RUN=1 STEPS=build
		check "raw-image $_a without a manifest: refused" rc_not0
	done
	reset; ri RAW_ARCH=amd64 HTTP_PORT=8080 TIE_BUILD_MANIFEST="$T/https.json" DRY_RUN=1 STEPS=build
	check "raw-image with HTTPS on another port: refused" rc_not0
	reset; runs env NOOS_HTTPS=1 sh "$D/licenses.sh" "$ROW" raw "$T/lic-https"
	check "licenses NOOS_HTTPS=1: names what the image links" sh -c "grep -q 'HACL' '$T/lic-https/NOTICE.TXT' && grep -q 'rustls-webpki' '$T/lic-https/NOTICE.TXT' && [ -s '$T/lic-https/GO-LICENSE.TXT' ]"
	reset; runs sh "$D/licenses.sh" "$ROW" raw "$T/lic-http"
	reset; runs env GPU_FAMILY=nvidia-gb20x sh "$D/licenses.sh" "$ROW" raw "$T/lic-gpudisk"
	check "licenses GPU_FAMILY: names NVIDIA's files in the boot file" grep -q 'open-gpu-kernel-modules' "$T/lic-gpudisk/NOTICE.TXT"
	check "licenses: a CPU image doesn't" sh -c "! grep -q open-gpu-kernel-modules '$T/lic-http/NOTICE.TXT'"
	check "licenses: the other raw images don't" sh -c "! grep -q 'HACL\|rustls' '$T/lic-http/NOTICE.TXT' && [ ! -e '$T/lic-http/GO-LICENSE.TXT' ]"

	reset; runs env WEIGHTS="$RAWW" RAW_ARCH=riscv sh "$D/raw-image.sh" "$ROW"
	check "raw-image: an unknown RAW_ARCH: refused" rc_not0
	reset; runs env WEIGHTS="$RAWW" RAW_ARCH=amd64 sh "$D/raw-image.sh" kev-4b-q8_0
	check "raw-image: a row without a raw form: refused" rc_not0
	reset; runs env WEIGHTS="$RAWW" RAW_ARCH=amd64 TIE_BUILD_MANIFEST="$T/https.json" STEPS=build sh "$D/raw-image.sh" qwen3.5-4b-q4_k_m
	check "raw-image amd64: a qwen35 row" rc_is 0
	check "raw-image amd64: a qwen35 row: the Qwen3.5 build" calls_have "baremetal-x86-nitro-tls BMX_ENGINE=asmllm-qwen35"
	check "raw-image amd64: a qwen35 row: boots it" sh -c "MTOOLS_SKIP_CHECK=1 mdir -b -i '$R/build/dist/qwen3.5-4b-q4_k_m/raw/tie-qwen3.5-4b-q4_k_m-v0.5.0-amd64.img@@1048576' ::/EFI/BOOT | grep -q BOOTX64.EFI"
	reset; runs env WEIGHTS="$RAWW" TIE_BUILD_MANIFEST="$T/https.json" STEPS=build sh "$D/raw-image.sh" qwen3.5-4b-q4_k_m
	check "raw-image arm64: a qwen35 row: the one ARM image" calls_have "baremetal-a64-tls BM_ENGINE=asmllm"

	reset; ri RAW_ARCH=amd64 TIE_BUILD_MANIFEST="$T/https.json" STEPS="build pack"
	: > "$STUB/calls"; runs env RAW_ARCH=amd64 BUCKET=b PUBLISH=yes VISIBILITY=private sh "$D/publish-aws.sh" "$ROW"
	check "publish-aws amd64: registered" rc_is 0
	check "publish-aws amd64: x86_64 UEFI ENA" calls_re "register-image .*--architecture x86_64 --boot-mode uefi --ena-support"
	check "publish-aws amd64: AMI named amd64" calls_have "--name tie-$ROW-v0.5.0-amd64"
	check "publish-aws amd64: uploads the amd64 image" calls_have "s3 cp --checksum-algorithm SHA256 $RX "
	ap() { : > "$STUB/calls"; runs env RAW_ARCH=amd64 BUCKET=b PUBLISH=yes VISIBILITY=public DEFER_PUBLIC=yes PUBLISH_REGIONS="us-west-2 eu-west-1" sh "$D/publish-aws.sh" "$ROW"; }
	RXSHA=$(cut -d ' ' -f 1 < "$RX.sha256") RXAMI="tie-$ROW-v0.5.0-amd64"
	check "publish-aws: which AMI it made of which raw image is written down" grep -qxF "aws us-west-2 $RXAMI ami-home $RXSHA" "$RX.ids.txt"
	echo ami-there > "$STUB/have.us-west-2"; ap
	check "publish-aws: an AMI of that name that it hasn't made: refused before the upload, and named" sh -c "[ $_rc -ne 0 ] && ! grep -q 's3 cp\|copy-image' '$STUB/calls' && grep -q 'exists as ami-there' '$T/out'"
	echo "aws eu-west-1 $RXAMI ami-there $RXSHA" >> "$RX.ids.txt"; ap
	check "publish-aws: one that it has made in another region: refused" rc_not0
	echo "aws us-west-2 $RXAMI ami-there $RXSHA" >> "$RX.ids.txt"; ap
	check "publish-aws: run again, the AMI that it made of this raw image is there: taken up" rc_is 0
	check "publish-aws: taken up: no upload, no second AMI" sh -c "! grep -q 's3 cp\|import-snapshot\|register-image' '$STUB/calls'"
	check "publish-aws: taken up: the copy that is missing is made" calls_have "copy-image --region eu-west-1 --source-region us-west-2 --source-image-id ami-there"
	check "publish-aws DEFER_PUBLIC: which AMIs they are, for public-amis.sh" [ "$(cat "$RX.amis.txt")" = "us-west-2 tie-$ROW-v0.5.0-amd64 ami-there
eu-west-1 tie-$ROW-v0.5.0-amd64 ami-eu-west-1" ]
	echo ami-eu-west-1 > "$STUB/have.eu-west-1"; ap
	check "publish-aws: both there: nothing made" sh -c "[ $_rc -eq 0 ] && ! grep -q 'copy-image' '$STUB/calls'"
	echo ami-other > "$STUB/have.eu-west-1"; rm "$RX.amis.txt"; ap
	check "publish-aws: an AMI of that name in the other region that it hasn't made: refused, and none is listed for public-amis.sh" sh -c "[ $_rc -ne 0 ] && [ ! -e '$RX.amis.txt' ]"
	mv "$RX.ids.txt" "$T/made.txt"; echo ami-eu-west-1 > "$STUB/have.eu-west-1"; IDS=$T/made.txt; export IDS; ap; unset IDS
	check "publish-aws IDS: what an earlier attempt wrote down" rc_is 0
	sed "s/$RXSHA/$(printf %064d 1)/" "$T/made.txt" > "$RX.ids.txt"; ap
	check "publish-aws: an AMI that it made of another raw image: refused before the upload" sh -c "[ $_rc -ne 0 ] && ! grep -q 's3 cp' '$STUB/calls'"
	reset; ri RAW_ARCH=amd64 TIE_BUILD_MANIFEST="$T/https.json" STEPS="build pack"
	: > "$STUB/calls"; runs env RAW_ARCH=amd64 SUBSCRIPTION=s PUBLISH=yes VISIBILITY=private CREATE_GALLERY=yes sh "$D/publish-azure.sh" "$ROW"
	check "publish-azure amd64: published" rc_is 0
	check "publish-azure amd64: x64 generation 2 definition" calls_have "sig image-definition create -g tie-images --gallery-name tie_images --gallery-image-definition tie-$ROW-amd64 "
	check "publish-azure amd64: x64, generation 2" calls_re "sig image-definition create .*--hyper-v-generation V2 --architecture x64"
	check "publish-azure amd64: SCSI and NVMe by default" calls_have "--features DiskControllerTypes=SCSI,NVMe"
	check "publish-azure amd64: its own sku" calls_have "--sku $ROW-amd64 "
	check "publish-azure amd64: a private gallery" calls_re "sig create -g tie-images --gallery-name tie_images -l westus2 -o none"
	check "publish-azure amd64: the sha256 as a tag" calls_re "image-version create .*--tags sha256=[0-9a-f]\{64\} release=v0.5.0"
	check "publish-azure amd64: the upload is deleted" calls_have "storage account delete"
	check "publish-azure amd64: the id for the release" grep -q "/versions/v" "$RX.azure.txt"
	rm "$STUB/az.gallery"; : > "$STUB/calls"; runs env RAW_ARCH=amd64 SUBSCRIPTION=s PUBLISH=yes VISIBILITY=private sh "$D/publish-azure.sh" "$ROW"
	check "publish-azure: no gallery and no CREATE_GALLERY: refused" rc_not0
	check "publish-azure: no gallery: nothing created" calls_lack " create "
	zv() { : > "$STUB/calls"; runs env RAW_ARCH=amd64 SUBSCRIPTION=s PUBLISH=yes VISIBILITY=private "$@" sh "$D/publish-azure.sh" "$ROW"; }
	for _s in Community Groups Something; do
		echo $_s > "$STUB/az.gallery"; zv
		check "publish-azure private: into a gallery that is shared ($_s): refused, nothing uploaded" sh -c "[ $_rc -ne 0 ] && ! grep -q ' create \| upload ' '$STUB/calls' && grep -q 'is shared' '$T/out'"
	done
	for _s in '' Private; do
		echo $_s > "$STUB/az.gallery"; zv
		check "publish-azure private: into a private gallery ('$_s')" sh -c "[ $_rc -eq 0 ] && grep -q 'image-version create' '$STUB/calls' && ! grep -q 'enable-community' '$STUB/calls'"
	done
	echo Private > "$STUB/az.gallery"; echo sharingProfile.permissions > "$STUB/fail"; zv
	check "publish-azure private: Azure doesn't say whom it is shared with: refused, nothing uploaded" sh -c "[ $_rc -ne 0 ] && ! grep -q ' create \| upload ' '$STUB/calls'"
	echo 'sig show' > "$STUB/fail"; zv CREATE_GALLERY=yes
	check "publish-azure private: no answer about the gallery isn't no gallery" sh -c "[ $_rc -ne 0 ] && ! grep -q ' create \| upload ' '$STUB/calls'"
	rm "$STUB/fail"; echo Community > "$STUB/az.shared-later"; zv
	check "publish-azure private: shared while it was uploaded: no image goes in" sh -c "[ $_rc -ne 0 ] && grep -q 'blob upload' '$STUB/calls' && ! grep -q 'image-version create' '$STUB/calls'"
	rm "$STUB/az.shared-later"; echo tie-private-one > "$STUB/az.defs"
	zv VISIBILITY=public CREATE_GALLERY=yes PUBLISHER_EMAIL=a@example.invalid EULA_URL=https://example.invalid
	check "publish-azure: a private gallery with images in it isn't shared" sh -c "[ $_rc -ne 0 ] && ! grep -q ' create \| upload \|enable-community' '$STUB/calls'"
	rm "$STUB/az.defs"
	zv VISIBILITY=public CREATE_GALLERY=yes PUBLISHER_EMAIL=a@example.invalid EULA_URL=https://example.invalid
	check "publish-azure: an empty one is" calls_have "enable-community"
	rm -f "$RX.azure.txt"; echo > "$STUB/az.gallery"
	: > "$STUB/calls"; runs env RAW_ARCH=amd64 SUBSCRIPTION=s PUBLISH=yes sh "$D/publish-azure.sh" "$ROW"
	check "publish-azure: public into a gallery that is not shared: refused" rc_not0
	echo Community > "$STUB/az.gallery"
	: > "$STUB/calls"; runs env RAW_ARCH=amd64 SUBSCRIPTION=s PUBLISH=yes sh "$D/publish-azure.sh" "$ROW"
	check "publish-azure: public into the community gallery" rc_is 0
	check "publish-azure: the gallery is not made again" calls_lack "sig create"
	check "publish-azure: no second share" calls_lack "enable-community"
	check "publish-azure: the community id for the release" grep -q "^westus2	/CommunityGalleries/pub-name/Images/tie-$ROW-amd64/Versions/0.5.0	sha256=" "$RX.azure.txt"
	zp() { : > "$STUB/calls"; rm -f "$RX.azure.txt"; runs env "$@" RAW_ARCH=amd64 SUBSCRIPTION=s PUBLISH=yes sh "$D/publish-azure.sh" "$ROW"; }
	check "publish-azure: when the version was made is written down" grep -qxF "azure tie_images tie-$ROW-amd64/0.5.0 2026-12-30T01:02:03.4+00:00 $(cut -d ' ' -f 1 < "$RX.sha256")" "$RX.ids.txt"
	echo def > "$STUB/az.definition"; printf 'Succeeded\n2026-12-29T01:02:03.4+00:00\n' > "$STUB/az.version"; zp
	check "publish-azure: that version exists, and it hasn't made it: refused" sh -c "[ $_rc -ne 0 ] && ! grep -q 'image-version create' '$STUB/calls'"
	rm "$STUB/az.version"
	for _s in "image-version show" "image-definition show" "group show"; do
		printf '%s\n' "$_s" > "$STUB/fail"; zp; rm -f "$STUB/fail"
		check "publish-azure: no answer to $_s isn't 'there is none'" sh -c "[ $_rc -ne 0 ] && ! grep -q ' create \| upload ' '$STUB/calls'"
	done
	printf 'Failed\n2026-12-30T01:02:03.4+00:00\n' > "$STUB/az.version"; zp
	check "publish-azure: that version is there and Failed: refused" rc_not0
	printf 'Succeeded\n2026-12-30T01:02:03.4+00:00\n' > "$STUB/az.version"; zp
	check "publish-azure: run again, the version that it made of this raw image is there: taken up" rc_is 0
	check "publish-azure: taken up: no upload, no second version" sh -c "! grep -q 'blob upload\|image-version create\|storage account create' '$STUB/calls'"
	check "publish-azure: taken up: the community id for the release" grep -q "Versions/0.5.0	sha256=" "$RX.azure.txt"
	rm "$STUB/az.version"; : > "$STUB/az.written"; cp "$RX.ids.txt" "$T/ids.before"; zp
	check "publish-azure: somebody wrote to the upload while the version was made of it: the version goes again" sh -c "[ $_rc -ne 0 ] && grep -q 'image-version delete .*--gallery-image-version 0.5.0' '$STUB/calls'"
	check "publish-azure: and it isn't written down, nor is there an id for the release" sh -c "cmp -s '$RX.ids.txt' '$T/ids.before' && [ ! -e '$RX.azure.txt' ]"
	rm "$STUB/az.written"; echo "storage blob show" > "$STUB/fail"; zp; rm "$STUB/fail"
	check "publish-azure: Azure doesn't say what was uploaded: no version" sh -c "[ $_rc -ne 0 ] && ! grep -q 'image-version create' '$STUB/calls'"
	echo "image-version create" > "$STUB/fail"; zp GITHUB_ACTIONS=true
	check "publish-azure: the version cannot be made: fails" rc_not0
	check "publish-azure: and in the release workflow the storage account is deleted" calls_have "storage account delete"
	rm -rf "$R/build/dist/$ROW/publish"; zp GITHUB_ACTIONS=
	check "publish-azure: elsewhere it is kept for the next run" sh -c "[ $_rc -ne 0 ] && ! grep -q 'storage account delete' '$STUB/calls' && [ -s '$R/build/dist/$ROW/publish/azure-storage' ]"
	rm "$STUB/fail" "$STUB/az.definition"
	: > "$STUB/calls"; runs env VERSION=0.5.0-rc1 RAW_ARCH=amd64 SUBSCRIPTION=s PUBLISH=yes sh "$D/publish-azure.sh" "$ROW"
	check "publish-azure: a version with a suffix: refused" rc_not0
	reset; ri RAW_ARCH=amd64 TIE_BUILD_MANIFEST="$T/https.json" STEPS="build pack"
	: > "$STUB/calls"; runs env NEWEST=yes RAW_ARCH=amd64 GCP_PROJECT=p PUBLISH=yes VISIBILITY=private sh "$D/publish-gcp.sh" "$ROW"
	check "publish-gcp amd64: published" rc_is 0
	check "publish-gcp amd64: X86_64 UEFI image with the gVNIC feature" calls_re "compute images create tie-qwen3-0-6b-q8-0-v0-5-0-amd64 .*--architecture X86_64 --guest-os-features UEFI_COMPATIBLE,GVNIC --storage-location us "
	check "publish-gcp amd64: family of the row and arch" calls_have "--family tie-qwen3-0-6b-q8-0-amd64 "
	check "publish-gcp amd64: private: no IAM binding" calls_lack "add-iam-policy-binding"
	check "publish-gcp amd64: the sha256 in the description" calls_re "raw image sha256 [0-9a-f]\{64\}"
	check "publish-gcp amd64: the paths for the release" grep -q "family/tie-qwen3-0-6b-q8-0-amd64" "$RX.gcp.txt"
	: > "$STUB/calls"; runs env NEWEST=yes RAW_ARCH=amd64 GCP_PROJECT=p PUBLISH=yes sh "$D/publish-gcp.sh" "$ROW"
	check "publish-gcp amd64: public: allAuthenticatedUsers" calls_have "add-iam-policy-binding tie-qwen3-0-6b-q8-0-v0-5-0-amd64 --member=allAuthenticatedUsers --role=roles/compute.imageUser"
	echo tie-qwen3-0-6b-q8-0-amd64 > "$STUB/gcloud.family"; printf 'v0.5.0\nv0.4.9\n' > "$STUB/gh.releases"
	gp() { : > "$STUB/calls"; rm -f "$RX.gcp.txt"; runs env RAW_ARCH=amd64 GCP_PROJECT=p PUBLISH=yes sh "$D/publish-gcp.sh" "$ROW"; }
	RXSHA=$(cut -d ' ' -f 1 < "$RX.sha256")
	check "publish-gcp: which image it made of which raw image is written down" grep -qxF "gcp p tie-qwen3-0-6b-q8-0-v0-5-0-amd64 4242 $RXSHA" "$RX.ids.txt"
	printf 'tie-qwen3-0-6b-q8-0-v0-5-0-amd64\t4243\tREADY\n' > "$STUB/gcloud.exists"; gp
	check "publish-gcp: an image of that name that it hasn't made: refused, and named" sh -c "[ $_rc -ne 0 ] && grep -q 'exists as 4243' '$T/out'"
	check "publish-gcp: exists: nothing created" calls_lack "images create"
	printf 'tie-qwen3-0-6b-q8-0-v0-5-0-amd64\t4242\tFAILED\n' > "$STUB/gcloud.exists"; gp
	check "publish-gcp: an image of that name that is not READY: refused" rc_not0
	printf 'tie-qwen3-0-6b-q8-0-v0-5-0-amd64\t4242\tREADY\n' > "$STUB/gcloud.exists"; gp
	check "publish-gcp: run again, the image that it made of this raw image is there: taken up" rc_is 0
	check "publish-gcp: taken up: no upload, no second image" sh -c "! grep -q 'storage cp\|images create' '$STUB/calls'"
	check "publish-gcp: taken up: made public" calls_have "add-iam-policy-binding tie-qwen3-0-6b-q8-0-v0-5-0-amd64 --member=allAuthenticatedUsers"
	check "publish-gcp: taken up: the paths for the release" grep -q "family/tie-qwen3-0-6b-q8-0-amd64" "$RX.gcp.txt"
	rm "$STUB/gcloud.exists"; echo 4243 > "$STUB/gcloud.other"; gp; rm "$STUB/gcloud.other"
	check "publish-gcp: another image has the name before it goes public: it doesn't" sh -c "[ $_rc -ne 0 ] && grep -q 'images create' '$STUB/calls' && ! grep -q add-iam '$STUB/calls'"
	echo "images create" > "$STUB/fail"; gp
	check "publish-gcp: the image cannot be made: fails" rc_not0
	check "publish-gcp: and the upload is deleted" calls_re "storage rm gs://tie-images-p/dist/[0-9a-f]\{32\}/tie-qwen3-0-6b-q8-0-v0-5-0-amd64.tar.gz#1001 "
	rm "$STUB/fail"; echo other > "$STUB/gcs.early"; NEWEST=yes; export NEWEST; gp
	check "publish-gcp: another object right after the upload: nothing made of it, nothing deleted" sh -c "[ $_rc -ne 0 ] && ! grep -q 'images create\|storage rm\|add-iam' '$STUB/calls'"
	rm "$STUB/gcs.early" "$RX.ids.txt"; touch "$STUB/gcs.swap"; gp
	check "publish-gcp: written to while the image was made: not public, in no family, not to be taken up" sh -c "[ $_rc -ne 0 ] && [ ! -e '$RX.ids.txt' ] && grep -q 'images create' '$STUB/calls' && ! grep -q 'images update\|storage rm\|add-iam\|raw image sha256' '$STUB/calls'"
	rm "$STUB/gcs.swap"; echo nothing-fails > "$STUB/fail"; unset NEWEST
	rm "$STUB/fail"; gp
	check "publish-gcp: the newest release: in its family" calls_have "--family tie-qwen3-0-6b-q8-0-amd64 "
	printf 'v0-4-9\nv0-5-0\n' > "$STUB/gcloud.images"; gp
	check "publish-gcp: older releases' images in the family: in it, too" sh -c "[ $_rc -eq 0 ] && grep -q -- '--family tie-qwen3-0-6b-q8-0-amd64 ' '$STUB/calls' && ! grep -q 'clear-family' '$STUB/calls'"
	printf 'v0-4-9\nv0-10-0\n' > "$STUB/gcloud.images"; gp
	check "publish-gcp: the family has a newer release's image, which isn't out yet: in no family" sh -c "[ $_rc -eq 0 ] && ! grep -q -- '--family' '$STUB/calls' && ! grep -q 'images/family' '$RX.gcp.txt'"
	rm "$STUB/gcloud.images"; echo v0-10-0 > "$STUB/gcloud.later"; gp
	check "publish-gcp: one came there at the same time: out of the family again" sh -c "[ $_rc -eq 0 ] && grep -q 'images update tie-qwen3-0-6b-q8-0-v0-5-0-amd64 --clear-family ' '$STUB/calls' && ! grep -q 'images/family' '$RX.gcp.txt'"
	rm "$STUB/gcloud.images" "$STUB/gcloud.later"
	printf 'v0.5.0\nv0.10.0\n' > "$STUB/gh.releases"; gp
	check "publish-gcp: a newer release is out: made" sh -c "[ $_rc -eq 0 ] && grep -q 'images create tie-qwen3-0-6b-q8-0-v0-5-0-amd64' '$STUB/calls'"
	check "publish-gcp: a newer release is out: in no family" calls_lack "--family"
	check "publish-gcp: a newer release is out: public, and the release's list names no family" sh -c "grep -q add-iam-policy-binding '$STUB/calls' && ! grep -q 'images/family' '$RX.gcp.txt' && [ \$(awk -F '\t' '{print NF}' '$RX.gcp.txt') = 4 ]"
	printf 'tie-qwen3-0-6b-q8-0-v0-5-0-amd64\t4242\tREADY\n' > "$STUB/gcloud.exists"; : > "$STUB/gcloud.family"; gp
	check "publish-gcp: taken up, in no family: the list says so" sh -c "[ $_rc -eq 0 ] && ! grep -q 'images/family' '$RX.gcp.txt'"
	rm "$STUB/gh.releases" "$STUB/gcloud.exists"; gp
	check "publish-gcp: GitHub does not say whether a newer release is out: nothing made" sh -c "[ $_rc -ne 0 ] && ! grep -q 'images create\|storage cp' '$STUB/calls'"
	# --- the raw image for confidential VMs (ATTEST=1) ---
	RA="$RAWD/tie-$ROW-v0.5.0-amd64-attest.img"
	echo '{"attest": true}' > "$T/build.json"
	reset; ri RAW_ARCH=amd64 ATTEST=1 TIE_BUILD_MANIFEST= STEPS=build
	check "raw-image ATTEST=1 without a build manifest: refused" rc_not0
	reset; ri RAW_ARCH=amd64 TIE_BUILD_MANIFEST="$T/https.json" STEPS="build pack"
	ri RAW_ARCH=amd64 ATTEST=1 TIE_BUILD_MANIFEST="$T/build.json" KEYLESS_INTERACTIVE=1 STEPS="build pack sign"
	check "raw-image ATTEST=1: built" rc_is 0
	check "raw-image ATTEST=1: the build for confidential VMs" calls_have "baremetal-x86-tls BMX_ENGINE=asmllm"
	check "raw-image ATTEST=1: beside the ordinary one" sh -c "[ -s '$RX' ] && [ -s '$RA' ] && [ -s '$RA.gz' ]"
	check "raw-image ATTEST=1: what it has to prove, from its boot file, LLM.CFG and manifest" grep -q "expect --efi .*/tls-asmllm/BOOTX64.EFI --config .*LLM.CFG --manifest .*BUILD.JSON" "$RA.expect.json"
	check "raw-image ATTEST=1: that file is signed too" [ -s "$RA.expect.json.sigstore.json" ]
	printf 'true\n' > "$STUB/gh.release"; : > "$STUB/calls"; ri RAW_ARCH=amd64 ATTEST=1 STEPS=upload
	check "raw-image ATTEST=1: attached" sh -c "[ $_rc -eq 0 ] && grep 'release upload' '$STUB/calls' | grep -q 'amd64-attest.img.gz .*amd64-attest.img.expect.json .*amd64-attest.img.expect.json.sigstore.json'"
	check "raw-image ATTEST=1: and nothing of the ordinary image" calls_lack "$RX"
	mv "$RA.expect.json" "$T/e.json"; : > "$STUB/calls"; ri RAW_ARCH=amd64 ATTEST=1 STEPS=upload
	check "raw-image ATTEST=1: not without what it has to prove" sh -c "[ $_rc -ne 0 ] && ! grep -q 'release upload' '$STUB/calls'"
	mv "$T/e.json" "$RA.expect.json"
	echo Community > "$STUB/az.gallery"
	: > "$STUB/calls"; runs env RAW_ARCH=amd64 ATTEST=1 SUBSCRIPTION=s PUBLISH=yes sh "$D/publish-azure.sh" "$ROW"
	check "publish-azure ATTEST=1: a definition of its own, for confidential VMs" calls_re "image-definition create .*--gallery-image-definition tie-$ROW-amd64-attest .*--features SecurityType=ConfidentialVMSupported"
	check "publish-azure ATTEST=1: also in the region where tie start makes its machines" calls_have "--target-regions westus2 westus --"
	check "publish-azure ATTEST=1: its name" grep -q "/CommunityGalleries/pub-name/Images/tie-$ROW-amd64-attest/Versions/0.5.0	" "$RA.azure.txt"
	: > "$STUB/calls"; runs env RAW_ARCH=amd64 ATTEST=1 LOCATION=westus SUBSCRIPTION=s PUBLISH=yes sh "$D/publish-azure.sh" "$ROW"
	check "publish-azure ATTEST=1 in that region: once" calls_have "--target-regions westus --"
	: > "$STUB/calls"; runs env NEWEST=yes RAW_ARCH=amd64 ATTEST=1 GCP_PROJECT=p PUBLISH=yes sh "$D/publish-gcp.sh" "$ROW"
	check "publish-gcp ATTEST=1: for Intel TDX, in a family of its own" sh -c "grep -q 'images create tie-qwen3-0-6b-q8-0-v0-5-0-amd64-attest .*GVNIC,TDX_CAPABLE ' '$STUB/calls' && grep -q 'images update tie-qwen3-0-6b-q8-0-v0-5-0-amd64-attest --family tie-qwen3-0-6b-q8-0-amd64-attest ' '$STUB/calls'"
	# machines.sh: what tie start gets
	mkdir -p "$T/ex/a" "$T/ex/g" "$T/na/z" "$T/na/c"
	cp "$RA.expect.json" "$T/ex/a/"; echo '{}' > "$T/ex/g/tie-qwen3-4b-q4_k_m-v0.5.0-amd64-nvidia-ad10x.img.expect.json"
	cp "$RA.azure.txt" "$T/na/z/"; cp "$RA.gcp.txt" "$T/na/c/"
	AF="$T/ex/a/$(basename "$RA").expect.json" GF="$T/ex/g/tie-qwen3-4b-q4_k_m-v0.5.0-amd64-nvidia-ad10x.img.expect.json"
	runs env AMI_OWNER=111122223333 sh "$D/machines.sh" "$T/ex" "$T/na"
	check "machines: ran" rc_is 0
	check "machines: three" [ "$(wc -l < "$T/out" | tr -d ' ')" = 3 ]
	check "machines: Azure, by the community gallery's name" grep -qxF "qwen3-0.6b:no-os:azure::/CommunityGalleries/pub-name/Images/tie-$ROW-amd64-attest/Versions/0.5.0=$AF" "$T/out"
	check "machines: Google Cloud, as PROJECT/IMAGE" grep -qxF "qwen3-0.6b:no-os:google::p/tie-qwen3-0-6b-q8-0-v0-5-0-amd64-attest=$AF" "$T/out"
	check "machines: the GPU image, by its AMI" grep -qxF "qwen3-4b:gpu:aws:nvidia-ad10x:tie-qwen3-4b-q4_k_m-v0.5.0-amd64-nvidia-ad10x:111122223333=$GF" "$T/out"
	N=tie-qwen3-4b-q4_k_m-v0.5.0-amd64-nvidia-gb20x-cc
	mkdir -p "$T/ex3/c" "$T/na3/c"; echo '{}' > "$T/ex3/c/$N.img.expect.json"
	runs env AMI_OWNER=111122223333 sh "$D/machines.sh" "$T/ex3" "$T/na3"
	check "machines: a GPU in confidential mode, not made an image on Google Cloud: not named" sh -c "[ $_rc -eq 0 ] && [ ! -s '$T/out' ]"
	printf 'us\tprojects/p/global/images/tie-x-cc\t\tsha256=0\n' > "$T/na3/c/$N.img.gcp.txt"
	runs env AMI_OWNER=111122223333 sh "$D/machines.sh" "$T/ex3" "$T/na3"
	check "machines: a GPU in confidential mode, as PROJECT/IMAGE" grep -qxF "qwen3-4b:gpu:google:nvidia-gb20x-cc:p/tie-x-cc=$T/ex3/c/$N.img.expect.json" "$T/out"
	mkdir -p "$T/ex2/g"; echo '{}' > "$T/ex2/g/tie-gpt-oss-20b-mxfp4-v0.5.0-amd64-nvidia-ga10x.img.expect.json"
	runs env AMI_OWNER=111122223333 sh "$D/machines.sh" "$T/ex2"
	check "machines: a larger model's GPU image, once DIST_GPU_DISK_ROWS has it" out_has "^gpt-oss-20b:gpu:aws:nvidia-ga10x:tie-gpt-oss-20b-mxfp4-v0.5.0-amd64-nvidia-ga10x:111122223333="
	runs sh "$D/machines.sh" "$T/ex" "$T/none"
	check "machines: no cloud made an image: none named" sh -c "[ $_rc -eq 0 ] && [ ! -s '$T/out' ]"
	runs env VERSION=0.6.0 AMI_OWNER=111122223333 sh "$D/machines.sh" "$T/ex" "$T/na"
	check "machines: files of another version: refused" rc_not0
	printf 'westus\t/subscriptions/s/galleries/g/images/d/versions/v\tsha256=0\n' > "$T/na/z/$(basename "$RA").azure.txt"
	runs sh "$D/machines.sh" "$T/ex" "$T/na"
	check "machines: a private gallery's image: refused" rc_not0
	# boot-azure.sh, boot-gcp.sh: a copy whose smoke.sh passes, a curl that is refused, and a tie
	BT="$T/bt/scripts"; mkdir -p "$BT" "$T/btbin"; cp -R "$D" "$BT/dist"; cp "$R/scripts/clock.sh" "$BT/"; cp -R "$R/scripts/ci" "$BT/ci"
	printf '#!/bin/sh\nexit 0\n' > "$BT/dist/smoke.sh"
	printf '#!/bin/sh\necho "curl $*" >> "$STUB/calls"\nprintf 401\n' > "$T/btbin/curl"
	# a tie that saves the key it checked, and a smoke.sh that says which key it was given
	K64=$(printf 'ab%.0s' 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32); KPIN=$(python3 -c 'import base64; print(base64.b64encode(b"\253" * 32).decode())')
	cat > "$T/btbin/tie" <<EOF
#!/bin/sh
echo "tie \$*" >> "\$STUB/calls"
_p=; for _a; do [ "\$_p" != --save ] || echo $K64 > "\$_a/tls-key.hex"; _p=\$_a; done
exit "\$(cat "\$STUB/tie.rc" 2>/dev/null || echo 0)"
EOF
	printf '#!/bin/sh\necho "smoke $2 pin=$PIN" >> "$STUB/calls"\n' > "$BT/dist/smoke.sh"
	printf '#!/bin/sh\nexit 0\n' > "$T/btbin/ssh-keygen"
	chmod +x "$T/btbin/"*
	bo() { : > "$STUB/calls"; _s=$1; shift; runs env PATH="$T/btbin:$PATH" SUBSCRIPTION=s GCP_PROJECT=p MYIP=192.0.2.9 EXTERNAL_IP=1 RAW_ARCH=amd64 "$@" sh "$BT/dist/$_s" "$ROW" IMG; }
	printf 'x\r\ntls: the key'"'"'s SHA-256: %s\r\n' "$K64" > "$STUB/console"
	bo boot-azure.sh
	check "boot-azure: the ordinary image: the key that the console names" calls_have "smoke https://192.0.2.1:8443 pin=$KPIN"
	check "boot-azure: its port alone is open" calls_re "nsg rule create .*--destination-port-ranges 8443 "
	bo boot-azure.sh RAW_ARCH=arm64
	check "boot-azure arm64: the same" calls_have "smoke https://192.0.2.1:8443 pin=$KPIN"
	bo boot-azure.sh RAW_ARCH=arm64 NOOS_HTTPS=0
	check "boot-azure NOOS_HTTPS=0: as before" calls_have "smoke http://192.0.2.1:8080 pin="
	bo boot-azure.sh
	check "boot-azure: the ordinary image: no confidential VM, nothing to prove" sh -c "[ $_rc -eq 0 ] && grep -q 'vm create --security-type Standard .*--size Standard_D2as_v7 ' '$STUB/calls' && ! grep -q '^tie ' '$STUB/calls'"
	bo boot-azure.sh ATTEST=1 TIE="$T/btbin/tie" EXPECT="$AF"
	check "boot-azure ATTEST=1: a confidential VM as tie start makes it" calls_re "vm create --security-type ConfidentialVM --os-disk-security-encryption-type VMGuestStateOnly --enable-vtpm true --enable-secure-boot false .* -l westus --size Standard_DC2as_v5 "
	check "boot-azure ATTEST=1: it has to prove what it runs, and whose it is" calls_re "^tie verify --attest https://192.0.2.1:8443 --insecure-tls --expect $AF --attest-platform azure-sev-snp --fetch-certs --save .* --machine-id vm-id-1"
	check "boot-azure ATTEST=1: then the token goes to the key that passed" calls_have "smoke https://192.0.2.1:8443 pin=$KPIN"
	check "boot-azure ATTEST=1: passed, and the VM is deleted" sh -c "[ $_rc -eq 0 ] && grep -q 'az vm delete' '$STUB/calls'"
	bo boot-azure.sh ATTEST=1 VM_SIZE=Standard_DC2es_v6 TIE="$T/btbin/tie" EXPECT="$AF"
	check "boot-azure ATTEST=1 on Intel TDX" sh -c "[ $_rc -eq 0 ] && grep -q '^tie verify .*--attest-platform azure-tdx ' '$STUB/calls' && ! grep -q NVMe '$STUB/calls'"
	bo boot-azure.sh ATTEST=1 VM_SIZE=Standard_D2as_v7 TIE="$T/btbin/tie" EXPECT="$AF"
	check "boot-azure ATTEST=1 on a size that is none: refused, nothing made" sh -c "[ $_rc -ne 0 ] && ! grep -q ' create ' '$STUB/calls'"
	echo 1 > "$STUB/tie.rc"; bo boot-azure.sh ATTEST=1 TIE="$T/btbin/tie" EXPECT="$AF"
	check "boot-azure ATTEST=1: it does not prove it: fails, and the VM is deleted" sh -c "[ $_rc -ne 0 ] && grep -q 'az vm delete' '$STUB/calls'"
	rm "$STUB/tie.rc"; bo boot-azure.sh ATTEST=1
	check "boot-azure ATTEST=1 without the program tie: refused, nothing made" sh -c "[ $_rc -ne 0 ] && ! grep -q ' create ' '$STUB/calls'"
	echo 42 > "$STUB/gcloud.number"; bo boot-gcp.sh ATTEST=1 TIE="$T/btbin/tie" EXPECT="$AF"
	check "boot-gcp ATTEST=1: Intel TDX, on the type that tie start takes" calls_re "instances create .*--machine-type c3-standard-4 .*--confidential-compute-type=TDX --maintenance-policy=TERMINATE"
	check "boot-gcp ATTEST=1: it has to prove what it runs, and whose it is" sh -c "[ $_rc -eq 0 ] && grep -q '^tie verify .*--attest-platform tdx --fetch-certs --save .* --machine-id 42/us-central1-a/77' '$STUB/calls'"
	rm "$STUB/gcloud.number"; bo boot-gcp.sh ATTEST=1 TIE="$T/btbin/tie" EXPECT="$AF"
	check "boot-gcp ATTEST=1: a project whose number can't be read: said" sh -c "[ $_rc -eq 0 ] && grep -q 'whose machine it is' '$T/out' && ! grep -q -- '--machine-id' '$STUB/calls'"
	echo "resource list" > "$STUB/fail"; bo boot-azure.sh
	check "boot-azure: Azure does not say what is left: not taken for nothing" sh -c "[ $_rc -ne 0 ] && grep -q 'does not say what is left' '$T/out'"
	echo "compute instances list" > "$STUB/fail"; bo boot-gcp.sh
	check "boot-gcp: Google Cloud does not say what is left: not taken for nothing" sh -c "[ $_rc -ne 0 ] && grep -q 'does not say whether' '$T/out'"
	rm "$STUB/fail"
	bo boot-gcp.sh
	check "boot-gcp: the ordinary image: the key that the console names" sh -c "grep -q 'firewall-rules create .*--allow tcp:8443' '$STUB/calls' && grep -q 'smoke https://.*:8443 pin=$KPIN' '$STUB/calls'"
	check "boot-gcp: the ordinary image: no confidential VM" sh -c "[ $_rc -eq 0 ] && ! grep -q 'confidential\|^tie ' '$STUB/calls'"

	# quota-gcp.sh: the images a release adds must fit before anything is built
	NR=$(awk -F '\t' -v r="$ROW" '$1 == r { print gsub(/linux\//, "", $9) }' "$D/models.tsv")
	qg() { runs env GCP_PROJECT=p sh "$D/quota-gcp.sh" "$ROW"; }
	printf 'SNAPSHOTS\t1000.0\t1.0\nIMAGES\t100.0\t%s.0\n' $((100 - NR)) > "$STUB/gcloud.quotas"; qg
	check "quota-gcp: just enough room" rc_is 0
	printf 'IMAGES\t100.0\t%s.0\n' $((101 - NR)) > "$STUB/gcloud.quotas"; qg
	check "quota-gcp: one short: stops" rc_is 1
	check "quota-gcp: and says what the setting takes" out_has "takes room for $((10 * NR)) images"
	printf 'IMAGES\t100.0\t%s.0\n' $((100 - NR)) > "$STUB/gcloud.quotas"; runs env CVM_ROWS="$ROW" GCP_PROJECT=p sh "$D/quota-gcp.sh" "$ROW"
	check "quota-gcp CVM_ROWS: the image for confidential VMs needs room too" rc_is 1
	printf 'tie-qwen3-0-6b-q8-0-v0-5-0-amd64\t\tREADY\n' > "$T/i"; cut -f 1 "$T/i" > "$STUB/gcloud.images"; qg
	check "quota-gcp: an image of this release that is there already needs none" rc_is 0
	rm "$STUB/gcloud.quotas" "$STUB/gcloud.images"; qg
	check "quota-gcp: a quota that cannot be read is a warning" sh -c "[ $_rc -eq 0 ] && grep -q '::warning::cannot read' '$T/out'"

	# --- GPU images: raw-image.sh, publish-aws.sh with GPU_FAMILY ---------------
	GR=qwen3-4b-q4_k_m
	GD="$R/build/dist/$GR/gpu"
	GI="$GD/tie-$GR-v0.5.0-amd64-nvidia-ga10x.img"
	gpuimg() {  # the GPU image as scripts/gpu/image.sh leaves it: LLM.CFG, NVIDIA's files, .sha256
		mkdir -p "$GD" "$R/build/gpu/firmware/0.0-test"
		cp "$T/fw/firmware/gsp_ga10x.bin" "$T/fw/LICENSE" "$R/build/gpu/firmware/0.0-test/"
		printf '%s\n' mode=server model_path=MODEL.GGUF port=8080 model_name=qwen3-4b > "$T/llm.cfg"
		head -c 4096 /dev/zero > "$T/efi"
		EXTRA_BYTES=1048576 sh "$R/aarch64/baremetal/mkimage.sh" "$GI" "$T/efi" "$T/llm.cfg" >/dev/null
		sh "$R/scripts/gpu/firmware.sh" install "$GI@@1M" >/dev/null
		(cd "$GD" && sha256sum "$(basename "$GI")" > "$(basename "$GI").sha256")
		echo '{"stub":"img.json"}' > "$GI.json"
		echo '{"stub":"expect"}' > "$GI.expect.json"
	}
	reset; gpuimg
	runs sh "$R/scripts/gpu/firmware.sh" check "$GI@@1M"
	check "firmware.sh check: what install put there passes" rc_is 0
	reset; runs env GPU_FAMILY=nvidia-ga10x STEPS=build WEIGHTS="$T/efi" sh "$D/raw-image.sh" "$GR"
	check "raw-image GPU: the build step refuses (tie build makes it)" rc_not0
	check "raw-image GPU: says how it is built" out_has "form gpu --gpu nvidia-ga10x"
	reset; gpuimg; runs env GPU_FAMILY=nvidia-ga10x STEPS=pack sh "$D/raw-image.sh" "$GR"
	check "raw-image GPU pack" rc_is 0
	check "raw-image GPU: .gz beside the GPU image" grep -q "  tie-$GR-v0.5.0-amd64-nvidia-ga10x.img.gz\$" "$GI.gz.sha256"
	runs env GPU_FAMILY=nvidia-ga10x STEPS=sign ACTIONS_ID_TOKEN_REQUEST_URL=https://stub.invalid sh "$D/raw-image.sh" "$GR"
	check "raw-image GPU sign" calls_have "sign-blob --yes --bundle $GI.gz.sigstore.json $GI.gz"
	check "raw-image GPU sign: what it has to prove too" [ -s "$GI.expect.json.sigstore.json" ]
	rm -f "$STUB/gh.release"; : > "$STUB/calls"
	runs env GPU_FAMILY=nvidia-ga10x STEPS=upload sh "$D/raw-image.sh" "$GR"
	check "raw-image GPU upload" rc_is 0
	check "raw-image GPU upload: the .gz and what checks it" calls_have "release upload v0.5.0 --repo jpr5/llm.asm $GI.gz $GI.gz.sha256 $GI.sha256"
	check "raw-image GPU upload: what it has to prove, signed" calls_have " $GI.expect.json $GI.gz.sigstore.json $GI.gz.sha256.sigstore.json $GI.sigstore.json $GI.sha256.sigstore.json $GI.expect.json.sigstore.json"
	mv "$GI.expect.json" "$T/ge.json"; : > "$STUB/calls"; runs env GPU_FAMILY=nvidia-ga10x STEPS=upload sh "$D/raw-image.sh" "$GR"
	check "raw-image GPU upload: not without what it has to prove" sh -c "[ $_rc -ne 0 ] && ! grep -q 'release upload' '$STUB/calls'"
	mv "$T/ge.json" "$GI.expect.json"; : > "$STUB/calls"
	runs env GPU_FAMILY=nvidia-ga10x BUCKET=b PUBLISH=yes VISIBILITY=public DEFER_PUBLIC=yes sh "$D/publish-aws.sh" "$GR"
	check "publish-aws GPU: registered" rc_is 0
	check "publish-aws GPU: AMI named ROW-vVERSION-amd64-FAMILY" calls_have "--name tie-$GR-v0.5.0-amd64-nvidia-ga10x "
	check "publish-aws GPU: x86_64 UEFI ENA" calls_re "register-image .*--architecture x86_64 --boot-mode uefi --ena-support"
	check "publish-aws GPU: with a TPM" calls_re "register-image .*--tpm-support v2.0"
	check "publish-aws GPU: description names the GPU, NVIDIA's licence and the sha256" calls_re "NVIDIA A10G (g5), with NVIDIA's GSP firmware under NVIDIA's licence, raw image sha256 [0-9a-f]\{64\}"
	runs env GPU_FAMILY=nvidia-ad10x BUCKET=b sh "$D/publish-aws.sh" --dry-run muse-glimmer-1.5-30b-q4_k
	check "publish-aws GPU: Muse Glimmer's description names Meta's usage policy" out_has "description: .*, under Meta's usage policy, raw image sha256 "
	runs env GPU_FAMILY=nvidia-gb20x BUCKET=b sh "$D/publish-aws.sh" --dry-run gemma-4-26b-a4b-it-ud-q4_k_m
	check "publish-aws GPU: Blackwell's description names its cards" out_has "description: .*NVIDIA RTX PRO 4500 and 6000 Blackwell (g7, g7e), with NVIDIA's GSP firmware"
	check "publish-aws GPU: uploads the GPU image" calls_have "s3 cp --checksum-algorithm SHA256 $GI "
	check "publish-aws GPU: left private" calls_lack "Group=all"
	# a changed licence on the image: refused before anything
	printf 'changed\n' > "$T/lic"; mcopy -o -i "$GI@@1M" "$T/lic" ::/NVIDIA/LICENSE.txt
	python3 "$D/fat-rest.py" clear "$GI"
	(cd "$GD" && sha256sum "$(basename "$GI")" > "$(basename "$GI").sha256")
	: > "$STUB/calls"; runs env GPU_FAMILY=nvidia-ga10x BUCKET=b PUBLISH=yes VISIBILITY=public DEFER_PUBLIC=yes sh "$D/publish-aws.sh" "$GR"
	check "publish-aws GPU: changed NVIDIA licence: refused" rc_not0
	check "publish-aws GPU: changed licence: says so" out_has "LICENSE.txt is not NVIDIA's licence"
	check "publish-aws GPU: changed licence: no aws call" calls_lack "aws "
	runs env GPU_FAMILY=nvidia-ga10x STEPS=upload sh "$D/raw-image.sh" "$GR"
	check "raw-image GPU upload: changed licence: refused" rc_not0
	check "raw-image GPU upload: changed licence: no gh call" calls_lack "gh release"
	reset; gpuimg; MTOOLS_SKIP_CHECK=1 mdel -i "$GI@@1M" ::/NVIDIA/README.txt
	(cd "$GD" && sha256sum "$(basename "$GI")" > "$(basename "$GI").sha256")
	runs env GPU_FAMILY=nvidia-ga10x BUCKET=b PUBLISH=yes VISIBILITY=private sh "$D/publish-aws.sh" "$GR"
	check "publish-aws GPU: no README beside the firmware: refused, private too" rc_not0
	reset; runs env GPU_FAMILY=nvidia-ga10x BUCKET=b PUBLISH=yes VISIBILITY=private sh "$D/publish-aws.sh" qwen3-0.6b-q8_0
	check "publish-aws GPU: a row without the form gpu-FAMILY: refused" rc_not0
	check "publish-aws GPU: names the missing form" out_has "no form gpu-nvidia-ga10x"
	# a fetch row's image is too large for the release: its checks are attached, not the image
	GF=gemma-4-26b-a4b-it-ud-q4_k_m; _gr=$GR _gd=$GD _gi=$GI
	GR=$GF GD="$R/build/dist/$GF/gpu"; GI="$GD/tie-$GF-v0.5.0-amd64-nvidia-ga10x.img"
	reset; gpuimg; runs env GPU_FAMILY=nvidia-ga10x STEPS="pack sign upload" ACTIONS_ID_TOKEN_REQUEST_URL=https://stub.invalid sh "$D/raw-image.sh" "$GF"
	check "raw-image GPU, a fetch row: nothing packed" sh -c "[ $_rc -eq 0 ] && [ ! -e '$GI.gz' ]"
	check "raw-image GPU, a fetch row: the checks are attached, signed, without the image" calls_re "release upload v0.5.0 --repo jpr5/llm.asm .*$GI.sha256 $GI.json $GI.expect.json $GI.sha256.sigstore.json $GI.expect.json.sigstore.json\$"
	check "raw-image GPU, a fetch row: cosign gets the checksum, never the image" sh -c "grep -q 'sign-blob .* $GI.sha256\$' '$STUB/calls' && ! grep -q 'sign-blob .* $GI\$' '$STUB/calls'"
	check "raw-image GPU, a fetch row: no .gz" calls_lack ".img.gz"
	rm -rf "$GD"; GR=$_gr GD=$_gd GI=$_gi
	# (and nothing else of that size gets to cosign: a file with a hole of 5 GiB)
	reset; gpuimg; truncate -s 5G "$GI"; runs env GPU_FAMILY=nvidia-ga10x STEPS=sign ACTIONS_ID_TOKEN_REQUEST_URL=https://stub.invalid sh "$D/raw-image.sh" "$GR"
	check "raw-image GPU sign: 5 GiB for cosign: refused" sh -c "[ $_rc -ne 0 ] && ! grep -q sign-blob '$STUB/calls'"
	rm -rf "$GD"; reset; gpuimg
	reset; runs env GPU_FAMILY=nvidia-gb20x-cc BUCKET=b PUBLISH=yes VISIBILITY=private sh "$D/publish-aws.sh" "$GR"
	check "publish-aws: not the image for a GPU in confidential mode" rc_not0
	reset; runs env GPU_FAMILY=nvidia-ga10x GCP_PROJECT=p PUBLISH=yes sh "$D/publish-gcp.sh" --dry-run "$GR"
	check "publish-gcp: not an AWS GPU's image" rc_not0
	reset; runs env NEWEST=yes GPU_FAMILY=nvidia-gb20x-cc GCP_PROJECT=p sh "$D/publish-gcp.sh" --dry-run "$GR"
	check "publish-gcp: the image for a GPU in confidential mode" sh -c "grep -q 'images create tie-qwen3-4b-q4-k-m-v0-5-0-amd64-nvidia-gb20x-cc .*GVNIC,SEV_CAPABLE ' '$T/out' && grep -q 'images update tie-qwen3-4b-q4-k-m-v0-5-0-amd64-nvidia-gb20x-cc --family tie-qwen3-4b-q4-k-m-amd64-nvidia-gb20x-cc ' '$T/out'"
	reset; runs env GPU_FAMILY=nvidia-tu10x BUCKET=b PUBLISH=yes VISIBILITY=private sh "$D/publish-aws.sh" "$GR"
	check "publish-aws GPU: an unknown family: refused" rc_not0
	reset; runs env GPU_FAMILY=nvidia-ga10x RAW_ARCH=arm64 STEPS=pack sh "$D/raw-image.sh" "$GR"
	check "raw-image GPU: arm64: refused" rc_not0

	# --- scripts/gpu/image.sh: a token that was asked for is in LLM.CFG, whatever the model's file is called -----
	GB="$T/gpu-baked.img"; echo s3cret > "$T/token"; printf '\nsecond line\n' > "$T/token.empty"
	mkdir -p "$T/names"; : > "$STUB/calls"
	gb() {  # gb FILE [NAME=VALUE...]: a private GPU image of a model file of that name
		reset; gpuimg; rm -f "$GB"; head -c 5000 /dev/zero > "$T/names/$1"; _f=$1; shift
		runs env WEIGHTS="$T/names/$_f" GPU_EFI="$T/efi" NOOS_HTTPS=0 BAKE_TOKEN=yes TOKEN_FILE="$T/token" "$@" sh "$R/scripts/gpu/image.sh" nvidia-ga10x "$GB"
	}
	gb_cfg() { MTOOLS_SKIP_CHECK=1 mtype -i "$GB@@1048576" ::/LLM.CFG 2>/dev/null; }
	# made with its token on a line of its own, or not made
	gb_safe() { if [ "$_rc" -eq 0 ]; then gb_cfg | grep -qx 'api_key=s3cret'; else [ ! -e "$GB" ]; fi; }
	gb model.gguf
	check "gpu image, private: made" rc_is 0
	check "gpu image, private: api_key=, and the name" sh -c "MTOOLS_SKIP_CHECK=1 mtype -i '$GB@@1048576' ::/LLM.CFG > '$T/gbcfg'; grep -qx api_key=s3cret '$T/gbcfg' && grep -qx model_name=model '$T/gbcfg'"
	gb "My Model 1.5 (Q4).gguf"
	check "gpu image, private: a name with spaces" sh -c "[ $_rc -eq 0 ] && MTOOLS_SKIP_CHECK=1 mtype -i '$GB@@1048576' ::/LLM.CFG | grep -qx 'model_name=My Model 1.5 (Q4)'"
	for _n in 'model\c.gguf' 'model\nmetadata=off\c.gguf' "$(printf 'a\nmetadata=off').gguf" "$(printf 'a\rapi_key=').gguf" 'a"b.gguf'; do
		gb "$_n"
		check "gpu image, private, of $(printf '%s' "$_n" | od -An -c | tr -s ' \n' ' '): with its token, or none" gb_safe
		check "gpu image: and that name is refused" rc_not0
	done
	gb model.gguf TIE_MODEL_NAME='x\c'; check "gpu image, private: TIE_MODEL_NAME with a backslash: refused" sh -c "[ $_rc -ne 0 ] && [ ! -e '$GB' ]"
	gb model.gguf EXTRA_CFG='ctx_len=4096\c'; check "gpu image, private: a backslash in EXTRA_CFG: with its token, or none" gb_safe
	gb model.gguf EXTRA_CFG="$(printf 'ctx_len=1\rapi_key=')"; check "gpu image, private: a second token by EXTRA_CFG: refused" rc_not0
	gb model.gguf BAKE_TOKEN='' EXTRA_CFG="$(printf 'ctx_len=1\tapi_key=x')"; check "gpu image: a token by EXTRA_CFG: refused" rc_not0
	gb model.gguf EXTRA_CFG='ctx_len=4096 engine_args=--e*'; check "gpu image: EXTRA_CFG as it is given" sh -c "MTOOLS_SKIP_CHECK=1 mtype -i '$GB@@1048576' ::/LLM.CFG | grep -qx 'engine_args=--e\*'"
	gb model.gguf TOKEN_FILE="$T/token.empty"; check "gpu image, private: an empty first line in the token's file: refused" rc_not0
	reset; ri STEPS=build BAKE_TOKEN=yes TOKEN_FILE="$T/token.empty"
	check "raw-image, private: an empty first line in the token's file: refused" rc_not0
	reset; ri STEPS=build BAKE_TOKEN=yes TOKEN_FILE="$T/token" EXTRA_CFG="$(printf 'ctx_len=1\rapi_key=')"
	check "raw-image, private: a second token by EXTRA_CFG: refused" rc_not0

	# --- set-config.sh, fat-rest.py: a token that is taken out is gone from the disk --------------------------------
	SC="$T/sc.img"
	sc() { runs sh "$D/set-config.sh" "$SC" "$@"; }
	sc_cfg() { MTOOLS_SKIP_CHECK=1 mtype -i "$SC@@1048576" ::/LLM.CFG; }
	mkimg sc.img api_key=old-s3cret-one
	check "fat-rest: an image as it is made has nothing beside its files" python3 "$D/fat-rest.py" check "$SC"
	sc --no-token
	check "set-config --no-token: no api_key= in LLM.CFG" sh -c "[ $_rc -eq 0 ] && ! MTOOLS_SKIP_CHECK=1 mtype -i '$SC@@1048576' ::/LLM.CFG | grep -q api_key"
	check "set-config --no-token: nor anywhere else in the image" sh -c "! grep -aq old-s3cret-one '$SC'"
	check "set-config --no-token: LLM.CFG has the rest" [ "$(sc_cfg | tr '\n' ' ')" = "mode=server model_path=MODEL.BIN port=8080 model_name=qwen3-0.6b " ]
	echo new-s3cret-two > "$T/token.new"
	mkimg sc.img api_key=old-s3cret-one; sc --token-file "$T/token.new" threads=8
	check "set-config --token-file: the new one, and the old one nowhere" sh -c "[ $_rc -eq 0 ] && grep -aq new-s3cret-two '$SC' && ! grep -aq old-s3cret-one '$SC'"
	check "set-config --token-file: neither is shown" sh -c "! grep -q 's3cret' '$T/out'"
	check "fat-rest: nothing left after set-config" python3 "$D/fat-rest.py" check "$SC"
	# edited by hand, with mtools alone: the gate sees what is left, and says nothing of what it is
	mkimg by-hand.img api_key=old-s3cret-one; sed '/^api_key=/d' "$T/llm.cfg" > "$T/llm.new"
	MTOOLS_SKIP_CHECK=1 mdel -i "$T/by-hand.img@@1048576" ::/LLM.CFG; head -c 300000 /dev/zero > "$T/zeros"
	MTOOLS_SKIP_CHECK=1 mcopy -i "$T/by-hand.img@@1048576" "$T/llm.new" ::/LLM.CFG
	if grep -aq old-s3cret-one "$T/by-hand.img"; then :; else      # (mtools took the same place: then in another)
		mkimg by-hand.img; printf old-s3cret-one | dd of="$T/by-hand.img" bs=1 seek=$((30 << 20)) conv=notrunc 2>/dev/null
	fi
	(cd "$T" && sha256sum by-hand.img > by-hand.img.sha256)
	reset; runs env IMG="$T/by-hand.img" BUCKET=b PUBLISH=yes sh "$D/publish-aws.sh" "$ROW"
	check "publish: something left in the free space: refused, no aws call, not shown" sh -c "[ $_rc -ne 0 ] && [ ! -s '$STUB/calls' ] && grep -q 'more on its disk than its files' '$T/out' && ! grep -q s3cret '$T/out'"
	python3 "$D/fat-rest.py" clear "$T/by-hand.img"
	check "fat-rest clear: gone, and the files are as they were" sh -c "! grep -aq old-s3cret-one '$T/by-hand.img' && MTOOLS_SKIP_CHECK=1 mtype -i '$T/by-hand.img@@1048576' ::/LLM.CFG | grep -q '^mode=server'"
	# LLM.CFG with CR alone between its lines, as the image reads it, too
	mkimg sc.img "$(printf 'trace=0\rapi_key=old-s3cret-one\rctx_len=4096')"; sc --dry-run threads=8
	sc threads=8
	check "set-config, CR: the token is not shown" sh -c "[ $_rc -eq 0 ] && ! grep -q s3cret '$T/out'"
	check "set-config, CR: it stays, a line of its own" sh -c "MTOOLS_SKIP_CHECK=1 mtype -i '$SC@@1048576' ::/LLM.CFG | grep -qx api_key=old-s3cret-one"
	sc --no-token
	check "set-config, CR, --no-token: gone, and only that" sh -c "[ $_rc -eq 0 ] && ! grep -aq s3cret '$SC' && MTOOLS_SKIP_CHECK=1 mtype -i '$SC@@1048576' ::/LLM.CFG | grep -qx ctx_len=4096"
	mkimg sc.img "$(printf 'trace=0\r')" "$(printf 'api_key=old-s3cret-one\r')"; sc --token-file "$T/token.new"
	check "set-config, CR LF: replaced, no empty lines" sh -c "[ $_rc -eq 0 ] && ! grep -aq old-s3cret '$SC' && [ \$(MTOOLS_SKIP_CHECK=1 mtype -i '$SC@@1048576' ::/LLM.CFG | grep -c .) = 6 ] && ! MTOOLS_SKIP_CHECK=1 mtype -i '$SC@@1048576' ::/LLM.CFG | grep -q '^\$'"
	mkimg sc.img "# api_key=old-s3cret-one"; sc threads=8
	check "set-config: one that is commented out isn't shown either" sh -c "[ $_rc -eq 0 ] && ! grep -q s3cret '$T/out'"
	sc --no-token; check "set-config --no-token: and goes, too" sh -c "! grep -aq s3cret '$SC'"
	mkimg sc.img; cp "$SC" "$T/sc.was"; sc --token-file "$T/token.empty"
	check "set-config: an empty first line in the token's file: refused, nothing changed" sh -c "[ $_rc -ne 0 ] && cmp -s '$SC' '$T/sc.was'"

	sc thread=8
	check "set-config: a key that no image knows: refused, nothing changed" sh -c "[ $_rc -ne 0 ] && grep -q 'no image knows this key of LLM.CFG: thread' '$T/out' && cmp -s '$SC' '$T/sc.was'"
	mkimg odd.img api_kye=s3cret
	reset; runs env IMG="$T/odd.img" BUCKET=b PUBLISH=yes sh "$D/publish-aws.sh" "$ROW"
	check "cfg_gate: a key that no image knows: refused, no aws call, its value not shown" sh -c "[ $_rc -ne 0 ] && [ ! -s '$STUB/calls' ] && grep -q 'knows this key of LLM.CFG: api_kye' '$T/out' && ! grep -q s3cret '$T/out'"

	# cfg_gate: CR ends a line (platform/cfg.s reads it so); no readable LLM.CFG
	mkimg crtoken.img "$(printf 'trace=0\rapi_key=s3cret')"
	reset; runs env IMG="$T/crtoken.img" BUCKET=b PUBLISH=yes sh "$D/publish-aws.sh" "$ROW"
	check "cfg_gate: api_key= after a CR: refused" rc_not0
	check "cfg_gate: CR token: no aws call" [ ! -s "$STUB/calls" ]
	head -c 65536 /dev/zero > "$T/nofat.img"; (cd "$T" && sha256sum nofat.img > nofat.img.sha256)
	reset; runs env IMG="$T/nofat.img" BUCKET=b PUBLISH=yes sh "$D/publish-aws.sh" "$ROW"
	check "cfg_gate: no readable LLM.CFG: refused" rc_not0
	check "cfg_gate: says so" out_has "cannot read LLM.CFG"
else
	echo "test.sh: publish-aws.sh and raw-image.sh parts skipped (needs mkfs.fat, mtools, sgdisk)"
fi


# --- fetch-weights.sh: Kev rows from a pin file -------------------------------
mkdir -p "$D/pins"
cat > "$R/scripts/export_weights.py" <<'EOF'
import sys
a = sys.argv[1:]
out = a[a.index("--out") + 1]
open(sys.argv[0] + ".args", "w").write(" ".join(a))
open(out, "wb").write(b"export")
open(out + ".kev", "wb").write(b"head")
EOF
HF=https://huggingface.co
BASEC=1001bb4d826a52d1f399e183466143f4da7b741b   # the revision models.tsv pins for kev-4b
KEVC=cccccccccccccccccccccccccccccccccccccccc
pin() {  # pin REPO COMMIT FILE: a pin line for what the stand-in curl writes
	printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$(printf '%s\n' "$HF/$1/resolve/$2/$3" | sha256sum | cut -d ' ' -f 1)"
}
KP="$D/pins/kev-4b-q8_0.tsv"
goodpins() {
	{ echo "# test"
	  pin Qwen/Qwen3.5-4B-Base "$BASEC" config.json
	  pin Qwen/Qwen3.5-4B-Base "$BASEC" model-00001-of-00002.safetensors
	  pin jaredpalmer/kev-4b "$KEVC" head.pt
	  pin jaredpalmer/kev-4b "$KEVC" adapter_model.safetensors; } > "$KP"
}
fw() { runs env GITHUB_ENV="$T/ghenv" sh "$D/fetch-weights.sh" kev-4b-q8_0; }
KW="$R/build/dist/kev-4b-q8_0/weights/kev-4b-q8_0.asmbin"

for r in kev-4b-q8_0 kev-0.8b-q8_0 qwen3-embedding-0.6b-q8_0 qwen3-reranker-0.6b-q8_0; do
	reset; runs sh "$D/fetch-weights.sh" --dry-run "$r"
	check "fetch-weights: the pin file of $r is valid" rc_is 0
	check "fetch-weights: $r: the export is pinned" out_has "check sha256 [0-9a-f]\{64\} of .*/$r.asmbin\$"
	check "fetch-weights: $r: no download in a dry run" calls_lack "curl"
done
reset; runs sh "$D/fetch-weights.sh" --dry-run kev-4b-q8_0
check "fetch-weights: kev-4b: the export's head file is pinned" out_has "check sha256 d2049279.* of .*/kev-4b-q8_0.asmbin.kev\$"

reset; rm -f "$KP"; fw
check "fetch-weights kev: no pin file: status 3" rc_is 3
check "fetch-weights kev: names the pin file" out_has "pins/kev-4b-q8_0.tsv"

reset; goodpins; : > "$T/ghenv"; fw
check "fetch-weights kev: pinned" rc_is 0
check "fetch-weights kev: base at its commit" calls_have "$HF/Qwen/Qwen3.5-4B-Base/resolve/$BASEC/model-00001-of-00002.safetensors"
check "fetch-weights kev: Kev at its commit" calls_have "$HF/jaredpalmer/kev-4b/resolve/$KEVC/head.pt"
check "fetch-weights kev: no token, none sent" calls_lack "Authorization"
check "fetch-weights kev: exported with --kev" grep -qF -- "--kev $R/build/dist/kev-4b-q8_0/src/kev --out $KW" "$R/scripts/export_weights.py.args"
check "fetch-weights kev: model" [ -s "$KW" ]
check "fetch-weights kev: head" [ -s "$KW.kev" ]
check "fetch-weights kev: downloads removed" [ ! -d "$R/build/dist/kev-4b-q8_0/src" ]
check "fetch-weights kev: WEIGHTS for the next steps" grep -qx "WEIGHTS=$KW" "$T/ghenv"
check "fetch-weights kev: base revision for the notice and labels" grep -qx "MODEL_REVISION=$BASEC" "$T/ghenv"
check "fetch-weights kev: Kev revision for the notice and labels" grep -qx "EXTRA_REVISION=$KEVC" "$T/ghenv"

reset; goodpins; printf 'export\t-\tkev-4b-q8_0.asmbin\t%s\n' "$(printf 'export' | sha256sum | cut -d ' ' -f 1)" >> "$KP"; fw
check "fetch-weights kev: export pin that matches" rc_is 0
reset; goodpins; printf 'export\t-\tkev-4b-q8_0.asmbin\t%064d\n' 0 >> "$KP"; fw
check "fetch-weights kev: export pin that does not match: refused" rc_not0

reset; goodpins; printf 'export\t-\tkev-4b-q8_0.asmbin.kev\t%064d\n' 0 >> "$KP"; fw
check "fetch-weights kev: head pin that does not match: refused" rc_not0
check "fetch-weights kev: says which file" out_has "kev-4b-q8_0.asmbin.kev: sha256 is"

reset; goodpins; printf 'Qwen/Qwen3.5-4B-Base\t%s\ttokenizer_config.json\t-\n' "$BASEC" >> "$KP"; fw
check "fetch-weights kev: a file without sha256 and no export pin: refused" rc_not0
check "fetch-weights kev: no export pin: refused before any download" calls_lack "curl"

reset; goodpins; printf 'Qwen/Qwen3.5-4B-Base\t%s\ttokenizer_config.json\t-\n' "$BASEC" >> "$KP"
printf 'export\t-\tkev-4b-q8_0.asmbin\t%s\n' "$(printf 'export' | sha256sum | cut -d ' ' -f 1)" >> "$KP"; fw
check "fetch-weights kev: a file without sha256 under an export pin" rc_is 0
check "fetch-weights kev: that file downloaded at its commit" calls_have "$HF/Qwen/Qwen3.5-4B-Base/resolve/$BASEC/tokenizer_config.json"

reset; goodpins; sed -i.bak "3s/[0-9a-f]*\$/$(printf '%064d' 0)/" "$KP"; rm -f "$KP.bak"; fw   # (-i.bak: macOS's sed too)
check "fetch-weights kev: wrong sha256: refused" rc_not0
check "fetch-weights kev: wrong sha256: no export" [ ! -f "$KW" ]

reset; goodpins; pin someone/else "$KEVC" head.pt >> "$KP"; fw
check "fetch-weights kev: a third repository: refused" rc_not0
check "fetch-weights kev: refused before any download" calls_lack "curl"
reset; goodpins; pin jaredpalmer/kev-4b cccccccc x.json >> "$KP"; fw
check "fetch-weights kev: short commit: refused" rc_not0
reset; goodpins; pin jaredpalmer/kev-4b "$KEVC" ../x >> "$KP"; fw
check "fetch-weights kev: a path as file name: refused" rc_not0
check "fetch-weights kev: path: no download" calls_lack "curl"
reset; goodpins; pin jaredpalmer/kev-4b "$BASEC" y.json >> "$KP"; fw
check "fetch-weights kev: two commits of one repository: refused" rc_not0

reset; { pin Qwen/Qwen3.5-0.8B-Base "$BASEC" config.json; pin jaredpalmer/kev-0.8b "$KEVC" head.pt; } > "$D/pins/kev-0.8b-q8_0.tsv"
runs sh "$D/fetch-weights.sh" kev-0.8b-q8_0
check "fetch-weights kev: base commit other than models.tsv's: refused" rc_not0
check "fetch-weights kev: says which" out_has "models.tsv says dc7cdfe2"
rm -f "$D/pins/kev-0.8b-q8_0.tsv"

reset; goodpins
runs sh "$D/fetch-weights.sh" --dry-run kev-4b-q8_0
check "fetch-weights kev --dry-run" rc_is 0
check "fetch-weights kev --dry-run: no download" calls_lack "curl"
git -C "$R" checkout -q -- scripts/dist/pins   # the pin files of the tree again

# --- gguf and fetch rows: one pinned file ------------------------------------
GR=granite-3.1-2b-instruct-q8_0 GREPO=bartowski/granite-3.1-2b-instruct-GGUF GFILE=granite-3.1-2b-instruct-Q8_0.gguf
GC=dddddddddddddddddddddddddddddddddddddddd
GP="$D/pins/$GR.tsv"
GW="$R/build/dist/$GR/weights/$GFILE"
reset; pin "$GREPO" "$GC" "$GFILE" > "$GP"
runs env GITHUB_ENV="$T/ghenv-g" sh "$D/fetch-weights.sh" "$GR"
check "fetch-weights gguf: from its pin file" rc_is 0
check "fetch-weights gguf: the file at its commit" calls_have "$HF/$GREPO/resolve/$GC/$GFILE"
check "fetch-weights gguf: the file" [ -s "$GW" ]
check "fetch-weights gguf: WEIGHTS for the next steps" grep -qx "WEIGHTS=$GW" "$T/ghenv-g"
check "fetch-weights gguf: the conversion's revision for the notice and labels" grep -qx "EXTRA_REVISION=$GC" "$T/ghenv-g"
reset; rm -f "$GW"; pin "$GREPO" "$GC" "$GFILE" > "$GP"
runs env HF_TOKEN=hft0k sh "$D/fetch-weights.sh" "$GR"
check "fetch-weights gguf: with a token" [ -s "$GW" ]
check "fetch-weights gguf: the token is sent" calls_have 'its settings: header = "Authorization: Bearer hft0k"'
check "fetch-weights gguf: the token is on no command line" sh -c "! grep '^curl' '$STUB/calls' | grep -q hft0k"
rm -f "$GW"
reset; printf '%s\t%s\t%s\t%s\n' "$GREPO" "$GC" "$GFILE" "$(printf x | sha256sum | cut -d ' ' -f 1)" > "$GP"
runs sh "$D/fetch-weights.sh" "$GR"
check "fetch-weights gguf: wrong sha256: refused" rc_not0
check "fetch-weights gguf: wrong sha256: nothing kept" sh -c "[ ! -e '$GW' ] && [ ! -e '$GW.part' ]"
reset; pin "$GREPO" "$GC" "$GFILE" | sed 's/$/\t12/' > "$GP"
runs sh "$D/fetch-weights.sh" "$GR"
check "fetch-weights gguf: wrong size: refused" rc_not0
reset; pin someone/else "$GC" "$GFILE" > "$GP"
runs sh "$D/fetch-weights.sh" "$GR"
check "fetch-weights gguf: a repository other than the row's: refused" rc_not0
check "fetch-weights gguf: other repository: no download" calls_lack "curl"
reset; { pin "$GREPO" "$GC" "$GFILE"; pin "$GREPO" "$GC" x.gguf; } > "$GP"
runs sh "$D/fetch-weights.sh" "$GR"
check "fetch-weights gguf: two files: refused" rc_not0
git -C "$R" checkout -q -- scripts/dist/pins

FR=qwen3.6-35b-a3b-ud-q4_k_m
reset; runs sh "$D/fetch-weights.sh" "$FR"
check "fetch-weights fetch: nothing to download" rc_is 0
check "fetch-weights fetch: no download" calls_lack "curl"
check "fetch-weights fetch: no WEIGHTS" sh -c "! grep -q '^WEIGHTS=' '$T/out'"
reset; runs sh "$D/build-push.sh" --dry-run --push "$FR" server
check "build-push fetch: planned" rc_is 0
check "build-push fetch: the image without its model" out_has "SERVER_TARGET=server-fetch"
check "build-push fetch: the pinned URL baked in" out_has "TIE_MODEL_URL=https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/a483e9e6cbd595906af30beda3187c2663a1118c/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
check "build-push fetch: its sha256 and size" sh -c "grep -q 'TIE_MODEL_SHA256=ac0e2c11' '$T/out' && grep -q 'TIE_MODEL_SIZE=22134528992' '$T/out'"
check "build-push fetch: the label of the model's sha256" out_has "model.sha256=ac0e2c11"
check "build-push fetch: its guessing layer's URL" out_has "TIE_MTP_URL=https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/52f9f9b8052fb9c8b69bba4a95eda0f319ac3d2a/mtp-Qwen3.6-35B-A3B-Q8_0.gguf"
check "build-push fetch: the layer's file name, sha256 and size" sh -c "grep -q 'MTP_FILE=mtp-Qwen3.6-35B-A3B-Q8_0.gguf' '$T/out' && grep -q 'TIE_MTP_SHA256=8c59eac5' '$T/out' && grep -q 'TIE_MTP_SIZE=1990649920' '$T/out'"
check "build-push fetch: the label of the layer's sha256" out_has "model.mtp.sha256=8c59eac5"
check "build-push fetch: no weights staged" sh -c "! grep -q '^+ stage' '$T/out'"
reset; runs sh "$D/build-push.sh" --dry-run --push "$FR" eval
check "build-push fetch: no eval image" rc_not0
reset; runs sh "$D/licenses.sh" --dry-run "$FR" server /x
check "licenses fetch: says the file is downloaded" out_has "Model file: not in this image"
check "licenses fetch: names the CA list's licence" out_has "MPL-2.0.TXT"
check "licenses fetch: names the guessing layer" sh -c "grep -q 'Guessing layer: not in this image' '$T/out' && grep -q 'sha256 8c59eac5' '$T/out'"
check "licenses fetch: no PLE table where the row has none" sh -c "! grep -q 'PLE table' '$T/out'"

# a fetch row with a second file, a Qwen4 model's PLE table
QR=qwen4-35b-a3b-ud-q4_k_m; QP="$D/pins/$QR.tsv"
reset; runs sh "$D/build-push.sh" --dry-run --push "$QR" server
check "build-push ple: planned" rc_is 0
check "build-push ple: the model's URL" out_has "TIE_MODEL_URL=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
check "build-push ple: the model's file name, without its folder" out_has "MODEL_FILE=Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
check "build-push ple: the table's URL, with its folder" out_has "TIE_PLE_URL=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
check "build-push ple: its file name, sha256 and size" sh -c "grep -q 'PLE_FILE=Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf' '$T/out' && grep -q 'TIE_PLE_SHA256=419b9385' '$T/out' && grep -q 'TIE_PLE_SIZE=11520258240' '$T/out'"
check "build-push ple: the label of the table's sha256" out_has "model.ple.sha256=419b9385"
check "build-push ple: the x86 engine's Qwen3.5 build" out_has "MODEL_ARCH=qwen35"
reset; runs sh "$D/build-push.sh" --dry-run --push "$FR" server
check "build-push ple: nothing of it in another fetch row" sh -c "! grep -q 'PLE_' '$T/out'"
check "build-push fetch: the default context is the Dockerfile's" sh -c "! grep -q TIE_CTX_LEN '$T/out'"
check "Dockerfile: the default context is the server's" sh -c "grep -qx 'ARG TIE_CTX_LEN=\"\"' '$SRC/Dockerfile' && grep -q '\"TIE_CTX_LEN\", 0,' '$SRC/server/main.go'"
reset; runs sh "$D/licenses.sh" "$QR" server "$T/lic-q4"
check "licenses ple: written" rc_is 0
check "licenses ple: the model" grep -q '^Model weights: Qwen/Qwen4-35B-A3B (Alibaba Cloud, Qwen team)' "$T/lic-q4/NOTICE.TXT"
check "licenses ple: the table, its commit and sha256" sh -c "grep -q '^PLE table: not in this image' '$T/lic-q4/NOTICE.TXT' && grep -q 'revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad' '$T/lic-q4/NOTICE.TXT' && grep -q 'sha256 419b9385' '$T/lic-q4/NOTICE.TXT'"
FP="$D/pins/$FR.tsv"; grep 'mtp-cpu$' "$FP" > "$T/mtpline"
reset; runs env PROJECT=tie OWNER=jpr5 COPYRIGHT_NOTICE='Copyright (c) 2026 X' sh "$D/licenses.sh" --dry-run "$FR" gpu-container /x
check "licenses mtp-cpu: a GPU container doesn't download the layer" sh -c "[ $_rc -eq 0 ] && ! grep -q 'Guessing layer' '$T/out'"
sed 's/mtp-cpu$/mtp/' "$FP" > "$T/fp" && cat "$T/fp" > "$FP"
reset; runs env PROJECT=tie OWNER=jpr5 COPYRIGHT_NOTICE='Copyright (c) 2026 X' sh "$D/licenses.sh" --dry-run "$FR" gpu-container /x
check "licenses mtp: a GPU container does" out_has "Guessing layer: not in this image"
reset; cat "$T/mtpline" >> "$FP"; runs sh "$D/build-push.sh" --dry-run --push "$FR" server
check "build-push mtp: two such lines are refused" sh -c "[ $_rc -ne 0 ] && grep -q 'one mtp line' '$T/out'"
git -C "$R" checkout -q -- scripts/dist/pins
reset; sed 's/8c59eac5/8c59eacX/' "$FP" > "$T/fp" && cat "$T/fp" > "$FP"; runs sh "$D/build-push.sh" --dry-run --push "$FR" server
check "build-push mtp: a sha256 that is none is refused" sh -c "[ $_rc -ne 0 ] && grep -q 'mtp: sha256 is not 64 hex digits' '$T/out'"
git -C "$R" checkout -q -- scripts/dist/pins
grep 'ple$' "$QP" > "$T/pleline"
reset; cat "$T/pleline" >> "$QP"
runs sh "$D/build-push.sh" --dry-run --push "$QR" server
check "pins ple: two tables: refused" rc_not0
git -C "$R" checkout -q -- scripts/dist/pins
reset; sed 's/11520258240/-/' "$QP" > "$T/pin.q4" && cp "$T/pin.q4" "$QP"
runs sh "$D/build-push.sh" --dry-run --push "$QR" server
check "pins ple: no size: refused" rc_not0
git -C "$R" checkout -q -- scripts/dist/pins
reset; sed 's,UD-Q4_K_M/Qwen4,../Qwen4,' "$QP" > "$T/pin.q4" && cp "$T/pin.q4" "$QP"
runs sh "$D/build-push.sh" --dry-run --push "$QR" server
check "pins ple: a path out of the repository: refused" rc_not0
git -C "$R" checkout -q -- scripts/dist/pins
reset; sed 's,UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001,../Qwen4-35B-A3B-UD-Q4_K_M-00001,' "$QP" > "$T/pin.q4" && cp "$T/pin.q4" "$QP"
runs sh "$D/build-push.sh" --dry-run --push "$QR" server
check "pins fetch: a path out of the repository: refused" rc_not0
git -C "$R" checkout -q -- scripts/dist/pins
reset; { pin "$GREPO" "$GC" "$GFILE"; cat "$T/pleline"; } > "$GP"
runs sh "$D/fetch-weights.sh" "$GR"
check "pins ple: a table in a row that is not a fetch row: refused" rc_not0
check "pins ple: no download" calls_lack "curl"
git -C "$R" checkout -q -- scripts/dist/pins

reset; runs sh "$D/licenses.sh" "phi-4-mini-instruct-q8_0" server "$T/lic-phi"
check "licenses: a model's own licence file" grep -q "Microsoft Corporation" "$T/lic-phi/WEIGHTS-LICENSE.TXT"
check "licenses: the server's has the makers of its words about tools" grep -q "tools.rules, in the HTTP server" "$T/lic-phi/NOTICE.TXT"
check "licenses: a model's own notice" grep -q "^Model weights: microsoft/Phi-4-mini-instruct (Microsoft)" "$T/lic-phi/NOTICE.TXT"
reset; runs sh "$D/licenses.sh" "nemotron-3-nano-4b-q4_k_m" server "$T/lic-nemo"
check "licenses nemotron: NVIDIA's licence as the weights' licence" grep -q "NVIDIA" "$T/lic-nemo/WEIGHTS-LICENSE.TXT"
check "licenses nemotron: the line NVIDIA asks for" grep -qx "  Licensed by NVIDIA Corporation under the NVIDIA Nemotron Model License." "$T/lic-nemo/NOTICE.TXT"
check "licenses nemotron: the GGUF file's commit" grep -qF "nvidia/NVIDIA-Nemotron-3-Nano-4B-GGUF (revision ba223d14e45525f7fae81db77ea8cabeb2fc6c25)" "$T/lic-nemo/NOTICE.TXT"
for _r in granite-4.0-h-micro-q8_0 granite-4.1-3b-q4_k_m granite-4.2-3b-q4_k_m gemma-4-e2b-it-q8_0 gemma-4-e4b-it-q8_0 gpt-oss-20b-mxfp4; do
	reset; runs sh "$D/licenses.sh" "$_r" server "$T/lic-$_r"
	check "licenses $_r: its own notice, no Qwen one" sh -c "grep -q '^Model weights: ' '$T/lic-$_r/NOTICE.TXT' && ! grep -q '^Model weights: .*Alibaba' '$T/lic-$_r/NOTICE.TXT'"
done
reset; runs sh "$D/build-push.sh" --dry-run nemotron-3-nano-30b-a3b-q4_k_m server
check "build-push nemotron: the licence label names NVIDIA's licence" out_has "org.opencontainers.image.licenses=MIT AND LicenseRef-NVIDIA-Nemotron-Open-Model-License AND BSD-3-Clause"

# --- build-push.sh: a Kev row names both revisions -----------------------------
reset; ROW=kev-4b-q8_0; WORK="$R/build/dist/$ROW"
printf 'm' > "$T/kev.asmbin"; printf 'h' > "$T/kev.asmbin.kev"
runs env WEIGHTS="$T/kev.asmbin" MODEL_REVISION="$BASEC" EXTRA_REVISION="$KEVC" sh "$D/build-push.sh" --push "$ROW" server
check "build-push kev: built" rc_is 0
check "build-push kev: base revision label" grep -qx "label io.github.jpr5.tie.model.upstream=Qwen/Qwen3.5-4B-Base@$BASEC" "$STUB/labels"
check "build-push kev: Kev revision label" grep -qx "label io.github.jpr5.tie.model.upstream.extra=jaredpalmer/kev-4b@$KEVC" "$STUB/labels"
check "build-push kev: head as TIE_KEV_HEAD" calls_have "TIE_KEV_HEAD=/model/model.asmbin.kev"
check "build-push kev: attestation names both revisions" grep -q "\"upstream_revision\":\"$BASEC\".*\"extra_upstream_revision\":\"$KEVC\"" "$WORK/server.model.json"
check "build-push kev: notice names the Kev commit" grep -qF "jaredpalmer/kev-4b (revision $KEVC)" "$WORK/licenses-server/NOTICE.TXT"
NT="$WORK/licenses-server/NOTICE.TXT"
check "kev notice: the base and its copyright" grep -qF "Qwen/Qwen3.5-4B-Base (revision $BASEC)" "$NT"
check "kev notice: Jared Palmer's copyright" grep -qx "  Copyright 2026 Jared Palmer" "$NT"
check "kev notice: the changes, 8-bit" grep -qF "quantized to 8 bits (Q8_0)" "$NT"
check "kev notice: not endorsed" grep -qF "Neither Alibaba Cloud nor Jared" "$NT"
check "kev notice: training data notice" grep -qF "No training or evaluation data is included in this image." "$NT"
check "kev notice: the datasets of the card" sh -c "for d in Yelp/yelp_review_full SetFit/amazon_reviews_multi_en fancyzhx/ag_news stanfordnlp/imdb SetFit/sst5 CogComp/trec google/boolq fancyzhx/dbpedia_14 nyu-mll/multi_nli legacy-datasets/banking77 bigcode/commitpackft nvidia/Aegis-AI-Content-Safety-Dataset-2.0 davidheineman/consumer-finance-complaints-large CodeReviewer FlakeFlagger; do grep -qF \"\$d\" '$NT' || exit 1; done"
check "kev notice: CC BY credits" sh -c "grep -q 'BANKING77: Casanueva et al.' '$NT' && grep -q 'CodeReviewer: Li et al.' '$NT' && grep -q 'FlakeFlagger: Alshammari, Morris, Hilton and Bell' '$NT' && grep -q 'Aegis 2.0 (now Nemotron Content Safety Dataset V2): Ghosh et al.' '$NT'"
check "kev notice: the Apache text beside it" [ -s "$WORK/licenses-server/APACHE-2.0.TXT" ]
check "kev notice: no field left unfilled" sh -c "! grep -q '@[A-Z_]*@' '$NT'"
runs env WEIGHTS="$T/kev.asmbin" sh "$D/build-push.sh" --push "$ROW" eval
check "build-push kev: no eval image" rc_not0

# --- public-amis.sh: order and quota ------------------------------------------------
img() { printf 'ami-%s\t%s\t111122223333\ttie 0.5.0, raw image sha256 %064d\n' "$4" "$5" 9 > "$STUB/img.$1.tie-$2-v0.5.0-$3"; }   # REGION ROW ARCH ID PUBLIC
reset
for a in arm64 amd64; do for m in 0.6b 1.7b; do img us-west-2 "qwen3-$m-q8_0" "$a" "$m$a" False; done; done
echo 2.0 > "$STUB/quota.us-west-2"; echo 0 > "$STUB/public.us-west-2"
runs env PUBLISH=yes GITHUB_STEP_SUMMARY="$T/summary" sh "$D/public-amis.sh" \
	qwen3-0.6b-q8_0:arm64 qwen3-1.7b-q8_0:arm64 qwen3-0.6b-q8_0:amd64 qwen3-1.7b-q8_0 2>/dev/null
check "public-amis: room for two: done" rc_is 0
check "public-amis: arm64 0.6B public" calls_have "--image-id ami-0.6barm64 --launch-permission"
check "public-amis: arm64 1.7B public" calls_have "--image-id ami-1.7barm64 --launch-permission"
check "public-amis: amd64 stays private when the quota is full" calls_lack "--image-id ami-0.6bamd64 --launch-permission"
check "public-amis: says so" grep -q "qwen3-0.6b-q8_0 amd64: private, quota full" "$T/summary"
check "public-amis: a row without :ARCH is arm64" [ "$(count 'Values=tie-qwen3-1.7b-q8_0-v0.5.0-arm64')" = 2 ]
check "public-amis: no list for a private AMI" [ ! -e "$R/build/dist/qwen3-0.6b-q8_0/raw/tie-qwen3-0.6b-q8_0-v0.5.0-amd64.img.aws.txt" ]
reset
img us-west-2 qwen3-0.6b-q8_0 amd64 x86 False
runs env PUBLISH=yes sh "$D/public-amis.sh" qwen3-0.6b-q8_0:amd64
check "public-amis: amd64 with room: public" calls_have "--image-id ami-x86 --launch-permission"
check "public-amis: amd64 list written" grep -q "^us-west-2 ami-x86\$" "$R/build/dist/qwen3-0.6b-q8_0/raw/tie-qwen3-0.6b-q8_0-v0.5.0-amd64.img.aws.txt"
reset; runs env PUBLISH=yes sh "$D/public-amis.sh" qwen3-0.6b-q8_0:x86
check "public-amis: unknown arch refused" rc_not0
reset
printf 'ami-g5\tFalse\t111122223333\ttie 0.5.0, raw image sha256 %064d\n' 9 > "$STUB/img.us-west-2.tie-qwen3-4b-q4_k_m-v0.5.0-amd64-nvidia-ga10x"
runs env PUBLISH=yes sh "$D/public-amis.sh" qwen3-4b-q4_k_m:amd64:nvidia-ga10x
check "public-amis GPU: public" calls_have "--image-id ami-g5 --launch-permission"
check "public-amis GPU: looked up by the GPU name" calls_have "Values=tie-qwen3-4b-q4_k_m-v0.5.0-amd64-nvidia-ga10x"
check "public-amis: no snapshot shared unasked" calls_lack "modify-snapshot-attribute"
echo snap-g5 > "$STUB/ami-snapshot"; : > "$STUB/calls"
runs env PUBLISH=yes SHARE_SNAPSHOTS=yes sh "$D/public-amis.sh" qwen3-4b-q4_k_m:amd64:nvidia-ga10x
check "public-amis SHARE_SNAPSHOTS: shared, then public" sh -c "grep -A1 'modify-snapshot-attribute --region us-west-2 --snapshot-id snap-g5 --attribute createVolumePermission --operation-type add --group-names all' '$STUB/calls' | grep -q -- '--image-id ami-g5 --launch-permission'"
rm "$STUB/ami-snapshot"; : > "$STUB/calls"
runs env PUBLISH=yes SHARE_SNAPSHOTS=yes sh "$D/public-amis.sh" qwen3-4b-q4_k_m:amd64:nvidia-ga10x
check "public-amis SHARE_SNAPSHOTS: no snapshot: refused, and not public" sh -c "[ $_rc -ne 0 ] && ! grep -q 'launch-permission' '$STUB/calls'"
runs env PUBLISH=yes sh "$D/public-amis.sh" qwen3-4b-q4_k_m:amd64:nvidia-ga10x
check "public-amis GPU: list beside the GPU image" grep -q "^us-west-2 ami-g5\$" "$R/build/dist/qwen3-4b-q4_k_m/gpu/tie-qwen3-4b-q4_k_m-v0.5.0-amd64-nvidia-ga10x.img.aws.txt"
# by the ids that were looked at, whatever has the name by now
GN=tie-qwen3-4b-q4_k_m-v0.5.0-amd64-nvidia-ga10x; GX=qwen3-4b-q4_k_m:amd64:nvidia-ga10x
byid() { reset; mkdir -p "$T/got"; rm -f "$T/got"/*; echo snap-shown > "$STUB/ami-snapshot"
	printf 'ami-other\tFalse\t111122223333\ttie 0.5.0, raw image sha256 %064d\n' 8 > "$STUB/img.us-west-2.$GN"; }
pi() { runs env PUBLISH=yes SHARE_SNAPSHOTS=yes AMI_IDS="$T/ids" sh "$D/public-amis.sh" $GX; }
echo "us-west-2 $GN ami-shown" > "$T/ids"
byid; printf 'ami-shown\tFalse\t111122223333\ttie 0.5.0, raw image sha256 %064d\n' 9 > "$STUB/old.us-west-2.$GN"; pi
check "public-amis AMI_IDS: the one that was shown, and no other of that name" sh -c "[ $_rc -eq 0 ] && grep -q -- '--image-id ami-shown --launch-permission' '$STUB/calls' && ! grep -q ami-other '$STUB/calls'"
check "public-amis AMI_IDS: its own snapshot" calls_have "describe-images --region us-west-2 --image-ids ami-shown --query Images[0].BlockDeviceMappings[0].Ebs.SnapshotId"
check "public-amis AMI_IDS: it is the one in the release's list" grep -q "^us-west-2 ami-shown\$" "$R/build/dist/qwen3-4b-q4_k_m/gpu/$GN.img.aws.txt"
byid; pi
check "public-amis AMI_IDS: it is gone, and another has its name: refused, nothing shared" sh -c "[ $_rc -ne 0 ] && ! grep -q 'modify-' '$STUB/calls'"
byid; echo "us-east-1 $GN ami-shown" > "$T/ids"; pi
check "public-amis AMI_IDS: none for the region: refused" sh -c "[ $_rc -ne 0 ] && ! grep -q 'modify-' '$STUB/calls'"
byid; : > "$T/ids"; pi
check "public-amis AMI_IDS: an empty file: refused" rc_not0
# ami-ids.sh
ai() { runs env PUBLISH_REGIONS="us-west-2 eu-west-1" sh "$D/ami-ids.sh" list $GX; }
reset; printf 'ami-shown\tNone\n' > "$STUB/ids.us-west-2.$GN"; printf 'ami-copy\tami-shown\n' > "$STUB/ids.eu-west-1.$GN"; ai
check "ami-ids list: the AMI and its copy" [ "$(cat "$T/out")" = "us-west-2 $GN ami-shown
eu-west-1 $GN ami-copy" ]
printf 'ami-copy\tami-else\n' > "$STUB/ids.eu-west-1.$GN"; ai; check "ami-ids list: a copy of another: refused" rc_not0
printf 'ami-copy\tNone\n' > "$STUB/ids.eu-west-1.$GN"; ai; check "ami-ids list: one that is no copy: refused" rc_not0
rm "$STUB/ids.eu-west-1.$GN"; ai; check "ami-ids list: none in a region: refused" rc_not0
check "gpu-amis.yml: looks an AMI's name up nowhere but in ami-ids.sh" sh -c "! grep -q 'describe-images' '$SRC/.github/workflows/gpu-amis.yml'"
check "release.yml: makes public and boots what its own jobs made" sh -c "! sed -n '/^  public:/,/^  prune:/p' '$SRC/.github/workflows/release.yml' | grep -q 'describe-images' && grep -q 'AMI_IDS=amis.txt sh scripts/dist/public-amis.sh' '$SRC/.github/workflows/release.yml'"
reset; runs env PUBLISH=yes sh "$D/public-amis.sh" qwen3-0.6b-q8_0:amd64:nvidia-ga10x
check "public-amis GPU: a row without that GPU form: refused" rc_not0

# --- prune-amis.sh: newest two versions per row and arch ------------------------------
ami() { printf 'tie-%s-v%s-%s\t%s\t%s\t%s\t%s\t%s\n' "$2" "$3" "$4" "$5" "${6:-available}" "${7:-111122223333}" "${9:-False}" "${8:-}" >> "$STUB/amis.$1"; }   # REGION ROW VER ARCH ID [STATE OWNER SNAPS PUBLIC]
prune_fixture() {
	reset
	for v in 0.5.9 0.5.10 0.6.0; do ami us-west-2 qwen3-0.6b-q8_0 $v arm64 "ami-a$v" available 111122223333 "snap-a$v"; done
	ami us-west-2 qwen3-0.6b-q8_0 0.4.2 arm64 ami-old available 111122223333 snap-x,snap-shared
	echo ami-other > "$STUB/used.snap-shared"
	for v in 0.5.9 0.6.0; do ami us-west-2 qwen3-0.6b-q8_0 $v amd64 "ami-x$v"; done
	ami us-west-2 qwen3-1.7b-q8_0 0.5.7 arm64 ami-pending pending
	for v in 0.5.8 0.5.9; do ami us-west-2 qwen3-1.7b-q8_0 $v arm64 "ami-b$v"; done
	ami us-west-2 qwen3-0.6b-q8_0 0.6.0-rc1 arm64 ami-rc
	ami us-west-2 qwen3-0.6b-q8_0 0.3.0 arm64 ami-theirs available 999988887777 snap-t
	for v in 0.5.6 0.5.7 0.5.8; do ami us-east-1 qwen3-0.6b-q8_0 $v arm64 "ami-e$v" available 111122223333 "snap-e$v"; done
	echo snap-e0.5.6 > "$STUB/foreign"
}
pr() { runs env KEEP=2 "$@" sh "$D/prune-amis.sh" us-west-2 us-east-1; }
prune_fixture; runs env VERSION=0.5.9 sh "$D/prune-amis.sh" us-west-2 us-east-1
check "prune-amis: KEEP defaults to 10" out_has "keeping the newest 10 versions"
check "prune-amis: KEEP=10 keeps every version of the fixture" calls_lack "deregister-image"
prune_fixture; pr VERSION=0.5.9
check "prune-amis: without PUBLISH=yes: status 2" rc_is 2
check "prune-amis: without PUBLISH=yes: nothing removed" calls_lack "deregister-image"
check "prune-amis: plan names what goes" out_has "us-west-2: remove tie-qwen3-0.6b-q8_0-v0.4.2-arm64 ami-old"
prune_fixture; pr VERSION=0.5.9 DRY_RUN=1
check "prune-amis --dry-run" rc_is 0
check "prune-amis --dry-run: nothing removed" calls_lack "deregister-image"
check "prune-amis --dry-run: prints the command" out_has "+ aws ec2 deregister-image --region us-west-2 --image-id ami-old"
prune_fixture; pr VERSION=0.5.9 PUBLISH=yes GITHUB_STEP_SUMMARY="$T/summary"
check "prune-amis: done" rc_is 0
check "prune-amis: oldest version deregistered" calls_have "deregister-image --region us-west-2 --image-id ami-old"
check "prune-amis: its own snapshot deleted" calls_have "delete-snapshot --region us-west-2 --snapshot-id snap-x"
check "prune-amis: deregistered before its snapshot is deleted" sh -c "grep -n . '$STUB/calls' | awk '/deregister-image .*ami-old/{d=\$0+0} /delete-snapshot .*snap-x/{s=\$0+0} END{exit !(d && s && d < s)}'"
check "prune-amis: a snapshot another AMI uses is kept" calls_lack "delete-snapshot --region us-west-2 --snapshot-id snap-shared"
check "prune-amis: says why" out_has "snapshot snap-shared kept: used by ami-other"
check "prune-amis: 0.6.0 and 0.5.10 kept" sh -c "! grep -qE 'deregister-image .*(ami-a0.6.0|ami-a0.5.10)' '$STUB/calls'"
check "prune-amis: the release being published kept though third" calls_lack "--image-id ami-a0.5.9"
check "prune-amis: says it is kept for that" out_has "keep tie-qwen3-0.6b-q8_0-v0.5.9-arm64 ami-a0.5.9 (the release being published)"
check "prune-amis: architectures counted apart" sh -c "! grep -q 'deregister-image .*ami-x' '$STUB/calls'"
check "prune-amis: an AMI not available is left alone" calls_lack "ami-pending"
check "prune-amis: a version with a suffix is left alone" sh -c "! grep -q 'deregister-image .*ami-rc' '$STUB/calls' && grep -q 'name not PROJECT-ROW-vX.Y.Z-ARCH: tie-qwen3-0.6b-q8_0-v0.6.0-rc1-arm64' '$T/out'"
check "prune-amis: another owner's AMI is left alone" sh -c "! grep -qE 'ami-theirs|snap-t' '$STUB/calls'"
check "prune-amis: every region given" calls_have "deregister-image --region us-east-1 --image-id ami-e0.5.6"
check "prune-amis: a snapshot the account does not own is kept" calls_lack "--snapshot-id snap-e0.5.6"
check "prune-amis: newest two kept in the other region" sh -c "! grep -qE 'deregister-image .*(ami-e0.5.7|ami-e0.5.8)' '$STUB/calls'"
check "prune-amis: exactly two AMIs removed" [ "$(count 'deregister-image')" = 2 ]
check "prune-amis: summary" grep -q "deregistered tie-qwen3-0.6b-q8_0-v0.4.2-arm64 ami-old" "$T/summary"
prune_fixture; pr VERSION=0.6.0 PUBLISH=yes
check "prune-amis: 0.5.10 is newer than 0.5.9" calls_have "--image-id ami-a0.5.9"
check "prune-amis: 0.5.10 kept" calls_lack "--image-id ami-a0.5.10"
prune_fixture; echo ami-old > "$STUB/fail"; pr VERSION=0.5.9 PUBLISH=yes
check "prune-amis: a failed deregistration fails the run" rc_not0
check "prune-amis: its snapshots are kept" calls_lack "--snapshot-id snap-x"
check "prune-amis: the rest still done" calls_have "deregister-image --region us-east-1 --image-id ami-e0.5.6"
prune_fixture; pr VERSION=0.5.9 PUBLISH=yes KEEP=1
check "prune-amis: KEEP=1 keeps one version and the release" sh -c "grep -q 'image-id ami-a0.5.10' '$STUB/calls' && ! grep -qE 'image-id (ami-a0.6.0|ami-a0.5.9)' '$STUB/calls'"
prune_fixture; printf 'qwen3-0.6b-q8_0\tus-west-2\tsnap-x\t1:2:3\n' > "$T/bases.tsv"; pr VERSION=0.5.9 PUBLISH=yes BASES="$T/bases.tsv"
check "prune-amis: a snapshot that bases.tsv names is kept" calls_lack "delete-snapshot --region us-west-2 --snapshot-id snap-x"
check "prune-amis: and its old AMI still goes" calls_have "deregister-image --region us-west-2 --image-id ami-old"
prune_fixture; echo snap-x > "$STUB/bases"; pr VERSION=0.5.9 PUBLISH=yes
check "prune-amis: one with the tag of a base is kept" sh -c "! grep -q 'delete-snapshot .*snap-x' '$STUB/calls' && grep -q 'snapshot snap-x kept: a base that other images share' '$T/out'"
rm -f "$STUB/bases"; prune_fixture; touch "$STUB/tags.fail"; pr VERSION=0.5.9 PUBLISH=yes
check "prune-amis: tags that can't be read: kept" calls_lack "delete-snapshot"
rm -f "$STUB/tags.fail"; prune_fixture; pr VERSION=0.5.9 PUBLISH=yes BASES="$T/none.tsv"
check "prune-amis: without the list of bases nothing goes" sh -c "[ $_rc -ne 0 ] && ! grep -q 'deregister-image\|delete-snapshot' '$STUB/calls'"
pub_fixture() {   # 0.6.0 and 0.5.9 private (quota), 0.5.8 and 0.5.7 public, 0.5.6 private
	reset
	ami us-west-2 qwen3-0.6b-q8_0 0.6.0 arm64 ami-n60; ami us-west-2 qwen3-0.6b-q8_0 0.5.9 arm64 ami-n59
	ami us-west-2 qwen3-0.6b-q8_0 0.5.8 arm64 ami-p58 available 111122223333 snap-p58 True
	ami us-west-2 qwen3-0.6b-q8_0 0.5.7 arm64 ami-p57 available 111122223333 snap-p57 True
	ami us-west-2 qwen3-0.6b-q8_0 0.5.6 arm64 ami-q56
	ami us-west-2 qwen3-0.6b-q8_0 0.6.0 amd64 ami-xn60; ami us-west-2 qwen3-0.6b-q8_0 0.5.9 amd64 ami-xn59
	ami us-west-2 qwen3-0.6b-q8_0 0.5.7 amd64 ami-xp57 available 111122223333 "" True
	ami eu-west-1 qwen3-0.6b-q8_0 0.6.0 arm64 ami-en60; ami eu-west-1 qwen3-0.6b-q8_0 0.5.8 arm64 ami-en58
	ami eu-west-1 qwen3-0.6b-q8_0 0.5.7 arm64 ami-ep57 available 111122223333 snap-ep57 true
}
pub_fixture; runs env VERSION=0.6.0 PUBLISH=yes KEEP=2 sh "$D/prune-amis.sh" us-west-2 eu-west-1
check "prune-amis public: done" rc_is 0
check "prune-amis public: the newest public AMI kept below the newest two" calls_lack "--image-id ami-p58"
check "prune-amis public: says why" out_has "keep tie-qwen3-0.6b-q8_0-v0.5.8-arm64 ami-p58 (the newest public AMI of qwen3-0.6b-q8_0 arm64 here)"
check "prune-amis public: an older public AMI removed" calls_have "deregister-image --region us-west-2 --image-id ami-p57"
check "prune-amis public: an older private AMI removed" calls_have "deregister-image --region us-west-2 --image-id ami-q56"
check "prune-amis public: per architecture" calls_lack "--image-id ami-xp57"
check "prune-amis public: per region, in a region no longer published too" calls_lack "--image-id ami-ep57"
pub_fixture; ami us-west-2 qwen3-0.6b-q8_0 0.5.9 arm64 ami-p59 available 111122223333 "" True
sed -i.bak '/ami-n59/d' "$STUB/amis.us-west-2"; rm -f "$STUB/amis.us-west-2.bak"
runs env VERSION=0.6.0 PUBLISH=yes KEEP=2 sh "$D/prune-amis.sh" us-west-2
check "prune-amis public: a public AMI among the newest two covers the row" calls_have "deregister-image --region us-west-2 --image-id ami-p58"
check "prune-amis public: and the rest still go" calls_have "deregister-image --region us-west-2 --image-id ami-p57"
reset; runs env VERSION=0.5.9 KEEP=0 sh "$D/prune-amis.sh" us-west-2
check "prune-amis: KEEP=0 refused" rc_not0
reset; runs env VERSION=0.5.9 sh "$D/prune-amis.sh" "us-west-2;x"
check "prune-amis: a region that is not a region name refused" rc_not0
check "prune-amis: refused before any aws call" [ ! -s "$STUB/calls" ]

# --- the key of an image with HTTPS on the console of its machine: lines, or Azure's one line of JSON ---
H1=$(printf '%064d' 1) H2=$(printf '%064d' 2)
printf "tls: the key's SHA-256: %s\r\nhttp: x\r\ntls: the key's SHA-256: %s\r\n" "$H1" "$H2" > "$T/con1"
printf '"a\\r\\ntls: the key'"'"'s SHA-256: %s\\r\\nhttp: x\\u0000"\n' "$H2" > "$T/con2"
printf "tls: the key's SHA-256: 0123\n" > "$T/con3"
cpin() { (cd "$R" && sh -c '. "$1/config.sh"; [ "$(console_pin < "$2" && echo "$PIN")" = "$3" ]' "$D/x" "$D" "$1" "$2"); }
B2=$(python3 -c 'import base64; print(base64.b64encode(bytes(31) + b"\2").decode())')
check "console_pin: the newest start's key" cpin "$T/con1" "$B2"
check "console_pin: Azure's one line of JSON" cpin "$T/con2" "$B2"
check "console_pin: a number cut off is no key" cpin "$T/con3" ""

# --- smoke.sh: the request for each kind of row ---------------------------------------
sm() { runs env WAIT=60 "$@"; }
reset; printf '{"choices":[{"message":{"content":"Hello!"}}]}' > "$STUB/curl.json"
sm sh "$D/smoke.sh" qwen3-0.6b-q8_0 http://h:8080/
check "smoke chat: answered" rc_is 0
check "smoke chat: asked chat completions" calls_have "http://h:8080/v1/chat/completions"
check "smoke chat: no token, no header" calls_lack "Authorization"
sm sh "$D/smoke.sh" qwen3-0.6b-q8_0 https://h:8443
check "smoke over https without the key it has to have: refused" rc_not0
: > "$STUB/calls"; sm TOKEN=t0k PIN=abc= sh "$D/smoke.sh" qwen3-0.6b-q8_0 https://h:8443
check "smoke over https: the token to that key alone" sh -c "[ $_rc -eq 0 ] && grep -q '^curl' '$STUB/calls' && ! grep '^curl' '$STUB/calls' | grep -v -- '-k --pinnedpubkey sha256//abc= '"
reset; printf '{"choices":[{"message":{"content":" "}}]}' > "$STUB/curl.json"
sm sh "$D/smoke.sh" qwen3-0.6b-q8_0 http://h:8080
check "smoke chat: an empty answer fails" rc_not0
reset; printf '{"choices":[{"message":{"content":"hi"}}]}' > "$STUB/curl.json"; echo 2 > "$STUB/curl.fail"
sm TOKEN=t0k sh "$D/smoke.sh" qwen3-0.6b-q8_0 http://h:8080
check "smoke: waits while the server starts" rc_is 0
check "smoke: tried three times" [ "$(count '/v1/chat/completions')" = 3 ]
check "smoke: slept between" [ "$(sleeps)" = "10 10" ]
check "smoke: the token" calls_have 'its settings: header = "Authorization: Bearer t0k"'
check "smoke: the token is on no command line" sh -c "! grep '^curl' '$STUB/calls' | grep -q t0k"
reset; echo 99 > "$STUB/curl.fail"
sm WAIT=25 sh "$D/smoke.sh" qwen3-0.6b-q8_0 http://h:8080
check "smoke: gives up after WAIT" rc_not0
check "smoke: says so" out_has "no answer from http://h:8080 in 25 s"
# (a machine that drops everything: each curl takes 50 s of a clock that only curl moves)
mkdir -p "$T/slow"
printf '#!/bin/sh\necho curl >> "$STUB/calls"; echo $(($(cat "$STUB/clock") + 50)) > "$STUB/clock"; exit 28\n' > "$T/slow/curl"
printf '#!/bin/sh\ncat "$STUB/clock"\n' > "$T/slow/date"; chmod +x "$T/slow/curl" "$T/slow/date"
reset; echo 1000 > "$STUB/clock"
sm PATH="$T/slow:$PATH" WAIT=100 sh "$D/smoke.sh" qwen3-0.6b-q8_0 http://h:8080
check "smoke: WAIT is by the clock, not by the pauses alone" sh -c "[ $_rc -ne 0 ] && [ \$(grep -c '^curl' '$STUB/calls') = 2 ]"
reset; echo 1000 > "$STUB/clock"
runs env PATH="$T/slow:$PATH" WAIT=100 sh -c 'cd "$1" && . "$2/config.sh"; up https://h:8443' "$D/x" "$R" "$D"
check "up: WAIT is by the clock, too" sh -c "[ $_rc -ne 0 ] && [ \$(grep -c '^curl' '$STUB/calls') = 2 ]"
# (the same with cosign: each look takes 50 s)
printf '#!/bin/sh\necho $(($(cat "$STUB/clock") + 50)) > "$STUB/clock"; exec "%s/bin/cosign" "$@"\n' "$T" > "$T/slow/cosign"; chmod +x "$T/slow/cosign"
reset; echo 1000 > "$STUB/clock"; F=cosign.verify seq_file "$NOSIG"; F=cosign.att seq_file ok
runs env PATH="$T/slow:$PATH" VERIFY_WAIT=100 sh "$D/verify.sh" "$REF"
check "verify: VERIFY_WAIT is by the clock, too" sh -c "[ $_rc -ne 0 ] && [ \$(grep -c '^cosign verify' '$STUB/calls') = 2 ] && grep -q 'after waiting 100 s' '$T/out'"
python3 -c '
import json, math, sys
def unit(v): n = math.sqrt(sum(a * a for a in v)); return [a / n for a in v]
q, near, far = unit([1, 0.2] + [0] * 1022), unit([0.9, 0.3] + [0] * 1022), unit([0, 1] + [0] * 1022)
json.dump({"data": [{"index": 2, "embedding": far}, {"index": 0, "embedding": q}, {"index": 1, "embedding": near}]}, open(sys.argv[1], "w"))
json.dump({"data": [{"index": 0, "embedding": q}, {"index": 1, "embedding": far}, {"index": 2, "embedding": near}]}, open(sys.argv[2], "w"))
' "$T/emb.ok" "$T/emb.bad"
reset; cp "$T/emb.ok" "$STUB/curl.json"
sm sh "$D/smoke.sh" qwen3-embedding-0.6b-q8_0 http://h:8080
check "smoke embeddings: answered" rc_is 0
check "smoke embeddings: asked /v1/embeddings" calls_have "http://h:8080/v1/embeddings"
check "smoke embeddings: says the length" out_has "1024 values each"
reset; cp "$T/emb.bad" "$STUB/curl.json"
sm sh "$D/smoke.sh" qwen3-embedding-0.6b-q8_0 http://h:8080
check "smoke embeddings: query nearer the wrong text fails" rc_not0
reset; printf '{"results":[{"index":1,"relevance_score":0.98},{"index":2,"relevance_score":0.01},{"index":0,"relevance_score":0.005}]}' > "$STUB/curl.json"
sm sh "$D/smoke.sh" qwen3-reranker-0.6b-q8_0 http://h:8080
check "smoke rerank: answered" rc_is 0
check "smoke rerank: asked /v1/rerank" calls_have "http://h:8080/v1/rerank"
reset; printf '{"results":[{"index":0,"relevance_score":0.6},{"index":1,"relevance_score":0.5},{"index":2,"relevance_score":0.01}]}' > "$STUB/curl.json"
sm sh "$D/smoke.sh" qwen3-reranker-0.6b-q8_0 http://h:8080
check "smoke rerank: the wrong document first fails" rc_not0
reset; printf '{"object":"list","data":[{"id":"kev-4b"}]}' > "$STUB/curl.json"
sm sh "$D/smoke.sh" kev-4b-q8_0 http://h:8080
check "smoke kev: the model list" rc_is 0
check "smoke kev: asked /v1/models" calls_have "http://h:8080/v1/models"
reset; printf '{"choices":[{"message":{"content":"Hello!"}}]}' > "$STUB/curl.json"
sm sh "$D/smoke.sh" gpt-oss-20b-mxfp4 http://h:8080
check "smoke gpt-oss: answered" rc_is 0
check "smoke gpt-oss: low reasoning effort, room to reason" sh -c "grep -q 'reasoning_effort\":\"low\"' '$STUB/calls' && grep -q 'max_tokens\":256' '$STUB/calls'"
check "smoke gpt-oss: asked once" [ "$(count '/v1/chat/completions')" = 1 ]
reset; printf '{"choices":[{"message":{"content":"Hello!"}}]}' > "$STUB/curl.json"; echo reasoning_effort > "$STUB/curl.refuse"
sm sh "$D/smoke.sh" gpt-oss-20b-mxfp4 http://h:8080
check "smoke gpt-oss, no-OS: answered" rc_is 0
check "smoke gpt-oss, no-OS: asked again without the effort, more room" calls_have '"content":"Say hello."}],"max_tokens":1024}'
check "smoke gpt-oss, no-OS: at once" [ "$(count '/v1/chat/completions') $(sleeps)" = "2 " ]
reset; printf '{"usage":{"prompt_tokens":513},"choices":[{"message":{"content":"Hello!"}}]}' > "$STUB/curl.json"; echo reasoning_effort > "$STUB/curl.refuse"
sm TAIL="513" sh "$D/smoke.sh" muse-glimmer-1.5-30b-q4_k http://h:8080
check "smoke Muse Glimmer, no-OS: answered" rc_is 0
check "smoke Muse Glimmer, no-OS: room to think, no effort" calls_have '"content":"Say hello."}],"max_tokens":1024}'
check "smoke Muse Glimmer, no-OS: the long prompt too, with room to think" calls_have 'word word"}], "temperature": 0, "max_tokens": 1024}'
check "smoke Muse Glimmer, no-OS: says so" out_has "answered a prompt of 513 tokens"
check "smoke Muse Glimmer, no-OS: no question of 16 tokens" sh -c "! grep -q 'max_tokens\": *16}' '$STUB/calls'"
sm TAIL="1025" sh "$D/smoke.sh" muse-glimmer-1.5-30b-q4_k http://h:8080
check "smoke: a length that no prompt reaches fails" rc_not0
sm TAIL="513" sh "$D/smoke.sh" qwen3-0.6b-q8_0 http://h:8080
check "smoke chat: the long prompt, 16 tokens" calls_have 'word word"}], "temperature": 0, "max_tokens": 16}'
reset; cp "$T/emb.ok" "$STUB/curl.json"
sm TAIL="513" sh "$D/smoke.sh" qwen3-embedding-0.6b-q8_0 http://h:8080
check "smoke embeddings: long prompts asked for and not run are no pass" rc_not0
reset; echo messages > "$STUB/curl.refuse"
sm sh "$D/smoke.sh" qwen3-0.6b-q8_0 http://h:8080
check "smoke: a refused question fails" rc_not0
check "smoke: says that it was refused" out_has "refuses the question (400)"
check "smoke: does not ask it again" [ "$(count '/v1/chat/completions')" = 1 ]

# --- images.sh: the site's list of images ----------------------------------------
printf '%s\n' sha256-0123.sig sha256-0123.att server-qwen3-0.6b-q8_0 server-qwen3-0.6b \
	server-qwen3-0.6b-q8_0-v0.5.0 server-qwen3-0.6b-q8_0-v0.10.0 eval-qwen3-0.6b-q8_0 \
	eval-qwen3-0.6b-q8_0-v0.5.0 server-qwen3-4b-q8_0-v0.5.0 server-kev-4b-q8_0-v0.5.1 server-qwen3-embedding-0.6b-q8_0-v0.5.7 \
	server-qwen3-reranker-0.6b-q8_0-v0.5.7 server-qwen3.6-35b-a3b-ud-q4_k_m-v0.6.0 import-v0.5.6 import-v0.5.10 hand-pushed \
	gpu-qwen3-4b-q4_k_m-v0.8.4 gpu-qwen3-4b-q4_k_m-v0.9.0 gpu-amd-v710-qwen3-4b-q4_k_m-v0.9.0 > "$T/tags"
sed 's/^public_amis:.*/public_amis: limited/' "$SRC/scripts/site/families/release.yml" > "$R/scripts/site/families/release.yml"
reset; runs env TAGS_FILE="$T/tags" sh "$D/images.sh"
check "images: built" rc_is 0
check "images: one-line header" sh -c "head -n 1 '$T/out' | grep -q '^TIE container images' && sed -n 2p '$T/out' | grep -qx ''"
check "images: no signature or attestation tags" sh -c "! grep -q sha256- '$T/out'"
check "images: the moving tag as the reference" grep -qx "ghcr.io/jpr5/tie:server-qwen3-0.6b-q8_0" "$T/out"
check "images: what it is" grep -qx "  server image, qwen3-0.6b, Q8_0, OpenAI-compatible API on :8080" "$T/out"
check "images: alias and versions in version order" grep -qx "  also :server-qwen3-0.6b; versions v0.5.0 v0.10.0" "$T/out"
check "images: docker run for a server image" grep -qx "  docker run --rm -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 ghcr.io/jpr5/tie:server-qwen3-0.6b-q8_0" "$T/out"
check "images: no docker run for an eval image" sh -c "! grep -q 'docker run.*eval-' '$T/out'"
check "images: newest version tag where there is no moving tag" grep -qx "ghcr.io/jpr5/tie:server-qwen3-4b-q8_0-v0.5.0" "$T/out"
check "images: an embedding row says so" grep -qx "  server image, qwen3-embedding-0.6b, Q8_0, embeddings at /v1/embeddings on :8080" "$T/out"
check "images: a reranker row says so" grep -qx "  server image, qwen3-reranker-0.6b, Q8_0, reranking at /v1/rerank on :8080" "$T/out"
check "images: a Kev row says so" grep -qx "  server image, kev-4b, Q8_0, Kev decisions at /v1/systemone" "$T/out"
check "images: a fetch row says so" grep -qx "  server image, qwen3.6-35b-a3b, UD-Q4_K_M, OpenAI-compatible API on :8080; downloads the model into /models on first start" "$T/out"
check "images: a fetch row's docker run keeps the model in a volume" grep -qx "  docker run --rm -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 -v tie-models:/models ghcr.io/jpr5/tie:server-qwen3.6-35b-a3b-ud-q4_k_m-v0.6.0" "$T/out"
check "images: rows not published are left out" sh -c "! grep -q 'qwen3-1.7b' '$T/out'"
check "images: a tag of no row is still listed" grep -q "^Other tags in ghcr.io/jpr5/tie: hand-pushed\$" "$T/out"
check "images: the mirror" grep -q "^Mirrors (same tags, same digests): public.ecr.aws/alias/tie\$" "$T/out"
check "images: the NVIDIA container at its newest version" sh -c "grep -A 3 '^ghcr.io/jpr5/tie:gpu-qwen3-4b-q4_k_m-v0.9.0\$' '$T/out' | tr '\n' ' ' | grep -q 'NVIDIA GPU container, qwen3-4b, Q4_K_M, .* versions v0.8.4 v0.9.0 .*docker run --rm --gpus all -p 127.0.0.1:8080:8080 -e TIE_NO_API_KEY=1 ghcr.io/jpr5/tie:gpu-qwen3-4b-q4_k_m-v0.9.0'"
check "images: the V710's container apart from it" sh -c "grep -A 3 '^ghcr.io/jpr5/tie:gpu-amd-v710-qwen3-4b-q4_k_m-v0.9.0\$' '$T/out' | tr '\n' ' ' | grep -q 'AMD.s Radeon PRO V710 .* versions v0.9.0 .*GPU-AMD.md#the-container'"
check "images: footer with the package page" grep -qx "All tags: https://github.com/jpr5/llm.asm/pkgs/container/tie" "$T/out"
check "images: server entries before eval" sh -c "[ \$(grep -n 'server-kev-4b' '$T/out' | head -n 1 | cut -d: -f1) -lt \$(grep -n '^ghcr.io/jpr5/tie:eval-' '$T/out' | cut -d: -f1) ]"
check "images: the import image at its newest version" grep -qx "ghcr.io/jpr5/tie:import-v0.5.10" "$T/out"
check "images: import versions in version order" grep -qx "  versions v0.5.6 v0.5.10" "$T/out"
check "images: the import image is not an other tag" sh -c "! grep -q '^Other tags.*import-' '$T/out'"
check "images: public_amis limited: the AMI limit note" out_has "only 5 AMIs public per region"
check "images: AMIs in us-west-2 by default" out_has "Recent releases are public AMIs in us-west-2\. "
check "images: the copy-image line from that region" out_has "aws ec2 copy-image --source-region us-west-2 --source-image-id ami-"
cp "$T/out" "$T/images.1"
runs env TAGS_FILE="$T/tags" AMI_REGIONS="eu-west-1 us-east-1 ap-south-1" sh "$D/images.sh"
check "images: the regions of AMI_REGIONS" out_has "public AMIs in eu-west-1, us-east-1 and ap-south-1\. "
check "images: copied from the first of them" out_has "copy-image --source-region eu-west-1 "
sort -r "$T/tags" > "$T/tags.r"; runs env TAGS_FILE="$T/tags.r" sh "$D/images.sh"
check "images: the same for the same tags in another order" cmp -s "$T/out" "$T/images.1"
{ cat "$T/tags"; echo "server-$ROW-attest"; echo "server-$ROW-v9.9.9-attest"; echo "server-no-such-row-attest"; } > "$T/tags.a"; runs env TAGS_FILE="$T/tags.a" sh "$D/images.sh"
check "images.sh: the image with attestation, under its row" out_has "for confidential VMs, with proof of what it runs (tie start): :server-$ROW-v9.9.9-attest, versions v9.9.9$"
check "images.sh: it is no version of the ordinary image" sh -c "! grep -q 'v9.9.9-attest v\|v9.9.9-attest;\|versions .*-attest' '$T/out'"
check "images.sh: one of no row is listed as it is" out_has "Other tags in .*server-no-such-row-attest"
echo gpu-gpt-oss-20b-mxfp4-v0.9.0 | cat "$T/tags" - > "$T/tags.g"; runs env TAGS_FILE="$T/tags.g" sh "$D/images.sh"
check "images: a GPU container that downloads its model" sh -c "grep -A 3 '^ghcr.io/jpr5/tie:gpu-gpt-oss-20b-mxfp4-v0.9.0\$' '$T/out' | tr '\n' ' ' | grep -q 'downloads the model into /models on first start.*docker run --rm --gpus all .*-v tie-models:/models ghcr.io/jpr5/tie:gpu-gpt-oss-20b-mxfp4-v0.9.0'"
runs env TAGS_FILE="$T/tags" MIRRORS= sh "$D/images.sh"
check "images: no mirror line without mirrors" sh -c "! grep -q '^Mirrors' '$T/out'"
sed 's/^public_amis:.*/public_amis: open/' "$SRC/scripts/site/families/release.yml" > "$R/scripts/site/families/release.yml"
runs env TAGS_FILE="$T/tags" sh "$D/images.sh"
check "images: public_amis open: no AMI limit note" sh -c "! grep -q 'AMIs public' '$T/out'"
check "images: public_amis open: the footer last" sh -c "tail -n 1 '$T/out' | grep -qx 'All tags: https://github.com/jpr5/llm.asm/pkgs/container/tie'"
rm "$R/scripts/site/families/release.yml"
runs env TAGS_FILE="$T/tags" sh "$D/images.sh"
check "images: without the site's settings: built" rc_is 0
check "images: without the site's settings: no AMI limit note" sh -c "! grep -q 'AMIs public' '$T/out'"
sed 's/^public_amis:.*/public_amis: limited/' "$SRC/scripts/site/families/release.yml" > "$R/scripts/site/families/release.yml"
reset; runs sh "$D/images.sh" --dry-run
check "images --dry-run: lists nothing" rc_is 0
check "images --dry-run: shows the crane call" out_has "crane ls ghcr.io/jpr5/tie"

# --- site-images.sh: the list on gh-pages ------------------------------------------
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1   # this host's settings stay out
G="$T/pages.git"
git init -q --bare "$G"
git -C "$G" config receive.denyNonFastForwards true
git -C "$G" config receive.denyDeletes true
git init -q "$T/seed"
echo site > "$T/seed/index.html"
git -C "$T/seed" add index.html
git -C "$T/seed" -c user.name=j -c user.email=j@example.invalid -c commit.gpgsign=false commit -qm site
git -C "$T/seed" push -q "$G" HEAD:refs/heads/gh-pages
git clone -q -b gh-pages "$G" "$T/pages"
pages_log() { git -C "$G" log --format=%s gh-pages; }
reset; runs env TAGS_FILE="$T/tags" VERSION=0.5.1 sh "$D/site-images.sh" "$T/pages"
check "site-images: committed" rc_is 0
check "site-images: one commit on top, not a rewrite" [ "$(pages_log | tr '\n' ' ')" = "images: v0.5.1 site " ]
check "site-images: only the images file" [ "$(git -C "$G" show --format= --name-only gh-pages)" = images ]
check "site-images: the list as images.sh writes it" sh -c "git -C '$G' show gh-pages:images | cmp -s - '$T/images.1'"
check "site-images: committed by the workflow's bot" [ "$(git -C "$G" log -1 --format=%an gh-pages)" = "github-actions[bot]" ]
runs env TAGS_FILE="$T/tags" VERSION=0.5.2 sh "$D/site-images.sh" "$T/pages"
check "site-images: unchanged: no commit" [ "$(pages_log | wc -l | tr -d ' ')" = 2 ]
check "site-images: says unchanged" out_has "unchanged"
git clone -q -b gh-pages "$G" "$T/other"
echo more > "$T/other/about.html"; git -C "$T/other" add about.html
git -C "$T/other" -c user.name=j -c user.email=j@example.invalid -c commit.gpgsign=false commit -qm about
git -C "$T/other" push -q origin HEAD:gh-pages
printf 'server-qwen3-1.7b-q8_0\n' >> "$T/tags"
# the first push is refused, as if the branch had moved meanwhile
printf '#!/bin/sh\n[ -f "%s/refused" ] && exit 0\ntouch "%s/refused"; echo "moved" >&2; exit 1\n' "$T" "$T" > "$G/hooks/pre-receive"
chmod +x "$G/hooks/pre-receive"
runs env TAGS_FILE="$T/tags" VERSION=0.5.2 sh "$D/site-images.sh" "$T/pages"
check "site-images: a refused push is tried again" rc_is 0
check "site-images: on top of the other commit" [ "$(pages_log | tr '\n' ' ')" = "images: v0.5.2 about images: v0.5.1 site " ]
check "site-images: the new row is in the list" sh -c "git -C '$G' show gh-pages:images | grep -qx 'ghcr.io/jpr5/tie:server-qwen3-1.7b-q8_0'"
rm -f "$G/hooks/pre-receive"
echo dirty > "$T/pages/index.html"
runs env TAGS_FILE="$T/tags" sh "$D/site-images.sh" "$T/pages"
check "site-images: a checkout with changes of its own: refused" rc_not0

# --- prune-azure.sh, prune-gcp.sh: newest two versions per definition and family ---
reset
printf 'tie-qwen3-0.6b-q8_0-arm64\ntie-qwen3-0.6b-q8_0-amd64\nother-image\n' > "$STUB/az.defs"
printf '0.5.9\tSucceeded\n0.5.10\tSucceeded\n0.6.0\tSucceeded\n0.4.0\tFailed\n0.3.0\tSucceeded\n' > "$STUB/az.versions.tie-qwen3-0.6b-q8_0-arm64"
printf '0.6.0\tSucceeded\n0.7.0-rc1\tSucceeded\n' > "$STUB/az.versions.tie-qwen3-0.6b-q8_0-amd64"
runs env KEEP=2 VERSION=0.3.0 SUBSCRIPTION=s sh "$D/prune-azure.sh"
check "prune-azure: without PUBLISH=yes nothing is deleted" calls_lack "image-version delete"
check "prune-azure: plans two deletions" out_has "plan: delete 1 image versions"
runs env KEEP=2 VERSION=0.6.0 SUBSCRIPTION=s PUBLISH=yes sh "$D/prune-azure.sh"
check "prune-azure: ran" rc_is 0
check "prune-azure: 0.5.10 is newer than 0.5.9 (kept)" calls_lack "--gallery-image-version 0.5.10"
check "prune-azure: 0.5.9 removed" calls_have "--gallery-image-definition tie-qwen3-0.6b-q8_0-arm64 --gallery-image-version 0.5.9"
check "prune-azure: 0.3.0 removed" calls_have "--gallery-image-version 0.3.0"
check "prune-azure: a failed version is left alone" calls_lack "--gallery-image-version 0.4.0"
check "prune-azure: a version with a suffix is left alone" out_has "not X.Y.Z: 0.7.0-rc1"
check "prune-azure: another definition is left alone" out_has "not a tie image: other-image"
check "prune-azure: KEEP defaults to 10" sh -c "env VERSION=0.6.0 SUBSCRIPTION=s sh '$D/prune-azure.sh' | grep -q 'newest 10 versions'"

reset
printf 'tie-qwen3-0-6b-q8-0-v0-5-9-arm64\ttie-qwen3-0-6b-q8-0-arm64\tREADY\ntie-qwen3-0-6b-q8-0-v0-5-10-arm64\ttie-qwen3-0-6b-q8-0-arm64\tREADY\ntie-qwen3-0-6b-q8-0-v0-6-0-arm64\ttie-qwen3-0-6b-q8-0-arm64\tREADY\ntie-qwen3-0-6b-q8-0-v0-4-0-arm64\ttie-qwen3-0-6b-q8-0-arm64\tPENDING\ntie-qwen3-0-6b-q8-0-v0-3-0-arm64\ttie-qwen3-0-6b-q8-0-arm64\tREADY\ntie-qwen3-0-6b-q8-0-v0-3-0-amd64\ttie-qwen3-0-6b-q8-0-amd64\tREADY\ntie-hand-made\t\tREADY\n' > "$STUB/gcloud.images"
runs env KEEP=2 VERSION=0.6.0 GCP_PROJECT=p PUBLISH=yes sh "$D/prune-gcp.sh"
check "prune-gcp: ran" rc_is 0
check "prune-gcp: 0.5.10 is newer than 0.5.9 (kept)" calls_lack "delete tie-qwen3-0-6b-q8-0-v0-5-10-arm64"
check "prune-gcp: 0.5.9 removed" calls_have "compute images delete tie-qwen3-0-6b-q8-0-v0-5-9-arm64"
check "prune-gcp: 0.3.0 arm64 removed" calls_have "compute images delete tie-qwen3-0-6b-q8-0-v0-3-0-arm64"
check "prune-gcp: the only amd64 image kept" calls_lack "delete tie-qwen3-0-6b-q8-0-v0-3-0-amd64"
check "prune-gcp: a pending image is left alone" calls_lack "delete tie-qwen3-0-6b-q8-0-v0-4-0-arm64"
check "prune-gcp: another name is left alone" out_has "left alone, name not ...-vX-Y-Z-ARCH: tie-hand-made"
for v in 5 6 7; do printf 'tie-a-v0-%s-0-amd64-attest\ttie-a-amd64-attest\tREADY\ntie-a-v0-%s-0-amd64\ttie-a-amd64\tREADY\n' $v $v; done > "$STUB/gcloud.images"
: > "$STUB/calls"; runs env KEEP=2 VERSION=0.7.0 GCP_PROJECT=p PUBLISH=yes sh "$D/prune-gcp.sh"
check "prune-gcp: the images for confidential VMs, counted by themselves" [ "$(sed -n 's/.*images delete \([^ ]*\) .*/\1/p' "$STUB/calls" | sort | tr '\n' ' ')" = "tie-a-v0-5-0-amd64 tie-a-v0-5-0-amd64-attest " ]
printf 'tie-qwen3-0-6b-q8-0-v0-3-0-arm64\ttie-qwen3-0-6b-q8-0-arm64\tREADY\n' > "$STUB/gcloud.images"
runs env KEEP=2 VERSION=0.3.0 GCP_PROJECT=p sh "$D/prune-gcp.sh"
check "prune-gcp: the release being published is kept" out_has "keep tie-qwen3-0-6b-q8-0-v0-3-0-arm64 (the release being published)"

# --- exact-support.sh and the prune scripts: releases with support ---------------------
# made-up releases: exact version 1 from 1.0.0 to 1.4.2 (then its branch, 1.4.3),
# exact version 2 from 2.0.0 on
SUP="$T/support.tsv"
sup() { printf '# made up\n' > "$SUP"; for _l in "$@"; do printf '%s\n' "$_l" | tr ' ' '\t' >> "$SUP"; done; }
es() { runs env EXACT_SUPPORT="$SUP" TODAY=2027-06-01 sh "$D/exact-support.sh" "$@"; }
runs sh "$SRC/scripts/dist/exact-support.sh" check
check "exact-support: the file in the tree is right for server/exact.version" rc_is 0
sup "1 exact-1 1.4.3 2027-08-31" "2 exact-2 2.6.0,2.5.1 2027-06-01"
es list
check "exact-support list: each release named, with its state" [ "$(tr '\t\n' ' ;' < "$T/out")" = "1.4.3 1 2027-08-31 supported;2.6.0 2 2027-06-01 supported;2.5.1 2 2027-06-01 supported;" ]
sup "1 exact-1 1.4.3 2027-05-31"; es list
check "exact-support list: past the last day: ended, still named" [ "$(tr '\t\n' ' ;' < "$T/out")" = "1.4.3 1 2027-05-31 ended;" ]
sup "1 exact-1 - 2027-05-31"; es list
check "exact-support list: ended, its release taken out" sh -c "[ $_rc -eq 0 ] && [ ! -s '$T/out' ]"
bad_line() { _what=$1; shift; sup "$@"; es list; check "exact-support: $_what refused" rc_is 1; }
bad_line "support without a release" "1 exact-1 - 2027-06-01"
bad_line "exact version 0.2" "0.2 exact-0 0.9.0 2027-08-31"
bad_line "exact version 01" "01 exact-1 1.4.3 2027-08-31"
bad_line "a release with a v" "1 exact-1 v1.4.3 2027-08-31"
bad_line "a release of two numbers" "1 exact-1 1.4 2027-08-31"
bad_line "an empty name in the list" "1 exact-1 1.4.3, 2027-08-31"
bad_line "a date that is none" "1 exact-1 1.4.3 2027-02-30"
bad_line "a missing field" "1 exact-1 1.4.3"
bad_line "one version twice" "1 exact-1 1.4.3 2027-08-31" "1 exact-1b 1.4.4 2027-08-31"
bad_line "a branch with a space" "1 a b 1.4.3 2027-08-31"
printf '1 exact-1 1.4.3 2027-08-31\n' > "$SUP"; es list
check "exact-support: spaces for tabs refused" rc_is 1
runs env EXACT_SUPPORT="$T/none.tsv" sh "$D/exact-support.sh" list
check "exact-support: a missing file refused" rc_is 1
now() { echo "$1" > "$R/server/exact.version"; }
sup; now 1; es check v1.0.0
check "exact-support check: exact version 1, nothing before it" rc_is 0
now 2; es check
check "exact-support check: exact version 2 without a line for 1: refused" sh -c "[ $_rc -eq 1 ] && grep -q 'no line for exact version 1' '$T/out'"
sup "1 exact-1 1.4.2 2027-08-31"; es check v2.0.0
check "exact-support check: exact version 2 with a line for 1" rc_is 0
now 1; es check v1.4.3
check "exact-support check: a release of a version with support that its line does not name: refused" sh -c "[ $_rc -eq 1 ] && grep -q 'add 1.4.3 there first' '$T/out'"
sup "1 exact-1 1.4.3,1.4.2 2027-08-31"; es check v1.4.3
check "exact-support check: and once it is named" rc_is 0
now 0.2; sup; es check v0.9.0
check "exact-support check: before exact version 1 nothing is asked" rc_is 0
cp "$SRC/server/exact.version" "$R/server/"

# the prune scripts, KEEP=2. In every cloud: 2.1.0 2.0.1 2.0.0 1.4.3 1.4.2 1.4.1.
REL="2.1.0 2.0.1 2.0.0 1.4.3 1.4.2 1.4.1"
aws_rel() { reset; for v in $REL; do ami us-west-2 qwen3-0.6b-q8_0 "$v" arm64 "ami-$v" available 111122223333 "snap-$v"; ami us-west-2 qwen3-0.6b-q8_0 "$v" amd64 "ami-x$v" available 111122223333 "snap-x$v"; done; ami us-east-1 qwen3-0.6b-q8_0 0.6.0 arm64 ami-e0.6.0; }
az_rel() { reset; echo tie-qwen3-0.6b-q8_0-arm64 > "$STUB/az.defs"; for v in $REL; do printf '%s\tSucceeded\n' "$v"; done > "$STUB/az.versions.tie-qwen3-0.6b-q8_0-arm64"; }
gcp_rel() { reset; for v in $REL; do printf 'tie-qwen3-0-6b-q8-0-v%s-arm64\ttie-qwen3-0-6b-q8-0-arm64\tREADY\n' "$(echo "$v" | tr . -)"; done > "$STUB/gcloud.images"; }
aws_prune() { runs env EXACT_SUPPORT="$SUP" TODAY=2027-06-01 KEEP=2 VERSION=2.1.0 PUBLISH=yes "$@" sh "$D/prune-amis.sh" us-west-2 us-east-1; }
az_prune() { runs env EXACT_SUPPORT="$SUP" TODAY=2027-06-01 KEEP=2 VERSION=2.1.0 PUBLISH=yes SUBSCRIPTION=s "$@" sh "$D/prune-azure.sh"; }
gcp_prune() { runs env EXACT_SUPPORT="$SUP" TODAY=2027-06-01 KEEP=2 VERSION=2.1.0 PUBLISH=yes GCP_PROJECT=p "$@" sh "$D/prune-gcp.sh"; }
# the releases a run deleted, in the order of REL
aws_gone() { sed -n 's/.*deregister-image .*--image-id ami-\([0-9.]*\)$/\1/p' "$STUB/calls" | sort -rV | tr '\n' ' '; }
az_gone() { sed -n 's/.*image-version delete .*--gallery-image-version \([0-9.]*\) .*/\1/p' "$STUB/calls" | sort -rV | tr '\n' ' '; }
gcp_gone() { sed -n 's/.*images delete .*-v\([0-9-]*\)-arm64 .*/\1/p' "$STUB/calls" | tr - . | sort -rV | tr '\n' ' '; }
for C in aws az gcp; do
	sup; "${C}_rel"; "${C}_prune"
	check "prune $C: no exact version with support: the newest two stay" [ "$("${C}_gone")" = "2.0.0 1.4.3 1.4.2 1.4.1 " ]
	sup "1 exact-1 1.4.3 2027-08-31"; "${C}_rel"; "${C}_prune"
	check "prune $C: the last release of exact version 1 stays too" [ "$("${C}_gone")" = "2.0.0 1.4.2 1.4.1 " ]
	check "prune $C: and says why" out_has "(exact version 1, support until 2027-08-31)"
	check "prune $C: done" rc_is 0
	"${C}_rel"; "${C}_prune" PUBLISH=
	check "prune $C: without PUBLISH=yes nothing is deleted" sh -c "[ $_rc -eq 2 ] && [ -z '$("${C}_gone")' ]"
	"${C}_rel"; "${C}_prune" DRY_RUN=1
	check "prune $C --dry-run: nothing is deleted" sh -c "[ $_rc -eq 0 ] && [ -z '$("${C}_gone")' ]"
	check "prune $C --dry-run: no command for a release that is named" sh -c "grep '^+ ' '$T/out' | grep -q '1[.-]4[.-]2' && ! grep '^+ ' '$T/out' | grep -q '1[.-]4[.-]3'"
	sup "1 exact-1 1.4.3 2027-05-31"; "${C}_rel"; "${C}_prune"
	check "prune $C: support over, still named: stays" [ "$("${C}_gone")" = "2.0.0 1.4.2 1.4.1 " ]
	check "prune $C: with a warning" out_has "::warning::support of exact version 1 ended on 2027-05-31"
	sup "1 exact-1 - 2027-05-31"; "${C}_rel"; "${C}_prune"
	check "prune $C: support over, its release taken out: goes" [ "$("${C}_gone")" = "2.0.0 1.4.3 1.4.2 1.4.1 " ]
	sup "1 exact-1 1.4.9 2027-08-31"; "${C}_rel"; "${C}_prune"
	check "prune $C: a release that has no image: nothing is deleted" sh -c "[ $_rc -eq 1 ] && [ -z '$("${C}_gone")' ] && grep -q 'names v1.4.9, which has no image here' '$T/out'"
	sup "1 exact-1 1.4.3 soon"; "${C}_rel"; "${C}_prune"
	check "prune $C: a line that is wrong: nothing is deleted" sh -c "[ $_rc -eq 1 ] && [ -z '$("${C}_gone")' ]"
	"${C}_rel"; "${C}_prune" EXACT_SUPPORT="$T/none.tsv"
	check "prune $C: no file: nothing is deleted" sh -c "[ $_rc -eq 1 ] && [ -z '$("${C}_gone")' ]"
	# an old branch's own copy names less than main's: both count
	sup "1 exact-1 1.4.3 2027-08-31"; cp "$SUP" "$T/main.tsv"; sup "1 exact-1 1.4.2 2027-08-31"
	"${C}_rel"; "${C}_prune" EXACT_SUPPORT="$SUP $T/main.tsv"
	check "prune $C: two files: what either names stays" [ "$("${C}_gone")" = "2.0.0 1.4.1 " ]
	# the file changes after the plan was made: each deletion asks it again
	sup; printf '1\texact-1\t1.4.3,1.4.2,1.4.1,2.0.0\t2027-08-31\n' > "$T/later.tsv"
	"${C}_rel"; echo "cp '$T/later.tsv' '$SUP'" > "$STUB/hook"; "${C}_prune"
	check "prune $C: a release named since the plan is refused" sh -c "[ $_rc -ne 0 ] && grep -q 'refused: .* which exact-support.tsv names' '$T/out'"
	check "prune $C: and nothing after it is deleted" [ "$(grep -cE 'deregister-image|image-version delete|images delete' "$STUB/calls")" = 1 ]
done

# quota-gcp.sh on a full project: deletes what prune-gcp.sh would after the
# release, if that makes room. Row qr has an arm64 and an amd64 image.
qr=qwen3-0.6b-q8_0
qfix() {  # qfix LIMIT VERSION...: these releases are there, and nothing else
	reset; _l=$1; shift
	for v in "$@"; do for a in arm64 amd64; do printf 'tie-qwen3-0-6b-q8-0-v%s-%s\ttie-qwen3-0-6b-q8-0-%s\tREADY\n' "$(echo "$v" | tr . -)" $a $a; done; done > "$STUB/gcloud.images"
	printf 'IMAGES\t%s.0\t%s.0\n' "$_l" $(($# * 2)) > "$STUB/gcloud.quotas"
}
qrun() { runs env EXACT_SUPPORT="$SUP" TODAY=2027-06-01 GCP_PROJECT=p PUBLISH=yes "$@" sh "$D/quota-gcp.sh" "$qr"; }
qgone() { sed -n 's/.*images delete tie-qwen3-0-6b-q8-0-v\([0-9-]*\)-\([a-z0-9]*\) .*/\1:\2/p' "$STUB/calls" | sort | tr '\n' ' '; }
sup
qfix 8 2.0.0 1.9.0 1.8.0; qrun KEEP=3 VERSION=2.1.0
check "quota-gcp: room: nothing is deleted" sh -c "[ $_rc -eq 0 ] && [ -z '$(qgone)' ]"
qfix 6 2.0.0 1.9.0 1.8.0; qrun KEEP=3 VERSION=2.1.0
check "quota-gcp: full: the oldest release goes, as after this one" sh -c "[ $_rc -eq 0 ] && [ '$(qgone)' = '1-8-0:amd64 1-8-0:arm64 ' ]"
qfix 6 2.0.0 1.9.0 1.8.0; qrun KEEP=3 VERSION=2.1.0 PUBLISH=
check "quota-gcp: full, without PUBLISH=yes: only said" sh -c "[ $_rc -eq 0 ] && [ -z '$(qgone)' ] && grep -q '2 images would go now' '$T/out'"
qfix 5 2.0.0 1.9.0 1.8.0; qrun KEEP=3 VERSION=2.1.0
check "quota-gcp: not enough even so: stops, nothing is deleted" sh -c "[ $_rc -eq 1 ] && [ -z '$(qgone)' ] && grep -q 'Nothing was deleted' '$T/out'"
qfix 6 2.0.0 1.9.0 1.8.0; qrun KEEP=4 VERSION=2.1.0
check "quota-gcp: full with what is to stay: stops, nothing is deleted" sh -c "[ $_rc -eq 1 ] && [ -z '$(qgone)' ]"
sup "1 exact-1 1.8.0 2027-08-31"; qfix 6 2.0.0 1.9.0 1.8.0; qrun KEEP=3 VERSION=2.1.0
check "quota-gcp: the oldest is a release with support: stops, nothing is deleted" sh -c "[ $_rc -eq 1 ] && [ -z '$(qgone)' ]"
sup "1 exact-1 1.8.0 2027-08-31"; qfix 8 2.0.0 1.9.0 1.8.0 1.7.0; qrun KEEP=2 VERSION=2.1.0
check "quota-gcp: around a release with support" sh -c "[ $_rc -eq 0 ] && [ '$(qgone)' = '1-7-0:amd64 1-7-0:arm64 1-9-0:amd64 1-9-0:arm64 ' ]"
sup "1 exact-1 1.8.1,1.8.0 2027-08-31"; qfix 6 2.0.0 1.9.0 1.8.0; qrun KEEP=2 VERSION=1.8.1
check "quota-gcp: a fix release of an older line does not cost a newer one its images" sh -c "[ $_rc -eq 1 ] && [ -z '$(qgone)' ]"
qfix 6 2.0.0 1.9.0 1.8.0; qrun KEEP=3 VERSION=2.1.0 EXACT_SUPPORT="$T/none.tsv"
check "quota-gcp: no exact-support.tsv: stops, nothing is deleted" sh -c "[ $_rc -ne 0 ] && [ -z '$(qgone)' ]"

# prune-gcp.sh: images without a family (fix releases) are counted with their row
sup; reset
{ for v in 2-1-0 2-0-0 1-9-0; do printf 'tie-a-v%s-arm64\ttie-a-arm64\tREADY\ntie-b-v%s-arm64\ttie-b-arm64\tREADY\n' $v $v; done
  printf 'tie-a-v1-8-1-arm64\t\tREADY\ntie-b-v1-8-1-arm64\t\tREADY\n'; } > "$STUB/gcloud.images"
runs env KEEP=3 VERSION=2.1.0 GCP_PROJECT=p PUBLISH=yes sh "$D/prune-gcp.sh"
check "prune-gcp: images without a family are ranked with their row's" [ "$(sed -n 's/.*images delete \([^ ]*\) .*/\1/p' "$STUB/calls" | sort | tr '\n' ' ')" = "tie-a-v1-8-1-arm64 tie-b-v1-8-1-arm64 " ]

# prune-amis.sh: GPU images by row and GPU family, apart from the CPU images
gpu_fix() {
	reset
	for v in 0.9.0 0.8.6 0.8.5 0.8.4; do
		ami us-west-2 qwen3-4b-q4_k_m $v amd64 "ami-c$v" available 111122223333 "snap-c$v"
		ami us-west-2 qwen3-4b-q4_k_m $v amd64-nvidia-ga10x "ami-g$v" available 111122223333 "snap-g$v"
	done
	ami us-west-2 qwen3-4b-q4_k_m 0.8.3 amd64-nvidia-ga10x ami-g0.8.3 available 111122223333 snap-g0.8.3 True
	ami us-west-2 qwen3-4b-q4_k_m 0.8.2 amd64-nvidia-ga10x ami-g0.8.2 available 111122223333 snap-g0.8.2 True
	for v in 0.8.6 0.8.4; do ami us-west-2 qwen3-4b-q4_k_m $v amd64-nvidia-ad10x "ami-a$v" available 111122223333 "snap-a$v"; done
	ami us-west-2 qwen3-4b-q4_k_m 0.1.0 amd64-other-thing ami-other
}
gone_amis() { sed -n 's/.*deregister-image .*--image-id \([^ ]*\)$/\1/p' "$STUB/calls" | sort | tr '\n' ' '; }
gpu_fix; runs env KEEP=2 VERSION=0.9.0 PUBLISH=yes sh "$D/prune-amis.sh" us-west-2
check "prune-amis GPU: newest two of each family, the newest public one, and the CPU images apart" [ "$(gone_amis)" = "ami-c0.8.4 ami-c0.8.5 ami-g0.8.2 ami-g0.8.4 ami-g0.8.5 " ]
check "prune-amis GPU: their snapshots too" calls_have "delete-snapshot --region us-west-2 --snapshot-id snap-g0.8.4"
check "prune-amis GPU: another suffix is left alone" out_has "left alone, name not .*amd64-other-thing"
sup "1 exact-1 0.8.4 2027-08-31"; gpu_fix; runs env EXACT_SUPPORT="$SUP" TODAY=2027-06-01 KEEP=2 VERSION=0.9.0 PUBLISH=yes sh "$D/prune-amis.sh" us-west-2
check "prune-amis GPU: a release with support stays, CPU and GPU" [ "$(gone_amis)" = "ami-c0.8.5 ami-g0.8.2 ami-g0.8.5 " ]

# --- newest-release.sh, promote.sh: a fix release moves nothing back -----------
nr() { runs env VERSION="$1" sh "$D/newest-release.sh"; }
reset; printf 'v0.9.0\nv0.10.2\nv0.10.1\nv1.0.0-rc1\nnightly\n' > "$STUB/gh.releases"
nr 0.10.2; check "newest-release: the highest one" [ "$(cat "$T/out")" = yes ]
nr 0.11.0; check "newest-release: not published yet, higher than all" [ "$(cat "$T/out")" = yes ]
nr 0.10.1; check "newest-release: an older one run again" [ "$(cat "$T/out")" = no ]
nr 0.9.1; check "newest-release: 0.10 is higher than 0.9" [ "$(cat "$T/out")" = no ]
nr 1.0.0; check "newest-release: a name with a suffix does not count" [ "$(cat "$T/out")" = yes ]
: > "$STUB/gh.releases"; nr 0.1.0; check "newest-release: the first release" [ "$(cat "$T/out")" = yes ]
rm "$STUB/gh.releases"; nr 9.9.9; check "newest-release: no answer from GitHub: an error, not a yes" sh -c "[ $_rc -ne 0 ] && ! grep -qx yes '$T/out'"
pro() { : > "$STUB/calls"; runs env DIGEST=sha256:aa SKIP_VERIFY=1 VERSION=1.4.4 "$@" sh "$D/promote.sh" qwen3-0.6b-q8_0 server; }
reset; printf 'v1.4.3\n' > "$STUB/gh.releases"; pro
check "promote: the newest release: the moving tags move, on the mirror too" sh -c "[ $_rc -eq 0 ] && [ '$(count 'crane tag')' = 4 ]"
printf 'v1.4.3\nv2.0.0\n' > "$STUB/gh.releases"; pro
check "promote: a fix release of an older line moves no tag" sh -c "[ $_rc -eq 0 ] && ! grep -q 'crane tag' '$STUB/calls' && grep -q 'a newer release than v1.4.4 is out' '$T/out'"
rm "$STUB/gh.releases"; pro
check "promote: GitHub does not say: stops, no tag moved" sh -c "[ $_rc -ne 0 ] && ! grep -q 'crane tag' '$STUB/calls'"
pro NEWEST=yes; check "promote: NEWEST=yes by hand" calls_have "crane tag"
check "promote: no other name" calls_lack "-attest"
pro NEWEST=yes ALSO_ATTEST=1
check "promote ALSO_ATTEST=1: the names of the images with attestation go on, on the mirror too" sh -c "[ $_rc -eq 0 ] && [ '$(count 'crane tag')' = 10 ] && [ '$(count ' server-qwen3-0.6b-q8_0-v1.4.4-attest')' = 2 ]"
check "promote ALSO_ATTEST=1: all of them on the one digest" sh -c "! grep 'crane tag' '$STUB/calls' | grep -qv 'sha256:aa'"
pro NEWEST=yes ALSO_ATTEST=yes; check "promote ALSO_ATTEST=yes: refused" sh -c "[ $_rc -ne 0 ] && ! grep -q 'crane tag' '$STUB/calls'"
# --- GPU containers -----------------------------------------------------------
reset; runs sh "$D/licenses.sh" qwen3-4b-q4_k_m gpu-container "$T/lic-gpu"
check "licenses GPU container: the server's notice and Go's licence" sh -c "[ $_rc -eq 0 ] && grep -q '^HTTP server (/server)' '$T/lic-gpu/NOTICE.TXT' && [ -s '$T/lic-gpu/GO-LICENSE.TXT' ]"
reset; (umask 002; runs sh "$D/licenses.sh" qwen3-4b-q4_k_m gpu-container "$T/lic-002"; [ $_rc -eq 0 ])
check "licenses: nobody but the owner may write to them, whatever the builder's umask is" sh -c "[ -s '$T/lic-002/NOTICE.TXT' ] && [ -z \"\$(find '$T/lic-002' -type f -perm -020)\" ]"
# rows whose container downloads the model: the pin of each, its notice, its licence, and the command that keeps the model
for _r in $(awk -F '\t' '$4 == "fetch" && $10 ~ /container-nvidia-linux/ {print $1}' "$SRC/scripts/dist/models.tsv"); do
	reset; runs sh "$SRC/scripts/dist/fetch-weights.sh" --dry-run "$_r"
	check "fetch-weights: $_r: nothing now, the image downloads it" sh -c "[ $_rc -eq 0 ] && grep -q 'the image downloads https://huggingface.co/.*/resolve/[0-9a-f]\{40\}/.* (sha256 [0-9a-f]\{64\})' '$T/out'"
	reset; runs env PROJECT=tie OWNER=jpr5 COPYRIGHT_NOTICE='Copyright (c) 2026 X' sh "$SRC/scripts/dist/licenses.sh" "$_r" gpu-container "$T/lic-$_r"
	check "licenses: $_r, a GPU container without its model" sh -c "[ $_rc -eq 0 ] && grep -q '^Model file: not in this image' '$T/lic-$_r/NOTICE.TXT' && grep -q '^CA certificates' '$T/lic-$_r/NOTICE.TXT' && ! grep -q '@' '$T/lic-$_r/NOTICE.TXT'"
done
# the file that a row pins is the file whose answers were recorded, on a GPU too (Qwen3.8-27B's aren't: docs/GPU-OPS.md)
runs python3 - "$SRC" <<'PY'
import csv, json, os, sys
top, seen = sys.argv[1], 0
for r in csv.DictReader(open(top + "/scripts/dist/models.tsv"), delimiter="\t"):
    if r["kind"] != "fetch" or "container-nvidia-linux" not in r["forms"].split(",") or r["row"] == "qwen3.8-27b-q4_k_m":
        continue
    pins = [l.rstrip("\n").split("\t") for l in open("%s/scripts/dist/pins/%s.tsv" % (top, r["row"])) if not l.startswith("#") and "\tmtp" not in l]     # (a guessing layer changes no answer)
    text = open("%s/tests/exact/answers/recorded/%s.json" % (top, r["row"])).read()
    if not all(p[1] in text and p[3] in text for p in pins) or "nvidia" not in text.lower():
        sys.exit("%s: not the recorded file, or no GPU gave its answers" % r["row"])
    seen += 1
print(seen, "rows")
PY
check "GPU containers: each row pins the file that ran" out_has "^7 rows"
check "licenses: Nemotron 3.5's own licence" cmp "$T/lic-nemotron-3.5-lightning-30b-a3b-q4_0/WEIGHTS-LICENSE.TXT" "$SRC/licenses/weights-nemotron-3.5-lightning-30b-a3b.txt"
check "licenses: Qwen4's PLE table" grep -q "^PLE table: not in this image" "$T/lic-qwen4-35b-a3b-ud-iq4_xs/NOTICE.TXT"
reset; runs env PROJECT=tie OWNER=jpr5 COPYRIGHT_NOTICE='Copyright (c) 2026 X' sh "$SRC/scripts/dist/licenses.sh" gpt-oss-20b-mxfp4 raw "$T/lic-disk"
check "licenses: a no-OS GPU image carries the model, and says nothing else" sh -c "[ $_rc -eq 0 ] && ! grep -q 'not in this image' '$T/lic-disk/NOTICE.TXT'"
reset; runs env PROJECT=tie OWNER=jpr5 COPYRIGHT_NOTICE='Copyright (c) 2026 X' sh "$SRC/scripts/dist/licenses.sh" nemotron-3-nano-30b-a3b-q4_k_m raw "$T/lic-none"
check "licenses: a row without a disk image: refused" rc_not0
reset; runs env PROJECT=tie OWNER=jpr5 COPYRIGHT_NOTICE='Copyright (c) 2026 X' sh "$SRC/scripts/dist/licenses.sh" qwen4-35b-a3b-ud-iq4_xs raw "$T/lic-disk4"
check "licenses: a no-OS GPU image with two model files names the second" sh -c "[ $_rc -eq 0 ] && grep -q '^PLE table: the model' '$T/lic-disk4/NOTICE.TXT' && ! grep -q 'not in this image\|@' '$T/lic-disk4/NOTICE.TXT'"
reset; runs env FETCH_HERE=1 sh "$SRC/scripts/dist/fetch-weights.sh" --dry-run gpt-oss-20b-mxfp4
check "fetch-weights FETCH_HERE=1: the file itself, for a no-OS GPU image" out_has "^WEIGHTS=.*/gpt-oss-20b-MXFP4.gguf\$"
reset; runs env FETCH_HERE=1 sh "$SRC/scripts/dist/fetch-weights.sh" --dry-run qwen4-35b-a3b-ud-iq4_xs
check "fetch-weights FETCH_HERE=1: a model of two files: both" sh -c "[ $_rc -eq 0 ] && grep -q '^WEIGHTS=.*/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf\$' '$T/out' && grep -q '^PLE=.*/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf\$' '$T/out'"
for _k in gpu gpu-amd-v710; do
	reset; runs env DIGEST=sha256:aa sh "$D/mirror.sh" qwen3-4b-q4_k_m "$_k"
	check "mirror: KIND $_k" calls_have "crane copy ghcr.io/jpr5/tie@sha256:aa public.ecr.aws/alias/tie:$_k-qwen3-4b-q4_k_m-v0.5.0"
	reset
	mkdir -p "$R/build/dist/qwen3-4b-q4_k_m"; echo '{}' > "$R/build/dist/qwen3-4b-q4_k_m/$_k.model.json"
	runs env DIGEST=sha256:aa ACTIONS_ID_TOKEN_REQUEST_URL=https://stub.invalid sh "$D/sign.sh" qwen3-4b-q4_k_m "$_k"
	check "sign: KIND $_k: signed and attested in both registries" sh -c "[ $_rc -eq 0 ] && [ '$(count 'cosign sign ')' = 2 ] && [ '$(count 'cosign attest ')' = 2 ]"
done
runs python3 "$SRC/scripts/gpu/test_check_container.py"
check "GPU containers: check_container.py passes good images and finds each fault" rc_is 0
runs python3 "$SRC/scripts/gpu/test_image_kit.py"
check "GPU containers: image_kit.py gives the same image back" rc_is 0
runs env PATH="$OWN_PATH" python3 "$SRC/scripts/baremetal/test_cleanup.py"      # (with stand-ins of its own, and the real curl)
check "the cloud test rigs delete what they made and nothing else (test_cleanup.py)" rc_is 0
runs python3 "$SRC/docker/test_export_weights.py"
check "export_weights.sh: plain .safetensors names alone (test_export_weights.py)" rc_is 0
runs python3 "$SRC/scripts/dist/check_image_test.py"
check "CPU images: check_image.py passes good images and finds what nobody asked for" rc_is 0
runs python3 "$SRC/scripts/dist/release_test.py"
check "release.yml: when it publishes, and what it plans (release_test.py)" rc_is 0
if command -v mkfs.fat >/dev/null 2>&1 && command -v mcopy >/dev/null 2>&1 && command -v sgdisk >/dev/null 2>&1; then
	runs python3 "$SRC/scripts/dist/share_aws_test.py"
	check "a model stored once at AWS (share_aws_test.py)" rc_is 0
else
	echo "test.sh: share_aws_test.py skipped (needs mkfs.fat, mtools, sgdisk)"
fi
runs python3 "$SRC/scripts/dist/start_images_test.py"
check "start-images.py against a registry on this machine (start_images_test.py)" rc_is 0

# --- tie-program.sh ---------------------------------------------------------
TP="env PROJECT=tie OWNER=jpr5 REGISTRY=ghcr.io VERSION=0.5.0 SOURCE_URL=https://github.com/jpr5/llm.asm"
runs $TP STEPS="build sign upload" MACHINES="m:gpu:aws:f:ami:111122223333=x.json" sh "$SRC/scripts/dist/tie-program.sh" --dry-run m=ghcr.io/jpr5/tie:v1-attest
check "tie-program --dry-run: all steps" rc_is 0
check "tie-program: the images are read before the build" out_has "start-images.py m=ghcr.io/jpr5/tie:v1-attest --machine m:gpu:aws:f:ami:111122223333=x.json"
check "tie-program: a Mac program" out_has "GOOS=darwin GOARCH=arm64 CGO_ENABLED=0 go build"
check "tie-program: a Windows one" out_has "tie-windows-amd64.exe ./cmd/tie"
check "tie-program: signed" out_has "tie-linux-arm64.sigstore.json"
check "tie-program: attached to the release" out_has "gh release upload v0.5.0 --repo jpr5/llm.asm"
check "tie-program --dry-run: the checkout's list is as it was" [ "$(cat "$SRC/server/internal/start/images.json")" = '{"images": []}' ]
check "tie-program: without PARTS the list of parts is not read" sh -c "! grep -q parts.py '$T/out'"
runs $TP PARTS="ghcr.io/o/n:a ghcr.io/o/n:b" sh "$SRC/scripts/dist/tie-program.sh" --dry-run m=ghcr.io/jpr5/tie:v1-attest
check "tie-program PARTS: read from the images" out_has "parts.py ghcr.io/o/n:a ghcr.io/o/n:b"
runs $TP PARTS="$SRC/scripts/dist/repository.json" sh "$SRC/scripts/dist/tie-program.sh" --dry-run m=ghcr.io/jpr5/tie:v1-attest
check "tie-program PARTS: or a file" out_has "repository.json .*server/internal/imagebuild/parts.json"
check "tie-program --dry-run: the checkout's parts are as they were" [ "$(cat "$SRC/server/internal/imagebuild/parts.json")" = '{"parts": []}' ]
runs $TP SPLITTING_SET=/a/set sh "$SRC/scripts/dist/tie-program.sh" --dry-run m=ghcr.io/jpr5/tie:v1-attest
check "tie-program SPLITTING_SET: a tie of its own" out_has "go build .*-tags splitting .*tie-splitting-0.5.0-linux-arm64/tie ./cmd/tie"
check "tie-program SPLITTING_SET: with its server and both engines" out_has "pack tie server-amd64:server engine-amd64-qwen3:asm-llm engine-amd64-qwen35:asm-llm-qwen35 into tie-splitting-linux-amd64.tar.gz"
check "tie-program SPLITTING_SET: the others are built without the tag" [ "$(grep -c -- '-tags splitting' "$T/out")" = 2 ]
runs $TP sh "$SRC/scripts/dist/tie-program.sh" --dry-run
check "tie-program without images: refused" rc_not0
runs $TP NO_IMAGES=1 sh "$SRC/scripts/dist/tie-program.sh" --dry-run
check "tie-program NO_IMAGES=1: builds" rc_is 0

# --- container.sh -----------------------------------------------------------
if sh "$SRC/scripts/gpu/test_container_names.sh" > "$T/out" 2>&1; then check "container.sh: test_container_names.sh" true; else cat "$T/out"; check "container.sh: test_container_names.sh" false; fi

# --- parts.py ---------------------------------------------------------------
if python3 "$SRC/scripts/dist/parts_test.py" > "$T/out" 2>&1; then check "parts.py: parts_test.py" true; else cat "$T/out"; check "parts.py: parts_test.py" false; fi

# --- image-diff.py ----------------------------------------------------------
if python3 "$SRC/scripts/dist/image_diff_test.py" > "$T/out" 2>&1; then check "image-diff.py: image_diff_test.py" true; else cat "$T/out"; check "image-diff.py: image_diff_test.py" false; fi

# --- rehearse.py ------------------------------------------------------------
if python3 "$SRC/scripts/dist/rehearse_test.py" > "$T/out" 2>&1; then check "rehearse.py: rehearse_test.py" true; else cat "$T/out"; check "rehearse.py: rehearse_test.py" false; fi

# --- check-guide.py ---------------------------------------------------------
cg() { runs env MODELS_TSV="$SRC/scripts/dist/models.tsv" ROWS="qwen3-0.6b-q8_0 qwen3-4b-q4_k_m" GPU_ROWS="qwen3-4b-q4_k_m qwen3.5-4b-q4_k_m gpt-oss-20b-mxfp4 gemma-4-26b-a4b-it-ud-q4_k_m qwen3.8-27b-q4_k_m qwen4-35b-a3b-ud-iq4_xs nemotron-3.5-lightning-30b-a3b-q4_0 muse-glimmer-1.5-30b-q4_k gemma-4-31b-it-q4_k_m" \
	ATTEST_ROWS=qwen3-0.6b-q8_0 AMI_ROLE=arn:aws:iam::111122223333:role/x "$@"; }
G="$SRC/scripts/dist/check-guide.py"
cg python3 "$G"
check "check-guide: settings that make every image" rc_is 0
cg ATTEST_ROWS= python3 "$G"
check "check-guide: without DIST_ATTEST_ROWS it stops" rc_is 1
check "check-guide: and says why" out_has "DIST_ATTEST_ROWS is not set"
cg GPU_ROWS="qwen3-4b-q4_k_m qwen3.5-4b-q4_k_m gpt-oss-20b-mxfp4" python3 "$G"
check "check-guide: a GPU container that gpu/README.md names and no row makes stops" sh -c "[ $_rc -eq 1 ] && grep -q 'not in DIST_GPU_ROWS: gemma-4-26b.*qwen4-35b-a3b-ud-iq4_xs\$' '$T/out'"
cg AMI_ROLE= python3 "$G"
check "check-guide: without the AMIs' role it stops" rc_is 1
cg GPU_ROWS=qwen3-4b-q4_k_m python3 "$G"
check "check-guide: a row not in DIST_GPU_ROWS stops" sh -c "[ $_rc -eq 1 ] && grep -q 'no GPU image of qwen3.5-4b-q4_k_m: it is not in' '$T/out'"
cg ROWS=qwen3-0.6b-q8_0 python3 "$G"
check "check-guide: no image for the replay stops" sh -c "[ $_rc -eq 1 ] && grep -q 'no image server-qwen3-4b-q4_k_m' '$T/out'"
sed 's/gpu-nvidia-ga10x,//' "$SRC/scripts/dist/models.tsv" > "$T/fewer.tsv"
cg MODELS_TSV="$T/fewer.tsv" python3 "$G"
check "check-guide: a family that the row lost stops" sh -c "[ $_rc -eq 1 ] && grep -q 'no form gpu-nvidia-ga10x' '$T/out'"
echo 'Nothing here.' > "$T/guide.md"
cg python3 "$G" --guide "$T/guide.md"
check "check-guide: a guide it can't read stops" rc_is 1
cg GPU_CC_ROWS=qwen3-4b-q4_k_m GCP=w python3 "$G"
check "check-guide: the image for a GPU in confidential mode, and a guide that says there is none" sh -c "[ $_rc -eq 1 ] && grep -q 'CONFIDENTIAL-GPU.md and this release' '$T/out'"
grep -v 'No release has this image yet' "$SRC/docs/CONFIDENTIAL-GPU.md" > "$T/cc.md"
cg GPU_CC_ROWS=qwen3-4b-q4_k_m GCP=w python3 "$G" --confidential "$T/cc.md"
check "check-guide: both changed" rc_is 0
cg GPU_CC_ROWS=qwen3-4b-q4_k_m python3 "$G" --confidential "$T/cc.md"
check "check-guide: without Google Cloud it stops" sh -c "[ $_rc -eq 1 ] && grep -q 'DIST_GCP_WIF_PROVIDER is not set' '$T/out'"
cg python3 "$G" --confidential "$T/cc.md"
check "check-guide: a guide that promises it, and no row: stops" sh -c "[ $_rc -eq 1 ] && grep -q 'DIST_GPU_CC_ROWS is not set' '$T/out'"
im() { for x in "$@"; do printf '{"model":"%s","kind":"gpu","cloud":"aws","family":"%s","image":"x"}\n' "${x%:*}" "${x#*:}"; done | jq -s '{images: .}' > "$T/images.json"; }
im qwen3-4b:nvidia-ga10x qwen3-4b:nvidia-ad10x qwen3-4b:nvidia-gb20x qwen3.5-4b:nvidia-ga10x qwen3.5-4b:nvidia-ad10x qwen3.5-4b:nvidia-gb20x
cg python3 "$G" --images "$T/images.json"
check "check-guide --images: all of them are in tie" rc_is 0
im qwen3-4b:nvidia-ga10x qwen3-4b:nvidia-ad10x qwen3-4b:nvidia-gb20x qwen3.5-4b:nvidia-ga10x qwen3.5-4b:nvidia-gb20x
cg python3 "$G" --images "$T/images.json"
check "check-guide --images: one that failed stops" sh -c "[ $_rc -eq 1 ] && grep -q 'no image of qwen3.5-4b-q4_k_m for nvidia-ad10x' '$T/out'"

# --- check-release.sh -------------------------------------------------------
# live PYTHON: what GitHub answers, repository.json after a change to d
live() {
	python3 -c '
import json, sys
d = json.load(open(sys.argv[1]))
exec(sys.argv[2])
json.dump({"description": d["description"], "topics": d["topics"]}, sys.stdout)' "$D/repository.json" "$1" > "$STUB/gh.repo"
}
cr() { runs env GH_REPO=o/r sh "$D/check-release.sh" "$@"; }
printf '# Changelog\n\n## v0.6.0 (December 24, 2026)\n\n## v0.5.10 (December 24, 2026)\n\n- Ten.\n\n## v0.5.0\n\n- No date.\n' > "$R/CHANGELOG.md"
reset; live 'd["topics"].reverse()'
cr
check "check-release: the same description and topics, in another order" rc_is 0
cr v0.5.10
check "check-release: a tag with an entry" rc_is 0
mkdir "$R/changelog.d"; : > "$R/changelog.d/README.md"; : > "$R/changelog.d/work.md"
cr v0.5.10
check "check-release: entries left in changelog.d stop it" sh -c "[ $_rc -eq 1 ] && grep -q 'changelog.d still has work.md' '$T/out'"
rm "$R/changelog.d/work.md"
cr v0.5.1
check "check-release: a tag with no entry stops (0.5.10 is not 0.5.1)" rc_is 1
check "check-release: and says what is missing" out_has 'no entry for v0.5.1: a line "## v0.5.1 (Month D, YYYY)"'
cr v0.6.0
check "check-release: an entry with nothing under it stops" rc_is 1
cr v0.5.0
check "check-release: an entry without a date stops" rc_is 1
live 'd["description"] = "It'"'"'s CPU only"'
cr
check "check-release: another description stops" rc_is 1
check "check-release: with the command that sets it" out_has "gh repo edit o/r --description 'TIE, "
check "check-release: and leaves the topics alone" sh -c "! grep -q -- '-topic' '$T/out'"
live 'd["topics"] = d["topics"][2:] + ["old-one"]'
cr v0.5.1
check "check-release: other topics stop" rc_is 1
check "check-release: with the topics to add and to remove" out_has "gh repo edit o/r --add-topic [a-z0-9-]*,[a-z0-9-]* --remove-topic old-one$"
check "check-release: both problems in one run" out_has "no entry for v0.5.1"
check "check-release: changes nothing on GitHub" calls_lack "repo edit"
live 'pass'; now 1; sup "1 exact-1 1.0.0 2027-08-31"
runs env GH_REPO=o/r EXACT_SUPPORT="$SUP" TODAY=2027-06-01 sh "$D/check-release.sh" v0.5.10
check "check-release: a release of an exact version with support that its line does not name stops" sh -c "[ $_rc -eq 1 ] && grep -q 'add 0.5.10 there first' '$T/out'"
cp "$SRC/server/exact.version" "$R/server/"
rm "$STUB/gh.repo"
cr
check "check-release: no answer from GitHub stops" rc_is 1
check "check-release: and is not taken for a difference" sh -c "! grep -q 'repo edit' '$T/out'"
live 'pass'
cp "$D/repository.json" "$T/repository.json"
python3 -c 'import json, sys; json.dump({"description": "x" * 351, "topics": ["llm"]}, open(sys.argv[1], "w"))' "$D/repository.json"
cr
check "check-release: a description over 350 characters stops" out_has "at most 350 characters, this one has 351"
cp "$T/repository.json" "$D/repository.json"

echo "test.sh: $PASS passed, $FAILED failed"
[ "$FAILED" -eq 0 ]
