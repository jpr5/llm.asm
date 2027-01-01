#!/bin/sh
# verify.sh [--dry-run] IMAGE          verify a container image
# verify.sh [--dry-run] --raw FILE     verify a raw disk image file
#
# What a user runs. IMAGE is any reference (canonical registry or a mirror,
# a tag or @sha256:...). It checks, with cosign:
#   1. the signature over the image digest, made by the project's release
#      workflow (keyless) or by the project's key (COSIGN_PUBKEY=file);
#   2. the signed attestation that names the model inside, and prints it:
#      model, quantization, sha256 of the weights, upstream, licences;
# and then lists the provenance and SBOM attestations buildx attached, if
# docker is at hand. --raw checks FILE against FILE.sha256 and against the
# signature bundles FILE.sigstore.json (of the file; not for one of 12 GB and more) and
# FILE.sha256.sigstore.json (of its checksum, which has its name in it). The checksum
# shows that the download is whole; only a signature shows who made the file, and only
# the second one that it is the file of this name and not another of the same release.
# So without them --raw fails, unless CHECKSUM_ONLY=1 says that the checksum is
# enough (an image you built yourself). Releases before v0.9.4 have only the first for
# most files; that is said, and the name has to do. With a version in FILE's name the signer
# has to be that version's release.
#
# The signer is fixed by SOURCE_URL (or PROJECT and OWNER): the certificate
# must come from SOURCE_URL/.github/workflows/release.yml at a tag v*.
# CERT_IDENTITY_REGEXP overrides that.
#
# VERIFY_WAIT=SECONDS (default 0): a registry that has only just received the
# signature or the attestation may answer "not there" for a while (ECR Public
# did, for minutes, after mirror.sh and sign.sh). With VERIFY_WAIT the check
# is repeated, after 5 s, 10 s, 20 s and then every 30 s, until that much
# time was spent waiting, but only while cosign says nothing is there yet
# (no signatures found; no attestations at all; the digest not found; HTTP
# 429 or 5xx; a timeout). A signature or attestation that is there and does
# not verify (another signer, a bad signature, another predicate type) fails
# at once. VERIFY_BACKOFF sets the first pause (seconds).
# The same with cosign alone:
#   cosign verify IMAGE \
#     --certificate-identity-regexp '^https://github\.com/OWNER/PROJECT/\.github/workflows/release\.yml@refs/tags/v' \
#     --certificate-oidc-issuer https://token.actions.githubusercontent.com
. "$(dirname "$0")/config.sh"
set -f                          # (the signer is a pattern for cosign, not one for files that lie here)
MODE=image
if [ "${1:-}" = --raw ]; then MODE=raw; shift; fi
[ $# -eq 1 ] || die "usage: verify.sh [--dry-run] IMAGE | --raw FILE"
if [ -z "${SOURCE_URL:-}" ]; then dist_names; fi
VERSION_IN=""
if [ "$MODE" = raw ] && [ -z "${CERT_IDENTITY_REGEXP:-}" ]; then
	VERSION_IN=$(basename -- "$1" | sed -n 's/.*-v\([0-9][0-9]*\.[0-9][0-9]*\.[0-9][0-9]*\)[-.].*/\1/p')
	cert_identity
	[ -z "$VERSION_IN" ] || CERT_IDENTITY_REGEXP="^$(printf '%s/%s@refs/tags/v%s' "$SOURCE_URL" "$RELEASE_WORKFLOW" "$VERSION_IN" | sed 's/[.]/\\./g')\$"
fi
cert_identity
if [ -n "${COSIGN_PUBKEY:-}" ]; then
	IDARGS="--key $COSIGN_PUBKEY${COSIGN_NO_LOG:+ --insecure-ignore-tlog=true}"     # (COSIGN_NO_LOG=1: a rehearsal's key, not in the public log)
else
	IDARGS="--certificate-identity-regexp $CERT_IDENTITY_REGEXP --certificate-oidc-issuer $CERT_ISSUER"
fi

# blob BUNDLE FILE IDENTITY...: cosign's status alone doesn't do, it has to say that it verified the file
blob() {
	_b=$1 _f=$2; shift 2
	if [ -n "$DRY_RUN" ]; then run cosign verify-blob --bundle "$_b" "$@" "$_f"; return; fi
	_said=$(cosign verify-blob --bundle "$_b" "$@" "$_f" 2>&1) || { printf '%s\n' "$_said" >&2; die "$_f: not signed by the expected signer"; }
	printf '%s\n' "$_said" | grep -qx 'Verified OK' || { printf '%s\n' "$_said" >&2; die "$_f: cosign did not say that it verified it"; }
	say "$_f: signature ok"
}

if [ "$MODE" = raw ]; then
	F=$1
	case $F in -*) F="./$F" ;; esac     # (or a tool below would take it for an option)
	[ -f "$F" ] || die "no such file: $F"
	[ -f "$F.sha256" ] || die "no $F.sha256 beside the image"
	WANT=$(cut -d ' ' -f 1 < "$F.sha256")
	GOT=$(sha256_of "$F")
	[ "$WANT" = "$GOT" ] || die "$F: sha256 is $GOT, $F.sha256 says $WANT"
	say "$F: sha256 $GOT matches"
	NAME=$(basename -- "$F")
	_n=$(sed -n '1s/^[0-9a-f]*  //p' "$F.sha256")
	[ "$_n" = "$NAME" ] || die "$F.sha256 is the checksum of $_n"     # (another image of the same signer)
	if [ -f "$F.sigstore.json" ] || [ -f "$F.sha256.sigstore.json" ]; then
		need_tool cosign
		if [ -f "$F.sigstore.json" ]; then
			# shellcheck disable=SC2086
			blob "$F.sigstore.json" "$F" $IDARGS
		fi
		if [ -f "$F.sha256.sigstore.json" ]; then
			# shellcheck disable=SC2086
			blob "$F.sha256.sigstore.json" "$F.sha256" $IDARGS
		elif [ "${CHECKSUM_ONLY:-}" = 1 ] || printf '%s\n' "$NAME" | sed -n 's/.*-v\([0-9]*\)\.\([0-9]*\)\.\([0-9]*\)[-.].*/\1 \2 \3/p' |
			awk '{old = $1 * 1000000 + $2 * 1000 + $3 < 9004} END {exit !old}'; then
			say "$F: no $NAME.sha256.sigstore.json beside it: the signature shows whose file it is, and not that it's the one of this name"
		else
			die "$F: signed, but nothing signed says that it is $NAME: get $NAME.sha256.sigstore.json too"
		fi
	elif [ "${CHECKSUM_ONLY:-}" = 1 ]; then
		say "$F: no signature bundle ($F.sigstore.json) beside it: checksum only, which does not show who made it"
	else
		die "$F: no signature bundle beside it, so nothing shows who made it: get $F.sigstore.json too (CHECKSUM_ONLY=1: the checksum is enough)"
	fi
	exit 0
fi

REF=$1
case $REF in ""|-*|*[!A-Za-z0-9:/@._-]*) die "'$REF' is no image reference" ;; esac
need_tool cosign
: "${VERIFY_WAIT:=0}" "${VERIFY_BACKOFF:=5}"
case $VERIFY_WAIT$VERIFY_BACKOFF in *[!0-9]*) die "VERIFY_WAIT and VERIFY_BACKOFF are whole seconds" ;; esac
T0=$(date +%s) SLEPT=0
PAUSE=$VERIFY_BACKOFF
[ "$PAUSE" -gt 0 ] || PAUSE=1
TMPD=$(mktemp -d "${TMPDIR:-/tmp}/verify.XXXXXX")
trap 'rm -rf "${TMPD:?}"' EXIT

# not_yet FILE: does cosign's error output say only that nothing is there
# (yet)? cosign 3 finds a signature or attestation of its own format as a
# referrer of the image and one of cosign 2's by its tag (.sig, .att):
#   "no signatures found"                 neither
#   "no valid bundles exist in registry"  neither, or listed but not to be read
#                                         yet; cosign says it before it looks at
#                                         any signer (GetBundles)
#   "no matching attestations: "          neither, with no reason after it (with
#                                         a reason it is one that did not verify)
#   "none of the attestations matched the predicate type: T, found: S", S only
#   cosign's own type for a signature     the signature is there and verified,
#                                         the attestation is not there
#   "no matching signatures exist"        the other way round
#   "image tag not found"                 the registry does not know the digest
SIGNED=https://sigstore.dev/cosign/sign/v1
not_yet() {
	grep -q 'no signatures found\|no matching signatures exist\|no valid bundles exist in registry' "$1" && return 0
	grep -q 'no matching attestations: *$' "$1" && return 0
	grep -q "none of the attestations matched the predicate type: .*, found: $SIGNED\(,$SIGNED\)*\$" "$1" && return 0
	grep -q 'image tag not found\|MANIFEST_UNKNOWN' "$1" && return 0
	grep -qi 'status code 5[0-9][0-9]\|status code 429\|TOOMANYREQUESTS\|i/o timeout\|TLS handshake timeout\|connection reset by peer' "$1" && return 0
	return 1
}
# check WHAT CMD...: run CMD (stdout to $TMPD/out); while it fails with "not
# there yet" and VERIFY_WAIT allows, wait and run it again
check() {
	_what=$1; shift
	while :; do
		"$@" > "$TMPD/out" 2> "$TMPD/err" && return 0
		if ! not_yet "$TMPD/err"; then
			sed 's/^/    /' "$TMPD/err" >&2
			die "$REF: $_what"
		fi
		WAITED=$(($(date +%s) - T0)); [ "$WAITED" -ge "$SLEPT" ] || WAITED=$SLEPT       # (what cosign took counts, too)
		if [ "$WAITED" -ge "$VERIFY_WAIT" ]; then
			sed 's/^/    /' "$TMPD/err" >&2
			if [ "$VERIFY_WAIT" -gt 0 ]; then die "$REF: $_what (still not there after waiting ${WAITED} s)"; fi
			die "$REF: $_what"
		fi
		[ $((WAITED + PAUSE)) -le "$VERIFY_WAIT" ] || PAUSE=$((VERIFY_WAIT - WAITED))
		say "$REF: not there yet ($(grep -v '^$' "$TMPD/err" | tail -n 1 | cut -c 1-160)); again in ${PAUSE} s"
		sleep "$PAUSE"
		SLEPT=$((SLEPT + PAUSE))
		PAUSE=$((PAUSE * 2)); [ "$PAUSE" -le 30 ] || PAUSE=30
	done
}

if [ -n "$DRY_RUN" ]; then
	# shellcheck disable=SC2086
	run cosign verify $IDARGS "$REF"
	# shellcheck disable=SC2086
	run cosign verify-attestation --type "$ATTEST_TYPE" $IDARGS "$REF"
	say "+ print the model attestation's predicate"
	[ "$VERIFY_WAIT" -eq 0 ] || say "# each is tried again for up to $VERIFY_WAIT s while the registry says it is not there yet"
else
	# shellcheck disable=SC2086
	check "no valid signature by the expected signer" cosign verify $IDARGS "$REF"
	say "$REF: signature ok"
	# shellcheck disable=SC2086
	check "no model attestation by the expected signer" cosign verify-attestation --type "$ATTEST_TYPE" $IDARGS "$REF"
	python3 -c '
import base64, json, sys
n = 0
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    p = json.loads(base64.b64decode(json.loads(line)["payload"])).get("predicate", {})
    if isinstance(p, dict) and "Data" in p and len(p) <= 2:   # cosign wraps a custom predicate
        try: p = json.loads(p["Data"])
        except (TypeError, ValueError): pass
    print(json.dumps(p, indent=2, sort_keys=True)); n += 1
sys.exit(0 if n else 1)' < "$TMPD/out" || die "$REF: no model attestation by the expected signer"
	say "$REF: model attestation ok"
fi
if command -v docker >/dev/null 2>&1; then
	run docker buildx imagetools inspect "$REF" --format '{{ range $p, $v := .Provenance }}{{ $p }}: provenance {{ end }}{{ range $p, $v := .SBOM }}{{ $p }}: sbom {{ end }}' || true
fi
