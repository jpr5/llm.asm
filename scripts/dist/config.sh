# config.sh -- settings shared by the distribution scripts (sourced).
# Nothing here talks to a registry or a cloud. docs/DISTRIBUTION.md has the plan.
#
# No name, account or registry is built in. They come from the environment
# or from config.local.sh beside this file, which git ignores:
#   PROJECT           project name: image names, file names, cloud resource names
#   OWNER             account or organisation on the canonical registry
#   REGISTRY          canonical registry host (default ghcr.io)
#   IMAGE_NAME        repository name on the registry (default $PROJECT)
#   SOURCE_URL        source repository URL (default https://github.com/$OWNER/$PROJECT)
#   VERSION           engine version without the v (default: from the tag v* on HEAD)
#   MIRRORS           mirror repositories, space separated, e.g.
#                     "public.ecr.aws/ALIAS/NAME docker.io/ACCOUNT/NAME"
#   COPYRIGHT_NOTICE  copyright line for this project's own code in the notices
#   LABEL_NS          prefix of the model labels (default io.github.$OWNER.$PROJECT)
# Every script takes --dry-run as its first argument: it prints the commands
# that change something instead of running them.
set -eu

DIST=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$DIST/../.." && pwd)
# shellcheck source=/dev/null
[ -f "$DIST/config.local.sh" ] && . "$DIST/config.local.sh"

DRY_RUN=${DRY_RUN:-}
if [ "${1:-}" = --dry-run ]; then DRY_RUN=1; shift; fi

die() { echo "$(basename "$0"): $*" >&2; exit 1; }
# shellcheck source=scripts/dist/cfg.sh
. "$DIST/cfg.sh"
# shellcheck source=scripts/clock.sh
. "$REPO/scripts/clock.sh"
say() { printf '%s\n' "$*"; }

# q WORD...: the words quoted for a shell, on one line
q() {
	_out=""
	for _w in "$@"; do
		case $_w in
		*[!A-Za-z0-9_./:=@%+,-]*|"") _w="'$(printf '%s' "$_w" | sed "s/'/'\\\\''/g")'" ;;
		esac
		_out="$_out${_out:+ }$_w"
	done
	printf '%s\n' "$_out"
}
# run CMD...: run it, or under --dry-run print it
run() {
	if [ -n "$DRY_RUN" ]; then printf '+ %s\n' "$(q "$@")"; else "$@"; fi
}
# retry CMD...: run it again when it fails (scripts/ci/retry.sh): for a
# transfer or a registry call that may safely run twice
retry() {
	if [ -n "$DRY_RUN" ]; then run "$@"; else sh "$REPO/scripts/ci/retry.sh" "$@"; fi
}
# have TOOL: is it on the PATH (under --dry-run a missing tool is only reported)
need_tool() {
	command -v "$1" >/dev/null 2>&1 && return 0
	if [ -n "$DRY_RUN" ]; then say "# note: $1 is not installed here"; return 0; fi
	die "$1 is needed${2:+ ($2)}"
}
need_var() {
	eval "_v=\${$1:-}"
	[ -n "$_v" ] || die "set $1: $2 (environment or scripts/dist/config.local.sh)"
}

# names: lower case, no spaces
check_name() {
	case $2 in
	""|*[!a-z0-9._/-]*) die "$1='$2' must be lower-case letters, digits, . _ - only" ;;
	esac
}

dist_names() {
	need_var PROJECT "the project name"
	need_var OWNER "the account or organisation on the registry"
	: "${REGISTRY:=ghcr.io}"
	: "${IMAGE_NAME:=$PROJECT}"
	: "${SOURCE_URL:=https://github.com/$OWNER/$PROJECT}"
	: "${LABEL_NS:=io.github.$OWNER.$PROJECT}"
	: "${MIRRORS:=}"
	check_name PROJECT "$PROJECT"; check_name OWNER "$OWNER"
	check_name REGISTRY "$REGISTRY"; check_name IMAGE_NAME "$IMAGE_NAME"
	IMAGE_REPO="$REGISTRY/$OWNER/$IMAGE_NAME"
	for _m in $MIRRORS; do check_name MIRRORS "$_m"; done
}

# the version: $VERSION, or the tag v* that points at HEAD
dist_version() {
	if [ -z "${VERSION:-}" ]; then
		VERSION=$(git -C "$REPO" describe --tags --exact-match --match 'v[0-9]*' HEAD 2>/dev/null || true)
		VERSION=${VERSION#v}
	fi
	[ -n "$VERSION" ] || die "set VERSION (e.g. 0.1.0): HEAD carries no tag v*"
	case $VERSION in
	v*) die "VERSION is given without the v" ;;
	[0-9]*.[0-9]*.[0-9]*) ;;
	*) die "VERSION='$VERSION' is not MAJOR.MINOR.PATCH[-suffix]" ;;
	esac
	case $VERSION in *[!A-Za-z0-9.-]*) die "VERSION='$VERSION' has a character a tag cannot carry" ;; esac
}
# the commit an artifact is built from; a build from a changed tree is refused
dist_revision() {
	REVISION=$(git -C "$REPO" rev-parse HEAD)
	if [ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]; then
		[ -n "${ALLOW_DIRTY:-}" ] || [ -n "$DRY_RUN" ] || die "the tree has uncommitted changes (ALLOW_DIRTY=1 to build anyway)"
		REVISION="$REVISION-dirty"
	fi
}

# row ROW: the fields of scripts/dist/models.tsv as R_MODEL R_QUANT R_KIND
# R_ARCH R_UPSTREAM R_REVISION R_EXTRA R_PLATFORMS R_FORMS R_SHIP.
# MODELS_TSV names another file of the same columns: tie build writes
# one row there for a model of the user's own (kind user).
row() {
	ROW=${1:?the model row (first column of scripts/dist/models.tsv)}
	_tsv=${MODELS_TSV:-$DIST/models.tsv}
	[ -f "$_tsv" ] || die "MODELS_TSV=$_tsv is not a file"
	_line=$(awk -F '\t' -v r="$ROW" 'NR > 1 && $1 == r' "$_tsv")
	[ -n "$_line" ] || die "no row '$ROW' in $_tsv; rows: $(awk -F '\t' 'NR > 1 {printf "%s ", $1}' "$_tsv")"
	_tab=$(printf '\t')
	IFS=$_tab read -r _r R_MODEL R_QUANT R_KIND R_ARCH R_UPSTREAM R_REVISION R_EXTRA R_PLATFORMS R_FORMS R_SHIP <<EOF
$_line
EOF
	[ "$R_REVISION" = unpinned ] && R_REVISION=""
	[ "$R_EXTRA" = - ] && R_EXTRA=""
	WORK="$REPO/build/dist/$ROW"
	return 0
}
# gguf_pin: the one file of a gguf or fetch row, from scripts/dist/pins/ROW.tsv:
# a line REPOSITORY COMMIT FILE SHA256 [SIZE], REPOSITORY the row's
# extra_upstream. Sets PIN_REPO PIN_COMMIT PIN_FILE PIN_SHA PIN_SIZE (empty if
# not given) and PIN_URL; returns 1 when the row has no pin file. A fetch
# row's FILE may have its folder in the repository (PIN_FILE is without it),
# and a row can have further files, each a line with the same fields (any repository, FILE with its folder there, SIZE required)
# and a word as the sixth: `ple`, a Qwen4 model's PLE table, and `mtp` or `mtp-cpu`, the model's guessing layer (mtp-cpu: for
# the CPU engines' images alone).  Sets PLE_REPO PLE_COMMIT PLE_FILE (without the folder) PLE_SHA TIE_PLE_SIZE TIE_PLE_URL, and
# MTP_REPO .. TIE_MTP_URL and MTP_FOR (all, or cpu), empty for a row without one.
gguf_pin() {
	_pins="$DIST/pins/$ROW.tsv"
	[ -f "$_pins" ] || return 1
	_n=0; _np=0; _nm=0; _tab=$(printf '\t'); _l=""; _p=""; _m=""
	PLE_REPO="" PLE_COMMIT="" PLE_FILE="" PLE_SHA="" TIE_PLE_SIZE="" TIE_PLE_URL=""
	MTP_REPO="" MTP_COMMIT="" MTP_FILE="" MTP_SHA="" TIE_MTP_SIZE="" TIE_MTP_URL="" MTP_FOR=""
	while IFS=$_tab read -r PIN_REPO PIN_COMMIT PIN_FILE PIN_SHA PIN_SIZE _more; do
		case $PIN_REPO in ""|"#"*) continue ;; esac
		case $_more in
		ple) _np=$((_np + 1)); _p="$PIN_REPO$_tab$PIN_COMMIT$_tab$PIN_FILE$_tab$PIN_SHA$_tab$PIN_SIZE"; continue ;;
		mtp|mtp-cpu) _nm=$((_nm + 1)); [ "$_more" = mtp ] && MTP_FOR=all || MTP_FOR=cpu; _m="$PIN_REPO$_tab$PIN_COMMIT$_tab$PIN_FILE$_tab$PIN_SHA$_tab$PIN_SIZE"; continue ;;
		esac
		[ -z "$_more" ] || die "$_pins: more than five fields in the line of $PIN_FILE"
		_n=$((_n + 1)); _l="$PIN_REPO$_tab$PIN_COMMIT$_tab$PIN_FILE$_tab$PIN_SHA$_tab$PIN_SIZE"
	done < "$_pins"
	[ "$_n" -eq 1 ] || die "$_pins: a $R_KIND row pins exactly one file ($_n lines)"
	IFS=$_tab read -r PIN_REPO PIN_COMMIT PIN_FILE PIN_SHA PIN_SIZE <<EOF
$_l
EOF
	[ "$PIN_REPO" = "$R_EXTRA" ] || die "$_pins: $PIN_REPO is not the row's extra_upstream ($R_EXTRA)"
	case $PIN_COMMIT in *[!0-9a-f]*|"") die "$_pins: commit is not 40 hex digits" ;; esac
	[ ${#PIN_COMMIT} -eq 40 ] || die "$_pins: commit is not 40 hex digits"
	case $R_KIND:$PIN_FILE in
	fetch:|fetch:/*|fetch:*/|fetch:.*|fetch:*/.*|fetch:*//*|fetch:*[!A-Za-z0-9._/-]*) die "$_pins: '$PIN_FILE' is not a file of a repository" ;;
	fetch:*) ;;
	*:|*/*|*:.*) die "$_pins: '$PIN_FILE' is not a plain file name" ;;
	esac
	case $PIN_SHA in *[!0-9a-f]*|"") die "$_pins: $PIN_FILE: sha256 is not 64 hex digits" ;; esac
	[ ${#PIN_SHA} -eq 64 ] || die "$_pins: $PIN_FILE: sha256 is not 64 hex digits"
	case $PIN_SIZE in *[!0-9]*) die "$_pins: $PIN_FILE: size is not a number of bytes" ;; esac
	PIN_URL="${HF_ENDPOINT:-https://huggingface.co}/$PIN_REPO/resolve/$PIN_COMMIT/$PIN_FILE"
	PIN_FILE=${PIN_FILE##*/}
	if [ "$_np" -gt 0 ]; then
		{ [ "$_np" -eq 1 ] && [ "$R_KIND" = fetch ]; } || die "$_pins: one ple line, and only in a fetch row"
		further ple "$_p"
		PLE_REPO=$_repo PLE_COMMIT=$_commit PLE_FILE=$_file PLE_SHA=$_sha TIE_PLE_SIZE=$_size TIE_PLE_URL=$_url
		[ "$PLE_FILE" != "$PIN_FILE" ] || die "$_pins: the model and its PLE table have one file name"
	fi
	if [ "$_nm" -gt 0 ]; then
		{ [ "$_nm" -eq 1 ] && [ "$R_KIND" = fetch ]; } || die "$_pins: one mtp line, and only in a fetch row"
		further mtp "$_m"
		MTP_REPO=$_repo MTP_COMMIT=$_commit MTP_FILE=$_file MTP_SHA=$_sha TIE_MTP_SIZE=$_size TIE_MTP_URL=$_url
		case $MTP_FILE in "$PIN_FILE"|"$PLE_FILE") die "$_pins: the model and its guessing layer have one file name" ;; esac
	fi
	return 0
}
# further WORD LINE: the fields of a further file's line, checked: _repo _commit _file (without its folder) _sha _size _url
further() {
	IFS=$_tab read -r _repo _commit _file _sha _size <<EOF
$2
EOF
	case $_repo in
	/*|*/|*..*|*/*/*|*[!A-Za-z0-9._/-]*) die "$_pins: $1: '$_repo' is not a repository" ;;
	*/*) ;;
	*) die "$_pins: $1: '$_repo' is not a repository" ;;
	esac
	case $_commit in *[!0-9a-f]*|"") die "$_pins: $1: commit is not 40 hex digits" ;; esac
	[ ${#_commit} -eq 40 ] || die "$_pins: $1: commit is not 40 hex digits"
	case $_file in ""|/*|*/|.*|*/.*|*//*|*[!A-Za-z0-9._/-]*) die "$_pins: $1: '$_file' is not a file of a repository" ;; esac
	case $_sha in *[!0-9a-f]*|"") die "$_pins: $1: sha256 is not 64 hex digits" ;; esac
	[ ${#_sha} -eq 64 ] || die "$_pins: $1: sha256 is not 64 hex digits"
	case $_size in *[!0-9]*|"") die "$_pins: $1: size is not a number of bytes" ;; esac
	_url="${HF_ENDPOINT:-https://huggingface.co}/$_repo/resolve/$_commit/$_file"
	_file=${_file##*/}
}
# weights_license: the licence of the row's weights, as the labels name it
weights_license() {
	case $R_KIND:$R_MODEL in
	user:*) echo LicenseRef-Weights ;;               # /licenses/WEIGHTS-LICENSE.TXT, the owner's
	*:nemotron-3-nano-*) echo LicenseRef-NVIDIA-Nemotron-Open-Model-License ;;
	*:nemotron-3.5-*) echo LicenseRef-OpenMDW-1.1 ;;
	*) echo Apache-2.0 ;;
	esac
}
has_form() { case ",$R_FORMS," in *",$1,"*) return 0 ;; esac; return 1; }

sha256_of() { sha256sum "$1" | cut -d ' ' -f 1; }

# tags of one image: T_VERSION is never moved, T_MOVING follow the newest release
tags() {  # tags KIND
	T_VERSION="$1-$ROW-v$VERSION"
	T_MOVING="$1-$ROW"
	[ "$R_QUANT" = q8_0 ] && T_MOVING="$T_MOVING $1-$R_MODEL"
	return 0
}

# digest KIND: DIGEST and REFS (canonical first, then the mirrors) of the
# image build-push.sh pushed for the current row
digest() {
	if [ -n "${DIGEST:-}" ]; then :
	elif [ -s "$WORK/$1.digest" ]; then DIGEST=$(cat "$WORK/$1.digest")
	elif [ -n "$DRY_RUN" ]; then DIGEST="sha256:DIGEST-OF-$1-$ROW"
	else die "no $WORK/$1.digest: run build-push.sh $ROW $1 first (or DIGEST=sha256:...)"
	fi
	REFS="$IMAGE_REPO@$DIGEST"
	for _m in $MIRRORS; do REFS="$REFS $_m@$DIGEST"; done
}

# tag_there REF: HAVE, the digest behind the tag (docker buildx); returns 1 when
# the registry says that there is none, of this very reference. Anything else, a login
# that isn't given among it, is tried again and then stops the script: a tag
# that could not be read is not free
tag_there() {
	_e=$(mktemp "${TMPDIR:-/tmp}/tag-there.XXXXXX")
	for _p in 5 10 20 0; do
		if HAVE=$(docker buildx imagetools inspect "$1" --format '{{.Manifest.Digest}}' 2> "$_e") && [ -n "$HAVE" ]; then rm -f "$_e"; return 0; fi
		if grep -qxF -e "ERROR: $1: not found" -e "$1: not found" "$_e"; then rm -f "$_e"; return 1; fi
		[ "$_p" = 0 ] || sleep "$_p"
	done
	cat "$_e" >&2; rm -f "$_e"
	die "cannot tell whether $1 exists"
}

# signing identity. Keyless: the certificate names the workflow that signed.
#   COSIGN_KEY     a key reference for cosign sign --key (file, KMS URI): signing with a key
#   COSIGN_PUBKEY  the public key for verification with a key
#   CERT_IDENTITY_REGEXP, CERT_ISSUER   what a keyless certificate must say
cert_identity() {
	: "${CERT_ISSUER:=https://token.actions.githubusercontent.com}"
	: "${RELEASE_WORKFLOW:=.github/workflows/release.yml}"
	if [ -z "${CERT_IDENTITY_REGEXP:-}" ]; then
		CERT_IDENTITY_REGEXP="^$(printf '%s/%s' "$SOURCE_URL" "$RELEASE_WORKFLOW" | sed 's/[.]/\\./g')@refs/tags/v[0-9].*\$"
	fi
	: "${ATTEST_TYPE:=$SOURCE_URL/attestations/model/v1}"
}

# --- cloud publication (publish-aws.sh, publish-azure.sh, publish-gcp.sh) ---
# cap VAR CMD...: VAR=$(CMD); under --dry-run print CMD and set VAR to <VAR>
cap() {
	_var=$1; shift
	if [ -n "$DRY_RUN" ]; then
		printf '+ %s=$(%s)\n' "$_var" "$(q "$@")"
		eval "$_var='<$_var>'"
	else
		_val=$("$@") || die "failed: $(q "$@")"
		eval "$_var=\$_val"
	fi
}
# What a publish script has made, in IDS (default IMG.ids.txt): one line for each image, with the id that the cloud gave it and the sha256 of the raw
# image that it was made of.  Run again after a failure, a script takes up an image only if it stands here.  Its name, its description and its tags
# are no sign: whoever may make images in the account writes them.  The release workflow hands the file from one attempt of a job to the next
# kept CLOUD PLACE NAME ID: is it one that was made here, of this raw image?   keep CLOUD PLACE NAME ID: from now on it is
kept() { : "${IDS:=$IMG.ids.txt}"; [ -f "$IDS" ] && grep -qxF "$1 $2 $3 $4 $ISHA" "$IDS"; }
keep() {
	[ -z "$DRY_RUN" ] || return 0
	: "${IDS:=$IMG.ids.txt}"
	mkdir -p "$(dirname "$IDS")" && printf '%s\n' "$1 $2 $3 $4 $ISHA" >> "$IDS" || die "$3 was made, $4, and can't be written down in $IDS"
}
# not_ours CLOUD PLACE NAME ID: the end, for an image of the name that isn't there
not_ours() {
	die "$2: $3 exists as $4, and $IDS doesn't have it, made of this raw image (sha256 $ISHA): somebody else can have made it, or an earlier release run. Delete it first to publish it again; or, if you know that it was made of this image, write it down: echo '$1 $2 $3 $4 $ISHA' >> $IDS"
}
# a name a cloud accepts: lower-case letters, digits and hyphens
safe() { printf '%s' "$1" | tr 'A-Z._' 'a-z--' | tr -cd 'a-z0-9-'; }

# cfg_gate IMG: refuse an image whose LLM.CFG must not go public. Under
# VISIBILITY=public (the default) these are refused: an api_key= line (a secret
# in the image), a key that no image knows, metadata=off without a token (the API would be open to
# whoever reaches the port), metadata_addr= (a test setting). An image whose
# LLM.CFG cannot be read is refused too. CR counts as a line end, as in
# platform/cfg.s. And so is one with anything but zeros where no file is: an
# earlier LLM.CFG with a token could be there (fat-rest.py).
cfg_gate() {
	: "${VISIBILITY:=public}"
	_raw=$(MTOOLS_SKIP_CHECK=1 mtype -i "$1@@1048576" ::/LLM.CFG 2>/dev/null) || die "$1: cannot read LLM.CFG (mtools)"
	_cfg=$(printf '%s\n' "$_raw" | tr '\r' '\n')
	printf '%s\n' "$_cfg" | cfg_known || exit 1
	if printf '%s\n' "$_cfg" | grep -q '^api_key='; then
		[ "$VISIBILITY" = private ] || die "$1 has an api_key= line in LLM.CFG: an image with a secret is never made public (VISIBILITY=private for your own account)"
	elif printf '%s\n' "$_cfg" | grep -q '^metadata=off'; then
		[ "$VISIBILITY" = private ] || die "$1 has metadata=off and no token: its API would be open to whoever reaches the port; such an image is not made public"
		say "# note: LLM.CFG has metadata=off and no token: the API of this image is open to whoever reaches its port"
	fi
	if printf '%s\n' "$_cfg" | grep -q '^metadata_addr='; then
		[ "$VISIBILITY" = private ] || die "$1 has metadata_addr= in LLM.CFG (a test setting): not made public"
	fi
	if [ "$VISIBILITY" = public ]; then
		python3 "$DIST/fat-rest.py" check "$1" || die "$1 has more on its disk than its files, an earlier LLM.CFG perhaps: not made public. Build it again, or clear it (fat-rest.py clear)"
	fi
	if printf '%s\n' "$_cfg" | grep -q '^trace=1'; then say "# note: LLM.CFG has trace=1 (verbose console)"; fi
	return 0
}

# raw_arch: RAW_ARCH, the raw image's architecture: arm64 (default) or amd64,
# as in the file name; AWS_ARCH its name on AWS. The row must list the
# platform linux/RAW_ARCH.
raw_arch() {
	: "${RAW_ARCH:=arm64}"
	case $RAW_ARCH in
	arm64) AWS_ARCH=arm64 ;;
	amd64) AWS_ARCH=x86_64 ;;
	*) die "RAW_ARCH is arm64 or amd64" ;;
	esac
	case ",$R_PLATFORMS," in *",linux/$RAW_ARCH,"*) ;; *) die "row $ROW has no linux/$RAW_ARCH platform ($R_PLATFORMS)" ;; esac
	# ATTEST=1: the image for confidential VMs, which proves what it runs (Azure, and Google
	# Cloud's Intel TDX; docs/ATTESTATION.md "The bare metal image"). Its names end in
	# -attest. A GPU image attests on AWS as it is
	case ${ATTEST:=0} in
	0) ;;
	1) [ "$RAW_ARCH" = amd64 ] && [ -z "${GPU_FAMILY:-}" ] || die "ATTEST=1: the raw image for confidential VMs is amd64, without a GPU (RAW_ARCH=$RAW_ARCH)"
	   GPU_SUFFIX="-attest" ;;
	*) die "ATTEST is 0 or 1" ;;
	esac
	noos_https
	# an image without HTTPS says so in its names: no release has one
	[ "$NOOS_HTTPS" = 1 ] || GPU_SUFFIX="$GPU_SUFFIX-http"
}

# noos_https: NOOS_HTTPS, whether a no-OS image has HTTPS of its own (shared/tls), on port
# 8443: all have. NOOS_HTTPS=0: an image without, on HTTP_PORT (8080).
# SCHEME and PORT: where such an image answers.
noos_https() {
	: "${NOOS_HTTPS:=1}"
	case $NOOS_HTTPS in
	0) SCHEME=http PORT=${HTTP_PORT:-8080} ;;
	1) SCHEME=https PORT=${HTTP_PORT:=8443} ;;
	*) die "NOOS_HTTPS is 0 or 1" ;;
	esac
	export NOOS_HTTPS
}

# gpu_family: GPU_FAMILY (unset: a CPU raw image), the GPU family of a no-OS
# GPU image (tie build --row ROW --form gpu --gpu FAMILY): the row
# must list the form gpu-FAMILY in models.tsv. Such an image is x86-64 only
# (RAW_ARCH=amd64); GPU_SUFFIX is -FAMILY, the end of its file and AMI names
# (PROJECT-ROW-vVERSION-amd64-FAMILY), and RAW_DIR the folder tie puts it in.
# nvidia-gb20x-cc is Google Cloud's RTX PRO 6000 in confidential mode (docs/CONFIDENTIAL-GPU.md): a form
# of its own, confidential-nvidia-gb20x, so that no list of the others' takes it along.  GB20X_CC
# says which of NVIDIA's firmware releases it has (gpu/firmware-cc-595.pins).
gpu_family() {
	GPU_SUFFIX="" RAW_DIR="$WORK/raw"
	[ -n "${GPU_FAMILY:-}" ] || return 0
	_form=gpu-$GPU_FAMILY
	case $GPU_FAMILY in
	nvidia-ga10x|nvidia-ad10x|nvidia-gb20x) ;;
	nvidia-gb20x-cc) _form=confidential-nvidia-gb20x GB20X_CC=595; export GB20X_CC ;;
	*) die "GPU_FAMILY is nvidia-ga10x, nvidia-ad10x, nvidia-gb20x or nvidia-gb20x-cc" ;;
	esac
	has_form "$_form" || die "row $ROW has no form $_form in models.tsv (forms: $R_FORMS)"
	: "${RAW_ARCH:=amd64}"
	[ "$RAW_ARCH" = amd64 ] || die "a GPU image is amd64 (RAW_ARCH=$RAW_ARCH)"
	GPU_SUFFIX="-$GPU_FAMILY" RAW_DIR="$WORK/gpu"
}

# gpu_gate IMG: a GPU image carries NVIDIA's GSP firmware, its licence and the
# README beside them exactly as scripts/gpu/firmware.sh install puts them
# (firmware.sh check: byte for byte against gpu/firmware.pins), or it is not
# uploaded or registered (NVIDIA's licence: the firmware unmodified, with
# the licence).
gpu_gate() {
	[ -n "${GPU_FAMILY:-}" ] || return 0
	sh "$REPO/scripts/gpu/firmware.sh" check "$1@@1048576" || die "$1: NVIDIA's firmware, licence or README is missing or changed"
}

# raw_tools: is what makes a raw image of RAW_ARCH here? If not, RAW_TOOLS is the
# container image that has it (raw-tools.Dockerfile, built when first needed):
# Docker, which tie build needs anyway, is then enough, also on a Mac.
# RAW_TOOLS=host: use this host's, whatever is missing.
raw_tools() {
	: "${RAW_TOOLS:=}"
	[ -z "$RAW_TOOLS" ] || return 0
	case $RAW_ARCH-$(uname -s)-$(uname -m) in
	arm64-Linux-aarch64) _need="as ld objcopy" ;;
	arm64-*) _need=aarch64-linux-gnu-as ;;
	amd64-Linux-x86_64) _need="nasm ld objcopy" ;;
	*) _need="nasm x86_64-linux-gnu-ld" ;;
	esac
	if [ "${NOOS_HTTPS:-0}" = 1 ]; then     # its C and Rust are compiled here, not in the container
		case $(uname -s)-$(uname -m) in Linux-x86_64|Linux-aarch64) ;; *) [ -n "$DRY_RUN" ] || die "an image with HTTPS needs a Linux host, x86-64 or ARM64.  NOOS_HTTPS=0 builds one without" ;; esac
	fi
	_miss=
	for _t in make $_need mkfs.fat mmd mcopy sgdisk truncate; do command -v "$_t" >/dev/null 2>&1 || _miss="$_miss $_t"; done
	stat -c %s / >/dev/null 2>&1 || _miss="$_miss GNU-stat"
	RAW_TOOLS=host
	[ -n "$_miss" ] || return 0
	if [ -n "$DRY_RUN" ]; then say "# not installed here:$_miss (a container would have them)"; return 0; fi
	command -v docker >/dev/null 2>&1 || die "not installed here:$_miss (binutils for $RAW_ARCH, nasm, mtools, dosfstools, gdisk, or Docker)"
	RAW_TOOLS=tie-raw-tools
	say "# not installed here:$_miss: the boot file and the disk are made in a container ($RAW_TOOLS)"
	run docker buildx build --quiet --load -t "$RAW_TOOLS" -f "$DIST/raw-tools.Dockerfile" "$DIST/pins"
}

# in_tools CMD...: run it on this host, or in raw_tools' container with the
# repository, the model's directory and the output directory at their own paths
in_tools() {
	if [ "$RAW_TOOLS" = host ]; then run "$@"; return; fi
	run docker run --rm --network none --user "$(id -u):$(id -g)" -v "$REPO:$REPO" -v "$OUT:$OUT" -v "$(cd "$(dirname "$WEIGHTS")" && pwd):/weights:ro" \
		-w "$REPO" "$RAW_TOOLS" "$@"
}

# ram_note FILE: the memory a machine needs for a raw image with that model:
# from a GGUF file's header (tie raw-memory, make tie, which knows how each
# family is laid out in memory); for another file, 1.5 times its size and
# 2 GiB. An estimate: the row's measured figure belongs in raw-sizes.tsv.
ram_note() {
	if _g=$("$REPO/build/tie" raw-memory "$1" "$RAW_ARCH" 2>/dev/null); then _from="the file's header"; else
		_g=$(( ($(bytes_of "$1") / 10 * 15 + 1073741823) / 1073741824 + 2 )) _from="the file's size"
	fi
	echo "the machine needs about $_g GiB of memory ($RAW_ARCH; an estimate from $_from)"
}

# cvm_check: ATTEST (0 or 1) of the boot scripts. 1: IMAGE is one for confidential
# VMs, and TIE (the program tie) holds it to EXPECT (its IMG.expect.json).
cvm_check() {
	case ${ATTEST:=0} in
	0) ;;
	1) [ "$RAW_ARCH" = amd64 ] || die "ATTEST=1: the raw image for confidential VMs is amd64"
	   need_var TIE "the program tie, which checks the evidence"
	   need_var EXPECT "the image's IMG.expect.json"
	   [ -f "$EXPECT" ] || die "no $EXPECT" ;;
	*) die "ATTEST is 0 or 1" ;;
	esac
}

# prove PLATFORM MACHINE URL: what tie start asks of a server that it has started: hardware
# of that kind signs that it runs EXPECT's image and model, on MACHINE ("": not looked at).
# Over https that comes before the token: PIN is then the key of the connection that has passed,
# as curl and smoke.sh take it.
prove() {
	_p=$(mktemp -d "${TMPDIR:-/tmp}/prove.XXXXXX")
	case $3 in
	https:*) _t="" _k=--insecure-tls ;;     # (no CA signed the certificate: the evidence names its key)
	*) _t=$TOKEN _k="" ;;
	esac
	set -- verify --attest "$3" $_k --expect "$EXPECT" --attest-platform "$1" --fetch-certs --save "$_p" ${2:+--machine-id "$2"}
	( export TIE_API_KEY="$_t"; retry "$TIE" "$@" ) || { rm -rf "$_p"; die "the image does not prove what it runs"; }
	[ -z "$_k" ] || PIN=$(hex_pin "$(cat "$_p/tls-key.hex")")
	rm -rf "$_p"
	say "ok: it proves what it runs"
}

# hex_pin HEX: the SHA-256 of a key as curl's --pinnedpubkey takes it
hex_pin() { python3 -c 'import base64, sys; b = bytes.fromhex(sys.argv[1].strip()); assert len(b) == 32; print(base64.b64encode(b).decode())' "$1"; }

# up URL: until a server answers there, WAIT seconds at most. It gets no token, and who it is isn't known yet.
up() {
	within "${WAIT:-600}"
	until curl -fsk -m 10 -o /dev/null "$1/healthz"; do again 10 || return 1; done
}

# console_pin: PIN from the console of an image with HTTPS (on stdin), where nobody signs evidence: only the cloud
# writes there, so it shows whose machine answers.  Azure's tool gives it as one line of JSON
console_pin() {
	_h=$(tr -d '\r' | sed -n "s/.*tls: the key's SHA-256: \([0-9a-f]\{64\}\).*/\1/p" | tail -n 1)
	[ -n "$_h" ] && PIN=$(hex_pin "$_h")
}

# raw_size CLOUD: SIZE, the instance type of CLOUD (aws, azure, gcp) a raw
# image of the row and RAW_ARCH boots on, from scripts/dist/raw-sizes.tsv
# (sized by what the image holds in memory); returns 1 when the row is not
# listed there.
raw_size() {
	case $1 in aws) _c=4 ;; azure) _c=6 ;; gcp) _c=8 ;; *) die "raw_size: aws, azure or gcp" ;; esac
	[ "${RAW_ARCH:-arm64}" = amd64 ] && _c=$((_c + 1))
	SIZE=$(awk -F '\t' -v r="$ROW" -v c="$_c" '$1 == r {print $c}' "$DIST/raw-sizes.tsv" 2>/dev/null)
	[ -n "$SIZE" ]
}

# raw_image: IMG (default: what raw-image.sh built for the row and
# RAW_ARCH, or with GPU_FAMILY the GPU image tie built), checked against its
# .sha256 and by cfg_gate (and gpu_gate); GIB its size rounded up.
raw_image() {
	: "${VISIBILITY:=public}"
	case $VISIBILITY in public|private) ;; *) die "VISIBILITY is public or private" ;; esac
	gpu_family
	raw_arch
	RAWNAME="$PROJECT-$ROW-v$VERSION-$RAW_ARCH$GPU_SUFFIX.img"
	: "${IMG:=$RAW_DIR/$RAWNAME}"
	if [ ! -f "$IMG" ]; then
		[ -n "$DRY_RUN" ] || die "no $IMG: run raw-image.sh $ROW first (or IMG=file)"
		say "# note: $IMG does not exist yet; sizes below are unknown"
		GIB="?"
		return 0
	fi
	# built here, or by fetch-raw.sh, which refuses a release's image without a bundle
	CHECKSUM_ONLY=1 sh "$DIST/verify.sh" --raw "$IMG" >/dev/null || die "$IMG does not match its checksum or signature"
	GIB=$(( ($(bytes_of "$IMG") + 1073741823) / 1073741824 ))
	cfg_gate "$IMG"
	gpu_gate "$IMG"
}

# publish_gate: after the plan was printed. Under --dry-run the commands are
# printed; otherwise nothing runs without PUBLISH=yes.
publish_gate() {
	if [ -n "$DRY_RUN" ]; then say "# dry run: the commands that would run:"; return 0; fi
	if [ "${PUBLISH:-}" != yes ]; then
		say ""
		say "Nothing was done. To create the resources above, run again with PUBLISH=yes"
		say "(--dry-run prints the commands)."
		exit 2
	fi
}

# gh_release TAG ARGS...: GH_REL, what `gh release view` says of the release TAG
# of GH_REPO; returns 1 when GitHub says there is none. Any other failure is
# tried again and then stops the caller: taken for "none", it would make a
# second draft for the tag.
gh_release() {
	_t=$1; shift
	for _p in 5 10 20 0; do
		_e=$(mktemp "${TMPDIR:-/tmp}/gh.XXXXXX")
		if GH_REL=$(gh release view "$_t" --repo "$GH_REPO" "$@" 2> "$_e"); then rm -f "$_e"; return 0; fi
		_m=$(cat "$_e"); rm -f "$_e"
		case $_m in *"release not found"*) return 1 ;; esac
		[ "$_p" = 0 ] || sleep "$_p"
	done
	die "cannot tell whether $GH_REPO has a release $_t: $_m"
}

# --- the releases whose cloud images stay (prune-*.sh) ---
# support_load: SUPPORT, the releases exact-support.tsv names (exact-support.sh
# list). Whatever is wrong with the file stops the caller.
support_load() {
	SUPPORT=$(sh "$DIST/exact-support.sh" list) || die "exact-support.tsv cannot be used: nothing is deleted"
	[ -n "$SUPPORT" ] || { say "no exact version has support yet (exact-support.tsv)"; return 0; }
	printf '%s\n' "$SUPPORT" | while IFS=$(printf '\t') read -r _r _x _e _st; do
		if [ "$_st" = ended ]; then
			say "::warning::support of exact version $_x ended on $_e; the images of v$_r stay until its line in exact-support.tsv has - for the release"
		else
			say "keeping v$_r: exact version $_x, support until $_e"
		fi
	done
}
# support_of X.Y.Z: WHY, if the file names this release; else returns 1
support_of() {
	WHY=$(printf '%s\n' "$SUPPORT" | awk -F '\t' -v r="$1" '$1 == r { print "exact version " $2 ", support " ($4 == "ended" ? "ended " : "until ") $3; exit }')
	[ -n "$WHY" ]
}
# support_all_seen LIST: every release with support that the file names must be
# among LIST, the releases that have images in this cloud (one in a line). A
# name that is not is a mistake in the file, or images that are gone: then
# the images that should be kept may be the ones about to go.
support_all_seen() {
	for _r in $(printf '%s\n' "$SUPPORT" | awk -F '\t' '$4 == "supported" { print $1 }'); do
		[ "$_r" = "$VERSION" ] || printf '%s\n' "$1" | grep -qxF "$_r" ||
			die "exact-support.tsv names v$_r, which has no image here: nothing is deleted"
	done
}
# support_guard X.Y.Z WHAT: right before a deletion, from the file as it is now
support_guard() {
	support_load > /dev/null
	! support_of "$1" || die "refused: $2 is of v$1, which exact-support.tsv names ($WHY)"
}
