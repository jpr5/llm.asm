# config.sh -- settings shared by the Google Cloud bare-metal test scripts
# (sourced). Override any of these in the environment. Nothing here talks to
# Google Cloud.
#
# Order of use (docs/BAREMETAL.md, "Google Cloud scripts"):
#   0-check.sh   1-prebuilt.sh DISK.img   3-launch.sh TYPE   4-console.sh
#   5-http-test.sh   7-stop.sh   6-cleanup.sh
# or, where instances may have external addresses, the image built in the
# cloud: 1-upload-source.sh   2-make-image.sh   in place of 1-prebuilt.sh.
# 8-facts.sh TYPE: what an Arm Linux instance shows of its hardware.
# TIE_ARCH=x86_64 for the x86-64 image, on any x86 machine type (nic_type below).
set -eu
# what the environment says: every setting has TIE_ in front there (config.local.sh has them without)
PROJECT=${TIE_GCP_PROJECT:-} ZONE=${TIE_ZONE:-} NETWORK=${TIE_NETWORK:-} BUCKET=${TIE_BUCKET:-} PREFIX=${TIE_PREFIX:-}
EXTERNAL_IP=${TIE_EXTERNAL_IP:-} TUNNEL_PORT=${TIE_TUNNEL_PORT:-} TUNNEL_WAIT=${TIE_TUNNEL_WAIT:-} MAX_RUN=${TIE_MAX_RUN:-} ARCH=${TIE_ARCH:-}
ENGINE=${TIE_IMAGE_ENGINE:-} MODEL=${TIE_MODEL:-} MODEL_NAME=${TIE_MODEL_NAME:-} PROMPT=${TIE_PROMPT:-} MAX_TOKENS=${TIE_MAX_TOKENS:-}
HTTPS=${TIE_HTTPS:-} HTTP_PORT=${TIE_HTTP_PORT:-} TOKEN=${TIE_API_KEY:-} TOKEN_FROM=${TIE_TOKEN_FROM:-} USERDATA=${TIE_USERDATA:-}
EXPECTED=${TIE_EXPECTED:-} BUILD=${TIE_BUILD:-} DOCKER_IMAGE=${TIE_DOCKER_IMAGE:-} GVNIC=${TIE_GVNIC:-} NIC_TYPE=${TIE_NIC_TYPE:-}
BOOT_DISK_TYPE=${TIE_BOOT_DISK_TYPE:-} HELPER_TYPE=${TIE_HELPER_TYPE:-} HELPER_IMAGE_FAMILY=${TIE_HELPER_IMAGE_FAMILY:-}
HELPER_IMAGE_PROJECT=${TIE_HELPER_IMAGE_PROJECT:-} HELPER_DISK_GB=${TIE_HELPER_DISK_GB:-} MYIP=${TIE_MYIP:-}

# Account settings (CLOUDSDK_CONFIG, PROJECT) come from the environment or
# from config.local.sh beside this file, which is not in the repository.
[ -f "$(dirname "$0")/config.local.sh" ] && . "$(dirname "$0")/config.local.sh"
: "${CLOUDSDK_CONFIG:=$HOME/.config/gcloud}"    # gcloud's own default
: "${PROJECT:?set TIE_GCP_PROJECT: the Google Cloud project id, or PROJECT in config.local.sh}"
: "${ZONE:=us-central1-a}"
: "${BUCKET:=llm-asm-bm-$PROJECT}"            # created by the rig if it does not exist
: "${PREFIX:=baremetal}"                        # what a run writes goes under gs://$BUCKET/$PREFIX/<run>/
: "${ENGINE:=asmllm}"                           # 1-prebuilt.sh building itself: asmllm (needs MODEL=file.asmbin) or echo
: "${MODEL:=}"                                  # the .asmbin on this machine
: "${DOCKER_IMAGE:=debian:bookworm-slim}"       # for BUILD=docker in 1-prebuilt.sh
: "${NETWORK:=default}"
: "${HELPER_TYPE:=c4a-standard-2}"
: "${HELPER_IMAGE_FAMILY:=debian-12-arm64}"
: "${HELPER_IMAGE_PROJECT:=debian-cloud}"
: "${MAX_RUN:=7200s}"                           # every instance of the rig is deleted by Compute Engine after this; empty: no limit
: "${PROMPT:=Explain how a CPU cache works in 3 concise sentences.}"
: "${MAX_TOKENS:=48}"
: "${GVNIC:=}"                                  # gqi-qpl | gqi-rda | dqo-qpl | dqo-rda: gvnic= in LLM.CFG
case $GVNIC in '' | gqi-qpl | gqi-rda | dqo-qpl | dqo-rda) ;; *) echo "TIE_GVNIC is gqi-qpl, gqi-rda, dqo-qpl or dqo-rda" >&2; exit 1 ;; esac
: "${ARCH:=arm64}"                              # arm64 or x86_64
case $ARCH in
arm64)  GCP_ARCH=ARM64 ;;
x86_64) GCP_ARCH=X86_64 ;;
*)      echo "TIE_ARCH is arm64 or x86_64" >&2; exit 1 ;;
esac
GCP_FEATURES=UEFI_COMPATIBLE,GVNIC
: "${EXTERNAL_IP:=}"                            # 1: give the test instance an external address (off: reached through IAP)
: "${TUNNEL_PORT:=18080}"                       # local end of the IAP tunnel
IAP_RANGE=35.235.240.0/20                       # where IAP TCP forwarding connects from
REGION=${ZONE%-*}
export CLOUDSDK_CONFIG CLOUDSDK_CORE_PROJECT="$PROJECT" CLOUDSDK_CORE_DISABLE_PROMPTS=1

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
RIGS="$REPO/scripts/baremetal"
STATE="$HERE/.state"                            # names of what was created, one file each
OUT="$HERE/out"
mkdir -p "$STATE" "$OUT"
chmod 700 "$STATE" "$OUT"                        # the token of the image is in both
. "$RIGS/rig.sh"
transport
number MAX_TOKENS "$MAX_TOKENS"
place "$PROJECT, $ZONE" instance helper facts firewall image bucket-created

# one run id from 1-upload-source.sh until 6-cleanup.sh; every name derives from it
RUN=$(get run)
GS="gs://$BUCKET/$PREFIX/$RUN"
NAME="llm-asm-bm-$RUN"                          # image, firewall rule, network tag; instances add a suffix
LABELS="rig=llm-asm-baremetal,run=$RUN"

# boot disk type a machine series takes: C4A, N4A, C4, C4D and N4 have
# Hyperdisk only; the others here Persistent Disk
disk_type() {
	case "$1" in
	t2a-*|n1-*|n2-*|n2d-*|e2-*|c2-*|c2d-*|c3-*|c3d-*) echo "${BOOT_DISK_TYPE:-pd-balanced}" ;;
	*) echo "${BOOT_DISK_TYPE:-hyperdisk-balanced}" ;;
	esac
}
# network card of a machine series: x86 before the third generation has
# virtio-net (gVNIC on request: TIE_NIC_TYPE=GVNIC), everything else gVNIC only
nic_type() {
	case "$1" in
	n1-*|n2-*|n2d-*|e2-*|c2-*|c2d-*) echo "${NIC_TYPE:-VIRTIO_NET}" ;;
	*) echo GVNIC ;;
	esac
}
# exists KIND NAME [flags]: does the resource exist?
exists() {
	_kind=$1; shift
	case "$_kind" in
	instance) gcloud compute instances describe "$@" --zone "$ZONE" --format='value(name)' >/dev/null 2>&1 ;;
	image) gcloud compute images describe "$@" --format='value(name)' >/dev/null 2>&1 ;;
	firewall) gcloud compute firewall-rules describe "$@" --format='value(name)' >/dev/null 2>&1 ;;
	bucket) gcloud storage buckets describe "gs://$1" --format='value(name)' >/dev/null 2>&1 ;;
	object) gcloud storage objects describe "$1" --format='value(name)' >/dev/null 2>&1 ;;
	esac
}
# ours KEY KIND NAME: does this run's own NAME exist? Its name was written down as KEY before it was made.
# One that exists and isn't written down is somebody else's: that ends the script
ours() {
	exists "$2" "$3" || return 1
	[ "$(get "$1")" = "$3" ] || { echo "$2 $3 exists, and this run did not make it: it is left alone" >&2; exit 1; }
}
# gone KIND NAME [flags]: does Google Cloud say that it does not exist? Any other failure to
# find it (a login that ran out, no connection) is no such answer
gone() {
	_kind=$1; shift
	case "$_kind" in
	instance) set -- compute instances describe "$@" ;;
	image) set -- compute images describe "$@" ;;
	firewall) set -- compute firewall-rules describe "$@" ;;
	bucket) set -- storage buckets describe "gs://$1" ;;
	esac
	_say=$(gcloud "$@" --format='value(name)' 2>&1 >/dev/null) && return 1
	printf '%s\n' "$_say" | grep -qiE 'not found|was not found|404'
}
# limit flags for an instance: Compute Engine deletes it after $MAX_RUN whatever this machine does
limit_flags() {
	[ -n "$MAX_RUN" ] && printf '%s\n' "--max-run-duration=$MAX_RUN" "--instance-termination-action=DELETE"
	return 0
}

# make_image URI: the UEFI image of the run from an image.tar.gz
make_image() {
	if ours image image "$NAME"; then return 0; fi
	put image "$NAME"
	gcloud compute images create "$NAME" --source-uri "$1" --architecture "$GCP_ARCH" \
		--guest-os-features "$GCP_FEATURES" --storage-location "$REGION" --labels "$LABELS"
}
# ensure_bucket: create the bucket if it does not exist, and remember that
ensure_bucket() {
	exists bucket "$BUCKET" && return 0
	gcloud storage buckets create "gs://$BUCKET" --location "$REGION" --uniform-bucket-level-access \
		--public-access-prevention
	put bucket-created "$BUCKET"
}
# running PID: kill -0 says yes to a child that has ended already, too
running() { case $(ps -o stat= -p "$1" 2>/dev/null) in ''|Z*) return 1 ;; esac; }
# tunnel_open: set URL to where the instance's HTTP port is reached. With an
# external address that is the address; without, an IAP tunnel to
# 127.0.0.1:$TUNNEL_PORT, opened here and closed by tunnel_close. gcloud tries
# a connection to the instance before it listens, so an open tunnel means the
# port answers. That it is gcloud's own process that listens there, and not another
# user's of this computer, is looked at here and again before each token (TUNNEL,
# rig.py). IAP does not know a new instance at once (error 4047) and refuses while the guest is not listening (4003): both are tried again for
# TUNNEL_WAIT seconds (default 120). Returns 1 (reason printed) otherwise.
tunnel_open() {
	_ip=$(get ip)
	TUNNEL=""
	if [ -n "$_ip" ]; then URL="$SCHEME://$_ip:$HTTP_PORT"; return 0; fi
	URL="$SCHEME://127.0.0.1:$TUNNEL_PORT"
	_end=$(( $(date +%s) + ${TUNNEL_WAIT:-120} ))
	while :; do
		tunnel_close
		gcloud compute start-iap-tunnel "$(get instance)" "$HTTP_PORT" --local-host-port "127.0.0.1:$TUNNEL_PORT" \
			--zone "$ZONE" > "$OUT/tunnel.log" 2>&1 &
		TUNNEL_PID=$!
		put tunnel-pid "$TUNNEL_PID"
		_i=0
		while [ "$_i" -lt 30 ] && running "$TUNNEL_PID"; do
			if python3 "$RIGS/rig.py" owns "$TUNNEL_PORT" "$TUNNEL_PID"; then
				TUNNEL="$TUNNEL_PORT $TUNNEL_PID"
				return 0
			fi
			_i=$((_i + 1))
			sleep 1
		done
		grep -qE '4047|4003|Failed to lookup instance|failed to connect to backend' "$OUT/tunnel.log" || break
		[ "$(date +%s)" -lt "$_end" ] || break
		sleep 5
	done
	echo "no IAP tunnel to $(get instance):$HTTP_PORT; gcloud said:" >&2
	sed 's/^/   /' "$OUT/tunnel.log" >&2
	echo "   needs: the firewall rule of 3-launch.sh (from $IAP_RANGE), the IAP API (iap.googleapis.com)," >&2
	echo "   and iap.tunnelInstances.accessViaIAP for this account (in roles/iap.tunnelResourceAccessor and Owner);" >&2
	echo "   4003 to the end means the instance never listened: see the console." >&2
	echo "   If something else on this computer has port $TUNNEL_PORT: TIE_TUNNEL_PORT=<another>" >&2
	tunnel_close
	return 1
}
tunnel_close() {
	_pid=$(get tunnel-pid)
	# (written down by a run that was cut off, the number can be another program's by now)
	if [ -n "$_pid" ] && { [ "$_pid" = "${TUNNEL_PID:-}" ] || ps -ww -o command= -p "$_pid" | grep -qF "start-iap-tunnel $(get instance) "; }; then
		kill "$_pid" 2>/dev/null || true
		wait "$_pid" 2>/dev/null || true
	fi
	del tunnel-pid
	TUNNEL_PID="" TUNNEL=""
	return 0
}
