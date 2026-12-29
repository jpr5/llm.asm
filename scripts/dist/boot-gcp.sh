#!/bin/sh
# boot-gcp.sh ROW IMAGE -- boot a Compute Engine image of a row as a user
# would and wait for its answer (smoke.sh), then delete everything it made.
# IMAGE is an image or family path: projects/P/global/images/NAME or
# projects/P/global/images/family/FAMILY.
#
#   GCP_PROJECT    the project that pays for the test instance (required)
#   ZONE           default us-central1-a
#   RAW_ARCH       arm64 (default) or amd64: picks the default machine type
#   MACHINE_TYPE   default: the row's type in raw-sizes.tsv, else
#                  c4a-standard-2 (Axion, gVNIC) for arm64,
#                  n2-standard-2 (Intel, virtio-net) for amd64
#   ATTEST=1       amd64: IMAGE is one for confidential VMs. It gets one (Intel TDX,
#                  default type c3-standard-4, as tie start has it), and has to
#                  prove what it runs: TIE=the program tie, EXPECT=its IMG.expect.json
#   NETWORK        default "default"
#   EXTERNAL_IP=1  give the instance an external address and open the port
#                  to MYIP only; otherwise (default) the port is reached
#                  through an IAP TCP tunnel and the firewall rule admits
#                  IAP's range only (35.235.240.0/20), which works where an
#                  organisation policy forbids external addresses
#   FIREWALL_TAG   the network tag of a standing firewall rule that admits
#                  8080 and 8443 (the release's: tie-boot, from IAP's range); the
#                  instance gets that tag and no rule is made or deleted.
#                  Unset: a rule for this run only
#   WAIT           seconds smoke.sh waits for the answer (default 600)
#
# The port is 8443 (https).  With HTTPS the token waits until the
# key of the connection is known to be the image's: from its evidence with ATTEST=1, else from the
# instance's console.  NOOS_HTTPS=0: an image without HTTPS, on 8080, as before v0.9.0.
#
# The instance: no service account, no SSH key, Secure Boot off (the image
# is not signed), TIE_TOKEN=<random> in the user-data attribute, and a
# maximum run time of an hour after which Compute Engine deletes it whatever
# happens here.
. "$(dirname "$0")/config.sh"
[ $# -eq 2 ] || die "usage: boot-gcp.sh ROW IMAGE"
row "$1"
IMAGE=$2
: "${PROJECT:=tie}"
need_var GCP_PROJECT "the Google Cloud project id"
: "${ZONE:=us-central1-a}"
: "${RAW_ARCH:=arm64}"
: "${NETWORK:=default}"
: "${EXTERNAL_IP:=}"
: "${TUNNEL_PORT:=18080}"
: "${FIREWALL_TAG:=}"
cvm_check
noos_https
CVM=""
if [ "$ATTEST" = 1 ]; then : "${MACHINE_TYPE:=c3-standard-4}"; CVM="--confidential-compute-type=TDX --maintenance-policy=TERMINATE"; fi
[ -n "${MACHINE_TYPE:-}" ] || ! raw_size gcp || MACHINE_TYPE=$SIZE   # the row's size (raw-sizes.tsv)
case $RAW_ARCH in
arm64) : "${MACHINE_TYPE:=c4a-standard-2}" ;;
amd64) : "${MACHINE_TYPE:=n2-standard-2}" ;;
*) die "RAW_ARCH is arm64 or amd64" ;;
esac
case $MACHINE_TYPE in
n1-*|n2-*|n2d-*|e2-*|c2-*|c2d-*) DISK=pd-balanced NIC_TYPE=VIRTIO_NET ;;
t2a-*|c3-*|c3d-*) DISK=pd-balanced NIC_TYPE=GVNIC ;;
*) DISK=hyperdisk-balanced NIC_TYPE=GVNIC ;;
esac
need_tool gcloud "the Google Cloud CLI"
need_tool openssl
[ -n "$EXTERNAL_IP" ] || need_tool python3
export CLOUDSDK_CORE_PROJECT="$GCP_PROJECT" CLOUDSDK_CORE_DISABLE_PROMPTS=1
N="$(safe "$PROJECT")-boot-$(date +%s)-$(openssl rand -hex 6)"      # (jobs on several runners start at one second)
SUMMARY=${GITHUB_STEP_SUMMARY:-/dev/null}
TPID=""
g() { gcloud "$@" --project "$GCP_PROJECT"; }

cleanup() {
	set +e
	[ -z "$TPID" ] || { kill "$TPID" 2>/dev/null; wait "$TPID" 2>/dev/null; }
	say "removing $N ..."
	g compute instances delete "$N" --zone "$ZONE" --quiet 2>/dev/null
	[ -n "$FIREWALL_TAG" ] || g compute firewall-rules delete "$N" --quiet 2>/dev/null
	left=$(g compute instances list --filter="name=$N" --format='value(name)') || left="Google Cloud does not say whether $N is gone "
	left="$left$(g compute firewall-rules list --filter="name=$N" --format='value(name)')" || left="${left}Google Cloud does not say whether the firewall rule $N is gone"
	[ -z "$left" ] || { say "::error::left behind: $left"; return 1; }
	return 0
}
on_exit() { rc=$?; cleanup || rc=1; exit $rc; }
trap on_exit EXIT

TOKEN=$(openssl rand -hex 16)
[ -z "${GITHUB_ACTIONS:-}" ] || echo "::add-mask::$TOKEN"
UD=$(mktemp "${TMPDIR:-/tmp}/userdata.XXXXXX")
printf 'TIE_TOKEN=%s\nTIE_ATTEST_OPEN=1\n' "$TOKEN" > "$UD"

if [ -n "$EXTERNAL_IP" ]; then
	: "${MYIP:=$(curl -fsS --retry 5 --retry-all-errors https://checkip.amazonaws.com)}"
	FROM="$MYIP/32" NIC="network=$NETWORK,nic-type=$NIC_TYPE"
else
	FROM=35.235.240.0/20 NIC="network=$NETWORK,nic-type=$NIC_TYPE,no-address"
fi
say "boot-gcp: $IMAGE on $MACHINE_TYPE in $ZONE as $N"
if [ -n "$FIREWALL_TAG" ]; then
	TAG=$FIREWALL_TAG
else
	TAG=$N
	g compute firewall-rules create "$N" --network "$NETWORK" --direction INGRESS --allow "tcp:$PORT" \
		--source-ranges "$FROM" --target-tags "$N" --description "$PROJECT boot test: HTTP from $FROM" >/dev/null
fi
# 10 GB, the least a boot disk may have, or the image's own size (whole GiB)
DISK_GB=$(g compute images describe "$IMAGE" --format='value(diskSizeGb)' 2>/dev/null || true)
case $DISK_GB in ''|*[!0-9]*) DISK_GB=10 ;; esac
[ "$DISK_GB" -ge 10 ] || DISK_GB=10
T0=$(date +%s)
# shellcheck disable=SC2086
g compute instances create "$N" --zone "$ZONE" --machine-type "$MACHINE_TYPE" --image "$IMAGE" \
	--boot-disk-size "${DISK_GB}GB" --boot-disk-type "$DISK" --network-interface "$NIC" --tags "$TAG" \
	--no-service-account --no-scopes --no-shielded-secure-boot $CVM \
	--max-run-duration=3600s --instance-termination-action=DELETE \
	--labels "purpose=$(safe "$PROJECT")-boot" --metadata-from-file "user-data=$UD" >/dev/null
rm -f "$UD"
say "$N created ($(( $(date +%s) - T0 )) s)"

if [ -n "$EXTERNAL_IP" ]; then
	IP=$(g compute instances describe "$N" --zone "$ZONE" --format='value(networkInterfaces[0].accessConfigs[0].natIP)')
	URL="$SCHEME://$IP:$PORT"
else
	# IAP does not know a new instance at once and refuses while nothing
	# listens: the tunnel is opened again until the port answers
	URL="$SCHEME://127.0.0.1:$TUNNEL_PORT"
	END=$(( $(date +%s) + ${WAIT:-600} ))
	LOG=$(mktemp "${TMPDIR:-/tmp}/iap.XXXXXX")
	while :; do
		gcloud compute start-iap-tunnel "$N" "$PORT" --local-host-port "127.0.0.1:$TUNNEL_PORT" \
			--zone "$ZONE" --project "$GCP_PROJECT" > "$LOG" 2>&1 &
		TPID=$!
		i=0
		while [ $i -lt 20 ] && kill -0 "$TPID" 2>/dev/null; do
			# (the tunnel itself has to hold the port, not another program of this computer)
			if python3 "$REPO/scripts/baremetal/rig.py" owns "$TUNNEL_PORT" "$TPID" && curl -sk -m 5 -o /dev/null "$URL/healthz"; then break 2; fi
			i=$((i + 1)); sleep 3
		done
		kill "$TPID" 2>/dev/null || true; wait "$TPID" 2>/dev/null || true; TPID=""
		[ "$(date +%s)" -lt "$END" ] || { sed 's/^/   /' "$LOG"; die "no answer through IAP"; }
		sleep 10
	done
fi
say "$N reached at $URL ($(( $(date +%s) - T0 )) s after the create started)"
PIN=""
log() { g compute instances get-serial-port-output "$N" --zone "$ZONE" 2>/dev/null; }
# Intel's quote names the machine by its project's number and its own
proves() {
	PNUM=$(gcloud projects describe "$GCP_PROJECT" --format='value(projectNumber)' 2>/dev/null || true)
	[ -n "$PNUM" ] || say "# note: the number of $GCP_PROJECT can't be read: whose machine it is isn't checked"
	ID=$(g compute instances describe "$N" --zone "$ZONE" --format='value(id)')
	prove tdx "${PNUM:+$PNUM/$ZONE/$ID}" "$URL"
}
if [ "$SCHEME" = https ] && up "$URL"; then
	if [ "$ATTEST" = 1 ]; then proves
	else
		LOG=$(mktemp "${TMPDIR:-/tmp}/console.XXXXXX")
		for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do log > "$LOG"; console_pin < "$LOG" && break; sleep 15; done
		[ -n "$PIN" ] || { tail -40 "$LOG"; die "the console names no key"; }
		rm -f "$LOG"
		say "ok: the console names the key of the connection"
	fi
fi
if { [ "$SCHEME" = http ] || [ -n "$PIN" ]; } && PIN=$PIN TOKEN=$TOKEN sh "$DIST/smoke.sh" "$ROW" "$URL"; then
	say "answered $(( $(date +%s) - T0 )) s after the create started"
	echo "### boot $ROW $RAW_ARCH on Google Cloud: $IMAGE answered on $MACHINE_TYPE" >> "$SUMMARY"
	code=$(curl -sk -m 20 -o /dev/null -w '%{http_code}' "$URL/v1/models" || echo 000)
	[ "$code" = 401 ] || die "/v1/models without the token answered $code, not 401"
	say "ok: /v1/models without the token -> 401"
	[ "$ATTEST$SCHEME" != 1http ] || proves
else
	say "::error::$IMAGE gave no answer"
	log | tail -40 || true
	exit 1
fi
