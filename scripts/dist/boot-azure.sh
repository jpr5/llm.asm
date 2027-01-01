#!/bin/sh
# boot-azure.sh ROW IMAGE -- boot a gallery image version of a row as a user
# would and wait for its answer (smoke.sh), then delete everything it made.
# IMAGE is the version's id: /subscriptions/.../galleries/G/images/D/versions/V
# for a private gallery, /CommunityGalleries/NAME/Images/D/Versions/V (or
# .../Versions/latest) for a community gallery.
#
#   SUBSCRIPTION   the Azure subscription that pays for the test VM (required)
#   RG             an existing resource group for the test VM's resources
#                  (default <project>-boot); each resource is named for the
#                  run and deleted at the end, the group is left
#   LOCATION       region (default westus2; the version must be replicated there)
#   RAW_ARCH       arm64 (default) or amd64: picks the default size
#   VM_SIZE        default: the row's size in raw-sizes.tsv, else
#                  Standard_D2pls_v7 (Cobalt 200, NVMe) for arm64 (the
#                  Ampere v5 sizes get no quota on new subscriptions,
#                  the Cobalt 100 v6 sizes are not offered to every
#                  subscription), Standard_D2as_v7 (AMD, NVMe) for amd64
#   ATTEST=1       amd64: IMAGE is one for confidential VMs. It gets one (default
#                  size Standard_DC2as_v5, AMD SEV-SNP, and region westus, as tie
#                  start has them; Standard_DC2es_v6 is Intel TDX), and has to
#                  prove what it runs: TIE=the program tie, EXPECT=its IMG.expect.json
#   MYIP           the address the HTTP port is opened to (default: this
#                  machine's public address)
#   WAIT           seconds smoke.sh waits for the answer (default 1200: the first
#                  read of a disk made from a gallery image is slow, 5 GB of
#                  model took 7 to 9 minutes)
#
# The VM gets what the image needs: the specialized image as it is, security
# type Standard (the image is not signed for Secure Boot), accelerated
# networking off (the image drives the synthetic NIC), the NVMe disk
# controller on v6 and v7 sizes, and TIE_API_KEY=<random> as user data. The
# port, 8443 (https), is open to MYIP only.
# With HTTPS the token waits until the key of the connection is known to be the image's: from its evidence
# with ATTEST=1, else from the VM's console.  NOOS_HTTPS=0: an image without HTTPS, on 8080, as before v0.9.0
. "$(dirname "$0")/config.sh"
[ $# -eq 2 ] || die "usage: boot-azure.sh ROW IMAGE"
row "$1"
IMAGE=$2
: "${PROJECT:=tie}"
need_var SUBSCRIPTION "the Azure subscription id"
: "${RG:=$(safe "$PROJECT")-boot}"
: "${RAW_ARCH:=arm64}"
cvm_check
noos_https
SECURITY="--security-type Standard"
if [ "$ATTEST" = 1 ]; then
	: "${LOCATION:=westus}" "${VM_SIZE:=Standard_DC2as_v5}"
	case $VM_SIZE in
	Standard_[DE]C*a*_v*) PLATFORM=azure-sev-snp ;;
	Standard_[DE]C*e*_v*) PLATFORM=azure-tdx ;;
	*) die "ATTEST=1: $VM_SIZE is no size for confidential VMs (Standard_DC2as_v5, Standard_DC2es_v6)" ;;
	esac
	SECURITY="--security-type ConfidentialVM --os-disk-security-encryption-type VMGuestStateOnly --enable-vtpm true --enable-secure-boot false"
fi
: "${LOCATION:=westus2}"
: "${WAIT:=1200}"
export WAIT
[ -n "${VM_SIZE:-}" ] || ! raw_size azure || VM_SIZE=$SIZE   # the row's size (raw-sizes.tsv)
case $RAW_ARCH in
arm64) : "${VM_SIZE:=Standard_D2pls_v7}" ;;
amd64) : "${VM_SIZE:=Standard_D2as_v7}" ;;
*) die "RAW_ARCH is arm64 or amd64" ;;
esac
need_tool az "the Azure CLI"
need_tool openssl
need_tool ssh-keygen
: "${MYIP:=$(curl -fsS --retry 5 --retry-all-errors https://checkip.amazonaws.com)}"
N="$(safe "$PROJECT")-boot-$(date +%s)-$(openssl rand -hex 6)"      # (jobs on several runners start at one second)
SUMMARY=${GITHUB_STEP_SUMMARY:-/dev/null}
az_() { az "$@" --subscription "$SUBSCRIPTION" --only-show-errors; }

cleanup() {
	set +e
	rm -rf "${TMPD:-}" "${LOG:-}"
	say "removing $N ..."
	az_ vm delete -g "$RG" -n "$N" --yes -o none 2>/dev/null
	for t in "network public-ip:$N-ip" "network vnet:$N-vnet" "network nsg:$N-nsg"; do
		az_ ${t%%:*} delete -g "$RG" -n "${t#*:}" -o none 2>/dev/null
	done
	az_ disk delete -g "$RG" -n "$N-os" --yes -o none 2>/dev/null
	left=$(az_ resource list -g "$RG" --query "[?starts_with(name, '$N')].id" -o tsv) || left="Azure does not say what is left of $N in $RG"
	[ -z "$left" ] || { say "::error::left behind: $left"; return 1; }
	return 0
}
on_exit() { rc=$?; cleanup || rc=1; exit $rc; }
trap on_exit EXIT

TOKEN=$(openssl rand -hex 16)
[ -z "${GITHUB_ACTIONS:-}" ] || echo "::add-mask::$TOKEN"
TMPD=$(mktemp -d "${TMPDIR:-/tmp}/boot-azure.XXXXXX") LOG=$(mktemp "${TMPDIR:-/tmp}/console.XXXXXX")
UD="$TMPD/userdata"
printf 'TIE_API_KEY=%s\nTIE_ATTEST_OPEN=1\n' "$TOKEN" > "$UD"
# az vm create asks for an SSH key even for a specialized image, then leaves
# it out of the VM (no OS profile): a throwaway key satisfies it
ssh-keygen -q -t rsa -b 2048 -N '' -f "$TMPD/key"

# shellcheck disable=SC2086
set -- $SECURITY -g "$RG" -n "$N" -l "$LOCATION" --size "$VM_SIZE" --image "$IMAGE" --specialized \
	--accelerated-networking false \
	--public-ip-address "$N-ip" --public-ip-sku Standard --vnet-name "$N-vnet" --nsg "$N-nsg" \
	--os-disk-name "$N-os" --os-disk-delete-option Delete --nic-delete-option Delete \
	--admin-username tie --ssh-key-values "$TMPD/key.pub" \
	--user-data "$UD" --accept-term --tags "purpose=$(safe "$PROJECT")-boot"
case $ATTEST$VM_SIZE in 0*_v6|0*_v7) set -- "$@" --disk-controller-type NVMe ;; esac
az_ network nsg create -g "$RG" -n "$N-nsg" -l "$LOCATION" -o none
az_ network nsg rule create -g "$RG" --nsg-name "$N-nsg" -n http --priority 1000 --direction Inbound --access Allow \
	--protocol Tcp --source-address-prefixes "$MYIP/32" --destination-port-ranges "$PORT" -o none
say "boot-azure: $IMAGE on $VM_SIZE in $LOCATION as $N"
T0=$(date +%s)
az_ vm create "$@" -o none
rm -rf "$TMPD"
az_ vm boot-diagnostics enable -g "$RG" -n "$N" -o none || true
IP=$(az_ vm show -d -g "$RG" -n "$N" --query publicIps -o tsv)
say "$N at $IP ($(( $(date +%s) - T0 )) s to create)"
URL=$SCHEME://$IP:$PORT PIN=""
log() { az_ vm boot-diagnostics get-boot-log -g "$RG" -n "$N" 2>/dev/null; }
id() { az_ vm show -g "$RG" -n "$N" --query vmId -o tsv; }
if [ "$SCHEME" = https ] && up "$URL"; then
	if [ "$ATTEST" = 1 ]; then prove "$PLATFORM" "$(id)" "$URL"
	else                                    # the console can be a minute behind
		for _ in 1 2 3 4 5 6 7 8 9 10 11 12; do log > "$LOG"; console_pin < "$LOG" && break; sleep 15; done
		[ -n "$PIN" ] || { tail -40 "$LOG"; die "the console names no key"; }
		say "ok: the console names the key of the connection"
	fi
fi
if { [ "$SCHEME" = http ] || [ -n "$PIN" ]; } && PIN=$PIN TOKEN=$TOKEN sh "$DIST/smoke.sh" "$ROW" "$URL"; then
	say "answered $(( $(date +%s) - T0 )) s after the create started"
	echo "### boot $ROW $RAW_ARCH on Azure: $IMAGE answered on $VM_SIZE" >> "$SUMMARY"
	# without the token the API refuses
	code=$(curl -sk -m 20 -o /dev/null -w '%{http_code}' "$URL/v1/models" || echo 000)
	[ "$code" = 401 ] || die "/v1/models without the token answered $code, not 401"
	say "ok: /v1/models without the token -> 401"
	[ "$ATTEST$SCHEME" != 1http ] || prove "$PLATFORM" "$(id)" "$URL"
else
	say "::error::$IMAGE gave no answer"
	log | tail -40 || true
	exit 1
fi
