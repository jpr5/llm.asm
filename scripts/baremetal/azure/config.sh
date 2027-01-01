# config.sh -- settings shared by the Azure bare-metal test scripts (sourced).
# Override any of these in the environment. Nothing here talks to Azure.
#
# Order of use (docs/BAREMETAL.md, "Azure scripts"):
#   0-check.sh        1-make-vhd.sh   2-upload.sh   3-launch.sh [SIZE]
# TIE_ARCH=x64 for the x86-64 image (default arm64).
#   4-console.sh      5-http-test.sh  6-cleanup.sh
# Stop and restart requests: 7-stop-test.sh (stoptest.py)
# TIE_CVM=1: the confidential VM image (make baremetal-image-x86-cvm: x64, an
# AMD SEV-SNP size, or TIE_VM_SIZE=Standard_DC2es_v6 for Intel TDX, booted through a Compute Gallery image definition of
# security type ConfidentialVMSupported, the token in the user data).
#
# Everything the scripts create lives in one resource group, which 2-upload.sh makes
# under a name that no other run has ($RG, a hyphen and 16 hex digits) and 6-cleanup.sh
# deletes: that group, if it still has this run's number as a tag, and no other.
set -eu
# what the environment says: every setting has TIE_ in front there (config.local.sh has them without)
SUBSCRIPTION=${TIE_SUBSCRIPTION:-} LOCATION=${TIE_LOCATION:-} RG=${TIE_RG:-} VM_SIZE=${TIE_VM_SIZE:-} VM_SIZES=${TIE_VM_SIZES:-}
DISK_CONTROLLER=${TIE_DISK_CONTROLLER:-} SECURITY_TYPE=${TIE_SECURITY_TYPE:-} CVM=${TIE_CVM:-} ARCH=${TIE_ARCH:-} ENGINE=${TIE_IMAGE_ENGINE:-}
MODEL=${TIE_MODEL:-} MODEL_NAME=${TIE_MODEL_NAME:-} PROMPT=${TIE_PROMPT:-} MAX_TOKENS=${TIE_MAX_TOKENS:-} HTTPS=${TIE_HTTPS:-}
HTTP_PORT=${TIE_HTTP_PORT:-} TOKEN=${TIE_API_KEY:-} TOKEN_FROM=${TIE_TOKEN_FROM:-} USERDATA=${TIE_USERDATA:-} EXPECTED=${TIE_EXPECTED:-}
BUILD=${TIE_BUILD:-} DOCKER_IMAGE=${TIE_DOCKER_IMAGE:-} LICENSES_DIR=${TIE_LICENSES_DIR:-} MYIP=${TIE_MYIP:-}

# Account settings (AZURE_CONFIG_DIR, SUBSCRIPTION) come from the environment
# or from config.local.sh beside this file, which is not in the repository.
[ -f "$(dirname "$0")/config.local.sh" ] && . "$(dirname "$0")/config.local.sh"
: "${CVM:=}"                                    # 1: the confidential VM image
if [ "$CVM" = 1 ]; then
	ARCH=x64
	: "${VM_SIZES:=Standard_DC2as_v5 Standard_DC2ads_v5}"   # AMD SEV-SNP, 2 vCPU, 8 GiB
	: "${SECURITY_TYPE:=ConfidentialVM}"
fi
: "${AZURE_CONFIG_DIR:=$HOME/.azure}"
: "${SUBSCRIPTION:?set TIE_SUBSCRIPTION: the Azure subscription id, or SUBSCRIPTION in config.local.sh}"
: "${LOCATION:=westus2}"
: "${RG:=llm-asm-baremetal}"                     # the start of the group's name; from 2-upload.sh on, its name
: "${ARCH:=arm64}"                              # arm64 or x64: which image, which VM sizes
: "${VM_SIZE:=}"                                # empty: the first of $VM_SIZES offered to the subscription
case $ARCH in
arm64) : "${VM_SIZES:=Standard_D2pls_v7 Standard_D2pls_v6 Standard_D2pls_v5}" ;;   # Cobalt 200, Cobalt 100, then Ampere: 2 vCPU, 4 GiB each
x64)   : "${VM_SIZES:=Standard_D2s_v7 Standard_D2as_v7 Standard_D2s_v5 Standard_D2as_v5}" ;;  # Intel, then AMD: 2 vCPU, 8 GiB each
*)     echo "TIE_ARCH is arm64 or x64" >&2; exit 1 ;;
esac
[ "$ARCH" = x64 ] && AZ_ARCH=x64 || AZ_ARCH=Arm64
: "${SECURITY_TYPE:=Standard}"                  # not Trusted Launch: the image is not signed for Secure Boot
: "${ENGINE:=asmllm}"                           # asmllm (needs MODEL=file.asmbin) or echo (no model)
: "${MODEL:=}"
: "${PROMPT:=Explain how a CPU cache works in 3 concise sentences.}"
: "${MAX_TOKENS:=48}"
: "${DOCKER_IMAGE:=debian:bookworm-slim}"       # for BUILD=docker in 1-make-vhd.sh
if [ "$ENGINE" = echo ]; then : "${MODEL_NAME:=echo}"; else : "${MODEL_NAME:=qwen3-0.6b}"; fi
export AZURE_CONFIG_DIR

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
RIGS="$REPO/scripts/baremetal"
STATE="$HERE/.state"                            # names of what was created, one file each
OUT="$HERE/out"
mkdir -p "$STATE" "$OUT"
chmod 700 "$STATE" "$OUT"                        # the token of the image is in both
. "$RIGS/rig.sh"
transport
plain MODEL_NAME "$MODEL_NAME"
TAG="purpose=llm-asm-baremetal"                 # marks the resource group as this rig's

if [ -f "$STATE/run" ]; then RUN=$(cat "$STATE/run"); else RUN=""; fi
if [ -s "$STATE/rg" ]; then RG=$(cat "$STATE/rg"); fi
place "$SUBSCRIPTION" rg vm

# every call names the subscription: the profile's default is never changed
az() { command az "$@" --subscription "$SUBSCRIPTION" --only-show-errors; }

# new_rg: name the run's group and write down its number, before anything is made
new_rg() {
	_n=$(od -An -N16 -tx1 /dev/urandom | tr -d ' \n')
	[ ${#_n} -eq 32 ] || { echo "no random number for the resource group" >&2; exit 1; }
	RG="$RG-$(printf %.16s "$_n")"
	put rg-run "$_n"
	put rg "$RG"
}
# rg_ours: 0 if the run's group exists and has the run's number, 1 if there is none (2-upload.sh
# made none, or Azure says that it does not exist), 2 if a group of that name has another
# number, 3 if Azure's answer says neither: then nothing is made or deleted
rg_ours() {
	[ -n "$(get rg)" ] && [ -n "$(get rg-run)" ] || return 1
	_e=$(az group exists --name "$RG") || return 3
	case $_e in true) ;; false) return 1 ;; *) return 3 ;; esac
	_t=$(az group show --name "$RG" --query "[tags.purpose, tags.run]" -o tsv | tr '\t\n' '  ') || return 3
	set -- $_t
	case $# in 0) return 3 ;; esac
	[ "$*" = "llm-asm-baremetal $(get rg-run)" ] || return 2
}

# pick_size: print $VM_SIZE, or the first size of $VM_SIZES that $LOCATION
# offers to this subscription without a restriction (a trial subscription was
# refused the v6 sizes in westus2 and offered v5)
pick_size() {
	if [ -n "$VM_SIZE" ]; then printf '%s\n' "$VM_SIZE"; return; fi
	for _s in $VM_SIZES; do
		_n=$(az vm list-skus -l "$LOCATION" --resource-type virtualMachines --size "$_s" --all \
		     --query "[?name=='$_s' && length(restrictions)==\`0\`].name | [0]" -o tsv)
		if [ "$_n" = "$_s" ]; then printf '%s\n' "$_s"; return; fi
	done
	echo "none of $VM_SIZES is offered in $LOCATION: set TIE_VM_SIZE= or TIE_LOCATION=" >&2
	return 1
}

# storage_env: the storage account's name and key for the az storage commands
storage_env() {
	AZURE_STORAGE_ACCOUNT=$(get storage)
	AZURE_STORAGE_KEY=$(az storage account keys list -g "$RG" -n "$AZURE_STORAGE_ACCOUNT" --query '[0].value' -o tsv)
	export AZURE_STORAGE_ACCOUNT AZURE_STORAGE_KEY
}
