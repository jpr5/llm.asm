# config.sh -- settings shared by the Azure bare-metal test scripts (sourced).
# Override any of these in the environment. Nothing here talks to Azure.
#
# Order of use (docs/BAREMETAL.md, "Azure scripts"):
#   0-check.sh        1-make-vhd.sh   2-upload.sh   3-launch.sh [SIZE]
# ARCH=x64 for the x86-64 image (default arm64).
#   4-console.sh      5-http-test.sh  6-cleanup.sh
# Stop and restart requests: 7-stop-test.sh (stoptest.py)
# CVM=1: the confidential VM image (make baremetal-image-x86-cvm: x64, an
# AMD SEV-SNP size, or VM_SIZE=Standard_DC2es_v6 for Intel TDX, booted through a Compute Gallery image definition of
# security type ConfidentialVMSupported, the token in the user data).
#
# Everything the scripts create lives in one resource group ($RG), which
# 6-cleanup.sh deletes.
set -eu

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
: "${SUBSCRIPTION:?set SUBSCRIPTION: the Azure subscription id (environment or config.local.sh)}"
: "${LOCATION:=westus2}"
: "${RG:=llm-asm-baremetal}"
: "${ARCH:=arm64}"                              # arm64 or x64: which image, which VM sizes
: "${VM_SIZE:=}"                                # empty: the first of $VM_SIZES offered to the subscription
case $ARCH in
arm64) : "${VM_SIZES:=Standard_D2pls_v7 Standard_D2pls_v6 Standard_D2pls_v5}" ;;   # Cobalt 200, Cobalt 100, then Ampere: 2 vCPU, 4 GiB each
x64)   : "${VM_SIZES:=Standard_D2s_v7 Standard_D2as_v7 Standard_D2s_v5 Standard_D2as_v5}" ;;  # Intel, then AMD: 2 vCPU, 8 GiB each
*)     echo "ARCH is arm64 or x64" >&2; exit 1 ;;
esac
[ "$ARCH" = x64 ] && AZ_ARCH=x64 || AZ_ARCH=Arm64
: "${SECURITY_TYPE:=Standard}"                  # not Trusted Launch: the image is not signed for Secure Boot
: "${HTTPS:=0}"               # 1: an x86-64 image with HTTPS of its own, as the released ones are from v0.9.0 on
if [ "$HTTPS" = 1 ]; then SCHEME=https; : "${HTTP_PORT:=8443}"; else SCHEME=http; : "${HTTP_PORT:=8080}"; fi
# with HTTPS=1 the token goes only to the key that the machine's console names (console_pin sets PIN)
PIN=""
curl() { if [ -n "$PIN" ]; then command curl -k --pinnedpubkey "sha256//$PIN" "$@"; else command curl "$@"; fi; }
console_pin() {
	[ "$HTTPS" = 1 ] || return 0
	for _ in 1 2 3 4 5 6 7 8; do
		PIN=$("$HERE/4-console.sh" 1 | python3 -c 'import base64, re, sys
k = re.findall("tls: the key.s SHA-256: ([0-9a-f]{64})", sys.stdin.read())
print(base64.b64encode(bytes.fromhex(k[-1])).decode() if k else "")')
		[ -z "$PIN" ] || return 0
		sleep 15
	done
	echo "FAIL the console names no key" >&2; exit 1
}
: "${ENGINE:=asmllm}"                           # asmllm (needs MODEL=file.asmbin) or echo (no model)
: "${MODEL:=}"
: "${PROMPT:=Explain how a CPU cache works in 3 concise sentences.}"
: "${MAX_TOKENS:=48}"
: "${DOCKER_IMAGE:=debian:bookworm-slim}"       # for BUILD=docker in 1-make-vhd.sh
if [ "$ENGINE" = echo ]; then : "${MODEL_NAME:=echo}"; else : "${MODEL_NAME:=qwen3-0.6b}"; fi
export AZURE_CONFIG_DIR

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
STATE="$HERE/.state"                            # names of what was created, one file each
OUT="$HERE/out"
mkdir -p "$STATE" "$OUT"
TAG="purpose=llm-asm-baremetal"                 # marks the resource group as this rig's

if [ -f "$STATE/run" ]; then RUN=$(cat "$STATE/run"); else RUN=""; fi

put() { printf '%s\n' "$2" > "${STATE:?}/${1:?}"; }
get() { cat "${STATE:?}/${1:?}" 2>/dev/null || true; }
del() { rm -f "${STATE:?}/${1:?}"; }
need() { [ -n "$(get "$1")" ] || { echo "missing $STATE/$1: run $2 first" >&2; exit 1; }; }

# every call names the subscription: the profile's default is never changed
az() { command az "$@" --subscription "$SUBSCRIPTION" --only-show-errors; }

# rg_ours: 0 if $RG exists and carries this rig's tag, 1 if it does not exist,
# 2 if it exists and is somebody else's
rg_ours() {
	[ "$(az group exists --name "$RG")" = true ] || return 1
	[ "$(az group show --name "$RG" --query tags.purpose -o tsv)" = llm-asm-baremetal ] || return 2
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
	echo "none of $VM_SIZES is offered in $LOCATION: set VM_SIZE= or LOCATION=" >&2
	return 1
}

# storage_env: the storage account's name and key for the az storage commands
storage_env() {
	AZURE_STORAGE_ACCOUNT=$(get storage)
	AZURE_STORAGE_KEY=$(az storage account keys list -g "$RG" -n "$AZURE_STORAGE_ACCOUNT" --query '[0].value' -o tsv)
	export AZURE_STORAGE_ACCOUNT AZURE_STORAGE_KEY
}
