#!/bin/sh
# 3-launch.sh [SIZE] -- a generation 2 managed disk (ARM64, or x64 with TIE_ARCH=x64) from the uploaded
# VHD, and one VM of SIZE booting from it (default: $VM_SIZE, or the first of
# $VM_SIZES the region offers to the subscription), with:
#   - the HTTP port open to this machine's public address only
#   - accelerated networking off (the image drives the synthetic NIC only)
#   - boot diagnostics in the rig's storage account (serial log, screenshot)
#   - no SSH key, no agent: the disk is attached as it is ("specialized"), so
#     Azure does not wait for a guest agent to report
# The v6 and v7 sizes are NVMe-only: the disk is marked as supporting NVMe and the
# VM gets the NVMe disk controller. The firmware reads the disk; the image
# has no disk driver. Does nothing if a VM is already up.
# User data: TIE_USERDATA=file passes that file as it is; otherwise an image built
# with TIE_TOKEN_FROM=metadata gets TIE_API_KEY=<the run's token>.
# TIE_CVM=1: the VHD becomes an image version of a Compute Gallery definition of
# security type ConfidentialVMSupported (generation 2, specialized) in $RG,
# and the VM boots from it as a confidential VM: VM guest state encrypted,
# vTPM on, Secure Boot off (the image is not signed). az vm create wants an
# SSH key even for a specialized image: a throwaway one in out/, never used.
. "$(dirname "$0")/config.sh"
need blob 2-upload.sh
if [ -n "$(get vm)" ]; then
	echo "VM $(get vm) exists (address: $(get ip)); if its launch did not finish, or to launch again,"
	echo "run 6-cleanup.sh --keep-image first"
	exit 0
fi
SIZE=${1:-$(pick_size)}
case $SIZE in
*_v6|*_v7) : "${DISK_CONTROLLER:=NVMe}" ;;
*)    : "${DISK_CONTROLLER:=SCSI}" ;;
esac
VM="llm-asm-bm-$RUN"
DISK="$VM-os"
NSG=llm-asm-bm-nsg
MYIP=${MYIP:-$(curl -fsS https://checkip.amazonaws.com)}

if [ "$CVM" = 1 ]; then
	GAL=llmasmbm
	DEF="cvm-$RUN"
	[ "$(az sig list -g "$RG" --query "[?name=='$GAL'] | length(@)" -o tsv)" = 1 ] ||
		az sig create -g "$RG" --gallery-name "$GAL" -l "$LOCATION" -o none
	az sig image-definition create -g "$RG" --gallery-name "$GAL" --gallery-image-definition "$DEF" -l "$LOCATION" \
	   --publisher llmasm --offer baremetal --sku "$DEF" --os-type Linux --os-state Specialized \
	   --hyper-v-generation V2 --architecture x64 --features SecurityType=ConfidentialVMSupported -o none
	az sig image-version create -g "$RG" --gallery-name "$GAL" --gallery-image-definition "$DEF" \
	   --gallery-image-version 1.0.0 -l "$LOCATION" --os-vhd-uri "$(get blob)" \
	   --os-vhd-storage-account "$(az storage account show -g "$RG" -n "$(get storage)" --query id -o tsv)" -o none
	IMAGE=$(az sig image-version show -g "$RG" --gallery-name "$GAL" --gallery-image-definition "$DEF" \
	        --gallery-image-version 1.0.0 --query id -o tsv)
	rm -f "$OUT/throwaway" "$OUT/throwaway.pub"
	ssh-keygen -q -t ed25519 -N '' -C throwaway -f "$OUT/throwaway"
else
	az disk create -g "$RG" -n "$DISK" -l "$LOCATION" --source "$(get blob)" --os-type Linux \
	   --hyper-v-generation V2 --architecture "$AZ_ARCH" --sku StandardSSD_LRS -o none
	put disk "$DISK"
	if [ "$DISK_CONTROLLER" = NVMe ]; then
		az rest --method patch \
		   --url "/subscriptions/$SUBSCRIPTION/resourceGroups/$RG/providers/Microsoft.Compute/disks/$DISK?api-version=2023-10-02" \
		   --body '{"properties":{"supportedCapabilities":{"diskControllerTypes":"SCSI, NVMe","architecture":"'"$AZ_ARCH"'"}}}' -o none
	fi
fi
az network nsg create -g "$RG" -n "$NSG" -l "$LOCATION" -o none
az network nsg rule create -g "$RG" --nsg-name "$NSG" -n http --priority 1000 --direction Inbound --access Allow \
   --protocol Tcp --source-address-prefixes "$MYIP/32" --destination-port-ranges "$HTTP_PORT" -o none

set -- --resource-group "$RG" --name "$VM" --location "$LOCATION" --size "$SIZE" \
       --nsg "$NSG" --public-ip-sku Standard \
       --accelerated-networking false --boot-diagnostics-storage "$(get storage)"
if [ "$CVM" = 1 ]; then
	set -- "$@" --image "$IMAGE" --specialized --security-type ConfidentialVM \
	       --os-disk-security-encryption-type VMGuestStateOnly --enable-vtpm true --enable-secure-boot false \
	       --ssh-key-values "$OUT/throwaway.pub"
else
	set -- "$@" --attach-os-disk "$DISK" --os-type linux
	[ "$DISK_CONTROLLER" = NVMe ] && set -- "$@" --disk-controller-type NVMe
	[ -n "$SECURITY_TYPE" ] && set -- "$@" --security-type "$SECURITY_TYPE"
fi
if [ -n "${USERDATA:-}" ]; then
	set -- "$@" --user-data "$USERDATA"
elif [ "$(get token-from)" = metadata ]; then
	printf 'TIE_API_KEY=%s\n' "$(get token)" > "$OUT/userdata.txt"
	set -- "$@" --user-data "$OUT/userdata.txt"
fi
put vm "$VM"
put vm-started "$(date -u +%s)"
az vm create "$@" -o json > "$OUT/vm-$VM.json"
IP=$(az vm show -d -g "$RG" -n "$VM" --query publicIps -o tsv)
put ip "$IP"
echo "VM $VM ($SIZE, $DISK_CONTROLLER disk controller) at $IP; HTTP port $HTTP_PORT open to $MYIP only"
