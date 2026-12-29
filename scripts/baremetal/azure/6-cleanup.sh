#!/bin/sh
# 6-cleanup.sh [--keep-image] -- delete the resource group and with it
# everything the scripts created (VM, disk, network interface, public address,
# virtual network, security group, storage account with the VHD and the boot
# diagnostics). Waits until Azure reports the group gone. Safe to run twice.
# Only the group that 2-upload.sh made and wrote down (.state/rg), and only
# while it has the run's number as a tag. When Azure does not answer clearly
# nothing is deleted and what is written down stays.
# NetworkWatcherRG, which Azure creates by itself with the first virtual network
# of a region, stays: it is free, and other networks may have come to use it.
#
# --keep-image deletes only what a launch creates (VM, its disk, network
# interface and public address) and keeps the uploaded VHD for another
# 3-launch.sh. The storage account then keeps costing a little.
. "$(dirname "$0")/config.sh"
KEEP=${1:-}

T0=$(get vm-started)
case $(rg_ours && echo 0 || echo $?) in
1) if [ -n "$(get rg)" ]; then echo "resource group $RG does not exist: nothing to delete"
   else echo "no resource group is written down here: nothing to delete"; fi
   for k in rg rg-run storage blob; do del "$k"; done ;;
2) echo "resource group $RG is not this run's: nothing deleted" >&2; exit 1 ;;
0)
	if [ "$KEEP" = --keep-image ]; then
		VM=$(get vm)
		if [ -n "$VM" ]; then
			az vm delete -g "$RG" -n "$VM" --yes -o none || true
			if [ "$(az vm list -g "$RG" --query 'length(@)' -o tsv)" != 0 ]; then
				echo "NOT deleted, or Azure does not say so: VM $VM in $RG (run this script again)" >&2
				exit 1
			fi
			echo "deleted VM $VM"
		fi
		for n in $(az network nic list -g "$RG" --query '[].name' -o tsv); do
			az network nic delete -g "$RG" -n "$n" -o none && echo "deleted network interface $n"
		done
		for n in $(az network public-ip list -g "$RG" --query '[].name' -o tsv); do
			az network public-ip delete -g "$RG" -n "$n" -o none && echo "deleted public address $n"
		done
		for n in $(az disk list -g "$RG" --query '[].name' -o tsv); do
			az disk delete -g "$RG" -n "$n" --yes -o none && echo "deleted disk $n"
		done
		echo "kept in $RG:"
		az resource list -g "$RG" --query '[].{name:name, type:type}' -o table
	else
		az group delete --name "$RG" --yes -o none
		if [ "$(az group exists --name "$RG")" != false ]; then
			echo "NOT deleted, or Azure does not say so: resource group $RG (run this script again)" >&2
			exit 1
		fi
		echo "deleted resource group $RG and everything in it"
		for k in rg rg-run storage blob; do del "$k"; done
	fi ;;
*) echo "Azure did not say whether resource group $RG exists, or whose it is: nothing deleted; run this script again" >&2; exit 1 ;;
esac
if [ -n "$T0" ]; then
	echo "the VM existed for about $(( ($(date -u +%s) - T0) / 60 + 1 )) minutes"
fi
for k in vm vm-started ip disk; do del "$k"; done
