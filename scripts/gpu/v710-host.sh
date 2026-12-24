#!/bin/sh
# v710-host.sh [prepare | release] -- on an Azure NVads V710 v5 machine (Linux),
# as root: hand the Radeon PRO V710 to TIE's GPU container (docs/GPU-AMD.md, "The
# container"), or back to Linux.
#   prepare   the default: amdgpu lets go of the card and vfio-pci takes it, in
#             VFIO's mode without an IOMMU (Azure gives the machine none). Prints
#             docker's options. Until the next boot: run it at every boot.
#   release   the card to no driver, and amdgpu may take it again
# TIE_GPU: the card's PCI address (default: the one V710 there is).
# Such a mode lets a program with the card make the card read or write any of
# the machine's memory. TIE's driver leaves the card without bus mastering, so it
# reaches only its own memory; give the device to no other program.
set -eu
die() { echo "v710-host.sh: $*" >&2; exit 1; }
[ "$(uname -s)" = Linux ] || die "this runs on the V710 machine (Linux)"
sys=${SYSFS:-/sys}/bus/pci
bdf=${TIE_GPU:-}
if [ -z "$bdf" ]; then
	for d in "$sys"/devices/*; do
		[ "$(cat "$d/vendor" 2>/dev/null)" = 0x1002 ] || continue
		case $(cat "$d/device") in 0x7460 | 0x7461) bdf="$bdf ${d##*/}" ;; esac
	done
	# shellcheck disable=SC2086
	set -- "${1:-prepare}" $bdf
	[ $# -ge 2 ] || die "no Radeon PRO V710 here (PCI 1002:7461, or 7460); TIE_GPU= names another address"
	[ $# -eq 2 ] || die "more than one V710 here:$bdf; TIE_GPU= picks one"
	bdf=$2
fi
d=$sys/devices/$bdf
[ -e "$d" ] || die "no PCI device $bdf"
driver() { if [ -e "$d/driver" ]; then basename "$(readlink -f "$d/driver")"; fi; }
[ -n "${SYSFS:-}" ] || [ "$(id -u)" = 0 ] || die "run it as root"
case ${1:-prepare} in
prepare)
	if [ "$(driver)" != vfio-pci ]; then
		if [ "$(driver)" = amdgpu ]; then modprobe -r amdgpu || die "amdgpu is in use: stop what uses the card"; fi
		if [ -e "$d/driver" ]; then echo "$bdf" > "$d/driver/unbind"; fi
		modprobe vfio enable_unsafe_noiommu_mode=1
		# (vfio may have been loaded already, or be part of the kernel)
		echo 1 > "${SYSFS:-/sys}/module/vfio/parameters/enable_unsafe_noiommu_mode"
		modprobe vfio-pci || die "this kernel has no vfio-pci (Ubuntu: linux-modules-extra-\$(uname -r))"
		echo vfio-pci > "$d/driver_override"
		echo "$bdf" > "$sys/drivers_probe"
		[ "$(driver)" = vfio-pci ] || die "vfio-pci did not take $bdf"
	fi
	group=noiommu-$(basename "$(readlink -f "$d/iommu_group")")
	echo "$bdf is ready. docker's options for it:"
	echo "  --device /dev/vfio/vfio --device /dev/vfio/$group -e TIE_AMDVF_GROUP=/dev/vfio/$group -e TIE_GPU=$bdf \\"
	echo "  --mount type=bind,source=$d/resource0_wc,target=/bar0 --cap-drop ALL --cap-add SYS_RAWIO --read-only"
	;;
release)
	if [ -e "$d/driver" ]; then echo "$bdf" > "$d/driver/unbind"; fi
	echo > "$d/driver_override"
	echo "$bdf has no driver; modprobe amdgpu takes it"
	;;
*) die "usage: v710-host.sh [prepare | release]" ;;
esac
