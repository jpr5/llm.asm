#!/bin/bash
# helper-userdata.sh -- runs as user data on an arm64 Amazon Linux 2023 helper.
# 2-make-ami.sh fills in the settings, each one as a quoted word (rig.py fill).
# Needs S3 read/write on the bucket (instance profile).
#
# Builds the image natively, records what the Linux binary answers with the
# same model (the expected output of the HTTP test), then writes the disk
# image to the EBS volume that 2-make-ami.sh makes, names in S3 and attaches,
# and says so in S3.
set -uxo pipefail
RUN=@RUN@ BUCKET=@BUCKET@ PREFIX=@PREFIX@ MODEL_KEY=@MODEL_KEY@
PROMPT=@PROMPT@ MAX_TOKENS=@MAX_TOKENS@
S3="s3://$BUCKET/$PREFIX/$RUN"
W=/var/tmp/bm
mkdir -p $W && cd $W
exec > >(tee $W/helper.log) 2>&1

finish() {      # $1 = status word
	aws s3 cp $W/helper.log "$S3/helper.log" || true
	echo "$1" | aws s3 cp - "$S3/status" || true
}
trap 'finish failed' ERR
set -e

dnf install -y binutils make mtools dosfstools gdisk tar gzip python3

# the machine's ACPI tables (DSDT: where the stop signal comes from), for power.s
(mkdir -p acpi && for t in /sys/firmware/acpi/tables/* /sys/firmware/acpi/tables/dynamic/*; do
	[ -f "$t" ] && cat "$t" > "acpi/$(basename "$t").dat"
 done
 dmesg | grep -i -e acpi -e gpio -e pl061 -e 'power button' > acpi/dmesg.txt
 grep -H . /sys/class/dmi/id/product_name /sys/class/dmi/id/bios_version > acpi/machine.txt
 tar -czf acpi-tables.tgz acpi && aws s3 cp acpi-tables.tgz "$S3/acpi-tables.tgz") || true
aws s3 cp "$S3/src.tgz" src.tgz
aws s3 cp "$S3/llm.cfg" llm.cfg
aws s3 cp "s3://$BUCKET/$MODEL_KEY" model.asmbin
mkdir -p src && tar -xzf src.tgz -C src && cd src

make baremetal-a64 inference-a64
make test-ena-a64 || echo "ena unit test failed (continuing; see log)"

# what the same engine answers under Linux, for 5-http-test.sh
build/a64/dual/asm-llm -m ../model.asmbin -p "$PROMPT" -n "$MAX_TOKENS" > ../expected.txt 2> ../expected.err
aws s3 cp ../expected.txt "$S3/expected.txt"
aws s3 cp ../expected.err "$S3/expected.err"

make baremetal-image-a64 MODEL=../model.asmbin BM_CFG=../llm.cfg
IMG=build/a64/bm/asmllm-dual/disk.img
ls -l $IMG build/a64/bm/asmllm-dual/BOOTAA64.EFI
sha256sum $IMG build/a64/bm/asmllm-dual/BOOTAA64.EFI
echo image-built | aws s3 cp - "$S3/status"

# the target volume: the one whose id 2-make-ami.sh wrote down, which is the device's serial number (without its dash). This machine
# may have other disks (HELPER_ID), and those are never written to
VOL="" DEV=""
END=$(($(date +%s) + 900))
while [ "$(date +%s)" -lt $END ]; do
	[ -n "$VOL" ] || VOL=$(aws s3 cp "$S3/volume" - 2> /dev/null || true)
	if [ -n "$VOL" ]; then
		echo "$VOL" | grep -qxE 'vol-[0-9a-f]+' || { echo "$S3/volume has no volume's id"; false; }
		DISKS=$(lsblk -dn -o NAME,TYPE,SERIAL)
		DEV=$(echo "$DISKS" | awk -v s="$(echo "$VOL" | tr -d -)" '$2 == "disk" && $3 == s {print $1}')
		[ -z "$DEV" ] || break
	fi
	sleep 5
done
[ -n "$DEV" ] || { echo "the volume ${VOL:-without a name} didn't appear in 15 minutes"; false; }
[ "$(echo "$DEV" | wc -l)" -eq 1 ] || { echo "more than one disk says that it is $VOL"; false; }
USED=$(lsblk -n -o MOUNTPOINT "/dev/$DEV" | tr -d ' \n')
[ -z "$USED" ] || { echo "/dev/$DEV is in use at $USED"; false; }
dd if=$IMG of=/dev/$DEV bs=4M conv=fsync status=none
sgdisk -e /dev/$DEV
sync
sgdisk -p /dev/$DEV
trap - ERR
finish image-written
