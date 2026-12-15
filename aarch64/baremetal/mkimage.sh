#!/bin/sh
# mkimage.sh -- GPT disk image with one EFI system partition (FAT):
#   \EFI\BOOT\BOOTAA64.EFI   the bare-metal image (BOOT_NAME=BOOTX64.EFI for
#                            the x86-64 image, x86/baremetal/)
#   \LLM.CFG                 configuration (see platform/cfg.s)
#   \<model file>            payload named by model= in LLM.CFG (optional)
#   \<model name>.CRC        its check file, if MODEL_CRC is set (the name on
#                            disk with the extension replaced: MODEL.CRC
#                            beside MODEL.BIN; platform/verify.s)
#   \LICENSES\*              the files of $LICENSES_DIR, if that is set: licence
#                            texts and the notice (scripts/dist/licenses.sh)
# Usage: mkimage.sh OUT.img BOOTAA64.EFI LLM.CFG [MODEL [NAME_ON_DISK]]
# EXTRA_BYTES=N leaves room for N more bytes of files added afterwards.
# Needs dosfstools (mkfs.fat), mtools (mmd, mcopy) and gdisk (sgdisk).
set -eu
out=$1 efi=$2 cfg=$3 model=${4:-} name=${5:-}
[ -n "$model" ] && [ -z "$name" ] && name=$(basename "$model")
bytes=$(( $(stat -c %s "$efi") + ${EXTRA_BYTES:-0} ))
[ -n "$model" ] && bytes=$((bytes + $(stat -c %s "$model")))
crc=${MODEL_CRC:-}
if [ -n "$crc" ]; then
	[ -n "$model" ] || { echo "mkimage: MODEL_CRC without a model file" >&2; exit 1; }
	bytes=$((bytes + $(stat -c %s "$crc")))
	case $name in *.*) crcname=${name%.*}.CRC ;; *) crcname=$name.CRC ;; esac
fi
# FAT32 holds no file of 4 GiB or more
if [ -n "$model" ] && [ "$(stat -c %s "$model")" -ge 4294967296 ]; then
	echo "mkimage: $model is 4 GiB or larger; FAT32 cannot store it" >&2; exit 1
fi
mib=$(( (bytes + (bytes >> 6)) / 1048576 + 8 ))
[ "$mib" -lt 40 ] && mib=40
# beside the output: /tmp is often a small tmpfs and the partition is as large as the model
mkdir -p "$(dirname "$out")"
part=$(mktemp "$out.part.XXXXXX")
trap 'rm -f "$part"' EXIT
truncate -s "${mib}M" "$part"
mkfs.fat -F 32 -n LLMASM "$part" >/dev/null
mmd -i "$part" ::/EFI ::/EFI/BOOT
mcopy -i "$part" "$efi" "::/EFI/BOOT/${BOOT_NAME:-BOOTAA64.EFI}"
mcopy -i "$part" "$cfg" ::/LLM.CFG
[ -n "$model" ] && mcopy -i "$part" "$model" "::/$name"
[ -n "$crc" ] && mcopy -i "$part" "$crc" "::/$crcname"
if [ -n "${LICENSES_DIR:-}" ]; then
	mmd -i "$part" ::/LICENSES
	mcopy -i "$part" "$LICENSES_DIR"/* ::/LICENSES/
fi
rm -f "$out"
truncate -s "$((mib + 2))M" "$out"
sgdisk -o -n 1:2048:+${mib}M -t 1:ef00 -c 1:"EFI system" "$out" >/dev/null
dd if="$part" of="$out" bs=1M seek=1 conv=notrunc status=none
ls -l "$out"
