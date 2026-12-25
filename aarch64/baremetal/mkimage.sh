#!/bin/sh
# mkimage.sh -- GPT disk image with one EFI system partition (FAT):
#   \EFI\BOOT\BOOTAA64.EFI   the bare-metal image (BOOT_NAME=BOOTX64.EFI for
#                            the x86-64 image, x86/baremetal/)
#   \LLM.CFG                 configuration (see platform/cfg.s)
#   \<model file>            payload named by model= in LLM.CFG (optional)
#   \<model name>.CRC        its check file, if MODEL_CRC is set (the name on
#                            disk with the extension replaced: MODEL.CRC
#                            beside MODEL.BIN; platform/verify.s)
#   \<model file>.2, .3 ..  the rest of a model whose check file names a part
#                            size (tie-crc write --part BYTES): the model file
#                            is its first BYTES, .2 the next ones, and so on
#                            (platform/parts.s reads them as one file)
#   \LICENSES\*              the files of $LICENSES_DIR, if that is set: licence
#                            texts and the notice (scripts/dist/licenses.sh)
# Usage: mkimage.sh OUT.img BOOTAA64.EFI LLM.CFG [MODEL [NAME_ON_DISK]]
# FAT32 holds no file of 4 GiB: such a model is stored in parts of 4000 MiB,
# and without MODEL_CRC its check file is made here (build/tie-crc, or
# scripts/tiecrc.py at about 10 MB/s). A smaller model is one file unless
# MODEL_CRC names a part size (the tests do, with small ones).
# Room beside OUT.img while it is made: the image twice, and one part.
# EXTRA_BYTES=N leaves room for N more bytes of files added afterwards.
# Needs od, dosfstools (mkfs.fat), mtools (mmd, mcopy) and gdisk (sgdisk).
set -eu
out=$1 efi=$2 cfg=$3 model=${4:-} name=${5:-}
[ -n "$model" ] && [ -z "$name" ] && name=$(basename "$model")
tmpcrc='' cut='' part=''
trap 'rm -f "$part" "$cut" "$tmpcrc"' EXIT
mkdir -p "$(dirname "$out")"
bytes=$(( $(stat -c %s "$efi") + ${EXTRA_BYTES:-0} ))
msize=0
# (-L: the model can be a link, as in Hugging Face's own download folder)
[ -n "$model" ] && msize=$(stat -L -c %s "$model") && bytes=$((bytes + msize))
crc=${MODEL_CRC:-}
if [ -z "$crc" ] && [ "$msize" -ge 4294967296 ]; then
	top=$(cd "$(dirname "$0")/../.." && pwd)
	tmpcrc=$(mktemp "$out.crc.XXXXXX") crc=$tmpcrc
	if [ -x "$top/build/tie-crc" ] && "$top/build/tie-crc" write --part 4194304000 -o "$crc" "$model"; then :; else
		echo "mkimage: scripts/tiecrc.py makes the check file (about 10 MB/s; make tie-crc is faster)" >&2
		python3 "$top/scripts/tiecrc.py" write --part 4194304000 -o "$crc" "$model"
	fi
fi
if [ -n "$crc" ]; then
	[ -n "$model" ] || { echo "mkimage: MODEL_CRC without a model file" >&2; exit 1; }
	bytes=$((bytes + $(stat -c %s "$crc")))
	case $name in *.*) crcname=${name%.*}.CRC ;; *) crcname=$name.CRC ;; esac
fi
# the part size of the check file: its u32 at offset 24, 0 for one file
psize=0
if [ -n "$crc" ]; then
	# shellcheck disable=SC2046
	set -- $(od -An -tu1 -j24 -N4 "$crc")
	[ $# -eq 4 ] || { echo "mkimage: $crc is not a model check file" >&2; exit 1; }
	psize=$(( $1 + ($2 << 8) + ($3 << 16) + ($4 << 24) ))
fi
if [ "$psize" -eq 0 ] && [ "$msize" -ge 4294967296 ]; then
	echo "mkimage: $model is 4 GiB or larger and FAT32 holds no such file: make its check file with tie-crc write --part 4194304000" >&2; exit 1
fi
mib=$(( (bytes + (bytes >> 6)) / 1048576 + 8 ))
[ "$mib" -lt "${IMAGE_MIB:-40}" ] && mib=${IMAGE_MIB:-40}
# beside the output: /tmp is often a small tmpfs and the partition is as large as the model
part=$(mktemp "$out.part.XXXXXX")
truncate -s "${mib}M" "$part"
# Clusters as large as FAT32 allows (it needs 65,525 of them): the loader goes
# back in the model file for tensors out of order, and the firmware then walks
# the file's cluster chain from its start.
cl=1
while [ "$cl" -lt 128 ] && [ $((mib * 1024 / cl)) -ge 70000 ]; do cl=$((cl * 2)); done
mkfs.fat -F 32 -s "$cl" -n LLMASM "$part" >/dev/null
mmd -i "$part" ::/EFI ::/EFI/BOOT
mcopy -i "$part" "$efi" "::/EFI/BOOT/${BOOT_NAME:-BOOTAA64.EFI}"
mcopy -i "$part" "$cfg" ::/LLM.CFG
if [ "$psize" -eq 0 ]; then
	if [ -n "$model" ]; then mcopy -i "$part" "$model" "::/$name"; fi
else
	n=1 at=0
	cut=$(mktemp "$out.cut.XXXXXX")
	while [ "$at" -lt "$msize" ]; do
		tail -c +$((at + 1)) "$model" | head -c "$psize" > "$cut"
		want=$((msize - at)); [ "$want" -le "$psize" ] || want=$psize
		[ "$(stat -c %s "$cut")" -eq "$want" ] || { echo "mkimage: cutting $model at $at failed" >&2; exit 1; }
		if [ "$n" -eq 1 ]; then pname=$name; else pname=$name.$n; fi
		mcopy -i "$part" "$cut" "::/$pname"
		at=$((at + psize)) n=$((n + 1))
	done
	rm -f "$cut"
fi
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
