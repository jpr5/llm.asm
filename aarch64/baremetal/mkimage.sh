#!/bin/sh
# mkimage.sh -- GPT disk image with one EFI system partition (FAT):
#   \EFI\BOOT\BOOTAA64.EFI   the bare-metal image (BOOT_NAME=BOOTX64.EFI for
#                            the x86-64 image, x86/baremetal/)
#   \LLM.CFG                 configuration (see platform/cfg.s)
#   \<model file>            payload named by model_path= in LLM.CFG (optional)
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
# MODEL_FIRST=yes: for the no-OS GPU images. The model is the first thing on the
#   partition, then its check file, then PLE_FILE (a Qwen4 model's second file, as
#   PLE.GGUF) with PLE_CRC; the partition has at least 192 MiB beside them (MODEL_ROOM_MIB: tests). So where the
#   model lies depends on the model alone, not on the boot file or the settings,
#   and the images of all releases can share its blocks where they are stored
#   (scripts/dist/share-aws.py). The names and times on the disk are made from its
#   files and SOURCE_DATE_EPOCH: the same files give the same image, byte for byte.
# Needs od, dosfstools (mkfs.fat), mtools (mmd, mcopy) and gdisk (sgdisk).
set -eu
out=$1 efi=$2 cfg=$3 model=${4:-} name=${5:-}
[ -n "$model" ] && [ -z "$name" ] && name=$(basename "$model")
tmpcrc='' part='' made=''
trap 'rm -f "$part" "$tmpcrc" "$made"' EXIT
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
first=${MODEL_FIRST:-}
if [ -n "$first" ]; then
	{ [ "$first" = yes ] && [ -n "$model" ]; } || { echo "mkimage: MODEL_FIRST is yes or unset, and needs a model" >&2; exit 1; }
	large=$msize
	[ -z "$crc" ] || large=$((large + $(stat -c %s "$crc")))
	if [ -n "${PLE_FILE:-}" ]; then
		two=$(( $(stat -L -c %s "$PLE_FILE") + $(stat -c %s "$PLE_CRC") ))
		large=$((large + two)) bytes=$((bytes + two))
	fi
	room=$(( ${MODEL_ROOM_MIB:-192} << 20 ))
	[ "$bytes" -ge $((large + room)) ] || bytes=$((large + room))
elif [ -n "${PLE_FILE:-}" ]; then
	echo "mkimage: PLE_FILE goes with MODEL_FIRST=yes" >&2; exit 1
fi
mib=$(( (bytes + (bytes >> 6)) / 1048576 + 8 ))
[ "$mib" -lt "${IMAGE_MIB:-40}" ] && mib=${IMAGE_MIB:-40}
# Clusters as large as FAT32 allows (it needs 65,525 of them): the loader goes
# back in the model file for tensors out of order, and the firmware then walks
# the file's cluster chain from its start.
cl=1
while [ "$cl" -lt 128 ] && [ $((mib * 1024 / cl)) -ge 70000 ]; do cl=$((cl * 2)); done
# on_disk NAME: the size of a file in the partition's root
on_disk() { mdir -i "$part" "::/$1" | sed -n 's/^ *1 file  *\([0-9 ]*\) bytes.*/\1/p' | tr -d ' '; }
# in_parts FILE NAME PARTSIZE: FILE onto the partition, cut where PARTSIZE isn't 0
in_parts() {
	if [ "$3" -eq 0 ]; then mcopy -i "$part" "$1" "::/$2"; return; fi
	n=1 at=0 all=$(stat -L -c %s "$1")
	while [ "$at" -lt "$all" ]; do
		want=$((all - at)); [ "$want" -le "$3" ] || want=$3
		if [ "$n" -eq 1 ]; then pname=$2; else pname=$2.$n; fi
		# straight onto the disk: a copy beside it would write a large model twice.  Then its size there: a pipe tells of no short read
		tail -c +$((at + 1)) "$1" | head -c "$3" | mcopy -i "$part" - "::/$pname"
		[ "$(on_disk "$pname")" = "$want" ] || { echo "mkimage: cutting $1 at $at failed" >&2; exit 1; }
		at=$((at + $3)) n=$((n + 1))
	done
}
boot() {
	mmd -i "$part" ::/EFI ::/EFI/BOOT
	mcopy -i "$part" "$efi" "::/EFI/BOOT/${BOOT_NAME:-BOOTAA64.EFI}"
	mcopy -i "$part" "$cfg" ::/LLM.CFG
}
licenses() {
	[ -n "${LICENSES_DIR:-}" ] || return 0
	mmd -i "$part" ::/LICENSES
	mcopy -i "$part" "$LICENSES_DIR"/* ::/LICENSES/
}
if [ -n "$first" ]; then
	# in its place on the disk at once, so the image is there only once while it is made
	export TZ=UTC0 SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-315619200}" MTOOLS_SKIP_CHECK=1
	id=$(cat "$efi" "$cfg" ${crc:+"$crc"} | sha256sum | cut -c 1-64)
	guid() { printf '%s-%s-4%s-8%s-%s' "$(cut_id "$1" 8)" "$(cut_id $(($1 + 8)) 4)" "$(cut_id $(($1 + 12)) 3)" "$(cut_id $(($1 + 15)) 3)" "$(cut_id $(($1 + 18)) 12)"; }
	cut_id() { printf %s "$id" | cut -c "$1-$(($1 + $2 - 1))"; }
	made=$(mktemp "$out.new.XXXXXX")
	truncate -s "$((mib + 1))M" "$made"
	mkfs.fat -F 32 -s "$cl" -n LLMASM --invariant -i "$(cut_id 57 8)" --offset=2048 "$made" >/dev/null
	truncate -s "$((mib + 2))M" "$made"
	sgdisk -o -n "1:2048:+${mib}M" -t 1:ef00 -c 1:"EFI system" -U "$(guid 1)" -u "1:$(guid 31)" "$made" >/dev/null
	part=$made@@1M
	in_parts "$model" "$name" "$psize"
	[ -z "$crc" ] || mcopy -i "$part" "$crc" "::/$crcname"
	if [ -n "${PLE_FILE:-}" ]; then
		in_parts "$PLE_FILE" PLE.GGUF "$psize"
		mcopy -i "$part" "$PLE_CRC" ::/PLE.CRC
	fi
	boot
	licenses
	part=
	mv "$made" "$out"; made=
	ls -l "$out"
	exit 0
fi
# beside the output: /tmp is often a small tmpfs and the partition is as large as the model
part=$(mktemp "$out.part.XXXXXX")
truncate -s "${mib}M" "$part"
mkfs.fat -F 32 -s "$cl" -n LLMASM "$part" >/dev/null
boot
[ -z "$model" ] || in_parts "$model" "$name" "$psize"
[ -n "$crc" ] && mcopy -i "$part" "$crc" "::/$crcname"
licenses
rm -f "$out"
truncate -s "$((mib + 2))M" "$out"
sgdisk -o -n 1:2048:+${mib}M -t 1:ef00 -c 1:"EFI system" "$out" >/dev/null
dd if="$part" of="$out" bs=1M seek=1 conv=notrunc status=none
ls -l "$out"
