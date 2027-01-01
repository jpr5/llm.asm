#!/usr/bin/env bash
# Build a bootable TIE USB image for a model and write it to a USB drive.
#
#   ./buildusb-writeusb.sh MODEL [DRIVE] [options]      build, then write
#   ./buildusb-writeusb.sh --image IMG [DRIVE] [options] write an image built before
#
#   MODEL   the model file: a .asmbin for --target os; a .asmbin or a .gguf for
#           x86 and arm64 (the bare-metal platform reads both); a .gguf for
#           the GPU targets
#   DRIVE   sdX or /dev/sdX (Linux), diskN or /dev/diskN (macOS). Must be a
#           whole USB disk of at most 64 GB. Leave it out when exactly one such
#           disk is plugged in. Internal disks, disks that hold the running
#           system and USB drives over 64 GB are refused.
#
# Targets (--target, default os):
#   os            x86-64 PCs: the bare-metal OS (02-baremetal-os, make os) behind
#                 its own UEFI loader (02-baremetal-os/uefi_loader.asm) on a FAT32
#                 ESP (scripts/mkuefi_img.py): screen (GOP framebuffer) and USB
#                 or PS/2 keyboard, or COM1; models over 4 GiB in chunks. UEFI
#                 boot. --iso: a GRUB hybrid ISO instead (scripts/mkiso.sh, the
#                 make os-iso image), which also boots on BIOS machines.
#   x86           TIE's x86-64 bare-metal server (x86/baremetal, BOOTX64.EFI),
#                 the amd64 raw image's layout (aarch64/baremetal/mkimage.sh):
#                 HTTP API on the cards the platform drives (virtio-net, ENA,
#                 gVNIC, netvsc), else the serial console prompt.
#   arm64         the same for ARM64 (aarch64/baremetal, BOOTAA64.EFI).
#   ga10x, ad10x, gb20x  the no-OS GPU image (scripts/gpu/image.sh, tie build
#                 --gpu): TIE's x86 platform with the GPU engine and NVIDIA's GSP
#                 firmware, fetched and checked by scripts/gpu/firmware.sh.
#                 ga10x: GA102 (A10G, RTX 30xx); ad10x: AD102 / AD104 (L4,
#                 L40S, RTX 40xx); gb20x: GB202 / GB203 (RTX PRO 6000 Blackwell,
#                 RTX 5090; run in the cloud only). Needs the checkout's GPU paths.
#
# Options:
#   --target T         as above
#   --iso              (os) GRUB hybrid ISO, BIOS and UEFI
#   --cmdline "..."    (os) kernel options, e.g. "ctx_len=2048 threads=8"
#   --net              (os) the NET=1 kernel (e1000, i219, r8169, RTL8139,
#                      virtio-net, USB CDC-ECM; /net)
#   --qwen35           (os, x86) the Qwen3.5 build of the engine (os: --iso only,
#                      the UEFI loader reads .asmbin v1 / v2 / v4)
#   --cfg FILE         (x86, arm64, GPU) LLM.CFG to use instead of the default
#                      (mode=server, model_path=, port=8080, model_name=; never a token)
#   --name NAME        model_name= in LLM.CFG (default: the model file's name)
#   --out DIR          where the image goes (default build/usb)
#   --build-only       build the image, don't write it
#   --image IMG        write IMG (built before, on this or another machine)
#   --yes              don't ask for the drive name before writing
#   --list             list the USB disks that qualify, then exit
#
# Building needs Linux (or the repo's container) and what each target's
# make / image script needs (docs/USB.md). Writing works on Linux and macOS.
#
# Examples:
#   ./buildusb-writeusb.sh models/qwen3-0.6b-q8_0.asmbin            # PC, to the only USB disk
#   ./buildusb-writeusb.sh models/qwen3-0.6b-q8_0.asmbin sdb --iso
#   ./buildusb-writeusb.sh Qwen3-0.6B-Q8_0.gguf --target arm64 --build-only
#   ./buildusb-writeusb.sh Qwen3-4B-Q4_K_M.gguf --target ad10x --build-only
#   ./buildusb-writeusb.sh --image build/usb/tie-os-qwen3-0.6b-q8_0.img disk4   # on a Mac
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OS=${USB_OS:-$(uname -s)}               # USB_OS, USB_DEV_DIR, USB_SYS_BLOCK: scripts/test_buildusb.sh only
DEV=${USB_DEV_DIR:-/dev}
SYSB=${USB_SYS_BLOCK:-/sys/block}
MAX_USB_BYTES=$((64 * 1024 * 1024 * 1024))

die()  { echo "error: $*" >&2; exit 1; }
# shellcheck source=scripts/dist/cfg.sh
. "$REPO/scripts/dist/cfg.sh"
info() { echo "==> $*"; }
gb()   { awk -v b="$1" 'BEGIN{printf "%.1f GB", b/1e9}'; }
fsize() { wc -c < "$1" | tr -d ' '; }

# ---------------------------------------------------------------------------
# Drives: whole USB disks of at most 64 GiB, never one that holds the running system
# ---------------------------------------------------------------------------
# a block device, or (a test's USB_DEV_DIR) a regular file standing in for one
is_dev() { [[ -b $1 ]] || { [[ $DEV != /dev ]] && [[ -f $1 ]]; }; }

# macOS: one key of `diskutil info -plist` (empty if absent)
dk() { diskutil info -plist "$1" 2>/dev/null | plutil -extract "$2" raw -o - - 2>/dev/null || true; }

usb_disks() {   # every qualifying whole disk, one name per line
    local d i
    case $OS in
    Linux)
        lsblk -bdn -o NAME,TYPE,SIZE,TRAN | awk -v max="$MAX_USB_BYTES" '$2=="disk" && $4=="usb" && $3+0>0 && $3+0<=max {print $1}' ;;
    Darwin)
        i=0
        while d=$(diskutil list -plist external physical 2>/dev/null | plutil -extract "WholeDisks.$i" raw -o - - 2>/dev/null); do
            i=$((i + 1))
            [[ $(dk "$d" BusProtocol) == USB ]] || continue
            sz=$(dk "$d" Size)
            [[ $sz =~ ^[0-9]+$ ]] && (( sz > 0 && sz <= MAX_USB_BYTES )) && echo "$d"
        done ;;
    *) die "writing needs Linux or macOS (this is $OS)" ;;
    esac
}

system_disks() {   # Linux: whole disks behind /, /boot, /boot/efi, /home and active swap
    local mp src d
    for mp in / /boot /boot/efi /home; do
        [[ -e $mp ]] || continue
        src=$(findmnt -rn -o SOURCE --target "$mp") || die "failed to resolve mount source for $mp"
        src=${src%%\[*}
        [[ $src == /dev/* ]] || continue
        d=$(lsblk -rn -s -o KNAME,TYPE "$src") || die "failed to inspect ancestor disks for $src"
        awk '$2=="disk"{print $1}' <<<"$d"
    done
    if [[ -r /proc/swaps ]]; then
        while read -r src; do
            [[ $src == /dev/* ]] || continue
            d=$(lsblk -rn -s -o KNAME,TYPE "$src") || die "failed to inspect ancestor disks for $src"
            awk '$2=="disk"{print $1}' <<<"$d"
        done < <(awk 'NR>1{print $1}' /proc/swaps)
    fi
}

mac_system_disks() {   # macOS: the whole disk of / and the physical stores of its APFS container
    local w s i
    w=$(dk / ParentWholeDisk); [[ -n $w ]] || die "could not find the disk of /; refusing"
    echo "$w"
    i=0
    while s=$(diskutil info -plist "$w" 2>/dev/null | plutil -extract "APFSPhysicalStores.$i.APFSPhysicalStore" raw -o - - 2>/dev/null); do
        i=$((i + 1))
        dk "$s" ParentWholeDisk
    done
}

drive_size() {
    case $OS in
    Linux) lsblk -bdn -o SIZE "$DEV/$1" ;;
    Darwin) dk "$1" Size ;;
    esac
}

check_drive() {   # $1 = sdX / diskN -> dies unless it's a safe USB target (<= 64 GiB)
    local d="$1" sz sys
    [[ $d =~ ^[A-Za-z0-9]+$ ]] || die "'$d' is not a drive name (sdX or diskN)"
    is_dev "$DEV/$d" || die "$DEV/$d is not a block device"
    case $OS in
    Linux)
        [[ $(lsblk -dn -o TYPE "$DEV/$d") == disk ]] || die "$DEV/$d is not a whole disk (give sdX, not a partition)"
        [[ $(lsblk -dn -o TRAN "$DEV/$d") == usb ]] || die "$DEV/$d is not a USB disk (transport: $(lsblk -dn -o TRAN "$DEV/$d" || echo unknown)); refusing"
        readlink -f "$SYSB/$d" | grep -q '/usb[0-9]*/' || die "$DEV/$d is not on a USB bus in sysfs; refusing"
        sys=$(system_disks) || die "could not determine system disks; refusing" ;;
    Darwin)
        [[ $(dk "$d" WholeDisk) == true ]] || die "$DEV/$d is not a whole disk (give diskN, not a partition)"
        [[ $(dk "$d" Internal) == false ]] || die "$DEV/$d is an internal disk; refusing"
        [[ $(dk "$d" BusProtocol) == USB ]] || die "$DEV/$d is not a USB disk (protocol: $(dk "$d" BusProtocol)); refusing"
        [[ $(dk "$d" VirtualOrPhysical) != Virtual ]] || die "$DEV/$d is a virtual disk; refusing"
        sys=$(mac_system_disks) || die "could not determine system disks; refusing" ;;
    *) die "writing needs Linux or macOS (this is $OS)" ;;
    esac
    sz=$(drive_size "$d") || die "could not determine size of $DEV/$d; refusing"
    [[ $sz =~ ^[0-9]+$ ]] || die "unexpected size '$sz' for $DEV/$d; refusing"
    (( sz > 0 && sz <= MAX_USB_BYTES )) || die "$DEV/$d is $(gb "$sz") (over 64 GB limit); refusing"
    if grep -qx "$d" <<<"$sys"; then die "$DEV/$d holds the running system; refusing"; fi
}

describe_drive() {
    case $OS in
    Linux) lsblk -dn -o SIZE,VENDOR,MODEL,SERIAL "$DEV/$1" | sed 's/  */ /g;s/^ //' ;;
    Darwin) echo "$(gb "$(dk "$1" Size)") $(dk "$1" MediaName)" ;;
    esac
}

mounted() {   # Linux: the partitions of $1 with a mounted filesystem. Fails when lsblk doesn't say
    local l
    l=$(lsblk -rn -o KNAME,MOUNTPOINTS "$DEV/$1") || return 1
    grep -qE "^$1( |$)" <<<"$l" || return 1
    awk 'NF>1{print $1}' <<<"$l" | sort -u
}

list_drives() {
    local d n=0 all
    all=$(usb_disks)
    for d in $all; do n=$((n + 1)); done
    for d in $all; do
        printf "  %-8s %s" "$d" "$(describe_drive "$d")"
        (( n == 1 )) && printf "  <- used when you don't name a drive"
        echo
    done
    (( n )) || echo "  No USB drive (<= 64 GB) plugged in. Plug one in, or use --build-only."
    echo "  Internal disks and USB drives over 64 GB are never offered and are refused if named."
}

usage() { sed -n '2,/^set -euo/{/^set -euo/d;s/^# \{0,1\}//;p;}' "${BASH_SOURCE[0]}"; }

# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------
TARGET=os ISO=0 CMDLINE="" NET=0 QWEN35=0 CFG="" NAME="" OUT_DIR="$REPO/build/usb"
BUILD_ONLY=0 YES=0 IMAGE="" MODEL="" DRIVE=""
while (( $# )); do
    case "$1" in
        --target) shift; case "${1:-}" in
                      os|x86|arm64) TARGET=$1 ;;
                      ga10x|nvidia-ga10x) TARGET=ga10x ;;
                      ad10x|nvidia-ad10x) TARGET=ad10x ;;
                      gb20x|nvidia-gb20x) TARGET=gb20x ;;
                      *) die "--target: os, x86, arm64, ga10x, ad10x or gb20x" ;;
                  esac ;;
        --iso) ISO=1 ;;
        --cmdline) shift; CMDLINE=${1-} ;;
        --net) NET=1 ;;
        --qwen35) QWEN35=1 ;;
        --cfg) shift; CFG=${1:-}; [[ -f $CFG ]] || die "--cfg: no file '$CFG'" ;;
        --name) shift; NAME=${1:-} ;;
        --out) shift; OUT_DIR=${1:?--out DIR} ;;
        --build-only) BUILD_ONLY=1 ;;
        --image) shift; IMAGE=${1:-}; [[ -f $IMAGE ]] || die "--image: no file '$IMAGE'" ;;
        --yes|-y) YES=1 ;;
        --list|-l) echo "USB DRIVES"; list_drives; exit 0 ;;
        -h|--help) usage; exit 0 ;;
        -*) die "unknown option $1" ;;
        *) if [[ -z $MODEL && -z $IMAGE ]]; then MODEL=$1
           elif [[ -z $DRIVE ]]; then DRIVE=${1#/dev/}
           else die "unexpected argument $1"; fi ;;
    esac
    shift
done
[[ -n $MODEL || -n $IMAGE ]] || { usage; exit 0; }
(( ! BUILD_ONLY )) || [[ -z $IMAGE ]] || die "--image writes an image; --build-only builds one"
if [[ -n $IMAGE ]]; then
    case $IMAGE in *.img|*.iso) ;; *) die "--image: an .img or .iso file" ;; esac
fi

# Pick and check the drive before the (long) build, so a mistake fails fast.
if (( ! BUILD_ONLY )); then
    if [[ -z $DRIVE ]]; then
        found=$(usb_disks); n=0
        for d in $found; do n=$((n + 1)); done
        (( n == 1 )) || { echo "USB DRIVES"; list_drives; die "found $n USB drives; name one (sdb, disk4)"; }
        DRIVE=$found
    fi
    check_drive "$DRIVE"
fi

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
cfg_default() {   # $1 = model name on the volume
    echo "mode=server"
    echo "model_path=$1"
    echo "port=8080"
    echo "model_name=$NAME"
    # as raw-image.sh: amd64 exact (any AVX2 CPU), arm64 the server's pick
    if [[ $TARGET == arm64 ]]; then echo "engine_args=--fast"; else echo "engine_args=--exact"; fi
}

build() {
    local base ext efi boot bmx crc
    [[ $OS == Linux ]] || die "building needs Linux (or the repo's container); copy the image here and use --image"
    [[ -f $MODEL ]] || die "no model file '$MODEL'"
    MODEL=$(cd "$(dirname "$MODEL")" && pwd)/$(basename "$MODEL")
    base=$(basename "$MODEL"); ext=${base##*.}; base=${base%.*}
    [[ -n $NAME ]] || NAME=$base
    cfg_value "the model's name (--name, or else the file's)" "$NAME"
    mkdir -p "$OUT_DIR"
    OUT_DIR=$(cd "$OUT_DIR" && pwd)
    (( ! ISO )) || [[ $TARGET == os ]] || die "--iso is for --target os"
    [[ -z $CMDLINE && $NET == 0 ]] || [[ $TARGET == os ]] || die "--cmdline and --net are for --target os"
    [[ -z $CFG ]] || [[ $TARGET != os ]] || die "--cfg is for x86, arm64 and the GPU targets (os: --cmdline)"
    (( ! QWEN35 )) || [[ $TARGET == os || $TARGET == x86 ]] || die "--qwen35 is for os and x86 (the arm64 image reads both)"
    case $TARGET in
    os)
        [[ $ext == asmbin ]] || die "--target os boots an .asmbin (scripts/export_gguf_qwen3.py converts a Qwen3 GGUF)"
        # the Makefile's names: build/asm-llm-os$(OS_SUFFIX).elf (Multiboot) and
        # build/os$(OS_SUFFIX)/asm-llm-os.elf64 (the UEFI loader's), OS_SUFFIX -qwen35, then -net
        local mk=(make -s -C "$REPO" os) suffix=""
        if (( QWEN35 )); then
            (( ISO )) || die "--qwen35 needs --iso: the UEFI loader reads .asmbin v1, v2 and v4, not Qwen3.5's v3"
            mk+=(MODEL_ARCH=qwen35); suffix="-qwen35"
        fi
        (( NET )) && { mk+=(NET=1); suffix="$suffix-net"; }
        info "Building the OS kernel (${mk[*]:4})"
        "${mk[@]}"
        if (( ISO )); then
            IMG="$OUT_DIR/tie-os$suffix-$base.iso"
            info "Packing $IMG (GRUB, BIOS + UEFI)"
            bash "$REPO/scripts/mkiso.sh" "$REPO/build/asm-llm-os$suffix.elf" "$MODEL" "$IMG" "$CMDLINE"
        else
            IMG="$OUT_DIR/tie-os$suffix-$base.img"
            local loader="$OUT_DIR/BOOTX64.EFI"
            info "Assembling the UEFI loader"
            nasm -f bin -w+all -I"$REPO/02-baremetal-os/" -I"$REPO/shared/" \
                "$REPO/02-baremetal-os/uefi_loader.asm" -o "$loader"
            info "Packing $IMG (MBR + FAT32 ESP)"
            python3 "$REPO/scripts/mkuefi_img.py" --loader "$loader" \
                --kernel "$REPO/build/os$suffix/asm-llm-os.elf64" --model "$MODEL" --out "$IMG" --cmdline "$CMDLINE"
        fi ;;
    x86|arm64)
        [[ $ext == asmbin || $ext == gguf ]] || die "--target $TARGET reads an .asmbin or a .gguf"
        # FAT32 holds no file of 4 GiB: parts of 4000 MiB (aarch64/baremetal/mkimage.sh)
        part=0; (( $(fsize "$MODEL") < 4294967296 )) || part=4194304000
        if [[ $TARGET == arm64 ]]; then
            info "Building BOOTAA64.EFI (make baremetal-a64)"
            make -s -C "$REPO" baremetal-a64 BM_ENGINE=asmllm
            efi="$REPO/build/a64/bm/asmllm-dual/BOOTAA64.EFI" boot=BOOTAA64.EFI
        else
            bmx=asmllm; (( QWEN35 )) && bmx=asmllm-qwen35
            info "Building BOOTX64.EFI (make baremetal-x86 BMX_ENGINE=$bmx)"
            make -s -C "$REPO" baremetal-x86 BMX_ENGINE=$bmx
            efi="$REPO/build/x86/bm/$bmx/BOOTX64.EFI" boot=BOOTX64.EFI
        fi
        IMG="$OUT_DIR/tie-$TARGET-$base.img"
        tmp=$(mktemp -d "$OUT_DIR/.usb.XXXXXX")
        trap 'rm -rf "${tmp:-}"' EXIT
        if [[ -n $CFG ]]; then cp "$CFG" "$tmp/LLM.CFG"; else cfg_default MODEL.BIN > "$tmp/LLM.CFG"; fi
        # (a line ends at CR, too)
        tr '\r' '\n' < "$tmp/LLM.CFG" | grep '^api_key=' > /dev/null && info "note: LLM.CFG has api_key=: keep this stick private"
        # the model check file (platform verify): a damaged stick refuses to boot the model
        crc="$tmp/MODEL.CRC"
        if command -v go >/dev/null 2>&1; then
            make -s -C "$REPO" tie-crc
            "$REPO/build/tie-crc" write --part "$part" -o "$crc" "$MODEL"
        else
            info "MODEL.CRC with scripts/tiecrc.py (no go here; about 10 MB/s)"
            python3 "$REPO/scripts/tiecrc.py" write --part "$part" -o "$crc" "$MODEL"
        fi
        info "Packing $IMG (GPT + FAT32 ESP)"
        BOOT_NAME=$boot MODEL_CRC=$crc sh "$REPO/aarch64/baremetal/mkimage.sh" "$IMG" "$efi" "$tmp/LLM.CFG" "$MODEL" MODEL.BIN ;;
    ga10x|ad10x|gb20x)
        [[ -f $REPO/scripts/gpu/image.sh ]] || die "this checkout has no GPU paths (scripts/gpu/)"
        [[ $ext == gguf ]] || die "the GPU engine reads GGUF files only"
        IMG="$OUT_DIR/tie-$TARGET-$base.img"
        local extra=""
        if [[ -n $CFG ]]; then   # image.sh writes mode, model, port and name; the rest of --cfg goes on
            tr '\r' '\n' < "$CFG" | grep '^api_key=' > /dev/null && die "no api_key= in --cfg for a GPU image (scripts/gpu/image.sh: BAKE_TOKEN=yes TOKEN_FILE=)"
            extra=$(tr '\r' '\n' < "$CFG" | grep -vE '^[[:space:]]*(#|$)|^(mode|model|port|name)=' | tr '\n' ' ' || true)
        fi
        info "Building the GPU image (scripts/gpu/image.sh nvidia-$TARGET)"
        WEIGHTS="$MODEL" TIE_MODEL_NAME="$NAME" EXTRA_CFG="$extra" NOOS_HTTPS="${TIE_NOOS_HTTPS:-0}" sh "$REPO/scripts/gpu/image.sh" "nvidia-$TARGET" "$IMG" ;;
    esac
    [[ -s $IMG ]] || die "no image at $IMG"
    info "Built $IMG ($(( $(fsize "$IMG") >> 20 )) MiB)"
}

if [[ -n $IMAGE ]]; then
    IMG=$IMAGE
else
    build
    if (( BUILD_ONLY )); then
        info "Not written: --build-only"
        exit 0
    fi
fi

# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------
check_drive "$DRIVE"   # again: the stick could have been swapped during the build
img_sz=$(fsize "$IMG")
dev_sz=$(drive_size "$DRIVE")
(( img_sz <= dev_sz )) || die "image ($((img_sz>>20)) MiB) is larger than $DEV/$DRIVE ($((dev_sz>>20)) MiB)"

stick=$(describe_drive "$DRIVE") || die "could not read what $DEV/$DRIVE is; refusing"
echo
echo "About to ERASE $DEV/$DRIVE: $stick"
case $OS in
Linux) lsblk -n -o NAME,SIZE,FSTYPE,LABEL,MOUNTPOINTS "$DEV/$DRIVE" | sed 's/^/    /' ;;
Darwin) diskutil list "$DRIVE" | sed 's/^/    /' ;;
esac
echo "and write $(basename "$IMG") ($((img_sz>>20)) MiB)."
if (( ! YES )); then
    read -r -p "Type the drive name ($DRIVE) to continue: " ans || ans=""
    [[ $ans == "$DRIVE" || $ans == "/dev/$DRIVE" ]] || die "not confirmed; nothing written"
fi

# the stick could have been swapped while the question stood
same_stick() {
    check_drive "$DRIVE"
    [[ $(describe_drive "$DRIVE") == "$stick" ]] || die "$DEV/$DRIVE is another drive now; nothing written"
}

case $OS in
Linux)
    # unmount every mountpoint of every partition on the stick (including multi-mounts)
    parts=$(mounted "$DRIVE") || die "could not find out what is mounted from $DEV/$DRIVE; refusing"
    while read -r part; do
        [[ -n $part ]] || continue
        info "Unmounting $DEV/$part"
        sudo umount --all-targets "$DEV/$part" || die "failed to unmount $DEV/$part"
    done <<<"$parts"
    same_stick
    parts=$(mounted "$DRIVE") || die "could not find out what is mounted from $DEV/$DRIVE; refusing"
    [[ -z $parts ]] || die "$DEV/$DRIVE still has mounted filesystems; refusing to write"
    out="$DEV/$DRIVE" oflag="" iflag=""
    [[ -b $out ]] && oflag="oflag=direct" iflag="iflag=direct"
    info "Writing to $out"
    sudo dd if="$IMG" of="$out" bs=4194304 $oflag conv=fsync status=progress
    sync ;;
Darwin)
    diskutil unmountDisk "$DEV/$DRIVE" || die "failed to unmount $DEV/$DRIVE"
    same_stick
    out="$DEV/r$DRIVE" iflag=""             # the raw node: much faster than the buffered one
    is_dev "$out" || out="$DEV/$DRIVE"
    info "Writing to $out (no progress shown; Ctrl-T prints it)"
    sudo dd if="$IMG" of="$out" bs=4194304
    sync ;;
esac

# read the whole image back: the model too, a stick that drops writes fails here
info "Verifying"
if cmp "$IMG" <(sudo dd if="$out" bs=4194304 $iflag count=$(( (img_sz + 4194303) / 4194304 )) 2>/dev/null | head -c "$img_sz"); then
    [[ $OS == Darwin ]] && { diskutil eject "$DEV/$DRIVE" >/dev/null 2>&1 || true; }
    info "Done: $DEV/$DRIVE holds $(basename "$IMG"). Safe to remove."
else
    die "read-back of $DEV/$DRIVE differs from the image"
fi
