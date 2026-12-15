#!/bin/sh
# bm.sh [FAMILY] -- TIE's x86 bare-metal image with the GPU engine (BM_GPU):
# build/gpu/bm/FAMILY/BOOTX64.EFI. FAMILY: nvidia-ga10x (default), or null
# (no GPU: every path but the GPU's, for QEMU).
# bm.sh image FAMILY GGUF OUT [LLM.CFG] -- that EFI on a GPT disk image with
# LLM.CFG, the model as MODEL.GGUF, and (nvidia-*) NVIDIA's GSP firmware and
# licence (firmware.sh install).
#
# Layers (gpu/README.md):
#   platform, NIC drivers, HTTP API   TIE's x86/baremetal/platform, unchanged
#                                     (the same objects as make baremetal-x86)
#   GPU engine                        gpu/bm/engine.asm (TIE's engine interface)
#   model engine + kernel pack        upstream's bare-metal Qwen3.5 engine and
#                                     kernels/<isa>/qwen35-moe, as a blob
#   GPU family adapter                gpu/bm/<family>/family.asm: upstream's
#                                     drivers/<family> sources, unmodified,
#                                     with TIE-side glue
# Upstream's sources are built in a staging tree beside upstream's shared/
# (gpu/upstream), as build.sh does; nothing here touches the CPU images.
# Needs nasm, GNU ld / objcopy, python3, make, curl; image: mtools,
# dosfstools, gdisk.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
pins=$top/gpu/firmware.pins
version=$(awk '$1 == "version" { print $2 }' "$pins")
fw=$top/build/gpu/firmware/$version
sha() {
	if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

image() { # FAMILY GGUF OUT [CFG]
	fam=$1 gguf=$2 out=$3 cfg=${4:-}
	efi=$top/build/gpu/bm/$fam/BOOTX64.EFI
	[ -f "$efi" ] || { echo "bm.sh: build $fam first" >&2; exit 1; }
	tmp=$(mktemp -d)
	if [ -z "$cfg" ]; then
		cfg=$tmp/LLM.CFG
		printf 'mode=server\nmodel=MODEL.GGUF\n' > "$cfg"
	fi
	bytes=$(( $(stat -c %s "$efi") + $(stat -c %s "$gguf") + (100 << 20) ))
	mib=$(( (bytes + (bytes >> 6)) / 1048576 + 8 ))
	part=$tmp/esp.img
	truncate -s "${mib}M" "$part"
	mkfs.fat -F 32 -n LLMASM "$part" > /dev/null
	mmd -i "$part" ::/EFI ::/EFI/BOOT
	mcopy -i "$part" "$efi" ::/EFI/BOOT/BOOTX64.EFI
	mcopy -i "$part" "$cfg" ::/LLM.CFG
	gb=$(stat -c %s "$gguf")
	lim=${SPLIT_BYTES:-4194304000}
	if [ "$gb" -le "$lim" ]; then
		mcopy -i "$part" "$gguf" ::/MODEL.GGUF
	else
		# FAT32 holds files under 4 GiB: the first 4000 MiB as MODEL.GGUF,
		# the rest as MODEL.GGUF.2 (gpu/bm/engine.asm's engine_load joins them)
		head -c "$lim" "$gguf" > "$tmp/p1"
		tail -c +$((lim + 1)) "$gguf" > "$tmp/p2"
		mcopy -i "$part" "$tmp/p1" ::/MODEL.GGUF
		mcopy -i "$part" "$tmp/p2" ::/MODEL.GGUF.2
		rm -f "$tmp/p1" "$tmp/p2"
	fi
	case $fam in nvidia-*) sh "$top/scripts/gpu/firmware.sh" install "$part" ;; esac
	rm -f "$out"
	truncate -s "$((mib + 2))M" "$out"
	sgdisk -o -n 1:2048:+${mib}M -t 1:ef00 -c 1:"EFI system" "$out" > /dev/null
	dd if="$part" of="$out" bs=1M seek=1 conv=notrunc status=none
	rm -rf "$tmp"
	echo "image: $out ($fam, $(basename "$gguf"), EFI sha256 $(sha "$efi"))"
}
if [ "${1:-}" = image ]; then shift; image "$@"; exit 0; fi

fam=${1:-nvidia-ga10x}
# family: adapter directory, its table, the kernel pack's directory, the
# chip whose booter bindata NVIDIA's sources give (gpu/bm/<dir>/family.asm)
case $fam in
nvidia-ga10x) dir=ga10x table=gpu_family_ga10x isa=sm86 chip=GA102 ;;
nvidia-ad10x) dir=ad10x table=gpu_family_ad10x isa=sm86 chip=AD102 ;;
null)         dir=null table=gpu_family_null isa=sm86 chip= ;;
*) echo "bm.sh: no family $fam (nvidia-ga10x, nvidia-ad10x, null)" >&2; exit 2 ;;
esac
out=$top/build/gpu/bm/$fam
src=$top/build/gpu/bm-src
rm -rf "$src" "$out"
mkdir -p "$src/scripts" "$out"
cp -R "$top/00-engine" "$src/00-engine"
cp -R "$top/gpu/upstream/shared" "$src/shared"
cp "$top/gpu/upstream/scripts/check_isa.py" "$src/scripts/"
bm=$src/00-engine/baremetal

# 1. the model engine blob: upstream's qwen35 objects for the ISA, linked at
#    upstream's base with relocations kept (gpu/bm/q35blob.ld), packed by
#    upstream's m3_blob.py
make -s -C "$bm/qwen35" GPU_ISA=$isa build/bm_qwen35_main.o build/kernels.o build/math.o build/tokenizer.o build/pretok.o
q=$bm/qwen35/build
ld -static -nostdlib -q -z noexecstack -T "$top/gpu/bm/q35blob.ld" -o "$out/q35.elf" \
	"$q/bm_qwen35_main.o" "$q/kernels.o" "$q/math.o" "$q/tokenizer.o" "$q/pretok.o"
python3 "$bm/m3/m3_blob.py" "$out/q35.elf" "$out/q35.blob"
sym() { # offset of a symbol of the blob from its base
	_a=$(nm "$out/q35.elf" | awk -v s="$1" '$3 == s { print $1; exit }')
	[ -n "$_a" ] || { echo "bm.sh: the model engine has no symbol $1" >&2; exit 1; }
	echo $(( 0x$_a - 0x$base ))
}
base=$(nm "$out/q35.elf" | awk '$3 == "bm_qwen35_entry" { print $1 }')
text_end=$(sym __tie_text_end)
# what the GPU engine's sampler reads in the model engine: the VRAM address
# of the logits of the last token, the vocabulary size, and the temperature
# word its decode path checks (gpu/bm/engine.asm, "Sampling")
blobsyms="-DBLOB_LOGITS=$(sym logits) -DBLOB_VOCAB=$(sym vocab) -DBLOB_TEMP=$(sym temperature)"
# and the GPU's SM count, which the GPU engine writes before the entry (the
# kernel pack's stream-K GEMM grids)
blobsyms="$blobsyms -DBLOB_SMS=$(sym gpu_sm_count)"
# 1b. TIE's op-interface model engine (Qwen3 dense on gpu/bm/ops, the sm86
#     pack), the second blob: scripts/gpu/ops.sh
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log"
cp "$top/build/gpu/ops/tq3.blob" "$out/tq3.blob"
text_end2=$(cat "$top/build/gpu/ops/tq3.text_end")

# 2. the family adapter
famflags=
if [ "$dir" != null ]; then
	sh "$top/scripts/gpu/firmware.sh" fetch
	read -r url n h <<EOF
$(awk '$1 == "source" { print $2, $3, $4 }' "$pins")
EOF
	tgz=$top/build/gpu/dl/open-gpu-kernel-modules-$version.tar.gz
	mkdir -p "$(dirname "$tgz")"
	if ! { [ -f "$tgz" ] && [ "$(sha "$tgz")" = "$h" ]; }; then
		echo "bm.sh: downloading $url"
		curl -fsSL --retry 3 -o "$tgz.tmp" "$url"
		mv "$tgz.tmp" "$tgz"
	fi
	[ "$(wc -c < "$tgz" | tr -d ' ')" = "$n" ] && [ "$(sha "$tgz")" = "$h" ] ||
		{ echo "bm.sh: $tgz is not the pinned source" >&2; exit 1; }
	mkdir -p "$bm/build"
	tar -xzf "$tgz" -C "$bm/build"
	(cd "$bm" && python3 tests/extract_ga102_blobs.py "build/open-gpu-kernel-modules-$version" build/ga102_blobs.inc $chip)
	gsp=$fw/gsp_ga10x.bin
	famflags="-DGSP_BYTES=$(stat -c %s "$gsp") -DGSP_CRC32=0x$(python3 -c 'import sys,zlib; print("%08x" % zlib.crc32(open(sys.argv[1],"rb").read()))' "$gsp")"
fi
# BM_FAMFLAGS: test builds only (-DNULL_PCI_ASSIGN_TEST=1 or 2, gpu/bm/null/family.asm)
nasm -f elf64 $famflags ${BM_FAMFLAGS:-} -I"$top/gpu/bm/" -I"$bm/" "$top/gpu/bm/$dir/family.asm" -o "$out/family.o"

# 3. the GPU engine, and the sampler of TIE's CPU engine (shared/math.asm:
#    sample_top_p, the same temperature / top-p / xorshift64* sampling)
nasm -f elf64 -I"$top/x86/baremetal/platform/" -I"$top/gpu/bm/" -DGPU_FAMILY=$table \
	-DBLOB_FILE="'$out/q35.blob'" -DBLOB_TEXT_END=$text_end $blobsyms \
	-DBLOB2_FILE="'$out/tq3.blob'" -DBLOB2_TEXT_END=$text_end2 "$top/gpu/bm/engine.asm" -o "$out/engine.o"
nasm -f elf64 -I"$top/shared/" "$top/shared/math.asm" -o "$out/math.o"

# 4. TIE's platform objects, as make baremetal-x86 builds them, and the image
make -s -C "$top" baremetal-x86 > /dev/null
plat=$(sed -n 's/^BMX_PLAT_SRC := //p' "$top/Makefile")
objs=
for o in $plat; do objs="$objs $top/build/x86/bm/platform/$o.o"; done
ld -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
	-T "$top/x86/baremetal/platform/link.ld" $objs "$out/engine.o" "$out/math.o" "$out/family.o" -o "$out/image.elf"
objcopy -O binary "$out/image.elf" "$out/BOOTX64.EFI"
truncate -s %4096 "$out/BOOTX64.EFI"
echo "bm: $out/BOOTX64.EFI ($fam, $(stat -c %s "$out/BOOTX64.EFI") bytes, sha256 $(sha "$out/BOOTX64.EFI"))"
