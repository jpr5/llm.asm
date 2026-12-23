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
# not an image: the GPU engine for scripts/gpu/vfio.sh nvidia-linux
nvidia-linux) dir=linux table=gpu_family_linux isa=sm86 chip= ;;
*) echo "bm.sh: no family $fam (nvidia-ga10x, nvidia-ad10x, null; nvidia-linux for vfio.sh)" >&2; exit 2 ;;
esac
out=$top/build/gpu/bm/$fam
src=$top/build/gpu/bm-src
rm -rf "$src" "$out"
mkdir -p "$src/scripts" "$out"
cp -R "$top/00-engine" "$src/00-engine"
cp -R "$top/gpu/upstream/shared" "$src/shared"
cp "$top/gpu/upstream/scripts/check_isa.py" "$src/scripts/"
bm=$src/00-engine/baremetal

# 1. the model engine blobs, each linked at a fixed base with its relocations
#    kept and packed by upstream's m3_blob.py:
#    - TIE's op runtime with its graph programs and kernel pack
#      (scripts/gpu/ops.sh: gpu/bm/runtime/ops, gpu/bm/kernels/<isa>),
#    - upstream's qwen35 objects for the ISA (gpu/bm/q35blob.ld), for the
#      Qwen3.5 files no graph program serves (gpu/bm/engine.asm)
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log"
cp "$top/build/gpu/ops/tops.blob" "$out/tops.blob"
make -s -C "$bm/qwen35" GPU_ISA=$isa build/bm_qwen35_main.o build/kernels.o build/math.o build/tokenizer.o build/pretok.o
q=$bm/qwen35/build
ld -static -nostdlib -q -z noexecstack -T "$top/gpu/bm/q35blob.ld" -o "$out/q35.elf" \
	"$q/bm_qwen35_main.o" "$q/kernels.o" "$q/math.o" "$q/tokenizer.o" "$q/pretok.o"
python3 "$bm/m3/m3_blob.py" "$out/q35.elf" "$out/q35.blob"
sym() { # ELF BASE_SYMBOL SYMBOL: offset of a symbol of a blob from its base
	_b=$(nm "$1" | awk -v s="$2" '$3 == s { print $1; exit }')
	_a=$(nm "$1" | awk -v s="$3" '$3 == s { print $1; exit }')
	[ -n "$_a" ] && [ -n "$_b" ] || { echo "bm.sh: the model engine $1 has no symbol $3" >&2; exit 1; }
	echo $(( 0x$_a - 0x$_b ))
}
# what the GPU engine reads in each blob: the end of its code, the VRAM
# address of the logits of the last token, the vocabulary size and the
# temperature word (its sampler: gpu/bm/engine.asm, "Sampling"), the GPU's
# SM count, which it writes before the entry (the stream-K GEMM grids), and
# the op runtime's probe and mode word (exact mode), its copy of the head's
# output to the host, the id that ends a turn, and a second GGUF (Qwen4's)
te=$top/build/gpu/ops/tops.elf
blobsyms="-DBLOB_TEXT_END=$(sym "$te" ops_entry __tie_text_end) -DBLOB_LOGITS=$(sym "$te" ops_entry logits_va)"
blobsyms="$blobsyms -DBLOB_VOCAB=$(sym "$te" ops_entry vocab) -DBLOB_TEMP=$(sym "$te" ops_entry temperature)"
blobsyms="$blobsyms -DBLOB_SMS=$(sym "$te" ops_entry gpu_sm_count) -DBLOB_PROBE=$(sym "$te" ops_entry ops_probe)"
blobsyms="$blobsyms -DBLOB_MODE=$(sym "$te" ops_entry ops_mode) -DBLOB_DUMP=$(sym "$te" ops_entry ops_dump_logits)"
blobsyms="$blobsyms -DBLOB_IMEND=$(sym "$te" ops_entry tok_im_end) -DBLOB_PLE=$(sym "$te" ops_entry ops_ple_base)"
blobsyms="$blobsyms -DBLOB_PLE_SIZE=$(sym "$te" ops_entry ops_ple_size)"
qe=$out/q35.elf
blobsyms="$blobsyms -DBLOB2_TEXT_END=$(sym "$qe" bm_qwen35_entry __tie_text_end) -DBLOB2_LOGITS=$(sym "$qe" bm_qwen35_entry logits)"
blobsyms="$blobsyms -DBLOB2_VOCAB=$(sym "$qe" bm_qwen35_entry vocab) -DBLOB2_TEMP=$(sym "$qe" bm_qwen35_entry temperature)"
blobsyms="$blobsyms -DBLOB2_SMS=$(sym "$qe" bm_qwen35_entry gpu_sm_count)"

# 2. the family adapter
famflags=
if [ "$dir" = linux ]; then
	famflags="-I$top/build/gpu/ops-src/00-engine/kernels/sm86/dense/"
elif [ "$dir" != null ]; then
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
	-DBLOB_FILE="'$out/tops.blob'" -DBLOB2_FILE="'$out/q35.blob'" $blobsyms \
	"$top/gpu/bm/engine.asm" -o "$out/engine.o"
nasm -f elf64 -I"$top/shared/" "$top/shared/math.asm" -o "$out/math.o"
#    and its front end: the CPU engine's own tokenizers and chat templates
#    (gpu/bm/front.asm), in its two builds, each one object with only its
#    table global (fe_base, fe_q35)
fe="-f elf64 -DFAST_Q8=1 -DAVX1=0 -DAVX_VNNI=0 -DGG_TOK_ONLY -I$top/shared/ -I$top/gpu/bm/"
for v in base q35; do
	case $v in base) q= mods="gguf tokenizer pretok arch" ;; q35) q=-DQWEN35=1 mods="gguf tokenizer pretok" ;; esac
	nasm $fe $q "$top/gpu/bm/front.asm" -o "$out/fe-$v.o"
	feobjs=$out/fe-$v.o
	for m in $mods; do
		nasm $fe $q "$top/shared/$m.asm" -o "$out/fe-$v-$m.o"
		feobjs="$feobjs $out/fe-$v-$m.o"
	done
	ld -r -o "$out/fe-$v.r.o" $feobjs
	objcopy --keep-global-symbol=fe_$v "$out/fe-$v.r.o" "$out/front_$v.o"
	rm -f $feobjs "$out/fe-$v.r.o"
done
if [ "$dir" = linux ]; then echo "bm: $out/engine.o ($fam: no image)"; exit 0; fi

# 4. TIE's platform objects, as make baremetal-x86 builds them, and the image.
#    main and metadata are built again with ENGINE_LATE: a server asks the
#    cloud for the user data first, so TIE_EXACT there reaches engine_init.
make -s -C "$top" baremetal-x86 > /dev/null
plat=$(sed -n 's/^BMX_PLAT_SRC := //p' "$top/Makefile")
objs=
for o in $plat; do
	case $o in
	main | metadata)
		nasm -f elf64 -DENGINE_LATE -I"$top/x86/baremetal/platform/" "$top/x86/baremetal/platform/$o.asm" -o "$out/$o.o"
		objs="$objs $out/$o.o" ;;
	*) objs="$objs $top/build/x86/bm/platform/$o.o" ;;
	esac
done
ld -pie --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
	-T "$top/x86/baremetal/platform/link.ld" $objs "$out/engine.o" "$out/front_base.o" "$out/front_q35.o" "$out/math.o" "$out/family.o" -o "$out/image.elf"
objcopy -O binary "$out/image.elf" "$out/BOOTX64.EFI"
truncate -s %4096 "$out/BOOTX64.EFI"
echo "bm: $out/BOOTX64.EFI ($fam, $(stat -c %s "$out/BOOTX64.EFI") bytes, sha256 $(sha "$out/BOOTX64.EFI"))"
