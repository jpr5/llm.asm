#!/bin/sh
# bm.sh [FAMILY] -- TIE's x86 bare-metal image with the GPU engine (BM_GPU):
# build/gpu/bm/FAMILY/BOOTX64.EFI. FAMILY: nvidia-ga10x (default), or null
# (no GPU: every path but the GPU's, for QEMU).
# bm.sh image FAMILY GGUF OUT [LLM.CFG] -- that EFI on a GPT disk image with
# LLM.CFG, the model as MODEL.GGUF (and .2, .3 .. over 4000 MiB) with
# its check file, and (nvidia-*) NVIDIA's GSP firmware and
# licence (firmware.sh install).
#
# Layers (gpu/README.md):
#   platform, NIC drivers, HTTP API   TIE's x86/baremetal/platform, as in make
#                                     baremetal-x86, with what attests on AWS
#                                     (make baremetal-gpu-objs)
#   GPU engine                        gpu/bm/engine.asm (TIE's engine interface)
#   model engine + kernel pack        upstream's bare-metal Qwen3.5 engine and
#                                     kernels/<isa>/qwen35-moe, as a blob
#   GPU family adapter                gpu/bm/<family>/family.asm: upstream's
#                                     drivers/<family> sources, unmodified,
#                                     with TIE-side glue
# NOOS_HTTPS=1: the image with HTTPS of its own (shared/tls), as
# build/gpu/bm/FAMILY-https/BOOTX64.EFI: what a release has (scripts/gpu/image.sh). Needs an
# x86-64 Linux host.
# MODEL=FILE.gguf (scripts/gpu/image.sh sets it): the image for that model alone. scripts/gpu/cut.py leaves out of the op
# runtime what the file can't reach, the engine has one front end and no second model engine, and the finished
# file is searched for what should be gone. Without it, as for a release's boot files, every model's code is in it,
# but none that no model reaches.
# BM_GPU_FLAGS=-DPG_TEST_FRAMES=4: more for the platform's sources, for a test (scripts/gpu/test_receipt.sh).
# BMX_PARTS=-DBM_CLOUD=1: the platform for one cloud (x86/baremetal/platform/bm.inc); by default for all.
# Upstream's sources are built in a staging tree beside upstream's shared/
# (gpu/upstream), as build.sh does; nothing here touches the CPU images.
# Needs nasm, GNU ld / objcopy, python3, make, curl; image: mtools,
# dosfstools, gdisk.
# nvidia-gb20x-cc is nvidia-gb20x for a card in confidential mode, with NVIDIA's firmware 595 (GB20X_CC=595 or
# 610 with nvidia-gb20x says the same, for tests).
set -eu
[ "${1:-}" != nvidia-gb20x-cc ] || { : "${GB20X_CC:=595}"; export GB20X_CC; }
top=$(cd "$(dirname "$0")/../.." && pwd)
MODULES_OF=gpu; . "$top/scripts/modules.sh"
made=build$MODULE_DIR	# where make puts its own
case ${GB20X_CC:-} in "" | 595 | 610) ;; *) echo "bm.sh: GB20X_CC is 595 or 610: which of NVIDIA's releases (gpu/firmware-cc-*.pins)" >&2; exit 2 ;; esac
pins=$top/gpu/firmware${GB20X_CC:+-cc-$GB20X_CC}.pins
case ${NOOS_HTTPS:-0} in 0) https= tls= ;; 1) https=-https tls=-tls ;; *) echo "bm.sh: NOOS_HTTPS is 0 or 1" >&2; exit 2 ;; esac
version=$(awk '$1 == "version" { print $2 }' "$pins")
fw=$top/build/gpu/firmware/$version
sha() {
	if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}

image() { # FAMILY GGUF OUT [CFG]
	fam=$1 gguf=$2 out=$3 cfg=${4:-}
	efi=$top/build/gpu/bm/$fam$https/BOOTX64.EFI
	[ -f "$efi" ] || { echo "bm.sh: build $fam first" >&2; exit 1; }
	tmp=$(mktemp -d)
	if [ -z "$cfg" ]; then
		cfg=$tmp/LLM.CFG
		printf 'mode=server\nmodel_path=MODEL.GGUF\n' > "$cfg"
	fi
	# the check file names the parts a model over 4000 MiB is stored in
	crc=$tmp/MODEL.CRC
	if command -v go > /dev/null 2>&1; then
		make -s -C "$top" tie-crc
		"$top/build/tie-crc" write --part "${SPLIT_BYTES:-4194304000}" -o "$crc" "$gguf"
	else
		python3 "$top/scripts/tiecrc.py" write --part "${SPLIT_BYTES:-4194304000}" -o "$crc" "$gguf"
	fi
	EXTRA_BYTES=$((100 << 20)) BOOT_NAME=BOOTX64.EFI MODEL_CRC=$crc \
		sh "$top/aarch64/baremetal/mkimage.sh" "$out" "$efi" "$cfg" "$gguf" MODEL.GGUF > /dev/null
	case $fam in nvidia-*) sh "$top/scripts/gpu/firmware.sh" install "$out@@1M" ;; esac
	rm -rf "$tmp"
	echo "image: $out ($fam, $(basename "$gguf"), EFI sha256 $(sha "$efi"))"
}
if [ "${1:-}" = image ]; then shift; image "$@"; exit 0; fi
sh "$top/scripts/bm_names.sh"	# (the engine and the platform mean the same numbers)

fam=${1:-nvidia-ga10x}
# family: adapter directory, its table, the kernel pack's directory, the
# chip whose booter bindata NVIDIA's sources give (gpu/bm/<dir>/family.asm)
case $fam in
nvidia-ga10x) dir=ga10x table=gpu_family_ga10x isa=sm86 chip=GA102 ;;
nvidia-ad10x) dir=ad10x table=gpu_family_ad10x isa=sm86 chip=AD102 ;;
nvidia-gb20x | nvidia-gb20x-cc) dir=gb20x table=gpu_family_gb20x isa=sm86 chip=GB202 ;;
null)         dir=null table=gpu_family_null isa=sm86 chip= ;;
# not images: the GPU engine for scripts/gpu/vfio.sh nvidia-linux and amd-v710
nvidia-linux) dir=linux table=gpu_family_linux isa=sm86 chip= ;;
# nor this: a Blackwell in confidential mode, for vfio.sh nvidia-cc (docs/GPU-CC.md)
nvidia-cc)    dir=cc table=gpu_family_cc isa=sm120 chip= ;;
amd-v710)     dir=amd table=gpu_family_amd isa=gfx11 chip= ;;
*) echo "bm.sh: no family $fam (nvidia-ga10x, nvidia-ad10x, nvidia-gb20x, nvidia-gb20x-cc, null; nvidia-linux, nvidia-cc, amd-v710 for vfio.sh)" >&2; exit 2 ;;
esac
[ -z "${MODEL:-}" ] || case $dir in cc | amd) echo "bm.sh: MODEL is for NVIDIA's images and the nvidia-linux container, not for $fam" >&2; exit 2 ;; esac
case $https$dir in
-httpslinux | -httpscc | -httpsamd) echo "bm.sh: NOOS_HTTPS=1 is for an image: $fam is none" >&2; exit 2 ;;
esac
model=${MODEL:-}
case $model in "" | row:*) ;; *) [ -f "$model" ] || { echo "bm.sh: MODEL=$model is not a file" >&2; exit 1; }; model=$(cd "$(dirname "$model")" && pwd)/$(basename "$model") ;; esac
case ${HOPPER:-0} in 0 | 1) ;; *) echo "bm.sh: HOPPER is 1 or 0" >&2; exit 2 ;; esac
[ "${HOPPER:-0}" = 0 ] || [ "$dir" = linux ] || [ "$dir" = cc ] || { echo "bm.sh: HOPPER=1 is for nvidia-linux and nvidia-cc" >&2; exit 2; }
out=$top/build/gpu/bm/$fam$https
src=$top/build/gpu/bm-src
rm -rf "$src" "$out"
mkdir -p "$src/scripts" "$out"
cp -R "$top/00-engine" "$src/00-engine"
python3 "$top/scripts/gpu/vocab_runs.py" "$src/00-engine"
[ "$isa" != sm86 ] || python3 "$top/scripts/gpu/kq_tail.py" "$src/00-engine/kernels/sm86/dense"
cp -R "$top/gpu/upstream/shared" "$src/shared"
cp "$top/gpu/upstream/scripts/check_isa.py" "$src/scripts/"
bm=$src/00-engine/baremetal
split="python3 $top/scripts/nasm_split.py nasm"	# a section for each function: the image's link leaves out what nobody calls
case $dir in ga10x | ad10x) python3 "$top/scripts/gpu/nv_checks.py" "$bm" ga10x ;; esac
python3 "$top/scripts/gpu/code_room.py" "$src/00-engine"
python3 "$top/scripts/gpu/ple_bounds.py" "$src/00-engine"
python3 "$top/scripts/gpu/route_ids.py" "$src/00-engine"

# 1. the model engine blobs, each linked at a fixed base with its relocations
#    kept and packed by upstream's m3_blob.py:
#    - TIE's op runtime with its graph programs and kernel pack
#      (scripts/gpu/ops.sh: gpu/bm/runtime/ops, gpu/bm/kernels/<isa>),
#    - upstream's qwen35 objects for the ISA (gpu/bm/q35blob.ld), for the
#      Qwen3.5 files no graph program serves (gpu/bm/engine.asm)
#    A Blackwell image takes the runtime with the sm120 pack instead
#    (scripts/gpu/ops_sm120.sh), and refuses what no graph program serves.
#    amd-v710 has the op runtime alone, with the gfx11 pack (ops_gfx11.sh).
sym() { # ELF BASE_SYMBOL SYMBOL: offset of a symbol of a blob from its base
	_b=$(nm "$1" | awk -v s="$2" '$3 == s { print $1; exit }')
	_a=$(nm "$1" | awk -v s="$3" '$3 == s { print $1; exit }')
	[ -n "$_a" ] && [ -n "$_b" ] || { echo "bm.sh: the model engine $1 has no symbol $3" >&2; exit 1; }
	echo $(( 0x$_a - 0x$_b ))
}
. "$top/scripts/gpu/runtimes.sh"	# (once for all models: a release's jobs take it from one of them)
runtime() { runtime_make "$1" "$out/$1.log"; }	# SCRIPT: build/gpu/SCRIPT as scripts/gpu/SCRIPT.sh makes it
case $dir${HOPPER:-0} in cc1) o=ops_sm90 ;; gb20x* | cc*) o=ops_sm120 ;; amd*) o=ops_gfx11 ;; *) o=ops ;; esac
sms=	# the cards of the family, by their SMs: A10G; L4 and L40S; an RTX PRO 4500
case $dir in ga10x) sms=80 ;; ad10x) sms="58 142" ;; gb20x) sms=82 ;; linux) sms="80 58 142" ;; esac
tests=	# a container has the rows that TIE_FAST=t and TIE_EXACT=t start for a test; an image without an OS never takes a t
[ "$dir" != linux ] || tests=--tests
[ "$dir${BM_TEST_ROWS:+ test}" != "null test" ] || tests=--tests
runtime $o
ops=$top/build/gpu/$o
whole=$ops
if [ -d "$ops/parts" ]; then
	r=0
	{ python3 "$top/scripts/gpu/cut.py" link "$ops" "${model:-all}" "$out/cut" $tests && { [ -z "$model" ] || python3 "$top/scripts/gpu/cut.py" starts "$ops" "$out/cut" "$model" $sms $tests; }; } || r=$?
	if [ $r = 3 ]; then	# upstream's Qwen3.5 engine may take it: the image that every model has
		model=
		python3 "$top/scripts/gpu/cut.py" link "$ops" all "$out/cut"
	elif [ $r != 0 ]; then
		exit $r
	fi
	ops=$out/cut
fi
cp "$ops/tops.blob" "$out/tops.blob"
ccimg=	# the no-OS image for a card in confidential mode: the op runtime alone too, with the calls of gpu/bm/cc
[ -z "${GB20X_CC:-}" ] || [ "$dir" != gb20x ] || ccimg=yes
if [ "$dir" != cc ] && [ "$dir" != amd ] && [ "$dir" != gb20x ] && [ -z "$model" ]; then
make -s -C "$bm/qwen35" GPU_ISA=$isa build/bm_qwen35_main.o build/kernels.o build/math.o build/tokenizer.o build/pretok.o
q=$bm/qwen35/build
[ "$isa" != sm86 ] || python3 "$top/scripts/gpu/fmnmx_stalls.py" "$q/kernels.o"
[ "$isa" != sm86 ] || python3 "$top/scripts/gpu/load_barriers.py" "$q/kernels.o"
[ "$isa" != sm86 ] || python3 "$top/scripts/gpu/early_reads.py" "$q/kernels.o"
ld -static -nostdlib -q -z noexecstack -T "$top/gpu/bm/q35blob.ld" -o "$out/q35.elf" \
	"$q/bm_qwen35_main.o" "$q/kernels.o" "$q/math.o" "$q/tokenizer.o" "$q/pretok.o"
python3 "$bm/m3/m3_blob.py" "$out/q35.elf" "$out/q35.blob"
fi
# what the GPU engine reads in each blob: the end of its code, the VRAM
# address of the logits of the last token, the vocabulary size and the
# temperature word (its sampler: gpu/bm/engine.asm, "Sampling"), the GPU's
# SM count, which it writes before the entry (the stream-K GEMM grids), and
# the op runtime's probe and mode word (exact mode), its copy of the head's
# output to the host, the id that ends a turn, a second GGUF (Qwen4's), and
# whether a graph could not be made or run, and its call that keeps the start of a
# prompt
opsyms() { # PREFIX ELF: the op runtime's, as nasm definitions
	for _s in TEXT_END:__tie_text_end LOGITS:logits_va VOCAB:vocab TEMP:temperature SMS:gpu_sm_count PROBE:ops_probe \
		MODE:ops_mode DUMP:ops_dump_logits IMEND:tok_im_end PLE:ops_ple_base PLE_SIZE:ops_ple_size \
		FAILED:ops_failed KEEP:ops_keep LOST:ops_lost PICK:ops_pick_n; do
		_o=$(sym "$2" ops_entry "${_s#*:}") || exit 1
		printf ' -D%s_%s=%s' "$1" "${_s%%:*}" "$_o"
	done
	# (drafting's switch: the sm86 runtime alone has it, scripts/gpu/ops.sh)
	_o=$(sym "$2" ops_entry ops_draft 2> /dev/null) || _o=0
	printf ' -D%s_DRAFT=%s' "$1" "${_o:-0}"
	# (and the limit on what exact mode keeps on the card)
	_o=$(sym "$2" ops_entry ops_keep_mb 2> /dev/null) || _o=0
	printf ' -D%s_KEEP_MB=%s' "$1" "${_o:-0}"
	# (several requests in one pass: that runtime too)
	_o=$(sym "$2" ops_entry ops_slots 2> /dev/null) || _o=0
	printf ' -D%s_SLOTS=%s' "$1" "${_o:-0}"
	# (and the plan of a steering file: docs/STEERING.md)
	_o=$(sym "$2" ops_entry ops_steer) || exit 1
	printf ' -D%s_STEER=%s' "$1" "$_o"
	_o=$(sym "$2" ops_entry ops_steer_set) || exit 1
	printf ' -D%s_STEER_SET=%s' "$1" "$_o"
}
blobsyms=$(opsyms BLOB "$ops/tops.elf")
if [ "$dir" = cc ] || [ -n "$ccimg" ]; then
	# the runtime's calls beyond bm_env (gpu/bm/cc/client.asm; gpu/bm/gb20x/cc)
	for _s in SEND:g_fam_send BACK:g_fam_back ARM:g_fam_arm TURN:g_fam_turn; do
		blobsyms="$blobsyms -DBLOB_FAM_${_s%%:*}=$(sym "$ops/tops.elf" ops_entry "${_s#*:}")"
	done
elif [ "$dir" = amd ]; then
	blobsyms="$blobsyms -DNO_BLOB2 -DFAMILY_CHECK -DHOST_LOGITS"
elif [ "$dir" = gb20x ]; then
	blobsyms="$blobsyms -DNO_BLOB2"		# (it never took over there: upstream's engine has the sm86 kernels alone)
elif [ -n "$model" ]; then
	blobsyms="$blobsyms -DNO_BLOB2"
else
blobsyms="$blobsyms -DBLOB2_FILE='$out/q35.blob'"
qe=$out/q35.elf
blobsyms="$blobsyms -DBLOB2_TEXT_END=$(sym "$qe" bm_qwen35_entry __tie_text_end) -DBLOB2_LOGITS=$(sym "$qe" bm_qwen35_entry logits)"
blobsyms="$blobsyms -DBLOB2_VOCAB=$(sym "$qe" bm_qwen35_entry vocab) -DBLOB2_TEMP=$(sym "$qe" bm_qwen35_entry temperature)"
blobsyms="$blobsyms -DBLOB2_SMS=$(sym "$qe" bm_qwen35_entry gpu_sm_count)"
fi
[ -z "$model" ] || blobsyms="$blobsyms -DFRONT=fe_$(cat "$ops/front")"
# on NVIDIA's own driver a Volta GPU (Tesla V100) and a Blackwell one too: the op
# runtime with the sm70 and sm120 packs, two more blobs, which the engine takes when
# the family says so. HOPPER=1: the sm90 pack as well, for a test on an H100 or H200
# (docs/GPU-OPS.md, "The SM90 build"); what we ship has none, since it is still under test
if [ "$dir" = linux ]; then
	starts() { # OPS CUT SMS...: whether a card of this kind starts the model
		_r=0; python3 "$top/scripts/gpu/cut.py" starts "$1" "$2" "$model" $3 --any $tests || _r=$?
		case $_r in 0) ;; 4) return 1 ;; *) exit $_r ;; esac
	}
	runtime ops_sm70
	# (its runtime is there whole, or for a model that a V100 refuses not at all)
	mkdir "$out/seventy"; cp "$top/build/gpu/ops_sm70/tieops" "$out/seventy"
	if [ -z "$model" ] || starts "$top/build/gpu/ops_sm70" "$out/seventy" 80; then
		cp "$top/build/gpu/ops_sm70/tops.blob" "$out/tops70.blob"
		blobsyms="$blobsyms -DBLOB70_FILE='$out/tops70.blob'$(opsyms BLOB70 "$top/build/gpu/ops_sm70/tops.elf")"
	else
		blobsyms="$blobsyms -DBLOB70_FILE='none' -DNO_SM70"
	fi
	rm -rf "$out/seventy"
	# upstream's Volta driver code beside the other one: its symbols v70_*
	objcopy --prefix-symbols=v70_ "$top/build/gpu/ops_sm70-src/00-engine/kernels/sm70/dense/build/nvrm.o" "$out/nvrm_v70.o"
	runtime ops_sm120
	python3 "$top/scripts/gpu/cut.py" link "$top/build/gpu/ops_sm120" "${model:-all}" "$out/cut120" $tests
	# (an RTX PRO 4500, and a larger one: a card that refuses the file has to go on refusing it, in the same words)
	[ -z "$model" ] || starts "$top/build/gpu/ops_sm120" "$out/cut120" "82 188" || :
	cp "$out/cut120/tops.blob" "$out/tops120.blob"
	blobsyms="$blobsyms -DBLOB120_FILE='$out/tops120.blob'$(opsyms BLOB120 "$out/cut120/tops.elf")"
	objcopy --prefix-symbols=v120_ "$top/build/gpu/ops_sm120-src/00-engine/kernels/sm86/dense/build/nvrm.o" "$out/nvrm_v120.o"
	if [ "${HOPPER:-0}" = 1 ]; then
	# and Hopper's, which start with TIE_HOPPER=t alone
	runtime ops_sm90
	python3 "$top/scripts/gpu/cut.py" link "$top/build/gpu/ops_sm90" "${model:-all}" "$out/cut90" $tests
	cp "$out/cut90/tops.blob" "$out/tops90.blob"
	blobsyms="$blobsyms -DBLOB90_FILE='$out/tops90.blob'$(opsyms BLOB90 "$out/cut90/tops.elf")"
	objcopy --prefix-symbols=v90_ "$top/build/gpu/ops_sm90-src/00-engine/kernels/sm86/dense/build/nvrm.o" "$out/nvrm_v90.o"
	fi
	nasm -Werror -f elf64 -I"$top/build/gpu/ops-src/00-engine/kernels/sm86/dense/" "$top/gpu/bm/linux/arch.asm" -o "$out/arch.o"
fi

# 2. the family adapter
famflags=
gspflags() { # the GSP firmware the image will accept as GSP.DAT
	echo "-DGSP_BYTES=$(stat -c %s "$gsp") -DGSP_CRC32=0x$(python3 -c 'import sys,zlib; print("%08x" % zlib.crc32(open(sys.argv[1],"rb").read()))' "$gsp")"
}
bmb_edit() { # our places in the build's copy of upstream's Blackwell driver (GB20X_CC: for confidential mode, being built)
	python3 "$top/scripts/gpu/bmb_gb20x.py" "$bm/drivers/nvidia_gb20x" ${GB20X_SIM_96G:+--sim-96g} ${GB20X_CC:+--cc "$GB20X_CC" "$bm/tests/bmb_blobs.py"}
	python3 "$top/scripts/gpu/nv_checks.py" "$bm" gb20x
}
bmb_image() { # [nasm options]: that driver with TIE's hook
	(cd "$out" && nasm -Werror -f bin -DBMB_STEP=9 -DBMB_FW=610 -DBMB_ENGINE -DBMB_HOLD_S=1 ${GB20X_CC:+-DCC_FW=$GB20X_CC} "$@" -I"$out/" \
		-I"$top/gpu/bm/gb20x/hook/" -I"$top/gpu/bm/gb20x/cc/" -I"$bm/" -I"$src/00-engine/kernels/sm86/dense/" "$bm/drivers/nvidia_gb20x/bmb.asm" -o "$out/bmb.efi")
	famflags="-DBMB_FILE='$out/bmb.efi' -DFW_DIR='$out/media/BMB' -I$src/00-engine/kernels/sm86/dense/ ${GB20X_CC:+-DBM_CC}"
}
if [ "$dir" = linux ]; then
	famflags="-I$top/build/gpu/ops-src/00-engine/kernels/sm86/dense/"
	[ "${HOPPER:-0}" = 0 ] || famflags="$famflags -DWITH_SM90"
elif [ "$dir" = cc ]; then
	[ "${HOPPER:-0}" = 0 ] || famflags=-DWITH_SM90
elif [ -n "${GB20X_SIM:-}" ] && [ "$dir" = gb20x ]; then
	# a test build (scripts/gpu/test_gb20x.sh): upstream's simulated GPU behind
	# QEMU's edu device, made-up firmware, GSP.DAT for its disk beside it
	bmb_edit
	python3 "$bm/tests/bmb_blobs.py" synth "$out/media" "$out/bmb-pins.inc"
	mv "$out/media/BMB/GSP.ELF" "$out/GSP.DAT"
	gsp=$out/GSP.DAT
	bmb_image -DBMB_SIM -DBMB_SIM_BLOBS ${GB20X_FAULT:+-DBMB_FAULT=$GB20X_FAULT}
	famflags="$famflags -DBMB_SIM $(gspflags)"
elif [ "$dir" != null ] && [ "$dir" != cc ] && [ "$dir" != amd ]; then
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
	ogkm=$bm/build/open-gpu-kernel-modules-$version
	gsp=$fw/gsp_ga10x.bin
	if [ "$dir" = gb20x ]; then
		# upstream's Blackwell driver, a program of its own (gpu/bm/gb20x/
		# family.asm), its engine replaced by TIE's hook, and the FSP and
		# GSP boot images it checks against upstream's pins
		bmb_edit
		python3 "$bm/tests/bmb_blobs.py" pins 610 "$out/bmb-pins.inc"
		python3 "$bm/tests/bmb_blobs.py" media 610 "$ogkm" "$gsp" "$out/media" > "$out/media.log"
		rm -f "$out/media/BMB/GSP.ELF"
		bmb_image
	else
		python3 "$top/scripts/gpu/nv_firmware.py" "$bm" "$gsp"
		(cd "$bm" && python3 tests/extract_ga102_blobs.py "build/open-gpu-kernel-modules-$version" build/ga102_blobs.inc $chip)
	fi
	famflags="$famflags $(gspflags)"
fi
# BM_FAMFLAGS: test builds only (-DNULL_PCI_ASSIGN_TEST=1 or 2, gpu/bm/null/family.asm;
# -DNULL_HANG_AT=N, the watchdog's test; -DANY_MODEL, gpu/bm/amd/family.asm).  RQ_TEST=1: what a request leaves is filled
# with a pattern in place of zeros (gpu/bm/reader_rules.inc), here and in the containers' worker
rq=${RQ_TEST:+-DRQ_TEST}
$split -f elf64 $famflags ${BM_FAMFLAGS:-} -I"$top/gpu/bm/" -I"$bm/" "$top/gpu/bm/$dir/family.asm" -o "$out/family.o"

# 3. the GPU engine, and the sampler of TIE's CPU engine (shared/math.asm:
#    sample_top_p, the same temperature / top-p / xorshift64* sampling)
engflags=
[ "$dir" != gb20x ] || engflags=-DBLACKWELL
case $dir in null | amd) engflags=${BM_TEST_ROWS:+-DTEST_ROWS} ;; esac	# BM_TEST_ROWS=1: small files start whose shapes no card has run
$split -f elf64 $engflags $rq -I"$top/x86/baremetal/platform/" -I"$top/gpu/bm/" -I"$top/shared/" -DGPU_FAMILY=$table \
	-DBLOB_FILE="'$out/tops.blob'" $blobsyms \
	"$top/gpu/bm/engine.asm" -o "$out/engine.o"
$split -f elf64 -I"$top/shared/" "$top/shared/math.asm" -o "$out/math.o"
#    and its grammar of a structured answer (shared/jgram.asm)
$split -f elf64 -DJG_PLAT_ALLOC -I"$top/shared/" "$top/shared/jgram.asm" -o "$out/jgram.o"
#    and what guesses its next tokens (shared/guess.asm)
$split -f elf64 -DGS_PLAT_ALLOC -DGS_FIXED -I"$top/shared/" "$top/shared/guess.asm" -o "$out/guess.o"
#    and its front end: the CPU engine's own tokenizers and chat templates
#    (gpu/bm/front.asm), in its two builds, each one object with only its
#    table global (fe_base, fe_q35)
fe="-f elf64 -DFAST_Q8=1 -DAVX1=0 -DAVX_VNNI=0 -DGG_TOK_ONLY -I$top/shared/ -I$top/gpu/bm/"
fronts="base q35"
[ -z "$model" ] || fronts=$(cat "$ops/front")
for v in $fronts; do
	case $v in base) q= mods="gguf tokenizer pretok arch" ;; q35) q=-DQWEN35=1 mods="gguf tokenizer pretok" ;; esac
	$split $fe $q $rq "$top/gpu/bm/front.asm" -o "$out/fe-$v.o"
	feobjs=$out/fe-$v.o
	for m in $mods; do
		$split $fe $q "$top/shared/$m.asm" -o "$out/fe-$v-$m.o"
		feobjs="$feobjs $out/fe-$v-$m.o"
	done
	ld -r --unique='.text.*' -o "$out/fe-$v.r.o" $feobjs
	objcopy --keep-global-symbol=fe_$v "$out/fe-$v.r.o" "$out/front_$v.o"
	rm -f $feobjs "$out/fe-$v.r.o"
done
case $dir in linux | cc | amd) echo "bm: $out/engine.o ($fam: no image)"; exit 0 ;; esac

# 4. TIE's platform objects (make baremetal-gpu-objs: those of baremetal-x86, with
#    what attests on AWS), and the image.
#    main and metadata are built again with ENGINE_LATE: a server asks the
#    cloud for the user data first, so TIE_EXACT there reaches engine_init.
cvm= cvmsrc=	# with a card in confidential mode: a confidential VM (the test's: sev_sim.asm)
[ -z "${GB20X_CC:-}" ] || [ "$dir" != gb20x ] || cvm=-cc cvmsrc="google tis cvm hv_tdcall tdx sev"
[ -z "$cvm" ] || [ -z "${GB20X_SIM:-}" ] || cvm=-ccsim cvmsrc="$cvmsrc sev_sim"
[ -z "$tls" ] || make -s -C "$top" tls-sources TLS_ARCHS=x86_64
rm -rf "$top/$made/x86/bm/platform-gpu$cvm$tls"
make -s -C "$top" NASM="$split" BMX_PARTS="${BMX_PARTS:-}" BM_GPU_FLAGS="${BM_GPU_FLAGS:-}" baremetal-gpu$cvm$tls-objs > /dev/null
plat=$(sed -n 's/^BMX_PLAT_SRC := //p' "$top/Makefile")
plat="$plat $(sed -n 's/^BMX_GPU_SRC := $(BMX_PLAT_SRC) //p' "$top/Makefile") $cvmsrc"
[ "$ATTESTATION" = 1 ] || plat=$(echo " $plat " | sed 's/ tpm evidence nitro / /')
[ -z "$cvm" ] || plat=$(echo " $plat " | sed 's/ nitro / /')	# (google in its place)
objs=
[ -z "$tls" ] || plat="$plat tls" objs=" $top/build/tls/tls.o"
for o in $plat; do
	case $o in
	main | metadata)
		$split -f elf64 ${BMX_PARTS:-} -DENGINE_LATE -DBM_NITRO ${tls:+-DBM_TLS} ${cvm:+-DBM_CVM} $([ "$cvm" != -ccsim ] || echo -DBM_SEVSIM -DBM_SIM) -I"$top/x86/baremetal/platform/" -I"$top/shared/" "$top/x86/baremetal/platform/$o.asm" -o "$out/$o.o"
		objs="$objs $out/$o.o" ;;
	*) objs="$objs $top/$made/x86/bm/platform-gpu$cvm$tls/$o.o" ;;
	esac
done
if [ -n "${GB20X_CC:-}" ] && [ "$dir" = gb20x ]; then
	# the session with a card in confidential mode; the test's (GB20X_SIM) takes the certificate GB20X_CC_ANCHOR in NVIDIA's place
	s=$top/gpu/cc/session/build.sh
	[ -n "${GB20X_CC_SESSION:-}" ] || sh "$s" fetch
	if [ -n "${GB20X_CC_SESSION:-}" ]; then cp "$GB20X_CC_SESSION" "$out/cc.o"	# built before
	elif [ -n "${GB20X_SIM:-}" ]; then sh "$s" test "$out/cc_test"; mv "$out/cc_test.o" "$out/cc.o"; else sh "$s" lib "$out/cc.o"; fi
	nasm -f elf64 -DCC_FW="$GB20X_CC" ${GB20X_SIM:+-DBMB_SIM -DCC_ANCHOR="'$GB20X_CC_ANCHOR'"} "$top/gpu/bm/gb20x/cc/glue.asm" -o "$out/glue.o"
	objs="$objs $out/glue.o $out/cc.o"
fi
ld -pie --gc-sections --print-gc-sections --no-dynamic-linker --no-warn-rwx-segments -z text -z norelro -z noexecstack \
	-T "$top/x86/baremetal/platform/link.ld" $objs "$out/engine.o" $(for v in $fronts; do echo "$out/front_$v.o"; done) "$out/math.o" "$out/jgram.o" "$out/guess.o" "$out/family.o" -o "$out/image.elf" 2> "$out/dropped" || { cat "$out/dropped" >&2; exit 1; }
python3 "$top/tests/security/early_calls.py" objdump "$out/image.elf"	# (nothing here answers a system call)
objcopy -O binary "$out/image.elf" "$out/BOOTX64.EFI"
truncate -s %4096 "$out/BOOTX64.EFI"
[ "$whole" = "$ops" ] || python3 "$top/scripts/gpu/cut.py" check "$whole" "$ops" "$out/BOOTX64.EFI" "$out"/front_*.o "$out/math.o" "$out/jgram.o" "$out/guess.o" "$out/family.o" $([ ! -f "$out/q35.elf" ] || echo "$out/q35.elf")
echo "bm: $out/BOOTX64.EFI ($fam$https, $(stat -c %s "$out/BOOTX64.EFI") bytes, sha256 $(sha "$out/BOOTX64.EFI"))"
