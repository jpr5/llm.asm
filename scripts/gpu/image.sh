#!/bin/sh
# image.sh FAMILY OUT.img -- TIE's no-OS GPU disk image (tie build
# --gpu FAMILY): one GPT disk, one FAT32 EFI system partition holding
#   \EFI\BOOT\BOOTX64.EFI   TIE's x86 bare-metal platform with the GPU engine
#                           and the FAMILY adapter (scripts/gpu/bm.sh)
#   \LLM.CFG                mode=server, model_path=MODEL.GGUF, port, name (no token),
#                           and what replay receipts name: the model's sha256,
#                           VERSION and REVISION (docs/RECEIPTS.md)
#   \MODEL.GGUF, \MODEL.CRC the model and its check file (platform verify.asm)
#   \MODEL.GGUF.2, .3 ..    a model over 4000 MiB (FAT32 holds no file of
#                           4 GiB): MODEL.GGUF is its first 4000 MiB, .2 the
#                           next ones, and so on; the platform reads them as
#                           one file (x86/baremetal/platform/parts.asm) and
#                           MODEL.CRC covers all of them
#   \LICENSES\*             LICENSES_DIR (scripts/dist/licenses.sh, BUILD.JSON)
#   \GSP.DAT, \NVIDIA\*     NVIDIA's GSP firmware and its licence, unmodified
#                           (scripts/gpu/firmware.sh install)
# with OUT.img.sha256 and OUT.img.json (what is inside) beside it, and
# OUT.img.expect.json, what the image has to prove (tie verify --expect). The same
# image boots on AWS (ENA), Azure (netvsc) and other clouds' NICs the
# platform drives; the GPU must be one of FAMILY's.
#   WEIGHTS=FILE        the model, a GGUF (required); over SPLIT_BYTES
#                       (4000 MiB; a multiple of 64 KiB) it goes on the
#                       disk in parts of that length
#   TIE_MODEL_NAME=NAME     model_name= in LLM.CFG (default: the file's name)
#   PLE=FILE            a Qwen4 model's second GGUF, its PLE table: \PLE.GGUF, in
#                       parts too, with \PLE.CRC and ple_path= in LLM.CFG
#   LICENSES_DIR=DIR    licence texts and notice for \LICENSES (optional); no
#                       OUT.img.expect.json without a BUILD.JSON in it
#   TIE_BUILD_MANIFEST=FILE its sha256 goes into OUT.img.json
#   GPU_EFI=FILE        a BOOTX64.EFI built already by bm.sh FAMILY.  Without it the boot file has what
#                       this model can reach and no other model's code (MODEL= there)
#   VERSION, REVISION   the release and the commit (tie sets both);
#                       REVISION's default: this checkout's
#   NOOS_HTTPS=0        without HTTPS, on HTTP_PORT (8080).  By default the image has HTTPS of its
#                       own (bm.sh; shared/tls), on port 8443, where tie start looks for it
#   EXTRA_CFG="key=value ..." (no api_key= there)
#   BAKE_TOKEN=yes TOKEN_FILE=FILE  a private image only: api_key= in LLM.CFG
# Needs what bm.sh needs, and mkfs.fat, mtools, sgdisk; go (tie-crc) or
# python3 (scripts/tiecrc.py) for MODEL.CRC; go for OUT.img.expect.json.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
die() { echo "image.sh: $*" >&2; exit 1; }
# shellcheck source=scripts/dist/cfg.sh
. "$top/scripts/dist/cfg.sh"
[ $# -eq 2 ] || die "usage: image.sh FAMILY OUT.img (WEIGHTS=model.gguf)"
fam=$1 img=$2
# an RTX PRO 6000 in confidential mode, on Google Cloud's g4-standard-48 (docs/CONFIDENTIAL-GPU.md): the family
# nvidia-gb20x-cc, which has another firmware (firmware.sh)
[ "$fam" != nvidia-gb20x-cc ] || { : "${GB20X_CC:=595}"; export GB20X_CC; }
case $fam in nvidia-*) ;; *) die "FAMILY is a GPU family (nvidia-ga10x, nvidia-ad10x, nvidia-gb20x, nvidia-gb20x-cc)" ;; esac
: "${WEIGHTS:?WEIGHTS=the model file (GGUF)}"
[ -f "$WEIGHTS" ] || die "WEIGHTS=$WEIGHTS is not a file"
case $WEIGHTS in *.gguf|*.GGUF) ;; *) die "the GPU engine reads GGUF files only" ;; esac
https=
case ${NOOS_HTTPS:=1} in
0) ;;
1) https=-https
   : "${HTTP_PORT:=8443}"
   [ "$HTTP_PORT" = 8443 ] || die "HTTP_PORT=$HTTP_PORT: tie start looks for an image with HTTPS at port 8443" ;;
*) die "NOOS_HTTPS is 0 or 1" ;;
esac
: "${HTTP_PORT:=8080}" "${EXTRA_CFG:=}"
case " $EXTRA_CFG" in *" api_key="*) die "no api_key= in EXTRA_CFG: BAKE_TOKEN=yes TOKEN_FILE=file" ;; esac
sha() {
	if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}
size() { bytes_of "$1"; }
if [ -z "${REVISION:-}" ]; then
	REVISION=$(git -C "$top" rev-parse HEAD 2>/dev/null || true)
	[ -z "$(git -C "$top" status --porcelain --untracked-files=no 2>/dev/null)" ] || REVISION=$REVISION-dirty
fi
bytes=$(size "$WEIGHTS")
split=${SPLIT_BYTES:-4194304000}
[ "$split" -lt 4294967296 ] || die "SPLIT_BYTES must be under 4 GiB"
name=${TIE_MODEL_NAME:-$(basename "$WEIGHTS" .gguf)}
cfg_value "the model's name (TIE_MODEL_NAME, or else the file's)" "$name"
out=$(cd "$(dirname "$img")" 2>/dev/null && pwd) || { mkdir -p "$(dirname "$img")"; out=$(cd "$(dirname "$img")" && pwd); }
img=$out/$(basename "$img")
tmp=$(mktemp -d "$out/.gpuimg.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

nparts=$(( (bytes + split - 1) / split ))
[ "$nparts" -eq 1 ] || echo "# $WEIGHTS is $bytes bytes: $nparts parts of $split, MODEL.GGUF, MODEL.GGUF.2 .."

efi=${GPU_EFI:-}
if [ -z "$efi" ]; then
	MODEL=$WEIGHTS NOOS_HTTPS=$NOOS_HTTPS sh "$top/scripts/gpu/bm.sh" "$fam"
	efi=$top/build/gpu/bm/$fam$https/BOOTX64.EFI
fi
[ -f "$efi" ] || die "no $efi"
sh "$top/scripts/gpu/firmware.sh" fetch
version=$(awk '$1 == "version" { print $2 }' "$top/gpu/firmware${GB20X_CC:+-cc-$GB20X_CC}.pins")
gsp=$top/build/gpu/firmware/$version/gsp_ga10x.bin

cfg=$tmp/LLM.CFG baked=no
[ "${BAKE_TOKEN:-}" != yes ] || baked=yes
set -f                          # (EXTRA_CFG is words, not file names)
{
	echo "mode=server"
	echo "model_path=MODEL.GGUF"
	[ -z "${PLE:-}" ] || echo "ple_path=PLE.GGUF"
	# (printf: some shells' echo reads \c and \n in what it is given)
	printf 'port=%s\nmodel_name=%s\n' "$HTTP_PORT" "$name"
	for kv in $EXTRA_CFG; do printf '%s\n' "$kv"; done
	[ $baked = no ] || cfg_token "${TOKEN_FILE:-}"
} > "$cfg"
set +f
cfg_check "$cfg" $baked
[ "${BAKE_TOKEN:-}" = yes ] && echo "# LLM.CFG has api_key=: this image is PRIVATE and must not be published"

crc=$tmp/MODEL.CRC
# check FILE CRC: its check file, and its sha256 in $summed.  Both read all of it, at the same time: a large file comes from the disk once
check() {
	sha "$1" > "$tmp/sum" & reads=$!
	if command -v go >/dev/null 2>&1; then
		"$top/build/tie-crc" write --part "$split" -o "$2" "$1"
	else
		python3 "$top/scripts/tiecrc.py" write --part "$split" -o "$2" "$1"
	fi || { wait "$reads" || :; die "no check file of $1"; }
	wait "$reads" || die "cannot read $1"
	summed=$(cat "$tmp/sum")
	[ ${#summed} -eq 64 ] || die "no sha256 of $1"
}
if command -v go >/dev/null 2>&1; then make -s -C "$top" tie-crc; else echo "# no go here: scripts/tiecrc.py writes MODEL.CRC (about 10 MB/s)"; fi
check "$WEIGHTS" "$crc"
wsha=$summed
sh "$top/scripts/dist/receipt-cfg.sh" "$crc" "$wsha" "${VERSION:-}" "$REVISION" >> "$cfg"
plejson=
if [ -n "${PLE:-}" ]; then
	command -v go >/dev/null 2>&1 || die "PLE= needs go (tie-crc)"
	check "$PLE" "$tmp/PLE.CRC"
	plesha=$summed
	KEY=ple sh "$top/scripts/dist/receipt-cfg.sh" "$tmp/PLE.CRC" "$plesha" "" "" >> "$cfg"
	plejson=",\"ple_file\":\"PLE.GGUF\",\"ple_bytes\":$(size "$PLE"),\"ple_sha256\":\"$plesha\""
fi

# The model lies first on the disk, so that its blocks are the same in every release's image
# (mkimage.sh, MODEL_FIRST), and the same files give the same image
export TZ=UTC0 SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-315619200}"
EXTRA_BYTES=$(( $(size "$gsp") + (4 << 20) )) LICENSES_DIR=${LICENSES_DIR:-} BOOT_NAME=BOOTX64.EFI MODEL_CRC=$crc \
	MODEL_FIRST=yes PLE_FILE=${PLE:-} PLE_CRC=$tmp/PLE.CRC \
	sh "$top/aarch64/baremetal/mkimage.sh" "$img" "$efi" "$cfg" "$WEIGHTS" MODEL.GGUF > /dev/null
sh "$top/scripts/gpu/firmware.sh" install "$img@@1M"

# what tie verify --expect compares. A token is no part of it: that image proves nothing
# anybody else could check.
rm -f "$img.expect.json"
if [ "${BAKE_TOKEN:-}" = yes ]; then
	echo "# no $img.expect.json: LLM.CFG has the token in it"
elif [ ! -f "${LICENSES_DIR:-}/BUILD.JSON" ]; then
	echo "# no $img.expect.json: the image has no BUILD.JSON"
elif ! command -v go >/dev/null 2>&1; then
	echo "# no $img.expect.json: it needs go (make tie)"
else
	make -s -C "$top" tie
	"$top/build/tie" expect --efi "$efi" --config "$cfg" --manifest "$LICENSES_DIR/BUILD.JSON" > "$tmp/expect"
	mv "$tmp/expect" "$img.expect.json"
fi

isha=$(sha "$img")
printf '%s  %s\n' "$isha" "$(basename "$img")" > "$img.sha256"
msha=
[ -z "${TIE_BUILD_MANIFEST:-}" ] || msha=$(sha "$TIE_BUILD_MANIFEST")
parts=
if [ "$nparts" -gt 1 ]; then
	parts="{\"file\":\"MODEL.GGUF\",\"bytes\":$split}" n=2
	while [ "$n" -le "$nparts" ]; do
		left=$((bytes - (n - 1) * split)); [ "$left" -le "$split" ] || left=$split
		parts="$parts,{\"file\":\"MODEL.GGUF.$n\",\"bytes\":$left}" n=$((n + 1))
	done
	parts=",\"model_parts\":[$parts]"
fi
printf '{"file":"%s","bytes":%s,"sha256":"%s","arch":"amd64","boot":"uefi","gpu":{"family":"%s","efi_sha256":"%s","firmware":{"file":"GSP.DAT","source":"NVIDIA driver %s gsp_ga10x.bin","sha256":"%s"}},"model_file":"MODEL.GGUF","model_check_file":"MODEL.CRC","model_bytes":%s,"model_sha256":"%s"%s%s,"name":"%s","token_baked":%s%s}\n' \
	"$(basename "$img")" "$(size "$img")" "$isha" "$fam" "$(sha "$efi")" "$version" "$(sha "$gsp")" \
	"$bytes" "$wsha" "$parts" "$plejson" "$name" "$([ "${BAKE_TOKEN:-}" = yes ] && echo true || echo false)" \
	"${msha:+,\"build_manifest_sha256\":\"$msha\"}" > "$img.json"
echo "$img: $(size "$img") bytes, sha256 $isha ($fam, EFI sha256 $(sha "$efi"))"
