#!/bin/sh
# firmware.sh fetch [RUN] -- NVIDIA's GSP firmware and its licence, unmodified,
#   into build/gpu/firmware/VERSION/, checked against gpu/firmware.pins. Does
#   nothing when the files there already match. Otherwise downloads NVIDIA's
#   driver package (or takes RUN, a local copy of it), checks it, and extracts
#   it with its own extractor.
# firmware.sh install ESP -- put them on a FAT EFI system partition (mtools
#   image syntax, such as disk.img@@1M): /GSP.DAT (the name the GPU loader
#   reads), /NVIDIA/LICENSE.txt and /NVIDIA/README.txt. Reads them back.
# firmware.sh check ESP -- the three files on an image, read back and checked
#   against the pins alone (the release checks every GPU image it publishes:
#   NVIDIA's firmware and licence byte for byte, and the README as written).
# firmware.sh readme -- that README.txt, on stdout (scripts/dist/parts.py puts it beside
#   the files in the parts image).
# firmware.sh test -- install onto a scratch FAT image and check it.
# GB20X_CC=595 or 610: the ones for a GPU in confidential mode, gpu/firmware-cc-595.pins or -610.
# firmware.sh fetch-amd -- AMD's CP and MES firmware for the V710 VF from
#   linux-firmware at the pinned commit, with LICENSE.amdgpu, checked, into
#   build/gpu/firmware/amd-COMMIT12/ (firmware.sh dir-amd prints the path).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
pins=$top/gpu/firmware${GB20X_CC:+-cc-$GB20X_CC}.pins
version=$(awk '$1 == "version" { print $2 }' "$pins")
out=$top/build/gpu/firmware/$version
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

sha() {
	if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
}
matches() { # PATH BYTES SHA256
	[ -f "$1" ] && [ "$(wc -c < "$1" | tr -d ' ')" = "$2" ] && [ "$(sha "$1")" = "$3" ]
}
files() { awk '$1 == "file" { print $2, $3, $4 }' "$pins"; }
have() {
	files | while read -r f n h; do matches "$out/${f##*/}" "$n" "$h" || exit 1; done
}

fetch() {
	if have; then echo "firmware: $out matches gpu/firmware.pins"; return; fi
	read -r url n h <<EOF
$(awk '$1 == "run" { print $2, $3, $4 }' "$pins")
EOF
	run=${1:-}
	if [ -z "$run" ]; then
		run=$tmp/${url##*/}
		echo "firmware: downloading $url"
		curl -fsSL --retry 3 -o "$run" "$url"
	fi
	matches "$run" "$n" "$h" || { echo "firmware.sh: $run is not the pinned package ($n bytes, sha256 $h)" >&2; exit 1; }
	sh "$run" --extract-only --target "$tmp/x" > "$tmp/extract.log" 2>&1 ||
		{ tail -5 "$tmp/extract.log" >&2; echo "firmware.sh: extracting $run failed" >&2; exit 1; }
	mkdir -p "$out"
	files | while read -r f n h; do
		matches "$tmp/x/$f" "$n" "$h" || { echo "firmware.sh: $f in the package does not match its pin" >&2; exit 1; }
		cp "$tmp/x/$f" "$out/"
	done
	have || { echo "firmware.sh: $out does not match gpu/firmware.pins" >&2; exit 1; }
	echo "firmware: $out (NVIDIA $version, checked)"
}

pin() { files | awk -v f="$1" '$1 ~ ("(^|/)" f "$") { print $2, $3 }'; } # NAME -> BYTES SHA256
readme() { # the README.txt beside the firmware: its source and licence
	cat <<EOF
GSP.DAT is gsp_ga10x.bin from NVIDIA's Linux driver package $version,
unmodified (sha256 $(pin gsp_ga10x.bin | cut -d' ' -f2)).
It is NVIDIA's firmware, distributed under the NVIDIA Driver License
Agreement in LICENSE.txt beside this file, not under TIE's MIT licence.
EOF
}

install_esp() { # ESP
	have || { echo "firmware.sh: no checked firmware in $out (firmware.sh fetch)" >&2; exit 1; }
	esp=$1
	readme > "$tmp/README.txt"
	mdir -i "$esp" ::/NVIDIA > /dev/null 2>&1 || mmd -i "$esp" ::/NVIDIA
	mcopy -o -i "$esp" "$out/gsp_ga10x.bin" ::/GSP.DAT
	mcopy -o -i "$esp" "$out/LICENSE" ::/NVIDIA/LICENSE.txt
	mcopy -o -i "$esp" "$tmp/README.txt" ::/NVIDIA/README.txt
	mkdir -p "$tmp/back"
	mcopy -n -i "$esp" ::/GSP.DAT ::/NVIDIA/LICENSE.txt ::/NVIDIA/README.txt "$tmp/back/"
	cmp "$tmp/back/GSP.DAT" "$out/gsp_ga10x.bin"
	cmp "$tmp/back/LICENSE.txt" "$out/LICENSE"
	cmp "$tmp/back/README.txt" "$tmp/README.txt"
	echo "firmware: on $esp: /GSP.DAT, /NVIDIA/LICENSE.txt, /NVIDIA/README.txt"
}

# AMD (the Azure V710 VF): linux-firmware files at a pinned commit, each checked,
# into build/gpu/firmware/amd-COMMIT12/ (flat: the names tie-amdvf reads), with
# LICENSE.amdgpu beside them.
amd_commit=$(awk '$1 == "amd-commit" { print $2 }' "$pins")
amd_out=$top/build/gpu/firmware/amd-$(printf %.12s "$amd_commit")
amd_files() { awk '$1 == "amd-file" { print $2, $3, $4 }' "$pins"; }
amd_have() {
	amd_files | while read -r f n h; do matches "$amd_out/${f##*/}" "$n" "$h" || exit 1; done
}
fetch_amd() {
	if amd_have; then echo "firmware: $amd_out matches gpu/firmware.pins"; return; fi
	mkdir -p "$amd_out"
	amd_files | while read -r f n h; do
		# linux-firmware's repository at kernel.org, or its other home at GitLab when
		# that one does not answer (it refuses some of GitHub's runners); the sums decide
		url="https://git.kernel.org/pub/scm/linux/kernel/git/firmware/linux-firmware.git/plain/$f?id=$amd_commit"
		url2="https://gitlab.com/kernel-firmware/linux-firmware/-/raw/$amd_commit/$f"
		matches "$amd_out/${f##*/}" "$n" "$h" && continue
		echo "firmware: downloading $f (linux-firmware ${amd_commit})"
		curl -fsSL --retry 3 -o "$tmp/${f##*/}" "$url" || curl -fsSL --retry 3 -o "$tmp/${f##*/}" "$url2"
		matches "$tmp/${f##*/}" "$n" "$h" || { echo "firmware.sh: $f is not the pinned file ($n bytes, sha256 $h)" >&2; exit 1; }
		mv "$tmp/${f##*/}" "$amd_out/"
	done
	amd_have || { echo "firmware.sh: $amd_out does not match gpu/firmware.pins" >&2; exit 1; }
	echo "firmware: $amd_out (AMD, linux-firmware $amd_commit, checked)"
}

check_esp() { # ESP: what install put there, read back and checked against the pins alone
	esp=$1
	mkdir -p "$tmp/chk"
	MTOOLS_SKIP_CHECK=1 mcopy -n -i "$esp" ::/GSP.DAT ::/NVIDIA/LICENSE.txt ::/NVIDIA/README.txt "$tmp/chk/" 2>/dev/null ||
		{ echo "firmware.sh: $esp lacks /GSP.DAT, /NVIDIA/LICENSE.txt or /NVIDIA/README.txt" >&2; exit 1; }
	read -r n h <<EOF
$(pin gsp_ga10x.bin)
EOF
	matches "$tmp/chk/GSP.DAT" "$n" "$h" || { echo "firmware.sh: $esp: /GSP.DAT is not NVIDIA's $version gsp_ga10x.bin" >&2; exit 1; }
	read -r n h <<EOF
$(pin LICENSE)
EOF
	matches "$tmp/chk/LICENSE.txt" "$n" "$h" || { echo "firmware.sh: $esp: /NVIDIA/LICENSE.txt is not NVIDIA's licence of $version, unmodified" >&2; exit 1; }
	readme > "$tmp/chk/README.expected"
	cmp -s "$tmp/chk/README.txt" "$tmp/chk/README.expected" || { echo "firmware.sh: $esp: /NVIDIA/README.txt is not the one firmware.sh writes" >&2; exit 1; }
	echo "firmware: $esp carries NVIDIA $version gsp_ga10x.bin, its licence and README, unmodified"
}

case ${1:-} in
fetch) shift; fetch "$@" ;;
fetch-amd) fetch_amd ;;
readme) readme ;;
dir-amd) echo "$amd_out" ;;
install) [ $# -eq 2 ] || { echo "usage: firmware.sh install ESP" >&2; exit 2; }; install_esp "$2" ;;
check) [ $# -eq 2 ] || { echo "usage: firmware.sh check ESP" >&2; exit 2; }; check_esp "$2" ;;
test)
	truncate -s 100M "$tmp/esp.img"
	mkfs.fat -F 32 "$tmp/esp.img" > /dev/null
	install_esp "$tmp/esp.img"
	n=$(mdir -b -i "$tmp/esp.img" ::/ ::/NVIDIA | grep -c .)
	[ "$n" -eq 4 ] || { echo "firmware.sh: expected GSP.DAT, NVIDIA/ and two files in it, found $n entries" >&2; exit 1; }
	check_esp "$tmp/esp.img"
	# a changed licence text must be caught
	{ cat "$out/LICENSE"; echo; } > "$tmp/LICENSE.changed"
	mcopy -o -i "$tmp/esp.img" "$tmp/LICENSE.changed" ::/NVIDIA/LICENSE.txt
	if (check_esp "$tmp/esp.img") 2>/dev/null; then echo "firmware.sh: check passed a changed licence" >&2; exit 1; fi ;;
*) echo "usage: firmware.sh fetch [RUN] | install ESP | check ESP | readme | test | fetch-amd | dir-amd" >&2; exit 2 ;;
esac
