#!/bin/sh
# build.sh -- the session with a GPU in confidential mode for the no-OS image, as one object file
#
#   build.sh fetch        the compiler that rust.pins names and the crates of Cargo.lock, into BUILD
#                         (default: build/gpu/cc/session at the top), each checked by its sha256
#   build.sh lib OUT.o    what the image links: src/lib.rs with ring and webpki below it. No network
#   build.sh test OUT     that object in a Linux program (tests/cc_test.c), for the tests in server/internal/gpucc
#
# Needs curl, gcc and binutils for x86-64 (CROSS=x86_64-linux-gnu- elsewhere), and Linux.
# The same sources, compiler and binutils give the same bytes, whatever the folder is called.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
BUILD=${BUILD:-$here/../../../build/gpu/cc/session}
mkdir -p "$BUILD"
BUILD=$(cd "$BUILD" && pwd)
pins=$here/rust.pins
CROSS=${CROSS:-}
host=$(uname -m)
version=$(awk '$1 == "rust" { print $2 }' "$pins")
rust=$BUILD/rust-$version-$host
# ring wants SSE registers, which x86_64-unknown-none goes without. So this one; no part of Linux or its C library gets in
target=x86_64-unknown-linux-gnu
sha() { sha256sum "$1" | cut -d' ' -f1; }
die() { echo "cc/session/build.sh: $*" >&2; exit 1; }

cargo() { # with nothing of the user's; from /, as it reads .cargo/config.toml in every folder above where it runs
	(cd / && env -i PATH="$rust/bin:/usr/bin:/bin" HOME="$BUILD/home" CARGO_HOME="$BUILD/cargo" LC_ALL=C TZ=UTC ${HTTPS_PROXY:+HTTPS_PROXY="$HTTPS_PROXY"} \
		CC_x86_64_unknown_linux_gnu="${CROSS}gcc" AR_x86_64_unknown_linux_gnu="${CROSS}ar" \
		CFLAGS_x86_64_unknown_linux_gnu="-O2 -g0 -ffreestanding -fPIE -mno-red-zone -fno-stack-protector -fcf-protection=none -U_FORTIFY_SOURCE -ffile-prefix-map=$BUILD=/cc" \
		RUSTFLAGS="-C relocation-model=pie -C no-redzone=yes -C force-unwind-tables=no --remap-path-prefix=$BUILD/cargo=/cargo --remap-path-prefix=$here=/cc --remap-path-prefix=$rust=/rust" \
		CARGO_TARGET_DIR="${t:-$BUILD}/rust" "$rust/bin/cargo" "$@" --quiet --manifest-path "$here/Cargo.toml" --locked)
}

compiler() { (cd "$rust" && find . -type f ! -name ready -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1); }

fetch() {
	if [ ! -s "$rust/ready" ] || [ "$(cat "$rust/ready")" != "$(compiler)" ]; then
		grep -q "^r $host " "$pins" || die "no Rust compiler is pinned for a build on $host"
		rm -rf "$rust"
		mkdir -p "$rust" "$BUILD/dl"
		awk -v h="$host" '$1 == "r" && $2 == h { print $3, $4 }' "$pins" | while read -r h n; do
			f=$BUILD/dl/$n.tar.xz
			[ -f "$f" ] && [ "$(sha "$f")" = "$h" ] || curl -fsSL --retry 5 --retry-connrefused -o "$f" "https://static.rust-lang.org/dist/$n.tar.xz"
			[ "$(sha "$f")" = "$h" ] || die "$n.tar.xz is not the file that rust.pins names"
			tar -xJf "$f" -C "$rust" --strip-components=2 --exclude='*/share/*' --exclude=manifest.in "$n/" 2> /dev/null || die "$n.tar.xz can't be unpacked"
		done
		"$rust/bin/rustc" --version | grep -qF "rustc $version " || die "the compiler does not run"
		compiler > "$rust/ready"
	fi
	cargo fetch
}

check() { # what is there is what is pinned, every time
	[ -s "$rust/ready" ] && [ "$(cat "$rust/ready")" = "$(compiler)" ] || die "the compiler is not here as it was unpacked: build.sh fetch"
	awk '$1 == "name" { n = $3 } $1 == "version" { v = $3 } $1 == "checksum" { print $3, n "-" v }' "$here/Cargo.lock" | tr -d '"' | while read -r h c; do
		f=$(ls "$BUILD"/cargo/registry/cache/*/"$c.crate" 2> /dev/null) && [ "$(sha "$f")" = "$h" ] || die "$c is not here as pinned: build.sh fetch"
	done
	rm -rf "$BUILD/cargo/registry/src" # cargo unpacks them again
}

lib() { # OUT.o [another function to keep]
	t=$(mktemp -d "$BUILD/work.XXXXXX")
	trap 'rm -rf "$t"' EXIT
	cargo build --release --offline --target $target
	roots=
	globals=
	for s in cc_size cc_open cc_report cc_said cc_certificates cc_heartbeat cc_rekey cc_queue_seal cc_queue_pages cc_queue_open cc_memory_keys cc_copy_keys cc_security_keys \
		cc_channel_size cc_channel cc_channel_seal cc_channel_open cc_channel_sign ${2:-}; do
		roots="$roots -u $s"
		globals="$globals --keep-global-symbol=$s"
	done
	# one object with what those need, and no other name in sight
	# shellcheck disable=SC2086
	"${CROSS}ld" -r --gc-sections $roots -e cc_open -o "$t/all.o" "$t/rust/$target/release/libtie_cc.a"
	# shellcheck disable=SC2086
	"${CROSS}objcopy" $globals --strip-unneeded -R .eh_frame -R .rela.eh_frame -R .comment -R .note.gnu.property "$t/all.o" "$t/out.o"
	for s in $("${CROSS}nm" -u "$t/out.o" | awk '{ print $2 }'); do
		case $s in
		cc_abort | cc_random | bcmp | memcmp | memcpy | memmove | memset) ;;
		cc_must_not_allocate) die "something in it allocates memory" ;;
		*) die "it wants $s, which the image doesn't give" ;;
		esac
	done
	mkdir -p "$(dirname "$1")"
	mv "$t/out.o" "$1"
	rm -rf "$t"
	trap - EXIT
}

case ${1:-} in
fetch) [ $# = 1 ] || die "fetch takes nothing"; fetch ;;
lib) [ $# = 2 ] || die "lib OUT.o"; check; lib "$2" ;;
test)
	[ $# = 2 ] || die "test OUT"
	check
	lib "$2.o" cc_open_test
	"${CROSS}gcc" -O1 -g -Wall -Wextra -o "$2" "$here/tests/cc_test.c" "$2.o"
	;;
*) sed -n '2,12p' "$0"; exit 2 ;;
esac
