#!/bin/sh
# build.sh -- HTTPS for the no-OS image: rustls and HACL* as one object file
#
#   build.sh fetch            the sources and the compiler of sources.pins, and the crates of Cargo.lock,
#                             into BUILD (default: build/tls at the top), each checked by its sha256
#   build.sh lib OUT.o        what the image links: src/lib.rs, with everything below it. No network
#   build.sh test OUT         the same with the test vectors' entry (OUT.o), and tests/tls_test.c linked to it. x86-64 Linux
#   build.sh hostile OUT      tests/tls_hostile.c linked to it. x86-64 Linux with OpenSSL's headers
#   build.sh fuzz OUT         that for clang's libFuzzer, with the Rust code reporting what an input reaches
#
# Needs curl, gcc and binutils for x86-64 (CROSS=x86_64-linux-gnu- elsewhere), and Linux.
# The same sources, compiler and binutils give the same bytes, whatever the folder is called.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
BUILD=${BUILD:-$here/../../../build/tls}
mkdir -p "$BUILD"
BUILD=$(cd "$BUILD" && pwd)
pins=$here/sources.pins
CROSS=${CROSS:-}
host=$(uname -m)
one() { awk -v k="$1" '$1 == k { print $2 }' "$pins"; }
version=$(one rust)
rust=$BUILD/rust-$version-$host
sha() { if command -v sha256sum > /dev/null 2>&1; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
die() { echo "tls/build.sh: $*" >&2; exit 1; }

get() { # URL SHA256 FILE
	if [ -f "$3" ] && [ "$(sha "$3")" = "$2" ]; then return; fi
	mkdir -p "$(dirname "$3")"
	curl -fsSL --retry 5 --retry-connrefused -o "$3.part" "$1" || die "can't get $1"
	[ "$(sha "$3.part")" = "$2" ] || die "$1 is not the file that sources.pins names"
	mv "$3.part" "$3"
}

cargo() { # with nothing of the user's
	# from /, as it reads .cargo/config.toml in every folder above where it runs
	(cd / && env -i PATH="$rust/bin:/usr/bin:/bin" HOME="$BUILD/home" CARGO_HOME="$BUILD/cargo" LC_ALL=C TZ=UTC ${HTTPS_PROXY:+HTTPS_PROXY="$HTTPS_PROXY"} \
		RUSTFLAGS="${cover:-}--remap-path-prefix=$BUILD/cargo=/cargo --remap-path-prefix=$here=/tls --remap-path-prefix=$rust=/rust" \
		CARGO_TARGET_DIR="${t:-$BUILD}/rust" "$rust/bin/cargo" "$@" --quiet --manifest-path "$here/Cargo.toml" --locked)
}

compiler() { (cd "$rust" && find . -type f ! -name ready -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1); }

fetch() {
	c=$(one hacl)
	awk '$1 == "h" { print $2, $3 }' "$pins" | while read -r h f; do
		get "https://raw.githubusercontent.com/hacl-star/hacl-star/$c/$f" "$h" "$BUILD/hacl/$f"
	done
	c=$(one test)
	awk '$1 == "t" { print $2, $3 }' "$pins" | while read -r h f; do
		get "https://raw.githubusercontent.com/C2SP/wycheproof/$c/$f" "$h" "$BUILD/wycheproof/$f"
	done
	if [ ! -s "$rust/ready" ] || [ "$(cat "$rust/ready")" != "$(compiler)" ]; then
		grep -q "^r $host " "$pins" || die "no Rust compiler is pinned for a build on $host"
		rm -rf "$rust"
		mkdir -p "$rust"
		awk -v h="$host" '$1 == "r" && $2 == h { print $3, $4 }' "$pins" | while read -r h n; do
			get "https://static.rust-lang.org/dist/$n.tar.xz" "$h" "$BUILD/dl/$n.tar.xz"
			tar -xJf "$BUILD/dl/$n.tar.xz" -C "$rust" --strip-components=2 --exclude='*/share/*' --exclude=manifest.in "$n/" 2> /dev/null ||
				die "$n.tar.xz can't be unpacked"
		done
		"$rust/bin/rustc" --version | grep -qF "rustc $version " || die "the compiler does not run"
		compiler > "$rust/ready"
	fi
	cargo fetch
}

check() { # what is there is what is pinned, every time
	awk '$1 == "h" { print $2, $3 }' "$pins" | while read -r h f; do
		[ -f "$BUILD/hacl/$f" ] && [ "$(sha "$BUILD/hacl/$f")" = "$h" ] || die "$f is not here as pinned: build.sh fetch"
	done
	[ -s "$rust/ready" ] && [ "$(cat "$rust/ready")" = "$(compiler)" ] || die "the compiler is not here as it was unpacked: build.sh fetch"
	awk '$1 == "name" { n = $3 } $1 == "version" { v = $3 } $1 == "checksum" { print $3, n "-" v }' "$here/Cargo.lock" | tr -d '"' | while read -r h c; do
		f=$(ls "$BUILD"/cargo/registry/cache/*/"$c.crate" 2> /dev/null) && [ "$(sha "$f")" = "$h" ] || die "$c is not here as pinned: build.sh fetch"
	done
	rm -rf "$BUILD/cargo/registry/src" # cargo unpacks them again
}

objects() { # [cargo's options]: into $t
	t=$(mktemp -d "$BUILD/work.XXXXXX")
	trap 'rm -rf "$t"' EXIT
	cargo build --release --offline --target x86_64-unknown-none "$@"
	d=$BUILD/hacl/dist
	for f in gcc-compatible/Hacl_P256.c gcc-compatible/Hacl_Hash_SHA2.c gcc-compatible/Hacl_HMAC.c gcc-compatible/Hacl_HKDF.c \
		gcc-compatible/Hacl_Curve25519_51.c gcc-compatible/EverCrypt_AEAD.c vale/aesgcm-x86_64-linux.S; do
		h=; case $f in *.c) h="-include $here/host.h" ;; esac
		# shellcheck disable=SC2086
		"${CROSS}gcc" -c -O2 -std=gnu11 -Wall -Wno-unused -ffreestanding -fPIE -mcmodel=small -mno-red-zone -fno-stack-protector -fcf-protection=none \
			-fno-asynchronous-unwind-tables -ffunction-sections -fdata-sections -U_FORTIFY_SOURCE -ffile-prefix-map="$BUILD"=/tls $h \
			-I"$here" -I"$d/gcc-compatible" -I"$d/gcc-compatible/internal" -I"$d/karamel/include" -I"$d/karamel/krmllib/dist/minimal" \
			"$d/$f" -o "$t/$(basename "$f").o"
	done
}

lib() { # OUT.o [cargo's options]
	out=$1
	shift
	objects "$@"
	keep="tls_start tls_certificate tls_accept tls_drop tls_step tls_room tls_write"
	case "$*" in *vectors*) keep="$keep tls_vector" ;; esac
	roots=; globals=
	for s in $keep; do roots="$roots -u $s"; globals="$globals --keep-global-symbol=$s"; done
	# one object with what those need, and no other name in sight
	# shellcheck disable=SC2086
	"${CROSS}ld" -r --gc-sections $roots -e tls_start -o "$t/all.o" "$t"/*.o "$t/rust/x86_64-unknown-none/release/libtie_tls.a"
	# shellcheck disable=SC2086
	"${CROSS}objcopy" $globals --strip-unneeded -R .eh_frame -R .rela.eh_frame -R .comment -R .note.gnu.property "$t/all.o" "$t/out.o"
	wants=$("${CROSS}nm" -u "$t/out.o" | awk '{ print $2 }' | sort | tr '\n' ' ')
	[ "$wants" = "tls_abort tls_alloc tls_free tls_random tls_time " ] || die "it wants more than the image gives: $wants"
	mkdir -p "$(dirname "$out")"
	mv "$t/out.o" "$out"
	rm -rf "$t"
	trap - EXIT
}

case ${1:-} in
fetch) [ $# = 1 ] || die "fetch takes nothing"; fetch ;;
lib) [ $# = 2 ] || die "lib OUT.o"; check; lib "$2" ;;
test)
	[ $# = 2 ] || die "test OUT"
	check
	lib "$2.o" --features vectors
	"${CROSS}gcc" -O1 -g -Wall -Wextra -o "$2" "$here/tests/tls_test.c" "$2.o"
	;;
hostile)
	[ $# = 2 ] || die "hostile OUT"
	check
	lib "$2.o"
	"${CROSS}gcc" -O1 -g -Wall -Wextra -o "$2" "$here/tests/tls_hostile.c" "$2.o" -lssl -lcrypto
	;;
fuzz)
	[ $# = 2 ] || die "fuzz OUT"
	check
	c=-Cllvm-args=-sanitizer-coverage
	cover="-Cpasses=sancov-module $c-level=4 $c-inline-8bit-counters $c-pc-table $c-trace-compares "
	objects
	"${CLANG:-clang}" -O1 -g -DFUZZ -fsanitize=fuzzer -Wl,--gc-sections -o "$2" "$here/tests/tls_hostile.c" "$t"/*.o "$t/rust/x86_64-unknown-none/release/libtie_tls.a" -lssl -lcrypto
	rm -rf "$t"
	trap - EXIT
	;;
*) sed -n '2,15p' "$0"; exit 2 ;;
esac
