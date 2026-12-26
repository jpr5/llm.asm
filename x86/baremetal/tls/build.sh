#!/bin/sh
# build.sh -- HTTPS for the no-OS image: rustls and HACL* as one object file
#
#   build.sh fetch            the sources and the compilers of sources.pins, and the crates of Cargo.lock,
#                             into BUILD (default: build/tls at the top), each checked by its sha256
#   build.sh lib OUT.o        what the image links: src/lib.rs, with everything below it. No network
#   build.sh test OUT         the same with the test vectors' entry (OUT.o), and tests/tls_test.c linked to it. x86-64 Linux
#   build.sh hostile OUT      tests/tls_hostile.c linked to it. x86-64 Linux with OpenSSL's headers
#   build.sh image OUT        tests/tls_image.c linked to it and to the image's tls.asm. The same, and nasm
#   build.sh fuzz OUT         that for clang's libFuzzer, with the Rust code reporting what an input reaches
#
# Needs curl and Linux on x86-64 or ARM64, and for the tests x86-64 with a compiler of its own.
# The same commit should give the same bytes on every such machine, whatever the folder is called.
# Compared so far: x86-64 with Ubuntu 24.04.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
BUILD=${BUILD:-$here/../../../build/tls}
mkdir -p "$BUILD"
BUILD=$(cd "$BUILD" && pwd)
pins=$here/sources.pins
host=$(uname -m)
one() { awk -v k="$1" '$1 == k { print $2 }' "$pins"; }
version=$(one rust)
rust=$BUILD/rust-$version-$host
gccversion=$(one gcc)
gcc=$BUILD/gcc-$gccversion-$host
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

x() { # TOOL ...: of the pinned gcc and binutils, with nothing of the user's
	_t=$1
	shift
	env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="${t:-$BUILD}" "$gcc/bin/x86_64-linux-$_t" "$@"
}

# FOLDER: what a compiler's folder holds, as one number
compiler() { (cd "$1" && { find . -type f ! -name ready -print0 | LC_ALL=C sort -z | xargs -0 sha256sum; find . -type l -printf '%p %l\n' | LC_ALL=C sort; } | sha256sum | cut -d' ' -f1); }
there() { [ -s "$1/ready" ] && [ "$(cat "$1/ready")" = "$(compiler "$1")" ]; }

fetch() {
	c=$(one hacl)
	awk '$1 == "h" { print $2, $3 }' "$pins" | while read -r h f; do
		get "https://raw.githubusercontent.com/hacl-star/hacl-star/$c/$f" "$h" "$BUILD/hacl/$f"
	done
	c=$(one test)
	awk '$1 == "t" { print $2, $3 }' "$pins" | while read -r h f; do
		get "https://raw.githubusercontent.com/C2SP/wycheproof/$c/$f" "$h" "$BUILD/wycheproof/$f"
	done
	if ! there "$rust"; then
		grep -q "^r $host " "$pins" || die "no Rust compiler is pinned for a build on $host"
		rm -rf "$rust"
		mkdir -p "$rust"
		awk -v h="$host" '$1 == "r" && $2 == h { print $3, $4 }' "$pins" | while read -r h n; do
			get "https://static.rust-lang.org/dist/$n.tar.xz" "$h" "$BUILD/dl/$n.tar.xz"
			tar -xJf "$BUILD/dl/$n.tar.xz" -C "$rust" --strip-components=2 --exclude='*/share/*' --exclude=manifest.in "$n/" 2> /dev/null ||
				die "$n.tar.xz can't be unpacked"
		done
		"$rust/bin/rustc" --version | grep -qF "rustc $version " || die "the compiler does not run"
		n=$(compiler "$rust")
		echo "$n" > "$rust/ready"
	fi
	if ! there "$gcc"; then
		grep -q "^g $host " "$pins" || die "no gcc is pinned for a build on $host"
		rm -rf "$gcc"
		mkdir -p "$gcc"
		awk -v h="$host" '$1 == "g" && $2 == h { print $3, $4 }' "$pins" | while read -r h f; do
			get "https://mirrors.edge.kernel.org/pub/tools/crosstool/files/bin/$f" "$h" "$BUILD/dl/$(basename "$f")"
			tar -xJf "$BUILD/dl/$(basename "$f")" -C "$gcc" --strip-components=2 --exclude='*/share/*' "gcc-$gccversion-nolibc/x86_64-linux" ||
				die "$f can't be unpacked"
		done
		x gcc --version | grep -qF " $gccversion" || die "gcc does not run"
		n=$(compiler "$gcc")
		echo "$n" > "$gcc/ready"
	fi
	cargo fetch
}

check() { # what is there is what is pinned, every time
	awk '$1 == "h" { print $2, $3 }' "$pins" | while read -r h f; do
		[ -f "$BUILD/hacl/$f" ] && [ "$(sha "$BUILD/hacl/$f")" = "$h" ] || die "$f is not here as pinned: build.sh fetch"
	done
	there "$rust" && there "$gcc" || die "a compiler is not here as it was unpacked: build.sh fetch"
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
	own=$(x gcc -print-file-name=include) # stddef.h and the like, and none of this machine's
	for f in gcc-compatible/Hacl_P256.c gcc-compatible/Hacl_Hash_SHA2.c gcc-compatible/Hacl_HMAC.c gcc-compatible/Hacl_HKDF.c \
		gcc-compatible/Hacl_Curve25519_51.c gcc-compatible/EverCrypt_AEAD.c vale/aesgcm-x86_64-linux.S; do
		h=; case $f in *.c) h="-include $here/host.h" ;; esac
		# shellcheck disable=SC2086
		x gcc -c -O2 -std=gnu11 -Wall -Wno-unused -ffreestanding -fPIE -mcmodel=small -mno-red-zone -fno-stack-protector -fcf-protection=none \
			-fno-asynchronous-unwind-tables -ffunction-sections -fdata-sections -U_FORTIFY_SOURCE -ffile-prefix-map="$BUILD"=/tls $h \
			-nostdinc -isystem "$own" -isystem "$here/include" -I"$here" -I"$d/gcc-compatible" -I"$d/gcc-compatible/internal" -I"$d/karamel/include" -I"$d/karamel/krmllib/dist/minimal" \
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
	x ld -r --gc-sections $roots -e tls_start -o "$t/all.o" "$t"/*.o "$t/rust/x86_64-unknown-none/release/libtie_tls.a"
	# shellcheck disable=SC2086
	x objcopy $globals --strip-unneeded -R .eh_frame -R .rela.eh_frame -R .comment -R .note.gnu.property "$t/all.o" "$t/out.o"
	wants=$(x nm -u "$t/out.o" | awk '{ print $2 }' | sort | tr '\n' ' ')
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
	"${CC:-cc}" -O1 -g -Wall -Wextra -o "$2" "$here/tests/tls_test.c" "$2.o"
	;;
hostile)
	[ $# = 2 ] || die "hostile OUT"
	check
	lib "$2.o"
	"${CC:-cc}" -O1 -g -Wall -Wextra -o "$2" "$here/tests/tls_hostile.c" "$2.o" -lssl -lcrypto
	;;
image)
	[ $# = 2 ] || die "image OUT"
	check
	lib "$2.o"
	p=$here/../platform
	nasm -f elf64 -DBM_CVM -DBM_TLS -I"$p/" "$p/tls.asm" -o "$2.asm.o"
	objcopy --globalize-symbol=g_tls "$2.asm.o"
	nasm -f elf64 "$here/tests/tls_image.asm" -o "$2.on.o"
	"${CC:-cc}" -O1 -g -Wall -Wextra -no-pie -z noexecstack -o "$2" "$here/tests/tls_image.c" "$2.on.o" "$2.asm.o" "$2.o" -lssl -lcrypto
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
*) sed -n '2,18p' "$0"; exit 2 ;;
esac
