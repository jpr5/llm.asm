#!/bin/sh
# build.sh -- HTTPS for the no-OS image: rustls and HACL* as one object file
#
#   build.sh fetch            the sources and the compilers of sources.pins, and the crates of Cargo.lock,
#                             into BUILD (default: build/tls at the top), each checked by its sha256
#   build.sh lib OUT.o        what the image links: src/lib.rs, with everything below it. No network
#   build.sh test OUT         the same with the test vectors' entry (OUT.o), and tests/tls_test.c linked to it
#   build.sh image OUT        tests/tls_image.c linked to what the image links, its tls.asm or tls.s too. With OpenSSL's headers, and
#                             nasm for tls.asm. TLS_TEST_RANDOM=1: as on a CPU without random numbers
#   build.sh hostile OUT      tests/tls_hostile.c with the same
#   build.sh fuzz OUT         that for clang's libFuzzer, with the Rust code reporting what an input reaches
#
# TLS_ARCH: x86_64 (default) or aarch64, whose images it is for. fetch takes several, "x86_64 aarch64".
# Needs curl and Linux on x86-64 or ARM64, and for the tests the machine itself has to be that one, with a compiler of its own.
# get.sh says how it waits for a server, and what TLS_CACHE is.
# The same commit should give the same bytes on every such machine, whatever the folder is called.
# Compared so far: x86-64 with Ubuntu 24.04.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
BUILD=${BUILD:-$here/../../build/tls}
mkdir -p "$BUILD"
BUILD=$(cd "$BUILD" && pwd)
pins=$here/sources.pins
host=$(uname -m)
one() { awk -v k="$1" '$1 == k { print $2 }' "$pins"; }
version=$(one rust)
rust=$BUILD/rust-$version-$host
gccversion=$(one gcc)
arch=${TLS_ARCH:-x86_64}
for_arch() { # x86_64|aarch64: whose compiler x is
	case $1 in
	x86_64) gcc=$BUILD/gcc-$gccversion-$host target=x86_64-unknown-none ;;
	aarch64) gcc=$BUILD/gcc-$gccversion-$host-aarch64 target=aarch64-unknown-none-softfloat ;;
	*) echo "tls/build.sh: TLS_ARCH is x86_64 or aarch64" >&2; exit 2 ;;
	esac
	cross=$1-linux
}
die() { echo "tls/build.sh: $*" >&2; exit 1; }

TLS_ARCHIVES=$BUILD/dl
# shellcheck source=shared/tls/get.sh
. "$here/get.sh"

cargo() { # with nothing of the user's
	# from /, as it reads .cargo/config.toml in every folder above where it runs
	(cd / && env -i PATH="$rust/bin:/usr/bin:/bin" HOME="$BUILD/home" CARGO_HOME="$BUILD/cargo" LC_ALL=C TZ=UTC ${HTTPS_PROXY:+HTTPS_PROXY="$HTTPS_PROXY"} \
		RUSTFLAGS="${cover:-}${pic:-}--remap-path-prefix=$BUILD/cargo=/cargo --remap-path-prefix=$here=/tls --remap-path-prefix=$rust=/rust" \
		CARGO_TARGET_DIR="${t:-$BUILD}/rust" "$rust/bin/cargo" "$@" --quiet --manifest-path "$here/Cargo.toml" --locked)
}

x() { # TOOL ...: of the pinned gcc and binutils, with nothing of the user's
	_t=$1
	shift
	env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="${t:-$BUILD}" "$gcc/bin/$cross-$_t" "$@"
}

# FOLDER: what a compiler's folder holds, as one number
compiler() { (cd "$1" && { find . -type f ! -name ready -print0 | LC_ALL=C sort -z | xargs -0 sha256sum; find . -type l -printf '%p %l\n' | LC_ALL=C sort; } | sha256sum | cut -d' ' -f1); }
there() { [ -s "$1/ready" ] && [ "$(cat "$1/ready")" = "$(compiler "$1")" ]; }

fetch() {
	c=$(one hacl)
	awk '$1 == "h" { print $2, $3 }' "$pins" | while read -r h f; do
		get "$h" "$BUILD/hacl/$f" "https://raw.githubusercontent.com/hacl-star/hacl-star/$c/$f" "https://codeload.github.com/hacl-star/hacl-star/tar.gz/$c#hacl-star-$c/$f"
	done
	c=$(one test)
	awk '$1 == "t" { print $2, $3 }' "$pins" | while read -r h f; do
		get "$h" "$BUILD/wycheproof/$f" "https://raw.githubusercontent.com/C2SP/wycheproof/$c/$f" "https://codeload.github.com/C2SP/wycheproof/tar.gz/$c#wycheproof-$c/$f"
	done
	if ! there "$rust"; then
		grep -q "^r $host " "$pins" || die "no Rust compiler is pinned for a build on $host"
		rm -rf "$rust"
		mkdir -p "$rust"
		awk -v h="$host" '$1 == "r" && $2 == h { print $3, $4 }' "$pins" | while read -r h n; do
			get "$h" "$BUILD/dl/$n.tar.xz" "https://static.rust-lang.org/dist/$n.tar.xz" "https://cloudfront-static.rust-lang.org/dist/$n.tar.xz" "https://fastly-static.rust-lang.org/dist/$n.tar.xz"
			tar -xJf "$BUILD/dl/$n.tar.xz" -C "$rust" --strip-components=2 --exclude='*/share/*' --exclude=manifest.in "$n/" 2> /dev/null ||
				die "$n.tar.xz can't be unpacked"
		done
		"$rust/bin/rustc" --version | grep -qF "rustc $version " || die "the compiler does not run"
		n=$(compiler "$rust")
		echo "$n" > "$rust/ready"
	fi
	for a in $arch; do
		for_arch "$a"
		if there "$gcc"; then continue; fi
		grep -q "^g $host .*-$cross\.tar" "$pins" || die "no gcc is pinned for a build on $host"
		rm -rf "$gcc"
		mkdir -p "$gcc"
		awk -v h="$host" -v t="-$cross." '$1 == "g" && $2 == h && index($4, t) { print $3, $4 }' "$pins" | while read -r h f; do
			k=pub/tools/crosstool/files/bin/$f
			get "$h" "$BUILD/dl/$(basename "$f")" "https://mirrors.edge.kernel.org/$k" "https://cdn.kernel.org/$k" "https://mirrors.kernel.org/$k"
			tar -xJf "$BUILD/dl/$(basename "$f")" -C "$gcc" --strip-components=2 --exclude='*/share/*' "gcc-$gccversion-nolibc/$cross" ||
				die "$f can't be unpacked"
		done
		x gcc --version | grep -qF " $gccversion" || die "gcc does not run"
		n=$(compiler "$gcc")
		echo "$n" > "$gcc/ready"
	done
	crates
}

crates() { # those of Cargo.lock, from crates.io. check looks at each one's sha256 before it's used
	kept=${TLS_CACHE:+$TLS_CACHE/crates-$(sha "$here/Cargo.lock")}
	if [ -n "$kept" ] && [ -d "$kept" ]; then
		# a copy first, and that is what is looked at: what the cache has can still change
		rm -rf "$BUILD/crates.new"
		mkdir -p "$BUILD/cargo"
		cp -RP "$kept" "$BUILD/crates.new"
		if ! crates_ok "$BUILD/crates.new" "$here/Cargo.lock"; then
			echo "tls/build.sh: $kept isn't used: it has $why" >&2
			rm -rf "$kept"
		elif [ ! -d "$BUILD/cargo/registry" ]; then mv "$BUILD/crates.new" "$BUILD/cargo/registry"; fi
		rm -rf "$BUILD/crates.new"
	fi
	if cargo fetch --offline 2> /dev/null; then return; fi
	until=$(($(date +%s) + ${TLS_FETCH_SECONDS:-600})) turn=0
	until cargo fetch; do
		turn=$((turn + 1))
		[ "$(date +%s)" -lt "$until" ] || die "can't get the crates from crates.io in ${TLS_FETCH_SECONDS:-600} s"
		pause "$turn"
	done
	[ -z "$kept" ] || [ -d "$kept" ] || { mkdir -p "$kept.$$" && cp -R "$BUILD/cargo/registry/index" "$BUILD/cargo/registry/cache" "$kept.$$/" && mv "$kept.$$" "$kept"; }
}

check() { # what is there is what is pinned, every time
	awk '$1 == "h" { print $2, $3 }' "$pins" | while read -r h f; do
		[ -f "$BUILD/hacl/$f" ] && [ "$(sha "$BUILD/hacl/$f")" = "$h" ] || die "$f is not here as pinned: build.sh fetch"
	done
	there "$rust" && there "$gcc" || die "a compiler is not here as it was unpacked: build.sh fetch"
	r=$BUILD/cargo/registry
	rm -rf "$r/src" "$BUILD/cargo/git" # cargo unpacks them again
	rm -f "$r/CACHEDIR.TAG"
	for f in config config.toml bin; do [ ! -e "$BUILD/cargo/$f" ] || die "$BUILD/cargo/$f would change what cargo does, and isn't of build.sh"; done
	crates_ok "$r" "$here/Cargo.lock" || die "$r has $why: delete it, and build.sh fetch"
	locked "$here/Cargo.lock" | while read -r h c; do
		[ -f "$(ls "$r"/cache/*/"$c" 2> /dev/null)" ] || die "$c is not here as pinned: build.sh fetch"
	done
	# The index has no sha256 to hold it to, and it says which parts of a crate are built. So what cargo makes of it is
	# compared: the crates of this target with their features
	cargo tree --offline --target $target -e normal,build --prefix none --no-dedupe -f '{p} [{f}]' | sed 's, (/[^)]*),,' | LC_ALL=C sort -u > "$BUILD/crates.now"
	grep -v '^#' "$here/crates.pins" | diff - "$BUILD/crates.now" >&2 || die "not the crates and features of crates.pins"
}

objects() { # [cargo's options]: into $t
	t=$(mktemp -d "$BUILD/work.XXXXXX")
	trap 'rm -rf "$t"' EXIT
	cargo build --release --offline --target $target "$@"
	d=$BUILD/hacl/dist
	own=$(x gcc -print-file-name=include) # stddef.h and the like, and none of this machine's
	case $arch in
	x86_64) cpu="-mno-red-zone -fcf-protection=none" vectors=-msse4.2 ;;
	aarch64) cpu="-march=armv8-a -mbranch-protection=none -mno-outline-atomics -ffixed-x18" vectors= ;;
	esac
	for f in AEAD_Chacha20Poly1305_Simd128 Chacha20_Vec128 MAC_Poly1305_Simd128 Chacha20 Hash_SHA2 HMAC HKDF HMAC_DRBG Hash_SHA1 Curve25519_51 P256; do
		# nothing else uses a vector or floating-point register, Rust's code neither (its targets have none):
		# tls_abort, which Rust alone calls, has none to put back
		case $f in *128) regs=$vectors ;; *) regs=-mgeneral-regs-only ;; esac
		# shellcheck disable=SC2086
		x gcc -c -O2 -std=gnu11 -Wall -Wno-unused -ffreestanding -fPIE -mcmodel=small $regs $cpu -fno-stack-protector \
			-fno-asynchronous-unwind-tables -ffunction-sections -fdata-sections -U_FORTIFY_SOURCE -ffile-prefix-map="$BUILD"=/tls -include "$here/host.h" \
			-nostdinc -isystem "$own" -isystem "$here/include" -I"$here" -I"$d/gcc-compatible" -I"$d/gcc-compatible/internal" -I"$d/karamel/include" -I"$d/karamel/krmllib/dist/minimal" \
			"$d/gcc-compatible/Hacl_$f.c" -o "$t/$f.o"
	done
}

lib() { # OUT.o [cargo's options]
	out=$1
	shift
	objects "$@"
	case "$*" in
	*vectors*)
		keep="tls_start tls_certificate tls_accept tls_drop tls_step tls_room tls_write tls_vector"
		gives="g_efi_systab plat_unix_time tls_abort tls_alloc tls_cpu_has tls_cpu_random tls_free " ;;
	*)
		keep="tls_key tls_init tls_new tls_turn tls_pump tls_text tls_room tls_tx tls_bye tls_forget g_tls_info ${inside:-}"
		gives="g_efi_systab g_md_public g_net_ip g_net_stat g_tcbs g_tcp_why k_memset kputs kputu kputx plat_alloc plat_client_ns plat_fatal plat_unix_time \
tcp_flush tcp_reset tls_abort tls_cpu_has tls_cpu_name tls_cpu_random tls_guard tls_pool_size " ;;
	esac
	roots=; globals=
	for s in $keep; do roots="$roots -u $s"; globals="$globals --keep-global-symbol=$s"; done
	# one object with what those need, and no other name in sight
	# shellcheck disable=SC2086
	x ld -r --gc-sections $roots -e 0 -o "$t/all.o" "$t"/*.o "$t/rust/$target/release/libtie_tls.a"
	# shellcheck disable=SC2086
	x objcopy $globals --strip-unneeded -R .eh_frame -R .rela.eh_frame -R .comment -R .note.gnu.property "$t/all.o" "$t/out.o"
	wants=$(x nm -u "$t/out.o" | awk '{ print $2 }' | LC_ALL=C sort | tr '\n' ' ')
	[ "$wants" = "$gives" ] || die "it wants more than the image gives: $wants"
	mkdir -p "$(dirname "$out")"
	mv "$t/out.o" "$out"
	rm -rf "$t"
	trap - EXIT
}

native() { [ "$host" = "$arch" ] || die "$1 runs $arch code: on such a machine only"; }

platform() { # hostile|image OUT: the image's tls.asm or tls.s as OUT.asm.o; for image also tests/tls_image.asm or .S, as $on
	defs=""
	on=""
	[ "$1" = hostile ] || on=$2.on.o
	if [ "$1" = hostile ] || [ -n "${TLS_TEST_RANDOM:-}" ]; then defs=-DTLS_TEST_RANDOM=1; fi
	if [ "$arch" = aarch64 ]; then
		p=$here/../../aarch64/baremetal/platform
		"${AS:-as}" -march=armv8.2-a --defsym BM_TLS=1 ${defs:+--defsym TLS_TEST_RANDOM=1} -I"$p" -I"$here/.." "$p/tls.s" -o "$2.asm.o"
		[ -z "$on" ] || "${CC:-cc}" -c "$here/tests/tls_image.S" -o "$on"
	else
		p=$here/../../x86/baremetal/platform
		nasm -f elf64 -DBM_CVM -DBM_TLS $defs -I"$p/" -I"$here/../" "$p/tls.asm" -o "$2.asm.o"
		[ -z "$on" ] || nasm -f elf64 "$here/tests/tls_image.asm" -o "$on"
	fi
}

pic=
if [ "${1:-}" != fetch ]; then
	for_arch "$arch"
	[ "$arch" = x86_64 ] || pic="-Crelocation-model=pic " # as x86_64-unknown-none has it by itself
fi
case ${1:-} in
fetch) [ $# = 1 ] || die "fetch takes nothing"; fetch ;;
lib) [ $# = 2 ] || die "lib OUT.o"; check; lib "$2" ;;
test)
	[ $# = 2 ] || die "test OUT"
	native test
	check
	lib "$2.o" --features vectors
	"${CC:-cc}" -O1 -g -Wall -Wextra -o "$2" "$here/tests/tls_test.c" "$2.o"
	;;
hostile|image)
	[ $# = 2 ] || die "$1 OUT"
	native "$1"
	check
	inside="g_tls TLS_GENERATOR" # for the test to look at
	lib "$2.o"
	platform "$1" "$2"
	# shellcheck disable=SC2086
	"${CC:-cc}" -O1 -g -Wall -Wextra $defs -no-pie -z noexecstack -o "$2" "$here/tests/tls_$1.c" $on "$2.asm.o" "$2.o" -lssl -lcrypto
	;;
fuzz)
	[ $# = 2 ] || die "fuzz OUT"
	native fuzz
	check
	c=-Cllvm-args=-sanitizer-coverage
	cover="-Cpasses=sancov-module $c-level=4 $c-inline-8bit-counters $c-pc-table $c-trace-compares "
	objects
	platform hostile "$2"
	# shellcheck disable=SC2086
	"${CLANG:-clang}" -O1 -g $defs -DFUZZ -fsanitize=fuzzer -no-pie -Wl,--gc-sections -o "$2" "$here/tests/tls_hostile.c" "$2.asm.o" "$t"/*.o "$t/rust/$target/release/libtie_tls.a" -lssl -lcrypto
	rm -rf "$t"
	trap - EXIT
	;;
*) sed -n '2,20p' "$0"; exit 2 ;;
esac
