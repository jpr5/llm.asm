#!/bin/sh
# same.sh BUILD -- the object that the image links, made again from a copy in a folder with
# another name, has the same bytes.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
build=$(cd "$1" && pwd)
t=$(mktemp -d "$build/another-name.XXXXXX")
trap 'rm -rf "$t"' EXIT
mkdir "$t/b"
cp -R "$here" "$t/code"
o=tls.o; [ "${TLS_ARCH:-x86_64}" = x86_64 ] || o=tls-$TLS_ARCH.o
for f in "$build"/hacl "$build"/cargo "$build"/rust-* "$build"/gcc-*; do cp -R "$f" "$t/b/"; done
BUILD="$t/b" sh "$t/code/build.sh" lib "$t/tls.o"
cmp "$t/tls.o" "$build/$o"
echo "ok   the same bytes from another folder: $(sha256sum < "$t/tls.o" | cut -c1-16)"
