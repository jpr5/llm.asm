#!/bin/sh
# test_chunk_size.sh AS -- how many tokens of a prompt the ARM64 engine reads at a time (make TFB_PF=N) is a multiple of 16, or nothing is
# made: a frame has 8 bytes for each, and vectors go in pairs and fours.  And objects of another number are made again.
# AS: an assembler for ARM64 (make test-chunk-size)
set -eu
cd "$(dirname "$0")/.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
made() { "$1" -march=armv8.2-a+dotprod+lse --defsym TFB_PF_MAX="$2" -Iaarch64 -Ishared aarch64/transformer.s -o "$out/t.o" > "$out/said" 2>&1; }
for n in 1 17 24 40 129; do
	if made "$1" $n || ! grep -q "TFB_PF is a multiple of 16" "$out/said"; then echo "FAIL  a chunk of $n tokens is made"; exit 1; fi
done
for n in 32 128 256; do made "$1" $n || { cat "$out/said"; echo "FAIL  a chunk of $n tokens isn't made"; exit 1; }; done
stamp() { make -s BUILD="$out/b" TFB_PF="$1" "$out/b/a64/portable.stamp" && cat "$out/b/a64/portable.stamp"; }
a=$(stamp 32); b=$(stamp 64)
[ "$a" != "$b" ] || { echo "FAIL  the objects of a chunk of 32 tokens are taken for one of 64"; exit 1; }
echo "test_chunk_size: ok"
