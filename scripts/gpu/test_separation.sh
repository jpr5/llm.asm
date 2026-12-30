#!/bin/sh
# test_separation.sh -- the GPU engine stays apart from the CPU engine:
#  1. no tracked file outside the GPU paths names 00-engine or gpu/upstream;
#  2. the container build context (.dockerignore) lets neither in;
#  3. the CPU engine and the x86 bare-metal images (echo, and the engine
#     linked in) build to the same bytes with and without the GPU paths;
#  4. so do the arm64 engines (fast and exact) and the arm64 bare-metal
#     images, where an AArch64 assembler is at hand (native or
#     aarch64-linux-gnu-; skipped with a note otherwise).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
rc=0

# 1. references (comment lines, such as a note that code was adapted from
#    00-engine, are not a dependency; the GPU docs and the GPU tests are GPU
#    paths too)
allowed='^(00-engine/|gpu/|scripts/gpu/|tests/gpu/|tests/exact/gpu/|tests/security/|\.github/workflows/gpu\.yml:|docs/GPU(-[A-Z]+)?\.md:|README\.md:|\.gitignore:|Makefile:)'
refs=$(git grep -nE '00-engine|gpu/upstream' -- . | grep -vE "$allowed" |
	grep -vE '^[^:]+:[0-9]+:[[:space:]]*(;|#|//|\*)' | cut -d: -f1 | sort -u || true)
if [ -n "$refs" ]; then echo "test_separation: outside the GPU paths, these name them:"; echo "$refs"; rc=1; fi
bad=$(grep -nE '00-engine|scripts/gpu|gpu/upstream' Makefile mk/*.mk | grep -vE '^[^:]+:[0-9]+:(# |	([A-Z0-9_]+=("[^"]*"|[^ "]*) )*(sh|python3|\$\(PYTHON\)) scripts/gpu/)' || true)
if [ -n "$bad" ]; then echo "test_separation: the Makefile or mk/ names the GPU paths outside its gpu targets:"; echo "$bad"; rc=1; fi

# 2. container context
if grep -nE '^!(00-engine|gpu)' .dockerignore; then echo "test_separation: .dockerignore lets the GPU paths in"; rc=1; fi

# 3. same bytes without the GPU paths
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
for side in with without; do
	mkdir -p "$tmp/$side"
	git archive HEAD | tar -x -C "$tmp/$side"
done
rm -rf "$tmp/without/00-engine" "$tmp/without/gpu" "$tmp/without/scripts/gpu"
for side in with without; do
	{ make -s -C "$tmp/$side" inference baremetal-x86 &&
	  make -s -C "$tmp/$side" baremetal-x86 BMX_ENGINE=asmllm; } > "$tmp/$side.log" 2>&1 ||
		{ echo "test_separation: build failed ($side)"; tail -20 "$tmp/$side.log"; exit 1; }
done
n=0
for f in $(cd "$tmp/with" && find build -type f \( -name asm-llm -o -name BOOTX64.EFI \) | sort); do
	n=$((n + 1))
	if cmp -s "$tmp/with/$f" "$tmp/without/$f"; then echo "same bytes: $f"; else echo "test_separation: $f differs"; rc=1; fi
done
[ "$n" -ge 3 ] || { echo "test_separation: expected the engine and two BOOTX64.EFI, found $n files"; rc=1; }

# 4. arm64
if command -v aarch64-linux-gnu-as >/dev/null 2>&1; then a64p=aarch64-linux-gnu-
elif [ "$(uname -m)" = aarch64 ] && command -v as >/dev/null 2>&1; then a64p=
else a64p=none; fi
if [ "$a64p" = none ]; then
	echo "test_separation: no AArch64 assembler, arm64 not checked"
else
	for side in with without; do
		{ make -s -C "$tmp/$side" inference-a64 inference-a64-exact A64_PREFIX="$a64p" &&
		  make -s -C "$tmp/$side" baremetal-a64 A64_PREFIX="$a64p" &&
		  make -s -C "$tmp/$side" baremetal-a64 A64_PREFIX="$a64p" BM_ENGINE=echo; } > "$tmp/$side-a64.log" 2>&1 ||
			{ echo "test_separation: arm64 build failed ($side)"; tail -20 "$tmp/$side-a64.log"; exit 1; }
	done
	n=0
	for f in $(cd "$tmp/with" && find build/a64 -type f \( -name asm-llm -o -name BOOTAA64.EFI \) | sort); do
		n=$((n + 1))
		if cmp -s "$tmp/with/$f" "$tmp/without/$f"; then echo "same bytes: $f"; else echo "test_separation: $f differs"; rc=1; fi
	done
	[ "$n" -ge 4 ] || { echo "test_separation: expected two arm64 engines and two BOOTAA64.EFI, found $n files"; rc=1; }
fi
exit $rc
