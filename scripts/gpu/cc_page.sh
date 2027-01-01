#!/bin/sh
# cc_page.sh -- server/internal/gpucc/card/launch.page from gpu/cc/page.asm and
# upstream's nvrm.asm (its descriptor code only). x86-64 Linux; nasm, ld, make.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
src=$top/build/gpu/cc-src
rm -rf "$src"
mkdir -p "$src"
cp -R "$top/00-engine" "$src/00-engine"
cp -R "$top/gpu/upstream/shared" "$src/shared"
d=$src/00-engine/kernels/sm86/dense
def=-DSASS_SM120 to=launch.page
if [ "${HOPPER:-0}" = 1 ]; then	# for a test on an H100 (cc.sh): launch90.page, not in the tree
	def="$def -DSASS_SM90" to=launch90.page
	python3 "$top/scripts/gpu/nvrm_sm120.py" "$d/nvrm.asm" bar1
	python3 "$top/scripts/gpu/nvrm_sm90.py" "$d/nvrm.asm"
	python3 "$top/scripts/gpu/sass_sm90.py" "$d" "$src/00-engine/kernels/sm86/qwen35-moe"
fi
make -s -C "$d" SASS_DEFINES="$def" build/nvrm.o
nasm -Werror -f elf64 $def -I"$top/gpu/bm/runtime/ops/encoders/" -I"$d/" -o "$src/page.o" "$top/gpu/cc/page.asm"
ld -static -nostdlib -z noexecstack -o "$src/page" "$src/page.o" "$d/build/nvrm.o"
"$src/page" > "$top/server/internal/gpucc/card/$to"
sha256sum "$top/server/internal/gpucc/card/$to"
