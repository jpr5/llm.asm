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
make -s -C "$d" SASS_DEFINES=-DSASS_SM120 build/nvrm.o
nasm -Werror -f elf64 -DSASS_SM120 -I"$d/" -o "$src/page.o" "$top/gpu/cc/page.asm"
ld -static -nostdlib -z noexecstack -o "$src/page" "$src/page.o" "$d/build/nvrm.o"
"$src/page" > "$top/server/internal/gpucc/card/launch.page"
sha256sum "$top/server/internal/gpucc/card/launch.page"
