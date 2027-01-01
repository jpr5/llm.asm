#!/bin/sh
# ops_gfx12.sh -- the op runtime for AMD RDNA4 (gfx12: gfx1201, the Radeon AI
# PRO R9700): ops_gfx10.sh with the gfx12 pack (gpu/bm/kernels/gfx12/
# ops_pack.asm; its kernels from gfx12's kernels.inc, kernels/gfx12 then
# gfx11 then kernels/ on the include path); the same runtime, programs, host
# and PM4 encoder. Outputs as ops_gfx10.sh's in build/gpu/ops_gfx12 (no gfx12
# driver exists: tieops-null and the blob; DRIVER_OBJ= for a driver's gpu_*
# calls). Needs nasm, an x86-64 ELF linker (GNU ld, else ld.lld), python3,
# make.
set -eu
DRIVER_OBJ=${1:-${DRIVER_OBJ:-}}
top=$(cd "$(dirname "$0")/../.." && pwd)
MODULES_OF=gpu; . "$top/scripts/modules.sh"
out=$top/build/gpu/ops_gfx12
src=$top/build/gpu/ops_gfx12-src
rm -rf "$src" "$out"
mkdir -p "$src" "$out"
cp -R "$top/00-engine" "$src/00-engine"
python3 "$top/scripts/gpu/vocab_runs.py" "$src/00-engine"
cp -R "$top/gpu/upstream/shared" "$src/shared"
dense=$src/00-engine/kernels/sm86/dense
sh_=$src/shared
if ld -v 2>/dev/null | grep -q GNU; then LD=ld; RWX=--no-warn-rwx-segments; else LD=ld.lld; RWX=; fi

make -s -C "$dense" build/gguf_loader.o build/tokenizer_gguf.o build/nvrm.o build/syscalls.o \
	build/pretok.o build/math.o build/tokenizer.o
sh "$top/scripts/gpu/own_syscalls.sh" "$dense/build"
d=$dense/build
nasm -Werror -f elf64 -I"$sh_/" -DBARE_METAL -o "$out/tokenizer_bm.o" "$sh_/tokenizer.asm"

ops=$top/gpu/bm/runtime/ops
g12=$top/gpu/bm/kernels/gfx12
for t in gen_isa pack; do python3 "$g12/tools/$t.py" > /dev/null; done          # what gfx12 has from gfx11 (.gitignore)
g11=$top/gpu/bm/kernels/gfx11
q35=$src/00-engine/kernels/sm86/qwen35-moe
inc="-I$ops/ -I$g12/ -I$g11/ -I$top/gpu/bm/kernels/ -I$dense/ -I$q35/ -I$sh_/ -I$top/shared/"
nasm -Werror -f elf64 $inc -o "$out/graph.o" "$ops/graph.asm"
nasm -Werror -f elf64 $inc -o "$out/prog.o" "$ops/prog.asm"
nasm -f elf64 $inc -o "$out/tok.o" "$ops/tok.asm"
nasm -Werror -f elf64 $inc -o "$out/pm4.o" "$ops/encoders/pm4.asm"
nasm -Werror -f elf64 $inc ${GFX_EXACT:+-DGFX_EXACT} -o "$out/ops_pack.o" "$g12/ops_pack.asm"
nasm -Werror -f elf64 -I"$ops/" -I"$ops/families/" -o "$out/programs.o" "$ops/families/programs.asm"
nasm -Werror -f elf64 $inc -o "$out/blob_shim.o" "$top/gpu/bm/blob_shim.asm"
nasm -Werror -f elf64 $inc -o "$out/linux_main.o" "$top/gpu/bm/linux/main.asm"
model="$out/prog.o $out/graph.o $out/pm4.o $out/ops_pack.o $out/tok.o $out/programs.o \
	$d/gguf_loader.o $d/tokenizer_gguf.o $d/pretok.o $d/math.o"
echo "$out/linux_main.o $model $d/tokenizer.o $d/syscalls.o" > "$out/tieops.o-list"

$LD -static -nostdlib -z noexecstack -o "$out/tieops-null" "$out/linux_main.o" $model \
	"$d/tokenizer.o" "$d/nvrm.o" "$d/syscalls.o"
if [ -n "${DRIVER_OBJ:-}" ]; then
	$LD -static -nostdlib -z noexecstack -o "$out/tieops" "$out/linux_main.o" $model \
		"$d/tokenizer.o" "$DRIVER_OBJ" "$d/syscalls.o"
fi

$LD -static -nostdlib -q -z noexecstack $RWX -T "$top/gpu/bm/blob.ld" \
	-o "$out/tops.elf" $model "$out/tokenizer_bm.o" "$out/blob_shim.o"
python3 "$src/00-engine/baremetal/m3/m3_blob.py" "$out/tops.elf" "$out/tops.blob"
ls -l "$out"/tieops* "$out/tops.blob"
