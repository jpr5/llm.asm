#!/bin/sh
# ops_gfx11.sh -- the op runtime for AMD RDNA3 (gfx11): the same runtime,
# programs and host as ops.sh, with the PM4 encoder (runtime/ops/encoders/
# pm4.asm) and the gfx11 pack (gpu/bm/kernels/gfx11/ops_pack.asm, its
# kernels assembled by NASM from kernels.inc) in place of qmd3 and sm86:
#   build/gpu/ops_gfx11/tieops.o-list  the objects, for a driver to link
#   build/gpu/ops_gfx11/tieops-null    tieops linked with upstream's nvrm.o
#                                      only for its symbols: run it with the
#                                      "null" command form (no GPU) to drive
#                                      every host path, rows and graphs
#   build/gpu/ops_gfx11/tops.blob      the bare-metal model engine blob
# A driver of the AMD GPU links tieops with its own gpu_* calls (gpu/bm/amd/
# gpu_if.inc) in place of nvrm.o: DRIVER_OBJ=file.o (or file.o as the first
# argument) builds
# build/gpu/ops_gfx11/tieops from it. Needs nasm, GNU ld / objcopy, python3,
# make.
set -eu
DRIVER_OBJ=${1:-${DRIVER_OBJ:-}}
top=$(cd "$(dirname "$0")/../.." && pwd)
MODULES_OF=gpu; . "$top/scripts/modules.sh"
out=$top/build/gpu/ops_gfx11
src=$top/build/gpu/ops_gfx11-src
rm -rf "$src" "$out"
mkdir -p "$src" "$out"
cp -R "$top/00-engine" "$src/00-engine"
python3 "$top/scripts/gpu/vocab_runs.py" "$src/00-engine"
cp -R "$top/gpu/upstream/shared" "$src/shared"
dense=$src/00-engine/kernels/sm86/dense
sh_=$src/shared

# 1. upstream's objects (the GGUF reader, tokenizers, math; nvrm.o and
# syscalls for the Linux host)
make -s -C "$dense" build/gguf_loader.o build/tokenizer_gguf.o build/nvrm.o build/syscalls.o \
	build/pretok.o build/math.o build/tokenizer.o
sh "$top/scripts/gpu/own_syscalls.sh" "$dense/build"
d=$dense/build
nasm -Werror -f elf64 -I"$sh_/" -DBARE_METAL -o "$out/tokenizer_bm.o" "$sh_/tokenizer.asm"

# 2. TIE's objects (OPS_MTP: drafting with the model's own layer, runtime/ops/draft.inc)
ops=$top/gpu/bm/runtime/ops
g11=$top/gpu/bm/kernels/gfx11
python3 "$g11/tools/gen_isa.py" > /dev/null
q35=$src/00-engine/kernels/sm86/qwen35-moe
inc="-I$ops/ -I$g11/ -I$dense/ -I$q35/ -I$sh_/ -I$top/shared/"
nasm -Werror -f elf64 $inc -o "$out/graph.o" "$ops/graph.asm"
nasm -Werror -f elf64 $inc -DAMD_OPS -DOPS_MTP -o "$out/prog.o" "$ops/prog.asm"
nasm -f elf64 $inc -o "$out/tok.o" "$ops/tok.asm"
nasm -Werror -f elf64 $inc -DAMD_OPS -DOPS_MTP -o "$out/pm4.o" "$ops/encoders/pm4.asm"
nasm -Werror -f elf64 $inc -DAMD_OPS -DOPS_MTP -o "$out/ops_pack.o" "$g11/ops_pack.asm"
nasm -Werror -f elf64 -I"$ops/" -I"$ops/families/" -o "$out/programs.o" "$ops/families/programs.asm"
nasm -Werror -f elf64 $inc -o "$out/blob_shim.o" "$top/gpu/bm/blob_shim.asm"
nasm -Werror -f elf64 $inc -DAMD_OPS -DOPS_MTP -o "$out/linux_main.o" "$top/gpu/bm/linux/main.asm"
model="$out/prog.o $out/graph.o $out/pm4.o $out/ops_pack.o $out/tok.o $out/programs.o \
	$d/gguf_loader.o $d/tokenizer_gguf.o $d/pretok.o $d/math.o"
echo "$out/linux_main.o $model $d/tokenizer.o $d/syscalls.o" > "$out/tieops.o-list"

# 3. the Linux program: on a driver's gpu_* calls, or nvrm.o's (null runs)
ld -static -nostdlib -z noexecstack -o "$out/tieops-null" "$out/linux_main.o" $model \
	"$d/tokenizer.o" "$d/nvrm.o" "$d/syscalls.o"
if [ -n "${DRIVER_OBJ:-}" ]; then
	ld -static -nostdlib -z noexecstack -o "$out/tieops" "$out/linux_main.o" $model \
		"$d/tokenizer.o" "$DRIVER_OBJ" "$d/syscalls.o"
fi

# 4. the blob: fixed base, relocations kept, packed by upstream's m3_blob.py
ld -static -nostdlib -q -z noexecstack --no-warn-rwx-segments -T "$top/gpu/bm/blob.ld" \
	-o "$out/tops.elf" $model "$out/tokenizer_bm.o" "$out/blob_shim.o"
python3 "$src/00-engine/baremetal/m3/m3_blob.py" "$out/tops.elf" "$out/tops.blob"
ls -l "$out"/tieops* "$out/tops.blob"
