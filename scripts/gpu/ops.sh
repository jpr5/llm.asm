#!/bin/sh
# ops.sh -- the op runtime's model engine (gpu/bm/ops: the runtime; gpu/bm/
# nvidia/qmd3.asm: NVIDIA's graph encoder; gpu/bm/packs: the kernel pack;
# gpu/bm/families: the graph programs) built two ways from the same objects:
#   build/gpu/ops/tops.blob  the bare-metal model engine blob (scripts/gpu/bm.sh
#                            links it into the image)
#   build/gpu/ops/tieops     a static Linux program on upstream's nvrm.o, for a
#                            Linux GPU box (tests and benchmarks)
# Upstream's objects (kernels/sm86/dense: kernels_sm86, gguf_loader,
# tokenizer_gguf, nvrm; kernels/sm86/qwen35-moe: kernels, its symbols
# prefixed q35_; shared/: tokenizer, pretok, math, syscalls) are built in a
# staging tree beside gpu/upstream/shared, as bm.sh does, unmodified but for
# the fixes in gpu/bm/packs/sm86/upstream_fixes.py.
# Needs nasm, GNU ld / objcopy, python3, make.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/ops
src=$top/build/gpu/ops-src
rm -rf "$src" "$out"
mkdir -p "$src" "$out"
cp -R "$top/00-engine" "$src/00-engine"
cp -R "$top/gpu/upstream/shared" "$src/shared"
# fixes to upstream's kernels (packs/sm86/upstream_fixes.py), in the copy only
python3 "$top/gpu/bm/packs/sm86/upstream_fixes.py" "$src"
dense=$src/00-engine/kernels/sm86/dense
q35=$src/00-engine/kernels/sm86/qwen35-moe
sh_=$src/shared

# 1. upstream's objects
make -s -C "$dense" build/kernels_sm86.o build/gguf_loader.o build/tokenizer_gguf.o \
	build/nvrm.o build/syscalls.o build/pretok.o build/math.o build/tokenizer.o
make -s -C "$q35" build/kernels.o
d=$dense/build
# The dense build holds the decode GEMVs too (q4k/kernels_q4k_vec_sm86.inc,
# the same source as packs/sm86/kernels_vec.inc). The pack keeps its own copy,
# so the dense object's symbols for them are made local.
objcopy --localize-symbol=k_mv_q4k_v4 --localize-symbol=k_mv_q4k_c4 \
	--localize-symbol=k_mv_q6k_w4 "$d/kernels_sm86.o"
# The Qwen3.5 engine's kernels share names with the dense image's: q35_*
objcopy --prefix-symbols=q35_ "$q35/build/kernels.o" "$out/q35_kernels.o"
nasm -Werror -f elf64 -I"$sh_/" -DBARE_METAL -o "$out/tokenizer_bm.o" "$sh_/tokenizer.asm"

# 2. the graph programs
python3 "$top/scripts/gpu/opc.py" "$top/gpu/bm/families/qwen3.ops" "$out/qwen3.opb"
python3 "$top/scripts/gpu/opc.py" "$top/gpu/bm/families/qwen35.ops" "$out/qwen35.opb"

# 3. TIE's objects
inc="-I$top/gpu/bm/ops/ -I$top/gpu/bm/packs/sm86/ -I$dense/ -I$q35/ -I$sh_/"
nasm -Werror -f elf64 $inc -o "$out/graph.o" "$top/gpu/bm/ops/graph.asm"
nasm -Werror -f elf64 $inc -o "$out/prog.o" "$top/gpu/bm/ops/prog.asm"
nasm -f elf64 $inc -o "$out/tok.o" "$top/gpu/bm/ops/tok.asm"
nasm -Werror -f elf64 $inc -o "$out/qmd3.o" "$top/gpu/bm/nvidia/qmd3.asm"
nasm -Werror -f elf64 $inc -o "$out/sm86.o" "$top/gpu/bm/packs/sm86.asm"
nasm -Werror -f elf64 -DQWEN3_OPB="'$out/qwen3.opb'" -DQWEN35_OPB="'$out/qwen35.opb'" \
	-o "$out/programs.o" "$top/gpu/bm/families/programs.asm"
nasm -Werror -f elf64 $inc -o "$out/blob_shim.o" "$top/gpu/bm/families/blob_shim.asm"
nasm -Werror -f elf64 $inc -o "$out/linux_main.o" "$top/gpu/bm/linux/main.asm"
model="$out/prog.o $out/graph.o $out/qmd3.o $out/sm86.o $out/tok.o $out/programs.o \
	$d/kernels_sm86.o $out/q35_kernels.o $d/gguf_loader.o $d/tokenizer_gguf.o $d/pretok.o $d/math.o"

# 4. the Linux program
ld -static -nostdlib -z noexecstack -o "$out/tieops" "$out/linux_main.o" $model \
	"$d/tokenizer.o" "$d/nvrm.o" "$d/syscalls.o"

# 5. the blob: fixed base, relocations kept, packed by upstream's m3_blob.py
ld -static -nostdlib -q -z noexecstack --no-warn-rwx-segments -T "$top/gpu/bm/families/blob.ld" \
	-o "$out/tops.elf" $model "$out/tokenizer_bm.o" "$out/blob_shim.o"
python3 "$src/00-engine/baremetal/m3/m3_blob.py" "$out/tops.elf" "$out/tops.blob"
ls -l "$out/tieops" "$out/tops.blob"
