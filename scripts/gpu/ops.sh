#!/bin/sh
# ops.sh -- the op-interface model engine (gpu/bm/ops, gpu/bm/packs,
# gpu/bm/families) built two ways from the same objects:
#   build/gpu/ops/tq3.blob   the bare-metal model engine blob (scripts/gpu/bm.sh
#                            links it into the image beside the Qwen3.5 blob)
#   build/gpu/ops/tieq3      a static Linux program on upstream's nvrm.o, for a
#                            Linux GPU box (tests and benchmarks)
# Upstream's objects (kernels/sm86/dense: kernels_sm86, gguf_loader,
# tokenizer_gguf, nvrm; shared/: tokenizer, pretok, math, syscalls) are built
# unmodified in a staging tree beside gpu/upstream/shared, as bm.sh does.
# Needs nasm, GNU ld, python3, make.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/ops
src=$top/build/gpu/ops-src
rm -rf "$src" "$out"
mkdir -p "$src" "$out"
cp -R "$top/00-engine" "$src/00-engine"
cp -R "$top/gpu/upstream/shared" "$src/shared"
dense=$src/00-engine/kernels/sm86/dense
sh_=$src/shared

# 1. upstream's objects
make -s -C "$dense" build/kernels_sm86.o build/gguf_loader.o build/tokenizer_gguf.o \
	build/nvrm.o build/syscalls.o build/pretok.o build/math.o build/tokenizer.o
d=$dense/build
# The dense build holds the decode GEMVs too (q4k/kernels_q4k_vec_sm86.inc,
# the same source as packs/sm86/kernels_vec.inc). The pack keeps its own copy,
# so the dense object's symbols for them are made local.
objcopy --localize-symbol=k_mv_q4k_v4 --localize-symbol=k_mv_q4k_c4 \
	--localize-symbol=k_mv_q6k_w4 "$d/kernels_sm86.o"
nasm -Werror -f elf64 -I"$sh_/" -DBARE_METAL -o "$out/tokenizer_bm.o" "$sh_/tokenizer.asm"

# 2. TIE's objects
inc="-I$top/gpu/bm/ops/ -I$top/gpu/bm/packs/sm86/ -I$dense/ -I$sh_/"
nasm -Werror -f elf64 $inc -o "$out/graph.o" "$top/gpu/bm/ops/graph.asm"
nasm -Werror -f elf64 $inc -o "$out/sm86.o" "$top/gpu/bm/packs/sm86.asm"
nasm -Werror -f elf64 $inc -o "$out/qwen3.o" "$top/gpu/bm/families/qwen3.asm"
nasm -Werror -f elf64 $inc -o "$out/blob_shim.o" "$top/gpu/bm/families/blob_shim.asm"
nasm -Werror -f elf64 $inc -o "$out/linux_main.o" "$top/gpu/bm/linux/main.asm"
model="$out/qwen3.o $out/graph.o $out/sm86.o $d/kernels_sm86.o $d/gguf_loader.o $d/tokenizer_gguf.o $d/pretok.o $d/math.o"

# 3. the Linux program
ld -static -nostdlib -z noexecstack -o "$out/tieq3" "$out/linux_main.o" $model \
	"$d/tokenizer.o" "$d/nvrm.o" "$d/syscalls.o"

# 4. the blob: fixed base, relocations kept, packed by upstream's m3_blob.py
ld -static -nostdlib -q -z noexecstack --no-warn-rwx-segments -T "$top/gpu/bm/families/blob.ld" \
	-o "$out/tq3.elf" $model "$out/tokenizer_bm.o" "$out/blob_shim.o"
python3 "$src/00-engine/baremetal/m3/m3_blob.py" "$out/tq3.elf" "$out/tq3.blob"
base=$(nm "$out/tq3.elf" | awk '$3 == "tie_qwen3_entry" { print $1 }')
tend=$(nm "$out/tq3.elf" | awk '$3 == "__tie_text_end" { print $1 }')
echo $(( 0x$tend - 0x$base )) > "$out/tq3.text_end"
ls -l "$out/tieq3" "$out/tq3.blob"
