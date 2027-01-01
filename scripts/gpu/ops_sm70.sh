#!/bin/sh
# ops_sm70.sh -- the op runtime for NVIDIA Volta (GV100: Tesla V100): the
# same runtime, programs and Linux host as ops.sh, with the NVIDIA encoder
# assembled for QMD v02_02 (runtime/ops/encoders/qmd3.asm, -DQMD_V02) and the
# sm70 pack (gpu/bm/kernels/sm70/ops_pack.asm) on the Volta dense image's
# kernels (00-engine/kernels/sm70/dense: kernels_sm70.o) in place of sm86:
#   build/gpu/ops_sm70/tieops   a static Linux program on upstream's Volta
#                               nvrm.o (NVIDIA's 580 driver, its ioctls), for
#                               a V100 box; the "null" command form runs every
#                               host path without a GPU
#   build/gpu/ops_sm70/tops.blob  the same objects as a model engine blob, for
#                               the GPU container on NVIDIA's driver
#                               (scripts/gpu/bm.sh nvidia-linux)
# Volta has no GSP-RM firmware, so no bare-metal image takes the blob: the
# Volta GPU runs under NVIDIA's own driver. Upstream's objects are built in a
# staging tree beside gpu/upstream/shared, unmodified; the GPU-independent
# ones (GGUF reader, tokenizers, math, syscalls) are the sm86 dense tree's,
# as ops.sh links them. Needs nasm, GNU ld (LD=x86_64-linux-gnu-ld on another
# host), python3, make.
set -eu
LD=${LD:-ld}
top=$(cd "$(dirname "$0")/../.." && pwd)
MODULES_OF=gpu; . "$top/scripts/modules.sh"
out=$top/build/gpu/ops_sm70
src=$top/build/gpu/ops_sm70-src
rm -rf "$src" "$out"
mkdir -p "$src" "$out"
cp -R "$top/00-engine" "$src/00-engine"
python3 "$top/scripts/gpu/vocab_runs.py" "$src/00-engine"
cp -R "$top/gpu/upstream/shared" "$src/shared"
v70=$src/00-engine/kernels/sm70/dense
dense=$src/00-engine/kernels/sm86/dense
q35=$src/00-engine/kernels/sm86/qwen35-moe
sh_=$src/shared

# 1. upstream's objects
make -s -C "$v70" LD="$LD" build/kernels_sm70.o build/nvrm.o
make -s -C "$dense" LD="$LD" build/gguf_loader.o build/tokenizer_gguf.o build/syscalls.o \
	build/pretok.o build/math.o build/tokenizer.o
sh "$top/scripts/gpu/own_syscalls.sh" "$dense/build"
d=$dense/build
v=$v70/build
# (no register that a load still has to read is written, as in ops.sh)
python3 "$top/scripts/gpu/load_barriers.py" --isa sm70 "$v/kernels_sm70.o"
python3 "$top/scripts/gpu/early_reads.py" --isa sm70 "$v/kernels_sm70.o"

# 2. TIE's objects (programs.o: the graph programs); the Volta nvrm_consts.inc
# first on the path, for the encoder's QMD v02_02 and C3C0 / C36F methods;
# the qwen35 tree for its host tokenizer (tok.asm), CPU code only
ops=$top/gpu/bm/runtime/ops
inc="-I$ops/ -I$top/gpu/bm/kernels/sm70/ -I$v70/ -I$top/gpu/bm/kernels/sm86/ -I$dense/ -I$q35/ -I$sh_/ -I$top/shared/"
nasm -Werror -f elf64 $inc -o "$out/graph.o" "$ops/graph.asm"
nasm -Werror -f elf64 $inc -DSTATE_VRAM -o "$out/prog.o" "$ops/prog.asm"
nasm -f elf64 $inc -o "$out/tok.o" "$ops/tok.asm"
nasm -Werror -f elf64 $inc -DQMD_V02 -o "$out/qmd3.o" "$ops/encoders/qmd3.asm"
nasm -Werror -f elf64 $inc -o "$out/ops_pack.o" "$top/gpu/bm/kernels/sm70/ops_pack.asm"
nasm -Werror -f elf64 -I"$ops/" -I"$ops/families/" -o "$out/programs.o" "$ops/families/programs.asm"
nasm -Werror -f elf64 -DNV_CARD $inc -DVRAM_FREE_GIB=14 -o "$out/linux_main.o" "$top/gpu/bm/linux/main.asm"
model="$out/prog.o $out/graph.o $out/qmd3.o $out/ops_pack.o $out/tok.o $out/programs.o \
	$v/kernels_sm70.o $d/gguf_loader.o $d/tokenizer_gguf.o $d/pretok.o $d/math.o"

# 3. the Linux program
nasm -Werror -f elf64 -I"$dense/" -o "$out/arch.o" "$top/gpu/bm/linux/arch.asm"	# which card it is
$LD -static -nostdlib -z noexecstack -o "$out/tieops" "$out/linux_main.o" $model \
	"$d/tokenizer.o" "$v/nvrm.o" "$out/arch.o" "$d/syscalls.o"

# 4. the blob, as ops.sh links its own (the pack brings gpu_sm_count)
nasm -Werror -f elf64 -I"$sh_/" -DBARE_METAL -o "$out/tokenizer_bm.o" "$sh_/tokenizer.asm"
nasm -Werror -f elf64 $inc -DPACK_SM_COUNT -o "$out/blob_shim.o" "$top/gpu/bm/blob_shim.asm"
$LD -static -nostdlib -q -z noexecstack --no-warn-rwx-segments -T "$top/gpu/bm/blob.ld" \
	-o "$out/tops.elf" $model "$out/tokenizer_bm.o" "$out/blob_shim.o"
python3 "$src/00-engine/baremetal/m3/m3_blob.py" "$out/tops.elf" "$out/tops.blob"
ls -l "$out/tieops" "$out/tops.blob"
