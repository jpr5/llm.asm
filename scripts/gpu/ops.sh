#!/bin/sh
# ops.sh -- the op runtime's model engine (gpu/bm/runtime/ops: the runtime;
# its encoders/qmd3.asm: NVIDIA's graph encoder; its families/: the graph
# programs, NASM source through its opg.inc; gpu/bm/kernels/sm86/ops_pack.asm:
# the kernel pack) built two ways from the same objects:
#   build/gpu/ops/tops.blob  the bare-metal model engine blob (scripts/gpu/bm.sh
#                            links it into the image)
#   build/gpu/ops/tieops     a static Linux program on upstream's nvrm.o, for a
#                            Linux GPU box (tests and benchmarks)
# Upstream's objects (kernels/sm86/dense: kernels_sm86, gguf_loader,
# tokenizer_gguf, nvrm; kernels/sm86/qwen35-moe: kernels, its symbols
# prefixed q35_; kernels/sm86/multi-arch: kernels_sm86, kernels_moe, prefixed
# ma_; shared/: tokenizer, pretok, math, syscalls) are built in a staging
# tree beside gpu/upstream/shared, as bm.sh does, unmodified but for a cycle
# of stall where a kernel reads a maximum too early (fmnmx_stalls.py), scoreboards for the registers that
# loads and stores still have to read (load_barriers.py), stalls where a register or a predicate is read too early (early_reads.py), the
# Qwen3.5 attention's KV head, for any group of query heads (kv_group.py), the
# loads ahead of the experts' prompt GEMMs (moe_ahead.py), a second form of their one-token
# kernels that loads its rows whole (row_ahead.py), the router's experts for logits that
# are not finite (route_ids.py), and
# the Q4_K prompt GEMM's minimum term in a range of one step (kq_tail.py).
# kq_macros.inc: the macros of their K-quant prompt GEMM (kq_macros.py).
# OPS_PARTS=1: and build/gpu/ops/parts, the same with a section for each function, kernel and row, from which
# scripts/gpu/cut.py links what one model can reach.
# Needs nasm, GNU ld / objcopy, python3, make.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
MODULES_OF=gpu; . "$top/scripts/modules.sh"
out=$top/build/gpu/ops
src=$top/build/gpu/ops-src
rm -rf "$src" "$out"
mkdir -p "$src" "$out"
parts=
[ -z "${OPS_PARTS:-}" ] || { parts=$out/parts; mkdir "$parts"; }
obj() { # NAME nasm's options and source: $out/NAME.o, and a line for cut.py, which assembles it again in parts
	_n=$1; shift
	nasm "$@" -o "$out/$_n.o"
	[ -z "$parts" ] || echo "$_n $*" >> "$parts/sources"
}
cp -R "$top/00-engine" "$src/00-engine"
python3 "$top/scripts/gpu/vocab_runs.py" "$src/00-engine"
cp -R "$top/gpu/upstream/shared" "$src/shared"
dense=$src/00-engine/kernels/sm86/dense
q35=$src/00-engine/kernels/sm86/qwen35-moe
sh_=$src/shared

# 1. upstream's objects
python3 "$top/scripts/gpu/kq_tail.py" "$dense"
python3 "$top/scripts/gpu/wait_ends.py" "$dense/nvrm.asm"
make -s -C "$dense" build/kernels_sm86.o build/gguf_loader.o build/tokenizer_gguf.o \
	build/nvrm.o build/syscalls.o build/pretok.o build/math.o build/tokenizer.o
sh "$top/scripts/gpu/own_syscalls.sh" "$dense/build"
python3 "$top/scripts/gpu/route_ids.py" "$src/00-engine"
python3 "$top/scripts/gpu/kv_group.py" "$q35"
python3 "$top/scripts/gpu/moe_ahead.py" "$q35"
python3 "$top/scripts/gpu/row_ahead.py" "$q35"
make -s -C "$q35" build/kernels.o
python3 "$top/scripts/gpu/kq_macros.py" "$dense" "$out/kq_macros.inc"
python3 "$top/scripts/gpu/flash_tiles.py" "$q35" "$out/flash4w.inc"
ma=$src/00-engine/kernels/sm86/multi-arch
python3 "$top/scripts/gpu/moe_ahead.py" "$ma"
python3 "$top/scripts/gpu/row_ahead.py" "$ma"
make -s -C "$ma" build/kernels_sm86.o build/kernels_moe.o
python3 "$top/scripts/gpu/fmnmx_stalls.py" "$dense/build/kernels_sm86.o" "$q35/build/kernels.o" \
	"$ma/build/kernels_sm86.o" "$ma/build/kernels_moe.o"
python3 "$top/scripts/gpu/load_barriers.py" "$dense/build/kernels_sm86.o" "$q35/build/kernels.o" \
	"$ma/build/kernels_sm86.o" "$ma/build/kernels_moe.o"
python3 "$top/scripts/gpu/early_reads.py" "$dense/build/kernels_sm86.o" "$q35/build/kernels.o" \
	"$ma/build/kernels_sm86.o" "$ma/build/kernels_moe.o"
d=$dense/build
# The Qwen3.5 engine's kernels share names with the dense image's: q35_*;
# the multi-architecture engine's (Qwen3-30B-A3B's attention and experts): ma_*
objcopy --prefix-symbols=q35_ "$q35/build/kernels.o" "$out/q35_kernels.o"
objcopy --prefix-symbols=ma_ "$ma/build/kernels_sm86.o" "$out/ma_kernels.o"
objcopy --prefix-symbols=ma_ "$ma/build/kernels_moe.o" "$out/ma_moe.o"
obj tokenizer_bm -Werror -f elf64 -I"$sh_/" -DBARE_METAL "$sh_/tokenizer.asm"

# 2. TIE's objects (programs.o: the graph programs)
ops=$top/gpu/bm/runtime/ops
inc="-I$out/ -I$ops/ -I$top/gpu/bm/kernels/sm86/ -I$dense/ -I$q35/ -I$sh_/ -I$top/shared/"
obj graph -Werror -f elf64 -DOPS_LANES -DOPS_SLOTS $inc "$ops/graph.asm"
# (OPS_DRAFT: drafting with the model's own layer, runtime/ops/draft.inc; STATE_VRAM: the state block in the
# card's memory, docs/GPU-OPS.md; STATE_HOST=1: in the computer's, to compare; OPS_SLOTS: several requests
# in a pass, runtime/ops/slots.inc; OPS_TEST: a test's, NULL_MODEL)
obj prog -Werror -f elf64 -DOPS_DRAFT -DOPS_SLOTS ${OPS_TEST:-} $([ -n "${STATE_HOST:-}" ] || echo -DSTATE_VRAM) $inc "$ops/prog.asm"
obj tok -f elf64 $inc "$ops/tok.asm"
obj qmd3 -Werror -f elf64 -DOPS_DRAFT -DOPS_SLOTS $inc "$ops/encoders/qmd3.asm"
# (macros first, in a run of its own: assembled from the source at once, the pack takes nasm more than 4 GB of memory)
nasm -E -DOPS_DRAFT $inc -o "$out/ops_pack.i" "$top/gpu/bm/kernels/sm86/ops_pack.asm"
nasm -Werror -f elf64 -o "$out/ops_pack.o" "$out/ops_pack.i"
# (the pack's kernels that are made of upstream's macros)
python3 "$top/scripts/gpu/load_barriers.py" --but k_x_,k_h_,k_g_,k_gm_t "$out/ops_pack.o"
[ -n "$parts" ] || rm "$out/ops_pack.i"
obj programs -Werror -f elf64 -I"$ops/" -I"$ops/families/" "$ops/families/programs.asm"
obj blob_shim -Werror -f elf64 $inc "$top/gpu/bm/blob_shim.asm"
nasm -Werror -f elf64 -DNV_CARD -DOPS_DRAFT -DOPS_KEEP -DOPS_SLOTS $inc -o "$out/linux_main.o" "$top/gpu/bm/linux/main.asm"
model="$out/prog.o $out/graph.o $out/qmd3.o $out/ops_pack.o $out/tok.o $out/programs.o \
	$d/kernels_sm86.o $out/q35_kernels.o $out/ma_kernels.o $out/ma_moe.o $d/gguf_loader.o $d/tokenizer_gguf.o $d/pretok.o $d/math.o"

# 3. the Linux program
nasm -Werror -f elf64 -I"$dense/" -o "$out/arch.o" "$top/gpu/bm/linux/arch.asm"	# which card it is
ld -static -nostdlib -z noexecstack -o "$out/tieops" "$out/linux_main.o" $model \
	"$d/tokenizer.o" "$d/nvrm.o" "$out/arch.o" "$d/syscalls.o"

# 4. the blob: fixed base, relocations kept, packed by upstream's m3_blob.py
ld -static -nostdlib -q -z noexecstack --no-warn-rwx-segments -T "$top/gpu/bm/blob.ld" \
	-o "$out/tops.elf" $model "$out/tokenizer_bm.o" "$out/blob_shim.o"
python3 "$src/00-engine/baremetal/m3/m3_blob.py" "$out/tops.elf" "$out/tops.blob"

# 5. the parts
if [ -n "$parts" ]; then
	for m in "$dense/gguf_loader" "$dense/tokenizer_gguf" "$sh_/pretok" "$sh_/math"; do
		echo "$(basename "$m") -Werror -f elf64 -I$dense/ -I$sh_/ -DQ4K_VEC -DQ4K_COMPACT -DSSE2=0 $m.asm" >> "$parts/sources"
	done
	printf '%s\n' "dense $d/kernels_sm86.o" "q35 $out/q35_kernels.o" "ma $out/ma_kernels.o" "mam $out/ma_moe.o" > "$parts/objects"
	echo "$out/linux_main.o $d/nvrm.o $out/arch.o $d/tokenizer.o $d/syscalls.o" > "$parts/linux"
	echo "ops_probe logits_va vocab temperature gpu_sm_count ops_mode ops_dump_logits tok_im_end ops_ple_base ops_ple_size ops_failed ops_lost ops_pick_n ops_keep ops_draft ops_keep_mb ops_slots ops_steer_set" > "$parts/roots"
	python3 "$top/scripts/gpu/cut.py" parts "$out"
	rm "$out/ops_pack.i"
fi
ls -l "$out/tieops" "$out/tops.blob"
