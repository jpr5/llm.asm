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
# tree beside gpu/upstream/shared, as bm.sh does, unmodified.
# Needs nasm, GNU ld / objcopy, python3, make.
# nvrm.asm's doorbell and the Qwen3.5 attention's KV head are changed in the
# staging tree (scripts/gpu/nvrm_sm120.py, scripts/gpu/kv_group.py), and the prompt GEMMs over a mixture's
# experts have the next rows come into the L2 cache (scripts/gpu/moe_ahead.py).
# SM120_ISA=sm90 (scripts/gpu/ops_sm90.sh): the same for Hopper, in build/gpu/ops_sm90: Blackwell's sources with Hopper's
# forms (sass_sm90.py), driver classes (nvrm_sm90.py) and launch descriptor (encoders/qmd_v4_table.inc)
# NVRM120_DOORBELL=read or bar0: its other forms, for a test on a card; PACK_DEFS=-DAH120_OFF: without those rows
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
MODULES_OF=gpu; . "$top/scripts/modules.sh"
isa=${SM120_ISA:-sm120}
case $isa in
sm120) def=-DSASS_SM120 q35def=$def ;;
sm90)  def="-DSASS_SM120 -DSASS_SM90" q35def="$def -DNO_D6_L2_PIN" ;;
*) echo "ops_sm120.sh: SM120_ISA is sm120 or sm90" >&2; exit 2 ;;
esac
out=$top/build/gpu/ops_$isa
src=$top/build/gpu/ops_$isa-src
rm -rf "$src" "$out"
mkdir -p "$src" "$out"
parts=	# OPS_PARTS=1: as in ops.sh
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
python3 "$top/scripts/gpu/nvrm_sm120.py" "$dense/nvrm.asm" "${NVRM120_DOORBELL:-bar1}"
if [ "$isa" = sm90 ]; then
	python3 "$top/scripts/gpu/nvrm_sm90.py" "$dense/nvrm.asm"
	python3 "$top/scripts/gpu/sass_sm90.py" "$dense" "$q35"
fi
python3 "$top/scripts/gpu/wait_ends.py" "$dense/nvrm.asm"
make -s -C "$dense" SASS_DEFINES="$def" build/kernels_sm86.o build/gguf_loader.o build/tokenizer_gguf.o \
	build/nvrm.o build/syscalls.o build/pretok.o build/math.o build/tokenizer.o
sh "$top/scripts/gpu/own_syscalls.sh" "$dense/build"
python3 "$top/scripts/gpu/route_ids.py" "$src/00-engine"
python3 "$top/scripts/gpu/kv_group.py" "$q35"
python3 "$top/scripts/gpu/moe_ahead.py" "$q35"
make -s -C "$q35" SASS_DEFINES="$q35def -DWY_MASK_TAIL" build/kernels.o	# (WY_MASK_TAIL: the delta rule for chunks of any length)
python3 "$top/scripts/gpu/kq_macros.py" "$dense" "$out/kq_macros.inc"
ma=$src/00-engine/kernels/sm86/multi-arch
make -s -C "$ma" SASS_DEFINES="$def" build/kernels_sm86.o build/kernels_moe.o
python3 "$top/scripts/gpu/early_reads.py" --isa sm120 "$dense/build/kernels_sm86.o" "$q35/build/kernels.o"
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
lanes="-DOPS_LANES -DLANES_BW -DOPS_SLOTS -DOPS_MTP"; [ "$isa" != sm90 ] || lanes=
# (OPS_LANES, LANES_BW: a written token's branches side by side; OPS_SLOTS: several requests at a time; OPS_MTP: drafting with the
# model's own layer, docs/GPU-OPS.md)
obj graph -Werror -f elf64 $lanes $inc "$ops/graph.asm"
# (OPS_READ8: read120_rows.inc's modes and buffers; OPS_BIG: prompts in chunks of up to 2,048 tokens, prog.asm rows_max; STATE_VRAM: the state block in the card's memory, docs/GPU-OPS.md; STATE_HOST=1: in the computer's, to compare)
# (DRAFT_ROWS=N: a test's, always so many tokens a pass)
obj prog -Werror -f elf64 $lanes ${DRAFT_ROWS:+-DDRAFT_ROWS=$DRAFT_ROWS} -DOPS_BIG -DOPS_KEEP -DOPS_READ8 $([ -n "${STATE_HOST:-}" ] || echo -DSTATE_VRAM) $inc "$ops/prog.asm"
obj tok -f elf64 $inc "$ops/tok.asm"
obj qmd3 -Werror -f elf64 $def $lanes $inc -I"$ops/encoders/" "$ops/encoders/qmd3.asm"
# (macros first, in a run of its own: assembled from the source at once, the pack takes nasm more than 4 GB of memory)
nasm -E $def -DOPS_KEEP $lanes ${PACK_DEFS:-} $inc -o "$out/ops_pack.i" "$top/gpu/bm/kernels/sm86/ops_pack.asm"
nasm -Werror -f elf64 -o "$out/ops_pack.o" "$out/ops_pack.i"
[ -n "$parts" ] || rm "$out/ops_pack.i"
obj sm120_absent -Werror -f elf64 "$top/gpu/bm/kernels/sm86/sm120_absent.asm"
obj programs -Werror -f elf64 -I"$ops/" -I"$ops/families/" "$ops/families/programs.asm"
obj blob_shim -Werror -f elf64 $inc "$top/gpu/bm/blob_shim.asm"
nasm -Werror -f elf64 -DNV_CARD $def -DCC_HOST -DOPS_KEEP $lanes $inc -o "$out/linux_main.o" "$top/gpu/bm/linux/main.asm"
nasm -Werror -f elf64 -o "$out/cc_client.o" "$top/gpu/bm/cc/client.asm"	# a card in confidential mode
model="$out/prog.o $out/graph.o $out/qmd3.o $out/ops_pack.o $out/sm120_absent.o $out/tok.o $out/programs.o \
	$d/kernels_sm86.o $out/q35_kernels.o $out/ma_kernels.o $out/ma_moe.o $d/gguf_loader.o $d/tokenizer_gguf.o $d/pretok.o $d/math.o"

# 3. the Linux program
nasm -Werror -f elf64 -I"$dense/" -o "$out/arch.o" "$top/gpu/bm/linux/arch.asm"	# which card it is
ld -static -nostdlib -z noexecstack -o "$out/tieops" "$out/linux_main.o" "$out/cc_client.o" $model \
	"$d/tokenizer.o" "$d/nvrm.o" "$out/arch.o" "$d/syscalls.o"

# 4. the blob: fixed base, relocations kept, packed by upstream's m3_blob.py
ld -static -nostdlib -q -z noexecstack --no-warn-rwx-segments -T "$top/gpu/bm/blob.ld" \
	-o "$out/tops.elf" $model "$out/tokenizer_bm.o" "$out/blob_shim.o"
python3 "$src/00-engine/baremetal/m3/m3_blob.py" "$out/tops.elf" "$out/tops.blob"

# 5. the parts
if [ -n "$parts" ]; then
	for m in "$dense/gguf_loader" "$dense/tokenizer_gguf" "$sh_/pretok" "$sh_/math"; do
		echo "$(basename "$m") -Werror -f elf64 -I$dense/ -I$sh_/ $def -DSSE2=0 $m.asm" >> "$parts/sources"
	done
	printf '%s\n' "dense $d/kernels_sm86.o" "q35 $out/q35_kernels.o" "ma $out/ma_kernels.o" "mam $out/ma_moe.o" > "$parts/objects"
	echo "$out/linux_main.o $out/cc_client.o $d/nvrm.o $out/arch.o $d/tokenizer.o $d/syscalls.o" > "$parts/linux"
	echo "ops_probe logits_va vocab temperature gpu_sm_count ops_mode ops_dump_logits tok_im_end ops_ple_base ops_ple_size ops_failed ops_lost ops_pick_n ops_keep ops_draft ops_keep_mb ops_slots ops_steer_set g_fam_send g_fam_back g_fam_arm g_fam_turn" > "$parts/roots"
	python3 "$top/scripts/gpu/cut.py" parts "$out"
	rm "$out/ops_pack.i"
fi
ls -l "$out/tieops" "$out/tops.blob"
