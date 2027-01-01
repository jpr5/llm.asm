#!/bin/sh
# link.sh ENGINE OUT -- an engine linked against the tracing NVRM
# (trace_nvrm.asm, ahead of upstream's nvrm.o with -z muldefs): runs on any
# x86-64 Linux, no GPU, and writes ./trace.bin; compare two with cmp.py.
#   ops      TIE's op runtime (build/gpu/ops: scripts/gpu/ops.sh first);
#            OUT MODEL ids FILE N | OUT MODEL bench PP TG [R]
#   qwen35   upstream's Qwen3.5 engine (build/gpu/src: scripts/gpu/build.sh
#            first); OUT -m MODEL --gpu 0 --input-ids FILE -n N --raw
#   dense    upstream's dense engine (build/gpu/src); OUT -m MODEL --gpu 0
#            --kv-fp16 --bench-pp N --bench-tg N | -p TEXT --raw --tokens
#   ops70    TIE's op runtime on Volta (build/gpu/ops_sm70: scripts/gpu/
#            ops_sm70.sh first), its QMD v02_02 chains; as ops
#   dense70  upstream's Volta dense engine (its objects in ops_sm70.sh's
#            staging tree: make -C .../kernels/sm70/dense first); as dense
#   gpu70    the container's tie-gpu on a V100 (scripts/gpu/vfio.sh nvidia-linux
#            first): the Go server's engine worker, OUT -m MODEL -c CTX -t 1
#            --fast|--exact --worker; its launches' symbols are in
#            build/gpu/ops_sm70/tops.elf
#   gpu120   the same on a Blackwell GPU (build/gpu/bm/nvidia-linux/cut120/tops.elf)
#   gpu90    the same on a Hopper GPU (HOPPER=1 scripts/gpu/vfio.sh nvidia-linux first), with TIE_HOPPER=t
#            (.../cut90/tops.elf). Without HOPPER=1: the program that we ship, which refuses such a GPU
#   gpucc    the same on a GPU in confidential mode, which it refuses
#   gpu86    the same on an A10G or a 4090 (.../cut/tops.elf)
# A trace of a model needs its GGUF only for the shapes and the tokenizer:
# a file of the same header with any tensor bytes traces the same.
# TRACE_DATA=1: the trace also holds the bytes copied to the GPU and the
# CPU-visible allocations at each submit (scripts/gpu/xemu/replay.py).
# CARD=a10g (the default), l4 or l40s, for ops: the card's SMs, and on the last two
# (Ada) the kernels the pack has for those alone.
# TRACE_GUARD=1: each allocation apart from the next, and its exact size in the trace: replay.py ends at a launch that reads or writes beside
# them.  So it is for ops with TRACE_DATA=1, unless TRACE_GUARD=0.
# TRACE_FILLS=1: a copy of one word over and over takes 32 bytes in the trace (scripts/gpu/test_left.py).
# TRACE_FB_MB=N: the GPU has so much memory (gpu86: how many requests at a time fit goes by it).
# TRACE_CHIP=0x193 [TRACE_MIB=16384]: and is that chip (gpu/chips.tsv) with so much memory, not the card that TIE knows by those SMs (runtime/ops/cards.inc)
# TRACE_SMS=58: the GPU has that many SMs (an L4's; 80, the A10G's, without it).  TRACE_ADA=1: and is an Ada one, as an L4 and an L40S are.
# TRACE_TENSORS=1: tensors.bin, where each tensor of the file is and of what type (scripts/gpu/test_launch_types.py)
# IMAGE_BASE=0x40000000: the program at that address, where a python has nothing of its own (tests/exact/gpu/inproc.py)
# NVRM_OBJ=FILE: that object in place of the tracing NVRM (scripts/gpu/hopper_card.py)
# FAMILY_OBJ=FILE: gpu90 with that gpu/bm/linux/family.asm (scripts/gpu/test_hopper.sh)
set -eu
case ${CARD:-a10g} in a10g) sms=80 ada= ;; l4) sms=58 ada=1 ;; l40s) sms=142 ada=1 ;; *) echo "link.sh: CARD is a10g, l4 or l40s" >&2; exit 2 ;; esac
top=$(cd "$(dirname "$0")/../../.." && pwd)
[ $# -eq 2 ] || { echo "usage: link.sh ops|ops70|qwen35|dense|dense70|gpu70|gpu120|gpu90|gpu86 OUT" >&2; exit 2; }
LD=${LD:-ld}
case $1${TRACE_DATA:+data}${TRACE_TENSORS:+tensors} in opsdata) : "${TRACE_GUARD:=1}" ;; esac; [ "${TRACE_GUARD:-}" != 0 ] || TRACE_GUARD=
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
v02=; case $1 in ops70) v02=-DQMD_V02 ;; dense70 | gpu70) v02="-DQMD_V02 -DNO_SM_COUNT" ;; gpu120) v02=-DSASS_SM120 ;; gpu90) v02="-DSASS_SM120 -DSASS_SM90" ;; esac
case $1 in gpu*) v02="$v02 -DTRACE_WORKER" ;; ops) v02=-DTRACE_MINE ;; esac
nasm -f elf64 ${TRACE_DATA:+-DTRACE_DATA} ${TRACE_SHORT:+-DTRACE_SHORT} ${TRACE_GUARD:+-DTRACE_GUARD} ${TRACE_FILLS:+-DTRACE_FILLS} ${TRACE_TENSORS:+-DTRACE_TENSORS} ${TRACE_FB_MB:+-DTRACE_FB_MB=$TRACE_FB_MB} ${TRACE_FB_STEP:+-DTRACE_FB_STEP=$TRACE_FB_STEP} ${TRACE_DEAD:+-DTRACE_DEAD=$TRACE_DEAD} ${TRACE_ADA:+-DTRACE_ADA} ${TRACE_CHIP:+-DTRACE_CHIP=$TRACE_CHIP} ${TRACE_MIB:+-DTRACE_MIB=$TRACE_MIB} -I"$top/gpu/bm/" -DTRACE_SMS=${TRACE_SMS:-$sms} $v02 "$top/scripts/gpu/trace/trace_nvrm.asm" -o "$tmp/trace_nvrm.o"
[ -z "${NVRM_OBJ:-}" ] || cp "$NVRM_OBJ" "$tmp/trace_nvrm.o"
L="$LD -static -nostdlib -z noexecstack -z muldefs ${IMAGE_BASE:+-Ttext-segment=$IMAGE_BASE} -o $2 $tmp/trace_nvrm.o"
# (nothing, or the driver code of a tie-gpu built with HOPPER=1)
v90=$top/build/gpu/bm/nvidia-linux/nvrm_v90.o; [ -f "$v90" ] || v90=
case $1 in
ops)
	o=$top/build/gpu/ops; d=$top/build/gpu/ops-src/00-engine/kernels/sm86/dense/build
	$L $o/linux_main.o $o/prog.o $o/graph.o $o/qmd3.o $o/ops_pack.o $o/tok.o $o/programs.o \
		$d/kernels_sm86.o $o/q35_kernels.o $o/ma_kernels.o $o/ma_moe.o $d/gguf_loader.o $d/tokenizer_gguf.o $d/pretok.o \
		$d/math.o $d/tokenizer.o $d/nvrm.o $d/syscalls.o ;;
ops70)
	o=$top/build/gpu/ops_sm70; v=$top/build/gpu/ops_sm70-src/00-engine/kernels/sm70/dense/build
	d=$top/build/gpu/ops_sm70-src/00-engine/kernels/sm86/dense/build
	$L $o/linux_main.o $o/prog.o $o/graph.o $o/qmd3.o $o/ops_pack.o $o/tok.o $o/programs.o \
		$v/kernels_sm70.o $d/gguf_loader.o $d/tokenizer_gguf.o $d/pretok.o $d/math.o \
		$d/tokenizer.o $v/nvrm.o $d/syscalls.o ;;
qwen35)
	q=${QWEN35_OBJ:-$top/build/gpu/src/00-engine/kernels/sm86/qwen35-moe/build}
	$L $q/main.o $q/kernels.o $q/math.o $q/syscalls.o $q/tokenizer.o $q/pretok.o $q/nvrm.o ;;
dense)
	d=$top/build/gpu/src/00-engine/kernels/sm86/dense/build
	$L $d/main.o $d/gpu_model.o $d/kernels_sm86.o $d/gguf_loader.o $d/tokenizer_gguf.o \
		$d/tokenizer.o $d/pretok.o $d/math.o $d/sampling.o $d/nvrm.o $d/syscalls.o ;;
dense70)
	v=$top/build/gpu/ops_sm70-src/00-engine/kernels/sm70/dense/build
	$L $v/main.o $v/gpu_model.o $v/kernels_sm70.o $v/gguf_loader.o $v/tokenizer_gguf.o \
		$v/tokenizer.o $v/pretok.o $v/math.o $v/sampling.o $v/nvrm.o $v/syscalls.o ;;
gpu70)
	g=$top/build/gpu/vfio/nvidia-linux; b=$top/build/gpu/bm/nvidia-linux
	objcopy --prefix-symbols=v70_ "$tmp/trace_nvrm.o"
	nasm -f elf64 "$top/scripts/gpu/trace/no_usermode.asm" -o "$tmp/no_usermode.o"
	$L $tmp/no_usermode.o $g/plat.o $g/worker.o $b/engine.o $b/front_*.o $b/math.o $b/jgram.o $b/guess.o $b/family.o \
		$b/nvrm_v70.o $b/nvrm_v120.o $v90 $b/arch.o $top/build/gpu/ops-src/00-engine/kernels/sm86/dense/build/nvrm.o ;;
gpu120)
	g=$top/build/gpu/vfio/nvidia-linux; b=$top/build/gpu/bm/nvidia-linux
	objcopy --prefix-symbols=v120_ "$tmp/trace_nvrm.o"
	nasm -f elf64 -DNEWER "$top/scripts/gpu/trace/no_usermode.asm" -o "$tmp/no_usermode.o"
	$L $tmp/no_usermode.o $g/plat.o $g/worker.o $b/engine.o $b/front_*.o $b/math.o $b/jgram.o $b/guess.o $b/family.o \
		$b/nvrm_v120.o $b/nvrm_v70.o $v90 $b/arch.o $top/build/gpu/ops-src/00-engine/kernels/sm86/dense/build/nvrm.o ;;
gpu86)
	g=$top/build/gpu/vfio/nvidia-linux; b=$top/build/gpu/bm/nvidia-linux
	$L $g/plat.o $g/worker.o $b/engine.o $b/front_*.o $b/math.o $b/jgram.o $b/guess.o ${FAMILY_OBJ:-$b/family.o} \
		$top/build/gpu/ops-src/00-engine/kernels/sm86/dense/build/nvrm.o $b/nvrm_v70.o $b/nvrm_v120.o $v90 $b/arch.o ;;
gpucc)	# (it launches nothing: nothing to trace)
	g=$top/build/gpu/vfio/nvidia-linux; b=$top/build/gpu/bm/nvidia-linux
	nasm -f elf64 -DIN_CC "$top/scripts/gpu/trace/no_usermode.asm" -o "$tmp/no_usermode.o"
	$LD -static -nostdlib -z noexecstack -z muldefs -o "$2" $tmp/no_usermode.o $g/plat.o $g/worker.o $b/engine.o $b/front_*.o $b/math.o $b/jgram.o $b/guess.o $b/family.o \
		$b/nvrm_v120.o $b/nvrm_v70.o $v90 $b/arch.o $top/build/gpu/ops-src/00-engine/kernels/sm86/dense/build/nvrm.o ;;
gpu90)
	g=$top/build/gpu/vfio/nvidia-linux; b=$top/build/gpu/bm/nvidia-linux
	if [ -z "$v90" ]; then	# (it launches nothing: nothing to trace)
		nasm -f elf64 -DNEWER -DHOPPER -DNO_SM90 "$top/scripts/gpu/trace/no_usermode.asm" -o "$tmp/no_usermode.o"
		$LD -static -nostdlib -z noexecstack -z muldefs -o "$2" $tmp/no_usermode.o $g/plat.o $g/worker.o $b/engine.o $b/front_*.o $b/math.o $b/jgram.o $b/guess.o $b/family.o \
			$b/nvrm_v120.o $b/nvrm_v70.o $b/arch.o $top/build/gpu/ops-src/00-engine/kernels/sm86/dense/build/nvrm.o
		echo "trace: $2 (gpu90, without kernels for it)"
		exit 0
	fi
	objcopy --prefix-symbols=v90_ "$tmp/trace_nvrm.o"
	nasm -f elf64 -DNEWER -DHOPPER "$top/scripts/gpu/trace/no_usermode.asm" -o "$tmp/no_usermode.o"
	$L $tmp/no_usermode.o $g/plat.o $g/worker.o $b/engine.o $b/front_*.o $b/math.o $b/jgram.o $b/guess.o ${FAMILY_OBJ:-$b/family.o} \
		$v90 $b/nvrm_v120.o $b/nvrm_v70.o $b/arch.o $top/build/gpu/ops-src/00-engine/kernels/sm86/dense/build/nvrm.o ;;
*) echo "link.sh: no engine $1 (ops, ops70, qwen35, dense, dense70, gpu70, gpu120, gpu90, gpucc, gpu86)" >&2; exit 2 ;;
esac
case $1$ada in
ops1) python3 "$top/scripts/gpu/trace/as_ada.py" "$2" "$2" ;;
*1) echo "link.sh: CARD=$CARD is for ops" >&2; exit 2 ;;
esac
echo "trace: $2 ($1${ada:+, as on an $CARD})"
