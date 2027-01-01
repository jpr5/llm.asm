#!/bin/sh
# link.sh ENGINE OUT -- an engine linked against the tracing NVRM
# (trace_nvrm.asm, ahead of upstream's nvrm.o with -z muldefs): runs on any
# x86-64 Linux, no GPU, and writes ./trace.bin; compare two with cmp.py.
#   ops      TIE's op runtime (build/gpu/ops: scripts/gpu/ops.sh first);
#            OUT MODEL ids FILE N | OUT MODEL bench PP TG [R]
#   ops90    the same for a Hopper GPU (build/gpu/ops_sm90: scripts/gpu/ops_sm90.sh first)
#   qwen35   upstream's Qwen3.5 engine (build/gpu/src: scripts/gpu/build.sh
#            first); OUT -m MODEL --gpu 0 --input-ids FILE -n N --raw
#   dense    upstream's dense engine (build/gpu/src); OUT -m MODEL --gpu 0
#            --kv-fp16 --bench-pp N --bench-tg N | -p TEXT --raw --tokens
#   ops70    TIE's op runtime on Volta (build/gpu/ops_sm70: scripts/gpu/
#            ops_sm70.sh first), its QMD v02_02 chains; as ops
#   dense70  upstream's Volta dense engine (its objects in ops_sm70.sh's
#            staging tree: make -C .../kernels/sm70/dense first); as dense
# A trace of a model needs its GGUF only for the shapes and the tokenizer:
# a file of the same header with any tensor bytes traces the same.
# TRACE_DATA=1: the trace also holds the bytes copied to the GPU and the
# CPU-visible allocations at each submit (scripts/gpu/xemu/replay.py).
# TRACE_SMS=48: the GPU has that many SMs (a DGX Spark's, whose kernels the pack then takes)
# TRACE_CC=1: the engine takes the GPU for one in confidential mode
# TRACE_SHADOW=1, with TRACE_DATA=1: and each launch's descriptor as the GPU gets it (tests/exact/gpu/test_sm90.py)
# TRACE_GUARD=1 (ops with TRACE_DATA=1: always, unless TRACE_GUARD=0), TRACE_FILLS=1, IMAGE_BASE: as link.sh's
# TRACE_TENSORS=1: tensors.bin, where each tensor of the file is and of what type (scripts/gpu/test_launch_types.py)
# NVRM_OBJ=FILE: that object in place of the tracing NVRM (scripts/gpu/hopper_card.py)
set -eu
top=$(cd "$(dirname "$0")/../../.." && pwd)
[ $# -eq 2 ] || { echo "usage: link120.sh ops|ops90|ops70|qwen35|dense|dense70 OUT" >&2; exit 2; }
LD=${LD:-ld}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
v02=; case $1 in ops70) v02=-DQMD_V02 ;; dense70) v02="-DQMD_V02 -DNO_SM_COUNT" ;; ops90) v02=-DSASS_SM90 ;; ops) v02=-DTRACE_MINE ;; esac
case $1${TRACE_DATA:+data}${TRACE_TENSORS:+tensors}${NVRM_OBJ:+other} in opsdata | ops90data) : "${TRACE_GUARD:=1}" ;; esac; [ "${TRACE_GUARD:-}" != 0 ] || TRACE_GUARD=
nasm -f elf64 -DSASS_SM120 ${TRACE_DATA:+-DTRACE_DATA} ${TRACE_GUARD:+-DTRACE_GUARD} ${TRACE_FILLS:+-DTRACE_FILLS} ${TRACE_TENSORS:+-DTRACE_TENSORS} ${TRACE_SMS:+-DTRACE_SMS=$TRACE_SMS} ${TRACE_SHADOW:+-DTRACE_SHADOW} ${TRACE_CC:+-DTRACE_CC} ${TRACE_CHIP:+-DTRACE_CHIP=$TRACE_CHIP} ${TRACE_MIB:+-DTRACE_MIB=$TRACE_MIB} -I"$top/gpu/bm/" $v02 "$top/scripts/gpu/trace/trace_nvrm.asm" -o "$tmp/trace_nvrm.o"
[ -z "${NVRM_OBJ:-}" ] || cp "$NVRM_OBJ" "$tmp/trace_nvrm.o"
L="$LD -static -nostdlib -z noexecstack -z muldefs ${IMAGE_BASE:+-Ttext-segment=$IMAGE_BASE} -o $2 $tmp/trace_nvrm.o"
case $1 in
ops | ops90)
	isa=sm120; [ $1 = ops ] || isa=sm90
	o=$top/build/gpu/ops_$isa; d=$top/build/gpu/ops_$isa-src/00-engine/kernels/sm86/dense/build
	$L $o/linux_main.o $o/cc_client.o $o/prog.o $o/graph.o $o/qmd3.o $o/ops_pack.o $o/sm120_absent.o $o/tok.o $o/programs.o \
		$d/kernels_sm86.o $o/q35_kernels.o $o/ma_kernels.o $o/ma_moe.o $d/gguf_loader.o $d/tokenizer_gguf.o $d/pretok.o \
		$d/math.o $d/tokenizer.o $d/nvrm.o $d/syscalls.o ;;
ops70)
	o=$top/build/gpu/ops_sm70; v=$top/build/gpu/ops_sm70-src/00-engine/kernels/sm70/dense/build
	d=$top/build/gpu/ops_sm70-src/00-engine/kernels/sm86/dense/build
	$L $o/linux_main.o $o/prog.o $o/graph.o $o/qmd3.o $o/ops_pack.o $o/sm120_absent.o $o/tok.o $o/programs.o \
		$v/kernels_sm70.o $d/gguf_loader.o $d/tokenizer_gguf.o $d/pretok.o $d/math.o \
		$d/tokenizer.o $v/nvrm.o $d/syscalls.o ;;
qwen35)
	q=$top/build/gpu/src/00-engine/kernels/sm86/qwen35-moe/build
	$L $q/main.o $q/kernels.o $q/math.o $q/syscalls.o $q/tokenizer.o $q/pretok.o $q/nvrm.o ;;
dense)
	d=$top/build/gpu/src/00-engine/kernels/sm86/dense/build
	$L $d/main.o $d/gpu_model.o $d/kernels_sm86.o $d/gguf_loader.o $d/tokenizer_gguf.o \
		$d/tokenizer.o $d/pretok.o $d/math.o $d/sampling.o $d/nvrm.o $d/syscalls.o ;;
dense70)
	v=$top/build/gpu/ops_sm70-src/00-engine/kernels/sm70/dense/build
	$L $v/main.o $v/gpu_model.o $v/kernels_sm70.o $v/gguf_loader.o $v/tokenizer_gguf.o \
		$v/tokenizer.o $v/pretok.o $v/math.o $v/sampling.o $v/nvrm.o $v/syscalls.o ;;
*) echo "link.sh: no engine $1 (ops, ops90, ops70, qwen35, dense, dense70)" >&2; exit 2 ;;
esac
echo "trace: $2 ($1)"
