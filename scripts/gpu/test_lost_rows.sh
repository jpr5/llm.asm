#!/bin/sh
# test_lost_rows.sh [MODEL ..] -- a prompt's row that isn't finite is found in every family (tests/exact/gpu/test_lost_rows.py): the op runtime for
# an L40S on the tracing driver, its launches on the SASS emulator.  PACK=sm120: for an RTX PRO 4500, sm90: for an H100, sm70: for a V100.  No GPU.  x86-64 Linux; needs nasm, GNU ld, python3 with numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
out=build/gpu/lost-rows; mkdir -p "$out"
sh scripts/gpu/ops.sh > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
if [ "${PACK:-}" = sm120 ]; then		# the Blackwell build's launches, on the kernels' sm_86 form
	sh scripts/gpu/ops_sm120.sh > "$out/ops120.log" 2>&1 || { tail -20 "$out/ops120.log"; exit 1; }
	TRACE_DATA=1 TRACE_SMS=82 sh scripts/gpu/trace/link120.sh ops "$out/tieops" > /dev/null
	export CODE="$top/build/gpu/ops/tieops" SPREADS=synth-gptoss
	TRACE_DATA=1 TRACE_SMS=188 sh scripts/gpu/trace/link120.sh ops "$out/pro6000" > /dev/null
	export CARDS="$out/tieops=1 $out/pro6000=1"		# (each card as its line in runtime/ops/look_cards.inc says)
	[ $# -gt 0 ] || set -- synth-ll-g4 synth-q35-g4 synth-q3moe-g4 synth-q35moe-g4 synth-gm-g16 synth-gptoss synth-nm-g4 synth-nl-g4 qwen4-ud
elif [ "${PACK:-}" = sm90 ]; then		# Hopper's build, launches and kernels both
	sh scripts/gpu/ops_sm90.sh > "$out/ops90.log" 2>&1 || { tail -20 "$out/ops90.log"; exit 1; }
	TRACE_DATA=1 TRACE_SMS=132 sh scripts/gpu/trace/link120.sh ops90 "$out/tieops" > /dev/null
	export XEMU_ARCH=sm90 XEMU_SCHED=sm120 CARDS="$out/tieops=0"
	[ $# -gt 0 ] || set -- synth-ll-g4 synth-q35-g4
elif [ "${PACK:-}" = sm70 ]; then		# Volta's, which takes Qwen3's files alone
	sh scripts/gpu/ops_sm70.sh > "$out/ops70.log" 2>&1 || { tail -20 "$out/ops70.log"; exit 1; }
	TRACE_DATA=1 sh scripts/gpu/trace/link.sh ops70 "$out/tieops" > /dev/null
	export XEMU_ARCH=sm70
	python3 aarch64/tests/gen_gguf.py --out "$out/gguf" > /dev/null
	[ $# -gt 0 ] || set -- synth-g4-turns synth-g4-mix
else
	CARD=l40s TRACE_DATA=1 sh scripts/gpu/trace/link.sh ops "$out/tieops" > /dev/null
	export CARDS="$out/tieops=1"
fi
python3 tests/exact/gpu/test_lost_rows.py "$out/tieops" "$out/gguf" "$@"
