#!/bin/sh
# test_apart.sh [NAMES] -- exact mode on a GPU pack with files in which no two numbers are the same (tests/exact/models_test.py's
# apart-gpu-*: heads, widths, layers, experts ..), each family's one: a kernel or an argument writer that takes one of them for
# another gives other bytes than the CPU engine.  The launches run on the emulator (scripts/gpu/exact_prompts.sh), no GPU.
# 20 tokens in one chunk, in chunks of 8, and a written token; a file that the pack has no kernels for has to be refused.
#   PACK=sm86 (default), sm120 or gfx11     TWIST=equal, tiny or zero: with equal numbers, numbers near zero, zeros (rare_test.py);
#   several, with blanks: one after the other
#   JOBS=N: so many files at a time (default 2)
# x86-64 Linux with nasm, GNU ld, make, cc, python3 with numpy.  The engines: make inference, make inference MODEL_ARCH=qwen35.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd); cd "$top"
case ${TWIST:-} in *" "*) for t in $TWIST; do TWIST=$t sh "$0" "$@" || exit 1; done; exit ;; esac
pack=${PACK:-sm86}; out=$top/build/gpu/apart-$pack${TWIST:+-$TWIST}; rm -rf "$out"; mkdir -p "$out/lib"
all="qwen3 llama qwen2 granite phi3 granite4h nemotron nemotron-moe gemma4 gemma4-ple gemma4-moe muse gpt-oss inkling qwen35 qwen35-moe qwen3-moe qwen4"
case $pack in          # what each pack starts
sm86) runs=$all ;;
sm120) runs="qwen3 llama qwen2 granite phi3 nemotron nemotron-moe gemma4 gemma4-moe gpt-oss qwen35 qwen35-moe qwen3-moe qwen4" ;;
gfx11) runs="qwen3 qwen35" ;;
*) echo "test_apart: no pack $pack" >&2; exit 2 ;;
esac
export TIE_EXACT=t EMU_LOGITS=${EMU_LOGITS:-192} TIE_MAX_SEQ=128 STEPS_REF= how=--emu
log() { "$@" > "$out/build.log" 2>&1 || { tail -20 "$out/build.log"; exit 1; }; }
if [ $pack = gfx11 ]; then
	how=--cosim; tie=$top/build/gpu/ops_gfx11/tieops
	log sh scripts/gpu/g11run.sh; log sh scripts/gpu/ops_gfx11.sh "$top/build/gpu/g11run/emuamd.o"
else
	tie=$out/tieops-trace; log sh scripts/gpu/ops.sh
	if [ $pack = sm120 ]; then
		log sh scripts/gpu/ops_sm120.sh; export CODE="$top/build/gpu/ops/tieops"
		TRACE_DATA=1 TRACE_SMS=82 log sh scripts/gpu/trace/link120.sh ops "$tie"
	else TRACE_DATA=1 log sh scripts/gpu/trace/link.sh ops "$tie"; fi
fi
seq -s , 40 37 743 > "$out/ids20"
one() {
	n=$1 m=$out/apart-gpu-$1${TWIST:+-$TWIST}.gguf cpu=build/asm-llm steps=1
	case $n in qwen35* | qwen3-moe | qwen4) cpu=$cpu-qwen35 steps= ;; esac
	if [ -n "${TWIST:-}" ]; then python3 tests/exact/rare_test.py --lib-dir "$out/lib" --save "$out" --only "apart-gpu-$n" --twist "$TWIST" --jobs 1
	else python3 tests/exact/models_test.py --lib-dir "$out/lib" --save "$out" --only "apart-gpu-$n"; fi > "$out/$n.log"
	rc=0; ids="$out/ids20 $out/ids20:8"; [ $how = --cosim ] || ids="$ids $out/ids20+1"
	case " $runs " in
	*" $n "*) STEPS_REF=$steps sh scripts/gpu/exact_prompts.sh $how "$tie" "$top/$cpu" "$m" $ids >> "$out/$n.log" 2>&1 || rc=1
		grep -q SAME "$out/$n.log" || rc=1 ;;
	*) ! STEPS_REF=$steps sh scripts/gpu/exact_prompts.sh $how "$tie" "$top/$cpu" "$m" "$out/ids20" >> "$out/$n.log" 2>&1 && grep -q "did not start" "$out/$n.log" || rc=1 ;;
	esac
	if [ $rc = 0 ]; then case " $runs " in *" $n "*) echo "ok    $pack, $n${TWIST:+, $TWIST}: the CPU engine's bytes" ;; *) echo "ok    $pack, $n: refused" ;; esac
	else grep -v SAME "$out/$n.log" | tail -8; echo "FAIL  $pack, $n${TWIST:+, $TWIST}"; echo "$n" >> "$out/failed"; fi
	rm -f "$m" "$m.ple"
}
# (the reference's library is built once, before the jobs share it)
python3 tests/exact/models_test.py --lib-dir "$out/lib" --save "$out" --only apart-gpu-qwen3 > /dev/null
i=0
[ -z "${TWIST:-}" ] || all=$runs             # (what a pack refuses, it refuses by its names and types, whatever the numbers are)
for n in ${*:-$all}; do
	one "$n" < /dev/null &
	i=$((i + 1)); [ $((i % ${JOBS:-2})) != 0 ] || wait
done
wait
[ ! -e "$out/failed" ] || { echo "test_apart: $(wc -l < "$out/failed" | tr -d ' ') wrong"; exit 1; }
