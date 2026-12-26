#!/bin/sh
# test_prefix.sh [quick] -- a prompt that begins like the last one is read from where they part (gpu/bm/runtime/ops/prefix.inc),
# without a GPU: tieops against the tracing NVRM, its launches on the SASS emulator.  The logits are the bytes of a fresh start,
# in exact and in fast mode, for each family with plain attention, and rings (Muse, Gemma) within their room; families with
# another state start afresh.  And four tieops, each with one of the rules left out, are found out.  quick: Qwen3's file alone.
# scripts/gpu/test_prefix.py has the rest.  x86-64 Linux; needs nasm, GNU ld, python3 with numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/prefix; mkdir -p "$out"
gg=${GGUF_DIR:-$top/build/gguf}
[ -f "$gg/synth-g4-mix.gguf" ] || python3 "$top/aarch64/tests/gen_gguf.py" --out "$gg" > "$out/gguf.log"
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
# (the planted ones: prog.asm again, linked in the other's place, which then comes back)
o=$top/build/gpu/ops; s=$top/build/gpu/ops-src; k=$s/00-engine/kernels/sm86
mv "$o/prog.o" "$out/prog-kept.o"
trap 'mv "$out/prog-kept.o" "$o/prog.o"' EXIT
for p in 1 2 3 4; do
	nasm -Werror -f elf64 -DOPS_DRAFT -DSTATE_VRAM -DPFX_PLANT=$p -I"$o/" -I"$top/gpu/bm/runtime/ops/" -I"$top/gpu/bm/kernels/sm86/" \
		-I"$k/dense/" -I"$k/qwen35-moe/" -I"$s/shared/" -o "$o/prog.o" "$top/gpu/bm/runtime/ops/prog.asm"
	TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/plant$p" > /dev/null
done
rc=0
t() { m=$1; shift; f=$out/$m.gguf; [ $m != synth-g4-mix ] || f=$gg/$m.gguf
	[ -f "$f" ] || python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only $m.gguf > /dev/null
	echo "$m"; python3 "$top/scripts/gpu/test_prefix.py" "$out/tieops-trace" "$f" "$@" || rc=1; }
# parts in the middle of a chunk; at a chunk's end; at once; shorter, one token left; the same; goes on behind the answer; three
t synth-g4-mix "@16:40+2,21/45+2" "@16:40+1,32/45+1" "40+1,0/20+1" "40+2,12/13+2" "40+1,40/40+2" "@16:40+3,42/50+2" "30+2,20/33+2,25/31+2" \
	--plant "$out/plant1" "@16:40+3,42/50+2" --plant "$out/plant2" "@16:40+1,21/45+1"
t synth-g4-mix --fast "@16:40+2,21/45+2" "@64:150+1,140/170+2" "40+1,40/45+1"
t synth-g4-mix --damaged
python3 "$top/scripts/gpu/test_prefix.py" "$out/plant4" "$gg/synth-g4-mix.gguf" --plant "$out/plant4" - --damaged || rc=1
[ "${1:-}" != quick ] || exit $rc
# a window of 6 in a ring of 16: 11 positions can be gone back
t synth-mu-g16 "=20:@8:30+2,20/34+2" "=0:@8:30+2,19/34+2" --plant "$out/plant3" "@8:30+2,14/20+2"
EXACT=t; export EXACT
t synth-gm-g16 "=20:@8:30+2,20/34+2" "=0:@8:30+2,19/34+2"
unset EXACT
t synth-mu-g16 --fast "=16:@8:24+2,21/34+2"
t synth-gptoss "@16:30+3,21/36+2"
t synth-gptoss --fast "@16:40+2,37/45+2"
for m in synth-ll-g4 synth-q2-g4 synth-gr-g4 synth-phi3-g4 synth-q3moe-g4; do t $m "@16:30+2,21/33+1"; done
for m in synth-q35-g4 synth-nm-g4; do t $m --not-kept "14+1,9/12+1"; done
[ $rc = 0 ] && echo "test_prefix: ok" || echo "test_prefix: FAILED"
exit $rc
