#!/bin/sh
# test_prefix.sh [quick | amd] -- a prompt that begins like the last one is read from where they part (gpu/bm/runtime/ops/prefix.inc),
# without a GPU: tieops against the tracing NVRM, its launches on the SASS emulator.  The logits are the bytes of a fresh start,
# in fast mode that or one's with its chunks cut there, for each family with plain attention, and rings (Muse, Gemma) within their room; families with
# another state go on from a copy of it.  A prompt whose owner is another one, or that has none, starts afresh.  And twelve tieops, each with one of the rules left out, are found out.  quick: Qwen3's file alone.
# amd: the Radeon PRO V710's kernels alone, on the wave32 emulator (the run without a word has them too).
# PAR=N: N tests at once.
# scripts/gpu/test_prefix.py has the rest.  x86-64 Linux; needs nasm, GNU ld, python3 with numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/prefix; mkdir -p "$out"
gg=${GGUF_DIR:-$top/build/gguf}
[ -f "$gg/synth-g4-mix.gguf" ] || python3 "$top/aarch64/tests/gen_gguf.py" --out "$gg" > "$out/gguf.log"
rc=0 T=
mkdir -p "$out/lib" "$out/said"; rm -f "$out"/said/*
# t MODEL ARGUMENTS OF test_prefix.py; PAR=N: N of them at once
n=0 par=${PAR:-1}
t() { m=$1; shift; f=$out/$m.gguf; [ $m != synth-g4-mix ] || f=$gg/$m.gguf; p=${T:-$out/tieops-trace}; n=$((n + 1)); s=$out/said/$(printf %02d $n)
	( { echo "$m"; python3 "$top/scripts/gpu/test_prefix.py" "$p" "$f" "$@" || touch "$s.bad"; } > "$s" 2>&1; cat "$s" ) &
	[ $((n % par)) != 0 ] || wait; }
over() { wait; [ -z "$(ls "$out"/said/*.bad 2> /dev/null)" ] || rc=1; [ $rc = 0 ] && echo "test_prefix.sh: ok" || echo "test_prefix.sh: FAILED"; exit $rc; }
# AMD: parts in the middle of a chunk, in steps, in fast mode; whose; and two with a rule left out
amd() {
	a=$top/build/gpu/ops_gfx11; e=$top/build/gpu/g11run/emuamd.o; q=$top/build/gpu/ops_gfx11-src; d=$q/00-engine/kernels/sm86
	{ sh "$top/scripts/gpu/g11run.sh" && sh "$top/scripts/gpu/ops_gfx11.sh" "$e"; } > "$out/ops-amd.log" 2>&1 || { tail -20 "$out/ops-amd.log"; exit 1; }
	for p in 2 5; do
		nasm -Werror -f elf64 -DAMD_OPS -DOPS_MTP -DPFX_PLANT=$p -I"$top/gpu/bm/runtime/ops/" -I"$top/gpu/bm/kernels/gfx11/" -I"$d/dense/" -I"$d/qwen35-moe/" -I"$q/shared/" -I"$top/shared/" \
			-o "$out/prog-amd$p.o" "$top/gpu/bm/runtime/ops/prog.asm"
		# shellcheck disable=SC2046
		ld -static -nostdlib -z noexecstack -o "$out/amd-plant$p" $(sed "s|$a/prog.o|$out/prog-amd$p.o|" "$a/tieops.o-list") "$e"
	done
	T=$a/tieops
	t synth-g4-mix --amd "@16:40+2,21/45+2" --plant "$out/amd-plant2" "@16:40+1,21/45+1"
	t synth-g4-mix --amd "%8:@16:40+1,21/45+2" "40+1,40/40+2"
	t synth-g4-mix --amd --fast "@16:40+2,21/45+2"
	t synth-g4-mix --amd "a.30+1,b.20/33+1" "a.30+1,-.20/33+1" --plant "$out/amd-plant5" "a.30+1,b.20/33+1"
	T=
}
if [ "${1:-}" = amd ]; then amd; over; fi
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
# (the planted ones: prog.asm again, linked in the other's place, which then comes back)
o=$top/build/gpu/ops; s=$top/build/gpu/ops-src; k=$s/00-engine/kernels/sm86
mv "$o/prog.o" "$out/prog-kept.o"
trap 'mv "$out/prog-kept.o" "$o/prog.o"' EXIT
for p in 1 2 3 4 5 6 8 9 11 12 13 14 15; do
	nasm -Werror -f elf64 -DOPS_DRAFT -DOPS_SLOTS -DSTATE_VRAM -DPFX_PLANT=$p -I"$o/" -I"$top/gpu/bm/runtime/ops/" -I"$top/gpu/bm/kernels/sm86/" \
		-I"$k/dense/" -I"$k/qwen35-moe/" -I"$s/shared/" -I"$top/shared/" -o "$o/prog.o" "$top/gpu/bm/runtime/ops/prog.asm"
	TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/plant$p" > /dev/null
done
if [ "${1:-}" != quick ]; then	# (all before the first one starts)
	for m in synth-mu-g16 synth-gm-g16 synth-gptoss synth-ll-g4 synth-q2-g4 synth-gr-g4 synth-phi3-g4 synth-phi3-o24 synth-q3moe-g4 synth-q35-g4 synth-nm-g4 synth-q35moe-g4 synth-nl-g4; do
		[ -f "$out/$m.gguf" ] || python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$out" --only $m.gguf > /dev/null
	done
	[ -f "$out/qwen4-ud.gguf" ] || python3 "$top/tests/exact/models_test.py" --lib-dir "$out/lib" --save "$out" --only qwen4-ud > /dev/null
fi
# parts in the middle of a chunk; at a chunk's end; at once; shorter, one token left; the same; goes on behind the answer; three
t synth-g4-mix "@16:40+2,21/45+2" "@16:40+1,32/45+1" "40+1,0/20+1" "40+2,12/13+2" "40+1,40/40+2" "@16:40+3,42/50+2" "30+2,20/33+2,25/31+2" \
	--plant "$out/plant1" "@16:40+3,42/50+2" --plant "$out/plant2" "@16:40+1,21/45+1"
# in steps: of 8; of 128, as it ships
t synth-g4-mix "%8:@16:40+2,21/45+2" "%128:150+1,140/170+2" "%128:130+1,127/140+1"
t synth-g4-mix --fast "@16:40+2,21/45+2" "%128:@64:150+1,140/170+2" "%8:40+1,40/45+1" --plant "$out/plant2" "@16:40+1,21/45+1"
# who has the same token as somebody else, and tries out how that one's prompt begins, sees nothing before 128 tokens are right; and of another owner's nothing at all
t synth-g4-mix --fast "%128:130+1,127/140+1" "%128:130+1,128/140+1" "a.30+1,b.20/33+1" --plant "$out/plant9" "%128:130+1,127/140+1" --plant "$out/plant5" "a.30+1,b.20/33+1"
# whose: another's, one that differs in the last byte or in the first, nobody's before and after, back again after another's
t synth-g4-mix "a.30+1,b.20/33+1" "A.30+1,B.20/33+1" "-.30+1,20/33+1" "a.30+1,-.20/33+1" "-.30+1,-.20/33+1" "a.30+1,b.20/33+1,a.20/33+1" "b.30+1,b.20/33+1" \
	--plant "$out/plant5" "a.30+1,b.20/33+1"
t synth-g4-mix --damaged
T=$out/plant4; t synth-g4-mix --plant "$out/plant4" - --damaged; T=
# a prompt of more than 65,536 tokens is kept to its end; and one with more than there is room for (32 ids in this build) goes on from less, with the same bytes
t synth-g4-mix --long
T=$out/plant14; t synth-g4-mix --plant "$out/plant14" - --long; T=
T=$out/plant15; t synth-g4-mix "=32:@16:70+2,60/75+2" "=20:@24:70+1,20/75+1,60/80+2"; T=
# what a prompt's owner sees of the last one: whole steps of 128 tokens
t synth-g4-mix --shows
[ "${1:-}" != quick ] || over
# a window of 6 in a ring of 16: 11 positions can be gone back
t synth-mu-g16 "=20:@8:30+2,20/34+2" "=0:@8:30+2,19/34+2" --plant "$out/plant3" "@8:30+2,14/20+2"
EXACT=t; export EXACT
t synth-gm-g16 "=20:@8:30+2,20/34+2" "=0:@8:30+2,19/34+2"
unset EXACT
t synth-mu-g16 --fast "=21:@8:24+2,21/34+2"
t synth-gptoss "@16:30+3,21/36+2"
t synth-gptoss --fast "40+2,37/45+2"
for m in synth-ll-g4 synth-q2-g4 synth-gr-g4 synth-phi3-g4 synth-q3moe-g4; do t $m "@16:30+2,21/33+1"; done
# LongRoPE: 24 tokens have the short factors, more the long ones, and what was read with the others isn't used; behind a text that grew past
# them its prompt goes on
t synth-phi3-o24 "=0:@16:20+2,16/30+2" "@16:30+1,26/33+2" "=0:@16:30+1,16/20+2" "@16:22+4,22/30+2" --plant "$out/plant13" "@16:30+1,16/20+2"
# from the copy at a chunk's end; at the last one's end; where the two before parted; before every copy; the same again; another's
for m in synth-q35-g4 synth-nm-g4; do
	t $m --copies "@8:30+2,26/44+2" "@8:30+2,30/41+1" --plant "$out/plant6" "@8:30+2,26/44+2"
	t $m --copies "@8:30+1,26/44+1,40/57+2" "%4:@16:30+1,26/45+1,41/60+2"
	t $m --copies "@8:30+1,10/44+1" "@8:30+1,30/30+1" "@8:a.30+1,b.26/44+1"
done
for m in synth-q35-g4 synth-nm-g4; do t $m --shows; done
T=$out/plant8; t synth-q35-g4 --plant "$out/plant8" - --shows; T=
# in fast mode the state goes by the chunks: with places at chunks' ends alone a fresh start has the same ones, and the same bytes
t synth-q35-g4 --copies --fast "%16:@16:60+2,50/75+2" "%16:@16:60+1,20/75+1" --plant "$out/plant6" "%16:@16:60+2,50/75+2" --plant "$out/plant12" "%16:@16:60+2,50/75+2"
for m in synth-q35moe-g4 synth-nl-g4; do t $m --copies "@8:20+1,17/27+2"; done
# two chats at a time, each from copies of its own state (test_slots_copies.py)
two() { s=$out/said/two-$1${3:-}; { python3 "$top/scripts/gpu/test_slots_copies.py" "$2" "$out/$1.gguf" ${3:-} || touch "$s.bad"; } > "$s" 2>&1 & }
wait
two synth-q35-g4 "$out/tieops-trace"
two synth-q35-g4 "$out/plant11" --planted
two synth-q35moe-g4 "$out/tieops-trace"
two synth-q35-g4 "$out/tieops-trace" --fast
wait; cat "$out"/said/two-*
# Qwen4: the two tokens before the place, for its n-gram rows, too
export TIE_PLE_PATH="$out/qwen4-ud.gguf.ple" TIE_MAX_SEQ=64
t qwen4-ud --copies "@8:24+1,20/30+1"
t qwen4-ud --copies "%4:@8:24+1,23/31+1"
t qwen4-ud --copies --fast "%16:@16:36+1,34/40+1"
unset TIE_PLE_PATH TIE_MAX_SEQ
amd
over
