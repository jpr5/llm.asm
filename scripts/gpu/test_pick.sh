#!/bin/sh
# test_pick.sh [bench] -- the next token out of the logits on the host (gpu/bm/pickfast.inc) against the CPU engine's plain code
# (shared/pick.inc): the same tokens, log-probabilities and grammar steps over random logits, temperatures, top_p, biases and
# schemas, in both builds of the front end, and no token from either when the schema allows none that can be chosen.  bench: how long each takes here.  Needs nasm, a C compiler and python3.
# PICK_MODELS: files to take the vocabularies from (else two are made); PICK_CASES, PICK_SEED.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
o=$(mktemp -d)
trap 'rm -rf "$o"' EXIT
i="-I$top/shared/ -I$top/gpu/bm/"
fe="-f elf64 -DFAST_Q8=1 -DAVX1=0 -DAVX_VNNI=0 -DGG_TOK_ONLY $i"
nasm -f elf64 $i "$top/shared/math.asm" -o "$o/math.o"
nasm -f elf64 -DJG_PLAT_ALLOC $i "$top/shared/jgram.asm" -o "$o/jgram.o"
if [ -z "${PICK_MODELS:-}" ]; then
	python3 "$top/aarch64/tests/gen_gguf.py" --out "$o" > /dev/null
	python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$o" --only synth-q35-g4.gguf > /dev/null
	PICK_MODELS="$o/synth-g4-turns.gguf $o/synth-q35-g4.gguf"
fi
for v in base q35; do
	case $v in base) q= mods="gguf tokenizer pretok arch" ;; q35) q=-DQWEN35=1 mods="gguf tokenizer pretok" ;; esac
	objs=
	for m in $mods; do nasm -w-all $fe $q "$top/shared/$m.asm" -o "$o/$v-$m.o"; objs="$objs $o/$v-$m.o"; done
	for w in now plain; do
		d=; n=FE; [ $w = now ] || { d=-DPICK_PLAIN; n=PLAIN_FE; }
		nasm -w-all $fe $q $d "$top/gpu/bm/front.asm" -o "$o/$w.o"
		ld -r -o "$o/$v-$w.r.o" "$o/$w.o" $objs
		objcopy --redefine-sym fe_$v=$n --keep-global-symbol=$n "$o/$v-$w.r.o" "$o/$v-$w.o"
	done
	${CC:-cc} -O2 -no-pie -z noexecstack -o "$o/pick-$v" "$top/gpu/bm/tests/pick_test.c" "$o/$v-now.o" "$o/$v-plain.o" "$o/math.o" "$o/jgram.o" -lm
done
for g in $PICK_MODELS; do
	v=base; case $g in *q35*) v=q35 ;; esac
	if [ "${1:-}" = bench ]; then "$o/pick-$v" "$g" bench; else "$o/pick-$v" "$g" "${PICK_CASES:-300}" "${PICK_SEED:-1}"; fi
done
