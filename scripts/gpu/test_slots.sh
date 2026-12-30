#!/bin/sh
# test_slots.sh [CASE..] -- several requests in one pass of the model (gpu/bm/runtime/ops/slots.inc), without a GPU: tieops
# against the tracing NVRM, its launches on the SASS emulator, on aarch64/tests/gen_gguf.py's synth-g4-turns.gguf (a Q4_K_M
# file's types, layer after layer).  In exact mode each request's logits are the bytes it has alone and the contract's; and a tieops built
# with -DSL_PLANT, which reads a prompt's rows for several generated tokens, is found out.  scripts/gpu/test_slots.py has the rest.
# SLOTS_DIR: a folder with synth-g4-turns.gguf (else it is made).
# SLOTS_PART: some of its parts, each of which makes what it needs (else all):
#   touch     what a request may touch: passes that don't fit, sixteen requests at once, files that are turned down, attention at the edge
#             of its part of the scratch
#   passes    requests that come and end, on the file above, with the planted tieops; CASEs are for this part
#   families  Gemma 4's rings, gpt-oss in fast mode, and a pass that goes out in two halves
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/slots; mkdir -p "$out"
gg=${SLOTS_DIR:-$out/gguf}
[ -f "$gg/synth-g4-turns.gguf" ] || python3 "$top/aarch64/tests/gen_gguf.py" --out "$gg" > "$out/gguf.log"
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
fam=${FAM_DIR:-$out}
fam_of() { for m; do [ -f "$fam/$m.gguf" ] || python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$fam" --only $m.gguf > /dev/null; done; }
o=$top/build/gpu/ops; s=$top/build/gpu/ops-src; k=$s/00-engine/kernels/sm86
prog() {
	nasm -Werror -f elf64 -DOPS_DRAFT -DOPS_SLOTS -DSTATE_VRAM "$1" -I"$o/" -I"$top/gpu/bm/runtime/ops/" -I"$top/gpu/bm/kernels/sm86/" \
		-I"$k/dense/" -I"$k/qwen35-moe/" -I"$s/shared/" -o "$2" "$top/gpu/bm/runtime/ops/prog.asm"
}
py=$top/scripts/gpu/test_slots.py
# (what doesn't need the one before runs beside it, and says what it has to say when all are over: each keeps to one CPU)
runs= bad=
beside() { # COMMAND..
	n=$((${n:-0} + 1)); ("$@") > "$out/run.$n" 2>&1 & runs="$runs $!:$n"
}
over() { for r in $runs; do wait ${r%:*} || bad=1; cat "$out/run.${r#*:}"; done; runs=; [ -z "$bad" ] || { echo "test_slots.sh: FAILED"; exit 1; }; }
part() { case " ${SLOTS_PART:-touch passes families} " in *" $1 "*) echo "test_slots.sh: $1" ;; *) return 1 ;; esac; }
for m in ${SLOTS_PART:-}; do case $m in touch | passes | families) ;; *) echo "test_slots.sh: no part $m" >&2; exit 2 ;; esac; done

if part touch; then
# (what sl_step refuses: slots_fits.asm in the place of tieops' main)
prog -DSL_FITS "$out/prog-fits.o"
nasm -Werror -f elf64 -I"$top/gpu/bm/runtime/ops/" -o "$out/fits.o" "$top/scripts/gpu/slots_fits.asm"
d=$k/dense/build
ld -static -nostdlib -z noexecstack -z muldefs -o "$out/slots-fits" "$out/fits.o" "$o/linux_main.o" "$out/prog-fits.o" "$o/graph.o" "$o/qmd3.o" \
	"$o/ops_pack.o" "$o/tok.o" "$o/programs.o" "$d/kernels_sm86.o" "$o/q35_kernels.o" "$o/ma_kernels.o" "$o/ma_moe.o" "$d/gguf_loader.o" \
	"$d/tokenizer_gguf.o" "$d/pretok.o" "$d/math.o" "$d/tokenizer.o" "$d/nvrm.o" "$d/syscalls.o"
python3 "$py" --fits "$out/slots-fits"
# (sixteen requests at once in a context that the last one fills: no launch reads or writes outside what was allocated for it)
TRACE_DATA=1 TRACE_GUARD=1 CARD=l4 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-guard" > /dev/null
full=0:2:2,0:1:2,0:3:2,0:2:2,0:5:2,0:1:2,0:4:2,0:2:2,0:3:2,0:1:2,0:2:2,0:5:2,0:3:2,0:2:2,0:4:2,0:62:2
for mode in "" --fast; do beside env SLOTS_CTX=64 python3 "$py" "$out/tieops-guard" "$gg/synth-g4-turns.gguf" --bounds $mode $full; done
# (and with the last 64 bytes of each allocation taken as outside, that is said)
if SLOTS_SHORT=64 python3 "$py" "$out/tieops-guard" "$gg/synth-g4-turns.gguf" --bounds --fast 0:2:2,0:1:2 > "$out/short.txt" 2>&1 ||
	! grep -q "outside every allocation" "$out/short.txt"; then echo "test_slots.sh: a read past an allocation is not found"; cat "$out/short.txt"; exit 1; fi
echo "test_slots.sh: a read past an allocation: found"
# (which files sl_ask turns down: nothing runs then)
running="synth-q35-g4 synth-q35moe-g4 synth-nm-g4 synth-nl-g4 synth-gh-g4"
fam_of synth-gm-e2q synth-gm-a4q $running
echo 300,301,302,303 > "$out/ids"
ask() { # WANTED MODEL VAR=VALUE..: does it take two requests?
	w=$1 m=$2; shift 2
	(cd "$out" && env TIE_CACHED=1 TIE_MAX_SEQ=64 "$@" ./tieops-trace "$fam/$m.gguf" slots 0 2 ids 0 3 ids > ask.txt 2>&1) && r=yes || r=no
	[ $r = $w ] && { [ $r = yes ] || grep -q "several requests at a time: not" "$out/ask.txt"; } || { echo "test_slots.sh: $m $*: $r, not $w"; cat "$out/ask.txt"; exit 1; }
}
ask no synth-gm-e2q TIE_EXACT=t; ask no synth-gm-e2q TIE_FAST=t
ask yes synth-gm-a4q TIE_FAST=t; ask yes synth-gm-a4q TIE_EXACT=t
# (a family with a state that every token changes answers one request at a time, whoever asks for more: Qwen3.5, 3.6 and 3.8, whose requests wrote into
# each other's scratch memory, Nemotron-H, Granite 4.0-H)
for m in $running; do ask no $m TIE_EXACT=t; ask no $m TIE_FAST=t; done
echo "test_slots.sh: which files are turned down: ok"
# (exact mode, a file whose attention needs almost all of a request's part of FMT_Q8E's scratch, 2,097,152 bytes, or a little more: Gemma 4 without a sliding
# layer keeps 32,896 for each 512 tokens of context.  63 times that fits, and the requests run side by side; 64 times doesn't, and they take turns: nothing
# touches what another wrote.  gpt-oss's take turns in any context of that size, as the real file's do)
ag=$fam/synth-gm-ag.gguf
fam_of synth-gm-ag synth-gptoss
edge() { # FILE CONTEXT WANTED: a pattern for the line that says at how many places they ran side by side (0: they took turns everywhere)
	SLOTS_CTX=$2 TIE_EXACT=t python3 "$py" "$out/tieops-trace" "$1" --alone 0:3:4,0:5:4,1:4:3 > "$out/edge.$2" 2>&1 &&
		grep -q "side by side at $3 places" "$out/edge.$2" || { echo "test_slots.sh: $1, a context of $2"; cat "$out/edge.$2"; exit 1; }
	echo "test_slots.sh: ${1##*/}, a context of $2: $(grep 'side by side at' "$out/edge.$2")"
}
beside edge "$ag" 32256 "[1-9][0-9]*"; beside edge "$ag" 32768 0; beside edge "$fam/synth-gptoss.gguf" 8192 0
over
fi

if part passes; then
# (the planted one: prog.asm again, linked in the other's place, which then comes back)
prog -DSL_PLANT "$out/prog-plant.o"
mv "$o/prog.o" "$out/prog-kept.o"
trap 'mv "$out/prog-kept.o" "$o/prog.o"' EXIT
cp "$out/prog-plant.o" "$o/prog.o"
TRACE_DATA=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-plant" > /dev/null
mv "$out/prog-kept.o" "$o/prog.o"
trap - EXIT
[ $# -gt 0 ] || set -- 0:11:5,1:1:6,3:20:3 0:3:2,0:5:4,0:2:1,1:9:2,4:4:2 0:3:7,2:21:3@8 0:5:5,0:4:6,2:17:2,2:3:2@8 0:5:2,1:30:2@8    # (CASES in test_slots.py says what each is)
for c; do beside python3 "$py" "$out/tieops-trace" "$gg/synth-g4-turns.gguf" --planted "$out/tieops-plant" "$c"; done
over
fi

if part families; then
fam_of synth-gm-a4q synth-gptoss synth-gptoss-q8
# (a sliding layer's ring has room for a prompt's chunk and no more: a piece may not be longer)
beside env JOBS=2 TIE_CHUNK=40 TIE_EXACT=t python3 "$py" "$out/tieops-trace" "$fam/synth-gm-a4q.gguf" --alone 0:3:4,1:130:1@64
# (fast mode: the requests' attention side by side, on both sides of the 256th position, from where on gpt-oss's shares a head's positions out among CTAs:
# no launch touches what one beside it wrote)
beside python3 "$py" "$out/tieops-trace" "$fam/synth-gptoss.gguf" --fast --alone 0:254:4,0:257:3
# (a pass of exactly as many launches as go out while the rest is recorded, qmd3.asm enc_split_at, some of them side by side: it runs once)
beside env TIE_LISTS=64 TIE_LANES=1 TIE_EXACT=t python3 "$py" "$out/tieops-trace" "$fam/synth-gptoss-q8.gguf" --alone 0:1:4,1:3:1,1:5:1@2
over
fi
