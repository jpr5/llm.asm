#!/bin/sh
# test_engine_rows.sh amd | nvidia [PART..] -- a GPU container's engine without a GPU, held to what every engine is held to:
#   settings  each setting that it takes does something, or it says that it does nothing (gpu/vfio/settings_test.py)
#   growth    the work for a text or a request of many parts grows no faster than its size (scripts/test_text_growth.py)
# and AMD's alone, whose NVIDIA rows have jobs of their own:
#   one       it answers one request at a time, however many it is asked for: nothing is shared side by side (test-gpu-slots)
#   memory    what it takes fits a card whose memory ends just behind it (test-gpu-slots-memory)
#   ended     an engine that ended in the middle of something leaves nothing to the next one (test-gpu-ended)
#   used      a card whose memory is full of another program's bytes gives the CPU engine's logits (test-gpu-left)
# The programs are the containers' own, with a driver whose GPU runs nothing (null_linux.sh; fakeamd.asm, nullamd) or, for `used`, tieops on the
# wave32 emulator.  x86-64 Linux with nasm, GNU ld, go and python3 with numpy.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd); cd "$top"
fam=${1:-}; [ $# = 0 ] || shift
case $fam in amd) all="settings growth one memory ended used" ;; nvidia) all="settings growth" ;; *) sed -n '2,12p' "$0"; exit 2 ;; esac
for p in "$@"; do case " $all " in *" $p "*) ;; *) echo "test_engine_rows.sh: $fam has no part $p" >&2; exit 2 ;; esac; done
part() { case " ${parts:-$all} " in *" $1 "*) echo "== $fam: $1" ;; *) return 1 ;; esac; }
parts=$*
out=build/gpu/engine-rows/$fam; mkdir -p "$out"
m=build/gguf/synth-g4-mix.gguf; [ -f "$m" ] || python3 aarch64/tests/gen_gguf.py --out build/gguf > /dev/null
quiet() { "$@" > "$out/build.log" 2>&1 || { tail -20 "$out/build.log"; exit 1; }; }
drv=gpu/bm/kernels/gfx11/tests/hw/fakeamd.asm
engine() { # NAME nasm's options: the V710's program on such a driver, NAME/tie-gpu (the server knows a GPU's engine by its name)
	n=$1; shift; mkdir -p "$out/$n"; nasm -Werror -f elf64 "$@" -o "$out/$n.o" $drv
	BM_FAMFLAGS=-DANY_MODEL AMD_DRIVER_OBJ=$top/$out/$n.o quiet sh scripts/gpu/vfio.sh amd-v710; cp build/gpu/vfio/amd-v710/tie-gpu "$out/$n/"
}
# (with a model for tests, runtime/ops/null_model.inc: an engine whose scores are all the same ends, for that is no answer)
if [ $fam = amd ]; then export NASMENV=-DNULL_MODEL; engine null -DNULLGPU; unset NASMENV; else BM_FAMFLAGS=-DNULL_SMS=80 quiet sh scripts/gpu/null_linux.sh; mkdir -p "$out/null"; cp build/gpu/vfio/null-linux/tie-gpu "$out/null/"; fi
bad=0
if part settings; then python3 gpu/vfio/settings_test.py "$out/null/tie-gpu" $m || bad=1; fi
if part growth; then python3 scripts/test_text_growth.py --ctx "$([ $fam = amd ] && echo 32768 || echo 262144)" --no-model --bin "$out/null/tie-gpu" $m || bad=1; fi
if part one; then
	"$out/null/tie-gpu" -m $m --worker --slots 16 < /dev/null 2>&1 > /dev/null | grep "one request at a time (this GPU's engine takes no more" || { echo "FAIL one request at a time"; bad=1; }
fi
if part memory; then
	quiet sh scripts/gpu/ops_gfx11.sh
	python3 scripts/gpu/test_memory_end.py build/gpu/ops_gfx11/tieops-null "$out/memory" Qwen3- || bad=1
fi
if part ended; then
	export NASMENV=-DNULL_MODEL; engine ended -DNULLGPU -DWAIT_US=20000; unset NASMENV; make -s build/server/server
	python3 gpu/vfio/ended_test.py --mode exact --server build/server/server --gpu "$out/ended/tie-gpu" $m || bad=1
fi
if part used; then
	make -s build/asm-llm; nasm -Werror -f elf64 -DCOSIM -DUSED=0xFF -o "$out/used.o" $drv; quiet sh scripts/gpu/ops_gfx11.sh "$top/$out/used.o"
	sh scripts/gpu/exact_prompts.sh --cosim build/gpu/ops_gfx11/tieops build/asm-llm $m 1 3 5:4 9 || bad=1
fi
[ $bad = 0 ] && echo "test_engine_rows.sh: $fam ok" || echo "test_engine_rows.sh: $fam FAILED"
exit $bad
