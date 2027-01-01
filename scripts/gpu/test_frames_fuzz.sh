#!/bin/sh
# test_frames_fuzz.sh [arguments of gpu/vfio/frames_fuzz.py] -- every field of the worker's protocol with other numbers, in the NVIDIA and AMD
# containers' engine without a GPU: scripts/gpu/null_linux.sh's build with a test's model (null_model.inc), under scripts/guard_run.c, and how much of
# the engine's front that has run (scripts/blocks.py).  What a request leaves is filled with a pattern (gpu/bm/reader_rules.inc).  Neither root nor a hugepage.  Needs what bm.sh needs, cc, objdump, and python3 with numpy.
# BEHIND: see below.  SLOTS_DIR: a folder with synth-q3-tools.gguf (else it is made).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
cd "$top"
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
gg=${SLOTS_DIR:-$m}
[ -f "$gg/synth-q3-tools.gguf" ] || python3 tests/exact/gpu/gen_fam_gguf.py --out "$gg" --only synth-q3-tools.gguf > /dev/null
BM_TEST_ROWS=${BEHIND:+1} RQ_TEST=1 OPS_TEST=-DNULL_MODEL BM_FAMFLAGS=-DNULL_SMS=80 sh scripts/gpu/null_linux.sh > /dev/null
cp build/gpu/vfio/null-linux/tie-gpu "$m/tie-gpu"
# (nothing of the test left in the objects)
rm -rf build/gpu/bm/null build/gpu/vfio/null-linux
rm -f build/gpu/ops/stamp build/gpu/ops/prog.o build/gpu/ops/tops.elf build/gpu/ops/tops.blob build/gpu/ops/tieops
# BEHIND=N: instead, one of N parts of --behind's pairs, by all CPUs.  FAMILY:TIE_SLOTS below are the small files (gen_fam_gguf.py) in the NVIDIA containers' engine, one of
# each kind that they serve, those too that start on a card for a test alone (BM_TEST_ROWS), in both modes, with one slot and with several where the
# engine has them: all pairs for the families that most people run, one of 60 parts for the others.  Then the V710's engine, on a driver that runs
# nothing (fakeamd.asm), with what its pack has kernels for: dense Qwen3, and Llama in fast mode.  EACH=N: one of N parts in place of 60
if [ -n "${BEHIND:-}" ]; then
	j=$(nproc)
	sh scripts/gpu/g11run.sh > /dev/null
	null=$PWD/build/gpu/g11run/nullamd.o
	NASMENV="${NASMENV:-} -DNULL_MODEL" sh scripts/gpu/ops_gfx11.sh "$null" > /dev/null
	NASMENV="${NASMENV:-} -DNULL_MODEL" RQ_TEST=1 BM_FAMFLAGS=-DANY_MODEL AMD_DRIVER_OBJ=$null sh scripts/gpu/vfio.sh amd-v710 > /dev/null
	cp build/gpu/vfio/amd-v710/tie-gpu "$m/tie-amd"
	rm -rf build/gpu/ops_gfx11 build/gpu/bm/amd-v710 build/gpu/vfio/amd-v710
	[ -f build/gguf/synth-y1-yarn.gguf ] || python3 aarch64/tests/gen_gguf.py --out build/gguf > /dev/null
	file() { # FAMILY: its file, made once
		[ -f "$m/synth-$1.gguf" ] || [ "$1" = q3-tools ] || python3 tests/exact/gpu/gen_fam_gguf.py --out "$m" --only "synth-$1.gguf" > /dev/null
	}
	whole() { for i in $(seq "$j"); do echo "$* --behind $i/$((j * BEHIND))"; done; }
	part() { echo "$* --behind $((k % ${EACH:-60} + 1))/${EACH:-60}"; k=$((k + 7)); }
	k=0
	: > "$m/runs"
	for f in q3-tools:1,4 gm-tools:1,4 q4-tools:1; do
		file ${f%:*}
		for s in $(echo ${f#*:} | tr , ' '); do for a in exact fast; do whole "$m/tie-gpu" "$([ -f "$m/synth-${f%:*}.gguf" ] && echo "$m" || echo "$gg")/synth-${f%:*}.gguf" --mode $a --slots $s; done; done
	done >> "$m/runs"
	for f in gm-a4q:4 gm-e2b:1 q35-tools:1 q35-27b:4 q35moe-f4:1 q3moe-f4:4 gptoss:1,4 ll-tools:1,4 q2-g4:1 phi3-g4:1 gr-tools:1 gh-g4:1 nl-tools:1 nm-g4:1 mu-g16:1 ink-g3:1; do
		file ${f%:*}
		for s in $(echo ${f#*:} | tr , ' '); do for a in exact fast; do part "$m/tie-gpu" "$m/synth-${f%:*}.gguf" --mode $a --slots $s; done; done
	done >> "$m/runs"
	for a in exact fast; do
		whole "$m/tie-amd" "$gg/synth-q3-tools.gguf" --mode $a --slots 1
		for f in g2-q4k g3-q6k g4-mix g4-turns u3-q6k y1-yarn; do part "$m/tie-amd" build/gguf/synth-$f.gguf --mode $a --slots 1; done
	done >> "$m/runs"
	for f in ll-tools ll-g4u ll-q8; do file $f; part "$m/tie-amd" "$m/synth-$f.gguf" --mode fast --slots 1; done >> "$m/runs"
	xargs -P "$j" -L 1 python3 gpu/vfio/frames_fuzz.py < "$m/runs"
	exit
fi
${CC:-cc} -O2 -o "$m/guard_run" scripts/guard_run.c
python3 scripts/blocks.py "$m/tie-gpu" "$m/places" gpu/vfio/worker.asm gpu/bm/frames.inc gpu/bm/many.inc gpu/bm/front.asm shared/pick.inc shared/jgmake.inc shared/jgpick.inc shared/jgram.asm
python3 gpu/vfio/frames_fuzz.py "$m/tie-gpu" "$gg/synth-q3-tools.gguf" --guard "$m/guard_run" --places "$m/places" "$@"
