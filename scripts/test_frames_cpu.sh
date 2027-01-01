#!/bin/sh
# test_frames_cpu.sh ENGINE [MODEL.gguf | a name of tests/exact/gpu/gen_fam_gguf.py's] -- the worker's protocol on a CPU engine (build/asm-llm on x86-64, build/a64/dual/asm-llm on ARM64), by
# gpu/vfio/frames_fuzz.py, under scripts/guard_run.c:
#   fields  every field of every frame with other numbers, then frames at random: with four slots in exact mode, with one in fast mode
#   orders  whole requests in every order of three, their counts at 0, 1, the limit and one more: with one slot, in both modes; of two with four slots
# JOBS (all CPUs): so many pieces of each at once, an engine with one thread each.  SECONDS_AT_RANDOM (20): for each piece of the fields.
#   back    a DRAFT that goes back in its text, and one that is refused (tests/exact/draft_back.py), with one slot, in both modes
# ONLY: fields, orders or back.  EVERY (1): only each Nth of the fields and the Nth part of the orders, for a short look.
# MODES ("exact fast"): of the orders.  SLOTS (4): "" leaves out the runs with several.
# RUN: one run with these arguments of frames_fuzz.py in place of all of them.
# Needs cc and python3 with numpy.
set -eu
top=$(cd "$(dirname "$0")/.." && pwd)
[ $# -ge 1 ] || { sed -n '2,12s/^# //p' "$0"; exit 2; }
engine=$(cd "$(dirname "$1")" && pwd)/${1##*/}
jobs=${JOBS:-$(nproc)} every=${EVERY:-1} slots=${SLOTS-4} modes=${MODES:-exact fast}
m=$(mktemp -d)
trap 'rm -rf "$m"' EXIT
model=${2:-synth-q3-tools.gguf}
if [ -f "$model" ]; then
	model=$(cd "$(dirname "$model")" && pwd)/${model##*/}
else
	python3 "$top/tests/exact/gpu/gen_fam_gguf.py" --out "$m" --only "$model" > /dev/null
	model=$m/$model
fi
${CC:-cc} -O2 -o "$m/guard_run" "$top/scripts/guard_run.c"
all=$((jobs * every))
{
	for i in $(seq "$jobs"); do
		[ "${ONLY:-fields}" != fields ] || [ -n "${NO_FIELDS:-}" ] || for w in ${slots:+"exact --slots $slots"} "fast --slots 1"; do
			echo "--mode $w --seed $i --every $all --seconds ${SECONDS_AT_RANDOM:-20}"
		done
		[ "${ONLY:-orders}" != orders ] || for w in $modes; do echo "--mode $w --slots 1 --orders $i/$all"; done
	done
	[ "${ONLY:-orders}" != orders ] || [ -z "$slots" ] || for w in $modes; do echo "--mode $w --slots $slots --orders 1/1"; done
} > "$m/runs"
[ -z "${RUN:-}" ] || echo "$RUN" > "$m/runs"
cat > "$m/one" <<'E'
#!/bin/sh
top=$1 m=$2 engine=$3 model=$4; shift 4
d=$(mktemp -d "$m/run.XXXXXX"); cd "$d" || exit 1
python3 "$top/gpu/vfio/frames_fuzz.py" "$engine" "$model" --guard "$m/guard_run" "$@" > log 2>&1 && { echo "ok   $*: $(tail -2 log | head -1)"; exit 0; }
echo "FAIL $*"; cut -c1-1200 log
[ -z "${FRAMES_KEEP:-}" ] || { mkdir -p "$FRAMES_KEEP"; cp ./*.bin "$FRAMES_KEEP" 2> /dev/null; }
exit 1
E
bad=
[ "${ONLY:-back}" != back ] || [ -n "${RUN:-}" ] || for w in $modes; do python3 "$top/tests/exact/draft_back.py" "$engine" "$model" "$w" || bad=1; done
[ "${ONLY:-}" != back ] || { [ -z "$bad" ] && echo "test_frames_cpu: ok" && exit 0; echo "test_frames_cpu: FAILED"; exit 1; }
if xargs -P "$jobs" -L 1 sh "$m/one" "$top" "$m" "$engine" "$model" < "$m/runs" && [ -z "$bad" ]; then echo "test_frames_cpu: ok"; else echo "test_frames_cpu: FAILED"; exit 1; fi
