#!/bin/sh
# exact_prompts.sh [--emu | --cosim] TIEOPS CPU MODEL CASE... -- exact
# mode's prompt logits from the op runtime against the CPU engine's
# (docs/EXACT.md is the contract: the same bytes), for each shape of prompt
# the runtime treats apart: a one-token call, a few tokens (B < 8), a
# one-token tail after other chunks, whole chunks.
#   CASE   LEN[:CHUNK]: LEN made-up ids ((i * 7919 + 1013) mod 150000 + 300,
#          i = 0 .. LEN-1), or FILE[:CHUNK]: the ids in FILE (decimal,
#          comma-separated, as the CPU engine's PROMPT_TOKENS line);
#          CHUNK: TIE_CHUNK, prompt chunks of at most CHUNK (default 512)
#          LEN[:CHUNK]+N (--emu alone, N 1 .. 9): the prompt's logits and
#          those after each of N decode steps, of the ids that the host reads
#          back from the tracing NVRM, which runs nothing (tieops' GEN_TOKENS
#          line); the CPU engine reads the prompt with those at its end, so the file must
#          be one whose prompts and generated tokens read the same rows
#          (docs/EXACT.md: no Q6_K matrix but the LM head, or phi3, qwen35);
#          STEPS_REF=1: the generated tokens' logits are the contract's own model's
#          instead (tests/exact/gpu/ref_steps.py), for a file with both kinds
#   CPU    the CPU engine (asm-llm): --tokens IDS -n 1 --exact --dump-logits
#   TIEOPS tieops (scripts/gpu/ops.sh) on a GPU box: TIE_EXACT (default 1)
#          and TIE_DUMP_LOGITS, every logit compared
#   --emu  TIEOPS is tieops linked against the tracing NVRM with TRACE_DATA=1
#          (scripts/gpu/trace/link.sh): no GPU; each run's launches replayed
#          on the SASS emulator (scripts/gpu/xemu/replay.py) up to the
#          prompt's argmax, the LM head's first EMU_CTAS CTAs (default 64;
#          no other launch may be cut), the first EMU_LOGITS logits compared
#          (default 512); EMU_AUDIT=1: replay.py's --audit too; EMU_LAST=1: of two branches side
#          by side the second one first (--last-first)
#   --cosim TIEOPS is the gfx11 tieops linked with emuamd.o
#          (DRIVER_OBJ=build/gpu/g11run/emuamd.o scripts/gpu/ops_gfx11.sh):
#          no GPU; its submits run on the wave32 emulator as they come
#          (gpu/bm/kernels/gfx11/tests/hw/cosim.py), the LM head's first
#          EMU_GROUPS workgroups (default 64), the first EMU_LOGITS logits
#          compared (default 2048); TIE_MAX_SEQ default 64.  EMU_HEAD_ROWS=N, for a
#          file whose head's rows are made at load: N of them, and N logits compared
#   --cosim-gfx10, --cosim-gfx12  --cosim with the gfx10 (gfx12) tieops
#          (scripts/gpu/ops_gfx10.sh, ops_gfx12.sh) and that pack's image
#          (gpu/bm/kernels/gfx10/tests/hw/cosim.py, gfx12's);
#          TIE_EXACT default t with all three
# STEER_PLAN=PATH: both engines steered by that plan (docs/STEERING.md; tie steer --plan)
# A line per case (md5 of the logits compared, SAME or DIFF); exit 1 if any
# case differs or fails. Needs python3 with numpy.
set -u
emu=0
cosim=0
case ${1:-} in
--emu) emu=1; shift ;;
--cosim) cosim=1; shift ;;
--cosim-gfx10) cosim=1; cosim_pack=gfx10; shift ;;
--cosim-gfx12) cosim=1; cosim_pack=gfx12; shift ;;
esac
# (these packs refuse TIE_EXACT=1 until this version of exact mode has run on a card)
[ $cosim = 0 ] || : "${TIE_EXACT:=t}"
[ $# -ge 4 ] || { echo "usage: exact_prompts.sh [--emu | --cosim] TIEOPS CPU MODEL CASE..." >&2; exit 2; }
top=$(cd "$(dirname "$0")/../.." && pwd)
cosim_py=$top/gpu/bm/kernels/${cosim_pack:-gfx11}/tests/hw/cosim.py
abs() { case $1 in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
tie=$(abs "$1"); cpu=$(abs "$2"); model=$(abs "$3"); shift 3
# (Qwen4's table of n-gram rows, beside the model: MODEL.ple)
ple=
if [ -f "$model.ple" ]; then ple=$model.ple; export TIE_PLE_PATH="$ple"; fi
[ -z "${STEER_PLAN:-}" ] || export TIE_STEER_PLAN="$STEER_PLAN"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
rc=0
n=0
for c in "$@"; do
	n=$((n + 1))
	b=${c%+[1-9]}; spec=${b%:*}; ch=512
	[ "$spec" != "$b" ] && ch=${b##*:}
	step=0
	[ "$b" != "$c" ] && step=${c##*+}
	[ $step = 0 ] || [ $emu = 1 ] || { echo "exact_prompts: $c: +N is for --emu"; rc=1; continue; }
	d=$tmp/$n; mkdir -p "$d"
	if [ -f "$spec" ]; then
		tr -d ' \n' < "$spec" > "$d/ids"
	else
		python3 -c "import sys; print(','.join(str((i * 7919 + 1013) % 150000 + 300) for i in range(int(sys.argv[1]))))" "$spec" > "$d/ids" ||
			{ echo "exact_prompts: $c: not a length or a file"; rc=1; continue; }
	fi
	len=$(tr ',' '\n' < "$d/ids" | grep -c .)
	if [ $emu = 1 ]; then
		( cd "$d" && TIE_MAX_SEQ=${TIE_MAX_SEQ:-1024} TIE_CHUNK=$ch TIE_EXACT=${TIE_EXACT:-1} \
			"$tie" "$model" ids "$d/ids" $((step + 1)) > tie.out 2> tie.err ) ||
			{ echo "exact_prompts: $c: tieops failed"; tail -3 "$d/tie.err"; rc=1; continue; }
		python3 "$top/scripts/gpu/xemu/replay.py" "$tie" "$d/trace.bin" --jobs "${JOBS:-$(nproc)}" --head-ctas "${EMU_CTAS:-64}" \
			--ids "$d/ids" --made "$tmp/made" --stop-at-argmax $((step + 1)) --logits "$d/gpu.f32" ${CODE:+--code "$CODE"} ${EMU_AUDIT:+--audit} ${EMU_LAST:+--last-first} > "$d/replay.log" 2>&1 ||
			{ echo "exact_prompts: $c: replay failed"; tail -3 "$d/replay.log"; rc=1; continue; }
		sed -n "s/^replay: \(.*side by side\)$/$(basename "$c"): \1/p" "$d/replay.log"
		cmpn=${EMU_LOGITS:-512}
	elif [ $cosim = 1 ]; then
		( cd "$d" && TIE_MAX_SEQ=${TIE_MAX_SEQ:-64} TIE_CHUNK=$ch TIE_EXACT=${TIE_EXACT:-1} TIE_DUMP_LOGITS="$d/gpu.f32" \
			python3 "$cosim_py" --max-groups "${EMU_GROUPS:-64}" ${EMU_HEAD_ROWS:+--head-rows "$EMU_HEAD_ROWS"} -- \
			"$tie" "$model" ids "$d/ids" 1 > tie.out 2> tie.err ) ||
			{ echo "exact_prompts: $c: tieops on cosim.py failed"; tail -3 "$d/tie.err"; rc=1; continue; }
		cmpn=${EMU_LOGITS:-${EMU_HEAD_ROWS:-2048}}
	else
		TIE_CHUNK=$ch TIE_EXACT=${TIE_EXACT:-1} TIE_DUMP_LOGITS="$d/gpu.f32" \
			"$tie" "$model" ids "$d/ids" 1 > "$d/tie.out" 2> "$d/tie.err" ||
			{ echo "exact_prompts: $c: tieops failed"; tail -3 "$d/tie.err"; rc=1; continue; }
		cmpn=0
	fi
	# (the CPU engine's context is 2048 positions unless -c says more)
	ctx=2048; [ "$len" -gt 2000 ] && ctx=$((len + 64))
	k=0; made=$(sed -n 's/^GEN_TOKENS://p' "$d/tie.out")
	if [ -n "${STEPS_REF:-}" ] && [ $step != 0 ]; then
		python3 "$top/tests/exact/gpu/ref_steps.py" "$model" "$d/ids" $step "$d/cpu.f32" "$made" > "$d/cpu.out" 2> "$d/cpu.err" && k=1
		"$cpu" -m "$model" -c $ctx --tokens "$(cat "$d/ids")" -n 1 --exact --dump-logits "$d/cpu.f32.1" -t 4 >> "$d/cpu.out" 2>> "$d/cpu.err" &&
			[ $k = 1 ] && k=$((step + 1)) || k=0
		[ $k != 0 ] || { echo "exact_prompts: $c: no reference"; tail -3 "$d/cpu.err"; rc=1; continue; }
	fi
	while [ $k -le $step ]; do
		out=$d/cpu.f32.$((k + 1)); [ $k = $step ] && out=$d/cpu.f32
		"$cpu" -m "$model" ${ple:+--ple "$ple"} ${STEER_PLAN:+--steer "$STEER_PLAN"} -c $ctx --tokens "$(cat "$d/ids")" -n 1 --exact --dump-logits "$out" -t 4 > "$d/cpu.out" 2> "$d/cpu.err" || break
		k=$((k + 1))
		[ $k -gt $step ] || echo "$(cat "$d/ids"),$(echo "$made" | cut -d, -f$k)" > "$d/ids"
	done
	[ $k -gt $step ] || { echo "exact_prompts: $c: the CPU engine failed"; tail -3 "$d/cpu.err"; rc=1; continue; }
	python3 - "$d" "$cmpn" "$c: $len ids, chunks of $ch" $step <<'EOF' || rc=1
import hashlib, os, re, sys
import numpy as np
d, n, what, step = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
if n:
    if os.path.exists(d + "/replay.log"):
        log = open(d + "/replay.log").read()
        cut = [int(x) for x in re.findall(r"^replay: launch (\d+) ", log, re.M)]
        ran = re.search(r"^replay: (\d+) launches in", log, re.M)
        # the head alone may be cut (replay.py's --head-ctas: the launch
        # before each argmax, a logit scale passed over; nothing at all: a
        # small vocabulary)
        if not ran or len(cut) > 1 + step:
            print("exact_prompts: %s: the replay cut %s, not the head alone" % (what, cut))
            sys.exit(1)
bad = 0
for k in range(step + 1):
    x = "" if k == step else ".%d" % (k + 1)
    w = what if not step else what + (", the prompt" if k == 0 else ", generated token %d" % k)
    c = np.fromfile(d + "/cpu.f32" + x, np.uint32)
    g = np.fromfile(d + "/gpu.f32" + x, np.uint32)
    if n:
        if len(c) < n or len(g) < n or not g[:n].any():
            print("exact_prompts: %s: fewer than %d logits (cpu %d, gpu %d) or none written" % (w, n, len(c), len(g)))
            sys.exit(1)
        c, g = c[:n], g[:n]
    mc, mg = hashlib.md5(c.tobytes()).hexdigest()[:8], hashlib.md5(g.tobytes()).hexdigest()[:8]
    if len(c) == len(g) and (c == g).all():
        print("%s: logits %s%s: SAME" % (w, mc, " (the first %d)" % n if n else ""))
        continue
    bad = 1
    if len(c) != len(g):
        print("%s: cpu %s gpu %s: DIFF (%d vs %d logits)" % (w, mc, mg, len(c), len(g)))
    else:
        fc, fg = c.view(np.float32), g.view(np.float32)
        print("%s: cpu %s gpu %s: DIFF (%d of %d logits, max |d| %.3g)" % (w, mc, mg, int((c != g).sum()), len(c),
                                                                   float(np.nanmax(np.abs(fc - fg)))))
sys.exit(bad)
EOF
done
exit $rc
