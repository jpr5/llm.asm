#!/bin/sh
# emu_sm70.sh TRACE_TIEOPS CPU MODEL LEN... -- the sm70 op runtime (fast mode)
# on the SASS emulator against the CPU engine, no GPU: for each prompt of
# LEN made-up ids ((i * 7919 + 1013) mod 150000 + 300), TRACE_TIEOPS (tieops
# of scripts/gpu/ops_sm70.sh linked against the tracing NVRM with
# TRACE_DATA=1: TRACE_DATA=1 scripts/gpu/trace/link.sh ops70 OUT) records the
# prompt's launches, scripts/gpu/xemu/replay.py runs them with XEMU_ARCH=sm70
# (the Volta macros and HMMA.884) up to the prompt's argmax, the LM head's
# first EMU_CTAS CTAs (default 64), and its logits are compared with the CPU
# engine's (asm-llm --dump-logits, fast mode) over the first EMU_LOGITS
# (default 256): the same argmax, and no logit further than EMU_TOL (default
# 0.02) of the CPU's spread. LEN 1 runs the decode graph; LEN > 1 a chunk
# (the HMMA GEMMs and attention). RUN (default qemu-x86_64 on a host that is
# not x86-64) runs the x86-64 programs. Needs python3 with numpy.
set -u
[ $# -ge 4 ] || { echo "usage: emu_sm70.sh TRACE_TIEOPS CPU MODEL LEN..." >&2; exit 2; }
top=$(cd "$(dirname "$0")/../.." && pwd)
abs() { case $1 in /*) echo "$1" ;; *) echo "$PWD/$1" ;; esac; }
tie=$(abs "$1"); cpu=$(abs "$2"); model=$(abs "$3"); shift 3
[ "$(uname -m)" = x86_64 ] && : "${RUN:=}" || : "${RUN:=qemu-x86_64 -cpu max}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
rc=0
for n in "$@"; do
	d=$tmp/$n; mkdir -p "$d"
	python3 -c "import sys; print(','.join(str((i * 7919 + 1013) % 150000 + 300) for i in range(int(sys.argv[1]))))" "$n" > "$d/ids"
	$RUN "$cpu" -m "$model" --tokens "$(cat "$d/ids")" -n 1 --dump-logits "$d/cpu.f32" -t 4 > "$d/cpu.out" 2> "$d/cpu.err" ||
		{ echo "emu_sm70: $n: the CPU engine failed"; rc=1; continue; }
	( cd "$d" && TIE_MAX_SEQ=${TIE_MAX_SEQ:-1024} $RUN "$tie" "$model" ids "$d/ids" 1 > tie.out 2> tie.err ) ||
		{ echo "emu_sm70: $n: tieops failed"; tail -3 "$d/tie.err"; rc=1; continue; }
	XEMU_ARCH=sm70 python3 "$top/scripts/gpu/xemu/replay.py" "$tie" "$d/trace.bin" --logits "$d/gpu.f32" \
		--head-ctas "${EMU_CTAS:-64}" > "$d/replay.out" 2>&1 ||
		{ echo "emu_sm70: $n: replay failed"; tail -3 "$d/replay.out"; rc=1; continue; }
	python3 - "$d/gpu.f32" "$d/cpu.f32" "${EMU_LOGITS:-256}" "${EMU_TOL:-0.02}" "$n" <<'EOF' || rc=1
import sys
import numpy as np
g = np.fromfile(sys.argv[1], np.float32)[:int(sys.argv[3])]
c = np.fromfile(sys.argv[2], np.float32)[:int(sys.argv[3])]
d = np.abs(g - c).max() / (c.max() - c.min())
ok = g.argmax() == c.argmax() and d <= float(sys.argv[4])
print("emu_sm70: %s tokens: argmax %d / CPU %d, max |diff| %.2e of the spread: %s"
      % (sys.argv[5], g.argmax(), c.argmax(), d, "OK" if ok else "DIFF"))
sys.exit(0 if ok else 1)
EOF
done
exit $rc
