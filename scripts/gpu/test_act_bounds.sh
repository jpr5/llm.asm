#!/bin/sh
# test_act_bounds.sh -- trace/test_act_bounds.py on tieops (scripts/gpu/ops.sh)
# linked against the tracing NVRM: a prompt chunk's matrix products end inside
# their activation's buffer; and the tracing NVRM stops an engine that makes the
# GPU fetch code past the end of its buffer (TRACE_SHORT). No GPU; x86-64 Linux; needs nasm, GNU ld, make,
# python3 with numpy (the small models it writes).
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
out=$top/build/gpu/bounds
mkdir -p "$out"
sh "$top/scripts/gpu/ops.sh" > "$out/ops.log" 2>&1 || { tail -20 "$out/ops.log"; exit 1; }
sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-trace" > /dev/null
TRACE_SHORT=1 sh "$top/scripts/gpu/trace/link.sh" ops "$out/tieops-short" > /dev/null
exec python3 "$top/scripts/gpu/trace/test_act_bounds.py" "$out/tieops-trace" "$out/tieops-short"
