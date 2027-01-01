#!/bin/sh
# test_code_sums.sh -- the sum beside a block's 8-bit codes is the codes' own, in every engine (tests/exact/gpu/test_code_sums.py), and the planted
# mistake.  Without a GPU: the launches of the sm86, sm120 and sm70 packs on the SASS emulator.  x86-64 Linux; needs nasm, GNU ld, make, python3 with numpy
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd); cd "$top"
o=build/gpu/code_sums; mkdir -p "$o"
for m in ll-g4 q35-g4 gm-g16; do python3 tests/exact/gpu/gen_fam_gguf.py --out "$o" --only "synth-$m.gguf"; done > "$o/files.log"
sh scripts/gpu/ops.sh > "$o/86.log" 2>&1 || { tail -20 "$o/86.log"; exit 1; }
for p in 120 70; do sh "scripts/gpu/ops_sm$p.sh" > "$o/$p.log" 2>&1 || { tail -20 "$o/$p.log"; exit 1; }; done
TRACE_DATA=1 sh scripts/gpu/trace/link.sh ops "$o/tieops86" > /dev/null
TRACE_DATA=1 TRACE_SMS=82 sh scripts/gpu/trace/link120.sh ops "$o/tieops120" > /dev/null
TRACE_DATA=1 sh scripts/gpu/trace/link.sh ops70 "$o/tieops70" > /dev/null
python3 tests/exact/gpu/test_code_sums.py
python3 tests/exact/gpu/test_code_sums.py --planted
