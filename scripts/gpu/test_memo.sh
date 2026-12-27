#!/bin/sh
# test_memo.sh -- what replay.py keeps of an emulator run (scripts/gpu/xemu/memo.py), with a small model's trace: make test-gpu-memo
set -eu
cd "$(dirname "$0")/../.."
d=build/gpu/memo
rm -rf $d; mkdir -p $d
sh scripts/gpu/ops.sh > /dev/null
TRACE_DATA=1 sh scripts/gpu/trace/link.sh ops $d/tie > /dev/null
python3 tests/exact/gpu/gen_fam_gguf.py --out $d --only synth-ll-g4.gguf > /dev/null
echo 5,9,11 > $d/ids
(cd $d && TIE_EXACT=t TIE_MAX_SEQ=128 ./tie synth-ll-g4.gguf ids ids 2 > run.log 2>&1) || { tail -5 $d/run.log; exit 1; }
exec python3 scripts/gpu/xemu/test_memo.py $d/tie $d/trace.bin
