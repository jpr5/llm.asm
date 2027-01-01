#!/bin/sh
# test_slots_120.sh -- test_slots.sh's cases on the Blackwell build's launches (scripts/gpu/ops_sm120.sh), without a GPU: its kernels in their sm86 form
# on the emulator.  And pieces of a prompt beside writers in fast mode, which are of 33 tokens or more: on a card whose prompt attention
# gives float32 rows (TIE_FAST=t: read120_rows.inc) and on one that has none, where a prompt is read alone.  With a tie-gpu that is built
# (vfio.sh nvidia-linux; NO_WORKER=1: without): no submit of the container's worker starts a launch twice.
# PART=qwen3 or PART=rest: a half of it.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd); cd "$top"
o=build/gpu/slots120; mkdir -p $o
[ -n "${BUILT:-}" ] || { sh scripts/gpu/ops.sh > $o/ops.log 2>&1; sh scripts/gpu/ops_sm120.sh > $o/ops120.log 2>&1; }
[ -f $o/gg/synth-g4-turns.gguf ] || python3 aarch64/tests/gen_gguf.py --out $o/gg > $o/gg.log
for f in synth-gptoss-q8 synth-ll-g4; do python3 tests/exact/gpu/gen_fam_gguf.py --out $o/gg --only $f.gguf > /dev/null; done
TRACE_DATA=1 TRACE_SMS=82 sh scripts/gpu/trace/link120.sh ops $o/tieops-trace
export CODE=$top/build/gpu/ops/tieops
m=$o/gg/synth-g4-turns.gguf t="python3 scripts/gpu/test_slots.py $o/tieops-trace"
part=${PART:-all}; case $part in all|qwen3|rest) ;; *) echo "test_slots_120.sh: no part $part" >&2; exit 2 ;; esac
if [ $part != rest ]; then
$t $m
$t $m --fast
$t $m --fast 0:5:4,1:70:3@40 0:3:5,0:4:5,2:90:2@45
TIE_FAST=t $t $m --fast 0:5:4,1:70:3@40 0:3:5,0:4:5,2:90:2@45
fi
[ $part != qwen3 ] || { echo "test_slots_120.sh: $part ok"; exit 0; }
TIE_EXACT=t $t $o/gg/synth-gptoss-q8.gguf --alone 0:3:4,0:5:4,1:4:3 0:2:3,0:3:3,0:4:3,0:5:3 0:2:2,0:3:2,0:4:2,0:5:2,0:1:2
$t $o/gg/synth-gptoss-q8.gguf --fast --alone 0:3:4,0:5:4,1:60:3@40
# (Qwen3.5's dense files in fast mode: the file's own blocks times two, four and eight tokens, fast35n_rows.inc)
python3 tests/exact/gpu/gen_fam_gguf.py --out $o/gg --only synth-q35-27b.gguf > /dev/null
TIE_FAST=t $t $o/gg/synth-q35-27b.gguf --fast --alone 0:3:3,0:5:3 0:1:2,0:2:2,0:3:2 0:1:2,0:2:2,0:3:2,0:2:2,0:1:2
# (... and they are what such a pass takes, not a prompt's tiles, with which it's twice as slow and right all the same)
python3 scripts/gpu/test_few_rows.py $o/tieops-trace $o/gg/synth-q35-27b.gguf
# (a piece of a prompt beside writers, on a card that reads prompts in tiles: the head has the rows of those that choose a token and room for no more, whatever the pass has)
python3 tests/exact/gpu/gen_fam_gguf.py --out $o/gg --only synth-q35-w512.gguf > /dev/null
TRACE_GUARD=1 TRACE_DATA=1 TRACE_SMS=82 sh scripts/gpu/trace/link120.sh ops $o/tieops-guard
TIE_FAST=t python3 scripts/gpu/test_slots.py $o/tieops-guard $o/gg/synth-q35-w512.gguf --bounds --fast --alone 0:65:3,0:3:9,1:64:4@64
# (every way to put a pass together has its kernels in this build, for real files' shapes)
python3 scripts/gpu/test_slots_kernels.py build/gpu/ops_sm120/tieops --blackwell
TIE_EXACT=t $t $o/gg/synth-ll-g4.gguf --alone 0:3:4,0:5:4,1:4:3 0:25:6,0:3:5
TIE_FAST=t $t $o/gg/synth-ll-g4.gguf --fast --alone 0:3:4,0:5:4,1:60:3@40
[ -z "${NO_WORKER:-}" ] || exit 0
TRACE_FB_MB=32000 TRACE_SMS=82 sh scripts/gpu/trace/link.sh gpu120 $o/tie-gpu120
QUIET=1 python3 scripts/gpu/test_slots_again.py $o/tie-gpu120 $m
echo "test_slots_120.sh: ok"
