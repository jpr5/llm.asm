#!/bin/sh
# warm.sh -- assembles, side by side, the kernel packs and engines that the GPU workflow's jobs build: with
# scripts/ci/cache ahead of nasm, those jobs then take them from the cache.  What nothing here used goes away.
# `warm.sh check`: nasm itself assembles all of it too, and its bytes have to be the cache's.  Minutes for a pack, so a job
# of its own does that, and nobody waits for it
set -eu
cd "$(dirname "$0")/../../.."
[ -n "${NASM_CACHE:-}" ] || { echo "warm.sh: needs NASM_CACHE" >&2; exit 2; }
mkdir -p "$NASM_CACHE" build/ci-warm
t=build/ci-warm; touch "$t/start"; sleep 1
[ "${1:-}" != check ] || export NASM_CACHE_CHECK="$PWD/$t/checked"
all=
go() { n=$1; shift; ( s=$(date +%s); rc=0; "$@" > "$t/$n.log" 2>&1 || rc=$?; echo "$n: $(($(date +%s) - s)) s"; [ $rc = 0 ] || { echo "$n failed:"; tail -n 20 "$t/$n.log"; }; exit $rc ) & all="$all $!"; }
await() { rc=0; for p in $all; do wait "$p" || rc=1; done; all=; [ $rc = 0 ] || exit 1; }
go audit env PYTHONPATH=tests/exact/gpu:scripts/gpu/xemu python3 -c 'import sys; sys.argv = ["x"]; import audit_exact as a, xemu, xtest; xemu.assemble(a.SRC, (), extra_inc=[xtest.HERE + "/"])'
go ops sh scripts/gpu/ops.sh
go sm120 sh scripts/gpu/ops_sm120.sh
go sm70 sh scripts/gpu/ops_sm70.sh
go gfx10 sh scripts/gpu/ops_gfx10.sh
go gfx11 sh scripts/gpu/ops_gfx11.sh
go gfx12 sh scripts/gpu/ops_gfx12.sh
go cpu make -s inference build/asm-llm build/asm-llm-qwen35
await
# (these build in ops.sh's folders)
go engines sh -c 'sh scripts/gpu/vfio.sh nvidia-linux && sh scripts/gpu/vfio.sh null'
await
# (in the folder of the first ops.sh, and all but one of its objects are the cache's by now)
STATE_HOST=1 sh scripts/gpu/ops.sh > "$t/host.log"
find "$NASM_CACHE" -type f ! -newer "$t/start" -delete
du -sh "$NASM_CACHE"
[ -z "${NASM_CACHE_LOG:-}" ] || cut -d ' ' -f 1 "$NASM_CACHE_LOG" | sort | uniq -c
