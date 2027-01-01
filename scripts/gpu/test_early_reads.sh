#!/bin/sh
# test_early_reads.sh [ISA ..]: builds these packs (sm86 sm120 sm90 sm70: all) and holds every kernel in them to early_reads.py
# (tests/exact/gpu/test_early_reads.py).  x86-64 Linux with nasm, GNU ld, make, python3 and numpy.
set -eu
cd "$(dirname "$0")/../.."
[ $# -gt 0 ] || set -- sm86 sm120 sm90 sm70
for i; do
	s=ops_$i.sh
	[ "$i" != sm86 ] || s=ops.sh
	sh "scripts/gpu/$s" > /dev/null
done
exec "${PYTHON:-python3}" tests/exact/gpu/test_early_reads.py "$@"
