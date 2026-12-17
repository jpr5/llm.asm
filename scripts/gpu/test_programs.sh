#!/bin/sh
# test_programs.sh -- the graph programs as NASM source (gpu/bm/ops/opg.inc):
#  1. each family (gpu/bm/families/<family>.asm) and tests/gpu/opg/sample.asm
#     (every statement and expression form) assemble with nasm alone, and
#     scripts/gpu/opdump.py reads each back whole (--check);
#  2. the sample's dump is tests/gpu/opg/sample.dump (checked, when it was
#     made, against the bytes of the compiler the macros replaced);
#  3. sources with an error stop nasm with an opg: message.
# Needs nasm and python3.
set -eu
top=$(cd "$(dirname "$0")/../.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
rc=0
asm() { nasm -f bin -I"$top/gpu/bm/ops/" -o "$2" "$1"; }

# 1, 2
n=0
for src in $(grep -l '^%include "opg.inc"' "$top"/gpu/bm/families/*.asm) "$top/tests/gpu/opg/sample.asm"; do
	f=$(basename "$src" .asm)
	asm "$src" "$tmp/$f.opb" || { echo "test_programs: $f does not assemble"; rc=1; continue; }
	python3 "$top/scripts/gpu/opdump.py" --check "$tmp/$f.opb" || { rc=1; continue; }
	echo "assembled, read back whole: $f ($(wc -c < "$tmp/$f.opb" | tr -d ' ') bytes)"
	n=$((n + 1))
done
[ "$n" -ge 3 ] || { echo "test_programs: expected two families and the sample, found $n"; rc=1; }
[ -f "$tmp/sample.opb" ] && python3 "$top/scripts/gpu/opdump.py" "$tmp/sample.opb" > "$tmp/sample.dump"
if cmp -s "$tmp/sample.dump" "$top/tests/gpu/opg/sample.dump"; then echo "sample.dump: same"
else echo "test_programs: sample's dump differs:"; diff "$top/tests/gpu/opg/sample.dump" "$tmp/sample.dump" | head -20; rc=1; fi

# 3. errors: a declaration and a forward graph line in a program that is
# otherwise right
bad() {
	printf '%%include "opg.inc"\nfamily bad 1\ncontext cap=1 per_pos=1 reserve=1\ntensor t "t"\nact a 1\n%s\ngraph forward\n%s\nend\ngraph head\nend\nendfamily\n' "$1" "$2" > "$tmp/bad.asm"
	if asm "$tmp/bad.asm" "$tmp/bad.opb" > "$tmp/bad.log" 2>&1; then
		echo "test_programs: accepted: $1 $2"; rc=1
	elif ! grep -q 'opg: ' "$tmp/bad.log"; then
		echo "test_programs: no opg: message for: $1 $2"; head -3 "$tmp/bad.log"; rc=1
	fi
}
bad 'u32 x = nosuch' ''
bad 'u32 x = 1.5' ''
bad 'f32 x = 1' ''
bad 'u32 x = L' ''
bad 'u32 x = 0 + -1' ''
bad 'u32 x = (1 + 2' ''
bad 'u32 x = 1 + 2)' ''
bad 'u32 x = 1 2' ''
bad 'u32 x = min(1)' ''
bad 'u32 x = 1.0 << 2' ''
bad 'u32 x = meta(@k' ''
bad 'u32 x = 1 ? 2' ''
bad 'u32 x = rows(nosuch)' ''
bad 'tensor u "u" types q9' ''
bad 'state s 1 when' ''
bad 'rope r static theta=1.0' ''
bad '' 'norm in=a out=a weight=nosuch'
bad '' 'norm in=a out=a nosuch=1'
bad '' 'norm in=a out=nosuch'
bad '' 'norm in=a out=a eps=1'
bad '' 'else'
bad '' 'for L in 2'
bad '' 'act y 1'
bad 'norm in=a out=a' ''
[ "$rc" = 0 ] && echo "test_programs: errors refused"
exit $rc
