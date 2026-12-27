#!/bin/sh
# test_nasm_cache.sh -- scripts/ci/cache/nasm gives nasm's own bytes, from its cache only while every input is the same:
# a changed include, a changed include of an include, an incbin, a new file ahead of an include, a define, another nasm,
# another folder; what it must not keep; and a run in a new folder each time, as the Python tests assemble
set -eu
here=$(cd "$(dirname "$0")" && pwd)
real=$(command -v nasm); case $real in "$here"/*) echo "test_nasm_cache: nasm itself has to come first on the PATH" >&2; exit 2 ;; esac
t=$(mktemp -d); trap 'rm -rf "${t:?}"' EXIT
mkdir "$t/w" "$t/w/a" "$t/w/b"; cd "$t/w"
# (tests in /tmp count as a folder of one run: here they are not, but in the last part)
export NASM_CACHE="$t/cache" NASM_CACHE_LOG="$t/log" NASM_REAL="$real"; mkdir "$NASM_CACHE"
fail=0; n=0
last() { tail -n 1 "$t/log" | cut -d ' ' -f 1; }
run() { # WANT WHAT ARGS..: the same bytes as nasm's, and it was a hit, made or plain
	want=$1 what=$2; shift 2; n=$((n + 1)); rm -f out.o ref.o
	"$real" "$@" -o ref.o 2> /dev/null || :; "$here/nasm" "$@" -o out.o 2> /dev/null || :
	if ! cmp -s out.o ref.o; then echo "FAIL $what: other bytes than nasm's"; fail=1
	elif [ "$(last)" != "$want" ]; then echo "FAIL $what: $(tail -n 1 "$t/log"), not $want"; fail=1
	else echo "ok   $what: $want"; fi
}
printf 'dd 7\n' > b/deep.inc; printf '%%include "deep.inc"\ndd 1\n' > b/x.inc; printf 'abcd' > b/data
printf 'bits 64\n%%include "x.inc"\nincbin "data"\n%%ifdef MORE\ndd 9\n%%endif\n' > s.asm
F="-f elf64 -Ia/ -Ib/"
run made "the first time" $F s.asm
run hit "again" $F s.asm
printf 'dd 2\n' >> b/x.inc; run made "an include changed" $F s.asm
printf 'dd 8\n' > b/deep.inc; run made "an include of an include changed" $F s.asm
printf 'wxyz' > b/data; run made "a file of incbin changed" $F s.asm
run hit "again" $F s.asm
printf 'abcd' > b/data; run hit "and back" $F s.asm
printf 'dd 3\n' > a/x.inc; run made "a new file ahead of an include" $F s.asm
rm a/x.inc; run hit "and gone again" $F s.asm
run made "a define" $F -DMORE s.asm
run made "another format" -f elf32 -Ia/ -Ib/ s.asm
printf 'dd 5\n' >> s.asm; run made "the source changed" $F s.asm
printf 'db __DATE__\n' > d.asm; run plain "the date" -f bin d.asm
printf 'db __?TIME?__\n' > b/clock.inc; printf '%%include "clock.inc"\n' > e.asm; run plain "the time, in an include" -f bin -Ib/ e.asm
printf '%%defstr H %%!HOME\ndb H\n' > g.asm; run plain "the environment" -f bin g.asm
printf '%%warning hello\ndb 1\n' > w.asm; run plain "one that says something" -f bin w.asm; run plain "and again" -f bin w.asm
printf 'nonsense here\n' > bad.asm
if "$here/nasm" -f bin bad.asm -o bad.o 2> "$t/err"; then echo "FAIL a source with a fault passes"; fail=1
elif ! grep -q 'bad.asm:1: error' "$t/err"; then echo "FAIL a fault without nasm's words"; fail=1; else echo "ok   a source with a fault fails, with nasm's words"; fi
printf '#!/bin/sh\nexec "%s" "$@"\n' "$real" > "$t/other"; chmod +x "$t/other"
NASM_REAL="$t/other" run made "another nasm" $F s.asm
# a new folder in each run, with a map of the symbols (scripts/gpu/xemu/xemu.py assemble)
for i in 1 2; do
	d=$(mktemp -d /tmp/nasm-cache-test.XXXXXX); printf '[map symbols %s/k.map]\nbits 64\nstart:\n%%include "x.inc"\nend_:\n' "$d" > "$d/k.asm"
	"$here/nasm" -f bin -o "$d/k.bin" "-I$t/w/b/" "$d/k.asm"; cp "$d/k.bin" "$t/k$i"; grep -E '(start|end_)$' "$d/k.map" > "$t/m$i"; w=$(last); rm -r "$d"
	[ "$w" = "$( [ $i = 1 ] && echo made || echo hit)" ] || { echo "FAIL a new folder, run $i: $w"; fail=1; }
done
if cmp -s "$t/k1" "$t/k2" && cmp -s "$t/m1" "$t/m2" && [ -s "$t/m1" ]; then echo "ok   a new folder each time: the same code and symbols, from the cache"; else echo "FAIL a new folder each time"; fail=1; fi
for i in 1 2; do
	d=$(mktemp -d /tmp/nasm-cache-test.XXXXXX); echo "db $i" > "$d/own.inc"; printf '%%include "%s/own.inc"\n' "$d" > "$d/k.asm"
	"$here/nasm" -f bin -o "$d/k.bin" "$d/k.asm"; [ "$(od -An -tu1 "$d/k.bin" | tr -d ' ')" = $i ] || { echo "FAIL an include in a folder of this run"; fail=1; }
	(cd "$d" && printf '%%include "own.inc"\n' > k.asm && "$here/nasm" -f bin -o k.bin k.asm && [ "$(od -An -tu1 k.bin | tr -d ' ')" = $i ]) || { echo "FAIL the same without its path"; fail=1; }
	rm -r "$d"
done
echo "ok   includes in a folder of this run"
# (a number that doesn't fit is an error under -Werror, also in a long source)
export NASM_CACHE_LONG=500000
{ python3 "$here/long_source.py"; echo ' dd 0x1ffffffff'; } > over.i
if "$here/nasm" -Werror -f elf64 over.i -o over.o 2> "$t/err"; then echo "FAIL a number too large for dd passes in a long source"; fail=1
elif grep -q 'over.i.*exceeds bounds\|exceeds bounds' "$t/err"; then echo "ok   a number too large for dd is an error, in a long source too"; else echo "FAIL $(head -2 "$t/err")"; fail=1; fi
rm over.i
# a long source out of nasm -E, whose constants the cache works out itself: the same object, and the source as it was
python3 "$here/long_source.py" > long.i; cp long.i long.was
run made "a long source, folded" -f elf64 long.i
grep -q '^folded long.i' "$t/log" || { echo "FAIL the long source was not folded: $(tail -n 2 "$t/log")"; fail=1; }
cmp -s long.i long.was && [ ! -e long.i.long ] || { echo "FAIL the long source is not as it was"; fail=1; }
# the nightly run's check: right bytes pass, and wrong ones in the cache are an error
rm -rf "$t/cache"; mkdir "$t/cache"
if NASM_CACHE_CHECK=1 "$here/nasm" -f elf64 long.i -o out.o && [ "$(last)" = checked ]; then echo "ok   checked against nasm: the same"; else echo "FAIL the check of right bytes: $(tail -n 1 "$t/log")"; fail=1; fi
for f in "$t"/cache/*/*.out; do printf x >> "$f"; done
if NASM_CACHE_CHECK=1 "$here/nasm" -f elf64 long.i -o out.o 2> "$t/err" || ! grep -q 'other bytes' "$t/err"; then echo "FAIL wrong bytes pass the check"; fail=1; else echo "ok   checked against nasm: wrong bytes are an error"; fi
mkdir "$t/ro"; : > "$t/ro/file"
"$real" $F s.asm -o ref.o
if NASM_CACHE="$t/ro/file" "$here/nasm" $F s.asm -o out.o && cmp -s out.o ref.o; then echo "ok   a cache that can't be written: nasm's bytes"; else echo "FAIL a cache that can't be written"; fail=1; fi
[ $fail = 0 ] && echo "test_nasm_cache: ok ($n outputs compared with nasm's)" || { echo "test_nasm_cache: FAIL"; exit 1; }
