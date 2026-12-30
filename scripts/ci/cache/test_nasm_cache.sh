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
printf '%%ifdef __?TIME?__\ndb 1\n%%endif\n' > b/clock.inc; printf '%%include "clock.inc"\n' > e.asm; run plain "the time, in an include" -f bin -Ib/ e.asm
printf '%%defstr H %%!HOME\ndb H\n' > g.asm; run plain "the environment" -f bin g.asm
printf '%%ifenv NASM_CACHE_TEST\ndb 1\n%%else\ndb 2\n%%endif\n' > v.asm; run plain "whether something is in the environment" -f bin v.asm
printf "db ';', __?DATE?__\n" > s2.asm; run plain "the date behind a ; that is a character" -f bin s2.asm
printf 'zz' > b/late; printf "db ';'\nx: db \";\"\n%%define A ';'\nincbin \"late\"\n" > l.asm; run made "a ; that is a character" -f bin -Ib/ l.asm
printf '%%warning hello\ndb 1\n' > w.asm; run plain "one that says something" -f bin w.asm; run plain "and again" -f bin w.asm
printf 'nonsense here\n' > bad.asm
if "$here/nasm" -f bin bad.asm -o bad.o 2> "$t/err"; then echo "FAIL a source with a fault passes"; fail=1
elif ! grep -q 'bad.asm:1: error' "$t/err"; then echo "FAIL a fault without nasm's words"; fail=1; else echo "ok   a source with a fault fails, with nasm's words"; fi
printf 'dd 4\n' > b/four.inc; printf '; ONE: that alone\n%%ifdef ONE\n%%defstr NAME ONE\n%%strcat NAME NAME, ".inc"\n%%include NAME\n%%else\n%%include "deep.inc"\n%%endif\n' > m.asm
run made "a name from a macro, behind an %ifdef of what nobody defines" $F m.asm; run hit "again" $F m.asm
run plain "a name from a macro" $F -DONE=four m.asm
printf '%%include "sets.inc"\n' | cat - m.asm > m2.asm; printf '%%define ONE four\n' > b/sets.inc; run plain "one that an include defines" $F m2.asm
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
# an include that changes while nasm runs: what came out isn't kept under the old one's name
printf 'dd 1\n' > b/moves.inc; printf 'bits 64\n%%include "moves.inc"\n' > mv.asm
printf '#!/bin/sh\necho "dd 2" > "%s/w/b/moves.inc"\nexec "%s" "$@"\n' "$t" "$real" > "$t/slow"; chmod +x "$t/slow"
NASM_REAL="$t/slow" "$here/nasm" -f bin -Ib/ mv.asm -o mv.o
printf 'dd 1\n' > b/moves.inc; NASM_REAL="$t/slow" "$here/nasm" -f bin -Ib/ mv.asm -o mv.o 2> /dev/null
case $(last) in hit) echo "FAIL what was made of a changed include is kept for the one before"; fail=1 ;; *) echo "ok   an include that changes meanwhile: not kept" ;; esac
# sums that Python and nasm read differently, in a long source: the same bytes as nasm's, or its error
n=0
for e in '1 << (3) + 70' '1 << (3 | 64)' '1 << (2) * 40' '1 << ((3) + 64)' '0x8000000000000000 >> (1 | 64)' '1 << 3 | 64' '(1 << 3) * 40' '-8 / 2' '~0 >> 60' '1 << ((5))' '7 - 2 - 1' '6 ^ 3 & 1 | 8' \
	'3 + (((3) & 15) < 2 && ((7 & 7) != 7 || 1 != 0)) * 5' '(1 < 2) + (2 <= 2) * 2 + (3 > 4) * 4 + (4 >= 5) * 8 + (5 == 5) * 16 + (5 != 5) * 32 + (1 = 1) * 64' '-1 < 1' '0x8000000000000000 < 1' \
	'1 ? 5 : 6' '(0 ? 1 : 0 ? 2 : 3) + 4' '6 && 3 || 0' '4 || 0' '!5 + !0' '1 | 2 == 2' '8 & 12 > 3' '1 + 2 << 3' '-1 / 3' '7 / 0' '1 << 63 >> 63' '5 <> 4' '1 ^^ 1' \
	'0x1ffffffffffffffff' '18446744073709551616' '2**3' '010' '-1 >> 4 << 2'; do
	n=$((n + 1)); { python3 "$here/long_source.py"; echo " dq $e"; } > "sum$n.i"
	a=0; "$real" -Werror -f elf64 "sum$n.i" -o ref.o 2> /dev/null || a=1
	b=0; "$here/nasm" -Werror -f elf64 "sum$n.i" -o out.o 2> /dev/null || b=1
	if [ $a = $b ] && { [ $a = 1 ] || cmp -s ref.o out.o; }; then echo "ok   $e in a long source: as nasm has it"; else echo "FAIL $e in a long source (nasm $a, here $b)"; fail=1; fi
	rm "sum$n.i"
done
{ python3 "$here/long_source.py"; printf '; a comment that goes on \\\n dq 5\n'; } > cont.i; run made "a line that goes on in the next one, long" -f elf64 cont.i; rm cont.i
python3 "$here/long_source.py" > dbg.i; run made "with line numbers for a debugger, long" -f elf64 -g dbg.i; rm dbg.i
# two at once of one long source: it stays what it was
python3 "$here/long_source.py" > two.i; cp two.i two.was; rm -rf "$t/cache"; mkdir "$t/cache"
"$here/nasm" -f elf64 two.i -o two1.o & "$here/nasm" -f elf64 -DX two.i -o two2.o & "$here/nasm" -f elf64 -DY two.i -o two3.o & wait
if cmp -s two.i two.was && [ ! -e two.i.long ] && cmp -s two1.o two2.o && cmp -s two1.o two3.o; then echo "ok   three at once of one long source"; else echo "FAIL three at once of one long source"; fail=1; fi
# and one that comes while the short text stands in the source's place waits, and reads the source itself
printf '#!/bin/sh\nsleep 2\nexec "%s" "$@"\n' "$real" > "$t/slow"; rm -rf "$t/cache"; mkdir "$t/cache"; : > "$t/log"
NASM_REAL="$t/slow" "$here/nasm" -f elf64 two.i -o two1.o & sleep 1; NASM_REAL="$t/slow" "$here/nasm" -f elf64 -DX two.i -o two2.o & wait
if cmp -s two.i two.was && cmp -s two1.o two2.o && [ "$(grep -c '^made ' "$t/log")" = 2 ]; then echo "ok   one that comes in the middle of another"; else echo "FAIL one that comes in the middle of another"; fail=1; fi
# a long source out of nasm -E, whose constants the cache works out itself: the same object, and the source as it was
python3 "$here/long_source.py" > long.i; cp long.i long.was
run made "a long source, folded" -f elf64 long.i
grep -q '^folded long.i' "$t/log" || { echo "FAIL the long source was not folded: $(tail -n 2 "$t/log")"; fail=1; }
cmp -s long.i long.was && [ ! -e long.i.long ] || { echo "FAIL the long source is not as it was"; fail=1; }
# the nightly run's check: right bytes pass, and wrong ones in the cache are an error
rm -rf "$t/cache"; mkdir "$t/cache"
if NASM_CACHE_CHECK="$t/looked" "$here/nasm" -f elf64 long.i -o out.o && [ "$(last)" = checked ]; then echo "ok   checked against nasm: the same"; else echo "FAIL the check of right bytes: $(tail -n 1 "$t/log")"; fail=1; fi
if NASM_CACHE_CHECK="$t/looked" "$here/nasm" -f elf64 long.i -o out.o && [ "$(tail -n 1 "$t/log" | cut -d ' ' -f 1,2)" = "checked before" ]; then echo "ok   and once is enough"; else echo "FAIL checked twice: $(tail -n 1 "$t/log")"; fail=1; fi
[ ! -e long.i.data ] || { echo "FAIL the numbers' file is still there"; fail=1; }
for f in "$t"/cache/*/*.out; do printf x >> "$f"; done
if NASM_CACHE_CHECK="$t/looked" "$here/nasm" -f elf64 long.i -o out.o 2> "$t/err" || ! grep -q 'other bytes' "$t/err"; then echo "FAIL wrong bytes pass the check"; fail=1; else echo "ok   checked against nasm: wrong bytes are an error"; fi
mkdir "$t/ro"; : > "$t/ro/file"
"$real" $F s.asm -o ref.o
if NASM_CACHE="$t/ro/file" "$here/nasm" $F s.asm -o out.o && cmp -s out.o ref.o; then echo "ok   a cache that can't be written: nasm's bytes"; else echo "FAIL a cache that can't be written"; fail=1; fi
[ $fail = 0 ] && echo "test_nasm_cache: ok ($n outputs compared with nasm's)" || { echo "test_nasm_cache: FAIL"; exit 1; }
