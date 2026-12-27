#!/bin/sh
# test_needed.sh -- needed.py leaves a job out only while everything it read is as it was, on a small repository made here:
# what a program, Python, nasm and make itself look at, new files that would be taken ahead of others, and what leaves no
# record at all.  Needs strace, make, nasm, python3, git
set -eu
here=$(cd "$(dirname "$0")" && pwd)
t=$(mktemp -d); trap 'rm -rf "${t:?}"' EXIT
r=$t/r; mkdir -p "$r/scripts/ci" "$r/src" "$r/data" "$r/sub"; cp -R "$here" "$r/scripts/ci/needed"; cd "$r"
unset GITHUB_SHA GITHUB_RUN_ID NEEDED_ALL MAKEFLAGS MAKELEVEL 2> /dev/null || :
printf 'build/\n__pycache__/\n' > .gitignore
printf '%%include "in.inc"\n%%include "deep.inc"\n' > src/a.asm; echo 'dd 1' > src/in.inc; echo 'dd 2' > src/deep.inc
echo 'print(open("data/used").read())' > src/mod.py; printf 'import sys, os\nsys.path.insert(0, "src")\nimport mod, json\nprint(sorted(os.listdir("data")) if len(sys.argv) > 1 else os.path.exists("data/maybe"))\n' > src/run.py
echo used > data/used; echo other > data/other; echo x > README; printf 'all:\n\tcat in.txt\n' > sub/Makefile; echo sub > sub/in.txt; ln -s ../data/used src/link; ln -s data linked
cat > Makefile <<'M'
FLAGS := -Iinc/ -Isrc/
T := $(wildcard src/*.asm)
export SOME = 1
.PHONY: one list link dirlink below history other fails
one: build/a.o
	python3 src/run.py
	cat $(T) > /dev/null
build/a.o: $(T)
	mkdir -p build
	nasm -f bin $(FLAGS) -o $@ src/a.asm
list:
	python3 src/run.py list
link:
	cat src/link
dirlink:
	cat linked/used
below:
	sh -c 'make -s -C sub'
history:
	git log --oneline
number:
	git rev-parse HEAD
other:
	echo other
fails:
	false
M
g() { git -c user.name=t -c user.email=t@t -c commit.gpgsign=false "$@"; }
git init -q; git add -A; g commit -qm one
bad=0; rec=$t/rec/records.json; mkdir "$t/rec"; echo '[]' > "$rec"
learn() { rm -rf build; rm -f "$t/one.json"; python3 scripts/ci/needed/reads.py "$t/one.json" "$1" $2 > "$t/out" 2>&1 || :; if [ -f "$t/one.json" ]; then python3 scripts/ci/needed/needed.py merge "$t/rec" "$t/rec" "$t/one.json" > /dev/null; fi; }
is() { # run|skip JOB TARGET WHAT
	rc=0; rm -rf build; python3 scripts/ci/needed/needed.py check "$rec" "$2" $3 > "$t/out" 2>&1 || rc=$?
	got=run; [ $rc != 3 ] || got=skip; [ $rc = 0 ] || [ $rc = 3 ] || got="status $rc"
	if [ "$got" = "$1" ]; then echo "ok   $4: $got"; else echo "FAIL $4: $got, not $1: $(cat "$t/out")"; bad=1; fi; }
back() { git reset -q --hard; git clean -qfd; }
is run one one "no record"
for j in one list link dirlink below number; do learn $j $j; done
for j in one list link dirlink below number; do is skip $j $j "$j, nothing changed"; done
echo more >> README; git add -A; is skip one one "a file it doesn't read"; back
echo 'dd 3' >> src/deep.inc; is run one one "an include"; back
echo >> src/mod.py; is run one one "an imported module"; back
echo >> data/used; is run one one "a file a program opens"; is run link link "a file behind a link"; is run dirlink dirlink "a file behind a linked folder"; back
echo >> data/other; is skip one one "a file beside it"; is skip list list "the contents of a file whose name alone was listed"; back
echo n > data/new; git add -A; is run list list "a new name in a folder that it lists"; is skip one one "the same, not listed"; back
echo n > data/maybe; git add -A; is run one one "a file it looked for in vain"; back
mkdir inc; echo 'dd 9' > inc/deep.inc; git add -A; is run one one "a new include ahead of another"; back
echo > src/json.py; git add -A; is run one one "a new module ahead of Python's own"; back
echo 'dd 1' > src/b.asm; git add -A; is run one one "a new source that make's wildcard finds"; back
git rm -q src/in.inc; is run one one "a file gone"; back
chmod +x data/used; git add -A; is run one one "a file's mode"; back
sed -i 's/-Isrc/-DX -Isrc/' Makefile; is run one one "a flag in the Makefile"; is skip link link "the same, for a target without it"; back
sed -i 's/SOME = 1/SOME = 2/' Makefile; is run link link "a variable that make hands on to every program"; back
sed -i 's/echo other/echo else/' Makefile; is skip one one "another target"; back
echo y >> sub/in.txt; is run below below "a file read by a make in another folder"; back
printf '\n' >> sub/Makefile; is run below below "that folder's Makefile"; back
is run one "one X=1" "another argument"; is run one "one env:X=1" "another variable of the environment"
is run other one "another job"
NEEDED_ALL=1 is run one one "all of them asked for"
ImageOS=else is run one one "another kind of machine"
learn history history; is run history history "a job that reads git's history leaves no record"
learn fails fails; is run fails fails "a job that failed leaves no record"
mkdir -p build; echo stale > build/a.o; rm -f "$t/one.json"; python3 scripts/ci/needed/reads.py "$t/one.json" stale one > /dev/null 2>&1 || :
if [ -e "$t/one.json" ]; then echo "FAIL a tree that is built already leaves a record"; bad=1; else echo "ok   a tree that is built already leaves no record"; fi
echo 'dd 4' >> src/in.inc; g commit -qam two; is run one one "a second commit"; learn one one; is skip one one "green there too"
g revert --no-edit HEAD > /dev/null; is skip one one "back to what was green before"
for x in '' '{' '[{"job": "one"}]' '[1]'; do printf '%s' "$x" > "$t/broken"; rc=0; python3 scripts/ci/needed/needed.py check "$t/broken" one one > /dev/null 2>&1 || rc=$?; [ $rc != 3 ] || { echo "FAIL a broken record leaves a job out"; bad=1; }; done; echo "ok   a broken record leaves nothing out"
python3 scripts/ci/needed/reads.py "$t/one.json" fails fails > /dev/null 2>&1 && { echo "FAIL a failure's status is lost"; bad=1; } || echo "ok   a failure's status"
# what the emulator came to: carried from run to run while it is used, and gone some weeks after
k=$(printf %064d 7) l=$(printf %064d 8) o=$(printf %064d 9)
rm -rf "$t/got"; mkdir -p "$t/got/needed-records/memo" "$t/got/reads-a/memo"; echo '[]' > "$t/got/needed-records/records.json"
for x in $k $l $o; do echo $x > "$t/got/needed-records/memo/$x"; done; echo $l > "$t/got/reads-a/memo/$l"; echo new > "$t/got/reads-a/memo/$(printf %064d 5)"; echo no > "$t/got/reads-a/memo/name"
day=$(($(date +%s) / 86400)); echo "{\"$k\": $((day - 3)), \"$l\": $((day - 30)), \"$o\": $((day - 30))}" > "$t/got/needed-records/memo/when"
python3 scripts/ci/needed/needed.py merge "$t/kept" "$t/got" > /dev/null
if [ "$(cd "$t/kept/memo" && echo *)" = "$(printf %064d 5) $k $l when" ] && grep -q "$l\": $day" "$t/kept/memo/when" && grep -q "$k\": $((day - 3))" "$t/kept/memo/when"; then echo "ok   the emulator's memo: used ones stay, old ones go"; else echo "FAIL the emulator's memo: $(cat "$t/kept/memo/when")"; bad=1; fi
[ $bad = 0 ] && echo "test_needed: ok" || { echo "test_needed: FAIL"; exit 1; }
