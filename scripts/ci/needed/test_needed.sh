#!/bin/sh
# test_needed.sh -- needed.py leaves a job out only while everything it read is as it was, on a small repository made here:
# what a program, Python, nasm and make itself look at, new files that would be taken ahead of others, and what leaves no
# record at all.  And that following a job costs next to
# nothing, however many threads, calls and folders it has, and never holds it up.  Needs cc, make, nasm, python3, git
set -eu
here=$(cd "$(dirname "$0")" && pwd)
t=$(mktemp -d); trap 'rm -rf "${t:?}"' EXIT
r=$t/r; mkdir -p "$r/scripts/ci" "$r/src" "$r/data" "$r/sub"; cp -R "$here" "$r/scripts/ci/needed"; cd "$r"
unset GITHUB_SHA GITHUB_RUN_ID NEEDED_ALL NEEDED_ON NEEDED_ALSO NEEDED_FROM MAKEFLAGS MAKELEVEL 2> /dev/null || :
export NEEDED_ENTRY=here
printf 'build/\n__pycache__/\n' > .gitignore
printf '%%include "in.inc"\n%%include "deep.inc"\n' > src/a.asm; echo 'dd 1' > src/in.inc; echo 'dd 2' > src/deep.inc
echo 'print(open("data/used").read())' > src/mod.py; printf 'import sys, os\nsys.path.insert(0, "src")\nimport mod, json\nprint(sorted(os.listdir("data")) if len(sys.argv) > 1 else os.path.exists("data/maybe"))\n' > src/run.py
echo used > data/used; echo other > data/other; echo x > README; printf 'all:\n\tcat in.txt\n' > sub/Makefile; echo sub > sub/in.txt; echo t > src/a_test.go; echo a > src/a.go; ln -s ../data/used src/link; ln -s data linked
cat > Makefile <<'M'
FLAGS := -Iinc/ -Isrc/
T := $(wildcard src/*.asm)
export SOME = 1
.PHONY: gobuild gotest one list link dirlink below state within readsmk tool packaged late made history other fails folders threads status
one: build/a.o
	python3 src/run.py
	cat $(T) > /dev/null
build/a.o: $(T)
	mkdir -p build
	nasm -f bin $(FLAGS) -o $@ src/a.asm
# (a stand-in for the go command, which is known by its name.  Not cat: on Ubuntu 26.04 that is one program with many names, and go isn't one)
gobuild:
	mkdir -p build; cp "$$(command -v bash)" build/go; build/go -c 'for f; do while read -r l; do :; done < $$f; done' go src/a_test.go src/a.go
gotest: gobuild
	cat src/a_test.go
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
state:
	git status --porcelain; git -C . status; d=$$(mktemp -d); git init -q $$d; (cd $$d && git log --all && git -C $$d show --stat); rm -r $$d
within:
	cd / && git -C $(CURDIR)/src log --oneline
number:
	git rev-parse HEAD
	git -c log.showsignature=false log -1 --format=%H:%ct
other:
	echo other
readsmk:
	cat Makefile > /dev/null
late: made build/late
	cat build/late
made:
	mkdir -p build; echo x > build/late
FW = $(wildcard $(AWAY)/fw)
packaged:
	echo "$(FW)"
TOOL := $(shell command -v later-tool || echo none)
tool:
	echo $(TOOL)
fails:
	false
folders:
	mkdir -p build; cp src/a.asm build/x.asm; cp src/in.inc src/deep.inc build/
	for i in $$(seq 60); do mkdir -p build/x/y/$$i/z; (cd build && cd x && cd y && test -d $$i && ls $$i nothing > /dev/null 2>&1; cd $$i && cat ../../../../data/used > /dev/null); done
threads: build/threads
	build/threads
build/threads: src/threads.c
	mkdir -p build
	cc -O2 -pthread -o $@ src/threads.c
status:
	exit 7
M
cat > src/threads.c <<'C'
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>
static void *f(void *a) { for (int i = 0; i < 1000000; i++) syscall(SYS_getppid); return a; }
int main(void) { pthread_t t[4]; for (int i = 0; i < 4; i++) pthread_create(t + i, 0, f, 0); for (int i = 0; i < 4; i++) pthread_join(t[i], 0); return access("data/perhaps", 0) == 0; }
C
g() { git -c user.name=t -c user.email=t@t -c commit.gpgsign=false "$@"; }
git init -q; git add -A; g commit -qm one
bad=0; rec=$t/rec/records.json; mkdir "$t/rec"; echo '[]' > "$rec"
learn() { rm -rf build; rm -f "$t/one.json"; python3 scripts/ci/needed/reads.py "$t/one.json" "$1" $2 > "$t/learnt" 2>&1 || :; if [ -f "$t/one.json" ]; then python3 scripts/ci/needed/needed.py merge "$t/rec" "$t/rec" "$t/one.json" > /dev/null; fi; }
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
sed -i 's/echo other/echo else/' Makefile; is skip one one "another target in the Makefile"; back
printf 'M := $(shell echo 1)\n' >> Makefile; is run one one "a line in the Makefile that asks a program"; back
printf 'ifdef NO\n' >> Makefile; is run one one "a Makefile that make can't read"; back
learn readsmk readsmk; is skip readsmk readsmk "a program that reads the Makefile"
printf '# more\n' >> Makefile; is skip one one "a comment in the Makefile"; is run readsmk readsmk "the same, for a program that reads the Makefile"; back
mkdir -p .github/actions/x; echo x > .github/actions/x/action.yml; git add -A; is run one one "an action"; back
NEEDED_ENTRY= is run one one "an entry in the workflow that can't be told"
NEEDED_ENTRY=else is run one one "another entry in the workflow"
echo '# more' >> scripts/ci/needed/README.md; is run one one "what decides it"; back
[ "$(python3 scripts/ci/needed/needed.py table "$rec" src/deep.inc README data/used)" = "$(printf 'src/deep.inc\tone\nREADME\t(no job)\ndata/used\tdirlink, link, list, one')" ] && echo "ok   the table: which jobs read a file" || { echo "FAIL the table: $(python3 scripts/ci/needed/needed.py table "$rec" src/deep.inc README data/used)"; bad=1; }
echo y >> sub/in.txt; is run below below "a file read by a make in another folder"; back
printf '\n' >> sub/Makefile; is run below below "that folder's Makefile"; back
is run one "one X=1" "another argument"; is run one "one env:X=1" "another variable of the environment"
is run other one "another job"
NEEDED_ALL=1 is run one one "all of them asked for"
ImageOS=else is run one one "another kind of machine"
NEEDED_ON=ours is run one one "a machine of our own that believes nobody"
NEEDED_ON=ours NEEDED_ALSO="x ${ImageOS:-?}" is skip one one "one that believes this kind"
learn gobuild gobuild; learn gotest gotest; is skip gobuild gobuild "the go command, nothing changed"
echo >> src/a_test.go; is skip gobuild gobuild "a Go test that the go command alone looked at"; is run gotest gotest "the same, where another program read it"; back
echo >> src/a.go; is run gobuild gobuild "a Go file that is no test"; back
learn history history; is run history history "a job that reads git's history leaves no record"
touch README; learn state state; is skip state state "git status, and git in another repository"
echo >> README; is skip state state "a file that git status alone looks at"; echo n > new; git add -A; is skip state state "a new file, the same"; back
learn within within; is run within within "git's history, asked for from another folder, leaves no record"
learn late late; is run late late "a job of which make -n can't tell"; grep -q "make -n fails" "$t/learnt" || { echo "FAIL the reason: $(cat "$t/learnt")"; bad=1; }
mkdir "$t/later"; printf '#!/bin/sh\n' > "$t/later/later-tool"; chmod +x "$t/later/later-tool"
PATH="$t/later:$PATH" learn tool tool; is skip tool tool "a program that the job's packages bring"
export AWAY="$t/away"; mkdir "$AWAY"; said=$(python3 scripts/ci/needed/reads.py says packaged); touch "$AWAY/fw"
NEEDED_SAYS=$said learn packaged packaged; rm "$AWAY/fw"; is skip packaged packaged "a file outside that the job's packages bring"
NEEDED_SAYS= learn other other; grep -q "make -n fails" "$t/learnt" && is run other other "a job of which make -n could tell nothing before its packages were there" || { echo "FAIL a record without what make says"; bad=1; }
learn fails fails; is run fails fails "a job that failed leaves no record"
mkdir -p build; echo stale > build/a.o; rm -f "$t/one.json"; python3 scripts/ci/needed/reads.py "$t/one.json" stale one > /dev/null 2>&1 || :
if [ -e "$t/one.json" ]; then echo "FAIL a tree that is built already leaves a record"; bad=1; else echo "ok   a tree that is built already leaves no record"; fi
echo 'dd 4' >> src/in.inc; g commit -qam two; is run one one "a second commit"; learn one one; is skip one one "green there too"
g revert --no-edit HEAD > /dev/null; is skip one one "back to what was green before"
for x in '' '{' '[{"job": "one"}]' '[1]'; do printf '%s' "$x" > "$t/broken"; rc=0; python3 scripts/ci/needed/needed.py check "$t/broken" one one > /dev/null 2>&1 || rc=$?; [ $rc != 3 ] || { echo "FAIL a broken record leaves a job out"; bad=1; }; done; echo "ok   a broken record leaves nothing out"
python3 scripts/ci/needed/reads.py "$t/one.json" fails fails > /dev/null 2>&1 && { echo "FAIL a failure's status is lost"; bad=1; } || echo "ok   a failure's status"
# what following costs.  (strace stops every thread at every call: four million took it minutes; and a reader of its lines
# that keeps all the folders it might be in came to 200,000 of them after some mkdir -p, with the job waiting for it)
quick() { # JOB SECONDS WHAT
	rc=0; rm -rf build; rm -f "$t/one.json"; s=$(date +%s); timeout -k 5 60 python3 scripts/ci/needed/reads.py "$t/one.json" "$1" "$1" > "$t/out" 2>&1 || rc=$?
	if [ $rc = 0 ] && [ -f "$t/one.json" ] && [ $(($(date +%s) - s)) -le "$2" ]; then echo "ok   $3"; else echo "FAIL $3: status $rc, $(($(date +%s) - s)) s: $(tail -3 "$t/out")"; bad=1; fi; }
quick threads 15 "threads with four million calls cost nothing"
grep -q '"data/perhaps"' "$t/one.json" || { echo "FAIL what a program with threads looked for isn't seen"; bad=1; }
quick folders 15 "hundreds of changes of folder cost nothing"
grep -q '"data/used"' "$t/one.json" || { echo "FAIL a file by a path from another folder isn't seen"; bad=1; }
# the way out: the job runs all the same, with its own status, and leaves no record
out() { # STATUS WHAT, and what is wrong is in place
	for j in one status; do rc=0; rm -rf build; rm -f "$t/one.json"; timeout -k 5 60 python3 scripts/ci/needed/reads.py "$t/one.json" x $j > "$t/out" 2>&1 || rc=$?
	want=0; [ $j = one ] || want=2; grep -q "without a record\|no record" "$t/out" || [ $j = status ] || rc=none
	if [ "$rc" = $want ] && [ ! -e "$t/one.json" ]; then echo "ok   $1, $j: it runs, without a record"; else echo "FAIL $1, $j: status $rc: $(tail -3 "$t/out")"; bad=1; fi; done; }
c=scripts/ci/needed/trace.c; cp $c "$t/trace.c"; cp scripts/ci/needed/reads.py "$t/reads.py"
CC=false out "no compiler"
echo 'int main(void) { return 125; }' > $c; out "no process can be followed"
printf '%s\n' '#include <unistd.h>' '#include <string.h>' '#include <signal.h>' 'int main(int n, char **v) { (void)n; if (strcmp(v[3], "true")) raise(SIGKILL); execl("'"$t"'/real", "trace", v[1], v[2], v[3], (char *)0); return 125; }' > $c
cc -O2 -o "$t/real" "$t/trace.c"; out "what follows is killed on the way"
sed 's/.0end.0" "1.0.0.0", 1, 10/", 1, 0/' "$t/trace.c" > $c; ! cmp -s $c "$t/trace.c"; out "a trace without its end"; cp "$t/trace.c" $c
sed 's/^MOST = .*/MOST = 2000/' "$t/reads.py" > scripts/ci/needed/reads.py; out "a trace too long"; cp "$t/reads.py" scripts/ci/needed/reads.py
# what the emulator came to: carried from run to run while it is used, and gone some weeks after
k=$(printf %064d 7) l=$(printf %064d 8) o=$(printf %064d 9)
rm -rf "$t/got"; mkdir -p "$t/got/needed-records/memo" "$t/got/reads-a/memo"; echo '[]' > "$t/got/needed-records/records.json"
for x in $k $l $o; do echo $x > "$t/got/needed-records/memo/$x"; done; echo $l > "$t/got/reads-a/memo/$l"; echo new > "$t/got/reads-a/memo/$(printf %064d 5)"; echo no > "$t/got/reads-a/memo/name"
day=$(($(date +%s) / 86400)); echo "{\"$k\": $((day - 3)), \"$l\": $((day - 30)), \"$o\": $((day - 30))}" > "$t/got/needed-records/memo/when"
python3 scripts/ci/needed/needed.py merge "$t/kept" "$t/got" > /dev/null
if [ "$(cd "$t/kept/memo" && echo *)" = "$(printf %064d 5) $k $l when" ] && grep -q "$l\": $day" "$t/kept/memo/when" && grep -q "$k\": $((day - 3))" "$t/kept/memo/when"; then echo "ok   the emulator's memo: used ones stay, old ones go"; else echo "FAIL the emulator's memo: $(cat "$t/kept/memo/when")"; bad=1; fi
# whose records are believed: GitHub's answers from a folder, and the runs whose record arrives
mkdir -p "$t/bin" "$t/api"
cat > "$t/bin/gh" <<'P'
#!/usr/bin/env python3
import io, json, os, re, sys, zipfile
d = json.load(open(os.environ["RUNS"]))
p = sys.argv[2]
if p == "repos/o/r": print(json.dumps({"id": 1, "default_branch": "main"}))
elif "artifacts?" in p:
    print(json.dumps({"artifacts": [{"id": i, "name": "needed-v3-gpu", "expired": False, "workflow_run": {"id": i, "head_branch": r["head_branch"], "head_repository_id": r["head_repository"]["id"]}} for i, r in enumerate(d)]}))
elif p.endswith("/zip"):
    b = io.BytesIO(); z = zipfile.ZipFile(b, "w")
    z.writestr("records.json", json.dumps([{"job": "job-" + d[int(p.split("/")[-2])]["n"], "make": [], "on": "x", "says": "", "files": {}, "folders": {}, "absent": []}])); z.close()
    sys.stdout.buffer.write(b.getvalue())
else: print(json.dumps(d[int(p.split("/")[-1])]))
P
chmod +x "$t/bin/gh"
python3 - > "$t/runs.json" <<'P'
import json
ok = {"head_branch": "main", "event": "push", "status": "completed", "conclusion": "success", "path": ".github/workflows/gpu.yml", "repository": {"id": 1}, "head_repository": {"id": 1}}
print(json.dumps([dict(ok, n=n, **c) for n, c in (
    ("main", {}), ("red", {"conclusion": "failure"}), ("stopped", {"conclusion": "cancelled"}), ("running", {"status": "in_progress", "conclusion": None}),
    ("workflow", {"path": ".github/workflows/other.yml"}), ("request", {"event": "pull_request"}), ("fork", {"head_repository": {"id": 2}}),
    ("mine", {"head_branch": "mine", "event": "pull_request"}), ("theirs", {"head_branch": "theirs"}))]))
P
believes() {  # believes WHAT "THE RUNS" NAME=VALUE...
	w=$1 want=$2; shift 2; rm -rf "$t/f"
	env PATH="$t/bin:$PATH" RUNS="$t/runs.json" GITHUB_REPOSITORY=o/r "$@" python3 scripts/ci/needed/needed.py fetch "$t/f" needed-v3-gpu > "$t/out" 2>&1 || :
	got=$(python3 -c 'import json, sys; print(" ".join(sorted(r["job"][4:] for r in json.load(open(sys.argv[1])))))' "$t/f/records.json")
	if [ "$got" = "$want" ]; then echo "ok   whose records: $w"; else echo "FAIL whose records: $w: '$got', not '$want'"; cat "$t/out"; bad=1; fi
}
believes "main: its own" "main red" GITHUB_REF_TYPE=branch GITHUB_REF_NAME=main GITHUB_HEAD_REF=
believes "a branch: main's and its own" "main mine red" GITHUB_REF_TYPE=branch GITHUB_REF_NAME=mine GITHUB_HEAD_REF=
believes "a pull request: main's and its branch's" "main mine red" GITHUB_REF_TYPE=branch GITHUB_REF_NAME=7/merge GITHUB_HEAD_REF=mine
believes "a tag of a branch's name: main's" "main red" GITHUB_REF_TYPE=tag GITHUB_REF_NAME=mine GITHUB_HEAD_REF=
rm -rf "$t/f"; mkdir -p "$t/from/needed-v3-gpu"; cp "$rec" "$t/from/needed-v3-gpu/records.json"; NEEDED_FROM=$t/from python3 scripts/ci/needed/needed.py fetch "$t/f" needed-v3-gpu > /dev/null
is_there=$(python3 scripts/ci/needed/needed.py table "$t/f/records.json" src/deep.inc); case $is_there in *one) echo "ok   records out of a folder" ;; *) echo "FAIL records out of a folder"; bad=1 ;; esac
rm -rf "$t/f"; if env PATH="$t/bin:$PATH" RUNS="$t/runs.json" GITHUB_REPOSITORY=o/r python3 scripts/ci/needed/needed.py fetch "$t/f" other > /dev/null 2>&1; then echo "FAIL records that no workflow keeps"; bad=1; else echo "ok   records that no workflow keeps"; fi
cat > "$t/entry.py" <<'P'
import sys
sys.path.insert(0, "scripts/ci/needed"); sys.dont_write_bytecode = True
from reads import entry
W = """name: x
env:
  A: 1
jobs:
  first:
    name: one ${{ matrix.what }}
    runs-on: ubuntu-latest
    strategy:
      matrix:
        what: [a, b]
    steps:
      # a comment
      - uses: actions/checkout@v7
      - uses: ./.github/actions/test
        with:
          job: first ${{ matrix.what }}
          make: >-
            this ${{ matrix.what }}
          packages: nasm

  second:
    runs-on: ubuntu-latest
    steps:
      - run: make that
"""
bad = 0
def same(want, what, text, job="first", inputs="nasm"):
    global bad
    got = entry(text, job, inputs) == entry(W, job, "nasm") is not None
    bad |= got != want; print("%s %s" % ("ok  " if got == want else "FAIL", what))
def new(a, b):
    assert W.count(a) == 1; return W.replace(a, b)
same(True, "an entry: another row of its matrix", new("[a, b]", "[a, b, c]"))
same(True, "an entry: another job", new("make that", "make those"))
same(True, "an entry: a comment", new("# a comment", "# another"))
same(False, "an entry: a step", new("checkout@v7", "checkout@v8"))
same(False, "an entry: what the action gets", W, inputs="nasm gcc")
same(False, "an entry: the workflow's env", new("A: 1", "A: 2"))
M = new("# a comment", "- run: x ${{ matrix.what }}"); first = entry(M, "first", ""); M = M.replace("[a, b]", "[a, c]")
bad |= first == entry(M, "first", ""); print("%s an entry: a row, where a step of its own uses it" % ("FAIL" if first == entry(M, "first", "") else "ok  "))
bad |= entry(W, "third", "") is not None; print("%s an entry that isn't there" % ("FAIL" if entry(W, "third", "") else "ok  "))
sys.exit(bad)
P
python3 "$t/entry.py" || bad=1
[ $bad = 0 ] && echo "test_needed: ok" || { echo "test_needed: FAIL"; exit 1; }
