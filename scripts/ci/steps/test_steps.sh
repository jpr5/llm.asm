#!/bin/sh
# test_steps.sh -- a line of a recipe is left out only while everything that it took is as it was, on a small repository made here:
# sources, a built program, folders, names that weren't there, git, the environment; what it said and made is there again; and a
# line of which that can't be told runs each time.  Linux, with cc, make, git, python3.  Half a minute
set -eu
here=$(cd "$(dirname "$0")" && pwd)
t=$(realpath "$(mktemp -d)"); trap 'rm -rf "${t:?}"' EXIT
unset MAKEFLAGS MAKELEVEL STEPS STEPS_ROOT STEPS_ON STEPS_BIN NEEDED_STEP
export HOME="$t/home"; mkdir "$HOME"            # (what somebody has installed for himself is no part of this)
export STEPS_STORE="$t/store" STEPS_MIN=0 GIT_CONFIG_GLOBAL=/dev/null
python3 "$here/steps.py" install "$t/bin" > /dev/null
PATH="$t/bin:$PATH"
r=$t/a/src; mkdir -p "$r/scripts/ci/needed" "$r/src" "$r/data"; cd "$r"; cp "$here/../needed/reads.py" scripts/ci/needed/
printf 'build/\n__pycache__/\n' > .gitignore
printf '#include <stdio.h>\nint main(void) { puts("one"); return 0; }\n' > src/p.c
echo used > data/used; echo other > data/other; ln -s used data/link
cat > Makefile <<'M'
.PHONY: slashes looks nameless stands kinds said two both red place left asks list maybe hist stat folder gone sub env slow alone moved itself account cached linked holds other otherlink meant
build/p: src/p.c
	mkdir -p build && gcc -O1 -o $@ src/p.c
FLAG = -a
# one line with everything that a test's result hangs on: its own code and a module of it, the program, its data, a model file, an option, the
# environment, an emulator that came with no package
kinds: build/p build/model
	@python3 src/t.py $(FLAG) build/p data/used build/model
build/model: src/make-model
	@mkdir -p build; sh src/make-model > build/model
said: build/p
	@build/p; cat data/link; echo to stderr >&2
two: build/p
	@build/p > build/two.txt; ln -sf two.txt build/two.link; mkdir -p build/d/e; echo x > build/d/e/f; chmod 750 build/two.txt
	@cat build/two.link build/d/e/f
red: build/p
	@build/p; exit 3
place:
	@mkdir -p build; echo x >> build/grows
left:
	@echo x > ../left
asks:
	@curl --version > /dev/null
itself:
	@python3 -c 'import http.server, subprocess, threading; s = http.server.HTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler); threading.Thread(target=s.serve_forever, daemon=True).start(); print(subprocess.run(["curl", "-s", "http://127.0.0.1:%d/data/used" % s.server_port], capture_output=True).stdout)'
account:
	@id -un > /dev/null; python3 -c 'import site, sys; print(any("/.local/" in p for p in sys.path))'
cached:
	@mkdir -p "$$NASM_CACHE" build; cat data/used > "$$NASM_CACHE/x"; cp "$$NASM_CACHE/x" build/cached
linked: build/p
	@ln -sfn $$PWD/build/p build/prog
holds: build/p
	@echo "exec $$PWD/build/p" > build/run.sh
other:
	@cat $$(cat data/where)/src/data/used
otherlink:
	@build/prog
meant:
	@cat $(THEIRS)/src/data/used
stands:
	@PATH=$$PWD/data:$$PATH; curl
list:
	@ls data
maybe:
	@[ ! -e data/new ] || echo there
nameless:
	@python3 -c 'import tempfile; f = tempfile.TemporaryFile(); f.write(b"x"); print(open("data/used").read())'
slashes:
	@cat /$$PWD/data/used; [ ! -e //no/such ] && mkdir -p build && ls /$$PWD/data > build/names
looks:
	@command -v no-such-program || cat data/used
hist:
	@git log --oneline | wc -l
stat:
	@git status --porcelain -uno
folder: build/p
	@rm -rf build/f; mkdir build/f; build/p > build/f/one
gone:
	@mkdir -p build; rm -f build/stale
sub:
	@$(MAKE) --no-print-directory said
env:
	@echo "$$SOME"
alone:
	@PATH=$$PWD/data:$$PATH; strace 
moved:
	@mkdir -p build; echo new > build/m.new; mv build/m.new build/m
M
printf '#!/bin/sh\n' > data/curl; cp data/curl data/strace; chmod +x data/curl data/strace
printf 'import helper, os, subprocess, sys\nprint(helper.WORD, os.environ.get("MODE"), subprocess.run([os.environ.get("EMU", "env"), sys.argv[2]], capture_output=True).stdout, *(open(f).read() for f in sys.argv[3:]))\n' > src/t.py
echo 'WORD = 1' > src/helper.py; echo 'echo weights' > src/make-model
mkdir "$t/emu"; printf '#!/bin/sh\nexec "$@"\n' > "$t/emu/emulate"; chmod +x "$t/emu/emulate"
git init -q; git add -A; git -c user.name=t -c user.email=t@t -c commit.gpgsign=false commit -qm one
bad=0
ran() { # runs|left TARGET WHAT [NAME=VALUE ..]
	want=$1 x=$2 w=$3; shift 3; rc=0
	echo > "$STEPS_STORE/log.tsv"
	make -s "$x" "$@" > "$t/out" 2> "$t/err" || rc=$?
	got=runs; ! tail -n 1 "$STEPS_STORE/log.tsv" | grep -q '	left out	' || got=left        # (the last line's: those before it build what it needs)
	if [ "$got" = "$want" ]; then echo "ok   $w: $got"; else echo "FAIL $w: $got, not $want"; cat "$t/err"; bad=1; fi; }
has() { if [ "$(cat "$1")" = "$(printf "$2")" ]; then echo "ok   $3"; else echo "FAIL $3: $(cat "$1")"; bad=1; fi; }
back() { git reset -q --hard; git clean -qfd; }
make -s build/p > /dev/null
ran runs said "a test, the first time"; ran left said "nothing changed"
has "$t/out" 'one\nused' "what it said is said again"; grep -q 'to stderr' "$t/err" && echo "ok   on stderr too" || { echo "FAIL its stderr"; bad=1; }
printf '/* a comment */\n' >> src/p.c; ran left said "a source with a comment more: the program is the same"
sed -i 's/one/two/' src/p.c; ran runs said "a source that makes another program"; has "$t/out" 'two\nused' "with its new answer"; ran left said "that one, again"
back
export EMU="$t/emu/emulate"
ran runs kinds "a test with all that it hangs on"; ran left kinds "nothing changed"
echo '# more' >> src/t.py; ran runs kinds "the test's own code"; back
echo 'WORD = 2' > src/helper.py; ran runs kinds "a module of the test"; back
sed -i 's/one/three/' src/p.c; ran runs kinds "the program that it tests"; back
echo more >> data/used; ran runs kinds "its data"; back
echo 'echo other weights' > src/make-model; ran runs kinds "its model"; back
ran runs kinds "its options" FLAG=-b
MODE=x ran runs kinds "its environment"
sed -i 's/exec/exec env/' "$t/emu/emulate"; ran runs kinds "the emulator"; ran left kinds "that one, again"
STEPS_CPU=other ran runs kinds "another processor"
ran left kinds "all as it was"; unset EMU
back; ran left said "back to the first program"; has "$t/out" 'one\nused' "with the first answer"
echo more >> data/used; ran runs said "a file behind a link"; back
ln -sf other data/link; ran runs said "a link that leads elsewhere"; back
echo more >> data/other; ran left said "a file beside it"; back
rm -rf build; ran left said "a tree with nothing built"; [ -x build/p ] && echo "ok   its program is there again" || { echo "FAIL no program"; bad=1; }
ran runs two "a line that makes files"; rm -rf build/two.txt build/two.link build/d; echo stale > build/two.txt; ran left two "again, with them gone or stale"
has "$t/out" 'one\nx' "the line behind it has them"; [ "$(stat -c %a build/two.txt) $(readlink build/two.link)" = "750 two.txt" ] && echo "ok   mode and link" || { echo "FAIL mode or link"; bad=1; }
ran runs red "a line that fails"; [ $rc != 0 ] || bad=1; ran runs red "it runs each time"
ran runs place "a file changed in place"; ran runs place "it runs each time"
ran runs left "a file left outside of the checkout"; ran runs left "it runs each time"
ran runs asks "a program that asks others"; ran runs asks "it runs each time"
ran runs itself "a curl to a server of the test's own"; ran left itself "again"; echo changed > data/used; ran runs itself "what that server gives has changed"; back
ran runs account "a test's Python"; mkdir -p "$HOME/.local/lib/$(python3 -c 'import sys; print("python%d.%d" % sys.version_info[:2])')/site-packages"; ran left account "somebody has packages of his own"
export NASM_CACHE="$t/nc"; ran runs cached "a cache outside of the checkout"; ran left cached "again"; echo changed > data/used; ran runs cached "what went into it has changed"; back; unset NASM_CACHE
ran runs stands "a stand-in for one, which a test has"; ran left stands "again"
ran runs list "a listed folder"; echo changed > data/used; ran left list "a file in it changed"; echo n > data/new; git add data/new; ran runs list "a new name in it"; back
ran runs maybe "a name that isn't there"; ran left maybe "the same"; echo n > data/new; ran runs maybe "it is there now"; rm data/new
ran runs nameless "a file without a name"; ran left nameless "again"
ran runs hist "git's history"; ran left hist "the same commit"; git -c user.name=t -c user.email=t@t -c commit.gpgsign=false commit -q --allow-empty -m two; ran runs hist "another commit"
ran runs stat "git status"; ran left stat "the same"; echo >> data/other; ran runs stat "a file that git status alone looks at"; back
ran runs folder "a folder made anew"; echo stale > build/f/old; ran left folder "with something old in it"; [ "$(ls build/f)" = one ] && echo "ok   the old is gone" || { echo "FAIL the old file stays"; bad=1; }
ran runs gone "a file that it removes, not there"; echo x > build/stale; ran runs gone "there now"; echo x > build/stale; ran left gone "there again"; [ ! -e build/stale ] && echo "ok   it is removed" || { echo "FAIL it stays"; bad=1; }
ran left sub "a make inside of make"
ran runs env "the environment" ; SOME=1 ran runs env "another variable"; ran left env "the first again"
ran runs moved "a file made under another name"; rm build/m; ran left moved "again"; has build/m new "it is there"
ran runs alone "a program that follows others"; ran runs alone "it runs each time"
STEPS=off ran runs said "switched off"
STEPS=check ran runs said "checked: it runs all the same"; grep -q 'would be left out' "$STEPS_STORE/log.tsv" && echo "ok   and that is written down" || { echo "FAIL the check"; bad=1; }
# another checkout of the same: what is green in one is green in the other
mkdir "$t/b"; git clone -q "$r" "$t/b/src"; cd "$t/b/src"; ran left said "another checkout"; has "$t/out" 'one\nused' "with its answer"; cd "$r"
ran runs slashes "a path that begins with two slashes"; ran left slashes "the same"; echo more >> data/used; ran runs slashes "the file behind it"; back
# what names its checkout by the full path isn't put back into another one, and a test that used another run's program is red
W="$t/wk"; mkdir -p "$W/a" "$W/b"; git clone -q "$r" "$W/a/src"; git clone -q "$r" "$W/b/src"; export STEPS_WORK="$W"
cd "$W/a/src"; ran runs linked "a link by its full path"; ran runs linked "it runs each time"; ran runs holds "a script with a full path in it"; ran runs holds "it runs each time"
cd "$W/b/src"; ran runs linked "in another checkout"; [ "$(readlink build/prog)" = "$W/b/src/build/p" ] && echo "ok   it leads to its own program" || { echo "FAIL it leads to $(readlink build/prog)"; bad=1; }
ran runs holds "the script, too"; has build/run.sh "exec $W/b/src/build/p" "it has its own path"
ran runs otherlink "its own program by that link"; [ $rc = 0 ] || { echo "FAIL $rc"; bad=1; }
ln -sfn "$W/a/src/build/p" build/prog; ran runs otherlink "another run's program by a link"
[ $rc != 0 ] && grep -q "RED: this line used $W/a/src/build/p" "$t/err" && echo "ok   that is red" || { echo "FAIL another run's program is green"; cat "$t/err"; bad=1; }
echo "$W/a" > data/where; ran runs other "another run's file"; [ $rc != 0 ] && echo "ok   that is red" || { echo "FAIL another run's file is green"; bad=1; }; git checkout -q . ; rm -f data/where
ran runs meant "another folder that the line names" THEIRS="$W/a"; [ $rc = 0 ] && echo "ok   that is meant" || { echo "FAIL it is red"; bad=1; }
cd "$r"; unset STEPS_WORK
# of the machine's own: a program that isn't there, and the bytes of one that is
ran runs looks "a program that the machine doesn't have"; ran left looks "the same"
other() { python3 - "$STEPS_STORE" "$1" "$2" <<'P'
import glob, json, sys
n = 0
found = glob.glob(sys.argv[1] + "/k/*/*.json")
assert found
for p in found:
    r = json.load(open(p))
    if "no-such-program" in r["line"]:
        m = r["machine"]
        k = next((k for k in m if k.endswith(sys.argv[2]) and (sys.argv[3] == "there" or m[k][0] == "file")), None)
        if not k:
            continue
        n += 1
        if sys.argv[3] == "there":
            m["/usr/bin/env"] = m.pop(k)
        else:
            m[k][1] = "0" * 64
        json.dump(r, open(p, "w"))
assert n
P
}
other /no-such-program there; ran runs looks "it has one now"; ran left looks "again"
other /cat changed; ran runs looks "another cat"; ran left looks "again"
# another machine's store: its records hold here, and nothing else comes in with them
ran left said "before they are given"; python3 "$t/bin/steps.py" give 0 > "$t/given"; old=$STEPS_STORE; export STEPS_STORE="$t/store2"; mkdir "$STEPS_STORE"
ran runs said "a new machine"; rm -rf "${STEPS_STORE:?}/k" "${STEPS_STORE:?}/b"; python3 "$t/bin/steps.py" take there < "$t/given" > /dev/null
rm -rf build; ran left said "with the records of the other one"; has "$t/out" 'one\nused' "and its answer"
grep -q "on there" "$t/err" && echo "ok   it says where" || { echo "FAIL where"; bad=1; }
python3 "$t/bin/steps.py" give 0 > "$t/more"; tar -tzf "$t/more" > "$t/list"; [ ! -s "$t/list" ] && echo "ok   what was taken isn't given on" || { echo "FAIL given on"; bad=1; }
python3 - "$t/bad" <<'P'
import io, sys, tarfile
t = tarfile.open(sys.argv[1], "w:gz")
for n, b in ("b/ab/" + "ab" * 32, b"not what it says"), ("k/../../out", b"x"), ("k/" + "0" * 32 + "/../../../out", b"x"):
    i = tarfile.TarInfo(n)
    i.size = len(b)
    t.addfile(i, io.BytesIO(b))
t.close()
P
python3 "$t/bin/steps.py" take bad < "$t/bad" > /dev/null
[ ! -e "$STEPS_STORE/b/ab" ] && [ ! -e "$t/out.x" ] && [ -z "$(find "$t" -name out -newer "$t/bad")" ] && echo "ok   other names, and bytes that aren't what their name says, stay out" || { echo "FAIL bad things came in"; bad=1; }
export STEPS_STORE="$old"
# a damaged store
for f in "$STEPS_STORE"/b/*/*; do chmod u+w "$f"; printf x >> "$f"; done
rm -rf build/two.txt; ran runs two "a store that is damaged"; has "$t/out" 'one\nx' "it says and makes what it should"
rm -rf "${STEPS_STORE:?}/b"; ran runs said "a store without its files"
[ $bad = 0 ] && echo "test_steps: ok" || { echo "test_steps: FAIL"; exit 1; }
