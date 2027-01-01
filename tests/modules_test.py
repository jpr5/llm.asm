#!/usr/bin/env python3
"""modules_test.py -- the modules that a build has or hasn't have one list, server/internal/modules/modules.tsv (its README.md says what a
column is).  make and the scripts read it; what can't is held to it here: the Dockerfile's ARG lines and Go tags, tie build's options and
their table in the docs, the setting that switches each, the text by which a program is known, the test of each, and that make and the
scripts make the same of every combination.  Nothing is compiled: each module's own test (its column) shows that a program without it has
nothing of it."""
import csv
import glob
import itertools
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
COLUMNS = "name variable published tag folder parts option switch test docs what".split()
bad = 0


def read(p):
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read()


def check(what, ok):
    global bad
    if not ok:
        bad += 1
        print("FAIL " + what)


def run(cmd, **env):
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict({k: v for k, v in os.environ.items() if not k.startswith("MAKE") and k not in VARIABLES}, **env))
    return r.returncode, r.stdout + r.stderr


sys.path.insert(0, "tests")
import modules_files  # noqa: E402  (beside this file)

with open("server/internal/modules/modules.tsv") as f:
    rows = csv.DictReader(f, delimiter="\t")
    modules = list(rows)
    check("the columns are %s" % ", ".join(COLUMNS), rows.fieldnames == COLUMNS)
VARIABLES = [m["variable"] for m in modules]
for c in ("name", "variable", "tag", "folder", "option", "switch"):
    said = [m[c] for m in modules if m[c] != "-"]
    check("two modules have one " + c, len(set(said)) == len(said))
for x in modules_files.wrong({m["name"]: [m["tag"].lstrip("+")] * (m["tag"] != "-") for m in modules}):
    check(x, False)

docker, build = read("Dockerfile"), read("docs/build-your-own.md")
options = read("server/cmd/tie/build.go")
make = "".join(read(p) for p in ["Makefile"] + glob.glob("mk/*.mk"))
engines = "".join(read(p) for p in glob.glob("shared/*.inc") + glob.glob("aarch64/*.inc") + glob.glob("gpu/bm/runtime/ops/*.inc") + glob.glob("*/baremetal/platform/*.inc"))
images = "".join(read(p) for p in glob.glob("x86/baremetal/platform/*.asm"))
gas = {p: read(p) for p in glob.glob("aarch64/**/*.inc", recursive=True) + glob.glob("gpu/**/*.inc", recursive=True)}
server, tie = ("".join(read(p) for p in glob.glob(d + "*.go") if not p.endswith("_test.go")) for d in ("server/", "server/cmd/tie/"))
for m in modules:
    n, v, p = m["name"], m["variable"], m["published"]
    parts = set(m["parts"].split(","))
    check("%s: published is 1 or 0" % n, p in ("0", "1"))
    check("%s: %s isn't a list of programs" % (n, m["parts"]), parts == {"all"} or parts <= {"engine", "server", "boot", "gpu", "tie"})
    stages = {"engine", "server"} if parts == {"all"} else parts & {"engine", "server"}
    choice = m["option"] != "-"                 # of tie build, whose programs the Dockerfile makes one by one; the others go by its MODULES
    args = re.findall(r"^ARG %s=(.*)$" % v, docker, re.M)
    check("Dockerfile: ARG %s=%s in the stages of %s, and it has %s" % (v, p, " and ".join(sorted(stages)), args), args == [p] * len(stages) * choice)
    check("Dockerfile: the server's tag for %s" % n, not choice or "server" not in stages or re.search(r"^RUN export \$MODULES .*\b%s\b.*modules\.sh" % v, docker, re.M))
    says = re.findall(r"^%%ifndef %s\n%%define %s (\d)$" % (v, v), engines, re.M)
    inside = parts & {"all", "engine", "boot", "gpu"}       # (an engine or an image)
    check("%s: one place in the engines has its default, as published: %s" % (n, says), says == [p] * bool(inside))
    for f, text in sorted(gas.items()):
        for d in re.findall(r"^\.ifndef %s\b.*\n\.equ\s+%s,\s*(\d)" % (v, v), text, re.M):
            check("%s: %s, where the build doesn't say, is %s, and published is %s" % (f, v, d, p), d == p)
    check("a program without %s says so" % n, all("built without " + n in text for text in [engines + images * ("boot" in parts)] * bool(inside) + [server] * ("server" in stages) + [tie] * ("tie" in parts)))
    for tag in (m["tag"].lstrip("+"), "!" + m["tag"].lstrip("+")) * (m["tag"] != "-"):
        check("server/ has a file for go:build %s" % tag, re.search(r"^//go:build (.* )?%s\b" % tag, server + tie, re.M))
    check("the server reads %s" % m["switch"], m["switch"] == "-" or '"%s"' % m["switch"] in server)
    check("tie build has %s, by its name" % m["option"], not choice or "b.Modules.Options(" in options and m["option"] == "--" + n)
    check("docs/build-your-own.md has a line for %s" % (m["option"] if choice else v), re.search(r"^\| `%s` \|.*\(%s[#)]" % (m["option"] if choice else v + "=" + str(1 - int(p)), re.escape(m["docs"])), build, re.M))
    check("docs/%s is there" % m["docs"], os.path.exists("docs/" + m["docs"]))
    check("make %s is there" % m["test"], re.search(r"^%s:" % m["test"], make, re.M))
    code, said = run(["make", "-n", v + "=2", "tls-sources"])
    check("make %s=2 is refused" % v, code and v + " is 1 or 0" in said)
    code, said = run(["sh", "-c", ". scripts/modules.sh"], top=".", **{v: "2"})
    check("a script with %s=2 is refused" % v, code and v + " is 0 or 1" in said)

# whoever makes something in a copy of a part of the tree takes the list along with the Makefile, which reads it
copies = 0
for f in subprocess.run(["git", "ls-files", "-z", "*.py", "*.sh", "*.mk", "Makefile", "Dockerfile"], capture_output=True, text=True, check=True).stdout.split("\0"):
    if f and f != "tests/modules_test.py" and re.search(r"^[^#\n]*(\bcopy2?\(|\bcp |\btar c|^COPY )[^\n]*\bMakefile\b", read(f), re.M):
        copies += 1
        check("%s copies the Makefile without server/internal/modules" % f, re.search(r"internal/modules|\"internal\", \"modules\"", read(f)))
check("the places that copy the Makefile are found", copies >= 4)

show = "show:\n\t@echo '[$(strip $(MODULE_DEFS))] [$(MODULE_DIR)] [$(MODULE_TAGS)] [$(BUILD)] [$(TLS_BUILD)]'\n"
published = [m["published"] for m in modules]
sets = {tuple(published), tuple(str(1 - int(p)) for p in published)} | {tuple(str(1 - int(p)) if i in x else p for i, p in enumerate(published)) for k in (1, 2) for x in itertools.combinations(range(len(modules)), k)}
for values in sorted(sets):                     # as published, each and each two the other way round, and all
    env = dict(zip(VARIABLES, values))
    other = [m for m in modules if env[m["variable"]] != m["published"]]
    want = "[%s] [%s] [%s]" % (" ".join("-D%s=%s" % (m["variable"], env[m["variable"]]) for m in other), "".join("/" + m["folder"] for m in other),
                               "".join("," + m["tag"].lstrip("+") for m in modules if m["tag"] != "-" and (env[m["variable"]] == "1" if m["tag"][0] == "+" else m in other)))
    r = subprocess.run(["make", "-s", "-f", "Makefile", "-f", "-", "show"] + ["%s=%s" % x for x in env.items()], input=show, capture_output=True, text=True)
    check("make with %s: %s, not %s" % (env, r.stdout.strip() or r.stderr.strip()[-300:], want), r.stdout.startswith(want + " [build" + "".join("/" + m["folder"] for m in other) + "] [build/tls]"))
    _, said = run(["sh", "-c", '. scripts/modules.sh; echo "[${MODULE_DEFS# }] [$MODULE_DIR] [$MODULE_TAGS]"'], top=".", **env)
    check("the scripts with %s: %s, not %s" % (env, said.strip(), want), said.strip() == want)
print("modules_test: %d modules, %s" % (len(modules), "%d wrong" % bad if bad else "ok"))
sys.exit(bad > 0)
