#!/usr/bin/env python3
"""modules_files.py [--names NAME] -- what each source file of the engines, the images, the server and tie belongs to
(server/internal/modules/files.tsv; its README.md says what a column is), and that a module is only entered by its entry points.

  1. every file is one feature's: a module's (modules.tsv), a part's, which the model file, the card or the cloud decides, the core's, or one's that
     is no module yet ("open")
  2. a name that a module's own files give to something is used by no other file, but for the entry points: the names that its stand-in has as well
     (the files "NAMEnone.inc" and "NAME_off.go", which are there in a build without it), and those in the column entries
  3. a build tag of Go's is a module's, or one of TAGS

--names NAME prints which of its names are used outside of it, and where."""
import collections
import csv
import fnmatch
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = os.path.join(ROOT, "server/internal/modules/files.tsv")
COLUMNS = ["name", "kind", "files", "entries", "why"]
KINDS = ("module", "part", "core", "open")
# a machine's own sources: names are compared inside one of these, since two machines may well use the same ones
MACHINES = {
    "x86-64": "shared/*.asm shared/*.inc 01-qwen3-inference/main.asm",
    "ARM64": "aarch64/*.s aarch64/*.inc",
    "NVIDIA and AMD": "gpu/bm/* gpu/vfio/*.asm gpu/vfio/*.inc",
    "ARM64 with NVIDIA": "gpu/arm64/*.s gpu/arm64/*.inc gpu/arm64/*.asm gpu/spark/*.s gpu/spark/*.inc",
    "Mac": "gpu/metal/*.s gpu/metal/*.inc",
    "image, x86-64": "x86/baremetal/*.asm x86/baremetal/*.inc",
    "image, ARM64": "aarch64/baremetal/*.s aarch64/baremetal/*.inc",
    "server": "server/*.go",
    "tie": "server/cmd/tie/*.go",
}
SKIP = re.compile(r"(^|/)(tests?|fuzz|nettest|bench)/|(^|/)(test_|selftest)[^/]*$|_test\.go$|^gpu/bm/kernels/|^gpu/metal/standin|^gpu/vfio/amd/[a-z]+_test")
OUTSIDE = re.compile(r"\s*(extern|global|\.global|\.globl|\.extern|%include|\.include)\b")
STAND_IN = re.compile(r"(none\.inc|_off\.go)$")
# tags that aren't a module's: another machine or another kind of image, and the tests' own
TAGS = set("linux darwin unix amd64 arm64 race gpu nocvm ccengine ccimage hopper tpmsim tielive".split())


def deep(pattern):
    """the machines' patterns whose * goes into folders, too"""
    return pattern.startswith(("gpu/bm/", "x86/", "aarch64/baremetal/", "gpu/vfio/"))


def fits(f, patterns):
    """a pattern without a / is a file's name, whatever its folder; * goes into no folder but where deep() says so, or as **"""
    for p in patterns.split():
        if "/" not in p:
            if fnmatch.fnmatchcase(f.rsplit("/", 1)[-1], p):
                return True
        elif fnmatch.fnmatchcase(f, p.replace("**", "*")) and ("**" in p or deep(p) or f.count("/") == p.count("/")):
            return True
    return False


def tree():
    out = subprocess.run(["git", "-C", ROOT, "ls-files", "-z", "--cached", "--others", "--exclude-standard"], capture_output=True, text=True, check=True).stdout.split("\0")
    return sorted(f for f in out if f and os.path.exists(os.path.join(ROOT, f)))


def table():
    with open(FILES, encoding="utf-8") as f:
        r = csv.DictReader(f, delimiter="\t")
        rows = list(r)
        return r.fieldnames, rows


text = {}


def lines(f):
    """without comments"""
    if f not in text:
        with open(os.path.join(ROOT, f), encoding="utf-8", errors="replace") as h:
            s = h.read()
        if f.endswith(".go"):
            s = re.sub(r"/\*.*?\*/", lambda m: "\n" * m[0].count("\n"), s, flags=re.S)
            text[f] = [re.sub(r"(^|\s)//.*", "", x) for x in s.split("\n")]
        else:
            mark = r"//.*" if f.endswith(".s") or f.startswith(("aarch64/", "gpu/arm64", "gpu/metal", "gpu/spark")) else r";.*"
            text[f] = [re.sub(mark, "", x) for x in s.split("\n")]
    return text[f]


def names(f, rows=None):
    """what a file gives a name to: functions, places and macros; Go's functions, types and variables (ROWS: of these lines of it)"""
    out = set()
    for x in lines(f) if rows is None else rows:
        if f.endswith(".go"):
            m = re.match(r"(?:func |type |var |const )([A-Za-z_]\w*)", x)
        else:
            m = (re.match(r"([A-Za-z_]\w{2,})\s*:", x) or re.match(r"\s*%i?(?:define|assign|macro|imacro)\s+([A-Za-z_]\w{2,})", x) or re.match(r"\s*\.(?:macro|equ|set)\s+([A-Za-z_]\w{2,})", x) or
                 re.match(r"([A-Za-z_]\w{2,})\s+(?:equ|res[bwdq]|d[bwdq])\b", x))
        if m:
            out.add(m[1])
    return out - {"main", "init"}


def uses(own, others):
    """{name of OWN's: {file of OTHERS: lines}}, without names that another file gives to something of its own"""
    n = set().union(*map(names, own)) - set().union(*map(names, others)) if own and others else set()       # (a word in a text is none)
    out = collections.defaultdict(collections.Counter)
    if n:
        word = re.compile(r"(?<![\w.])[A-Za-z_]\w*")      # (.name: a place inside a function, a field or a method)
        for f in others:
            for x in lines(f):
                if not OUTSIDE.match(x):
                    for w in set(word.findall(re.sub(r"'[^']*'|\"(?:[^\"\\\\]|\\\\.)*\"", " ", x))) & n:
                        out[w][f] += 1
    return out


def machines(files):
    return {m: [f for f in files if fits(f, p) and not (m == "ARM64" and "/baremetal/" in f)] for m, p in MACHINES.items()}


def outside(row, there):
    """[(machine, name, {file: lines}, 1: an entry point)] of a feature's names that other files use"""
    out = []
    for m, files in there.items():
        own = [f for f in files if fits(f, row["files"])]
        stand = [f for f in own if STAND_IN.search(f)]
        entries = set(row["entries"].split()) | set().union(*map(names, stand))
        for n, at in sorted(uses(own, [f for f in files if f not in own]).items()):
            out.append((m, n, at, n in entries))
    return out


def wrong(modules):
    """what is against the rules; MODULES: the names in modules.tsv and Go's tags of each"""
    out = []
    columns, rows = table()
    if columns != COLUMNS:
        return ["files.tsv: the columns are %s" % ", ".join(COLUMNS)]
    everything = tree()
    files = [f for f in everything if any(fits(f, p) for p in MACHINES.values()) and f.endswith((".asm", ".inc", ".s", ".go")) and not SKIP.search(f)]
    for r in rows:
        if r["kind"] not in KINDS:
            out.append("files.tsv: %s: a kind is one of %s" % (r["name"], ", ".join(KINDS)))
        if not r["why"]:
            out.append("files.tsv: %s says nothing of why" % r["name"])
        for p in r["files"].split():
            if not any(fits(f, p) for f in everything):
                out.append("files.tsv: %s: no file is %s" % (r["name"], p))
    mine = {r["name"] for r in rows if r["kind"] == "module"}
    for n in sorted(mine ^ set(modules)):
        out.append("%s is a module in one of files.tsv and modules.tsv alone" % n)
    for f in files:
        whose = [r["name"] for r in rows if fits(f, r["files"])]
        if len(whose) != 1:
            out.append("%s belongs to %s: a feature has a line in server/internal/modules/files.tsv, and a new one is a module" % (f, " and ".join(whose) or "no feature"))
    there = machines(files)
    for r in rows:
        if r["kind"] != "module":
            continue
        found = outside(r, there)
        for m, n, at, entry in found:
            if not entry:
                out.append("%s, %s: %s is used in %s, and is no entry point of %s: call one, or write it down in files.tsv" % (r["name"], m, n, ", ".join(sorted(at)), r["name"]))
        for n in sorted(set(r["entries"].split()) - {n for _, n, _, _ in found}):
            out.append("files.tsv: %s: nobody outside uses the entry point %s" % (r["name"], n))
    tags = TAGS | {t for l in modules.values() for t in l}
    for f in everything:
        if f.startswith("server/") and f.endswith(".go"):
            with open(os.path.join(ROOT, f), encoding="utf-8") as h:
                for l in re.findall(r"^//go:build (.*)$", h.read(), re.M):
                    for t in set(re.findall(r"\w+", l)) - tags:
                        out.append("%s: the build tag %s is no module's (modules.tsv)" % (f, t))
    return out


if __name__ == "__main__":
    if sys.argv[1:2] == ["--names"]:
        for row in table()[1]:
            if row["name"] == sys.argv[2]:
                there_ = machines([f for f in tree() if f.endswith((".asm", ".inc", ".s", ".go")) and not SKIP.search(f)])
                for m_, n_, at_, entry_ in outside(row, there_):
                    print("%-18s %-28s %s %s" % (m_, n_, "entry" if entry_ else "INNER", " ".join("%s:%d" % x for x in sorted(at_.items()))))
        sys.exit()
    sys.exit("modules_test.py runs this")
