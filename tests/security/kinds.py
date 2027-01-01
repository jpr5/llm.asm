#!/usr/bin/env python3
"""kinds.py [--list] [--allow-unscanned] [--closed] -- every kind of mistake that was once found here is looked for everywhere, not at one place.

kinds.txt has a line for each kind:   kind | what goes wrong, in one sentence | how the whole tree is searched | what that leaves out
How: one or more of these, with commas between them,
    rule:NAME     a rule of source.py or of rules/NAME.py, which reads every file
    make:TARGET   a test that goes through all cases of the kind (every field, every route, every shape, ...)
    file:PATH     a program that does so, or a list that a test holds complete
    go:TEST       a Go test that does so
    read:PLACES   read by a person from one end to the other, where no program can see it: which files, and when (yyyy-mm-dd)
or: nothing.  What is left out begins with "open: " as long as nobody has searched it.
It fails when a kind isn't searched for at all, when something named here isn't there, and when a rule of source.py belongs to no
kind.
engines.txt says for each kind and each of the eight engines what looks there, or why it can't occur.  A kind without a word on one of them is
wrong, and so is a rule that is named for an engine none of whose files it reads.  What is open is counted; --closed: it is wrong, too.
The release's proof (prove.py) runs it."""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import source  # noqa: E402  (beside this file)


NOT_TESTS = r"(?!.*/tests?/|.*_test\.|shared/test_)"
ENGINES = {k: re.compile(NOT_TESTS + v) for k, v in {
    "x86-64": r"(?:shared/[^/]*\.(?:asm|inc)|01-qwen3-inference/[^/]*\.(?:asm|inc))$", "arm64": r"aarch64/[^/]*\.(?:s|inc)$",
    "nvidia": r"gpu/(?:bm/.*|vfio/\w+)\.(?:asm|inc)$", "spark": r"gpu/arm64/.*\.(?:s|inc|asm)$", "amd": r"gpu/(?:amd/|bm/amd/|bm/kernels/gfx1|bm/runtime/ops/encoders/pm4|vfio/(?:(?:.*/)?amd|worker\.)).*(?<=\.asm|\.inc|..\.s)$",
    "mac": r"gpu/metal/.*\.(?:s|inc|metal|h)$", "images": r"(?:x86|aarch64)/baremetal/.*\.(?:asm|s|inc)$|gpu/vfio/.*\.(?:asm|inc)$", "server": r"(?:server|scripts)/.*\.(?:go|py|sh)$"}.items()}
OUTSIDE = "outside of the engines"


def engines(text):
    """engines.txt -> [(line, kind, [engines], how, what is missing)]; how is `never: ..`, `open: ..`, OUTSIDE or as in kinds.txt"""
    out = []
    for number, line in enumerate(text.split("\n"), 1):
        if line.strip() and not line.startswith("#"):
            f = [x.strip() for x in line.split(" | ")]
            if len(f) == 2 and f[1] == OUTSIDE:
                f = [f[0], "others", OUTSIDE]
            if len(f) not in (3, 4) or not all(f) or len(f) == 4 and f[2].startswith(("never:", "open:")):
                sys.exit("engines.txt:%d: kind | engines | how, and perhaps | what is missing" % number)
            out.append((number, f[0], f[1].split(", "), f[2], f[3] if len(f) == 4 else ""))
    return out


def cells(lines, names, files, one):
    """engines.txt against the kinds' names -> (faults, [(kind, engine, what is open)], how many cells there are).  files: {rule: the files that
    it reads}; one(kind, way) -> a fault or None"""
    bad, left, have = [], [], {}
    for number, kind, places, how, missing in lines:
        at = "engines.txt:%d: %s" % (number, kind)
        if kind not in names:
            bad.append(at + " is no kind")
        given = [e for l in lines if l[1] == kind for e in l[2] if e != "others"]
        for e in [x for x in ENGINES if x not in given] if places == ["others"] else places:
            if e not in ENGINES or (kind, e) in have:
                bad.append("%s: %s is no engine, or there twice" % (at, e))
            have[kind, e] = how
            what, _, why = how.partition(": ")
            if how == OUTSIDE:
                continue
            if what in ("never", "open"):
                if len(why) < 12:
                    bad.append("%s: %s: say why" % (at, e))
                if what == "open":
                    left.append((kind, e, why))
                continue
            if missing:
                left.append((kind, e, missing))
            for w in ways(how):
                fault = one(kind, w)
                if fault:
                    bad.append("%s: %s" % (at, fault))
                elif w.startswith("rule:") and e not in (reads := {x for p in files(w[5:]) for x in ENGINES if ENGINES[x].match(p)}) and reads:
                    bad.append("%s: %s reads no file of %s" % (at, w, e))
    for kind in names:
        lacks = [e for e in ENGINES if (kind, e) not in have]
        if lacks:
            bad.append("engines.txt: %s: not a word on %s" % (kind, ", ".join(lacks)))
    return bad, left, len(have)


def ways(how):
    return re.split(r", (?=(?:rule|make|file|go|read):)", how)


def kinds(text):
    out = []
    for number, line in enumerate(text.split("\n"), 1):
        if line.strip() and not line.startswith("#"):
            f = [x.strip() for x in line.split(" | ")]
            if len(f) != 4 or not re.fullmatch(r"[a-z][a-z-]+", f[0]):
                sys.exit("kinds.txt:%d: kind | what goes wrong | how it's searched for | what that leaves out" % number)
            out.append(f)
    return out


def there():
    """the make targets, the Go tests and the rules that there are"""
    targets, tests = set(), set()
    for top, dirs, names in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in ("build", ".git", "00-engine", "node_modules")]
        for n in names:
            if n == "Makefile" and top == ROOT or n.endswith(".mk"):
                with open(os.path.join(top, n), encoding="utf-8") as f:
                    for m in re.finditer(r"^([A-Za-z][\w .-]*?):(?!=)", f.read(), re.M):
                        targets.update(m[1].split())
            elif n.endswith("_test.go"):
                with open(os.path.join(top, n), encoding="utf-8") as f:
                    tests.update(re.findall(r"^func (Test\w+)\(", f.read(), re.M))
    return targets, tests, {r[0] for r in source.RULES}


def is_there(way, targets, tests, rules, exists):
    what, _, name = way.partition(":")
    return {"rule": lambda: name in rules, "make": lambda: name in targets, "file": lambda: exists(name), "go": lambda: name in tests,
            "read": lambda: bool(re.search(r"\b20\d\d-\d\d-\d\d$", name)) and len(name) > 14}.get(what, lambda: False)()


def wrong(lines, targets, tests, rules, exists):
    """-> (faults, kinds that nobody has searched for, the kinds with a piece that is still open)"""
    bad, none, part, used, names = [], [], [], set(), [k[0] for k in lines]
    for kind, says, how, rest in lines:
        if names.count(kind) > 1:
            bad.append("%s is there twice" % kind)
        if how == "nothing":
            none.append(kind)
            continue
        for w in ways(how):
            if w.startswith("rule:"):
                used.add(w[5:])
            if not is_there(w, targets, tests, rules, exists):
                bad.append("%s: %s isn't there, or says too little" % (kind, w))
        if rest.startswith("open: "):
            part.append((kind, rest[6:]))
    return bad + ["the rule %s of source.py belongs to no kind" % r for r in sorted(rules - used)], none, part


def main():
    args = sys.argv[1:]
    if set(args) - {"--list", "--allow-unscanned", "--closed"}:
        sys.exit(__doc__)
    with open(os.path.join(HERE, "kinds.txt"), encoding="utf-8") as f:
        lines = kinds(f.read())
    targets, tests, rules = there()

    def exists(p):
        return os.path.exists(os.path.join(ROOT, p))
    # does it see what it's there for?
    for line, faults, unsearched in ((["x", "s", "nothing", "-"], 0, 1), (["x", "s", "rule:none-of-them", "-"], 1, 0), (["x", "s", "make:test-none", "-"], 1, 0), (["x", "s", "file:none", "-"], 1, 0),
                                     (["x", "s", "go:TestNone", "-"], 1, 0), (["x", "s", "read:some files", "-"], 1, 0), (["x", "s", "read:every file of a/, and of b/ 2026-12-30", "-"], 0, 0)):
        b, n, _ = wrong([line], targets, tests, set(), exists)
        if len(b) < faults or not faults and b or len(n) != unsearched:
            sys.exit("kinds.py: its own test: %s gives %s %s" % (line, b, n))
    one = [(1, "k", ["others"], "open: nobody has looked there", "")]
    for more, faults in ((one, 0), (one[:0], 1), ([(1, "k", ["amd"], "never: it has no such thing", "")], 1), (one + [(2, "j", ["amd"], "open: a kind that isn't there", "")], 1),
                         ([(1, "k", ["mac"], "rule:x", ""), (2, "k", ["others"], "never: it has no such thing", "")], 1)):
        if len(cells(more, ["k"], lambda r: ["server/a.go"], lambda k, w: None)[0]) != faults:
            sys.exit("kinds.py: its own test: %s gives %s" % (more, cells(more, ["k"], lambda r: ["server/a.go"], lambda k, w: None)[0]))
    bad, none, part = wrong(lines, targets, tests, rules, exists)
    with open(os.path.join(HERE, "engines.txt"), encoding="utf-8") as f:
        table = engines(f.read())
    tree = [os.path.relpath(os.path.join(top, n), ROOT) for d in ("shared", "01-qwen3-inference", "aarch64", "x86", "gpu", "server", "scripts") for top, _, ns in os.walk(os.path.join(ROOT, d)) for n in ns]
    reads = {r[0]: r[3] for r in source.RULES}
    # (a rule that reads none of their files goes by what was recorded of them: rules/cpus_apart.py)
    more, left, count = cells(table, [k[0] for k in lines], lambda r: [p for p in tree if reads[r].search(p)],
                              lambda k, w: None if is_there(w, targets, tests, rules, exists) else "%s isn't there, or says too little" % w)
    bad += more
    if "--list" in args:
        for k, rest in part:
            print("part  %-26s %s" % (k, rest))
        for k, e, rest in left:
            print("open  %-26s %-8s %s" % (k, e, rest))
    for b in bad:
        print("WRONG " + b)
    for k in none:
        print("%s nobody has searched the tree for this kind: %s: %s" % ("note " if "--allow-unscanned" in args else "WRONG", k, next(x[1] for x in lines if x[0] == k)))
    print("kinds: %d kinds of mistakes, %d searched for everywhere, %d with a piece still open, %d not searched for, %d faults of the list" % (
        len(lines), len(lines) - len(none) - len(part), len(part), len(none), len(bad)))
    print("kinds: %d of %d cells of engines.txt open%s" % (len(left), count, "".join(", %s %d" % (e, sum(x[1] == e for x in left)) for e in ENGINES)))
    return 1 if bad or left and "--closed" in args or none and "--allow-unscanned" not in args else 0


if __name__ == "__main__":
    sys.exit(main())
