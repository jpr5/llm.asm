#!/usr/bin/env python3
"""ran.py [check | targets | self-test | log NAME FILE ...] -- is every test run by something, and did it really test?

  check      (a second, no build)
             - every make target test-*, fuzz-*, check-*, *-test and *-check is run by a workflow, itself or through another target or a script; if
               not, by-hand.txt says why and when somebody runs it.  A line there for one that a workflow runs is an error too
             - every test program in the tree is named by a target, a script or a workflow that is run
             - a test that is unittest's alone (no main) is run with python -m unittest: run by itself it does nothing and says 0
             - every test that a `go test -run` names is there: go says "ok" when there is none
             - of a line of cases.txt that is for both processors, a workflow runs both halves
             - no line of a test program sends a failure to "|| true", unless allowed-true.txt says why
  targets    those that no workflow runs, one in a line
  log        the output of a job's tests (NAME: the job): a test that says it was skipped is an error, unless skips.txt has it for
             this job with the reason and the place where it does run
  self-test  each of these mistakes, planted, is found
"""
import glob
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True

UPSTREAM = re.compile(r"^(00-engine|01-qwen3-inference|02-baremetal-os|03-minigpt-train|rock-4d|licenses|docs|assets|scripts/site|gpu/upstream)/")
KIND = re.compile(r"^(test|fuzz|check)-[a-z0-9-]+$|^[a-z0-9-]+-(test|check)$")
PROGRAM = re.compile(r"(^|/)(test_[^/]*|[^/]*_test|test-[^/]*)\.(py|sh)$|(^|/)tests?\.sh$")
NOT_ONE = {"scripts/verify-train-np/_negative_test.py"}


def tree(root):
    """{path: text} of what can run something"""
    if os.path.exists(os.path.join(root, ".git")):
        names = subprocess.run(["git", "-C", root, "ls-files", "-co", "--exclude-standard", "-z"], check=True, stdout=subprocess.PIPE).stdout.decode().split("\0")
    else:
        names = [os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) for f in fs if "/build" not in d]
    out = {}
    for n in names:
        p = os.path.join(root, n)
        if re.search(r"\.(sh|py|yml|mk|go)$|(^|/)Makefile$", n) and not re.match(r"(00-engine|docs)/", n) and os.path.isfile(p):
            with open(p, encoding="utf-8", errors="replace") as f:
                out[n] = f.read()
    return out


def code(text, path=""):
    """without comments that have a line of their own"""
    mark = "//" if path.endswith(".go") else "#"
    if path.endswith(".py"):                                            # nor the texts that say how something is used
        text = re.sub(r'("""|\'\'\').*?\1', "", text, flags=re.S)
    return "\n".join(x for x in text.split("\n") if not x.lstrip().startswith(mark))


class Rules:
    """the Makefile's targets: what each needs, and its recipe"""

    def __init__(self, files):
        text = "\n".join(files[f] for f in ["Makefile"] + sorted(f for f in files if f.endswith(".mk") and not UPSTREAM.match(f)) if f in files)
        self.of, now = {}, []
        self.values = dict(re.findall(r"^([A-Z0-9_]+) *[:?+]?= *(.*)$", text.replace("\\\n", " "), re.M))
        for line in text.replace("\\\n", " ").split("\n"):
            m = re.match(r"^([A-Za-z0-9_.$(][^:=#]*?):(?![:=])\s*(.*)$", line)
            if line.startswith("\t"):
                for t in now:
                    self.of[t][1] += line + "\n"
            elif m and not re.match(r"[^=]*[^:!?+]=", line.split(":", 1)[0] + " "):
                now = m.group(1).split()
                for t in now:
                    self.of.setdefault(t, [set(), ""])[0].update(re.findall(r"[\w./-]+", m.group(2).split("#")[0]))
            elif line.strip() and not line.startswith("#"):
                now = []

    def recipe(self, t):
        """with the variables in it, two deep"""
        out = self.of[t][1]
        # both ways of a choice by the machine
        out = re.sub(r"(\S*)\$\(if \$\(filter [^()]*\$\(HOST_ARCH\)\),([\w-]*),([\w-]*)\)", r"\1\2 \1\3", out)
        for _ in range(3):
            out = re.sub(r"\$[({]([A-Z0-9_]+)[)}]", lambda m: self.values.get(m.group(1), m.group(0)) if m.group(1) != "MAKE" else m.group(0), out)
        return out

    def reach(self, words):
        """the targets among these words, and all that they start"""
        seen, todo = set(), [w for w in words if w in self.of]
        while todo:
            t = todo.pop()
            if t not in seen:
                seen.add(t)
                needs, recipe = self.of[t][0], self.recipe(t)
                todo += [d for d in needs if d in self.of]
                todo += [w for m in re.findall(r"(?:\$[({]MAKE[)}]|\bmake\b)([^\n;&|]*)", recipe) for w in re.findall(r"[\w.-]+", m) if w in self.of]
        return seen


def matrix(text):
    """a workflow's text with each ${{ matrix.X }} inside a word also as its values"""
    more = []
    for word, key in set(re.findall(r"([\w.-]*\$\{\{ *matrix\.(\w+) *\}\}[\w.-]*)", text)):
        values = re.findall(r"\b%s: *([\w.-]+)" % key, text)
        for l in re.findall(r"\b%s: *\[([^\]]*)\]" % key, text):
            values += re.findall(r"[\w.-]+", l)
        for l in re.findall(r"\n( +)%s:\n((?:\1 +- [\w.-]+.*\n)+)" % key, text):
            values += re.findall(r"- ([\w.-]+)", l[1])
        more += [re.sub(r"\$\{\{.*?\}\}", v, word) for v in values]
    return text + "\n" + " ".join(more)


def run_by(files, rules):
    """(the targets that workflows run, the text of everything that they run)"""
    flows = "\n".join(matrix(code(t)) for f, t in sorted(files.items()) if re.match(r"\.github/workflows/", f))
    text, done, targets, asked = flows, set(), set(), set(re.findall(r"[\w.-]+", flows))
    bases = [os.path.basename(f) for f in files]
    twice = {b for b in bases if bases.count(b) > 1}
    while True:
        words = set(re.findall(r"[\w.-]+", text))                      # (a path's parts, each by itself)
        now = rules.reach(asked)
        fresh = [f for f in files if f not in done and f.endswith((".sh", ".py")) and os.path.basename(f) in words
                 and (os.path.basename(f) not in twice or "/".join(f.split("/")[-2:]) in text or f.count("/") == 0)]
        # (a module of python's, as unittest and import name it)
        mods = set(re.findall(r"unittest ([^\n;&|]*)", text)) | set(re.findall(r"^\s*(?:import|from) +([\w, ]+)", text, re.M))
        names = {w for m in mods for w in re.findall(r"\w+", m)}
        fresh += [f for f in files if f not in done and f not in fresh and f.endswith(".py") and os.path.basename(f)[:-3] in names and os.path.basename(f) not in twice]
        if now == targets and not fresh:
            return targets, text
        new = "\n".join(code(files[f], f) for f in fresh)
        # (a script starts targets with make, or has their names in t= first)
        asked |= {w for l in new.split("\n") if re.search(r"\b(make|MAKE|t)\b", l) for w in re.findall(r"[\w.-]+", l)}
        text += "\n" + "\n".join(rules.recipe(t) for t in now - targets) + "\n" + new
        targets |= now
        done.update(fresh)


def listed(name, fields):
    """the lines of one of the lists beside this file: [fields]"""
    out, path = [], os.path.join(HERE, name)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                if line.strip() and not line.startswith("#"):
                    row = [x.strip() for x in line.split(" | ")]
                    if len(row) != fields or len(row[-1]) < 12:
                        sys.exit("%s:%d: %d fields, the last one a reason" % (name, n, fields))
                    out.append(row)
    return out


def cases_of(files):
    import run as suite
    lines = files.get("tests/security/cases.txt")
    return suite.cases() if lines is None else [suite.Case(x, n) for n, x in enumerate(lines.split("\n"), 1) if x.strip() and not x.startswith("#")]


def check(files, by_hand, true_why):
    wrong, rules = [], Rules(files)
    targets, text = run_by(files, rules)
    # what cases.txt holds for the two jobs that run what no other does
    rest = [c for c in cases_of(files) if c.where == "-"]
    if "test-security-rest" in targets:
        more = " ".join(c.command.replace("{arch}", a) for c in rest for a in ("x86", "a64"))
        targets |= rules.reach(set(re.findall(r"[\w.-]+", more)))
        text += "\n" + more + "\n" + "\n".join(rules.recipe(t) for t in targets)
    if "test-security-prove" in targets:
        text += "\nprove.py faults.txt"
    hand = {}
    for names, why in by_hand:
        hand.update({n: why for n in names.split()})
    all_tests = {t for t in rules.of if KIND.match(t)}
    # a target that only has others behind it is run when they all are, each in a job of its own
    for _ in range(3):
        targets |= {t for t in all_tests - targets if not rules.of[t][1].strip() and rules.of[t][0] and rules.of[t][0] <= targets}
    for t in sorted(all_tests - targets - set(hand)):
        wrong.append("make %s: no workflow runs it. Give it one, or say in by-hand.txt when it is run and by whom" % t)
    for t in sorted(set(hand)):
        if "/" in t:
            if t not in files:
                wrong.append("by-hand.txt: there is no %s" % t)
        elif t not in all_tests:
            wrong.append("by-hand.txt: there is no make %s" % t)
        elif t in targets:
            wrong.append("by-hand.txt: a workflow runs make %s: its line can go" % t)
    known = text + "\n" + "\n".join(rules.recipe(t) for t in hand if t in rules.of)
    known = "\n".join(re.sub(r"\s#.*", "", l) for l in known.split("\n"))      # (nor what stands behind a command)
    bases = [os.path.basename(f) for f in files]
    for f in sorted(files):
        if not PROGRAM.search(f) or UPSTREAM.search(f) or f in NOT_ONE or f in hand:
            continue
        name = os.path.basename(f)
        stem = name.rsplit(".", 1)[0]
        # (two files of one name: the folder has to be there too)
        way = os.path.join(os.path.basename(os.path.dirname(f)), name) if bases.count(name) > 1 else name
        named = re.search(r"(?<![\w-])" + re.escape(way) + r"(?![\w-])", known)
        by_unittest = re.search(r"unittest [^\n;&|]*\b" + re.escape(stem) + r"\b", known)
        if not named and not by_unittest and not re.search(r"^\s*(?:import|from) [^\n]*\b" + re.escape(stem) + r"\b", known, re.M):
            wrong.append("%s: nothing runs it" % f)
        elif name.endswith(".py") and not by_unittest and re.search(r"TestCase\)", files[f]) and not re.search(r"__main__|unittest\.main|^sys\.exit", files[f], re.M):
            wrong.append("%s: it has no main, so running it tests nothing: python3 -m unittest" % f)
    tests = {m for f, t in files.items() if f.endswith("_test.go") for m in re.findall(r"^func ((?:Test|Fuzz|Benchmark|Example)\w*)\(", t, re.M)}
    for f, t in sorted(files.items()):
        if f.endswith((".go", ".py")):
            continue
        for expr in re.findall(r"go\)? test\b[^\n;&|]*? -(?:test\.)?run[ =]'?\"?([^'\"\s]+)", code(t).replace("\\\n", " ").replace("$$", "$")):
            for one in re.findall(r"(?:Test|Fuzz)\w*", expr.split("/")[0]):
                if not any(x == one or x.startswith(one) for x in tests):
                    wrong.append("%s: go test -run %s: there is no %s, and go says ok" % (f, expr, one))
    for c in cases_of(files):
        if "{arch}" in c.command and not c.arch and c.where != "-":
            for a in ("x86", "a64"):
                for t in re.findall(r"\btest-[\w-]+", c.command.replace("{arch}", a)):
                    if t not in targets:
                        wrong.append("%s: no workflow runs make %s" % (c.name, t))
    used = set()
    for f, t in sorted(files.items()):
        if not (PROGRAM.search(f) and f.endswith(".sh")) or UPSTREAM.search(f):
            continue
        for line in code(t).split("\n"):
            if re.search(r"\|\| *(true|:)( |$|;|\))", line):
                i = next((i for i, (p, part, _) in enumerate(true_why) if p == f and part in line), None)
                if i is None:
                    wrong.append("%s: a failure is thrown away: %s" % (f, line.strip()[:120]))
                used.add(i)
    wrong += ["allowed-true.txt: fits no line any more: %s | %s" % tuple(x[:2]) for i, x in enumerate(true_why) if i not in used]
    return wrong


SKIPPED = re.compile(r"^\s*(?:(?:--- )?(?:SKIP|NOT RUN)\b[ :]*|skip(?:ped)?[ :]+|.*(?:\bparts|\bchecks?|\.py) skipped\b|(?:test_\w+ .*)?\.\.\. skipped )(.*)|^OK \((skipped=\d+)\)", re.M)


def look_at(job, texts, skips):
    """the skips in a job's output that no line of skips.txt has"""
    wrong = []
    for text in texts:
        for m in SKIPPED.finditer(text):
            line = m.group(0).strip()
            if not any(re.fullmatch(j, job) and re.search(part, line) for j, part, _ in skips):
                wrong.append(line[:200])
    return wrong


def self_test():
    good = {
        "Makefile": "test-parts: test-a test-b\ntest-a:\n\tpython3 scripts/test_a.py\n\t$(MAKE) -s test-d\ntest-d:\n\ttrue\ntest-b: test-c\ntest-c:\n\tcd scripts && python3 -B -m unittest test_u\ntest-hand:\n\ttrue\ntest-x-x86 test-x-a64:\n\ttrue\n",
        ".github/workflows/ci.yml": "jobs:\n  a:\n    strategy:\n      matrix:\n        what: [b]\n    steps:\n      - run: make test-a test-${{ matrix.what }}\n      - run: make test-x-x86 test-x-a64\n",
        "scripts/test_a.py": "import sys\nsys.exit(0)\n", "scripts/test_u.py": "import unittest\nclass T(unittest.TestCase):\n    def test_x(self): pass\n",
        "server/x_test.go": "package x\nfunc TestReal(t *testing.T) {}\n", "tests/security/cases.txt": "noos | a thing | ci test-x-x86 | make test-x-{arch}\n",
    }
    hand, ok = [["test-hand", "by hand, before a release"]], True
    first = check(good, hand, [])
    print("%s nothing wrong, nothing found%s" % ("FAIL" if first else "ok  ", ": %s" % first if first else ""))
    ok = not first
    for what, change, word in (
            ("a target that no workflow runs", {"Makefile": good["Makefile"] + "test-new:\n\ttrue\n"}, "make test-new: no workflow"),
            ("a target whose line in a workflow is a comment now", {".github/workflows/ci.yml": good[".github/workflows/ci.yml"].replace("      - run: make test-a", "      # - run: make test-a")}, "make test-a: no workflow"),
            ("a target whose parts don't all run", {"Makefile": good["Makefile"] + "test-all: test-a test-hand\n"}, "make test-all: no workflow"),
            ("a test program that nobody names", {"scripts/test_new.py": "print(1)\n"}, "scripts/test_new.py: nothing runs it"),
            ("a test program that has another one's name", {"gpu/test_a.py": "print(1)\n", "scripts/test_a.sh": "", "Makefile": good["Makefile"]}, "gpu/test_a.py: nothing runs it"),
            ("a test program that only a remark names", {"scripts/test_r.py": "print(1)\n", "Makefile": good["Makefile"].replace("\ttrue\ntest-b", "\ttrue  # see scripts/test_r.py\ntest-b")}, "scripts/test_r.py: nothing runs it"),
            ("a unittest that is run by itself", {"Makefile": good["Makefile"].replace("cd scripts && python3 -B -m unittest test_u", "python3 scripts/test_u.py")}, "tests nothing"),
            ("go test -run with a name that isn't there", {".github/workflows/go.yml": "jobs:\n  a:\n    steps:\n      - run: go test -run '^TestGone$' .\n"}, "there is no TestGone"),
            ("one half of a line for two processors", {".github/workflows/ci.yml": good[".github/workflows/ci.yml"].replace(" test-x-a64", "")}, "a thing: no workflow runs make test-x-a64"),
            ("a failure that a test throws away", {"scripts/test_s.sh": "#!/bin/sh\ncmp a b || true\n", ".github/workflows/s.yml": "jobs:\n  a:\n    steps:\n      - run: sh scripts/test_s.sh\n"}, "thrown away")):
        got = check(dict(good, **change), hand, [])
        hit = any(word in w for w in got)
        ok = ok and hit
        print("%s %s" % ("ok  " if hit else "FAIL", what))
    for text, n in (("ok 1\n--- SKIP: TestX (0.00s)\n", 1), ("SKIP  server (no Go toolchain)\n", 1), ("skip curl: not installed\n", 1), ("Ran 5 tests\n\nOK (skipped=2)\n", 1),
                    ("test.sh: share_aws_test.py skipped (needs mtools)\n", 1), ("x_test: taskset checks skipped (one CPU)\n", 1), ("1 passed, 0 skipped\nok   skipping stones\n", 0)):
        hit = len(look_at("a", [text], [])) == n
        ok = ok and hit
        print("%s in a log: %s" % ("ok  " if hit else "FAIL", text.strip().replace("\n", " / ")))
    hit = not look_at("a", ["SKIP  server (no Go toolchain)\n"], [["a", "server", "runs in job b instead"]]) and look_at("b", ["SKIP  server\n"], [["a", "server", "runs in job b"]])
    print("%s in a log: a reason counts for its own job alone" % ("ok  " if hit else "FAIL"))
    return 0 if ok and hit else 1


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "check"
    if what == "self-test":
        return self_test()
    if what == "log":
        texts = []
        for f in sys.argv[3:]:
            for g in sorted(glob.glob(os.path.join(f, "**"), recursive=True)) if os.path.isdir(f) else [f]:
                if os.path.isfile(g):
                    with open(g, encoding="utf-8", errors="replace") as h:
                        texts.append(h.read())
        if not texts:
            sys.exit("ran.py: %s: no output to look at, so nothing shows that its tests ran" % sys.argv[2])
        wrong = look_at(sys.argv[2], texts, listed("skips.txt", 3))
        for w in wrong:
            print("SKIPPED, and skips.txt has no reason for it in %s: %s" % (sys.argv[2], w))
        print("ran.py: %d logs of %s, %d skips without a reason" % (len(texts), sys.argv[2], len(wrong)))
        return 1 if wrong else 0
    files = tree(ROOT)
    if what == "targets":
        rules = Rules(files)
        print("\n".join(sorted({t for t in rules.of if KIND.match(t)} - run_by(files, rules)[0])))
        return 0
    if what != "check":
        sys.exit(__doc__)
    wrong = check(files, listed("by-hand.txt", 2), listed("allowed-true.txt", 3))
    for w in wrong:
        print(w)
    print("ran.py: %d wrong" % len(wrong))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
