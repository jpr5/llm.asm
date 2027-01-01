r"""base.py -- what the programs share that look for a kind of mistake in all of our source: the reader, the reasons, their own test.

A kind that a program can see gets a file of its own, tests/security/rules/NAME.py, and nothing else:

    from base import asm, planted, rule

    @rule("a size from a file", "what holds the product of two numbers of a file?", r"^(shared|aarch64)/.*\.(asm|inc|s)$", exact=True)
    def sizes(path, text):
        for number, function, _, code in asm(path, text):
            if MULTIPLIES.match(code):
                yield number, function

    planted("sizes", "shared/x.asm", ["f:\n    imul rax, rdx\n", "f:\n    mul qword [rel n]\n"], "f:\n    vmulps ymm0, ymm1, ymm2\n")

A rule gets one file and gives the places in it: a line's number, and the line, or with exact=True a name (a function, a constant, an array).
Each place has its reason in rules/NAME.txt, with NAME as in the rule's file, one form for all:

    FILE | text of the line, or 3 x TEXT, or 3 x *       | why it is right as it is
    FILE, FILE | NAME, 2 x NAME, ARRAY_*                 | the same with exact=True: whole names, * for anything, as many as there are

A place without a reason stops `make ci-tree`, and so does a reason whose place is gone or that counts another number.  A place that is
wrong gets no reason: it is repaired.  The texts in planted() have to be found, each by itself, and nothing in the last one, in each run;
a mistake that takes several files is a dict of them.
What the reasons claim can be held, too: rule(.., holds=f), f(path, name, why, tree) -> what is wrong, or None.
A rule that has to see other files asks matching(PATTERN), or TREE for one of them: what it saw is what its places are kept with (known.py), so
it reads no file by itself.
source.py runs all of them (its own rules have their reasons in allowed.txt, with the rule's name in front); kinds.txt says which kind
a rule belongs to.  Python's standard library only."""
import fnmatch
import functools
import glob
import importlib
import os
import re
import subprocess
import sys

from known import KNOWN, Files, Tree

HERE = os.path.dirname(os.path.abspath(__file__))
# (of 00-engine what our GPU engines are built from is looked at: scripts/gpu/ops.sh, vfio.sh and bm.sh assemble it)
UPSTREAM = re.compile(r"^(?:00-engine/(?!kernels/|baremetal/(?:(?:drivers|hal|m3|net)/|[^/]*\.(?:inc|asm)$))|(?:02-baremetal-os|03-minigpt-train|rock-4d|licenses|docs|assets|scripts/site)/)|\.md$")
OURS = re.compile(r"^tests/security/((source|base|shell|known)\.py|allowed\.txt|rules/.*)$")
TEST = re.compile(r"(^|/)(test_[^/]*|[^/]*_test\.(go|py|sh)|tests?\.sh|[^/]*test\.py)$|(^|/)(tests?|testdata|gpucctest|nitrotest)/")
RULES = []          # (name, kind, what it says, files, tests, docs, the function, exact, holds)
PLANTED = {}        # rule: (a file's name, what has to be found, each by itself; what must not be)
IN_THE_TREE = []    # (rule, file, the text before it, the mistake): put into the source as it is
TREE = Tree()       # the files that are being looked at, for rules that have to see another one


def rule(kind, says, files, tests=False, docs=False, exact=False, holds=None):
    """tests: also in tests; docs: in the documents, which the other rules don't look at; exact: it gives names, and `files` alone says where it looks"""
    def add(fn):
        name = fn.__name__.replace("_", "-")
        if name in [r[0] for r in RULES]:
            sys.exit("two rules have the name " + name)
        RULES.append((name, kind, says, re.compile(files), tests, docs, fn, exact, holds))
        return fn
    return add


def planted(name, path, wrongs, right):
    PLANTED[name] = path, wrongs, right


def lines(text, pattern, comment="#"):
    """(number, line) of each line that has the pattern and is no comment; a line that goes on with \\ counts as one"""
    whole, start = "", 1
    for number, line in enumerate(text.split("\n"), 1):
        whole += line
        if whole.endswith("\\"):
            whole = whole[:-1]
            continue
        if not whole.lstrip().startswith(comment) and re.search(pattern, whole):
            yield start, whole.strip()
        whole, start = "", number + 1


def matching(pattern, more=()):
    """((name, text), ..) in order: the files whose name has the pattern; more: {name: text} of files that stand in for theirs, or beside them"""
    have = TREE.matching(pattern)
    other = {p: t for p, t in dict(more).items() if re.search(pattern, p) and (p, t) not in have}
    return tuple(sorted(dict(have, **other).items())) if other else have


def balanced(text, at):
    """the text from the { at `at` to its }"""
    depth = 0
    for i in range(at, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[at:i + 1]
    return text[at:]


def number_of(text, at):
    return text.count("\n", 0, at) + 1


@functools.lru_cache(maxsize=None)
def asm(path, text):
    """[(number, the function or macro that it is in, its section, the code without its comment and label)] of a file in assembly, x86-64 or ARM64"""
    gas, cur, sec, out, before = path.endswith(".s") or path.startswith(("aarch64/", "gpu/arm64/")), "", ".text", [], []
    for number, line in enumerate(text.split("\n"), 1):
        code = line.split("//" if gas else ";")[0].rstrip()
        if not code:
            continue
        if re.match(r"\s*(?:%endmacro|\.endm)\b", code) and before:       # (behind a macro that stands in a function the function goes on)
            cur = before.pop()
        m = re.match(r"\s*(?:%i?macro|\.macro)\s+(\w+)", code)
        if m:
            before.append(cur)
        m = m or re.match(r"([A-Za-z_]\w*):", code)
        cur = m[1] if m else cur
        m = re.match(r"\s*(?:\.section\s+|section\s+)?(\.(?:text|data|bss|rodata)\b)(?!:)", code)       # (.data: is a label)
        sec = m[1] if m else ".bss" if re.match(r"\s*\.?section\s+(?:request|pass)\b", code) else sec       # (bm.inc: of a request, of an answer)
        out.append((number, cur, sec, re.sub(r"^\s*(?:[\w.%$]+:)?\s*", "", code)))
    return out


def load_rules():
    """each file of rules/ adds its own"""
    folder = os.path.join(HERE, "rules")
    sys.path.insert(0, folder)
    for path in sorted(glob.glob(os.path.join(folder, "*.py"))):
        importlib.import_module(os.path.basename(path)[:-3])


def look(tree, only=None, one=None):
    """[(rule, file, number, line)] of all files, or of one; of all rules, or of one"""
    TREE.clear()
    TREE.update(tree)
    sums = Files(TREE)
    out = []
    for path in [only] if only else sorted(tree):
        if OURS.search(path):
            continue
        for name, _, _, files, tests, docs, fn, exact, _ in RULES:
            if one in (None, name) and files.search(path) and (exact or (tests or not TEST.search(path) or path.startswith(".github/")) and (docs and not path.startswith("00-engine/") or not UPSTREAM.search(path))):
                out += [(name, path, n, line) for n, line in KNOWN.places(name, fn, path, tree[path], sums)]
    return out


def planted_in(tree):
    """how many of the mistakes of IN_THE_TREE got through"""
    bad = 0
    for name, path, after, text in IN_THE_TREE:
        was = tree.get(path, "")
        if after is not None and after not in was or not was:
            print("source.py: IN_THE_TREE: %s has no line %r any more" % (path, after))
            bad += 1
            continue
        now = text if after is None else was.replace(after, after + text if not text.endswith(after.lstrip("\n")) or after == "func " else text, 1)
        if name == "go-redirect":
            now = was + text
        count = [len(look(dict(tree, **{path: t}), path, name)) for t in (was, now)]
        if count[1] <= count[0]:
            print("source.py: a planted mistake got through: %s in %s" % (name, path))
            bad += 1
    return bad


class Reason:
    def __init__(self, at, rule_, path, place, why, exact):
        m = re.match(r"(\d+) x (.*)$", place)
        self.at, self.rule, self.path, self.why, self.exact, self.used = at, rule_, path, why, exact, 0
        self.place, self.most = (m[2], int(m[1])) if m else (place, None if exact and "*" in place else 1)
        if not self.place or self.place == "*" and not m:
            sys.exit("%s: a place is empty, or a * without its number: 3 x *" % at)

    def fits(self, name, path, place):
        if (name, path) != (self.rule, self.path) or self.most is not None and self.used >= self.most:
            return False
        return fnmatch.fnmatchcase(place, self.place) if self.exact else self.place == "*" or self.place in place

    def wrong(self):
        if self.used != self.most and (self.most is not None or not self.used):
            return "%s: %d times and not %s: %s | %s | %s" % (self.at, self.used, self.most or "once or more", self.rule, self.path, self.place)


def reasons():
    """[Reason] of allowed.txt and of each rules/NAME.txt"""
    out, exact = [], {r[0]: r[7] for r in RULES}
    where = [("allowed.txt", None)]
    for path in sorted(glob.glob(os.path.join(HERE, "rules", "*.txt"))):
        name = os.path.basename(path)[:-4]
        where.append(("rules/%s.txt" % name, name.replace("_", "-")))
    for name, of in where:
        with open(os.path.join(HERE, name), encoding="utf-8") as f:
            for number, line in enumerate(f, 1):
                if not line.strip() or line.startswith("#"):
                    continue
                at, fields = "%s:%d" % (name, number), [x.strip() for x in line.split(" | ")]
                fields = fields if of is None else [of] + fields
                if len(fields) != 4 or len(fields[3]) < 8 or fields[0] not in exact:
                    sys.exit("%s: %sfile | place, or 3 x PLACE | why" % (at, "rule | " if of is None else ""))
                many = exact[fields[0]]
                for path in fields[1].split(",") if many else [fields[1]]:
                    for place in fields[2].split(",") if many else [fields[2]]:
                        out.append(Reason(at, fields[0], path.strip(), place.strip(), fields[3], many))
    return out


def self_test(show):
    bad = 0
    for name, *_ in RULES:
        path, wrongs, right = PLANTED[name]
        missed = [w for w in wrongs if name not in [r[0] for r in look(w if isinstance(w, dict) else {path: w}, one=name)]]
        quiet = look(right if isinstance(right, dict) else {path: right}, one=name)
        ok = not missed and not quiet and len(wrongs) > 1
        bad += not ok
        if show or not ok:
            print("%-5s %s: %s" % ("ok" if ok else "FAIL", name, "finds %d planted mistakes, and nothing in the right lines" % len(wrongs) if ok else ("missed", missed, "found", quiet)))
    return 1 if bad else 0


def main(doc):
    args = sys.argv[1:]
    if args == ["--self-test"]:
        return self_test(True)
    root = os.path.dirname(os.path.dirname(HERE))
    if len(args) == 2 and args[0] == "--root":
        root = args[1]
    elif args:
        sys.exit(doc)
    if self_test(False):
        return 1
    if os.path.exists(os.path.join(root, ".git")):
        names = subprocess.run(["git", "-C", root, "ls-files", "-co", "--exclude-standard", "-z"], check=True, capture_output=True, text=True).stdout.split("\0")
    else:
        names = [os.path.relpath(os.path.join(d, f), root) for d, _, fs in os.walk(root) if not re.search(r"/(build|\.git)(/|$)", d) for f in fs]
    tree = {}
    for name in names:
        path = os.path.join(root, name)
        if re.search(r"\.(go|py|sh|yml|rb|md|asm|inc|s|c|h|m|mk|metal)$|Dockerfile$|(^|/)Makefile$|/tie-(import|serve)$|^tests/readers/accepted\.txt$|^server/internal/(modules/modules|settings/settings)\.tsv$|^deploy/.*\.(yaml|tpl|json)$", name) and os.path.isfile(path) and not os.path.islink(path):
            with open(path, encoding="utf-8", errors="replace") as f:
                tree[name] = f.read()
    if len(tree) < 300:
        sys.exit("source.py: only %d files in %s: is that the whole source?" % (len(tree), root))
    known, wrong = reasons(), 0
    for name, _, _, files, *_ in RULES:
        if not any(files.search(path) for path in tree):
            wrong += 1
            print("source.py: no file is looked at for %s" % name)
    holds = {r[0]: r[8] for r in RULES}
    for name, path, number, place in look(tree):
        r = next((r for r in known if r.fits(name, path, place)), None)
        if r is None:
            says = "%s:%d: %s\n    %s" % (path, number, name, place[:200])
        else:
            r.used += 1
            says = holds[name] and holds[name](path, place, r.why, tree)
            says = says and "%s: %s" % (r.at, says)
        if says:
            wrong += 1
            print(says)
    for says in filter(None, (r.wrong() for r in known)):
        wrong += 1
        print(says)
    wrong += planted_in(tree)
    if wrong:
        print("\nThe rules:")
        for name, _, says, *_ in RULES:
            print("  %-24s %s" % (name, says))
        print("Put it right, or write down why it is right as it is: tests/security/allowed.txt, or rules/NAME.txt for a rule of rules/NAME.py.")
    KNOWN.keep()
    print("source.py: %d files, %d rules, %d reasons written down, %d wrong%s" % (len(tree), len(RULES), len(known), wrong, " (known from before: %d of %d)" % (KNOWN.left, KNOWN.left + KNOWN.ran) if KNOWN.left else ""))
    return 1 if wrong else 0
