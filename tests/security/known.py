r"""known.py -- what a rule found in a file, kept for the next run of source.py, here or in another checkout of this user's.

A rule's places in a file hang on the rule's own code, on the file's name and text, and on what the rule looked at in the other files (base.TREE).
All of that is in the record, by its sha256: the names of the files if a rule went through them, the text of each that it read, of those whose
name has a pattern (base.matching), or of all.  Any of it another, or no record: the rule runs.  What isn't kept is the reasons (allowed.txt, rules/NAME.txt): each run holds the places
against them anew.  The records lie in ~/.cache/tie-source (SOURCE_KNOWN: another folder, or off); GitHub's machines are new ones and have none."""
import builtins
import functools
import hashlib
import json
import os
import re
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FEW = 40                                # of single files that a rule read: with more, all of them count
MOST = 6                                # records of a rule and a file, for the branches beside each other
DAYS = 7                                # a file of records that nobody has used goes


def sha(b):
    return hashlib.sha256(b if isinstance(b, bytes) else b.encode("utf-8", "surrogatepass")).hexdigest()[:24]


class Tree(dict):
    """the files that are looked at, which notes what a rule sees of them: "" for their names, a name for its text, "~PATTERN" for
    the texts of the files that have it in their name, True for everything"""
    seen = set()

    def note(self, what):
        self.seen.add(what)
        return True

    def __iter__(self):
        self.note("")
        return dict.__iter__(self)

    def __len__(self):
        self.note("")
        return dict.__len__(self)

    def keys(self):
        self.note("")
        return dict.keys(self)

    def items(self):
        self.note(True)
        return dict.items(self)

    def values(self):
        self.note(True)
        return dict.values(self)

    def matching(self, pattern):
        self.note("~" + pattern)
        return Files.last.matching(pattern)

    def copy(self):
        return dict(self.items())

    def __eq__(self, other):
        return self.note(True) and dict.__eq__(self, other)

    __hash__ = None

    def __contains__(self, k):
        self.note(k)
        return dict.__contains__(self, k)

    def __getitem__(self, k):
        self.note(k)
        return dict.__getitem__(self, k)

    def get(self, k, other=None):
        self.note(k)
        return dict.get(self, k, other)


def cached(fn):
    """functools.lru_cache for a function that looks at the other files: whoever gets its answer has seen what it saw"""
    memo = {}

    @functools.wraps(fn)
    def ask(*a):
        if a not in memo or memo[a][2] != Files.now:
            before, Tree.seen = Tree.seen, set()
            try:
                memo[a] = fn(*a), Tree.seen, Files.now
            finally:
                Tree.seen = before
        Tree.seen |= memo[a][1]
        return memo[a][0]
    return ask


class Files:
    """the sha256 of each file, of their names and of all, of the tree that is looked at now"""
    now, last = 0, None                 # another number for another tree
    text = {}

    def __init__(self, tree):
        Files.now, Files.last = Files.now + 1, self
        self.tree, self.sums, self.some = tree, {}, {}

    def matching(self, pattern):
        if pattern not in self.some:
            self.some[pattern] = tuple(sorted((n, dict.__getitem__(self.tree, n)) for n in dict.keys(self.tree) if re.search(pattern, n)))
        return self.some[pattern]

    def of(self, what):
        if what not in self.sums:
            t = self.tree
            if what is True:
                self.sums[what] = sha("".join("%s %s\n" % (n, self.of(n)) for n in sorted(dict.keys(t))))
            elif what == "":
                self.sums[what] = sha("\n".join(sorted(dict.keys(t))))
            elif what.startswith("~"):
                self.sums[what] = sha("".join("%s %s\n" % (n, self.of(n)) for n, _ in self.matching(what[1:])))
            else:
                x = dict.get(t, what)
                if x is not None and x not in Files.text:
                    Files.text[x] = sha(x)
                self.sums[what] = Files.text[x] if x is not None else "-"
        return self.sums[what]


def code_of(fn):
    """the rule's own file and the shared ones, and the other rules' files that it takes something from"""
    todo, seen = {sys.modules[fn.__module__].__file__} | {os.path.join(HERE, n) for n in ("source.py", "base.py", "shell.py", "known.py")}, {}
    while todo:
        p = os.path.realpath(todo.pop())
        with open(p, "rb") as f:
            b = f.read()
        seen[os.path.relpath(p, os.path.realpath(HERE))] = sha(b)
        for name in re.findall(r"^\s*(?:from|import) +(\w+)", b.decode(), re.M):
            q = os.path.realpath(os.path.join(HERE, "rules", name + ".py"))
            if os.path.exists(q) and os.path.relpath(q, os.path.realpath(HERE)) not in seen:
                todo.add(q)
    return sha(sys.version + json.dumps(seen, sort_keys=True))


def alone(fn, path, text):
    """a rule's places; it reads no file by itself, because nobody would know that they hang on that one"""
    def refuse(*a, **k):
        raise RuntimeError("%s opens %s: a rule sees the other files by base.matching and base.TREE alone" % (fn.__name__, a[:1]))
    was, builtins.open = builtins.open, refuse
    try:
        return [tuple(x) for x in fn(path, text)]
    finally:
        builtins.open = was


class Known:
    def __init__(self):
        self.at = os.environ.get("SOURCE_KNOWN") or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "tie-source")
        self.off, self.rules, self.new, self.ran, self.left = self.at == "off", {}, set(), 0, 0

    def rule(self, name, fn):
        if name not in self.rules:
            code, d = code_of(fn), {}
            p = os.path.join(self.at, "%s-%s.json" % (name, code))
            if not self.off:
                try:
                    with open(p, encoding="utf-8") as f:
                        d = json.load(f)
                    os.utime(p)
                except (OSError, ValueError):
                    d = {}
            self.rules[name] = p, d if isinstance(d, dict) else {}
        return self.rules[name][1]

    def places(self, name, fn, path, text, files):
        """[(number, line)], from a record or from the rule"""
        if self.off:
            return alone(fn, path, text)
        key = path + " " + files.of(path)
        have = self.rule(name, fn).setdefault(key, [])
        for r in have:
            if all(files.of(True if k == "*" else k) == v for k, v in r[0].items()):
                self.left += 1
                return [tuple(x) for x in r[1]]
        Tree.seen = set()
        out = alone(fn, path, text)
        saw = Tree.seen - {path}
        saw = {"*"} if True in saw or len(saw) > FEW else saw
        have.insert(0, [{k: files.of(True if k == "*" else k) for k in saw}, out])
        del have[MOST:]
        self.new.add(name)
        self.ran += 1
        return out

    def keep(self):
        """what is new, each rule's in a file of its own; one that another run has written meanwhile is a loss of time and no more"""
        if self.off or not self.new:
            return
        try:
            os.makedirs(self.at, mode=0o700, exist_ok=True)
            for name in self.new:
                p, d = self.rules[name]
                with tempfile.NamedTemporaryFile("w", dir=self.at, prefix=".new-", encoding="utf-8", delete=False) as f:
                    json.dump(d, f)
                os.replace(f.name, p)
            for n in os.listdir(self.at):
                p = os.path.join(self.at, n)
                if re.fullmatch(r"[\w-]+-[0-9a-f]{24}\.json", n) and time.time() - os.stat(p).st_mtime > DAYS * 86400:
                    os.unlink(p)
        except OSError as e:
            print("source.py: nothing is kept for the next run: %s" % e, file=sys.stderr)
        self.new = set()


KNOWN = Known()
