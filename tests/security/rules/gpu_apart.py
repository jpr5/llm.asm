"""what a GPU engine takes of a model file and both CPU engines refuse: tests/readers/accepted.txt has a line for each number of a file, tried in turn on
each reader by itself.  A GPU engine may refuse more (it runs fewer kinds of model, and says which), but what it takes beside them is a limit that it lacks or
has with another number, or a number that it reads in another way.  Each is repaired, or has its reason in gpu_apart.txt.

An engine that serves takes what two readers take (ENGINES).  The first is run.py's gpu: a CPU engine's own loader, which each of them has for its tokenizer
and which reads all of the keys, and the graph programs with their checks, which are the same for all of them.  (NVIDIA's and AMD's have x86-64's loader, the
DGX Spark's and a Mac's ARM64's; cpus_apart.py holds the two loaders against each other.)  The second is the runtime with its kernels' table.  Started by
hand with token ids, the Spark's and the Mac's programs go without that loader: what they take then is held in accepted.txt alone.

A place is ENGINE KEY: WHAT, once for each file.  WHAT: what was changed, by its form (FORMS), or everything where the lists don't name it."""
import collections
import re

from base import planted, rule

ENGINES = {"nvidia": "trace", "amd": "amd", "spark": "nv", "mac": "metal"}
FORMS = (("another type", r"of type \d+$"), ("a list", r"^an array|one number$"), ("twice", r"^twice$"), ("none", r"^none$"), ("bits", r"^bits "), ("number", r"^\d+( fitted)?$"),
         ("entries", r"^\[\d+\]|^all "), ("how many", r"^\d+ of \d+$|and one more$|^says "), ("tensor type", r"^type \d+$"), ("dimensions", r"dimension|^dim "),
         ("place", r"bytes on$|not on a line|over another one|last byte"))
NOTHING = False, frozenset()


def form(how):
    return next((name for name, pattern in FORMS if re.search(pattern, how)), "other")


def sets(hows):
    """what one reader takes: (does the list name what is refused?, the list)"""
    but = hows.startswith("all but: ")
    return but, frozenset(x for x in (hows[9:] if but else hows).split("; ") if x)


def both(a, b):
    """what two of them take"""
    if a[0] and b[0]:
        return True, a[1] | b[1]
    return False, a[1] - b[1] if b[0] else b[1] - a[1] if a[0] else a[1] & b[1]


def without(a, b):
    """what the one takes and the other doesn't"""
    return both(a, (not b[0], b[1]))


@rule("two-places-one-number", "why does a GPU engine take this of a model file when both CPU engines refuse it?", r"^tests/readers/accepted\.txt$", tests=True, exact=True)
def gpu_apart(path, text):
    said, where, tried = collections.defaultdict(dict), {}, collections.defaultdict(set)
    for number, line in enumerate(text.split("\n"), 1):
        if line.strip() and not line.startswith("#"):
            what, files, readers, hows = line.split(" | ", 3)
            for f in files.split():
                for r in readers.split():
                    said[f, what][r] = sets(hows)
                    where[f, what, r] = number
                    tried[what] |= said[f, what][r][1]
    for (f, what), by in sorted(said.items()):
        key = what if what.startswith(("tensor ", "tokenizer.", "general.")) else re.sub(r"(^| )[\w-]+\.(?=[a-z])", r"\1", what)
        for engine, reader in ENGINES.items():
            but, left = without(without(both(by.get("gpu", NOTHING), by.get(reader, NOTHING)), by.get("x86", NOTHING)), by.get("a64", NOTHING))
            if but:                                     # (all but these: then those of the changes that some line names, or else the line says it as it is)
                left = tried[what] - left or {"everything"}
            for x in sorted({how if how == "everything" else form(how) for how in left}):
                yield where[f, what, reader], "%s %s: %s" % (engine, key, x)


planted("gpu-apart", "tests/readers/accepted.txt",
        ["w.size | a.gguf | a64 x86 | 1; 2\nw.size | a.gguf | gpu nv | 1; 3\n", "w.size | a.gguf | a64 x86 | all but: 0; 7\nw.size | a.gguf | gpu metal | all but: 0\n",
         "w.size | a.gguf | a64 x86 | 1; 2\nw.size | a.gguf | gpu trace | all but: 0\n", "w.n | a.gguf | a64 | 1\nw.size | a.gguf | amd gpu | 2^32 + 1 of type 10\n",
         "w.size | a.gguf | a64 x86 | 1; 2\nw.size | a.gguf | gpu | all but: 9\nw.size | a.gguf | trace | 1; 4\n"],
        "w.size | a.gguf | a64 | 1; 2\nw.size | a.gguf | x86 | 1; 3\nw.size | a.gguf | gpu trace | 1; 3\nw.n | a.gguf | a64 x86 | all but: 0; 3\nw.n | a.gguf | gpu nv | 1; 2\n"
        "w.k | a.gguf | gpu | 1; 5\nw.k | a.gguf | metal | 2; 6\nw.m | a.gguf | trace | all but: 0\n")
