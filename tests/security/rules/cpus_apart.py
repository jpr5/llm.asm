"""what one CPU engine takes of a model file and the other refuses: tests/readers/accepted.txt has a line for each number of a file, tried in
turn on each engine by itself.  This lays the lines of the two side by side: a limit that one of them lacks, or has with another number,
shows as a difference, and each difference has its reason in cpus_apart.txt or is repaired"""
import collections

from base import planted, rule


@rule("two-places-one-number", "why does one CPU engine take this of a model file and the other doesn't?", r"^tests/readers/accepted\.txt$", tests=True, exact=True)
def cpus_apart(path, text):
    said, where = collections.defaultdict(dict), {}
    for number, line in enumerate(text.split("\n"), 1):
        if line.strip() and not line.startswith("#"):
            what, files, readers, hows = line.split(" | ", 3)
            for f in files.split():
                for r in set(readers.split()) & {"x86", "a64"}:
                    said[f, what][r] = hows
                    where[f, what] = number
    for (f, what), by in sorted(said.items()):
        if by.get("x86") != by.get("a64"):
            yield where[f, what], "%s %s" % (f.rsplit(".", 1)[0], what)


planted("cpus-apart", "tests/readers/accepted.txt", ["w.size | a.gguf | x86 | 1; 2\nw.size | a.gguf | a64 | 1\n", "w.size | a.gguf b.gguf | a64 gpu | 1\n"],
        "w.size | a.gguf | a64 x86 | 1; 2\nw.size | b.gguf | gpu | 3\n")
