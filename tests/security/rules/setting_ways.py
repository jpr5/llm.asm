"""Every setting of an image without an operating system, of the server and of tie says whether it makes the program go another way to the same result, and
if it does, which test sees that the other way was taken.

A test that compares two ways, a cloud's clock and the timer's, a prompt with its start kept and one read whole, compares a way with itself where
the setting does nothing: a key that nobody reads, a value that is refused without a word, a machine that hasn't got the other way.  So each has its
reason in setting_ways.txt, which begins with one of

  way: FILE: TEXT    another way to the same result.  The test in FILE goes both, and TEXT, which stands there, is what it looks at to see the second one
  else: ..           it says what to run, where, for whom or how much of it, or chooses another mode, whose answers are others

second_way.py does the same for the engines' own switches."""
import re

from base import planted, rule

IMAGE = re.compile(r'^\s+(?:db|\.asciz)\s+"([a-z][a-z0-9_]*)"(?:, 0)?\s*$|(?:\bdb|\.ascii)\s+"(TIE_[A-Z_]+)="')    # cfg's list of keys, and the lines of the user data
SERVER = re.compile(r'\b(?:str|num|dur|flt)\([^,]+, "[a-z0-9-]+", "([A-Z][A-Z0-9_]*)"|\bfs\.\w+\((?:&[\w.]+, )?"([a-z0-9-]+)"')
READ = re.compile(r'\b(?:Getenv|LookupEnv|settings\.Get|envTrue|envFalse|env)\("(TIE_[A-Z_]+)"')


def seen(path, name, why, tree):
    if why.startswith("else: "):
        return None
    m = re.match(r"way: ([\w./-]+): (.+)$", why)
    if not m:
        return "the reason begins with way: FILE: TEXT or else:"
    return None if m[2] in tree.get(m[1], "") else "%s doesn't have the text %r" % (m[1], m[2])


@rule("two-ways-are-one", "does this setting take another way to the same result, and which test sees that it was taken?",
      r"^((x86|aarch64)/baremetal/platform/(cfg|metadata)\.(asm|s)|server/(main|promptmode)\.go|server/cmd/tie/(?!.*_test\.go$)\w+\.go|server/internal/modules/modules\.tsv)$", exact=True, holds=seen)
def setting_ways(path, text):
    had = set()
    for number, line in enumerate(text.split("\n"), 1):
        names = [m[1] or m[2] for m in (IMAGE if path.endswith((".asm", ".s")) else SERVER).finditer(line)]
        if path.endswith(".tsv"):       # (tie build's options for the modules come from their list)
            names = re.findall(r"\t(--[a-z0-9-]+)\t", line)
        elif path.startswith("server/") and "/cmd/" not in path:
            names += [m[1] for m in READ.finditer(line)]
        elif path.startswith("server/"):
            names = ["--" + n for n in names]
        for name in names:
            if name not in had:
                had.add(name)
                yield number, name


planted("setting-ways", "server/main.go", ['\tnum(&c.X, "x", "X_WAY", 0, "")\n', '\tif envTrue("TIE_OTHER") {\n', '\tfs.BoolVar(&c.Y, "other", false, "")\n'], '\tlog.Print("TIE_OTHER is set")\n')
