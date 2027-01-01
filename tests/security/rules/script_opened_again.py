"""A script checks a file, by its sha256, its signature or byte for byte, and then hands the same path to somebody who opens it once more: another file can
be there by then.  It is opened_again.py's kind, in shell and Python.

Shell: a path that was given to a checking program (sha256sum, cosign verify-blob, verify.sh, cmp ..), and stands in a later command.  Python: a path that a
function opens or measures, also through a function of the same file, and then opens again.  That a file is there at all is no check here: a message says so.
Each path has its reason in script_opened_again.txt, once for each script or function: PATH, or FUNCTION.PATH in Python.  It begins with one of

  own:     it is in a folder that this script, or this job of a workflow on its own machine, has made, and that nobody else can write to
  held:    whoever uses it compares it again, with what was checked
  same:    the later command only looks at it again, prints its name, moves it or deletes it: nothing is made of its bytes
  apart:   one run does only one of the two

Programs that only test and measure aren't looked at (TOOLS): nothing that they make is published."""
import ast
import re

import shell
from base import IN_THE_TREE, planted, rule

CHECKS = re.compile(r"^(?:sha\d+sum|shasum|md5sum|b2sum|cmp|minisign|gpgv?|sha|sha256|sha256_of|sum_of)$")      # (the last four are functions of ours)
QUIET = {"echo", "printf", "say", "die", "note", "check", "[", "[[", "test", "rm", "ls", "wc", "du", "stat", "export", "local", "readonly", "touch", "mkdir", "return", "case",
         "exit", "rmdir", "trap", "need_file", "need_var", ":", "warn", "md"}
PATHLIKE = re.compile(r"^(?!\$[\d@*]$).*(?:\$|/)")            # ($1 is another one in each function)
TOOLS = re.compile(r"^scripts/(?:ci|quality|bench|guess|exact)/|^scripts/(?:fuzz_|verify_|test_|count_|redzones|guard_|image_parts|gpu/\w*(?:bench|card|probe|accuracy)|dist/image-diff|"
                   r"baremetal/(?:memory|coldstart|rig)\.py)")    # they test and measure, and make nothing that is published
LOOKS = {"open": 0, "os.stat": 0, "os.lstat": 0, "os.path.getsize": 0, "os.open": 0, "shutil.copy": 0, "shutil.copyfile": 0, "shutil.copy2": 0, "zipfile.ZipFile": 0,
         "tarfile.open": 0, "np.memmap": 0, "numpy.memmap": 0, "np.fromfile": 0, "numpy.fromfile": 0, "np.load": 0, "mmap.mmap": 0}


def checked(c):
    """the paths that a command checks"""
    words = [shell.plain(w) for w in c.words]
    if CHECKS.match(c.name) and not {"-c", "--check"} & set(words):
        return [w for w in words[1:] if PATHLIKE.search(w) and not w.startswith("-")]
    if "verify-blob" in words or "verify-blob-attestation" in words or any(w.endswith("verify.sh") for w in words[:4]):
        return [words[-1]] if PATHLIKE.search(words[-1]) else []
    return []


def of_shell(path, text):
    for commands, _ in shell.scripts(path, text):
        seen, told = {}, set()
        for c in commands:
            words = {shell.plain(w) for w in c.words[1:]} | {shell.plain(r[1]) for r in c.redirects if r[0].endswith("<")}
            for p in checked(c):
                words.discard(p)
                seen.setdefault(p, c.line)
            if c.name in QUIET or not c.words:
                continue
            for p in seen:
                if p not in told and seen[p] < c.line and any(w == p or w.endswith((":" + p, "=" + p)) for w in words):
                    told.add(p)
                    yield c.line, p.replace(",", ";")


def dotted(node):
    return dotted(node.value) + "." + node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def writes(call):
    mode = call.args[1] if len(call.args) > 1 else next((k.value for k in call.keywords if k.arg == "mode"), None)
    return dotted(call.func) == "open" and isinstance(mode, ast.Constant) and re.search(r"[wax]", str(mode.value))


def of_python(text):
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return
    functions = [f for f in ast.walk(tree) if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))]
    known, before = dict(LOOKS), 0
    while len(known) != before:                             # a function that opens one of its arguments looks at it, too
        before = len(known)
        for f in functions:
            names = [a.arg for a in f.args.args]
            for call in ast.walk(f):
                n = known.get(dotted(call.func)) if isinstance(call, ast.Call) else None
                if n is not None and n < len(call.args) and isinstance(call.args[n], ast.Name) and call.args[n].id in names and not writes(call):
                    known.setdefault(f.name, names.index(call.args[n].id))
    for f in functions + [tree]:
        own = [n for n in functions if n is not f and f is tree or n in ast.walk(f) and n is not f]
        skip = {id(x) for n in own for x in ast.walk(n)}
        contents = {t.id for a in ast.walk(f) if isinstance(a, ast.Assign) for t in a.targets if isinstance(t, ast.Name)      # what was read of a file is no path
                for v in (a.value.body if isinstance(a.value, ast.IfExp) else a.value,) if isinstance(v, ast.Call) and dotted(v.func) in set(known) - set(LOOKS)}
        seen = set()
        for call in sorted((c for c in ast.walk(f) if isinstance(c, ast.Call) and id(c) not in skip), key=lambda c: (c.lineno, c.col_offset)):
            n = known.get(dotted(call.func))
            if n is None or n >= len(call.args) or isinstance(call.args[n], ast.Constant) or writes(call):
                continue
            p = ast.unparse(call.args[n]).translate({44: ";", 91: ".", 93: ""})        # (a list of reasons has , and [ for itself)
            if p in contents:
                continue
            if p in seen:
                yield call.lineno, getattr(f, "name", "-") + "." + p
            seen.add(p)


@rule("check-then-use", "a file that a script has checked and then names again can be another one by then",
      r"^(scripts|docker|deploy|\.github)/(?!.*(?:test_[^/]*|[^/]*_test|tests?)\.(?:sh|py)$)(?!site/).*(\.sh|\.py|\.yml|/tie-import)$", exact=True,
      holds=lambda path, name, why, tree: None if re.match(r"(own|held|same|apart): \w", why) else "the reason begins with own:, held:, same: or apart:")
def script_opened_again(path, text):
    if TOOLS.search(path):
        return
    yield from of_python(text) if path.endswith(".py") else of_shell(path, text)


planted("script-opened-again", "scripts/dist/x.sh", [
    'S=$(sha256sum "$F" | cut -c 1-64)\n[ "$S" = "$WANT" ] || exit 1\naws s3 cp "$F" "s3://$B/x"\n',
    'cosign verify-blob --bundle "$F.json" "$F" || exit 1\ntar xf "$F"\n',
    'cmp "$A" "$B" || exit 1\nsudo dd of=/dev/sdb < "$A"\n'],
    'S=$(sha256sum "$F" | cut -c 1-64)\n[ -s "$F" ] || die "no $F"\necho "$F has $S"\nrm -f "$F"\ntar xf "$G"\n')
IN_THE_TREE.append(("script-opened-again", "scripts/kev/kevfiles.py", None, "import os\n\n\ndef size(p):\n    with open(p, 'rb') as f:\n        return len(f.read(8))\n\n\n"
                    "def load(p):\n    if size(p) == 8:\n        return open(p, 'rb')\n"))
