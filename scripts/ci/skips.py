#!/usr/bin/env python3
"""skips.py COMMAND ... | skips.py go test ... | skips.py --self-test

A test that is asked for and doesn't run says so in a line, and is green all the same.  Nobody reads the lines of a green job.  So
the jobs of CI run under this program: it shows what COMMAND says as it is, and when COMMAND ends well although a line says that
something was skipped, the job fails, unless skips.txt names that line and says why it's right.

`go test` doesn't even say it, but with -v.  `skips.py go test ...` (what make gives as GO_TEST) runs it with -json, shows what it
would show, and a line for each test that was skipped, with its reason."""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SKIP = re.compile(r"^\s*(?:-+ |\[)?skip(?:ped)?\b", re.I)
COLOUR = re.compile(r"\x1b\[[0-9;]*m")


def known():
    """[(regular expression, why)] of skips.txt: a line is both, with a tab between"""
    out = []
    with open(os.path.join(HERE, "skips.txt"), encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip() and not line.startswith("#"):
                x = line.rstrip("\n").split("\t")
                if len(x) != 2 or not x[1].strip():
                    sys.exit("skips.txt:%d: a regular expression, a tab and the reason" % n)
                out.append((re.compile(x[0]), x[1]))
    return out


def unknown(lines, allowed):
    return [x for x in lines if SKIP.match(x) and not any(r.search(x) for r, _ in allowed)]


def watch(command, allowed):
    p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    said = []
    for raw in p.stdout:
        sys.stdout.buffer.write(raw)
        sys.stdout.buffer.flush()
        line = COLOUR.sub("", raw.decode("utf-8", "replace")).rstrip("\r\n")
        if SKIP.match(line):
            said.append(line.strip())
    rc = p.wait()
    bad = unknown(said, allowed)
    if rc or not bad:
        return rc if rc >= 0 else 128 - rc
    print("::error::green, but %d things were skipped that scripts/ci/skips.txt doesn't name.  Give the job what they need, or name them there, with the reason:" % len(bad))
    print("\n".join("  " + x for x in dict.fromkeys(bad)))
    return 1


def go(command):
    """go test with -json: a package's line, everything of a test or package that failed, and a line for each skipped test"""
    p = subprocess.Popen([command[0], "test", "-json", *command[2:]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    verbose, held = any(x in ("-v", "-test.v") for x in command[2:]), {}
    for line in p.stdout:
        try:
            e = json.loads(line)
            what = e["Action"]
        except (ValueError, KeyError, TypeError):
            print(line, end="", flush=True)
            continue
        key, test = (e.get("Package") or e.get("ImportPath"), e.get("Test")), e.get("Test")
        if what in ("output", "build-output"):
            if verbose or what == "build-output":
                print(e["Output"], end="", flush=True)
            else:
                held.setdefault(key, []).append(e["Output"])
        elif what == "skip" and test and not verbose:
            why = [x.strip() for x in held.pop(key, []) if not re.match(r"\s*(=== |--- )", x)]
            print("--- SKIP: %s: %s" % (test, " ".join(why)), flush=True)
        elif what in ("pass", "skip") and test:
            held.pop(key, None)
        elif what in ("fail", "pass", "skip") and not verbose:
            # a test that failed: all it said; a package: its last line, or all that no test of it has said
            text = held.pop(key, [])
            print("".join(text if what == "fail" else text[-1:]), end="", flush=True)
    return p.wait()


def self_test():
    allowed = [(re.compile(r"^SKIP the known one"), "known")]
    say = [sys.executable, "-c"]
    cases = [("print('ok')", 0), ("print('SKIP the known one: no card')", 0), ("print('SKIP another one')", 1), ("print('    --- SKIP: TestX (0.00s)')", 1),
             ("print('skipping nothing'); print('0 skipped')", 0), ("print('SKIP another one'); raise SystemExit(3)", 3), ("print('\\x1b[33mSKIP\\x1b[0m coloured')", 1)]
    bad = [c for c, want in cases if watch(say + [c], allowed) != want]
    print("skips.py: %d of %d cases right" % (len(cases) - len(bad), len(cases)))
    return 1 if bad else 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    if a == ["--self-test"]:
        known()
        sys.exit(self_test())
    if os.path.basename(a[0]) == "go" and a[1:2] == ["test"]:
        sys.exit(go(a))
    sys.exit(watch(a, known()))
