#!/usr/bin/env python3
"""ways.py --arch x86|a64 --bin CMD [--bin35 CMD] [--qemu CMD] [--show] [--only WORD] [--jobs N] -- a test that compares two ways really has two.

Many tests run the engine twice, the second time with a switch that makes it go another way (a prompt one token at a time and not in chunks), and
want the same bytes.  Where the switch does nothing, the test compares a way with itself and stays green whatever is wrong.  So ways.txt has a line for
each such switch, and here the engine runs with and without it under qemu-user, which writes down every piece of code that it comes to:

  SWITCHES => SWITCHES | engines (x86, a64) | cases of models_test.py | what goes (-NAME) or comes (+NAME) with the second | who compares by it

NAME is a function, * stands for anything, and -a|b: one of them.  threads=N..: the worker has so many threads.  same: the switch does nothing there, which
is right, and the last field says why; a test must not use it as a second way there, and it's an error here when it does something after all.
An engine for this needs its symbols (mk/ways.mk links one).  --show: what each line's switches change, and no judgement."""
import argparse
import bisect
import fnmatch
import os
import re
import shlex
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import models_test as mt  # noqa: E402

TABLE = os.path.join(HERE, "ways.txt")


def table(arch):
    """[(line, first, second, cases, wanted, who)]"""
    out = []
    with open(TABLE, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip() or line.startswith("#"):
                continue
            p = [x.strip() for x in line.split(" | ")]
            if len(p) != 5 or " => " not in " %s " % p[0] or not p[3] or len(p[4]) < 8:
                sys.exit("ways.txt:%d: SWITCHES => SWITCHES | engines | cases | what goes or comes | who compares by it" % n)
            names = [c for x in p[2].split() for c in fnmatch.filter(mt.CASES, x)]
            if not names or not set(p[1].split()) <= {"x86", "a64"}:
                sys.exit("ways.txt:%d: no such case, or engine" % n)
            if arch in p[1].split():
                first, second = (" %s " % p[0]).split(" => ")
                out.append((n, first.split(), second.split(), names, p[3].split(), p[4]))
    return out


def symbols(program, nm):
    r = subprocess.run([nm, "-n", program], check=True, capture_output=True, text=True).stdout
    s = sorted({(int(p[0], 16), p[2]) for p in map(str.split, r.splitlines()) if len(p) == 3 and p[1] in "tT" and not re.search(r"[.$]", p[2])})
    if len(s) < 100:
        sys.exit("ways.py: %s has no symbols" % program)
    return [a for a, _ in s], [n for _, n in s]


def reached(name, cmd, qemu, syms, switches):
    """the functions that the engine comes to in one request of the case, as models_test.py sends it, and how many threads it has"""
    c = mt.CASES[name]
    with tempfile.TemporaryDirectory(prefix="ways-") as tmp:
        path, log = os.path.join(tmp, "m.gguf"), os.path.join(tmp, "log")
        blob = c["build"]()
        blob, ple = blob if isinstance(blob, tuple) else (blob, b"")
        for p, b in ((path, blob), (path + ".ple", ple)):
            if b:
                with open(p, "wb") as f:
                    f.write(b)
        flags = ["-c", "2048"] + ([] if "-t" in switches else ["-t", "2"]) + (["--kv", mt.KV[c["kv"]]] if c["kv"] is not None and "--kv" not in switches else []) + (["--ple", path + ".ple"] if ple else [])
        got = mt.steps(shlex.split(qemu) + ["-d", "in_asm,strace", "-D", log] + cmd, path, mt.prompt(c), 2, flags + switches)
        if isinstance(got, str):
            return "%s: %s" % (" ".join(switches), got[-300:]), set(), 0
        seen, threads = set(), 1
        with open(log, errors="replace") as f:
            for line in f:
                m = re.match(r"0x([0-9a-f]+):", line)
                if m:
                    i = bisect.bisect_right(syms[0], int(m[1], 16)) - 1
                    if i >= 0:
                        seen.add(syms[1][i])
                threads += len(re.findall(r"\bclone3?\(", line))
        return "", seen, threads


def judge(wanted, first, second):
    """what isn't as the line says"""
    if wanted == ["same"]:
        return "" if first[1] == second[1] else "the line says that it does nothing, and it does"
    out = []
    for w in wanted:
        if w.startswith("threads="):
            if [str(first[2]), str(second[2])] != w[8:].split(","):
                out.append("%d and %d threads" % (first[2], second[2]))
            continue
        a, b = (first[1], second[1]) if w[0] == "-" else (second[1], first[1])
        if not any(fnmatch.filter(a - b, x) for x in w[1:].split("|")):
            out.append(w)
    return " ".join(out) and "not so: " + ", ".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True, choices=("x86", "a64"))
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bin35")
    ap.add_argument("--qemu")
    ap.add_argument("--nm", default="nm")
    ap.add_argument("--only", default="")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--jobs", type=int, default=max(1, len(os.sched_getaffinity(0)) // 2))
    a = ap.parse_args()
    qemu = a.qemu or {"x86": "qemu-x86_64 -cpu max", "a64": "qemu-aarch64 -cpu max"}[a.arch]
    bins = {False: shlex.split(a.bin), True: shlex.split(a.bin35 or a.bin)}
    syms = {q: symbols(b[-1], a.nm) for q, b in bins.items()}
    rows, bad = [r for r in table(a.arch) if a.only in " ".join(r[1] + ["=>"] + r[2] + r[3])], 0
    with ProcessPoolExecutor(a.jobs) as pool:
        runs = {}
        for _, first, second, names, _, _ in rows:
            for name in names:
                for sw in (first, second):
                    q = bool(mt.CASES[name]["q35"])
                    runs.setdefault((name, tuple(sw)), pool.submit(reached, name, bins[q], qemu, syms[q], sw))
        for n, first, second, names, wanted, _ in rows:
            for name in names:
                x, y = (runs[name, tuple(sw)].result() for sw in (first, second))
                what = "%s => %s, %s" % (" ".join(first), " ".join(second), name)
                if a.show:
                    print("%s: %s" % (what, x[0] or y[0] or "threads %d, %d; goes: %s; comes: %s" % (x[2], y[2], " ".join(sorted(x[1] - y[1])[:12]), " ".join(sorted(y[1] - x[1])[:12]))), flush=True)
                    continue
                why = x[0] or y[0] or judge(wanted, x, y)
                bad += bool(why)
                print("%s %s%s" % ("FAIL" if why else "ok  ", what, ": ways.txt:%d: %s" % (n, why) if why else ""), flush=True)
    print("ways: %d lines, %d runs of the engine, %d wrong" % (len(rows), len(runs), bad))
    return int(bad > 0 or not rows)


if __name__ == "__main__":
    sys.exit(main())
