#!/usr/bin/env python3
"""test_card_ways.py PACK=ENGINE[,SMS] .. [--show] [--only WORD] [--jobs N] -- a test that compares two ways of a GPU engine really has two.

tests/exact/ways.py for the cards.  Tests run the engine a second time with a switch that makes it go another way (a prompt in smaller chunks, several
requests in one pass) and want the same logits.  Where the switch does nothing, such a test compares a way with itself and stays green whatever is wrong.
tests/exact/card_ways.txt has a line for each such switch, and here the engine writes down what it would start with and without it: no GPU, no weights
(ENGINE and the files as in test_launch_types.py).

  SWITCHES => SWITCHES | packs | file, mode | command | what is different with the second | who compares by it

-NAME: that kernel goes, +NAME: it comes (* stands for anything, -a|b: one of them); launches: there are more or fewer of them; args: the same
kernels, with other arguments or grids; submits: the same launches, handed to the card in other parts.  same: the switch does nothing there, which is right, and the last field says why.  command: ids N (a prompt
of N tokens, two written), again N M (a prompt of N, then one of M that begins with it), slots N N .. (requests of N tokens at a time).
--show: what each line's switches change, and no judgement."""
import argparse
import collections
import concurrent.futures
import fnmatch
import hashlib
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_launch_types as types  # noqa: E402

TABLE = os.path.join(HERE, "../../tests/exact/card_ways.txt")


def table(packs):
    """[(line, first, second, packs, file, mode, command, wanted)]"""
    out = []
    with open(TABLE, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip() or line.startswith("#"):
                continue
            p = [x.strip() for x in line.split(" | ")]
            if len(p) != 6 or " => " not in " %s " % p[0] or not p[4] or len(p[5]) < 8 or not re.fullmatch(r"\S+, (fast|exact)", p[2]) or not re.fullmatch(r"(ids|again|slots)( \d+)+", p[3]):
                sys.exit("card_ways.txt:%d: SWITCHES => SWITCHES | packs | file, mode | command | what is different | who compares by it" % n)
            first, second = ([x.split("=", 1) for x in s.split()] for s in (" %s " % p[0]).split(" => "))
            on = [x for x in packs if any(fnmatch.fnmatch(x, y) for y in p[1].split())]
            if on:
                out.append((n, dict(first), dict(second), on, *p[2].split(", "), p[3].split(), p[4].split()))
    return out


def launches(engine, folder):
    """[(kernel, its launch: its grid and its arguments)] of a trace"""
    b, known, out, p = open(folder + "/trace.bin", "rb").read(), [], [], 0
    names, parts = [k for k, _ in types.launches(engine, folder)], []
    while p < len(b):
        kind = b[p:p + 1]
        if kind == b"L":
            size = 544 if engine.amd else 1040
            known.append(hashlib.sha256(b[p + 8:p + size]).digest())
            p += size
        else:
            parts += [len(known)] if kind == b"S" else []
            p += 32 + (4 * struct.unpack_from("<Q", b, p + 8)[0] if kind == b"S" else 0)
    if len(known) != len(names):
        sys.exit("test_card_ways.py: a trace that reads in two ways")
    return list(zip(names, known)), parts


def went(job):
    """what the engine starts with these switches"""
    path, sms, model, mode, command, switches, folder = job
    engine = types.Engine(path)
    with tempfile.TemporaryDirectory(dir=folder) as d:
        what, sizes = command[0], [int(x) for x in command[1:]]
        for i, n in enumerate(sizes):
            with open("%s/ids%d" % (d, i), "w") as f:
                f.write(",".join(str(300 + k % 977 + 1000 * (i if what == "slots" else 0)) for k in range(n)))
        args = {"ids": ["ids0", "2"], "again": [x for i in range(len(sizes)) for x in ("a:ids%d" % i, "1")],
                "slots": [x for i, n in enumerate(sizes) for x in ("0", str(max(1, n - 3)), "ids%d" % i)]}[what]
        env = {k: v for k, v in os.environ.items() if not k.startswith("TIE_")}
        env.update(TIE_MAX_SEQ="1024", TIE_EXACT="t" if mode == "exact" else "0", TIE_FAST="0", TIE_CACHED="1", **({"TIE_SMS": sms} if sms else {}))
        if os.path.exists(model[:-5] + ".ple"):
            env["TIE_PLE_PATH"] = model[:-5] + ".ple"
        env.update(switches)
        r = subprocess.run([engine.path, model, what] + args, cwd=d, env=env, capture_output=True, timeout=900)
        if r.returncode or not os.path.exists(d + "/tensors.bin"):
            return "%s: ends with %d: %s" % (" ".join("%s=%s" % x for x in switches.items()) or "as it is", r.returncode, r.stderr.decode("utf-8", "replace").strip()[-200:]), ([], [])
        return "", launches(engine, d)


def judge(wanted, first, second):
    """what isn't as the line says"""
    a, b = (collections.Counter(k for k, _ in x[0]) for x in (first, second))
    if wanted == ["same"]:
        return "" if first == second else "the line says that it does nothing, and it does"
    out = []
    for w in wanted:
        if w == "launches":
            ok = len(first[0]) != len(second[0])
        elif w == "args":
            ok = a == b and first[0] != second[0]
        elif w == "submits":
            ok = first[0] == second[0] and first[1] != second[1]
        else:
            gone = a.keys() - b.keys() if w[0] == "-" else b.keys() - a.keys()
            ok = w[0] in "+-" and any(fnmatch.filter(gone, x) for x in w[1:].split("|"))
        if not ok:
            out.append(w)
    return "not so: " + ", ".join(out) if out else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("packs", nargs="+")
    ap.add_argument("--only", default="")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--jobs", type=int, default=min(12, os.cpu_count()))
    a = ap.parse_args()
    packs = {}
    for p in a.packs:
        name, _, rest = p.partition("=")
        path, _, sms = rest.partition(",")
        packs[name] = os.path.abspath(path), sms
    rows = [r for r in table(packs) if a.only in " ".join("%s=%s" % x for s in r[1:3] for x in s.items()) + " " + r[4]]
    bad = 0
    with tempfile.TemporaryDirectory(prefix="card-ways-") as d, concurrent.futures.ProcessPoolExecutor(a.jobs) as pool:
        files, runs = {}, {}
        for name in sorted({r[4] for r in rows}):
            found = [m for m in types.models("^" + name + "$")]
            if len(found) != 1:
                sys.exit("card_ways.txt: %d files have the name %s" % (len(found), name))
            _, _, _, write, what, more = found[0]
            files[name] = "%s/%d.gguf" % (d, len(files))
            write(files[name], *what)
            if more:
                types.real.write(files[name][:-5] + ".ple", more)
        for n, first, second, on, file, mode, command, wanted in rows:
            for pack in on:
                for sw in (first, second):
                    key = pack, file, mode, tuple(command), tuple(sorted(sw.items()))
                    if key not in runs:
                        runs[key] = pool.submit(went, (*packs[pack], files[file], mode, command, sw, d))
        for n, first, second, on, file, mode, command, wanted in rows:
            for pack in on:
                x, y = (runs[pack, file, mode, tuple(command), tuple(sorted(sw.items()))].result() for sw in (first, second))
                what = "%s, %s, %s, %s: %s => %s" % (pack, file, mode, " ".join(command), *(" ".join("%s=%s" % x for x in s.items()) for s in (first, second)))
                if a.show:
                    k, m = (collections.Counter(z for z, _ in w[1][0]) for w in (x, y))
                    print("%s: %s" % (what, x[0] or y[0] or "%d and %d launches%s; goes: %s; comes: %s" % (
                        len(x[1][0]), len(y[1][0]), ", args" if k == m and x[1][0] != y[1][0] else ", submits" if x[1] != y[1] else ", the same", " ".join(sorted(k.keys() - m.keys())[:8]), " ".join(sorted(m.keys() - k.keys())[:8]))), flush=True)
                    continue
                why = x[0] or y[0] or judge(wanted, x[1], y[1])
                bad += bool(why)
                print("%s %s%s" % ("FAIL" if why else "ok  ", what, ": card_ways.txt:%d: %s" % (n, why) if why else ""), flush=True)
    print("test_card_ways: %d lines, %d runs of the engines, %d wrong" % (len(rows), len(runs), bad))
    return int(bad > 0 or not rows)


if __name__ == "__main__":
    sys.exit(main())
