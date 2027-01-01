#!/usr/bin/env python3
"""edges.py ENGINE TRACE [options] -- where each launch of a trace reads and writes, at the edges of its grid: no kernel's work is done, so a
context of 262,144 tokens takes minutes.  ENGINE, TRACE: as replay.py takes them, the trace made with TRACE_DATA=1 TRACE_GUARD=1.

Of a launch the CTAs at the corners of its grid run on the SASS emulator (up to eight), and nothing of what they write stays.  Addresses go up with
a CTA's number in our kernels, so what lies between the corners lies inside what these touch.  What a kernel reads an address from (lists of rows,
an expert's number) is as the trace has it, or 0: that needs replay.py's whole run.  An error is
  - a byte outside every allocation, counted in the bytes that were asked for (--bounds of replay.py)
  - in launches that run side by side: one that writes where another one of them reads or writes.  The spans between the corners are compared
    first; where two meet, both launches run whole, and their words are compared
  - a write into a kernel's code, or into memory of the computer by anything but an argmax

  --from N         look only from the Nth argmax on (the passes before put a request where it should be; default 0: all)
  --to N           and stop there (default: the trace's last)
  --short N        each allocation counts as N bytes shorter, which has to be found (the check's own test)
  --json FILE      how much was looked at: {kernel: [launches, different ones, bytes from an allocation's end at the nearest, those
                   whose addresses come from memory, which only replay.py looks at]}, and of each allocation how far it is written, by whom"""
import hashlib
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay  # noqa: E402
import xemu  # noqa: E402

SEEN, STATS, FOUND = {}, {}, []
MOST = {}                                               # {an allocation's address: [bytes asked for, bytes up to the last one written, by whom]}
# kernels that take addresses from what other launches wrote (which rows go to an expert, and where its rows are): only a whole run has those
LISTS = re.compile(r"k_x_moe_sum[bs]?$")
NOW = {"argmax": 0, "from": 0, "side": 0, "whole": 0}


class Look:
    """What a launch would do to the memory: its stores are noted, and nothing is written"""

    def __init__(self, mem):
        self.mem, self.reads, self.writes = mem, [], []

    def __enter__(self):
        mem = self.mem
        self.was = {n: mem.__dict__.get(n) for n in ("read", "write", "gather", "scatter")}
        read, gather = mem.read, mem.gather

        def write_(va, data):
            self.writes.append((np.atleast_1d(np.asarray(va, np.int64)), len(data)))
            if mem.exact is not None:
                mem.inside(np.atleast_1d(np.asarray(va, np.int64)), len(data), "writes")

        def scatter_(va, n, val):
            self.writes.append((np.array(va, np.int64), n))
            if mem.exact is not None:
                mem.inside(va, n, "writes")

        def read_(va, n):
            self.reads.append((np.atleast_1d(np.asarray(va, np.int64)), n))
            return read(va, n)

        def gather_(va, n):
            self.reads.append((np.array(va, np.int64), n))
            return gather(va, n)
        mem.write, mem.scatter, mem.read, mem.gather = write_, scatter_, read_, gather_
        return self

    def __exit__(self, *a):
        for n, f in self.was.items():
            if f is None:
                self.mem.__dict__.pop(n, None)
            else:
                self.mem.__dict__[n] = f


def corners(order):
    """the CTAs at the corners of a grid"""
    at = [sorted({min(o[i] for o in order), max(o[i] for o in order)}) for i in range(3)]
    have = set(order)
    return [(x, y, z) for z in at[2] for y in at[1] for x in at[0] if (x, y, z) in have]


def spans(touched, bases):
    """[(first, end)] of what was touched, one for each address among the launch's constants that it lies behind"""
    out = {}
    for va, n in touched:
        if not len(va):
            continue
        i = np.searchsorted(bases, va, "right")
        for b in np.unique(i):
            v = va[i == b]
            lo, hi = int(v.min()), int(v.max()) + n
            was = out.get(int(b))
            out[int(b)] = (lo, hi) if was is None else (min(lo, was[0]), max(hi, was[1]))
    return sorted(out.values())


def meet(a, b):
    return any(x[0] < y[1] and y[0] < x[1] for x in a for y in b)


def words_of(touched):
    w = [replay.words(va, n) for va, n in touched if len(va)]
    return np.unique(np.concatenate(w)) if w else np.zeros(0, np.int64)


class Beside:
    """the launches of the chains before this one, in the place of replay.Side: with what they read, too"""

    def __init__(self):
        self.all = []

    def add(self, name, done):
        self.all += done


class One:
    """a launch as it was looked at"""

    def __init__(self, name, k, order, how, reads, writes):
        self.name, self.k, self.order, self.how, self.reads, self.writes, self.whole = name, k, order, how, reads, writes, None

    def words(self, mem):
        """all that it touches: (read, written)"""
        if self.whole is None:
            NOW["whole"] += 1
            exact, mem.exact = mem.exact, None
            with Look(mem) as look:
                self.how["k"].syms = {"e": self.how["at"]}
                self.k.launch(ctas=self.order, mem=mem, **self.how["how"])
            mem.exact = exact
            self.whole = words_of(look.reads), words_of(look.writes)
        return self.whole


def state_of(mem):
    """what the host wrote into its state block: positions are there, not among a launch's constants"""
    return b"".join(hashlib.sha256(mem.read(a, 4096)).digest() for a, e, _ in mem.watch if e - a == replay.STATE_BLOCK)


def nearest(mem, touched):
    """how far the touched bytes stay from the end of the allocation that they are in"""
    a, e = mem.exact
    out = 1 << 62
    for va, n in touched:
        if len(va):
            i = np.maximum(np.searchsorted(a, va, "right") - 1, 0)
            out = min(out, int((e[i] - va - n).min()))
    return out


def run_launch(k, jobs, order, mem, beside=None, log=False, kind=None, **how):
    if replay.is_argmax(kind):
        NOW["argmax"] += 1
    if NOW["argmax"] < NOW["from"]:
        return [], {}
    s = STATS.setdefault(kind, [0, 0, 1 << 62, 0])
    s[0] += 1
    key = hashlib.sha256(repr((kind, how["grid"], how["block"], order[0], order[-1])).encode() + how["params"] + state_of(mem)).digest()
    one = SEEN.get(key)
    if one is None:
        p = how["params"]
        v = np.unique(np.concatenate([np.frombuffer(p[i:len(p) - (len(p) - i) % 8], np.uint64) for i in (0, 4)]).astype(np.int64))
        a, e = mem.exact
        i = np.maximum(np.searchsorted(a, v, "right") - 1, 0)
        bases = v[(v >= a[i]) & (v <= e[i])]
        with Look(mem) as look:
            try:
                k.launch(ctas=corners(order), mem=mem, **how)
            except RuntimeError as err:
                if not isinstance(err.__cause__, MemoryError):
                    raise
                if not LISTS.match(kind):
                    FOUND.append("%s grid %s outside every allocation: %s; if its addresses come from memory: LISTS" % (kind, how["grid"], err))
        if LISTS.match(kind):
            mem.out = {}
            s[3] += 1
        one = One(kind, k, order, {"k": k, "at": k.syms["e"], "how": how}, spans(look.reads, bases), spans(look.writes, bases))
        SEEN[key] = one
        s[1] += 1
        if not LISTS.match(kind):
            s[2] = min(s[2], nearest(mem, look.reads), nearest(mem, look.writes))
        if not LISTS.match(kind):
            a, e = mem.exact
            for lo, hi in one.writes:
                i = int(np.searchsorted(a, lo, "right")) - 1
                m = MOST.setdefault(int(a[i]), [int(e[i] - a[i]), 0, ""])
                if hi - a[i] > m[1]:
                    m[1:] = int(hi - a[i]), kind
        fin = replay.looked(p, mem) if kind == "k_x_fin" else ()        # (its two words of the state block, and no other place there)
        for lo, hi in one.writes:
            for x, end, computers in mem.watch:
                if lo < end and x < hi and computers and not replay.is_argmax(kind) and "argmax" not in kind and not any(w <= lo and hi <= w + 4 for w in fin):
                    FOUND.append("%s writes into the computer's memory at %#x" % (kind, lo))
    hits = {}
    if beside is not None:
        for other in beside.all:
            NOW["side"] += 1
            for how_, mine, theirs, i, j in (("writes", one.writes, other.writes, 1, 1), ("reads", one.reads, other.writes, 0, 1), ("writes over what is read by", one.writes, other.reads, 1, 0)):
                if not meet(mine, theirs):
                    continue
                w = np.intersect1d(one.words(mem)[i], other.words(mem)[j], assume_unique=True)
                k.syms = {"e": one.how["at"]}
                # (attention reads its last tile of keys and values whole and gives the positions after its own no weight: replay.py)
                if len(w) and not ("attn" in (one.name if i == 0 else other.name) and "rope" in (other.name if i == 0 else one.name) and how_ != "writes"):
                    hits[other.name, how_] = int(w[0]) << 2
    return ([one] if log else []), hits


def main():
    a = sys.argv
    NOW["from"], out = replay.opt("--from", 0), replay.opt("--json", None, str)
    last = replay.opt("--to", 0)
    if not last:                                            # (the trace's own number of argmaxes)
        b = open(a[2], "rb").read()
        last = count(a[1], a[2], b)
    a += ["--bounds", "--stop-at-argmax", str(last), "--no-noise"]
    replay.run_launch, replay.Side = run_launch, Beside
    rc = replay.run()
    for f in sorted(set(FOUND)):
        print("edges: " + f)
    n, d = (sum(s[i] for s in STATS.values()) for i in (0, 1))
    print("edges: %d launches of %d kernels, %d of them different; %d pairs side by side, %d launches run whole for them" % (n, len(STATS), d, NOW["side"], NOW["whole"]))
    if out:
        with open(out, "w") as f:
            json.dump({"kernels": STATS, "pairs": NOW["side"], "whole": NOW["whole"], "written": MOST}, f)
    return int(bool(rc or FOUND))


def count(engine, trace, b):
    """how many argmaxes there are in a trace"""
    import contextlib
    import io
    said = io.StringIO()
    argv, sys.argv = sys.argv, [sys.argv[0], engine, trace, "--names", "--stop-at-argmax", "1000000000"]
    try:
        with contextlib.redirect_stdout(said):
            replay.run()
    finally:
        sys.argv = argv
    return sum(replay.is_argmax(x.split(" ")[0]) for x in said.getvalue().split("\n") if x)


if __name__ == "__main__":
    sys.exit(main())
