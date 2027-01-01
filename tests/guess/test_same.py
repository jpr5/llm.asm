#!/usr/bin/env python3
"""The same request gets the same text and the same guesses every time from the NVIDIA engine in exact mode: whether and how much
it guesses follows from the request and from constants, never from a clock (gpu/bm/many_guess.inc).  Fast mode makes no such promise.

Greedy requests, each asked --times times: half of them in one process after the other on a quiet machine, half while every CPU
is busy (and with --beside a second engine writes on the same card).  One text each, and the same number of guesses, right guesses and passes in every process.

  test_same.py --bin tie-gpu --model FILE [--args "--exact --guess auto"] [--times 20] [--only edit,json] [--max 250] [--ctx 12288] [--beside]
"""
import argparse, os, re, shlex, subprocess, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench
from texts import TEXTS

ap = argparse.ArgumentParser()
ap.add_argument("--bin", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--args", default="--exact --guess auto")
ap.add_argument("--times", type=int, default=20)
ap.add_argument("--only", default="edit,json,tools,code,prose")
ap.add_argument("--max", type=int, default=250)
ap.add_argument("--ctx", type=int, default=12288)
ap.add_argument("--beside", action="store_true")
a = ap.parse_args()


class Engine(bench.Engine):
    def __init__(self, more):
        self.err = tempfile.TemporaryFile("w+")
        self.p = subprocess.Popen([a.bin, "-m", a.model, "--worker", "-c", str(a.ctx), "-t", "4", "--slots", "4"] + shlex.split(more), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err)
        if self.read()[0] != bench.READY:
            raise SystemExit("the engine isn't ready")

    def tally(self):
        self.close()
        self.err.seek(0)
        return re.findall(r"guess-ahead: (\d+) of (\d+) guesses right, in (\d+) passes", self.err.read())


bad = guesses = 0
for k in a.only.split(","):
    seen = {}
    for busy in (0, 1):
        load = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(os.cpu_count() * busy)]
        other = Engine("--fast --guess off") if busy and a.beside else None
        try:
            e = Engine(a.args)
            for i in range(a.times // 2):
                if other:
                    other.p.stdin.flush()
                    b = TEXTS["prose"].encode()
                    p = bench.struct.pack("<IIffQII", 5, 2000, 0.0, 0.95, 7, 1, 0) + bench.struct.pack("<II", 3, len(b)) + b
                    if i == 0:
                        other.p.stdin.write(bench.struct.pack("<IBBH", len(p), 1, bench.GEN, 0) + p); other.p.stdin.flush()
                seen.setdefault(tuple(e.ask([TEXTS[k]], a.max, 0.0)[0]["ids"]), []).append("busy" if busy else "quiet")
            t = e.tally()
        finally:
            for q in load:
                q.kill(); q.wait()
            if other:
                other.p.kill(); other.p.wait()
        seen.setdefault("tally", []).append(t)
    n, m = len(seen) - 1, seen["tally"]
    guesses += sum(int(x[0][1]) for x in m if x)
    ok = n == 1 and m[0] == m[1]
    bad += not ok
    print("%-8s %d times: %d text%s, guesses (right, made, passes) quiet %s, busy %s%s" % (k, a.times, n, "s" * (n != 1), *[x[0] if x else "none" for x in m], "" if ok else "   NOT THE SAME"), flush=True)
if not guesses:
    raise SystemExit("no request had guesses: this shows nothing")
sys.exit(bad > 0)
