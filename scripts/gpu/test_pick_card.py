#!/usr/bin/env python3
"""test_pick_card.py ENGINE NO-LOCK DEAD EARLY MODEL DEVICES -- which of a host's GPUs an engine takes (gpu/bm/linux/pick_card.inc), without a GPU.

The four programs are the container's tie-gpu on the tracing driver (scripts/gpu/test_pick_card.sh), with DEVICES/nvidiaN for /dev/nvidiaN: GPU N
has N x 1,000 MiB more free than GPU 0; NO-LOCK takes no notice of a lock, and must fail what two engines at once are asked here; in DEAD, GPU 1 doesn't start.
EARLY asks the card what it is before it has started it: the tracing driver ends an engine that does, in every test that runs on it."""
import os
import re
import subprocess
import sys
import tempfile
import time

engine, no_lock, dead, early, model, devices = map(os.path.abspath, sys.argv[1:7])
bad = 0


def gpus(n):
    for i in range(8):
        p = "%s/nvidia%d" % (devices, i)
        if i < n:
            open(p, "w").close()
        elif os.path.exists(p):
            os.unlink(p)


class Engine:
    def __init__(self, prog):
        self.dir = tempfile.TemporaryDirectory()                        # (each writes its trace.bin where it stands)
        self.err = open(self.dir.name + "/err", "w+")
        self.p = subprocess.Popen([prog, "-m", model, "-c", "512", "-t", "1", "--fast", "--worker"], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self.err, cwd=self.dir.name)

    def says(self):
        until = time.monotonic() + 120
        while time.monotonic() < until:
            t = open(self.dir.name + "/err").read()
            if "READY" in t or self.p.poll() is not None:
                return t
            time.sleep(0.05)
        return "nothing in 120 s"

    def end(self):
        self.p.kill()
        self.p.wait()


def took(t):
    """(the GPU that it runs on, how many it chose from, whether it shares one)"""
    on, of = re.search(r"GPU (\d+) of the host by PCI address", t), re.search(r"gpu: (\d+) GPUs here: taking GPU (\d+), which has (\d+) MiB", t)
    if not on or "READY" not in t:
        return "did not start: " + t[-300:]
    if of and of[2] != on[1]:
        return "chose GPU %s and runs on %s" % (of[2], on[1])
    return int(on[1]), int(of[1]) if of else 0, "sharing one" in t


def run(prog, n):
    e = [Engine(prog) for _ in range(n)]
    t = [took(x.says()) for x in e]
    return e, t


def check(what, ok, got):
    global bad
    bad += not ok
    print("%s  %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else ": %s" % (got,)), flush=True)


def case(what, n, prog, engines, want):
    gpus(n)
    e, t = run(prog, engines)
    for x in e:
        x.end()
    check(what, sorted(t, key=str) == sorted(want, key=str), t)


case("one GPU: taken, and nothing is chosen", 1, engine, 1, [(0, 0, False)])
case("three GPUs: the one with the most memory free", 3, engine, 1, [(2, 3, False)])
case("two engines at the same moment, two GPUs: one each", 2, engine, 2, [(0, 2, False), (1, 2, False)])
case("three engines, two GPUs: the third shares one, and says so", 2, engine, 3, [(0, 2, False), (1, 2, False), (0, 0, True)])
case("the GPU with the most memory doesn't start: the other", 2, dead, 1, [(0, 2, False)])
gpus(2)
a, t = run(engine, 1)
a[0].end()
b, u = run(engine, 1)
b[0].end()
check("an engine that has ended has no GPU any more", t == u == [(1, 2, False)], (t, u))
gpus(2)
e, t = run(no_lock, 2)
for x in e:
    x.end()
check("the mistake is found: no notice of the lock", sorted(t, key=str) != [(0, 2, False), (1, 2, False)] and all(isinstance(x, tuple) for x in t), t)
e = Engine(early)
t = e.says()
check("the mistake is found: the card is asked before it is started", "before gpu_init has started it" in t and e.p.wait() == 97, t[-300:])
print("test_pick_card: %s" % ("%d FAILED" % bad if bad else "ok"))
sys.exit(1 if bad else 0)
