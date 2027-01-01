#!/usr/bin/env python3
"""lost_card_test.py TIE_GPU MODEL.gguf [--times N] [--slots N] [--exact|--fast]

On a card: a worker ends while the GPU is still at its pass, and the next one starts at once.  TIE_GPU is an nvidia-linux build
with BM_FAMFLAGS=-DWAIT_TEST (gpu/bm/linux/family.asm nv_wait), whose limit for a wait this test makes small in the middle.
N times, by turns:

  exits   the wait ends the process, as after 30 s
  told    the wait says it to the op runtime: ERROR 16 for each request, nothing more for the GPU, exit 5

After each: the card's memory is free as before (nvidia-smi, at once), and a new worker's answers, some of them beside each other,
are byte for byte those of a worker on a card where nothing had happened.
"""
import os
import random
import struct
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.dup2(os.memfd_create("limit"), 9)
if "--fails" not in sys.argv:
    sys.argv.append("--fails")              # (gpu_slots_test.Worker hands descriptor 9 on)
import gpu_slots_test as st  # noqa: E402


def used():
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])


def main():
    a = sys.argv[1:]
    def opt(name, d):
        return int(a[a.index(name) + 1]) if name in a else d
    prog, model, times, n = a[0], a[1], opt("--times", 20), opt("--slots", 4)
    mode = "--fast" if "--fast" in a else "--exact"
    os.environ.setdefault("CTX", "4096")
    r = random.Random(5)
    reqs = [([r.randrange(100, 20000) for _ in range(k)], m) for k, m in ((40, 24), (700, 16), (3, 32), (1500, 8))]

    def limit(us, told):
        os.pwrite(9, struct.pack("<II", us, told), 0)

    def answers(w):
        out = []
        for s, (ids, m) in enumerate(reqs):         # alone, one after the other
            g = {0: st.Got()}
            w.send(st.gen(0, ids, m))
            w.take(g, g[0].over)
            out.append((g[0].ids, g[0].text, g[0].error))
        g = {s: st.Got() for s in range(min(n, len(reqs)))}
        w.send(b"".join(st.gen(s, *reqs[s]) for s in g))
        w.take(g, lambda: all(x.over() for x in g.values()))
        return out + [(x.ids, x.text, x.error) for x in g.values()]

    limit(0, 0)
    before = used()
    w = st.Worker(prog, model, n, mode)
    want = answers(w)
    st.check("%s: a worker on a card where nothing happened: answers" % mode[2:], all(e is None and ids for ids, _, e in want))
    w.close()
    late = bad = 0
    for t in range(times):
        told = t & 1
        w = st.Worker(prog, model, n, mode)
        got = {s: st.Got() for s in range(n)}
        limit(r.choice([300, 1000, 3000, 8000]), told)
        w.send(b"".join(st.gen(s, [r.randrange(100, 20000) for _ in range(r.choice([900, 2000, 3000]))], 50) for s in range(n)))
        while True:
            typ, slot, p = w.read()
            if typ is None:
                break
            got[slot].add(typ, p)
        t0 = time.time()
        rc = w.p.wait(60)
        free = used()                               # (before anything else starts)
        limit(0, 0)
        errors = [g.error for g in got.values()]
        late += rc == 5
        ok = rc == 5 and errors == ([16] * n if told else [None] * n) and free <= before + 64
        w = st.Worker(prog, model, n, mode)
        same = answers(w) == want
        end, _ = w.close()
        ok = ok and same and end == 0
        bad += not ok
        print("%s  %2d %s: exit %d, errors %s, card %d MiB (before: %d), answers %s, exit %d, %.1f s" % ("ok  " if ok else "FAIL", t + 1,
              "told " if told else "exits", rc, errors, free, before, "the same" if same else "OTHERS", end, time.time() - t0), flush=True)
    st.check("%s: %d times a pass outlived its worker" % (mode[2:], late), late == times and not bad, "%d wrong" % bad)
    return 1 if st.bad else 0


if __name__ == "__main__":
    sys.exit(main())
