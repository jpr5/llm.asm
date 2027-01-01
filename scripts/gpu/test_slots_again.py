#!/usr/bin/env python3
"""test_slots_again.py TIE_GPU MODEL.gguf -- several requests at a time: no submit starts a launch twice, without a GPU.

TIE_GPU is the container's worker on the tracing NVRM (scripts/gpu/trace/link.sh gpu86), which writes down each submit and the launches
that it starts, chain by chain.  Three requests write; right after their first pass together a prompt comes that is read alone, so
that its graph runs between theirs and the next run of theirs (runtime/ops/encoders/qmd3.asm enc_again).  A launch that two chains of a submit reach
is started while it runs: a GPU stops there (Xid 13, SKEDCHECK22_INVALIDATE_ACTIVE_QMD).  (In exact mode so short a context leaves the
requests one after the other.)
"""
import collections
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../gpu/vfio"))
import gpu_slots_test as t                                                  # noqa: E402


def twice(path):
    """-> submits, those that start several chains, and the launches that one submit starts more than once"""
    b, p, submits, side, bad, now, roots = open(path, "rb").read(), 0, 0, 0, 0, collections.Counter(), 0
    while p < len(b):
        k = chr(b[p])
        if k == "L":
            now[struct.unpack_from("<Q", b, p + 8)[0]] += 1
            p += 16 + 1024
            continue
        if k == "S":
            bad += sum(v > 1 for v in now.values())
            now.clear()
            n = struct.unpack_from("<Q", b, p + 8)[0]
            d, i, roots = struct.unpack_from("<%dI" % n, b, p + 32), 0, 0
            while i < n:
                roots += (d[i] & 0x1fff) << 2 == 0x2b4          # SEND_PCAS_A
                i += 1 + (d[i] >> 16 & 0x1fff)
            submits, side, p = submits + 1, side + (roots > 1), p + 4 * n
        p += 32
    return submits, side, bad + sum(v > 1 for v in now.values())


def main():
    prog, model, wrong = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), 0
    for mode in ("--fast", "--exact"):
        for n in (1, 20, 40):
            with tempfile.TemporaryDirectory() as d:
                was = os.getcwd()
                os.chdir(d)
                w = t.Worker(prog, model, 4, mode)
                os.chdir(was)
                got, sent = {s: t.Got() for s in range(4)}, False
                for s in range(3):
                    w.send(t.gen(s, list(range(300 + s, 340 + s)), 12))
                while not sent or not all(g.over() for g in got.values()):
                    typ, slot, p = w.read()
                    assert typ is not None, "the worker ended"
                    got[slot].add(typ, p)
                    if not sent and all(got[s].ids or got[s].over() for s in range(3)):
                        sent = True
                        w.send(t.gen(3, list(range(500, 500 + n)), 1))
                rc, _ = w.close()
                submits, side, bad = twice(os.path.join(d, "trace.bin"))
            ok = rc == 0 and (side > 0 or mode == "--exact") and not bad and all(g.error is None for g in got.values())
            wrong += not ok
            print("%s  %s, a prompt of %2d alone: %d submits, %d with requests side by side, %d launches started twice" % ("ok  " if ok else "FAIL", mode[2:], n, submits, side, bad), flush=True)
    print("test_slots_again: " + ("FAILED" if wrong else "ok"))
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
