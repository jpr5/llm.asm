#!/usr/bin/env python3
"""longrope_test.py ENGINE -- Phi-4-mini's two sets of rotary factors on a Mac's GPU: aarch64/tests/longrope.py's checks (which factors a text has,
also as it grows, with kept prompts and in SCORE) in exact mode, and in fast mode which factors a prompt has.  numpy; make test-metal-longrope"""
import os
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, p) for p in ("aarch64/tests", "scripts")]
import longrope  # noqa: E402

fails = 0


def report(ok, what):
    global fails
    fails += not ok
    print("%s  %s" % ("ok  " if ok else "FAIL", what), flush=True)


with tempfile.TemporaryDirectory() as d:
    engine = os.path.abspath(sys.argv[1])
    longrope.check(report, [], [("metal " + m, engine, [m]) for m in ("--exact", "--fast")], longrope.files(d, 7, shape=(256, 512, 2, 2, 1, 128), rot=96), 7, metal=True)
print("longrope: %s" % ("%d failed" % fails if fails else "all passed"))
sys.exit(1 if fails else 0)
