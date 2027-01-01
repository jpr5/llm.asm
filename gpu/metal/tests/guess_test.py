#!/usr/bin/env python3
"""guess_test.py --metal TIE_METAL --guard TIE_METAL_GUARD [--only NAME[,NAME]] [--modes "--exact --fast"] [--part same|left]
-- the Mac's engine guesses with the model's own layer (gpu/metal/draft.s), and nobody can tell from an answer.

  same      tests/guess/test_engine.py, which every engine that guesses has: requests of all kinds, with 1 to 3 guesses of the layer and
            as many as the rule wants, and what they get without: every frame, byte for byte.  Some guesses are right and some wrong
  left      the guard build: when a request has ended, nothing of it is in the layer's keys and values; no launch touches memory that it wasn't
            given (ranges.py); what the next request gets, tokens and the number of guesses that were right, is what it gets alone

Small files: Qwen3.5's with a layer that is often right (aarch64/tests/gen_gguf.py); a mixture and one with the types of Unsloth's files,
whose layers know nothing.  A Mac's GPU, numpy."""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [HERE] + [os.path.join(ROOT, p) for p in ("tests/exact/gpu", "tests/exact", "tests/exact/ref", "aarch64/tests", "scripts")]
import after_test as A  # noqa: E402
import models_test as mt  # noqa: E402
import ranges  # noqa: E402
import worker_test as W  # noqa: E402
from test_draft import gguf35  # noqa: E402


FILES = {"often": lambda: mt.CASES["qwen35-layer"]["build"](), "dense-ud": lambda: gguf35(False, True, True), "moe": lambda: gguf35(True, False, True),
         "moe-ud": lambda: gguf35(True, True, True)}


def left(a, path, name, mode):
    """-> wrong ones"""
    ids = lambda k, n: [40 + (k * i + 3 * i * i) % 400 for i in range(n)]
    reqs = [(W.T_GENERATE, W.generate_payload([W.seg_tokens(p)], max_tokens=m, **kw)) for p, m, kw in (
        (ids(7, 60), 14, {}), (ids(5, 9), 5, {}), (ids(11, 30), 9, dict(temp=0.8, seed=5)), (ids(5, 9), 5, {}))]   # (short: the guard looks at all memory behind each launch)
    reqs = reqs if name == "often" else reqs[1:]
    more, log, bad = ["--guess", "3", "--guess-layer", "3"], path + ".log", []

    def run(reqs, exe, env=None):
        e = A.Engine(exe, path, mode, env, 512, more)
        got = []
        try:
            for r in reqs:
                got.append(e.ask(r))
        except (OSError, EOFError, struct.error):       # (the guard build ends where it finds something)
            e.p.wait(60)
        status = e.stop() if e.p.poll() is None else e.p.wait()
        said = [l for l in e.why() if "guess-ahead: " in l]
        n = [int(x) for x in said[0].split("guess-ahead: ")[1].replace(",", "").split() if x.isdigit()][:2] if said else [0, 0]
        return got, n, status, e.why()

    alone = [run([r], a.metal) for r in reqs]
    got, n, status, why = run(reqs, a.guard, {"TIE_GUARD_LOG": log})
    if status:
        bad.append("the guard build ended with status %d: %s" % (status, why[-2:]))
    if got != [x[0][0] for x in alone]:
        bad.append("other answers behind one another: %r" % [i for i in range(len(reqs)) if i >= len(got) or got[i] != alone[i][0][0]])
    # (always three, the text's or the layer's: "auto" goes by the clock)
    if n[1] == 0 or (name == "often" and n[0] == 0) or n != [sum(x[1][k] for x in alone) for k in (0, 1)]:
        bad.append("guesses right and made: %r, and alone %r" % (n, [x[1] for x in alone]))
    looks = [struct.unpack("<2Q", b) for t, b in ranges.records(log) if t == "L"]
    if len(looks) != 2 * len(reqs) or not all(f for _, f in looks):
        bad.append("%d looks at the layer's keys and values, written: %r" % (len(looks), [f for _, f in looks]))
    c = ranges.Check(log, path)
    bad += c.bad
    os.unlink(log)
    print("%s %-9s %-8s left: %d launches, %d guesses, %d of them right%s" % ("FAIL" if bad else "ok  ", name, mode, c.launches, n[1], n[0], "; " + str(bad)[:900] if bad else ""), flush=True)
    return len(bad)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal", required=True)
    ap.add_argument("--guard", required=True)
    ap.add_argument("--only", default=",".join(FILES))
    ap.add_argument("--modes", default="--exact --fast")
    ap.add_argument("--part", default="same,left")
    a = ap.parse_args()
    bad = 0
    with tempfile.TemporaryDirectory(prefix="metal-guess-") as tmp:
        for name in a.only.split(","):
            path = os.path.join(tmp, name + ".gguf")
            with open(path, "wb") as f:
                f.write(FILES[name]())
            for mode in a.modes.split():
                if "left" in a.part:
                    bad += left(a, path, name, mode)
                if "same" in a.part:
                    r = subprocess.run([sys.executable, os.path.join(ROOT, "tests/guess/test_engine.py"), "--bin", os.path.abspath(a.metal), "--models", tmp, "--only", name + ".gguf",
                                        "--engine-args=" + mode, "--at", "1", "--ctx", "512", "--guess", "auto+1,auto+3,3+2" if name == "often" else "3+3,auto+auto"], capture_output=True, text=True)
                    print("%s %-9s %-8s same:\n  %s" % ("FAIL" if r.returncode else "ok  ", name, mode, "\n  ".join((r.stdout + r.stderr[-1500:]).strip().split("\n"))), flush=True)
                    bad += r.returncode != 0
            os.unlink(path)
    print("guess_test: %s" % ("%d FAILED" % bad if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
