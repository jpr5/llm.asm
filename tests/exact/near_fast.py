#!/usr/bin/env python3
"""near_fast.py --metal TIE_METAL | --bin ENGINE [--bin35 ENGINE] [--modes "--fast --fast-native"] [--only GLOB] [--threads N] -- fast mode reads each matrix
of a layer by its own type, on a Mac's GPU and on both CPUs.

The files near-* of models_test.py have one matrix in each layer whose type is another than that of all others there.  Exact mode, which models_test.py
holds against the reference, says what is right; fast mode has to give finite scores: for a prompt of 40 tokens, read at once and token by
token, on a Mac for the third token written, too.  A matrix that is read by its neighbour's type gives others, or none.  Where a file's scores don't
jump by themselves (CALM), they are as near to exact mode's as in a file with one type.
numpy; make test-near-fast, on a Mac test-metal-near-fast."""
import argparse
import fnmatch
import os
import shlex
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [os.path.join(ROOT, p) for p in ("tests/exact", "aarch64/tests", "scripts")]
import models_test as mt  # noqa: E402

FAR = 0.05          # of the largest score; one type a layer gives up to 0.035
# random files in which 400 bits of the first block's down rows move exact mode's own scores by less than a tenth of the largest one
CALM = ["near-q4k-" + f for f in ("qwen3", "qwen35", "qwen35-moe", "qwen4", "gemma4-moe", "gpt-oss", "muse", "phi3", "granite")] + ["near-q8-qwen3-moe"]
# On the CPUs, whose fast mode rounds in other places than a Mac's GPU, two of these are further off: with Q8_0 in every matrix Qwen3-MoE's is 0.10 off
# there, and with Q6_K in every one 40 bits of one matrix move Gemma 4's by up to a quarter in exact mode, too.  A matrix read by another type is off by about the largest score.
FAR_CPU = {"near-q8-qwen3-moe": 0.2, "near-q4k-gemma4-moe": 0.1}


def off(f, e):
    """how far the scores are from exact mode's, as a part of the largest one: of the row where it is most"""
    f, e = f.reshape(-1, f.shape[-1]), e.reshape(-1, e.shape[-1])
    f, e = f - f.mean(1, keepdims=True), e - e.mean(1, keepdims=True)
    return float((np.abs(f - e).max(1) / np.abs(e).max(1)).max())


def run(cmd, z, rows):
    """-> its tokens and scores, or None and what it said"""
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode:
        return None, r.stderr.decode(errors="replace").strip().split("\n")[-1][-160:]
    return r.stdout.split(), np.fromfile(z, np.float32).reshape(rows, -1)


def metal(a, c, path, ple, z, ids):
    """[(what, exact mode's, fast mode's)]"""
    def go(mode, k, g):
        return run([a.metal, "-m", path, "-c", str(c["ctx"]), mode, "--ids", ",".join(map(str, ids[:k])), "-n", str(g), "--dump-logits", z] + ple, z, 1)
    return [(what, go("--exact", k, g), go("--fast", k, g)) for what, k, g in (("40 tokens", 40, 1), ("1 token", 1, 1), ("the third written", 40, 3))]


def cpu(a, c, path, ple, z, ids):
    engine = shlex.split(a.bin35 if c["q35"] and a.bin35 else a.bin)

    def go(*more):
        return run(engine + ["-m", path, "--tokens", ",".join(map(str, ids)), "-n", "0", "--dump-all-logits", z, "-t", str(a.threads), "-c", str(c["ctx"])] + ple + list(more), z, len(ids))
    e = go("--exact")
    return [("%s, %s" % (m, what), e, go(m, *more)) for m in a.modes.split() for what, more in (("at once", ()), ("one by one", ("--no-batch",)))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal")
    ap.add_argument("--bin")
    ap.add_argument("--bin35")
    ap.add_argument("--modes", default="--fast")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--only", default="near-*")
    a = ap.parse_args()
    if not a.metal and not a.bin:
        ap.error("which engine: --metal or --bin")
    ids = [40 + (7 * i + 3 * i * i) % 150 for i in range(40)]
    bad = n = 0
    with tempfile.TemporaryDirectory(prefix="near-fast-") as tmp:
        path, z = os.path.join(tmp, "m.gguf"), os.path.join(tmp, "z")
        for name in [x for x in mt.CASES if x.startswith("near-") and fnmatch.fnmatch(x, a.only)]:
            c = mt.CASES[name]
            blob = c["build"]()
            blob, ple = blob if isinstance(blob, tuple) else (blob, None)
            for p, b in ((path, blob), (path + ".ple", ple)):
                if b:
                    with open(p, "wb") as f:
                        f.write(b)
            said, wrong = [], []
            for what, (te, e), (tf, f) in (metal if a.metal else cpu)(a, c, path, ["--ple", path + ".ple"] if ple else [], z, ids):
                if te is None:
                    if a.bin or "does not serve architecture" not in e:
                        wrong.append("exact mode: " + e)
                    said = ["not a Mac's: " + e]
                    break
                if tf is None or not np.isfinite(f).all():
                    wrong.append("%s: %s" % (what, f if tf is None else "scores that aren't finite"))
                    continue
                if te[:-1] != tf[:-1]:                  # (two of the first tokens' scores as good as equal: the third has another text before it)
                    said.append("other tokens before it")
                    continue
                d = off(f, e)
                said.append("%.4f" % d)
                if name in CALM and not d <= (FAR if a.metal else FAR_CPU.get(name, FAR)):
                    wrong.append("%s: %.4f" % (what, d))
            n += 1
            bad += bool(wrong)
            print("%s %-24s %s" % ("FAIL" if wrong else "ok  ", name, "; ".join(wrong or said)), flush=True)
    print("near_fast: %s" % ("%d of %d FAILED" % (bad, n) if bad else "%d files ok" % n if n else "no such file"))
    return bad != 0 or not n


if __name__ == "__main__":
    sys.exit(main())
