#!/usr/bin/env python3
"""gptoss_fast.py TIE-METAL [FILE.gguf ...] -- gpt-oss in fast mode against the family's float64 reference
(aarch64/tests/gptoss_test.py forward): the logits after prompts of several lengths, which take the
kernels of one token, of a few rows and of a chunk, and after tokens written one at a time.  Without
files: three small ones with random weights of tests/exact/models_test.py.  The largest KL allowed is
1e-4: exact mode, whose activations have 8 bits, is at about 1e-4 on these files, fast mode far below.
numpy; make test-metal-gptoss."""
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, p) for p in ("aarch64/tests", "scripts", "tests/exact")]
import gptoss_test  # noqa: E402

LIMIT = 1e-4


def lsm(x):
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def engine(tie, path, ids, n, out):
    r = subprocess.run([tie, "-m", path, "-c", "2048", "--fast", "--ids", ",".join(map(str, ids)), "-n", str(n), "--dump-logits", out],
                       stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if r.returncode:
        sys.exit("%s: %s" % (path, r.stderr.strip()[-300:]))
    return np.fromfile(out, np.float32).astype(np.float64), [int(t) for t in r.stdout.split()]


def check(tie, path, out):
    g, bad = gptoss_test.G(path), 0
    for n in (1, 5, 24, 33, 70, 130, 300):
        for steps in (1, 4):
            ids = [(i * 7919 + 13) % 250 + 3 for i in range(n)]
            got, toks = engine(tie, path, ids, steps, out)
            if len(toks) < steps:               # an end of turn
                continue
            with np.errstate(all="ignore"):     # (numpy's matmul on Apple's CPUs sets flags for nothing)
                ref = np.asarray(gptoss_test.forward(g, ids + toks[:-1], quant=False))[-1].astype(np.float64)[:len(got)]
            kl = float((np.exp(lsm(ref)) * (lsm(ref) - lsm(got))).sum())
            ok = kl < LIMIT
            bad += not ok
            print("%s %s: %d tokens, %d written: KL %.1e" % ("ok  " if ok else "FAIL", os.path.basename(path), n, steps - 1, kl), flush=True)
    return bad


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    with tempfile.TemporaryDirectory() as tmp:
        files = sys.argv[2:]
        if not files:
            import models_test
            for name in ("gpt-oss", "gpt-oss-window", "gpt-oss-wide"):
                files.append(os.path.join(tmp, name + ".gguf"))
                with open(files[-1], "wb") as f:
                    f.write(models_test.CASES[name]["build"]())
        bad = sum(check(sys.argv[1], f, os.path.join(tmp, "logits")) for f in files)
    print("gptoss_fast: %s" % ("ok" if not bad else "%d FAILED" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
