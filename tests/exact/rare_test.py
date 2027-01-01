#!/usr/bin/env python3
"""rare_test.py -- exact mode on files with rare numbers: near zero, none at all, and equal ones (docs/EXACT.md).

  rare_test.py --lib-dir DIR --save FOLDER [--only GLOB[,GLOB]] [--twist ...]     only write the files, CASE-TWIST.gguf (.ple beside it, .ids)
  rare_test.py --lib-dir DIR [--bin NAME=CMD]... [--bin35 NAME=CMD]... [--metal CMD] [--only GLOB[,GLOB]] [--twist equal|tiny|zero] [--jobs N]
                                                                                          (make test-exact-rare, test-exact-rare-metal)

models_test.py's small files hold numbers as a real model has them.  Here each family's file is changed three times, and the engines answer as there:
every prompt's logits, the greedy tokens and their log-probabilities, byte for byte the reference's, which is computed anew.
  equal  each second row of the output matrix or of a tied embedding is the one before it, so the largest logit is there twice, and so are
         log-probabilities; and all rows of a router are its first, so every expert has the same score (the lower numbers win)
  tiny   a router's and an F32 output matrix's numbers are near 2^-128, below the smallest normal number, so the choice of an expert or a token hangs on
         such ones; so is every third value of a norm, a bias or a scale, and every fifth block of a matrix has a scale that is a subnormal half
  zero   every seventh row of a matrix and every fifth value of a norm are 0, half of them -0
A GPU that takes a subnormal number for 0, that ranks by something else than the value and the number, or that divides by a row's length differs.
python3 and numpy; the engines as models_test.py's."""
import argparse
import fnmatch
import multiprocessing
import os
import shlex
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import models_test as mt  # noqa: E402

np, S = mt.np, mt.S
# one file for each family and way through it; the other cases of models_test.py differ in types or lengths
CASES = ("qwen3-q8", "load-q4km", "load-q6k", "llama-q8", "qwen2", "granite", "phi3-mix", "gemma4", "gemma4-ple", "gemma4-moe", "muse", "gpt-oss", "qwen3-moe",
         "qwen35", "qwen35-256", "qwen35-moe-256", "qwen4-256", "granite4h", "nemotron", "nemotron-moe", "inkling",
         "deepseek")
F32, SCALES = 0, {8: (0,), 12: (12, 14), 14: (208,), 2: (0,), 13: (12, 14)}         # where a block's halves lie
BLOCK = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
         20: (32, 18), 21: (256, 110), 23: (256, 136), 24: (1, 1), 25: (1, 2), 26: (1, 4), 30: (1, 2), 39: (32, 17)}
TINY = 2.0 ** -128


def router(name):
    return "_inp." in name or "exp_probs" in name


def twist(blob, how):
    head, tens = S.parse(blob)
    names = {t[0] for t in tens}
    for t in tens:
        name, dims, kind, data = t
        if kind not in BLOCK or name.startswith(("rope_freqs", "rope_factors")):  # (DeepSeek's and Inkling's own types; divisors: a 0 there is no model)
            continue
        rows = int(np.prod(dims[1:])) if len(dims) > 1 else 1
        per, size = BLOCK[kind]
        data = data[:int(np.prod(dims)) // per * size]          # (without what fills it up to the next tensor)
        head_ = name == "output.weight" or name == "token_embd.weight" and "output.weight" not in names
        if how == "equal":
            if head_ or router(name):
                n = rows if rows > 1 else dims[0]               # (a router's bias has a number for each expert)
                a = np.frombuffer(data, np.uint8).reshape(n, -1).copy()
                a[1::2] = a[:n // 2 * 2:2]
                if not head_:
                    a[:] = a[0]
                t[3] = a.tobytes()
        elif kind == F32:
            a = np.frombuffer(data, np.float32).copy()
            if how == "tiny":
                if router(name) or head_ and rows > 1:
                    a *= np.float32(TINY)
                elif len(dims) == 1:
                    a[2::3] *= np.float32(TINY)
            elif len(dims) == 1:
                a[4::10], a[9::10] = 0.0, -0.0
            t[3] = a.tobytes()
        elif kind in SCALES and len(dims) > 1:
            a = np.frombuffer(data, np.uint8).reshape(-1, size).copy()
            per = len(a) // rows
            for i, p in enumerate(SCALES[kind]):
                h = a[:, p:p + 2].copy().view(np.uint16)
                if how == "tiny":
                    h[4::5] = 1 + h[4::5] % 1023                # (0x0001 .. 0x03ff)
                elif per:
                    for r in range(6, rows, 7):
                        h[r * per:(r + 1) * per] = 0x8000 if r % 2 and not i else 0
                a[:, p:p + 2] = h.view(np.uint8).reshape(-1, 2)
            t[3] = a.tobytes()
    return S.emit(head, tens)


ASKED = None


def one(job):
    name, how = job
    a, bins, bins35 = ASKED
    c = dict(mt.CASES[name], gen=4)
    with tempfile.TemporaryDirectory(prefix="exact-rare-") as tmp:
        path, blob, ple = os.path.join(tmp, "m.gguf") if not a.save else os.path.join(a.save, "%s-%s.gguf" % job), c["build"](), b""
        if isinstance(blob, tuple):
            blob, ple = blob
        for p, b in ((path, twist(blob, how)), (path + ".ple", ple)):
            if b:
                with open(p, "wb") as f:
                    f.write(b)
        if a.save:
            with open(path[:-5] + ".ids", "w") as f:
                f.write(",".join(map(str, mt.prompt(c))))
            return "ok   " + path, False
        z, gen, steps_z = mt.outputs(path, c)
        bad, skip = [], ""
        if not np.isfinite(np.concatenate([np.ravel(x) for x in z])).all():
            return "FAIL %s, %s: the reference's own logits aren't finite" % (name, how), True
        for b, cmd in bins35 if c["q35"] else bins:
            d = mt.engine(cmd, path, c, z, gen, tmp)
            bad += ["%s: %s" % (b, d)] if d else []
        if a.metal:
            d, skip = mt.metal(shlex.split(a.metal), path, c, z, steps_z, tmp, name)
            bad += ["metal: " + d] if d else []
        return "%s %s, %s%s" % ("FAIL" if bad else "skip" if skip else "ok  ", name, how, ": " + ("; ".join(bad) or skip) if bad or skip else ""), bool(bad)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lib-dir", required=True)
    ap.add_argument("--cc", default="cc")
    ap.add_argument("--bin", action="append", default=[])
    ap.add_argument("--bin35", action="append", default=[])
    ap.add_argument("--metal", metavar="CMD")
    ap.add_argument("--only", default=",".join(CASES))
    ap.add_argument("--twist", choices=("equal", "tiny", "zero"))
    ap.add_argument("--save", metavar="FOLDER")
    ap.add_argument("--jobs", type=int, default=min(12, (os.cpu_count() or 1) // 2 or 1))
    a = ap.parse_args()
    mt.ref.load(build_dir=a.lib_dir, cc=a.cc)
    split = lambda bins: [(b.split("=", 1)[0], shlex.split(b.split("=", 1)[1])) for b in bins]
    global ASKED
    ASKED = a, split(a.bin), split(a.bin35) or split(a.bin)
    names = [n for n, c in mt.CASES.items() if any(fnmatch.fnmatchcase(n, x) for x in a.only.split(",")) and not c["ask"] and not c["at"] and not (a.metal and c["kv"])]
    gone = [x for x in a.only.split(",") if not fnmatch.filter(mt.CASES, x)]
    jobs, fails, took = [(n, how) for n in names for how in ("equal", "tiny", "zero") if a.twist in (None, how)], 0, 0
    pool = multiprocessing.get_context("fork").Pool(a.jobs) if a.jobs > 1 and not a.metal else None
    for line, bad in (pool.imap if pool else map)(one, jobs):
        fails += bad
        took += not line.startswith("skip")
        print(line, flush=True)
    if gone or not took:
        print("no such case: " + ", ".join(gone) if gone else "nothing was compared")
        fails += 1
    print("rare_test: %d files, %s" % (took, "%d FAILED" % fails if fails else "written" if a.save else "the reference's bytes"))
    return fails != 0


if __name__ == "__main__":
    sys.exit(main())
