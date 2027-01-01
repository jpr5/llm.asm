#!/usr/bin/env python3
"""types_test.py TIE_METAL [--only TYPE,..] -- files in types that no kernel of the Mac reads: IQ1, IQ2, IQ3_XXS, Q1_0 and Q2_0, as in Unsloth's
smallest ones.  Their matrices are written anew as Q8_0 while the file loads (gpu/metal/standin.s), by the CPU engines' own rule.

Each file, a dense one of Qwen3, one of Qwen3.5 and a mixture, has a twin with the same weights in a type that the engine reads: F32, or Q8_0 where
the rule moves the numbers as they are.  In exact mode both give the same bytes, after a prompt and after written tokens; in fast mode the scores
are finite and as near to exact mode's as those of the twin.  scripts/gguf_to_asmbin.py takes the types apart, and shares nothing with the engine.
A Mac's GPU, numpy; make test-metal-types."""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, p) for p in ("tests/exact", "aarch64/tests", "scripts")]
import gguf_to_asmbin as ga  # noqa: E402
import models_test as mt  # noqa: E402

G, S = mt.G, mt.S
FLOATS = {"IQ1_S": G.T_IQ1_S, "IQ1_M": G.T_IQ1_M, "IQ2_XXS": G.T_IQ2_XXS, "IQ2_XS": G.T_IQ2_XS, "IQ2_S": G.T_IQ2_S, "IQ3_XXS": G.T_IQ3_XXS}
MOVED = {"Q1_0": G.T_Q1_0, "Q2_0": G.T_Q2_0}
MIXED = [G.T_IQ1_S, G.T_IQ1_M, G.T_IQ2_XXS, G.T_IQ2_XS, G.T_IQ2_S, G.T_IQ3_XXS, G.T_Q2_0]
P35 = mt.PROJ + ["attn_qkv.weight", "attn_gate.weight", "ssm_out.weight"]
FILES = {
    "qwen3": lambda t: mt.qwen3(mtypes=dict({p: t(i) for i, p in enumerate(mt.PROJ)}, **{mt.EMB: t(5)})),
    "qwen35": lambda t: mt.qwen35(shape=(256, 512, 4, 4, 2, 256), rot=64, mtypes=dict({p: t(i) for i, p in enumerate(P35)}, **{mt.EMB: t(4)})),
    "moe": lambda t: mt.qwen_moe("qwen3", (t(0), t(1)), q3m=True, dim=512, layers=3, heads=6, kv_heads=3, head_dim=128, E=24, used=7, F=256)}


def twin(blob, small):
    """the file with the same weights: F32, or Q8_0 with the block's own scale"""
    head, tens = S.parse(blob)
    out = []
    for name, dims, t, data in tens:
        if t in small:
            b = np.frombuffer(data, np.uint8).reshape(int(np.prod(dims[1:])), -1)
            w = ga.float_rows(b, t) if t in FLOATS.values() else None
            if w is not None:
                t, data = mt.F32T, w.astype("<f4").tobytes()
            else:
                n, size = ga.BLOCK[t][1], ga.BLOCK[t][0]
                b = b.reshape(-1, size)
                codes = np.unpackbits(b[:, 2:], axis=1, bitorder="little").reshape(len(b), n, -1).astype(np.int8)
                q = 2 * codes[..., 0] - 1 if t == G.T_Q1_0 else codes[..., 0] + 2 * codes[..., 1] - 1
                scale = np.repeat(b[:, :2], n // 32, axis=0)
                t, data = mt.Q8, np.concatenate([scale, q.reshape(-1, 32).view(np.uint8)], axis=1).tobytes()
        out.append([name, dims, t, data])
    return S.emit(head, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metal")
    ap.add_argument("--only", default=",".join(list(FLOATS) + list(MOVED) + ["mixed"]))
    a = ap.parse_args()
    small, bad, n = dict(FLOATS, **MOVED), 0, 0
    with tempfile.TemporaryDirectory(prefix="metal-types-") as tmp:
        z = os.path.join(tmp, "z")

        def run(path, mode, k, g):
            r = subprocess.run([a.metal, "-m", path, "-c", "256", mode, "--ids", ",".join(str(40 + (7 * i + 3 * i * i) % 150) for i in range(k)), "-n", str(g), "--dump-logits", z],
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if r.returncode:
                return r.stderr.decode(errors="replace").strip().split("\n")[-1][-200:]
            return r.stdout.split(), np.fromfile(z, np.float32)
        for word in a.only.split(","):
            for family, make in FILES.items():
                blob = make((lambda i: MIXED[i % len(MIXED)]) if word == "mixed" else (lambda i: small[word]))
                paths = [os.path.join(tmp, x) for x in ("small.gguf", "twin.gguf")]
                for p, b in zip(paths, (blob, twin(blob, small.values()))):
                    with open(p, "wb") as f:
                        f.write(b)
                wrong, far = [], []
                for k, g in ((40, 1), (1, 1), (40, 3)):
                    e, t, q, tq = [run(p, m, k, g) for m in ("--exact", "--fast") for p in paths]
                    if any(isinstance(x, str) for x in (e, t, q, tq)):
                        wrong.append("%d tokens: %r" % (k, [x for x in (e, t, q, tq) if isinstance(x, str)][:2]))
                        break
                    if e[0] != t[0] or e[1].tobytes() != t[1].tobytes():
                        wrong.append("%d tokens, %d written: not the bytes of the same weights in another type" % (k, g))
                    off = [float(np.abs((x[1] - x[1].mean()) - (e[1] - e[1].mean())).max() / np.abs(e[1] - e[1].mean()).max()) for x in (q, tq)]
                    if q[0][:-1] == tq[0][:-1] == e[0][:-1]:
                        far.append("%.3f (%.3f)" % tuple(off))
                        if not off[0] <= 2 * off[1] + 0.05:
                            wrong.append("%d tokens, %d written, fast: %s" % (k, g, far[-1]))
                n += 1
                bad += bool(wrong)
                print("%s %-8s %-7s %s" % ("FAIL" if wrong else "ok  ", word, family, "; ".join(wrong) or "fast mode's scores off by " + ", ".join(far) + " (its twin's)"), flush=True)
    print("types_test: %s" % ("%d of %d FAILED" % (bad, n) if bad else "%d files ok" % n))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
