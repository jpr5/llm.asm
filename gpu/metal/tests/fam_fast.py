#!/usr/bin/env python3
"""fam_fast.py TIE-METAL [CASE or FILE.gguf ...] -- the families of gpu/metal/fam.h in fast mode against a float64
reference (scripts/arch_ref.py): the logits after prompts of several lengths, which take the kernels of
one token, of a few rows and of more than one chunk of positions, and after tokens written one at a time.  Without names:
small files with random weights, whose rows are multiples of 64 values, as a tile of the tensor units needs them.  The
largest KL allowed is 1e-4, as gptoss_fast.py's.  numpy; make test-metal-families."""
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, p) for p in ("aarch64/tests", "scripts", "tests/exact")]
import arch_ref  # noqa: E402
import models_test  # noqa: E402

LIMIT = 1e-4
G, S, rng = models_test.G, models_test.S, models_test.rng


def llama(shape=(128, 192, 2, 2, 1, 64), **kw):
    return models_test.llama(shape=shape, **kw)


def llama3():
    """Llama 3.1's rope_freqs.weight, by its own rule."""
    head, tens = S.parse(llama())
    f = 130000.0 ** (-np.arange(0, 64, 2, dtype=np.float64) / 64) / arch_ref.llama3_inv_freq(130000.0, 64)
    return S.emit(head, tens + [["rope_freqs.weight", (32,), models_test.F32T, f.astype(np.float32).tobytes()]])


def phi3(rot, hd):
    q = models_test
    return q.phi3_test.build(rng(), shape=(256, 512, 2, 256 // hd, 1, hd), rot=rot, mtypes={
        "attn_qkv.weight": q.Q6K, q.EMB: q.Q6K, "ffn_up.weight": q.Q4K, "ffn_down.weight": q.Q6K})


CASES = {
    "llama-1kv": llama, "llama-4h2k": lambda: llama((128, 192, 2, 4, 2, 32)), "llama-hd128": lambda: llama((256, 320, 2, 2, 2, 128)),
    "llama3-freqs": llama3, "qwen2": lambda: models_test.qwen2((128, 192, 2, 4, 2, 32)),
    "phi3-part": lambda: phi3(48, 64), "phi3-all": lambda: phi3(128, 128),
}


def lsm(x):
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def check(tie, path, out, lengths):
    g, bad = arch_ref.ga.GGUF(path), 0
    vocab, ctx = len(g.kv["tokenizer.ggml.tokens"]), g.kv[g.kv["general.architecture"].decode() + ".context_length"]
    for n in (n for n in lengths if n + 4 <= ctx):
        for steps in (1, 4):
            ids = [(i * 7919 + 13) % (vocab - 8) + 3 for i in range(n)]
            r = subprocess.run([tie, "-m", path, "-c", str(min(2048, ctx)), "--fast", "--ids", ",".join(map(str, ids)), "-n", str(steps), "--dump-logits", out],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True)
            if r.returncode:
                print("FAIL %s: exit %d %s" % (os.path.basename(path), r.returncode, r.stderr.strip()[-300:]), flush=True)
                return 1
            got, toks = np.fromfile(out, np.float32).astype(np.float64), [int(t) for t in r.stdout.split()]
            if len(toks) < steps:               # an end of turn
                continue
            with np.errstate(all="ignore"):     # (numpy's matmul on Apple's CPUs sets flags for nothing)
                ref = arch_ref.forward(g, ids + toks[:-1], verbose=False)[:len(got)]
            kl = float((np.exp(lsm(ref)) * (lsm(ref) - lsm(got))).sum())
            ok = kl < LIMIT
            bad += not ok
            print("%s %s: %d tokens, %d written: KL %.1e" % ("ok  " if ok else "FAIL", os.path.basename(path), n, steps - 1, kl), flush=True)
    return bad


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name in sys.argv[2:] or CASES:
            path = name
            if name in CASES:
                path = os.path.join(tmp, name + ".gguf")
                with open(path, "wb") as f:
                    f.write(CASES[name]())
            bad += check(sys.argv[1], path, os.path.join(tmp, "logits"), (1, 5, 33, 300, 700) if name in CASES else (5, 40, 600))
    print("fam_fast: %s" % ("ok" if not bad else "%d FAILED" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
