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
# Rows where the reference goes by the engine's choice of experts, {(file, tokens, written): [(layer, position)]}: there the
# last expert taken and the first left out are as good as equal, and rounding to half turns them.  gemma_test.py stops if
# they aren't.  This one: experts 0 and 5 score 0.1255228 and 0.1253844 in float64, 0.1252837 and 0.1253751 in the engine.
TIES = {("gemma4-moe", 700, 3): [(5, 702)]}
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


GEMMA = dict(dim=128, hidden=256, softcap=30.0)


def gemma_k(t, v):
    return models_test.gemma(dim=256, hidden=512, heads=8, softcap=30.0, types=dict({k: t for k in ("q", "k", "o", "gate", "up", "emb")}, v=v, down=models_test.Q6K))


def nemotron(dim, hidden, **kw):
    if kw.get("types", {}).get("down") == models_test.Q6K:
        hidden = hidden + 255 & ~255
    return models_test.nemotron(**dict(dict(dim=dim, hidden=hidden), **{k: v for k, v in kw.items() if v is not None}))


def q40(table, proj, **kw):
    """the types of Google's and ggml-org's Q4_0 files"""
    return models_test.gemma(types=dict(models_test.Q40S, ple_emb=table, ple_proj=proj), **dict(GEMMA, **kw))


PLE4 = dict(models_test.PLE, pattern=(1, 0, 1, 0), shared=2, hidden=[256] * 2 + [512] * 2)
CASES = {
    "llama-1kv": llama, "llama-4h2k": lambda: llama((128, 192, 2, 4, 2, 32)), "llama-hd128": lambda: llama((256, 320, 2, 2, 2, 128)),
    "llama3-freqs": llama3, "qwen2": lambda: models_test.qwen2((128, 192, 2, 4, 2, 32)),
    "phi3-part": lambda: phi3(48, 64), "phi3-all": lambda: phi3(128, 128),
    "granite": lambda: G.build_arch(rng(), b"granite", eps=0.2, shape=(128, 192, 2, 4, 2, 32)), "muse": models_test.muse, "muse-window": lambda: models_test.muse(pattern=(1, 0), layers=2, window=100),
    "gemma4": lambda: models_test.gemma(**GEMMA), "gemma4-window": lambda: models_test.gemma(pattern=(1, 0), window=100, **GEMMA),
    # (four layers with F32 gates and heads of 32 and 64 values: with eight, or heads of 128, weights and softmax rounded to half
    # turn the float64 pass itself by KL 1e-4 to 9e-4, as far as the engine is from it)
    "gemma4-ple": lambda: models_test.gemma(**dict(GEMMA, hidden=[256] * 2 + [512] * 2, types=dict(ple_gate=models_test.F32T, ple_out=models_test.F32T),
                                                   **dict(models_test.PLE, pattern=(1, 0, 1, 0), shared=2))),
    "gemma4-ple-q8": lambda: models_test.gemma(**dict(GEMMA, hidden=[256] * 5 + [512] * 3, **models_test.PLE)),
    "gemma4-kv2": lambda: models_test.gemma(kvs=2, kvg=2, no_v_global=False, **GEMMA),      # caches of two sizes
    "gemma4-moe": lambda: models_test.gemma(moe=(8, 2, 128), **GEMMA),
    "gemma4-q40-google": lambda: q40(models_test.Q6K, models_test.F16T, **PLE4), "gemma4-q40-ggml": lambda: q40(models_test.Q40, models_test.BF16T, **PLE4),
    "gemma4-q40-moe": lambda: models_test.gemma(moe=(8, 2, 192), types=models_test.Q40S, **GEMMA),
    "gemma4-types": lambda: models_test.gemma(dim=256, hidden=512, heads=8, softcap=30.0, types=dict(zip(("q", "k", "v", "o", "gate", "up", "down", "emb"), (
        models_test.Q40, models_test.Q3K, models_test.F16T, models_test.BF16T, models_test.Q3K, models_test.Q2K, models_test.F16T, models_test.BF16T)))),
    "nemotron": lambda: nemotron(128, 256), "nemotron-4b": lambda: nemotron(448, 640, heads=5, kvh=1, hd=128, H=12, P=80, N=128, G=2, types=dict(
        down=models_test.Q6K, out_proj=models_test.Q8, out=models_test.Q8), hidden_of=None),      # (the published 4B's shape in small)
    "nemotron-moe": lambda: nemotron(128, 256, moe=True, F=64, Fsh=128),
    "nemotron-35": lambda: nemotron(320, 256, moe=True, heads=16, kvh=1, hd=128, H=8, P=64, N=128, G=8, E=128, K=6, F=192, Fsh=384, types=dict(
        dict.fromkeys(("emb", "out", "in", "out_proj", "q", "k", "v", "o", "up_sh", "down_sh"), models_test.Q8), up_exps=models_test.Q40, down_exps=models_test.Q40)),
    "gemma4-q5": lambda: gemma_k(models_test.Q4K, models_test.Q5K), "gemma4-q6": lambda: gemma_k(models_test.Q6K, models_test.Q6K),
}
# ... and behind 1,900 tokens, where kf_attn takes the query heads that share K and V together: two, four or five of them, each size of a head
FAR = {"far-%dx%d" % (d, g): lambda d=d, g=g: llama((d * g, 192, 1, g, 1, d)) for d, g in (
    (32, 2), (64, 2), (128, 2), (256, 2), (32, 4), (64, 4), (128, 4), (256, 4), (64, 5), (128, 5))}


class Gemma(models_test.gemma_test.G):
    """The file's own values: gemma_test.G has exact mode's rows, most of them Q8_0's."""

    def get(self, name):
        dims, ty, off = self.t[name]
        if len(dims) == 1:
            return super().get(name)
        if name not in self.cache:
            k, m = dims[0], int(np.prod(dims[1:]))
            self.g.tensors[name] = ([k, m], ty, off)
            w = np.asarray(self.ga.file_weights(self.g, name, m, k)).astype(np.float64)
            self.g.tensors[name] = (dims, ty, off)
            self.cache[name] = w.reshape([-1] + list(dims[1::-1])) if len(dims) == 3 else w
        return self.cache[name]


def lsm(x):
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def check(tie, path, out, lengths):
    g, bad = arch_ref.ga.GGUF(path), 0
    arch = g.kv["general.architecture"].decode()
    gemma = Gemma(path) if arch in ("gemma4", "muse-glimmer") else None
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
                if arch == "gemma4":
                    near = TIES.get((os.path.basename(path)[:-5], n, steps - 1), ())
                    ref = models_test.gemma_test.forward(gemma, ids + toks[:-1], quant=False, other=near)
                elif gemma:
                    ref = models_test.muse_test.forward(gemma, ids + toks[:-1], quant=False)
                if gemma:
                    ref = np.asarray(ref)[-1].astype(np.float64)[:len(got)]
                else:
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
        for name in sys.argv[2:] or list(CASES) + list(FAR):
            path, made = name, CASES.get(name) or FAR.get(name)
            if made:
                path = os.path.join(tmp, name + ".gguf")
                with open(path, "wb") as f:
                    f.write(made())
            bad += check(sys.argv[1], path, os.path.join(tmp, "logits"), (1, 5, 33, 300, 700) if name in CASES else (1900,) if made else (5, 40, 600))
    print("fam_fast: %s" % ("ok" if not bad else "%d FAILED" % bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
