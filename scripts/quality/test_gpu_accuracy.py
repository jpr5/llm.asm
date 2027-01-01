#!/usr/bin/env python3
"""test_gpu_accuracy.py -- gpu_accuracy.py without a GPU (`make test-gpu-accuracy`).

1. The rule on made-up runs whose positions are as uneven as the real ones
   (a few carry most of the KL): kernels as good as the old ones are called a
   loss about once in 200, kernels 13% worse nearly always, at 3,200
   positions and the spread seen on an L4.
2. No verdict: too few runs or positions, a coarse limit, other ids, splits
   that change nothing.  A loss that was seen stays a loss.
3. The whole run with stand-ins for llama-perplexity and tieops: the calls,
   the files, equal kernels pass, worse ones fail, a missing BOS token stops it.
4. quality.bos_of: whose vocabularies get a BOS token.
"""
import argparse
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gpu_accuracy as G  # noqa: E402
import quality as Q  # noqa: E402

bad = 0


def check(ok, what):
    global bad
    bad += not ok
    print("%s  %s" % ("ok  " if ok else "FAIL", what), flush=True)


def rule():
    # a run: 3,200 positions, log-normal, a part of each drawn anew by every run.  The two sigmas give the
    # 99th percentile (5 to 10 times the mean) and the spread between two runs' positions (1.8 times the
    # mean) of Llama-3.1-8B's KL on an L4, the most uneven of the three models of December 23, 2026
    rng, n, trials = np.random.default_rng(1), 3200, 4000
    text = rng.lognormal(0, 0.9, n)
    text *= 9e-4 / text.mean()

    def runs(k, factor):
        own = rng.lognormal(0, 0.75, (k, n))
        return factor * (text * own / np.exp(0.75 ** 2 / 2)).mean(axis=1)
    lost = {}
    for name, f, t in (("as good", 1.0, trials), ("13% worse", 1.13, 400)):
        lost[name] = np.mean([d > lim for d, lim in (G.judge(runs(4, 1.0), runs(4, f)) for _ in range(t))])
    size = np.mean([G.judge(runs(4, 1.0), runs(4, 1.0))[1] for _ in range(200)]) / 9e-4
    check(lost["as good"] < 0.010, "equal kernels called a loss: %.2f%% of %d" % (100 * lost["as good"], trials))
    lost["8% worse"] = np.mean([d > lim for d, lim in (G.judge(runs(4, 1.0), runs(4, 1.08)) for _ in range(400))])
    print("      8%% worse ones: %.1f%%" % (100 * lost["8% worse"]))
    check(size < G.COARSE, "the mean limit is %.1f%% of the KL" % (100 * size))
    check(lost["13% worse"] > 0.95, "13%% worse ones: %.1f%%" % (100 * lost["13% worse"]))


def verdicts():
    good = {m: ([1.00, 1.01, 0.99, 1.00], [1.00, 0.99, 1.01, 1.005]) for m in G.MEASURES}
    say = lambda means, n=3200, ids=0.0008: G.verdict(means, n, ids)[0]
    check(say(good) == "pass", "equal: pass")
    check(say(dict(good, kl_exact=(good["kl_exact"][0], [1.1, 1.11, 1.09, 1.1]))) == "fail", "one measure worse: fail")
    for bad in (float("nan"), float("inf"), float("-inf")):
        for m in G.MEASURES:
            for old in (0, 1):
                runs = [list(x) for x in good[m]]
                runs[1 - old][2] = bad
                check(say(dict(good, **{m: tuple(runs)})) == "fail", "%s, %s in a run of the %s kernels: fail" % (m, bad, "old" if old else "new"))
    check(say(good, n=640) == "none", "640 positions: no verdict")
    check(say(good, ids=0.0126) == "none", "other ids: no verdict")
    check(say({m: (a[:2], b) for m, (a, b) in good.items()}) == "none", "two runs: no verdict")
    check(say(dict(good, kl_llama=([0.8, 1.2, 0.9, 1.1], [1.0, 0.7, 1.3, 1.0]))) == "none", "a coarse limit: no verdict")
    check(say(dict(good, kl_llama=([1.0] * 4, [1.0] * 4))) == "none", "splits that change nothing: no verdict")
    check(say(dict(good, kl_exact=(good["kl_exact"][0], [1.1, 1.11, 1.09, 1.1])), n=640) == "fail", "a loss at 640 positions: fail")


LLAMA = '''#!%s
import sys
sys.path.insert(0, %r)
import numpy as np, quality as Q
a = sys.argv
n, out = int(a[a.index("--chunks") + 1]), a[a.index("--kl-divergence-base") + 1]
tok = np.random.default_rng(1).integers(2, 300, 512 * n)
with open(out, "wb") as f:
    Q.write_kld_header(f, 512, 300, tok)
    for i in range(n):
        x = np.random.default_rng(100 + i).standard_normal((511, 300)).astype(np.float32) * 3
        f.write(Q.kld_rows(x[256:]).tobytes())
'''
TIEOPS = '''#!%s
import os, sys
import numpy as np
noise, knob = %r, %r
_, model, cmd, ids, ln, first, step = sys.argv
assert (cmd, ln, first, step) == ("score", "497", "257", "16")
rows = [list(map(int, l.split())) for l in open(ids)]
assert all(len(r) == 497 and r[0] == 1 for r in rows), "BOS"
sms = 0 if os.environ.get("TIE_EXACT") else int(os.environ["TIE_SMS"])
with open(os.environ["TIE_DUMP_LOGITS"], "wb") as f:
    for i in range(len(rows)):
        x = np.random.default_rng(100 + i).standard_normal((511, 300)).astype(np.float32)[256:497:16] * 3
        r = np.random.default_rng([i, sms if knob else 9, int(noise * 1e6)])
        f.write((x + (noise if sms else 0.003) * r.standard_normal(x.shape)).astype(np.float32).tobytes())
'''


def whole_run():
    with tempfile.TemporaryDirectory() as d:
        def tool(name, text):
            open(d + "/" + name, "w").write(text)
            os.chmod(d + "/" + name, 0o755)
            return d + "/" + name
        llama = tool("llama", LLAMA % (sys.executable, HERE))
        eng = {k: tool(k, TIEOPS % (sys.executable, n, kn)) for k, n, kn in (
            ("old", 0.0300, True), ("same", 0.0301, True), ("worse", 0.0330, True), ("deaf", 0.0300, False))}

        def go(old, new, bos=(True, 1)):
            Q.bos_rule = lambda gguf: bos
            G.cmd_run(argparse.Namespace(gguf="model.gguf", text="t", llama_perplexity=llama, old=eng[old], new=eng[new],
                                         out=d + "/m.npz", chunks=200, sms="58,57,55,53", work=d + "/work", llama_args=""))
            return G.cmd_report(argparse.Namespace(files=[d + "/m.npz"]))
        keep = Q.bos_rule
        try:
            check(go("old", "same") == 0, "whole run, equal kernels: pass")
            check(go("old", "worse") == 1, "whole run, 10% more noise: fail")
            check(go("deaf", "same") == 2, "whole run, a build that ignores TIE_SMS: no verdict")
            check(sorted(os.listdir(d + "/work")) == ["ids"], "the large files are gone")
            try:
                go("old", "same", (False, 0))
                check(False, "a missing BOS token is noticed")
            except RuntimeError as e:
                check("BOS" in str(e), "the ids the engine got had no BOS token")
        finally:
            Q.bos_rule = keep


def bos():
    k = lambda **kv: Q.bos_of({"tokenizer.ggml." + a: b for a, b in kv.items()})
    check(k(model=b"gpt2", pre=b"llama-bpe", bos_token_id=128000) == (True, 128000), "Llama 3 without the key: BOS")
    check(k(model="gpt2", pre="llama-bpe", bos_token_id=128000, add_bos_token=False)[0] is False, "the file's own no")
    check(k(model=b"llama", bos_token_id=1) == (True, 1), "SentencePiece without the key: BOS")
    check(k(model=b"gpt2", pre=b"qwen2", bos_token_id=151643)[0] is False, "Qwen without the key: none")
    check(k(model=b"gpt2", pre=b"tekken", bos_token_id=1)[0] is True, "tekken without the key: BOS")


if __name__ == "__main__":      # (gpu_accuracy.py's worker processes may import this file again)
    rule()
    verdicts()
    bos()
    whole_run()
    print("test_gpu_accuracy: " + ("%d failures" % bad if bad else "ok"))
    sys.exit(1 if bad else 0)
