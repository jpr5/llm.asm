#!/usr/bin/env python3
"""rows_test.py --bin DUAL [--run RUNNER]: --fast on ARM64 writes from the file's own 5- and 6-bit rows (cr.inc, q6k.inc)
where there is memory for them beside the 8-bit rows that prompts read.

For a small model of each family that has such matrices, with a cgroup's memory (--cgroup-root) that is ample and one that is short.
A bias makes every engine write the same token again and again, so each step's 20 best log probabilities can be compared:
- short: those of --fast-prompt, byte for byte (no second rows);
- ample: others (the rows are read), but near exact mode's: rms over the ids that both name, the forced one left out, below LIMIT on
  the average of the steps.  A wrong bit, scale or row is outside;
- ample: the same bytes with 1, 3 and 7 threads (parts of a group of 16 rows).
"""
import argparse
import os
import shlex
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "tests", "exact"), HERE, os.path.join(HERE, "..", "..", "scripts")]
import models_test as mt  # noqa: E402
import test_context_auto  # noqa: E402
import worker_test as wt  # noqa: E402

LIMIT = 0.15
N = 12
FORCED = 300
Q4K, Q5K, Q6K = mt.Q4K, mt.Q5K, mt.Q6K
SHAPE = (256, 512, 4, 4, 2, 256)
CASES = {
    "Qwen3, Q5_K": lambda: mt.qwen3(shape=(256, 512, 2, 4, 2, 128), mtypes=mt.of(Q5K, emb=Q6K)),
    "Phi-4-mini, attn_qkv Q5_K, ffn_down and the embedding Q6_K": lambda: mt.phi3_test.build(mt.rng(), shape=(256, 512, 2, 4, 2, 64), mtypes={
        "attn_qkv.weight": Q5K, "attn_output.weight": Q4K, "ffn_up.weight": Q4K, "ffn_down.weight": Q6K, mt.EMB: Q6K}),
    "Qwen3.5, attn_qkv and ssm_out Q5_K": lambda: mt.qwen35(shape=SHAPE, rot=64, ab=mt.F32T, mtypes=dict(mt.K4, **{"attn_qkv.weight": Q5K, "ssm_out.weight": Q5K})),
    "Qwen3.5, ffn_down and the embedding Q6_K": lambda: mt.qwen35(shape=SHAPE, rot=64, ab=mt.F32T, mtypes=dict(mt.K4, **{"ffn_down.weight": Q6K, mt.EMB: Q6K})),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    bad = 0

    def check(what, ok, more=""):
        nonlocal bad
        bad += not ok
        print("%s %s%s" % ("ok  " if ok else "FAIL", what, "" if ok else ": " + str(more)), flush=True)

    with tempfile.TemporaryDirectory(prefix="rows-") as t:
        for name, build in CASES.items():
            blob = build()
            model = os.path.join(t, "m.gguf")
            open(model, "wb").write(blob[0] if isinstance(blob, tuple) else blob)

            def run(threads, mode, mib):
                cg = test_context_auto.cgroup(os.path.join(t, "cg"), mib)
                cfg = argparse.Namespace(run=shlex.split(a.run), bin=a.bin, threads=threads, models=t, timeout=1200,
                                         engine_args=["-c", "256", "--guess", "off", "--no-mem-check", mode, "--cgroup-root", cg])
                w = wt.Worker(cfg, model)
                assert w.read_frame()[0] == wt.T_READY
                r = w.request([wt.seg_chat(b"The quick brown fox")], max_tokens=N, bias=[(FORCED, 100.0)], top_n=20)
                w.close_stdin()
                w.p.wait()
                assert r["kind"] == "done" and r["ids"] == [FORCED] * N, (name, mode, r)
                return r
            ample, short, prompt, exact = (run(3, *x) for x in (("--fast", 1 << 16), ("--fast", 1), ("--fast-prompt", 1 << 16), ("--exact", 1 << 16)))
            check(name + ": with little memory --fast-prompt's bytes", short["raw"] == prompt["raw"])
            check(name + ": the same bytes with 1, 3 and 7 threads", all(run(n, "--fast", 1 << 16)["raw"] == ample["raw"] for n in (1, 7)))
            d = []
            for (_, x), (_, y) in list(zip(ample["lps"], exact["lps"]))[1:]:        # (the first comes from the prompt)
                x, y = ({e[0]: e[1] for e in z if e[0] != FORCED} for z in (x, y))
                v = np.array([x[k] - y[k] for k in x if k in y])
                d.append(float(np.sqrt(np.mean(v ** 2))) if len(v) > 9 else 99.0)
            check("%s: %d tokens written, off from exact mode's by %.4f" % (name, len(d), sum(d) / len(d)), len(d) == N - 1 and sum(d) / len(d) < LIMIT)
            check(name + ": not --fast-prompt's bytes", ample["raw"] != prompt["raw"])
    print("rows_test: %s" % ("%d failed" % bad if bad else "ok"))
    return bad != 0


if __name__ == "__main__":
    sys.exit(main())
