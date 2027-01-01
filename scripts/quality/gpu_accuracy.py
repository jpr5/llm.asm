#!/usr/bin/env python3
"""gpu_accuracy.py -- does a new set of GPU kernels lose accuracy in fast mode?

  gpu_accuracy.py run --gguf M.gguf --text wiki.test.raw --llama-perplexity BIN
                  --old TIEOPS --new TIEOPS --out M.npz [--chunks 200] [--sms 58,57,55,53] [--work DIR]
  gpu_accuracy.py report M1.npz M2.npz ...          the verdict; exit status 0 pass, 1 fail, 2 no verdict

Fast mode rounds, so two sets of kernels that are equally good still differ.
The control measures how much: the old kernels themselves, with their work
divided among fewer of the GPU's SMs (TIE_SMS). The tokens, the calls and the
arithmetic are the same; only the places where a product is split between
SMs, and so the order of a few roundings, move. A loss counts only when it is
larger than what those splits do.

The runs. llama-perplexity tokenizes the text and writes its own
log-probabilities (quality.py). Every build reads the same ids, 512 a chunk,
each chunk from an empty context: a prompt call of 257 ids, then 15 of 16, so
that every scored position is the last of a prompt call and the prompt kernels
made it. 16 positions a chunk, 200 chunks: 3,200. The old and the new kernels
run once for each number of SMs; exact mode, the reference whose arithmetic is
fixed, runs once.

The measures, one number a run, lower is better:
  kl_exact    mean KL(exact mode || run) over the vocabulary, nats
  kl_llama    mean KL(llama.cpp || run)
  top1_exact  share of positions where the run's first word is not exact mode's
  top1_llama  the same against llama.cpp's
  nll         mean -ln p of the text's own next token (ln of the perplexity)

The limit. For each model and measure, with a runs of the old kernels and b of
the new: s is the runs' pooled standard deviation about their own kernels'
mean, and the new mean may exceed the old by at most
  t(0.995, a + b - 2) s sqrt(1/a + 1/b)
(3.707 for 4 and 4). One measure of one model over its limit fails the
kernels. Kernels as good as the old ones fail one such comparison in 200:
about one time in 14, at most, over the 15 of three models.

No verdict, never a pass:
  - fewer than 3 runs of either, or fewer than 3,000 positions;
  - runs of the same kernels that are all alike (a build that ignores TIE_SMS);
  - a limit for kl_exact or kl_llama above 10% of the old kernels' mean: the
    test was too coarse to see a loss worth having;
  - KL(llama.cpp || exact mode) above 0.004: the two did not read the same
    ids (a missing BOS token gives 0.013, the same ids 0.0003 to 0.0009).
A pass means that no loss larger than the limit was seen, and the report says
how large that is. Limits are not to be changed after a run.

Needs python3, numpy, a GPU, and room on disk for four float32 [3200,
vocabulary] arrays (7 GB for 128k ids) besides llama.cpp's file (13 GB).
"""
import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import quality as Q  # noqa: E402

FIRST, STEP, LEN = 257, 16, 497
POS = np.arange(FIRST - 1, LEN, STEP)
MEASURES = ("kl_exact", "kl_llama", "top1_exact", "top1_llama", "nll")
# Student's t, 0.995, by degrees of freedom
T995 = {4: 4.604, 5: 4.032, 6: 3.707, 7: 3.499, 8: 3.355, 9: 3.250, 10: 3.169, 11: 3.106, 12: 3.055, 14: 2.977}
MIN_RUNS, MIN_POSITIONS, COARSE, SAME_IDS = 3, 3000, 0.10, 0.004


# ---------------------------------------------------------------- the rule
def judge(old, new):
    """run means of the old and of the new kernels -> (excess, limit): a loss if excess > limit"""
    a, b = np.asarray(old, float), np.asarray(new, float)
    df = len(a) + len(b) - 2
    t = T995.get(df) or T995[max(k for k in T995 if k <= df)]
    s = math.sqrt((((a - a.mean()) ** 2).sum() + ((b - b.mean()) ** 2).sum()) / df)
    return b.mean() - a.mean(), t * s * math.sqrt(1 / len(a) + 1 / len(b))


def verdict(means, positions, ids_kl):
    """means {measure: (old run means, new run means)} -> ("pass" | "fail" | "none", [lines])"""
    lines, fail, none = [], False, []
    if positions < MIN_POSITIONS:
        none.append("%d positions, %d needed" % (positions, MIN_POSITIONS))
    if not ids_kl <= SAME_IDS:
        none.append("KL(llama.cpp || exact) %.4f: not the same ids" % ids_kl)
    for m in MEASURES:
        old, new = means[m]
        if min(len(old), len(new)) < MIN_RUNS:
            none.append("%s: %d and %d runs, %d needed" % (m, len(old), len(new), MIN_RUNS))
            continue
        if not np.isfinite([*old, *new]).all():         # (a comparison with a NaN is never a loss)
            fail = True
            lines.append("%-10s not a number: old %s, new %s  LOSS" % (m, list(old), list(new)))
            continue
        d, lim = judge(old, new)
        base = float(np.mean(old))
        if m.startswith("kl") and (len(set(old)) == 1 or len(set(new)) == 1):
            none.append("%s: every split gave the same number (a build without TIE_SMS?)" % m)
            continue
        over = d > lim
        fail |= over
        if m.startswith("kl") and lim > COARSE * base:
            none.append("%s: the limit is %.0f%% of the old kernels' mean" % (m, 100 * lim / base))
        lines.append("%-10s old %.6f  new %.6f  difference %+.6f (%+.1f%%)  limit %.6f (%.1f%%)  %s" % (
            m, base, np.mean(new), d, 100 * d / base if base else 0.0, lim, 100 * lim / base if base else 0.0,
            "LOSS" if over else "ok"))
    # a loss seen is a loss, however coarse the rest; the ids must be right for any verdict
    if not ids_kl <= SAME_IDS or (none and not fail):
        return "none", lines + ["no verdict: " + x for x in none]
    return ("fail" if fail else "pass"), lines


# ---------------------------------------------------------------- the runs
def tieops(exe, gguf, ids, out, sms=None, exact=False):
    """a tieops score run -> float32 [chunks, positions, vocabulary] (mapped)"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("TIE_")}
    env.update(TIE_DUMP_LOGITS=out, TIE_CACHED="1", TIE_MAX_SEQ="512")
    if sms:
        env["TIE_SMS"] = str(sms)
    if exact:
        env["TIE_EXACT"] = "1"
    if os.path.exists(out):
        os.unlink(out)
    r = subprocess.run([exe, gguf, "score", ids, str(LEN), str(FIRST), str(STEP)], env=env, capture_output=True)
    n = sum(1 for _ in open(ids))
    size = os.path.getsize(out) if os.path.exists(out) else 0
    if r.returncode or not size or size % (4 * n * len(POS)):
        raise RuntimeError("%s: status %d, %d bytes of logits: %s" % (
            exe, r.returncode, size, r.stderr.decode("utf-8", "replace")[-400:]))
    return np.memmap(out, np.float32, "r").reshape(n, len(POS), -1)


def llama_rows(kld, i, V):
    """Kld.chunk's ln p at the scored positions alone, float64 [positions, V]"""
    raw = np.memmap(kld.path, "<u2", "r", kld.data_off + i * kld.chunk_bytes, (kld.n_scored, kld.nv))[POS - kld.first]
    hdr = raw[:, :4].copy().view("<f4")
    return (raw[:, 4:4 + V].astype(np.float32) * hdr[:, 0:1] + hdr[:, 1:2]).astype(np.float64)


def compare(kld, exact, run, V):
    """per position: {measure: [chunks x positions]}; run None: exact mode itself against llama.cpp"""
    x = exact if run is None else run
    out = {m: [] for m in MEASURES}
    for i in range(len(x)):
        la = llama_rows(kld, i, V)
        le = Q.log_softmax(np.asarray(exact[i][:, :V]))
        lx = le if run is None else Q.log_softmax(np.asarray(x[i][:, :V]))
        tgt = kld.chunk_tokens(i)[POS + 1]
        out["kl_exact"] += np.where(le > -Q.FLOOR, np.exp(le) * (le - lx), 0.0).sum(axis=1).tolist()
        out["kl_llama"] += np.where(la > -Q.FLOOR, np.exp(la) * (la - lx), 0.0).sum(axis=1).tolist()
        first = lx.argmax(axis=1)
        out["top1_exact"] += (first != le.argmax(axis=1)).astype(float).tolist()
        out["top1_llama"] += (first != la.argmax(axis=1)).astype(float).tolist()
        out["nll"] += (-lx[np.arange(len(tgt)), tgt]).tolist()
    return {m: np.array(v) for m, v in out.items()}


def compare_files(base, exact, run, n, V):
    """compare on the files' paths, in a process of its own; the run's file is deleted"""
    at = lambda p: np.memmap(p, np.float32, "r").reshape(n, len(POS), -1)
    out = compare(Q.Kld(base), at(exact), at(run), V)
    os.unlink(run)
    return out


def cmd_run(a):
    os.makedirs(a.work, exist_ok=True)
    at = lambda n: os.path.join(a.work, n)
    sms = [int(x) for x in a.sms.split(",")]
    r = subprocess.run([a.llama_perplexity, "-m", a.gguf, "-f", a.text, "-c", "512", "--chunks", str(a.chunks),
                        "--kl-divergence-base", at("base.kld")] + a.llama_args.split(), capture_output=True)
    if r.returncode:
        raise SystemExit("llama-perplexity: " + r.stderr.decode("utf-8", "replace")[-600:])
    kld = Q.Kld(at("base.kld"))
    add, bos = Q.bos_rule(a.gguf)
    with open(at("ids"), "w") as f:
        for i in range(kld.n_chunk):
            f.write(" ".join(map(str, Q.chunk_ids(kld.chunk_tokens(i), add, bos)[:LEN])) + "\n")
    exact = tieops(a.old, a.gguf, at("ids"), at("exact.f32"), exact=True)
    V = min(kld.n_vocab, exact.shape[2])
    save = {"exact/" + m: v for m, v in compare(kld, exact, None, V).items()}
    ids_kl = float(save["exact/kl_llama"].mean())
    print("%s: %d chunks, BOS %s, KL(llama.cpp || exact) %.6f" % (a.gguf, kld.n_chunk, add, ids_kl), flush=True)
    if not ids_kl <= SAME_IDS:
        raise SystemExit("not the same ids: stopped before the runs")
    # old and new take turns, so that nothing that drifts falls on one of them; the GPU goes on with the next
    # run while the last ones are compared
    jobs = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        for n in sms:
            for name, exe in (("old", a.old), ("new", a.new)):
                f = at("%s-%d.f32" % (name, n))
                tieops(exe, a.gguf, at("ids"), f, sms=n)
                jobs.append((name, n, pool.submit(compare_files, at("base.kld"), at("exact.f32"), f, len(exact), V)))
                if len(jobs) > 2:           # (room for three runs' logits)
                    jobs[-3][2].result()
        for name, n, job in jobs:
            m = job.result()
            save.update({"%s-%d/%s" % (name, n, k): v for k, v in m.items()})
            print("%s, %d SMs: %s" % (name, n, "  ".join("%s %.6f" % (k, v.mean()) for k, v in m.items())), flush=True)
    np.savez_compressed(a.out, meta=json.dumps({"model": os.path.basename(a.gguf), "sms": sms}), **save)
    for f in ("base.kld", "exact.f32"):
        os.unlink(at(f))


def load(path):
    """-> (model, {measure: (old means, new means)}, positions, KL(llama.cpp || exact))"""
    z = np.load(path)
    runs = sorted({k.split("/")[0] for k in z.files if "/" in k})
    means = {m: tuple([float(z[r + "/" + m].mean()) for r in runs if r.startswith(k)] for k in ("old-", "new-"))
             for m in MEASURES}
    return json.loads(str(z["meta"]))["model"], means, len(z["exact/nll"]), float(z["exact/kl_llama"].mean())


def cmd_report(a):
    got = []
    for p in a.files:
        model, means, positions, ids_kl = load(p)
        v, lines = verdict(means, positions, ids_kl)
        got.append(v)
        print("%s, %d positions, %d and %d runs: %s" % (model, positions, len(means["nll"][0]), len(means["nll"][1]),
                                                        {"none": "NO VERDICT"}.get(v, v.upper())))
        print("".join("  %s\n" % x for x in lines), end="")
    status = 1 if "fail" in got else 2 if "none" in got else 0
    print(("PASS: no loss above the limits", "FAIL", "NO VERDICT")[status])
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    for o in ("--gguf", "--text", "--llama-perplexity", "--old", "--new", "--out"):
        r.add_argument(o, required=True)
    r.add_argument("--chunks", type=int, default=200)
    r.add_argument("--sms", default="58,57,55,53", help="the numbers of SMs, the GPU's own first (an L4 has 58)")
    r.add_argument("--work", default="gpu-accuracy")
    r.add_argument("--llama-args", default="-ngl 99 -fa on")
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    a = ap.parse_args()
    return cmd_run(a) or 0 if a.cmd == "run" else cmd_report(a)


if __name__ == "__main__":
    sys.exit(main())
