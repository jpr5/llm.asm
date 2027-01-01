#!/usr/bin/env python3
"""qwen4_same.py -- Qwen4 (qwen4exp) in exact mode: every engine, thread count and prompt path gives the same bytes.

  qwen4_same.py --bin "ENGINE [ARGS]" [--bin ...] [--dir DIR] [--part K/N]

Generates gen_qwen4_gguf.py's files and compares, for prompts of 1, 6, 40 and 150 tokens (the
longer ones go through the indexer's selection), the logits after the prompt: 1, 3 and 8 threads
with the prompt in chunks, 3 threads with one token at a time.  The first part also takes files with
other numbers of heads and head sizes, and with two attention layers: what a prompt's tokens but the last
attend shows in the logits only through a layer after it; and one that keeps 520 cells, so that a list has two
chunks of 512 and a prompt's chunk goes past the first position with a selection.  Then each engine as a worker: requests
one after the other in one process, each a new text over the old one's place in the cache or another end of the
same prefix, against the same requests to a process of their own.  ENGINE may start with a runner
(qemu-aarch64 ...).
"""
import argparse
import glob
import hashlib
import os
import shlex
import subprocess
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import worker_test as wt  # noqa: E402
RUNS = (("1", []), ("3", []), ("8", []), ("3", ["--no-batch"]))
# heads, key heads, head size (4, 6, 8, 3 and 16 queries for a key), cells kept, prompts
SHAPES = ((8, 2, 64, 16, (150,)), (6, 1, 96, 16, (150,)), (8, 1, 256, 16, (150,)), (3, 1, 64, 16, (150,)), (16, 1, 128, 520, (521, 523, 524, 640, 1100)))


def run(engine, model, ple, ids, threads, flags, out):
    """-> the md5 of the logits, or the error line."""
    r = subprocess.run(engine + ["-m", model, "--ple", ple, "-c", "1152", "-t", threads, "--tokens", ids, "-n", "1", "--exact",
                                 "--dump-logits", out] + flags, stdin=subprocess.DEVNULL, capture_output=True, timeout=600)
    if r.returncode or not os.path.exists(out):
        return "rc %d: %s" % (r.returncode, r.stderr.decode(errors="replace").strip()[-120:])
    with open(out, "rb") as f:
        logits = hashlib.md5(f.read()).hexdigest()[:16]
    os.remove(out)
    return logits


def worker(engine, model, ple):
    k = next(i for i, x in enumerate(engine) if os.path.isfile(x))
    cfg = types.SimpleNamespace(run=engine[:k], bin=os.path.abspath(engine[k]), models=".", threads=3, timeout=600,
                                engine_args=engine[k + 1:] + ["--ple", ple, "--exact"])
    w = wt.Worker(cfg, model, ctx=256)
    if (w.read_frame() or (0,))[0] != wt.T_READY:
        sys.exit("%s: the worker isn't ready" % " ".join(engine))
    return w


def shapes(bins, ple, tmp):
    """files of other SHAPES -> how many differ"""
    import numpy as np
    import gen_qwen4_gguf as gen
    with open(os.path.join(HERE, "qwen4_chat_template.jinja"), "rb") as f:
        tpl = f.read()
    vocab, fails = gen.G.vocabulary(np.random.default_rng(1), q35=True), 0
    for heads, kv, hd, top, lengths in SHAPES:
        model = os.path.join(tmp, "shape.gguf")
        with open(model, "wb") as f:
            f.write(gen.build(np.random.default_rng(3), tpl, vocab, layers=8, heads=heads, kv_heads=kv, head_dim=hd, top_k=top)[0])
        for n in lengths:
            got, ids = {}, ",".join(str((i * 7919 + 13) % 3000 + 5) for i in range(n))
            for b in bins:
                for t, flags in RUNS[1:]:
                    got.setdefault(run(shlex.split(b), model, ple, ids, t, flags, os.path.join(tmp, "logits")), []).append(" ".join([b, "-t", t] + flags))
            ok = len(got) == 1 and not next(iter(got)).startswith("rc")
            fails += not ok
            print("%s %d heads of %d, %d for keys, %d cells kept, %d tokens: %s" % ("ok  " if ok else "FAIL", heads, hd, kv, top, n, "the same bytes" if ok else got), flush=True)
    return fails


def requests():
    """(name, GENERATE's prompt), or (name, SCORE's options), in the order they are sent."""
    ids = lambda n, a: [(i * a + 13) % 3000 + 5 for i in range(n)]
    # options of two tokens: each one's first token takes the place of the last cell attended before it
    options = lambda a: [ids(5, a + 2), ids(7, a + 4)] + [[a * k, 5] for k in range(3, 9)]
    return [("150 tokens", ids(150, 7919), None), ("150 others", ids(150, 6007), None), ("a shorter text", ids(90, 4013), None),
            ("the first again", ids(150, 7919), None), ("options scored", ids(129, 7919), options(31)),
            ("the others again", ids(150, 6007), None), ("options after others", ids(129, 6007), options(57))]


def ask(w, prompt, options):
    """-> (the answer's bytes, tokens written), or (None, 0)"""
    r = w.request([wt.seg_tokens(prompt)], max_tokens=40, top_n=2) if options is None else \
        w.score([wt.seg_tokens(prompt)], [([], [[wt.seg_tokens(o)] for o in options])])
    if r["kind"] != "done":
        return "no answer: %s" % r.get("msg"), 0
    return ([(r["ids"], r["raw"])] if options is None else [x[-1] for x in r["scores"]]), len(r["ids"])


def sessions(engine, model, ple):
    """-> (the requests answered otherwise than in a process of their own, each option in one of its own; tokens written)"""
    def alone(prompt, options):
        w = worker(engine, model, ple)
        r = ask(w, prompt, options)[0]
        w.stop()
        return r
    w, bad, wrote = worker(engine, model, ple), [], 0
    for name, prompt, options in requests():
        got, n = ask(w, prompt, options)
        want = alone(prompt, None) if options is None else [x for o in options for x in alone(prompt, [o])]
        wrote += n
        if isinstance(got, str) or got != want:
            bad.append(name + (" (%s)" % got if isinstance(got, str) else ""))
    w.stop()
    return bad, wrote


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", action="append", required=True)
    ap.add_argument("--dir", default="", help="keep the generated files here (default: a temporary directory)")
    ap.add_argument("--part", default="1/1", help="K/N: every Nth of the files, from the Kth")
    a = ap.parse_args()
    k, n = map(int, a.part.split("/"))
    if not 1 <= k <= n:
        ap.error("--part %s: K/N, K from 1 to N" % a.part)
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        d = a.dir or tmp
        if not glob.glob(os.path.join(d, "synth-q*.gguf")):
            subprocess.run([sys.executable, os.path.join(HERE, "gen_qwen4_gguf.py"), "--out", d], check=True, stdout=subprocess.DEVNULL)
        ple = os.path.join(d, "synth-ple-iq4nl.gguf")
        models = sorted(glob.glob(os.path.join(d, "synth-q*.gguf")))
        if not models:
            sys.exit("qwen4_same: no synth-q*.gguf in " + d)
        mine = models[k - 1::n]
        print("part %s: %s of %d files" % (a.part, ", ".join(map(os.path.basename, mine)) or "none", len(models)), flush=True)
        if not mine:
            sys.exit("qwen4_same: no files in this part")
        if k == 1:
            fails += shapes(a.bin, ple, tmp)
        for model in mine:
            for n in (1, 6, 40, 150):
                ids = ",".join(str((i * 7919 + 13) % 3000 + 5) for i in range(n))
                got = {}
                for b in a.bin:
                    for t, flags in RUNS:
                        h = run(shlex.split(b), model, ple, ids, t, flags, os.path.join(tmp, "logits"))
                        got.setdefault(h, []).append(" ".join([b, "-t", t] + flags))
                ok = len(got) == 1 and not next(iter(got)).startswith("rc")
                fails += not ok
                print("%s %s, %d tokens: %s" % ("ok  " if ok else "FAIL", os.path.basename(model), n,
                                                "the same bytes in %d runs" % (len(a.bin) * len(RUNS)) if ok else got), flush=True)
            for b in a.bin:
                bad, wrote = sessions(shlex.split(b), model, ple)
                fails += bool(bad)
                print("%s %s, %s: %d requests in one process, %d tokens written%s" % ("FAIL" if bad else "ok  ", os.path.basename(model), b,
                      len(requests()), wrote, ": not as in a process of their own: " + ", ".join(bad) if bad else ""), flush=True)
    print("qwen4_same: %s" % ("ok" if not fails else "%d FAILED" % fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
