#!/usr/bin/env python3
"""command_line_test.py -- a prompt given on the command line, with lengths beside the places where its reading is cut in pieces.

  command_line_test.py --bin ASM-LLM [--bin35 ASM-LLM-QWEN35] [--only GLOB] [--run RUNNER] [--jobs N]    (make test-command-line)

The engine without a worker reads a prompt by its own loop, with nothing set up for slots; the other tests of whole prompts ask a worker,
or for every position's logits, which are read one token at a time. In exact mode a prompt read in pieces has to end in the bytes
of the same prompt read token by token: its last logits and what is written after it. In fast mode it has to end well.  And --ple FILE beside a model that has no table of n-gram rows is said to do nothing.

The models are those of models_test.py. python3 and numpy."""
import argparse
import concurrent.futures as cf
import fnmatch
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import models_test as mt  # noqa: E402

LENGTHS = (1, 2, 127, 128, 129, 130, 257, 300)


def one(a, name, folder):
    c = mt.CASES[name]
    path, exe = os.path.join(folder, name + ".gguf"), a.bin35 if c["q35"] and a.bin35 else a.bin
    files = c["build"]()
    files = files if isinstance(files, tuple) else (files,)
    paths = [path, path + ".ple"][:len(files)]
    for p, b in zip(paths, files):
        with open(p, "wb") as f:
            f.write(b)
    g = mt.ref.ga.GGUF(path)
    vocab, ctx = len(g.kv["tokenizer.ggml.tokens"]), min(c.get("ctx", 2048), 1024)
    rnd, wrong, ran = random.Random(name), [], 0

    def run(ids, *mode):
        out = path + ".logits"
        if os.path.exists(out):
            os.unlink(out)
        r = subprocess.run(a.run.split() + [exe, "-m", path, "--tokens", ",".join(map(str, ids)), "-c", str(ctx), "-t", "2", "-n", "4", "--kv", mt.KV[c["kv"]],
                                            "--dump-logits", out, *mode] + (["--ple", paths[1]] if paths[1:] else []), capture_output=True, timeout=600)
        logits = b""
        if os.path.exists(out):
            with open(out, "rb") as f:
                logits = f.read()
            os.unlink(out)
        return r.returncode, r.stdout, logits, r.stderr.decode(errors="replace").strip()

    for n in LENGTHS:
        if n > ctx - 8:
            continue
        ids = [rnd.randrange(vocab) for _ in range(n)]
        pieces, single, fast = run(ids, "--exact"), run(ids, "--exact", "--no-batch-prompt"), run(ids, "--fast")
        for what, r in (("--exact", pieces), ("--exact --no-batch-prompt", single), ("--fast", fast)):
            if r[0] or not r[2]:
                wrong.append("%d tokens, %s: status %d, %d bytes of logits: %s" % (n, what, r[0], len(r[2]), r[3][-160:] if r[0] > 0 else ""))
        if not wrong and pieces[1:3] != single[1:3]:
            wrong.append("%d tokens: read in pieces, %s aren't those of the prompt read token by token" % (n, "the logits" if pieces[2] != single[2] else "the words"))
        ran += 1
    if not paths[1:]:       # a table for a model that has none: whoever names it is told, and nothing else is other than without it
        ids = [rnd.randrange(vocab) for _ in range(3)]
        plain, named = run(ids, "--exact"), run(ids, "--exact", "--ple", path)
        if "--ple does nothing here" not in named[3] or "--ple" in plain[3] or plain[:3] != named[:3]:
            wrong.append("--ple beside a model without a table: %s" % (named[3][-160:] or "not a word"))
    for p in paths:
        os.unlink(p)
    return "%s %-22s %d lengths%s" % ("FAIL" if wrong or not ran else "ok  ", name, ran, ": " + "; ".join(wrong)[:400] if wrong else ""), bool(wrong or not ran)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bin35", help="x86-64: the engine's Qwen3.5 build")
    ap.add_argument("--only", default="*")
    ap.add_argument("--run", default="")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    a.bin, a.bin35 = os.path.abspath(a.bin), a.bin35 and os.path.abspath(a.bin35)
    names, bad = [n for n in mt.CASES if fnmatch.fnmatch(n, a.only)], 0
    with tempfile.TemporaryDirectory() as folder, cf.ThreadPoolExecutor(a.jobs) as pool:
        for f in [pool.submit(one, a, n, folder) for n in names]:
            text, b = f.result()
            bad += b
            print(text, flush=True)
    print("command_line_test: %s, %d models" % ("FAIL, %d" % bad if bad else "ok", len(names)))
    return 1 if bad or not names else 0


if __name__ == "__main__":
    sys.exit(main())
