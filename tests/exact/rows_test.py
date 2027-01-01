#!/usr/bin/env python3
"""rows_test.py -- a row of a prompt that isn't finite ends the request, wherever it stands and however the prompt is read; and scores that
are all the same are no answer.

  rows_test.py --bin CMD [--bin35 CMD] [--run "PREFIX"] [--only GLOB]

A small file of every family in which one token's embedding is damaged: NaN, or infinities in 32 of its values and sound numbers in the
rest.  (The engine is told to take such a file, --any-weights: here it stands for an overflow on the way, which no look at the weights can
see.)  A prompt of 40 tokens has that token in its middle or at its end.  The answer has to be the error "not finite", in exact mode and in
the fast ones, in chunks and one token at a time, and never a token; and the same request without the damaged token, before and after it in
the same worker, gets the same answer both times: nothing of the failed one is left.

And the same files with an LM head of zeros: every token's score is the same number, and the answer has to be the same error, not token 0.
"""
import argparse
import fnmatch
import os
import re
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "../../aarch64/tests")]
import gen_gguf  # noqa: E402
import models_test as M  # noqa: E402
import worker_test as W  # noqa: E402

NOT_FINITE = 15
RULE = dict(re.findall(r"^PV_RULE (\w+), (\d+)", open(os.path.join(HERE, "../../shared/prove_rules.inc")).read(), re.M))
FAMILIES = ("qwen3", "llama-f32", "phi3", "granite4h", "nemotron", "nemotron-moe", "gemma4-ple", "muse", "gpt-oss", "inkling",
            "qwen35", "qwen35-moe", "qwen3-next", "qwen3-moe", "qwen4")
MODES = (("exact", ["--exact"]), ("exact, by token", ["--exact", "--no-batch"]), ("fast", ["--fast"]), ("fast, by token", ["--fast", "--no-batch"]))


def bad_token(blob):
    """the token whose row is damaged: none of the requests' (40 to 69), nor one that an engine reads to see whether it still computes"""
    first, step, n = (int(RULE["PV_" + x]) for x in ("FIRST", "STEP", "TOKENS"))
    vocab = next(t[1][1] for t in M.S.parse(blob)[1] if t[0] == "token_embd.weight")
    known = {(first + i * step) % vocab for i in range(n)}
    return next(i for i in range(70, vocab) if i not in known)


def damaged(blob, how, bad):
    """the file with one row damaged that a token reads (or, how "same", with an LM head of zeros): of its embedding, or, where that is the LM head too and has to stay it (Gemma 4),
    of its per-layer embeddings; None for a Gemma 4 file without them. Another file whose embedding is its head gets a sound head of its own"""
    head, tens = M.S.parse(blob)
    names = {t[0]: t for t in tens}
    if how == "same":                                       # an LM head of zeros
        if b"gemma4.block_count" in blob:                   # (Gemma 4 has to have its embedding as its head)
            return None
        like = names.get("output.weight") or names["token_embd.weight"]
        tens = [t for t in tens if t[0] != "output.weight"] + [["output.weight", list(like[1]), 8, bytes(like[1][0] // 32 * 34 * like[1][1])]]
        return M.S.emit(head, tens)
    gemma = b"gemma4.block_count" in blob
    which = "per_layer_token_embd.weight" if gemma else "token_embd.weight"
    if which not in names:
        return None
    t = names[which]
    k = t[1][0]
    size = k // 32 * 34
    b = bytearray(t[3] if t[2] == 8 else gen_gguf.MAKE[8](np.random.default_rng(5), t[1][1], k))
    if not gemma and "output.weight" not in names:
        tens.append(["output.weight", list(t[1]), 8, bytes(b)])
    for at in range(bad * size, (bad + 1) * size, 34) if how == "nan" else [bad * size]:
        b[at:at + 2] = np.array([0x7E00 if how == "nan" else 0x7C00], "<u2").tobytes()
        b[at + 2:at + 34] = np.where(np.arange(32) % 2, 1, -1).astype("<i1").tobytes()       # (a code of 0 would make a NaN)
    t[2:4] = [8, bytes(b)]
    return M.S.emit(head, tens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True); ap.add_argument("--bin35"); ap.add_argument("--run", default=""); ap.add_argument("--only", default="*")
    a = ap.parse_args()
    n, wrong = 0, []
    plain = [40 + i * 3 % 30 for i in range(40)]
    with tempfile.TemporaryDirectory(dir="/dev/shm" if os.path.isdir("/dev/shm") else None) as tmp:
        for name in FAMILIES:
            if name not in M.CASES or not fnmatch.fnmatch(name, a.only):
                if name not in M.CASES:
                    wrong.append("models_test.py has no case %s any more" % name)
                continue
            case = M.CASES[name]
            made = case["build"]()
            blob, table = made if isinstance(made, tuple) else (made, None)
            for how in ("nan", "inf", "same"):
                path = os.path.join(tmp, "m.gguf")
                bad = bad_token(blob)
                hurt = damaged(blob, how, bad)
                if hurt is None:
                    continue
                with open(path, "wb") as f:
                    f.write(hurt)
                extra = []
                if table:
                    with open(path + ".ple", "wb") as f:
                        f.write(table)
                    extra = ["--ple", path + ".ple"]
                for mode, flags in MODES:
                    b = os.path.abspath(a.bin35 if case["q35"] and a.bin35 else a.bin)
                    w = W.Worker(SimpleNamespace(run=a.run.split(), bin=b, models=tmp, threads=2, timeout=300, engine_args=["--any-weights", "-c", "256"] + flags + extra), path)
                    kind, ready = w.read_frame()
                    if kind != W.T_READY:
                        wrong.append("%s, %s, %s: %r" % (name, how, mode, ready[-200:]))
                        continue
                    first = w.request([W.seg_tokens(plain)], max_tokens=3)
                    if how == "same":
                        n += 1
                        if first["kind"] != "error" or first["code"] != NOT_FINITE:
                            wrong.append("%s, every score the same, %s: %s %s" % (name, mode, first["kind"], first.get("code", first.get("ids"))))
                        w.stop()
                        continue
                    for where in (20, 39, 0):
                        n += 1
                        ids = list(plain)
                        ids[where] = bad
                        r = w.request([W.seg_tokens(ids)], max_tokens=3)
                        if r["kind"] != "error" or r["code"] != NOT_FINITE:
                            wrong.append("%s, %s in row %d of 40, %s: %s %s" % (name, how, where, mode, r["kind"], r.get("code", r.get("ids"))))
                        again = w.request([W.seg_tokens(plain)], max_tokens=3)
                        if first["kind"] != "done" or again["kind"] != "done" or again["ids"] != first["ids"]:
                            wrong.append("%s, %s in row %d, %s: the sound prompt before %s %r, after %s %r" % (name, how, where, mode, first["kind"], first.get("ids"), again["kind"], again.get("ids")))
                    w.stop()
    for w in wrong:
        print("FAIL", w)
    print("rows_test: %d prompts, %d wrong" % (n, len(wrong)))
    return bool(wrong)


if __name__ == "__main__":
    sys.exit(main())
