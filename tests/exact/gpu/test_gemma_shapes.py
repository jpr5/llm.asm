#!/usr/bin/env python3
"""test_gemma_shapes.py [TIEOPS] [--keep DIR] [--models 12b,31b,26b-a4b,e2b,e4b,muse,inkling]: the real shapes of Gemma 4 12B, 31B,
26B-A4B, E2B and E4B, of Muse Glimmer 1.5 30B and of Inkling 2 Mini, start and record, without a GPU.

The small files of gen_fam_gguf.py have the real head groupings and small everything else. Here: sparse files with
the real models' dimensions, layer pattern, vocabulary size and per-tensor types (their matrices are holes, so a
file takes a few megabytes of disk). tieops with no GPU behind it (nullids) sets the model up and records the graph of
a prompt and of one more token, in fast and in exact mode, at several contexts: every operation has a kernel at
these widths, and what the engine says it needs of the GPU's memory is printed. Then as a user starts it, without
TIE_FAST=t: the models that cards have run start in fast mode (RAN), the others are refused.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "aarch64", "tests"))
import gemma_test as gt  # noqa: E402
import muse_test as mt  # noqa: E402
import inkling_test as it  # noqa: E402

Q8, Q4, Q6 = gt.T_Q8_0, gt.T_Q4_K, gt.T_Q6_K
MODELS = {"12b": dict(dim=3840, hidden=15360, layers=48, heads=16, kvs=8, kvg=1),
          "31b": dict(dim=5376, hidden=21504, layers=60, heads=32, kvs=16, kvg=4),
          "e2b": dict(dim=1536, hidden=[6144] * 15 + [12288] * 20, layers=35, heads=8, kvs=1, kvg=1, ple=256, shared=20, every=5),
          "e4b": dict(dim=2560, hidden=10240, layers=42, heads=8, kvs=2, kvg=2, ple=256, shared=18, every=6),
          "26b-a4b": dict(dim=2816, hidden=2112, layers=30, heads=16, kvs=8, kvg=2, moe=(128, 8, 704)),
          "muse": dict(dim=6656, hidden=19968, layers=52, heads=32, kvh=2),
          "inkling": dict(dim=2304, heads=24, kvh=8, hd=128, layers=24, block=6, core=(6, 18), passes=3, rank=64, experts=128, used=8, ffn=1152,
                          window=1024, extent=1024, floor=8192, q8_from=20, padded=201024)}
MIXES = {"muse": ("q4_k", "q4_k_m"), "inkling": ("ud-q4_k_m",)}      # (Meta's file; Q6_K among the types)
WINDOW = 1024
RAN = (("12b", "q4_k_m"), ("12b", "q8_0"), ("31b", "q4_k_m"), ("31b", "q8_0"), ("26b-a4b", "q4_k_m"))   # (the 12B's and the 31B's Q8_0 rows are Qwen3's, by the width)


def types_of(mix, layers, moe):
    """Per-tensor types: Q8_0 throughout, or llama.cpp's Q4_K_M (attn_v and ffn_down Q6_K in half the layers)."""
    if mix == "q8_0":
        return {"ple_proj": Q8}
    t = {k: Q4 for k in ("emb", "q", "k", "v", "o", "gate", "up", "down", "gu_exps", "ple_emb", "ple_gate", "ple_out")}
    t["ple_proj"] = Q8
    for i in range(layers):
        if i < layers // 8 or i >= 7 * layers // 8 or (i - layers // 8) % 3 == 2:
            t["blk.%d.attn_v.weight" % i] = t["blk.%d.ffn_down.weight" % i] = Q6
        if moe:                         # (rows of 2112 and 704 are no K-quants': Q5_1 or Q8_0 for them)
            t["blk.%d.ffn_down.weight" % i] = t["blk.%d.ffn_down_exps.weight" % i] = \
                Q8 if t.get("blk.%d.ffn_down.weight" % i) == Q6 else 7
    return t


def write_muse(mix):
    m, rng = MODELS["muse"], np.random.default_rng(1)
    tokens, ttypes, merges = mt.vocabulary(rng)
    more = range(len(tokens), 202048)
    t = {k: Q4 for k in ("emb", "lm", "q", "k", "v", "agate", "o", "gate", "up", "down")}
    if mix == "q4_k_m":
        t.update({k: v for k, v in types_of(mix, m["layers"], None).items() if k.startswith("blk.")}, lm=Q6)
    return mt.build(rng, (tokens + [b"<more%d>" % i for i in more], ttypes + [1] * len(more), merges), hd=128, window=2048, ctx=131072,
                    types=t, blank=True, **m)


def write_inkling():
    rng = np.random.default_rng(1)
    tokens, ttypes, merges = it.vocabulary(rng)
    more = range(len(tokens), 200058)
    return it.build(rng, vocab=(tokens + [b"<more%d>" % i for i in more], ttypes + [1] * len(more), merges), blank=True, **MODELS["inkling"])


def write(path, name, mix, vocab):
    m = MODELS[name]
    pattern = [(i + 1) % m.get("every", 6) != 0 for i in range(m["layers"])]
    head, vecs, size = write_muse(mix) if name == "muse" else write_inkling() if name == "inkling" else gt.build(np.random.default_rng(1), dim=m["dim"], hidden=m["hidden"], pattern=pattern, heads=m["heads"],
                                kvs=m["kvs"], hds=256, kvg=m["kvg"], hdg=512, window=WINDOW, softcap=30.0, vocab=vocab[0],
                                merges=vocab[1], types=types_of(mix, m["layers"], m.get("moe")), ctx=262144, moe=m.get("moe"),
                                blank=True, ple=m.get("ple", 0), shared=m.get("shared", 0), no_v_global="ple" not in m)
    with open(path, "wb") as f:
        f.write(head)
        for at, b in vecs:
            f.seek(at)
            f.write(b)
        f.truncate(size)
    return size


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("tieops", nargs="?", default=os.path.join(ROOT, "build/gpu/ops/tieops"))
    ap.add_argument("--keep", help="write the files here and leave them")
    ap.add_argument("--models", default="12b,31b,26b-a4b,e2b,e4b")
    a = ap.parse_args()
    tieops, bad = os.path.abspath(a.tieops), 0
    vocab = gt.vocabulary(262144)
    with tempfile.TemporaryDirectory() as td:
        d = a.keep or td
        ids = os.path.join(d, "ids")
        with open(ids, "w") as f:
            f.write(",".join(str(300 + i) for i in range(40)))
        for name in a.models.split(","):
            for mix in MIXES.get(name, ("q4_k_m", "q8_0")):
                path = os.path.join(d, "shape-%s-%s.gguf" % (name, mix))
                size = write(path, name, mix, vocab)
                for mode in ("", "t"):
                    for ctx in (4096, 32768):
                        env = dict(os.environ, TIE_MAX_SEQ=str(ctx), **({"TIE_EXACT": mode} if mode else {"TIE_FAST": "t"}))    # (t: rows under test too)
                        r = subprocess.run([tieops, path, "nullids", ids, "2"], env=env, capture_output=True, timeout=900)
                        t = r.stderr.decode("utf-8", "replace")
                        ok = r.returncode == 0 and "ops: ready" in t and "no kernel" not in t and "out of" not in t
                        bad += not ok
                        say = re.findall(r"^ops: .*(?:MiB|GiB|bytes).*", t, re.M)
                        print("%s  %s %s (%.1f GB) %s, context %d  %s" % ("ok  " if ok else "FAIL", name, mix, size / 1e9, "exact" if mode else "fast",
                              ctx, "; ".join(say) if ok else "exit %d: %s" % (r.returncode, t[-400:])), flush=True)
                env = {k: v for k, v in os.environ.items() if k not in ("TIE_FAST", "TIE_EXACT")}
                r = subprocess.run([tieops, path, "nullids", ids, "2"], env=dict(env, TIE_MAX_SEQ="4096"), capture_output=True, timeout=900)
                t = r.stderr.decode("utf-8", "replace")
                want = (name, mix) in RAN
                ok = (r.returncode == 0 and "ops: ready" in t) if want else (r.returncode != 0 and ("no pack row for the call" in t or "of a type the pack has no layout for" in t))
                bad += not ok
                print("%s  %s %s, as it ships: %s" % ("ok  " if ok else "FAIL", name, mix, ("starts" if want else "refused") if ok
                      else "exit %d: %s" % (r.returncode, t[-400:])), flush=True)
                if not a.keep:
                    os.remove(path)
    print("test_gemma_shapes: %s" % ("%d FAILED" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
