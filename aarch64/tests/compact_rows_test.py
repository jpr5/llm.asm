#!/usr/bin/env python3
"""compact_rows_test.py -- --fast-native on matrices in compact rows (shared/compact_rows.inc: 4, 5 and 6 bits as the file has
them) against --exact, whose weights are the same file's by another way (Q8_0 rows).

  compact_rows_test.py --out DIR --bin build/asm-llm-qwen35 [--run "RUNNER"]

Small generated Qwen3.5 files: every matrix of one type (KINDS), and a mix as Unsloth's Qwen3.8-27B files
have it: gate and up of two types, the embedding and the LM head of others, some matrices of a type that stays Q8_0.  For each:
- every position's logits, one token at a time as in writing, and the last ones of prompts of three lengths, read in chunks,
  differ from exact mode's by little (KL below LIMIT; two halves of IQ4_XS's codes in the wrong order: LIMIT times 40);
- they aren't exact mode's bytes: the compact rows are really read (a machine without AVX-512 VNNI has none: skipped);
- the same bytes at 1 and 3 threads, and in chunks as one token at a time (--no-batch).
Q3_K and IQ3_S matrices, which the engine puts into Q6_K's rows: the same bytes as a Q6_K file of the same weights."""
import argparse
import os
import re
import shlex
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gen_gguf as G  # noqa: E402

LIMIT = 2e-2
BASE = dict(shape=(256, 512, 4, 4, 2, 128), rot=32)
KINDS = {"q4k": G.T_Q4_K, "q5k": G.T_Q5_K, "q6k": G.T_Q6_K, "iq4xs": G.T_IQ4_XS, "iq4nl": G.T_IQ4_NL}
AS_Q6 = {"q3k": G.T_Q3_K, "iq3s": G.T_IQ3_S}    # these go into Q6_K's rows
PROJ = ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down", "attn_qkv", "attn_gate", "ssm_out")


def write(out, name, kw):
    path = os.path.join(out, "compact-%s.gguf" % name)
    tpl = open(os.path.join(HERE, "qwen35_chat_template.jinja"), "rb").read()
    open(path, "wb").write(G.build35(np.random.default_rng(26), tpl, **kw))
    return path


def files(out):
    base = BASE
    emb = "token_embd.weight"
    every = lambda t: {p + ".weight": t for p in PROJ}   # noqa: E731
    todo = {k: dict(base, mtypes=dict(every(t), **{emb: t})) for k, t in KINDS.items()}
    todo["mix"] = dict(base, head=G.T_Q6_K, mtypes=dict(every(G.T_IQ4_XS), **{
        emb: G.T_Q4_K, "blk.0.ffn_gate.weight": G.T_Q4_K, "blk.1.ffn_up.weight": G.T_Q5_K, "blk.2.ffn_gate.weight": G.T_Q3_K,
        "blk.3.ffn_up.weight": G.T_IQ3_S, "attn_gate.weight": G.T_Q5_K, "attn_v.weight": G.T_Q6_K, "blk.1.ffn_down.weight": G.T_IQ4_NL, "blk.2.ffn_down.weight": G.T_BF16}))
    for name, kw in todo.items():
        yield name, write(out, name, kw)


def as_q6(t, make):
    """make's Q3_K or IQ3_S rows with the same weights in Q6_K: d as it is, sixteen int8 scales, codes = integer + 32."""
    def q6(rng, M, K):
        b = np.frombuffer(make(rng, M, K), np.uint8).reshape(M, K // 256, 110)
        if t == G.T_Q3_K:
            s, i = np.arange(16), np.arange(256)
            sc = ((b[:, :, 96 + s % 8] >> (4 * (s // 8))) & 15) | ((b[:, :, 104 + s % 4] >> (2 * (s // 4))) & 3) << 4
            sc = sc.astype(np.int8) - 32
            low = (b[:, :, 32 + 32 * (i // 128) + i % 32] >> (2 * (i // 32 % 4))) & 3
            v, d = low.astype(np.int8) + 4 * ((b[:, :, i % 32] >> (i // 32)) & 1).astype(np.int8) - 4, b[:, :, 108:110]
        else:
            grid = [int(x, 16) for x in re.findall(r"0x([0-9a-f]{4})", open(os.path.join(HERE, "../../shared/iq3s_grid.inc")).read())]
            bits = lambda x: np.unpackbits(x, axis=2, bitorder="little")   # noqa: E731
            rows = np.array(grid)[b[:, :, 2:66].astype(int) + 256 * bits(b[:, :, 66:74]).astype(int)]
            k = (rows[..., None] >> (4 * np.arange(4)) & 15).reshape(M, -1, 256)
            v = (np.where(bits(b[:, :, 74:106]), -1, 1) * (2 * k + 1)).astype(np.int8)
            sc = np.repeat(np.stack([b[:, :, 106:110] & 15, b[:, :, 106:110] >> 4], axis=3).reshape(M, -1, 8), 2, axis=2) * 2 + 1
            d = b[:, :, :2]
        c = (v + 32).astype(np.uint8).reshape(M, -1, 2, 4, 32)
        ql = c[:, :, :, :2] & 15 | (c[:, :, :, 2:] & 15) << 4
        qh = (c[:, :, :, 0] >> 4) | (c[:, :, :, 1] >> 4) << 2 | (c[:, :, :, 2] >> 4) << 4 | (c[:, :, :, 3] >> 4) << 6
        return np.concatenate([ql.reshape(M, -1, 128), qh.reshape(M, -1, 64), sc.astype(np.int8).view(np.uint8), d], axis=2).tobytes()
    return q6


def kl(a, b):
    def lsm(z):
        z = z.astype(np.float64)
        z = z - z.max(axis=1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    a, b = lsm(a), lsm(b)
    return float((np.exp(a) * (a - b)).sum(axis=1).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--run", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fails = 0
    if a.run == "" and "avx512_vnni" not in open("/proc/cpuinfo").read():
        print("skip compact rows: no AVX-512 VNNI here")
        return 0

    def run(path, ids, *more, dumps="--dump-all-logits"):
        dump = os.path.join(a.out, "logits.f32")
        r = subprocess.run(shlex.split(a.run) + [a.bin, "-m", path, "--tokens", ",".join(map(str, ids)), "-n", "0",
                                                 dumps, dump, *more], capture_output=True)
        if r.returncode:
            raise SystemExit("FAIL %s %s: status %d\n%s" % (path, " ".join(more), r.returncode, r.stderr.decode(errors="replace")[-400:]))
        return np.fromfile(dump, dtype="<f4").reshape(len(ids) if dumps == "--dump-all-logits" else 1, -1)

    for name, path in files(a.out):
        ids = [int(x) for x in np.random.default_rng(1).integers(300, 400, 70)]
        for how, sets, dumps in (("one token at a time", (ids,), "--dump-all-logits"),
                                 ("in chunks", (ids, ids[:33], ids[:7]), "--dump-logits")):
            d, same, rows = 0.0, {"3 threads": True, "--no-batch": True}, True
            for x in sets:
                exact = run(path, x, "--exact", "-t", "1", dumps=dumps)
                got = run(path, x, "--fast-native", "-t", "1", dumps=dumps)
                d, rows = max(d, kl(exact, got)), rows and got.tobytes() != exact.tobytes()
                for more in (("-t", "3"), ("-t", "2", "--no-batch")):
                    if run(path, x, "--fast-native", *more, dumps=dumps).tobytes() != got.tobytes():
                        same["3 threads" if more[1] == "3" else "--no-batch"] = False
            bad = [k for k, v in same.items() if not v] + ([] if rows else ["exact mode's bytes: no compact rows read"])
            good = d < LIMIT and not bad
            print("%s %s, %s: KL from exact mode at most %.1e; %s" % ("ok  " if good else "FAIL", name, how, d,
                  "the same bytes with 3 threads and --no-batch" if not bad else ", ".join(bad)))
            fails += not good
    own = G.q6k_tensor
    for name, t in AS_Q6.items():
        kw = dict(BASE, mtypes=dict({p + ".weight": t for p in PROJ}, **{"token_embd.weight": t}))
        there = write(a.out, name, kw)
        G.q6k_tensor = as_q6(t, G.MAKE[t])
        q6 = write(a.out, name + "-as-q6k", dict(kw, mtypes={k: G.T_Q6_K for k in kw["mtypes"]}))
        G.q6k_tensor = own
        ids = [int(x) for x in np.random.default_rng(1).integers(300, 400, 40)]
        good = run(there, ids, "--fast-native", "-t", "2").tobytes() == run(q6, ids, "--fast-native", "-t", "2").tobytes()
        print("%s %s: %s as the same weights in a Q6_K file" % ("ok  " if good else "FAIL", name, "the same bytes" if good else "other bytes"))
        fails += not good
    print("compact_rows_test: %s" % ("ok" if not fails else "%d FAILED" % fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
