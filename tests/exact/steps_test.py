#!/usr/bin/env python3
"""steps_test.py -- exact mode while generating: which Q6_K matrices an engine
reads as the file's rows (docs/EXACT.md), for every loader path.

  steps_test.py --bin NAME=CMD [--bin ...] [--bin35 NAME=CMD ...] [--only PATH[/ROLE]] [--show]

A loader decides per architecture and tensor whether exact mode generates from
a Q6_K matrix's own rows or from the Q8_0 rows made of it, which prompts read.
Kernels, prompt logits and greedy text do not show a loader that decides
otherwise; every generated token's log-probabilities do. For each path below
and each role a tensor can have in it, this makes a small random GGUF file with
Q6_K in that role alone, and asks each binary for a greedy answer (its worker,
gen_steps.py). Checked:

- every binary gives the same log-probabilities at every step;
- the file's rows are read while generating exactly where KEPT says: there,
  and nowhere else, the steps differ from those of the same file with that
  matrix stored as Q8_0 by the contract's integer route.

So one engine alone is held to the definition, and two in one run to each
other (make test-exact-steps). The hashes that end a line compare two machines.
--bin35: the x86 engine's Qwen3.5 build, for the paths that need it. --show
prints what KEPT would have to say. Needs numpy.
"""
import argparse
import hashlib
import os
import shlex
import struct
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(HERE, "../../aarch64/tests")
sys.path[:0] = [TESTS, os.path.join(HERE, "../../scripts")]
import gemma_test  # noqa: E402
import gen_gguf as G  # noqa: E402
import gen_moe_gguf  # noqa: E402
import gen_qwen4_gguf  # noqa: E402
import gguf_to_asmbin as ga  # noqa: E402
import gptoss_test  # noqa: E402
import granite_test  # noqa: E402
import inkling_test  # noqa: E402
import muse_test  # noqa: E402
import nemotron_test  # noqa: E402
import phi3_test  # noqa: E402
from gen_steps import steps  # noqa: E402

Q8, Q4K, Q6K = G.T_Q8_0, G.T_Q4_K, G.T_Q6_K
QKV, GU = ("attn_q", "attn_k", "attn_v"), ("ffn_gate", "ffn_up")
EMB, HEAD = ("token_embd",), ("output",)


# ------------------------------------------------------- a GGUF file's tensors --
SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


# (not within parse: a function there that calls itself keeps the whole file in memory until Python's collector comes by, and to that
# a file is one object)
def string(blob, p):
    """the place behind the text at p"""
    return p + 8 + struct.unpack_from("<Q", blob, p)[0]


def value(blob, t, p):
    """the place behind the value of type t at p"""
    if t == 8:
        return string(blob, p)
    if t != 9:
        return p + SIZE[t]
    et, n = struct.unpack_from("<IQ", blob, p)
    p += 12
    if et not in (8, 9):
        return p + n * SIZE[et]
    for _ in range(n):
        p = value(blob, et, p)
    return p


def parse(blob):
    """(the bytes before the tensor table, [[name, dims, type, data]])."""
    nt, nk = struct.unpack_from("<QQ", blob, 8)
    p = 24
    for _ in range(nk):
        p = string(blob, p)
        p = value(blob, struct.unpack_from("<I", blob, p)[0], p + 4)
    head, tens = blob[24:p], []
    for _ in range(nt):
        e = string(blob, p)
        name = blob[p + 8:e].decode()
        nd, = struct.unpack_from("<I", blob, e)
        dims = struct.unpack_from("<%dQ" % nd, blob, e + 4)
        t, off = struct.unpack_from("<IQ", blob, e + 4 + 8 * nd)
        p = e + 16 + 8 * nd
        tens.append([name, dims, t, off])
    data = p + -p % 32
    ends = sorted({x[3] for x in tens} | {len(blob) - data})
    for x in tens:
        x[3] = blob[data + x[3]:data + ends[ends.index(x[3]) + 1]]
    return (nk, head), tens


def emit(head, tens):
    nk, kv = head
    out = [b"GGUF" + struct.pack("<IQQ", 3, len(tens), nk) + kv]
    off = 0
    for name, dims, t, data in tens:
        out.append(G.s(name.encode()) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<IQ", t, off))
        off += len(data) + -len(data) % 32
    n = sum(map(len, out))
    out.append(b"\0" * (-n % 32))
    for x in tens:
        out += [x[3], b"\0" * (-len(x[3]) % 32)]
    return b"".join(out)


def kind(name):
    """"blk.3.attn_q.weight" -> "attn_q"."""
    return name[:-7].split(".")[-1] if name.endswith(".weight") else ""


def retype(tens, types, seed):
    """The named kinds as random matrices of other types."""
    out = []
    for i, (name, dims, t, data) in enumerate(tens):
        new = types.get(kind(name))
        if new is not None and len(dims) > 1 and new != t:
            if dims[0] % 256:
                raise SystemExit("%s: rows of %d values" % (name, dims[0]))
            make = {**G.MAKE, Q6K: G.q6k_tensor}[new]
            t, data = new, make(np.random.default_rng((seed, i)), int(np.prod(dims[1:])), dims[0])
        out.append([name, dims, t, data])
    return out


def widened(tens):
    """Every Q6_K matrix as the Q8_0 rows the loaders make of it."""
    out = []
    for name, dims, t, data in tens:
        if t == Q6K:
            k, m = dims[0], int(np.prod(dims[1:]))
            rows = ga.q6k_rows(np.frombuffer(data, np.uint8).reshape(m, k // 256, 210)).reshape(m, -1)
            q, d = rows[:, :k].reshape(m, k // 32, 32), rows[:, k:].reshape(m, k // 32, 2)
            t, data = Q8, np.concatenate([d, q], axis=2).tobytes()
        out.append([name, dims, t, data])
    return out


# ------------------------------------------------------------- the loader paths --
def template(name):
    with open(os.path.join(TESTS, name + "_chat_template.jinja"), "rb") as f:
        return f.read()


def rng(n=5):
    return np.random.default_rng(n)


def qwen3(**kw):
    return G.build(rng(), template("qwen3"), shape=(256, 512, 2, 2, 1, 128), **kw)[0]


def granite(**kw):
    return granite_test.build(rng(), vocab=G.arch_vocabulary(rng(), "granite", 4099), dim=256, hidden=512, heads=8, H=16, G=2, layers=4,
                              attn=(1, 3), **kw)


def nemotron(**kw):
    return nemotron_test.build(rng(), nemotron_test.vocabulary(rng()), dim=256, hidden=512, heads=8, H=16, **kw)


def gemma(**kw):
    return gemma_test.build(rng(), dim=256, heads=8, softcap=30.0, **dict(dict(hidden=512), **kw))


def inkling(**kw):
    return inkling_test.build(rng(), dim=256, ffn=256, q8_from=0, **kw)


def moe(tpl="qwen36", **kw):
    return gen_moe_gguf.build(rng(), template(tpl), **kw)


def qwen4():
    """The model, and the second file it needs."""
    blob, rows, width = gen_qwen4_gguf.build(rng(), template("qwen4"), G.vocabulary(rng(), q35=True))
    return blob, gen_qwen4_gguf.build_ple(rng(), rows, width, Q8)


FFN = dict(gu=GU, down=("ffn_down",))
ATTN = dict(v=("attn_v",), qkv=QKV, o=("attn_output",))
SSM = {"ssm-in": ("ssm_in",), "ssm-out": ("ssm_out",)}
EXPS = {"exps-gu": ("ffn_gate_exps", "ffn_up_exps"), "exps-down": ("ffn_down_exps",)}
SHEXP = {"shexp-gu": ("ffn_gate_shexp", "ffn_up_shexp"), "shexp-down": ("ffn_down_shexp",)}
GATED = {"dn-qkv": ("attn_qkv",), "dn-gate": ("attn_gate",), "dn-out": ("ssm_out",)}
# path: (the Qwen3.5 build of the x86 engine?, the file, its roles, kinds that are Q8_0 beside them; the other matrices Q4_K)
PATHS = {
    "dense": (0, qwen3, dict(ATTN, **FFN, emb=EMB), EMB),
    "dense-untied": (0, lambda: qwen3(head=Q8), dict(emb=EMB, head=HEAD), EMB + HEAD),
    "dense-q8": (0, qwen3, dict(v=("attn_v",)), EMB + QKV),
    "phi3": (0, lambda: phi3_test.build(rng(), shape=(256, 512, 2, 4, 2, 64), rot=None, orig=None, factors=False, attn_factor=False),
             dict(qkv=("attn_qkv",), o=("attn_output",), gu=("ffn_up",), down=("ffn_down",), emb=EMB), EMB),
    "phi3-untied": (0, lambda: phi3_test.build(rng(), shape=(256, 512, 2, 4, 2, 64), rot=None, orig=None, factors=False,
                                               attn_factor=False, untied=True), dict(head=HEAD), EMB + HEAD),
    "mamba": (0, granite, dict(ATTN, **FFN, **SSM, emb=EMB), EMB),
    "mamba-untied": (0, lambda: granite(untied=True), dict(head=HEAD), EMB + HEAD),
    "nemotron": (0, nemotron, dict(ATTN, **SSM, gu=("ffn_up",), down=("ffn_down",), head=HEAD), EMB + HEAD),
    "nemotron-moe": (0, lambda: nemotron(moe=True, F=256, Fsh=256),
                     {"exps-gu": ("ffn_up_exps",), "exps-down": ("ffn_down_exps",), "shexp-gu": ("ffn_up_shexp",),
                      "shexp-down": ("ffn_down_shexp",), "v": ("attn_v",)}, EMB + HEAD + ("ffn_up_exps", "ffn_down_exps")),
    "gemma4": (0, gemma, dict(ATTN, gate=("ffn_gate",), up=("ffn_up",), down=("ffn_down",), emb=EMB), EMB),
    "gemma4-ple": (0, lambda: gemma(pattern=(1, 0, 1, 1, 0, 1, 1, 0), kvs=1, hidden=[512] * 5 + [1024] * 3, ple=64, shared=3,
                                    no_v_global=False),
                   dict(ATTN, down=("ffn_down",), ple=("per_layer_token_embd",)), EMB + ("per_layer_token_embd",)),
    "gemma4-moe": (0, lambda: gemma(hidden=256, moe=(8, 2, 256)),
                   dict({"exps-gu": ("ffn_gate_up_exps",), "exps-down": ("ffn_down_exps",)}, v=("attn_v",), down=("ffn_down",)),
                   EMB + ("ffn_down_exps",)),
    "muse": (0, lambda: muse_test.build(rng(), muse_test.vocabulary(rng()), dim=256, hidden=512, heads=8, layers=4),
             dict(ATTN, agate=("attn_gate",), up=("ffn_up",), down=("ffn_down",), emb=EMB, head=HEAD), ()),
    "gpt-oss": (0, lambda: gptoss_test.build(rng(), dim=256, ffn=256), dict(ATTN, emb=EMB, head=HEAD), EMB + HEAD + QKV + ("attn_output",)),
    "inkling": (0, inkling, dict(ATTN, agate=("attn_gate",), rel=("attn_rel",), emb=EMB, head=HEAD,
                                 **{"exps-gu": ("ffn_gate_up_exps",), "exps-down": ("ffn_down_exps",)}), ("ffn_down_exps",)),
    "qwen35": (1, lambda: G.build35(rng(), template("qwen35"), shape=(256, 512, 4, 2, 1, 128), rot=32),
               dict(ATTN, **FFN, **GATED, emb=EMB, ab=("ssm_alpha", "ssm_beta")), EMB + ("ssm_alpha", "ssm_beta")),
    "qwen35moe": (1, moe, dict(v=("attn_v",), head=HEAD, **EXPS, **SHEXP, **{"dn-out": ("ssm_out",)}),
                  EMB + HEAD + ("ssm_alpha", "ssm_beta")),
    "qwen3moe": (1, lambda: moe("qwen3", q3m=True), dict(ATTN, head=HEAD, **EXPS), EMB + HEAD),
    "qwen3next": (1, lambda: moe("qwen3next", nxt=True), dict({"exps-down": ("ffn_down_exps",), "dn-out": ("ssm_out",)}, v=("attn_v",)),
                  EMB + HEAD + ("ssm_ba",)),
    "qwen4": (1, qwen4, dict(v=("attn_v",), o=("attn_output",), head=HEAD, **{"exps-down": ("ffn_down_exps",)}), None),
}
# where generating reads the file's Q6_K rows (docs/EXACT.md, "Which Q6_K matrices keep the file's rows")
KEPT = {
    "dense": {"v", "qkv", "o", "gu", "down", "emb"},
    "dense-untied": {"head"},                       # (the embedding is no LM head there)
    "phi3": {"emb"},
    "phi3-untied": {"head"},
    "mamba": {"v", "qkv", "o", "gu", "down", "emb"},    # (not the Mamba-2 mixer's ssm_in, ssm_out)
    "mamba-untied": {"head"},
    "nemotron": {"v", "qkv", "o", "gu", "down", "head"},
    "nemotron-moe": {"shexp-gu", "shexp-down", "v"},
    "gemma4": {"v", "down", "emb"},                 # (v: the sliding-window layers')
    "gemma4-ple": {"v", "down"},
    "gemma4-moe": {"v", "down"},
    "muse": {"down", "head"},
    "qwen35": {"ab"},                               # (kept as floats of the file's values, prompts too)
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", action="append", required=True)
    ap.add_argument("--bin35", action="append", default=[])
    ap.add_argument("--only", action="append")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    bins = [(b.split("=", 1)[0], shlex.split(b.split("=", 1)[1])) for b in a.bin]
    bins35 = [(b.split("=", 1)[0], shlex.split(b.split("=", 1)[1])) for b in a.bin35] or bins
    prompt = [40 + 7 * i for i in range(9)]
    fails, kept = 0, {}
    with tempfile.TemporaryDirectory(prefix="exact-steps-") as tmp:
        path = os.path.join(tmp, "m.gguf")

        def run(cmd, blob, extra=()):
            with open(path, "wb") as f:
                f.write(blob)
            got = steps(cmd, path, prompt, a.n, ["--exact", "-c", "256", "-t", "2", *extra])
            if not isinstance(got, str) and len(got) < 2:
                return "stopped after %d tokens" % len(got)
            return got
        for p, (q35, build, roles, q8) in PATHS.items():
            if a.only and not any(o.split("/")[0] == p for o in a.only):
                continue
            blob, extra = build(), []
            if isinstance(blob, tuple):
                blob, ple = blob
                extra = ["--ple", os.path.join(tmp, "ple.gguf")]
                with open(extra[1], "wb") as f:
                    f.write(ple)
            head, tens = parse(blob)
            mats = {kind(x[0]) for x in tens if len(x[1]) > 1 and x[2] in (Q8, Q4K)}
            base = {} if q8 is None else {k: Q4K for k in mats if k not in q8 and all(x[1][0] % 256 == 0 for x in tens if kind(x[0]) == k)}
            for r, kinds in roles.items():
                if a.only and p not in a.only and p + "/" + r not in a.only:
                    continue
                if set(kinds) - {kind(x[0]) for x in tens}:
                    raise SystemExit("%s/%s: no such tensors" % (p, r))
                t6 = retype(tens, dict(base, **{k: Q6K for k in kinds}), 9)
                blob = emit(head, t6)
                got = {n: run(cmd, blob, extra) for n, cmd in (bins35 if q35 else bins)}
                bad = [n + ": " + g for n, g in got.items() if isinstance(g, str)]
                first = next(iter(got.values()))
                if not bad and any(g != first for g in got.values()):
                    at = {n: next((i for i, (x, y) in enumerate(zip(g, first)) if x != y), len(first)) for n, g in got.items() if g != first}
                    bad = ["%s differs from %s at step %s" % (n, next(iter(got)), i) for n, i in at.items()]
                if not bad:
                    n0, cmd = (bins35 if q35 else bins)[0]
                    wide = run(cmd, emit(head, widened(t6)), extra)
                    if isinstance(wide, str):
                        bad = [n0 + ", widened: " + wide]
                    else:
                        reads = wide[1:] != first[1:]
                        if reads:
                            kept.setdefault(p, set()).add(r)
                        want = r in KEPT.get(p, ())
                        if reads != want and not a.show:
                            bad = ["generating reads %s rows, not %s" % (("the file's", "the widened") if reads else ("the widened", "the file's"))]
                print("%s %-14s %-10s %s" % ("FAIL" if bad else "ok  ", p, r, "; ".join(bad) or
                                            "%s; %s rows; file %s steps %s" % (
                                                ", ".join(got), "the file's" if reads else "the widened", *(
                                                    hashlib.sha256(x).hexdigest()[:8] for x in (blob, b"".join(first))))), flush=True)
                fails += bool(bad)
    if a.show:
        for p, r in kept.items():
            print('    "%s": {%s},' % (p, ", ".join('"%s"' % x for x in PATHS[p][2] if x in r)))
    print("exact steps: %s" % ("%d failed" % fails if fails else "as defined, and the same bytes"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
