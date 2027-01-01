#!/usr/bin/env python3
"""retype.py IN.gguf OUT.gguf REGEX=TYPE ... [--seed N]: the same small model with other tensor types.  Each tensor whose whole
name matches a REGEX gets random blocks of that TYPE (scripts/gguf_to_asmbin.py's names) in the size of its weights before;
everything else, the metadata too, stays byte for byte.  Prints what changed.  For scripts/gpu/test_formats.sh."""
import argparse
import os
import re
import struct
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "aarch64", "tests")]
import gguf_quant_test as Q  # noqa: E402
import gguf_to_asmbin as G  # noqa: E402

NUMBER = {n: t for t, n in G.TYPE_NAMES.items()}


def decoded(raw, t, M, K):
    """float32 weights, or None where the size of the old ones isn't known"""
    if t == G.T_F32:
        return raw.view("<f4").reshape(M, K)
    if t in G.ROWS and t not in (G.T_Q6_K, G.T_Q3_K, G.T_Q4_K):
        return G.dequant(G.ROWS[t](raw.reshape(M, -1, G.BLOCK[t][0])), 0, K)
    if t in (G.T_Q6_K, G.T_Q3_K):
        v, d = (G.q6k_ints if t == G.T_Q6_K else G.q3k_ints)(raw.reshape(M, -1, G.BLOCK[t][0]))
        return d.astype("<u2").view("<f2").astype(np.float32).repeat(256, axis=1) * v.astype(np.float32)
    return G.float_rows(raw.reshape(M, -1), t)


def random_rows(rng, t, M, K, size):
    """M rows of K weights of type t, about `size` large"""
    if t in (G.T_F32, G.T_F16, G.T_BF16):
        w = (rng.standard_normal((M, K)) * size).astype(np.float32)
        if t == G.T_BF16:                       # (numbers that F16 holds too, as those of a real file are nearly always)
            w = np.round(w * 16384) / np.float32(16384)
            return (w.view(np.uint32) >> 16).astype("<u2").tobytes()
        return w.astype("<f4" if t == G.T_F32 else "<f2").tobytes()
    b, n = G.BLOCK[t]
    x = rng.integers(0, 256, (M, K // n, b), dtype=np.uint8)
    unit = {G.T_Q8_0: 74, G.T_Q4_0: 4.6, G.T_Q5_0: 9.2, G.T_IQ4_NL: 63, G.T_IQ4_XS: 63 * 18, G.T_Q6_K: 18.5 * 74, G.T_Q3_K: 2.3 * 18, G.T_IQ3_S: 7 * 16,
            G.T_Q4_1: 1, G.T_Q5_1: 1, G.T_Q4_K: 1, G.T_Q5_K: 1, G.T_Q2_K: 1}.get(t)
    if t in (G.T_Q4_1, G.T_Q5_1):               # d q + m with m = -d (the middle)
        top = 15 if t == G.T_Q4_1 else 31
        d = np.full((M, K // n), size / (top / 3.46), np.float32) * rng.uniform(0.5, 1.5, (M, K // n)).astype(np.float32)
        x[:, :, 0:2] = d.astype("<f2").view(np.uint8).reshape(M, K // n, 2)
        x[:, :, 2:4] = (-d * top / 2).astype("<f2").view(np.uint8).reshape(M, K // n, 2)
        return x.tobytes()
    if t in (G.T_Q4_K, G.T_Q5_K, G.T_Q2_K):     # d s q - dm m, s and m of the same size: about the middle where dm = d top / 2
        top, at, s = {G.T_Q4_K: (15, 0, 36), G.T_Q5_K: (31, 0, 36), G.T_Q2_K: (3, 80, 8)}[t]
        d = (size / (s * top / 2.5) * rng.uniform(0.5, 1.5, (M, K // n))).astype(np.float32)
        x[:, :, at:at + 2] = d.astype("<f2").view(np.uint8).reshape(M, K // n, 2)
        x[:, :, at + 2:at + 4] = (d * top / 2).astype("<f2").view(np.uint8).reshape(M, K // n, 2)
        return x.tobytes()
    if t in (G.T_MXFP4, G.T_NVFP4, G.T_IQ1_M) or unit is None:      # (the loaders' test has them; their size is what it is)
        rows, k = Q.ROWS, Q.K
        if K > k:
            sys.exit("retype: rows of %d weights as %s: longer than gguf_quant_test's" % (K, G.TYPE_NAMES[t]))
        out = np.concatenate([Q.blocks(rng, t)[:, :K // n * b] for _ in range(M // rows + 1)])[:M]
        return out.tobytes()
    d = (size / unit * rng.uniform(0.5, 1.5, (M, K // n))).astype("<f2")
    at = {G.T_Q6_K: 208, G.T_Q3_K: 108}.get(t, 0)
    x[:, :, at:at + 2] = d.view(np.uint8).reshape(M, K // n, 2)
    if t == G.T_Q8_0:                           # (a code of -128 is none that a converter writes)
        c = x[:, :, 2:]
        c[c == 128] = 129
    return x.tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("rules", nargs="+")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rules = [(re.compile(r.rsplit("=", 1)[0]), NUMBER[r.rsplit("=", 1)[1].upper()]) for r in a.rules]
    used, rng = set(), np.random.default_rng(a.seed)
    g = G.GGUF(a.src)
    align = g.kv.get("general.alignment", 32)
    infos = sum(8 + len(n.encode()) + 4 + 8 * len(d) + 12 for n, (d, _, _) in g.tensors.items())
    first = g.p - infos                         # the tensor list begins here
    head, body, off = bytearray(g.m[:first]), [], 0
    for name, (dims, t, at) in g.tensors.items():
        K, M = dims[0], int(np.prod(dims[1:], dtype=np.int64)) if len(dims) > 1 else 1
        b, n = G.BLOCK[t]
        raw = g.raw(name, M * K // n * b)
        new = next((i for i, (r, _) in enumerate(rules) if r.fullmatch(name)), None)
        if new is not None:
            used.add(new)
            size = float(np.sqrt(np.mean(np.square(decoded(raw, t, M, K), dtype=np.float64))))
            was, t = t, rules[new][1]
            if K % G.BLOCK[t][1]:
                sys.exit("retype: %s: rows of %d weights aren't whole blocks of %s" % (name, K, G.TYPE_NAMES[t]))
            raw = random_rows(rng, t, M, K, size)
            print("%s %s -> %s" % (name, G.TYPE_NAMES[was], G.TYPE_NAMES[t]))
        raw = bytes(raw)
        head += struct.pack("<Q", len(name.encode())) + name.encode() + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims) + struct.pack("<IQ", t, off)
        raw += bytes(-len(raw) % align)
        body.append(raw)
        off += len(raw)
    if len(used) != len(rules):
        sys.exit("retype: no tensor for " + ", ".join(a.rules[i] for i in range(len(rules)) if i not in used))
    head += bytes(-len(head) % align)
    with open(a.dst, "wb") as f:
        f.write(head)
        f.writelines(body)


if __name__ == "__main__":
    main()
