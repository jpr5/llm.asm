#!/usr/bin/env python3
"""test_iq4xs.py -- the IQ4_XS expert gates and ups of the sm86 pack (Qwen4's
UD-IQ4_XS files) on the SASS emulator, without a GPU, against NumPy.

The kernels are upstream's qwen35-moe ones as scripts/gpu/ops.sh links them,
launched as gpu/bm/kernels/sm86/moe_args.inc launches them:
  q_mg_small  k_moe_gate_up_swiglu_iq4xs: a row's experts, one row at a time
  q_mg_grp    k_moe_bucket_p1_cnt, _p2_scan, _p3_scatter, then
              k_moe_grouped_iq4xs_hmma: a chunk's rows grouped by expert
Each output row is silu(gate x) * (up x) of the row's expert. The first is
FP32 (1e-5 of the row's largest value); the second multiplies FP16 weights and
inputs (1e-2).

Needs nasm, make, python3 with numpy. Exit status 1 when a case fails."""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "gpu", "xemu"))
import elfimg  # noqa: E402
import xemu  # noqa: E402

E, USED, M, K, B = 4, 2, 256, 256, 16
STRIDE = K // 256 * 136
KVALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)


def weights(rng):
    """random IQ4_XS rows [E, M, K] -> (file bytes, values)"""
    d = (rng.uniform(0.5, 1.5, (E * M, 1)) / (32 * 127 * 16)).astype(np.float16)
    rest = rng.integers(0, 256, (E * M, 134), dtype=np.uint8)
    raw = np.concatenate([d.view(np.uint8).reshape(-1, 2), rest], axis=1)
    hi = raw[:, 2].astype(np.int32) | raw[:, 3].astype(np.int32) << 8
    lo = raw[:, 4:8].copy().view("<u4").reshape(-1).astype(np.int64)
    out = np.empty((E * M, K), np.float32)
    for s in range(8):                  # sub-blocks of 32: a 6-bit scale, 16 bytes of codes
        ls = (lo >> 4 * s & 15) | (hi >> 2 * s & 3) << 4
        q = raw[:, 8 + 16 * s:24 + 16 * s]
        codes = np.concatenate([q & 15, q >> 4], axis=1)
        out[:, 32 * s:32 * s + 32] = (d.astype(np.float32)[:, 0] * (ls - 32))[:, None] * KVALUES[codes]
    return raw.tobytes(), out.reshape(E, M, K)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        sm86 = os.path.join(tmp, "00-engine", "kernels", "sm86")
        shutil.copytree(os.path.join(ROOT, "00-engine", "kernels", "sm86"), sm86, ignore=shutil.ignore_patterns("build"))
        q35 = os.path.join(sm86, "qwen35-moe")
        subprocess.run(["make", "-s", "-C", q35, "build/kernels.o"], check=True)
        code, syms = elfimg.load(os.path.join(q35, "build", "kernels.o"))
    k = xemu.Kernels(code, syms)
    rng = np.random.default_rng(7)
    gb, gate = weights(rng)
    ub, up = weights(rng)
    x = rng.standard_normal((B, K)).astype(np.float32)
    ids = np.stack([rng.permutation(E)[:USED] for _ in range(B)]).astype(np.uint32)
    prob = rng.uniform(0.1, 1, (B, USED)).astype(np.float32)

    def want(b, e):
        g = gate[e] @ x[b]
        return g / (1 + np.exp(-g)) * (up[e] @ x[b])
    mem = xemu.Memory()
    va = {n: mem.put(a) for n, a in dict(gate=np.frombuffer(gb, np.uint8), up=np.frombuffer(ub, np.uint8), x=x, ids=ids,
                                         prob=prob).items()}
    ok = True

    def check(name, got, exp, tol):
        nonlocal ok
        d = float((np.abs(got - exp).max(axis=-1) / np.abs(exp).max(axis=-1)).max())
        good = np.isfinite(got).all() and d <= tol
        ok &= bool(good)
        print("%s %-28s %d rows of %d, largest difference %.1e of a row's largest value" %
              ("PASS" if good else "FAIL", name, len(exp), M, d), flush=True)

    # the few-row kernel: grid (M / 4, USED, rows)
    n = 2
    y = mem.zeros(n * USED * M * 4)
    p = xemu.Params()
    for off, v in ((0x160, va["gate"]), (0x168, va["up"]), (0x170, va["x"]), (0x178, y), (0x180, va["ids"])):
        p.q(off, v)
    for off, v in ((0x188, M), (0x18c, K), (0x190, STRIDE), (0x194, USED)):
        p.d(off, v)
    k.launch("k_moe_gate_up_swiglu_iq4xs", (M // 4, USED, n), 128, p.bytes(), mem, shmem=0x400, regs=64, audit=False)
    check("k_moe_gate_up_swiglu_iq4xs", mem.get(y, np.float32, n * USED * M).reshape(-1, M),
          np.array([want(b, e) for b in range(n) for e in ids[b]]), 1e-5)

    # the chunk: counts, offsets, the slots sorted by expert, the grouped GEMM
    slots = B * USED
    cnt, off, tok, slot, prob2 = (mem.zeros(4 * v) for v in (1024, 1024, slots, slots, slots))
    y = mem.zeros(slots * M * 4)
    k.launch("k_moe_bucket_p1_cnt", ((E + 3) // 4, 1, 1), 128,
             xemu.Params().q(0x160, va["ids"]).q(0x168, cnt).d(0x170, slots).d(0x174, E).bytes(), mem, audit=False)
    k.launch("k_moe_bucket_p2_scan", (1, 1, 1), 256, xemu.Params().q(0x160, cnt).q(0x168, off).d(0x170, E).bytes(), mem,
             shmem=2048, audit=False)
    p = xemu.Params()
    for o, v in enumerate((va["ids"], va["prob"], cnt, off, tok, slot, prob2)):
        p.q(0x160 + 8 * o, v)
    p.d(0x198, slots).d(0x19c, E).d(0x1a0, USED).d(0x1a4, -(-(1 << 32) // USED))
    k.launch("k_moe_bucket_p3_scatter", ((E + 3) // 4, 1, 1), 128, p.bytes(), mem, audit=False)
    order = mem.get(slot, np.uint32, slots)
    if sorted(order) != list(range(slots)):
        print("FAIL k_moe_bucket_p3_scatter: the slots %s" % order)
        return 1
    p = xemu.Params()
    for o, v in enumerate((y, va["gate"], va["x"], va["up"], cnt, off, tok)):
        p.q(0x160 + 8 * o, v)
    p.d(0x198, M).d(0x19c, K).d(0x1a0, STRIDE)
    k.launch("k_moe_grouped_iq4xs_hmma", (M // 64, slots // 64 + E, 1), 256, p.bytes(), mem, shmem=0x8000, regs=128, audit=False)
    check("k_moe_grouped_iq4xs_hmma", mem.get(y, np.float32, slots * M).reshape(-1, M),
          np.array([want(s // USED, ids[s // USED, s % USED]) for s in order]), 1e-2)
    print("%s test_iq4xs" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
