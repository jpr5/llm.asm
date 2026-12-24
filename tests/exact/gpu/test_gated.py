#!/usr/bin/env python3
"""test_gated.py -- fast mode's gated attention for heads of 256 and 128
(upstream's Qwen3.5 kernels as scripts/gpu/ops.sh builds them, with
kv_group.py's KV head) on the emulator, for groups of 1 to 8 query heads a KV
head, 6 (Qwen3.8-27B) and 7 among them, against a binary64 reference within
FP16's error; nothing written past the chunk's rows.  Run ops.sh first."""
import os
import sys

import numpy as np

import xtest
import xemu
import elfimg

F = np.float32
OBJ = os.path.join(xtest.ROOT, "build/gpu/ops-src/00-engine/kernels/sm86/qwen35-moe/build/kernels.o")


def attend(q, k, v, g):
    s = k.astype(np.float64) @ q.astype(np.float64) / np.sqrt(len(q))
    p = np.exp(s - s.max())
    return (p / p.sum()) @ v.astype(np.float64) / (1 + np.exp(-g.astype(np.float64)))


def close(name, got, want, tol):
    err = float(np.max(np.abs(got - want)) / np.sqrt(np.mean(want ** 2))) if np.isfinite(got).all() else float("inf")
    print("%s %-60s max |d| / rms %.2e (%d values)" % ("PASS" if err < tol else "FAIL", name, err, want.size))
    return err < tol


def run(k, rng, kind, hd, nkv, group, start, B):
    """one launch as the argument writers make it (qwen35_args.inc: q_flash, q_attn_pf, q_attn_vec, q_stripes)"""
    nh, seq = nkv * group, start + B + 5
    q, qg = rng.standard_normal((B, nh, hd)).astype(F), rng.standard_normal((B, nh, 2, hd)).astype(F)
    kc, vc = (rng.standard_normal((seq, nkv, hd)).astype(np.float16) for _ in range(2))
    kc[start + B:], vc[start + B:] = np.nan, np.nan
    mem = xemu.Memory()
    st = np.zeros(16, np.uint32)
    st[1], st[2] = start, B
    O = mem.zeros((B + 1) * nh * hd * 4, 0xA5)
    p = (xemu.Params().q(0x160, mem.put(q)).q(0x168, mem.put(kc)).q(0x170, mem.put(vc)).q(0x178, mem.put(qg)).q(0x180, O)
         .q(0x188, mem.put(st)).d(0x190, nh).d(0x194, nkv).d(0x198, (65536 + group - 1) // group).f(0x19c, float(hd ** -0.5)))
    if kind == "flash":
        p.d(0x1a0, B).d(0x1a4, nh * hd).d(0x1a8, nkv * hd).d(0x1ac, start)
        k.launch("k_flash256_half", (nh, (B + 15) // 16, 4), 32, p.bytes(), mem, shmem=2048)
    elif kind == "prefill":
        p.d(0x1a0, B)
        k.launch("k_attn_gate_256_prefill_half", (nh, (B + 15) // 16, 1), 128, p.bytes(), mem, shmem=0x400)
    elif kind == "stripes":
        p.q(0x1a0, mem.zeros(nh * B * 32 * (hd + 8) * 4, 0xA5))
        k.launch("k_attn_gate_256_stripes", (nh, B, 8), 128, p.bytes(), mem, shmem=0x400)
        k.launch("k_attn_merge_stripes", (nh, B, 1), 256, p.bytes(), mem, shmem=0x400)
    else:
        k.launch("k_attn_gate_%d_half" % hd, (nh, B, 1), 128, p.bytes(), mem, shmem=0x1400)
    want = np.array([[attend(q[b, h], kc[:start + b + 1, h // group], vc[:start + b + 1, h // group], qg[b, h, 1])
                      for h in range(nh)] for b in range(B)])
    tag = "%s hd=%d nkv=%d group=%d start=%d B=%d" % (kind, hd, nkv, group, start, B)
    ok = close(tag, mem.get(O, F, want.size).reshape(want.shape), want, 1e-2)
    if (mem.get(O + want.size * 4, np.uint8, nh * hd * 4) != 0xA5).any():
        print("FAIL %s: a row past the chunk written" % tag)
        ok = False
    return ok


CASES = [("flash", 256, 2, 6, 16, 16), ("flash", 256, 1, 4, 0, 32), ("flash", 256, 3, 7, 0, 16),
         ("prefill", 256, 2, 6, 7, 18), ("prefill", 256, 1, 8, 0, 17), ("vec", 256, 4, 6, 9, 3), ("vec", 256, 2, 1, 0, 1),
         ("vec", 256, 2, 5, 40, 1), ("vec", 128, 2, 6, 21, 2), ("stripes", 256, 2, 6, 515, 1), ("stripes", 256, 1, 4, 512, 2)]


def main():
    data, syms = elfimg.load(OBJ)
    k = xemu.Kernels(data, syms)
    ok = all([run(k, np.random.default_rng(100 + i), *c) for i, c in enumerate(CASES)])
    print("gated: %s" % ("ok" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
