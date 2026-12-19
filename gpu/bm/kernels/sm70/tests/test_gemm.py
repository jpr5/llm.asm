#!/usr/bin/env python3
"""test_gemm.py OPS_PACK_O KERNELS_SM70_O -- the sm70 pack's Q4_K prompt GEMM
(kernels/sm70/gemm_q4k.inc, k_g70_gemm_q4k: 64 x 128 tiles) against upstream's
(k_gemm_q4_k_hmma_sm86 of kernels_sm70.o: 64 x 64) on the SASS emulator
(XEMU_ARCH=sm70): random Q4_K rows in the Volta layout, random FP16 X, a
token count that ends inside a tile, store and add forms, an ldY wider than
M. Y must be upstream's bytes, and near a float64 reference. The pack's
kernel runs under xemu's audit. Objects: build/gpu/ops_sm70/ops_pack.o and
build/gpu/ops_sm70-src/00-engine/kernels/sm70/dense/build/kernels_sm70.o
(scripts/gpu/ops_sm70.sh). Needs python3 with numpy."""
import os
import struct
import sys

os.environ.setdefault("XEMU_ARCH", "sm70")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "..", "scripts", "gpu", "xemu"))
import numpy as np  # noqa: E402

import elfimg  # noqa: E402
import xemu  # noqa: E402


def q4k_rows(rng, m, k):
    """-> (device rows [m, k / 256 * 160] uint8, the weights [m, k] float64)"""
    nb = k // 256
    dev = np.zeros((m, nb * 160), np.uint8)
    w = np.zeros((m, k))
    for r in range(m):
        nib = rng.integers(0, 256, (nb, 4, 32), dtype=np.uint8)     # per 64-k chunk: 32 bytes
        d = rng.uniform(0.001, 0.02, (nb,)).astype(np.float16)
        dm = rng.uniform(0.0, 0.01, (nb,)).astype(np.float16)
        sc = rng.integers(0, 64, (nb, 8), dtype=np.uint8)
        mn = rng.integers(0, 64, (nb, 8), dtype=np.uint8)
        dev[r, :nb * 128] = nib.reshape(-1)
        for b in range(nb):
            for c in range(4):
                g = struct.pack("<ee4B", d[b], dm[b], sc[b, 2 * c], sc[b, 2 * c + 1], mn[b, 2 * c], mn[b, 2 * c + 1])
                o = nb * 128 + b * 32 + c * 8
                dev[r, o:o + 8] = np.frombuffer(g, np.uint8)
                for half in range(2):
                    q = (nib[b, c] >> (4 * half)) & 15
                    s = 2 * c + half
                    o = b * 256 + c * 64 + half * 32
                    w[r, o:o + 32] = float(d[b]) * sc[b, s] * q - float(dm[b]) * mn[b, s]
    return dev, w


def run(kern, name, gx, smem, m, k, b, ldy, add, wdev, x, y0, audit):
    mem = xemu.Memory()
    wva, xva = mem.put(wdev), mem.put(x)
    yva = mem.put(y0)
    st = np.zeros(16, np.uint32)
    st[4] = b
    sva = mem.put(st)
    p = xemu.Params()
    p.q(0x160, yva).q(0x168, wva).q(0x170, xva).q(0x178, sva)
    p.d(0x180, m).d(0x184, k).d(0x188, wdev.shape[1]).d(0x18c, add).d(0x190, ldy).d(0x194, 1)
    kern.launch(name, (gx, m // 64, 1), 128, p.bytes(), mem, shmem=smem, audit=audit)
    return mem.get(yva, np.float32, y0.size).reshape(y0.shape)


def main():
    pack = xemu.Kernels(*elfimg.load(sys.argv[1]))
    up = xemu.Kernels(*elfimg.load(sys.argv[2]))
    rng = np.random.default_rng(70)
    ok = True
    for m, k, b, ldy, add in ((128, 512, 200, 0, 0), (64, 256, 77, 192, 1)):
        wdev, w = q4k_rows(rng, m, k)
        x = rng.uniform(-1, 1, (b, k)).astype(np.float16)
        yw = ldy or m
        y0 = rng.uniform(-1, 1, (b, yw)).astype(np.float32) if add else np.zeros((b, yw), np.float32)
        y_up = run(up, "k_gemm_q4_k_hmma_sm86", (b + 63) // 64, 0x4000, m, k, b, ldy, add, wdev, x, y0, False)
        y_new = run(pack, "k_g70_gemm_q4k", (b + 127) // 128, 0x6000, m, k, b, ldy, add, wdev, x, y0, True)
        ref = np.einsum("bk,mk->bm", x.astype(np.float64), w) + (y0[:, :m] if add else 0)
        same = y_up.tobytes() == y_new.tobytes()
        err = np.abs(y_new[:, :m] - ref).max() / np.abs(ref).max()
        good = same and err < 1e-2
        ok &= good
        print("%s M %d K %d B %d ldY %d add %d: %s upstream's bytes, max |err| %.1e of the largest"
              % ("PASS" if good else "FAIL", m, k, b, ldy, add, "the same as" if same else "NOT", err))
    for h in sorted(xemu.HAZARDS.values()):     # XEMU_COLLECT=1: every hazard
        print("hazard:", h)
        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
