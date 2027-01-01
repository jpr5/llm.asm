#!/usr/bin/env python3
"""test_gemv120.py -- fast mode's GEMVs for Blackwell (gpu/bm/kernels/sm86/gemv120.inc) on the emulator, with a Blackwell
build's barriers, waits and stalls, under the scoreboard and latency audit: Q4_K in the pack's rows (nibbles, groups, headers) and the
file's (blocks of 144 bytes) and Nemotron's Q5_0 rows against binary64's sums, rows shared out evenly and not, Y = and Y +=, and nothing read
or written beyond the rows.

  test_gemv120.py      (needs nasm, python3 with numpy)
Exit status 1 on any hazard or difference."""
import os
import sys

os.environ["XEMU_SCHED"] = "sm120"
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_kq128 as T  # noqa: E402
import xemu  # noqa: E402

SRC = os.path.join(T.ROOT, "gpu", "bm", "kernels", "sm86", "gemv120.inc")


def main():
    code, syms = xemu.assemble(xemu.sm120() + '%include "exact_ext.inc"\n%include "gemv120.inc"\n', [("F32_ZERO", "0")])
    k = xemu.Kernels(code, syms, T.MACROS + [SRC])
    ok = True
    try:
        for name in [s for s in syms if s.startswith("k_fg_q4k") and "." not in s]:
            for M, K, per, add, seed in ((9, 2560, 2, 0, 1), (8, 256, 1, 1, 2), (13, 1024, 3, 0, 3), (5, 3072, 2, 1, 4), (4, 12544, 1, 0, 5), (3, 1792, 4, 0, 6), (16, 512, 4, 1, 7)):
                rng, mem, nb = np.random.default_rng(seed), xemu.Memory(), K // 256
                p, b, _ = T.rows_q4kg(M, K, rng)
                blk = b.reshape(M, nb, 144)
                pack = np.concatenate([p[:, :K // 2 + K // 8], blk[:, :, :16].reshape(M, -1)], 1)
                x = rng.integers(-127, 128, K).astype(np.int8)
                ds = rng.random((K // 32, 2)).astype(np.float32) * 0.01
                ds[:, 1] -= 0.005
                # x's words: the first and the second 32 of a group of 64 in turn
                xq = x if name.endswith("p") else x.reshape(-1, 2, 8, 4).transpose(0, 2, 1, 3).reshape(-1)
                # binary64
                n = blk[:, :, 16:].reshape(M, nb, 4, 32)
                q = np.stack([n & 15, n >> 4], 3).reshape(M, K // 32, 32).astype(np.int64)
                h = blk[:, :, :16]
                d = h[:, :, 0:2].copy().view(np.float16).astype(np.float64)
                dm = h[:, :, 2:4].copy().view(np.float16).astype(np.float64)
                sc = np.concatenate([h[:, :, 4:8] & 63, h[:, :, 12:16] & 15 | h[:, :, 4:8] >> 6 << 4], 2).astype(np.float64)
                mn = np.concatenate([h[:, :, 8:12] & 63, h[:, :, 12:16] >> 4 | h[:, :, 8:12] >> 6 << 4], 2).astype(np.float64)
                t = np.einsum("mbi,bi->mb", q, x.reshape(-1, 32).astype(np.int64))
                y0 = rng.random(M).astype(np.float32)
                want = (t * (d * sc).reshape(M, -1) * ds[:, 0]).sum(1) - 8 * ((dm * mn).reshape(M, -1) * ds[:, 1]).sum(1) + add * y0
                for what, w, first, step, nib, nstep in (("pack", pack, K // 2 + K // 8, 16, 0, 128), ("file", b, 0, 144, 16, 144)):
                    W, Y = mem.put(w), mem.put(np.concatenate([y0, np.full(64, 7, np.float32)]))
                    prm = (xemu.Params().q(0x160, Y).q(0x168, W).q(0x170, mem.put(xq)).d(0x178, M).d(0x17c, K).d(0x180, w.shape[1]).d(0x184, add)
                           .q(0x188, mem.put(ds)).d(0x190, per).d(0x194, first).d(0x198, step).d(0x19c, nib).d(0x1a0, nstep))
                    k.launch(name, ((M + 4 * per - 1) // (4 * per), 1, 1), 128, prm.bytes(), mem, shmem=0x400)
                    y = mem.get(Y, np.float32, M + 64)
                    ok &= T.report("%s %s M=%d K=%d, %d a warp%s" % (name, what, M, K, per, ", +=" * add), y[:M], want, exact=False)
                    ok &= bool((y[M:] == 7).all())
        for M, K, per, add, seed in ((9, 3136, 2, 0, 1), (8, 256, 1, 1, 2), (13, 1024, 3, 0, 3), (5, 3104, 2, 1, 4), (3, 992, 4, 0, 5), (4, 5120, 1, 0, 6), (16, 1056, 4, 1, 7), (9, 1024, 3, 1, 8)):
            rng, mem, nb = np.random.default_rng(seed), xemu.Memory(), K // 32
            q, sc = rng.integers(-16, 16, (M, nb, 32)), (rng.random((M, nb)) * 0.01).astype(np.float16)
            stride = (22 * nb + 63) // 64 * 64
            w = np.zeros((M, stride), np.uint8)
            for c in range(0, nb, 32):
                n, at = min(32, nb - c), 22 * c
                b = q[:, c:c + n] & 31
                w[:, at:at + 16 * n] = (b[:, :, :16] & 15 | (b[:, :, 16:] & 15) << 4).reshape(M, -1)
                sign = sum(((b[:, :, 4 * j + i] >> 4).astype(np.uint32) << (8 * i + j)) for j in range(8) for i in range(4))
                w[:, at + 16 * n:at + 20 * n] = np.ascontiguousarray(sign.astype(np.uint32)).view(np.uint8).reshape(M, -1)
                w[:, at + 20 * n:at + 22 * n] = np.ascontiguousarray(sc[:, c:c + n]).view(np.uint8).reshape(M, -1)
            x, ldb = rng.integers(-127, 128, K).astype(np.int8), 32
            xs = np.full((nb, ldb), np.nan, np.float32)
            xs[:, 0] = rng.random(nb) * 0.01
            y0 = rng.random(M).astype(np.float32)
            want = (np.einsum("mbi,bi->mb", q, x.reshape(nb, 32).astype(np.int64)) * sc.astype(np.float64) * xs[:, 0]).sum(1) + add * y0
            Y = mem.put(np.concatenate([y0, np.full(64, 7, np.float32)]))
            prm = (xemu.Params().q(0x160, Y).q(0x168, mem.put(w)).q(0x170, mem.put(x)).q(0x178, mem.put(xs)).d(0x188, M).d(0x18c, K).d(0x190, stride)
                   .d(0x194, add).d(0x198, ldb).d(0x1bc, per))
            k.launch("k_fg_q50", ((M + 4 * per - 1) // (4 * per), 1, 1), 128, prm.bytes(), mem, shmem=0x400)
            y = mem.get(Y, np.float32, M + 64)
            ok &= T.report("k_fg_q50 M=%d K=%d, %d a warp%s" % (M, K, per, ", +=" * add), y[:M], want, exact=False)
            ok &= bool((y[M:] == 7).all())
        for K, seed in ((2560, 1), (256, 2), (9216, 3)):        # the rows with what they are made from; the sum beside a block's codes is the codes'
            rng, mem = np.random.default_rng(seed), xemu.Memory()
            x, w, eps = (rng.standard_normal(K) * 3).astype(np.float32), (rng.random(K) + 0.5).astype(np.float32), np.float32(1e-6)
            g = x.astype(np.float64)
            for name, y in (("k_fg_norm", g * w / np.sqrt((g ** 2).mean() + eps)), ("k_fg_swiglu", g / (1 + np.exp(-g)) * w)):
                O, Q, S = mem.zeros(4 * K + 64, 0xA5), mem.zeros(K + 64, 0xA5), mem.zeros(K // 4 + 64, 0xA5)
                prm = xemu.Params().d(0x178, K)
                if name == "k_fg_norm":
                    prm.q(0x160, O).q(0x168, mem.put(x)).q(0x170, mem.put(w)).d(0x17c, int(eps.view(np.uint32))).d(0x180, int(np.float32(1 / K).view(np.uint32))).q(0x188, Q).q(0x190, S)
                    k.launch(name, ((K + 1023) // 1024, 1, 1), 1024, prm.bytes(), mem, shmem=0x400)
                else:
                    prm.q(0x160, Q).q(0x168, S).q(0x170, mem.put(w)).q(0x180, mem.put(x)).q(0x188, O)
                    k.launch(name, ((K + 255) // 256, 1, 1), 256, prm.bytes(), mem, shmem=0x400)
                q, sc = mem.get(Q, np.int8, K).reshape(-1, 32), mem.get(S, np.float32, K // 16).reshape(-1, 2)
                b = y.reshape(-1, 32)
                top = np.abs(b).max(1)
                good = bool((np.abs(q * sc[:, :1].astype(np.float64) - b).max(1) <= top * 0.58 / 127 + 1e-12).all() and np.allclose(sc[:, 0], top / 127, rtol=1e-6)
                            and np.allclose(sc[:, 1], sc[:, 0].astype(np.float64) * q.sum(1, dtype=np.int64) / 8, rtol=3e-7, atol=0) and np.allclose(mem.get(O, np.float32, K), y, rtol=1e-5, atol=1e-7)
                            and all(mem.read(v, 64) == b"\xa5" * 64 for v in (O + 4 * K, Q + K, S + K // 4)))
                print("%s %s K=%d" % ("PASS" if good else "FAIL", name, K))
                ok &= good
    except xemu.Hazard as e:
        print("HAZARD", e)
        ok = False
    for v in sorted(xemu.HAZARDS.values()):
        print("HAZARD", v)
        ok = False
    print("test_gemv120:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
