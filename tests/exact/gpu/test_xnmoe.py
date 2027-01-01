#!/usr/bin/env python3
"""test_xnmoe.py -- Nemotron's routed experts in exact mode (gpu/bm/kernels/
sm86/exact_nmoe.inc) on the emulator against the contract's reference, byte
for byte: the sigmoid router with a choice bias (tests/exact/ref/model.py
Hybrid.experts) and relu(up)^2 quantized; and the list GEMM on Q4_0 rows (exact_gemms.inc
k_x_gd_q40), the experts' in Nemotron 3.5 Lightning's Q4_0 file.
test_xnmoe.py [GROUP ...]  (default: all)"""
import functools
import ctypes
import sys

import numpy as np

import xtest
import xemu
from test_x35 import noise
from test_xk64 import GEMV_CASES, Case, run_gemm, run_gemv, places
from test_xmoe import fma32, quant_rows

F = np.float32
MODS = "exact_kernels exact_gemm exact_attn exact_cv exact_cv5 exact_moe exact_q35 exact_gemmg exact_gemvg exact_gemmt exact_gemvt exact_gemvr exact_gptoss exact_gemms gemma_route exact_nmoe"
REF_Q4_0 = 1


def sig(L, v):
    s = F(1.0 / (L.ref_exp(-float(v)) + 1.0))
    return F(0) if s < F(2.0 ** -64) else s


def t_route(K, L, rng):
    ok = True
    for E, used, B, norm, scale in ((128, 6, 3, 1, 2.5), (8, 4, 2, 1, 2.5), (256, 16, 1, 0, 1.0), (40, 32, 1, 1, 0.75), (128, 6, 2, 1, 2.5)) + tuple((40, u, 1, 1, 1.0) for u in range(1, 32)):
        l, b = (rng.standard_normal((B, E)) * 4).astype(F), (rng.standard_normal(E) * 0.1).astype(F)
        if E == 128:
            l[0, 10:20], b[10:20] = 1.5, 0.05                   # equal scores, some past the last route
            l[1, :12] = [0, -0.0, 40, -40, 44.5, -44.36, -44.4, 800, -800, np.nan, np.inf, -np.inf]
            b[:12] = [0, -0.0, 0, 0, 0, 0, 0, -0.5, 0, 0, 0, 0]
        if E == 8:
            l[1] = -30 - np.arange(8)                           # S below 2^-14
            b[:] = 0
        if B == 2 and E == 128:
            l[0], b[:] = -100, 0                                # every p 0
        want = np.zeros((B, 2, used), np.uint32)
        with np.errstate(all="ignore"):
            for r in range(B):
                p = np.array([sig(L, v) for v in l[r]], F)
                key = p + b
                key = np.where(np.isnan(key), F(-np.inf), key) + F(0)
                sel = np.lexsort((np.arange(E), -key))[:used]
                w, total = p[sel], F(0)
                for v in w:
                    total = total + v
                if norm:
                    w = w / max(total, F(2.0 ** -14))
                want[r, 0], want[r, 1] = sel, (w * F(scale)).astype(F).view(np.uint32)
        mem = xemu.Memory()
        O = mem.zeros(8 * B * used, 0xA5)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(l)).d(0x178, E).d(0x180, used).d(0x188, 2 * used)
             .q(0x190, mem.put(b)).d(0x198, int(np.array(scale, F).view(np.uint32))).d(0x19c, norm))
        K.launch("k_x_nm_route", (B, 1, 1), (E + 31) // 32 * 32, p.bytes(), mem, shmem=0x800)
        got = mem.get(O, np.uint32, 2 * B * used).reshape(B, 2, used)
        tag = "route E=%d used=%d B=%d" % (E, used, B)
        ok &= xtest.report(tag + " ids", got[:, 0].ravel().astype(F), want[:, 0].ravel().astype(F))
        ok &= xtest.report(tag + " weights", got[:, 1].ravel().view(F), want[:, 1].ravel().view(F))
    return ok


def t_tiles(K, L, rng):
    ok = True
    for E, longest, extra in ((1, 1, 0), (3, 64, 1), (32, 65, 0), (33, 512, 40), (128, 512, 7), (128, 2048, 0), (255, 200, 33), (256, 2048, 1)):
        cnt = rng.integers(0, longest + 1, E).astype(np.uint32) * (rng.random(E) < 0.7)
        cnt[rng.integers(0, E)] = longest
        cnt = cnt.astype(np.uint32)
        mem = xemu.Memory()
        n = int(((cnt + 63) // 64).sum()) + extra
        T, want = places(K, mem, cnt, longest, n)
        ok &= xtest.report("tiles E=%d longest=%d places=%d" % (E, longest, n), mem.get(T, np.uint32, n + 1).astype(np.float64), want.astype(np.float64))
    return ok


def t_act(K, L, rng):
    ok = True
    for M, B, used, blk in ((64, 3, 3, 64), (1856, 1, 6, 8), (1856, 1, 3, 64), (320, 2, 4, 64), (320, 2, 4, 8), (2368, 2, 2, 64)):
        n = B * used
        u = (rng.standard_normal((n, M)) * np.exp2(rng.integers(-4, 6, (n, 1)))).astype(F)
        u[0, :5] = [0, -0.0, -1, 1e-30, 1e10]
        u[1, :32] = -1
        m = np.where(u > 0, u, F(0))
        q, s, x = quant_rows(L, m * m)
        ldb = (n + 31) // 32 * 32
        mem = xemu.Memory()
        Q, S, X = mem.zeros(n * M, 0xA5), mem.zeros(4 * ldb * M // 32, 0xA5), mem.zeros(4 * ldb * M // 32, 0xA5)
        U = mem.put(u)
        p = (xemu.Params().q(0x160, U).q(0x168, Q).q(0x170, S).q(0x178, X).d(0x180, M).d(0x194, ldb).d(0x1b0, used).d(0x1b4, blk).d(0x1b8, B & 1))
        K.launch("k_x_nm_act", ((M // 32 + blk - 1) // blk, used, B), 256, p.bytes(), mem)
        tag = "act F=%d B=%d used=%d, %d blocks" % (M, B, used, blk)
        ok &= xtest.report(tag + " h", mem.get(U, F, n * M), (m * m if B & 1 else u).ravel())
        ok &= xtest.report(tag + " codes", mem.get(Q, np.int8, n * M).astype(F), q.ravel().astype(F))
        ok &= xtest.report(tag + " xs", mem.get(S, F, ldb * M // 32).reshape(-1, ldb)[:, :n].T.ravel(), s.ravel())
        ok &= xtest.report(tag + " xsum", mem.get(X, F, ldb * M // 32).reshape(-1, ldb)[:, :n].T.ravel(), x.ravel())
    return ok


def t_act2(K, L, rng):
    """the experts' rows and the shared expert's in one launch: both as k_x_nm_act has them"""
    ok = True
    for M, B, used, M2 in ((1856, 1, 6, 3712), (64, 2, 3, 320), (512, 1, 1, 96), (320, 3, 2, 2080)):
        mem, sets = xemu.Memory(), []
        for m, n in ((M, B * used), (M2, B)):
            u = (rng.standard_normal((n, m)) * np.exp2(rng.integers(-4, 6, (n, 1)))).astype(F)
            u[0, :5] = [0, -0.0, -1, 1e-30, 1e10]
            h = np.where(u > 0, u, F(0))
            ldb = (n + 31) // 32 * 32
            sets.append((m, n, ldb, u, h * h, mem.put(u), mem.zeros(n * m, 0xA5), mem.zeros(4 * ldb * m // 32, 0xA5), mem.zeros(4 * ldb * m // 32, 0xA5)))
        (_, _, l1, _, _, U1, Q1, S1, X1), (_, _, l2, _, _, U2, Q2, S2, X2) = sets
        x = (M + 255) // 256
        p = (xemu.Params().q(0x160, U1).q(0x168, Q1).q(0x170, S1).q(0x178, X1).d(0x180, M).d(0x194, l1).d(0x1b0, used).d(0x1b4, 8).d(0x1b8, 0).d(0x1bc, x)
             .q(0x1c0, U2).q(0x1c8, Q2).q(0x1d0, S2).q(0x1d8, X2).d(0x1e0, M2).d(0x1e4, l2))
        K.launch("k_x_nm_act2", (x, used + ((M2 + 255) // 256 + x - 1) // x, B), 256, p.bytes(), mem)
        for i, (m, n, ldb, u, hh, U, Q, S, X) in enumerate(sets):
            q, c, t = quant_rows(L, hh)
            tag = "act2 F=%d B=%d used=%d F'=%d, %s" % (M, B, used, M2, ("experts", "shared")[i])
            ok &= xtest.report(tag + " h", mem.get(U, F, n * m), (hh if i else u).ravel())
            ok &= xtest.report(tag + " codes", mem.get(Q, np.int8, n * m).astype(F), q.ravel().astype(F))
            ok &= xtest.report(tag + " xs", mem.get(S, F, ldb * m // 32).reshape(-1, ldb)[:, :n].T.ravel(), c.ravel())
            ok &= xtest.report(tag + " xsum", mem.get(X, F, ldb * m // 32).reshape(-1, ldb)[:, :n].T.ravel(), t.ravel())
    return ok


def t_sums(K, L, rng):
    """x + ((the experts' sum in ascending id) + the shared expert's row)"""
    ok = True
    for M, B, used in ((300, 2, 6), (256, 1, 10), (40, 1, 1)):
        ids = np.stack([rng.permutation(64)[:used] for _ in range(B)]).astype(np.uint32)
        w = rng.random((B, used)).astype(F)
        D, o, sh = (rng.standard_normal(shape).astype(F) for shape in ((B * used, M), (B, M), (B, M)))
        mem = xemu.Memory()
        O = mem.put(o)
        p = (xemu.Params().q(0x160, O).q(0x168, mem.put(D)).q(0x170, mem.put(np.concatenate([ids, w.view(np.uint32)], 1))).d(0x178, M).d(0x17c, used)
             .d(0x180, 1).d(0x184, M).d(0x188, M).q(0x198, mem.put(sh)))
        K.launch("k_x_moe_sums", ((M + 255) // 256, B, 1), 256, p.bytes(), mem)
        want = np.zeros((B, M), F)
        for b in range(B):
            for r in range(M):
                acc = F(0)
                for j in np.argsort(ids[b]):
                    acc = fma32(w[b, j], D[b * used + j, r], acc)
                want[b, r] = o[b, r] + F(acc + sh[b, r])
        ok &= xtest.report("sums M=%d B=%d used=%d" % (M, B, used), mem.get(O, F, B * M), want.ravel())
    return ok


def q40_rows(rng, n, Kd):
    """n random Q4_0 rows, codes then fp16 scales, and with the device's padding to 16 bytes."""
    d = (rng.random((n, Kd // 32)) * 0.02).astype(np.float16)
    d[0, :3] = [0, 6e-8, -0.01]
    r = np.concatenate([rng.integers(0, 256, (n, Kd // 2), dtype=np.uint8), d.view(np.uint8).reshape(n, -1)], 1)
    return np.ascontiguousarray(r), np.ascontiguousarray(np.pad(r, ((0, 0), (0, -r.shape[1] % 16))))


def t_gemm(K, L, rng):
    ok = True
    for M, Kd, B, E, used, xmode, add in ((64, 128, 5, 1, 1, 0, 0), (64, 192, 3, 1, 1, 0, 1), (128, 448, 34, 1, 1, 0, 0), (64, 256, 66, 1, 1, 0, 0),
                                          (64, 512, 20, 1, 1, 0, 1), (64, 576, 9, 5, 4, 0, 0), (64, 640, 40, 3, 2, 0, 1), (64, 1856, 2, 2, 1, 1, 0),
                                          (64, 2688, 17, 2, 1, 0, 0), (64, 768, 20, 1, 1, 0, 0), (64, 832, 5, 1, 1, 0, 0), (64, 1088, 5, 1, 1, 0, 0)):
        ok &= run_gemm(K, Case(L, rng, M, Kd, B, E, used, xmode, q40_rows, REF_Q4_0), "k_x_gd_q40", "gemms q40", add, tile=64, block=256, shmem=0x12000)
    for M, Kd, B, E, used, xmode, add in ((64, 64, 5, 1, 1, 0, 0), (64, 192, 3, 1, 1, 0, 1), (128, 448, 34, 1, 1, 0, 0), (64, 256, 66, 1, 1, 0, 0),
                                          (64, 512, 20, 1, 1, 0, 1), (64, 640, 40, 1, 1, 0, 1), (64, 832, 5, 1, 1, 0, 0), (64, 1088, 5, 1, 1, 0, 0),
                                          (64, 3136, 17, 1, 1, 0, 0)):
        ok &= run_gemm(K, Case(L, rng, M, Kd, B, E, used, xmode), "k_x_gd_q80", "gemms q80", add, tile=64, block=256, shmem=0x12000)
    # several groups of 64 rows a CTA, and fewer in the last one: a chunk alone in its row, a short last chunk, whole ones
    for rows, M, Kd, B, E, used, xmode, add in ((2, 192, 128, 5, 1, 1, 0, 0), (3, 192, 192, 20, 1, 1, 0, 1), (2, 128, 256, 66, 1, 1, 0, 0),
                                                (3, 256, 448, 34, 3, 2, 0, 0), (4, 320, 512, 9, 4, 2, 1, 0), (2, 192, 1152, 40, 2, 1, 0, 1), (4, 256, 640, 3, 1, 1, 0, 0), (3, 192, 896, 64, 1, 1, 0, 1)):
        ok &= run_gemm(K, Case(L, rng, M, Kd, B, E, used, xmode, q40_rows, REF_Q4_0), "k_x_gd_q40", "gemms q40", add, tile=64, block=256, shmem=0x12000, rows=rows)
        for e, u, x in {(1, 1, 0), (E, used, xmode)}:
            ok &= run_gemm(K, Case(L, rng, M, Kd, B, e, u, x), "k_x_gd_q80", "gemms q80", add, tile=64, block=256, shmem=0x12000, rows=rows)
    return ok


class Watched(xemu.Memory):
    """a read that is not in one of the arrays stops the run"""
    bulk_read = False

    def __init__(self):
        super().__init__()
        self.arrays = []

    def alloc(self, nbytes, align=256):
        va = super().alloc(nbytes, align)
        self.arrays.append((va, va + nbytes))
        return va

    def read(self, va, n):
        if not any(a <= va and va + n <= b for a, b in self.arrays):
            raise MemoryError("a read of %d bytes at %#x, in no array" % (n, va))
        return super().read(va, n)


def t_ahead(K, L, rng):
    """moe_ahead.inc: a later workgroup's rows are fetched, and nothing past the matrix, wherever the grid ends"""
    ok = True
    for later in (0, 1, 2, 7, 40):
        for rows, M, Kd, B, E, used in ((2, 192, 128, 5, 3, 2), (2, 64, 448, 66, 2, 1), (3, 256, 320, 34, 3, 2), (1, 128, 1152, 9, 4, 2)):
            ok &= run_gemm(K, Case(L, rng, M, Kd, B, E, used, 0, q40_rows, REF_Q4_0), "k_x_gd_q40", "with the rows of the CTA %d later" % later, 0,
                           tile=64, block=256, shmem=0x12000, rows=rows, later=later, memory=Watched)
    # one token's products: a warp's next row, in one matrix or two, as many as there are and none after them
    for ahead in (0, 1, 2):
        for rows, M, Kd, B, E, used, xmode in ((3, 21, 4096, 1, 1, 1, 0), (2, 22, 3136, 1, 2, 2, 0), (7, 10, 2688, 1, 2, 2, 0), (2, 9, 1856, 1, 3, 2, 1), (3, 16, 1088, 1, 1, 1, 0), (1, 5, 4096, 1, 1, 1, 0), (5, 14, 192, 1, 3, 2, 0), (4, 14, 128, 1, 3, 2, 0),
                                                 (3, 9, 1024, 1, 1, 1, 0), (3, 9, 2048, 1, 1, 1, 0), (3, 9, 3968, 1, 1, 1, 0), (3, 9, 4224, 1, 1, 1, 0), (3, 9, 4352, 1, 1, 1, 0)):
            tag = "the row %d on in one piece, " % ahead
            ok &= run_gemv(K, Case(L, rng, M, Kd, B, E, used, xmode, q40_rows, REF_Q4_0), "k_x_ge_q40", tag + "q40", 0, rows, ahead, Watched)
            ok &= run_gemv(K, Case(L, rng, M, Kd, B, E, used, xmode), "k_x_ge_q80", tag + "q80", 0, rows, ahead, Watched)
    return ok


def t_gemv(K, L, rng):
    ok = True
    for M, Kd, B, E, used, xmode, add in GEMV_CASES + [(10, 2688, 1, 2, 2, 0, 0), (7, 1856, 1, 3, 2, 1, 0)]:
        ok &= run_gemv(K, Case(L, rng, M, Kd, B, E, used, xmode, q40_rows, REF_Q4_0), "k_x_ge_q40", "gemv q40", add, 1 + M % 7, M % 3)
    return ok


def t_rdots(K, L, rng):
    ok = True
    for E, Kd, B in ((8, 96, 3), (128, 2688, 1), (16, 288, 6), (32, 384, 35), (16, 256, 9)) + tuple((8, 32 * i, 1) for i in (*range(1, 12), *range(12, 97, 6))):
        W, X = noise(rng, (E, Kd), -3, 4), noise(rng, (B, Kd), -3, 4)
        want = [L.ref_dot_f32(xtest.ptr(W[e]), xtest.ptr(X[b]), Kd) for b in range(B) for e in range(E)]
        mem = xemu.Memory()
        Y = mem.zeros(4 * B * E, 0xA5)
        p = (xemu.Params().q(0x160, Y).q(0x168, mem.put(W)).q(0x170, mem.put(X)).d(0x178, E).d(0x17c, Kd).d(0x180, B).d(0x184, Kd))
        K.launch("k_x_nm_rdots", (E // 8, (B + 3) // 4, 1), 128, p.bytes(), mem)
        ok &= xtest.report("rdots E=%d K=%d B=%d" % (E, Kd, B), mem.get(Y, F, B * E), np.array(want, F))
        Y = mem.zeros(4 * B * E, 0xA5)
        if not (E & 15 or Kd & 127):
            Y = mem.zeros(4 * B * E, 0xA5)
            K.launch("k_x_nm_rdotsc", (E // 16, (B + 31) // 32, 1), 128, p.q(0x160, Y).bytes(), mem)
            ok &= xtest.report("rdotsc E=%d K=%d B=%d" % (E, Kd, B), mem.get(Y, F, B * E), np.array(want, F))
        K.launch("k_x_nm_rdots2", (E // 4, B, 1), 64, p.q(0x160, Y).bytes(), mem)
        ok &= xtest.report("rdots2 E=%d K=%d B=%d" % (E, Kd, B), mem.get(Y, F, B * E), np.array(want, F))
    return ok


GROUPS = {"gemm": t_gemm, "ahead": t_ahead, "gemv": t_gemv, "rdots": t_rdots, "route": t_route, "act": t_act, "act2": t_act2, "sums": t_sums, "tiles": t_tiles}
F64 = ("route",)                                       # binary64 kernels (xemu alone runs them)


@functools.lru_cache(None)
def kern():
    """the image, once: audit_exact.py makes it ahead of its processes, one for each group"""
    return xtest.kernels("".join('%%include "%s.inc"\n' % m for m in MODS.split()))


def main(names=()):
    K, L = kern(), xtest.ref()
    L.ref_exp.restype, L.ref_exp.argtypes = ctypes.c_double, [ctypes.c_double]
    ok = True
    for n in names or GROUPS:
        ok &= bool(GROUPS[n](K, L, np.random.default_rng(42)))
    print("xnmoe:", "ok" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
