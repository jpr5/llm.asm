#!/usr/bin/env python3
"""test_xsteer.py -- the steering kernel (gpu/bm/kernels/sm86/exact_steer.inc) on the SASS emulator, byte for byte
against the steps of docs/EXACT.md, "Steering" (tests/steer/kernel_test.py has them in numpy): widths of one block to 5,120 values, one direction to 32,
a clamp, biases, reads of their own, a vector to add, in place and added to other rows, rows with infinities, NaNs,
subnormals and zeros of both signs; and a list with a set for each row, sets without directions and with strengths of 0 among them,
a factor for what comes out; and tokens with four copies of their stream, taken by their mean, each by itself or the first alone, mixed.  XEMU_SCHED=sm120: with a Blackwell build's barriers and distances."""
import os
import struct
import sys

import numpy as np

import xtest
import xemu

sys.path.insert(0, os.path.join(xtest.ROOT, "tests", "steer"))
from kernel_test import exact, folded  # noqa: E402  (the steps, as numpy)

F = np.float32
RELU, ADD, OUT, COPIES = 1, 4, 8, 16  # (the plan's flags, and the kernel's own: added to other rows, four copies of each stream)
EACH, MEAN, FIRST = 0x400, 0x800, 0xc00


def rows(rng, B, n):
    x = (rng.standard_normal((B, n)) * np.exp2(rng.integers(-6, 7, (B, 1)))).astype(F)
    x[0, 0], x[0, -1] = F(-0.0), F(0)
    if n > 64:
        x[-1, 32:64] = (rng.standard_normal(32) * 1e-39).astype(F)
    if B > 2:                           # the last rows but one: past every number
        x[-2, 3] = np.inf
        x[-2, n // 2] = -np.inf
        x[1, n - 2] = np.nan
    return x


def same(got, want):
    """bit for bit; for a NaN that it is one (docs/EXACT.md names no payload, and such an answer ends with an error)"""
    g, w = got.view(np.uint32), want.view(np.uint32)
    return ((g == w) | (np.isnan(got) & np.isnan(want))).all()


def table(sets):
    """the kernel's sets: reads, writes, coefficients, their number, flags"""
    return np.frombuffer(b"".join(struct.pack("<QQQII", *s) for s in sets), np.uint8).copy()


def main():
    k = xtest.kernels('%include "exact_kernels.inc"\n%include "exact_steer.inc"\n')
    rng = np.random.default_rng(29)
    bad = n_cases = 0
    shapes = [(1, 32, 1), (3, 64, 2), (2, 96, 17), (5, 512, 1), (1, 1024, 32), (3, 1024, 3), (2, 2048, 1), (3, 2560, 1),
              (1, 3072, 2), (2, 3104, 1), (1, 4096, 16), (1, 5120, 5), (40, 128, 1)]
    with np.errstate(all="ignore"):
        for B, n, d in shapes:
            for flags in (0, RELU, ADD, OUT, OUT | RELU, OUT | ADD):
                if n > 2560 and flags & ADD:
                    continue
                x, y = rows(rng, B, n), rows(rng, B, n)[::-1].copy()
                r = (rng.standard_normal((d, n)) / np.sqrt(n)).astype(F)
                w = r if flags == 0 else (rng.standard_normal((d, n)) / np.sqrt(n)).astype(F)
                a, b = (rng.standard_normal(d) * 3).astype(F), rng.standard_normal(d).astype(F)
                if flags == 0:
                    b[:] = 0
                co = np.stack([a if flags & ADD else -a, -b], 1).astype(F)
                mem = xemu.Memory()
                X, Y, R, C = mem.put(x), mem.put(y), mem.put(r), mem.put(co)
                W = R if w is r else mem.put(w)
                guard = mem.zeros(256, 0xA5)
                to = Y if flags & OUT else X
                S = mem.put(table([(0, 0, 0, 0, 0), (R, W, C, d, flags & 7)]))
                p = xemu.Params().q(0x160, X).q(0x168, S).q(0x170, 0).q(0x178, 0).q(0x180, to).d(0x188, n).d(0x18c, flags & OUT)
                k.launch("k_x_steer", (B, 1, 1), 512, p.bytes(), mem)
                want = np.stack([exact(x[i], list(zip(a, b, r, w)), flags & 7) for i in range(B)])
                if flags & OUT:
                    want = y + want
                got = mem.get(to, F, B * n).reshape(B, n)
                ok = same(got, want.astype(F)) and (mem.get(guard, np.uint8, 256) == 0xA5).all()
                if flags & OUT:
                    ok &= (mem.get(X, np.uint32, B * n) == x.view(np.uint32).ravel()).all()
                n_cases += 1
                if not ok:
                    bad += 1
                    print("FAIL steer B=%d n=%d k=%d flags=%d: %d of %d values" % (B, n, d, flags, (got.view(np.uint32) != want.astype(F).view(np.uint32)).sum(), B * n))
        for B, n, factor, out in ((7, 64, None, 0), (9, 512, 1.25, OUT), (6, 2560, None, OUT), (8, 2560, 0.375, 0)):
            x, y = rows(rng, B, n), rows(rng, B, n)[::-1].copy()
            x[0, :32] = -0.0            # (h - 0 w would make +0 of some)
            mem = xemu.Memory()
            X, Y = mem.put(x), mem.put(y)
            sets, put = [None], [(0, 0, 0, 0, 0)]
            for d, flags, zero in ((1, RELU, 0), (3, 0, 0), (1, ADD, 0), (32, RELU, 0), (2, 0, 2), (3, 0, 1)):    # zero: so many strengths of 0
                r, w = [(rng.standard_normal((d, n)) / np.sqrt(n)).astype(F) for _ in "rw"]
                a, b = (rng.standard_normal(d) * 3).astype(F), rng.standard_normal(d).astype(F)
                a[:zero] = 0
                put.append((mem.put(r), mem.put(w), mem.put(np.stack([a if flags & ADD else -a, -b], 1).astype(F)), d, flags))
                sets.append(([v for v in zip(a, b, r, w) if v[0] != 0], flags))
            which = (np.arange(B) * 5 % len(sets)).astype(np.uint32)
            S, L = mem.put(table(put)), mem.put(which)
            K = mem.put(np.array([factor], F)) if factor else 0
            to = Y if out else X
            p = xemu.Params().q(0x160, X).q(0x168, S).q(0x170, L).q(0x178, K).q(0x180, to).d(0x188, n).d(0x18c, out)
            k.launch("k_x_steer", (B, 1, 1), 512, p.bytes(), mem)
            want = np.stack([exact(x[i], *sets[s]) if s and sets[s][0] else x[i] for i, s in enumerate(which)]).astype(F)
            if out:
                want = y + want
            if factor:
                want = want * F(factor)
            n_cases += 1
            if not same(mem.get(to, F, B * n).reshape(B, n), want.astype(F)):
                bad += 1
                print("FAIL steer, a set a row: B=%d n=%d factor=%s out=%d" % (B, n, factor, out))
        def taken(x, rows, flags):
            """the four copies of a token's stream, by the set's flags"""
            if flags & 0xc00 == MEAN:
                return folded(x, rows, flags & 7)
            return np.stack([exact(c, rows, flags & 7) if flags & 0xc00 == EACH or not i else c for i, c in enumerate(x)])
        for T, n, listed in ((1, 32, 0), (1, 64, 0), (2, 96, 0), (1, 256, 0), (3, 512, 1), (13, 224, 1), (9, 2048, 1), (2, 2048, 0)):
            for flags in (MEAN, EACH, FIRST):
                mem = xemu.Memory()
                x = np.concatenate([rows(rng, 4, n) if t % 3 else (rng.standard_normal((4, n)) * 2).astype(F) for t in range(T)])
                X, guard = mem.put(x), mem.zeros(256, 0xA5)
                sets, put = [None], [(0, 0, 0, 0, 0)]
                for d, how, zero in ((2, flags | RELU, 0), (1, MEAN, 0), (17, EACH | RELU, 0), (3, FIRST, 1), (1, MEAN | ADD, 0), (32 if n < 512 else 5, MEAN | RELU, 1), (1, EACH | ADD, 0)):
                    r, w = [(rng.standard_normal((d, n)) / np.sqrt(n)).astype(F) for _ in "rw"]
                    a, b = (rng.standard_normal(d) * 3).astype(F), rng.standard_normal(d).astype(F)
                    a[:zero] = 0
                    put.append((mem.put(r), mem.put(w), mem.put(np.stack([a if how & ADD else -a, -b], 1).astype(F)), d, how))
                    sets.append(([v for v in zip(a, b, r, w) if v[0] != 0], how))
                which = (np.arange(T) * 5 % len(sets)).astype(np.uint32) if listed else np.ones(T, np.uint32)
                p = xemu.Params().q(0x160, X).q(0x168, mem.put(table(put))).q(0x170, mem.put(which) if listed else 0).q(0x178, 0).q(0x180, X).d(0x188, n).d(0x18c, COPIES)
                k.launch("k_x_steer", (4 * T, 1, 1), 512, p.bytes(), mem)
                want = np.concatenate([taken(x[4 * t:4 * t + 4], *sets[s]) if s else x[4 * t:4 * t + 4] for t, s in enumerate(which)]).astype(F)
                n_cases += 1
                if not same(mem.get(X, F, 4 * T * n).reshape(4 * T, n), want) or not (mem.get(guard, np.uint8, 256) == 0xA5).all():
                    bad += 1
                    print("FAIL steer, four copies: tokens=%d n=%d flags=%#x list=%d" % (T, n, flags, listed))
    print("test_xsteer: %d cases, %s" % (n_cases, "FAIL, %d" % bad if bad else "ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
