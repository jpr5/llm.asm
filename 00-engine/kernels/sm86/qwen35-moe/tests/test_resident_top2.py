"""Run assembled SM86 top-2 reductions and draws against the host ordering and RNG."""
import math
import struct
import sys
from pathlib import Path

import numpy as np

from sass_emu import Kernels, Memory

MASK = (1 << 64) - 1


def step(x):
    x ^= x >> 12
    x ^= (x << 25) & MASK
    x ^= x >> 27
    return x, ((x * 0x2545F4914F6CDD1D & MASK) >> 11) / (1 << 53)


def check(build):
    kernels = Kernels(build / "sm86.dis", build / "syms")
    mem = Memory()
    src = mem.alloc(262144 * 4)
    pairs = mem.alloc(8192)
    out = mem.alloc(4)
    rng = pairs + 4096

    def reduce(x, blocks):
        mem.put(src, x)
        mem.write(pairs, bytes(4096))
        # Only run CTAs with possible winners; the others contribute empty pairs.
        kernels.launch("k_top2_pairs", (256,), 128, struct.pack("<QQI", src, pairs, len(x)),
                       mem, regs=32, ctas=[(b, 0, 0) for b in blocks])
        bits = x.view(np.uint32)
        keys = np.where(bits >> 31, ~bits, bits ^ np.uint32(0x80000000))
        for b in blocks:
            ids = [i for start in range(b * 128, len(x), 32768)
                   for i in range(start, min(len(x), start + 128))]
            best = sorted(ids, key=lambda i: -int(keys[i]))[:2]
            actual = struct.unpack("<4I", mem.read(pairs + b * 16, 16))
            assert actual == tuple(v for i in best for v in (keys[i], i)), (actual, best)
        return np.argsort(~keys, kind="stable")[:2]

    def draw(x, best, state, t, uncertain=False):
        mem.write(rng, struct.pack("<Q", state))
        kernels.launch("k_top2_draw", (1,), 256, struct.pack("<QQf", pairs, out, 1/t),
                       mem, regs=32)
        a, b = best
        nxt, u = step(state)
        mass = 1 + math.exp((float(x[b]) - float(x[a])) / t)
        expected = a if u * mass < 1 else b
        got, = struct.unpack("<i", mem.read(out, 4))
        actual, = struct.unpack("<Q", mem.read(rng, 8))
        assert actual == (state if uncertain else nxt), (state, actual, nxt)
        assert got == (-1 if uncertain else expected), (got, expected, u, mass)
        return nxt, got

    x = np.full(262144, -42, np.float32)
    x[0], x[32768], x[-1] = -2.25, -2, -2
    best = reduce(x, [0, 255])
    state = 43
    seen = set()
    for _ in range(6):
        state, token = draw(x, best, state, 0.7)
        seen.add(token)
    assert seen == set(best)
    close = next(s for s in range(1, 1000000) if abs(step(s)[1] - 0.5) < 1e-6)
    draw(x, best, close, 1, uncertain=True)
    x = np.full(263, -12, np.float32)
    x[31], x[32], x[262] = -0.0, 0.0, 0.0
    best = reduce(x, [0, 1, 2])
    draw(x, best, 1 << 32, 1)
    x[31], x[32] = 4, 5
    best = reduce(x, [0, 1, 2])
    for t in (0.125, 0.7, 4):
        draw(x, best, 3, t)
    print("Top-2: strided, tail, ties, signed zero, seeded draws and FP64 retry passed")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
